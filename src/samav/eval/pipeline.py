"""Sibling-lock orchestrator, atomic promotion, cache hit & MLflow logging for P1-S12."""

import contextlib
import logging
import os
import shutil
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from samav.compute.runtime import atomic_write_json, utc_now_iso
from samav.config.schema import SamavConfig, TrackingConfig
from samav.data.schemas import DvcStatus
from samav.data.verifier import check_dvc_status
from samav.errors import EvaluationError, SamavError
from samav.eval._io import (
    EvalInputs,
    check_eval_dir_hierarchy,
    expected_reference_models,
    load_eval_inputs,
    resolve_eval_context,
    write_bootstrap_parquet,
    write_concordance_parquet,
)
from samav.eval.bootstrap import compute_all_bootstrap_comparisons
from samav.eval.concordance import compute_concordance_audit
from samav.eval.schemas import (
    BOOTSTRAP_FILENAME,
    CONCORDANCE_FILENAME,
    EVAL_AUDIT_FILENAME,
    EVAL_PROTOCOLS,
    EVAL_TARGETS,
    TEACHER_CHECKPOINTS,
    BootstrapComparisonResult,
    ConcordanceAuditResult,
    EvalAuditReport,
    EvalDryRunPlan,
    Gate1CheckSummary,
    eval_lock_path,
)
from samav.eval.verifier import (
    EvalArtifactPaths,
    compute_eval_config_hash,
    evaluate_eval_dir,
    evaluate_gate1_bootstrap,
)
from samav.splits.verifier import compute_file_sha256
from samav.tracking.mlflow_client import TrackedRunRequest, TrackingBackend, mlflow_run
from samav.utils.locking import pipeline_lock
from samav.utils.provenance import get_git_sha, hash_config

logger = logging.getLogger(__name__)

_PROTO_SHORT: Final[dict[str, str]] = {
    "loso": "loso",
    "lso": "lso",
    "bi_disjoint": "bi_disj",
}
_CKPT_SHORT: Final[dict[str, str]] = {
    "vk": "vk",
    "final": "fin",
    "none": "none",
}
_MODEL_SHORT: Final[dict[str, str]] = {
    "multimodal_teacher": "mm_t",
    "full_multimodal_teacher": "fmm_t",
    "eeg_only_teacher": "eeg_t",
    "multimodal_classical": "mm_c",
    "eeg_classical": "eeg_c",
    "peripheral_classical": "per_c",
}
_TARGET_SHORT: Final[dict[str, str]] = {
    "valence": "v",
    "arousal": "a",
    "stress": "s",
}


@dataclass(frozen=True, slots=True)
class EvalPipelineRequest:
    """Validated inputs for dry-run planning or full execution of P1-S12 evaluation."""

    config: SamavConfig
    dataset: str
    synthetic: bool = False
    strict_full: bool = False
    force: bool = False
    skip_cloud: bool = False
    skip_dvc: bool = False
    data_dir: Path | None = None
    processed_dir: Path | None = None
    splits_dir: Path | None = None
    baselines_dir: Path | None = None
    teacher_root: Path | None = None
    eval_dir: Path | None = None


def build_eval_mlflow_metrics(
    *,
    report: EvalAuditReport,
    bootstrap_rows: tuple[BootstrapComparisonResult, ...],
    concordance_rows: tuple[ConcordanceAuditResult, ...],
) -> dict[str, float]:
    """Build compact <= 64-char SAFE_IDENTIFIER_PATTERN metric keys for MLflow logging."""
    metrics: dict[str, float] = {
        "gate1.overall_passed": 1.0 if report.gate1_overall_passed else 0.0,
        "gate1.bootstrap_passed": 1.0 if report.gate1_bootstrap_passed else 0.0,
        "gate1.concordance_passed": 1.0 if report.gate1_concordance_passed else 0.0,
        "gate1.bootstrap_checks_passed": float(report.gate1_summary.bootstrap_checks_passed),
        "gate1.bootstrap_checks_total": float(report.gate1_summary.bootstrap_checks_total),
        "gate1.concordance_checks_passed": float(report.gate1_summary.concordance_checks_passed),
        "gate1.concordance_checks_total": float(report.gate1_summary.concordance_checks_total),
        "gate1.min_bootstrap_ci_low": float(report.gate1_summary.min_bootstrap_ci_low),
        "gate1.min_concordance_delta": float(report.gate1_summary.min_concordance_delta),
    }
    for row in bootstrap_rows:
        if row.metric != report.primary_metric:
            continue
        proto = _PROTO_SHORT[row.protocol]
        ckpt = _CKPT_SHORT[row.checkpoint_type]
        ref = _MODEL_SHORT[row.reference_model]
        tgt = _TARGET_SHORT[row.target]
        prefix = f"b.{proto}.{ckpt}.{ref}.{tgt}"
        metrics[f"{prefix}.delta"] = float(row.delta_obs)
        metrics[f"{prefix}.ci_low"] = float(row.ci_low)

    for crow in concordance_rows:
        if crow.metric != report.concordance_metric or crow.model_name != report.candidate_model:
            continue
        proto = _PROTO_SHORT[crow.protocol]
        ckpt = _CKPT_SHORT[crow.checkpoint_type]
        tgt = _TARGET_SHORT[crow.target]
        prefix = f"c.{proto}.{ckpt}.{tgt}"
        metrics[f"{prefix}.delta"] = float(crow.delta_concordance)
        metrics[f"{prefix}.ci_low"] = float(crow.ci_low)
    return metrics


def _log_eval_to_mlflow(
    *,
    config: SamavConfig,
    report: EvalAuditReport,
    bootstrap_rows: tuple[BootstrapComparisonResult, ...],
    concordance_rows: tuple[ConcordanceAuditResult, ...],
    audit_path: Path,
    tracking_backend: TrackingBackend | None,
) -> str | None:
    if config.eval is None:
        return None
    tracking_override: TrackingConfig | None = None
    if config.tracking is not None:
        tracking_override = config.tracking.model_copy(
            update={"experiment_name": config.eval.mlflow_experiment_name}
        )
    run_name = f"eval-{report.dataset}-{report.candidate_mode}"
    tags = {
        "story": "P1-S12",
        "dataset": report.dataset,
        "candidate_mode": report.candidate_mode,
        "synthetic": str(report.is_synthetic).lower(),
        "gate1_overall": "pass" if report.gate1_overall_passed else "fail",
    }
    params = {
        "eval_dataset": report.dataset,
        "eval_candidate_mode": report.candidate_mode,
        "eval_candidate_model": report.candidate_model,
        "eval_n_bootstrap": str(report.n_bootstrap),
        "eval_primary_metric": report.primary_metric,
        "eval_concordance_metric": report.concordance_metric,
        "eval_concordance_agg": report.concordance_aggregation,
    }
    metrics = build_eval_mlflow_metrics(
        report=report,
        bootstrap_rows=bootstrap_rows,
        concordance_rows=concordance_rows,
    )
    try:
        with mlflow_run(
            TrackedRunRequest(
                config=config,
                tracking=tracking_override,
                run_name=run_name,
                tags=tags,
                git_sha_override=report.git_sha,
                config_hash_override=report.config_hash,
            ),
            backend=tracking_backend,
        ) as handle:
            for k, v in params.items():
                handle.log_param(k, v)
            handle.log_metrics(metrics)
            handle.log_artifact(audit_path, artifact_path="eval")
            return handle.summary.run_id
    except SamavError as exc:
        logger.warning("MLflow tracking skipped/failed for %s: %s", run_name, exc)
        return None


def plan_eval_dry_run(request: EvalPipelineRequest) -> EvalDryRunPlan:
    """Side-effect-free pre-flight validator returning a dedicated EvalDryRunPlan."""
    cfg = request.config
    if cfg.dataset is None or cfg.splits is None or cfg.eval is None:
        msg = "SamavConfig requires dataset, splits, and eval sections"
        raise EvaluationError(msg)
    eval_cfg = cfg.eval
    ctx = resolve_eval_context(
        config=cfg,
        dataset=request.dataset,
        synthetic=request.synthetic,
        data_dir=request.data_dir,
        processed_dir=request.processed_dir,
        splits_dir=request.splits_dir,
        baselines_dir=request.baselines_dir,
        teacher_root=request.teacher_root,
        eval_dir=request.eval_dir,
    )
    inputs = load_eval_inputs(
        ctx=ctx,
        dataset_cfg=cfg.dataset,
        splits_cfg=cfg.splits,
        eval_cfg=eval_cfg,
        strict_full=request.strict_full,
    )
    n_refs = len(expected_reference_models(eval_cfg))
    expected_boot = (
        len(EVAL_PROTOCOLS)
        * len(TEACHER_CHECKPOINTS)
        * n_refs
        * len(EVAL_TARGETS)
        * len(eval_cfg.reported_metrics)
    )
    if eval_cfg.concordance_enabled:
        n_audited = len(TEACHER_CHECKPOINTS)
        if eval_cfg.concordance_include_references:
            n_audited += len(eval_cfg.reference_teacher_modes) * len(TEACHER_CHECKPOINTS) + 1
        expected_conc = (
            len(EVAL_PROTOCOLS)
            * n_audited
            * len(EVAL_TARGETS)
            * len(eval_cfg.concordance_reported_metrics)
        )
    else:
        expected_conc = 0

    return EvalDryRunPlan(
        dataset=request.dataset,
        candidate_mode=eval_cfg.candidate_mode,
        candidate_model=eval_cfg.candidate_model_name,
        reference_teacher_modes=eval_cfg.reference_teacher_modes,
        reference_classical_model=eval_cfg.reference_classical_model,
        is_synthetic=request.synthetic,
        n_subjects=inputs.n_subjects,
        n_windows=inputs.n_windows,
        n_bootstrap=eval_cfg.n_bootstrap,
        primary_metric=eval_cfg.primary_metric,
        concordance_enabled=eval_cfg.concordance_enabled,
        concordance_metric=eval_cfg.concordance_metric,
        concordance_aggregation=eval_cfg.concordance_aggregation,
        expected_bootstrap_rows=expected_boot,
        expected_concordance_rows=expected_conc,
        processed_dir=ctx.processed_dir,
        splits_dir=ctx.splits_dir,
        baselines_dir=ctx.baselines_dir,
        teacher_root=ctx.teacher_root,
        eval_dir=ctx.eval_dir,
        manifest_sha256=inputs.manifest_sha256,
        split_sha256_by_protocol=inputs.split_sha256_by_protocol,
    )


def _promote_with_rollback(
    *,
    eval_dir: Path,
    staged_boot: Path,
    staged_conc: Path,
    backup_dir: Path,
    report: EvalAuditReport,
) -> None:
    """Atomically promote staged Parquets + audit JSON (audit last) with safe rollback.

    Removes ``backup_dir`` only after promotion succeeds or after every backed-up file
    is restored cleanly. If rollback itself fails, preserves ``backup_dir`` for recovery.
    """
    check_eval_dir_hierarchy(eval_dir)
    eval_dir.mkdir(parents=True, exist_ok=True)
    live_boot = eval_dir / BOOTSTRAP_FILENAME
    live_conc = eval_dir / CONCORDANCE_FILENAME
    live_audit = eval_dir / EVAL_AUDIT_FILENAME

    for target in (live_boot, live_conc, live_audit):
        if target.is_symlink():
            msg = f"Refusing to overwrite symlink target: {target}"
            raise EvaluationError(msg)

    backup_dir.mkdir(parents=True, exist_ok=True)
    backed_up: list[tuple[Path, Path]] = []
    cleanup_backup = False
    try:
        # Move audit JSON into backup first so lock-free readers never observe mixed state.
        for live_path in (live_audit, live_boot, live_conc):
            if live_path.exists():
                bkp_path = backup_dir / live_path.name
                os.replace(live_path, bkp_path)
                backed_up.append((live_path, bkp_path))
        os.replace(staged_boot, live_boot)
        os.replace(staged_conc, live_conc)
        atomic_write_json(live_audit, report)
        cleanup_backup = True
    except Exception:
        for target in (live_audit, live_boot, live_conc):
            if target.exists() and not target.is_symlink():
                with contextlib.suppress(OSError):
                    target.unlink()
        rollback_failures: list[str] = []
        for live_path, bkp_path in backed_up:
            if not bkp_path.exists():
                rollback_failures.append(f"missing backup {bkp_path}")
                continue
            try:
                os.replace(bkp_path, live_path)
            except OSError as restore_exc:
                rollback_failures.append(f"{live_path.name}: {restore_exc}")
        if rollback_failures:
            logger.error(
                "Rollback incomplete for %s (%s); preserving backup directory %s",
                eval_dir,
                "; ".join(rollback_failures),
                backup_dir,
            )
        else:
            cleanup_backup = True
        raise
    finally:
        if cleanup_backup and backup_dir.exists():
            shutil.rmtree(backup_dir, ignore_errors=True)


def _build_audit_report(
    *,
    request: EvalPipelineRequest,
    inputs: EvalInputs,
    eval_cfg_hash: str,
    boot_sha: str,
    conc_sha: str,
    boot_count: int,
    conc_count: int,
    gate1_summary: Gate1CheckSummary,
    boot_ok: bool,
    conc_ok: bool,
    elapsed_sec: float,
    warnings: list[str],
) -> EvalAuditReport:
    cfg = request.config
    if cfg.eval is None:
        msg = "SamavConfig requires eval section"
        raise EvaluationError(msg)
    eval_cfg = cfg.eval
    return EvalAuditReport(
        dataset=request.dataset,
        candidate_mode=eval_cfg.candidate_mode,
        candidate_model=eval_cfg.candidate_model_name,
        reference_teacher_modes=eval_cfg.reference_teacher_modes,
        reference_classical_model=eval_cfg.reference_classical_model,
        is_synthetic=request.synthetic,
        n_subjects=inputs.n_subjects,
        n_windows=inputs.n_windows,
        n_bootstrap=eval_cfg.n_bootstrap,
        ci_level=eval_cfg.ci_level,
        primary_metric=eval_cfg.primary_metric,
        bootstrap_gating_targets=eval_cfg.bootstrap_gating_targets,
        gating_checkpoints=eval_cfg.gating_checkpoints,
        concordance_enabled=eval_cfg.concordance_enabled,
        concordance_metric=eval_cfg.concordance_metric,
        concordance_min_delta=eval_cfg.concordance_min_delta,
        concordance_gating_targets=eval_cfg.concordance_gating_targets,
        concordance_aggregation=eval_cfg.concordance_aggregation,
        concordance_require_ci_low_positive=eval_cfg.concordance_require_ci_low_positive,
        seed=cfg.seed,
        generated_at_utc=utc_now_iso(),
        git_sha=get_git_sha(),
        config_hash=hash_config(cfg),
        eval_config_hash=eval_cfg_hash,
        manifest_sha256=inputs.manifest_sha256,
        split_sha256_by_protocol=inputs.split_sha256_by_protocol,
        candidate_oof_sha256=inputs.candidate_oof_sha256,
        candidate_teacher_audit_sha256=inputs.candidate_audit_sha256,
        reference_teacher_oof_sha256_by_mode=inputs.reference_teacher_oof_sha256,
        reference_teacher_audit_sha256_by_mode=inputs.reference_teacher_audit_sha256,
        reference_classical_oof_sha256=inputs.baseline_oof_sha256,
        reference_classical_summary_sha256=inputs.baseline_summary_sha256,
        bootstrap_parquet_sha256=boot_sha,
        concordance_parquet_sha256=conc_sha,
        bootstrap_row_count=boot_count,
        concordance_row_count=conc_count,
        gate1_summary=gate1_summary,
        gate1_bootstrap_passed=boot_ok,
        gate1_concordance_passed=conc_ok,
        gate1_overall_passed=bool(boot_ok and conc_ok),
        cache_hit=False,
        elapsed_sec=elapsed_sec,
        dvc_status="skipped",
        mlflow_run_id=None,
        passed=False,
        errors=(),
        warnings=tuple(warnings),
    )


def _run_post_promotion_hooks(
    *,
    request: EvalPipelineRequest,
    eval_dir: Path,
    audit_path: Path,
    final_report: EvalAuditReport,
    bootstrap_rows: tuple[BootstrapComparisonResult, ...],
    concordance_rows: tuple[ConcordanceAuditResult, ...],
    dvc_timeout_seconds: int,
    tracking_backend: TrackingBackend | None,
) -> EvalAuditReport:
    if not request.skip_dvc and not request.synthetic:
        dvc_status: DvcStatus
        dvc_status, dvc_warn = check_dvc_status(
            eval_dir,
            timeout_seconds=dvc_timeout_seconds,
        )
        extra_warns = (
            (*final_report.warnings, dvc_warn) if dvc_warn is not None else final_report.warnings
        )
        final_report = final_report.model_copy(
            update={"dvc_status": dvc_status, "warnings": extra_warns}
        )
        atomic_write_json(audit_path, final_report)

    if not request.skip_cloud:
        run_id = _log_eval_to_mlflow(
            config=request.config,
            report=final_report,
            bootstrap_rows=bootstrap_rows,
            concordance_rows=concordance_rows,
            audit_path=audit_path,
            tracking_backend=tracking_backend,
        )
        if run_id is not None:
            final_report = final_report.model_copy(update={"mlflow_run_id": run_id})
            atomic_write_json(audit_path, final_report)
    return final_report


def run_eval_pipeline(
    request: EvalPipelineRequest,
    *,
    tracking_backend: TrackingBackend | None = None,
) -> EvalAuditReport:
    """Execute P1-S12 bootstrap CI & concordance evaluation under sibling lock with atomic swap."""
    cfg = request.config
    if cfg.dataset is None or cfg.splits is None or cfg.eval is None:
        msg = "SamavConfig requires dataset, splits, and eval sections"
        raise EvaluationError(msg)
    eval_cfg = cfg.eval
    dataset_cfg = cfg.dataset
    splits_cfg = cfg.splits

    ctx = resolve_eval_context(
        config=cfg,
        dataset=request.dataset,
        synthetic=request.synthetic,
        data_dir=request.data_dir,
        processed_dir=request.processed_dir,
        splits_dir=request.splits_dir,
        baselines_dir=request.baselines_dir,
        teacher_root=request.teacher_root,
        eval_dir=request.eval_dir,
    )
    check_eval_dir_hierarchy(ctx.eval_dir)
    lock_file = eval_lock_path(ctx.eval_dir, eval_cfg.candidate_mode)
    lock_warnings: list[str] = []
    start_time = time.perf_counter()

    with pipeline_lock(
        lock_file,
        timeout_seconds=splits_cfg.lock_timeout_seconds,
        stale_ttl_seconds=splits_cfg.stale_lock_ttl_seconds,
        warnings=lock_warnings,
        error_cls=EvaluationError,
    ):
        inputs = load_eval_inputs(
            ctx=ctx,
            dataset_cfg=dataset_cfg,
            splits_cfg=splits_cfg,
            eval_cfg=eval_cfg,
            strict_full=request.strict_full,
        )
        eval_cfg_hash = compute_eval_config_hash(eval_cfg)

        if not request.force and ctx.audit_path.is_file() and not ctx.audit_path.is_symlink():
            cached_res = evaluate_eval_dir(
                ctx=ctx,
                config=cfg,
                strict_full=request.strict_full,
                run_recomputation=False,
                check_dvc=False,
                preloaded_inputs=inputs,
            )
            if (
                cached_res.passed
                and cached_res.audit_report is not None
                and cached_res.audit_report.seed == cfg.seed
                and cached_res.audit_report.eval_config_hash == eval_cfg_hash
            ):
                return cached_res.audit_report.model_copy(
                    update={
                        "cache_hit": True,
                        "warnings": (*cached_res.audit_report.warnings, *lock_warnings),
                    }
                )

        run_warnings: list[str] = list(lock_warnings)
        boot_rows = compute_all_bootstrap_comparisons(
            inputs=inputs,
            eval_cfg=eval_cfg,
            seed=cfg.seed,
            warnings=run_warnings,
        )
        conc_rows, conc_outcome = compute_concordance_audit(
            inputs=inputs,
            manifest_path=ctx.manifest_path,
            max_manifest_bytes=dataset_cfg.max_manifest_bytes,
            eval_cfg=eval_cfg,
            seed=cfg.seed,
            warnings=run_warnings,
        )
        boot_ok, b_pass, b_tot, b_fail, min_ci = evaluate_gate1_bootstrap(
            rows=boot_rows,
            eval_cfg=eval_cfg,
        )
        gate1_summary = Gate1CheckSummary(
            bootstrap_checks_passed=b_pass,
            bootstrap_checks_total=b_tot,
            concordance_checks_passed=conc_outcome.checks_passed,
            concordance_checks_total=conc_outcome.checks_total,
            failed_bootstrap_slices=b_fail,
            failed_concordance_slices=conc_outcome.failed_slices,
            min_bootstrap_ci_low=min_ci,
            min_concordance_delta=conc_outcome.min_concordance_delta,
        )

        run_uuid = uuid.uuid4().hex[:12]
        ctx.eval_dir.parent.mkdir(parents=True, exist_ok=True)
        staged_boot = (
            ctx.eval_dir.parent
            / f".staging_{eval_cfg.candidate_mode}_{run_uuid}_{BOOTSTRAP_FILENAME}"
        )
        staged_conc = (
            ctx.eval_dir.parent
            / f".staging_{eval_cfg.candidate_mode}_{run_uuid}_{CONCORDANCE_FILENAME}"
        )
        backup_dir = ctx.eval_dir.parent / f".backup_{eval_cfg.candidate_mode}_{run_uuid}"

        try:
            boot_count = write_bootstrap_parquet(boot_rows, staged_boot)
            conc_count = write_concordance_parquet(conc_rows, staged_conc)
            boot_sha = compute_file_sha256(staged_boot)
            conc_sha = compute_file_sha256(staged_conc)
            elapsed_sec = max(time.perf_counter() - start_time, 1e-6)
            candidate_report = _build_audit_report(
                request=request,
                inputs=inputs,
                eval_cfg_hash=eval_cfg_hash,
                boot_sha=boot_sha,
                conc_sha=conc_sha,
                boot_count=boot_count,
                conc_count=conc_count,
                gate1_summary=gate1_summary,
                boot_ok=boot_ok,
                conc_ok=conc_outcome.passed,
                elapsed_sec=elapsed_sec,
                warnings=run_warnings,
            )
            staged_res = evaluate_eval_dir(
                ctx=ctx,
                config=cfg,
                strict_full=request.strict_full,
                run_recomputation=False,
                check_dvc=False,
                candidate_report=candidate_report,
                artifact_paths=EvalArtifactPaths(
                    bootstrap_path=staged_boot,
                    concordance_path=staged_conc,
                    audit_path=None,
                ),
                preloaded_inputs=inputs,
            )
            if not staged_res.passed:
                msg = f"Staged evaluation verification failed: {'; '.join(staged_res.errors)}"
                raise EvaluationError(msg)

            final_report = candidate_report.model_copy(update={"passed": True})
            _promote_with_rollback(
                eval_dir=ctx.eval_dir,
                staged_boot=staged_boot,
                staged_conc=staged_conc,
                backup_dir=backup_dir,
                report=final_report,
            )
        finally:
            for temp_file in (staged_boot, staged_conc):
                if temp_file.exists():
                    with contextlib.suppress(OSError):
                        temp_file.unlink()

        return _run_post_promotion_hooks(
            request=request,
            eval_dir=ctx.eval_dir,
            audit_path=ctx.audit_path,
            final_report=final_report,
            bootstrap_rows=boot_rows,
            concordance_rows=conc_rows,
            dvc_timeout_seconds=splits_cfg.dvc_status_timeout_seconds,
            tracking_backend=tracking_backend,
        )
