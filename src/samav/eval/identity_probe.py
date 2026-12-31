"""Pure-NumPy trial-disjoint L2-Ridge subject-identity linear probe audit (P1-S16).

Layer isolation: zero imports from torch, safetensors, scipy, sklearn, pandas, or samav.teacher.
"""

import contextlib
import logging
import os
import shutil
import time
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Final

from samav.compute.runtime import atomic_write_json, utc_now_iso
from samav.config.schema import EvalConfig, SamavConfig, SplitProtocol, TrackingConfig
from samav.data.verifier import check_dvc_status
from samav.errors import EvaluationError, SamavError
from samav.eval._identity_probe_io import (
    PER_SUBJECT_RECALL_ARROW_SCHEMA,
    PROBE_METRICS_ARROW_SCHEMA,
    IdentityProbeArtifactPaths,
    IdentityProbePaths,
    IdentityProbeRequest,
    LoadedIdentityProbeInputs,
    TrialDisjointFoldPlan,
    _extract_embedding_matrix,
    build_trial_disjoint_folds,
    check_probe_dir_hierarchy,
    compute_probe_config_hash,
    load_identity_probe_inputs,
    resolve_identity_probe_modes,
    resolve_identity_probe_paths,
    write_per_subject_recall_parquet,
    write_probe_metrics_parquet,
)
from samav.eval._identity_probe_verifier import (
    RidgeProbeOutput,
    compute_all_probe_rows,
    evaluate_gating_rollup,
    evaluate_identity_probe_dir,
    run_ridge_linear_probe,
)
from samav.eval.schemas import (
    EVAL_PROTOCOLS,
    IDENTITY_PROBE_AUDIT_FILENAME,
    PER_SUBJECT_RECALL_FILENAME,
    PROBE_METRICS_FILENAME,
    TEACHER_CHECKPOINTS,
    IdentityProbeAuditReport,
    IdentityProbeDryRunPlan,
    IdentityProbeMetricRow,
    IdentityProbeSummary,
    IdentityProbeVerificationResult,
    identity_probe_lock_path,
)
from samav.splits.verifier import compute_file_sha256
from samav.tracking.mlflow_client import TrackedRunRequest, TrackingBackend, mlflow_run
from samav.utils.locking import pipeline_lock
from samav.utils.provenance import get_git_sha, hash_config

logger = logging.getLogger(__name__)

_PROTO_SHORT: Final[dict[str, str]] = {"loso": "loso", "lso": "lso", "bi_disjoint": "bi_disj"}
_MODE_SHORT: Final[dict[str, str]] = {
    "eeg_only": "eeg",
    "multimodal": "mm",
    "full_multimodal": "fmm",
}
_CKPT_SHORT: Final[dict[str, str]] = {"vk": "vk", "final": "fin"}

# Re-exported aliases for backwards compatibility with callers and tests.
_evaluate_gating_rollup = evaluate_gating_rollup
_load_identity_probe_inputs = load_identity_probe_inputs

__all__ = [
    "PER_SUBJECT_RECALL_ARROW_SCHEMA",
    "PROBE_METRICS_ARROW_SCHEMA",
    "IdentityProbeArtifactPaths",
    "IdentityProbePaths",
    "IdentityProbeRequest",
    "LoadedIdentityProbeInputs",
    "RidgeProbeOutput",
    "TrialDisjointFoldPlan",
    "_extract_embedding_matrix",
    "build_trial_disjoint_folds",
    "compute_probe_config_hash",
    "evaluate_identity_probe_dir",
    "plan_identity_probe_dry_run",
    "resolve_identity_probe_modes",
    "resolve_identity_probe_paths",
    "run_identity_probe_pipeline",
    "run_ridge_linear_probe",
    "verify_identity_probe",
    "write_per_subject_recall_parquet",
    "write_probe_metrics_parquet",
]


def plan_identity_probe_dry_run(request: IdentityProbeRequest) -> IdentityProbeDryRunPlan:
    """Validate upstream artifacts and return a side-effect-free identity-probe dry-run plan."""
    cfg = request.config
    if cfg.eval is None:
        msg = "SamavConfig requires eval section"
        raise EvaluationError(msg)
    eval_cfg = cfg.eval
    inputs = load_identity_probe_inputs(request)
    n_stage1 = len(inputs.raw_features_by_mod)
    n_stage2 = len(inputs.centered_features_by_mod)
    n_stage3 = len(inputs.evaluated_modes) * len(TEACHER_CHECKPOINTS)
    slices_per_proto = n_stage1 + n_stage2 + n_stage3
    expected_metrics_rows = len(EVAL_PROTOCOLS) * slices_per_proto
    expected_recall_rows = sum(
        slices_per_proto * len(inputs.fold_plans_by_protocol[p].eligible_subjects)
        for p in EVAL_PROTOCOLS
    )
    return IdentityProbeDryRunPlan(
        dataset=inputs.dataset,
        evaluated_modes=inputs.evaluated_modes,
        gating_modes=inputs.gating_modes,
        trainer=inputs.trainer,
        is_synthetic=inputs.is_synthetic,
        modality_provenance=inputs.modality_provenance,
        probe_n_folds=eval_cfg.probe_n_folds,
        probe_ridge_alpha=eval_cfg.probe_ridge_alpha,
        probe_gating_protocols=eval_cfg.probe_gating_protocols,
        eligible_subjects_by_protocol={
            p: len(inputs.fold_plans_by_protocol[p].eligible_subjects) for p in EVAL_PROTOCOLS
        },
        eligible_windows_by_protocol={
            p: len(inputs.fold_plans_by_protocol[p].window_ids) for p in EVAL_PROTOCOLS
        },
        effective_folds_by_protocol={
            p: inputs.fold_plans_by_protocol[p].effective_n_folds for p in EVAL_PROTOCOLS
        },
        skipped_low_trial_subjects_by_protocol={
            p: inputs.fold_plans_by_protocol[p].skipped_low_trial_subjects for p in EVAL_PROTOCOLS
        },
        expected_metrics_rows=expected_metrics_rows,
        expected_recall_rows=expected_recall_rows,
        processed_dir=inputs.paths.processed_dir,
        splits_dir=inputs.paths.splits_dir,
        teacher_root=inputs.paths.teacher_root,
        probe_dir=inputs.paths.probe_dir,
        manifest_sha256=inputs.manifest_sha256,
        warnings=inputs.warnings,
    )


def _promote_identity_probe_with_rollback(
    *,
    probe_dir: Path,
    staged_metrics: Path,
    staged_recall: Path,
    backup_dir: Path,
    report: IdentityProbeAuditReport,
) -> None:
    check_probe_dir_hierarchy(probe_dir)
    probe_dir.mkdir(parents=True, exist_ok=True)
    live_metrics = probe_dir / PROBE_METRICS_FILENAME
    live_recall = probe_dir / PER_SUBJECT_RECALL_FILENAME
    live_audit = probe_dir / IDENTITY_PROBE_AUDIT_FILENAME
    for target in (live_metrics, live_recall, live_audit):
        if target.is_symlink():
            msg = f"Refusing to overwrite symlink target: {target}"
            raise EvaluationError(msg)

    backup_dir.mkdir(parents=True, exist_ok=True)
    backed_up: list[tuple[Path, Path]] = []
    cleanup_backup = False
    try:
        for live_path in (live_audit, live_metrics, live_recall):
            if live_path.exists():
                bkp_path = backup_dir / live_path.name
                os.replace(live_path, bkp_path)
                backed_up.append((live_path, bkp_path))
        os.replace(staged_metrics, live_metrics)
        os.replace(staged_recall, live_recall)
        atomic_write_json(live_audit, report)
        cleanup_backup = True
    except Exception:
        for target in (live_audit, live_metrics, live_recall):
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
            except OSError as exc:
                rollback_failures.append(f"{live_path.name}: {exc}")
        if rollback_failures:
            logger.error(
                "Identity probe rollback incomplete for %s (%s); preserving %s",
                probe_dir,
                "; ".join(rollback_failures),
                backup_dir,
            )
        else:
            cleanup_backup = True
        raise
    finally:
        if cleanup_backup and backup_dir.exists():
            shutil.rmtree(backup_dir, ignore_errors=True)


def _build_identity_probe_mlflow_metrics(
    *,
    report: IdentityProbeAuditReport,
    metric_rows: Sequence[IdentityProbeMetricRow],
) -> dict[str, float]:
    metrics: dict[str, float] = {
        "idp.overall_passed": 1.0 if report.identity_probe_overall_passed else 0.0,
        "idp.suppression_passed": 1.0 if report.suppression_vs_raw_passed else 0.0,
        "idp.below_cap_passed": 1.0 if report.latent_id_below_cap_passed else 0.0,
    }
    for row in metric_rows:
        ps = _PROTO_SHORT[row.protocol]
        if row.stage == "raw" and row.representation == "raw_eeg":
            metrics[f"idp.{ps}.raw_eeg.bal_acc"] = float(row.balanced_acc)
        elif row.stage == "normalized" and row.representation == "norm_eeg":
            metrics[f"idp.{ps}.norm_eeg.bal_acc"] = float(row.balanced_acc)
        elif row.stage == "teacher_latent":
            ms = _MODE_SHORT[row.representation]
            cs = _CKPT_SHORT[row.checkpoint_type]
            metrics[f"idp.{ps}.{ms}.{cs}.bal_acc"] = float(row.balanced_acc)
            metrics[f"idp.{ps}.{ms}.{cs}.supp"] = float(row.suppression_vs_raw_eeg)
    return metrics


def _log_identity_probe_to_mlflow(
    *,
    config: SamavConfig,
    report: IdentityProbeAuditReport,
    metric_rows: Sequence[IdentityProbeMetricRow],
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
    run_name = f"idprobe-{report.dataset}"
    tags = {
        "story": "P1-S16",
        "dataset": report.dataset,
        "synthetic": str(report.is_synthetic).lower(),
        "idprobe_overall": "pass" if report.identity_probe_overall_passed else "fail",
    }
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
            handle.log_metrics(
                _build_identity_probe_mlflow_metrics(report=report, metric_rows=metric_rows)
            )
            handle.log_artifact(audit_path, artifact_path="identity_probe")
            return handle.summary.run_id
    except SamavError as exc:
        logger.warning("MLflow tracking skipped/failed for %s: %s", run_name, exc)
        return None


def _build_audit_report(
    *,
    cfg: SamavConfig,
    eval_cfg: EvalConfig,
    inputs: LoadedIdentityProbeInputs,
    p_cfg_hash: str,
    min_folds: dict[SplitProtocol, int],
    med_folds: dict[SplitProtocol, float],
    m_sha: str,
    r_sha: str,
    m_count: int,
    r_count: int,
    summary: IdentityProbeSummary,
    supp_ok: bool,
    cap_ok: bool,
    overall_ok: bool,
    elapsed_sec: float,
    warnings: tuple[str, ...],
) -> IdentityProbeAuditReport:
    return IdentityProbeAuditReport(
        dataset=inputs.dataset,
        evaluated_modes=inputs.evaluated_modes,
        gating_modes=inputs.gating_modes,
        trainer=inputs.trainer,
        is_synthetic=inputs.is_synthetic,
        modality_provenance=inputs.modality_provenance,
        probe_n_folds=eval_cfg.probe_n_folds,
        probe_ridge_alpha=eval_cfg.probe_ridge_alpha,
        probe_zscore_eps=eval_cfg.probe_zscore_eps,
        probe_min_suppression_delta=eval_cfg.probe_min_suppression_delta,
        probe_max_latent_balanced_acc=eval_cfg.probe_max_latent_balanced_acc,
        probe_gating_protocols=eval_cfg.probe_gating_protocols,
        probe_require_below_cap=eval_cfg.probe_require_below_cap,
        gating_checkpoints=eval_cfg.gating_checkpoints,
        seed=cfg.seed,
        eligible_subjects_by_protocol={
            p: len(inputs.fold_plans_by_protocol[p].eligible_subjects) for p in EVAL_PROTOCOLS
        },
        eligible_windows_by_protocol={
            p: len(inputs.fold_plans_by_protocol[p].window_ids) for p in EVAL_PROTOCOLS
        },
        effective_folds_by_protocol={
            p: inputs.fold_plans_by_protocol[p].effective_n_folds for p in EVAL_PROTOCOLS
        },
        skipped_low_trial_subjects_by_protocol={
            p: inputs.fold_plans_by_protocol[p].skipped_low_trial_subjects for p in EVAL_PROTOCOLS
        },
        min_distinct_teacher_folds_by_protocol=min_folds,
        median_distinct_teacher_folds_by_protocol=med_folds,
        generated_at_utc=utc_now_iso(),
        git_sha=get_git_sha(),
        config_hash=hash_config(cfg),
        probe_config_hash=p_cfg_hash,
        manifest_sha256=inputs.manifest_sha256,
        split_sha256_by_protocol=inputs.split_sha256_by_protocol,
        teacher_audit_sha256_by_mode=inputs.teacher_audit_sha256_by_mode,
        teacher_latents_sha256_by_mode=inputs.teacher_latents_sha256_by_mode,
        probe_metrics_sha256=m_sha,
        per_subject_recall_sha256=r_sha,
        probe_metrics_row_count=m_count,
        per_subject_recall_row_count=r_count,
        summary=summary,
        suppression_vs_raw_passed=supp_ok,
        latent_id_below_cap_passed=cap_ok,
        identity_probe_overall_passed=overall_ok,
        cache_hit=False,
        elapsed_sec=elapsed_sec,
        dvc_status="skipped",
        mlflow_run_id=None,
        passed=False,
        errors=(),
        warnings=warnings,
    )


def _try_cache_hit(
    *,
    request: IdentityProbeRequest,
    inputs: LoadedIdentityProbeInputs,
    live_audit: Path,
    p_cfg_hash: str,
    lock_warnings: list[str],
) -> IdentityProbeAuditReport | None:
    if request.force or not live_audit.is_file() or live_audit.is_symlink():
        return None
    cached = evaluate_identity_probe_dir(
        request=request,
        inputs=inputs,
        run_recomputation=False,
        check_dvc=False,
    )
    if (
        cached.passed
        and cached.audit_report is not None
        and cached.audit_report.probe_config_hash == p_cfg_hash
        and cached.audit_report.trainer == inputs.trainer
        and cached.audit_report.evaluated_modes == inputs.evaluated_modes
        and cached.audit_report.manifest_sha256 == inputs.manifest_sha256
        and cached.audit_report.split_sha256_by_protocol == inputs.split_sha256_by_protocol
        and cached.audit_report.teacher_audit_sha256_by_mode == inputs.teacher_audit_sha256_by_mode
        and cached.audit_report.teacher_latents_sha256_by_mode
        == inputs.teacher_latents_sha256_by_mode
        and cached.audit_report.modality_provenance == inputs.modality_provenance
    ):
        return cached.audit_report.model_copy(
            update={
                "cache_hit": True,
                "warnings": (*cached.audit_report.warnings, *lock_warnings),
            }
        )
    return None


def run_identity_probe_pipeline(
    request: IdentityProbeRequest,
    *,
    tracking_backend: TrackingBackend | None = None,
) -> IdentityProbeAuditReport:
    """Execute trial-disjoint subject-identity probe audit under sibling lock & atomic swap."""
    cfg = request.config
    if cfg.eval is None or cfg.splits is None:
        msg = "SamavConfig requires eval and splits sections"
        raise EvaluationError(msg)
    eval_cfg = cfg.eval
    splits_cfg = cfg.splits
    paths = resolve_identity_probe_paths(
        config=cfg,
        dataset=request.dataset,
        synthetic=request.synthetic,
        data_dir=request.data_dir,
        probe_dir=request.probe_dir,
    )
    check_probe_dir_hierarchy(paths.probe_dir)
    lock_file = identity_probe_lock_path(paths.probe_dir, request.dataset)
    lock_warnings: list[str] = []
    start_time = time.perf_counter()

    with pipeline_lock(
        lock_file,
        timeout_seconds=splits_cfg.lock_timeout_seconds,
        stale_ttl_seconds=splits_cfg.stale_lock_ttl_seconds,
        warnings=lock_warnings,
        error_cls=EvaluationError,
    ):
        inputs = load_identity_probe_inputs(request)
        p_cfg_hash = compute_probe_config_hash(
            eval_cfg=eval_cfg,
            seed=cfg.seed,
            dataset=inputs.dataset,
            evaluated_modes=inputs.evaluated_modes,
            trainer=inputs.trainer,
        )
        live_audit = paths.probe_dir / IDENTITY_PROBE_AUDIT_FILENAME
        cached_report = _try_cache_hit(
            request=request,
            inputs=inputs,
            live_audit=live_audit,
            p_cfg_hash=p_cfg_hash,
            lock_warnings=lock_warnings,
        )
        if cached_report is not None:
            return cached_report

        metric_rows, recall_rows, min_folds, med_folds, probe_warnings = compute_all_probe_rows(
            inputs=inputs,
            eval_cfg=eval_cfg,
        )
        summary, supp_ok, cap_ok, overall_ok = evaluate_gating_rollup(
            metric_rows=metric_rows,
            gating_modes=inputs.gating_modes,
            eval_cfg=eval_cfg,
        )
        all_warnings = (*inputs.warnings, *probe_warnings, *lock_warnings)

        run_uuid = uuid.uuid4().hex[:12]
        paths.probe_dir.parent.mkdir(parents=True, exist_ok=True)
        staged_metrics = paths.probe_dir.parent / f".staging_{run_uuid}_{PROBE_METRICS_FILENAME}"
        staged_recall = (
            paths.probe_dir.parent / f".staging_{run_uuid}_{PER_SUBJECT_RECALL_FILENAME}"
        )
        backup_dir = paths.probe_dir.parent / f".backup_{run_uuid}"
        try:
            m_count = write_probe_metrics_parquet(metric_rows, staged_metrics)
            r_count = write_per_subject_recall_parquet(recall_rows, staged_recall)
            m_sha = compute_file_sha256(staged_metrics)
            r_sha = compute_file_sha256(staged_recall)
            candidate_report = _build_audit_report(
                cfg=cfg,
                eval_cfg=eval_cfg,
                inputs=inputs,
                p_cfg_hash=p_cfg_hash,
                min_folds=min_folds,
                med_folds=med_folds,
                m_sha=m_sha,
                r_sha=r_sha,
                m_count=m_count,
                r_count=r_count,
                summary=summary,
                supp_ok=supp_ok,
                cap_ok=cap_ok,
                overall_ok=overall_ok,
                elapsed_sec=max(time.perf_counter() - start_time, 1e-6),
                warnings=all_warnings,
            )
            staged_res = evaluate_identity_probe_dir(
                request=request,
                inputs=inputs,
                candidate_report=candidate_report,
                artifact_paths=IdentityProbeArtifactPaths(
                    metrics_path=staged_metrics,
                    recall_path=staged_recall,
                    audit_path=None,
                ),
                run_recomputation=False,
                check_dvc=False,
            )
            if not staged_res.passed:
                msg = f"Staged identity probe verification failed: {'; '.join(staged_res.errors)}"
                raise EvaluationError(msg)

            final_report = candidate_report.model_copy(update={"passed": True})
            _promote_identity_probe_with_rollback(
                probe_dir=paths.probe_dir,
                staged_metrics=staged_metrics,
                staged_recall=staged_recall,
                backup_dir=backup_dir,
                report=final_report,
            )
        finally:
            for tmp_file in (staged_metrics, staged_recall):
                if tmp_file.exists():
                    with contextlib.suppress(OSError):
                        tmp_file.unlink()

        if not request.skip_dvc and not request.synthetic:
            dvc_status, dvc_warn = check_dvc_status(
                paths.probe_dir, timeout_seconds=splits_cfg.dvc_status_timeout_seconds
            )
            extra_w = (*final_report.warnings, dvc_warn) if dvc_warn else final_report.warnings
            final_report = final_report.model_copy(
                update={"dvc_status": dvc_status, "warnings": extra_w}
            )
            atomic_write_json(live_audit, final_report)

        if not request.skip_cloud and not request.synthetic:
            run_id = _log_identity_probe_to_mlflow(
                config=cfg,
                report=final_report,
                metric_rows=metric_rows,
                audit_path=live_audit,
                tracking_backend=tracking_backend,
            )
            if run_id is not None:
                final_report = final_report.model_copy(update={"mlflow_run_id": run_id})
                atomic_write_json(live_audit, final_report)
        return final_report


def verify_identity_probe(
    request: IdentityProbeRequest,
    *,
    check_dvc: bool = True,
) -> IdentityProbeVerificationResult:
    """Read-only 4-gate verification of persisted identity-probe audit artifacts."""
    return evaluate_identity_probe_dir(
        request=request,
        run_recomputation=True,
        check_dvc=check_dvc,
    )
