"""Pure-NumPy zero-shot cross-dataset transfer orchestrator & public API (P1-S15).

Layer isolation: zero imports from torch, safetensors, scipy, sklearn, pandas, or samav.teacher.
Zero-leakage guarantee: never reads target splits/<target>/ or target normalized/<target>/.
"""

import contextlib
import logging
import os
import shutil
import time
import uuid
from pathlib import Path
from typing import Final

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from numpy.typing import NDArray

from samav.compute.runtime import atomic_write_json, utc_now_iso
from samav.config.schema import EvalConfig, Modality, SamavConfig, TrackingConfig
from samav.data.verifier import check_dvc_status
from samav.errors import EvaluationError, SamavError
from samav.eval._io import write_concordance_parquet
from samav.eval._safetensors_infer import (
    GeluMode,
    expected_teacher_tensor_shapes,
    forward_teacher_numpy,
    read_verified_f32_safetensors,
    sigmoid_f64,
)
from samav.eval._transfer_io import (
    TRANSFER_BOOTSTRAP_ARROW_SCHEMA,
    TRANSFER_PREDICTIONS_ARROW_SCHEMA,
    LoadedTransferInputs,
    TransferArtifactPaths,
    TransferPipelineRequest,
    check_transfer_dir_hierarchy,
    compute_transfer_config_hash,
    load_transfer_inputs,
    resolve_transfer_paths,
    validate_dataset_pair,
    validate_safe_checkpoint_path,
    write_transfer_bootstrap_parquet,
    write_transfer_predictions_parquet,
)
from samav.eval._transfer_verifier import (
    IndexedPredictions,
    compute_transfer_bootstrap_and_concordance,
    evaluate_transfer_dir,
    evaluate_transfer_sub_verdicts,
)
from samav.eval.schemas import (
    EVAL_PROTOCOLS,
    EVAL_TARGETS,
    TEACHER_CHECKPOINTS,
    TEACHER_MODE_TO_MODEL_NAME,
    TRANSFER_AUDIT_FILENAME,
    TRANSFER_BOOTSTRAP_FILENAME,
    TRANSFER_CONCORDANCE_FILENAME,
    TRANSFER_PREDICTIONS_FILENAME,
    ConcordanceAuditResult,
    TransferAuditReport,
    TransferBootstrapResult,
    TransferDryRunPlan,
    TransferVerificationResult,
    transfer_lock_path,
)
from samav.splits.verifier import compute_file_sha256
from samav.tracking.mlflow_client import TrackedRunRequest, TrackingBackend, mlflow_run
from samav.utils.locking import pipeline_lock
from samav.utils.provenance import get_git_sha, hash_config

logger = logging.getLogger(__name__)

_PROTO_SHORT: Final[dict[str, str]] = {"loso": "loso", "lso": "lso", "bi_disjoint": "bi_disj"}
_CKPT_SHORT: Final[dict[str, str]] = {"vk": "vk", "final": "fin"}
_MODEL_SHORT: Final[dict[str, str]] = {
    "multimodal_teacher": "mm_t",
    "eeg_only_teacher": "eeg_t",
    "chance_baseline": "ch",
}
_TARGET_SHORT: Final[dict[str, str]] = {"valence": "v", "arousal": "a", "stress": "s"}

__all__ = [
    "TRANSFER_BOOTSTRAP_ARROW_SCHEMA",
    "TRANSFER_PREDICTIONS_ARROW_SCHEMA",
    "TransferArtifactPaths",
    "TransferPipelineRequest",
    "compute_transfer_config_hash",
    "plan_transfer_dry_run",
    "resolve_transfer_paths",
    "run_transfer_pipeline",
    "verify_transfer",
    "write_transfer_bootstrap_parquet",
    "write_transfer_predictions_parquet",
]


def _compute_transfer_predictions_table(
    *,
    inputs: LoadedTransferInputs,
    eval_cfg: EvalConfig,
) -> tuple[pa.Table, IndexedPredictions]:
    """Stream source folds in float64 and emit a canonically sorted Arrow table + index."""
    gelu_mode: GeluMode = "exact_erf" if inputs.trainer == "torch" else "tanh_approx"
    n_win = inputs.target_n_windows
    threshold = eval_cfg.transfer_pred_threshold
    indexed: IndexedPredictions = {}

    col_proto: list[pa.Array] = []
    col_model: list[pa.Array] = []
    col_ckpt: list[pa.Array] = []
    col_target: list[pa.Array] = []
    col_wid: list[pa.Array] = []
    col_subj: list[pa.Array] = []
    col_nfolds: list[pa.Array] = []
    col_ytrue: list[pa.Array] = []
    col_yprob: list[pa.Array] = []
    col_ypred: list[pa.Array] = []

    modes_sorted = sorted(inputs.evaluated_modes, key=lambda m: TEACHER_MODE_TO_MODEL_NAME[m])
    ckpts_sorted = sorted(TEACHER_CHECKPOINTS)
    targets_sorted = sorted(EVAL_TARGETS)
    protos_sorted = sorted(EVAL_PROTOCOLS)

    for proto in protos_sorted:
        for mode in modes_sorted:
            audit = inputs.source_teacher_audits[mode]
            model_name = TEACHER_MODE_TO_MODEL_NAME[mode]
            t_dir = inputs.source_teacher_dirs[mode]
            fold_recs = inputs.fold_records_by_mode_proto[(mode, proto)]
            n_folds = len(fold_recs)
            modality_dims = {m: inputs.modality_parity[m].embedding_dim for m in audit.modalities}
            exp_shapes = expected_teacher_tensor_shapes(
                audit.modalities,
                modality_dims,
                proj_dim=audit.proj_dim,
                latent_dim=audit.latent_dim,
            )

            for ckpt in ckpts_sorted:
                prob_sum = np.zeros((3, n_win), dtype=np.float64)
                for rec in fold_recs:
                    rel_path = (
                        rec.vk_checkpoint_rel_path
                        if ckpt == "vk"
                        else rec.final_checkpoint_rel_path
                    )
                    exp_sha = (
                        rec.vk_checkpoint_sha256 if ckpt == "vk" else rec.final_checkpoint_sha256
                    )
                    ckpt_path = validate_safe_checkpoint_path(t_dir, rel_path)
                    state = read_verified_f32_safetensors(
                        ckpt_path,
                        expected_sha256=exp_sha,
                        max_bytes=eval_cfg.transfer_max_checkpoint_bytes,
                        expected_shapes=exp_shapes,
                        trusted_root=t_dir,
                    )
                    fold_inputs: dict[Modality, NDArray[np.float32]] = {}
                    for mod in audit.modalities:
                        x32 = inputs.target_x_by_mod[mod]
                        if inputs.modality_parity[mod].apply_fold_local_zscore:
                            mean32, std32 = inputs.source_fold_stats_by_mod[mod][
                                (proto, rec.fold_id)
                            ]
                            z32 = (
                                (x32.astype(np.float64) - mean32.astype(np.float64))
                                / std32.astype(np.float64)
                            ).astype(np.float32)
                            if not bool(np.all(np.isfinite(z32))):
                                msg = (
                                    "Non-finite standardized target input for "
                                    f"{mod}/{proto}/fold_{rec.fold_id}"
                                )
                                raise EvaluationError(msg)
                            fold_inputs[mod] = z32
                        else:
                            fold_inputs[mod] = x32

                    logit_v, logit_a = forward_teacher_numpy(
                        fold_inputs, state, modalities=audit.modalities, gelu_mode=gelu_mode
                    )
                    p_val = sigmoid_f64(logit_v)
                    p_aro = sigmoid_f64(logit_a)
                    p_stress = np.clip((1.0 - p_val) * p_aro, 0.0, 1.0)
                    prob_sum[0] += p_val
                    prob_sum[1] += p_aro
                    prob_sum[2] += p_stress

                mean_probs = np.clip(prob_sum / float(n_folds), 0.0, 1.0)
                target_to_idx = {"valence": 0, "arousal": 1, "stress": 2}
                wid_arr = pa.array(inputs.target_window_ids, type=pa.int64())
                subj_arr = pa.array(inputs.target_subject_ids, type=pa.string())
                nf_arr = pa.array(np.full(n_win, n_folds, dtype=np.int64), type=pa.int64())
                for target in targets_sorted:
                    y_prob_vec = np.ascontiguousarray(
                        mean_probs[target_to_idx[target]], dtype=np.float64
                    )
                    y_pred_vec = (y_prob_vec >= threshold).astype(np.int64)
                    y_true_vec = inputs.target_labels_by_target[target]
                    indexed[(proto, model_name, ckpt, target)] = (
                        inputs.target_window_ids,
                        inputs.target_subject_ids,
                        y_true_vec,
                        y_prob_vec,
                        y_pred_vec,
                    )
                    col_proto.append(pa.array([proto] * n_win, type=pa.string()))
                    col_model.append(pa.array([model_name] * n_win, type=pa.string()))
                    col_ckpt.append(pa.array([ckpt] * n_win, type=pa.string()))
                    col_target.append(pa.array([target] * n_win, type=pa.string()))
                    col_wid.append(wid_arr)
                    col_subj.append(subj_arr)
                    col_nfolds.append(nf_arr)
                    col_ytrue.append(pa.array(y_true_vec, type=pa.int64()))
                    col_yprob.append(pa.array(y_prob_vec, type=pa.float64()))
                    col_ypred.append(pa.array(y_pred_vec, type=pa.int64()))

    table = pa.Table.from_arrays(
        [
            pa.concat_arrays(col_proto),
            pa.concat_arrays(col_model),
            pa.concat_arrays(col_ckpt),
            pa.concat_arrays(col_target),
            pa.concat_arrays(col_wid),
            pa.concat_arrays(col_subj),
            pa.concat_arrays(col_nfolds),
            pa.concat_arrays(col_ytrue),
            pa.concat_arrays(col_yprob),
            pa.concat_arrays(col_ypred),
        ],
        schema=TRANSFER_PREDICTIONS_ARROW_SCHEMA,
    )
    return table, indexed


def plan_transfer_dry_run(request: TransferPipelineRequest) -> TransferDryRunPlan:
    """Side-effect-free pre-flight validator returning a dedicated TransferDryRunPlan."""
    cfg = request.config
    if cfg.eval is None:
        msg = "SamavConfig.eval is required for transfer dry-run"
        raise EvaluationError(msg)
    eval_cfg = cfg.eval
    inputs = load_transfer_inputs(request)
    n_modes = len(inputs.evaluated_modes)
    n_pred = (
        len(EVAL_PROTOCOLS)
        * n_modes
        * len(TEACHER_CHECKPOINTS)
        * len(EVAL_TARGETS)
        * inputs.target_n_windows
    )
    n_pairs = n_modes + (1 if n_modes == 2 else 0)
    n_boot = (
        len(EVAL_PROTOCOLS)
        * len(TEACHER_CHECKPOINTS)
        * n_pairs
        * len(EVAL_TARGETS)
        * len(eval_cfg.reported_metrics)
    )
    n_conc = (
        len(EVAL_PROTOCOLS)
        * n_modes
        * len(TEACHER_CHECKPOINTS)
        * len(EVAL_TARGETS)
        * len(eval_cfg.concordance_reported_metrics)
        if eval_cfg.concordance_enabled
        else 0
    )
    return TransferDryRunPlan(
        source_dataset=inputs.source_dataset,
        target_dataset=inputs.target_dataset,
        evaluated_modes=inputs.evaluated_modes,
        trainer=inputs.trainer,
        modality_parity=inputs.modality_parity,
        is_synthetic=inputs.is_synthetic,
        target_n_subjects=inputs.target_n_subjects,
        target_n_windows=inputs.target_n_windows,
        source_folds_by_protocol={p: len(f) for p, f in inputs.source_folds_by_protocol.items()},
        n_bootstrap=eval_cfg.n_bootstrap,
        expected_prediction_rows=n_pred,
        expected_bootstrap_rows=n_boot,
        expected_concordance_rows=n_conc,
        source_data_dir=inputs.source_data_dir,
        target_data_dir=inputs.target_data_dir,
        transfer_dir=inputs.transfer_dir,
        warnings=inputs.warnings,
    )


def _promote_transfer_with_rollback(
    *,
    transfer_dir: Path,
    staged_pred: Path,
    staged_boot: Path,
    staged_conc: Path,
    backup_dir: Path,
    report: TransferAuditReport,
) -> None:
    check_transfer_dir_hierarchy(transfer_dir)
    transfer_dir.mkdir(parents=True, exist_ok=True)
    live_pred = transfer_dir / TRANSFER_PREDICTIONS_FILENAME
    live_boot = transfer_dir / TRANSFER_BOOTSTRAP_FILENAME
    live_conc = transfer_dir / TRANSFER_CONCORDANCE_FILENAME
    live_audit = transfer_dir / TRANSFER_AUDIT_FILENAME
    for target in (live_pred, live_boot, live_conc, live_audit):
        if target.is_symlink():
            msg = f"Refusing to overwrite symlink target: {target}"
            raise EvaluationError(msg)

    backup_dir.mkdir(parents=True, exist_ok=True)
    backed_up: list[tuple[Path, Path]] = []
    cleanup_backup = False
    try:
        for live_path in (live_audit, live_pred, live_boot, live_conc):
            if live_path.exists():
                bkp_path = backup_dir / live_path.name
                os.replace(live_path, bkp_path)
                backed_up.append((live_path, bkp_path))
        os.replace(staged_pred, live_pred)
        os.replace(staged_boot, live_boot)
        os.replace(staged_conc, live_conc)
        atomic_write_json(live_audit, report)
        cleanup_backup = True
    except Exception:
        for target in (live_audit, live_pred, live_boot, live_conc):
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
                "Transfer rollback incomplete for %s (%s); preserving %s",
                transfer_dir,
                "; ".join(rollback_failures),
                backup_dir,
            )
        else:
            cleanup_backup = True
        raise
    finally:
        if cleanup_backup and backup_dir.exists():
            shutil.rmtree(backup_dir, ignore_errors=True)


def _build_transfer_mlflow_metrics(
    *,
    report: TransferAuditReport,
    boot_rows: tuple[TransferBootstrapResult, ...],
    conc_rows: tuple[ConcordanceAuditResult, ...],
) -> dict[str, float]:
    metrics: dict[str, float] = {
        "xds.overall_passed": 1.0 if report.transfer_overall_passed else 0.0,
        "xds.vs_chance_passed": 1.0 if report.transfer_vs_chance_passed else 0.0,
        "xds.vs_eeg_passed": 1.0 if report.transfer_vs_eeg_only_passed else 0.0,
        "xds.conc_passed": 1.0 if report.transfer_concordance_passed else 0.0,
    }
    for br in boot_rows:
        if br.metric != report.primary_metric:
            continue
        p = (
            f"xb.{_PROTO_SHORT[br.source_protocol]}.{_CKPT_SHORT[br.checkpoint_type]}."
            f"{_MODEL_SHORT[br.candidate_model]}.{_MODEL_SHORT[br.reference_model]}."
            f"{_TARGET_SHORT[br.target]}"
        )
        metrics[f"{p}.score"] = float(br.candidate_score)
        metrics[f"{p}.delta"] = float(br.delta_obs)
        metrics[f"{p}.ci_low"] = float(br.ci_low)
    for cr in conc_rows:
        if cr.metric != report.concordance_metric:
            continue
        p = (
            f"xc.{_PROTO_SHORT[cr.protocol]}.{_CKPT_SHORT[cr.checkpoint_type]}."
            f"{_MODEL_SHORT[cr.model_name]}.{_TARGET_SHORT[cr.target]}"
        )
        metrics[f"{p}.delta"] = float(cr.delta_concordance)
        metrics[f"{p}.ci_low"] = float(cr.ci_low)
    return metrics


def _log_transfer_to_mlflow(
    *,
    config: SamavConfig,
    report: TransferAuditReport,
    boot_rows: tuple[TransferBootstrapResult, ...],
    conc_rows: tuple[ConcordanceAuditResult, ...],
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
    run_name = f"transfer-{report.source_dataset}-to-{report.target_dataset}"
    tags = {
        "story": "P1-S15",
        "source_dataset": report.source_dataset,
        "target_dataset": report.target_dataset,
        "trainer": report.trainer,
        "synthetic": str(report.is_synthetic).lower(),
        "transfer_overall": "pass" if report.transfer_overall_passed else "fail",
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
                _build_transfer_mlflow_metrics(
                    report=report, boot_rows=boot_rows, conc_rows=conc_rows
                )
            )
            handle.log_artifact(audit_path, artifact_path="transfer")
            return handle.summary.run_id
    except SamavError as exc:
        logger.warning("MLflow tracking skipped/failed for %s: %s", run_name, exc)
        return None


def run_transfer_pipeline(
    request: TransferPipelineRequest,
    *,
    tracking_backend: TrackingBackend | None = None,
) -> TransferAuditReport:
    """Execute zero-shot cross-dataset transfer under sibling lock with atomic staging/swap."""
    cfg = request.config
    if cfg.eval is None or cfg.splits is None:
        msg = "SamavConfig requires eval and splits sections"
        raise EvaluationError(msg)
    eval_cfg = cfg.eval
    splits_cfg = cfg.splits
    validate_dataset_pair(request.source_dataset, request.target_dataset)
    _, _, transfer_dir = resolve_transfer_paths(
        config=cfg,
        source_dataset=request.source_dataset,
        target_dataset=request.target_dataset,
        synthetic=request.synthetic,
        data_dir=request.data_dir,
        source_data_dir=request.source_data_dir,
        target_data_dir=request.target_data_dir,
        transfer_dir=request.transfer_dir,
    )
    check_transfer_dir_hierarchy(transfer_dir)
    lock_file = transfer_lock_path(transfer_dir, request.source_dataset, request.target_dataset)
    lock_warnings: list[str] = []
    start_time = time.perf_counter()

    with pipeline_lock(
        lock_file,
        timeout_seconds=splits_cfg.lock_timeout_seconds,
        stale_ttl_seconds=splits_cfg.stale_lock_ttl_seconds,
        warnings=lock_warnings,
        error_cls=EvaluationError,
    ):
        inputs = load_transfer_inputs(request)
        t_cfg_hash = compute_transfer_config_hash(
            eval_cfg=eval_cfg,
            seed=cfg.seed,
            source_dataset=inputs.source_dataset,
            target_dataset=inputs.target_dataset,
            evaluated_modes=inputs.evaluated_modes,
            trainer=inputs.trainer,
            source_folds_by_protocol=inputs.source_folds_by_protocol,
        )
        live_audit = transfer_dir / TRANSFER_AUDIT_FILENAME
        if not request.force and live_audit.is_file() and not live_audit.is_symlink():
            cached = evaluate_transfer_dir(
                request=request,
                inputs=inputs,
                run_recomputation=False,
                check_dvc=False,
            )
            if (
                cached.passed
                and cached.audit_report is not None
                and cached.audit_report.transfer_config_hash == t_cfg_hash
                and cached.audit_report.source_teacher_audit_sha256_by_mode
                == inputs.source_teacher_audit_sha256_by_mode
                and cached.audit_report.target_manifest_sha256 == inputs.target_manifest_sha256
                and cached.audit_report.target_embedding_audit_sha256_by_modality
                == inputs.target_embedding_audit_sha256_by_modality
                and cached.audit_report.evaluated_modes == inputs.evaluated_modes
            ):
                return cached.audit_report.model_copy(
                    update={
                        "cache_hit": True,
                        "warnings": (*cached.audit_report.warnings, *lock_warnings),
                    }
                )

        run_warnings: list[str] = [*inputs.warnings, *lock_warnings]
        pred_table, indexed = _compute_transfer_predictions_table(inputs=inputs, eval_cfg=eval_cfg)
        boot_rows, conc_rows, conc_manifest = compute_transfer_bootstrap_and_concordance(
            indexed=indexed,
            evaluated_modes=inputs.evaluated_modes,
            manifest_path=inputs.target_manifest_path,
            max_manifest_bytes=inputs.max_manifest_bytes,
            eval_cfg=eval_cfg,
            seed=cfg.seed,
            target_subjects_map=inputs.target_subjects_map,
            target_labels_maps=inputs.target_labels_maps,
            warnings=run_warnings,
        )
        gate_summary, vs_chance_ok, vs_eeg_ok, conc_ok, overall_ok = evaluate_transfer_sub_verdicts(
            boot_rows=boot_rows,
            conc_rows=conc_rows,
            indexed=indexed,
            evaluated_modes=inputs.evaluated_modes,
            eval_cfg=eval_cfg,
            seed=cfg.seed,
            conc_manifest=conc_manifest,
        )

        run_uuid = uuid.uuid4().hex[:12]
        transfer_dir.parent.mkdir(parents=True, exist_ok=True)
        staged_pred = transfer_dir.parent / f".staging_{run_uuid}_{TRANSFER_PREDICTIONS_FILENAME}"
        staged_boot = transfer_dir.parent / f".staging_{run_uuid}_{TRANSFER_BOOTSTRAP_FILENAME}"
        staged_conc = transfer_dir.parent / f".staging_{run_uuid}_{TRANSFER_CONCORDANCE_FILENAME}"
        backup_dir = transfer_dir.parent / f".backup_{run_uuid}"
        try:
            pq.write_table(pred_table, staged_pred, compression="zstd")
            pred_count = int(pred_table.num_rows)
            boot_count = write_transfer_bootstrap_parquet(boot_rows, staged_boot)
            conc_count = write_concordance_parquet(conc_rows, staged_conc)
            pred_sha = compute_file_sha256(staged_pred)
            boot_sha = compute_file_sha256(staged_boot)
            conc_sha = compute_file_sha256(staged_conc)
            elapsed_sec = max(time.perf_counter() - start_time, 1e-6)
            candidate_report = TransferAuditReport(
                source_dataset=inputs.source_dataset,
                target_dataset=inputs.target_dataset,
                evaluated_modes=inputs.evaluated_modes,
                trainer=inputs.trainer,
                modality_parity=inputs.modality_parity,
                is_synthetic=inputs.is_synthetic,
                target_n_subjects=inputs.target_n_subjects,
                target_n_windows=inputs.target_n_windows,
                target_dataset_caveats=eval_cfg.transfer_target_caveats,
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
                transfer_pred_threshold=eval_cfg.transfer_pred_threshold,
                transfer_require_vs_eeg_only=eval_cfg.transfer_require_vs_eeg_only,
                transfer_require_concordance=eval_cfg.transfer_require_concordance,
                seed=cfg.seed,
                generated_at_utc=utc_now_iso(),
                git_sha=get_git_sha(),
                config_hash=hash_config(cfg),
                transfer_config_hash=t_cfg_hash,
                source_manifest_sha256=inputs.source_manifest_sha256,
                target_manifest_sha256=inputs.target_manifest_sha256,
                source_teacher_audit_sha256_by_mode=inputs.source_teacher_audit_sha256_by_mode,
                target_embedding_audit_sha256_by_modality=inputs.target_embedding_audit_sha256_by_modality,
                predictions_parquet_sha256=pred_sha,
                bootstrap_parquet_sha256=boot_sha,
                concordance_parquet_sha256=conc_sha,
                predictions_row_count=pred_count,
                bootstrap_row_count=boot_count,
                concordance_row_count=conc_count,
                gate_summary=gate_summary,
                transfer_vs_chance_passed=vs_chance_ok,
                transfer_vs_eeg_only_passed=vs_eeg_ok,
                transfer_concordance_passed=conc_ok,
                transfer_overall_passed=overall_ok,
                cache_hit=False,
                elapsed_sec=elapsed_sec,
                dvc_status="skipped",
                mlflow_run_id=None,
                passed=False,
                errors=(),
                warnings=tuple(run_warnings),
            )
            staged_res = evaluate_transfer_dir(
                request=request,
                inputs=inputs,
                candidate_report=candidate_report,
                artifact_paths=TransferArtifactPaths(
                    predictions_path=staged_pred,
                    bootstrap_path=staged_boot,
                    concordance_path=staged_conc,
                    audit_path=None,
                ),
                run_recomputation=False,
                check_dvc=False,
            )
            if not staged_res.passed:
                msg = f"Staged transfer verification failed: {'; '.join(staged_res.errors)}"
                raise EvaluationError(msg)

            final_report = candidate_report.model_copy(update={"passed": True})
            _promote_transfer_with_rollback(
                transfer_dir=transfer_dir,
                staged_pred=staged_pred,
                staged_boot=staged_boot,
                staged_conc=staged_conc,
                backup_dir=backup_dir,
                report=final_report,
            )
        finally:
            for tmp_file in (staged_pred, staged_boot, staged_conc):
                if tmp_file.exists():
                    with contextlib.suppress(OSError):
                        tmp_file.unlink()

        if not request.skip_dvc and not request.synthetic:
            dvc_status, dvc_warn = check_dvc_status(
                transfer_dir, timeout_seconds=splits_cfg.dvc_status_timeout_seconds
            )
            extra_w = (*final_report.warnings, dvc_warn) if dvc_warn else final_report.warnings
            final_report = final_report.model_copy(
                update={"dvc_status": dvc_status, "warnings": extra_w}
            )
            atomic_write_json(live_audit, final_report)

        if not request.skip_cloud and not request.synthetic:
            run_id = _log_transfer_to_mlflow(
                config=cfg,
                report=final_report,
                boot_rows=boot_rows,
                conc_rows=conc_rows,
                audit_path=live_audit,
                tracking_backend=tracking_backend,
            )
            if run_id is not None:
                final_report = final_report.model_copy(update={"mlflow_run_id": run_id})
                atomic_write_json(live_audit, final_report)
        return final_report


def verify_transfer(
    request: TransferPipelineRequest,
    *,
    check_dvc: bool = True,
) -> TransferVerificationResult:
    """Read-only 4-gate verification of persisted zero-shot transfer artifacts."""
    return evaluate_transfer_dir(
        request=request,
        run_recomputation=True,
        check_dvc=check_dvc,
    )
