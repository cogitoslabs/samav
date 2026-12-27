"""Lock-guarded, staleness-proof teacher training orchestrator with atomic swap & RunBundle."""

import contextlib
import importlib
import logging
import os
import shutil
import time
import uuid
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Final

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import BaseModel, ConfigDict, Field

from samav.compute.base import RunBundle
from samav.compute.runtime import (
    atomic_write_json,
    probe_hardware_telemetry,
    utc_now_iso,
)
from samav.compute.sync import write_run_bundle
from samav.config.schema import (
    SAFE_IDENTIFIER_PATTERN,
    CheckpointType,
    ComputeBackendName,
    DatasetConfig,
    EncoderName,
    Modality,
    NormalizationConfig,
    SamavConfig,
    SplitProtocol,
    SplitsConfig,
    StrictPath,
    TeacherConfig,
    TeacherTrainerName,
)
from samav.data.schemas import DvcStatus
from samav.data.verifier import check_dvc_status
from samav.embeddings.verifier import compute_file_sha256
from samav.errors import SamavError, TeacherError
from samav.teacher._metrics import (
    FoldEpochMetrics,
    FoldTrainOutcome,
    compute_binary_classification_metrics,
    compute_latent_median_dim_std,
)
from samav.teacher._safetensors_io import expected_param_count
from samav.teacher.data_loader import (
    FoldMatrices,
    LoadedTeacherInputs,
    assemble_fold_matrices,
    load_teacher_inputs,
    resolve_encoders_for_mode,
    resolve_teacher_dirs,
)
from samav.teacher.schemas import (
    CHECKPOINT_TYPES,
    CHECKPOINTS_DIRNAME,
    HISTORY_FILENAME,
    LATENTS_FILENAME,
    OOF_FILENAME,
    TEACHER_AUDIT_FILENAME,
    TEACHER_LOCK_FILENAME,
    TEACHER_TARGETS,
    CheckpointMetricSummary,
    FoldTrainingRecord,
    TeacherAuditReport,
    TeacherDryRunPlan,
)
from samav.teacher.trainer_mock import train_fold_mock
from samav.teacher.verifier import (
    TeacherArtifactPaths,
    build_history_arrow_schema,
    build_latents_arrow_schema,
    build_oof_arrow_schema,
    compute_teacher_config_hash,
    evaluate_teacher_dir,
    verify_teacher,
)
from samav.tracking.mlflow_client import TrackedRunRequest, TrackingBackend, mlflow_run
from samav.utils.locking import pipeline_lock
from samav.utils.provenance import get_git_sha, hash_config, is_git_dirty

logger = logging.getLogger(__name__)

_LATENTS_DICTIONARY_COLS: Final[list[str]] = [
    "protocol",
    "checkpoint_type",
    "role",
    "subject_id",
]


class TeacherPipelineRequest(BaseModel):
    """Validated inputs for running P1-S11 multimodal or EEG-only teacher training."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    config: SamavConfig
    dataset: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)
    trainer: TeacherTrainerName = "torch"
    eeg_encoder: EncoderName = "luna"
    ppg_encoder: EncoderName = "normwear2"
    synthetic: bool = False
    strict_full: bool = False
    force: bool = False
    skip_cloud: bool = False
    skip_dvc: bool = False
    backend: ComputeBackendName = "local"
    reported_backend: ComputeBackendName | None = None
    reported_profile: str | None = Field(default=None, pattern=SAFE_IDENTIFIER_PATTERN)
    data_dir: StrictPath | None = None
    processed_dir: StrictPath | None = None
    splits_dir: StrictPath | None = None
    embeddings_dir: StrictPath | None = None
    normalized_dir: StrictPath | None = None
    teacher_dir: StrictPath | None = None
    repo_root: StrictPath | None = None
    emit_run_bundle: bool = False
    bundle_dvc_targets: tuple[str, ...] = ()


def _resolve_required_configs(
    cfg: SamavConfig,
) -> tuple[DatasetConfig, SplitsConfig, NormalizationConfig, TeacherConfig]:
    if cfg.dataset is None:
        msg = "SamavConfig.dataset is required for teacher training"
        raise TeacherError(msg)
    if cfg.splits is None:
        msg = "SamavConfig.splits is required for teacher training"
        raise TeacherError(msg)
    if cfg.normalization is None:
        msg = "SamavConfig.normalization is required for teacher training"
        raise TeacherError(msg)
    if cfg.teacher is None:
        msg = "SamavConfig.teacher is required for teacher training"
        raise TeacherError(msg)
    return cfg.dataset, cfg.splits, cfg.normalization, cfg.teacher


def plan_teacher_dry_run(request: TeacherPipelineRequest) -> TeacherDryRunPlan:
    """Zero-lock, zero-write local dry-run validator returning TeacherDryRunPlan."""
    cfg = request.config
    dataset_cfg, splits_cfg, norm_cfg, teacher_cfg = _resolve_required_configs(cfg)

    encoders_by_mod = resolve_encoders_for_mode(
        teacher_cfg,
        eeg_encoder=request.eeg_encoder,
        ppg_encoder=request.ppg_encoder,
    )
    dirs = resolve_teacher_dirs(
        config=cfg,
        dataset_cfg=dataset_cfg,
        splits_cfg=splits_cfg,
        norm_cfg=norm_cfg,
        teacher_cfg=teacher_cfg,
        dataset=request.dataset,
        encoders_by_modality=encoders_by_mod,
        synthetic=request.synthetic,
        data_dir=request.data_dir,
        processed_dir=request.processed_dir,
        splits_dir=request.splits_dir,
        embeddings_dir=request.embeddings_dir,
        normalized_dir=request.normalized_dir,
        teacher_dir=request.teacher_dir,
    )
    inputs = load_teacher_inputs(
        dirs=dirs,
        dataset=request.dataset,
        dataset_cfg=dataset_cfg,
        splits_cfg=splits_cfg,
        teacher_cfg=teacher_cfg,
        encoders_by_modality=encoders_by_mod,
        synthetic=request.synthetic,
        strict_full=request.strict_full,
    )
    return TeacherDryRunPlan(
        dataset=request.dataset,
        mode=teacher_cfg.mode,
        model_name=teacher_cfg.model_name,
        trainer=request.trainer,
        modalities=teacher_cfg.modalities,
        encoders_by_modality=encoders_by_mod,
        is_synthetic=request.synthetic,
        processed_dir=dirs.processed_dir,
        splits_dir=dirs.splits_dir,
        embeddings_root=dirs.embeddings_root,
        normalized_root=dirs.normalized_root,
        teacher_dir=dirs.teacher_dir,
        manifest_sha256=inputs.manifest_sha256,
        window_ids_sha256=inputs.window_ids_sha256,
        split_sha256_by_protocol=inputs.split_sha256_by_protocol,
        estimated_latents_bytes=inputs.estimated_latents_bytes,
        max_parquet_bytes=teacher_cfg.max_parquet_bytes,
        n_subjects=inputs.n_subjects,
        n_windows=inputs.n_windows,
        total_folds=inputs.total_folds,
    )


def _load_fold_trainer(
    trainer_name: TeacherTrainerName,
) -> Callable[..., FoldTrainOutcome]:
    if trainer_name == "mock":
        return train_fold_mock
    try:
        mod = importlib.import_module("samav.teacher.trainer_torch")
    except ModuleNotFoundError as exc:
        msg = (
            "PyTorch/safetensors '[gpu]' extras are required for --trainer torch "
            f"(missing {exc.name!r}). Install via `uv sync --extra gpu` or use --trainer mock."
        )
        raise TeacherError(msg) from exc
    fn: Callable[..., FoldTrainOutcome] = mod.train_fold_torch
    return fn


def _build_oof_table(
    *,
    fold_pairs: list[tuple[FoldMatrices, FoldTrainOutcome]],
    teacher_cfg: TeacherConfig,
) -> pa.Table:
    rows: list[tuple[str, str, str, str, int, int, str, int, float, int]] = []
    model_name = teacher_cfg.model_name
    threshold = teacher_cfg.pred_threshold

    for fold, outcome in fold_pairs:
        for ckpt_out in (outcome.vk_output, outcome.final_output):
            ck = ckpt_out.checkpoint_type
            target_specs = (
                ("valence", fold.y_test_valence, ckpt_out.test_prob_valence),
                ("arousal", fold.y_test_arousal, ckpt_out.test_prob_arousal),
                ("stress", fold.y_test_stress, ckpt_out.test_prob_stress),
            )
            for target_name, y_true_arr, y_prob_arr in target_specs:
                for wid, sid, yt, yp in zip(
                    fold.test_window_ids.tolist(),
                    fold.test_subject_ids,
                    y_true_arr.tolist(),
                    y_prob_arr.tolist(),
                    strict=True,
                ):
                    ypred = 1 if yp >= threshold else 0
                    rows.append(
                        (
                            fold.protocol,
                            model_name,
                            ck,
                            target_name,
                            fold.fold_id,
                            int(wid),
                            sid,
                            int(yt),
                            float(yp),
                            ypred,
                        )
                    )

    rows.sort(key=lambda r: (r[0], r[2], r[3], r[4], r[5]))
    schema = build_oof_arrow_schema()
    arrays = [
        pa.array([r[0] for r in rows], type=pa.string()),
        pa.array([r[1] for r in rows], type=pa.string()),
        pa.array([r[2] for r in rows], type=pa.string()),
        pa.array([r[3] for r in rows], type=pa.string()),
        pa.array([r[4] for r in rows], type=pa.int64()),
        pa.array([r[5] for r in rows], type=pa.int64()),
        pa.array([r[6] for r in rows], type=pa.string()),
        pa.array([r[7] for r in rows], type=pa.int64()),
        pa.array([r[8] for r in rows], type=pa.float64()),
        pa.array([r[9] for r in rows], type=pa.int64()),
    ]
    return pa.Table.from_arrays(arrays, schema=schema)


def _build_latents_table_and_stats(
    *,
    fold_pairs: list[tuple[FoldMatrices, FoldTrainOutcome]],
    latent_dim: int,
) -> tuple[pa.Table, dict[CheckpointType, float], dict[CheckpointType, float]]:
    meta_rows: list[tuple[str, int, str, str, int, str, float, float, int]] = []
    lt_blocks: list[np.ndarray] = []
    test_lt_by_ckpt: dict[CheckpointType, list[np.ndarray]] = {"vk": [], "final": []}
    test_fold_stds: dict[CheckpointType, list[float]] = {"vk": [], "final": []}

    row_offset = 0
    for fold, outcome in fold_pairs:
        for ckpt_out in (outcome.vk_output, outcome.final_output):
            ck: CheckpointType = ckpt_out.checkpoint_type
            test_lt_by_ckpt[ck].append(ckpt_out.test_lt)
            test_fold_stds[ck].append(compute_latent_median_dim_std(ckpt_out.test_lt))

            role_slices = (
                (
                    "train",
                    fold.train_window_ids,
                    fold.train_subject_ids,
                    ckpt_out.train_logit_valence,
                    ckpt_out.train_logit_arousal,
                    ckpt_out.train_lt,
                ),
                (
                    "val",
                    fold.val_window_ids,
                    fold.val_subject_ids,
                    ckpt_out.val_logit_valence,
                    ckpt_out.val_logit_arousal,
                    ckpt_out.val_lt,
                ),
                (
                    "test",
                    fold.test_window_ids,
                    fold.test_subject_ids,
                    ckpt_out.test_logit_valence,
                    ckpt_out.test_logit_arousal,
                    ckpt_out.test_lt,
                ),
            )
            for role_name, wids, sids, lv, la, lt_mat in role_slices:
                lt_blocks.append(lt_mat)
                for idx, (wid, sid) in enumerate(zip(wids.tolist(), sids, strict=True)):
                    meta_rows.append(
                        (
                            fold.protocol,
                            fold.fold_id,
                            ck,
                            role_name,
                            int(wid),
                            sid,
                            float(lv[idx]),
                            float(la[idx]),
                            row_offset + idx,
                        )
                    )
                row_offset += int(lt_mat.shape[0])

    # Sort deterministically by (protocol, checkpoint_type, fold_id, role, window_id)
    meta_rows.sort(key=lambda r: (r[0], r[2], r[1], r[3], r[4]))
    all_lt = np.concatenate(lt_blocks, axis=0).astype(np.float32, copy=False)
    order = np.asarray([r[8] for r in meta_rows], dtype=np.int64)
    sorted_lt = all_lt[order]

    schema = build_latents_arrow_schema(latent_dim)
    arrays: list[pa.Array] = [
        pa.array([r[0] for r in meta_rows], type=pa.string()),
        pa.array([r[1] for r in meta_rows], type=pa.int64()),
        pa.array([r[2] for r in meta_rows], type=pa.string()),
        pa.array([r[3] for r in meta_rows], type=pa.string()),
        pa.array([r[4] for r in meta_rows], type=pa.int64()),
        pa.array([r[5] for r in meta_rows], type=pa.string()),
        pa.array([r[6] for r in meta_rows], type=pa.float32()),
        pa.array([r[7] for r in meta_rows], type=pa.float32()),
        *(pa.array(sorted_lt[:, d], type=pa.float32()) for d in range(latent_dim)),
    ]
    table = pa.Table.from_arrays(arrays, schema=schema)

    pooled_std_by_ckpt: dict[CheckpointType, float] = {
        ck: compute_latent_median_dim_std(np.concatenate(test_lt_by_ckpt[ck], axis=0))
        for ck in CHECKPOINT_TYPES
    }
    min_fold_std_by_ckpt: dict[CheckpointType, float] = {
        ck: min(test_fold_stds[ck]) if test_fold_stds[ck] else 0.0 for ck in CHECKPOINT_TYPES
    }
    return table, pooled_std_by_ckpt, min_fold_std_by_ckpt


def _build_history_table(all_history: list[FoldEpochMetrics]) -> pa.Table:
    sorted_hist = sorted(all_history, key=lambda h: (h.protocol, h.fold_id, h.epoch))
    schema = build_history_arrow_schema()
    arrays = [
        pa.array([h.protocol for h in sorted_hist], type=pa.string()),
        pa.array([h.fold_id for h in sorted_hist], type=pa.int64()),
        pa.array([h.epoch for h in sorted_hist], type=pa.int32()),
        pa.array([h.train_loss for h in sorted_hist], type=pa.float64()),
        pa.array([h.val_loss for h in sorted_hist], type=pa.float64()),
        pa.array([h.val_auroc_valence for h in sorted_hist], type=pa.float64()),
        pa.array([h.val_auroc_arousal for h in sorted_hist], type=pa.float64()),
        pa.array([h.val_auroc_mean for h in sorted_hist], type=pa.float64()),
    ]
    return pa.Table.from_arrays(arrays, schema=schema)


def _compute_all_metric_summaries(
    *,
    oof_tbl: pa.Table,
    protocols: tuple[SplitProtocol, ...],
) -> tuple[CheckpointMetricSummary, ...]:
    grouped: dict[tuple[str, str, str], list[tuple[int, float, int, int, str]]] = defaultdict(list)
    for p, ck, tgt, f, sid, yt, yp, ypred in zip(
        oof_tbl.column("protocol").to_pylist(),
        oof_tbl.column("checkpoint_type").to_pylist(),
        oof_tbl.column("target").to_pylist(),
        oof_tbl.column("fold_id").to_pylist(),
        oof_tbl.column("subject_id").to_pylist(),
        oof_tbl.column("y_true").to_pylist(),
        oof_tbl.column("y_prob").to_pylist(),
        oof_tbl.column("y_pred").to_pylist(),
        strict=True,
    ):
        grouped[(str(p), str(ck), str(tgt))].append(
            (int(yt), float(yp), int(ypred), int(f), str(sid))
        )

    summaries: list[CheckpointMetricSummary] = []
    for proto in protocols:
        for ck in CHECKPOINT_TYPES:
            for tgt in TEACHER_TARGETS:
                rows = grouped[(proto, ck, tgt)]
                yt_arr = np.asarray([r[0] for r in rows], dtype=np.int64)
                yp_arr = np.asarray([r[1] for r in rows], dtype=np.float64)
                ypred_arr = np.asarray([r[2] for r in rows], dtype=np.int64)
                bal_acc, macro_f1, auroc, cm = compute_binary_classification_metrics(
                    yt_arr, yp_arr, ypred_arr
                )
                summaries.append(
                    CheckpointMetricSummary(
                        protocol=proto,
                        checkpoint_type=ck,
                        target=tgt,
                        num_folds=len({r[3] for r in rows}),
                        n_test_samples=len(rows),
                        n_subjects=len({r[4] for r in rows}),
                        balanced_accuracy=bal_acc,
                        macro_f1=macro_f1,
                        auroc=auroc,
                        confusion_matrix=cm,
                    )
                )
    return tuple(summaries)


def _build_tracking_params_and_metrics(
    report: TeacherAuditReport,
) -> tuple[dict[str, str], dict[str, float]]:
    params: dict[str, str] = {
        "teacher_mode": report.mode,
        "teacher_model_name": report.model_name,
        "teacher_trainer": report.trainer,
        "teacher_param_count": str(report.param_count),
        "teacher_manifest_sha256": report.manifest_sha256,
        "teacher_eeg_encoder": report.modality_provenance["eeg"].encoder_name,
    }
    if "ppg" in report.modality_provenance:
        params["teacher_ppg_encoder"] = report.modality_provenance["ppg"].encoder_name

    metrics: dict[str, float] = {}
    for m in report.metrics:
        prefix = f"{m.protocol}.{m.checkpoint_type}.{m.target}"
        metrics[f"{prefix}.balanced_accuracy"] = m.balanced_accuracy
        metrics[f"{prefix}.macro_f1"] = m.macro_f1
        metrics[f"{prefix}.auroc"] = m.auroc
    for ck in CHECKPOINT_TYPES:
        metrics[f"latent.{ck}.pooled_median_std"] = report.latent_median_std_by_checkpoint[ck]
        metrics[f"latent.{ck}.min_fold_median_std"] = (
            report.latent_min_fold_median_std_by_checkpoint[ck]
        )
    return params, metrics


def _emit_mlflow_tracking(
    *,
    config: SamavConfig,
    teacher_cfg: TeacherConfig,
    report: TeacherAuditReport,
    audit_path: Path,
    repo_root: Path,
    tracking_backend: TrackingBackend | None = None,
) -> str | None:
    if config.tracking is None:
        return None
    updated_tracking = config.tracking.model_copy(
        update={"experiment_name": teacher_cfg.mlflow_experiment_name}
    )
    eff_cfg = config.model_copy(update={"tracking": updated_tracking})
    run_name = f"teacher-{report.dataset}-{report.mode}-{report.trainer}"
    tags = {
        "mode": report.mode,
        "model_name": report.model_name,
        "trainer": report.trainer,
        "dataset": report.dataset,
        "synthetic": str(report.is_synthetic).lower(),
        "backend": report.backend,
    }
    params, metrics = _build_tracking_params_and_metrics(report)
    try:
        with mlflow_run(
            TrackedRunRequest(
                config=eff_cfg,
                run_name=run_name,
                tags=tags,
                repo_path=repo_root,
                git_sha_override=report.git_sha,
                config_hash_override=report.config_hash,
            ),
            backend=tracking_backend,
        ) as handle:
            for k, v in params.items():
                handle.log_param(k, v)
            handle.log_metrics(metrics)
            handle.log_artifact(audit_path, artifact_path="teacher")
            return handle.summary.run_id
    except SamavError as exc:
        logger.warning("MLflow tracking skipped/failed for %s: %s", run_name, exc)
        return None


def _emit_run_bundle_file(
    *,
    request: TeacherPipelineRequest,
    data_dir: Path,
    audit_path: Path,
    report: TeacherAuditReport,
    repo_root: Path,
) -> Path | None:
    if request.config.compute is None or request.config.teacher is None:
        return None
    compute_cfg = request.config.compute
    teacher_cfg = request.config.teacher
    bundle_id = os.environ.get("SAMAV_BUNDLE_ID", "").strip()
    if not bundle_id:
        bundle_id = f"teacher-{report.dataset}-{report.mode}-{uuid.uuid4().hex[:8]}"

    effective_profile = request.reported_profile or compute_cfg.profile_name
    rel_audit = audit_path.resolve().relative_to(data_dir.resolve()).as_posix()
    params, metrics = _build_tracking_params_and_metrics(report)
    job_name = f"teacher-{report.dataset}-{report.mode}"
    run_name = f"{job_name}-{report.trainer}"

    bundle = RunBundle(
        bundle_id=bundle_id,
        job_name=job_name,
        backend=report.backend,
        profile_name=effective_profile,
        created_at_utc=utc_now_iso(),
        git_sha=report.git_sha,
        git_dirty=is_git_dirty(repo_root),
        config_hash=report.config_hash,
        mlflow_experiment_name=teacher_cfg.mlflow_experiment_name,
        run_name=run_name,
        params=params,
        metrics=metrics,
        tags={
            "mode": report.mode,
            "model_name": report.model_name,
            "trainer": report.trainer,
            "dataset": report.dataset,
            "synthetic": str(report.is_synthetic).lower(),
            "backend": report.backend,
        },
        artifact_rel_paths=(rel_audit,),
        dvc_targets=request.bundle_dvc_targets,
    )
    bundle_path = data_dir / compute_cfg.compute_subdir / "runs" / bundle_id / "run_bundle.json"
    return write_run_bundle(bundle_path, bundle)


def _is_fresh_cache_hit(
    *,
    request: TeacherPipelineRequest,
    teacher_cfg: TeacherConfig,
    encoders_by_mod: dict[Modality, EncoderName],
    teacher_config_hash: str,
) -> TeacherAuditReport | None:
    if request.force:
        return None
    verify_res = verify_teacher(
        config=request.config,
        dataset=request.dataset,
        eeg_encoder=request.eeg_encoder,
        ppg_encoder=request.ppg_encoder,
        synthetic=request.synthetic,
        strict_full=request.strict_full,
        check_dvc=False,
        data_dir=request.data_dir,
        processed_dir=request.processed_dir,
        splits_dir=request.splits_dir,
        embeddings_dir=request.embeddings_dir,
        normalized_dir=request.normalized_dir,
        teacher_dir=request.teacher_dir,
    )
    if not verify_res.passed or verify_res.audit_report is None:
        return None
    existing = verify_res.audit_report
    if existing.trainer != request.trainer:
        return None
    if existing.seed != request.config.seed:
        return None
    if existing.teacher_config_hash != teacher_config_hash:
        return None
    for modality in teacher_cfg.modalities:
        prov = existing.modality_provenance.get(modality)
        if prov is None or prov.encoder_name != encoders_by_mod[modality]:
            return None
    return existing


def _promote_staged_outputs(
    *,
    teacher_dir: Path,
    staged_ckpt: Path,
    staged_oof: Path,
    staged_latents: Path,
    staged_history: Path,
    final_report: TeacherAuditReport,
    run_uuid: str,
) -> Path:
    """Audit-last cross-platform two-step atomic checkpoints/ swap & Parquet promotion."""
    live_audit = teacher_dir / TEACHER_AUDIT_FILENAME
    live_ckpt = teacher_dir / CHECKPOINTS_DIRNAME
    backup_ckpt = teacher_dir / f"checkpoints.old_{run_uuid}"
    live_oof = teacher_dir / OOF_FILENAME
    live_latents = teacher_dir / LATENTS_FILENAME
    live_history = teacher_dir / HISTORY_FILENAME

    for target in (live_audit, live_ckpt, live_oof, live_latents, live_history):
        if target.is_symlink():
            msg = f"Refusing to overwrite symlink teacher artifact: {target}"
            raise TeacherError(msg)

    # 1. Remove old audit commit marker first so lock-free readers never see mixed generations.
    live_audit.unlink(missing_ok=True)
    moved_live_to_backup = False
    try:
        # 2. Move existing checkpoints/ to backup sibling if present.
        if live_ckpt.exists():
            os.replace(live_ckpt, backup_ckpt)
            moved_live_to_backup = True
        # 3. Promote staged checkpoints/ -> live checkpoints/.
        os.replace(staged_ckpt, live_ckpt)
        # 4. Promote staged Parquet files.
        os.replace(staged_oof, live_oof)
        os.replace(staged_latents, live_latents)
        os.replace(staged_history, live_history)
        # 5. Write teacher_audit.json LAST as the atomic commit marker.
        atomic_write_json(live_audit, final_report)
    except Exception as exc:
        if moved_live_to_backup and backup_ckpt.exists():
            if live_ckpt.exists():
                shutil.rmtree(live_ckpt, ignore_errors=True)
            with contextlib.suppress(OSError):
                os.replace(backup_ckpt, live_ckpt)
        live_audit.unlink(missing_ok=True)
        msg = f"Atomic promotion of teacher artifacts failed (rolled back checkpoints): {exc}"
        raise TeacherError(msg) from exc
    finally:
        shutil.rmtree(backup_ckpt, ignore_errors=True)
    return live_audit


def run_teacher_pipeline(
    request: TeacherPipelineRequest,
    *,
    tracking_backend: TrackingBackend | None = None,
) -> TeacherAuditReport:
    """Train, stage-verify, atomically promote, and track multimodal/EEG-only teacher."""
    cfg = request.config
    dataset_cfg, splits_cfg, norm_cfg, teacher_cfg = _resolve_required_configs(cfg)

    encoders_by_mod = resolve_encoders_for_mode(
        teacher_cfg,
        eeg_encoder=request.eeg_encoder,
        ppg_encoder=request.ppg_encoder,
    )
    dirs = resolve_teacher_dirs(
        config=cfg,
        dataset_cfg=dataset_cfg,
        splits_cfg=splits_cfg,
        norm_cfg=norm_cfg,
        teacher_cfg=teacher_cfg,
        dataset=request.dataset,
        encoders_by_modality=encoders_by_mod,
        synthetic=request.synthetic,
        data_dir=request.data_dir,
        processed_dir=request.processed_dir,
        splits_dir=request.splits_dir,
        embeddings_dir=request.embeddings_dir,
        normalized_dir=request.normalized_dir,
        teacher_dir=request.teacher_dir,
    )

    repo_root = (request.repo_root if request.repo_root is not None else Path.cwd()).resolve()
    data_dir = (request.data_dir if request.data_dir is not None else cfg.paths.data_dir).resolve()
    effective_backend = request.reported_backend or request.backend
    teacher_config_hash = compute_teacher_config_hash(teacher_cfg)
    lock_warnings: list[str] = []

    dirs.teacher_dir.mkdir(parents=True, exist_ok=True)

    with pipeline_lock(
        dirs.teacher_dir / TEACHER_LOCK_FILENAME,
        timeout_seconds=splits_cfg.lock_timeout_seconds,
        stale_ttl_seconds=splits_cfg.stale_lock_ttl_seconds,
        warnings=lock_warnings,
        error_cls=TeacherError,
    ):
        cached = _is_fresh_cache_hit(
            request=request,
            teacher_cfg=teacher_cfg,
            encoders_by_mod=encoders_by_mod,
            teacher_config_hash=teacher_config_hash,
        )
        if cached is not None:
            cached_report = cached.model_copy(update={"cache_hit": True})
            if request.emit_run_bundle:
                _emit_run_bundle_file(
                    request=request,
                    data_dir=data_dir,
                    audit_path=dirs.teacher_dir / TEACHER_AUDIT_FILENAME,
                    report=cached_report,
                    repo_root=repo_root,
                )
            return cached_report

        start_time = time.perf_counter()
        inputs: LoadedTeacherInputs = load_teacher_inputs(
            dirs=dirs,
            dataset=request.dataset,
            dataset_cfg=dataset_cfg,
            splits_cfg=splits_cfg,
            teacher_cfg=teacher_cfg,
            encoders_by_modality=encoders_by_mod,
            synthetic=request.synthetic,
            strict_full=request.strict_full,
        )
        fold_trainer = _load_fold_trainer(request.trainer)
        modality_dims: dict[Modality, int] = {
            m: inputs.modality_inputs[m].embedding_dim for m in teacher_cfg.modalities
        }
        param_count = expected_param_count(
            teacher_cfg.modalities,
            modality_dims,
            proj_dim=teacher_cfg.proj_dim,
            latent_dim=teacher_cfg.latent_dim,
        )
        if param_count > teacher_cfg.max_param_count:
            msg = (
                f"Teacher parameter count ({param_count:,}) exceeds "
                f"max_param_count ({teacher_cfg.max_param_count:,})"
            )
            raise TeacherError(msg)

        run_uuid = uuid.uuid4().hex[:12]
        staged_ckpt = dirs.teacher_dir / f"checkpoints.staging_{run_uuid}"
        staged_oof = dirs.teacher_dir / f".staging_{run_uuid}_{OOF_FILENAME}"
        staged_latents = dirs.teacher_dir / f".staging_{run_uuid}_{LATENTS_FILENAME}"
        staged_history = dirs.teacher_dir / f".staging_{run_uuid}_{HISTORY_FILENAME}"

        try:
            staged_ckpt.mkdir(parents=True, exist_ok=True)
            fold_pairs: list[tuple[FoldMatrices, FoldTrainOutcome]] = []
            fold_records: list[FoldTrainingRecord] = []
            all_history: list[FoldEpochMetrics] = []
            all_warnings: list[str] = list(lock_warnings)

            for protocol in splits_cfg.protocols:
                split_tbl = inputs.split_tables_by_protocol[protocol]
                fold_ids = sorted({int(f) for f in split_tbl.column("fold_id").to_pylist()})
                for fold_id in fold_ids:
                    fold_mat = assemble_fold_matrices(
                        inputs,
                        modalities=teacher_cfg.modalities,
                        protocol=protocol,
                        fold_id=fold_id,
                    )
                    outcome = fold_trainer(
                        fold=fold_mat,
                        teacher_cfg=teacher_cfg,
                        modality_dims=modality_dims,
                        base_seed=cfg.seed,
                        checkpoints_root=staged_ckpt,
                    )
                    fold_pairs.append((fold_mat, outcome))
                    fold_records.append(outcome.record)
                    all_history.extend(outcome.history)
                    all_warnings.extend(outcome.warnings)

            oof_tbl = _build_oof_table(fold_pairs=fold_pairs, teacher_cfg=teacher_cfg)
            latents_tbl, pooled_std_by_ckpt, min_fold_std_by_ckpt = _build_latents_table_and_stats(
                fold_pairs=fold_pairs,
                latent_dim=teacher_cfg.latent_dim,
            )
            history_tbl = _build_history_table(all_history)

            pq.write_table(oof_tbl, staged_oof, compression="zstd")
            pq.write_table(
                latents_tbl,
                staged_latents,
                compression="zstd",
                use_dictionary=_LATENTS_DICTIONARY_COLS,
            )
            pq.write_table(history_tbl, staged_history, compression="zstd")

            metrics_summaries = _compute_all_metric_summaries(
                oof_tbl=oof_tbl,
                protocols=splits_cfg.protocols,
            )
            elapsed_sec = max(time.perf_counter() - start_time, 1e-6)
            hardware = probe_hardware_telemetry()

            dvc_status: DvcStatus = "skipped"
            if not request.skip_dvc and not request.synthetic:
                dvc_status, dvc_warn = check_dvc_status(
                    dirs.teacher_dir,
                    timeout_seconds=splits_cfg.dvc_status_timeout_seconds,
                )
                if dvc_warn:
                    all_warnings.append(dvc_warn)

            candidate_report = TeacherAuditReport(
                dataset=request.dataset,
                mode=teacher_cfg.mode,
                model_name=teacher_cfg.model_name,
                trainer=request.trainer,
                backend=effective_backend,
                modalities=teacher_cfg.modalities,
                modality_provenance={
                    m: inputs.modality_inputs[m].provenance for m in teacher_cfg.modalities
                },
                latent_dim=teacher_cfg.latent_dim,
                proj_dim=teacher_cfg.proj_dim,
                param_count=param_count,
                max_epochs=teacher_cfg.max_epochs,
                seed=cfg.seed,
                is_synthetic=request.synthetic,
                n_subjects=inputs.n_subjects,
                n_windows=inputs.n_windows,
                generated_at_utc=utc_now_iso(),
                git_sha=get_git_sha(repo_root),
                config_hash=hash_config(cfg),
                teacher_config_hash=teacher_config_hash,
                manifest_sha256=inputs.manifest_sha256,
                window_ids_sha256=inputs.window_ids_sha256,
                split_sha256_by_protocol=inputs.split_sha256_by_protocol,
                oof_sha256=compute_file_sha256(staged_oof),
                latents_sha256=compute_file_sha256(staged_latents),
                history_sha256=compute_file_sha256(staged_history),
                fold_records=tuple(fold_records),
                metrics=metrics_summaries,
                latent_median_std_by_checkpoint=pooled_std_by_ckpt,
                latent_min_fold_median_std_by_checkpoint=min_fold_std_by_ckpt,
                hardware=hardware,
                cache_hit=False,
                elapsed_sec=elapsed_sec,
                dvc_status=dvc_status,
                mlflow_run_id=None,
                passed=False,
                errors=(),
                warnings=tuple(all_warnings),
            )

            staged_paths = TeacherArtifactPaths(
                checkpoints_dir=staged_ckpt,
                oof_path=staged_oof,
                latents_path=staged_latents,
                history_path=staged_history,
                audit_path=None,
            )
            staged_res = evaluate_teacher_dir(
                inputs=inputs,
                splits_cfg=splits_cfg,
                teacher_cfg=teacher_cfg,
                dataset=request.dataset,
                synthetic=request.synthetic,
                candidate_report=candidate_report,
                artifact_paths=staged_paths,
                check_dvc=False,
            )
            if not staged_res.passed:
                msg = f"Staged teacher verification failed: {'; '.join(staged_res.errors)}"
                raise TeacherError(msg)

            final_report = candidate_report.model_copy(
                update={"passed": True, "warnings": staged_res.warnings}
            )
            live_audit = _promote_staged_outputs(
                teacher_dir=dirs.teacher_dir,
                staged_ckpt=staged_ckpt,
                staged_oof=staged_oof,
                staged_latents=staged_latents,
                staged_history=staged_history,
                final_report=final_report,
                run_uuid=run_uuid,
            )
        finally:
            shutil.rmtree(staged_ckpt, ignore_errors=True)
            staged_oof.unlink(missing_ok=True)
            staged_latents.unlink(missing_ok=True)
            staged_history.unlink(missing_ok=True)

        if not request.skip_cloud and not request.emit_run_bundle:
            run_id = _emit_mlflow_tracking(
                config=cfg,
                teacher_cfg=teacher_cfg,
                report=final_report,
                audit_path=live_audit,
                repo_root=repo_root,
                tracking_backend=tracking_backend,
            )
            if run_id is not None:
                final_report = final_report.model_copy(update={"mlflow_run_id": run_id})
                atomic_write_json(live_audit, final_report)

        if request.emit_run_bundle:
            _emit_run_bundle_file(
                request=request,
                data_dir=data_dir,
                audit_path=live_audit,
                report=final_report,
                repo_root=repo_root,
            )

        return final_report
