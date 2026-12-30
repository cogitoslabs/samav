"""Lock-guarded, staleness-proof teacher training orchestrator with atomic swap & RunBundle."""

import importlib
import logging
import os
import shutil
import time
import uuid
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from numpy.typing import NDArray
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
    EncoderName,
    Modality,
    SamavConfig,
    SplitProtocol,
    SplitsConfig,
    StrictPath,
    TeacherConfig,
    TeacherTrainerName,
)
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
    TeacherResolvedContext,
    assemble_fold_matrices,
    load_teacher_inputs,
    resolve_teacher_context,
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
    eda_encoder: EncoderName | None = "edamame"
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


@dataclass(frozen=True)
class _StagedTrainingSummary:
    fold_records: tuple[FoldTrainingRecord, ...]
    metrics: tuple[CheckpointMetricSummary, ...]
    pooled_std_by_ckpt: dict[CheckpointType, float]
    min_fold_std_by_ckpt: dict[CheckpointType, float]
    warnings: tuple[str, ...]


def resolve_dirs_from_request(request: TeacherPipelineRequest) -> TeacherResolvedContext:
    """Resolve configs, encoders, and dataset-scoped directories from a pipeline request."""
    return resolve_teacher_context(
        config=request.config,
        dataset=request.dataset,
        eeg_encoder=request.eeg_encoder,
        ppg_encoder=request.ppg_encoder,
        eda_encoder=request.eda_encoder,
        synthetic=request.synthetic,
        data_dir=request.data_dir,
        processed_dir=request.processed_dir,
        splits_dir=request.splits_dir,
        embeddings_dir=request.embeddings_dir,
        normalized_dir=request.normalized_dir,
        teacher_dir=request.teacher_dir,
    )


def plan_teacher_dry_run(request: TeacherPipelineRequest) -> TeacherDryRunPlan:
    """Zero-lock, zero-write local dry-run validator returning TeacherDryRunPlan."""
    ctx = resolve_dirs_from_request(request)
    inputs = load_teacher_inputs(
        dirs=ctx.dirs,
        dataset=request.dataset,
        dataset_cfg=ctx.dataset_cfg,
        splits_cfg=ctx.splits_cfg,
        teacher_cfg=ctx.teacher_cfg,
        encoders_by_modality=ctx.encoders_by_modality,
        synthetic=request.synthetic,
        strict_full=request.strict_full,
    )
    return TeacherDryRunPlan(
        dataset=request.dataset,
        mode=ctx.teacher_cfg.mode,
        model_name=ctx.teacher_cfg.model_name,
        trainer=request.trainer,
        modalities=ctx.teacher_cfg.modalities,
        encoders_by_modality=ctx.encoders_by_modality,
        is_synthetic=request.synthetic,
        processed_dir=ctx.dirs.processed_dir,
        splits_dir=ctx.dirs.splits_dir,
        embeddings_root=ctx.dirs.embeddings_root,
        normalized_root=ctx.dirs.normalized_root,
        teacher_dir=ctx.dirs.teacher_dir,
        manifest_sha256=inputs.manifest_sha256,
        window_ids_sha256=inputs.window_ids_sha256,
        split_sha256_by_protocol=inputs.split_sha256_by_protocol,
        estimated_latents_bytes=inputs.estimated_latents_bytes,
        max_parquet_bytes=ctx.teacher_cfg.max_parquet_bytes,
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


def _build_fold_oof_table(
    *,
    fold: FoldMatrices,
    outcome: FoldTrainOutcome,
    teacher_cfg: TeacherConfig,
    schema: pa.Schema,
) -> tuple[
    pa.Table,
    dict[
        tuple[str, str],
        tuple[NDArray[np.int64], NDArray[np.float64], NDArray[np.int64]],
    ],
]:
    """Build vectorized PyArrow OOF table for one fold without Python row-tuple lists."""
    model_name = teacher_cfg.model_name
    threshold = teacher_cfg.pred_threshold
    n_test = int(fold.test_window_ids.size)
    sids_list = list(fold.test_subject_ids)

    proto_parts: list[pa.Array] = []
    model_parts: list[pa.Array] = []
    ckpt_parts: list[pa.Array] = []
    target_parts: list[pa.Array] = []
    fid_parts: list[NDArray[np.int64]] = []
    wid_parts: list[NDArray[np.int64]] = []
    sid_parts: list[str] = []
    yt_parts: list[NDArray[np.int64]] = []
    yp_parts: list[NDArray[np.float64]] = []
    ypred_parts: list[NDArray[np.int64]] = []
    fold_metrics_arrays: dict[
        tuple[str, str],
        tuple[NDArray[np.int64], NDArray[np.float64], NDArray[np.int64]],
    ] = {}

    fid_arr = np.full(n_test, fold.fold_id, dtype=np.int64)
    for ckpt_out in (outcome.final_output, outcome.vk_output):
        ck = ckpt_out.checkpoint_type
        target_specs = (
            ("arousal", fold.y_test_arousal, ckpt_out.test_prob_arousal),
            ("stress", fold.y_test_stress, ckpt_out.test_prob_stress),
            ("valence", fold.y_test_valence, ckpt_out.test_prob_valence),
        )
        for target_name, y_true_arr, y_prob_arr in target_specs:
            y_pred_arr = (y_prob_arr >= threshold).astype(np.int64)
            proto_parts.append(pa.array([fold.protocol] * n_test, type=pa.string()))
            model_parts.append(pa.array([model_name] * n_test, type=pa.string()))
            ckpt_parts.append(pa.array([ck] * n_test, type=pa.string()))
            target_parts.append(pa.array([target_name] * n_test, type=pa.string()))
            fid_parts.append(fid_arr)
            wid_parts.append(fold.test_window_ids)
            sid_parts.extend(sids_list)
            yt_parts.append(y_true_arr)
            yp_parts.append(y_prob_arr)
            ypred_parts.append(y_pred_arr)
            fold_metrics_arrays[(ck, target_name)] = (y_true_arr, y_prob_arr, y_pred_arr)

    table = pa.Table.from_arrays(
        [
            pa.concat_arrays(proto_parts),
            pa.concat_arrays(model_parts),
            pa.concat_arrays(ckpt_parts),
            pa.concat_arrays(target_parts),
            pa.array(np.concatenate(fid_parts), type=pa.int64()),
            pa.array(np.concatenate(wid_parts), type=pa.int64()),
            pa.array(sid_parts, type=pa.string()),
            pa.array(np.concatenate(yt_parts), type=pa.int64()),
            pa.array(np.concatenate(yp_parts), type=pa.float64()),
            pa.array(np.concatenate(ypred_parts), type=pa.int64()),
        ],
        schema=schema,
    )
    return table, fold_metrics_arrays


def _build_fold_latents_table(
    *,
    fold: FoldMatrices,
    outcome: FoldTrainOutcome,
    latent_dim: int,
    schema: pa.Schema,
) -> pa.Table:
    """Build vectorized PyArrow latents table for one fold directly from contiguous NumPy arrays."""
    proto_parts: list[pa.Array] = []
    fid_parts: list[NDArray[np.int64]] = []
    ckpt_parts: list[pa.Array] = []
    role_parts: list[pa.Array] = []
    wid_parts: list[NDArray[np.int64]] = []
    sid_parts: list[str] = []
    lv_parts: list[NDArray[np.float32]] = []
    la_parts: list[NDArray[np.float32]] = []
    lt_blocks: list[NDArray[np.float32]] = []

    for ckpt_out in (outcome.final_output, outcome.vk_output):
        ck = ckpt_out.checkpoint_type
        role_slices = (
            (
                "test",
                fold.test_window_ids,
                fold.test_subject_ids,
                ckpt_out.test_logit_valence,
                ckpt_out.test_logit_arousal,
                ckpt_out.test_lt,
            ),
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
        )
        for role_name, wids, sids, lv, la, lt_mat in role_slices:
            n_rows = int(wids.size)
            proto_parts.append(pa.array([fold.protocol] * n_rows, type=pa.string()))
            fid_parts.append(np.full(n_rows, fold.fold_id, dtype=np.int64))
            ckpt_parts.append(pa.array([ck] * n_rows, type=pa.string()))
            role_parts.append(pa.array([role_name] * n_rows, type=pa.string()))
            wid_parts.append(wids)
            sid_parts.extend(sids)
            lv_parts.append(lv)
            la_parts.append(la)
            lt_blocks.append(lt_mat)

    all_lt = np.concatenate(lt_blocks, axis=0).astype(np.float32, copy=False)
    arrays: list[pa.Array] = [
        pa.concat_arrays(proto_parts),
        pa.array(np.concatenate(fid_parts), type=pa.int64()),
        pa.concat_arrays(ckpt_parts),
        pa.concat_arrays(role_parts),
        pa.array(np.concatenate(wid_parts), type=pa.int64()),
        pa.array(sid_parts, type=pa.string()),
        pa.array(np.concatenate(lv_parts).astype(np.float32, copy=False), type=pa.float32()),
        pa.array(np.concatenate(la_parts).astype(np.float32, copy=False), type=pa.float32()),
        *(pa.array(all_lt[:, d], type=pa.float32()) for d in range(latent_dim)),
    ]
    return pa.Table.from_arrays(arrays, schema=schema)


def _build_fold_history_table(
    history: tuple[FoldEpochMetrics, ...],
    *,
    schema: pa.Schema,
) -> pa.Table:
    return pa.Table.from_arrays(
        [
            pa.array([h.protocol for h in history], type=pa.string()),
            pa.array([h.fold_id for h in history], type=pa.int64()),
            pa.array([h.epoch for h in history], type=pa.int32()),
            pa.array([h.train_loss for h in history], type=pa.float64()),
            pa.array([h.val_loss for h in history], type=pa.float64()),
            pa.array([h.val_auroc_valence for h in history], type=pa.float64()),
            pa.array([h.val_auroc_arousal for h in history], type=pa.float64()),
            pa.array([h.val_auroc_mean for h in history], type=pa.float64()),
        ],
        schema=schema,
    )


def _train_and_write_staged_artifacts(
    *,
    inputs: LoadedTeacherInputs,
    splits_cfg: SplitsConfig,
    teacher_cfg: TeacherConfig,
    modality_dims: dict[Modality, int],
    base_seed: int,
    fold_trainer: Callable[..., FoldTrainOutcome],
    staged_ckpt: Path,
    staged_oof: Path,
    staged_latents: Path,
    staged_history: Path,
    initial_warnings: list[str],
) -> _StagedTrainingSummary:
    """Train all folds and stream Parquet row groups incrementally to bound memory usage."""
    oof_schema = build_oof_arrow_schema()
    latents_schema = build_latents_arrow_schema(teacher_cfg.latent_dim)
    history_schema = build_history_arrow_schema()

    fold_records: list[FoldTrainingRecord] = []
    all_warnings: list[str] = list(initial_warnings)
    test_lt_by_ckpt: dict[CheckpointType, list[NDArray[np.float32]]] = {"vk": [], "final": []}
    test_fold_stds: dict[CheckpointType, list[float]] = {"vk": [], "final": []}

    yt_acc: dict[tuple[SplitProtocol, CheckpointType, str], list[NDArray[np.int64]]] = defaultdict(
        list
    )
    yp_acc: dict[tuple[SplitProtocol, CheckpointType, str], list[NDArray[np.float64]]] = (
        defaultdict(list)
    )
    ypred_acc: dict[tuple[SplitProtocol, CheckpointType, str], list[NDArray[np.int64]]] = (
        defaultdict(list)
    )
    fold_ids_acc: dict[SplitProtocol, set[int]] = defaultdict(set)
    subjects_acc: dict[SplitProtocol, set[str]] = defaultdict(set)

    with (
        pq.ParquetWriter(staged_oof, oof_schema, compression="zstd") as oof_writer,
        pq.ParquetWriter(
            staged_latents,
            latents_schema,
            compression="zstd",
            use_dictionary=_LATENTS_DICTIONARY_COLS,
        ) as latents_writer,
        pq.ParquetWriter(staged_history, history_schema, compression="zstd") as history_writer,
    ):
        for protocol in sorted(splits_cfg.protocols):
            fold_ids = sorted(inputs.fold_indices_by_protocol[protocol])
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
                    base_seed=base_seed,
                    checkpoints_root=staged_ckpt,
                )
                fold_records.append(outcome.record)
                all_warnings.extend(outcome.warnings)
                fold_ids_acc[protocol].add(fold_id)
                subjects_acc[protocol].update(fold_mat.test_subject_ids)

                for ckpt_out in (outcome.vk_output, outcome.final_output):
                    ck: CheckpointType = ckpt_out.checkpoint_type
                    test_lt_by_ckpt[ck].append(ckpt_out.test_lt)
                    test_fold_stds[ck].append(compute_latent_median_dim_std(ckpt_out.test_lt))

                oof_fold_tbl, fold_metric_arrays = _build_fold_oof_table(
                    fold=fold_mat,
                    outcome=outcome,
                    teacher_cfg=teacher_cfg,
                    schema=oof_schema,
                )
                oof_writer.write_table(oof_fold_tbl)
                for (ck_str, tgt), (yt_a, yp_a, ypred_a) in fold_metric_arrays.items():
                    ck_typed: CheckpointType = "vk" if ck_str == "vk" else "final"
                    yt_acc[(protocol, ck_typed, tgt)].append(yt_a)
                    yp_acc[(protocol, ck_typed, tgt)].append(yp_a)
                    ypred_acc[(protocol, ck_typed, tgt)].append(ypred_a)

                latents_fold_tbl = _build_fold_latents_table(
                    fold=fold_mat,
                    outcome=outcome,
                    latent_dim=teacher_cfg.latent_dim,
                    schema=latents_schema,
                )
                latents_writer.write_table(latents_fold_tbl)
                history_writer.write_table(
                    _build_fold_history_table(outcome.history, schema=history_schema)
                )

    summaries: list[CheckpointMetricSummary] = []
    for proto in splits_cfg.protocols:
        n_folds = len(fold_ids_acc[proto])
        n_subjs = len(subjects_acc[proto])
        for ck in CHECKPOINT_TYPES:
            for tgt in TEACHER_TARGETS:
                yt_all = np.concatenate(yt_acc[(proto, ck, tgt)])
                yp_all = np.concatenate(yp_acc[(proto, ck, tgt)])
                ypred_all = np.concatenate(ypred_acc[(proto, ck, tgt)])
                bal_acc, macro_f1, auroc, cm = compute_binary_classification_metrics(
                    yt_all, yp_all, ypred_all
                )
                summaries.append(
                    CheckpointMetricSummary(
                        protocol=proto,
                        checkpoint_type=ck,
                        target=tgt,
                        num_folds=n_folds,
                        n_test_samples=int(yt_all.size),
                        n_subjects=n_subjs,
                        balanced_accuracy=bal_acc,
                        macro_f1=macro_f1,
                        auroc=auroc,
                        confusion_matrix=cm,
                    )
                )

    pooled_std_by_ckpt: dict[CheckpointType, float] = {
        ck: compute_latent_median_dim_std(np.concatenate(test_lt_by_ckpt[ck], axis=0))
        for ck in CHECKPOINT_TYPES
    }
    min_fold_std_by_ckpt: dict[CheckpointType, float] = {
        ck: min(test_fold_stds[ck]) if test_fold_stds[ck] else 0.0 for ck in CHECKPOINT_TYPES
    }
    return _StagedTrainingSummary(
        fold_records=tuple(fold_records),
        metrics=tuple(summaries),
        pooled_std_by_ckpt=pooled_std_by_ckpt,
        min_fold_std_by_ckpt=min_fold_std_by_ckpt,
        warnings=tuple(all_warnings),
    )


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
    if "eda" in report.modality_provenance:
        params["teacher_eda_encoder"] = report.modality_provenance["eda"].encoder_name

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
        eda_encoder=request.eda_encoder,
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


def _remove_path(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path, ignore_errors=True)
    else:
        path.unlink(missing_ok=True)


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
    """Audit-last transactional swap backing up all live artifacts before promotion."""
    live_audit = teacher_dir / TEACHER_AUDIT_FILENAME
    live_ckpt = teacher_dir / CHECKPOINTS_DIRNAME
    live_oof = teacher_dir / OOF_FILENAME
    live_latents = teacher_dir / LATENTS_FILENAME
    live_history = teacher_dir / HISTORY_FILENAME
    backup_dir = teacher_dir / f".backup_{run_uuid}"

    live_targets = (live_audit, live_ckpt, live_oof, live_latents, live_history)
    for target in live_targets:
        if target.is_symlink():
            msg = f"Refusing to overwrite symlink teacher artifact: {target}"
            raise TeacherError(msg)

    backup_dir.mkdir(parents=True, exist_ok=True)
    backed_up: list[tuple[Path, Path]] = []
    promoted: list[Path] = []
    try:
        # 1. Move all existing live artifacts into backup_dir (audit first so lock-free readers
        #    never observe mixed generations while swapping).
        for live_path in live_targets:
            if live_path.exists():
                bak_path = backup_dir / live_path.name
                os.replace(live_path, bak_path)
                backed_up.append((live_path, bak_path))

        # 2. Promote staged checkpoints/ and all three Parquet files.
        for staged_path, live_path in (
            (staged_ckpt, live_ckpt),
            (staged_oof, live_oof),
            (staged_latents, live_latents),
            (staged_history, live_history),
        ):
            os.replace(staged_path, live_path)
            promoted.append(live_path)

        # 3. Write teacher_audit.json LAST as the atomic commit marker.
        atomic_write_json(live_audit, final_report)
    except Exception as exc:
        live_audit.unlink(missing_ok=True)
        for live_path in promoted:
            _remove_path(live_path)

        rollback_ok = True
        audit_backup: tuple[Path, Path] | None = None
        for live_path, bak_path in reversed(backed_up):
            if live_path == live_audit:
                audit_backup = (live_path, bak_path)
                continue
            if bak_path.exists():
                _remove_path(live_path)
                try:
                    os.replace(bak_path, live_path)
                except OSError:
                    rollback_ok = False

        if rollback_ok and audit_backup is not None and audit_backup[1].exists():
            try:
                os.replace(audit_backup[1], audit_backup[0])
            except OSError:
                rollback_ok = False

        if rollback_ok:
            shutil.rmtree(backup_dir, ignore_errors=True)
        msg = (
            f"Atomic promotion of teacher artifacts failed "
            f"(rolled back={'complete' if rollback_ok else 'partial; backup preserved'}): {exc}"
        )
        raise TeacherError(msg) from exc

    # Delete backup only after the audit commit marker succeeded.
    shutil.rmtree(backup_dir, ignore_errors=True)
    return live_audit


def _finalize_post_promotion(
    *,
    request: TeacherPipelineRequest,
    ctx: TeacherResolvedContext,
    live_audit: Path,
    final_report: TeacherAuditReport,
    data_dir: Path,
    repo_root: Path,
    tracking_backend: TrackingBackend | None,
) -> TeacherAuditReport:
    """Query DVC status on promoted outputs, log MLflow run, and emit optional RunBundle."""
    updated = final_report
    audit_dirty = False

    if not request.skip_dvc and not request.synthetic:
        dvc_status, dvc_warn = check_dvc_status(
            ctx.dirs.teacher_dir,
            timeout_seconds=ctx.splits_cfg.dvc_status_timeout_seconds,
        )
        new_warnings = (*updated.warnings, dvc_warn) if dvc_warn else updated.warnings
        updated = updated.model_copy(update={"dvc_status": dvc_status, "warnings": new_warnings})
        audit_dirty = True

    if audit_dirty:
        atomic_write_json(live_audit, updated)

    if not request.skip_cloud and not request.emit_run_bundle:
        run_id = _emit_mlflow_tracking(
            config=request.config,
            teacher_cfg=ctx.teacher_cfg,
            report=updated,
            audit_path=live_audit,
            repo_root=repo_root,
            tracking_backend=tracking_backend,
        )
        if run_id is not None:
            updated = updated.model_copy(update={"mlflow_run_id": run_id})
            atomic_write_json(live_audit, updated)

    if request.emit_run_bundle:
        _emit_run_bundle_file(
            request=request,
            data_dir=data_dir,
            audit_path=live_audit,
            report=updated,
            repo_root=repo_root,
        )

    return updated


def run_teacher_pipeline(
    request: TeacherPipelineRequest,
    *,
    tracking_backend: TrackingBackend | None = None,
) -> TeacherAuditReport:
    """Train, stage-verify, atomically promote, and track multimodal/EEG-only teacher."""
    ctx = resolve_dirs_from_request(request)
    cfg = request.config
    repo_root = (request.repo_root if request.repo_root is not None else Path.cwd()).resolve()
    data_dir = (request.data_dir if request.data_dir is not None else cfg.paths.data_dir).resolve()
    effective_backend = request.reported_backend or request.backend
    teacher_config_hash = compute_teacher_config_hash(ctx.teacher_cfg)
    lock_warnings: list[str] = []

    ctx.dirs.teacher_dir.mkdir(parents=True, exist_ok=True)

    with pipeline_lock(
        ctx.dirs.teacher_dir / TEACHER_LOCK_FILENAME,
        timeout_seconds=ctx.splits_cfg.lock_timeout_seconds,
        stale_ttl_seconds=ctx.splits_cfg.stale_lock_ttl_seconds,
        warnings=lock_warnings,
        error_cls=TeacherError,
    ):
        cached = _is_fresh_cache_hit(
            request=request,
            teacher_cfg=ctx.teacher_cfg,
            encoders_by_mod=ctx.encoders_by_modality,
            teacher_config_hash=teacher_config_hash,
        )
        if cached is not None:
            cached_report = cached.model_copy(update={"cache_hit": True})
            if request.emit_run_bundle:
                _emit_run_bundle_file(
                    request=request,
                    data_dir=data_dir,
                    audit_path=ctx.dirs.teacher_dir / TEACHER_AUDIT_FILENAME,
                    report=cached_report,
                    repo_root=repo_root,
                )
            return cached_report

        start_time = time.perf_counter()
        inputs = load_teacher_inputs(
            dirs=ctx.dirs,
            dataset=request.dataset,
            dataset_cfg=ctx.dataset_cfg,
            splits_cfg=ctx.splits_cfg,
            teacher_cfg=ctx.teacher_cfg,
            encoders_by_modality=ctx.encoders_by_modality,
            synthetic=request.synthetic,
            strict_full=request.strict_full,
        )
        fold_trainer = _load_fold_trainer(request.trainer)
        modality_dims: dict[Modality, int] = {
            m: inputs.modality_inputs[m].embedding_dim for m in ctx.teacher_cfg.modalities
        }
        param_count = expected_param_count(
            ctx.teacher_cfg.modalities,
            modality_dims,
            proj_dim=ctx.teacher_cfg.proj_dim,
            latent_dim=ctx.teacher_cfg.latent_dim,
        )
        if param_count > ctx.teacher_cfg.max_param_count:
            msg = (
                f"Teacher parameter count ({param_count:,}) exceeds "
                f"max_param_count ({ctx.teacher_cfg.max_param_count:,})"
            )
            raise TeacherError(msg)

        run_uuid = uuid.uuid4().hex[:12]
        staged_ckpt = ctx.dirs.teacher_dir / f"checkpoints.staging_{run_uuid}"
        staged_oof = ctx.dirs.teacher_dir / f".staging_{run_uuid}_{OOF_FILENAME}"
        staged_latents = ctx.dirs.teacher_dir / f".staging_{run_uuid}_{LATENTS_FILENAME}"
        staged_history = ctx.dirs.teacher_dir / f".staging_{run_uuid}_{HISTORY_FILENAME}"

        try:
            staged_ckpt.mkdir(parents=True, exist_ok=True)
            staged_summary = _train_and_write_staged_artifacts(
                inputs=inputs,
                splits_cfg=ctx.splits_cfg,
                teacher_cfg=ctx.teacher_cfg,
                modality_dims=modality_dims,
                base_seed=cfg.seed,
                fold_trainer=fold_trainer,
                staged_ckpt=staged_ckpt,
                staged_oof=staged_oof,
                staged_latents=staged_latents,
                staged_history=staged_history,
                initial_warnings=lock_warnings,
            )
            elapsed_sec = max(time.perf_counter() - start_time, 1e-6)
            candidate_report = TeacherAuditReport(
                dataset=request.dataset,
                mode=ctx.teacher_cfg.mode,
                model_name=ctx.teacher_cfg.model_name,
                trainer=request.trainer,
                backend=effective_backend,
                modalities=ctx.teacher_cfg.modalities,
                modality_provenance={
                    m: inputs.modality_inputs[m].provenance for m in ctx.teacher_cfg.modalities
                },
                latent_dim=ctx.teacher_cfg.latent_dim,
                proj_dim=ctx.teacher_cfg.proj_dim,
                param_count=param_count,
                max_epochs=ctx.teacher_cfg.max_epochs,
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
                fold_records=staged_summary.fold_records,
                metrics=staged_summary.metrics,
                latent_median_std_by_checkpoint=staged_summary.pooled_std_by_ckpt,
                latent_min_fold_median_std_by_checkpoint=staged_summary.min_fold_std_by_ckpt,
                hardware=probe_hardware_telemetry(),
                cache_hit=False,
                elapsed_sec=elapsed_sec,
                dvc_status="skipped",
                mlflow_run_id=None,
                passed=False,
                errors=(),
                warnings=staged_summary.warnings,
            )

            staged_res = evaluate_teacher_dir(
                inputs=inputs,
                splits_cfg=ctx.splits_cfg,
                teacher_cfg=ctx.teacher_cfg,
                dataset=request.dataset,
                synthetic=request.synthetic,
                candidate_report=candidate_report,
                artifact_paths=TeacherArtifactPaths(
                    checkpoints_dir=staged_ckpt,
                    oof_path=staged_oof,
                    latents_path=staged_latents,
                    history_path=staged_history,
                    audit_path=None,
                ),
                check_dvc=False,
            )
            if not staged_res.passed:
                msg = f"Staged teacher verification failed: {'; '.join(staged_res.errors)}"
                raise TeacherError(msg)

            final_report = candidate_report.model_copy(
                update={"passed": True, "warnings": staged_res.warnings}
            )
            live_audit = _promote_staged_outputs(
                teacher_dir=ctx.dirs.teacher_dir,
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

        return _finalize_post_promotion(
            request=request,
            ctx=ctx,
            live_audit=live_audit,
            final_report=final_report,
            data_dir=data_dir,
            repo_root=repo_root,
            tracking_backend=tracking_backend,
        )
