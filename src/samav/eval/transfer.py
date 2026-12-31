"""Pure-NumPy zero-shot cross-dataset transfer orchestrator & 4-gate verifier (P1-S15).

Layer isolation: zero imports from torch, safetensors, scipy, sklearn, pandas, or samav.teacher.
Zero-leakage guarantee: never reads target splits/<target>/ or target normalized/<target>/.
"""

import contextlib
import hashlib
import json
import logging
import math
import os
import re
import shutil
import time
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from numpy.typing import NDArray
from pydantic import ValidationError

from samav.compute.runtime import atomic_write_json, read_bounded_json, utc_now_iso
from samav.config.schema import (
    SAFE_IDENTIFIER_PATTERN,
    BaselineTarget,
    CheckpointType,
    EncoderName,
    EvalConfig,
    EvalModelName,
    Modality,
    SamavConfig,
    SplitProtocol,
    TrackingConfig,
    TransferMode,
    _validate_safe_rel_posix_path,
)
from samav.data.schemas import DvcStatus
from samav.data.verifier import check_dvc_status
from samav.errors import ComputeError, EvaluationError, SamavError
from samav.eval._io import (
    CONCORDANCE_ARROW_SCHEMA,
    EVAL_MANIFEST_COLUMNS,
    assert_arrow_float_column,
    assert_arrow_int_column,
    assert_arrow_string_column,
    check_not_symlink_dir,
    check_regular_bounded_file,
    read_bounded_eval_parquet_and_sha256,
    write_concordance_parquet,
)
from samav.eval._safetensors_infer import (
    GeluMode,
    expected_teacher_tensor_shapes,
    forward_teacher_numpy,
    read_verified_f32_safetensors,
    sigmoid_f64,
)
from samav.eval.bootstrap import (
    PairedBootstrapRequest,
    build_subject_weight_matrix,
    paired_subject_bootstrap_with_candidate_ci,
)
from samav.eval.concordance import (
    ConcordanceManifest,
    ConcordanceSliceRequest,
    _compute_subset_counts_and_deltas,
    compute_concordance_slice,
    load_concordance_manifest,
)
from samav.eval.schemas import (
    EVAL_PROTOCOLS,
    EVAL_TARGETS,
    TEACHER_CHECKPOINTS,
    TEACHER_MODE_TO_MODEL_NAME,
    TRANSFER_AUDIT_FILENAME,
    TRANSFER_BOOTSTRAP_FILENAME,
    TRANSFER_CONCORDANCE_FILENAME,
    TRANSFER_EXPECTED_FILES,
    TRANSFER_PREDICTIONS_FILENAME,
    ConcordanceAuditResult,
    TransferAuditReport,
    TransferBootstrapResult,
    TransferDryRunPlan,
    TransferGateSummary,
    TransferModalityParityRecord,
    TransferPredictionRow,
    TransferVerificationResult,
    UpstreamEmbeddingProvenance,
    UpstreamNormProvenance,
    UpstreamTransferFoldRecord,
    UpstreamTransferTeacherProvenance,
    transfer_lock_path,
)
from samav.splits.verifier import compute_file_sha256
from samav.tracking.mlflow_client import TrackedRunRequest, TrackingBackend, mlflow_run
from samav.utils.locking import pipeline_lock
from samav.utils.provenance import get_git_sha, hash_config

logger = logging.getLogger(__name__)

_SAFE_ID_RE: Final[re.Pattern[str]] = re.compile(SAFE_IDENTIFIER_PATTERN)
_TEACHER_AUDIT_FILENAME: Final[str] = "teacher_audit.json"
_NORM_AUDIT_FILENAME: Final[str] = "normalization_audit.json"
_FOLD_STATS_FILENAME: Final[str] = "fold_stats.parquet"
_EMB_AUDIT_FILENAME: Final[str] = "embedding_audit.json"
_WIN_EMB_FILENAME: Final[str] = "window_embeddings.parquet"
_BASE_EMB_FILENAME: Final[str] = "baseline_embeddings.parquet"

_PROTO_SHORT: Final[dict[str, str]] = {"loso": "loso", "lso": "lso", "bi_disjoint": "bi_disj"}
_CKPT_SHORT: Final[dict[str, str]] = {"vk": "vk", "final": "fin"}
_MODEL_SHORT: Final[dict[str, str]] = {
    "multimodal_teacher": "mm_t",
    "eeg_only_teacher": "eeg_t",
    "chance_baseline": "ch",
}
_TARGET_SHORT: Final[dict[str, str]] = {"valence": "v", "arousal": "a", "stress": "s"}

TRANSFER_PREDICTIONS_ARROW_SCHEMA: Final[pa.Schema] = pa.schema(
    [
        pa.field("source_protocol", pa.string(), nullable=False),
        pa.field("model_name", pa.string(), nullable=False),
        pa.field("checkpoint_type", pa.string(), nullable=False),
        pa.field("target", pa.string(), nullable=False),
        pa.field("window_id", pa.int64(), nullable=False),
        pa.field("subject_id", pa.string(), nullable=False),
        pa.field("n_source_folds", pa.int64(), nullable=False),
        pa.field("y_true", pa.int64(), nullable=False),
        pa.field("y_prob", pa.float64(), nullable=False),
        pa.field("y_pred", pa.int64(), nullable=False),
    ]
)

TRANSFER_BOOTSTRAP_ARROW_SCHEMA: Final[pa.Schema] = pa.schema(
    [
        pa.field("source_protocol", pa.string(), nullable=False),
        pa.field("checkpoint_type", pa.string(), nullable=False),
        pa.field("candidate_model", pa.string(), nullable=False),
        pa.field("reference_model", pa.string(), nullable=False),
        pa.field("target", pa.string(), nullable=False),
        pa.field("metric", pa.string(), nullable=False),
        pa.field("n_subjects", pa.int64(), nullable=False),
        pa.field("n_windows", pa.int64(), nullable=False),
        pa.field("candidate_score", pa.float64(), nullable=False),
        pa.field("candidate_ci_low", pa.float64(), nullable=False),
        pa.field("candidate_ci_high", pa.float64(), nullable=False),
        pa.field("reference_score", pa.float64(), nullable=False),
        pa.field("delta_obs", pa.float64(), nullable=False),
        pa.field("ci_low", pa.float64(), nullable=False),
        pa.field("ci_high", pa.float64(), nullable=False),
        pa.field("p_value_one_sided", pa.float64(), nullable=False),
        pa.field("valid_replicates", pa.int64(), nullable=False),
        pa.field("passed", pa.bool_(), nullable=False),
    ]
)


@dataclass(frozen=True, slots=True)
class TransferPipelineRequest:
    """Validated inputs for dry-run planning or executing zero-shot transfer."""

    config: SamavConfig
    source_dataset: str
    target_dataset: str
    modes: tuple[TransferMode, ...] | None = None
    expected_trainer: Literal["torch", "mock"] | None = None
    eeg_encoder: EncoderName | None = None
    ppg_encoder: EncoderName | None = None
    synthetic: bool = False
    strict_full: bool = False
    force: bool = False
    skip_cloud: bool = False
    skip_dvc: bool = False
    data_dir: Path | None = None
    source_data_dir: Path | None = None
    target_data_dir: Path | None = None
    transfer_dir: Path | None = None


@dataclass(frozen=True, slots=True)
class TransferArtifactPaths:
    """Explicit file paths allowing evaluate_transfer_dir() to check staged or live outputs."""

    predictions_path: Path
    bootstrap_path: Path
    concordance_path: Path
    audit_path: Path | None = None


@dataclass(frozen=True, slots=True)
class _LoadedTransferInputs:
    source_dataset: str
    target_dataset: str
    evaluated_modes: tuple[TransferMode, ...]
    trainer: Literal["torch", "mock"]
    is_synthetic: bool
    source_data_dir: Path
    target_data_dir: Path
    transfer_dir: Path
    target_manifest_path: Path
    source_manifest_sha256: str
    target_manifest_sha256: str
    source_teacher_dirs: dict[TransferMode, Path]
    source_teacher_audits: dict[TransferMode, UpstreamTransferTeacherProvenance]
    source_teacher_audit_sha256_by_mode: dict[TransferMode, str]
    target_embedding_audit_sha256_by_modality: dict[Modality, str]
    source_folds_by_protocol: dict[SplitProtocol, tuple[int, ...]]
    fold_records_by_mode_proto: dict[
        tuple[TransferMode, SplitProtocol], tuple[UpstreamTransferFoldRecord, ...]
    ]
    source_fold_stats_by_mod: dict[
        Modality, dict[tuple[SplitProtocol, int], tuple[NDArray[np.float32], NDArray[np.float32]]]
    ]
    target_x_by_mod: dict[Modality, NDArray[np.float32]]
    target_window_ids: NDArray[np.int64]
    target_subject_ids: tuple[str, ...]
    target_labels_by_target: dict[BaselineTarget, NDArray[np.int64]]
    target_subjects_map: dict[int, str]
    target_labels_maps: dict[BaselineTarget, dict[int, int]]
    target_n_subjects: int
    target_n_windows: int
    modality_parity: dict[Modality, TransferModalityParityRecord]
    warnings: tuple[str, ...] = ()


def resolve_transfer_paths(
    *,
    config: SamavConfig,
    source_dataset: str,
    target_dataset: str,
    synthetic: bool,
    data_dir: Path | None = None,
    source_data_dir: Path | None = None,
    target_data_dir: Path | None = None,
    transfer_dir: Path | None = None,
) -> tuple[Path, Path, Path]:
    """Resolve (source_data_dir, target_data_dir, transfer_dir) from config and overrides."""
    if config.eval is None:
        msg = "SamavConfig.eval is required for zero-shot transfer"
        raise EvaluationError(msg)
    base_data = (data_dir if data_dir is not None else config.paths.data_dir).resolve()
    src_dir = (source_data_dir if source_data_dir is not None else base_data).resolve()
    tgt_dir = (target_data_dir if target_data_dir is not None else base_data).resolve()
    if transfer_dir is not None:
        out_dir = transfer_dir.resolve()
    else:
        sub = config.eval.synthetic_transfer_subdir if synthetic else config.eval.transfer_subdir
        out_dir = (base_data / sub / f"{source_dataset}_to_{target_dataset}").resolve()
    return src_dir, tgt_dir, out_dir


def _check_transfer_dir_hierarchy(transfer_dir: Path) -> None:
    check_not_symlink_dir(transfer_dir.parent, label="transfer_dir parent")
    check_not_symlink_dir(transfer_dir, label="transfer_dir")


def compute_transfer_config_hash(
    *,
    eval_cfg: EvalConfig,
    seed: int,
    source_dataset: str,
    target_dataset: str,
    evaluated_modes: tuple[TransferMode, ...],
    trainer: Literal["torch", "mock"],
    source_folds_by_protocol: Mapping[SplitProtocol, Sequence[int]],
) -> str:
    """Compute canonical SHA-256 digest of transfer policy, eval policy, and source scope."""
    payload = {
        "transfer_modes": list(eval_cfg.transfer_modes),
        "transfer_pred_threshold": eval_cfg.transfer_pred_threshold,
        "transfer_require_vs_eeg_only": eval_cfg.transfer_require_vs_eeg_only,
        "transfer_require_concordance": eval_cfg.transfer_require_concordance,
        "transfer_target_caveats": list(eval_cfg.transfer_target_caveats),
        "transfer_max_checkpoint_bytes": eval_cfg.transfer_max_checkpoint_bytes,
        "transfer_max_windows": eval_cfg.transfer_max_windows,
        "transfer_max_subjects": eval_cfg.transfer_max_subjects,
        "transfer_max_source_folds": eval_cfg.transfer_max_source_folds,
        "n_bootstrap": eval_cfg.n_bootstrap,
        "ci_level": eval_cfg.ci_level,
        "min_valid_replicate_ratio": eval_cfg.min_valid_replicate_ratio,
        "primary_metric": eval_cfg.primary_metric,
        "reported_metrics": list(eval_cfg.reported_metrics),
        "bootstrap_gating_targets": list(eval_cfg.bootstrap_gating_targets),
        "gating_checkpoints": list(eval_cfg.gating_checkpoints),
        "concordance_enabled": eval_cfg.concordance_enabled,
        "concordance_min_delta": eval_cfg.concordance_min_delta,
        "concordance_metric": eval_cfg.concordance_metric,
        "concordance_reported_metrics": list(eval_cfg.concordance_reported_metrics),
        "concordance_gating_targets": list(eval_cfg.concordance_gating_targets),
        "concordance_aggregation": eval_cfg.concordance_aggregation,
        "concordance_require_ci_low_positive": eval_cfg.concordance_require_ci_low_positive,
        "metric_verify_atol": eval_cfg.metric_verify_atol,
        "seed": int(seed),
        "source_dataset": source_dataset,
        "target_dataset": target_dataset,
        "evaluated_modes": list(evaluated_modes),
        "trainer": trainer,
        "source_folds_by_protocol": {
            proto: [int(fid) for fid in source_folds_by_protocol[proto]]
            for proto in sorted(source_folds_by_protocol)
        },
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _compute_window_ids_sha256(window_ids: NDArray[np.int64]) -> str:
    """Match samav.embeddings.verifier.compute_window_ids_sha256 (newline-delimited ASCII)."""
    digest = hashlib.sha256()
    for wid in sorted(int(w) for w in window_ids.tolist()):
        digest.update(f"{wid}\n".encode("ascii"))
    return digest.hexdigest()


def _extract_emb_matrix(
    table: pa.Table,
    *,
    embedding_dim: int,
    label: str,
) -> NDArray[np.float32]:
    dim_cols = [f"emb_{i}" for i in range(embedding_dim)]
    for col in dim_cols:
        if col not in table.column_names:
            msg = f"{label} missing required column {col!r}"
            raise EvaluationError(msg)
        if table.column(col).null_count > 0:
            msg = f"{label} contains null values in column {col!r}"
            raise EvaluationError(msg)
        assert_arrow_float_column(table, col, label=label)
    cols = [table.column(c).to_numpy(zero_copy_only=False).astype(np.float32) for c in dim_cols]
    mat = np.column_stack(cols).astype(np.float32, copy=False)
    if not bool(np.all(np.isfinite(mat))):
        msg = f"{label} contains NaN or Inf embedding values"
        raise EvaluationError(msg)
    return mat


def _load_target_manifest(
    *,
    manifest_path: Path,
    max_manifest_bytes: int,
    eval_cfg: EvalConfig,
    strict_full: bool,
    config: SamavConfig,
    is_synthetic: bool,
) -> tuple[
    str,
    NDArray[np.int64],
    tuple[str, ...],
    dict[BaselineTarget, NDArray[np.int64]],
    dict[int, str],
    dict[BaselineTarget, dict[int, int]],
    int,
    int,
]:
    table, manifest_sha = read_bounded_eval_parquet_and_sha256(
        manifest_path,
        max_bytes=max_manifest_bytes,
        label="target manifest.parquet",
        columns=EVAL_MANIFEST_COLUMNS,
    )
    for col in EVAL_MANIFEST_COLUMNS:
        if col not in table.column_names:
            msg = f"Target manifest.parquet missing column {col!r}"
            raise EvaluationError(msg)
        if table.column(col).null_count > 0:
            msg = f"Target manifest.parquet contains nulls in column {col!r}"
            raise EvaluationError(msg)
    for col in ("window_id", "valence_bin", "arousal_bin"):
        assert_arrow_int_column(table, col, label="target manifest.parquet")
    for col in ("subject_id", "quadrant"):
        assert_arrow_string_column(table, col, label="target manifest.parquet")

    table_sorted = table.sort_by([("window_id", "ascending")])
    wids_list = table_sorted.column("window_id").cast(pa.int64()).to_pylist()
    if len(set(wids_list)) != len(wids_list):
        msg = "Target manifest.parquet contains duplicate window_id values"
        raise EvaluationError(msg)
    subjs_list = [str(s) for s in table_sorted.column("subject_id").to_pylist()]
    vals_list = [int(v) for v in table_sorted.column("valence_bin").cast(pa.int64()).to_pylist()]
    aros_list = [int(a) for a in table_sorted.column("arousal_bin").cast(pa.int64()).to_pylist()]
    quads_list = [str(q) for q in table_sorted.column("quadrant").to_pylist()]
    stress_list = [1 if q == "HALV" else 0 for q in quads_list]

    n_windows = len(wids_list)
    n_subjects = len(set(subjs_list))
    if n_subjects < 2 or n_windows < 2:
        msg = f"Target manifest needs >=2 subjects & windows, got {n_subjects}/{n_windows}"
        raise EvaluationError(msg)
    if n_windows > eval_cfg.transfer_max_windows:
        msg = (
            f"Target window count ({n_windows}) exceeds "
            f"transfer_max_windows ({eval_cfg.transfer_max_windows})"
        )
        raise EvaluationError(msg)
    if n_subjects > eval_cfg.transfer_max_subjects:
        msg = (
            f"Target subject count ({n_subjects}) exceeds "
            f"transfer_max_subjects ({eval_cfg.transfer_max_subjects})"
        )
        raise EvaluationError(msg)

    if (strict_full or not is_synthetic) and config.dataset is not None:
        ds_cfg = config.dataset
        windows_per_trial = ((ds_cfg.trial_sec - ds_cfg.window_sec) // ds_cfg.step_sec) + 1
        expected_windows = ds_cfg.resolved_expected_total_trials * windows_per_trial
        if n_subjects != ds_cfg.expected_subjects or n_windows != expected_windows:
            msg = (
                f"Target manifest count mismatch: got ({n_subjects} subj, {n_windows} win), "
                f"expected ({ds_cfg.expected_subjects} subj, {expected_windows} win)"
            )
            raise EvaluationError(msg)

    wids_arr = np.asarray(wids_list, dtype=np.int64)
    labels_arr: dict[BaselineTarget, NDArray[np.int64]] = {
        "valence": np.asarray(vals_list, dtype=np.int64),
        "arousal": np.asarray(aros_list, dtype=np.int64),
        "stress": np.asarray(stress_list, dtype=np.int64),
    }
    subj_map = dict(zip(wids_list, subjs_list, strict=True))
    labels_map: dict[BaselineTarget, dict[int, int]] = {
        "valence": dict(zip(wids_list, vals_list, strict=True)),
        "arousal": dict(zip(wids_list, aros_list, strict=True)),
        "stress": dict(zip(wids_list, stress_list, strict=True)),
    }
    return (
        manifest_sha,
        wids_arr,
        tuple(subjs_list),
        labels_arr,
        subj_map,
        labels_map,
        n_subjects,
        n_windows,
    )


def _load_source_fold_stats(
    *,
    fold_stats_path: Path,
    embedding_dim: int,
    expected_sha256: str,
    max_parquet_bytes: int,
    source_folds_by_protocol: Mapping[SplitProtocol, tuple[int, ...]],
) -> dict[tuple[SplitProtocol, int], tuple[NDArray[np.float32], NDArray[np.float32]]]:
    table, actual_sha = read_bounded_eval_parquet_and_sha256(
        fold_stats_path,
        max_bytes=max_parquet_bytes,
        label=f"source {_FOLD_STATS_FILENAME}",
    )
    if actual_sha != expected_sha256:
        msg = f"Source {_FOLD_STATS_FILENAME} SHA-256 drift at {fold_stats_path}"
        raise EvaluationError(msg)
    for col in ("protocol", "fold_id"):
        if col not in table.column_names or table.column(col).null_count > 0:
            msg = f"Source fold_stats missing or null column {col!r}"
            raise EvaluationError(msg)
    assert_arrow_string_column(table, "protocol", label="source fold_stats")
    assert_arrow_int_column(table, "fold_id", label="source fold_stats")
    mean_cols = [f"mean_{i}" for i in range(embedding_dim)]
    std_cols = [f"std_{i}" for i in range(embedding_dim)]
    for col in (*mean_cols, *std_cols):
        if col not in table.column_names or table.column(col).null_count > 0:
            msg = f"Source fold_stats missing or null column {col!r}"
            raise EvaluationError(msg)
        assert_arrow_float_column(table, col, label="source fold_stats")

    protos = table.column("protocol").to_pylist()
    fids = table.column("fold_id").cast(pa.int64()).to_pylist()
    means_mat = np.column_stack(
        [table.column(c).to_numpy(zero_copy_only=False).astype(np.float32) for c in mean_cols]
    )
    stds_mat = np.column_stack(
        [table.column(c).to_numpy(zero_copy_only=False).astype(np.float32) for c in std_cols]
    )
    stats_map: dict[tuple[SplitProtocol, int], tuple[NDArray[np.float32], NDArray[np.float32]]] = {}
    for row_idx, (proto, fid) in enumerate(zip(protos, fids, strict=True)):
        key = (proto, int(fid))
        if key in stats_map:
            msg = f"Duplicate (protocol, fold_id) {key!r} in source fold_stats"
            raise EvaluationError(msg)
        m_vec = np.ascontiguousarray(means_mat[row_idx], dtype=np.float32)
        s_vec = np.ascontiguousarray(stds_mat[row_idx], dtype=np.float32)
        if not bool(np.all(np.isfinite(m_vec))) or not bool(np.all(np.isfinite(s_vec))):
            msg = f"Non-finite mean/std in source fold_stats for {key!r}"
            raise EvaluationError(msg)
        if bool(np.any(s_vec <= 0.0)):
            msg = f"Non-positive std in source fold_stats for {key!r}"
            raise EvaluationError(msg)
        stats_map[key] = (m_vec, s_vec)

    for proto, fold_ids in source_folds_by_protocol.items():
        for fid in fold_ids:
            if (proto, fid) not in stats_map:
                msg = f"Missing source fold_stats row for ({proto!r}, {fid})"
                raise EvaluationError(msg)
    return stats_map


def _load_target_modality_matrix(
    *,
    emb_dir: Path,
    embedding_dim: int,
    apply_centering: bool,
    target_window_ids: NDArray[np.int64],
    target_subject_ids: tuple[str, ...],
    max_parquet_bytes: int,
) -> tuple[NDArray[np.float32], str, str | None]:
    win_path = emb_dir / _WIN_EMB_FILENAME
    win_table, win_sha = read_bounded_eval_parquet_and_sha256(
        win_path,
        max_bytes=max_parquet_bytes,
        label=f"target {_WIN_EMB_FILENAME}",
    )
    for col in ("window_id", "subject_id"):
        if col not in win_table.column_names or win_table.column(col).null_count > 0:
            msg = f"Target {_WIN_EMB_FILENAME} missing or null column {col!r}"
            raise EvaluationError(msg)
    assert_arrow_int_column(win_table, "window_id", label=f"target {_WIN_EMB_FILENAME}")
    assert_arrow_string_column(win_table, "subject_id", label=f"target {_WIN_EMB_FILENAME}")
    win_sorted = win_table.sort_by([("window_id", "ascending")])
    emb_wids = np.asarray(
        win_sorted.column("window_id").to_numpy(zero_copy_only=False), dtype=np.int64
    )
    if not np.array_equal(emb_wids, target_window_ids):
        msg = f"Target {_WIN_EMB_FILENAME} window_ids mismatch target manifest"
        raise EvaluationError(msg)
    emb_subjs = tuple(str(s) for s in win_sorted.column("subject_id").to_pylist())
    if emb_subjs != target_subject_ids:
        msg = f"Target {_WIN_EMB_FILENAME} subject_ids mismatch target manifest"
        raise EvaluationError(msg)
    win_mat = _extract_emb_matrix(
        win_sorted,
        embedding_dim=embedding_dim,
        label=f"target {_WIN_EMB_FILENAME}",
    )

    if not apply_centering:
        return np.ascontiguousarray(win_mat, dtype=np.float32), win_sha, None

    base_path = emb_dir / _BASE_EMB_FILENAME
    base_table, base_sha = read_bounded_eval_parquet_and_sha256(
        base_path,
        max_bytes=max_parquet_bytes,
        label=f"target {_BASE_EMB_FILENAME}",
    )
    if (
        "subject_id" not in base_table.column_names
        or base_table.column("subject_id").null_count > 0
    ):
        msg = f"Target {_BASE_EMB_FILENAME} missing or null subject_id"
        raise EvaluationError(msg)
    assert_arrow_string_column(base_table, "subject_id", label=f"target {_BASE_EMB_FILENAME}")
    base_subjs = [str(s) for s in base_table.column("subject_id").to_pylist()]
    base_mat = _extract_emb_matrix(
        base_table,
        embedding_dim=embedding_dim,
        label=f"target {_BASE_EMB_FILENAME}",
    )
    accum: dict[str, list[NDArray[np.float64]]] = {}
    for row_idx, subj in enumerate(base_subjs):
        accum.setdefault(subj, []).append(base_mat[row_idx].astype(np.float64))
    centroids: dict[str, NDArray[np.float32]] = {}
    for subj, vecs in accum.items():
        centroids[subj] = np.mean(np.vstack(vecs), axis=0, dtype=np.float64).astype(np.float32)

    missing_subjs = sorted(set(target_subject_ids) - set(centroids.keys()))
    if missing_subjs:
        msg = f"Target {_BASE_EMB_FILENAME} missing resting baselines for: {missing_subjs[:5]}"
        raise EvaluationError(msg)

    centered = np.empty_like(win_mat, dtype=np.float32)
    for row_idx, subj in enumerate(target_subject_ids):
        diff64 = win_mat[row_idx].astype(np.float64) - centroids[subj].astype(np.float64)
        centered[row_idx] = diff64.astype(np.float32)
    return np.ascontiguousarray(centered, dtype=np.float32), win_sha, base_sha


def _validate_dataset_pair(source_dataset: str, target_dataset: str) -> None:
    if not _SAFE_ID_RE.fullmatch(source_dataset):
        msg = f"Invalid source_dataset {source_dataset!r}: must match {SAFE_IDENTIFIER_PATTERN}"
        raise EvaluationError(msg)
    if not _SAFE_ID_RE.fullmatch(target_dataset):
        msg = f"Invalid target_dataset {target_dataset!r}: must match {SAFE_IDENTIFIER_PATTERN}"
        raise EvaluationError(msg)
    if source_dataset == target_dataset:
        msg = f"source_dataset and target_dataset must differ (got {source_dataset!r})"
        raise EvaluationError(msg)


def _validate_safe_checkpoint_path(
    teacher_dir: Path,
    rel_path: str,
) -> Path:
    try:
        clean_rel = _validate_safe_rel_posix_path(rel_path, field_name="checkpoint_rel_path")
    except ValueError as exc:
        msg = f"Unsafe checkpoint relative path: {exc}"
        raise EvaluationError(msg) from exc
    resolved_dir = teacher_dir.resolve()
    ckpt_path = (teacher_dir / clean_rel).resolve()
    if not ckpt_path.is_relative_to(resolved_dir):
        msg = f"Checkpoint path escapes source teacher_dir: {rel_path!r}"
        raise EvaluationError(msg)
    return ckpt_path


def _load_source_teacher_audits(
    *,
    src_dir: Path,
    source_dataset: str,
    evaluated_modes: tuple[TransferMode, ...],
    expected_trainer: Literal["torch", "mock"] | None,
    eeg_encoder: EncoderName | None,
    ppg_encoder: EncoderName | None,
    synthetic: bool,
    teacher_subdir: str,
    eval_cfg: EvalConfig,
) -> tuple[
    Literal["torch", "mock"],
    str,
    dict[TransferMode, Path],
    dict[TransferMode, UpstreamTransferTeacherProvenance],
    dict[TransferMode, str],
    dict[SplitProtocol, tuple[int, ...]],
    dict[tuple[TransferMode, SplitProtocol], tuple[UpstreamTransferFoldRecord, ...]],
]:
    teacher_root = src_dir / teacher_subdir / source_dataset
    check_not_symlink_dir(teacher_root, label="source teacher_root")

    source_teacher_dirs: dict[TransferMode, Path] = {}
    source_teacher_audits: dict[TransferMode, UpstreamTransferTeacherProvenance] = {}
    source_audit_shas: dict[TransferMode, str] = {}
    trainer_seen: Literal["torch", "mock"] | None = None
    source_manifest_sha: str | None = None
    source_folds_by_proto: dict[SplitProtocol, tuple[int, ...]] | None = None
    fold_records_by_mode_proto: dict[
        tuple[TransferMode, SplitProtocol], tuple[UpstreamTransferFoldRecord, ...]
    ] = {}

    for mode in evaluated_modes:
        t_dir = teacher_root / mode
        check_not_symlink_dir(t_dir, label=f"source teacher_dir ({mode})")
        audit_path = t_dir / _TEACHER_AUDIT_FILENAME
        check_regular_bounded_file(
            audit_path,
            max_bytes=eval_cfg.max_audit_json_bytes,
            label=f"source teacher_audit.json ({mode})",
        )
        try:
            audit = read_bounded_json(
                audit_path,
                UpstreamTransferTeacherProvenance,
                max_bytes=eval_cfg.max_audit_json_bytes,
            )
        except ComputeError as exc:
            msg = f"Invalid source teacher_audit.json ({mode}): {exc}"
            raise EvaluationError(msg) from exc

        if not audit.passed:
            msg = f"Source teacher_audit.json ({mode}) has passed=False"
            raise EvaluationError(msg)
        if audit.dataset != source_dataset:
            msg = (
                f"Source teacher dataset mismatch ({mode}): {audit.dataset!r} != {source_dataset!r}"
            )
            raise EvaluationError(msg)
        if audit.is_synthetic != synthetic:
            msg = (
                f"Source teacher is_synthetic mismatch ({mode}): "
                f"{audit.is_synthetic!r} != {synthetic!r}"
            )
            raise EvaluationError(msg)
        expected_model = TEACHER_MODE_TO_MODEL_NAME[mode]
        if audit.mode != mode or audit.model_name != expected_model:
            msg = (
                f"Source teacher mode/model mismatch: got ({audit.mode!r}, {audit.model_name!r}), "
                f"expected ({mode!r}, {expected_model!r})"
            )
            raise EvaluationError(msg)
        if expected_trainer is not None and audit.trainer != expected_trainer:
            msg = (
                f"Source teacher trainer mismatch ({mode}): "
                f"{audit.trainer!r} != expected {expected_trainer!r}"
            )
            raise EvaluationError(msg)
        if trainer_seen is None:
            trainer_seen = audit.trainer
        elif audit.trainer != trainer_seen:
            msg = f"Cross-mode trainer mismatch: {audit.trainer!r} != {trainer_seen!r}"
            raise EvaluationError(msg)

        if source_manifest_sha is None:
            source_manifest_sha = audit.manifest_sha256
        elif audit.manifest_sha256 != source_manifest_sha:
            msg = f"Source manifest_sha256 mismatch across modes ({mode})"
            raise EvaluationError(msg)

        # Validate optional CLI encoder assertion flags against provenance.
        for mod, asserted in (("eeg", eeg_encoder), ("ppg", ppg_encoder)):
            if asserted is not None and mod in audit.modality_provenance:
                actual_enc = audit.modality_provenance[mod].encoder_name
                if actual_enc != asserted:
                    msg = (
                        f"Source teacher encoder assertion failed for {mod!r}: "
                        f"provenance={actual_enc!r} != asserted={asserted!r}"
                    )
                    raise EvaluationError(msg)

        cur_folds: dict[SplitProtocol, tuple[int, ...]] = {}
        for proto in EVAL_PROTOCOLS:
            recs = sorted(
                (r for r in audit.fold_records if r.protocol == proto),
                key=lambda r: r.fold_id,
            )
            if not recs:
                msg = f"Source teacher ({mode}) missing fold records for protocol {proto!r}"
                raise EvaluationError(msg)
            if len(recs) > eval_cfg.transfer_max_source_folds:
                msg = (
                    f"Source fold count ({len(recs)}) for {mode}/{proto} exceeds "
                    f"transfer_max_source_folds ({eval_cfg.transfer_max_source_folds})"
                )
                raise EvaluationError(msg)
            fids = tuple(r.fold_id for r in recs)
            if len(set(fids)) != len(fids):
                msg = f"Duplicate fold_id in source teacher ({mode}/{proto})"
                raise EvaluationError(msg)
            for rec in recs:
                _validate_safe_checkpoint_path(t_dir, rec.vk_checkpoint_rel_path)
                _validate_safe_checkpoint_path(t_dir, rec.final_checkpoint_rel_path)
            cur_folds[proto] = fids
            fold_records_by_mode_proto[(mode, proto)] = tuple(recs)

        if source_folds_by_proto is None:
            source_folds_by_proto = cur_folds
        elif cur_folds != source_folds_by_proto:
            msg = f"Source fold IDs differ across modes ({mode})"
            raise EvaluationError(msg)

        source_teacher_dirs[mode] = t_dir
        source_teacher_audits[mode] = audit
        source_audit_shas[mode] = compute_file_sha256(audit_path)

    if len(evaluated_modes) == 2:
        mm_audit = source_teacher_audits["multimodal"]
        eeg_audit = source_teacher_audits["eeg_only"]
        shared = sorted(set(mm_audit.modalities) & set(eeg_audit.modalities))
        if not shared:
            msg = "Source multimodal and eeg_only teachers share zero modalities"
            raise EvaluationError(msg)
        for mod in shared:
            if mm_audit.modality_provenance[mod] != eeg_audit.modality_provenance[mod]:
                msg = f"Source modality_provenance mismatch across modes for {mod!r}"
                raise EvaluationError(msg)

    if trainer_seen is None or source_manifest_sha is None or source_folds_by_proto is None:
        msg = "No source teacher audits loaded for zero-shot transfer"
        raise EvaluationError(msg)
    return (
        trainer_seen,
        source_manifest_sha,
        source_teacher_dirs,
        source_teacher_audits,
        source_audit_shas,
        source_folds_by_proto,
        fold_records_by_mode_proto,
    )


def _load_transfer_inputs(request: TransferPipelineRequest) -> _LoadedTransferInputs:
    cfg = request.config
    if (
        cfg.eval is None
        or cfg.teacher is None
        or cfg.normalization is None
        or cfg.embeddings is None
    ):
        msg = "SamavConfig requires eval, teacher, normalization, and embeddings sections"
        raise EvaluationError(msg)
    eval_cfg = cfg.eval
    _validate_dataset_pair(request.source_dataset, request.target_dataset)
    evaluated_modes: tuple[TransferMode, ...] = (
        request.modes if request.modes is not None else eval_cfg.transfer_modes
    )
    if not evaluated_modes or len(set(evaluated_modes)) != len(evaluated_modes):
        msg = f"evaluated_modes must be non-empty and unique, got {evaluated_modes!r}"
        raise EvaluationError(msg)

    src_dir, tgt_dir, out_dir = resolve_transfer_paths(
        config=cfg,
        source_dataset=request.source_dataset,
        target_dataset=request.target_dataset,
        synthetic=request.synthetic,
        data_dir=request.data_dir,
        source_data_dir=request.source_data_dir,
        target_data_dir=request.target_data_dir,
        transfer_dir=request.transfer_dir,
    )
    _check_transfer_dir_hierarchy(out_dir)

    teacher_subdir = (
        cfg.teacher.synthetic_teacher_subdir if request.synthetic else cfg.teacher.teacher_subdir
    )
    (
        trainer,
        source_manifest_sha,
        source_teacher_dirs,
        source_teacher_audits,
        source_audit_shas,
        source_folds_by_proto,
        fold_records_by_mode_proto,
    ) = _load_source_teacher_audits(
        src_dir=src_dir,
        source_dataset=request.source_dataset,
        evaluated_modes=evaluated_modes,
        expected_trainer=request.expected_trainer,
        eeg_encoder=request.eeg_encoder,
        ppg_encoder=request.ppg_encoder,
        synthetic=request.synthetic,
        teacher_subdir=teacher_subdir,
        eval_cfg=eval_cfg,
    )

    primary_mode: TransferMode = (
        "multimodal" if "multimodal" in evaluated_modes else evaluated_modes[0]
    )
    active_modalities = source_teacher_audits[primary_mode].modalities
    primary_prov = source_teacher_audits[primary_mode].modality_provenance

    # Target manifest (strictly EVAL_MANIFEST_COLUMNS; never splits/ or normalized/).
    tgt_proc_subdir = "synthetic/processed" if request.synthetic else "processed"
    tgt_manifest_path = tgt_dir / tgt_proc_subdir / request.target_dataset / "manifest.parquet"
    check_not_symlink_dir(tgt_manifest_path.parent, label="target processed_dir")
    max_manifest_bytes = cfg.dataset.max_manifest_bytes if cfg.dataset is not None else 134_217_728
    (
        tgt_manifest_sha,
        tgt_wids,
        tgt_subjs,
        tgt_labels_arr,
        tgt_subj_map,
        tgt_labels_map,
        tgt_n_subj,
        tgt_n_win,
    ) = _load_target_manifest(
        manifest_path=tgt_manifest_path,
        max_manifest_bytes=max_manifest_bytes,
        eval_cfg=eval_cfg,
        strict_full=request.strict_full,
        config=cfg,
        is_synthetic=request.synthetic,
    )
    tgt_wids_sha = _compute_window_ids_sha256(tgt_wids)

    norm_subdir = (
        cfg.normalization.synthetic_normalized_subdir
        if request.synthetic
        else cfg.normalization.normalized_subdir
    )
    emb_subdir = (
        cfg.embeddings.synthetic_embeddings_subdir
        if request.synthetic
        else cfg.embeddings.embeddings_subdir
    )

    source_fold_stats_by_mod: dict[
        Modality, dict[tuple[SplitProtocol, int], tuple[NDArray[np.float32], NDArray[np.float32]]]
    ] = {}
    target_x_by_mod: dict[Modality, NDArray[np.float32]] = {}
    target_emb_audit_shas: dict[Modality, str] = {}
    modality_parity: dict[Modality, TransferModalityParityRecord] = {}

    for mod in active_modalities:
        prov = primary_prov[mod]
        enc = prov.encoder_name

        # Source normalization audit + fold_stats.parquet
        src_norm_dir = src_dir / norm_subdir / request.source_dataset / mod / enc
        check_not_symlink_dir(src_norm_dir, label=f"source norm dir ({mod})")
        norm_audit_path = src_norm_dir / _NORM_AUDIT_FILENAME
        check_regular_bounded_file(
            norm_audit_path,
            max_bytes=eval_cfg.max_audit_json_bytes,
            label=f"source {_NORM_AUDIT_FILENAME} ({mod})",
        )
        try:
            norm_audit = read_bounded_json(
                norm_audit_path,
                UpstreamNormProvenance,
                max_bytes=eval_cfg.max_audit_json_bytes,
            )
        except ComputeError as exc:
            msg = f"Invalid source {_NORM_AUDIT_FILENAME} ({mod}): {exc}"
            raise EvaluationError(msg) from exc

        if not norm_audit.passed or norm_audit.dataset != request.source_dataset:
            msg = f"Source normalization audit invalid/failed for {mod!r}"
            raise EvaluationError(msg)
        if norm_audit.is_synthetic != request.synthetic:
            msg = f"Source normalization is_synthetic mismatch for {mod!r}"
            raise EvaluationError(msg)
        if norm_audit.config_hash != prov.norm_audit_config_hash:
            msg = f"Source norm_audit_config_hash drift for {mod!r}"
            raise EvaluationError(msg)
        if (
            norm_audit.encoder_name != enc
            or norm_audit.embedding_dim != prov.embedding_dim
            or norm_audit.encoder_config_hash != prov.encoder_config_hash
            or norm_audit.apply_subject_baseline_centering != prov.apply_subject_baseline_centering
            or norm_audit.apply_fold_local_zscore != prov.apply_fold_local_zscore
        ):
            msg = f"Source normalization provenance mismatch for {mod!r}"
            raise EvaluationError(msg)

        src_norm_audit_sha = compute_file_sha256(norm_audit_path)
        fold_stats_path = src_norm_dir / _FOLD_STATS_FILENAME
        source_fold_stats_by_mod[mod] = _load_source_fold_stats(
            fold_stats_path=fold_stats_path,
            embedding_dim=prov.embedding_dim,
            expected_sha256=prov.fold_stats_sha256,
            max_parquet_bytes=eval_cfg.max_parquet_bytes,
            source_folds_by_protocol=source_folds_by_proto,
        )

        # Target embedding audit + window (+ optional baseline) embeddings
        tgt_emb_dir = tgt_dir / emb_subdir / request.target_dataset / mod / enc
        check_not_symlink_dir(tgt_emb_dir, label=f"target embedding dir ({mod})")
        emb_audit_path = tgt_emb_dir / _EMB_AUDIT_FILENAME
        check_regular_bounded_file(
            emb_audit_path,
            max_bytes=eval_cfg.max_audit_json_bytes,
            label=f"target {_EMB_AUDIT_FILENAME} ({mod})",
        )
        try:
            emb_audit = read_bounded_json(
                emb_audit_path,
                UpstreamEmbeddingProvenance,
                max_bytes=eval_cfg.max_audit_json_bytes,
            )
        except ComputeError as exc:
            msg = f"Invalid target {_EMB_AUDIT_FILENAME} ({mod}): {exc}"
            raise EvaluationError(msg) from exc

        if not emb_audit.passed:
            msg = f"Target embedding audit has passed=False for {mod!r}"
            raise EvaluationError(msg)
        if emb_audit.dataset != request.target_dataset or emb_audit.modality != mod:
            msg = f"Target embedding dataset/modality mismatch for {mod!r}"
            raise EvaluationError(msg)
        if emb_audit.is_synthetic != request.synthetic:
            msg = f"Target embedding is_synthetic mismatch for {mod!r}"
            raise EvaluationError(msg)
        if (
            emb_audit.encoder_name != enc
            or emb_audit.embedding_dim != prov.embedding_dim
            or emb_audit.encoder_config_hash != prov.encoder_config_hash
        ):
            msg = (
                f"Cross-dataset encoder parity mismatch for {mod!r}: "
                f"source=({enc}, dim={prov.embedding_dim}, hash={prov.encoder_config_hash[:12]}) "
                f"vs target=({emb_audit.encoder_name}, dim={emb_audit.embedding_dim}, "
                f"hash={emb_audit.encoder_config_hash[:12]})"
            )
            raise EvaluationError(msg)
        if emb_audit.manifest_sha256 != tgt_manifest_sha:
            msg = f"Target embedding manifest_sha256 drift for {mod!r}"
            raise EvaluationError(msg)
        if emb_audit.window_ids_sha256 != tgt_wids_sha:
            msg = f"Target embedding window_ids_sha256 drift for {mod!r}"
            raise EvaluationError(msg)
        if emb_audit.actual_subjects != tgt_n_subj or emb_audit.actual_windows != tgt_n_win:
            msg = f"Target embedding count mismatch for {mod!r}"
            raise EvaluationError(msg)

        target_emb_audit_sha = compute_file_sha256(emb_audit_path)
        target_x, win_sha, base_sha = _load_target_modality_matrix(
            emb_dir=tgt_emb_dir,
            embedding_dim=prov.embedding_dim,
            apply_centering=prov.apply_subject_baseline_centering,
            target_window_ids=tgt_wids,
            target_subject_ids=tgt_subjs,
            max_parquet_bytes=eval_cfg.max_parquet_bytes,
        )
        target_x_by_mod[mod] = target_x
        target_emb_audit_shas[mod] = target_emb_audit_sha
        modality_parity[mod] = TransferModalityParityRecord(
            modality=mod,
            encoder_name=enc,
            embedding_dim=prov.embedding_dim,
            encoder_config_hash=prov.encoder_config_hash,
            apply_subject_baseline_centering=prov.apply_subject_baseline_centering,
            apply_fold_local_zscore=prov.apply_fold_local_zscore,
            source_fold_stats_sha256=prov.fold_stats_sha256,
            source_norm_audit_sha256=src_norm_audit_sha,
            target_embedding_audit_sha256=target_emb_audit_sha,
            target_window_embeddings_sha256=win_sha,
            target_baseline_embeddings_sha256=base_sha,
        )

    return _LoadedTransferInputs(
        source_dataset=request.source_dataset,
        target_dataset=request.target_dataset,
        evaluated_modes=evaluated_modes,
        trainer=trainer,
        is_synthetic=request.synthetic,
        source_data_dir=src_dir,
        target_data_dir=tgt_dir,
        transfer_dir=out_dir,
        target_manifest_path=tgt_manifest_path,
        source_manifest_sha256=source_manifest_sha,
        target_manifest_sha256=tgt_manifest_sha,
        source_teacher_dirs=source_teacher_dirs,
        source_teacher_audits=source_teacher_audits,
        source_teacher_audit_sha256_by_mode=source_audit_shas,
        target_embedding_audit_sha256_by_modality=target_emb_audit_shas,
        source_folds_by_protocol=source_folds_by_proto,
        fold_records_by_mode_proto=fold_records_by_mode_proto,
        source_fold_stats_by_mod=source_fold_stats_by_mod,
        target_x_by_mod=target_x_by_mod,
        target_window_ids=tgt_wids,
        target_subject_ids=tgt_subjs,
        target_labels_by_target=tgt_labels_arr,
        target_subjects_map=tgt_subj_map,
        target_labels_maps=tgt_labels_map,
        target_n_subjects=tgt_n_subj,
        target_n_windows=tgt_n_win,
        modality_parity=modality_parity,
    )


def _compute_transfer_predictions(
    *,
    inputs: _LoadedTransferInputs,
    eval_cfg: EvalConfig,
) -> tuple[TransferPredictionRow, ...]:
    gelu_mode: GeluMode = "exact_erf" if inputs.trainer == "torch" else "tanh_approx"
    n_win = inputs.target_n_windows
    rows: list[TransferPredictionRow] = []
    threshold = eval_cfg.transfer_pred_threshold

    for proto in EVAL_PROTOCOLS:
        for mode in inputs.evaluated_modes:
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

            for ckpt in TEACHER_CHECKPOINTS:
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
                    ckpt_path = _validate_safe_checkpoint_path(t_dir, rel_path)
                    state = read_verified_f32_safetensors(
                        ckpt_path,
                        expected_sha256=exp_sha,
                        max_bytes=eval_cfg.transfer_max_checkpoint_bytes,
                        expected_shapes=exp_shapes,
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
                        fold_inputs,
                        state,
                        modalities=audit.modalities,
                        gelu_mode=gelu_mode,
                    )
                    p_val = sigmoid_f64(logit_v)
                    p_aro = sigmoid_f64(logit_a)
                    p_stress = np.clip((1.0 - p_val) * p_aro, 0.0, 1.0)
                    prob_sum[0] += p_val
                    prob_sum[1] += p_aro
                    prob_sum[2] += p_stress

                mean_probs = np.clip(prob_sum / float(n_folds), 0.0, 1.0)
                for tgt_idx, target in enumerate(EVAL_TARGETS):
                    y_prob_vec = mean_probs[tgt_idx]
                    y_pred_vec = (y_prob_vec >= threshold).astype(np.int64)
                    y_true_vec = inputs.target_labels_by_target[target]
                    for w_idx in range(n_win):
                        rows.append(
                            TransferPredictionRow(
                                source_protocol=proto,
                                model_name=model_name,
                                checkpoint_type=ckpt,
                                target=target,
                                window_id=int(inputs.target_window_ids[w_idx]),
                                subject_id=inputs.target_subject_ids[w_idx],
                                n_source_folds=n_folds,
                                y_true=int(y_true_vec[w_idx]),
                                y_prob=float(y_prob_vec[w_idx]),
                                y_pred=int(y_pred_vec[w_idx]),
                            )
                        )

    rows.sort(
        key=lambda r: (r.source_protocol, r.model_name, r.checkpoint_type, r.target, r.window_id)
    )
    return tuple(rows)


def _index_predictions(
    rows: Sequence[TransferPredictionRow],
) -> dict[
    tuple[SplitProtocol, EvalModelName, CheckpointType, BaselineTarget],
    tuple[
        NDArray[np.int64],
        tuple[str, ...],
        NDArray[np.int64],
        NDArray[np.float64],
        NDArray[np.int64],
    ],
]:
    buckets: dict[
        tuple[SplitProtocol, EvalModelName, CheckpointType, BaselineTarget],
        list[TransferPredictionRow],
    ] = {}
    for row in rows:
        key = (row.source_protocol, row.model_name, row.checkpoint_type, row.target)
        buckets.setdefault(key, []).append(row)
    indexed: dict[
        tuple[SplitProtocol, EvalModelName, CheckpointType, BaselineTarget],
        tuple[
            NDArray[np.int64],
            tuple[str, ...],
            NDArray[np.int64],
            NDArray[np.float64],
            NDArray[np.int64],
        ],
    ] = {}
    for key, items in buckets.items():
        items.sort(key=lambda r: r.window_id)
        indexed[key] = (
            np.asarray([r.window_id for r in items], dtype=np.int64),
            tuple(r.subject_id for r in items),
            np.asarray([r.y_true for r in items], dtype=np.int64),
            np.asarray([r.y_prob for r in items], dtype=np.float64),
            np.asarray([r.y_pred for r in items], dtype=np.int64),
        )
    return indexed


def _compute_transfer_bootstrap_and_concordance(
    *,
    pred_rows: tuple[TransferPredictionRow, ...],
    evaluated_modes: tuple[TransferMode, ...],
    manifest_path: Path,
    max_manifest_bytes: int,
    eval_cfg: EvalConfig,
    seed: int,
    target_subjects_map: dict[int, str],
    target_labels_maps: dict[BaselineTarget, dict[int, int]],
    warnings: list[str] | None = None,
) -> tuple[
    tuple[TransferBootstrapResult, ...],
    tuple[ConcordanceAuditResult, ...],
    ConcordanceManifest | None,
]:
    indexed = _index_predictions(pred_rows)
    boot_rows: list[TransferBootstrapResult] = []
    conc_rows: list[ConcordanceAuditResult] = []

    conc_manifest: ConcordanceManifest | None = None
    if eval_cfg.concordance_enabled:
        conc_manifest = load_concordance_manifest(
            manifest_path,
            max_bytes=max_manifest_bytes,
            preloaded_subjects=target_subjects_map,
            preloaded_labels=target_labels_maps,
        )

    evaluated_models = [TEACHER_MODE_TO_MODEL_NAME[m] for m in evaluated_modes]
    has_dual = len(evaluated_modes) == 2

    for proto in EVAL_PROTOCOLS:
        sample_key: tuple[SplitProtocol, EvalModelName, CheckpointType, BaselineTarget] = (
            proto,
            evaluated_models[0],
            "vk",
            EVAL_TARGETS[0],
        )
        sample_wids, sample_subjs, _, _, _ = indexed[sample_key]
        n_win = int(sample_wids.shape[0])
        sorted_subjects = tuple(sorted(set(sample_subjs)))
        _, weights = build_subject_weight_matrix(
            len(sorted_subjects),
            eval_cfg.n_bootstrap,
            seed=seed,
            protocol=proto,
        )
        fold_zeros = np.zeros(n_win, dtype=np.int64)
        chance_prob = np.full(n_win, 0.5, dtype=np.float64)
        chance_pred = np.zeros(n_win, dtype=np.int64)
        chance_cache: dict[tuple[str, ...], tuple[NDArray[np.bool_], NDArray[np.float64]]] = {}

        for ckpt in TEACHER_CHECKPOINTS:
            for target in EVAL_TARGETS:
                is_gating_flags = tuple(
                    (
                        m == eval_cfg.primary_metric
                        and ckpt in eval_cfg.gating_checkpoints
                        and target in eval_cfg.bootstrap_gating_targets
                    )
                    for m in eval_cfg.reported_metrics
                )

                # 1. Each evaluated teacher vs chance_baseline
                for cand_model in evaluated_models:
                    wids, subjs, y_true, y_prob, y_pred = indexed[(proto, cand_model, ckpt, target)]
                    triples = paired_subject_bootstrap_with_candidate_ci(
                        PairedBootstrapRequest(
                            protocol=proto,
                            checkpoint_type=ckpt,
                            candidate_model=cand_model,
                            reference_model="chance_baseline",
                            target=target,
                            fold_ids=fold_zeros,
                            window_ids=wids,
                            subject_ids=subjs,
                            y_true=y_true,
                            cand_y_prob=y_prob,
                            cand_y_pred=y_pred,
                            ref_y_prob=chance_prob,
                            ref_y_pred=chance_pred,
                            metrics=eval_cfg.reported_metrics,
                            n_bootstrap=eval_cfg.n_bootstrap,
                            chunk_size=eval_cfg.bootstrap_chunk_size,
                            ci_level=eval_cfg.ci_level,
                            min_valid_replicate_ratio=eval_cfg.min_valid_replicate_ratio,
                            seed=seed,
                            is_gating_slice=is_gating_flags,
                            reference_auroc_cache=chance_cache,
                            weight_matrix=weights,
                        ),
                        warnings=warnings,
                    )
                    for row, c_lo, c_hi in triples:
                        boot_rows.append(
                            TransferBootstrapResult(
                                source_protocol=row.protocol,
                                checkpoint_type=row.checkpoint_type,
                                candidate_model=row.candidate_model,
                                reference_model=row.reference_model,
                                target=row.target,
                                metric=row.metric,
                                n_subjects=row.n_subjects,
                                n_windows=row.n_windows,
                                candidate_score=row.candidate_score,
                                candidate_ci_low=c_lo,
                                candidate_ci_high=c_hi,
                                reference_score=row.reference_score,
                                delta_obs=row.delta_obs,
                                ci_low=row.ci_low,
                                ci_high=row.ci_high,
                                p_value_one_sided=row.p_value_one_sided,
                                valid_replicates=row.valid_replicates,
                                passed=row.passed,
                            )
                        )

                # 2. Dual-mode multimodal_teacher vs eeg_only_teacher
                if has_dual:
                    mm_wids, mm_subjs, mm_y, mm_prob, mm_pred = indexed[
                        (proto, "multimodal_teacher", ckpt, target)
                    ]
                    _, _, _, eeg_prob, eeg_pred = indexed[(proto, "eeg_only_teacher", ckpt, target)]
                    triples = paired_subject_bootstrap_with_candidate_ci(
                        PairedBootstrapRequest(
                            protocol=proto,
                            checkpoint_type=ckpt,
                            candidate_model="multimodal_teacher",
                            reference_model="eeg_only_teacher",
                            target=target,
                            fold_ids=fold_zeros,
                            window_ids=mm_wids,
                            subject_ids=mm_subjs,
                            y_true=mm_y,
                            cand_y_prob=mm_prob,
                            cand_y_pred=mm_pred,
                            ref_y_prob=eeg_prob,
                            ref_y_pred=eeg_pred,
                            metrics=eval_cfg.reported_metrics,
                            n_bootstrap=eval_cfg.n_bootstrap,
                            chunk_size=eval_cfg.bootstrap_chunk_size,
                            ci_level=eval_cfg.ci_level,
                            min_valid_replicate_ratio=eval_cfg.min_valid_replicate_ratio,
                            seed=seed,
                            is_gating_slice=is_gating_flags,
                            weight_matrix=weights,
                        ),
                        warnings=warnings,
                    )
                    for row, c_lo, c_hi in triples:
                        boot_rows.append(
                            TransferBootstrapResult(
                                source_protocol=row.protocol,
                                checkpoint_type=row.checkpoint_type,
                                candidate_model=row.candidate_model,
                                reference_model=row.reference_model,
                                target=row.target,
                                metric=row.metric,
                                n_subjects=row.n_subjects,
                                n_windows=row.n_windows,
                                candidate_score=row.candidate_score,
                                candidate_ci_low=c_lo,
                                candidate_ci_high=c_hi,
                                reference_score=row.reference_score,
                                delta_obs=row.delta_obs,
                                ci_low=row.ci_low,
                                ci_high=row.ci_high,
                                p_value_one_sided=row.p_value_one_sided,
                                valid_replicates=row.valid_replicates,
                                passed=row.passed,
                            )
                        )

                # 3. Target concordance audit
                if conc_manifest is not None:
                    primary_model = evaluated_models[0]
                    for model_name in evaluated_models:
                        wids, subjs, y_true, _, y_pred = indexed[(proto, model_name, ckpt, target)]
                        flags = np.asarray(
                            [conc_manifest.is_concordant_by_wid[int(w)] for w in wids.tolist()],
                            dtype=np.bool_,
                        )
                        conc_gating = tuple(
                            (
                                model_name == primary_model
                                and m == eval_cfg.concordance_metric
                                and ckpt in eval_cfg.gating_checkpoints
                                and target in eval_cfg.concordance_gating_targets
                            )
                            for m in eval_cfg.concordance_reported_metrics
                        )
                        conc_rows.extend(
                            compute_concordance_slice(
                                ConcordanceSliceRequest(
                                    protocol=proto,
                                    model_name=model_name,
                                    checkpoint_type=ckpt,
                                    target=target,
                                    window_ids=wids,
                                    subject_ids=subjs,
                                    y_true=y_true,
                                    y_pred=y_pred,
                                    is_concordant=flags,
                                    metrics=eval_cfg.concordance_reported_metrics,
                                    concordance_min_delta=eval_cfg.concordance_min_delta,
                                    concordance_require_ci_low_positive=(
                                        eval_cfg.concordance_require_ci_low_positive
                                    ),
                                    n_bootstrap=eval_cfg.n_bootstrap,
                                    ci_level=eval_cfg.ci_level,
                                    min_valid_replicate_ratio=eval_cfg.min_valid_replicate_ratio,
                                    seed=seed,
                                    is_gating_slice=conc_gating,
                                    weight_matrix=weights,
                                ),
                                warnings=warnings,
                            )
                        )

    boot_rows.sort(
        key=lambda r: (
            r.source_protocol,
            r.checkpoint_type,
            r.candidate_model,
            r.reference_model,
            r.target,
            r.metric,
        )
    )
    conc_rows.sort(key=lambda r: (r.protocol, r.model_name, r.checkpoint_type, r.target, r.metric))
    return tuple(boot_rows), tuple(conc_rows), conc_manifest


def _evaluate_transfer_sub_verdicts(
    *,
    boot_rows: tuple[TransferBootstrapResult, ...],
    conc_rows: tuple[ConcordanceAuditResult, ...],
    pred_rows: tuple[TransferPredictionRow, ...],
    evaluated_modes: tuple[TransferMode, ...],
    eval_cfg: EvalConfig,
    seed: int,
    conc_manifest: ConcordanceManifest | None,
) -> tuple[TransferGateSummary, bool, bool, bool, bool]:
    primary_model: EvalModelName = (
        "multimodal_teacher" if "multimodal" in evaluated_modes else "eeg_only_teacher"
    )
    has_dual = len(evaluated_modes) == 2

    def _eval_boot(ref_model: EvalModelName) -> tuple[bool, int, int, tuple[str, ...], float]:
        gated = [
            r
            for r in boot_rows
            if r.candidate_model == primary_model
            and r.reference_model == ref_model
            and r.metric == eval_cfg.primary_metric
            and r.checkpoint_type in eval_cfg.gating_checkpoints
            and r.target in eval_cfg.bootstrap_gating_targets
        ]
        if not gated:
            return False, 0, 0, (), 0.0
        gated.sort(key=lambda r: (r.source_protocol, r.checkpoint_type, r.target))
        passed_n = sum(1 for r in gated if r.passed)
        failed = tuple(
            f"{r.source_protocol}/{r.checkpoint_type}/vs_{ref_model}/{r.target}"
            for r in gated
            if not r.passed
        )
        return passed_n == len(gated), passed_n, len(gated), failed, min(r.ci_low for r in gated)

    vs_chance_ok, vc_pass, vc_tot, vc_fail, vc_min_ci = _eval_boot("chance_baseline")
    if has_dual:
        vs_eeg_ok, ve_pass, ve_tot, ve_fail, ve_min_ci = _eval_boot("eeg_only_teacher")
    else:
        vs_eeg_ok, ve_pass, ve_tot, ve_fail, ve_min_ci = False, 0, 0, (), 0.0

    c_fail: tuple[str, ...]
    if not eval_cfg.concordance_enabled:
        conc_ok, c_pass, c_tot, c_fail, c_min_delta = True, 0, 0, (), 0.0
    else:
        conc_map = {
            (r.protocol, r.checkpoint_type, r.target): r
            for r in conc_rows
            if r.model_name == primary_model
            and r.metric == eval_cfg.concordance_metric
            and r.checkpoint_type in eval_cfg.gating_checkpoints
            and r.target in eval_cfg.concordance_gating_targets
        }
        indexed = _index_predictions(pred_rows)
        c_pass = 0
        c_tot = 0
        c_failed_list: list[str] = []
        deltas_seen: list[float] = []
        if eval_cfg.concordance_aggregation == "target_mean":
            tgt_lbl = "+".join(eval_cfg.concordance_gating_targets)
            for proto in EVAL_PROTOCOLS:
                sample_subjs = indexed[(proto, primary_model, "vk", EVAL_TARGETS[0])][1]
                proto_subjs = tuple(sorted(set(sample_subjs)))
                subj_to_idx = {s: i for i, s in enumerate(proto_subjs)}
                _, weights = build_subject_weight_matrix(
                    len(proto_subjs),
                    eval_cfg.n_bootstrap,
                    seed=seed,
                    protocol=proto,
                )
                for ckpt in eval_cfg.gating_checkpoints:
                    group = [
                        conc_map[(proto, ckpt, t)] for t in eval_cfg.concordance_gating_targets
                    ]
                    mean_delta = float(np.mean([r.delta_concordance for r in group]))
                    deltas_seen.append(mean_delta)
                    c_tot += 1
                    ok = mean_delta > eval_cfg.concordance_min_delta
                    if ok and eval_cfg.concordance_require_ci_low_positive:
                        if conc_manifest is None:
                            msg = "conc_manifest required for target_mean CI gating"
                            raise EvaluationError(msg)
                        joint_valid: NDArray[np.bool_] | None = None
                        full_list: list[NDArray[np.float64]] = []
                        for target in eval_cfg.concordance_gating_targets:
                            wids, subjs, y_t, _, y_p = indexed[(proto, primary_model, ckpt, target)]
                            s_idx = np.array([subj_to_idx[s] for s in subjs], dtype=np.int64)
                            flags = np.asarray(
                                [conc_manifest.is_concordant_by_wid[int(w)] for w in wids.tolist()],
                                dtype=np.bool_,
                            )
                            _, _, v_mask, d_valid = _compute_subset_counts_and_deltas(
                                y_true=y_t,
                                y_pred=y_p,
                                subj_idx=s_idx,
                                is_concordant=flags,
                                n_subjects=len(proto_subjs),
                                weights=weights,
                                metric=eval_cfg.concordance_metric,
                            )
                            full = np.full(eval_cfg.n_bootstrap, np.nan, dtype=np.float64)
                            full[v_mask] = d_valid
                            full_list.append(full)
                            joint_valid = v_mask if joint_valid is None else (joint_valid & v_mask)
                        if joint_valid is None:
                            msg = f"No concordance gating targets for {proto}/{ckpt}"
                            raise EvaluationError(msg)
                        min_req = math.ceil(
                            eval_cfg.min_valid_replicate_ratio * eval_cfg.n_bootstrap
                        )
                        if int(np.sum(joint_valid)) < min_req:
                            msg = f"Low joint valid concordance replicates for {proto}/{ckpt}"
                            raise EvaluationError(msg)
                        mean_d = np.mean(np.vstack([a[joint_valid] for a in full_list]), axis=0)
                        alpha_half = 50.0 * (1.0 - eval_cfg.ci_level)
                        ok = float(np.percentile(mean_d, alpha_half, method="linear")) > 0.0
                    if ok:
                        c_pass += 1
                    else:
                        c_failed_list.append(f"{proto}/{ckpt}/mean({tgt_lbl})")
        else:
            for proto in EVAL_PROTOCOLS:
                for ckpt in eval_cfg.gating_checkpoints:
                    for target in eval_cfg.concordance_gating_targets:
                        row = conc_map[(proto, ckpt, target)]
                        deltas_seen.append(row.delta_concordance)
                        c_tot += 1
                        if row.passed:
                            c_pass += 1
                        else:
                            c_failed_list.append(f"{proto}/{ckpt}/{target}")
        conc_ok = c_pass == c_tot
        c_fail = tuple(c_failed_list)
        c_min_delta = min(deltas_seen) if deltas_seen else 0.0

    overall_ok = (
        vs_chance_ok
        and (not eval_cfg.transfer_require_vs_eeg_only or vs_eeg_ok)
        and (not eval_cfg.transfer_require_concordance or conc_ok)
    )
    summary = TransferGateSummary(
        vs_chance_checks_passed=vc_pass,
        vs_chance_checks_total=vc_tot,
        vs_eeg_only_checks_passed=ve_pass,
        vs_eeg_only_checks_total=ve_tot,
        concordance_checks_passed=c_pass,
        concordance_checks_total=c_tot,
        failed_vs_chance_slices=vc_fail,
        failed_vs_eeg_only_slices=ve_fail,
        failed_concordance_slices=c_fail,
        min_vs_chance_ci_low=vc_min_ci,
        min_vs_eeg_only_ci_low=ve_min_ci,
        min_concordance_delta=c_min_delta,
    )
    return summary, vs_chance_ok, vs_eeg_ok, conc_ok, overall_ok


def write_transfer_predictions_parquet(
    rows: Sequence[TransferPredictionRow],
    output_path: Path,
) -> int:
    sorted_rows = sorted(
        rows,
        key=lambda r: (r.source_protocol, r.model_name, r.checkpoint_type, r.target, r.window_id),
    )
    table = pa.Table.from_arrays(
        [
            pa.array([r.source_protocol for r in sorted_rows], type=pa.string()),
            pa.array([r.model_name for r in sorted_rows], type=pa.string()),
            pa.array([r.checkpoint_type for r in sorted_rows], type=pa.string()),
            pa.array([r.target for r in sorted_rows], type=pa.string()),
            pa.array([r.window_id for r in sorted_rows], type=pa.int64()),
            pa.array([r.subject_id for r in sorted_rows], type=pa.string()),
            pa.array([r.n_source_folds for r in sorted_rows], type=pa.int64()),
            pa.array([r.y_true for r in sorted_rows], type=pa.int64()),
            pa.array([r.y_prob for r in sorted_rows], type=pa.float64()),
            pa.array([r.y_pred for r in sorted_rows], type=pa.int64()),
        ],
        schema=TRANSFER_PREDICTIONS_ARROW_SCHEMA,
    )
    pq.write_table(table, output_path, compression="zstd")
    return int(table.num_rows)


def write_transfer_bootstrap_parquet(
    rows: Sequence[TransferBootstrapResult],
    output_path: Path,
) -> int:
    sorted_rows = sorted(
        rows,
        key=lambda r: (
            r.source_protocol,
            r.checkpoint_type,
            r.candidate_model,
            r.reference_model,
            r.target,
            r.metric,
        ),
    )
    table = pa.Table.from_arrays(
        [
            pa.array([r.source_protocol for r in sorted_rows], type=pa.string()),
            pa.array([r.checkpoint_type for r in sorted_rows], type=pa.string()),
            pa.array([r.candidate_model for r in sorted_rows], type=pa.string()),
            pa.array([r.reference_model for r in sorted_rows], type=pa.string()),
            pa.array([r.target for r in sorted_rows], type=pa.string()),
            pa.array([r.metric for r in sorted_rows], type=pa.string()),
            pa.array([r.n_subjects for r in sorted_rows], type=pa.int64()),
            pa.array([r.n_windows for r in sorted_rows], type=pa.int64()),
            pa.array([r.candidate_score for r in sorted_rows], type=pa.float64()),
            pa.array([r.candidate_ci_low for r in sorted_rows], type=pa.float64()),
            pa.array([r.candidate_ci_high for r in sorted_rows], type=pa.float64()),
            pa.array([r.reference_score for r in sorted_rows], type=pa.float64()),
            pa.array([r.delta_obs for r in sorted_rows], type=pa.float64()),
            pa.array([r.ci_low for r in sorted_rows], type=pa.float64()),
            pa.array([r.ci_high for r in sorted_rows], type=pa.float64()),
            pa.array([r.p_value_one_sided for r in sorted_rows], type=pa.float64()),
            pa.array([r.valid_replicates for r in sorted_rows], type=pa.int64()),
            pa.array([r.passed for r in sorted_rows], type=pa.bool_()),
        ],
        schema=TRANSFER_BOOTSTRAP_ARROW_SCHEMA,
    )
    pq.write_table(table, output_path, compression="zstd")
    return int(table.num_rows)


def _check_schema_exact(
    table: pa.Table, expected: pa.Schema, *, label: str, errors: list[str]
) -> bool:
    if len(table.schema) != len(expected):
        errors.append(
            f"Gate 2 schema column count mismatch for {label}: "
            f"{len(table.schema)} != {len(expected)}"
        )
        return False
    ok = True
    for actual_f, exp_f in zip(table.schema, expected, strict=True):
        if (
            actual_f.name != exp_f.name
            or actual_f.type != exp_f.type
            or actual_f.nullable != exp_f.nullable
        ):
            errors.append(
                f"Gate 2 schema mismatch for {label}.{exp_f.name}: "
                f"got ({actual_f.name}, {actual_f.type}, nullable={actual_f.nullable})"
            )
            ok = False
        if table.column(actual_f.name).null_count > 0:
            errors.append(f"Gate 2 null values in {label}.{actual_f.name}")
            ok = False
    return ok


def _check_transfer_orphans(transfer_dir: Path, errors: list[str]) -> None:
    try:
        _check_transfer_dir_hierarchy(transfer_dir)
    except EvaluationError as exc:
        errors.append(f"Gate 1 {exc}")
        return
    if not transfer_dir.is_dir():
        errors.append(f"Gate 1 missing transfer_dir: {transfer_dir}")
        return
    entries = {p.name for p in transfer_dir.iterdir()}
    unexpected = sorted(entries - TRANSFER_EXPECTED_FILES)
    missing = sorted(TRANSFER_EXPECTED_FILES - entries)
    if unexpected:
        errors.append(f"Gate 1 unexpected orphan files in transfer_dir: {unexpected}")
    if missing:
        errors.append(f"Gate 1 missing required files in transfer_dir: {missing}")


def _verify_transfer_gate1_parity(
    *,
    report: TransferAuditReport,
    inputs: _LoadedTransferInputs,
    eval_cfg: EvalConfig,
    seed: int,
    pred_sha: str,
    boot_sha: str,
    conc_sha: str,
    pred_count: int,
    boot_count: int,
    conc_count: int,
    errors: list[str],
) -> None:
    exp_hash = compute_transfer_config_hash(
        eval_cfg=eval_cfg,
        seed=seed,
        source_dataset=inputs.source_dataset,
        target_dataset=inputs.target_dataset,
        evaluated_modes=inputs.evaluated_modes,
        trainer=inputs.trainer,
        source_folds_by_protocol=inputs.source_folds_by_protocol,
    )
    checks: list[tuple[str, Any, Any]] = [
        ("source_dataset", report.source_dataset, inputs.source_dataset),
        ("target_dataset", report.target_dataset, inputs.target_dataset),
        ("evaluated_modes", report.evaluated_modes, inputs.evaluated_modes),
        ("trainer", report.trainer, inputs.trainer),
        ("is_synthetic", report.is_synthetic, inputs.is_synthetic),
        ("target_n_subjects", report.target_n_subjects, inputs.target_n_subjects),
        ("target_n_windows", report.target_n_windows, inputs.target_n_windows),
        ("target_dataset_caveats", report.target_dataset_caveats, eval_cfg.transfer_target_caveats),
        (
            "transfer_pred_threshold",
            report.transfer_pred_threshold,
            eval_cfg.transfer_pred_threshold,
        ),
        (
            "transfer_require_vs_eeg_only",
            report.transfer_require_vs_eeg_only,
            eval_cfg.transfer_require_vs_eeg_only,
        ),
        (
            "transfer_require_concordance",
            report.transfer_require_concordance,
            eval_cfg.transfer_require_concordance,
        ),
        ("transfer_config_hash", report.transfer_config_hash, exp_hash),
        ("source_manifest_sha256", report.source_manifest_sha256, inputs.source_manifest_sha256),
        ("target_manifest_sha256", report.target_manifest_sha256, inputs.target_manifest_sha256),
        (
            "source_teacher_audit_sha256_by_mode",
            report.source_teacher_audit_sha256_by_mode,
            inputs.source_teacher_audit_sha256_by_mode,
        ),
        (
            "target_embedding_audit_sha256_by_modality",
            report.target_embedding_audit_sha256_by_modality,
            inputs.target_embedding_audit_sha256_by_modality,
        ),
        ("modality_parity", report.modality_parity, inputs.modality_parity),
        ("predictions_parquet_sha256", report.predictions_parquet_sha256, pred_sha),
        ("bootstrap_parquet_sha256", report.bootstrap_parquet_sha256, boot_sha),
        ("concordance_parquet_sha256", report.concordance_parquet_sha256, conc_sha),
        ("predictions_row_count", report.predictions_row_count, pred_count),
        ("bootstrap_row_count", report.bootstrap_row_count, boot_count),
        ("concordance_row_count", report.concordance_row_count, conc_count),
    ]
    for name, actual, expected in checks:
        if actual != expected:
            errors.append(f"Gate 1 parity mismatch for {name}")


def _verify_transfer_gate2_gate3(
    *,
    pred_rows: tuple[TransferPredictionRow, ...],
    boot_rows: tuple[TransferBootstrapResult, ...],
    conc_rows: tuple[ConcordanceAuditResult, ...],
    inputs: _LoadedTransferInputs,
    eval_cfg: EvalConfig,
    errors: list[str],
) -> None:
    models = tuple(TEACHER_MODE_TO_MODEL_NAME[m] for m in inputs.evaluated_modes)
    exp_pred_count = (
        len(EVAL_PROTOCOLS)
        * len(models)
        * len(TEACHER_CHECKPOINTS)
        * len(EVAL_TARGETS)
        * inputs.target_n_windows
    )
    if len(pred_rows) != exp_pred_count:
        errors.append(f"Gate 2 prediction row count mismatch: {len(pred_rows)} != {exp_pred_count}")

    pred_sort_keys = [
        (r.source_protocol, r.model_name, r.checkpoint_type, r.target, r.window_id)
        for r in pred_rows
    ]
    if pred_sort_keys != sorted(pred_sort_keys):
        errors.append("Gate 2 transfer_predictions.parquet is not canonically sorted")
    if len(pred_sort_keys) != len(set(pred_sort_keys)):
        errors.append("Gate 2 duplicate keys in transfer_predictions.parquet")

    for pr in pred_rows:
        if inputs.target_subjects_map.get(pr.window_id) != pr.subject_id:
            errors.append(f"Gate 2 subject_id mismatch for window_id={pr.window_id}")
            break
        if inputs.target_labels_maps[pr.target].get(pr.window_id) != pr.y_true:
            errors.append(f"Gate 2 y_true mismatch for {pr.target}/window_id={pr.window_id}")
            break
        exp_pred = int(pr.y_prob >= eval_cfg.transfer_pred_threshold)
        if pr.y_pred != exp_pred:
            errors.append(
                f"Gate 3 y_pred threshold mismatch for {pr.target}/window_id={pr.window_id}"
            )
            break

    has_dual = len(inputs.evaluated_modes) == 2
    expected_pairs: list[tuple[EvalModelName, EvalModelName]] = [
        (m, "chance_baseline") for m in models
    ]
    if has_dual:
        expected_pairs.append(("multimodal_teacher", "eeg_only_teacher"))
    exp_boot_keys = {
        (proto, ckpt, cand, ref, target, metric)
        for proto in EVAL_PROTOCOLS
        for ckpt in TEACHER_CHECKPOINTS
        for cand, ref in expected_pairs
        for target in EVAL_TARGETS
        for metric in eval_cfg.reported_metrics
    }
    boot_keys = [
        (
            r.source_protocol,
            r.checkpoint_type,
            r.candidate_model,
            r.reference_model,
            r.target,
            r.metric,
        )
        for r in boot_rows
    ]
    if len(boot_keys) != len(set(boot_keys)) or set(boot_keys) != exp_boot_keys:
        errors.append("Gate 2 transfer_bootstrap_ci.parquet key set mismatch")
    if boot_keys != sorted(boot_keys):
        errors.append("Gate 2 transfer_bootstrap_ci.parquet is not canonically sorted")

    for br in boot_rows:
        if br.valid_replicates > eval_cfg.n_bootstrap:
            errors.append("Gate 3 valid_replicates > n_bootstrap in transfer bootstrap row")
        if abs((br.candidate_score - br.reference_score) - br.delta_obs) > 1e-9:
            errors.append("Gate 3 delta_obs inconsistency in transfer bootstrap row")
        if br.passed != bool(br.ci_low > 0.0):
            errors.append("Gate 3 tampered passed flag in transfer bootstrap row")

    if not eval_cfg.concordance_enabled:
        if conc_rows:
            errors.append("Gate 2 expected 0 concordance rows when disabled")
        return

    exp_conc_keys = {
        (proto, model_name, ckpt, target, metric)
        for proto in EVAL_PROTOCOLS
        for model_name in models
        for ckpt in TEACHER_CHECKPOINTS
        for target in EVAL_TARGETS
        for metric in eval_cfg.concordance_reported_metrics
    }
    conc_keys = [
        (r.protocol, r.model_name, r.checkpoint_type, r.target, r.metric) for r in conc_rows
    ]
    if len(conc_keys) != len(set(conc_keys)) or set(conc_keys) != exp_conc_keys:
        errors.append("Gate 2 transfer_concordance.parquet key set mismatch")
    if conc_keys != sorted(conc_keys):
        errors.append("Gate 2 transfer_concordance.parquet is not canonically sorted")
    for cr in conc_rows:
        if cr.valid_replicates > eval_cfg.n_bootstrap:
            errors.append("Gate 3 valid_replicates > n_bootstrap in transfer concordance row")
        if abs((cr.score_concordant - cr.score_discordant) - cr.delta_concordance) > 1e-9:
            errors.append("Gate 3 delta_concordance inconsistency in transfer concordance row")
        exp_c_pass = bool(
            cr.delta_concordance > eval_cfg.concordance_min_delta
            and (not eval_cfg.concordance_require_ci_low_positive or cr.ci_low > 0.0)
        )
        if cr.passed != exp_c_pass:
            errors.append("Gate 3 tampered passed flag in transfer concordance row")


def _evaluate_transfer_dir(
    *,
    request: TransferPipelineRequest,
    inputs: _LoadedTransferInputs | None = None,
    candidate_report: TransferAuditReport | None = None,
    artifact_paths: TransferArtifactPaths | None = None,
    run_recomputation: bool = True,
    check_dvc: bool = True,
) -> TransferVerificationResult:
    cfg = request.config
    if cfg.eval is None:
        msg = "SamavConfig.eval is required for transfer verification"
        raise EvaluationError(msg)
    eval_cfg = cfg.eval
    _, _, live_transfer_dir = resolve_transfer_paths(
        config=cfg,
        source_dataset=request.source_dataset,
        target_dataset=request.target_dataset,
        synthetic=request.synthetic,
        data_dir=request.data_dir,
        source_data_dir=request.source_data_dir,
        target_data_dir=request.target_data_dir,
        transfer_dir=request.transfer_dir,
    )

    errors: list[str] = []
    warnings: list[str] = []
    dvc_status: DvcStatus = "skipped"
    is_live = artifact_paths is None

    pred_path = (
        artifact_paths.predictions_path
        if artifact_paths
        else live_transfer_dir / TRANSFER_PREDICTIONS_FILENAME
    )
    boot_path = (
        artifact_paths.bootstrap_path
        if artifact_paths
        else live_transfer_dir / TRANSFER_BOOTSTRAP_FILENAME
    )
    conc_path = (
        artifact_paths.concordance_path
        if artifact_paths
        else live_transfer_dir / TRANSFER_CONCORDANCE_FILENAME
    )
    audit_path = (
        artifact_paths.audit_path
        if artifact_paths is not None
        else live_transfer_dir / TRANSFER_AUDIT_FILENAME
    )

    if is_live:
        _check_transfer_orphans(live_transfer_dir, errors)

    report = candidate_report
    if report is None and audit_path is not None:
        try:
            check_regular_bounded_file(
                audit_path,
                max_bytes=eval_cfg.max_audit_json_bytes,
                label=TRANSFER_AUDIT_FILENAME,
            )
            report = read_bounded_json(
                audit_path,
                TransferAuditReport,
                max_bytes=eval_cfg.max_audit_json_bytes,
            )
        except (EvaluationError, ComputeError) as exc:
            errors.append(f"Gate 1 invalid {TRANSFER_AUDIT_FILENAME}: {exc}")

    if report is None:
        return TransferVerificationResult(
            source_dataset=request.source_dataset,
            target_dataset=request.target_dataset,
            is_synthetic=request.synthetic,
            transfer_dir=live_transfer_dir,
            passed=False,
            predictions_row_count=0,
            bootstrap_row_count=0,
            concordance_row_count=0,
            transfer_overall_passed=None,
            dvc_status=dvc_status,
            audit_report=None,
            errors=tuple(errors) or ("Missing transfer_audit.json",),
            warnings=tuple(warnings),
        )

    if is_live and not report.passed:
        errors.append("Gate 1 transfer_audit.json records passed=False")

    loaded = inputs
    if loaded is None:
        try:
            loaded = _load_transfer_inputs(request)
        except EvaluationError as exc:
            errors.append(f"Gate 1 upstream validation failed: {exc}")

    pred_table: pa.Table | None = None
    boot_table: pa.Table | None = None
    conc_table: pa.Table | None = None
    pred_sha = boot_sha = conc_sha = ""
    for path, lbl, target_var in (
        (pred_path, TRANSFER_PREDICTIONS_FILENAME, "pred"),
        (boot_path, TRANSFER_BOOTSTRAP_FILENAME, "boot"),
        (conc_path, TRANSFER_CONCORDANCE_FILENAME, "conc"),
    ):
        try:
            tbl, sha = read_bounded_eval_parquet_and_sha256(
                path,
                max_bytes=eval_cfg.max_parquet_bytes,
                label=lbl,
            )
            if target_var == "pred":
                pred_table, pred_sha = tbl, sha
            elif target_var == "boot":
                boot_table, boot_sha = tbl, sha
            else:
                conc_table, conc_sha = tbl, sha
        except EvaluationError as exc:
            errors.append(f"Gate 1 unreadable {lbl}: {exc}")

    pred_rows: tuple[TransferPredictionRow, ...] = ()
    boot_rows: tuple[TransferBootstrapResult, ...] = ()
    conc_rows: tuple[ConcordanceAuditResult, ...] = ()

    if pred_table is not None and _check_schema_exact(
        pred_table,
        TRANSFER_PREDICTIONS_ARROW_SCHEMA,
        label=TRANSFER_PREDICTIONS_FILENAME,
        errors=errors,
    ):
        try:
            pred_rows = tuple(
                TransferPredictionRow.model_validate(r) for r in pred_table.to_pylist()
            )
        except (ValidationError, ValueError, TypeError) as exc:
            errors.append(f"Gate 3 invalid prediction rows: {exc}")

    if boot_table is not None and _check_schema_exact(
        boot_table,
        TRANSFER_BOOTSTRAP_ARROW_SCHEMA,
        label=TRANSFER_BOOTSTRAP_FILENAME,
        errors=errors,
    ):
        try:
            boot_rows = tuple(
                TransferBootstrapResult.model_validate(r) for r in boot_table.to_pylist()
            )
        except (ValidationError, ValueError, TypeError) as exc:
            errors.append(f"Gate 3 invalid bootstrap rows: {exc}")

    if conc_table is not None and _check_schema_exact(
        conc_table, CONCORDANCE_ARROW_SCHEMA, label=TRANSFER_CONCORDANCE_FILENAME, errors=errors
    ):
        try:
            conc_rows = tuple(
                ConcordanceAuditResult.model_validate(r) for r in conc_table.to_pylist()
            )
        except (ValidationError, ValueError, TypeError) as exc:
            errors.append(f"Gate 3 invalid concordance rows: {exc}")

    if loaded is not None and pred_sha and boot_sha and conc_sha:
        _verify_transfer_gate1_parity(
            report=report,
            inputs=loaded,
            eval_cfg=eval_cfg,
            seed=cfg.seed,
            pred_sha=pred_sha,
            boot_sha=boot_sha,
            conc_sha=conc_sha,
            pred_count=len(pred_rows) if pred_table is not None else 0,
            boot_count=len(boot_rows) if boot_table is not None else 0,
            conc_count=len(conc_rows) if conc_table is not None else 0,
            errors=errors,
        )

    if (
        loaded is not None
        and pred_rows
        and boot_rows
        and (conc_rows or not eval_cfg.concordance_enabled)
    ):
        _verify_transfer_gate2_gate3(
            pred_rows=pred_rows,
            boot_rows=boot_rows,
            conc_rows=conc_rows,
            inputs=loaded,
            eval_cfg=eval_cfg,
            errors=errors,
        )

    if run_recomputation and loaded is not None and not errors:
        atol = eval_cfg.metric_verify_atol
        max_manifest_bytes = (
            cfg.dataset.max_manifest_bytes if cfg.dataset is not None else 134_217_728
        )
        re_boot, re_conc, re_manifest = _compute_transfer_bootstrap_and_concordance(
            pred_rows=pred_rows,
            evaluated_modes=loaded.evaluated_modes,
            manifest_path=loaded.target_manifest_path,
            max_manifest_bytes=max_manifest_bytes,
            eval_cfg=eval_cfg,
            seed=report.seed,
            target_subjects_map=loaded.target_subjects_map,
            target_labels_maps=loaded.target_labels_maps,
        )
        re_boot_map = {
            (
                r.source_protocol,
                r.checkpoint_type,
                r.candidate_model,
                r.reference_model,
                r.target,
                r.metric,
            ): r
            for r in re_boot
        }
        for row in boot_rows:
            exp = re_boot_map.get(
                (
                    row.source_protocol,
                    row.checkpoint_type,
                    row.candidate_model,
                    row.reference_model,
                    row.target,
                    row.metric,
                )
            )
            if exp is None:
                continue
            for fname in (
                "candidate_score",
                "candidate_ci_low",
                "candidate_ci_high",
                "reference_score",
                "delta_obs",
                "ci_low",
                "ci_high",
                "p_value_one_sided",
            ):
                if abs(getattr(row, fname) - getattr(exp, fname)) > atol:
                    errors.append(f"Gate 4 bootstrap drift on {fname}")
                    break
            if row.valid_replicates != exp.valid_replicates or row.passed != exp.passed:
                errors.append("Gate 4 bootstrap valid_replicates/passed drift")
                break

        re_conc_map = {
            (r.protocol, r.model_name, r.checkpoint_type, r.target, r.metric): r for r in re_conc
        }
        for crow in conc_rows:
            cexp = re_conc_map.get(
                (crow.protocol, crow.model_name, crow.checkpoint_type, crow.target, crow.metric)
            )
            if cexp is None:
                continue
            for fname in (
                "score_concordant",
                "score_discordant",
                "delta_concordance",
                "ci_low",
                "ci_high",
                "p_value_one_sided",
            ):
                if abs(getattr(crow, fname) - getattr(cexp, fname)) > atol:
                    errors.append(f"Gate 4 concordance drift on {fname}")
                    break
            if crow.passed != cexp.passed:
                errors.append("Gate 4 concordance passed drift")
                break

        exp_summary, exp_vc, exp_ve, exp_c, exp_overall = _evaluate_transfer_sub_verdicts(
            boot_rows=re_boot,
            conc_rows=re_conc,
            pred_rows=pred_rows,
            evaluated_modes=loaded.evaluated_modes,
            eval_cfg=eval_cfg,
            seed=report.seed,
            conc_manifest=re_manifest,
        )
        if (
            report.transfer_vs_chance_passed != exp_vc
            or report.transfer_vs_eeg_only_passed != exp_ve
            or report.transfer_concordance_passed != exp_c
            or report.transfer_overall_passed != exp_overall
            or report.gate_summary != exp_summary
        ):
            errors.append("Gate 4 transfer verdict rollup mismatch against recomputed rows")

    if check_dvc and is_live and not request.synthetic and cfg.splits is not None:
        dvc_status, dvc_warn = check_dvc_status(
            live_transfer_dir,
            timeout_seconds=cfg.splits.dvc_status_timeout_seconds,
        )
        if dvc_warn is not None:
            warnings.append(dvc_warn)

    return TransferVerificationResult(
        source_dataset=request.source_dataset,
        target_dataset=request.target_dataset,
        is_synthetic=request.synthetic,
        transfer_dir=live_transfer_dir,
        passed=len(errors) == 0,
        predictions_row_count=len(pred_rows),
        bootstrap_row_count=len(boot_rows),
        concordance_row_count=len(conc_rows),
        transfer_overall_passed=report.transfer_overall_passed,
        dvc_status=dvc_status,
        audit_report=report,
        errors=tuple(errors),
        warnings=tuple(warnings),
    )


def plan_transfer_dry_run(request: TransferPipelineRequest) -> TransferDryRunPlan:
    """Side-effect-free pre-flight validator returning a dedicated TransferDryRunPlan."""
    cfg = request.config
    if cfg.eval is None:
        msg = "SamavConfig.eval is required for transfer dry-run"
        raise EvaluationError(msg)
    eval_cfg = cfg.eval
    inputs = _load_transfer_inputs(request)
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
    _check_transfer_dir_hierarchy(transfer_dir)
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
                    report=report,
                    boot_rows=boot_rows,
                    conc_rows=conc_rows,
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
    _validate_dataset_pair(request.source_dataset, request.target_dataset)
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
    _check_transfer_dir_hierarchy(transfer_dir)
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
        inputs = _load_transfer_inputs(request)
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
            cached = _evaluate_transfer_dir(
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
        pred_rows = _compute_transfer_predictions(inputs=inputs, eval_cfg=eval_cfg)
        max_manifest_bytes = (
            cfg.dataset.max_manifest_bytes if cfg.dataset is not None else 134_217_728
        )
        boot_rows, conc_rows, conc_manifest = _compute_transfer_bootstrap_and_concordance(
            pred_rows=pred_rows,
            evaluated_modes=inputs.evaluated_modes,
            manifest_path=inputs.target_manifest_path,
            max_manifest_bytes=max_manifest_bytes,
            eval_cfg=eval_cfg,
            seed=cfg.seed,
            target_subjects_map=inputs.target_subjects_map,
            target_labels_maps=inputs.target_labels_maps,
            warnings=run_warnings,
        )
        gate_summary, vs_chance_ok, vs_eeg_ok, conc_ok, overall_ok = (
            _evaluate_transfer_sub_verdicts(
                boot_rows=boot_rows,
                conc_rows=conc_rows,
                pred_rows=pred_rows,
                evaluated_modes=inputs.evaluated_modes,
                eval_cfg=eval_cfg,
                seed=cfg.seed,
                conc_manifest=conc_manifest,
            )
        )

        run_uuid = uuid.uuid4().hex[:12]
        transfer_dir.parent.mkdir(parents=True, exist_ok=True)
        staged_pred = transfer_dir.parent / f".staging_{run_uuid}_{TRANSFER_PREDICTIONS_FILENAME}"
        staged_boot = transfer_dir.parent / f".staging_{run_uuid}_{TRANSFER_BOOTSTRAP_FILENAME}"
        staged_conc = transfer_dir.parent / f".staging_{run_uuid}_{TRANSFER_CONCORDANCE_FILENAME}"
        backup_dir = transfer_dir.parent / f".backup_{run_uuid}"
        try:
            pred_count = write_transfer_predictions_parquet(pred_rows, staged_pred)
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
            staged_res = _evaluate_transfer_dir(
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
                transfer_dir,
                timeout_seconds=splits_cfg.dvc_status_timeout_seconds,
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
    return _evaluate_transfer_dir(
        request=request,
        run_recomputation=True,
        check_dvc=check_dvc,
    )
