"""Cohesive I/O, Arrow schemas, provenance loaders & symlink-safe guards for P1-S15 transfer."""

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from numpy.typing import NDArray

from samav.compute.runtime import read_bounded_json
from samav.config.schema import (
    SAFE_IDENTIFIER_PATTERN,
    BaselineTarget,
    EncoderName,
    EvalConfig,
    Modality,
    SamavConfig,
    SplitProtocol,
    TransferMode,
    _validate_safe_rel_posix_path,
)
from samav.errors import ComputeError, EvaluationError
from samav.eval._io import (
    EVAL_MANIFEST_COLUMNS,
    assert_arrow_float_column,
    assert_arrow_int_column,
    assert_arrow_string_column,
    check_not_symlink_dir,
    check_regular_bounded_file,
    read_bounded_eval_parquet_and_sha256,
)
from samav.eval.schemas import (
    EVAL_PROTOCOLS,
    TEACHER_MODE_TO_MODEL_NAME,
    TransferBootstrapResult,
    TransferModalityParityRecord,
    TransferPredictionRow,
    UpstreamEmbeddingProvenance,
    UpstreamNormProvenance,
    UpstreamTransferFoldRecord,
    UpstreamTransferTeacherProvenance,
)
from samav.splits.verifier import compute_file_sha256

_SAFE_ID_RE: Final[re.Pattern[str]] = re.compile(SAFE_IDENTIFIER_PATTERN)
_TEACHER_AUDIT_FILENAME: Final[str] = "teacher_audit.json"
_NORM_AUDIT_FILENAME: Final[str] = "normalization_audit.json"
_FOLD_STATS_FILENAME: Final[str] = "fold_stats.parquet"
_EMB_AUDIT_FILENAME: Final[str] = "embedding_audit.json"
_WIN_EMB_FILENAME: Final[str] = "window_embeddings.parquet"
_BASE_EMB_FILENAME: Final[str] = "baseline_embeddings.parquet"

EXPECTED_MODALITIES_BY_MODE: Final[dict[TransferMode, frozenset[Modality]]] = {
    "multimodal": frozenset({"eeg", "ppg"}),
    "eeg_only": frozenset({"eeg"}),
}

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
class LoadedTransferInputs:
    """Verified source/target provenance and preprocessed target feature matrices."""

    source_dataset: str
    target_dataset: str
    evaluated_modes: tuple[TransferMode, ...]
    trainer: Literal["torch", "mock"]
    is_synthetic: bool
    source_data_dir: Path
    target_data_dir: Path
    transfer_dir: Path
    target_manifest_path: Path
    max_manifest_bytes: int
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


def check_transfer_dir_hierarchy(transfer_dir: Path) -> None:
    """Reject symlinks on transfer_dir or its immediate parent."""
    check_not_symlink_dir(transfer_dir.parent, label="transfer_dir parent")
    check_not_symlink_dir(transfer_dir, label="transfer_dir")


def validate_dataset_pair(source_dataset: str, target_dataset: str) -> None:
    """Validate source and target identifiers are safe and distinct."""
    if not _SAFE_ID_RE.fullmatch(source_dataset):
        msg = f"Invalid source_dataset {source_dataset!r}: must match {SAFE_IDENTIFIER_PATTERN}"
        raise EvaluationError(msg)
    if not _SAFE_ID_RE.fullmatch(target_dataset):
        msg = f"Invalid target_dataset {target_dataset!r}: must match {SAFE_IDENTIFIER_PATTERN}"
        raise EvaluationError(msg)
    if source_dataset == target_dataset:
        msg = f"source_dataset and target_dataset must differ (got {source_dataset!r})"
        raise EvaluationError(msg)


def assert_target_dataset_config(config: SamavConfig, target_dataset: str) -> int:
    """Require config.dataset to exist, match target_dataset, and return max_manifest_bytes."""
    if config.dataset is None:
        msg = "SamavConfig.dataset is required for zero-shot transfer"
        raise EvaluationError(msg)
    if config.dataset.name != target_dataset:
        msg = (
            f"Loaded dataset config {config.dataset.name!r} does not match "
            f"target_dataset {target_dataset!r}"
        )
        raise EvaluationError(msg)
    return config.dataset.max_manifest_bytes


def validate_safe_checkpoint_path(teacher_dir: Path, rel_path: str) -> Path:
    """Check every path component below teacher_dir for symlinks BEFORE calling .resolve()."""
    try:
        clean_rel = _validate_safe_rel_posix_path(rel_path, field_name="checkpoint_rel_path")
    except ValueError as exc:
        msg = f"Unsafe checkpoint relative path: {exc}"
        raise EvaluationError(msg) from exc

    cur = teacher_dir
    for part in Path(clean_rel).parts:
        cur = cur / part
        if cur.is_symlink():
            msg = f"Refusing symlink checkpoint path component: {cur}"
            raise EvaluationError(msg)

    resolved_dir = teacher_dir.resolve()
    resolved_ckpt = cur.resolve()
    if not resolved_ckpt.is_relative_to(resolved_dir):
        msg = f"Checkpoint path escapes source teacher_dir: {rel_path!r}"
        raise EvaluationError(msg)
    return resolved_ckpt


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
        if col not in table.column_names or table.column(col).null_count > 0:
            msg = f"Target manifest.parquet missing or null column {col!r}"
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
    stress_list = [
        1 if str(q) == "HALV" else 0 for q in table_sorted.column("quadrant").to_pylist()
    ]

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
    expected_baselines: int,
    target_window_ids: NDArray[np.int64],
    target_subject_ids: tuple[str, ...],
    max_parquet_bytes: int,
) -> tuple[NDArray[np.float32], str, str | None]:
    win_table, win_sha = read_bounded_eval_parquet_and_sha256(
        emb_dir / _WIN_EMB_FILENAME,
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

    base_table, base_sha = read_bounded_eval_parquet_and_sha256(
        emb_dir / _BASE_EMB_FILENAME,
        max_bytes=max_parquet_bytes,
        label=f"target {_BASE_EMB_FILENAME}",
    )
    if base_table.num_rows != expected_baselines:
        msg = (
            f"Target {_BASE_EMB_FILENAME} row count ({base_table.num_rows}) "
            f"!= embedding_audit.actual_baselines ({expected_baselines})"
        )
        raise EvaluationError(msg)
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
    centroids: dict[str, NDArray[np.float32]] = {
        subj: np.mean(np.vstack(vecs), axis=0, dtype=np.float64).astype(np.float32)
        for subj, vecs in accum.items()
    }
    missing_subjs = sorted(set(target_subject_ids) - set(centroids.keys()))
    if missing_subjs:
        msg = f"Target {_BASE_EMB_FILENAME} missing resting baselines for: {missing_subjs[:5]}"
        raise EvaluationError(msg)

    centered = np.empty_like(win_mat, dtype=np.float32)
    for row_idx, subj in enumerate(target_subject_ids):
        centered[row_idx] = (
            win_mat[row_idx].astype(np.float64) - centroids[subj].astype(np.float64)
        ).astype(np.float32)
    return np.ascontiguousarray(centered, dtype=np.float32), win_sha, base_sha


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

        if not audit.passed or audit.dataset != source_dataset or audit.is_synthetic != synthetic:
            msg = f"Source teacher_audit.json ({mode}) failed provenance/synthetic check"
            raise EvaluationError(msg)
        expected_model = TEACHER_MODE_TO_MODEL_NAME[mode]
        if audit.mode != mode or audit.model_name != expected_model:
            msg = (
                f"Source teacher mode/model mismatch: got ({audit.mode!r}, {audit.model_name!r}), "
                f"expected ({mode!r}, {expected_model!r})"
            )
            raise EvaluationError(msg)
        expected_mods = EXPECTED_MODALITIES_BY_MODE[mode]
        if set(audit.modalities) != expected_mods or len(audit.modalities) != len(expected_mods):
            msg = (
                f"Source teacher ({mode}) modalities {audit.modalities!r} do not match "
                f"expected {sorted(expected_mods)!r}"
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
            if not recs or len(recs) > eval_cfg.transfer_max_source_folds:
                msg = f"Invalid source fold count ({len(recs)}) for {mode}/{proto}"
                raise EvaluationError(msg)
            fids = tuple(r.fold_id for r in recs)
            if len(set(fids)) != len(fids):
                msg = f"Duplicate fold_id in source teacher ({mode}/{proto})"
                raise EvaluationError(msg)
            for rec in recs:
                validate_safe_checkpoint_path(t_dir, rec.vk_checkpoint_rel_path)
                validate_safe_checkpoint_path(t_dir, rec.final_checkpoint_rel_path)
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


def _load_source_norm_and_target_emb(
    *,
    mod: Modality,
    prov_encoder: str,
    prov_dim: int,
    prov_enc_hash: str,
    prov_fold_stats_sha: str,
    prov_norm_cfg_hash: str,
    prov_centering: bool,
    prov_zscore: bool,
    src_norm_dir: Path,
    tgt_emb_dir: Path,
    source_dataset: str,
    target_dataset: str,
    synthetic: bool,
    eval_cfg: EvalConfig,
    source_folds_by_proto: Mapping[SplitProtocol, tuple[int, ...]],
    tgt_manifest_sha: str,
    tgt_wids_sha: str,
    tgt_wids: NDArray[np.int64],
    tgt_subjs: tuple[str, ...],
    tgt_n_subj: int,
    tgt_n_win: int,
) -> tuple[
    dict[tuple[SplitProtocol, int], tuple[NDArray[np.float32], NDArray[np.float32]]],
    NDArray[np.float32],
    str,
    TransferModalityParityRecord,
]:
    check_not_symlink_dir(src_norm_dir, label=f"source norm dir ({mod})")
    norm_audit_path = src_norm_dir / _NORM_AUDIT_FILENAME
    check_regular_bounded_file(
        norm_audit_path,
        max_bytes=eval_cfg.max_audit_json_bytes,
        label=f"source {_NORM_AUDIT_FILENAME} ({mod})",
    )
    try:
        norm_audit = read_bounded_json(
            norm_audit_path, UpstreamNormProvenance, max_bytes=eval_cfg.max_audit_json_bytes
        )
    except ComputeError as exc:
        msg = f"Invalid source {_NORM_AUDIT_FILENAME} ({mod}): {exc}"
        raise EvaluationError(msg) from exc

    if (
        not norm_audit.passed
        or norm_audit.dataset != source_dataset
        or norm_audit.is_synthetic != synthetic
        or norm_audit.config_hash != prov_norm_cfg_hash
        or norm_audit.encoder_name != prov_encoder
        or norm_audit.embedding_dim != prov_dim
        or norm_audit.encoder_config_hash != prov_enc_hash
        or norm_audit.apply_subject_baseline_centering != prov_centering
        or norm_audit.apply_fold_local_zscore != prov_zscore
    ):
        msg = f"Source normalization provenance mismatch for {mod!r}"
        raise EvaluationError(msg)

    src_norm_audit_sha = compute_file_sha256(norm_audit_path)
    fold_stats = _load_source_fold_stats(
        fold_stats_path=src_norm_dir / _FOLD_STATS_FILENAME,
        embedding_dim=prov_dim,
        expected_sha256=prov_fold_stats_sha,
        max_parquet_bytes=eval_cfg.max_parquet_bytes,
        source_folds_by_protocol=source_folds_by_proto,
    )

    check_not_symlink_dir(tgt_emb_dir, label=f"target embedding dir ({mod})")
    emb_audit_path = tgt_emb_dir / _EMB_AUDIT_FILENAME
    check_regular_bounded_file(
        emb_audit_path,
        max_bytes=eval_cfg.max_audit_json_bytes,
        label=f"target {_EMB_AUDIT_FILENAME} ({mod})",
    )
    try:
        emb_audit = read_bounded_json(
            emb_audit_path, UpstreamEmbeddingProvenance, max_bytes=eval_cfg.max_audit_json_bytes
        )
    except ComputeError as exc:
        msg = f"Invalid target {_EMB_AUDIT_FILENAME} ({mod}): {exc}"
        raise EvaluationError(msg) from exc

    if (
        not emb_audit.passed
        or emb_audit.dataset != target_dataset
        or emb_audit.modality != mod
        or emb_audit.is_synthetic != synthetic
    ):
        msg = f"Target embedding audit invalid/mismatched for {mod!r}"
        raise EvaluationError(msg)
    if (
        emb_audit.encoder_name != prov_encoder
        or emb_audit.embedding_dim != prov_dim
        or emb_audit.encoder_config_hash != prov_enc_hash
    ):
        msg = (
            f"Cross-dataset encoder parity mismatch for {mod!r}: "
            f"source=({prov_encoder}, dim={prov_dim}, hash={prov_enc_hash[:12]}) "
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
        embedding_dim=prov_dim,
        apply_centering=prov_centering,
        expected_baselines=emb_audit.actual_baselines,
        target_window_ids=tgt_wids,
        target_subject_ids=tgt_subjs,
        max_parquet_bytes=eval_cfg.max_parquet_bytes,
    )
    parity = TransferModalityParityRecord(
        modality=mod,
        encoder_name=prov_encoder,
        embedding_dim=prov_dim,
        encoder_config_hash=prov_enc_hash,
        apply_subject_baseline_centering=prov_centering,
        apply_fold_local_zscore=prov_zscore,
        source_fold_stats_sha256=prov_fold_stats_sha,
        source_norm_audit_sha256=src_norm_audit_sha,
        target_embedding_audit_sha256=target_emb_audit_sha,
        target_window_embeddings_sha256=win_sha,
        target_baseline_embeddings_sha256=base_sha,
    )
    return fold_stats, target_x, target_emb_audit_sha, parity


def load_transfer_inputs(request: TransferPipelineRequest) -> LoadedTransferInputs:
    """Validate/load source provenance and target embeddings (zero target splits)."""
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
    max_manifest_bytes = assert_target_dataset_config(cfg, request.target_dataset)
    validate_dataset_pair(request.source_dataset, request.target_dataset)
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
    check_transfer_dir_hierarchy(out_dir)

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

    tgt_proc_subdir = "synthetic/processed" if request.synthetic else "processed"
    tgt_manifest_path = tgt_dir / tgt_proc_subdir / request.target_dataset / "manifest.parquet"
    check_not_symlink_dir(tgt_manifest_path.parent, label="target processed_dir")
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
        fold_stats, target_x, emb_sha, parity = _load_source_norm_and_target_emb(
            mod=mod,
            prov_encoder=prov.encoder_name,
            prov_dim=prov.embedding_dim,
            prov_enc_hash=prov.encoder_config_hash,
            prov_fold_stats_sha=prov.fold_stats_sha256,
            prov_norm_cfg_hash=prov.norm_audit_config_hash,
            prov_centering=prov.apply_subject_baseline_centering,
            prov_zscore=prov.apply_fold_local_zscore,
            src_norm_dir=src_dir / norm_subdir / request.source_dataset / mod / prov.encoder_name,
            tgt_emb_dir=tgt_dir / emb_subdir / request.target_dataset / mod / prov.encoder_name,
            source_dataset=request.source_dataset,
            target_dataset=request.target_dataset,
            synthetic=request.synthetic,
            eval_cfg=eval_cfg,
            source_folds_by_proto=source_folds_by_proto,
            tgt_manifest_sha=tgt_manifest_sha,
            tgt_wids_sha=tgt_wids_sha,
            tgt_wids=tgt_wids,
            tgt_subjs=tgt_subjs,
            tgt_n_subj=tgt_n_subj,
            tgt_n_win=tgt_n_win,
        )
        source_fold_stats_by_mod[mod] = fold_stats
        target_x_by_mod[mod] = target_x
        target_emb_audit_shas[mod] = emb_sha
        modality_parity[mod] = parity

    return LoadedTransferInputs(
        source_dataset=request.source_dataset,
        target_dataset=request.target_dataset,
        evaluated_modes=evaluated_modes,
        trainer=trainer,
        is_synthetic=request.synthetic,
        source_data_dir=src_dir,
        target_data_dir=tgt_dir,
        transfer_dir=out_dir,
        target_manifest_path=tgt_manifest_path,
        max_manifest_bytes=max_manifest_bytes,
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


def write_transfer_predictions_parquet(
    rows: Sequence[TransferPredictionRow],
    output_path: Path,
) -> int:
    """Write canonically sorted TransferPredictionRow sequence to zstd Parquet."""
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
    """Write canonically sorted TransferBootstrapResult sequence to zstd Parquet."""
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
