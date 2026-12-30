"""Read-only 5-gate integrity, provenance, key-alignment, and anti-collapse verifier."""

import hashlib
import re
from pathlib import Path
from typing import Final

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from numpy.typing import NDArray
from pydantic import ValidationError

from samav.compute.base import HardwareTelemetry
from samav.compute.runtime import read_bounded_json, utc_now_iso
from samav.config.schema import (
    SAFE_IDENTIFIER_PATTERN,
    ComputeBackendName,
    DatasetConfig,
    EmbeddingsConfig,
)
from samav.data.verifier import check_dvc_status
from samav.embeddings.base import (
    BASELINE_EMBEDDINGS_FILENAME,
    EMBEDDING_AUDIT_FILENAME,
    WINDOW_EMBEDDINGS_FILENAME,
    DvcStatus,
    EmbeddingAuditReport,
    EmbeddingVerificationResult,
    SubjectNormSummary,
    compute_encoder_config_hash,
)
from samav.errors import ComputeError, EmbeddingError

_STREAM_CHUNK_BYTES: Final[int] = 1024 * 1024
_EPS: Final[float] = 1e-12
_SAFE_SUBJECT_RE: Final[re.Pattern[str]] = re.compile(SAFE_IDENTIFIER_PATTERN)


def compute_file_sha256(path: Path) -> str:
    """Compute lowercase SHA-256 hex digest of a regular non-symlink file."""
    if path.is_symlink():
        msg = f"Refusing symlink file for SHA-256: {path}"
        raise EmbeddingError(msg)
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_STREAM_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def compute_window_ids_sha256(window_ids: list[int]) -> str:
    """Compute deterministic SHA-256 over sorted window_id integers."""
    digest = hashlib.sha256()
    for wid in sorted(window_ids):
        digest.update(f"{wid}\n".encode("ascii"))
    return digest.hexdigest()


def expected_window_columns(embedding_dim: int) -> tuple[str, ...]:
    """Return exact column order for window_embeddings.parquet."""
    return (
        "window_id",
        "subject_id",
        "trial_idx",
        "window_idx",
        *(f"emb_{i}" for i in range(embedding_dim)),
    )


def expected_baseline_columns(embedding_dim: int) -> tuple[str, ...]:
    """Return exact column order for baseline_embeddings.parquet."""
    return (
        "subject_id",
        "trial_idx",
        *(f"emb_{i}" for i in range(embedding_dim)),
    )


def build_window_arrow_schema(embedding_dim: int) -> pa.Schema:
    """Build explicit PyArrow schema for window_embeddings.parquet."""
    fields = [
        pa.field("window_id", pa.int64(), nullable=False),
        pa.field("subject_id", pa.string(), nullable=False),
        pa.field("trial_idx", pa.int64(), nullable=False),
        pa.field("window_idx", pa.int64(), nullable=False),
        *(pa.field(f"emb_{i}", pa.float32(), nullable=False) for i in range(embedding_dim)),
    ]
    return pa.schema(fields)


def build_baseline_arrow_schema(embedding_dim: int) -> pa.Schema:
    """Build explicit PyArrow schema for baseline_embeddings.parquet."""
    fields = [
        pa.field("subject_id", pa.string(), nullable=False),
        pa.field("trial_idx", pa.int64(), nullable=False),
        *(pa.field(f"emb_{i}", pa.float32(), nullable=False) for i in range(embedding_dim)),
    ]
    return pa.schema(fields)


def read_bounded_parquet(path: Path, *, max_bytes: int, label: str) -> pa.Table:
    """Read a non-symlink Parquet file enforcing max_bytes before loading."""
    if path.is_symlink():
        msg = f"Refusing symlink {label} Parquet file: {path}"
        raise EmbeddingError(msg)
    if not path.is_file():
        msg = f"Required {label} Parquet file not found: {path}"
        raise EmbeddingError(msg)
    size_bytes = path.stat().st_size
    if size_bytes > max_bytes:
        msg = f"{label} Parquet file exceeds max_bytes ({size_bytes} > {max_bytes}): {path}"
        raise EmbeddingError(msg)
    try:
        return pq.read_table(path)
    except (OSError, pa.ArrowInvalid, pa.ArrowException) as exc:
        msg = f"Failed to read {label} Parquet file {path}: {exc}"
        raise EmbeddingError(msg) from exc


def validate_embedding_table_schema(
    table: pa.Table,
    *,
    kind: str,
    embedding_dim: int,
) -> list[str]:
    """Validate exact column names, order, and types for window or baseline tables."""
    errors: list[str] = []
    if kind == "window":
        exp_schema = build_window_arrow_schema(embedding_dim)
    else:
        exp_schema = build_baseline_arrow_schema(embedding_dim)

    actual_names = tuple(table.schema.names)
    expected_names = tuple(exp_schema.names)
    if actual_names != expected_names:
        errors.append(
            f"{kind} schema column mismatch: got {len(actual_names)} cols "
            f"(first 6: {actual_names[:6]}), expected {len(expected_names)} cols "
            f"(first 6: {expected_names[:6]})"
        )
        return errors

    for field in exp_schema:
        actual_field = table.schema.field(field.name)
        if actual_field.type != field.type:
            # Allow large_string only as string mismatch reporting; enforce exact types.
            errors.append(
                f"{kind} column {field.name!r} has type {actual_field.type}, expected {field.type}"
            )
        col_nulls = int(table.column(field.name).null_count)
        if col_nulls > 0:
            errors.append(f"{kind} column {field.name!r} contains {col_nulls} null value(s)")
    return errors


def extract_embedding_matrix(table: pa.Table, *, embedding_dim: int) -> NDArray[np.float32]:
    """Extract (N, D) float32 embedding matrix from validated Parquet table."""
    cols = [table.column(f"emb_{i}").to_numpy(zero_copy_only=False) for i in range(embedding_dim)]
    if not cols:
        return np.empty((table.num_rows, 0), dtype=np.float32)
    return np.asarray(np.column_stack(cols), dtype=np.float32)


def _cosine_similarity(vec_a: NDArray[np.float64], vec_b: NDArray[np.float64]) -> float:
    norm_a = float(np.linalg.norm(vec_a))
    norm_b = float(np.linalg.norm(vec_b))
    if norm_a <= _EPS or norm_b <= _EPS or not np.isfinite(norm_a) or not np.isfinite(norm_b):
        return 0.0
    val = float(np.dot(vec_a, vec_b) / (norm_a * norm_b))
    if not np.isfinite(val):
        return 0.0
    return max(-1.0, min(1.0, val))


def _compute_matrix_metrics(
    matrix: NDArray[np.float32],
    *,
    label: str,
    min_median_dim_std: float,
    min_l2_norm_eps: float,
) -> tuple[int, float, float, float, float, list[str]]:
    """Compute (nan_inf_count, median_dim_std, min_l2, mean_l2, std_l2, errors)."""
    errors: list[str] = []
    if matrix.size == 0:
        errors.append(f"{label} embedding matrix is empty")
        return 0, 0.0, 0.0, 0.0, 0.0, errors

    nan_inf_count = int(np.count_nonzero(~np.isfinite(matrix)))
    if nan_inf_count > 0:
        errors.append(f"{label} embeddings contain {nan_inf_count} NaN/Inf values")
        return nan_inf_count, 0.0, 0.0, 0.0, 0.0, errors

    mat64 = matrix.astype(np.float64, copy=False)
    dim_stds = np.std(mat64, axis=0)
    median_dim_std = float(np.median(dim_stds))
    if median_dim_std <= min_median_dim_std:
        errors.append(
            f"{label} median_dim_std ({median_dim_std:.3e}) <= "
            f"min_median_dim_std ({min_median_dim_std:.3e})"
        )

    norms = np.linalg.norm(mat64, axis=1)
    min_l2 = float(np.min(norms))
    mean_l2 = float(np.mean(norms))
    std_l2 = float(np.std(norms))
    if not np.all(np.isfinite(norms)) or min_l2 <= min_l2_norm_eps:
        errors.append(
            f"{label} min L2 norm ({min_l2:.3e}) must be finite and > "
            f"min_l2_norm_eps ({min_l2_norm_eps:.3e})"
        )
    return 0, median_dim_std, min_l2, mean_l2, std_l2, errors


def _compute_subject_summaries(
    win_subjects: list[str],
    win_matrix: NDArray[np.float32],
    base_subjects: list[str],
    base_matrix: NDArray[np.float32],
    *,
    subject_collapse_std_eps: float,
) -> tuple[tuple[SubjectNormSummary, ...], tuple[str, ...], float, float, list[str]]:
    """Compute per-subject norm/collapse stats and P1-S10 baseline-window diagnostics."""
    win_idx_by_subj: dict[str, list[int]] = {}
    for idx, sid in enumerate(win_subjects):
        win_idx_by_subj.setdefault(sid, []).append(idx)
    base_idx_by_subj: dict[str, list[int]] = {}
    for idx, sid in enumerate(base_subjects):
        base_idx_by_subj.setdefault(sid, []).append(idx)

    all_subjects = sorted(set(win_idx_by_subj) | set(base_idx_by_subj))
    summaries: list[SubjectNormSummary] = []
    collapsed: list[str] = []
    cosines: list[float] = []
    ratios: list[float] = []
    invalid_sids: list[str] = []

    for sid in all_subjects:
        if not _SAFE_SUBJECT_RE.fullmatch(sid):
            invalid_sids.append(sid)
            continue
        w_idxs = win_idx_by_subj.get(sid, [])
        b_idxs = base_idx_by_subj.get(sid, [])
        w_mat = (
            win_matrix[w_idxs].astype(np.float64, copy=False)
            if w_idxs
            else np.empty((0, win_matrix.shape[1]), dtype=np.float64)
        )
        b_mat = (
            base_matrix[b_idxs].astype(np.float64, copy=False)
            if b_idxs
            else np.empty((0, base_matrix.shape[1]), dtype=np.float64)
        )

        w_finite = w_mat.size > 0 and bool(np.all(np.isfinite(w_mat)))
        b_finite = b_mat.size > 0 and bool(np.all(np.isfinite(b_mat)))

        w_norms = np.linalg.norm(w_mat, axis=1) if w_finite else np.array([0.0])
        b_norms = np.linalg.norm(b_mat, axis=1) if b_finite else np.array([0.0])
        w_norm_mean = float(np.mean(w_norms)) if w_finite else 0.0
        w_norm_std = float(np.std(w_norms)) if w_finite else 0.0
        b_norm_mean = float(np.mean(b_norms)) if b_finite else 0.0

        w_max_dim_std = float(np.max(np.std(w_mat, axis=0))) if w_finite else 0.0
        b_max_dim_std = float(np.max(np.std(b_mat, axis=0))) if b_finite else 0.0

        is_collapsed = (w_finite and w_max_dim_std <= subject_collapse_std_eps) or (
            b_finite and b_max_dim_std <= subject_collapse_std_eps
        )
        if is_collapsed:
            collapsed.append(sid)

        if w_finite and b_finite and w_mat.shape[1] == b_mat.shape[1]:
            cos_val = _cosine_similarity(np.mean(b_mat, axis=0), np.mean(w_mat, axis=0))
            ratio_val = b_norm_mean / w_norm_mean if w_norm_mean > _EPS else 0.0
            cosines.append(cos_val)
            ratios.append(ratio_val)
        else:
            cos_val = 0.0
            ratio_val = 0.0

        summaries.append(
            SubjectNormSummary(
                subject_id=sid,
                window_count=len(w_idxs),
                baseline_count=len(b_idxs),
                window_l2_norm_mean=w_norm_mean,
                window_l2_norm_std=w_norm_std,
                baseline_l2_norm_mean=b_norm_mean,
                window_max_dim_std=w_max_dim_std,
                baseline_max_dim_std=b_max_dim_std,
                baseline_window_centroid_cosine=cos_val,
                baseline_window_norm_ratio=ratio_val,
            )
        )

    cos_mean = float(np.mean(cosines)) if cosines else 0.0
    ratio_mean = float(np.mean(ratios)) if ratios else 0.0
    return tuple(summaries), tuple(collapsed), cos_mean, ratio_mean, invalid_sids


def load_manifest_keys(
    manifest_path: Path,
    *,
    max_manifest_bytes: int,
) -> tuple[pa.Table, list[int], list[tuple[str, int]], str, str]:
    """Load manifest.parquet and return (table, sorted window_ids, baseline_keys, shas)."""
    table = read_bounded_parquet(manifest_path, max_bytes=max_manifest_bytes, label="manifest")
    required = {
        "window_id",
        "subject_id",
        "trial_idx",
        "window_idx",
        "signal_path",
        "start_sample",
        "end_sample",
        "baseline_end_sample",
        "sample_rate_hz",
    }
    missing = sorted(required - set(table.schema.names))
    if missing:
        msg = f"manifest.parquet missing required columns: {missing}"
        raise EmbeddingError(msg)

    for col_name in sorted(required):
        null_count = int(table.column(col_name).null_count)
        if null_count > 0:
            msg = f"manifest.parquet column {col_name!r} contains {null_count} null value(s)"
            raise EmbeddingError(msg)

    raw_wids = [int(v) for v in table.column("window_id").to_pylist()]
    if len(set(raw_wids)) != len(raw_wids):
        msg = "manifest.parquet contains duplicate window_id values"
        raise EmbeddingError(msg)
    sorted_wids = sorted(raw_wids)

    subjects = [str(v) for v in table.column("subject_id").to_pylist()]
    trials = [int(v) for v in table.column("trial_idx").to_pylist()]
    baseline_keys = sorted(set(zip(subjects, trials, strict=True)))

    manifest_sha = compute_file_sha256(manifest_path)
    window_ids_sha = compute_window_ids_sha256(sorted_wids)
    return table, sorted_wids, baseline_keys, manifest_sha, window_ids_sha


def evaluate_eeg_embeddings(
    *,
    embeddings_dir: Path,
    manifest_path: Path,
    dataset_cfg: DatasetConfig,
    embeddings_cfg: EmbeddingsConfig,
    is_synthetic: bool,
    strict_full: bool,
    backend: ComputeBackendName,
    hardware_telemetry: HardwareTelemetry,
    git_sha: str,
    config_hash: str,
    encoder_config_hash: str,
    computed_subjects: int,
    skipped_subjects: int,
    elapsed_sec: float,
    dvc_status: DvcStatus,
    mlflow_run_id: str | None = None,
    flatline_window_count: int = 0,
    flatline_baseline_count: int = 0,
    initial_warnings: tuple[str, ...] = (),
    window_path_override: Path | None = None,
    baseline_path_override: Path | None = None,
) -> EmbeddingAuditReport:
    """Evaluate all 5 FR-3 integrity gates on merged Parquet files and build audit report."""
    errors: list[str] = []
    warnings: list[str] = list(initial_warnings)

    manifest_tbl, exp_wids, exp_base_keys, manifest_sha, window_ids_sha = load_manifest_keys(
        manifest_path,
        max_manifest_bytes=embeddings_cfg.max_manifest_bytes,
    )
    exp_meta_by_wid: dict[int, tuple[str, int, int]] = {
        int(wid): (str(sid), int(t_idx), int(w_idx))
        for wid, sid, t_idx, w_idx in zip(
            manifest_tbl.column("window_id").to_pylist(),
            manifest_tbl.column("subject_id").to_pylist(),
            manifest_tbl.column("trial_idx").to_pylist(),
            manifest_tbl.column("window_idx").to_pylist(),
            strict=True,
        )
    }
    exp_subjects_list = sorted({sid for sid, _t in exp_base_keys})
    expected_windows_per_trial = (
        (dataset_cfg.trial_sec - dataset_cfg.window_sec) // dataset_cfg.step_sec
    ) + 1
    if strict_full or not is_synthetic:
        expected_subjects = dataset_cfg.expected_subjects
        expected_windows = (
            expected_subjects * dataset_cfg.expected_trials_per_subject * expected_windows_per_trial
        )
        expected_baselines = expected_subjects * dataset_cfg.expected_trials_per_subject
    else:
        expected_subjects = len(exp_subjects_list)
        expected_windows = len(exp_wids)
        expected_baselines = len(exp_base_keys)

    if len(exp_wids) > embeddings_cfg.max_windows:
        errors.append(
            f"Window count ({len(exp_wids)}) exceeds max_windows ({embeddings_cfg.max_windows})"
        )

    win_path = (
        window_path_override
        if window_path_override is not None
        else embeddings_dir / WINDOW_EMBEDDINGS_FILENAME
    )
    base_path = (
        baseline_path_override
        if baseline_path_override is not None
        else embeddings_dir / BASELINE_EMBEDDINGS_FILENAME
    )
    win_tbl = read_bounded_parquet(
        win_path,
        max_bytes=embeddings_cfg.max_parquet_bytes,
        label="window_embeddings",
    )
    base_tbl = read_bounded_parquet(
        base_path,
        max_bytes=embeddings_cfg.max_parquet_bytes,
        label="baseline_embeddings",
    )

    schema_errs = validate_embedding_table_schema(
        win_tbl,
        kind="window",
        embedding_dim=embeddings_cfg.embedding_dim,
    )
    schema_errs.extend(
        validate_embedding_table_schema(
            base_tbl,
            kind="baseline",
            embedding_dim=embeddings_cfg.embedding_dim,
        )
    )
    errors.extend(schema_errs)

    actual_wids: list[int] = []
    win_subjects: list[str] = []
    base_subjects: list[str] = []
    actual_base_keys: list[tuple[str, int]] = []
    actual_subjects = 0

    if not schema_errs:
        actual_wids = [int(v) for v in win_tbl.column("window_id").to_pylist()]
        win_subjects = [str(v) for v in win_tbl.column("subject_id").to_pylist()]
        win_trials = [int(v) for v in win_tbl.column("trial_idx").to_pylist()]
        win_widxs = [int(v) for v in win_tbl.column("window_idx").to_pylist()]
        base_subjects = [str(v) for v in base_tbl.column("subject_id").to_pylist()]
        base_trials = [int(v) for v in base_tbl.column("trial_idx").to_pylist()]
        actual_base_keys = list(zip(base_subjects, base_trials, strict=True))
        actual_subjects = len(set(win_subjects))

        if len(set(actual_wids)) != len(actual_wids):
            errors.append("window_embeddings.parquet contains duplicate window_id values")
        elif actual_wids != exp_wids:
            missing_w = len(set(exp_wids) - set(actual_wids))
            extra_w = len(set(actual_wids) - set(exp_wids))
            if missing_w or extra_w:
                errors.append(
                    f"window_embeddings window_id mismatch vs manifest "
                    f"(missing={missing_w}, extra={extra_w})"
                )
            else:
                errors.append("window_embeddings.parquet is not sorted ascending by window_id")
        else:
            row_meta_mismatches = 0
            for wid, sid, t_idx, w_idx in zip(
                actual_wids, win_subjects, win_trials, win_widxs, strict=True
            ):
                if exp_meta_by_wid.get(wid) != (sid, t_idx, w_idx):
                    row_meta_mismatches += 1
            if row_meta_mismatches > 0:
                errors.append(
                    f"window_embeddings row metadata mismatch vs manifest for "
                    f"{row_meta_mismatches} row(s) on (subject_id, trial_idx, window_idx)"
                )

        if len(set(actual_base_keys)) != len(actual_base_keys):
            errors.append(
                "baseline_embeddings.parquet contains duplicate (subject_id, trial_idx) keys"
            )
        elif actual_base_keys != exp_base_keys:
            missing_b = len(set(exp_base_keys) - set(actual_base_keys))
            extra_b = len(set(actual_base_keys) - set(exp_base_keys))
            if missing_b or extra_b:
                errors.append(
                    f"baseline_embeddings (subject_id, trial_idx) mismatch vs manifest "
                    f"(missing={missing_b}, extra={extra_b})"
                )
            else:
                errors.append(
                    "baseline_embeddings.parquet is not sorted ascending by (subject_id, trial_idx)"
                )

        if strict_full or not is_synthetic:
            if actual_subjects != expected_subjects:
                errors.append(
                    "Subject count mismatch: "
                    f"actual={actual_subjects}, expected={expected_subjects}"
                )
            if len(actual_wids) != expected_windows:
                errors.append(
                    f"Window count mismatch: actual={len(actual_wids)}, expected={expected_windows}"
                )
            if len(actual_base_keys) != expected_baselines:
                errors.append(
                    f"Baseline count mismatch: actual={len(actual_base_keys)}, "
                    f"expected={expected_baselines}"
                )

        win_mat = extract_embedding_matrix(win_tbl, embedding_dim=embeddings_cfg.embedding_dim)
        base_mat = extract_embedding_matrix(base_tbl, embedding_dim=embeddings_cfg.embedding_dim)

        w_nan, w_med_std, w_min_l2, w_mean_l2, w_std_l2, w_errs = _compute_matrix_metrics(
            win_mat,
            label="window",
            min_median_dim_std=embeddings_cfg.min_median_dim_std,
            min_l2_norm_eps=embeddings_cfg.min_l2_norm_eps,
        )
        b_nan, b_med_std, b_min_l2, b_mean_l2, b_std_l2, b_errs = _compute_matrix_metrics(
            base_mat,
            label="baseline",
            min_median_dim_std=embeddings_cfg.min_median_dim_std,
            min_l2_norm_eps=embeddings_cfg.min_l2_norm_eps,
        )
        errors.extend(w_errs)
        errors.extend(b_errs)

        summaries, collapsed, cos_mean, ratio_mean, invalid_sids = _compute_subject_summaries(
            win_subjects,
            win_mat,
            base_subjects,
            base_mat,
            subject_collapse_std_eps=embeddings_cfg.subject_collapse_std_eps,
        )
        if invalid_sids:
            errors.append(f"Invalid subject_id value(s) in embeddings: {invalid_sids[:8]}")
        if collapsed:
            errors.append(f"Collapsed constant-vector subject(s) detected: {list(collapsed)}")
    else:
        w_nan = 0
        b_nan = 0
        w_med_std = 0.0
        b_med_std = 0.0
        w_min_l2 = 0.0
        w_mean_l2 = 0.0
        w_std_l2 = 0.0
        b_min_l2 = 0.0
        b_mean_l2 = 0.0
        b_std_l2 = 0.0
        summaries = ()
        collapsed = ()
        cos_mean = 0.0
        ratio_mean = 0.0

    actual_windows = len(actual_wids)
    actual_baselines = len(actual_base_keys)
    safe_win_flat = max(0, flatline_window_count)
    safe_base_flat = max(0, flatline_baseline_count)
    if flatline_window_count < 0 or flatline_window_count > actual_windows:
        errors.append(
            f"flatline_window_count ({flatline_window_count}) out of bounds [0, {actual_windows}]"
        )
    if flatline_baseline_count < 0 or flatline_baseline_count > actual_baselines:
        errors.append(
            f"flatline_baseline_count ({flatline_baseline_count}) out of bounds "
            f"[0, {actual_baselines}]"
        )
    flatline_ratio = (
        float(safe_win_flat) / float(actual_windows)
        if actual_windows > 0 and safe_win_flat <= actual_windows
        else (1.0 if safe_win_flat > actual_windows and actual_windows > 0 else 0.0)
    )
    flatline_baseline_ratio = (
        float(safe_base_flat) / float(actual_baselines)
        if actual_baselines > 0 and safe_base_flat <= actual_baselines
        else (1.0 if safe_base_flat > actual_baselines and actual_baselines > 0 else 0.0)
    )
    if embeddings_cfg.modality == "eda":
        if flatline_ratio > embeddings_cfg.max_flatline_ratio:
            errors.append(
                f"EDA flatline_ratio ({flatline_ratio:.4f}) exceeds "
                f"max_flatline_ratio ({embeddings_cfg.max_flatline_ratio:.4f})"
            )
        if flatline_baseline_ratio > embeddings_cfg.max_flatline_ratio:
            errors.append(
                f"EDA flatline_baseline_ratio ({flatline_baseline_ratio:.4f}) exceeds "
                f"max_flatline_ratio ({embeddings_cfg.max_flatline_ratio:.4f})"
            )
    if safe_win_flat > 0 or safe_base_flat > 0:
        warnings.append(
            f"Raw flatline segments detected ({embeddings_cfg.modality.upper()}): "
            f"windows={safe_win_flat}/{actual_windows} ({flatline_ratio:.2%}), "
            f"baselines={safe_base_flat}/{actual_baselines} ({flatline_baseline_ratio:.2%})"
        )

    safe_elapsed = elapsed_sec if elapsed_sec > 0.0 else 1e-6
    if elapsed_sec <= 0.0:
        errors.append(f"elapsed_sec must be > 0, got {elapsed_sec}")
    windows_per_sec = float(actual_windows) / safe_elapsed if safe_elapsed > 0.0 else 0.0
    total_subjects = computed_subjects + skipped_subjects

    return EmbeddingAuditReport(
        dataset=dataset_cfg.name,
        modality=embeddings_cfg.modality,
        is_synthetic=is_synthetic,
        generated_at_utc=utc_now_iso(),
        git_sha=git_sha,
        config_hash=config_hash,
        encoder_config_hash=encoder_config_hash,
        manifest_sha256=manifest_sha,
        window_ids_sha256=window_ids_sha,
        encoder_name=embeddings_cfg.encoder_name,
        repo_id=embeddings_cfg.repo_id,
        checkpoint_revision=embeddings_cfg.checkpoint_revision,
        positions_repo_id=embeddings_cfg.positions_repo_id,
        positions_revision=embeddings_cfg.positions_revision,
        embedding_dim=embeddings_cfg.embedding_dim,
        target_sample_rate_hz=embeddings_cfg.target_sample_rate_hz,
        pooling_mode=embeddings_cfg.pooling_mode,
        expected_subjects=expected_subjects,
        actual_subjects=actual_subjects,
        expected_windows=expected_windows,
        actual_windows=actual_windows,
        expected_baselines=expected_baselines,
        actual_baselines=actual_baselines,
        window_nan_inf_count=w_nan,
        baseline_nan_inf_count=b_nan,
        flatline_window_count=safe_win_flat,
        flatline_baseline_count=safe_base_flat,
        flatline_ratio=flatline_ratio,
        flatline_baseline_ratio=flatline_baseline_ratio,
        window_median_dim_std=w_med_std,
        baseline_median_dim_std=b_med_std,
        min_median_dim_std=embeddings_cfg.min_median_dim_std,
        constant_subject_count=len(collapsed),
        collapsed_subjects=collapsed,
        window_min_l2_norm=w_min_l2,
        window_l2_norm_mean=w_mean_l2,
        window_l2_norm_std=w_std_l2,
        baseline_min_l2_norm=b_min_l2,
        baseline_l2_norm_mean=b_mean_l2,
        baseline_l2_norm_std=b_std_l2,
        baseline_window_centroid_cosine_mean=cos_mean,
        baseline_window_norm_ratio_mean=ratio_mean,
        subject_summaries=summaries,
        backend=backend,
        hardware_telemetry=hardware_telemetry,
        total_subjects=total_subjects,
        computed_subjects=computed_subjects,
        skipped_subjects=skipped_subjects,
        elapsed_sec=safe_elapsed,
        windows_per_sec=windows_per_sec,
        dvc_status=dvc_status,
        mlflow_run_id=mlflow_run_id,
        passed=len(errors) == 0,
        errors=tuple(errors),
        warnings=tuple(warnings),
    )


def verify_eeg_embeddings(
    *,
    embeddings_dir: Path,
    processed_dir: Path,
    dataset_cfg: DatasetConfig,
    embeddings_cfg: EmbeddingsConfig,
    is_synthetic: bool,
    strict_full: bool = False,
    skip_dvc: bool = False,
) -> EmbeddingVerificationResult:
    """Read-only verification of cached EEG embeddings and embedding_audit.json."""
    errors: list[str] = []
    warnings: list[str] = []

    if embeddings_dir.is_symlink():
        msg = f"Refusing symlink embeddings directory: {embeddings_dir}"
        return EmbeddingVerificationResult(
            passed=False,
            embeddings_dir=embeddings_dir,
            errors=(msg,),
        )

    audit_path = embeddings_dir / EMBEDDING_AUDIT_FILENAME
    manifest_path = processed_dir / "manifest.parquet"
    try:
        persisted = read_bounded_json(
            audit_path,
            EmbeddingAuditReport,
            max_bytes=embeddings_cfg.max_audit_json_bytes,
        )
    except (ComputeError, ValidationError, OSError) as exc:
        return EmbeddingVerificationResult(
            passed=False,
            embeddings_dir=embeddings_dir,
            errors=(f"Failed to read {EMBEDDING_AUDIT_FILENAME}: {exc}",),
        )

    expected_encoder_hash = compute_encoder_config_hash(embeddings_cfg)
    provenance_checks = (
        ("dataset", persisted.dataset, dataset_cfg.name),
        ("modality", persisted.modality, embeddings_cfg.modality),
        ("is_synthetic", persisted.is_synthetic, is_synthetic),
        ("encoder_name", persisted.encoder_name, embeddings_cfg.encoder_name),
        ("repo_id", persisted.repo_id, embeddings_cfg.repo_id),
        ("checkpoint_revision", persisted.checkpoint_revision, embeddings_cfg.checkpoint_revision),
        ("positions_repo_id", persisted.positions_repo_id, embeddings_cfg.positions_repo_id),
        ("positions_revision", persisted.positions_revision, embeddings_cfg.positions_revision),
        ("embedding_dim", persisted.embedding_dim, embeddings_cfg.embedding_dim),
        (
            "target_sample_rate_hz",
            persisted.target_sample_rate_hz,
            embeddings_cfg.target_sample_rate_hz,
        ),
        ("pooling_mode", persisted.pooling_mode, embeddings_cfg.pooling_mode),
        ("encoder_config_hash", persisted.encoder_config_hash, expected_encoder_hash),
    )
    for field_name, persisted_val, expected_val in provenance_checks:
        if persisted_val != expected_val:
            errors.append(
                f"Audit {field_name} mismatch: persisted={persisted_val!r}, "
                f"expected={expected_val!r}"
            )

    dvc_status: DvcStatus = "skipped"
    if not skip_dvc and not is_synthetic:
        dvc_status, dvc_warn = check_dvc_status(
            embeddings_dir,
            timeout_seconds=embeddings_cfg.dvc_status_timeout_seconds,
        )
        if dvc_warn:
            warnings.append(dvc_warn)

    try:
        live_report = evaluate_eeg_embeddings(
            embeddings_dir=embeddings_dir,
            manifest_path=manifest_path,
            dataset_cfg=dataset_cfg,
            embeddings_cfg=embeddings_cfg,
            is_synthetic=is_synthetic,
            strict_full=strict_full,
            backend=persisted.backend,
            hardware_telemetry=persisted.hardware_telemetry,
            git_sha=persisted.git_sha,
            config_hash=persisted.config_hash,
            encoder_config_hash=persisted.encoder_config_hash,
            computed_subjects=persisted.computed_subjects,
            skipped_subjects=persisted.skipped_subjects,
            elapsed_sec=persisted.elapsed_sec,
            dvc_status=dvc_status,
            mlflow_run_id=persisted.mlflow_run_id,
            flatline_window_count=persisted.flatline_window_count,
            flatline_baseline_count=persisted.flatline_baseline_count,
            initial_warnings=tuple(warnings),
        )
    except (EmbeddingError, TypeError, ValueError) as exc:
        errors.append(str(exc))
        return EmbeddingVerificationResult(
            passed=False,
            embeddings_dir=embeddings_dir,
            audit_report=persisted,
            errors=tuple(errors),
            warnings=tuple(warnings),
        )

    if persisted.manifest_sha256 != live_report.manifest_sha256:
        errors.append(
            f"manifest_sha256 drift: audit={persisted.manifest_sha256}, "
            f"live={live_report.manifest_sha256}"
        )
    if persisted.window_ids_sha256 != live_report.window_ids_sha256:
        errors.append(
            f"window_ids_sha256 drift: audit={persisted.window_ids_sha256}, "
            f"live={live_report.window_ids_sha256}"
        )
    if persisted.elapsed_sec <= 0.0:
        errors.append(f"Invalid elapsed_sec in audit report: {persisted.elapsed_sec}")
    if abs(persisted.flatline_ratio - live_report.flatline_ratio) > 1e-9:
        errors.append(
            f"flatline_ratio mismatch: audit={persisted.flatline_ratio:.12g}, "
            f"recomputed={live_report.flatline_ratio:.12g}"
        )
    if abs(persisted.flatline_baseline_ratio - live_report.flatline_baseline_ratio) > 1e-9:
        errors.append(
            f"flatline_baseline_ratio mismatch: audit={persisted.flatline_baseline_ratio:.12g}, "
            f"recomputed={live_report.flatline_baseline_ratio:.12g}"
        )

    all_errors = (*errors, *live_report.errors)
    merged_warnings = tuple(dict.fromkeys((*persisted.warnings, *live_report.warnings)))
    final_report = live_report.model_copy(
        update={
            "passed": len(all_errors) == 0,
            "errors": all_errors,
            "warnings": merged_warnings,
        }
    )
    return EmbeddingVerificationResult(
        passed=final_report.passed,
        embeddings_dir=embeddings_dir,
        audit_report=final_report,
        errors=all_errors,
        warnings=final_report.warnings,
    )


evaluate_embeddings = evaluate_eeg_embeddings
verify_embeddings = verify_eeg_embeddings
