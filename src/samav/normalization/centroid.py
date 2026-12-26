"""Per-subject unlabeled pre-trial resting centroid computation and window subtraction."""

import re
from typing import Final

import numpy as np
import pyarrow as pa

from samav.config.schema import SAFE_IDENTIFIER_PATTERN
from samav.embeddings.verifier import (
    build_window_arrow_schema,
    extract_embedding_matrix,
    validate_embedding_table_schema,
)
from samav.errors import NormalizationError

_SAFE_SUBJECT_RE: Final[re.Pattern[str]] = re.compile(SAFE_IDENTIFIER_PATTERN)


def _is_strict_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def build_subject_centroids_arrow_schema(embedding_dim: int) -> pa.Schema:
    """Build explicit non-nullable PyArrow schema for subject_centroids.parquet."""
    if not _is_strict_int(embedding_dim) or embedding_dim < 1:
        msg = f"embedding_dim must be a positive integer, got {embedding_dim!r}"
        raise NormalizationError(msg)
    fields = [
        pa.field("subject_id", pa.string(), nullable=False),
        pa.field("n_baselines", pa.int64(), nullable=False),
        *(pa.field(f"emb_{i}", pa.float32(), nullable=False) for i in range(embedding_dim)),
    ]
    return pa.schema(fields)


def validate_subject_centroids_schema(table: pa.Table, *, embedding_dim: int) -> list[str]:
    """Validate exact column names, order, types, and non-null counts for subject centroids."""
    errors: list[str] = []
    exp_schema = build_subject_centroids_arrow_schema(embedding_dim)
    actual_names = tuple(table.schema.names)
    expected_names = tuple(exp_schema.names)
    if actual_names != expected_names:
        errors.append(
            f"subject_centroids schema column mismatch: got {len(actual_names)} cols "
            f"(first 6: {actual_names[:6]}), expected {len(expected_names)} cols "
            f"(first 6: {expected_names[:6]})"
        )
        return errors

    for field in exp_schema:
        actual_field = table.schema.field(field.name)
        if actual_field.type != field.type:
            errors.append(
                f"subject_centroids column {field.name!r} has type {actual_field.type}, "
                f"expected {field.type}"
            )
        null_count = int(table.column(field.name).null_count)
        if null_count > 0:
            errors.append(
                f"subject_centroids column {field.name!r} contains {null_count} null value(s)"
            )
    return errors


def _assert_valid_subject_id(subject_id: str, *, label: str) -> None:
    if not isinstance(subject_id, str) or not _SAFE_SUBJECT_RE.fullmatch(subject_id):
        msg = f"Invalid {label} subject_id {subject_id!r}: must match {SAFE_IDENTIFIER_PATTERN}"
        raise NormalizationError(msg)


def _assert_finite_matrix(matrix: np.ndarray, *, label: str) -> None:
    bad_count = int(np.count_nonzero(~np.isfinite(matrix)))
    if bad_count > 0:
        msg = f"{label} contains {bad_count} non-finite (NaN/Inf) value(s)"
        raise NormalizationError(msg)


def compute_subject_centroids(
    baseline_table: pa.Table,
    *,
    embedding_dim: int,
    min_baselines_per_subject: int,
    expected_baselines_per_subject: int | None = None,
) -> pa.Table:
    """Compute per-subject float64->float32 resting centroids strictly from baseline rows."""
    if not _is_strict_int(embedding_dim) or embedding_dim < 1:
        msg = f"embedding_dim must be a positive integer, got {embedding_dim!r}"
        raise NormalizationError(msg)
    if not _is_strict_int(min_baselines_per_subject) or min_baselines_per_subject < 1:
        msg = f"min_baselines_per_subject must be >= 1, got {min_baselines_per_subject!r}"
        raise NormalizationError(msg)
    if expected_baselines_per_subject is not None and (
        not _is_strict_int(expected_baselines_per_subject) or expected_baselines_per_subject < 1
    ):
        msg = f"expected_baselines_per_subject must be >= 1, got {expected_baselines_per_subject!r}"
        raise NormalizationError(msg)

    schema_errs = validate_embedding_table_schema(
        baseline_table,
        kind="baseline",
        embedding_dim=embedding_dim,
    )
    if schema_errs:
        raise NormalizationError("; ".join(schema_errs))
    if baseline_table.num_rows == 0:
        msg = "baseline_embeddings table is empty"
        raise NormalizationError(msg)

    subjects = [str(v) for v in baseline_table.column("subject_id").to_pylist()]
    trials = [int(v) for v in baseline_table.column("trial_idx").to_pylist()]
    seen_keys: set[tuple[str, int]] = set()
    rows_by_subject: dict[str, list[int]] = {}

    for idx, (sid, t_idx) in enumerate(zip(subjects, trials, strict=True)):
        _assert_valid_subject_id(sid, label="baseline")
        key = (sid, t_idx)
        if key in seen_keys:
            msg = f"baseline_embeddings contains duplicate (subject_id, trial_idx): {key}"
            raise NormalizationError(msg)
        seen_keys.add(key)
        rows_by_subject.setdefault(sid, []).append(idx)

    base_mat = extract_embedding_matrix(baseline_table, embedding_dim=embedding_dim)
    _assert_finite_matrix(base_mat, label="baseline_embeddings")

    sorted_subjects = sorted(rows_by_subject)
    n_baselines_list: list[int] = []
    centroid_rows: list[np.ndarray] = []

    for sid in sorted_subjects:
        row_idxs = rows_by_subject[sid]
        count = len(row_idxs)
        if count < min_baselines_per_subject:
            msg = (
                f"Subject {sid!r} has {count} baseline(s), below "
                f"min_baselines_per_subject={min_baselines_per_subject}"
            )
            raise NormalizationError(msg)
        if expected_baselines_per_subject is not None and count != expected_baselines_per_subject:
            msg = (
                f"Subject {sid!r} has {count} baseline(s), expected "
                f"{expected_baselines_per_subject}"
            )
            raise NormalizationError(msg)

        mean64 = np.mean(base_mat[row_idxs].astype(np.float64, copy=False), axis=0)
        mean32 = mean64.astype(np.float32)
        _assert_finite_matrix(mean32, label=f"subject centroid ({sid})")
        n_baselines_list.append(count)
        centroid_rows.append(mean32)

    centroids_mat = np.vstack(centroid_rows)
    schema = build_subject_centroids_arrow_schema(embedding_dim)
    arrays: list[pa.Array] = [
        pa.array(sorted_subjects, type=pa.string()),
        pa.array(n_baselines_list, type=pa.int64()),
        *(pa.array(centroids_mat[:, d], type=pa.float32()) for d in range(embedding_dim)),
    ]
    return pa.Table.from_arrays(arrays, schema=schema)


def center_window_embeddings(
    window_table: pa.Table,
    centroids_table: pa.Table,
    *,
    embedding_dim: int,
) -> pa.Table:
    """Subtract each subject's resting centroid in float64 and cast centered windows to float32."""
    win_errs = validate_embedding_table_schema(
        window_table,
        kind="window",
        embedding_dim=embedding_dim,
    )
    if win_errs:
        raise NormalizationError("; ".join(win_errs))
    cent_errs = validate_subject_centroids_schema(
        centroids_table,
        embedding_dim=embedding_dim,
    )
    if cent_errs:
        raise NormalizationError("; ".join(cent_errs))
    if window_table.num_rows == 0:
        msg = "window_embeddings table is empty"
        raise NormalizationError(msg)
    if centroids_table.num_rows == 0:
        msg = "subject_centroids table is empty"
        raise NormalizationError(msg)

    win_ids = [int(v) for v in window_table.column("window_id").to_pylist()]
    if len(set(win_ids)) != len(win_ids):
        msg = "window_embeddings contains duplicate window_id values"
        raise NormalizationError(msg)

    win_subjects = [str(v) for v in window_table.column("subject_id").to_pylist()]
    win_trials = [int(v) for v in window_table.column("trial_idx").to_pylist()]
    win_widxs = [int(v) for v in window_table.column("window_idx").to_pylist()]
    for sid in set(win_subjects):
        _assert_valid_subject_id(sid, label="window")

    cent_subjects = [str(v) for v in centroids_table.column("subject_id").to_pylist()]
    if len(set(cent_subjects)) != len(cent_subjects):
        msg = "subject_centroids contains duplicate subject_id values"
        raise NormalizationError(msg)
    for sid in cent_subjects:
        _assert_valid_subject_id(sid, label="subject_centroids")

    win_subject_set = set(win_subjects)
    cent_subject_set = set(cent_subjects)
    if win_subject_set != cent_subject_set:
        missing = sorted(win_subject_set - cent_subject_set)
        orphan = sorted(cent_subject_set - win_subject_set)
        msg = (
            "Exact subject-set mismatch between window_embeddings and subject_centroids "
            f"(missing_baselines={missing[:8]}, orphan_baselines={orphan[:8]})"
        )
        raise NormalizationError(msg)

    win_mat = extract_embedding_matrix(window_table, embedding_dim=embedding_dim)
    cent_mat = extract_embedding_matrix(centroids_table, embedding_dim=embedding_dim)
    _assert_finite_matrix(win_mat, label="window_embeddings")
    _assert_finite_matrix(cent_mat, label="subject_centroids")

    cent_idx_by_sid = {sid: idx for idx, sid in enumerate(cent_subjects)}
    gather_idxs = np.asarray([cent_idx_by_sid[sid] for sid in win_subjects], dtype=np.int64)
    centered64 = win_mat.astype(np.float64, copy=False) - cent_mat[gather_idxs].astype(
        np.float64, copy=False
    )
    centered32 = centered64.astype(np.float32)
    _assert_finite_matrix(centered32, label="window_embeddings_centered")

    order = sorted(range(len(win_ids)), key=lambda i: win_ids[i])
    order_arr = np.asarray(order, dtype=np.int64)
    sorted_centered = centered32[order_arr]

    schema = build_window_arrow_schema(embedding_dim)
    arrays: list[pa.Array] = [
        pa.array([win_ids[i] for i in order], type=pa.int64()),
        pa.array([win_subjects[i] for i in order], type=pa.string()),
        pa.array([win_trials[i] for i in order], type=pa.int64()),
        pa.array([win_widxs[i] for i in order], type=pa.int64()),
        *(pa.array(sorted_centered[:, d], type=pa.float32()) for d in range(embedding_dim)),
    ]
    return pa.Table.from_arrays(arrays, schema=schema)
