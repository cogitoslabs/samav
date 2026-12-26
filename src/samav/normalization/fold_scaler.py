"""Strictly train-only fold-local standardization statistics and inference helpers."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Final

import numpy as np
import pyarrow as pa
from numpy.typing import NDArray

from samav.config.schema import FoldCalibrationSubset, SplitProtocol
from samav.embeddings.verifier import extract_embedding_matrix, validate_embedding_table_schema
from samav.errors import NormalizationError
from samav.normalization.schemas import CalibrationFallbackFold, FoldScaleSummary

if TYPE_CHECKING:
    import pandas as pd

_VALID_SPLIT_ROLES: Final[frozenset[str]] = frozenset({"train", "val", "test", "excluded"})


def _is_strict_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def build_fold_stats_arrow_schema(embedding_dim: int) -> pa.Schema:
    """Build explicit non-nullable PyArrow schema for fold_stats.parquet."""
    if not _is_strict_int(embedding_dim) or embedding_dim < 1:
        msg = f"embedding_dim must be a positive integer, got {embedding_dim!r}"
        raise NormalizationError(msg)
    fields = [
        pa.field("protocol", pa.string(), nullable=False),
        pa.field("fold_id", pa.int32(), nullable=False),
        pa.field("n_train_windows", pa.int64(), nullable=False),
        *(pa.field(f"mean_{i}", pa.float32(), nullable=False) for i in range(embedding_dim)),
        *(pa.field(f"std_{i}", pa.float32(), nullable=False) for i in range(embedding_dim)),
    ]
    return pa.schema(fields)


def validate_fold_stats_schema(table: pa.Table, *, embedding_dim: int) -> list[str]:
    """Validate exact column names, order, types, and non-null counts for fold_stats."""
    errors: list[str] = []
    exp_schema = build_fold_stats_arrow_schema(embedding_dim)
    actual_names = tuple(table.schema.names)
    expected_names = tuple(exp_schema.names)
    if actual_names != expected_names:
        errors.append(
            f"fold_stats schema column mismatch: got {len(actual_names)} cols "
            f"(first 6: {actual_names[:6]}), expected {len(expected_names)} cols "
            f"(first 6: {expected_names[:6]})"
        )
        return errors

    for field in exp_schema:
        actual_field = table.schema.field(field.name)
        if actual_field.type != field.type:
            errors.append(
                f"fold_stats column {field.name!r} has type {actual_field.type}, "
                f"expected {field.type}"
            )
        null_count = int(table.column(field.name).null_count)
        if null_count > 0:
            errors.append(f"fold_stats column {field.name!r} contains {null_count} null value(s)")
    return errors


def _is_pandas_dataframe(obj: object) -> bool:
    mod = type(obj).__module__
    return (mod == "pandas" or mod.startswith("pandas.")) and hasattr(obj, "columns")


def _to_arrow_table(obj: object, *, label: str) -> pa.Table:
    """Normalize pyarrow.Table or duck-typed pandas.DataFrame into a pyarrow.Table."""
    if isinstance(obj, pa.Table):
        return obj
    if _is_pandas_dataframe(obj):
        try:
            return pa.Table.from_pandas(obj, preserve_index=False)
        except (TypeError, ValueError, pa.ArrowException, AttributeError) as exc:
            msg = f"Failed converting {label} DataFrame to PyArrow Table: {exc}"
            raise NormalizationError(msg) from exc
    msg = (
        f"Unsupported tabular type for {label}: {type(obj).__name__} "
        "(expected pyarrow.Table or pandas.DataFrame)"
    )
    raise NormalizationError(msg)


def _infer_embedding_dim(col_names: Sequence[str], *, prefix: str, label: str) -> int:
    matched: list[int] = []
    for name in col_names:
        if not name.startswith(prefix):
            continue
        suffix = name[len(prefix) :]
        if suffix.isdigit():
            matched.append(int(suffix))
    if not matched:
        msg = f"{label} contains no '{prefix}<idx>' columns"
        raise NormalizationError(msg)
    matched_sorted = sorted(matched)
    expected = list(range(len(matched_sorted)))
    if matched_sorted != expected:
        msg = f"{label} '{prefix}<idx>' columns must be contiguous 0..D-1"
        raise NormalizationError(msg)
    return len(matched_sorted)


def _assert_no_audit_columns(manifest_table: pa.Table) -> None:
    for col_name in manifest_table.column_names:
        if col_name.startswith("audit_"):
            msg = f"Normalization is forbidden from reading audit column {col_name!r}"
            raise NormalizationError(msg)


def _extract_calm_window_id_set(manifest_table: pa.Table) -> frozenset[int]:
    """Build valence-agnostic calm/neutral window_id set without touching audit_* columns."""
    _assert_no_audit_columns(manifest_table)

    required = ("window_id", "arousal_bin", "is_neutral_arousal")
    missing = [col for col in required if col not in manifest_table.column_names]
    if missing:
        msg = f"manifest table missing required calibration columns: {missing}"
        raise NormalizationError(msg)

    for col in required:
        if int(manifest_table.column(col).null_count) > 0:
            msg = f"manifest column {col!r} contains null values"
            raise NormalizationError(msg)

    wids = manifest_table.column("window_id").to_pylist()
    arousals = manifest_table.column("arousal_bin").to_pylist()
    neutrals = manifest_table.column("is_neutral_arousal").to_pylist()

    calm: set[int] = set()
    for wid, aro, is_neut in zip(wids, arousals, neutrals, strict=True):
        if isinstance(wid, bool) or not isinstance(wid, int):
            msg = f"Invalid manifest window_id: {wid!r}"
            raise NormalizationError(msg)
        if isinstance(aro, bool) or aro not in (0, 1):
            msg = f"Invalid manifest arousal_bin: {aro!r}"
            raise NormalizationError(msg)
        if not isinstance(is_neut, bool):
            msg = f"Invalid manifest is_neutral_arousal: {is_neut!r}"
            raise NormalizationError(msg)
        if aro == 0 or is_neut:
            calm.add(wid)
    return frozenset(calm)


def select_fold_calibration_window_ids(
    *,
    train_window_ids: Sequence[int],
    calm_window_id_set: frozenset[int],
    subset: FoldCalibrationSubset,
    min_calibration_windows: int,
    min_train_windows_per_fold: int,
    protocol: SplitProtocol,
    fold_id: int,
) -> tuple[tuple[int, ...], CalibrationFallbackFold | None]:
    """Select calibration train window IDs for a fold, tracking calm-subset fallback."""
    if not _is_strict_int(fold_id) or fold_id < 0:
        msg = f"fold_id must be a non-negative integer, got {fold_id!r}"
        raise NormalizationError(msg)
    if not _is_strict_int(min_train_windows_per_fold) or min_train_windows_per_fold < 2:
        msg = f"min_train_windows_per_fold must be >= 2, got {min_train_windows_per_fold!r}"
        raise NormalizationError(msg)
    if (
        not _is_strict_int(min_calibration_windows)
        or min_calibration_windows < min_train_windows_per_fold
    ):
        msg = (
            f"min_calibration_windows ({min_calibration_windows!r}) must be an integer >= "
            f"min_train_windows_per_fold ({min_train_windows_per_fold!r})"
        )
        raise NormalizationError(msg)
    if len(train_window_ids) < min_train_windows_per_fold:
        msg = (
            f"protocol={protocol} fold_id={fold_id} has {len(train_window_ids)} train windows, "
            f"below min_train_windows_per_fold={min_train_windows_per_fold}"
        )
        raise NormalizationError(msg)

    if subset == "all_train":
        return tuple(train_window_ids), None

    if subset == "low_arousal_or_neutral_train":
        calm_wids = tuple(wid for wid in train_window_ids if wid in calm_window_id_set)
        if len(calm_wids) >= min_calibration_windows:
            return calm_wids, None
        fallback = CalibrationFallbackFold(
            protocol=protocol,
            fold_id=fold_id,
            calm_window_count=len(calm_wids),
            all_train_window_count=len(train_window_ids),
        )
        return tuple(train_window_ids), fallback

    msg = f"Unsupported fold_calibration_subset: {subset!r}"
    raise NormalizationError(msg)


def compute_fold_stats(
    *,
    target_embeddings: pa.Table,
    split_tables_by_protocol: Mapping[SplitProtocol, pa.Table],
    manifest_table: pa.Table,
    embedding_dim: int,
    subset: FoldCalibrationSubset,
    min_calibration_windows: int,
    min_train_windows_per_fold: int,
    zscore_eps: float,
) -> tuple[pa.Table, tuple[CalibrationFallbackFold, ...], tuple[FoldScaleSummary, ...]]:
    """Compute strictly train-only population mean/std (ddof=0) across all (protocol, fold_id)."""
    if not _is_strict_int(embedding_dim) or embedding_dim < 1:
        msg = f"embedding_dim must be a positive integer, got {embedding_dim!r}"
        raise NormalizationError(msg)
    if not _is_strict_int(min_train_windows_per_fold) or min_train_windows_per_fold < 2:
        msg = f"min_train_windows_per_fold must be >= 2, got {min_train_windows_per_fold!r}"
        raise NormalizationError(msg)
    if (
        not _is_strict_int(min_calibration_windows)
        or min_calibration_windows < min_train_windows_per_fold
    ):
        msg = (
            f"min_calibration_windows ({min_calibration_windows!r}) must be an integer >= "
            f"min_train_windows_per_fold ({min_train_windows_per_fold!r})"
        )
        raise NormalizationError(msg)
    if (
        isinstance(zscore_eps, bool)
        or not isinstance(zscore_eps, (int, float))
        or not math.isfinite(zscore_eps)
        or not (0.0 < zscore_eps <= 1.0)
    ):
        msg = f"zscore_eps must be finite and in (0, 1], got {zscore_eps!r}"
        raise NormalizationError(msg)
    if not split_tables_by_protocol:
        msg = "split_tables_by_protocol must be non-empty"
        raise NormalizationError(msg)

    _assert_no_audit_columns(manifest_table)

    emb_errs = validate_embedding_table_schema(
        target_embeddings,
        kind="window",
        embedding_dim=embedding_dim,
    )
    if emb_errs:
        raise NormalizationError("; ".join(emb_errs))

    calm_wids_set = (
        _extract_calm_window_id_set(manifest_table)
        if subset == "low_arousal_or_neutral_train"
        else frozenset()
    )

    emb_wids = [int(v) for v in target_embeddings.column("window_id").to_pylist()]
    if len(set(emb_wids)) != len(emb_wids):
        msg = "target_embeddings contains duplicate window_id values"
        raise NormalizationError(msg)
    wid_to_row = {wid: idx for idx, wid in enumerate(emb_wids)}

    emb_mat = extract_embedding_matrix(target_embeddings, embedding_dim=embedding_dim)
    bad_count = int(np.count_nonzero(~np.isfinite(emb_mat)))
    if bad_count > 0:
        msg = f"target_embeddings contains {bad_count} non-finite (NaN/Inf) value(s)"
        raise NormalizationError(msg)

    protocols_out: list[str] = []
    fold_ids_out: list[int] = []
    n_train_out: list[int] = []
    mean_rows: list[NDArray[np.float32]] = []
    std_rows: list[NDArray[np.float32]] = []
    fallbacks: list[CalibrationFallbackFold] = []
    summaries: list[FoldScaleSummary] = []

    for protocol in sorted(split_tables_by_protocol):
        split_tbl = split_tables_by_protocol[protocol]
        for req_col in ("protocol", "fold_id", "window_id", "role"):
            if req_col not in split_tbl.column_names:
                msg = f"Split table for protocol={protocol} missing column {req_col!r}"
                raise NormalizationError(msg)

        s_protos = split_tbl.column("protocol").to_pylist()
        s_folds = split_tbl.column("fold_id").to_pylist()
        s_wids = split_tbl.column("window_id").to_pylist()
        s_roles = split_tbl.column("role").to_pylist()

        train_by_fold: dict[int, list[int]] = {}
        seen_train_by_fold: dict[int, set[int]] = {}
        seen_folds: set[int] = set()
        for row_proto, fid, wid, role in zip(s_protos, s_folds, s_wids, s_roles, strict=True):
            if row_proto != protocol:
                msg = f"Split table protocol mismatch: expected {protocol!r}, got {row_proto!r}"
                raise NormalizationError(msg)
            if not _is_strict_int(fid) or fid < 0:
                msg = f"Invalid fold_id {fid!r} in protocol={protocol}"
                raise NormalizationError(msg)
            if not isinstance(role, str) or role not in _VALID_SPLIT_ROLES:
                msg = f"Invalid split role {role!r} in protocol={protocol} fold_id={fid}"
                raise NormalizationError(msg)
            seen_folds.add(fid)
            if role == "train":
                if not _is_strict_int(wid) or wid not in wid_to_row:
                    msg = (
                        f"protocol={protocol} fold_id={fid} references unknown train "
                        f"window_id={wid!r}"
                    )
                    raise NormalizationError(msg)
                fold_seen = seen_train_by_fold.setdefault(fid, set())
                if wid in fold_seen:
                    msg = (
                        f"protocol={protocol} fold_id={fid} contains duplicate train "
                        f"window_id={wid}"
                    )
                    raise NormalizationError(msg)
                fold_seen.add(wid)
                train_by_fold.setdefault(fid, []).append(wid)

        if not seen_folds:
            msg = f"Split table for protocol={protocol} contains no folds"
            raise NormalizationError(msg)

        for fid in sorted(seen_folds):
            train_wids = train_by_fold.get(fid, [])
            selected_wids, fallback = select_fold_calibration_window_ids(
                train_window_ids=train_wids,
                calm_window_id_set=calm_wids_set,
                subset=subset,
                min_calibration_windows=min_calibration_windows,
                min_train_windows_per_fold=min_train_windows_per_fold,
                protocol=protocol,
                fold_id=fid,
            )
            if fallback is not None:
                fallbacks.append(fallback)

            row_idxs = np.asarray([wid_to_row[wid] for wid in selected_wids], dtype=np.int64)
            x64 = emb_mat[row_idxs].astype(np.float64, copy=False)
            mean64 = np.mean(x64, axis=0)
            std64 = np.std(x64, axis=0, ddof=0)
            clamped_std64 = np.maximum(std64, zscore_eps)

            mean32 = mean64.astype(np.float32)
            std32 = clamped_std64.astype(np.float32)
            clamped_count = int(np.count_nonzero(std32 <= np.float32(zscore_eps)))
            if not (bool(np.all(np.isfinite(mean32))) and bool(np.all(np.isfinite(std32)))):
                msg = f"Non-finite fold_stats computed for protocol={protocol} fold_id={fid}"
                raise NormalizationError(msg)
            if bool(np.any(std32 <= 0.0)):
                msg = f"Non-positive std computed for protocol={protocol} fold_id={fid}"
                raise NormalizationError(msg)

            protocols_out.append(protocol)
            fold_ids_out.append(fid)
            n_train_out.append(len(selected_wids))
            mean_rows.append(mean32)
            std_rows.append(std32)
            summaries.append(
                FoldScaleSummary(
                    protocol=protocol,
                    fold_id=fid,
                    n_train_windows=len(selected_wids),
                    used_fallback=fallback is not None,
                    mean_min=float(np.min(mean32)),
                    mean_median=float(np.median(mean32)),
                    mean_max=float(np.max(mean32)),
                    std_min=float(np.min(std32)),
                    std_median=float(np.median(std32)),
                    std_max=float(np.max(std32)),
                    clamped_dim_count=clamped_count,
                )
            )

    mean_mat = np.vstack(mean_rows)
    std_mat = np.vstack(std_rows)
    schema = build_fold_stats_arrow_schema(embedding_dim)
    arrays: list[pa.Array] = [
        pa.array(protocols_out, type=pa.string()),
        pa.array(fold_ids_out, type=pa.int32()),
        pa.array(n_train_out, type=pa.int64()),
        *(pa.array(mean_mat[:, d], type=pa.float32()) for d in range(embedding_dim)),
        *(pa.array(std_mat[:, d], type=pa.float32()) for d in range(embedding_dim)),
    ]
    return pa.Table.from_arrays(arrays, schema=schema), tuple(fallbacks), tuple(summaries)


def extract_fold_zscore_params(
    fold_stats: pa.Table | pd.DataFrame,
    protocol: SplitProtocol,
    fold_id: int,
    *,
    embedding_dim: int | None = None,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Extract contiguous float32 (mean, std) vectors for one (protocol, fold_id)."""
    if not _is_strict_int(fold_id) or fold_id < 0:
        msg = f"fold_id must be a non-negative integer, got {fold_id!r}"
        raise NormalizationError(msg)
    if embedding_dim is not None and (not _is_strict_int(embedding_dim) or embedding_dim < 1):
        msg = f"embedding_dim must be a positive integer, got {embedding_dim!r}"
        raise NormalizationError(msg)

    stats_tbl = _to_arrow_table(fold_stats, label="fold_stats")
    for req_col in ("protocol", "fold_id"):
        if req_col not in stats_tbl.column_names:
            msg = f"fold_stats missing required column {req_col!r}"
            raise NormalizationError(msg)

    mean_dim = _infer_embedding_dim(stats_tbl.column_names, prefix="mean_", label="fold_stats")
    std_dim = _infer_embedding_dim(stats_tbl.column_names, prefix="std_", label="fold_stats")
    if mean_dim != std_dim:
        msg = f"fold_stats dimension mismatch: mean has {mean_dim}, std has {std_dim}"
        raise NormalizationError(msg)
    if embedding_dim is not None and mean_dim != embedding_dim:
        msg = f"fold_stats embedding_dim ({mean_dim}) does not match expected ({embedding_dim})"
        raise NormalizationError(msg)

    protos = stats_tbl.column("protocol").to_pylist()
    fids = stats_tbl.column("fold_id").to_pylist()
    match_idxs = [
        idx
        for idx, (p, f) in enumerate(zip(protos, fids, strict=True))
        if p == protocol and _is_strict_int(f) and f == fold_id
    ]
    if not match_idxs:
        msg = f"fold_stats entry not found for protocol={protocol!r}, fold_id={fold_id}"
        raise NormalizationError(msg)
    if len(match_idxs) > 1:
        msg = f"Duplicate fold_stats entries found for protocol={protocol!r}, fold_id={fold_id}"
        raise NormalizationError(msg)

    row_idx = match_idxs[0]
    mean_vals = np.asarray(
        [stats_tbl.column(f"mean_{d}")[row_idx].as_py() for d in range(mean_dim)],
        dtype=np.float32,
    )
    std_vals = np.asarray(
        [stats_tbl.column(f"std_{d}")[row_idx].as_py() for d in range(mean_dim)],
        dtype=np.float32,
    )

    if not (bool(np.all(np.isfinite(mean_vals))) and bool(np.all(np.isfinite(std_vals)))):
        msg = f"Non-finite mean/std in fold_stats for protocol={protocol!r}, fold_id={fold_id}"
        raise NormalizationError(msg)
    if bool(np.any(std_vals <= 0.0)):
        msg = f"Non-positive std in fold_stats for protocol={protocol!r}, fold_id={fold_id}"
        raise NormalizationError(msg)
    return np.ascontiguousarray(mean_vals), np.ascontiguousarray(std_vals)


def apply_fold_zscore[TableT: (pa.Table, "pd.DataFrame")](
    embeddings: TableT,
    fold_stats: pa.Table | pd.DataFrame,
    protocol: SplitProtocol,
    fold_id: int,
) -> TableT:
    """Apply fold-local z-score standardization preserving exact input type and column order."""
    is_df = _is_pandas_dataframe(embeddings)
    emb_tbl = _to_arrow_table(embeddings, label="embeddings")
    emb_dim = _infer_embedding_dim(emb_tbl.column_names, prefix="emb_", label="embeddings")
    mean_vec, std_vec = extract_fold_zscore_params(
        fold_stats,
        protocol,
        fold_id,
        embedding_dim=emb_dim,
    )

    x32 = extract_embedding_matrix(emb_tbl, embedding_dim=emb_dim)
    bad_in = int(np.count_nonzero(~np.isfinite(x32)))
    if bad_in > 0:
        msg = f"embeddings contains {bad_in} non-finite (NaN/Inf) value(s)"
        raise NormalizationError(msg)

    z64 = (x32.astype(np.float64, copy=False) - mean_vec.astype(np.float64)) / std_vec.astype(
        np.float64
    )
    z32 = z64.astype(np.float32)
    bad_out = int(np.count_nonzero(~np.isfinite(z32)))
    if bad_out > 0:
        msg = f"Standardized output contains {bad_out} non-finite (NaN/Inf) value(s)"
        raise NormalizationError(msg)

    if isinstance(embeddings, pa.Table):
        col_names = list(emb_tbl.column_names)
        new_arrays: list[pa.Array] = []
        new_fields: list[pa.Field] = []
        for name in col_names:
            field = emb_tbl.schema.field(name)
            if name.startswith("emb_") and name[4:].isdigit():
                dim_idx = int(name[4:])
                new_arrays.append(pa.array(z32[:, dim_idx], type=pa.float32()))
                new_fields.append(pa.field(name, pa.float32(), nullable=field.nullable))
            else:
                new_arrays.append(emb_tbl.column(name).combine_chunks())
                new_fields.append(field)
        return pa.Table.from_arrays(new_arrays, schema=pa.schema(new_fields))

    if not is_df:
        msg = (
            f"Unsupported tabular type for embeddings: {type(embeddings).__name__} "
            "(expected pyarrow.Table or pandas.DataFrame)"
        )
        raise NormalizationError(msg)

    out_df = embeddings.copy()
    for d in range(emb_dim):
        out_df[f"emb_{d}"] = z32[:, d]
    return out_df
