"""Atomic dual-shard checkpointing and single-pass merge helpers for embeddings."""

import logging
import os
import re
from pathlib import Path
from typing import Final

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from samav.compute.runtime import read_bounded_json
from samav.config.schema import SAFE_IDENTIFIER_PATTERN, DatasetConfig, EmbeddingsConfig
from samav.embeddings.base import ShardCheckpointMeta
from samav.embeddings.verifier import (
    build_baseline_arrow_schema,
    build_window_arrow_schema,
    read_bounded_parquet,
    validate_embedding_table_schema,
)
from samav.errors import ComputeError, EmbeddingError

logger = logging.getLogger(__name__)
_SAFE_SUBJECT_RE: Final[re.Pattern[str]] = re.compile(SAFE_IDENTIFIER_PATTERN)


def validate_subject_id(subject_id: str) -> str:
    """Reject unsafe subject_id values before interpolating into shard filenames."""
    if not _SAFE_SUBJECT_RE.fullmatch(subject_id):
        msg = f"Invalid subject_id {subject_id!r}: must match {SAFE_IDENTIFIER_PATTERN}"
        raise EmbeddingError(msg)
    return subject_id


def atomic_write_parquet(table: pa.Table, path: Path) -> None:
    """Write a Parquet file atomically via sibling .tmp + os.replace(), refusing symlinks."""
    if path.is_symlink() or path.parent.is_symlink():
        msg = f"Refusing to write Parquet through symlink path: {path}"
        raise EmbeddingError(msg)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp")
    if tmp_path.is_symlink():
        msg = f"Refusing to overwrite symlink temp Parquet path: {tmp_path}"
        raise EmbeddingError(msg)
    try:
        pq.write_table(table, tmp_path, compression="zstd")
        os.replace(tmp_path, path)
    except (OSError, pa.ArrowException) as exc:
        tmp_path.unlink(missing_ok=True)
        msg = f"Failed to atomically write Parquet file {path}: {exc}"
        raise EmbeddingError(msg) from exc


def shard_paths(shards_dir: Path, subject_id: str) -> tuple[Path, Path, Path]:
    """Return (window_shard, baseline_shard, meta_json) paths for a validated subject_id."""
    safe_sid = validate_subject_id(subject_id)
    return (
        shards_dir / f"{safe_sid}_windows.parquet",
        shards_dir / f"{safe_sid}_baselines.parquet",
        shards_dir / f"{safe_sid}.meta.json",
    )


def load_valid_subject_shards(
    *,
    shards_dir: Path,
    dataset_cfg: DatasetConfig,
    subject_id: str,
    embeddings_cfg: EmbeddingsConfig,
    encoder_config_hash: str,
    manifest_sha256: str,
    expected_wids: list[int],
    expected_base_keys: list[tuple[str, int]],
) -> tuple[pa.Table, pa.Table, ShardCheckpointMeta] | None:
    """Return (win_tbl, base_tbl, meta) iff shards + meta match all provenance and key checks."""
    win_shard, base_shard, meta_path = shard_paths(shards_dir, subject_id)
    if not (win_shard.is_file() and base_shard.is_file() and meta_path.is_file()):
        return None
    if win_shard.is_symlink() or base_shard.is_symlink() or meta_path.is_symlink():
        return None
    try:
        meta = read_bounded_json(
            meta_path,
            ShardCheckpointMeta,
            max_bytes=embeddings_cfg.max_audit_json_bytes,
        )
        if embeddings_cfg.modality == "eda" and not meta.flatline_counted:
            return None
        if (
            meta.dataset != dataset_cfg.name
            or meta.subject_id != subject_id
            or meta.encoder_name != embeddings_cfg.encoder_name
            or meta.encoder_config_hash != encoder_config_hash
            or meta.manifest_sha256 != manifest_sha256
            or meta.embedding_dim != embeddings_cfg.embedding_dim
            or meta.window_count != len(expected_wids)
            or meta.baseline_count != len(expected_base_keys)
        ):
            return None

        win_tbl = read_bounded_parquet(
            win_shard,
            max_bytes=embeddings_cfg.max_parquet_bytes,
            label=f"window shard {subject_id}",
        )
        base_tbl = read_bounded_parquet(
            base_shard,
            max_bytes=embeddings_cfg.max_parquet_bytes,
            label=f"baseline shard {subject_id}",
        )
        if validate_embedding_table_schema(
            win_tbl,
            kind="window",
            embedding_dim=embeddings_cfg.embedding_dim,
        ):
            return None
        if validate_embedding_table_schema(
            base_tbl,
            kind="baseline",
            embedding_dim=embeddings_cfg.embedding_dim,
        ):
            return None

        actual_wids = [int(v) for v in win_tbl.column("window_id").to_pylist()]
        if len(set(actual_wids)) != len(actual_wids) or sorted(actual_wids) != expected_wids:
            return None

        b_sids = [str(v) for v in base_tbl.column("subject_id").to_pylist()]
        b_trials = [int(v) for v in base_tbl.column("trial_idx").to_pylist()]
        actual_bkeys = list(zip(b_sids, b_trials, strict=True))
        if (
            len(set(actual_bkeys)) != len(actual_bkeys)
            or sorted(actual_bkeys) != expected_base_keys
        ):
            return None
    except (ComputeError, EmbeddingError, OSError, TypeError, ValueError) as exc:
        logger.warning("Recomputing invalid shard for %s: %s", subject_id, exc)
        return None
    return win_tbl, base_tbl, meta


def merge_subject_tables(
    *,
    win_tables: list[pa.Table],
    base_tables: list[pa.Table],
    win_output_path: Path,
    base_output_path: Path,
    embedding_dim: int,
) -> None:
    """Concatenate, deterministically sort, cast, and atomically write window/baseline tables."""
    merged_win = pa.concat_tables(win_tables)
    win_order = pc.sort_indices(merged_win, sort_keys=[("window_id", "ascending")])
    sorted_win = merged_win.take(win_order).cast(build_window_arrow_schema(embedding_dim))
    atomic_write_parquet(sorted_win, win_output_path)

    merged_base = pa.concat_tables(base_tables)
    base_order = pc.sort_indices(
        merged_base,
        sort_keys=[("subject_id", "ascending"), ("trial_idx", "ascending")],
    )
    sorted_base = merged_base.take(base_order).cast(build_baseline_arrow_schema(embedding_dim))
    atomic_write_parquet(sorted_base, base_output_path)
