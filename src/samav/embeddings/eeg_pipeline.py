"""Subject-idempotent EEG embedding extraction pipeline with dual shards and RunBundle."""

import hashlib
import json
import logging
import os
import time
import uuid
from pathlib import Path
from typing import Any, Final

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

from samav.compute.base import RunBundle
from samav.compute.runtime import (
    atomic_write_json,
    probe_hardware_telemetry,
    read_bounded_json,
    utc_now_iso,
)
from samav.compute.sync import write_run_bundle
from samav.config.schema import (
    ComputeBackendName,
    DatasetConfig,
    EmbeddingsConfig,
    SamavConfig,
    StrictPath,
)
from samav.data.verifier import check_dvc_status
from samav.embeddings.base import (
    BASELINE_EMBEDDINGS_FILENAME,
    EMBED_LOCK_FILENAME,
    EMBEDDING_AUDIT_FILENAME,
    SHARDS_DIRNAME,
    WINDOW_EMBEDDINGS_FILENAME,
    DvcStatus,
    EEGEncoder,
    EmbeddingAuditReport,
    ShardCheckpointMeta,
    create_eeg_encoder,
)
from samav.embeddings.verifier import (
    build_baseline_arrow_schema,
    build_window_arrow_schema,
    evaluate_eeg_embeddings,
    load_manifest_keys,
    read_bounded_parquet,
    validate_embedding_table_schema,
)
from samav.errors import ComputeError, EmbeddingError, SamavError
from samav.tracking.mlflow_client import TrackedRunRequest, TrackingBackend, mlflow_run
from samav.utils.locking import pipeline_lock
from samav.utils.provenance import get_git_sha, hash_config, is_git_dirty

logger = logging.getLogger(__name__)

_COLAB_CACHE_ENV_VAR: Final[str] = "SAMAV_COLAB_CACHE_RO"


class EegEmbeddingRequest(BaseModel):
    """Validated inputs for running frozen EEG embedding extraction."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    config: SamavConfig
    synthetic: bool = False
    force: bool = False
    skip_cloud: bool = False
    skip_dvc: bool = False
    strict_full: bool = False
    backend: ComputeBackendName = "local"
    data_dir: StrictPath | None = None
    processed_dir: StrictPath | None = None
    embeddings_dir: StrictPath | None = None
    repo_root: StrictPath | None = None
    emit_run_bundle: bool = False
    bundle_dvc_targets: tuple[str, ...] = ()


def compute_encoder_config_hash(cfg: EmbeddingsConfig) -> str:
    """Compute deterministic SHA-256 over all encoder/preprocessing-affecting fields."""
    payload = {
        "modality": cfg.modality,
        "encoder_name": cfg.encoder_name,
        "repo_id": cfg.repo_id,
        "checkpoint_revision": cfg.checkpoint_revision,
        "checkpoint_filename": cfg.checkpoint_filename,
        "positions_repo_id": cfg.positions_repo_id,
        "positions_revision": cfg.positions_revision,
        "embedding_dim": cfg.embedding_dim,
        "target_sample_rate_hz": cfg.target_sample_rate_hz,
        "patch_size": cfg.patch_size,
        "model_embed_dim": cfg.model_embed_dim,
        "model_num_queries": cfg.model_num_queries,
        "model_depth": cfg.model_depth,
        "pooling_mode": cfg.pooling_mode,
        "channel_norm": cfg.channel_norm,
        "zscore_eps": cfg.zscore_eps,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def resolve_processed_dir(
    *,
    data_dir: Path,
    dataset_cfg: DatasetConfig,
    synthetic: bool,
    override_dir: Path | None = None,
) -> Path:
    """Resolve canonical processed directory, honoring SAMAV_COLAB_CACHE_RO when non-synthetic."""
    if override_dir is not None:
        return override_dir.resolve()

    if not synthetic:
        ro_env = os.environ.get(_COLAB_CACHE_ENV_VAR, "").strip()
        if ro_env:
            ro_root = Path(ro_env)
            for candidate in (
                ro_root / dataset_cfg.processed_subdir,
                ro_root / dataset_cfg.name,
            ):
                if (candidate / "manifest.parquet").is_file():
                    return candidate.resolve()

    subdir = dataset_cfg.synthetic_processed_subdir if synthetic else dataset_cfg.processed_subdir
    return (data_dir / subdir).resolve()


def resolve_embeddings_dir(
    *,
    data_dir: Path,
    dataset_cfg: DatasetConfig,
    embeddings_cfg: EmbeddingsConfig,
    synthetic: bool,
    override_dir: Path | None = None,
) -> Path:
    """Resolve isolated embeddings output directory for real vs. synthetic runs."""
    if override_dir is not None:
        return override_dir.resolve()
    base_subdir = (
        embeddings_cfg.synthetic_embeddings_subdir
        if synthetic
        else embeddings_cfg.embeddings_subdir
    )
    return (
        data_dir
        / base_subdir
        / dataset_cfg.name
        / embeddings_cfg.modality
        / embeddings_cfg.encoder_name
    ).resolve()


def _atomic_write_parquet(table: pa.Table, path: Path) -> None:
    if path.is_symlink():
        msg = f"Refusing to overwrite symlink Parquet path: {path}"
        raise EmbeddingError(msg)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp")
    try:
        pq.write_table(table, tmp_path, compression="zstd")
        os.replace(tmp_path, path)
    except (OSError, pa.ArrowException) as exc:
        tmp_path.unlink(missing_ok=True)
        msg = f"Failed to atomically write Parquet file {path}: {exc}"
        raise EmbeddingError(msg) from exc


def _shard_paths(shards_dir: Path, subject_id: str) -> tuple[Path, Path, Path]:
    return (
        shards_dir / f"{subject_id}_windows.parquet",
        shards_dir / f"{subject_id}_baselines.parquet",
        shards_dir / f"{subject_id}.meta.json",
    )


def _is_valid_subject_shard(
    *,
    shards_dir: Path,
    subject_id: str,
    embeddings_cfg: EmbeddingsConfig,
    encoder_config_hash: str,
    manifest_sha256: str,
    expected_wids: list[int],
    expected_base_keys: list[tuple[str, int]],
) -> bool:
    """Return True iff dual shards + meta match hash, schema, dtypes, and exact key sets."""
    win_shard, base_shard, meta_path = _shard_paths(shards_dir, subject_id)
    if not (win_shard.is_file() and base_shard.is_file() and meta_path.is_file()):
        return False
    if win_shard.is_symlink() or base_shard.is_symlink() or meta_path.is_symlink():
        return False
    try:
        meta = read_bounded_json(
            meta_path,
            ShardCheckpointMeta,
            max_bytes=embeddings_cfg.max_audit_json_bytes,
        )
        if (
            meta.subject_id != subject_id
            or meta.encoder_name != embeddings_cfg.encoder_name
            or meta.encoder_config_hash != encoder_config_hash
            or meta.manifest_sha256 != manifest_sha256
            or meta.embedding_dim != embeddings_cfg.embedding_dim
        ):
            return False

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
            return False
        if validate_embedding_table_schema(
            base_tbl,
            kind="baseline",
            embedding_dim=embeddings_cfg.embedding_dim,
        ):
            return False

        actual_wids = [int(v) for v in win_tbl.column("window_id").to_pylist()]
        if len(set(actual_wids)) != len(actual_wids) or sorted(actual_wids) != expected_wids:
            return False

        b_sids = [str(v) for v in base_tbl.column("subject_id").to_pylist()]
        b_trials = [int(v) for v in base_tbl.column("trial_idx").to_pylist()]
        actual_bkeys = list(zip(b_sids, b_trials, strict=True))
        if (
            len(set(actual_bkeys)) != len(actual_bkeys)
            or sorted(actual_bkeys) != expected_base_keys
        ):
            return False
    except (ComputeError, EmbeddingError, OSError, ValueError) as exc:
        logger.warning("Recomputing invalid shard for %s: %s", subject_id, exc)
        return False
    return True


def _load_subject_eeg_npz(
    *,
    processed_dir: Path,
    signal_relpath: str,
    embeddings_cfg: EmbeddingsConfig,
) -> tuple[NDArray[np.float32], tuple[str, ...], int]:
    """Load and validate canonical .npz archive, returning (eeg_signals, channel_names, sr)."""
    resolved_root = processed_dir.resolve()
    candidate = processed_dir / signal_relpath
    if candidate.is_symlink() or candidate.parent.is_symlink():
        msg = f"Refusing symlink signal archive: {candidate}"
        raise EmbeddingError(msg)
    resolved_file = candidate.resolve()
    if not resolved_file.is_relative_to(resolved_root):
        msg = f"signal_path escapes processed_dir: {signal_relpath!r}"
        raise EmbeddingError(msg)
    if not resolved_file.is_file():
        msg = f"Canonical signal archive not found: {resolved_file}"
        raise EmbeddingError(msg)
    size_bytes = resolved_file.stat().st_size
    if size_bytes > embeddings_cfg.max_npz_bytes:
        msg = (
            f"Signal archive exceeds max_npz_bytes ({size_bytes} > {embeddings_cfg.max_npz_bytes})"
        )
        raise EmbeddingError(msg)

    try:
        with np.load(resolved_file, allow_pickle=False) as archive:
            signals = np.asarray(archive["signals"], dtype=np.float32)
            ch_names_raw = archive["channel_names"]
            ch_mods_raw = archive["channel_modalities"]
            sample_rate_hz = int(np.asarray(archive["sample_rate_hz"]).item())
    except (OSError, KeyError, ValueError) as exc:
        msg = f"Failed to load canonical .npz archive {resolved_file}: {exc}"
        raise EmbeddingError(msg) from exc

    if signals.ndim != 3:
        msg = f"Expected 3D signals [N_trials, N_channels, N_samples], got {signals.shape}"
        raise EmbeddingError(msg)

    ch_names = tuple(str(x) for x in ch_names_raw.tolist())
    ch_mods = tuple(str(x).strip().lower() for x in ch_mods_raw.tolist())
    if len(ch_names) != signals.shape[1] or len(ch_mods) != signals.shape[1]:
        msg = f"Channel metadata length mismatch in {resolved_file}"
        raise EmbeddingError(msg)

    eeg_indices = [idx for idx, mod in enumerate(ch_mods) if mod == "eeg"]
    if not eeg_indices:
        msg = f"No channels with modality='eeg' found in {resolved_file}"
        raise EmbeddingError(msg)
    if (
        embeddings_cfg.expected_eeg_channels is not None
        and len(eeg_indices) != embeddings_cfg.expected_eeg_channels
    ):
        msg = (
            f"Expected {embeddings_cfg.expected_eeg_channels} EEG channels in {resolved_file}, "
            f"got {len(eeg_indices)}"
        )
        raise EmbeddingError(msg)

    eeg_signals = np.ascontiguousarray(signals[:, eeg_indices, :], dtype=np.float32)
    if not np.all(np.isfinite(eeg_signals)):
        msg = f"EEG waveforms in {resolved_file} contain NaN or Inf values"
        raise EmbeddingError(msg)
    eeg_names = tuple(ch_names[idx] for idx in eeg_indices)
    return eeg_signals, eeg_names, sample_rate_hz


def _encode_segments_in_batches(
    segments: NDArray[np.float32],
    *,
    encoder: EEGEncoder,
    sample_rate_hz: int,
    channel_names: tuple[str, ...],
    batch_size: int,
    expected_dim: int,
) -> NDArray[np.float32]:
    """Run preprocess -> encode_batch in bounded batches and return (N, D) float32."""
    n_items = int(segments.shape[0])
    chunks: list[NDArray[np.float32]] = []
    for start in range(0, n_items, batch_size):
        end = min(start + batch_size, n_items)
        batch = segments[start:end]
        prepped = encoder.preprocess(batch, sample_rate_hz, channel_names)
        encoded = encoder.encode_batch(prepped, channel_names)
        arr = np.asarray(encoded, dtype=np.float32)
        if arr.shape != (end - start, expected_dim):
            msg = f"Encoder returned shape {arr.shape}, expected {(end - start, expected_dim)}"
            raise EmbeddingError(msg)
        chunks.append(arr)
    return np.ascontiguousarray(np.concatenate(chunks, axis=0), dtype=np.float32)


def _build_window_table(
    rows: list[dict[str, Any]],
    embeddings: NDArray[np.float32],
    embedding_dim: int,
) -> pa.Table:
    schema = build_window_arrow_schema(embedding_dim)
    order = sorted(range(len(rows)), key=lambda i: int(rows[i]["window_id"]))
    sorted_rows = [rows[i] for i in order]
    sorted_emb = embeddings[order]
    arrays = [
        pa.array([int(r["window_id"]) for r in sorted_rows], type=pa.int64()),
        pa.array([str(r["subject_id"]) for r in sorted_rows], type=pa.string()),
        pa.array([int(r["trial_idx"]) for r in sorted_rows], type=pa.int64()),
        pa.array([int(r["window_idx"]) for r in sorted_rows], type=pa.int64()),
        *(pa.array(sorted_emb[:, d], type=pa.float32()) for d in range(embedding_dim)),
    ]
    return pa.Table.from_arrays(arrays, schema=schema)


def _build_baseline_table(
    keys: list[tuple[str, int]],
    embeddings: NDArray[np.float32],
    embedding_dim: int,
) -> pa.Table:
    schema = build_baseline_arrow_schema(embedding_dim)
    order = sorted(range(len(keys)), key=lambda i: keys[i])
    sorted_keys = [keys[i] for i in order]
    sorted_emb = embeddings[order]
    arrays = [
        pa.array([k[0] for k in sorted_keys], type=pa.string()),
        pa.array([int(k[1]) for k in sorted_keys], type=pa.int64()),
        *(pa.array(sorted_emb[:, d], type=pa.float32()) for d in range(embedding_dim)),
    ]
    return pa.Table.from_arrays(arrays, schema=schema)


def _extract_subject_shards(
    *,
    subject_id: str,
    subj_rows: list[dict[str, Any]],
    processed_dir: Path,
    shards_dir: Path,
    dataset_cfg: DatasetConfig,
    embeddings_cfg: EmbeddingsConfig,
    encoder: EEGEncoder,
    encoder_config_hash: str,
    manifest_sha256: str,
) -> None:
    rel_paths = {str(r["signal_path"]) for r in subj_rows}
    if len(rel_paths) != 1:
        msg = f"Expected single signal_path for subject {subject_id}, got {sorted(rel_paths)}"
        raise EmbeddingError(msg)
    signal_relpath = next(iter(rel_paths))
    eeg_signals, channel_names, npz_sr = _load_subject_eeg_npz(
        processed_dir=processed_dir,
        signal_relpath=signal_relpath,
        embeddings_cfg=embeddings_cfg,
    )
    n_trials, _n_ch, n_samples = eeg_signals.shape

    ordered_rows = sorted(subj_rows, key=lambda r: int(r["window_id"]))
    window_slices: list[NDArray[np.float32]] = []
    win_lengths: set[int] = set()
    baseline_by_trial: dict[int, int] = {}

    for row in ordered_rows:
        trial_idx = int(row["trial_idx"])
        start_s = int(row["start_sample"])
        end_s = int(row["end_sample"])
        base_end = int(row["baseline_end_sample"])
        row_sr = int(row["sample_rate_hz"])
        if row_sr != npz_sr:
            msg = f"sample_rate_hz mismatch for {subject_id}: manifest={row_sr}, npz={npz_sr}"
            raise EmbeddingError(msg)
        if not (0 <= trial_idx < n_trials):
            msg = f"trial_idx {trial_idx} out of bounds [0, {n_trials}) for {subject_id}"
            raise EmbeddingError(msg)
        if not (0 <= start_s < end_s <= n_samples):
            msg = f"Window slice [{start_s}:{end_s}] out of bounds [0, {n_samples}]"
            raise EmbeddingError(msg)
        if not (2 <= base_end <= n_samples):
            msg = f"baseline_end_sample {base_end} out of bounds [2, {n_samples}]"
            raise EmbeddingError(msg)

        window_slices.append(eeg_signals[trial_idx, :, start_s:end_s])
        win_lengths.add(end_s - start_s)
        prev_base = baseline_by_trial.get(trial_idx)
        if prev_base is not None and prev_base != base_end:
            msg = f"Inconsistent baseline_end_sample for ({subject_id}, trial={trial_idx})"
            raise EmbeddingError(msg)
        baseline_by_trial[trial_idx] = base_end

    if len(win_lengths) != 1:
        msg = f"Inconsistent window lengths for {subject_id}: {sorted(win_lengths)}"
        raise EmbeddingError(msg)
    if len(set(baseline_by_trial.values())) != 1:
        msg = f"Inconsistent baseline lengths for {subject_id}"
        raise EmbeddingError(msg)

    window_batch = np.ascontiguousarray(np.stack(window_slices, axis=0), dtype=np.float32)
    win_emb = _encode_segments_in_batches(
        window_batch,
        encoder=encoder,
        sample_rate_hz=npz_sr,
        channel_names=channel_names,
        batch_size=embeddings_cfg.batch_size,
        expected_dim=embeddings_cfg.embedding_dim,
    )

    sorted_trials = sorted(baseline_by_trial)
    baseline_slices = [
        eeg_signals[t_idx, :, 0 : baseline_by_trial[t_idx]] for t_idx in sorted_trials
    ]
    baseline_batch = np.ascontiguousarray(np.stack(baseline_slices, axis=0), dtype=np.float32)
    base_emb = _encode_segments_in_batches(
        baseline_batch,
        encoder=encoder,
        sample_rate_hz=npz_sr,
        channel_names=channel_names,
        batch_size=embeddings_cfg.batch_size,
        expected_dim=embeddings_cfg.embedding_dim,
    )

    base_keys = [(subject_id, t_idx) for t_idx in sorted_trials]
    win_table = _build_window_table(ordered_rows, win_emb, embeddings_cfg.embedding_dim)
    base_table = _build_baseline_table(base_keys, base_emb, embeddings_cfg.embedding_dim)

    win_shard, base_shard, meta_path = _shard_paths(shards_dir, subject_id)
    _atomic_write_parquet(win_table, win_shard)
    _atomic_write_parquet(base_table, base_shard)
    meta = ShardCheckpointMeta(
        dataset=dataset_cfg.name,
        subject_id=subject_id,
        encoder_name=embeddings_cfg.encoder_name,
        encoder_config_hash=encoder_config_hash,
        manifest_sha256=manifest_sha256,
        embedding_dim=embeddings_cfg.embedding_dim,
        window_count=len(ordered_rows),
        baseline_count=len(base_keys),
        generated_at_utc=utc_now_iso(),
    )
    atomic_write_json(meta_path, meta)


def _merge_subject_shards(
    *,
    shards_dir: Path,
    subject_ids: list[str],
    embeddings_dir: Path,
    embeddings_cfg: EmbeddingsConfig,
) -> None:
    win_tables: list[pa.Table] = []
    base_tables: list[pa.Table] = []
    for sid in subject_ids:
        win_shard, base_shard, _meta = _shard_paths(shards_dir, sid)
        win_tables.append(
            read_bounded_parquet(
                win_shard,
                max_bytes=embeddings_cfg.max_parquet_bytes,
                label=f"window shard {sid}",
            )
        )
        base_tables.append(
            read_bounded_parquet(
                base_shard,
                max_bytes=embeddings_cfg.max_parquet_bytes,
                label=f"baseline shard {sid}",
            )
        )

    merged_win = pa.concat_tables(win_tables)
    win_order = pc.sort_indices(merged_win, sort_keys=[("window_id", "ascending")])
    sorted_win = merged_win.take(win_order)
    sorted_win = sorted_win.cast(build_window_arrow_schema(embeddings_cfg.embedding_dim))
    _atomic_write_parquet(sorted_win, embeddings_dir / WINDOW_EMBEDDINGS_FILENAME)

    merged_base = pa.concat_tables(base_tables)
    base_order = pc.sort_indices(
        merged_base,
        sort_keys=[("subject_id", "ascending"), ("trial_idx", "ascending")],
    )
    sorted_base = merged_base.take(base_order)
    sorted_base = sorted_base.cast(build_baseline_arrow_schema(embeddings_cfg.embedding_dim))
    _atomic_write_parquet(sorted_base, embeddings_dir / BASELINE_EMBEDDINGS_FILENAME)


def _emit_mlflow_tracking(
    *,
    config: SamavConfig,
    embeddings_cfg: EmbeddingsConfig,
    report: EmbeddingAuditReport,
    audit_path: Path,
    repo_root: Path,
    tracking_backend: TrackingBackend | None = None,
) -> str | None:
    if config.tracking is None:
        return None
    updated_tracking = config.tracking.model_copy(
        update={"experiment_name": embeddings_cfg.mlflow_experiment_name}
    )
    eff_cfg = config.model_copy(update={"tracking": updated_tracking})
    run_name = f"embed-eeg-{report.dataset}-{report.encoder_name}"
    tags = {
        "modality": report.modality,
        "encoder_name": report.encoder_name,
        "dataset": report.dataset,
        "synthetic": str(report.is_synthetic).lower(),
        "backend": report.backend,
    }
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
            handle.log_metrics(
                {
                    "actual_windows": float(report.actual_windows),
                    "actual_baselines": float(report.actual_baselines),
                    "windows_per_sec": report.windows_per_sec,
                    "elapsed_sec": report.elapsed_sec,
                    "window_l2_norm_mean": report.window_l2_norm_mean,
                    "window_median_dim_std": report.window_median_dim_std,
                    "baseline_median_dim_std": report.baseline_median_dim_std,
                    "baseline_window_centroid_cosine_mean": (
                        report.baseline_window_centroid_cosine_mean
                    ),
                    "baseline_window_norm_ratio_mean": report.baseline_window_norm_ratio_mean,
                    "computed_subjects": float(report.computed_subjects),
                    "skipped_subjects": float(report.skipped_subjects),
                }
            )
            handle.log_artifact(audit_path, artifact_path="embeddings")
            return handle.summary.run_id
    except SamavError as exc:
        logger.warning("MLflow tracking skipped/failed for %s: %s", run_name, exc)
        return None


def _emit_run_bundle_file(
    *,
    request: EegEmbeddingRequest,
    data_dir: Path,
    audit_path: Path,
    report: EmbeddingAuditReport,
    repo_root: Path,
) -> Path | None:
    if request.config.compute is None or request.config.embeddings is None:
        return None
    compute_cfg = request.config.compute
    emb_cfg = request.config.embeddings
    bundle_id = os.environ.get("SAMAV_BUNDLE_ID", "").strip()
    if not bundle_id:
        bundle_id = f"embed-eeg-{report.encoder_name}-{uuid.uuid4().hex[:8]}"

    rel_audit = audit_path.resolve().relative_to(data_dir.resolve()).as_posix()
    bundle = RunBundle(
        bundle_id=bundle_id,
        job_name=f"embed-eeg-{report.dataset}-{report.encoder_name}",
        backend=report.backend,
        profile_name=compute_cfg.profile_name,
        created_at_utc=utc_now_iso(),
        git_sha=report.git_sha,
        git_dirty=is_git_dirty(repo_root),
        config_hash=report.config_hash,
        mlflow_experiment_name=emb_cfg.mlflow_experiment_name,
        run_name=f"embed-eeg-{report.dataset}-{report.encoder_name}",
        tags={
            "modality": report.modality,
            "encoder_name": report.encoder_name,
            "dataset": report.dataset,
            "synthetic": str(report.is_synthetic).lower(),
        },
        params={
            "emb_encoder": report.encoder_name,
            "emb_dim": str(report.embedding_dim),
            "emb_target_sr_hz": str(report.target_sample_rate_hz),
            "emb_pooling": report.pooling_mode,
            "emb_manifest_sha256": report.manifest_sha256,
        },
        metrics={
            "actual_windows": float(report.actual_windows),
            "actual_baselines": float(report.actual_baselines),
            "windows_per_sec": report.windows_per_sec,
            "elapsed_sec": report.elapsed_sec,
            "window_l2_norm_mean": report.window_l2_norm_mean,
            "window_median_dim_std": report.window_median_dim_std,
            "baseline_median_dim_std": report.baseline_median_dim_std,
            "baseline_window_centroid_cosine_mean": report.baseline_window_centroid_cosine_mean,
            "baseline_window_norm_ratio_mean": report.baseline_window_norm_ratio_mean,
            "computed_subjects": float(report.computed_subjects),
            "skipped_subjects": float(report.skipped_subjects),
        },
        artifact_rel_paths=(rel_audit,),
        dvc_targets=request.bundle_dvc_targets,
    )
    bundle_path = data_dir / compute_cfg.compute_subdir / "runs" / bundle_id / "run_bundle.json"
    return write_run_bundle(bundle_path, bundle)


def run_eeg_embedding_pipeline(
    request: EegEmbeddingRequest,
    *,
    encoder: EEGEncoder | None = None,
    tracking_backend: TrackingBackend | None = None,
) -> EmbeddingAuditReport:
    """Extract, checkpoint per subject, merge, verify, and track frozen EEG embeddings."""
    cfg = request.config
    if cfg.dataset is None:
        msg = "SamavConfig.dataset is required for EEG embedding extraction"
        raise EmbeddingError(msg)
    if cfg.embeddings is None:
        msg = "SamavConfig.embeddings is required for EEG embedding extraction"
        raise EmbeddingError(msg)

    dataset_cfg = cfg.dataset
    emb_cfg = cfg.embeddings
    data_dir = (request.data_dir if request.data_dir is not None else cfg.paths.data_dir).resolve()
    repo_root = (
        request.repo_root if request.repo_root is not None else cfg.paths.root_dir
    ).resolve()
    processed_dir = resolve_processed_dir(
        data_dir=data_dir,
        dataset_cfg=dataset_cfg,
        synthetic=request.synthetic,
        override_dir=request.processed_dir,
    )
    embeddings_dir = resolve_embeddings_dir(
        data_dir=data_dir,
        dataset_cfg=dataset_cfg,
        embeddings_cfg=emb_cfg,
        synthetic=request.synthetic,
        override_dir=request.embeddings_dir,
    )
    if embeddings_dir.is_symlink():
        msg = f"Refusing symlink embeddings directory: {embeddings_dir}"
        raise EmbeddingError(msg)

    manifest_path = processed_dir / "manifest.parquet"
    encoder_config_hash = compute_encoder_config_hash(emb_cfg)
    git_sha = get_git_sha(repo_root)
    config_hash = hash_config(cfg)
    lock_warnings: list[str] = []

    with pipeline_lock(
        embeddings_dir / EMBED_LOCK_FILENAME,
        timeout_seconds=emb_cfg.lock_timeout_seconds,
        stale_ttl_seconds=emb_cfg.stale_lock_ttl_seconds,
        warnings=lock_warnings,
        error_cls=EmbeddingError,
    ):
        start_time = time.perf_counter()
        manifest_tbl, _exp_wids, _exp_bkeys, manifest_sha, _wid_sha = load_manifest_keys(
            manifest_path,
            max_manifest_bytes=emb_cfg.max_manifest_bytes,
        )
        rows_by_subject: dict[str, list[dict[str, Any]]] = {}
        for row in manifest_tbl.to_pylist():
            sid = str(row["subject_id"])
            rows_by_subject.setdefault(sid, []).append(row)

        subject_ids = sorted(rows_by_subject)
        if not subject_ids:
            msg = f"manifest.parquet contains zero subjects: {manifest_path}"
            raise EmbeddingError(msg)

        shards_dir = embeddings_dir / SHARDS_DIRNAME
        shards_dir.mkdir(parents=True, exist_ok=True)
        active_encoder: EEGEncoder | None = encoder
        weights_loaded = False
        computed_subjects = 0
        skipped_subjects = 0

        for sid in subject_ids:
            subj_rows = rows_by_subject[sid]
            subj_wids = sorted(int(r["window_id"]) for r in subj_rows)
            subj_bkeys = sorted({(sid, int(r["trial_idx"])) for r in subj_rows})

            if not request.force and _is_valid_subject_shard(
                shards_dir=shards_dir,
                subject_id=sid,
                embeddings_cfg=emb_cfg,
                encoder_config_hash=encoder_config_hash,
                manifest_sha256=manifest_sha,
                expected_wids=subj_wids,
                expected_base_keys=subj_bkeys,
            ):
                skipped_subjects += 1
                continue

            if active_encoder is None:
                active_encoder = create_eeg_encoder(emb_cfg)
            if not weights_loaded:
                active_encoder.load_weights()
                weights_loaded = True

            _extract_subject_shards(
                subject_id=sid,
                subj_rows=subj_rows,
                processed_dir=processed_dir,
                shards_dir=shards_dir,
                dataset_cfg=dataset_cfg,
                embeddings_cfg=emb_cfg,
                encoder=active_encoder,
                encoder_config_hash=encoder_config_hash,
                manifest_sha256=manifest_sha,
            )
            computed_subjects += 1

        _merge_subject_shards(
            shards_dir=shards_dir,
            subject_ids=subject_ids,
            embeddings_dir=embeddings_dir,
            embeddings_cfg=emb_cfg,
        )
        elapsed_sec = max(time.perf_counter() - start_time, 1e-6)
        telemetry = probe_hardware_telemetry()

        dvc_status: DvcStatus = "skipped"
        if not request.skip_dvc and not request.synthetic:
            dvc_status, dvc_warn = check_dvc_status(
                embeddings_dir,
                timeout_seconds=emb_cfg.dvc_status_timeout_seconds,
            )
            if dvc_warn:
                lock_warnings.append(dvc_warn)

        report = evaluate_eeg_embeddings(
            embeddings_dir=embeddings_dir,
            manifest_path=manifest_path,
            dataset_cfg=dataset_cfg,
            embeddings_cfg=emb_cfg,
            is_synthetic=request.synthetic,
            strict_full=request.strict_full,
            backend=request.backend,
            hardware_telemetry=telemetry,
            git_sha=git_sha,
            config_hash=config_hash,
            encoder_config_hash=encoder_config_hash,
            computed_subjects=computed_subjects,
            skipped_subjects=skipped_subjects,
            elapsed_sec=elapsed_sec,
            dvc_status=dvc_status,
            initial_warnings=tuple(lock_warnings),
        )
        audit_path = embeddings_dir / EMBEDDING_AUDIT_FILENAME
        atomic_write_json(audit_path, report)

        if not report.passed:
            msg = f"EEG embedding verification failed: {'; '.join(report.errors)}"
            raise EmbeddingError(msg)

        if not request.skip_cloud:
            run_id = _emit_mlflow_tracking(
                config=cfg,
                embeddings_cfg=emb_cfg,
                report=report,
                audit_path=audit_path,
                repo_root=repo_root,
                tracking_backend=tracking_backend,
            )
            if run_id is not None:
                report = report.model_copy(update={"mlflow_run_id": run_id})
                atomic_write_json(audit_path, report)

        if request.emit_run_bundle:
            _emit_run_bundle_file(
                request=request,
                data_dir=data_dir,
                audit_path=audit_path,
                report=report,
                repo_root=repo_root,
            )

        return report
