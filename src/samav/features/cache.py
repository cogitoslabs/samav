"""Window-local classical feature batch extraction, alignment verification, and atomic cache."""

import hashlib
import json
import os
import re
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Final, Literal

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from numpy.typing import NDArray
from pydantic import ValidationError

from samav.config.schema import SAFE_IDENTIFIER_PATTERN, BaselinesConfig
from samav.errors import FeatureExtractionError
from samav.features.eeg_riemann import extract_eeg_covariance_window
from samav.features.eeg_spectral import (
    eeg_spectral_column_names,
    extract_eeg_spectral_window,
)
from samav.features.peripheral import (
    CARDIAC_FEATURE_COLUMNS,
    PERIPHERAL_FEATURE_COLUMNS,
    extract_peripheral_window,
)
from samav.features.schemas import FeatureCacheMetadata
from samav.utils.locking import pipeline_lock
from samav.utils.provenance import get_git_sha

CLASSICAL_FEATURES_FILENAME: Final[str] = "classical_features.parquet"
EEG_COVARIANCES_FILENAME: Final[str] = "eeg_covariances.npy"
FEATURE_CACHE_META_FILENAME: Final[str] = "feature_cache_meta.json"

_SAFE_DATASET_REGEX: Final[re.Pattern[str]] = re.compile(SAFE_IDENTIFIER_PATTERN)
_SAFE_SIGNAL_PATH_REGEX: Final[re.Pattern[str]] = re.compile(r"^signals/[A-Za-z0-9._-]+\.npz$")
_MANIFEST_COLUMNS: Final[tuple[str, ...]] = (
    "window_id",
    "trial_idx",
    "signal_path",
    "start_sample",
    "end_sample",
    "sample_rate_hz",
)


@dataclass(frozen=True, slots=True)
class FeatureCacheBundle:
    """In-memory aligned classical feature tables and EEG SPD covariances."""

    metadata: FeatureCacheMetadata
    window_ids: NDArray[np.int64]
    eeg_features: NDArray[np.float64]
    peripheral_features: NDArray[np.float64]
    eeg_covariances: NDArray[np.float64]
    cache_hit: bool
    warnings: tuple[str, ...] = ()


def compute_feature_config_hash(
    cfg: BaselinesConfig,
    sample_rate_hz: int,
    *,
    cardiac_source: Literal["ppg", "chest_ecg"] = "ppg",
    eda_features_present: bool = True,
) -> str:
    """Compute a deterministic SHA-256 hash over feature-extraction-only parameters."""
    payload: dict[str, object] = {
        "bandpass_low_hz": cfg.bandpass_low_hz,
        "bandpass_high_hz": cfg.bandpass_high_hz,
        "welch_n_fft": cfg.welch_n_fft,
        "welch_n_per_seg": cfg.welch_n_per_seg,
        "psd_epsilon": cfg.psd_epsilon,
        "cov_estimator": cfg.cov_estimator,
        "cov_jitter_epsilon": cfg.cov_jitter_epsilon,
        "eeg_bands": [
            {"name": b.name, "low_hz": b.low_hz, "high_hz": b.high_hz} for b in cfg.eeg_bands
        ],
        "sample_rate_hz": int(sample_rate_hz),
    }
    if cardiac_source != "ppg" or not eda_features_present:
        payload["cardiac_source"] = cardiac_source
        payload["eda_features_present"] = eda_features_present
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _compute_window_ids_sha256(window_ids: NDArray[np.int64]) -> str:
    encoded = np.ascontiguousarray(window_ids, dtype=np.int64).tobytes()
    return hashlib.sha256(encoded).hexdigest()


def _validate_dataset_name(dataset: str) -> str:
    if not _SAFE_DATASET_REGEX.fullmatch(dataset):
        msg = f"Invalid dataset identifier {dataset!r}: must match {SAFE_IDENTIFIER_PATTERN}"
        raise FeatureExtractionError(msg)
    return dataset


def _reject_symlink(path: Path, *, label: str) -> None:
    if path.is_symlink():
        msg = f"Refusing symlink {label}: {path}"
        raise FeatureExtractionError(msg)


def _validate_npz_path(processed_dir: Path, signal_path: str, *, max_npz_bytes: int) -> Path:
    if not _SAFE_SIGNAL_PATH_REGEX.fullmatch(signal_path):
        msg = f"Unsafe or malformed signal_path in manifest: {signal_path!r}"
        raise FeatureExtractionError(msg)

    _reject_symlink(processed_dir, label="processed_dir")
    _reject_symlink(processed_dir / "signals", label="signals directory")

    npz_path = processed_dir / signal_path
    _reject_symlink(npz_path, label="signal archive")
    if not npz_path.is_file():
        msg = f"Missing signal archive: {npz_path}"
        raise FeatureExtractionError(msg)

    processed_resolved = processed_dir.resolve()
    resolved = npz_path.resolve()
    if not resolved.is_relative_to(processed_resolved):
        msg = f"Signal path escapes processed_dir: {signal_path!r}"
        raise FeatureExtractionError(msg)

    file_bytes = npz_path.stat().st_size
    if file_bytes > max_npz_bytes:
        msg = (
            f"Signal archive {npz_path} ({file_bytes} bytes) "
            f"exceeds max_npz_bytes ({max_npz_bytes})"
        )
        raise FeatureExtractionError(msg)
    return npz_path


def _read_manifest_index(
    processed_dir: Path,
    cfg: BaselinesConfig,
    *,
    max_manifest_bytes: int,
) -> tuple[str, int, NDArray[np.int64], list[tuple[int, int, str, int, int]]]:
    """Read manifest.parquet index columns and return sorted window metadata."""
    _reject_symlink(processed_dir, label="processed_dir")
    manifest_path = processed_dir / "manifest.parquet"
    _reject_symlink(manifest_path, label="manifest.parquet")
    if not manifest_path.is_file():
        msg = f"Missing canonical manifest.parquet: {manifest_path}"
        raise FeatureExtractionError(msg)
    manifest_bytes = manifest_path.stat().st_size
    if manifest_bytes > max_manifest_bytes:
        msg = (
            f"manifest.parquet ({manifest_bytes} bytes) exceeds "
            f"max_manifest_bytes ({max_manifest_bytes})"
        )
        raise FeatureExtractionError(msg)

    manifest_sha256 = _sha256_file(manifest_path)
    table = pq.read_table(manifest_path, columns=list(_MANIFEST_COLUMNS))
    n_rows = table.num_rows
    if n_rows <= 0:
        msg = "Manifest table is empty; cannot extract features"
        raise FeatureExtractionError(msg)
    if n_rows > cfg.max_windows:
        msg = f"Manifest window count ({n_rows}) exceeds max_windows ({cfg.max_windows})"
        raise FeatureExtractionError(msg)

    for col in _MANIFEST_COLUMNS:
        if col not in table.column_names:
            msg = f"Manifest missing required column {col!r}"
            raise FeatureExtractionError(msg)
        if table.column(col).null_count > 0:
            msg = f"Manifest column {col!r} contains null values"
            raise FeatureExtractionError(msg)

    wids = table.column("window_id").to_pylist()
    trials = table.column("trial_idx").to_pylist()
    paths = table.column("signal_path").to_pylist()
    starts = table.column("start_sample").to_pylist()
    ends = table.column("end_sample").to_pylist()
    srs = table.column("sample_rate_hz").to_pylist()

    unique_srs = {int(sr) for sr in srs}
    if len(unique_srs) != 1:
        msg = f"Expected uniform sample_rate_hz in manifest, found {sorted(unique_srs)}"
        raise FeatureExtractionError(msg)
    sample_rate_hz = next(iter(unique_srs))
    if sample_rate_hz <= 0:
        msg = f"Invalid sample_rate_hz in manifest: {sample_rate_hz}"
        raise FeatureExtractionError(msg)

    records: list[tuple[int, int, str, int, int]] = []
    for wid, trial, sig_path, start, end in zip(wids, trials, paths, starts, ends, strict=True):
        records.append((int(wid), int(trial), str(sig_path), int(start), int(end)))

    records.sort(key=lambda item: item[0])
    sorted_wids = np.array([r[0] for r in records], dtype=np.int64)
    if len(set(sorted_wids.tolist())) != len(records):
        msg = "Manifest contains duplicate window_id values"
        raise FeatureExtractionError(msg)

    return manifest_sha256, sample_rate_hz, sorted_wids, records


def _try_load_cached_bundle(
    features_dir: Path,
    cfg: BaselinesConfig,
    *,
    manifest_sha256: str,
    feature_config_hash: str,
    expected_window_ids: NDArray[np.int64],
    cardiac_source: Literal["ppg", "chest_ecg"] = "ppg",
    eda_features_present: bool = True,
) -> FeatureCacheBundle | None:
    """Validate and load cached classical features if present and aligned; else return None."""
    if not features_dir.exists():
        return None
    _reject_symlink(features_dir, label="features_dir")

    parquet_path = features_dir / CLASSICAL_FEATURES_FILENAME
    cov_path = features_dir / EEG_COVARIANCES_FILENAME
    meta_path = features_dir / FEATURE_CACHE_META_FILENAME
    for path in (parquet_path, cov_path, meta_path):
        _reject_symlink(path, label=path.name)
        if not path.is_file():
            return None

    if meta_path.stat().st_size > cfg.max_summary_json_bytes:
        return None
    if parquet_path.stat().st_size > cfg.max_artifact_file_bytes:
        return None
    if cov_path.stat().st_size > cfg.max_artifact_file_bytes:
        return None

    try:
        meta = FeatureCacheMetadata.model_validate_json(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValidationError):
        return None

    expected_wids_sha = _compute_window_ids_sha256(expected_window_ids)
    expected_periph_cols = (
        PERIPHERAL_FEATURE_COLUMNS if eda_features_present else CARDIAC_FEATURE_COLUMNS
    )
    if (
        meta.manifest_sha256 != manifest_sha256
        or meta.feature_config_hash != feature_config_hash
        or meta.window_ids_sha256 != expected_wids_sha
        or meta.window_count != int(expected_window_ids.shape[0])
        or meta.cardiac_source != cardiac_source
        or meta.eda_features_present != eda_features_present
        or meta.peripheral_feature_columns != expected_periph_cols
    ):
        return None

    table = pq.read_table(parquet_path)
    expected_cols = ("window_id", *meta.eeg_feature_columns, *meta.peripheral_feature_columns)
    if tuple(table.column_names) != expected_cols:
        return None
    if table.num_rows != meta.window_count:
        return None

    cached_wids = table.column("window_id").to_numpy(zero_copy_only=False).astype(np.int64)
    if not np.array_equal(cached_wids, expected_window_ids):
        return None

    eeg_cols = [
        table.column(col).to_numpy(zero_copy_only=False).astype(np.float64)
        for col in meta.eeg_feature_columns
    ]
    periph_cols = [
        table.column(col).to_numpy(zero_copy_only=False).astype(np.float64)
        for col in meta.peripheral_feature_columns
    ]
    eeg_features = np.column_stack(eeg_cols).astype(np.float64, copy=False)
    peripheral_features = np.column_stack(periph_cols).astype(np.float64, copy=False)

    if not np.all(np.isfinite(eeg_features)):
        return None
    if np.any(np.isinf(peripheral_features)):
        return None

    covariances = np.asarray(np.load(cov_path, allow_pickle=False), dtype=np.float64)
    expected_shape = (meta.window_count, meta.eeg_channel_count, meta.eeg_channel_count)
    if covariances.shape != expected_shape or not np.all(np.isfinite(covariances)):
        return None

    return FeatureCacheBundle(
        metadata=meta,
        window_ids=cached_wids,
        eeg_features=eeg_features,
        peripheral_features=peripheral_features,
        eeg_covariances=covariances,
        cache_hit=True,
    )


def _atomic_write_cache(
    features_dir: Path,
    metadata: FeatureCacheMetadata,
    window_ids: NDArray[np.int64],
    eeg_features: NDArray[np.float64],
    peripheral_features: NDArray[np.float64],
    eeg_covariances: NDArray[np.float64],
) -> None:
    """Atomically persist classical_features.parquet, eeg_covariances.npy, and metadata JSON."""
    features_dir.mkdir(parents=True, exist_ok=True)
    _reject_symlink(features_dir, label="features_dir")

    parquet_path = features_dir / CLASSICAL_FEATURES_FILENAME
    cov_path = features_dir / EEG_COVARIANCES_FILENAME
    meta_path = features_dir / FEATURE_CACHE_META_FILENAME
    for path in (parquet_path, cov_path, meta_path):
        _reject_symlink(path, label=path.name)

    fields: list[pa.Field] = [pa.field("window_id", pa.int64())]
    arrays: list[pa.Array] = [pa.array(window_ids, type=pa.int64())]
    for idx, col in enumerate(metadata.eeg_feature_columns):
        fields.append(pa.field(col, pa.float64()))
        arrays.append(pa.array(eeg_features[:, idx], type=pa.float64()))
    for idx, col in enumerate(metadata.peripheral_feature_columns):
        fields.append(pa.field(col, pa.float64()))
        arrays.append(pa.array(peripheral_features[:, idx], type=pa.float64()))

    table = pa.Table.from_arrays(arrays, schema=pa.schema(fields))

    tmp_parquet = features_dir / f".{CLASSICAL_FEATURES_FILENAME}.{os.getpid()}.tmp"
    tmp_cov = features_dir / f".{EEG_COVARIANCES_FILENAME}.{os.getpid()}.tmp"
    tmp_meta = features_dir / f".{FEATURE_CACHE_META_FILENAME}.{os.getpid()}.tmp"

    pq.write_table(table, tmp_parquet, compression="zstd")
    with tmp_cov.open("wb") as cov_handle:
        np.save(
            cov_handle, np.ascontiguousarray(eeg_covariances, dtype=np.float64), allow_pickle=False
        )
    tmp_meta.write_text(metadata.model_dump_json(indent=2), encoding="utf-8")

    os.replace(tmp_parquet, parquet_path)
    os.replace(tmp_cov, cov_path)
    os.replace(tmp_meta, meta_path)


def _extract_all_windows(
    processed_dir: Path,
    cfg: BaselinesConfig,
    *,
    dataset: str,
    is_synthetic: bool,
    manifest_sha256: str,
    feature_config_hash: str,
    sample_rate_hz: int,
    sorted_wids: NDArray[np.int64],
    records: list[tuple[int, int, str, int, int]],
    cardiac_source: Literal["ppg", "chest_ecg"] = "ppg",
    eda_features_present: bool = True,
    clock: Callable[[], datetime] | None,
) -> FeatureCacheBundle:
    """Stream subject .npz archives one at a time and extract window-local features."""
    by_signal_path: dict[str, list[tuple[int, int, int, int]]] = defaultdict(list)
    for row_idx, (_wid, trial_idx, sig_path, start, end) in enumerate(records):
        by_signal_path[sig_path].append((row_idx, trial_idx, start, end))

    expected_periph_cols = (
        PERIPHERAL_FEATURE_COLUMNS if eda_features_present else CARDIAC_FEATURE_COLUMNS
    )
    expected_eda_count = 1 if eda_features_present else 0

    n_windows = len(records)
    eeg_features: NDArray[np.float64] | None = None
    eeg_covariances: NDArray[np.float64] | None = None
    eeg_col_names: tuple[str, ...] | None = None
    n_eeg_channels: int | None = None
    peripheral_features = np.empty((n_windows, len(expected_periph_cols)), dtype=np.float64)
    nan_window_count = 0

    for sig_path in sorted(by_signal_path):
        npz_path = _validate_npz_path(
            processed_dir,
            sig_path,
            max_npz_bytes=cfg.max_npz_bytes,
        )
        with np.load(npz_path, allow_pickle=False) as archive:
            signals = np.asarray(archive["signals"])
            channel_names = tuple(str(x) for x in archive["channel_names"].tolist())
            modalities = tuple(str(x).lower() for x in archive["channel_modalities"].tolist())

        eeg_indices = [idx for idx, mod in enumerate(modalities) if mod == "eeg"]
        ppg_indices = [idx for idx, mod in enumerate(modalities) if mod == "ppg"]
        eda_indices = [idx for idx, mod in enumerate(modalities) if mod == "eda"]

        if not eeg_indices:
            msg = f"Signal archive {sig_path!r} contains no EEG channels"
            raise FeatureExtractionError(msg)
        if len(ppg_indices) != 1 or len(eda_indices) != expected_eda_count:
            msg = (
                f"Signal archive {sig_path!r} must contain exactly 1 PPG and "
                f"{expected_eda_count} EDA channel(s), "
                f"got ppg={len(ppg_indices)}, eda={len(eda_indices)}"
            )
            raise FeatureExtractionError(msg)

        eeg_names = tuple(channel_names[idx] for idx in eeg_indices)
        cur_col_names = eeg_spectral_column_names(eeg_names, cfg)
        if eeg_features is None:
            n_eeg_channels = len(eeg_indices)
            eeg_col_names = cur_col_names
            eeg_features = np.empty((n_windows, len(cur_col_names)), dtype=np.float64)
            eeg_covariances = np.empty(
                (n_windows, n_eeg_channels, n_eeg_channels), dtype=np.float64
            )
        elif len(eeg_indices) != n_eeg_channels or cur_col_names != eeg_col_names:
            msg = f"Inconsistent EEG channel layout in {sig_path!r}"
            raise FeatureExtractionError(msg)

        ppg_idx = ppg_indices[0]
        eda_idx = eda_indices[0] if eda_indices else None
        if eeg_covariances is None:
            msg = "EEG covariance buffer was not initialized"
            raise FeatureExtractionError(msg)

        for row_idx, trial_idx, start, end in by_signal_path[sig_path]:
            if trial_idx < 0 or trial_idx >= signals.shape[0]:
                msg = f"Invalid trial_idx {trial_idx} for {sig_path!r}"
                raise FeatureExtractionError(msg)
            if start < 0 or end <= start or end > signals.shape[2]:
                msg = f"Invalid sample slice [{start}, {end}) for {sig_path!r}"
                raise FeatureExtractionError(msg)

            win_eeg = np.asarray(signals[trial_idx, eeg_indices, start:end], dtype=np.float64)
            win_ppg = np.asarray(signals[trial_idx, ppg_idx, start:end], dtype=np.float64)
            win_eda = (
                np.asarray(signals[trial_idx, eda_idx, start:end], dtype=np.float64)
                if eda_idx is not None
                else None
            )

            filtered_eeg, spec_vec = extract_eeg_spectral_window(win_eeg, sample_rate_hz, cfg)
            cov_mat = extract_eeg_covariance_window(filtered_eeg, cfg)
            periph_vec, had_nan = extract_peripheral_window(
                win_ppg,
                win_eda,
                sample_rate_hz,
                cardiac_source=cardiac_source,
            )

            eeg_features[row_idx, :] = spec_vec
            eeg_covariances[row_idx, :, :] = cov_mat
            peripheral_features[row_idx, :] = periph_vec
            if had_nan:
                nan_window_count += 1

    if (
        eeg_features is None
        or eeg_covariances is None
        or eeg_col_names is None
        or n_eeg_channels is None
    ):
        msg = "No windows were processed during feature extraction"
        raise FeatureExtractionError(msg)

    now_utc = (clock() if clock is not None else datetime.now(tz=UTC)).isoformat()
    metadata = FeatureCacheMetadata(
        schema_version="1.0",
        dataset=dataset,
        is_synthetic=is_synthetic,
        generated_at_utc=now_utc,
        git_sha=get_git_sha(),
        manifest_sha256=manifest_sha256,
        feature_config_hash=feature_config_hash,
        window_ids_sha256=_compute_window_ids_sha256(sorted_wids),
        window_count=n_windows,
        eeg_channel_count=n_eeg_channels,
        eeg_feature_columns=eeg_col_names,
        peripheral_feature_columns=expected_periph_cols,
        peripheral_nan_window_count=nan_window_count,
        cardiac_source=cardiac_source,
        eda_features_present=eda_features_present,
    )
    return FeatureCacheBundle(
        metadata=metadata,
        window_ids=sorted_wids,
        eeg_features=eeg_features,
        peripheral_features=peripheral_features,
        eeg_covariances=eeg_covariances,
        cache_hit=False,
    )


def extract_or_load_classical_features(
    processed_dir: Path,
    features_dir: Path,
    cfg: BaselinesConfig,
    *,
    dataset: str,
    is_synthetic: bool,
    cardiac_source: Literal["ppg", "chest_ecg"] = "ppg",
    eda_features_present: bool = True,
    force_extract: bool = False,
    require_cache: bool = False,
    max_manifest_bytes: int = 134_217_728,
    lock_timeout_seconds: int = 60,
    stale_lock_ttl_seconds: int = 600,
    clock: Callable[[], datetime] | None = None,
) -> FeatureCacheBundle:
    """Load validated cached classical features or extract & persist them atomically under lock."""
    _validate_dataset_name(dataset)
    if require_cache and force_extract:
        msg = "Cannot combine require_cache=True with force_extract=True"
        raise FeatureExtractionError(msg)

    manifest_sha256, sample_rate_hz, sorted_wids, records = _read_manifest_index(
        processed_dir,
        cfg,
        max_manifest_bytes=max_manifest_bytes,
    )
    feature_config_hash = compute_feature_config_hash(
        cfg,
        sample_rate_hz,
        cardiac_source=cardiac_source,
        eda_features_present=eda_features_present,
    )

    if not force_extract:
        cached = _try_load_cached_bundle(
            features_dir,
            cfg,
            manifest_sha256=manifest_sha256,
            feature_config_hash=feature_config_hash,
            expected_window_ids=sorted_wids,
            cardiac_source=cardiac_source,
            eda_features_present=eda_features_present,
        )
        if cached is not None:
            return cached

    if require_cache:
        msg = (
            f"Valid cached classical features not found in {features_dir} "
            "(--require-cached-features is active)"
        )
        raise FeatureExtractionError(msg)

    lock_warnings: list[str] = []
    lock_path = features_dir.parent / f".{dataset}.features.lock"
    with pipeline_lock(
        lock_path,
        timeout_seconds=lock_timeout_seconds,
        stale_ttl_seconds=stale_lock_ttl_seconds,
        warnings=lock_warnings,
    ):
        if not force_extract:
            cached_under_lock = _try_load_cached_bundle(
                features_dir,
                cfg,
                manifest_sha256=manifest_sha256,
                feature_config_hash=feature_config_hash,
                expected_window_ids=sorted_wids,
                cardiac_source=cardiac_source,
                eda_features_present=eda_features_present,
            )
            if cached_under_lock is not None:
                return FeatureCacheBundle(
                    metadata=cached_under_lock.metadata,
                    window_ids=cached_under_lock.window_ids,
                    eeg_features=cached_under_lock.eeg_features,
                    peripheral_features=cached_under_lock.peripheral_features,
                    eeg_covariances=cached_under_lock.eeg_covariances,
                    cache_hit=True,
                    warnings=tuple(lock_warnings),
                )

        bundle = _extract_all_windows(
            processed_dir,
            cfg,
            dataset=dataset,
            is_synthetic=is_synthetic,
            manifest_sha256=manifest_sha256,
            feature_config_hash=feature_config_hash,
            sample_rate_hz=sample_rate_hz,
            sorted_wids=sorted_wids,
            records=records,
            cardiac_source=cardiac_source,
            eda_features_present=eda_features_present,
            clock=clock,
        )
        _atomic_write_cache(
            features_dir,
            bundle.metadata,
            bundle.window_ids,
            bundle.eeg_features,
            bundle.peripheral_features,
            bundle.eeg_covariances,
        )
        return FeatureCacheBundle(
            metadata=bundle.metadata,
            window_ids=bundle.window_ids,
            eeg_features=bundle.eeg_features,
            peripheral_features=bundle.peripheral_features,
            eeg_covariances=bundle.eeg_covariances,
            cache_hit=False,
            warnings=tuple(lock_warnings),
        )
