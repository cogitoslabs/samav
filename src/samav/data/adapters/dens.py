"""DENS (OpenNeuro ds003751) BIDS onboarding, CAR conditioning, and S3 sync adapter."""

import csv
import json
import math
import os
import re
import tempfile
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any, BinaryIO, Final, TypeVar

import numpy as np
from numpy.typing import NDArray

from samav.cloud.ports import ObjectStoragePort, S3ObjectUploadRequest
from samav.config.schema import DatasetConfig
from samav.data.adapters.deap import (
    _AllowlistedRedirectHandler,
    _parse_s3_uri,
    _validate_https_download_url,
    compute_sha256,
)
from samav.data.schemas import (
    ChannelMetadata,
    DroppedTrialRecord,
    ProvenanceManifest,
    SourceType,
    SubjectRecord,
    TrialRating,
)
from samav.errors import CloudInfraError, DataIngestionError

OPENNEURO_GRAPHQL_URL: Final[str] = "https://openneuro.org/crn/graphql"
_STREAM_CHUNK_BYTES: Final[int] = 1024 * 1024
_MAX_GRAPHQL_RESPONSE_BYTES: Final[int] = 16 * 1024 * 1024
_SUPPORTED_SYNTHETIC_SET_FORMATS: Final[frozenset[str]] = frozenset(
    {"samav_synthetic_fdt_v1", "samav_synthetic_fdt_v2"}
)
_FloatT = TypeVar("_FloatT", np.float32, np.float64)


def write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    """Write JSON payload atomically via same-directory temp file and os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
_EGI_129_NAMES: Final[tuple[str, ...]] = tuple(f"E{idx}" for idx in range(1, 130))
_BIDS_SUB_REGEX: Final[re.Pattern[str]] = re.compile(r"^sub-[A-Za-z0-9]+$")
_MAX_TREE_DEPTH: Final[int] = 8
_ROOT_METADATA_FILES: Final[frozenset[str]] = frozenset(
    {
        "dataset_description.json",
        "participants.tsv",
        "participants.json",
        "CHANGES",
        "LICENSE",
        "README",
    }
)


def _utc_now_iso() -> str:
    return datetime.now(tz=UTC).isoformat()


def _assert_confined_non_symlink(path: Path, root: Path, *, label: str) -> Path:
    """Reject symlinks on path and every ancestor up to root, and verify containment."""
    root_resolved = root.resolve()
    current = path
    while True:
        if current.is_symlink():
            msg = f"Refusing symlink for {label}: {current}"
            raise DataIngestionError(msg)
        if current == root or current.parent == current:
            break
        current = current.parent
    resolved = path.resolve()
    if not resolved.is_relative_to(root_resolved):
        msg = f"Path escapes raw root for {label}: {path}"
        raise DataIngestionError(msg)
    return resolved


def _find_bids_file_ci(directory: Path, suffix_lower: str) -> Path | None:
    """Locate exactly zero or one regular non-symlink file matching suffix case-insensitively."""
    if not directory.is_dir() or directory.is_symlink():
        return None
    matches: list[Path] = []
    for entry in sorted(directory.iterdir()):
        if entry.name.lower().endswith(suffix_lower):
            if entry.is_symlink():
                msg = f"Refusing symlink BIDS file: {entry}"
                raise DataIngestionError(msg)
            if entry.is_file():
                matches.append(entry)
    if len(matches) > 1:
        msg = (
            f"Ambiguous BIDS files matching {suffix_lower!r} in {directory}: "
            f"{[m.name for m in matches]}"
        )
        raise DataIngestionError(msg)
    return matches[0] if matches else None


def _validate_set_datfile_reference(
    set_path: Path,
    datfile: str,
    *,
    max_file_bytes: int,
) -> Path:
    """Validate EEGLAB .set datfile reference is a bare filename confined to set_path.parent."""
    if (
        not datfile
        or "\x00" in datfile
        or "/" in datfile
        or "\\" in datfile
        or ".." in datfile
        or datfile.strip() != datfile
    ):
        msg = f"Unsafe EEGLAB datfile reference {datfile!r} in {set_path}"
        raise DataIngestionError(msg)
    candidate = set_path.parent / datfile
    if candidate.is_symlink():
        msg = f"Refusing symlink EEGLAB .fdt file: {candidate}"
        raise DataIngestionError(msg)
    resolved = candidate.resolve()
    if resolved.parent != set_path.parent.resolve():
        msg = f"EEGLAB datfile escapes directory: {datfile!r}"
        raise DataIngestionError(msg)
    if not resolved.is_file():
        msg = f"EEGLAB .fdt file not found: {resolved}"
        raise DataIngestionError(msg)
    size_bytes = resolved.stat().st_size
    if size_bytes == 0:
        msg = f"EEGLAB .fdt file is empty: {resolved}"
        raise DataIngestionError(msg)
    if size_bytes > max_file_bytes:
        msg = f"EEGLAB .fdt file ({size_bytes} bytes) exceeds max_raw_file_bytes ({max_file_bytes})"
        raise DataIngestionError(msg)
    return resolved


def _parse_strict_finite_float(raw: str, *, field_name: str, context: str) -> float:
    """Parse a finite float string rejecting bool words, empty strings, NaN, and Inf."""
    stripped = raw.strip()
    if not stripped or stripped.lower() in {"true", "false", "nan", "inf", "-inf", "n/a"}:
        msg = f"Invalid float value {raw!r} for {field_name} in {context}"
        raise DataIngestionError(msg)
    try:
        value = float(stripped)
    except ValueError as exc:
        msg = f"Invalid float value {raw!r} for {field_name} in {context}"
        raise DataIngestionError(msg) from exc
    if not math.isfinite(value):
        msg = f"Non-finite value {raw!r} for {field_name} in {context}"
        raise DataIngestionError(msg)
    return value


def _canonical_event_stem(label: str) -> str:
    """Extract stimulus stem from DENS events.tsv label (e.g. '12_Click' -> '12')."""
    stripped = label.strip()
    if "_" in stripped:
        return stripped.rsplit("_", 1)[0].strip()
    return stripped


def _canonical_beh_stem(stimulus_name: str) -> str:
    """Extract stimulus stem from DENS beh.tsv stimuliName (e.g. '12.mp4' -> '12')."""
    stripped = stimulus_name.strip()
    if "." in stripped:
        return stripped.rsplit(".", 1)[0].strip()
    return stripped


@dataclass(frozen=True, slots=True)
class DensAlignedTrial:
    """Single aligned DENS trial with 250 Hz sample onset and validated SAM ratings."""

    event_index: int
    label: str
    stimulus_stem: str
    onset_sample: int
    valence: float
    arousal: float
    dominance: float
    liking: float


@dataclass(frozen=True, slots=True)
class DensSubjectAlignment:
    """Aligned resting baseline bounds, valid trials, and dropped trial audit records."""

    bids_subject_id: str
    baseline_start_sample: int
    baseline_end_sample: int
    trials: tuple[DensAlignedTrial, ...]
    dropped_trials: tuple[DroppedTrialRecord, ...]


def _parse_beh_tsv(
    beh_path: Path,
    dataset_cfg: DatasetConfig,
) -> dict[str, tuple[float, float, float, float]]:
    """Parse DENS _beh.tsv into {stimulus_stem: (valence, arousal, dominance, liking)}."""
    ratings_by_stem: dict[str, tuple[float, float, float, float]] = {}
    try:
        with beh_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            col_map = {name.strip().lower(): name for name in (reader.fieldnames or [])}
            stim_col = col_map.get("stimuliname") or col_map.get("stimulus")
            val_col = col_map.get("valence")
            aro_col = col_map.get("arousal")
            dom_col = col_map.get("dominance")
            lik_col = col_map.get("liking")
            if not all((stim_col, val_col, aro_col, dom_col, lik_col)):
                msg = (
                    f"{beh_path} missing required columns "
                    "(stimuliName/stimulus, valence, arousal, dominance, liking)"
                )
                raise DataIngestionError(msg)

            for row_num, row in enumerate(reader, start=2):
                ctx = f"{beh_path}:{row_num}"
                raw_stim = row[str(stim_col)] or ""
                stem = _canonical_beh_stem(raw_stim)
                if not stem:
                    msg = f"Empty stimulus name in {ctx}"
                    raise DataIngestionError(msg)
                valence = _parse_strict_finite_float(
                    row[str(val_col)] or "", field_name="valence", context=ctx
                )
                arousal = _parse_strict_finite_float(
                    row[str(aro_col)] or "", field_name="arousal", context=ctx
                )
                dominance = _parse_strict_finite_float(
                    row[str(dom_col)] or "", field_name="dominance", context=ctx
                )
                liking = _parse_strict_finite_float(
                    row[str(lik_col)] or "", field_name="liking", context=ctx
                )
                for rname, rval, lo, hi in (
                    ("valence", valence, dataset_cfg.sam_min, dataset_cfg.sam_max),
                    ("arousal", arousal, dataset_cfg.sam_min, dataset_cfg.sam_max),
                    ("dominance", dominance, dataset_cfg.sam_min, dataset_cfg.sam_max),
                    ("liking", liking, 1.0, dataset_cfg.sam_max),
                ):
                    if not (lo <= rval <= hi):
                        msg = f"{rname}={rval} outside [{lo}, {hi}] in {ctx}"
                        raise DataIngestionError(msg)
                if stem in ratings_by_stem:
                    msg = f"Duplicate stimulus stem {stem!r} in {ctx}"
                    raise DataIngestionError(msg)
                ratings_by_stem[stem] = (valence, arousal, dominance, liking)
    except DataIngestionError:
        raise
    except (OSError, ValueError, KeyError) as exc:
        msg = f"Failed parsing DENS behavior file {beh_path}: {exc}"
        raise DataIngestionError(msg) from exc
    return ratings_by_stem


def parse_dens_subject_trials(
    *,
    bids_subject_id: str,
    events_path: Path,
    beh_path: Path,
    total_samples: int,
    dataset_cfg: DatasetConfig,
) -> DensSubjectAlignment:
    """Align 250 Hz sample-unit _events.tsv with _beh.tsv by canonical stimulus stem."""
    raw_sr = dataset_cfg.raw_sample_rate_hz or dataset_cfg.sample_rate_hz
    trial_raw_samples = dataset_cfg.trial_sec * raw_sr
    min_rest_samples = int(
        math.ceil((dataset_cfg.resting_baseline_min_sec or 0.0) * raw_sr)
    )
    ratings_by_stem = _parse_beh_tsv(beh_path, dataset_cfg)

    base_onset: int | None = None
    bend_onset: int | None = None
    stm_events: list[tuple[int, int, str]] = []

    try:
        with events_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            col_map = {name.strip().lower(): name for name in (reader.fieldnames or [])}
            onset_col = col_map.get("onset")
            type_col = col_map.get("trial_type")
            label_col = col_map.get("label") or col_map.get("value")
            if not onset_col or not type_col:
                msg = f"{events_path} missing required columns (onset, trial_type)"
                raise DataIngestionError(msg)

            for idx, row in enumerate(reader):
                ctx = f"{events_path}:{idx + 2}"
                onset_float = _parse_strict_finite_float(
                    row[onset_col] or "", field_name="onset", context=ctx
                )
                onset_sample = round(onset_float)
                if not (0 <= onset_sample < total_samples):
                    msg = (
                        f"Event onset {onset_sample} out of recording bounds "
                        f"[0, {total_samples}) in {ctx} (onsets must be in {raw_sr} Hz samples)"
                    )
                    raise DataIngestionError(msg)
                trial_type = (row[type_col] or "").strip().lower()
                label = (row[label_col] or "").strip() if label_col else ""
                if trial_type == "base" and base_onset is None:
                    base_onset = onset_sample
                elif trial_type == "bend" and bend_onset is None:
                    bend_onset = onset_sample
                elif trial_type == "stm":
                    stm_events.append((idx, onset_sample, label))
    except DataIngestionError:
        raise
    except (OSError, ValueError, KeyError) as exc:
        msg = f"Failed parsing DENS events file {events_path}: {exc}"
        raise DataIngestionError(msg) from exc

    if base_onset is None or bend_onset is None or bend_onset <= base_onset:
        msg = (
            f"Missing or invalid base/bend resting baseline markers in {events_path} "
            f"(base={base_onset}, bend={bend_onset})"
        )
        raise DataIngestionError(msg)
    rest_len = bend_onset - base_onset
    if rest_len < min_rest_samples:
        msg = (
            f"Resting baseline too short for {bids_subject_id}: "
            f"{rest_len} samples < {min_rest_samples} required"
        )
        raise DataIngestionError(msg)

    aligned: list[DensAlignedTrial] = []
    dropped: list[DroppedTrialRecord] = []
    seen_stems: set[str] = set()

    for event_index, onset_sample, label in stm_events:
        stem = _canonical_event_stem(label)
        if stem not in ratings_by_stem:
            dropped.append(
                DroppedTrialRecord(
                    bids_subject_id=bids_subject_id,
                    event_index=event_index,
                    label=label,
                    reason="missing_beh_rating",
                )
            )
            continue
        if stem in seen_stems:
            dropped.append(
                DroppedTrialRecord(
                    bids_subject_id=bids_subject_id,
                    event_index=event_index,
                    label=label,
                    reason="duplicate_stimulus",
                )
            )
            continue
        if onset_sample + trial_raw_samples > total_samples:
            dropped.append(
                DroppedTrialRecord(
                    bids_subject_id=bids_subject_id,
                    event_index=event_index,
                    label=label,
                    reason="truncated_trial",
                )
            )
            continue
        seen_stems.add(stem)
        valence, arousal, dominance, liking = ratings_by_stem[stem]
        aligned.append(
            DensAlignedTrial(
                event_index=event_index,
                label=label,
                stimulus_stem=stem,
                onset_sample=onset_sample,
                valence=valence,
                arousal=arousal,
                dominance=dominance,
                liking=liking,
            )
        )

    _validate_subject_trial_count(len(aligned), bids_subject_id, dataset_cfg)
    return DensSubjectAlignment(
        bids_subject_id=bids_subject_id,
        baseline_start_sample=base_onset,
        baseline_end_sample=bend_onset,
        trials=tuple(aligned),
        dropped_trials=tuple(dropped),
    )


def _validate_subject_trial_count(
    n_trials: int,
    bids_subject_id: str,
    dataset_cfg: DatasetConfig,
) -> None:
    if dataset_cfg.allow_variable_trials_per_subject:
        min_t = dataset_cfg.min_trials_per_subject or 1
        max_t = dataset_cfg.max_trials_per_subject or dataset_cfg.expected_trials_per_subject
        if not (min_t <= n_trials <= max_t):
            msg = (
                f"Subject {bids_subject_id} has {n_trials} aligned valid trials; "
                f"expected within [{min_t}, {max_t}]"
            )
            raise DataIngestionError(msg)
    elif n_trials != dataset_cfg.expected_trials_per_subject:
        msg = (
            f"Subject {bids_subject_id} has {n_trials} aligned valid trials; "
            f"expected {dataset_cfg.expected_trials_per_subject}"
        )
        raise DataIngestionError(msg)


def _read_synthetic_set_header(
    set_path: Path,
    *,
    max_file_bytes: int | None = None,
) -> dict[str, Any] | None:
    """Return parsed JSON header if set_path is a SAMAV pure-NumPy synthetic .set sidecar."""
    try:
        with set_path.open("r", encoding="utf-8", errors="ignore") as handle:
            head = handle.read(8192)
        if not any(fmt in head for fmt in _SUPPORTED_SYNTHETIC_SET_FORMATS):
            return None
        if max_file_bytes is not None and set_path.stat().st_size > max_file_bytes:
            return None
        payload = json.loads(set_path.read_text(encoding="utf-8"))
        if isinstance(payload, dict) and payload.get("format") in _SUPPORTED_SYNTHETIC_SET_FORMATS:
            return payload
    except (OSError, json.JSONDecodeError):
        return None
    return None


def _probe_recording_num_samples(
    set_path: Path,
    fdt_path: Path,
    dataset_cfg: DatasetConfig,
) -> int:
    """Determine raw sample count without loading full .fdt signal buffer into memory."""
    synth_header = _read_synthetic_set_header(set_path, max_file_bytes=dataset_cfg.max_raw_file_bytes)
    if synth_header is not None:
        datfile = str(synth_header.get("datfile", ""))
        _validate_set_datfile_reference(
            set_path,
            datfile,
            max_file_bytes=dataset_cfg.max_raw_file_bytes,
        )
        pnts = synth_header.get("pnts")
        if not isinstance(pnts, int) or isinstance(pnts, bool) or pnts <= 0:
            msg = f"Invalid pnts in synthetic .set header: {set_path}"
            raise DataIngestionError(msg)
        return pnts

    try:
        import mne
    except ImportError as exc:
        msg = (
            "Real DENS EEGLAB .set/.fdt ingestion requires the optional 'biosignal' group "
            "(mne, scipy). Install with: uv sync --group biosignal"
        )
        raise DataIngestionError(msg) from exc

    raw = mne.io.read_raw_eeglab(str(set_path), preload=False, verbose="ERROR")
    n_times = int(raw.n_times)
    del raw
    if fdt_path.stat().st_size <= 0:
        msg = f"EEGLAB .fdt file is empty: {fdt_path}"
        raise DataIngestionError(msg)
    return n_times


def _load_real_eeglab_recording(
    set_path: Path,
    *,
    required_channels: tuple[str, ...],
    expected_sfreq: float,
) -> tuple[NDArray[np.float64], tuple[str, ...]]:
    """Lazy-import MNE, pick required channels before loading, and return data in uV."""
    try:
        import mne
    except ImportError as exc:
        msg = (
            "Real DENS EEGLAB .set/.fdt ingestion requires the optional 'biosignal' group "
            "(mne, scipy). Install with: uv sync --group biosignal"
        )
        raise DataIngestionError(msg) from exc

    raw = mne.io.read_raw_eeglab(str(set_path), preload=False, verbose="ERROR")
    if abs(float(raw.info["sfreq"]) - expected_sfreq) > 1e-3:
        actual = float(raw.info["sfreq"])
        del raw
        msg = f"{set_path} sampling rate {actual} Hz != expected {expected_sfreq} Hz"
        raise DataIngestionError(msg)

    available = set(raw.ch_names)
    missing = [ch for ch in required_channels if ch not in available]
    if missing:
        del raw
        msg = f"{set_path} missing required channels: {missing[:10]}"
        raise DataIngestionError(msg)

    # Drop unused auxiliary channels (EMG, EMG_2, etc.) before reading .fdt into RAM.
    raw.pick(list(required_channels))
    raw.load_data()
    ch_names = tuple(str(name) for name in raw.ch_names)
    data = raw.get_data()
    del raw
    data = data.astype(np.float64, copy=False)
    np.multiply(data, 1e6, out=data)
    return data, ch_names


def _require_positive_strict_int(value: Any, *, field_name: str, context: Path) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        msg = f"Invalid {field_name} in synthetic .set header: {context}"
        raise DataIngestionError(msg)
    return value


def _load_synthetic_fdt_recording(
    set_path: Path,
    header: dict[str, Any],
    *,
    max_file_bytes: int,
    expected_sfreq: float,
) -> tuple[NDArray[np.float32], tuple[str, ...]]:
    """Pure-NumPy loader for SAMAV synthetic .set/.fdt recordings (already in float32 uV)."""
    datfile = header.get("datfile", "")
    if not isinstance(datfile, str):
        msg = f"Invalid datfile in synthetic .set header: {set_path}"
        raise DataIngestionError(msg)
    fdt_path = _validate_set_datfile_reference(set_path, datfile, max_file_bytes=max_file_bytes)
    raw_srate = header.get("srate")
    if (
        isinstance(raw_srate, bool)
        or not isinstance(raw_srate, (int, float))
        or not math.isfinite(float(raw_srate))
    ):
        msg = f"Invalid srate in synthetic .set header: {set_path}"
        raise DataIngestionError(msg)
    srate = float(raw_srate)
    if abs(srate - expected_sfreq) > 1e-3:
        msg = f"{set_path} sampling rate {srate} Hz != expected {expected_sfreq} Hz"
        raise DataIngestionError(msg)
    nbchan = _require_positive_strict_int(header.get("nbchan"), field_name="nbchan", context=set_path)
    pnts = _require_positive_strict_int(header.get("pnts"), field_name="pnts", context=set_path)
    chanlocs = header.get("chanlocs")
    if not isinstance(chanlocs, list):
        msg = f"Invalid chanlocs in synthetic .set header: {set_path}"
        raise DataIngestionError(msg)
    parsed_names: list[str] = []
    for item in chanlocs:
        if not isinstance(item, dict) or not isinstance(item.get("labels"), str) or not item["labels"]:
            msg = f"Malformed chanlocs entry in synthetic .set header: {set_path}"
            raise DataIngestionError(msg)
        parsed_names.append(item["labels"])
    ch_names = tuple(parsed_names)
    if len(ch_names) != nbchan:
        msg = f"{set_path} chanlocs length ({len(ch_names)}) != nbchan ({nbchan})"
        raise DataIngestionError(msg)

    raw_arr = np.fromfile(fdt_path, dtype="<f4")
    if raw_arr.size != nbchan * pnts:
        msg = f"{fdt_path} size ({raw_arr.size}) != nbchan*pnts ({nbchan * pnts})"
        raise DataIngestionError(msg)
    return np.asarray(raw_arr.reshape((nbchan, pnts)), dtype=np.float32), ch_names


def _extract_car_target_channels(
    data: NDArray[_FloatT],
    ch_names: tuple[str, ...],
    *,
    set_path: Path,
    required_channels: tuple[str, ...],
    target_raw_names: tuple[str, ...],
    apply_eeg_car: bool,
    dtype: type[_FloatT],
) -> NDArray[_FloatT]:
    """Validate channels, optionally apply in-place E1..E129 CAR, and extract target order."""
    name_to_idx = {name: idx for idx, name in enumerate(ch_names)}
    missing = [ch for ch in required_channels if ch not in name_to_idx]
    if missing:
        msg = f"{set_path} missing required channels: {missing[:10]}"
        raise DataIngestionError(msg)
    egi_indices = [name_to_idx[name] for name in _EGI_129_NAMES]
    target_indices = [name_to_idx[name] for name in target_raw_names]
    if apply_eeg_car:
        n_egi = len(_EGI_129_NAMES)
        if egi_indices == list(range(n_egi)):
            eeg_129 = data[:n_egi, :]
            eeg_129 -= np.mean(eeg_129, axis=0, keepdims=True, dtype=dtype)
        else:
            eeg_copy = data[egi_indices, :]
            eeg_copy -= np.mean(eeg_copy, axis=0, keepdims=True, dtype=dtype)
            data[egi_indices, :] = eeg_copy
            del eeg_copy
    return np.ascontiguousarray(data[target_indices, :], dtype=dtype)


def _condition_and_resample_real(
    signals: NDArray[np.float64],
    *,
    raw_sr: int,
    out_sr: int,
    highpass_hz: float | None,
) -> NDArray[np.float32]:
    """Apply continuous-recording zero-phase Butterworth high-pass and polyphase resampling."""
    try:
        from scipy.signal import butter, resample_poly, sosfiltfilt
    except ImportError as exc:
        msg = (
            "Real DENS signal conditioning requires scipy (biosignal group). "
            "Install with: uv sync --group biosignal"
        )
        raise DataIngestionError(msg) from exc

    conditioned = signals
    if highpass_hz is not None:
        sos = butter(2, highpass_hz, btype="highpass", fs=raw_sr, output="sos")
        conditioned = sosfiltfilt(sos, signals, axis=-1)

    if out_sr == raw_sr:
        return np.asarray(conditioned, dtype=np.float32)
    divisor = math.gcd(out_sr, raw_sr)
    up = out_sr // divisor
    down = raw_sr // divisor
    resampled = resample_poly(conditioned, up=up, down=down, axis=-1)
    return np.asarray(resampled, dtype=np.float32)


def _condition_and_resample_synthetic(
    signals: NDArray[np.float32],
    *,
    raw_sr: int,
    out_sr: int,
) -> NDArray[np.float32]:
    """Pure-NumPy float32 continuous DC detrend + band-limited rfft/irfft resampling."""
    detrended = signals - np.mean(signals, axis=-1, keepdims=True, dtype=np.float32)
    n_raw = detrended.shape[-1]
    if out_sr == raw_sr:
        return np.asarray(detrended, dtype=np.float32)
    n_out = round(n_raw * out_sr / raw_sr)
    # Pad to a smooth multiple of 6250 when divisible by raw_sr to avoid slow prime FFT sizes.
    n_fft = n_raw
    n_out_fft = n_out
    if raw_sr == 250 and out_sr == 128:
        cand = ((n_raw + 6249) // 6250) * 6250
        if (cand * out_sr) % raw_sr == 0:
            n_fft = cand
            n_out_fft = (cand * out_sr) // raw_sr
    spec = np.fft.rfft(detrended, n=n_fft, axis=-1)
    out_bins = n_out_fft // 2 + 1
    if spec.shape[-1] >= out_bins:
        out_spec = spec[:, :out_bins]
    else:
        out_spec = np.zeros((detrended.shape[0], out_bins), dtype=spec.dtype)
        out_spec[:, : spec.shape[-1]] = spec
    resampled = np.fft.irfft(out_spec, n=n_out_fft, axis=-1)[:, :n_out] * np.float32(
        float(n_out_fft) / float(n_fft)
    )
    return np.asarray(resampled, dtype=np.float32)


def _graphql_list_files(
    opener: urllib.request.OpenerDirector,
    *,
    dataset_id: str,
    tag: str,
    tree: str | None,
    timeout_seconds: int,
) -> list[dict[str, Any]]:
    """Query OpenNeuro GraphQL snapshot file listing for root or nested directory tree."""
    if tree is None:
        query = {
            "query": (
                "query($id: ID!, $tag: String!) { "
                "snapshot(datasetId: $id, tag: $tag) { "
                "files { id filename size directory urls } } }"
            ),
            "variables": {"id": dataset_id, "tag": tag},
        }
    else:
        query = {
            "query": (
                "query($id: ID!, $tag: String!, $tree: String) { "
                "snapshot(datasetId: $id, tag: $tag) { "
                "files(tree: $tree) { id filename size directory urls } } }"
            ),
            "variables": {"id": dataset_id, "tag": tag, "tree": tree},
        }
    req = urllib.request.Request(
        OPENNEURO_GRAPHQL_URL,
        data=json.dumps(query).encode("utf-8"),
        headers={"Content-Type": "application/json", "User-Agent": "samav-dens-adapter/1.0"},
    )
    try:
        with opener.open(req, timeout=timeout_seconds) as resp:
            raw_bytes = resp.read(_MAX_GRAPHQL_RESPONSE_BYTES + 1)
            if len(raw_bytes) > _MAX_GRAPHQL_RESPONSE_BYTES:
                msg = (
                    f"OpenNeuro GraphQL response for {dataset_id}@{tag} exceeded "
                    f"{_MAX_GRAPHQL_RESPONSE_BYTES} bytes"
                )
                raise DataIngestionError(msg)
            payload = json.loads(raw_bytes.decode("utf-8"))
    except DataIngestionError:
        raise
    except (urllib.error.URLError, OSError, json.JSONDecodeError, ValueError) as exc:
        msg = (
            f"OpenNeuro GraphQL query failed for {dataset_id}@{tag}: {exc}. "
            "Use --source <local_bids_dir> if OpenNeuro is unreachable."
        )
        raise DataIngestionError(msg) from exc

    if not isinstance(payload, dict) or payload.get("errors"):
        msg = f"OpenNeuro GraphQL returned errors for {dataset_id}@{tag}: {payload.get('errors')}"
        raise DataIngestionError(msg)
    snapshot = (payload.get("data") or {}).get("snapshot")
    if not isinstance(snapshot, dict) or not isinstance(snapshot.get("files"), list):
        msg = f"Unexpected OpenNeuro GraphQL snapshot schema for {dataset_id}@{tag}"
        raise DataIngestionError(msg)
    return list(snapshot["files"])


def _safe_rel_entry_name(name: str) -> str:
    if not name or "\x00" in name or "/" in name or "\\" in name or name in {".", ".."}:
        msg = f"Unsafe OpenNeuro filename entry: {name!r}"
        raise DataIngestionError(msg)
    return name


def fetch_openneuro_snapshot(
    dest_dir: Path,
    dataset_cfg: DatasetConfig,
    *,
    opener: urllib.request.OpenerDirector | None = None,
) -> dict[str, str]:
    """Fetch pinned OpenNeuro BIDS snapshot files over allowlisted HTTPS with caps."""
    dataset_id = dataset_cfg.openneuro_dataset_id
    if not dataset_id:
        msg = "DatasetConfig.openneuro_dataset_id is required for --fetch-openneuro"
        raise DataIngestionError(msg)

    _validate_https_download_url(
        OPENNEURO_GRAPHQL_URL,
        dataset_cfg.allowed_download_hosts,
        label="DENS",
    )
    active_opener = (
        opener
        if opener is not None
        else urllib.request.build_opener(
            _AllowlistedRedirectHandler(dataset_cfg.allowed_download_hosts, label="DENS")
        )
    )

    dest_dir.mkdir(parents=True, exist_ok=True)
    existing_hashes: dict[str, str] = {}
    prov_path = dest_dir / "provenance.json"
    if prov_path.is_file() and not prov_path.is_symlink():
        try:
            existing_manifest = ProvenanceManifest.model_validate_json(
                prov_path.read_text(encoding="utf-8")
            )
            existing_hashes = dict(existing_manifest.files)
        except (OSError, ValueError):
            existing_hashes = {}

    excluded_set = set(dataset_cfg.excluded_subjects)
    queue: list[tuple[str | None, PurePosixPath, int]] = [(None, PurePosixPath(""), 0)]
    planned_files: list[tuple[str, int, str]] = []
    seen_rel_paths: set[str] = set()
    total_bytes = 0

    while queue:
        tree_id, rel_dir, depth = queue.pop(0)
        if depth > _MAX_TREE_DEPTH:
            msg = f"OpenNeuro directory tree exceeded max depth {_MAX_TREE_DEPTH}"
            raise DataIngestionError(msg)
        entries = _graphql_list_files(
            active_opener,
            dataset_id=dataset_id,
            tag=dataset_cfg.version,
            tree=tree_id,
            timeout_seconds=dataset_cfg.download_timeout_seconds,
        )
        for entry in entries:
            fname = _safe_rel_entry_name(str(entry.get("filename", "")))
            is_dir = bool(entry.get("directory", False))
            if depth == 0:
                if is_dir:
                    if not _BIDS_SUB_REGEX.fullmatch(fname) or fname in excluded_set:
                        continue
                elif fname not in _ROOT_METADATA_FILES:
                    continue
            if depth == 1 and is_dir and fname.lower() not in {"eeg", "beh"}:
                continue

            entry_rel = rel_dir / fname
            if is_dir:
                child_tree = entry.get("id")
                if not isinstance(child_tree, str) or not child_tree:
                    msg = f"Missing tree id for OpenNeuro directory {entry_rel.as_posix()}"
                    raise DataIngestionError(msg)
                queue.append((child_tree, entry_rel, depth + 1))
                continue

            raw_size = entry.get("size")
            if raw_size is None:
                size_val = 0
            elif isinstance(raw_size, bool) or not isinstance(raw_size, int) or raw_size < 0:
                msg = (
                    f"Invalid file size {raw_size!r} returned for OpenNeuro file "
                    f"{entry_rel.as_posix()}"
                )
                raise DataIngestionError(msg)
            else:
                size_val = raw_size
            if size_val > dataset_cfg.max_raw_file_bytes:
                msg = (
                    f"OpenNeuro file {entry_rel.as_posix()} size ({size_val}) exceeds "
                    f"max_raw_file_bytes ({dataset_cfg.max_raw_file_bytes})"
                )
                raise DataIngestionError(msg)
            rel_posix = entry_rel.as_posix()
            if rel_posix in seen_rel_paths:
                msg = f"Duplicate OpenNeuro file entry returned for {rel_posix}"
                raise DataIngestionError(msg)
            seen_rel_paths.add(rel_posix)
            total_bytes += size_val
            if total_bytes > dataset_cfg.max_raw_total_bytes:
                msg = (
                    f"OpenNeuro snapshot total size ({total_bytes}) exceeds "
                    f"max_raw_total_bytes ({dataset_cfg.max_raw_total_bytes})"
                )
                raise DataIngestionError(msg)

            urls = entry.get("urls") or []
            if not isinstance(urls, list) or not urls:
                msg = f"No download URL returned for OpenNeuro file {rel_posix}"
                raise DataIngestionError(msg)
            download_url = _validate_https_download_url(
                str(urls[0]),
                dataset_cfg.allowed_download_hosts,
                label="DENS",
            )
            planned_files.append((rel_posix, size_val, download_url))
            if len(planned_files) > dataset_cfg.max_raw_files:
                msg = (
                    f"OpenNeuro file count exceeded max_raw_files ({dataset_cfg.max_raw_files})"
                )
                raise DataIngestionError(msg)

    downloaded_hashes: dict[str, str] = {}
    bytes_downloaded_total = 0
    for rel_posix, expected_size, download_url in sorted(planned_files):
        target = dest_dir / rel_posix
        _assert_confined_non_symlink(target, dest_dir, label=rel_posix)
        if target.is_file() and (expected_size <= 0 or target.stat().st_size == expected_size):
            local_sha = compute_sha256(target)
            recorded_sha = existing_hashes.get(rel_posix)
            if recorded_sha is None or recorded_sha == local_sha:
                downloaded_hashes[rel_posix] = local_sha
                bytes_downloaded_total += target.stat().st_size
                continue

        target.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = target.with_name(f"{target.name}.part")
        written = 0
        req = urllib.request.Request(
            download_url,
            headers={"User-Agent": "samav-dens-adapter/1.0"},
        )
        try:
            response: BinaryIO
            with active_opener.open(req, timeout=dataset_cfg.download_timeout_seconds) as response:
                with tmp_path.open("wb") as out:
                    while chunk := response.read(_STREAM_CHUNK_BYTES):
                        written += len(chunk)
                        if written > dataset_cfg.max_raw_file_bytes:
                            msg = f"Download exceeded max_raw_file_bytes for {rel_posix}"
                            raise DataIngestionError(msg)
                        if bytes_downloaded_total + written > dataset_cfg.max_raw_total_bytes:
                            msg = "Download exceeded max_raw_total_bytes"
                            raise DataIngestionError(msg)
                        out.write(chunk)
            os.replace(tmp_path, target)
        except DataIngestionError:
            if tmp_path.exists():
                tmp_path.unlink()
            raise
        except (urllib.error.URLError, OSError, ValueError) as exc:
            if tmp_path.exists():
                tmp_path.unlink()
            msg = f"Failed downloading OpenNeuro file {rel_posix}: {exc}"
            raise DataIngestionError(msg) from exc

        bytes_downloaded_total += written
        downloaded_hashes[rel_posix] = compute_sha256(target)

    return downloaded_hashes


@dataclass(frozen=True, slots=True)
class _SubjectPaths:
    bids_subject_id: str
    set_path: Path
    fdt_path: Path
    events_path: Path
    beh_path: Path


class DensAdapter:
    """DENS (ds003751) adapter implementing SAMAV's DatasetAdapter protocol."""

    def __init__(
        self,
        raw_dir: Path,
        dataset_cfg: DatasetConfig,
        *,
        source_type: SourceType = "local_bids",
        storage_port: ObjectStoragePort | None = None,
        kms_key_arn: str | None = None,
        aws_region: str | None = None,
        opener: urllib.request.OpenerDirector | None = None,
        clock: Callable[[], str] | None = None,
        expected_synthetic_subjects: int | None = None,
    ) -> None:
        self._raw_dir = raw_dir
        self._source_dir = raw_dir
        self._cfg = dataset_cfg
        self._source_type = source_type
        self._storage_port = storage_port
        self._kms_key_arn = kms_key_arn
        self._aws_region = aws_region
        self._opener = opener
        self._clock = clock or _utc_now_iso
        self._expected_synthetic_subjects = expected_synthetic_subjects
        self._subject_paths_by_sid: dict[str, _SubjectPaths] = {}
        self._alignment_by_sid: dict[str, DensSubjectAlignment] = {}
        self._stimulus_id_map: dict[str, int] = {}
        self._runtime_dropped_trials: list[DroppedTrialRecord] = []

    @property
    def runtime_dropped_trials(self) -> tuple[DroppedTrialRecord, ...]:
        """Return any additional trials dropped during 128 Hz bounds re-check."""
        return tuple(self._runtime_dropped_trials)

    @property
    def aligned_trial_count(self) -> int:
        """Return total number of aligned valid trials indexed by onboard()."""
        return sum(len(alignment.trials) for alignment in self._alignment_by_sid.values())

    def channel_metadata(self) -> ChannelMetadata:
        """Return ordered canonical DENS channel metadata (32 EEG + 1 ECG as 'ppg')."""
        return ChannelMetadata(
            names=tuple(ch.name for ch in self._cfg.channels),
            modalities=tuple(ch.modality for ch in self._cfg.channels),
            sample_rate_hz=self._cfg.sample_rate_hz,
            baseline_end_sample=self._cfg.baseline_sec * self._cfg.sample_rate_hz,
        )

    def _channel_map(self) -> dict[str, str]:
        return {ch.raw_name or ch.name: ch.name for ch in self._cfg.channels}

    def _validate_retained_subject_count(self, count: int, location: str) -> None:
        if self._source_type == "synthetic":
            if not (self._cfg.min_synthetic_subjects <= count <= self._cfg.max_synthetic_subjects):
                msg = (
                    f"Synthetic DENS subject count {count} outside "
                    f"[{self._cfg.min_synthetic_subjects}, {self._cfg.max_synthetic_subjects}]"
                )
                raise DataIngestionError(msg)
        elif count != self._cfg.expected_subjects:
            msg = (
                f"Expected {self._cfg.expected_subjects} rated DENS subjects in {location}, "
                f"found {count}"
            )
            raise DataIngestionError(msg)

    def _discover_bids_subjects(
        self,
        root_dir: Path,
    ) -> tuple[list[_SubjectPaths], dict[str, str]]:
        """Discover BIDS sub-* directories, apply QA exclusions, and verify required files."""
        _assert_confined_non_symlink(root_dir, root_dir, label="raw_dir")
        if not root_dir.is_dir():
            msg = f"DENS BIDS directory not found: {root_dir}"
            raise DataIngestionError(msg)

        configured_excluded = set(self._cfg.excluded_subjects)
        excluded_subjects: dict[str, str] = {}
        retained: list[_SubjectPaths] = []

        sub_dirs = sorted(
            entry
            for entry in root_dir.iterdir()
            if _BIDS_SUB_REGEX.fullmatch(entry.name)
        )
        for sub_dir in sub_dirs:
            _assert_confined_non_symlink(sub_dir, root_dir, label=sub_dir.name)
            if not sub_dir.is_dir():
                continue
            bids_id = sub_dir.name
            if bids_id in configured_excluded:
                excluded_subjects[bids_id] = "configured_exclusion"
                continue

            beh_dir = sub_dir / "beh"
            if beh_dir.is_symlink():
                msg = f"Refusing symlink beh/ directory: {beh_dir}"
                raise DataIngestionError(msg)
            beh_path = _find_bids_file_ci(beh_dir, "_beh.tsv")
            if beh_path is None:
                excluded_subjects[bids_id] = "missing_beh_ratings"
                continue

            eeg_dir = sub_dir / "eeg"
            if eeg_dir.is_symlink():
                msg = f"Refusing symlink eeg/ directory: {eeg_dir}"
                raise DataIngestionError(msg)
            set_path = _find_bids_file_ci(eeg_dir, "_eeg.set")
            fdt_path = _find_bids_file_ci(eeg_dir, "_eeg.fdt")
            events_path = _find_bids_file_ci(eeg_dir, "_events.tsv")
            if set_path is None or fdt_path is None or events_path is None:
                msg = (
                    f"Subject {bids_id} missing required eeg files "
                    f"(set={set_path is not None}, fdt={fdt_path is not None}, "
                    f"events={events_path is not None})"
                )
                raise DataIngestionError(msg)

            for fpath in (set_path, fdt_path, events_path, beh_path):
                _assert_confined_non_symlink(fpath, root_dir, label=fpath.name)
                if fpath.stat().st_size > self._cfg.max_raw_file_bytes:
                    msg = (
                        f"Raw BIDS file {fpath} exceeds max_raw_file_bytes "
                        f"({self._cfg.max_raw_file_bytes})"
                    )
                    raise DataIngestionError(msg)

            retained.append(
                _SubjectPaths(
                    bids_subject_id=bids_id,
                    set_path=set_path,
                    fdt_path=fdt_path,
                    events_path=events_path,
                    beh_path=beh_path,
                )
            )
        return retained, excluded_subjects

    def _onboard_dry_run_without_dir(
        self,
        s3_uri: str | None,
    ) -> ProvenanceManifest:
        """Build a non-mutating ProvenanceManifest preview for synthetic/openneuro dry-runs."""
        if self._source_type == "openneuro":
            if not self._cfg.openneuro_dataset_id:
                msg = "DatasetConfig.openneuro_dataset_id is required for --fetch-openneuro"
                raise DataIngestionError(msg)
            _validate_https_download_url(
                OPENNEURO_GRAPHQL_URL,
                self._cfg.allowed_download_hosts,
                label="DENS",
            )
            expected_count = self._cfg.expected_subjects
            source_label = f"{self._cfg.openneuro_dataset_id}@{self._cfg.version}"
        else:
            expected_count = (
                self._expected_synthetic_subjects
                if self._expected_synthetic_subjects is not None
                else self._cfg.min_synthetic_subjects
            )
            self._validate_retained_subject_count(expected_count, str(self._raw_dir))
            source_label = self._raw_dir.name

        return ProvenanceManifest(
            dataset=self._cfg.name,
            version=self._cfg.version,
            onboarded_at_utc=self._clock(),
            source_type=self._source_type,
            source_label=source_label,
            stimulus_mapping_mode="bids_events_beh",
            file_count=expected_count,
            files={},
            s3_uri=s3_uri,
            snapshot_tag=self._cfg.version,
            license=self._cfg.license,
            cardiac_source=self._cfg.cardiac_source,
            channel_map=self._channel_map(),
            excluded_subjects={
                sid: "configured_exclusion" for sid in self._cfg.excluded_subjects
            }
            if self._source_type == "openneuro"
            else {},
        )

    def onboard(
        self,
        source_path: Path | None,
        s3_uri: str | None,
        *,
        dry_run: bool = False,
    ) -> ProvenanceManifest:
        """Validate/fetch DENS BIDS files, write provenance.json, and optionally sync to S3."""
        if dry_run and (
            self._source_type == "openneuro"
            or (self._source_type == "synthetic" and source_path is None)
        ):
            return self._onboard_dry_run_without_dir(s3_uri)

        if source_path is not None:
            if not source_path.is_dir() or source_path.is_symlink():
                msg = f"Invalid DENS local BIDS directory: {source_path}"
                raise DataIngestionError(msg)
            self._source_dir = source_path
            source_label = source_path.name
        elif self._source_type == "openneuro":
            self._source_dir = self._raw_dir
            fetch_openneuro_snapshot(self._raw_dir, self._cfg, opener=self._opener)
            source_label = f"{self._cfg.openneuro_dataset_id}@{self._cfg.version}"
        else:
            self._source_dir = self._raw_dir
            source_label = self._raw_dir.name

        retained_paths, excluded_subjects = self._discover_bids_subjects(self._source_dir)
        self._validate_retained_subject_count(len(retained_paths), str(self._source_dir))

        self._subject_paths_by_sid.clear()
        self._alignment_by_sid.clear()
        self._runtime_dropped_trials.clear()
        all_dropped: list[DroppedTrialRecord] = []
        subject_id_map: dict[str, str] = {}
        unique_stems: set[str] = set()
        raw_files_to_hash: list[Path] = []
        total_bytes = 0

        for meta_name in sorted(_ROOT_METADATA_FILES):
            meta_file = self._source_dir / meta_name
            if meta_file.is_file() and not meta_file.is_symlink():
                meta_size = meta_file.stat().st_size
                if meta_size > self._cfg.max_raw_file_bytes:
                    msg = (
                        f"Root metadata file {meta_file} ({meta_size} bytes) exceeds "
                        f"max_raw_file_bytes ({self._cfg.max_raw_file_bytes})"
                    )
                    raise DataIngestionError(msg)
                raw_files_to_hash.append(meta_file)
                total_bytes += meta_size

        for idx, sp in enumerate(retained_paths, start=1):
            canonical_sid = f"s{idx:02d}"
            subject_id_map[canonical_sid] = sp.bids_subject_id
            total_samples = _probe_recording_num_samples(sp.set_path, sp.fdt_path, self._cfg)
            alignment = parse_dens_subject_trials(
                bids_subject_id=sp.bids_subject_id,
                events_path=sp.events_path,
                beh_path=sp.beh_path,
                total_samples=total_samples,
                dataset_cfg=self._cfg,
            )
            self._subject_paths_by_sid[canonical_sid] = sp
            self._alignment_by_sid[canonical_sid] = alignment
            all_dropped.extend(alignment.dropped_trials)
            for trial in alignment.trials:
                unique_stems.add(trial.stimulus_stem)
            for fpath in (sp.set_path, sp.fdt_path, sp.events_path, sp.beh_path):
                raw_files_to_hash.append(fpath)
                total_bytes += fpath.stat().st_size

        if len(raw_files_to_hash) > self._cfg.max_raw_files:
            msg = (
                f"BIDS raw file count ({len(raw_files_to_hash)}) exceeds "
                f"max_raw_files ({self._cfg.max_raw_files})"
            )
            raise DataIngestionError(msg)
        if total_bytes > self._cfg.max_raw_total_bytes:
            msg = (
                f"BIDS raw total size ({total_bytes}) exceeds "
                f"max_raw_total_bytes ({self._cfg.max_raw_total_bytes})"
            )
            raise DataIngestionError(msg)

        stimulus_id_map = {
            stem: idx for idx, stem in enumerate(sorted(unique_stems), start=1)
        }
        self._stimulus_id_map = stimulus_id_map

        files_map: dict[str, str] = {}
        if not dry_run:
            root_resolved = self._source_dir.resolve()
            for fpath in sorted(raw_files_to_hash):
                rel = fpath.resolve().relative_to(root_resolved).as_posix()
                files_map[rel] = compute_sha256(fpath)

        manifest = ProvenanceManifest(
            dataset=self._cfg.name,
            version=self._cfg.version,
            onboarded_at_utc=self._clock(),
            source_type=self._source_type,
            source_label=source_label,
            stimulus_mapping_mode="bids_events_beh",
            file_count=max(2, len(files_map) if files_map else len(raw_files_to_hash)),
            files=dict(sorted(files_map.items())),
            s3_uri=s3_uri,
            snapshot_tag=self._cfg.version,
            license=self._cfg.license,
            cardiac_source=self._cfg.cardiac_source,
            channel_map=self._channel_map(),
            excluded_subjects=dict(sorted(excluded_subjects.items())),
            dropped_trials=tuple(all_dropped),
            subject_id_map=dict(sorted(subject_id_map.items())),
            stimulus_id_map=dict(sorted(stimulus_id_map.items())),
        )

        provenance_path = self._raw_dir / "provenance.json"
        if not dry_run:
            write_json_atomic(provenance_path, manifest.model_dump(mode="json"))
        if s3_uri is not None and not dry_run:
            self._sync_to_s3(s3_uri, manifest, provenance_path)
        return manifest

    def _sync_to_s3(
        self,
        s3_uri: str,
        manifest: ProvenanceManifest,
        provenance_path: Path,
    ) -> None:
        if self._storage_port is None or not self._kms_key_arn or not self._aws_region:
            msg = "S3 sync requires storage_port, kms_key_arn, and aws_region"
            raise DataIngestionError(msg)

        bucket, prefix = _parse_s3_uri(s3_uri)
        files_to_sync: list[tuple[str, str, Path]] = [
            (rel_posix, local_sha, self._source_dir / rel_posix)
            for rel_posix, local_sha in sorted(manifest.files.items())
        ]
        files_to_sync.append(("provenance.json", compute_sha256(provenance_path), provenance_path))

        for rel_posix, local_sha, local_file in sorted(files_to_sync, key=lambda item: item[0]):
            key = f"{prefix}/{rel_posix}" if prefix else rel_posix
            try:
                remote_sha = self._storage_port.head_object_sha256(
                    bucket,
                    key,
                    region=self._aws_region,
                )
                if remote_sha == local_sha:
                    continue
                self._storage_port.upload_object_kms(
                    S3ObjectUploadRequest(
                        bucket=bucket,
                        key=key,
                        kms_key_arn=self._kms_key_arn,
                        local_path=local_file,
                        sha256=local_sha,
                        region=self._aws_region,
                        max_bytes=self._cfg.max_raw_total_bytes,
                    )
                )
            except CloudInfraError as exc:
                msg = f"Idempotent S3 sync failed for {rel_posix}: {exc}"
                raise DataIngestionError(msg) from exc

    def load_subject(self, subject_id: str) -> SubjectRecord:
        """Load, CAR-reference E1..E129, high-pass, resample 250->128 Hz, and slice trials."""
        sp = self._subject_paths_by_sid.get(subject_id)
        alignment = self._alignment_by_sid.get(subject_id)
        if sp is None or alignment is None:
            msg = f"Subject {subject_id!r} not indexed; call onboard() first"
            raise DataIngestionError(msg)

        raw_sr = self._cfg.raw_sample_rate_hz or self._cfg.sample_rate_hz
        out_sr = self._cfg.sample_rate_hz
        target_raw_names = tuple(ch.raw_name or ch.name for ch in self._cfg.channels)
        required_channels = tuple(dict.fromkeys([*_EGI_129_NAMES, *target_raw_names]))

        synth_header = _read_synthetic_set_header(
            sp.set_path,
            max_file_bytes=self._cfg.max_raw_file_bytes,
        )
        if self._source_type == "synthetic" or synth_header is not None:
            if synth_header is None:
                msg = f"Synthetic DENS run expects synthetic .set sidecar: {sp.set_path}"
                raise DataIngestionError(msg)
            data_f32, ch_names = _load_synthetic_fdt_recording(
                sp.set_path,
                synth_header,
                max_file_bytes=self._cfg.max_raw_file_bytes,
                expected_sfreq=float(raw_sr),
            )
            selected_f32 = _extract_car_target_channels(
                data_f32,
                ch_names,
                set_path=sp.set_path,
                required_channels=required_channels,
                target_raw_names=target_raw_names,
                apply_eeg_car=self._cfg.apply_eeg_car,
                dtype=np.float32,
            )
            del data_f32
            resampled = _condition_and_resample_synthetic(
                selected_f32,
                raw_sr=raw_sr,
                out_sr=out_sr,
            )
            del selected_f32
        else:
            data_f64, ch_names = _load_real_eeglab_recording(
                sp.set_path,
                required_channels=required_channels,
                expected_sfreq=float(raw_sr),
            )
            selected_f64 = _extract_car_target_channels(
                data_f64,
                ch_names,
                set_path=sp.set_path,
                required_channels=required_channels,
                target_raw_names=target_raw_names,
                apply_eeg_car=self._cfg.apply_eeg_car,
                dtype=np.float64,
            )
            del data_f64
            resampled = _condition_and_resample_real(
                selected_f64,
                raw_sr=raw_sr,
                out_sr=out_sr,
                highpass_hz=self._cfg.highpass_hz,
            )
            del selected_f64

        n_out = int(resampled.shape[-1])
        baseline_samples = self._cfg.baseline_sec * out_sr
        trial_samples = self._cfg.trial_sec * out_sr
        scale = float(out_sr) / float(raw_sr)
        base_128 = round(alignment.baseline_start_sample * scale)
        bend_128 = round(alignment.baseline_end_sample * scale)

        valid_trials: list[tuple[int, DensAlignedTrial]] = []
        for trial in alignment.trials:
            stm_128 = round(trial.onset_sample * scale)
            if stm_128 < 0 or stm_128 + trial_samples > n_out:
                self._runtime_dropped_trials.append(
                    DroppedTrialRecord(
                        bids_subject_id=sp.bids_subject_id,
                        event_index=trial.event_index,
                        label=trial.label,
                        reason="truncated_trial",
                    )
                )
                continue
            valid_trials.append((stm_128, trial))

        _validate_subject_trial_count(len(valid_trials), sp.bids_subject_id, self._cfg)
        baseline_limit = min(n_out, bend_128)
        if base_128 < 0 or base_128 + len(valid_trials) * baseline_samples > baseline_limit:
            msg = (
                f"Resampled resting baseline out of bounds for {sp.bids_subject_id}: "
                f"base_128={base_128}, bend_128={bend_128}, "
                f"need {len(valid_trials) * baseline_samples} samples, n_out={n_out}"
            )
            raise DataIngestionError(msg)

        n_channels = len(self._cfg.channels)
        expected_samples = baseline_samples + trial_samples
        out_signals = np.empty((len(valid_trials), n_channels, expected_samples), dtype=np.float32)
        ratings: list[TrialRating] = []

        for t_idx, (stm_128, trial) in enumerate(valid_trials):
            b_start = base_128 + t_idx * baseline_samples
            out_signals[t_idx, :, :baseline_samples] = resampled[
                :, b_start : b_start + baseline_samples
            ]
            out_signals[t_idx, :, baseline_samples:] = resampled[
                :, stm_128 : stm_128 + trial_samples
            ]
            stim_id = self._stimulus_id_map.get(trial.stimulus_stem)
            if stim_id is None:
                msg = f"Unmapped stimulus stem {trial.stimulus_stem!r} for {sp.bids_subject_id}"
                raise DataIngestionError(msg)
            ratings.append(
                TrialRating(
                    trial_idx=t_idx,
                    stimulus_id=stim_id,
                    valence=trial.valence,
                    arousal=trial.arousal,
                    dominance=trial.dominance,
                    liking=trial.liking,
                )
            )

        return SubjectRecord(
            subject_id=subject_id,
            signals=np.ascontiguousarray(out_signals, dtype=np.float32),
            ratings=tuple(ratings),
        )
