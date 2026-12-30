"""Dataset-agnostic PyArrow manifest I/O, safe signal loader, and integrity verifier."""

import json
import re
import shutil
import subprocess
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from numpy.typing import NDArray
from pydantic import ValidationError

from samav.config.schema import DatasetConfig
from samav.data.labels import map_sam_labels
from samav.data.schemas import (
    MANIFEST_COLUMNS,
    SIGNAL_PATH_PATTERN,
    DatasetAuditReport,
    DvcStatus,
    ManifestRow,
    Quadrant,
    SourceType,
)
from samav.data.windowing import compute_window_slices
from samav.errors import DataVerificationError
from samav.utils.provenance import get_git_sha

_SIGNAL_PATH_REGEX: Final[re.Pattern[str]] = re.compile(SIGNAL_PATH_PATTERN)
_QUADRANTS: Final[tuple[Quadrant, ...]] = ("HAHV", "HALV", "LAHV", "LALV")

MANIFEST_ARROW_SCHEMA: Final[pa.Schema] = pa.schema(
    [
        pa.field("window_id", pa.int64(), nullable=False),
        pa.field("dataset", pa.string(), nullable=False),
        pa.field("subject_id", pa.string(), nullable=False),
        pa.field("stimulus_id", pa.int32(), nullable=False),
        pa.field("trial_idx", pa.int32(), nullable=False),
        pa.field("window_idx", pa.int32(), nullable=False),
        pa.field("signal_path", pa.string(), nullable=False),
        pa.field("start_sample", pa.int32(), nullable=False),
        pa.field("end_sample", pa.int32(), nullable=False),
        pa.field("baseline_end_sample", pa.int32(), nullable=False),
        pa.field("sample_rate_hz", pa.int32(), nullable=False),
        pa.field("valence_raw", pa.float32(), nullable=False),
        pa.field("arousal_raw", pa.float32(), nullable=False),
        pa.field("dominance_raw", pa.float32(), nullable=False),
        pa.field("liking_raw", pa.float32(), nullable=False),
        pa.field("valence_bin", pa.int8(), nullable=False),
        pa.field("arousal_bin", pa.int8(), nullable=False),
        pa.field("quadrant", pa.string(), nullable=False),
        pa.field("is_neutral_valence", pa.bool_(), nullable=False),
        pa.field("is_neutral_arousal", pa.bool_(), nullable=False),
        pa.field("is_valid_signal", pa.bool_(), nullable=False),
        pa.field("audit_consensus_valence", pa.float32(), nullable=False),
        pa.field("audit_consensus_arousal", pa.float32(), nullable=False),
        pa.field("audit_consensus_quadrant", pa.string(), nullable=False),
        pa.field("audit_is_concordant", pa.bool_(), nullable=False),
        pa.field("audit_consensus_agreement_ratio", pa.float32(), nullable=False),
    ]
)


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(tz=UTC).isoformat()


def validate_signal_relpath(processed_dir: Path, signal_path: str) -> Path:
    """Validate signal_path against regex, reject symlinks, and enforce containment."""
    if not _SIGNAL_PATH_REGEX.fullmatch(signal_path):
        msg = f"Unsafe signal_path {signal_path!r}: must match {SIGNAL_PATH_PATTERN}"
        raise DataVerificationError(msg)

    root_resolved = processed_dir.resolve()
    candidate = processed_dir / signal_path
    if candidate.is_symlink():
        msg = f"Refusing symlink signal archive: {candidate}"
        raise DataVerificationError(msg)
    if candidate.parent.is_symlink():
        msg = f"Refusing symlink signal directory: {candidate.parent}"
        raise DataVerificationError(msg)

    resolved = candidate.resolve()
    if not resolved.is_relative_to(root_resolved):
        msg = f"Signal path escapes processed_dir: {signal_path!r}"
        raise DataVerificationError(msg)
    return resolved


def write_manifest_table(rows: Sequence[ManifestRow], output_path: Path) -> int:
    """Write validated ManifestRow objects to zstd-compressed Parquet with explicit schema."""
    columns: dict[str, list[object]] = {name: [] for name in MANIFEST_COLUMNS}
    for row in rows:
        dumped = row.model_dump(mode="python")
        for name in MANIFEST_COLUMNS:
            columns[name].append(dumped[name])

    arrays = [
        pa.array(columns[field.name], type=field.type)
        for field in MANIFEST_ARROW_SCHEMA
    ]
    table = pa.Table.from_arrays(arrays, schema=MANIFEST_ARROW_SCHEMA)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, output_path, compression="zstd")
    return output_path.stat().st_size


def load_manifest_table(processed_dir: Path) -> pa.Table:
    """Load manifest.parquet from processed_dir using PyArrow."""
    manifest_path = processed_dir / "manifest.parquet"
    if manifest_path.is_symlink():
        msg = f"Refusing symlink manifest file: {manifest_path}"
        raise DataVerificationError(msg)
    if not manifest_path.is_file():
        msg = f"Manifest file not found: {manifest_path}"
        raise DataVerificationError(msg)
    return pq.read_table(manifest_path)


def load_audit_report(processed_dir: Path) -> DatasetAuditReport:
    """Load and strictly validate audit_report.json from processed_dir."""
    report_path = processed_dir / "audit_report.json"
    if report_path.is_symlink():
        msg = f"Refusing symlink audit report: {report_path}"
        raise DataVerificationError(msg)
    if not report_path.is_file():
        msg = f"Audit report not found: {report_path}"
        raise DataVerificationError(msg)
    try:
        return DatasetAuditReport.model_validate_json(report_path.read_text(encoding="utf-8"))
    except (OSError, ValidationError) as exc:
        msg = f"Invalid audit_report.json at {report_path}: {exc}"
        raise DataVerificationError(msg) from exc


def load_subject_signals(
    processed_dir: Path,
    signal_path: str,
) -> tuple[NDArray[np.float32], tuple[str, ...], int, int]:
    """Safely load one subject's canonical .npz archive with allow_pickle=False."""
    resolved = validate_signal_relpath(processed_dir, signal_path)
    if not resolved.is_file():
        msg = f"Signal archive not found: {resolved}"
        raise DataVerificationError(msg)

    with np.load(resolved, allow_pickle=False) as archive:
        if "signals" not in archive or "channel_names" not in archive:
            msg = f"Signal archive missing required arrays: {resolved}"
            raise DataVerificationError(msg)
        signals = np.asarray(archive["signals"], dtype=np.float32)
        channel_names = tuple(str(name) for name in archive["channel_names"].tolist())
        sample_rate_hz = int(archive["sample_rate_hz"])
        baseline_end_sample = int(archive["baseline_end_sample"])

    return signals, channel_names, sample_rate_hz, baseline_end_sample


def inspect_window_health(
    baseline_slice: NDArray[np.float32],
    window_slice: NDArray[np.float32],
    *,
    flatline_std_epsilon: float,
) -> tuple[int, int, bool]:
    """Count NaN/Inf values and flatline channels across baseline + window slices."""
    nan_inf_count = int(
        np.count_nonzero(~np.isfinite(baseline_slice))
        + np.count_nonzero(~np.isfinite(window_slice))
    )
    flatline_count = 0
    if nan_inf_count == 0:
        flat_base = np.std(baseline_slice, axis=-1) <= flatline_std_epsilon
        flat_win = np.std(window_slice, axis=-1) <= flatline_std_epsilon
        flatline_count = int(np.count_nonzero(flat_base | flat_win))
    else:
        for ch_idx in range(window_slice.shape[0]):
            base_ch = baseline_slice[ch_idx]
            win_ch = window_slice[ch_idx]
            if (np.all(np.isfinite(base_ch)) and float(np.std(base_ch)) <= flatline_std_epsilon) or (
                np.all(np.isfinite(win_ch)) and float(np.std(win_ch)) <= flatline_std_epsilon
            ):
                flatline_count += 1
    is_valid = nan_inf_count == 0 and flatline_count == 0
    return nan_inf_count, flatline_count, is_valid


def check_dvc_status(
    processed_dir: Path,
    *,
    timeout_seconds: int,
) -> tuple[DvcStatus, str | None]:
    """Run bounded `dvc status` to report lineage sync state without failing offline runs."""
    if shutil.which("dvc") is None:
        return "unavailable", "dvc binary not installed; skipping DVC sync check"

    try:
        proc = subprocess.run(
            ["dvc", "status", str(processed_dir)],
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout_seconds,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return "unavailable", f"dvc status failed or timed out: {exc}"

    stdout_lower = proc.stdout.strip().lower()
    stderr_lower = proc.stderr.strip().lower()
    if proc.returncode == 0:
        if "up to date" in stdout_lower:
            return "synced", None
        return "modified", "dvc status reports modified outputs"
    if "not tracked" in stderr_lower or "not found" in stderr_lower:
        return "untracked", None
    return "unavailable", f"dvc status exited {proc.returncode}"


def _read_existing_metadata(
    processed_dir: Path,
    dataset_cfg: DatasetConfig,
    *,
    strict_full: bool,
) -> tuple[SourceType, int, SourceType | None]:
    """Read source_type and expected_subjects from processed_dir/audit_report.json if present."""
    existing_source: SourceType | None = None
    existing_expected: int = dataset_cfg.expected_subjects
    report_path = processed_dir / "audit_report.json"
    if report_path.is_file() and not report_path.is_symlink():
        try:
            existing = DatasetAuditReport.model_validate_json(
                report_path.read_text(encoding="utf-8")
            )
            existing_source = existing.source_type
            existing_expected = existing.expected_subjects
        except (OSError, ValidationError):
            pass

    default_real: SourceType = (
        "local_bids" if dataset_cfg.openneuro_dataset_id is not None else "local_zip"
    )
    if strict_full:
        return default_real, dataset_cfg.expected_subjects, existing_source
    return existing_source or default_real, existing_expected, existing_source


def verify_dataset(
    processed_dir: Path,
    dataset_cfg: DatasetConfig,
    *,
    strict_full: bool = False,
    allow_invalid_windows: bool = False,
    check_dvc: bool = True,
    source_type_override: SourceType | None = None,
    expected_subjects_override: int | None = None,
    git_sha: str | None = None,
    config_hash: str | None = None,
    now_utc: Callable[[], str] | None = None,
) -> DatasetAuditReport:
    """Perform read-only, self-contained schema, label, and signal integrity verification."""
    errors: list[str] = []
    warnings: list[str] = []
    resolved_now = now_utc() if now_utc is not None else utc_now_iso()
    resolved_git_sha = git_sha if git_sha is not None else get_git_sha()
    resolved_config_hash = config_hash if config_hash is not None else "unknown"

    detected_source, detected_expected, existing_source = _read_existing_metadata(
        processed_dir,
        dataset_cfg,
        strict_full=strict_full,
    )
    source_type: SourceType = source_type_override or detected_source
    if strict_full and existing_source == "synthetic":
        errors.append(
            "strict_full verification rejected existing synthetic audit_report.json"
        )
    if strict_full and source_type_override == "synthetic":
        errors.append("strict_full verification rejected synthetic source_type")
    expected_subjects = (
        dataset_cfg.expected_subjects
        if strict_full
        else (
            expected_subjects_override
            if expected_subjects_override is not None
            else detected_expected
        )
    )
    is_synth_non_strict = source_type == "synthetic" and not strict_full
    if is_synth_non_strict:
        warnings.append("Synthetic dataset mode active; not for scientific training.")
        if not (
            dataset_cfg.min_synthetic_subjects
            <= expected_subjects
            <= dataset_cfg.max_synthetic_subjects
        ):
            errors.append(
                f"Synthetic expected_subjects {expected_subjects} outside "
                f"[{dataset_cfg.min_synthetic_subjects}, {dataset_cfg.max_synthetic_subjects}]"
            )
    elif expected_subjects != dataset_cfg.expected_subjects:
        errors.append(
            f"Real dataset expected_subjects must be {dataset_cfg.expected_subjects}, "
            f"got {expected_subjects}"
        )

    expected_windows_per_trial = (
        (dataset_cfg.trial_sec - dataset_cfg.window_sec) // dataset_cfg.step_sec
    ) + 1
    expected_windows = (
        expected_subjects * dataset_cfg.expected_trials_per_subject * expected_windows_per_trial
    )
    if dataset_cfg.allow_variable_trials_per_subject and not is_synth_non_strict:
        expected_windows = dataset_cfg.resolved_expected_total_trials * expected_windows_per_trial
    expected_baseline_end = dataset_cfg.baseline_sec * dataset_cfg.sample_rate_hz
    expected_slice_by_idx = {
        ws.window_idx: (ws.start_sample, ws.end_sample)
        for ws in compute_window_slices(
            total_samples=dataset_cfg.expected_samples_per_trial,
            baseline_end_sample=expected_baseline_end,
            sample_rate_hz=dataset_cfg.sample_rate_hz,
            window_sec=dataset_cfg.window_sec,
            step_sec=dataset_cfg.step_sec,
        )
    }
    expected_channels = len(dataset_cfg.channels)
    expected_channel_names = tuple(ch.name for ch in dataset_cfg.channels)
    expected_channel_modalities = tuple(ch.modality for ch in dataset_cfg.channels)
    expected_samples = dataset_cfg.expected_samples_per_trial

    quadrant_counts: dict[Quadrant, int] = {q: 0 for q in _QUADRANTS}
    manifest_bytes = 0
    schema_valid = False
    actual_subjects = 0
    actual_windows = 0
    nan_inf_count = 0
    flatline_channel_count = 0
    invalid_signal_windows = 0
    neutral_valence_count = 0
    neutral_arousal_count = 0
    concordant_window_count = 0
    unique_stimuli_count: int | None = None
    min_subjects_per_stim: int | None = None
    min_trials_seen: int | None = None
    max_trials_seen: int | None = None

    manifest_path = processed_dir / "manifest.parquet"
    table: pa.Table | None = None
    if manifest_path.is_symlink():
        errors.append(f"Refusing symlink manifest.parquet: {manifest_path}")
    elif not manifest_path.is_file():
        errors.append(f"Missing manifest.parquet in {processed_dir}")
    else:
        manifest_bytes = manifest_path.stat().st_size
        if manifest_bytes > dataset_cfg.max_manifest_bytes:
            errors.append(
                f"manifest.parquet size ({manifest_bytes} bytes) exceeds cap "
                f"({dataset_cfg.max_manifest_bytes} bytes)"
            )
        try:
            table = pq.read_table(manifest_path)
            if table.schema.equals(MANIFEST_ARROW_SCHEMA, check_metadata=False):
                schema_valid = True
            else:
                errors.append("manifest.parquet Arrow schema does not match MANIFEST_ARROW_SCHEMA")
        except (OSError, pa.ArrowException) as exc:
            errors.append(f"Failed to read manifest.parquet: {exc}")

    parsed_rows: list[ManifestRow] = []
    if table is not None and schema_valid:
        raw_dicts = table.to_pylist()
        actual_windows = len(raw_dicts)
        for idx, row_dict in enumerate(raw_dicts):
            try:
                parsed_rows.append(ManifestRow.model_validate(row_dict))
            except ValidationError as exc:
                schema_valid = False
                errors.append(f"Row {idx} failed ManifestRow validation: {exc}")
                if len(errors) >= 10:
                    break

    if parsed_rows and schema_valid:
        window_ids = [r.window_id for r in parsed_rows]
        if window_ids != list(range(len(parsed_rows))):
            errors.append("window_id values must be unique and contiguous 0..N-1")

        by_subject: dict[str, list[ManifestRow]] = {}
        expected_stimuli = set(range(1, dataset_cfg.expected_trials_per_subject + 1))

        for row in parsed_rows:
            by_subject.setdefault(row.subject_id, []).append(row)
            if row.baseline_end_sample != expected_baseline_end:
                errors.append(
                    f"window_id={row.window_id} baseline_end_sample={row.baseline_end_sample} "
                    f"!= {expected_baseline_end}"
                )
            if row.sample_rate_hz != dataset_cfg.sample_rate_hz:
                errors.append(
                    f"window_id={row.window_id} sample_rate_hz={row.sample_rate_hz} "
                    f"!= {dataset_cfg.sample_rate_hz}"
                )
            try:
                recomputed = map_sam_labels(
                    row.valence_raw,
                    row.arousal_raw,
                    cutoff=dataset_cfg.sam_cutoff,
                    high_inclusive=dataset_cfg.sam_high_inclusive,
                    neutral_low=dataset_cfg.neutral_band_low,
                    neutral_high=dataset_cfg.neutral_band_high,
                    sam_min=dataset_cfg.sam_min,
                    sam_max=dataset_cfg.sam_max,
                )
                if (
                    recomputed.valence_bin != row.valence_bin
                    or recomputed.arousal_bin != row.arousal_bin
                    or recomputed.quadrant != row.quadrant
                    or recomputed.is_neutral_valence != row.is_neutral_valence
                    or recomputed.is_neutral_arousal != row.is_neutral_arousal
                ):
                    errors.append(
                        f"window_id={row.window_id} derived SAM labels drift from stored float32"
                    )
            except DataVerificationError as exc:
                errors.append(f"window_id={row.window_id} invalid SAM rating: {exc}")

            quadrant_counts[row.quadrant] += 1
            if row.is_neutral_valence:
                neutral_valence_count += 1
            if row.is_neutral_arousal:
                neutral_arousal_count += 1
            if row.audit_is_concordant:
                concordant_window_count += 1

        actual_subjects = len(by_subject)
        if actual_subjects != expected_subjects:
            errors.append(f"Subject count {actual_subjects} != expected {expected_subjects}")

        min_allowed_trials = (
            dataset_cfg.min_trials_per_subject or 1
            if dataset_cfg.allow_variable_trials_per_subject
            else dataset_cfg.expected_trials_per_subject
        )
        max_allowed_trials = (
            dataset_cfg.max_trials_per_subject or dataset_cfg.expected_trials_per_subject
            if dataset_cfg.allow_variable_trials_per_subject
            else dataset_cfg.expected_trials_per_subject
        )
        stim_to_subjects: dict[int, set[str]] = {}
        trial_counts: list[int] = []
        total_actual_trials = 0

        for subject_id, subj_rows in sorted(by_subject.items()):
            trial_ids_for_subj = {r.trial_idx for r in subj_rows}
            n_subj_trials = len(trial_ids_for_subj)
            trial_counts.append(n_subj_trials)
            total_actual_trials += n_subj_trials

            if dataset_cfg.allow_variable_trials_per_subject:
                if not (min_allowed_trials <= n_subj_trials <= max_allowed_trials):
                    errors.append(
                        f"Subject {subject_id} trial count {n_subj_trials} outside "
                        f"[{min_allowed_trials}, {max_allowed_trials}]"
                    )
            elif n_subj_trials != dataset_cfg.expected_trials_per_subject:
                errors.append(
                    f"Subject {subject_id} trial count {n_subj_trials} != "
                    f"{dataset_cfg.expected_trials_per_subject}"
                )

            stim_ids = {r.stimulus_id for r in subj_rows}
            for sid_val in stim_ids:
                stim_to_subjects.setdefault(sid_val, set()).add(subject_id)

            if dataset_cfg.require_stimulus_bijection:
                if stim_ids != expected_stimuli:
                    errors.append(
                        f"Subject {subject_id} stimulus_id set does not match bijection 1.."
                        f"{dataset_cfg.expected_trials_per_subject}"
                    )
            else:
                if len(stim_ids) != n_subj_trials:
                    errors.append(
                        f"Subject {subject_id} has duplicate stimulus_id across trials "
                        f"({len(stim_ids)} unique vs {n_subj_trials} trials)"
                    )
                max_stim_id = (
                    (dataset_cfg.synthetic_stimulus_pool_size or dataset_cfg.expected_unique_stimuli)
                    if is_synth_non_strict
                    else dataset_cfg.expected_unique_stimuli
                ) or dataset_cfg.expected_trials_per_subject
                out_of_range = sorted(s for s in stim_ids if not (1 <= s <= max_stim_id))
                if out_of_range:
                    errors.append(
                        f"Subject {subject_id} stimulus_id(s) outside 1..{max_stim_id}: "
                        f"{out_of_range}"
                    )

            seen_pairs: set[tuple[int, int]] = set()
            trial_to_stim: dict[int, int] = {}
            valid_slice_rows: list[ManifestRow] = []
            for row in subj_rows:
                row_slice_ok = True
                if not (0 <= row.trial_idx < n_subj_trials):
                    errors.append(
                        f"window_id={row.window_id} trial_idx={row.trial_idx} out of range "
                        f"[0, {n_subj_trials})"
                    )
                    row_slice_ok = False
                expected_bounds = expected_slice_by_idx.get(row.window_idx)
                if expected_bounds is None or (row.start_sample, row.end_sample) != expected_bounds:
                    errors.append(
                        f"window_id={row.window_id} bounds ({row.start_sample}, {row.end_sample}) "
                        f"for window_idx={row.window_idx} do not match expected {expected_bounds}"
                    )
                    row_slice_ok = False
                pair = (row.trial_idx, row.window_idx)
                if pair in seen_pairs:
                    errors.append(
                        f"Subject {subject_id} duplicate (trial_idx, window_idx)={pair}"
                    )
                else:
                    seen_pairs.add(pair)
                prev_stim = trial_to_stim.get(row.trial_idx)
                if prev_stim is not None and prev_stim != row.stimulus_id:
                    errors.append(
                        f"Subject {subject_id} trial_idx={row.trial_idx} maps to multiple "
                        f"stimulus_ids ({prev_stim}, {row.stimulus_id})"
                    )
                else:
                    trial_to_stim[row.trial_idx] = row.stimulus_id
                if row_slice_ok:
                    valid_slice_rows.append(row)

            unique_paths = {r.signal_path for r in subj_rows}
            if len(unique_paths) != 1:
                errors.append(f"Subject {subject_id} references multiple signal paths")
                continue
            rel_path = next(iter(unique_paths))
            try:
                resolved_npz = validate_signal_relpath(processed_dir, rel_path)
            except DataVerificationError as exc:
                errors.append(str(exc))
                continue

            if not resolved_npz.is_file():
                errors.append(f"Missing signal archive for {subject_id}: {rel_path}")
                continue

            expected_shape = (n_subj_trials, expected_channels, expected_samples)
            try:
                with np.load(resolved_npz, allow_pickle=False) as archive:
                    signals = archive["signals"]
                    if signals.shape != expected_shape:
                        errors.append(
                            f"{rel_path} shape {signals.shape} != expected {expected_shape}"
                        )
                        continue
                    if signals.dtype != np.float32:
                        errors.append(f"{rel_path} dtype {signals.dtype} != float32")
                        continue
                    ch_names = tuple(str(x) for x in archive["channel_names"].tolist())
                    if ch_names != expected_channel_names:
                        errors.append(
                            f"{rel_path} channel_names {ch_names[:4]}... "
                            f"!= expected {expected_channel_names[:4]}..."
                        )
                        continue
                    ch_mods = tuple(str(x) for x in archive["channel_modalities"].tolist())
                    if ch_mods != expected_channel_modalities:
                        errors.append(
                            f"{rel_path} channel_modalities {ch_mods} "
                            f"!= expected {expected_channel_modalities}"
                        )
                        continue
                    npz_sr = int(archive["sample_rate_hz"])
                    if npz_sr != dataset_cfg.sample_rate_hz:
                        errors.append(
                            f"{rel_path} sample_rate_hz {npz_sr} != {dataset_cfg.sample_rate_hz}"
                        )
                        continue
                    npz_base_end = int(archive["baseline_end_sample"])
                    if npz_base_end != expected_baseline_end:
                        errors.append(
                            f"{rel_path} baseline_end_sample {npz_base_end} "
                            f"!= {expected_baseline_end}"
                        )
                        continue
                    for row in valid_slice_rows:
                        baseline = signals[row.trial_idx, :, : row.baseline_end_sample]
                        window = signals[row.trial_idx, :, row.start_sample : row.end_sample]
                        row_nan, row_flat, row_valid = inspect_window_health(
                            baseline,
                            window,
                            flatline_std_epsilon=dataset_cfg.flatline_std_epsilon,
                        )
                        nan_inf_count += row_nan
                        flatline_channel_count += row_flat
                        if not row_valid:
                            invalid_signal_windows += 1
                        if row_valid != row.is_valid_signal:
                            errors.append(
                                f"window_id={row.window_id} is_valid_signal={row.is_valid_signal} "
                                f"does not match computed health={row_valid}"
                            )
            except (OSError, ValueError, KeyError) as exc:
                errors.append(f"Failed reading {rel_path}: {exc}")

        if trial_counts:
            min_trials_seen = min(trial_counts)
            max_trials_seen = max(trial_counts)
        if stim_to_subjects:
            unique_stimuli_count = len(stim_to_subjects)
            min_subjects_per_stim = min(len(s) for s in stim_to_subjects.values())

        if dataset_cfg.allow_variable_trials_per_subject and is_synth_non_strict:
            min_tot = actual_subjects * min_allowed_trials
            max_tot = actual_subjects * max_allowed_trials
            if not (min_tot <= total_actual_trials <= max_tot):
                errors.append(
                    f"Synthetic total trials {total_actual_trials} outside [{min_tot}, {max_tot}]"
                )
            expected_windows = total_actual_trials * expected_windows_per_trial
        elif dataset_cfg.allow_variable_trials_per_subject:
            if total_actual_trials != dataset_cfg.resolved_expected_total_trials:
                errors.append(
                    f"Total trials {total_actual_trials} != expected "
                    f"{dataset_cfg.resolved_expected_total_trials}"
                )

        if actual_windows != expected_windows:
            errors.append(f"Window count {actual_windows} != expected {expected_windows}")

        if not dataset_cfg.require_stimulus_bijection:
            if unique_stimuli_count is not None:
                if is_synth_non_strict:
                    pool_max = (
                        dataset_cfg.synthetic_stimulus_pool_size
                        or dataset_cfg.expected_unique_stimuli
                        or dataset_cfg.expected_trials_per_subject
                    )
                    if not (min_allowed_trials <= unique_stimuli_count <= pool_max):
                        errors.append(
                            f"Synthetic unique_stimuli {unique_stimuli_count} outside "
                            f"[{min_allowed_trials}, {pool_max}]"
                        )
                elif (
                    dataset_cfg.expected_unique_stimuli is not None
                    and unique_stimuli_count != dataset_cfg.expected_unique_stimuli
                ):
                    errors.append(
                        f"unique_stimuli {unique_stimuli_count} != expected "
                        f"{dataset_cfg.expected_unique_stimuli}"
                    )
            if min_subjects_per_stim is not None and min_subjects_per_stim < 2:
                errors.append(
                    f"min_subjects_per_stimulus ({min_subjects_per_stim}) must be >= 2 "
                    "for LOSO concordance"
                )

    if invalid_signal_windows > 0:
        msg = (
            f"Detected {invalid_signal_windows} invalid signal windows "
            f"(nan_inf={nan_inf_count}, flatlines={flatline_channel_count})"
        )
        if allow_invalid_windows:
            warnings.append(f"{msg} (tolerated via allow_invalid_windows=True)")
        else:
            errors.append(msg)

    dvc_status: DvcStatus
    if check_dvc:
        dvc_status, dvc_warning = check_dvc_status(
            processed_dir,
            timeout_seconds=dataset_cfg.dvc_status_timeout_seconds,
        )
        if dvc_warning:
            warnings.append(dvc_warning)
    else:
        dvc_status = "skipped"

    denom = actual_windows if actual_windows > 0 else 1
    return DatasetAuditReport(
        dataset=dataset_cfg.name,
        version=dataset_cfg.version,
        source_type=source_type,
        generated_at_utc=resolved_now,
        git_sha=resolved_git_sha,
        config_hash=resolved_config_hash,
        expected_subjects=expected_subjects,
        actual_subjects=actual_subjects,
        expected_windows=expected_windows,
        actual_windows=actual_windows,
        manifest_bytes=manifest_bytes,
        schema_valid=schema_valid,
        nan_inf_count=nan_inf_count,
        flatline_channel_count=flatline_channel_count,
        invalid_signal_windows=invalid_signal_windows,
        quadrant_counts=quadrant_counts,
        neutral_valence_count=neutral_valence_count,
        neutral_arousal_count=neutral_arousal_count,
        neutral_valence_ratio=neutral_valence_count / denom if actual_windows > 0 else 0.0,
        neutral_arousal_ratio=neutral_arousal_count / denom if actual_windows > 0 else 0.0,
        concordant_window_count=concordant_window_count,
        concordant_ratio=concordant_window_count / denom if actual_windows > 0 else 0.0,
        dvc_status=dvc_status,
        s3_raw_sync_status="skipped",
        passed=not errors,
        errors=tuple(errors),
        warnings=tuple(warnings),
        unique_stimuli=unique_stimuli_count,
        min_subjects_per_stimulus=min_subjects_per_stim,
        min_trials_per_subject=min_trials_seen,
        max_trials_per_subject=max_trials_seen,
    )
