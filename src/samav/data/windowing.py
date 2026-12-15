"""Dataset-agnostic integer-indexed sliding-window slicer."""

from dataclasses import dataclass

from samav.errors import DataVerificationError


@dataclass(frozen=True, slots=True)
class WindowSlice:
    """Single non-overlapping or overlapping integer sample range inside a trial."""

    window_idx: int
    start_sample: int
    end_sample: int


def compute_window_slices(
    total_samples: int,
    baseline_end_sample: int,
    sample_rate_hz: int,
    window_sec: int,
    step_sec: int,
) -> tuple[WindowSlice, ...]:
    """Compute integer sample slices over the post-baseline stimulus trial region."""
    if sample_rate_hz <= 0:
        msg = f"sample_rate_hz must be positive, got {sample_rate_hz}"
        raise DataVerificationError(msg)
    if baseline_end_sample < 0 or total_samples <= baseline_end_sample:
        msg = (
            f"Invalid baseline/total sample bounds: baseline_end_sample={baseline_end_sample}, "
            f"total_samples={total_samples}"
        )
        raise DataVerificationError(msg)
    if window_sec <= 0 or step_sec <= 0:
        msg = f"window_sec and step_sec must be positive, got {window_sec}, {step_sec}"
        raise DataVerificationError(msg)

    window_samples = window_sec * sample_rate_hz
    step_samples = step_sec * sample_rate_hz
    trial_samples = total_samples - baseline_end_sample
    if window_samples > trial_samples:
        msg = f"window_samples ({window_samples}) exceeds trial_samples ({trial_samples})"
        raise DataVerificationError(msg)

    slices: list[WindowSlice] = []
    start = baseline_end_sample
    window_idx = 0
    while start + window_samples <= total_samples:
        slices.append(
            WindowSlice(
                window_idx=window_idx,
                start_sample=start,
                end_sample=start + window_samples,
            )
        )
        start += step_samples
        window_idx += 1

    if not slices:
        msg = "Windowing produced zero windows"
        raise DataVerificationError(msg)
    return tuple(slices)
