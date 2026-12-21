"""Strictly window-local peripheral (PPG HRV + EDA) feature extraction via NeuroKit2."""

from typing import Final

import numpy as np
from numpy.typing import NDArray

from samav.errors import FeatureExtractionError

PERIPHERAL_FEATURE_COLUMNS: Final[tuple[str, ...]] = (
    "ppg_hr_mean",
    "ppg_rmssd",
    "ppg_sdnn",
    "ppg_pnn50",
    "eda_scl_mean",
    "eda_scl_std",
    "eda_scr_peaks_n",
    "eda_scr_amplitude_mean",
)

_NK_RECOVERABLE_ERRORS: Final[tuple[type[BaseException], ...]] = (
    ValueError,
    TypeError,
    KeyError,
    IndexError,
    ZeroDivisionError,
    FloatingPointError,
    ArithmeticError,
    RuntimeError,
)


def _safe_nan_mean(values: NDArray[np.float64]) -> float:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return float("nan")
    return float(np.mean(finite))


def _safe_nan_std(values: NDArray[np.float64]) -> float:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return float("nan")
    return float(np.std(finite))


def _extract_ppg_features(
    ppg_window: NDArray[np.float64],
    sample_rate_hz: int,
) -> tuple[float, float, float, float]:
    """Extract (HR_Mean, RMSSD, SDNN, pNN50) from a 1D PPG window, returning NaN on failure."""
    if ppg_window.ndim != 1 or ppg_window.size < 16 or not np.all(np.isfinite(ppg_window)):
        return (float("nan"), float("nan"), float("nan"), float("nan"))
    if float(np.std(ppg_window)) <= 1e-12:
        return (float("nan"), float("nan"), float("nan"), float("nan"))

    import neurokit2 as nk

    try:
        ppg_df, ppg_info = nk.ppg_process(
            np.ascontiguousarray(ppg_window, dtype=np.float64),
            sampling_rate=sample_rate_hz,
        )
        hr_mean = (
            _safe_nan_mean(ppg_df["PPG_Rate"].to_numpy(dtype=np.float64))
            if "PPG_Rate" in ppg_df.columns
            else float("nan")
        )
        peaks = ppg_info.get("PPG_Peaks")
        if peaks is None or len(peaks) < 2:
            return (hr_mean, float("nan"), float("nan"), float("nan"))

        hrv_df = nk.hrv_time(peaks, sampling_rate=sample_rate_hz, show=False)
        rmssd = (
            float(hrv_df["HRV_RMSSD"].iloc[0])
            if "HRV_RMSSD" in hrv_df.columns and not hrv_df.empty
            else float("nan")
        )
        sdnn = (
            float(hrv_df["HRV_SDNN"].iloc[0])
            if "HRV_SDNN" in hrv_df.columns and not hrv_df.empty
            else float("nan")
        )
        pnn50 = (
            float(hrv_df["HRV_pNN50"].iloc[0])
            if "HRV_pNN50" in hrv_df.columns and not hrv_df.empty
            else float("nan")
        )
        return (hr_mean, rmssd, sdnn, pnn50)
    except _NK_RECOVERABLE_ERRORS:
        return (float("nan"), float("nan"), float("nan"), float("nan"))


def _extract_eda_features(
    eda_window: NDArray[np.float64],
    sample_rate_hz: int,
) -> tuple[float, float, float, float]:
    """Extract (SCL_Mean, SCL_Std, SCR_Peaks_N, SCR_Amplitude_Mean) from a 1D EDA window."""
    if eda_window.ndim != 1 or eda_window.size < 16 or not np.all(np.isfinite(eda_window)):
        return (float("nan"), float("nan"), float("nan"), float("nan"))
    if float(np.std(eda_window)) <= 1e-12:
        return (float("nan"), float("nan"), float("nan"), float("nan"))

    import neurokit2 as nk

    try:
        eda_df, _eda_info = nk.eda_process(
            np.ascontiguousarray(eda_window, dtype=np.float64),
            sampling_rate=sample_rate_hz,
        )
        if "EDA_Tonic" in eda_df.columns:
            tonic = eda_df["EDA_Tonic"].to_numpy(dtype=np.float64)
            scl_mean = _safe_nan_mean(tonic)
            scl_std = _safe_nan_std(tonic)
        else:
            scl_mean = float("nan")
            scl_std = float("nan")

        if "SCR_Peaks" in eda_df.columns:
            peaks_arr = eda_df["SCR_Peaks"].to_numpy(dtype=np.float64)
            scr_peaks_n = float(np.nansum(peaks_arr > 0))
        else:
            scr_peaks_n = float("nan")

        if "SCR_Amplitude" in eda_df.columns:
            amps = eda_df["SCR_Amplitude"].to_numpy(dtype=np.float64)
            pos_amps = amps[np.isfinite(amps) & (amps > 0)]
            scr_amp_mean = float(np.mean(pos_amps)) if pos_amps.size > 0 else 0.0
        else:
            scr_amp_mean = float("nan")

        return (scl_mean, scl_std, scr_peaks_n, scr_amp_mean)
    except _NK_RECOVERABLE_ERRORS:
        return (float("nan"), float("nan"), float("nan"), float("nan"))


def extract_peripheral_window(
    ppg_window: NDArray[np.float64],
    eda_window: NDArray[np.float64],
    sample_rate_hz: int,
) -> tuple[NDArray[np.float64], bool]:
    """Extract 8 PPG + EDA features for one window, emitting NaN cleanly on noisy windows."""
    try:
        import neurokit2  # noqa: F401
    except ImportError as exc:
        msg = (
            "neurokit2 is required for peripheral feature extraction. "
            "Install biosignal dependencies via `uv sync --group biosignal`."
        )
        raise FeatureExtractionError(msg) from exc

    ppg_vals = _extract_ppg_features(ppg_window, sample_rate_hz)
    eda_vals = _extract_eda_features(eda_window, sample_rate_hz)
    combined = np.array([*ppg_vals, *eda_vals], dtype=np.float64)
    combined[~np.isfinite(combined)] = float("nan")
    had_nan_fallback = bool(np.any(np.isnan(combined)))
    return combined, had_nan_fallback
