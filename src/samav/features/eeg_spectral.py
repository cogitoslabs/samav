"""Strictly window-local EEG spectral feature extraction (rPSD and Differential Entropy)."""

import numpy as np
from numpy.typing import NDArray

from samav.config.schema import BaselinesConfig
from samav.errors import FeatureExtractionError


def eeg_spectral_column_names(
    channel_names: tuple[str, ...],
    cfg: BaselinesConfig,
) -> tuple[str, ...]:
    """Return deterministic ordered rPSD and DE column names for EEG channels and bands."""
    rpsd_cols = [f"eeg_{ch}_{band.name}_rpsd" for ch in channel_names for band in cfg.eeg_bands]
    de_cols = [f"eeg_{ch}_{band.name}_de" for ch in channel_names for band in cfg.eeg_bands]
    return tuple(rpsd_cols + de_cols)


def extract_eeg_spectral_window(
    eeg_window: NDArray[np.float64],
    sample_rate_hz: int,
    cfg: BaselinesConfig,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Bandpass-filter one EEG window and extract per-channel rPSD and DE features.

    Returns ``(filtered_eeg, features_1d)`` where ``filtered_eeg`` has shape
    ``(n_channels, n_samples)`` in ``float64`` so downstream Riemannian covariance
    extraction reuses the exact same 1-45 Hz filtered signal.
    """
    if eeg_window.ndim != 2 or eeg_window.shape[0] < 1 or eeg_window.shape[1] < 16:
        msg = f"Expected 2D EEG window with >=16 samples, got shape {eeg_window.shape}"
        raise FeatureExtractionError(msg)
    if not np.all(np.isfinite(eeg_window)):
        msg = "EEG window contains non-finite (NaN/Inf) samples"
        raise FeatureExtractionError(msg)
    if cfg.bandpass_high_hz >= sample_rate_hz / 2.0:
        msg = (
            f"bandpass_high_hz ({cfg.bandpass_high_hz}) must be strictly below "
            f"Nyquist ({sample_rate_hz / 2.0})"
        )
        raise FeatureExtractionError(msg)

    try:
        import mne
    except ImportError as exc:
        msg = (
            "mne is required for EEG spectral extraction. "
            "Install biosignal dependencies via `uv sync --group biosignal`."
        )
        raise FeatureExtractionError(msg) from exc

    eeg_f64 = np.ascontiguousarray(eeg_window, dtype=np.float64)
    filtered: NDArray[np.float64] = np.asarray(
        mne.filter.filter_data(
            eeg_f64,
            sfreq=float(sample_rate_hz),
            l_freq=cfg.bandpass_low_hz,
            h_freq=cfg.bandpass_high_hz,
            method="fir",
            phase="zero",
            verbose="ERROR",
        ),
        dtype=np.float64,
    )

    n_samples = filtered.shape[1]
    eff_n_per_seg = min(cfg.welch_n_per_seg, n_samples)
    eff_n_fft = max(min(cfg.welch_n_fft, n_samples), eff_n_per_seg)

    psd, freqs = mne.time_frequency.psd_array_welch(
        filtered,
        sfreq=float(sample_rate_hz),
        fmin=cfg.bandpass_low_hz,
        fmax=cfg.bandpass_high_hz,
        n_fft=eff_n_fft,
        n_per_seg=eff_n_per_seg,
        average="mean",
        verbose="ERROR",
    )
    psd_arr = np.asarray(psd, dtype=np.float64)
    freqs_arr = np.asarray(freqs, dtype=np.float64)

    n_channels = filtered.shape[0]
    n_bands = len(cfg.eeg_bands)
    band_powers = np.empty((n_channels, n_bands), dtype=np.float64)

    for band_idx, band in enumerate(cfg.eeg_bands):
        mask = (freqs_arr >= band.low_hz) & (freqs_arr <= band.high_hz)
        if int(np.count_nonzero(mask)) < 2:
            msg = (
                f"Fewer than 2 Welch frequency bins in band {band.name!r} "
                f"[{band.low_hz}, {band.high_hz}] Hz (n_fft={eff_n_fft}, sr={sample_rate_hz})"
            )
            raise FeatureExtractionError(msg)
        band_powers[:, band_idx] = np.trapezoid(psd_arr[:, mask], freqs_arr[mask], axis=-1)

    band_powers = np.maximum(band_powers, 0.0)
    total_power = np.maximum(np.sum(band_powers, axis=1, keepdims=True), cfg.psd_epsilon)
    rpsd = np.clip(band_powers / total_power, 0.0, 1.0)
    de = 0.5 * np.log(2.0 * np.pi * np.e * np.maximum(band_powers, cfg.psd_epsilon))

    features_1d = np.concatenate([rpsd.ravel(), de.ravel()]).astype(np.float64, copy=False)
    if not np.all(np.isfinite(features_1d)):
        msg = "EEG spectral extraction produced non-finite values"
        raise FeatureExtractionError(msg)
    return filtered, features_1d
