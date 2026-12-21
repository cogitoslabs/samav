"""Offline unit tests for window-local EEG & peripheral feature extraction and caching."""

from pathlib import Path

import numpy as np
import pytest

from samav.config.loader import ConfigLoadRequest, load_config, resolve_default_config_dir
from samav.config.schema import BaselinesConfig
from samav.errors import FeatureExtractionError
from samav.features.cache import extract_or_load_classical_features
from samav.features.eeg_riemann import extract_eeg_covariance_window
from samav.features.eeg_spectral import eeg_spectral_column_names, extract_eeg_spectral_window
from samav.features.peripheral import PERIPHERAL_FEATURE_COLUMNS, extract_peripheral_window

nk = pytest.importorskip("neurokit2")
pytest.importorskip("mne")
pytest.importorskip("pyriemann")


def _load_baselines_cfg() -> BaselinesConfig:
    cfg = load_config(ConfigLoadRequest(config_dir=resolve_default_config_dir()))
    assert cfg.baselines is not None
    return cfg.baselines


def test_eeg_spectral_320_features_and_rpsd_sum() -> None:
    """Verify 32-ch 128 Hz 30s window produces 160 rPSD in [0,1] (summing to ~1) and 160 DE."""
    cfg = _load_baselines_cfg()
    rng = np.random.default_rng(42)
    eeg = rng.normal(0.0, 1e-5, size=(32, 128 * 30)).astype(np.float64)

    filtered, vec = extract_eeg_spectral_window(eeg, sample_rate_hz=128, cfg=cfg)
    assert filtered.shape == (32, 128 * 30)
    assert filtered.dtype == np.float64
    assert vec.shape == (320,)
    assert np.all(np.isfinite(vec))

    rpsd = vec[:160].reshape(32, 5)
    assert np.all(rpsd >= 0.0) and np.all(rpsd <= 1.0)
    assert np.allclose(rpsd.sum(axis=1), 1.0, atol=1e-6)

    ch_names = tuple(f"ch{i}" for i in range(32))
    cols = eeg_spectral_column_names(ch_names, cfg)
    assert len(cols) == 320


def test_eeg_covariance_spd_and_jitter_fallback() -> None:
    """Verify LWF covariance is symmetric SPD, including jitter recovery on rank-deficient input."""
    cfg = _load_baselines_cfg()
    rng = np.random.default_rng(7)
    eeg = rng.normal(0.0, 1e-5, size=(32, 128 * 10)).astype(np.float64)
    cov = extract_eeg_covariance_window(eeg, cfg)
    assert cov.shape == (32, 32)
    assert np.allclose(cov, cov.T, atol=1e-8)
    assert float(np.linalg.eigvalsh(cov).min()) > 0.0

    # Rank-deficient constant channels trigger jitter fallback without crashing
    constant_eeg = np.zeros((32, 128 * 10), dtype=np.float64)
    constant_eeg[0, :] = rng.normal(0.0, 1e-5, size=128 * 10)
    cov_const = extract_eeg_covariance_window(constant_eeg, cfg)
    assert cov_const.shape == (32, 32)
    assert np.allclose(cov_const, cov_const.T, atol=1e-8)
    assert float(np.linalg.eigvalsh(cov_const).min()) > 0.0


def test_peripheral_extraction_and_flatline_nan_fallback() -> None:
    """Verify NeuroKit2 PPG/EDA extraction on realistic signals and NaN fallback on flatlines."""
    sr = 128
    ppg = nk.ppg_simulate(duration=30, sampling_rate=sr, heart_rate=72, random_state=42)
    eda = nk.eda_simulate(duration=30, sampling_rate=sr, scr_number=4, random_state=42)

    vals, had_nan = extract_peripheral_window(
        np.asarray(ppg, dtype=np.float64),
        np.asarray(eda, dtype=np.float64),
        sr,
    )
    assert vals.shape == (len(PERIPHERAL_FEATURE_COLUMNS),)
    assert not had_nan
    assert np.all(np.isfinite(vals))

    flat = np.zeros(30 * sr, dtype=np.float64)
    flat_vals, flat_nan = extract_peripheral_window(flat, flat, sr)
    assert flat_vals.shape == (len(PERIPHERAL_FEATURE_COLUMNS),)
    assert flat_nan
    assert np.all(np.isnan(flat_vals))


def test_feature_cache_idempotency_and_invalidation(
    synthetic_deap_classical_env: Path,
    tmp_path: Path,
) -> None:
    """Verify cache hits on same/LGBM-only config changes and misses on Welch/force changes."""
    cfg = load_config(
        ConfigLoadRequest(
            config_dir=resolve_default_config_dir(),
            overrides=(f"paths.data_dir={tmp_path.as_posix()}",),
        )
    )
    assert cfg.baselines is not None

    processed_dir = synthetic_deap_classical_env / "synthetic" / "processed" / "deap"
    features_dir = tmp_path / "synthetic" / "features" / "deap"

    with pytest.raises(FeatureExtractionError, match="require-cached-features"):
        extract_or_load_classical_features(
            processed_dir,
            features_dir,
            cfg.baselines,
            dataset="deap",
            is_synthetic=True,
            require_cache=True,
        )

    b1 = extract_or_load_classical_features(
        processed_dir,
        features_dir,
        cfg.baselines,
        dataset="deap",
        is_synthetic=True,
    )
    assert not b1.cache_hit
    assert b1.eeg_features.shape[1] == 320
    assert b1.peripheral_features.shape[1] == 8
    assert b1.eeg_covariances.shape == (b1.metadata.window_count, 32, 32)

    # Identical config -> cache hit
    b2 = extract_or_load_classical_features(
        processed_dir,
        features_dir,
        cfg.baselines,
        dataset="deap",
        is_synthetic=True,
        require_cache=True,
    )
    assert b2.cache_hit
    assert np.array_equal(b1.window_ids, b2.window_ids)

    # Tweaking LightGBM params does NOT invalidate feature cache
    lgbm_tweaked = cfg.baselines.model_copy(update={"lgbm_n_estimators": 50})
    b3 = extract_or_load_classical_features(
        processed_dir,
        features_dir,
        lgbm_tweaked,
        dataset="deap",
        is_synthetic=True,
    )
    assert b3.cache_hit

    # Changing Welch n_fft invalidates feature cache
    welch_tweaked = cfg.baselines.model_copy(update={"welch_n_fft": 256, "welch_n_per_seg": 256})
    b4 = extract_or_load_classical_features(
        processed_dir,
        features_dir,
        welch_tweaked,
        dataset="deap",
        is_synthetic=True,
    )
    assert not b4.cache_hit

    # force_extract invalidates cache
    b5 = extract_or_load_classical_features(
        processed_dir,
        features_dir,
        welch_tweaked,
        dataset="deap",
        is_synthetic=True,
        force_extract=True,
    )
    assert not b5.cache_hit
