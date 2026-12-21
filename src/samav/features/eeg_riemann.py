"""Strictly window-local EEG regularized SPD covariance extraction via pyRiemann."""

import numpy as np
from numpy.typing import NDArray

from samav.config.schema import BaselinesConfig
from samav.errors import FeatureExtractionError


def extract_eeg_covariance_window(
    filtered_eeg: NDArray[np.float64],
    cfg: BaselinesConfig,
) -> NDArray[np.float64]:
    """Estimate and validate a symmetric positive-definite covariance matrix for one EEG window."""
    if filtered_eeg.ndim != 2 or filtered_eeg.shape[0] < 2 or filtered_eeg.shape[1] < 2:
        msg = f"Expected 2D filtered EEG (>=2 channels, >=2 samples), got {filtered_eeg.shape}"
        raise FeatureExtractionError(msg)
    if not np.all(np.isfinite(filtered_eeg)):
        msg = "Filtered EEG window contains non-finite values"
        raise FeatureExtractionError(msg)

    try:
        from pyriemann.estimation import Covariances
    except ImportError as exc:
        msg = (
            "pyriemann is required for EEG covariance extraction. "
            "Install biosignal dependencies via `uv sync --group biosignal`."
        )
        raise FeatureExtractionError(msg) from exc

    x_3d = np.ascontiguousarray(filtered_eeg[np.newaxis, :, :], dtype=np.float64)
    cov_raw = Covariances(estimator=cfg.cov_estimator).transform(x_3d)[0]
    cov = np.asarray(cov_raw, dtype=np.float64)
    cov = 0.5 * (cov + cov.T)

    if not np.all(np.isfinite(cov)):
        msg = "EEG covariance estimator produced non-finite entries"
        raise FeatureExtractionError(msg)

    n_ch = cov.shape[0]
    min_eig = float(np.linalg.eigvalsh(cov).min())
    if min_eig <= 0.0:
        eye = np.eye(n_ch, dtype=np.float64)
        jitter = cfg.cov_jitter_epsilon
        while jitter <= 1e-3:
            candidate = 0.5 * ((cov + jitter * eye) + (cov + jitter * eye).T)
            if float(np.linalg.eigvalsh(candidate).min()) > 0.0:
                return candidate
            jitter *= 10.0
        msg = f"EEG covariance matrix is not SPD even after jitter fallback (min_eig={min_eig})"
        raise FeatureExtractionError(msg)

    return cov
