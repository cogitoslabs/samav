"""Deterministic pure-NumPy mock EEG encoder for offline CPU and CI verification."""

from typing import Final

import numpy as np
from numpy.typing import NDArray

from samav.config.schema import EmbeddingsConfig
from samav.embeddings._adapter_utils import segment_local_zscore, validate_eeg_batch
from samav.embeddings.base import EncoderMetadata, build_encoder_metadata
from samav.errors import EmbeddingError

_MOCK_PROJECTION_SEED: Final[int] = 0x5A4D4156
_FEATURES_PER_CHANNEL: Final[int] = 8


def _extract_channel_summary_features(batch: NDArray[np.float32]) -> NDArray[np.float32]:
    """Extract 8 deterministic segment-local features per channel: stats + 4 FFT log-bands."""
    n_batch, n_ch, n_time = batch.shape
    mean_v = np.mean(batch, axis=-1)
    std_v = np.std(batch, axis=-1)
    rms_v = np.sqrt(np.mean(np.square(batch), axis=-1))

    left = batch[:, :, :-1]
    right = batch[:, :, 1:]
    num = np.sum(left * right, axis=-1)
    den = np.sqrt(np.sum(np.square(left), axis=-1) * np.sum(np.square(right), axis=-1))
    lag1 = np.where(den > 1e-12, num / np.maximum(den, 1e-12), 0.0)

    spectrum = np.square(np.abs(np.fft.rfft(batch, axis=-1)))
    n_freq = spectrum.shape[-1]
    edges = np.linspace(0, n_freq, num=5, dtype=np.int64)
    bands: list[NDArray[np.float32]] = []
    for idx in range(4):
        start = int(edges[idx])
        stop = max(int(edges[idx + 1]), start + 1)
        stop = min(stop, n_freq)
        band_slice = spectrum[:, :, start:stop] if start < n_freq else spectrum[:, :, -1:]
        band_energy = np.log1p(np.mean(band_slice, axis=-1))
        bands.append(np.asarray(band_energy, dtype=np.float32))

    stacked = np.stack(
        [
            np.asarray(mean_v, dtype=np.float32),
            np.asarray(std_v, dtype=np.float32),
            np.asarray(rms_v, dtype=np.float32),
            np.asarray(lag1, dtype=np.float32),
            *bands,
        ],
        axis=-1,
    )
    if n_time < 4:
        stacked = np.nan_to_num(stacked, nan=0.0, posinf=0.0, neginf=0.0)
    return np.ascontiguousarray(stacked.reshape(n_batch, n_ch * _FEATURES_PER_CHANNEL))


class MockEEGEncoder:
    """Pure-NumPy deterministic zero-weight encoder yielding non-collapsed D-dim vectors."""

    def __init__(self, cfg: EmbeddingsConfig) -> None:
        if cfg.encoder_name != "mock":
            msg = f"MockEEGEncoder requires encoder_name='mock', got {cfg.encoder_name!r}"
            raise EmbeddingError(msg)
        self._cfg = cfg
        self._meta = build_encoder_metadata(cfg)
        self._proj_cache: dict[int, NDArray[np.float32]] = {}

    def metadata(self) -> EncoderMetadata:
        return self._meta

    def load_weights(self) -> None:
        return None

    def _projection_matrix(self, input_dim: int) -> NDArray[np.float32]:
        cached = self._proj_cache.get(input_dim)
        if cached is not None:
            return cached
        rng = np.random.default_rng(_MOCK_PROJECTION_SEED + input_dim)
        scale = np.float32(1.0 / np.sqrt(float(input_dim)))
        raw = rng.standard_normal((input_dim, self._cfg.embedding_dim)).astype(np.float32) * scale
        self._proj_cache[input_dim] = raw
        return raw

    def preprocess(
        self,
        eeg_signals: NDArray[np.float32],
        sample_rate_hz: int,
        channel_names: tuple[str, ...],
    ) -> NDArray[np.float32]:
        if sample_rate_hz <= 0:
            msg = f"sample_rate_hz must be positive, got {sample_rate_hz}"
            raise EmbeddingError(msg)
        arr = validate_eeg_batch(eeg_signals, channel_names)
        if self._cfg.channel_norm == "zscore":
            arr = segment_local_zscore(arr, zscore_eps=self._cfg.zscore_eps)
        return np.ascontiguousarray(arr, dtype=np.float32)

    def encode_batch(
        self,
        preprocessed_batch: NDArray[np.float32],
        channel_names: tuple[str, ...],
    ) -> NDArray[np.float32]:
        arr = validate_eeg_batch(preprocessed_batch, channel_names)
        feats = _extract_channel_summary_features(arr)
        proj = self._projection_matrix(feats.shape[1])
        projected = feats @ proj
        out = np.ascontiguousarray(projected, dtype=np.float32)
        if not np.all(np.isfinite(out)):
            msg = "MockEEGEncoder produced non-finite embeddings"
            raise EmbeddingError(msg)
        return out
