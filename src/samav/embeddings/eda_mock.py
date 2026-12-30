"""Deterministic pure-NumPy mock EDA encoder for offline CPU and CI verification."""

from typing import Final

import numpy as np
from numpy.typing import NDArray

from samav.config.schema import EmbeddingsConfig
from samav.embeddings._adapter_utils import segment_local_zscore, validate_signal_batch
from samav.embeddings.base import EncoderMetadata, build_encoder_metadata
from samav.embeddings.eeg_mock import _extract_channel_summary_features
from samav.errors import EmbeddingError

# Domain-separation seed distinct from MockEEGEncoder (0x5A4D4156) and MockPPGEncoder (0x5A4D5050).
_EDA_MOCK_PROJECTION_SEED: Final[int] = 0x5A4D4544
_FLATLINE_BIAS_NORM: Final[float] = 0.1


class MockEDAEncoder:
    """Pure-NumPy deterministic zero-weight EDA encoder with flatline-safe non-zero bias."""

    def __init__(self, cfg: EmbeddingsConfig) -> None:
        if cfg.modality != "eda" or cfg.encoder_name != "mock":
            msg = (
                "MockEDAEncoder requires modality='eda' and encoder_name='mock', "
                f"got modality={cfg.modality!r}, encoder_name={cfg.encoder_name!r}"
            )
            raise EmbeddingError(msg)
        self._cfg = cfg
        self._meta = build_encoder_metadata(cfg)
        self._proj_cache: dict[int, NDArray[np.float32]] = {}
        bias_rng = np.random.default_rng(_EDA_MOCK_PROJECTION_SEED ^ 0xB1A5)
        raw_bias = bias_rng.standard_normal(cfg.embedding_dim).astype(np.float64)
        bias_norm = float(np.linalg.norm(raw_bias))
        self._bias = np.ascontiguousarray(
            (raw_bias / max(bias_norm, 1e-12)) * _FLATLINE_BIAS_NORM,
            dtype=np.float32,
        )

    def metadata(self) -> EncoderMetadata:
        return self._meta

    def load_weights(self) -> None:
        return None

    def _projection_matrix(self, input_dim: int) -> NDArray[np.float32]:
        cached = self._proj_cache.get(input_dim)
        if cached is not None:
            return cached
        rng = np.random.default_rng(_EDA_MOCK_PROJECTION_SEED + input_dim)
        scale = np.float32(1.0 / np.sqrt(float(input_dim)))
        raw = rng.standard_normal((input_dim, self._cfg.embedding_dim)).astype(np.float32) * scale
        self._proj_cache[input_dim] = raw
        return raw

    def preprocess(
        self,
        eda_signals: NDArray[np.float32],
        sample_rate_hz: int,
        channel_names: tuple[str, ...],
    ) -> NDArray[np.float32]:
        if sample_rate_hz <= 0:
            msg = f"sample_rate_hz must be positive, got {sample_rate_hz}"
            raise EmbeddingError(msg)
        arr = validate_signal_batch(eda_signals, channel_names, modality_label="EDA")
        if self._cfg.channel_norm == "zscore":
            arr = segment_local_zscore(arr, zscore_eps=self._cfg.zscore_eps)
        return np.ascontiguousarray(arr, dtype=np.float32)

    def encode_batch(
        self,
        preprocessed_batch: NDArray[np.float32],
        channel_names: tuple[str, ...],
    ) -> NDArray[np.float32]:
        arr = validate_signal_batch(preprocessed_batch, channel_names, modality_label="EDA")
        feats = _extract_channel_summary_features(arr)
        proj = self._projection_matrix(feats.shape[1])
        # Non-zero deterministic bias ensures all-zero flatline segments pass Gate 4 min_l2.
        out = np.ascontiguousarray(feats @ proj + self._bias, dtype=np.float32)
        if not np.all(np.isfinite(out)):
            msg = "MockEDAEncoder produced non-finite embeddings"
            raise EmbeddingError(msg)
        return out
