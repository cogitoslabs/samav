"""Deterministic pure-NumPy mock PPG encoder for offline CPU and CI verification."""

from typing import Final

import numpy as np
from numpy.typing import NDArray

from samav.config.schema import EmbeddingsConfig
from samav.embeddings._adapter_utils import segment_local_zscore, validate_signal_batch
from samav.embeddings.base import EncoderMetadata, build_encoder_metadata
from samav.embeddings.eeg_mock import _extract_channel_summary_features
from samav.errors import EmbeddingError

# Domain-separation seed distinct from MockEEGEncoder (0x5A4D4156).
_PPG_MOCK_PROJECTION_SEED: Final[int] = 0x5A4D5050


class MockPPGEncoder:
    """Pure-NumPy deterministic zero-weight PPG encoder yielding non-collapsed D-dim vectors."""

    def __init__(self, cfg: EmbeddingsConfig) -> None:
        if cfg.modality != "ppg" or cfg.encoder_name != "mock":
            msg = (
                "MockPPGEncoder requires modality='ppg' and encoder_name='mock', "
                f"got modality={cfg.modality!r}, encoder_name={cfg.encoder_name!r}"
            )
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
        rng = np.random.default_rng(_PPG_MOCK_PROJECTION_SEED + input_dim)
        scale = np.float32(1.0 / np.sqrt(float(input_dim)))
        raw = rng.standard_normal((input_dim, self._cfg.embedding_dim)).astype(np.float32) * scale
        self._proj_cache[input_dim] = raw
        return raw

    def preprocess(
        self,
        ppg_signals: NDArray[np.float32],
        sample_rate_hz: int,
        channel_names: tuple[str, ...],
    ) -> NDArray[np.float32]:
        if sample_rate_hz <= 0:
            msg = f"sample_rate_hz must be positive, got {sample_rate_hz}"
            raise EmbeddingError(msg)
        arr = validate_signal_batch(ppg_signals, channel_names, modality_label="PPG")
        if self._cfg.channel_norm == "zscore":
            arr = segment_local_zscore(arr, zscore_eps=self._cfg.zscore_eps)
        return np.ascontiguousarray(arr, dtype=np.float32)

    def encode_batch(
        self,
        preprocessed_batch: NDArray[np.float32],
        channel_names: tuple[str, ...],
    ) -> NDArray[np.float32]:
        arr = validate_signal_batch(preprocessed_batch, channel_names, modality_label="PPG")
        feats = _extract_channel_summary_features(arr)
        proj = self._projection_matrix(feats.shape[1])
        out = np.ascontiguousarray(feats @ proj, dtype=np.float32)
        if not np.all(np.isfinite(out)):
            msg = "MockPPGEncoder produced non-finite embeddings"
            raise EmbeddingError(msg)
        return out
