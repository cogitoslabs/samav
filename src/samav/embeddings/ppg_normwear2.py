"""Frozen NormWear-2 PPG foundation encoder adapter (lazy torch/safetensors/scipy)."""

from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from samav.config.schema import EmbeddingsConfig
from samav.embeddings._adapter_utils import (
    bandpass_sos_batch,
    load_safetensors_backbone,
    pad_to_patch_boundary,
    resample_poly_batch,
    resolve_torch_device_and_amp,
    segment_local_zscore,
    validate_hf_token_if_required,
    validate_signal_batch,
)
from samav.embeddings.base import EncoderMetadata, build_encoder_metadata
from samav.errors import EmbeddingError

_NORMWEAR2_IGNORED_PREFIXES: Final[tuple[str, ...]] = (
    "decoder_blocks.",
    "decoder_embed.",
    "decoder_out.",
    "decoder_pos_embed.",
)
_NORMWEAR2_IGNORED_KEYS: Final[frozenset[str]] = frozenset({"mask_token"})


class NormWear2Encoder:
    """Frozen mosaic-laboratory/normwear2 PPG encoder backed by audited pure PyTorch."""

    def __init__(self, cfg: EmbeddingsConfig) -> None:
        if cfg.modality != "ppg" or cfg.encoder_name != "normwear2":
            msg = (
                "NormWear2Encoder requires modality='ppg' and encoder_name='normwear2', "
                f"got modality={cfg.modality!r}, encoder_name={cfg.encoder_name!r}"
            )
            raise EmbeddingError(msg)
        self._cfg = cfg
        self._meta = build_encoder_metadata(cfg)
        self._model: Any = None
        self._device: Any = None
        self._device_type: str = "cpu"
        self._amp_dtype: Any = None
        self._last_valid_patches: int | None = None

    def metadata(self) -> EncoderMetadata:
        return self._meta

    def load_weights(self) -> None:
        if self._model is not None:
            return
        hf_token = validate_hf_token_if_required(self._cfg)
        if (
            self._cfg.repo_id is None
            or self._cfg.checkpoint_filename is None
            or self._cfg.checkpoint_revision is None
        ):
            msg = "NormWear2Encoder requires repo_id, checkpoint_filename, and checkpoint_revision"
            raise EmbeddingError(msg)

        import torch
        from huggingface_hub import hf_hub_download

        from samav.embeddings._normwear2_backbone import build_normwear2_backbone

        weights_path = hf_hub_download(
            repo_id=self._cfg.repo_id,
            filename=self._cfg.checkpoint_filename,
            revision=self._cfg.checkpoint_revision,
            token=hf_token,
        )
        model = build_normwear2_backbone(self._cfg)
        load_safetensors_backbone(
            model,
            weights_path,
            encoder_name="normwear2",
            allowed_unexpected_keys=_NORMWEAR2_IGNORED_KEYS,
            allowed_unexpected_prefixes=_NORMWEAR2_IGNORED_PREFIXES,
        )

        device, device_type, amp_dtype = resolve_torch_device_and_amp(torch)
        model.eval()
        for param in model.parameters():
            param.requires_grad_(False)
        model.to(device)

        self._model = model
        self._device = device
        self._device_type = device_type
        self._amp_dtype = amp_dtype

    def preprocess(
        self,
        ppg_signals: NDArray[np.float32],
        sample_rate_hz: int,
        channel_names: tuple[str, ...],
    ) -> NDArray[np.float32]:
        arr = validate_signal_batch(ppg_signals, channel_names, modality_label="PPG")
        arr = resample_poly_batch(
            arr,
            source_sr=sample_rate_hz,
            target_sr=self._cfg.target_sample_rate_hz,
        )
        if self._cfg.bandpass_low_hz is not None and self._cfg.bandpass_high_hz is not None:
            arr = bandpass_sos_batch(
                arr,
                sample_rate_hz=self._cfg.target_sample_rate_hz,
                low_hz=self._cfg.bandpass_low_hz,
                high_hz=self._cfg.bandpass_high_hz,
                order=self._cfg.bandpass_order,
            )
        if self._cfg.channel_norm == "zscore":
            arr = segment_local_zscore(arr, zscore_eps=self._cfg.zscore_eps)
        padded, valid_patches = pad_to_patch_boundary(arr, patch_size=self._cfg.patch_size)
        if (
            self._cfg.model_max_in_length is not None
            and valid_patches > self._cfg.model_max_in_length
        ):
            msg = (
                f"Segment patch count ({valid_patches}) exceeds "
                f"model_max_in_length ({self._cfg.model_max_in_length})"
            )
            raise EmbeddingError(msg)
        self._last_valid_patches = valid_patches
        return padded

    def encode_batch(
        self,
        preprocessed_batch: NDArray[np.float32],
        channel_names: tuple[str, ...],
    ) -> NDArray[np.float32]:
        if self._model is None:
            msg = "NormWear2Encoder.load_weights() must be called before encode_batch()"
            raise EmbeddingError(msg)
        arr = validate_signal_batch(preprocessed_batch, channel_names, modality_label="PPG")
        n_samples = int(arr.shape[-1])
        if n_samples % self._cfg.patch_size != 0:
            msg = (
                f"Preprocessed PPG length ({n_samples}) must be divisible by "
                f"patch_size ({self._cfg.patch_size})"
            )
            raise EmbeddingError(msg)
        n_patches = n_samples // self._cfg.patch_size
        if self._cfg.model_max_in_length is not None and n_patches > self._cfg.model_max_in_length:
            msg = (
                f"Preprocessed PPG patch count ({n_patches}) exceeds "
                f"model_max_in_length ({self._cfg.model_max_in_length})"
            )
            raise EmbeddingError(msg)
        valid_patches = (
            self._last_valid_patches
            if self._last_valid_patches is not None and 1 <= self._last_valid_patches <= n_patches
            else n_patches
        )

        import torch

        x_tensor = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)).to(self._device)
        with (
            torch.inference_mode(),
            torch.autocast(
                device_type=self._device_type,
                dtype=self._amp_dtype,
                enabled=(self._device_type == "cuda"),
            ),
        ):
            features = self._model.forward_features(x_tensor)  # (B, nvar, P, E)
            pooled = features[:, :, :valid_patches, :].float().mean(dim=2).flatten(start_dim=1)

        out = np.ascontiguousarray(pooled.detach().cpu().numpy(), dtype=np.float32)
        expected_shape = (int(arr.shape[0]), self._cfg.embedding_dim)
        if out.shape != expected_shape:
            msg = f"normwear2 produced shape {out.shape}, expected {expected_shape}"
            raise EmbeddingError(msg)
        if not np.all(np.isfinite(out)):
            msg = "normwear2 produced non-finite embeddings"
            raise EmbeddingError(msg)
        return out
