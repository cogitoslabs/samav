"""Frozen EDAMAME / UME EDA foundation encoder adapter (lazy torch/safetensors/scipy)."""

from pathlib import Path
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from samav.config.schema import EmbeddingsConfig
from samav.embeddings._adapter_utils import (
    decompose_eda_tonic_phasic,
    expected_edamame_encoder_specs,
    load_safetensors_backbone,
    resample_poly_batch,
    resolve_torch_device_and_amp,
    segment_local_zscore,
    validate_hf_token_if_required,
    validate_signal_batch,
)
from samav.embeddings.base import EncoderMetadata, build_encoder_metadata
from samav.embeddings.verifier import compute_file_sha256
from samav.errors import EmbeddingError

_MIN_RESAMPLED_LEN: Final[int] = 8


class EdamameEncoder:
    """Frozen PCC-Lab-USI/UME-eda-foundation-model encoder backed by audited pure PyTorch."""

    def __init__(self, cfg: EmbeddingsConfig) -> None:
        if cfg.modality != "eda" or cfg.encoder_name != "edamame":
            msg = (
                "EdamameEncoder requires modality='eda' and encoder_name='edamame', "
                f"got modality={cfg.modality!r}, encoder_name={cfg.encoder_name!r}"
            )
            raise EmbeddingError(msg)
        self._cfg = cfg
        self._meta = build_encoder_metadata(cfg)
        self._model: Any = None
        self._device: Any = None
        self._device_type: str = "cpu"
        self._amp_dtype: Any = None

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
            or self._cfg.weights_sha256 is None
        ):
            msg = (
                "EdamameEncoder requires repo_id, checkpoint_filename, "
                "checkpoint_revision, and weights_sha256"
            )
            raise EmbeddingError(msg)

        import torch
        from huggingface_hub import hf_hub_download

        from samav.embeddings._edamame_backbone import build_edamame_backbone

        weights_path = Path(
            hf_hub_download(
                repo_id=self._cfg.repo_id,
                filename=self._cfg.checkpoint_filename,
                revision=self._cfg.checkpoint_revision,
                token=hf_token,
            )
        )
        # HuggingFace Hub caches on Linux/Colab/AWS Spot store snapshots/<rev>/...
        # as symlinks to ../../blobs/<sha256>; hash and load the resolved blob file
        # while keeping compute_file_sha256() strict for SAMAV data/audit files.
        try:
            resolved_weights_path = weights_path.resolve(strict=True)
        except (OSError, RuntimeError) as exc:
            msg = f"Failed to resolve edamame weights path {weights_path}: {exc}"
            raise EmbeddingError(msg) from exc
        if not resolved_weights_path.is_file():
            msg = f"Resolved edamame weights path is not a regular file: {resolved_weights_path}"
            raise EmbeddingError(msg)

        actual_sha256 = compute_file_sha256(resolved_weights_path)
        if actual_sha256 != self._cfg.weights_sha256:
            msg = (
                "edamame model.safetensors SHA-256 mismatch: "
                f"actual={actual_sha256}, expected={self._cfg.weights_sha256}"
            )
            raise EmbeddingError(msg)

        model = build_edamame_backbone(self._cfg)
        expected_specs = expected_edamame_encoder_specs(self._cfg)
        load_safetensors_backbone(
            model,
            str(resolved_weights_path),
            encoder_name="edamame",
            expected_specs=expected_specs,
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
        eda_signals: NDArray[np.float32],
        sample_rate_hz: int,
        channel_names: tuple[str, ...],
    ) -> NDArray[np.float32]:
        arr = validate_signal_batch(eda_signals, channel_names, modality_label="EDA")
        if len(channel_names) != 1:
            msg = f"EdamameEncoder expects exactly 1 raw EDA channel, got {len(channel_names)}"
            raise EmbeddingError(msg)
        if self._cfg.eda_tonic_cutoff_hz is None:
            msg = "EdamameEncoder requires eda_tonic_cutoff_hz to be configured"
            raise EmbeddingError(msg)

        arr = resample_poly_batch(
            arr,
            source_sr=sample_rate_hz,
            target_sr=self._cfg.target_sample_rate_hz,
        )
        if int(arr.shape[-1]) < _MIN_RESAMPLED_LEN:
            msg = (
                f"Resampled EDA segment length ({arr.shape[-1]}) must be >= {_MIN_RESAMPLED_LEN} "
                f"at {self._cfg.target_sample_rate_hz} Hz"
            )
            raise EmbeddingError(msg)
        if self._cfg.channel_norm == "zscore":
            arr = segment_local_zscore(arr, zscore_eps=self._cfg.zscore_eps)
        return decompose_eda_tonic_phasic(
            arr,
            sample_rate_hz=self._cfg.target_sample_rate_hz,
            tonic_cutoff_hz=self._cfg.eda_tonic_cutoff_hz,
            order=self._cfg.bandpass_order,
        )

    def encode_batch(
        self,
        preprocessed_batch: NDArray[np.float32],
        channel_names: tuple[str, ...],
    ) -> NDArray[np.float32]:
        if self._model is None:
            msg = "EdamameEncoder.load_weights() must be called before encode_batch()"
            raise EmbeddingError(msg)
        if len(channel_names) != 1:
            msg = f"EdamameEncoder expects 1 raw EDA channel name, got {len(channel_names)}"
            raise EmbeddingError(msg)
        expected_in_ch = self._cfg.model_in_channels
        arr = np.asarray(preprocessed_batch, dtype=np.float32)
        if arr.ndim != 3:
            msg = f"Expected 3D preprocessed EDA array (B, {expected_in_ch}, T), got {arr.shape}"
            raise EmbeddingError(msg)
        if arr.shape[0] < 1 or arr.shape[1] != expected_in_ch or arr.shape[2] < _MIN_RESAMPLED_LEN:
            msg = (
                f"Preprocessed EDA shape {arr.shape} invalid; expected "
                f"(B>=1, {expected_in_ch}, T>={_MIN_RESAMPLED_LEN})"
            )
            raise EmbeddingError(msg)
        if not np.all(np.isfinite(arr)):
            msg = "Preprocessed EDA batch contains NaN or Inf values"
            raise EmbeddingError(msg)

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
            embedded = self._model(x_tensor)

        out = np.ascontiguousarray(embedded.float().detach().cpu().numpy(), dtype=np.float32)
        expected_shape = (int(arr.shape[0]), self._cfg.embedding_dim)
        if out.shape != expected_shape:
            msg = f"edamame produced shape {out.shape}, expected {expected_shape}"
            raise EmbeddingError(msg)
        if not np.all(np.isfinite(out)):
            msg = "edamame produced non-finite embeddings"
            raise EmbeddingError(msg)
        return out
