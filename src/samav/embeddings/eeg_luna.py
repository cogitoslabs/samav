"""Frozen LUNA EEG foundation encoder adapter (lazy torch/braindecode/safetensors)."""

from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from samav.config.schema import EmbeddingsConfig
from samav.embeddings._adapter_utils import (
    load_safetensors_backbone,
    pad_to_patch_boundary,
    pool_encoder_output,
    resample_poly_batch,
    resolve_torch_device_and_amp,
    segment_local_zscore,
    validate_eeg_batch,
    validate_hf_token_if_required,
)
from samav.embeddings.base import EncoderMetadata, build_encoder_metadata
from samav.errors import EmbeddingError

# Standard 10-20 3D head coordinates (meters, unit-sphere scaled) for DEAP's 32 EEG channels.
_DEFAULT_INIT_WINDOW_SEC: Final[int] = 30
_STANDARD_1020_COORDS_3D: Final[dict[str, tuple[float, float, float]]] = {
    "fp1": (-0.0294, 0.0839, -0.0069),
    "af3": (-0.0337, 0.0768, 0.0212),
    "f3": (-0.0502, 0.0531, 0.0422),
    "f7": (-0.0703, 0.0425, -0.0114),
    "fc5": (-0.0772, 0.0186, 0.0245),
    "fc1": (-0.0341, 0.0260, 0.0799),
    "c3": (-0.0654, -0.0116, 0.0644),
    "t7": (-0.0842, -0.0160, -0.0150),
    "cp5": (-0.0795, -0.0466, 0.0234),
    "cp1": (-0.0355, -0.0473, 0.0785),
    "p3": (-0.0530, -0.0679, 0.0431),
    "p7": (-0.0724, -0.0734, -0.0025),
    "po3": (-0.0365, -0.0885, 0.0229),
    "o1": (-0.0294, -0.1124, 0.0088),
    "oz": (0.0001, -0.1149, 0.0147),
    "pz": (0.0003, -0.0811, 0.0826),
    "fp2": (0.0299, 0.0849, -0.0071),
    "af4": (0.0357, 0.0777, 0.0220),
    "fz": (0.0003, 0.0585, 0.0665),
    "f4": (0.0518, 0.0543, 0.0409),
    "f8": (0.0730, 0.0444, -0.0120),
    "fc6": (0.0795, 0.0218, 0.0232),
    "fc2": (0.0348, 0.0264, 0.0788),
    "cz": (0.0004, -0.0092, 0.1002),
    "c4": (0.0671, -0.0109, 0.0636),
    "t8": (0.0851, -0.0138, -0.0155),
    "cp6": (0.0815, -0.0441, 0.0227),
    "cp2": (0.0361, -0.0468, 0.0778),
    "p4": (0.0557, -0.0676, 0.0431),
    "p8": (0.0730, -0.0731, -0.0025),
    "po4": (0.0368, -0.0881, 0.0225),
    "o2": (0.0298, -0.1122, 0.0088),
}


def resolve_luna_channel_positions(
    channel_names: tuple[str, ...],
) -> list[tuple[float, float, float]]:
    """Map canonical 10-20 channel names to 3D coordinates; raise on unmapped channels."""
    positions: list[tuple[float, float, float]] = []
    missing: list[str] = []
    for name in channel_names:
        coord = _STANDARD_1020_COORDS_3D.get(name.strip().lower())
        if coord is None:
            missing.append(name)
        else:
            positions.append(coord)
    if missing:
        msg = f"LUNA channel coordinate lookup failed for unmapped channels: {missing}"
        raise EmbeddingError(msg)
    return positions


class LunaEncoder:
    """Frozen PulpBio/LUNA encoder backed by braindecode and SHA-pinned safetensors."""

    def __init__(self, cfg: EmbeddingsConfig) -> None:
        if cfg.encoder_name != "luna":
            msg = f"LunaEncoder requires encoder_name='luna', got {cfg.encoder_name!r}"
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
        ):
            msg = "LunaEncoder requires repo_id, checkpoint_filename, and checkpoint_revision"
            raise EmbeddingError(msg)

        if (
            self._cfg.expected_eeg_channels is None
            or self._cfg.model_embed_dim is None
            or self._cfg.model_num_queries is None
            or self._cfg.model_depth is None
        ):
            msg = (
                "LunaEncoder requires expected_eeg_channels, model_embed_dim, "
                "model_num_queries, and model_depth"
            )
            raise EmbeddingError(msg)

        import torch
        from braindecode.models import LUNA
        from huggingface_hub import hf_hub_download

        weights_path = hf_hub_download(
            repo_id=self._cfg.repo_id,
            filename=self._cfg.checkpoint_filename,
            revision=self._cfg.checkpoint_revision,
            token=hf_token,
        )
        default_n_times = self._cfg.target_sample_rate_hz * _DEFAULT_INIT_WINDOW_SEC
        model = LUNA(
            n_chans=self._cfg.expected_eeg_channels,
            n_times=default_n_times,
            sfreq=self._cfg.target_sample_rate_hz,
            patch_size=self._cfg.patch_size,
            embed_dim=self._cfg.model_embed_dim,
            num_queries=self._cfg.model_num_queries,
            depth=self._cfg.model_depth,
            # PulpBio/LUNA pretrained safetensors are self-supervised (n_outputs=0),
            # including decoder_head.* and channel_emb.* modules.
            n_outputs=0,
        )
        load_safetensors_backbone(model, weights_path, encoder_name="luna")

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
        eeg_signals: NDArray[np.float32],
        sample_rate_hz: int,
        channel_names: tuple[str, ...],
    ) -> NDArray[np.float32]:
        arr = validate_eeg_batch(eeg_signals, channel_names)
        arr = resample_poly_batch(
            arr,
            source_sr=sample_rate_hz,
            target_sr=self._cfg.target_sample_rate_hz,
        )
        if self._cfg.channel_norm == "zscore":
            arr = segment_local_zscore(arr, zscore_eps=self._cfg.zscore_eps)
        padded, _valid_patches = pad_to_patch_boundary(arr, patch_size=self._cfg.patch_size)
        return padded

    def encode_batch(
        self,
        preprocessed_batch: NDArray[np.float32],
        channel_names: tuple[str, ...],
    ) -> NDArray[np.float32]:
        if self._model is None:
            msg = "LunaEncoder.load_weights() must be called before encode_batch()"
            raise EmbeddingError(msg)
        arr = validate_eeg_batch(preprocessed_batch, channel_names)
        positions = resolve_luna_channel_positions(channel_names)
        n_samples = int(arr.shape[-1])
        valid_patches = (
            n_samples // self._cfg.patch_size if n_samples % self._cfg.patch_size == 0 else None
        )

        import torch

        pos_arr = np.asarray(positions, dtype=np.float32)
        pos_tensor = (
            torch.from_numpy(pos_arr).unsqueeze(0).expand(arr.shape[0], -1, -1).to(self._device)
        )
        x_tensor = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)).to(self._device)

        with (
            torch.inference_mode(),
            torch.autocast(
                device_type=self._device_type,
                dtype=self._amp_dtype,
                enabled=(self._device_type == "cuda"),
            ),
        ):
            output = self._model(
                x_tensor,
                pos=pos_tensor,
                return_features=True,
            )

        return pool_encoder_output(
            output,
            valid_patches=valid_patches,
            expected_dim=self._cfg.embedding_dim,
            encoder_name="luna",
            patch_axis_4d=1,
        )
