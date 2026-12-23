"""Frozen REVE EEG foundation encoder adapter (lazy torch/braindecode/safetensors)."""

import json
import math
from pathlib import Path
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

_DEFAULT_INIT_WINDOW_SEC: Final[int] = 30


def _lookup_reve_positions(
    positions_map: dict[str, tuple[float, float, float]],
    channel_names: tuple[str, ...],
) -> NDArray[np.float32]:
    coords: list[tuple[float, float, float]] = []
    missing: list[str] = []
    for name in channel_names:
        coord = positions_map.get(name.strip().lower())
        if coord is None:
            missing.append(name)
        else:
            coords.append(coord)
    if missing:
        msg = f"REVE positions.json missing coordinates for channels: {missing}"
        raise EmbeddingError(msg)
    return np.asarray(coords, dtype=np.float32)


def _load_positions_json(positions_path: str) -> dict[str, tuple[float, float, float]]:
    path = Path(positions_path)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        msg = f"Failed to read REVE positions.json from {positions_path}: {exc}"
        raise EmbeddingError(msg) from exc
    if not isinstance(raw, dict) or not raw:
        msg = (
            "REVE positions.json must contain a non-empty JSON object mapping "
            "channel names to [x, y, z]"
        )
        raise EmbeddingError(msg)
    parsed: dict[str, tuple[float, float, float]] = {}
    for key, val in raw.items():
        if not isinstance(key, str) or not key.strip():
            msg = f"REVE positions.json contains invalid channel key: {key!r}"
            raise EmbeddingError(msg)
        if not isinstance(val, (list, tuple)) or len(val) != 3:
            msg = f"REVE positions.json entry for {key!r} must be a 3-element coordinate list"
            raise EmbeddingError(msg)
        coords: list[float] = []
        for item in val:
            if isinstance(item, bool) or not isinstance(item, (int, float)):
                msg = (
                    f"REVE positions.json entry for {key!r} must contain numeric "
                    f"coordinates (not bool/string): {val!r}"
                )
                raise EmbeddingError(msg)
            fval = float(item)
            if not math.isfinite(fval):
                msg = f"REVE positions.json entry for {key!r} contains non-finite value: {val!r}"
                raise EmbeddingError(msg)
            coords.append(fval)
        parsed[key.strip().lower()] = (coords[0], coords[1], coords[2])
    return parsed


class ReveEncoder:
    """Frozen brain-bzh/reve-base encoder backed by braindecode and SHA-pinned safetensors."""

    def __init__(self, cfg: EmbeddingsConfig) -> None:
        if cfg.encoder_name != "reve":
            msg = f"ReveEncoder requires encoder_name='reve', got {cfg.encoder_name!r}"
            raise EmbeddingError(msg)
        self._cfg = cfg
        self._meta = build_encoder_metadata(cfg)
        self._model: Any = None
        self._positions_map: dict[str, tuple[float, float, float]] = {}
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
            or self._cfg.positions_repo_id is None
            or self._cfg.positions_revision is None
        ):
            msg = (
                "ReveEncoder requires repo_id, checkpoint_filename, checkpoint_revision, "
                "positions_repo_id, and positions_revision"
            )
            raise EmbeddingError(msg)

        if self._cfg.expected_eeg_channels is None or self._cfg.model_embed_dim is None:
            msg = "ReveEncoder requires expected_eeg_channels and model_embed_dim"
            raise EmbeddingError(msg)

        import torch
        from braindecode.models import REVE
        from huggingface_hub import hf_hub_download

        weights_path = hf_hub_download(
            repo_id=self._cfg.repo_id,
            filename=self._cfg.checkpoint_filename,
            revision=self._cfg.checkpoint_revision,
            token=hf_token,
        )
        positions_path = hf_hub_download(
            repo_id=self._cfg.positions_repo_id,
            filename="positions.json",
            revision=self._cfg.positions_revision,
            token=hf_token,
        )
        self._positions_map = _load_positions_json(positions_path)

        default_n_times = self._cfg.target_sample_rate_hz * _DEFAULT_INIT_WINDOW_SEC
        model = REVE(
            n_chans=self._cfg.expected_eeg_channels,
            n_times=default_n_times,
            sfreq=self._cfg.target_sample_rate_hz,
            embed_dim=self._cfg.model_embed_dim,
            n_outputs=self._cfg.embedding_dim,
            # braindecode 2.1.0 REVE uses overlapping patches (patch_overlap=20, step=180);
            # crop avoids zero-padded trailing patches and silences the FutureWarning.
            on_non_divisible="crop",
        )
        load_safetensors_backbone(
            model,
            weights_path,
            encoder_name="reve",
            # cls_query_token is only used by attention pooling when classifying, not features.
            allowed_unexpected_keys=frozenset({"cls_query_token"}),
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
            msg = "ReveEncoder.load_weights() must be called before encode_batch()"
            raise EmbeddingError(msg)
        arr = validate_eeg_batch(preprocessed_batch, channel_names)
        pos_arr = _lookup_reve_positions(self._positions_map, channel_names)
        # REVE tiles patches internally with overlap=20 (stride=180) and on_non_divisible="crop",
        # so all emitted patches contain real signal (do not truncate with n_samples // patch_size).
        valid_patches: int | None = None

        import torch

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
            encoder_name="reve",
            patch_axis_4d=2,
        )
