"""Shared lazy-import preprocessing, token validation, and safe weight-loading helpers."""

import math
import os
from typing import Any, Final, Literal

import numpy as np
from numpy.typing import NDArray

from samav.config.schema import EmbeddingsConfig
from samav.errors import EmbeddingError

ALLOWED_HEAD_PREFIXES: Final[tuple[str, ...]] = (
    "head.",
    "final_layer.",
    "classifier.",
    "fc.",
)


def validate_hf_token_if_required(cfg: EmbeddingsConfig) -> str | None:
    """Validate HF_TOKEN in memory when cfg.requires_hf_token is True (never logs value)."""
    token = os.environ.get("HF_TOKEN", "").strip()
    if cfg.requires_hf_token and not token:
        repo = cfg.repo_id or cfg.encoder_name
        msg = (
            f"Encoder {cfg.encoder_name!r} ({repo}) requires HF_TOKEN. "
            "Accept the model license on HuggingFace Hub and export HF_TOKEN in your shell "
            "before running this command."
        )
        raise EmbeddingError(msg)
    return token or None


def validate_signal_batch(
    signals: NDArray[np.float32],
    channel_names: tuple[str, ...],
    *,
    modality_label: str = "signal",
) -> NDArray[np.float32]:
    """Validate shape (B, C, T), channel_names alignment, and finiteness."""
    arr = np.asarray(signals, dtype=np.float32)
    if arr.ndim != 3:
        msg = f"Expected 3D {modality_label} array (B, C, T), got shape {arr.shape}"
        raise EmbeddingError(msg)
    if arr.shape[0] < 1 or arr.shape[1] < 1 or arr.shape[2] < 2:
        msg = f"{modality_label} batch dimensions must be non-empty (T >= 2), got shape {arr.shape}"
        raise EmbeddingError(msg)
    if len(channel_names) != arr.shape[1]:
        msg = (
            f"channel_names length ({len(channel_names)}) must match "
            f"{modality_label} channel dimension ({arr.shape[1]})"
        )
        raise EmbeddingError(msg)
    if not np.all(np.isfinite(arr)):
        msg = f"{modality_label} signal batch contains NaN or Inf values"
        raise EmbeddingError(msg)
    return arr


def validate_eeg_batch(
    eeg_signals: NDArray[np.float32],
    channel_names: tuple[str, ...],
) -> NDArray[np.float32]:
    """Validate EEG shape (B, C, T), channel_names alignment, and finiteness."""
    return validate_signal_batch(eeg_signals, channel_names, modality_label="EEG")


def segment_local_zscore(
    arr: NDArray[np.float32],
    *,
    zscore_eps: float,
) -> NDArray[np.float32]:
    """Apply segment-local per-channel z-score normalization without cross-window stats."""
    mean = np.mean(arr, axis=-1, keepdims=True)
    std = np.std(arr, axis=-1, keepdims=True)
    denom = np.maximum(std, np.float32(zscore_eps))
    return np.asarray((arr - mean) / denom, dtype=np.float32)


def resample_poly_batch(
    arr: NDArray[np.float32],
    *,
    source_sr: int,
    target_sr: int,
) -> NDArray[np.float32]:
    """Resample (B, C, T) deterministically using reduced-ratio scipy.signal.resample_poly."""
    if source_sr <= 0 or target_sr <= 0:
        msg = f"Sample rates must be positive (source={source_sr}, target={target_sr})"
        raise EmbeddingError(msg)
    if source_sr == target_sr:
        return arr
    from scipy.signal import resample_poly

    divisor = math.gcd(target_sr, source_sr)
    up = target_sr // divisor
    down = source_sr // divisor
    resampled = resample_poly(arr.astype(np.float64, copy=False), up=up, down=down, axis=-1)
    return np.ascontiguousarray(resampled, dtype=np.float32)


def pad_to_patch_boundary(
    arr: NDArray[np.float32],
    *,
    patch_size: int,
) -> tuple[NDArray[np.float32], int]:
    """Deterministically right-pad T to a multiple of patch_size; return (padded, valid_patches)."""
    if patch_size <= 0:
        msg = f"patch_size must be positive, got {patch_size}"
        raise EmbeddingError(msg)
    n_samples = int(arr.shape[-1])
    valid_patches = math.ceil(n_samples / patch_size)
    target_len = valid_patches * patch_size
    pad_len = target_len - n_samples
    if pad_len == 0:
        return np.ascontiguousarray(arr, dtype=np.float32), valid_patches
    padded = np.pad(arr, ((0, 0), (0, 0), (0, pad_len)), mode="constant", constant_values=0.0)
    return np.ascontiguousarray(padded, dtype=np.float32), valid_patches


def bandpass_sos_batch(
    arr: NDArray[np.float32],
    *,
    sample_rate_hz: int,
    low_hz: float,
    high_hz: float,
    order: int = 2,
) -> NDArray[np.float32]:
    """Apply segment-local zero-phase Butterworth SOS bandpass filter with short-segment guard."""
    if sample_rate_hz <= 0:
        msg = f"sample_rate_hz must be positive, got {sample_rate_hz}"
        raise EmbeddingError(msg)
    nyquist_hz = 0.5 * float(sample_rate_hz)
    if not (0.0 < low_hz < high_hz < nyquist_hz):
        msg = (
            f"Invalid bandpass bounds ({low_hz}, {high_hz}) Hz for "
            f"sample_rate_hz={sample_rate_hz} (Nyquist={nyquist_hz} Hz)"
        )
        raise EmbeddingError(msg)
    if order < 1:
        msg = f"bandpass order must be >= 1, got {order}"
        raise EmbeddingError(msg)
    if arr.ndim != 3 or not np.all(np.isfinite(arr)):
        msg = "bandpass_sos_batch requires finite 3D input (B, C, T)"
        raise EmbeddingError(msg)

    n_samples = int(arr.shape[-1])
    if n_samples < 4:
        return np.ascontiguousarray(arr, dtype=np.float32)

    from scipy.signal import butter, sosfiltfilt

    sos = butter(
        order,
        [low_hz, high_hz],
        btype="bandpass",
        fs=float(sample_rate_hz),
        output="sos",
    )
    default_padlen = 3 * (2 * int(sos.shape[0]) + 1)
    padlen = min(default_padlen, n_samples - 2) if n_samples <= default_padlen else None
    filtered = sosfiltfilt(
        sos,
        arr.astype(np.float64, copy=False),
        axis=-1,
        padlen=padlen,
    )
    out = np.ascontiguousarray(filtered, dtype=np.float32)
    if not np.all(np.isfinite(out)):
        msg = "bandpass_sos_batch produced non-finite values"
        raise EmbeddingError(msg)
    return out


def expected_normwear2_encoder_keys(cfg: EmbeddingsConfig) -> frozenset[str]:
    """Compute the exact expected encoder state-dict key set for a NormWear-2 config."""
    if cfg.model_depth is None or cfg.model_fuse_freq is None or cfg.model_trainable_pe is None:
        msg = (
            "expected_normwear2_encoder_keys requires model_depth, model_fuse_freq, "
            "and model_trainable_pe"
        )
        raise EmbeddingError(msg)
    keys: set[str] = {
        "patch_embed.0.weight",
        "patch_embed.0.bias",
        "pos_embed.pe",
    }
    if cfg.model_trainable_pe:
        keys.add("pos_embed.trainable_pe")
    if cfg.model_use_cls:
        keys.add("cls_token")

    depth = cfg.model_depth
    fuse_freq = cfg.model_fuse_freq
    block_linear_suffixes = (
        "attn.qkv.weight",
        "attn.qkv.bias",
        "attn.proj.weight",
        "attn.proj.bias",
        "mlp.fc1.weight",
        "mlp.fc1.bias",
        "mlp.fc2.weight",
        "mlp.fc2.bias",
        "mlp.fc3.weight",
        "mlp.fc3.bias",
    )
    for idx in range(depth):
        prefix = f"encoder_blocks.{idx}.variate_encoder"
        keys.add(f"{prefix}.norm1.weight")
        keys.add(f"{prefix}.norm2.weight")
        for suffix in block_linear_suffixes:
            keys.add(f"{prefix}.{suffix}")

        curr_layer = depth if idx == depth - 1 else idx
        if curr_layer % fuse_freq == 0:
            fprefix = f"encoder_blocks.{idx}.cls_fusion"
            keys.add(f"{fprefix}.norm1.weight")
            keys.add(f"{fprefix}.norm1.bias")
            keys.add(f"{fprefix}.norm2.weight")
            keys.add(f"{fprefix}.norm2.bias")
            for suffix in block_linear_suffixes:
                keys.add(f"{fprefix}.{suffix}")
    return frozenset(keys)


def load_safetensors_backbone(
    model: Any,
    weights_path: str,
    *,
    encoder_name: str,
    allowed_unexpected_keys: frozenset[str] = frozenset(),
    allowed_unexpected_prefixes: tuple[str, ...] = (),
) -> None:
    """Load safetensors weights while rejecting any missing/unexpected non-head backbone key."""
    from safetensors.torch import load_file

    state_dict = load_file(weights_path, device="cpu")
    incompatible = model.load_state_dict(state_dict, strict=False)
    missing_backbone = [
        key for key in incompatible.missing_keys if not key.startswith(ALLOWED_HEAD_PREFIXES)
    ]
    unexpected_backbone = [
        key
        for key in incompatible.unexpected_keys
        if not key.startswith(ALLOWED_HEAD_PREFIXES)
        and key not in allowed_unexpected_keys
        and not key.startswith(allowed_unexpected_prefixes)
    ]
    if missing_backbone or unexpected_backbone:
        msg = (
            f"{encoder_name} checkpoint backbone mismatch: "
            f"missing={missing_backbone[:32]}, unexpected={unexpected_backbone[:32]}"
        )
        raise EmbeddingError(msg)


def resolve_torch_device_and_amp(torch_mod: Any) -> tuple[Any, str, Any]:
    """Resolve torch device, device_type, and AMP dtype using P1-S07 resolve_amp_dtype()."""
    from samav.compute.runtime import resolve_amp_dtype

    if bool(torch_mod.cuda.is_available()):
        device = torch_mod.device("cuda:0")
        device_type = "cuda"
        raw_cc = torch_mod.cuda.get_device_capability(0)
        amp_name = resolve_amp_dtype(
            cuda_available=True,
            compute_capability=(int(raw_cc[0]), int(raw_cc[1])),
            gpu_name=str(torch_mod.cuda.get_device_name(0)),
        )
        amp_dtype = torch_mod.bfloat16 if amp_name == "bfloat16" else torch_mod.float16
        return device, device_type, amp_dtype
    return torch_mod.device("cpu"), "cpu", torch_mod.float32


def pool_encoder_output(
    raw_output: Any,
    *,
    valid_patches: int | None,
    expected_dim: int,
    encoder_name: str,
    patch_axis_4d: Literal[1, 2] | None = None,
) -> NDArray[np.float32]:
    """Extract and mean-pool model features into contiguous finite float32 (B, D).

    For Braindecode dicts, patch-level keys ("features", "hidden_state", "last_hidden_state")
    are preferred over pre-pooled "embedding" so valid_patches masking is never bypassed.
    """
    tensor = raw_output
    if isinstance(raw_output, dict):
        for key in ("features", "hidden_state", "last_hidden_state", "embedding"):
            if key in raw_output:
                tensor = raw_output[key]
                break
        else:
            msg = (
                f"{encoder_name} forward() returned dict without recognized feature key: "
                f"{sorted(raw_output.keys())}"
            )
            raise EmbeddingError(msg)
    elif isinstance(raw_output, (tuple, list)) and raw_output:
        tensor = raw_output[0]

    pooled = tensor.float()
    if pooled.ndim == 4:
        if valid_patches is not None:
            if patch_axis_4d is None:
                msg = (
                    f"{encoder_name} returned 4D features {tuple(pooled.shape)} with "
                    "valid_patches set but patch_axis_4d unspecified"
                )
                raise EmbeddingError(msg)
            axis_len = int(pooled.shape[patch_axis_4d])
            if valid_patches <= 0 or valid_patches > axis_len:
                msg = (
                    f"{encoder_name} valid_patches ({valid_patches}) out of bounds for "
                    f"4D axis {patch_axis_4d} (size={axis_len})"
                )
                raise EmbeddingError(msg)
            if patch_axis_4d == 1:
                pooled = pooled[:, :valid_patches, :, :]
            else:
                pooled = pooled[:, :, :valid_patches, :]
        pooled = pooled.mean(dim=(1, 2))
    elif pooled.ndim == 3:
        if valid_patches is not None:
            axis_len = int(pooled.shape[1])
            if valid_patches <= 0 or valid_patches > axis_len:
                msg = (
                    f"{encoder_name} valid_patches ({valid_patches}) out of bounds for "
                    f"3D axis 1 (size={axis_len})"
                )
                raise EmbeddingError(msg)
            pooled = pooled[:, :valid_patches, :]
        pooled = pooled.mean(dim=1)
    elif pooled.ndim != 2:
        msg = f"{encoder_name} produced unexpected feature shape {tuple(pooled.shape)}"
        raise EmbeddingError(msg)

    arr = np.ascontiguousarray(pooled.detach().cpu().numpy(), dtype=np.float32)
    if arr.shape[1] != expected_dim:
        msg = f"{encoder_name} produced embedding dim {arr.shape[1]}, expected {expected_dim}"
        raise EmbeddingError(msg)
    if not np.all(np.isfinite(arr)):
        msg = f"{encoder_name} produced non-finite embeddings"
        raise EmbeddingError(msg)
    return arr
