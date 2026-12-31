"""Pure-NumPy bounded F32 .safetensors reader & TeacherFusionNet eval forward pass."""

import hashlib
import json
import math
import struct
from collections.abc import Mapping
from pathlib import Path
from typing import Final, Literal

import numpy as np
from numpy.typing import NDArray

from samav.config.schema import Modality
from samav.errors import EvaluationError

GeluMode = Literal["exact_erf", "tanh_approx"]

_MAX_HEADER_BYTES: Final[int] = 1_048_576
_MIN_SAFETENSORS_BYTES: Final[int] = 9
_PICKLE_MAGIC_PREFIX: Final[bytes] = b"\x80"
_ZIP_MAGIC_PREFIX: Final[bytes] = b"PK"
_LAYER_NORM_EPS: Final[float] = 1e-5
_TANH_GELU_COEFF: Final[float] = math.sqrt(2.0 / math.pi)
_INV_SQRT2: Final[float] = 1.0 / math.sqrt(2.0)


def expected_teacher_tensor_shapes(
    modalities: tuple[Modality, ...],
    modality_dims: Mapping[Modality, int],
    *,
    proj_dim: int,
    latent_dim: int,
) -> dict[str, tuple[int, ...]]:
    """Return exact expected TeacherFusionNet state_dict tensor names and shapes."""
    shapes: dict[str, tuple[int, ...]] = {}
    for mod in modalities:
        in_dim = int(modality_dims[mod])
        shapes[f"projectors.{mod}.0.weight"] = (proj_dim, in_dim)
        shapes[f"projectors.{mod}.0.bias"] = (proj_dim,)
        shapes[f"projectors.{mod}.1.weight"] = (proj_dim,)
        shapes[f"projectors.{mod}.1.bias"] = (proj_dim,)
    fused_in = len(modalities) * proj_dim
    shapes["fusion.0.weight"] = (latent_dim, fused_in)
    shapes["fusion.0.bias"] = (latent_dim,)
    shapes["fusion.1.weight"] = (latent_dim,)
    shapes["fusion.1.bias"] = (latent_dim,)
    shapes["fusion.4.weight"] = (latent_dim, latent_dim)
    shapes["fusion.4.bias"] = (latent_dim,)
    shapes["fusion.5.weight"] = (latent_dim,)
    shapes["fusion.5.bias"] = (latent_dim,)
    shapes["head_valence.weight"] = (1, latent_dim)
    shapes["head_valence.bias"] = (1,)
    shapes["head_arousal.weight"] = (1, latent_dim)
    shapes["head_arousal.bias"] = (1,)
    return shapes


def _is_strict_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _check_no_symlink_chain(
    path: Path,
    *,
    label: str,
    stop_at: Path | None = None,
) -> None:
    if path.is_symlink():
        msg = f"Refusing symlink {label}: {path}"
        raise EvaluationError(msg)
    if stop_at is None:
        return
    resolved_stop = stop_at.resolve()
    for parent in path.parents:
        if parent.is_symlink():
            msg = f"Refusing symlink parent in {label}: {parent}"
            raise EvaluationError(msg)
        if parent.resolve() == resolved_stop:
            break


def read_verified_f32_safetensors(
    path: Path,
    *,
    expected_sha256: str,
    max_bytes: int,
    expected_shapes: Mapping[str, tuple[int, ...]],
    trusted_root: Path | None = None,
) -> dict[str, NDArray[np.float32]]:
    """Read, SHA-256-verify, and strictly validate a float32 .safetensors checkpoint."""
    _check_no_symlink_chain(path, label="checkpoint", stop_at=trusted_root)
    if not path.is_file():
        msg = f"Missing checkpoint file: {path}"
        raise EvaluationError(msg)
    size = path.stat().st_size
    if size < _MIN_SAFETENSORS_BYTES:
        msg = f"Checkpoint file too small ({size} bytes): {path}"
        raise EvaluationError(msg)
    if size > max_bytes:
        msg = f"Checkpoint file exceeds max_bytes ({size} > {max_bytes}): {path}"
        raise EvaluationError(msg)

    raw = path.read_bytes()
    if len(raw) > max_bytes:
        msg = f"Checkpoint file exceeds max_bytes ({len(raw)} > {max_bytes}): {path}"
        raise EvaluationError(msg)
    if raw.startswith(_PICKLE_MAGIC_PREFIX) or raw.startswith(_ZIP_MAGIC_PREFIX):
        msg = f"Refusing legacy pickle/ZIP checkpoint format: {path}"
        raise EvaluationError(msg)

    actual_sha = hashlib.sha256(raw).hexdigest()
    if actual_sha != expected_sha256:
        msg = (
            f"Checkpoint SHA-256 mismatch for {path}: expected {expected_sha256}, got {actual_sha}"
        )
        raise EvaluationError(msg)

    (header_len,) = struct.unpack_from("<Q", raw, 0)
    if header_len < 1 or header_len > _MAX_HEADER_BYTES:
        msg = f"Invalid safetensors header_len ({header_len}) in {path}"
        raise EvaluationError(msg)
    data_start = 8 + header_len
    if data_start > len(raw):
        msg = f"Truncated safetensors header in {path}"
        raise EvaluationError(msg)

    try:
        header = json.loads(raw[8:data_start].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        msg = f"Malformed safetensors JSON header in {path}: {exc}"
        raise EvaluationError(msg) from exc

    if not isinstance(header, dict):
        msg = f"Safetensors header must be a JSON object in {path}"
        raise EvaluationError(msg)

    tensor_entries = {k: v for k, v in header.items() if k != "__metadata__"}
    if set(tensor_entries.keys()) != set(expected_shapes.keys()):
        missing = sorted(set(expected_shapes.keys()) - set(tensor_entries.keys()))
        extra = sorted(set(tensor_entries.keys()) - set(expected_shapes.keys()))
        msg = f"Checkpoint tensor key mismatch in {path}: missing={missing}, extra={extra}"
        raise EvaluationError(msg)

    data_region = raw[data_start:]
    data_region_len = len(data_region)
    parsed_spans: list[tuple[int, int, str]] = []
    tensors: dict[str, NDArray[np.float32]] = {}

    for key, meta in tensor_entries.items():
        if not isinstance(meta, dict):
            msg = f"Invalid tensor metadata for {key!r} in {path}"
            raise EvaluationError(msg)
        if meta.get("dtype") != "F32":
            msg = f"Tensor {key!r} must have dtype='F32', got {meta.get('dtype')!r}"
            raise EvaluationError(msg)
        raw_shape = meta.get("shape")
        if not isinstance(raw_shape, list) or not all(
            _is_strict_int(d) and d > 0 for d in raw_shape
        ):
            msg = f"Tensor {key!r} has invalid shape {raw_shape!r} in {path}"
            raise EvaluationError(msg)
        shape = tuple(int(d) for d in raw_shape)
        if shape != expected_shapes[key]:
            msg = (
                f"Tensor {key!r} shape mismatch in {path}: "
                f"got {shape}, expected {expected_shapes[key]}"
            )
            raise EvaluationError(msg)
        offsets = meta.get("data_offsets")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or not _is_strict_int(offsets[0])
            or not _is_strict_int(offsets[1])
        ):
            msg = f"Tensor {key!r} has invalid data_offsets {offsets!r} in {path}"
            raise EvaluationError(msg)
        start_off, end_off = int(offsets[0]), int(offsets[1])
        expected_nbytes = math.prod(shape) * 4
        if (
            start_off < 0
            or end_off <= start_off
            or end_off > data_region_len
            or (end_off - start_off) != expected_nbytes
        ):
            msg = (
                f"Tensor {key!r} offset bounds invalid ({start_off}, {end_off}) "
                f"for expected {expected_nbytes} bytes in {path}"
            )
            raise EvaluationError(msg)
        parsed_spans.append((start_off, end_off, key))
        arr = np.frombuffer(
            data_region,
            dtype="<f4",
            count=math.prod(shape),
            offset=start_off,
        ).reshape(shape)
        arr_copy = np.ascontiguousarray(arr, dtype=np.float32)
        if not bool(np.all(np.isfinite(arr_copy))):
            msg = f"Tensor {key!r} contains NaN or Inf values in {path}"
            raise EvaluationError(msg)
        tensors[key] = arr_copy

    parsed_spans.sort(key=lambda item: item[0])
    cursor = 0
    for start_off, end_off, key in parsed_spans:
        if start_off != cursor:
            msg = (
                f"Non-contiguous or overlapping data_offsets at tensor {key!r} in {path}: "
                f"got {start_off}, expected {cursor}"
            )
            raise EvaluationError(msg)
        cursor = end_off
    if cursor != data_region_len:
        msg = f"Trailing unreferenced bytes in safetensors data region: {path}"
        raise EvaluationError(msg)

    return tensors


def _layer_norm_f32(
    x: NDArray[np.float32],
    weight: NDArray[np.float32],
    bias: NDArray[np.float32],
    *,
    eps: float = _LAYER_NORM_EPS,
) -> NDArray[np.float32]:
    x64 = x.astype(np.float64, copy=False)
    mean = np.mean(x64, axis=-1, keepdims=True)
    var = np.var(x64, axis=-1, keepdims=True, ddof=0)
    normed = (x64 - mean) / np.sqrt(var + eps)
    out = normed * weight.astype(np.float64) + bias.astype(np.float64)
    return np.ascontiguousarray(out, dtype=np.float32)


def _gelu_f32(x: NDArray[np.float32], *, gelu_mode: GeluMode) -> NDArray[np.float32]:
    x64 = x.astype(np.float64, copy=False)
    if gelu_mode == "exact_erf":
        # Vectorize math.erf without scipy dependency.
        erf_vec = np.fromiter(
            (math.erf(v) for v in (x64 * _INV_SQRT2).ravel()),
            dtype=np.float64,
            count=x64.size,
        ).reshape(x64.shape)
        out = 0.5 * x64 * (1.0 + erf_vec)
    else:
        out = 0.5 * x64 * (1.0 + np.tanh(_TANH_GELU_COEFF * (x64 + 0.044715 * (x64**3))))
    return np.ascontiguousarray(out, dtype=np.float32)


def sigmoid_f64(logits: NDArray[np.float64]) -> NDArray[np.float64]:
    """Numerically stable float64 sigmoid."""
    x = np.asarray(logits, dtype=np.float64)
    pos = x >= 0.0
    out = np.empty_like(x, dtype=np.float64)
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    exp_x = np.exp(x[~pos])
    out[~pos] = exp_x / (1.0 + exp_x)
    return np.clip(out, 0.0, 1.0)


def forward_teacher_numpy(
    inputs: Mapping[Modality, NDArray[np.float32]],
    state: Mapping[str, NDArray[np.float32]],
    *,
    modalities: tuple[Modality, ...],
    gelu_mode: GeluMode,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Run TeacherFusionNet.eval() forward pass in pure NumPy, returning float64 logits."""
    projected: list[NDArray[np.float32]] = []
    for mod in modalities:
        h = np.asarray(inputs[mod], dtype=np.float32) @ state[f"projectors.{mod}.0.weight"].T
        h = h + state[f"projectors.{mod}.0.bias"]
        h = _layer_norm_f32(
            h,
            state[f"projectors.{mod}.1.weight"],
            state[f"projectors.{mod}.1.bias"],
        )
        projected.append(_gelu_f32(h, gelu_mode=gelu_mode))

    fused = np.concatenate(projected, axis=-1)
    h1 = fused @ state["fusion.0.weight"].T + state["fusion.0.bias"]
    h1 = _layer_norm_f32(h1, state["fusion.1.weight"], state["fusion.1.bias"])
    h1 = _gelu_f32(h1, gelu_mode=gelu_mode)
    h2 = h1 @ state["fusion.4.weight"].T + state["fusion.4.bias"]
    lt = _layer_norm_f32(h2, state["fusion.5.weight"], state["fusion.5.bias"])

    logit_v = (lt @ state["head_valence.weight"].T + state["head_valence.bias"]).reshape(-1)
    logit_a = (lt @ state["head_arousal.weight"].T + state["head_arousal.bias"]).reshape(-1)
    return (
        np.ascontiguousarray(logit_v, dtype=np.float64),
        np.ascontiguousarray(logit_a, dtype=np.float64),
    )
