"""Pure-Python + NumPy wire-compatible F32 .safetensors writer and bounded header verifier."""

import json
import math
import os
import struct
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Final

import numpy as np
from numpy.typing import NDArray

from samav.config.schema import Modality
from samav.errors import TeacherError

DEFAULT_MAX_HEADER_BYTES: Final[int] = 1_048_576
_F32_BYTES: Final[int] = 4


def expected_checkpoint_tensor_shapes(
    modalities: tuple[Modality, ...],
    modality_dims: Mapping[Modality, int],
    *,
    proj_dim: int,
    latent_dim: int,
) -> dict[str, tuple[int, ...]]:
    """Return exact expected F32 state-dict tensor keys and shapes for TeacherFusionNet."""
    shapes: dict[str, tuple[int, ...]] = {}
    for modality in modalities:
        if modality not in modality_dims:
            msg = f"Missing embedding dimension for modality {modality!r}"
            raise TeacherError(msg)
        emb_dim = modality_dims[modality]
        shapes[f"projectors.{modality}.0.weight"] = (proj_dim, emb_dim)
        shapes[f"projectors.{modality}.0.bias"] = (proj_dim,)
        shapes[f"projectors.{modality}.1.weight"] = (proj_dim,)
        shapes[f"projectors.{modality}.1.bias"] = (proj_dim,)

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


def expected_param_count(
    modalities: tuple[Modality, ...],
    modality_dims: Mapping[Modality, int],
    *,
    proj_dim: int,
    latent_dim: int,
) -> int:
    """Compute exact parameter count for TeacherFusionNet without importing torch."""
    shapes = expected_checkpoint_tensor_shapes(
        modalities,
        modality_dims,
        proj_dim=proj_dim,
        latent_dim=latent_dim,
    )
    return sum(math.prod(shape) for shape in shapes.values())


def write_f32_safetensors(
    path: Path,
    tensors: Mapping[str, NDArray[np.float32]],
    *,
    metadata: Mapping[str, str] | None = None,
) -> Path:
    """Atomically write finite F32 tensors into a wire-compatible .safetensors file."""
    if path.is_symlink() or path.parent.is_symlink():
        msg = f"Refusing symlink checkpoint path: {path}"
        raise TeacherError(msg)
    if not tensors:
        msg = "Cannot write empty safetensors file"
        raise TeacherError(msg)

    header: dict[str, object] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in sorted(metadata.items())}

    raw_chunks: list[bytes] = []
    offset = 0
    for name in sorted(tensors):
        arr = np.ascontiguousarray(tensors[name], dtype="<f4")
        if not bool(np.all(np.isfinite(arr))):
            msg = f"Refusing to write non-finite tensor {name!r} to {path}"
            raise TeacherError(msg)
        raw = arr.tobytes(order="C")
        end_offset = offset + len(raw)
        header[name] = {
            "dtype": "F32",
            "shape": list(arr.shape),
            "data_offsets": [offset, end_offset],
        }
        raw_chunks.append(raw)
        offset = end_offset

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    if len(header_bytes) > DEFAULT_MAX_HEADER_BYTES:
        msg = (
            f"Safetensors header exceeds max_header_bytes "
            f"({len(header_bytes)} > {DEFAULT_MAX_HEADER_BYTES})"
        )
        raise TeacherError(msg)

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    try:
        with tmp_path.open("wb") as handle:
            handle.write(struct.pack("<Q", len(header_bytes)))
            handle.write(header_bytes)
            for chunk in raw_chunks:
                handle.write(chunk)
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)
    return path


def _parse_and_validate_header(
    path: Path,
    *,
    max_bytes: int,
    max_header_bytes: int = DEFAULT_MAX_HEADER_BYTES,
    expected_shapes: Mapping[str, tuple[int, ...]] | None = None,
) -> tuple[int, dict[str, tuple[tuple[int, ...], int, int]]]:
    """Validate file bounds, binary prefix, JSON header, offsets, and optional shapes."""
    if path.is_symlink() or path.parent.is_symlink():
        msg = f"Refusing symlink checkpoint file: {path}"
        raise TeacherError(msg)
    if not path.is_file():
        msg = f"Missing checkpoint file: {path}"
        raise TeacherError(msg)
    file_size = path.stat().st_size
    if file_size < 9:
        msg = f"Corrupt checkpoint file (too small: {file_size} bytes): {path}"
        raise TeacherError(msg)
    if file_size > max_bytes:
        msg = f"Checkpoint file exceeds max_checkpoint_bytes ({file_size} > {max_bytes}): {path}"
        raise TeacherError(msg)

    with path.open("rb") as handle:
        prefix = handle.read(8)
        if len(prefix) != 8:
            msg = f"Unable to read 8-byte safetensors header length: {path}"
            raise TeacherError(msg)
        if prefix[:2] == b"PK" or prefix[0] == 0x80:
            msg = f"Refusing legacy-serialization or ZIP header in checkpoint file: {path}"
            raise TeacherError(msg)
        header_len = int(struct.unpack("<Q", prefix)[0])
        if header_len == 0 or header_len > max_header_bytes:
            msg = (
                f"Invalid safetensors header length {header_len} "
                f"(allowed 1..{max_header_bytes}): {path}"
            )
            raise TeacherError(msg)
        if 8 + header_len > file_size:
            msg = (
                f"Safetensors header length ({header_len}) exceeds file size ({file_size}): {path}"
            )
            raise TeacherError(msg)
        header_bytes = handle.read(header_len)

    if len(header_bytes) != header_len:
        msg = f"Truncated safetensors header in {path}"
        raise TeacherError(msg)
    if header_bytes[:1] == b"\x80" or header_bytes[:4] == b"PK\x03\x04":
        msg = f"Refusing legacy-serialization or ZIP header in checkpoint file: {path}"
        raise TeacherError(msg)

    try:
        raw_header = json.loads(header_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        msg = f"Invalid UTF-8 JSON header in safetensors file {path}: {exc}"
        raise TeacherError(msg) from exc

    if not isinstance(raw_header, dict):
        msg = f"Safetensors header must be a JSON object in {path}"
        raise TeacherError(msg)

    data_region_bytes = file_size - (8 + header_len)
    parsed_entries: dict[str, tuple[tuple[int, ...], int, int]] = {}
    intervals: list[tuple[int, int, str]] = []

    for key, val in raw_header.items():
        if not isinstance(key, str):
            msg = f"Non-string key in safetensors header: {path}"
            raise TeacherError(msg)
        if key == "__metadata__":
            if not isinstance(val, dict) or not all(
                isinstance(mk, str) and isinstance(mv, str) for mk, mv in val.items()
            ):
                msg = f"Invalid __metadata__ block in safetensors header: {path}"
                raise TeacherError(msg)
            continue
        if not isinstance(val, dict):
            msg = f"Invalid tensor entry {key!r} in safetensors header: {path}"
            raise TeacherError(msg)
        dtype = val.get("dtype")
        shape_raw = val.get("shape")
        offsets_raw = val.get("data_offsets")
        if dtype != "F32":
            msg = f"Unsupported dtype {dtype!r} for tensor {key!r} (expected 'F32'): {path}"
            raise TeacherError(msg)
        if (
            not isinstance(shape_raw, list)
            or not shape_raw
            or not all(isinstance(d, int) and not isinstance(d, bool) and d >= 0 for d in shape_raw)
        ):
            msg = f"Invalid shape {shape_raw!r} for tensor {key!r}: {path}"
            raise TeacherError(msg)
        if (
            not isinstance(offsets_raw, list)
            or len(offsets_raw) != 2
            or not all(isinstance(o, int) and not isinstance(o, bool) for o in offsets_raw)
        ):
            msg = f"Invalid data_offsets {offsets_raw!r} for tensor {key!r}: {path}"
            raise TeacherError(msg)

        shape = tuple(int(d) for d in shape_raw)
        start, end = int(offsets_raw[0]), int(offsets_raw[1])
        expected_nbytes = _F32_BYTES * math.prod(shape)
        if start < 0 or end < start or end > data_region_bytes:
            msg = (
                f"Out-of-bounds data_offsets [{start}, {end}] for tensor {key!r} "
                f"(data region {data_region_bytes} bytes): {path}"
            )
            raise TeacherError(msg)
        if (end - start) != expected_nbytes:
            msg = (
                f"Byte length mismatch for tensor {key!r}: offset span {end - start} != "
                f"{expected_nbytes} (F32 shape {shape}): {path}"
            )
            raise TeacherError(msg)

        parsed_entries[key] = (shape, start, end)
        intervals.append((start, end, key))

    if not parsed_entries:
        msg = f"Safetensors file contains zero tensors: {path}"
        raise TeacherError(msg)

    intervals.sort(key=lambda item: (item[0], item[1]))
    cursor = 0
    for start, end, key in intervals:
        if start != cursor:
            msg = (
                f"Non-contiguous or overlapping data_offsets at tensor {key!r} "
                f"(expected start {cursor}, got {start}): {path}"
            )
            raise TeacherError(msg)
        cursor = end
    if cursor != data_region_bytes:
        msg = (
            f"Safetensors payload size mismatch: tensor data ends at {cursor}, "
            f"file data region is {data_region_bytes} bytes: {path}"
        )
        raise TeacherError(msg)

    if expected_shapes is not None:
        actual_keys = set(parsed_entries.keys())
        expected_keys = set(expected_shapes.keys())
        if actual_keys != expected_keys:
            missing = sorted(expected_keys - actual_keys)
            extra = sorted(actual_keys - expected_keys)
            msg = f"Checkpoint tensor key mismatch in {path}: missing={missing}, extra={extra}"
            raise TeacherError(msg)
        for key, exp_shape in expected_shapes.items():
            got_shape = parsed_entries[key][0]
            if got_shape != exp_shape:
                msg = (
                    f"Checkpoint tensor {key!r} shape mismatch in {path}: "
                    f"got {got_shape}, expected {exp_shape}"
                )
                raise TeacherError(msg)

    return 8 + header_len, parsed_entries


def inspect_safetensors_header(
    path: Path,
    *,
    max_bytes: int,
    max_header_bytes: int = DEFAULT_MAX_HEADER_BYTES,
    expected_shapes: Mapping[str, tuple[int, ...]] | None = None,
) -> dict[str, tuple[int, ...]]:
    """Validate a .safetensors header & byte bounds and return {tensor_name: shape}."""
    _, parsed = _parse_and_validate_header(
        path,
        max_bytes=max_bytes,
        max_header_bytes=max_header_bytes,
        expected_shapes=expected_shapes,
    )
    return {name: entry[0] for name, entry in parsed.items()}


def read_f32_safetensors(
    path: Path,
    *,
    max_bytes: int,
    max_header_bytes: int = DEFAULT_MAX_HEADER_BYTES,
    expected_shapes: Mapping[str, tuple[int, ...]] | None = None,
) -> dict[str, NDArray[np.float32]]:
    """Validate header and read all finite F32 tensors into contiguous NumPy arrays."""
    data_start, parsed = _parse_and_validate_header(
        path,
        max_bytes=max_bytes,
        max_header_bytes=max_header_bytes,
        expected_shapes=expected_shapes,
    )
    with path.open("rb") as handle:
        handle.seek(data_start)
        payload = handle.read()

    result: dict[str, NDArray[np.float32]] = {}
    for name, (shape, start, end) in parsed.items():
        arr = np.frombuffer(payload[start:end], dtype="<f4").reshape(shape).astype(np.float32)
        if not bool(np.all(np.isfinite(arr))):
            msg = f"Checkpoint tensor {name!r} contains NaN or Inf values in {path}"
            raise TeacherError(msg)
        result[name] = np.ascontiguousarray(arr, dtype=np.float32)
    return result
