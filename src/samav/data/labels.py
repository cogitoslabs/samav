"""Locked SAM binarization, non-destructive neutral-band masks, and 4-quadrant mapping."""

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

from samav.data.schemas import Quadrant
from samav.errors import DataVerificationError


@dataclass(frozen=True, slots=True)
class MappedSamLabels:
    """Float32-canonicalized SAM ratings and derived binary/quadrant/neutral labels."""

    valence_raw: float
    arousal_raw: float
    valence_bin: Literal[0, 1]
    arousal_bin: Literal[0, 1]
    quadrant: Quadrant
    is_neutral_valence: bool
    is_neutral_arousal: bool


def binarize_sam(value: float, *, cutoff: float, high_inclusive: bool) -> Literal[0, 1]:
    """Binarize a scalar SAM rating using the locked cutoff and inclusivity rule."""
    if high_inclusive:
        return 1 if value >= cutoff else 0
    return 1 if value > cutoff else 0


def map_quadrant(valence_bin: Literal[0, 1], arousal_bin: Literal[0, 1]) -> Quadrant:
    """Map binary (valence, arousal) labels into the 4 canonical emotion quadrants."""
    if valence_bin == 1 and arousal_bin == 1:
        return "HAHV"
    if valence_bin == 0 and arousal_bin == 1:
        return "HALV"
    if valence_bin == 1 and arousal_bin == 0:
        return "LAHV"
    return "LALV"


def _to_validated_float32(
    value: float,
    *,
    name: str,
    sam_min: float,
    sam_max: float,
) -> float:
    """Validate finiteness and range, then cast to float32 to match persisted manifest values."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        msg = f"SAM {name} must be numeric, got {type(value).__name__}"
        raise DataVerificationError(msg)
    numeric = float(value)
    if not math.isfinite(numeric):
        msg = f"SAM {name} must be finite, got {value!r}"
        raise DataVerificationError(msg)
    if numeric < sam_min or numeric > sam_max:
        msg = f"SAM {name} rating {numeric} outside [{sam_min}, {sam_max}]"
        raise DataVerificationError(msg)
    return float(np.float32(numeric))


def map_sam_labels(
    valence: float,
    arousal: float,
    *,
    cutoff: float,
    high_inclusive: bool,
    neutral_low: float,
    neutral_high: float,
    sam_min: float,
    sam_max: float,
) -> MappedSamLabels:
    """Validate SAM ratings, cast to float32, and derive binary/quadrant/neutral labels."""
    val_f32 = _to_validated_float32(valence, name="valence", sam_min=sam_min, sam_max=sam_max)
    aro_f32 = _to_validated_float32(arousal, name="arousal", sam_min=sam_min, sam_max=sam_max)

    cutoff_f32 = float(np.float32(cutoff))
    neutral_low_f32 = float(np.float32(neutral_low))
    neutral_high_f32 = float(np.float32(neutral_high))

    valence_bin = binarize_sam(val_f32, cutoff=cutoff_f32, high_inclusive=high_inclusive)
    arousal_bin = binarize_sam(aro_f32, cutoff=cutoff_f32, high_inclusive=high_inclusive)
    quadrant = map_quadrant(valence_bin, arousal_bin)

    return MappedSamLabels(
        valence_raw=val_f32,
        arousal_raw=aro_f32,
        valence_bin=valence_bin,
        arousal_bin=arousal_bin,
        quadrant=quadrant,
        is_neutral_valence=neutral_low_f32 <= val_f32 <= neutral_high_f32,
        is_neutral_arousal=neutral_low_f32 <= aro_f32 <= neutral_high_f32,
    )
