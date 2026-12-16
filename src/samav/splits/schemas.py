"""Strict Pydantic v2 and PyArrow schemas for leak-free split manifests and audits."""

from typing import Final, Literal

import pyarrow as pa
from pydantic import BaseModel, ConfigDict, Field, field_validator

from samav.config.schema import (
    MAX_SEED,
    MIN_SEED,
    SAFE_IDENTIFIER_PATTERN,
    BiDisjointMode,
    SplitProtocol,
)
from samav.data.schemas import DvcStatus, Quadrant

SplitRole = Literal["train", "val", "test", "excluded"]

ACTIVE_SPLIT_ROLES: Final[tuple[Literal["train", "val", "test"], ...]] = (
    "train",
    "val",
    "test",
)
VALID_SPLIT_ROLES: Final[frozenset[str]] = frozenset({"train", "val", "test", "excluded"})
SPLIT_COLUMNS: Final[tuple[str, ...]] = ("protocol", "fold_id", "window_id", "role")
QUADRANTS: Final[tuple[Quadrant, ...]] = ("HAHV", "HALV", "LAHV", "LALV")
ROLE_HEATMAP_CODES: Final[dict[str, int]] = {
    "absent": -1,
    "excluded": 0,
    "train": 1,
    "val": 2,
    "test": 3,
}

SPLIT_ARROW_SCHEMA: Final[pa.Schema] = pa.schema(
    [
        pa.field("protocol", pa.string(), nullable=False),
        pa.field("fold_id", pa.int32(), nullable=False),
        pa.field("window_id", pa.int64(), nullable=False),
        pa.field("role", pa.string(), nullable=False),
    ]
)


class SplitRow(BaseModel):
    """Strict Pydantic v2 contract for a single row in a split Parquet manifest."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    protocol: SplitProtocol
    fold_id: int = Field(ge=0)
    window_id: int = Field(ge=0)
    role: SplitRole


class RoleClassStats(BaseModel):
    """Per-role window, entity, and label distribution counts within a fold."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    window_count: int = Field(ge=0)
    subject_count: int = Field(ge=0)
    stimulus_count: int = Field(ge=0)
    valence_pos_count: int = Field(ge=0)
    valence_neg_count: int = Field(ge=0)
    arousal_pos_count: int = Field(ge=0)
    arousal_neg_count: int = Field(ge=0)
    quadrant_counts: dict[Quadrant, int]

    @field_validator("quadrant_counts")
    @classmethod
    def _validate_quadrant_counts(cls, counts: dict[Quadrant, int]) -> dict[Quadrant, int]:
        """Ensure all four quadrants are present with non-negative counts."""
        if set(counts.keys()) != set(QUADRANTS):
            msg = (
                f"quadrant_counts must contain exact keys {QUADRANTS}, got {sorted(counts.keys())}"
            )
            raise ValueError(msg)
        for key, value in counts.items():
            if value < 0:
                msg = f"quadrant_counts[{key!r}] must be >= 0, got {value}"
                raise ValueError(msg)
        return counts


class FoldAuditSummary(BaseModel):
    """Per-fold role breakdown and excluded cross-strip count."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    fold_id: int = Field(ge=0)
    train: RoleClassStats
    val: RoleClassStats
    test: RoleClassStats
    excluded_window_count: int = Field(ge=0)


class ProtocolAuditSummary(BaseModel):
    """Leakage gate verification summary and deterministic hash for one protocol."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    protocol: SplitProtocol
    filename: str = Field(min_length=1)
    file_bytes: int = Field(ge=0)
    num_folds: int = Field(ge=0)
    split_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    window_leaks: int = Field(ge=0)
    trial_leaks: int = Field(ge=0)
    subject_leaks: int = Field(ge=0)
    stimulus_leaks: int = Field(ge=0)
    passed: bool
    errors: tuple[str, ...]
    folds: tuple[FoldAuditSummary, ...]


class SplitAuditReport(BaseModel):
    """Top-level audit report persisted as split_audit.json."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    schema_version: Literal["1.0"] = "1.0"
    dataset: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)
    is_synthetic: bool
    generated_at_utc: str = Field(min_length=1)
    git_sha: str = Field(min_length=1)
    config_hash: str = Field(min_length=1)
    seed: int = Field(ge=MIN_SEED, le=MAX_SEED)
    bi_disjoint_mode: BiDisjointMode
    manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    manifest_window_count: int = Field(ge=0)
    manifest_subject_count: int = Field(ge=0)
    manifest_stimulus_count: int = Field(ge=0)
    protocols: dict[SplitProtocol, ProtocolAuditSummary]
    dvc_status: DvcStatus
    passed: bool
    errors: tuple[str, ...]
    warnings: tuple[str, ...]


class FoldHeatmapData(BaseModel):
    """Pure precomputed Subject x Stimulus role-code and window-count grid for UI rendering."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    fold_id: int = Field(ge=0)
    subject_ids: tuple[str, ...]
    stimulus_ids: tuple[int, ...]
    role_codes: tuple[tuple[int, ...], ...]
    window_counts: tuple[tuple[int, ...], ...]
