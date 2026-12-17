"""Strict Pydantic v2 schemas for Track A vs. Track B leakage audit reports."""

import math
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from samav.config.schema import MAX_SEED, MIN_SEED, SAFE_IDENTIFIER_PATTERN

_DELTA_TOLERANCE = 1e-9


class TrackMetrics(BaseModel):
    """Pooled out-of-fold classification metrics for one track and one binary target."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    accuracy: float = Field(ge=0.0, le=1.0)
    macro_f1: float = Field(ge=0.0, le=1.0)
    auroc: float = Field(ge=0.0, le=1.0)
    n_test_windows: int = Field(ge=1)


class TargetTrackComparison(BaseModel):
    """Side-by-side Track A (leaky) vs. Track B (bi-disjoint) metrics for a single target."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    track_a: TrackMetrics
    track_b: TrackMetrics


class TrackABReport(BaseModel):
    """Persisted JSON contract for data/audits/<dataset>/track_ab_report.json."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    schema_version: Literal["1.0"] = "1.0"
    dataset: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)
    is_synthetic: bool
    generated_at_utc: str = Field(min_length=1)
    git_sha: str = Field(min_length=1)
    config_hash: str = Field(min_length=1)
    seed: int = Field(ge=MIN_SEED, le=MAX_SEED)
    manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    bi_disjoint_split_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    track_a_num_folds: int = Field(ge=3)
    track_b_num_folds: int = Field(ge=0)
    n_features: int = Field(ge=2)
    track_a_gate_caught_leak: bool
    track_a_gate_reason: str | None = None
    track_b_gate_passed: bool
    track_b_gate_reason: str | None = None
    valence: TargetTrackComparison
    arousal: TargetTrackComparison
    delta_accuracy_valence: float
    delta_auroc_valence: float
    delta_accuracy_arousal: float
    delta_auroc_arousal: float
    min_inflation_delta_acc: float = Field(gt=0.0, lt=1.0)
    leakage_inflation_detected: bool
    passed: bool
    errors: tuple[str, ...]
    warnings: tuple[str, ...]

    @model_validator(mode="after")
    def _validate_self_consistency(self) -> "TrackABReport":
        """Verify finiteness, exact delta arithmetic, and boolean verdict invariants."""
        float_fields = (
            ("valence.track_a.accuracy", self.valence.track_a.accuracy),
            ("valence.track_a.macro_f1", self.valence.track_a.macro_f1),
            ("valence.track_a.auroc", self.valence.track_a.auroc),
            ("valence.track_b.accuracy", self.valence.track_b.accuracy),
            ("valence.track_b.macro_f1", self.valence.track_b.macro_f1),
            ("valence.track_b.auroc", self.valence.track_b.auroc),
            ("arousal.track_a.accuracy", self.arousal.track_a.accuracy),
            ("arousal.track_a.macro_f1", self.arousal.track_a.macro_f1),
            ("arousal.track_a.auroc", self.arousal.track_a.auroc),
            ("arousal.track_b.accuracy", self.arousal.track_b.accuracy),
            ("arousal.track_b.macro_f1", self.arousal.track_b.macro_f1),
            ("arousal.track_b.auroc", self.arousal.track_b.auroc),
            ("delta_accuracy_valence", self.delta_accuracy_valence),
            ("delta_auroc_valence", self.delta_auroc_valence),
            ("delta_accuracy_arousal", self.delta_accuracy_arousal),
            ("delta_auroc_arousal", self.delta_auroc_arousal),
            ("min_inflation_delta_acc", self.min_inflation_delta_acc),
        )
        for name, val in float_fields:
            if not math.isfinite(val):
                msg = f"Field {name} must be finite, got {val!r}"
                raise ValueError(msg)

        delta_checks = (
            (
                "delta_accuracy_valence",
                self.delta_accuracy_valence,
                self.valence.track_a.accuracy - self.valence.track_b.accuracy,
            ),
            (
                "delta_auroc_valence",
                self.delta_auroc_valence,
                self.valence.track_a.auroc - self.valence.track_b.auroc,
            ),
            (
                "delta_accuracy_arousal",
                self.delta_accuracy_arousal,
                self.arousal.track_a.accuracy - self.arousal.track_b.accuracy,
            ),
            (
                "delta_auroc_arousal",
                self.delta_auroc_arousal,
                self.arousal.track_a.auroc - self.arousal.track_b.auroc,
            ),
        )
        for name, actual, expected in delta_checks:
            if abs(actual - expected) > _DELTA_TOLERANCE:
                msg = f"{name} mismatch: expected {expected:.12g}, got {actual:.12g}"
                raise ValueError(msg)

        expected_inflation = (
            self.delta_accuracy_valence > self.min_inflation_delta_acc
            or self.delta_accuracy_arousal > self.min_inflation_delta_acc
        )
        if self.leakage_inflation_detected != expected_inflation:
            msg = (
                "leakage_inflation_detected inconsistent with deltas and "
                f"min_inflation_delta_acc ({self.min_inflation_delta_acc})"
            )
            raise ValueError(msg)

        expected_passed = (
            self.track_a_gate_caught_leak
            and self.track_b_gate_passed
            and self.leakage_inflation_detected
            and not self.errors
        )
        if self.passed != expected_passed:
            msg = "passed flag inconsistent with gate verdicts, inflation detection, and errors"
            raise ValueError(msg)

        return self


class AuditVerificationResult(BaseModel):
    """Read-only verification result returned by verify_track_ab_report."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    report_path: Path
    bi_disjoint_path: Path
    passed: bool
    report: TrackABReport | None = None
    live_bi_disjoint_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
