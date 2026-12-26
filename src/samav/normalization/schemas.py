"""Pure Pydantic v2 schemas and constants for P1-S10 baseline normalization."""

import math
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from samav.config.schema import (
    SAFE_IDENTIFIER_PATTERN,
    EncoderName,
    FoldCalibrationSubset,
    Modality,
    SplitProtocol,
    StrictPath,
)
from samav.data.schemas import DvcStatus

WINDOW_EMBEDDINGS_CENTERED_FILENAME: Final[str] = "window_embeddings_centered.parquet"
SUBJECT_CENTROIDS_FILENAME: Final[str] = "subject_centroids.parquet"
FOLD_STATS_FILENAME: Final[str] = "fold_stats.parquet"
NORMALIZATION_AUDIT_FILENAME: Final[str] = "normalization_audit.json"
NORM_LOCK_FILENAME: Final[str] = ".norm.lock"
SHA256_HEX_PATTERN: Final[str] = r"^[0-9a-f]{64}$"

CENTERED_EMITTED_ARTIFACTS: Final[tuple[str, ...]] = (
    WINDOW_EMBEDDINGS_CENTERED_FILENAME,
    SUBJECT_CENTROIDS_FILENAME,
    FOLD_STATS_FILENAME,
    NORMALIZATION_AUDIT_FILENAME,
)
UNCENTERED_EMITTED_ARTIFACTS: Final[tuple[str, ...]] = (
    FOLD_STATS_FILENAME,
    NORMALIZATION_AUDIT_FILENAME,
)


def _is_sha256_hex(value: str) -> bool:
    return len(value) == 64 and all(ch in "0123456789abcdef" for ch in value)


def _assert_finite(value: float, field_name: str) -> float:
    if not math.isfinite(value):
        msg = f"{field_name} must be finite, got {value!r}"
        raise ValueError(msg)
    return value


class CalibrationFallbackFold(BaseModel):
    """Audit record for a fold that fell back from calm/neutral subset to all_train."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, validate_default=True)

    protocol: SplitProtocol
    fold_id: int = Field(ge=0)
    calm_window_count: int = Field(ge=0)
    all_train_window_count: int = Field(ge=2)


class SubjectSuppressionMetrics(BaseModel):
    """Window-weighted inter-subject variance ratio (ISVR) and centroid-distance diagnostics."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, validate_default=True)

    isvr_before: float = Field(ge=0.0, le=1.0)
    isvr_after: float = Field(ge=0.0, le=1.0)
    isvr_reduction_pct: float
    centroid_dist_before: float = Field(ge=0.0)
    centroid_dist_after: float = Field(ge=0.0)
    fold_train_isvr_mean: float = Field(ge=0.0, le=1.0)

    @field_validator(
        "isvr_before",
        "isvr_after",
        "isvr_reduction_pct",
        "centroid_dist_before",
        "centroid_dist_after",
        "fold_train_isvr_mean",
    )
    @classmethod
    def _validate_finite_float(cls, value: float) -> float:
        return _assert_finite(value, "SubjectSuppressionMetrics field")


class FoldScaleSummary(BaseModel):
    """Per-(protocol, fold_id) summary statistics over fold_stats.parquet."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, validate_default=True)

    protocol: SplitProtocol
    fold_id: int = Field(ge=0)
    n_train_windows: int = Field(ge=2)
    used_fallback: bool
    mean_min: float
    mean_median: float
    mean_max: float
    std_min: float = Field(gt=0.0)
    std_median: float = Field(gt=0.0)
    std_max: float = Field(gt=0.0)
    clamped_dim_count: int = Field(ge=0)

    @field_validator(
        "mean_min",
        "mean_median",
        "mean_max",
        "std_min",
        "std_median",
        "std_max",
    )
    @classmethod
    def _validate_finite_float(cls, value: float) -> float:
        return _assert_finite(value, "FoldScaleSummary field")


class NormalizationAuditReport(BaseModel):
    """Persisted provenance, artifact parity, suppression, and zero-leakage audit report."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, validate_default=True)

    schema_version: Literal["1.0"] = "1.0"
    dataset: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)
    modality: Modality
    encoder_name: EncoderName
    is_synthetic: bool
    generated_at_utc: str = Field(min_length=1, max_length=64)
    git_sha: str = Field(min_length=1, max_length=64)
    config_hash: str = Field(pattern=SHA256_HEX_PATTERN)
    encoder_config_hash: str = Field(pattern=SHA256_HEX_PATTERN)
    manifest_sha256: str = Field(pattern=SHA256_HEX_PATTERN)
    window_ids_sha256: str = Field(pattern=SHA256_HEX_PATTERN)
    window_embeddings_sha256: str = Field(pattern=SHA256_HEX_PATTERN)
    baseline_embeddings_sha256: str | None = Field(default=None, pattern=SHA256_HEX_PATTERN)
    split_sha256_by_protocol: dict[SplitProtocol, str]
    embedding_dim: int = Field(ge=1)

    apply_subject_baseline_centering: bool
    apply_fold_local_zscore: bool
    fold_calibration_subset: FoldCalibrationSubset
    min_calibration_windows: int = Field(ge=2)
    centered_artifacts_emitted: bool
    fold_stats_emitted: Literal[True] = True
    emitted_artifacts: tuple[str, ...]

    n_subjects: int = Field(ge=1)
    n_windows: int = Field(ge=1)
    n_baselines: int = Field(ge=0)
    n_fold_stats_rows: int = Field(ge=1)
    calibration_fallback_folds: tuple[CalibrationFallbackFold, ...] = ()
    suppression: SubjectSuppressionMetrics
    fold_scale_summaries: tuple[FoldScaleSummary, ...]
    fold_max_abs_diff_mean: float = Field(ge=0.0)
    fold_max_abs_diff_std: float = Field(ge=0.0)
    centered_max_abs_diff: float | None = Field(default=None, ge=0.0)
    centered_median_dim_std: float | None = Field(default=None, ge=0.0)
    fold_min_median_dim_std: float = Field(ge=0.0)
    nan_inf_count: int = Field(ge=0)
    collapsed_subjects: tuple[str, ...] = ()

    cache_hit: bool = False
    elapsed_sec: float = Field(gt=0.0)
    dvc_status: DvcStatus
    mlflow_run_id: str | None = Field(default=None, max_length=128)
    passed: bool
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    @field_validator(
        "fold_max_abs_diff_mean",
        "fold_max_abs_diff_std",
        "fold_min_median_dim_std",
        "elapsed_sec",
    )
    @classmethod
    def _validate_finite_required_float(cls, value: float) -> float:
        return _assert_finite(value, "NormalizationAuditReport field")

    @field_validator("centered_max_abs_diff", "centered_median_dim_std")
    @classmethod
    def _validate_finite_optional_float(cls, value: float | None) -> float | None:
        if value is not None:
            return _assert_finite(value, "NormalizationAuditReport optional field")
        return None

    @model_validator(mode="after")
    def _validate_artifact_and_hash_invariants(self) -> "NormalizationAuditReport":
        if self.centered_artifacts_emitted != self.apply_subject_baseline_centering:
            msg = (
                f"centered_artifacts_emitted ({self.centered_artifacts_emitted}) must equal "
                f"apply_subject_baseline_centering ({self.apply_subject_baseline_centering})"
            )
            raise ValueError(msg)

        has_baseline_sha = self.baseline_embeddings_sha256 is not None
        if has_baseline_sha != self.apply_subject_baseline_centering:
            msg = (
                "baseline_embeddings_sha256 must be present iff "
                "apply_subject_baseline_centering is True"
            )
            raise ValueError(msg)

        expected_artifacts = (
            CENTERED_EMITTED_ARTIFACTS
            if self.centered_artifacts_emitted
            else UNCENTERED_EMITTED_ARTIFACTS
        )
        if self.emitted_artifacts != expected_artifacts:
            msg = (
                f"emitted_artifacts {self.emitted_artifacts} do not match expected "
                f"{expected_artifacts}"
            )
            raise ValueError(msg)

        if not self.split_sha256_by_protocol:
            msg = "split_sha256_by_protocol must be non-empty"
            raise ValueError(msg)
        for proto, digest in self.split_sha256_by_protocol.items():
            if not _is_sha256_hex(digest):
                msg = (
                    f"Invalid SHA-256 digest for protocol {proto!r}: "
                    f"expected 64 lowercase hex chars, got {digest!r}"
                )
                raise ValueError(msg)
        return self


class NormalizationVerificationResult(BaseModel):
    """Read-only verification outcome for a single (dataset, modality, encoder) target."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, validate_default=True)

    passed: bool
    normalized_dir: StrictPath
    audit_report: NormalizationAuditReport | None = None
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()


class MultiModalityNormalizationVerificationResult(BaseModel):
    """Aggregated JSON envelope for `samav norm verify --modality all`."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, validate_default=True)

    passed: bool
    dataset: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)
    is_synthetic: bool
    results: dict[Modality, NormalizationVerificationResult]
