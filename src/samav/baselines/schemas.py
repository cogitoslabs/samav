"""Strict Pydantic v2 schemas for frozen OOF predictions, baseline summaries, and UI scores."""

from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field

from samav.config.schema import (
    MAX_SEED,
    MIN_SEED,
    SAFE_IDENTIFIER_PATTERN,
    BaselineModelName,
    BaselineTarget,
    SplitProtocol,
)
from samav.data.schemas import SUBJECT_ID_PATTERN, DvcStatus

BASELINE_PROTOCOLS: Final[tuple[SplitProtocol, ...]] = ("loso", "lso", "bi_disjoint")
BASELINE_MODELS: Final[tuple[BaselineModelName, ...]] = (
    "eeg_classical",
    "peripheral_classical",
    "multimodal_classical",
)
BASELINE_TARGETS: Final[tuple[BaselineTarget, ...]] = ("valence", "arousal", "stress")
OOF_COLUMNS: Final[tuple[str, ...]] = (
    "protocol",
    "model_name",
    "target",
    "fold_id",
    "window_id",
    "subject_id",
    "y_true",
    "y_prob",
    "y_pred",
)


class OofPrediction(BaseModel):
    """Single out-of-fold test prediction row consumed by P1-S12 bootstrap significance."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    protocol: SplitProtocol
    model_name: BaselineModelName
    target: BaselineTarget
    fold_id: int = Field(ge=0)
    window_id: int = Field(ge=0)
    subject_id: str = Field(pattern=SUBJECT_ID_PATTERN)
    y_true: Literal[0, 1]
    y_prob: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    y_pred: Literal[0, 1]


class ConfusionMatrixCounts(BaseModel):
    """Binary confusion matrix counts ``[[tn, fp], [fn, tp]]``."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    tn: int = Field(ge=0)
    fp: int = Field(ge=0)
    fn: int = Field(ge=0)
    tp: int = Field(ge=0)


class BaselineMetricEntry(BaseModel):
    """Pooled out-of-fold evaluation metrics for one (protocol, model_name, target) tuple."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    protocol: SplitProtocol
    model_name: BaselineModelName
    target: BaselineTarget
    num_folds: int = Field(ge=3)
    n_test_samples: int = Field(ge=1)
    n_subjects: int = Field(ge=1)
    balanced_accuracy: float = Field(ge=0.0, le=1.0)
    macro_f1: float = Field(ge=0.0, le=1.0)
    auroc: float = Field(ge=0.0, le=1.0)
    confusion_matrix: ConfusionMatrixCounts


class BaselineSummary(BaseModel):
    """Summary manifest of all 27 classical baseline evaluations and provenance hashes."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    schema_version: Literal["1.0"] = "1.0"
    dataset: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)
    is_synthetic: bool
    generated_at_utc: str = Field(min_length=1)
    git_sha: str = Field(min_length=1)
    config_hash: str = Field(min_length=1)
    feature_config_hash: str = Field(min_length=1)
    seed: int = Field(ge=MIN_SEED, le=MAX_SEED)
    manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    split_sha256_by_protocol: dict[SplitProtocol, str]
    oof_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    entries: tuple[BaselineMetricEntry, ...]
    dvc_status: DvcStatus
    passed: bool
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()


class BaselineVerificationResult(BaseModel):
    """Read-only verification result for frozen classical baseline outputs."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    dataset: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)
    is_synthetic: bool
    passed: bool
    oof_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    entry_count: int = Field(ge=0)
    oof_row_count: int = Field(ge=0)
    dvc_status: DvcStatus
    summary: BaselineSummary | None = None
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()


class SubjectModelScore(BaseModel):
    """Per-subject Balanced Accuracy score (with single-class fallback flag) for UI boxplots."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    protocol: SplitProtocol
    target: BaselineTarget
    model_name: BaselineModelName
    subject_id: str = Field(pattern=SUBJECT_ID_PATTERN)
    n_samples: int = Field(ge=1)
    balanced_accuracy: float = Field(ge=0.0, le=1.0)
    single_class: bool = False
