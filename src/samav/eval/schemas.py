"""Pure Pydantic v2 schemas and constants for P1-S12 Gate 1 statistical evaluation."""

import math
from pathlib import Path
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from samav.config.schema import (
    SAFE_IDENTIFIER_PATTERN,
    BaselineModelName,
    BaselineTarget,
    CheckpointType,
    ConcordanceAggregationMode,
    ConcordanceMetricName,
    EncoderName,
    EvalCandidateMode,
    EvalCheckpointType,
    EvalMetricName,
    EvalModelName,
    EvalReferenceTeacherMode,
    FoldCalibrationSubset,
    Gate1CandidateModeChoice,
    IdentityProbeStage,
    Modality,
    ModelAlias,
    SplitProtocol,
    StrictPath,
    TeacherMode,
    TeacherModelName,
    TeacherTrainerName,
    TransferMode,
    validate_safe_rel_posix_path,
)
from samav.data.schemas import DvcStatus

BOOTSTRAP_FILENAME: Final[str] = "bootstrap_comparisons.parquet"
CONCORDANCE_FILENAME: Final[str] = "concordance_audit.parquet"
EVAL_AUDIT_FILENAME: Final[str] = "eval_audit.json"
EVAL_EXPECTED_FILES: Final[frozenset[str]] = frozenset(
    {BOOTSTRAP_FILENAME, CONCORDANCE_FILENAME, EVAL_AUDIT_FILENAME}
)
SHA256_HEX_PATTERN: Final[str] = r"^[0-9a-f]{64}$"

EVAL_PROTOCOLS: Final[tuple[SplitProtocol, ...]] = ("loso", "lso", "bi_disjoint")
EVAL_TARGETS: Final[tuple[BaselineTarget, ...]] = ("valence", "arousal", "stress")
TEACHER_CHECKPOINTS: Final[tuple[CheckpointType, ...]] = ("vk", "final")

TEACHER_MODE_TO_MODEL_NAME: Final[dict[str, EvalModelName]] = {
    "multimodal": "multimodal_teacher",
    "eeg_only": "eeg_only_teacher",
    "full_multimodal": "full_multimodal_teacher",
}


def eval_lock_path(eval_dir: Path, candidate_mode: EvalCandidateMode) -> Path:
    """Return the sibling lockfile path outside eval_dir so eval_dir stays orphan-free."""
    return eval_dir.parent / f".{candidate_mode}.eval.lock"


def _is_sha256_hex(value: str) -> bool:
    return len(value) == 64 and all(ch in "0123456789abcdef" for ch in value)


def _assert_finite(value: float, field_name: str) -> float:
    if not math.isfinite(value):
        msg = f"{field_name} must be finite, got {value!r}"
        raise ValueError(msg)
    return value


class UpstreamModalityProvenance(BaseModel):
    """Self-contained reader for one modality's provenance inside teacher_audit.json."""

    model_config = ConfigDict(strict=True, extra="ignore", frozen=True)

    modality: str = Field(min_length=1)
    encoder_name: str = Field(min_length=1)
    input_parquet_sha256: str = Field(pattern=SHA256_HEX_PATTERN)
    fold_stats_sha256: str = Field(pattern=SHA256_HEX_PATTERN)
    norm_audit_config_hash: str = Field(pattern=SHA256_HEX_PATTERN)


class UpstreamTeacherProvenance(BaseModel):
    """Self-contained reader for P1-S11/P1-S13 teacher_audit.json (no samav.teacher import)."""

    model_config = ConfigDict(strict=True, extra="ignore", frozen=True)

    dataset: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)
    mode: str = Field(min_length=1)
    model_name: str = Field(min_length=1)
    trainer: str = Field(min_length=1)
    modalities: tuple[str, ...]
    modality_provenance: dict[str, UpstreamModalityProvenance]
    is_synthetic: bool
    n_subjects: int = Field(ge=1)
    n_windows: int = Field(ge=1)
    manifest_sha256: str = Field(pattern=SHA256_HEX_PATTERN)
    split_sha256_by_protocol: dict[SplitProtocol, str]
    oof_sha256: str = Field(pattern=SHA256_HEX_PATTERN)
    passed: bool

    @model_validator(mode="after")
    def _validate_digests(self) -> "UpstreamTeacherProvenance":
        if not self.modalities:
            msg = "modalities must be non-empty"
            raise ValueError(msg)
        if not self.split_sha256_by_protocol:
            msg = "split_sha256_by_protocol must be non-empty"
            raise ValueError(msg)
        for proto, digest in self.split_sha256_by_protocol.items():
            if not _is_sha256_hex(digest):
                msg = f"Invalid split SHA-256 digest for {proto!r}: {digest!r}"
                raise ValueError(msg)
        return self


class UpstreamBaselineProvenance(BaseModel):
    """Self-contained reader for P1-S06 baseline_summary.json (no samav.baselines import)."""

    model_config = ConfigDict(strict=True, extra="ignore", frozen=True)

    dataset: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)
    is_synthetic: bool
    manifest_sha256: str = Field(pattern=SHA256_HEX_PATTERN)
    split_sha256_by_protocol: dict[SplitProtocol, str]
    oof_sha256: str = Field(pattern=SHA256_HEX_PATTERN)
    passed: bool

    @model_validator(mode="after")
    def _validate_digests(self) -> "UpstreamBaselineProvenance":
        if not self.split_sha256_by_protocol:
            msg = "split_sha256_by_protocol must be non-empty"
            raise ValueError(msg)
        for proto, digest in self.split_sha256_by_protocol.items():
            if not _is_sha256_hex(digest):
                msg = f"Invalid split SHA-256 digest for {proto!r}: {digest!r}"
                raise ValueError(msg)
        return self


class BootstrapComparisonResult(BaseModel):
    """Single paired subject-level cluster bootstrap comparison row."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, validate_default=True)

    protocol: SplitProtocol
    checkpoint_type: CheckpointType
    candidate_model: EvalModelName
    reference_model: EvalModelName
    target: BaselineTarget
    metric: EvalMetricName
    n_subjects: int = Field(ge=2)
    n_windows: int = Field(ge=2)
    candidate_score: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    reference_score: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    delta_obs: float = Field(ge=-1.0, le=1.0, allow_inf_nan=False)
    ci_low: float = Field(ge=-1.0, le=1.0, allow_inf_nan=False)
    ci_high: float = Field(ge=-1.0, le=1.0, allow_inf_nan=False)
    p_value_one_sided: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    valid_replicates: int = Field(ge=1)
    passed: bool

    @model_validator(mode="after")
    def _validate_interval(self) -> "BootstrapComparisonResult":
        if self.ci_low > self.ci_high + 1e-12:
            msg = f"ci_low ({self.ci_low}) must be <= ci_high ({self.ci_high})"
            raise ValueError(msg)
        return self


class ConcordanceAuditResult(BaseModel):
    """Single DEAP consensus-concordant vs. discordant evaluation row."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, validate_default=True)

    protocol: SplitProtocol
    model_name: EvalModelName
    checkpoint_type: EvalCheckpointType
    target: BaselineTarget
    metric: ConcordanceMetricName
    n_subjects: int = Field(ge=2)
    n_windows: int = Field(ge=2)
    n_concordant: int = Field(ge=1)
    n_discordant: int = Field(ge=1)
    score_concordant: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    score_discordant: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    delta_concordance: float = Field(ge=-1.0, le=1.0, allow_inf_nan=False)
    ci_low: float = Field(ge=-1.0, le=1.0, allow_inf_nan=False)
    ci_high: float = Field(ge=-1.0, le=1.0, allow_inf_nan=False)
    p_value_one_sided: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    valid_replicates: int = Field(ge=1)
    passed: bool

    @model_validator(mode="after")
    def _validate_counts_and_interval(self) -> "ConcordanceAuditResult":
        if self.n_concordant + self.n_discordant != self.n_windows:
            msg = (
                f"n_concordant ({self.n_concordant}) + n_discordant ({self.n_discordant}) "
                f"must equal n_windows ({self.n_windows})"
            )
            raise ValueError(msg)
        if self.ci_low > self.ci_high + 1e-12:
            msg = f"ci_low ({self.ci_low}) must be <= ci_high ({self.ci_high})"
            raise ValueError(msg)
        return self


class Gate1CheckSummary(BaseModel):
    """Summary counts and failing slice labels for Gate 1 bootstrap & concordance checks."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, validate_default=True)

    bootstrap_checks_passed: int = Field(ge=0)
    bootstrap_checks_total: int = Field(ge=0)
    concordance_checks_passed: int = Field(ge=0)
    concordance_checks_total: int = Field(ge=0)
    failed_bootstrap_slices: tuple[str, ...] = ()
    failed_concordance_slices: tuple[str, ...] = ()
    min_bootstrap_ci_low: float = Field(ge=-1.0, le=1.0, allow_inf_nan=False)
    min_concordance_delta: float = Field(ge=-1.0, le=1.0, allow_inf_nan=False)


class EvalAuditReport(BaseModel):
    """Persisted provenance, Gate 1 summary, and verification verdict for P1-S12."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, validate_default=True)

    schema_version: Literal["1.0"] = "1.0"
    dataset: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)
    candidate_mode: EvalCandidateMode
    candidate_model: EvalModelName
    reference_teacher_modes: tuple[EvalReferenceTeacherMode, ...]
    reference_classical_model: BaselineModelName
    is_synthetic: bool
    n_subjects: int = Field(ge=2)
    n_windows: int = Field(ge=2)
    n_bootstrap: int = Field(ge=100, le=50_000)
    ci_level: float = Field(gt=0.5, lt=1.0, allow_inf_nan=False)
    primary_metric: EvalMetricName
    bootstrap_gating_targets: tuple[BaselineTarget, ...]
    gating_checkpoints: tuple[CheckpointType, ...]
    concordance_enabled: bool
    concordance_metric: ConcordanceMetricName
    concordance_min_delta: float = Field(ge=0.0, lt=1.0, allow_inf_nan=False)
    concordance_gating_targets: tuple[BaselineTarget, ...]
    concordance_aggregation: ConcordanceAggregationMode
    concordance_require_ci_low_positive: bool
    seed: int = Field(ge=0)
    generated_at_utc: str = Field(min_length=1, max_length=64)
    git_sha: str = Field(min_length=1, max_length=64)
    config_hash: str = Field(pattern=SHA256_HEX_PATTERN)
    eval_config_hash: str = Field(pattern=SHA256_HEX_PATTERN)
    manifest_sha256: str = Field(pattern=SHA256_HEX_PATTERN)
    split_sha256_by_protocol: dict[SplitProtocol, str]
    candidate_oof_sha256: str = Field(pattern=SHA256_HEX_PATTERN)
    candidate_teacher_audit_sha256: str = Field(pattern=SHA256_HEX_PATTERN)
    reference_teacher_oof_sha256_by_mode: dict[EvalReferenceTeacherMode, str]
    reference_teacher_audit_sha256_by_mode: dict[EvalReferenceTeacherMode, str]
    reference_classical_oof_sha256: str = Field(pattern=SHA256_HEX_PATTERN)
    reference_classical_summary_sha256: str = Field(pattern=SHA256_HEX_PATTERN)
    bootstrap_parquet_sha256: str = Field(pattern=SHA256_HEX_PATTERN)
    concordance_parquet_sha256: str = Field(pattern=SHA256_HEX_PATTERN)
    bootstrap_row_count: int = Field(ge=0)
    concordance_row_count: int = Field(ge=0)
    gate1_summary: Gate1CheckSummary
    gate1_bootstrap_passed: bool
    gate1_concordance_passed: bool
    gate1_overall_passed: bool
    cache_hit: bool = False
    elapsed_sec: float = Field(gt=0.0, allow_inf_nan=False)
    dvc_status: DvcStatus
    mlflow_run_id: str | None = Field(default=None, max_length=128)
    passed: bool
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    @field_validator("elapsed_sec", "ci_level", "concordance_min_delta")
    @classmethod
    def _validate_finite(cls, value: float) -> float:
        return _assert_finite(value, "EvalAuditReport float field")

    @model_validator(mode="after")
    def _validate_digests_and_verdict(self) -> "EvalAuditReport":
        for map_name, mapping in (
            ("split_sha256_by_protocol", self.split_sha256_by_protocol),
            ("reference_teacher_oof_sha256_by_mode", self.reference_teacher_oof_sha256_by_mode),
            (
                "reference_teacher_audit_sha256_by_mode",
                self.reference_teacher_audit_sha256_by_mode,
            ),
        ):
            if not mapping:
                msg = f"{map_name} must be non-empty"
                raise ValueError(msg)
            for key, digest in mapping.items():
                if not _is_sha256_hex(digest):
                    msg = f"Invalid SHA-256 digest in {map_name}[{key!r}]: {digest!r}"
                    raise ValueError(msg)
        return self


class EvalDryRunPlan(BaseModel):
    """Side-effect-free pre-flight plan returned by plan_eval_dry_run()."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, validate_default=True)

    dataset: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)
    candidate_mode: EvalCandidateMode
    candidate_model: EvalModelName
    reference_teacher_modes: tuple[EvalReferenceTeacherMode, ...]
    reference_classical_model: BaselineModelName
    is_synthetic: bool
    n_subjects: int = Field(ge=2)
    n_windows: int = Field(ge=2)
    n_bootstrap: int = Field(ge=100, le=50_000)
    primary_metric: EvalMetricName
    concordance_enabled: bool
    concordance_metric: ConcordanceMetricName
    concordance_aggregation: ConcordanceAggregationMode
    expected_bootstrap_rows: int = Field(ge=1)
    expected_concordance_rows: int = Field(ge=0)
    processed_dir: StrictPath
    splits_dir: StrictPath
    baselines_dir: StrictPath
    teacher_root: StrictPath
    eval_dir: StrictPath
    manifest_sha256: str = Field(pattern=SHA256_HEX_PATTERN)
    split_sha256_by_protocol: dict[SplitProtocol, str]
    warnings: tuple[str, ...] = ()


class EvalVerificationResult(BaseModel):
    """Read-only 4-gate verification outcome for P1-S12 outputs."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, validate_default=True)

    dataset: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)
    candidate_mode: EvalCandidateMode
    is_synthetic: bool
    eval_dir: StrictPath
    passed: bool
    bootstrap_row_count: int = Field(ge=0)
    concordance_row_count: int = Field(ge=0)
    gate1_overall_passed: bool | None = None
    dvc_status: DvcStatus
    audit_report: EvalAuditReport | None = None
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()


# ---------------------------------------------------------------------------
# P1-S15 Zero-Shot Cross-Dataset Transfer schemas & constants
# ---------------------------------------------------------------------------

TRANSFER_PREDICTIONS_FILENAME: Final[str] = "transfer_predictions.parquet"
TRANSFER_BOOTSTRAP_FILENAME: Final[str] = "transfer_bootstrap_ci.parquet"
TRANSFER_CONCORDANCE_FILENAME: Final[str] = "transfer_concordance.parquet"
TRANSFER_AUDIT_FILENAME: Final[str] = "transfer_audit.json"
TRANSFER_EXPECTED_FILES: Final[frozenset[str]] = frozenset(
    {
        TRANSFER_PREDICTIONS_FILENAME,
        TRANSFER_BOOTSTRAP_FILENAME,
        TRANSFER_CONCORDANCE_FILENAME,
        TRANSFER_AUDIT_FILENAME,
    }
)


def transfer_lock_path(transfer_dir: Path, source_dataset: str, target_dataset: str) -> Path:
    """Return sibling lockfile path outside transfer_dir so transfer_dir stays orphan-free."""
    return transfer_dir.parent / f".{source_dataset}_to_{target_dataset}.transfer.lock"


class UpstreamTransferModalityProvenance(BaseModel):
    """Self-contained reader for ModalityInputProvenance inside teacher_audit.json."""

    model_config = ConfigDict(strict=True, extra="ignore", frozen=True)

    modality: Modality
    encoder_name: str = Field(min_length=1)
    embedding_dim: int = Field(ge=1)
    encoder_config_hash: str = Field(pattern=SHA256_HEX_PATTERN)
    input_parquet_sha256: str = Field(pattern=SHA256_HEX_PATTERN)
    fold_stats_sha256: str = Field(pattern=SHA256_HEX_PATTERN)
    norm_audit_config_hash: str = Field(pattern=SHA256_HEX_PATTERN)
    apply_subject_baseline_centering: bool
    apply_fold_local_zscore: bool


class UpstreamTransferFoldRecord(BaseModel):
    """Self-contained reader for FoldTrainingRecord inside teacher_audit.json."""

    model_config = ConfigDict(strict=True, extra="ignore", frozen=True)

    protocol: SplitProtocol
    fold_id: int = Field(ge=0)
    vk_checkpoint_rel_path: str = Field(min_length=1, max_length=256)
    vk_checkpoint_sha256: str = Field(pattern=SHA256_HEX_PATTERN)
    final_checkpoint_rel_path: str = Field(min_length=1, max_length=256)
    final_checkpoint_sha256: str = Field(pattern=SHA256_HEX_PATTERN)


class UpstreamTransferTeacherProvenance(BaseModel):
    """Self-contained reader for source TeacherAuditReport (no samav.teacher import)."""

    model_config = ConfigDict(strict=True, extra="ignore", frozen=True)

    dataset: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)
    mode: str = Field(min_length=1)
    model_name: str = Field(min_length=1)
    trainer: Literal["torch", "mock"]
    modalities: tuple[Modality, ...]
    modality_provenance: dict[Modality, UpstreamTransferModalityProvenance]
    latent_dim: int = Field(ge=4, le=1024)
    proj_dim: int = Field(ge=4, le=1024)
    param_count: int = Field(ge=1)
    is_synthetic: bool
    manifest_sha256: str = Field(pattern=SHA256_HEX_PATTERN)
    fold_records: tuple[UpstreamTransferFoldRecord, ...]
    passed: bool

    @model_validator(mode="after")
    def _validate_non_empty(self) -> "UpstreamTransferTeacherProvenance":
        if not self.modalities:
            msg = "modalities must be non-empty"
            raise ValueError(msg)
        if not self.fold_records:
            msg = "fold_records must be non-empty"
            raise ValueError(msg)
        return self


class UpstreamNormProvenance(BaseModel):
    """Self-contained reader for source NormalizationAuditReport (no samav.normalization)."""

    model_config = ConfigDict(strict=True, extra="ignore", frozen=True)

    dataset: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)
    modality: Modality
    encoder_name: str = Field(min_length=1)
    is_synthetic: bool
    config_hash: str = Field(pattern=SHA256_HEX_PATTERN)
    encoder_config_hash: str = Field(pattern=SHA256_HEX_PATTERN)
    embedding_dim: int = Field(ge=1)
    apply_subject_baseline_centering: bool
    apply_fold_local_zscore: bool
    passed: bool


class UpstreamEmbeddingProvenance(BaseModel):
    """Self-contained reader for target EmbeddingAuditReport (no samav.embeddings)."""

    model_config = ConfigDict(strict=True, extra="ignore", frozen=True)

    dataset: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)
    modality: Modality
    is_synthetic: bool
    encoder_name: str = Field(min_length=1)
    encoder_config_hash: str = Field(pattern=SHA256_HEX_PATTERN)
    manifest_sha256: str = Field(pattern=SHA256_HEX_PATTERN)
    window_ids_sha256: str = Field(pattern=SHA256_HEX_PATTERN)
    embedding_dim: int = Field(ge=1)
    actual_subjects: int = Field(ge=1)
    actual_windows: int = Field(ge=1)
    actual_baselines: int = Field(ge=0)
    passed: bool


class TransferModalityParityRecord(BaseModel):
    """Verified cross-dataset encoder & SHA-256 parity record for one active modality."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, validate_default=True)

    modality: Modality
    encoder_name: str = Field(min_length=1)
    embedding_dim: int = Field(ge=1)
    encoder_config_hash: str = Field(pattern=SHA256_HEX_PATTERN)
    apply_subject_baseline_centering: bool
    apply_fold_local_zscore: bool
    source_fold_stats_sha256: str = Field(pattern=SHA256_HEX_PATTERN)
    source_norm_audit_sha256: str = Field(pattern=SHA256_HEX_PATTERN)
    target_embedding_audit_sha256: str = Field(pattern=SHA256_HEX_PATTERN)
    target_window_embeddings_sha256: str = Field(pattern=SHA256_HEX_PATTERN)
    target_baseline_embeddings_sha256: str | None = Field(default=None, pattern=SHA256_HEX_PATTERN)


class TransferPredictionRow(BaseModel):
    """Single source-fold-ensembled zero-shot prediction row on the target dataset."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, validate_default=True)

    source_protocol: SplitProtocol
    model_name: EvalModelName
    checkpoint_type: CheckpointType
    target: BaselineTarget
    window_id: int = Field(ge=0)
    subject_id: str = Field(min_length=1)
    n_source_folds: int = Field(ge=1)
    y_true: int = Field(ge=0, le=1)
    y_prob: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    y_pred: int = Field(ge=0, le=1)


class TransferBootstrapResult(BaseModel):
    """Single zero-shot paired subject-level bootstrap CI comparison row."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, validate_default=True)

    source_protocol: SplitProtocol
    checkpoint_type: CheckpointType
    candidate_model: EvalModelName
    reference_model: EvalModelName
    target: BaselineTarget
    metric: EvalMetricName
    n_subjects: int = Field(ge=2)
    n_windows: int = Field(ge=2)
    candidate_score: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    candidate_ci_low: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    candidate_ci_high: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    reference_score: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    delta_obs: float = Field(ge=-1.0, le=1.0, allow_inf_nan=False)
    ci_low: float = Field(ge=-1.0, le=1.0, allow_inf_nan=False)
    ci_high: float = Field(ge=-1.0, le=1.0, allow_inf_nan=False)
    p_value_one_sided: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    valid_replicates: int = Field(ge=1)
    passed: bool

    @model_validator(mode="after")
    def _validate_intervals(self) -> "TransferBootstrapResult":
        if self.candidate_ci_low > self.candidate_ci_high + 1e-12:
            msg = (
                f"candidate_ci_low ({self.candidate_ci_low}) must be <= "
                f"candidate_ci_high ({self.candidate_ci_high})"
            )
            raise ValueError(msg)
        if self.ci_low > self.ci_high + 1e-12:
            msg = f"ci_low ({self.ci_low}) must be <= ci_high ({self.ci_high})"
            raise ValueError(msg)
        return self


class TransferGateSummary(BaseModel):
    """Sub-verdict check counts and failing slice labels for zero-shot transfer."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, validate_default=True)

    vs_chance_checks_passed: int = Field(ge=0)
    vs_chance_checks_total: int = Field(ge=0)
    vs_eeg_only_checks_passed: int = Field(ge=0)
    vs_eeg_only_checks_total: int = Field(ge=0)
    concordance_checks_passed: int = Field(ge=0)
    concordance_checks_total: int = Field(ge=0)
    failed_vs_chance_slices: tuple[str, ...] = ()
    failed_vs_eeg_only_slices: tuple[str, ...] = ()
    failed_concordance_slices: tuple[str, ...] = ()
    min_vs_chance_ci_low: float = Field(ge=-1.0, le=1.0, allow_inf_nan=False)
    min_vs_eeg_only_ci_low: float = Field(ge=-1.0, le=1.0, allow_inf_nan=False)
    min_concordance_delta: float = Field(ge=-1.0, le=1.0, allow_inf_nan=False)


class TransferAuditReport(BaseModel):
    """Persisted provenance, sub-verdicts, and verification report for Track B transfer."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, validate_default=True)

    schema_version: Literal["1.0"] = "1.0"
    source_dataset: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)
    target_dataset: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)
    evaluated_modes: tuple[TransferMode, ...]
    trainer: Literal["torch", "mock"]
    modality_parity: dict[Modality, TransferModalityParityRecord]
    is_synthetic: bool
    target_n_subjects: int = Field(ge=2)
    target_n_windows: int = Field(ge=2)
    target_dataset_caveats: tuple[str, ...] = ()
    n_bootstrap: int = Field(ge=100, le=50_000)
    ci_level: float = Field(gt=0.5, lt=1.0, allow_inf_nan=False)
    primary_metric: EvalMetricName
    bootstrap_gating_targets: tuple[BaselineTarget, ...]
    gating_checkpoints: tuple[CheckpointType, ...]
    concordance_enabled: bool
    concordance_metric: ConcordanceMetricName
    concordance_min_delta: float = Field(ge=0.0, lt=1.0, allow_inf_nan=False)
    concordance_gating_targets: tuple[BaselineTarget, ...]
    concordance_aggregation: ConcordanceAggregationMode
    concordance_require_ci_low_positive: bool
    transfer_pred_threshold: float = Field(gt=0.0, lt=1.0, allow_inf_nan=False)
    transfer_require_vs_eeg_only: bool
    transfer_require_concordance: bool
    seed: int = Field(ge=0)
    generated_at_utc: str = Field(min_length=1, max_length=64)
    git_sha: str = Field(min_length=1, max_length=64)
    config_hash: str = Field(pattern=SHA256_HEX_PATTERN)
    transfer_config_hash: str = Field(pattern=SHA256_HEX_PATTERN)
    source_manifest_sha256: str = Field(pattern=SHA256_HEX_PATTERN)
    target_manifest_sha256: str = Field(pattern=SHA256_HEX_PATTERN)
    source_teacher_audit_sha256_by_mode: dict[TransferMode, str]
    target_embedding_audit_sha256_by_modality: dict[Modality, str]
    predictions_parquet_sha256: str = Field(pattern=SHA256_HEX_PATTERN)
    bootstrap_parquet_sha256: str = Field(pattern=SHA256_HEX_PATTERN)
    concordance_parquet_sha256: str = Field(pattern=SHA256_HEX_PATTERN)
    predictions_row_count: int = Field(ge=0)
    bootstrap_row_count: int = Field(ge=0)
    concordance_row_count: int = Field(ge=0)
    gate_summary: TransferGateSummary
    transfer_vs_chance_passed: bool
    transfer_vs_eeg_only_passed: bool
    transfer_concordance_passed: bool
    transfer_overall_passed: bool
    cache_hit: bool = False
    elapsed_sec: float = Field(gt=0.0, allow_inf_nan=False)
    dvc_status: DvcStatus
    mlflow_run_id: str | None = Field(default=None, max_length=128)
    passed: bool
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    @field_validator("elapsed_sec", "ci_level", "concordance_min_delta", "transfer_pred_threshold")
    @classmethod
    def _validate_transfer_finite(cls, value: float) -> float:
        return _assert_finite(value, "TransferAuditReport float field")

    @model_validator(mode="after")
    def _validate_transfer_digests(self) -> "TransferAuditReport":
        if not self.evaluated_modes:
            msg = "evaluated_modes must be non-empty"
            raise ValueError(msg)
        for map_name, mapping in (
            ("source_teacher_audit_sha256_by_mode", self.source_teacher_audit_sha256_by_mode),
            (
                "target_embedding_audit_sha256_by_modality",
                self.target_embedding_audit_sha256_by_modality,
            ),
        ):
            if not mapping:
                msg = f"{map_name} must be non-empty"
                raise ValueError(msg)
            for key, digest in mapping.items():
                if not _is_sha256_hex(digest):
                    msg = f"Invalid SHA-256 digest in {map_name}[{key!r}]: {digest!r}"
                    raise ValueError(msg)
        return self


class TransferDryRunPlan(BaseModel):
    """Side-effect-free pre-flight plan returned by plan_transfer_dry_run()."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, validate_default=True)

    source_dataset: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)
    target_dataset: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)
    evaluated_modes: tuple[TransferMode, ...]
    trainer: Literal["torch", "mock"]
    modality_parity: dict[Modality, TransferModalityParityRecord]
    is_synthetic: bool
    target_n_subjects: int = Field(ge=2)
    target_n_windows: int = Field(ge=2)
    source_folds_by_protocol: dict[SplitProtocol, int]
    n_bootstrap: int = Field(ge=100, le=50_000)
    expected_prediction_rows: int = Field(ge=1)
    expected_bootstrap_rows: int = Field(ge=1)
    expected_concordance_rows: int = Field(ge=0)
    source_data_dir: StrictPath
    target_data_dir: StrictPath
    transfer_dir: StrictPath
    warnings: tuple[str, ...] = ()


class TransferVerificationResult(BaseModel):
    """Read-only 4-gate verification outcome for P1-S15 zero-shot transfer outputs."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, validate_default=True)

    source_dataset: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)
    target_dataset: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)
    is_synthetic: bool
    transfer_dir: StrictPath
    passed: bool
    predictions_row_count: int = Field(ge=0)
    bootstrap_row_count: int = Field(ge=0)
    concordance_row_count: int = Field(ge=0)
    transfer_overall_passed: bool | None = None
    dvc_status: DvcStatus
    audit_report: TransferAuditReport | None = None
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()


# ---------------------------------------------------------------------------
# P1-S16 Subject-Identity Linear Probe Audit schemas & constants
# ---------------------------------------------------------------------------

PROBE_METRICS_FILENAME: Final[str] = "probe_metrics.parquet"
PER_SUBJECT_RECALL_FILENAME: Final[str] = "per_subject_recall.parquet"
IDENTITY_PROBE_AUDIT_FILENAME: Final[str] = "identity_probe_audit.json"
IDENTITY_PROBE_EXPECTED_FILES: Final[frozenset[str]] = frozenset(
    {PROBE_METRICS_FILENAME, PER_SUBJECT_RECALL_FILENAME, IDENTITY_PROBE_AUDIT_FILENAME}
)
PROBE_STAGE_ORDER: Final[dict[IdentityProbeStage, int]] = {
    "raw": 0,
    "normalized": 1,
    "teacher_latent": 2,
}


def identity_probe_lock_path(probe_dir: Path, dataset: str) -> Path:
    """Return sibling lockfile path outside probe_dir so probe_dir stays orphan-free."""
    return probe_dir.parent / f".{dataset}.idprobe.lock"


class UpstreamLatentTeacherProvenance(BaseModel):
    """Self-contained reader for teacher_audit.json with latent fields (no samav.teacher import)."""

    model_config = ConfigDict(strict=True, extra="ignore", frozen=True)

    dataset: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)
    mode: TeacherMode
    model_name: str = Field(min_length=1)
    trainer: Literal["torch", "mock"]
    modalities: tuple[Modality, ...]
    modality_provenance: dict[Modality, UpstreamTransferModalityProvenance]
    latent_dim: int = Field(ge=4, le=1024)
    is_synthetic: bool
    n_subjects: int = Field(ge=2)
    n_windows: int = Field(ge=2)
    manifest_sha256: str = Field(pattern=SHA256_HEX_PATTERN)
    split_sha256_by_protocol: dict[SplitProtocol, str]
    latents_sha256: str = Field(pattern=SHA256_HEX_PATTERN)
    passed: bool

    @model_validator(mode="after")
    def _validate_digests(self) -> "UpstreamLatentTeacherProvenance":
        if not self.modalities:
            msg = "modalities must be non-empty"
            raise ValueError(msg)
        if not self.split_sha256_by_protocol:
            msg = "split_sha256_by_protocol must be non-empty"
            raise ValueError(msg)
        for proto, digest in self.split_sha256_by_protocol.items():
            if not _is_sha256_hex(digest):
                msg = f"Invalid split SHA-256 digest for {proto!r}: {digest!r}"
                raise ValueError(msg)
        return self


class UpstreamProbeNormProvenance(BaseModel):
    """Self-contained reader for normalization_audit.json (no samav.normalization import)."""

    model_config = ConfigDict(strict=True, extra="ignore", frozen=True)

    dataset: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)
    modality: Modality
    encoder_name: str = Field(min_length=1)
    is_synthetic: bool
    config_hash: str = Field(pattern=SHA256_HEX_PATTERN)
    encoder_config_hash: str = Field(pattern=SHA256_HEX_PATTERN)
    embedding_dim: int = Field(ge=1)
    manifest_sha256: str = Field(pattern=SHA256_HEX_PATTERN)
    split_sha256_by_protocol: dict[SplitProtocol, str]
    window_embeddings_sha256: str = Field(pattern=SHA256_HEX_PATTERN)
    centered_artifacts_emitted: bool
    apply_subject_baseline_centering: bool
    passed: bool

    @model_validator(mode="after")
    def _validate_digests(self) -> "UpstreamProbeNormProvenance":
        if not self.split_sha256_by_protocol:
            msg = "split_sha256_by_protocol must be non-empty"
            raise ValueError(msg)
        for proto, digest in self.split_sha256_by_protocol.items():
            if not _is_sha256_hex(digest):
                msg = f"Invalid split SHA-256 digest for {proto!r}: {digest!r}"
                raise ValueError(msg)
        return self


class IdentityProbeModalityProvenance(BaseModel):
    """Verified upstream raw/centered embedding provenance for one active modality."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, validate_default=True)

    modality: Modality
    encoder_name: str = Field(min_length=1)
    embedding_dim: int = Field(ge=1)
    encoder_config_hash: str = Field(pattern=SHA256_HEX_PATTERN)
    raw_window_embeddings_sha256: str = Field(pattern=SHA256_HEX_PATTERN)
    embedding_audit_sha256: str = Field(pattern=SHA256_HEX_PATTERN)
    centered_artifacts_emitted: bool
    centered_window_embeddings_sha256: str | None = Field(default=None, pattern=SHA256_HEX_PATTERN)
    normalization_audit_sha256: str = Field(pattern=SHA256_HEX_PATTERN)

    @model_validator(mode="after")
    def _validate_centered_digest(self) -> "IdentityProbeModalityProvenance":
        has_digest = self.centered_window_embeddings_sha256 is not None
        if self.centered_artifacts_emitted != has_digest:
            msg = (
                "centered_window_embeddings_sha256 must be present iff "
                "centered_artifacts_emitted is True"
            )
            raise ValueError(msg)
        return self


class IdentityProbeMetricRow(BaseModel):
    """Single Stage 1/2/3 subject-identity linear probe metric row."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, validate_default=True)

    protocol: SplitProtocol
    stage: IdentityProbeStage
    representation: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)
    checkpoint_type: EvalCheckpointType
    feature_dim: int = Field(ge=1)
    n_subjects: int = Field(ge=2)
    n_skipped_subjects: int = Field(ge=0)
    n_trials: int = Field(ge=4)
    n_windows: int = Field(ge=4)
    effective_n_folds: int = Field(ge=2)
    has_cross_fold_ckpt_confound: bool
    top1_acc: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    balanced_acc: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    chance_acc: float = Field(gt=0.0, le=0.5, allow_inf_nan=False)
    chance_ratio: float = Field(ge=0.0, allow_inf_nan=False)
    suppression_vs_raw_eeg: float = Field(ge=-1.0, le=1.0, allow_inf_nan=False)

    @model_validator(mode="after")
    def _validate_stage_fields(self) -> "IdentityProbeMetricRow":
        if self.stage in ("raw", "normalized"):
            if self.checkpoint_type != "none":
                msg = (
                    f"checkpoint_type must be 'none' for stage {self.stage!r}, "
                    f"got {self.checkpoint_type!r}"
                )
                raise ValueError(msg)
            if self.has_cross_fold_ckpt_confound:
                msg = f"has_cross_fold_ckpt_confound must be False for stage {self.stage!r}"
                raise ValueError(msg)
        elif self.checkpoint_type == "none":
            msg = "checkpoint_type must be 'vk' or 'final' for stage 'teacher_latent'"
            raise ValueError(msg)
        return self


class PerSubjectRecallRow(BaseModel):
    """Single per-subject recall and top-confused subject row for an identity probe slice."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, validate_default=True)

    protocol: SplitProtocol
    stage: IdentityProbeStage
    representation: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)
    checkpoint_type: EvalCheckpointType
    subject_id: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)
    n_trials: int = Field(ge=2)
    n_windows: int = Field(ge=2)
    n_correct: int = Field(ge=0)
    recall: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    top_confused_subject_id: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)
    top_confused_count: int = Field(ge=0)

    @model_validator(mode="after")
    def _validate_counts_and_confusion(self) -> "PerSubjectRecallRow":
        if self.n_correct > self.n_windows:
            msg = f"n_correct ({self.n_correct}) must be <= n_windows ({self.n_windows})"
            raise ValueError(msg)
        expected_recall = self.n_correct / self.n_windows
        if abs(self.recall - expected_recall) > 1e-12:
            msg = f"recall ({self.recall}) must match n_correct/n_windows ({expected_recall})"
            raise ValueError(msg)
        if self.n_correct == self.n_windows:
            if self.top_confused_subject_id != "none" or self.top_confused_count != 0:
                msg = (
                    "100% recall row must have top_confused_subject_id='none' and "
                    "top_confused_count=0"
                )
                raise ValueError(msg)
        else:
            max_errors = self.n_windows - self.n_correct
            if self.top_confused_subject_id == "none":
                msg = "Non-perfect recall row must record a confused subject_id (not 'none')"
                raise ValueError(msg)
            if self.top_confused_subject_id == self.subject_id:
                msg = "top_confused_subject_id must differ from subject_id"
                raise ValueError(msg)
            if not (1 <= self.top_confused_count <= max_errors):
                msg = f"top_confused_count ({self.top_confused_count}) must be in [1, {max_errors}]"
                raise ValueError(msg)
        return self


class IdentityProbeSummary(BaseModel):
    """Summary counts and bounds for gated identity-probe suppression checks."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, validate_default=True)

    suppression_checks_passed: int = Field(ge=0)
    suppression_checks_total: int = Field(ge=1)
    below_cap_checks_passed: int = Field(ge=0)
    below_cap_checks_total: int = Field(ge=1)
    failed_suppression_slices: tuple[str, ...] = ()
    failed_below_cap_slices: tuple[str, ...] = ()
    best_gated_balanced_acc: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    worst_gated_balanced_acc: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    best_gated_suppression_vs_raw_eeg: float = Field(ge=-1.0, le=1.0, allow_inf_nan=False)
    worst_gated_suppression_vs_raw_eeg: float = Field(ge=-1.0, le=1.0, allow_inf_nan=False)


class IdentityProbeAuditReport(BaseModel):
    """Persisted provenance, suppression verdicts, and verification report for P1-S16."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, validate_default=True)

    schema_version: Literal["1.0"] = "1.0"
    dataset: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)
    evaluated_modes: tuple[TeacherMode, ...]
    gating_modes: tuple[TeacherMode, ...]
    trainer: Literal["torch", "mock"]
    is_synthetic: bool
    modality_provenance: dict[Modality, IdentityProbeModalityProvenance]
    probe_n_folds: int = Field(ge=2, le=32)
    probe_ridge_alpha: float = Field(gt=0.0, le=1_000_000.0, allow_inf_nan=False)
    probe_zscore_eps: float = Field(gt=0.0, le=1.0, allow_inf_nan=False)
    probe_min_suppression_delta: float = Field(ge=-1.0, lt=1.0, allow_inf_nan=False)
    probe_max_latent_balanced_acc: float = Field(gt=0.0, le=1.0, allow_inf_nan=False)
    probe_gating_protocols: tuple[SplitProtocol, ...]
    probe_require_below_cap: bool
    gating_checkpoints: tuple[CheckpointType, ...]
    seed: int = Field(ge=0)
    eligible_subjects_by_protocol: dict[SplitProtocol, int]
    eligible_windows_by_protocol: dict[SplitProtocol, int]
    effective_folds_by_protocol: dict[SplitProtocol, int]
    skipped_low_trial_subjects_by_protocol: dict[SplitProtocol, tuple[str, ...]]
    min_distinct_teacher_folds_by_protocol: dict[SplitProtocol, int]
    median_distinct_teacher_folds_by_protocol: dict[SplitProtocol, float]
    generated_at_utc: str = Field(min_length=1, max_length=64)
    git_sha: str = Field(min_length=1, max_length=64)
    config_hash: str = Field(pattern=SHA256_HEX_PATTERN)
    probe_config_hash: str = Field(pattern=SHA256_HEX_PATTERN)
    manifest_sha256: str = Field(pattern=SHA256_HEX_PATTERN)
    split_sha256_by_protocol: dict[SplitProtocol, str]
    teacher_audit_sha256_by_mode: dict[TeacherMode, str]
    teacher_latents_sha256_by_mode: dict[TeacherMode, str]
    probe_metrics_sha256: str = Field(pattern=SHA256_HEX_PATTERN)
    per_subject_recall_sha256: str = Field(pattern=SHA256_HEX_PATTERN)
    probe_metrics_row_count: int = Field(ge=0)
    per_subject_recall_row_count: int = Field(ge=0)
    summary: IdentityProbeSummary
    suppression_vs_raw_passed: bool
    latent_id_below_cap_passed: bool
    identity_probe_overall_passed: bool
    cache_hit: bool = False
    elapsed_sec: float = Field(gt=0.0, allow_inf_nan=False)
    dvc_status: DvcStatus
    mlflow_run_id: str | None = Field(default=None, max_length=128)
    passed: bool
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    @field_validator(
        "elapsed_sec",
        "probe_ridge_alpha",
        "probe_zscore_eps",
        "probe_min_suppression_delta",
        "probe_max_latent_balanced_acc",
    )
    @classmethod
    def _validate_probe_finite(cls, value: float) -> float:
        return _assert_finite(value, "IdentityProbeAuditReport float field")

    @model_validator(mode="after")
    def _validate_probe_digests_and_verdict(self) -> "IdentityProbeAuditReport":
        if not self.evaluated_modes:
            msg = "evaluated_modes must be non-empty"
            raise ValueError(msg)
        if not self.gating_modes:
            msg = "gating_modes must be non-empty"
            raise ValueError(msg)
        if not set(self.gating_modes).issubset(set(self.evaluated_modes)):
            msg = (
                f"gating_modes {self.gating_modes!r} must be a subset of "
                f"evaluated_modes {self.evaluated_modes!r}"
            )
            raise ValueError(msg)
        for map_name, mapping in (
            ("split_sha256_by_protocol", self.split_sha256_by_protocol),
            ("teacher_audit_sha256_by_mode", self.teacher_audit_sha256_by_mode),
            ("teacher_latents_sha256_by_mode", self.teacher_latents_sha256_by_mode),
        ):
            if not mapping:
                msg = f"{map_name} must be non-empty"
                raise ValueError(msg)
            for key, digest in mapping.items():
                if not _is_sha256_hex(digest):
                    msg = f"Invalid SHA-256 digest in {map_name}[{key!r}]: {digest!r}"
                    raise ValueError(msg)
        expected_overall = self.suppression_vs_raw_passed and (
            not self.probe_require_below_cap or self.latent_id_below_cap_passed
        )
        if self.identity_probe_overall_passed != expected_overall:
            msg = (
                f"identity_probe_overall_passed ({self.identity_probe_overall_passed}) "
                f"must equal {expected_overall}"
            )
            raise ValueError(msg)
        return self


class IdentityProbeDryRunPlan(BaseModel):
    """Side-effect-free pre-flight plan returned by plan_identity_probe_dry_run()."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, validate_default=True)

    dataset: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)
    evaluated_modes: tuple[TeacherMode, ...]
    gating_modes: tuple[TeacherMode, ...]
    trainer: Literal["torch", "mock"]
    is_synthetic: bool
    modality_provenance: dict[Modality, IdentityProbeModalityProvenance]
    probe_n_folds: int = Field(ge=2, le=32)
    probe_ridge_alpha: float = Field(gt=0.0, le=1_000_000.0, allow_inf_nan=False)
    probe_gating_protocols: tuple[SplitProtocol, ...]
    eligible_subjects_by_protocol: dict[SplitProtocol, int]
    eligible_windows_by_protocol: dict[SplitProtocol, int]
    effective_folds_by_protocol: dict[SplitProtocol, int]
    skipped_low_trial_subjects_by_protocol: dict[SplitProtocol, tuple[str, ...]]
    expected_metrics_rows: int = Field(ge=1)
    expected_recall_rows: int = Field(ge=2)
    processed_dir: StrictPath
    splits_dir: StrictPath
    teacher_root: StrictPath
    probe_dir: StrictPath
    manifest_sha256: str = Field(pattern=SHA256_HEX_PATTERN)
    warnings: tuple[str, ...] = ()


class IdentityProbeVerificationResult(BaseModel):
    """Read-only 4-gate verification outcome for P1-S16 identity-probe outputs."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, validate_default=True)

    dataset: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)
    evaluated_modes: tuple[TeacherMode, ...]
    is_synthetic: bool
    probe_dir: StrictPath
    passed: bool
    probe_metrics_row_count: int = Field(ge=0)
    per_subject_recall_row_count: int = Field(ge=0)
    identity_probe_overall_passed: bool | None = None
    dvc_status: DvcStatus
    audit_report: IdentityProbeAuditReport | None = None
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()


# ---------------------------------------------------------------------------
# P1-S17: Automated Gate 1 Check & @champion Teacher Freeze schemas
# ---------------------------------------------------------------------------

CHAMPION_MANIFEST_FILENAME: Final[str] = "champion_manifest.json"
GATE1_REPORT_FILENAME: Final[str] = "gate1_report.json"
GATE1_EXPECTED_FILES: Final[frozenset[str]] = frozenset(
    {CHAMPION_MANIFEST_FILENAME, GATE1_REPORT_FILENAME}
)

Gate1CheckName = Literal[
    "deap_primary_eval",
    "dens_native_eval",
    "deap_to_dens_transfer",
    "deap_identity_probe",
    "dens_identity_probe",
    "cross_story_lineage_parity",
]
GATE1_CHECK_ORDER: Final[tuple[Gate1CheckName, ...]] = (
    "deap_primary_eval",
    "dens_native_eval",
    "deap_to_dens_transfer",
    "deap_identity_probe",
    "dens_identity_probe",
    "cross_story_lineage_parity",
)
FreezeBundleStatus = Literal["champion", "diagnostic_only"]
DENS_NO_EDA_CAVEAT: Final[str] = "dens_has_no_eda_channel_validates_multimodal_bridge_only"


def gate1_lock_path(registry_dir: Path) -> Path:
    """Return sibling lockfile path outside registry_dir so registry_dir stays orphan-free."""
    return registry_dir.parent / f".{registry_dir.name}.gate1.lock"


class UpstreamChampionModalityProvenance(BaseModel):
    """Self-contained reader for modality provenance inside teacher_audit.json (P1-S17)."""

    model_config = ConfigDict(strict=True, extra="ignore", frozen=True)

    modality: Modality
    encoder_name: EncoderName
    embedding_dim: int = Field(ge=1)
    norm_audit_config_hash: str = Field(pattern=SHA256_HEX_PATTERN)
    encoder_config_hash: str = Field(pattern=SHA256_HEX_PATTERN)
    input_parquet_sha256: str = Field(pattern=SHA256_HEX_PATTERN)
    fold_stats_sha256: str = Field(pattern=SHA256_HEX_PATTERN)
    apply_subject_baseline_centering: bool
    apply_fold_local_zscore: bool
    fold_calibration_subset: FoldCalibrationSubset


class UpstreamChampionFoldRecord(BaseModel):
    """Self-contained reader for fold checkpoint records inside teacher_audit.json (P1-S17)."""

    model_config = ConfigDict(strict=True, extra="ignore", frozen=True)

    protocol: SplitProtocol
    fold_id: int = Field(ge=0)
    fold_seed: int = Field(ge=0)
    n_train_windows: int = Field(ge=1)
    n_val_windows: int = Field(ge=1)
    n_test_windows: int = Field(ge=1)
    vk_epoch: int = Field(ge=1)
    final_epoch: int = Field(ge=1)
    vk_checkpoint_rel_path: str = Field(min_length=1, max_length=256)
    vk_checkpoint_sha256: str = Field(pattern=SHA256_HEX_PATTERN)
    final_checkpoint_rel_path: str = Field(min_length=1, max_length=256)
    final_checkpoint_sha256: str = Field(pattern=SHA256_HEX_PATTERN)
    pos_weight_valence: float = Field(gt=0.0, allow_inf_nan=False)
    pos_weight_arousal: float = Field(gt=0.0, allow_inf_nan=False)

    @model_validator(mode="after")
    def _validate_rel_paths(self) -> "UpstreamChampionFoldRecord":
        validate_safe_rel_posix_path(
            self.vk_checkpoint_rel_path,
            field_name="vk_checkpoint_rel_path",
        )
        validate_safe_rel_posix_path(
            self.final_checkpoint_rel_path,
            field_name="final_checkpoint_rel_path",
        )
        return self


class UpstreamChampionTeacherAudit(BaseModel):
    """Self-contained reader for P1-S11/P1-S13 teacher_audit.json without samav.teacher import."""

    model_config = ConfigDict(strict=True, extra="ignore", frozen=True)

    dataset: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)
    mode: TeacherMode
    model_name: TeacherModelName
    trainer: TeacherTrainerName
    modalities: tuple[Modality, ...]
    modality_provenance: dict[Modality, UpstreamChampionModalityProvenance]
    latent_dim: int = Field(ge=4, le=1024)
    proj_dim: int = Field(ge=4, le=1024)
    param_count: int = Field(ge=1)
    seed: int = Field(ge=0)
    is_synthetic: bool
    n_subjects: int = Field(ge=1)
    n_windows: int = Field(ge=1)
    teacher_config_hash: str = Field(pattern=SHA256_HEX_PATTERN)
    manifest_sha256: str = Field(pattern=SHA256_HEX_PATTERN)
    window_ids_sha256: str = Field(pattern=SHA256_HEX_PATTERN)
    split_sha256_by_protocol: dict[SplitProtocol, str]
    oof_sha256: str = Field(pattern=SHA256_HEX_PATTERN)
    latents_sha256: str = Field(pattern=SHA256_HEX_PATTERN)
    fold_records: tuple[UpstreamChampionFoldRecord, ...]
    passed: bool

    @model_validator(mode="after")
    def _validate_digests(self) -> "UpstreamChampionTeacherAudit":
        if not self.modalities:
            msg = "modalities must be non-empty"
            raise ValueError(msg)
        if not self.split_sha256_by_protocol:
            msg = "split_sha256_by_protocol must be non-empty"
            raise ValueError(msg)
        for proto, digest in self.split_sha256_by_protocol.items():
            if not _is_sha256_hex(digest):
                msg = f"Invalid split SHA-256 digest for {proto!r}: {digest!r}"
                raise ValueError(msg)
        return self


class FrozenModalityRecord(BaseModel):
    """Frozen per-modality input embedding and normalization metadata anchored to deap_data_dir."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, validate_default=True)

    modality: Modality
    encoder_name: EncoderName
    embedding_dim: int = Field(ge=1, le=4096)
    encoder_config_hash: str = Field(pattern=SHA256_HEX_PATTERN)
    norm_audit_config_hash: str = Field(pattern=SHA256_HEX_PATTERN)
    apply_subject_baseline_centering: bool
    apply_fold_local_zscore: bool
    fold_calibration_subset: FoldCalibrationSubset
    input_parquet_rel_path: str = Field(min_length=1, max_length=256)
    input_parquet_sha256: str = Field(pattern=SHA256_HEX_PATTERN)
    fold_stats_rel_path: str = Field(min_length=1, max_length=256)
    fold_stats_sha256: str = Field(pattern=SHA256_HEX_PATTERN)
    normalization_audit_rel_path: str = Field(min_length=1, max_length=256)
    normalization_audit_sha256: str = Field(pattern=SHA256_HEX_PATTERN)

    @model_validator(mode="after")
    def _validate_paths(self) -> "FrozenModalityRecord":
        validate_safe_rel_posix_path(
            self.input_parquet_rel_path,
            field_name="input_parquet_rel_path",
        )
        validate_safe_rel_posix_path(
            self.fold_stats_rel_path,
            field_name="fold_stats_rel_path",
        )
        validate_safe_rel_posix_path(
            self.normalization_audit_rel_path,
            field_name="normalization_audit_rel_path",
        )
        return self


class FrozenFoldCheckpointRecord(BaseModel):
    """Frozen fold checkpoint pair anchored to deap_data_dir with SHA-256 digests."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, validate_default=True)

    protocol: SplitProtocol
    fold_id: int = Field(ge=0)
    fold_seed: int = Field(ge=0)
    n_train_windows: int = Field(ge=1)
    n_val_windows: int = Field(ge=1)
    n_test_windows: int = Field(ge=1)
    vk_epoch: int = Field(ge=1)
    final_epoch: int = Field(ge=1)
    pos_weight_valence: float = Field(gt=0.0, allow_inf_nan=False)
    pos_weight_arousal: float = Field(gt=0.0, allow_inf_nan=False)
    vk_checkpoint_rel_path: str = Field(min_length=1, max_length=256)
    vk_checkpoint_sha256: str = Field(pattern=SHA256_HEX_PATTERN)
    final_checkpoint_rel_path: str = Field(min_length=1, max_length=256)
    final_checkpoint_sha256: str = Field(pattern=SHA256_HEX_PATTERN)

    @model_validator(mode="after")
    def _validate_record(self) -> "FrozenFoldCheckpointRecord":
        if self.vk_epoch > self.final_epoch:
            msg = f"vk_epoch ({self.vk_epoch}) must be <= final_epoch ({self.final_epoch})"
            raise ValueError(msg)
        for field_name, rel_path in (
            ("vk_checkpoint_rel_path", self.vk_checkpoint_rel_path),
            ("final_checkpoint_rel_path", self.final_checkpoint_rel_path),
        ):
            validate_safe_rel_posix_path(rel_path, field_name=field_name)
            if not rel_path.endswith(".safetensors"):
                msg = f"{field_name} must end with '.safetensors', got {rel_path!r}"
                raise ValueError(msg)
        return self


class ChampionTeacherManifest(BaseModel):
    """Immutable Phase 2 handoff manifest (champion_manifest.json) in 1-way SHA-256 DAG."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, validate_default=True)

    schema_version: Literal["1.0"] = "1.0"
    dataset: Literal["deap"] = "deap"
    champion_mode: EvalCandidateMode
    model_name: TeacherModelName
    trainer: TeacherTrainerName
    is_synthetic: bool
    status: FreezeBundleStatus
    selection_mode_requested: Gate1CandidateModeChoice
    selection_reason: str = Field(min_length=1, max_length=512)
    modalities: tuple[Modality, ...]
    latent_dim: int = Field(ge=4, le=1024)
    proj_dim: int = Field(ge=4, le=1024)
    param_count: int = Field(ge=1)
    n_subjects: int = Field(ge=2)
    n_windows: int = Field(ge=2)
    seed: int = Field(ge=0)
    teacher_config_hash: str = Field(pattern=SHA256_HEX_PATTERN)
    window_ids_sha256: str = Field(pattern=SHA256_HEX_PATTERN)
    manifest_rel_path: str = Field(min_length=1, max_length=256)
    manifest_sha256: str = Field(pattern=SHA256_HEX_PATTERN)
    split_rel_paths_by_protocol: dict[SplitProtocol, str]
    split_sha256_by_protocol: dict[SplitProtocol, str]
    teacher_audit_rel_path: str = Field(min_length=1, max_length=256)
    teacher_audit_sha256: str = Field(pattern=SHA256_HEX_PATTERN)
    oof_predictions_rel_path: str = Field(min_length=1, max_length=256)
    oof_predictions_sha256: str = Field(pattern=SHA256_HEX_PATTERN)
    teacher_latents_rel_path: str = Field(min_length=1, max_length=256)
    teacher_latents_sha256: str = Field(pattern=SHA256_HEX_PATTERN)
    modality_records: dict[Modality, FrozenModalityRecord]
    fold_checkpoints: tuple[FrozenFoldCheckpointRecord, ...]
    generated_at_utc: str = Field(min_length=1, max_length=64)
    git_sha: str = Field(min_length=1, max_length=64)
    config_hash: str = Field(pattern=SHA256_HEX_PATTERN)
    gate1_config_hash: str = Field(pattern=SHA256_HEX_PATTERN)

    @model_validator(mode="after")
    def _validate_manifest(self) -> "ChampionTeacherManifest":
        if self.champion_mode == "multimodal":
            if self.modalities != ("eeg", "ppg") or self.model_name != "multimodal_teacher":
                msg = (
                    "champion_mode='multimodal' requires modalities=('eeg', 'ppg') "
                    "and model_name='multimodal_teacher'"
                )
                raise ValueError(msg)
        elif self.modalities != ("eeg", "ppg", "eda") or (
            self.model_name != "full_multimodal_teacher"
        ):
            msg = (
                "champion_mode='full_multimodal' requires modalities=('eeg', 'ppg', 'eda') "
                "and model_name='full_multimodal_teacher'"
            )
            raise ValueError(msg)

        if set(self.modality_records.keys()) != set(self.modalities):
            msg = (
                f"modality_records keys {sorted(self.modality_records.keys())} must match "
                f"modalities {list(self.modalities)}"
            )
            raise ValueError(msg)

        expected_protos = set(EVAL_PROTOCOLS)
        if set(self.split_rel_paths_by_protocol.keys()) != expected_protos:
            msg = f"split_rel_paths_by_protocol keys must equal {sorted(expected_protos)}"
            raise ValueError(msg)
        if set(self.split_sha256_by_protocol.keys()) != expected_protos:
            msg = f"split_sha256_by_protocol keys must equal {sorted(expected_protos)}"
            raise ValueError(msg)
        for proto, digest in self.split_sha256_by_protocol.items():
            if not _is_sha256_hex(digest):
                msg = f"Invalid split_sha256_by_protocol[{proto!r}]: {digest!r}"
                raise ValueError(msg)
        for proto, rel_path in self.split_rel_paths_by_protocol.items():
            validate_safe_rel_posix_path(
                rel_path,
                field_name=f"split_rel_paths_by_protocol[{proto}]",
            )

        for field_name, rel_path in (
            ("manifest_rel_path", self.manifest_rel_path),
            ("teacher_audit_rel_path", self.teacher_audit_rel_path),
            ("oof_predictions_rel_path", self.oof_predictions_rel_path),
            ("teacher_latents_rel_path", self.teacher_latents_rel_path),
        ):
            validate_safe_rel_posix_path(rel_path, field_name=field_name)

        if self.is_synthetic and self.status == "champion":
            msg = "Synthetic bundles are forbidden from carrying status='champion'"
            raise ValueError(msg)

        if not self.fold_checkpoints:
            msg = "fold_checkpoints must be non-empty"
            raise ValueError(msg)
        keys = [(r.protocol, r.fold_id) for r in self.fold_checkpoints]
        if len(set(keys)) != len(keys):
            msg = "fold_checkpoints must have unique (protocol, fold_id) keys"
            raise ValueError(msg)
        if keys != sorted(keys):
            msg = "fold_checkpoints must be strictly sorted by (protocol, fold_id)"
            raise ValueError(msg)
        return self


class Gate1CheckItem(BaseModel):
    """Single traffic-light check row in the unified Phase 1 Gate 1 report."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, validate_default=True)

    name: Gate1CheckName
    required: bool
    evaluated: bool
    integrity_passed: bool
    passed: bool
    summary_metric: float | None = Field(default=None, allow_inf_nan=False)
    detail: str = Field(min_length=1, max_length=512)
    caveats: tuple[str, ...] = Field(default=(), max_length=16)
    source_audit_rel_path: str | None = Field(default=None, max_length=256)
    source_audit_sha256: str | None = Field(default=None, pattern=SHA256_HEX_PATTERN)

    @field_validator("caveats")
    @classmethod
    def _validate_caveats(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        for entry in values:
            if not (1 <= len(entry) <= 256):
                msg = f"Each caveat must be 1..256 chars, got length {len(entry)}"
                raise ValueError(msg)
        return values

    @field_validator("source_audit_rel_path")
    @classmethod
    def _validate_source_rel_path(cls, value: str | None) -> str | None:
        if value is not None:
            validate_safe_rel_posix_path(value, field_name="source_audit_rel_path")
        return value


class Gate1Report(BaseModel):
    """Persisted Gate 1 Go/No-Go report (gate1_report.json) pinning champion_manifest_sha256."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, validate_default=True)

    schema_version: Literal["1.0"] = "1.0"
    selection_mode_requested: Gate1CandidateModeChoice
    selected_champion_mode: EvalCandidateMode
    selection_reason: str = Field(min_length=1, max_length=512)
    candidate_mean_primary_metric_by_mode: dict[EvalCandidateMode, float]
    candidate_deap_gate_passed_by_mode: dict[EvalCandidateMode, bool]
    marginal_eda_lift_summary: str | None = Field(default=None, max_length=512)
    is_synthetic: bool
    trainer: TeacherTrainerName
    status: FreezeBundleStatus
    checks: tuple[Gate1CheckItem, ...]
    required_checks_passed: int = Field(ge=0, le=6)
    required_checks_total: int = Field(ge=1, le=6)
    gate1_overall_passed: bool
    lineage_parity_passed: bool
    lineage_errors: tuple[str, ...] = Field(default=(), max_length=64)
    champion_manifest_sha256: str = Field(pattern=SHA256_HEX_PATTERN)
    deap_manifest_sha256: str = Field(pattern=SHA256_HEX_PATTERN)
    dens_manifest_sha256: str | None = Field(default=None, pattern=SHA256_HEX_PATTERN)
    generated_at_utc: str = Field(min_length=1, max_length=64)
    git_sha: str = Field(min_length=1, max_length=64)
    config_hash: str = Field(pattern=SHA256_HEX_PATTERN)
    gate1_config_hash: str = Field(pattern=SHA256_HEX_PATTERN)
    cache_hit: bool = False
    elapsed_sec: float = Field(gt=0.0, allow_inf_nan=False)
    dvc_status: DvcStatus
    mlflow_run_id: str | None = Field(default=None, max_length=128)
    mlflow_model_name: str | None = Field(default=None, pattern=SAFE_IDENTIFIER_PATTERN)
    mlflow_model_version: str | None = Field(default=None, pattern=r"^[1-9][0-9]*$")
    mlflow_alias: ModelAlias | None = None
    passed: bool
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _validate_report_invariants(self) -> "Gate1Report":
        if tuple(c.name for c in self.checks) != GATE1_CHECK_ORDER:
            msg = f"checks must follow exact canonical order {GATE1_CHECK_ORDER!r}"
            raise ValueError(msg)
        for mode, score in self.candidate_mean_primary_metric_by_mode.items():
            if not math.isfinite(score) or not (0.0 <= score <= 1.0):
                msg = (
                    f"candidate_mean_primary_metric_by_mode[{mode!r}] must be finite in [0, 1], "
                    f"got {score!r}"
                )
                raise ValueError(msg)
        if self.selected_champion_mode not in self.candidate_mean_primary_metric_by_mode:
            msg = "selected_champion_mode missing from candidate_mean_primary_metric_by_mode"
            raise ValueError(msg)
        if self.selected_champion_mode not in self.candidate_deap_gate_passed_by_mode:
            msg = "selected_champion_mode missing from candidate_deap_gate_passed_by_mode"
            raise ValueError(msg)

        expected_total = sum(1 for c in self.checks if c.required)
        expected_passed = sum(1 for c in self.checks if c.required and c.passed)
        if self.required_checks_total != expected_total:
            msg = (
                f"required_checks_total ({self.required_checks_total}) must equal {expected_total}"
            )
            raise ValueError(msg)
        if self.required_checks_passed != expected_passed:
            msg = (
                f"required_checks_passed ({self.required_checks_passed}) "
                f"must equal {expected_passed}"
            )
            raise ValueError(msg)

        expected_overall = (
            self.lineage_parity_passed and self.required_checks_passed == self.required_checks_total
        )
        if self.gate1_overall_passed != expected_overall:
            msg = (
                f"gate1_overall_passed ({self.gate1_overall_passed}) must equal {expected_overall}"
            )
            raise ValueError(msg)

        expected_status: FreezeBundleStatus = (
            "champion"
            if (self.gate1_overall_passed and not self.is_synthetic and self.passed)
            else "diagnostic_only"
        )
        if self.status != expected_status:
            msg = f"status ({self.status!r}) must equal {expected_status!r}"
            raise ValueError(msg)
        if self.mlflow_alias == "champion" and self.status != "champion":
            msg = "mlflow_alias='champion' is forbidden unless status == 'champion'"
            raise ValueError(msg)
        return self


class Gate1DryRunPlan(BaseModel):
    """Side-effect-free pre-flight plan returned by plan_gate1_dry_run()."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, validate_default=True)

    selection_mode_requested: Gate1CandidateModeChoice
    selected_champion_mode: EvalCandidateMode
    selection_reason: str = Field(min_length=1, max_length=512)
    is_synthetic: bool
    trainer: TeacherTrainerName
    deap_data_dir: StrictPath
    dens_data_dir: StrictPath
    transfer_dir: StrictPath
    registry_dir: StrictPath
    upstream_audits_found: dict[str, bool]
    expected_frozen_checkpoints: int = Field(ge=1)
    would_pass_gate1: bool
    would_freeze_status: FreezeBundleStatus
    would_register_mlflow_champion: bool
    warnings: tuple[str, ...] = ()


class Gate1VerificationResult(BaseModel):
    """Read-only 4-gate verification outcome for P1-S17 Gate 1 freeze bundle."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, validate_default=True)

    passed: bool
    registry_dir: StrictPath
    is_synthetic: bool
    selected_champion_mode: EvalCandidateMode | None = None
    status: FreezeBundleStatus | None = None
    gate1_overall_passed: bool | None = None
    verified_checkpoint_count: int = Field(ge=0)
    verified_artifact_count: int = Field(ge=0)
    dvc_status: DvcStatus
    report: Gate1Report | None = None
    manifest: ChampionTeacherManifest | None = None
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
