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
    EvalCandidateMode,
    EvalCheckpointType,
    EvalMetricName,
    EvalModelName,
    EvalReferenceTeacherMode,
    Modality,
    SplitProtocol,
    StrictPath,
    TransferMode,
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
