"""Pure Pydantic v2 schemas and constants for P1-S11 multimodal & EEG-only teacher training."""

import math
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from samav.compute.base import HardwareTelemetry
from samav.config.schema import (
    SAFE_IDENTIFIER_PATTERN,
    BaselineTarget,
    CheckpointType,
    ComputeBackendName,
    EncoderName,
    FoldCalibrationSubset,
    Modality,
    SplitProtocol,
    StrictPath,
    TeacherMode,
    TeacherModelName,
    TeacherTrainerName,
)
from samav.data.schemas import DvcStatus

OOF_FILENAME: Final[str] = "oof_predictions.parquet"
LATENTS_FILENAME: Final[str] = "teacher_latents.parquet"
HISTORY_FILENAME: Final[str] = "training_history.parquet"
TEACHER_AUDIT_FILENAME: Final[str] = "teacher_audit.json"
TEACHER_LOCK_FILENAME: Final[str] = ".teacher.lock"
CHECKPOINTS_DIRNAME: Final[str] = "checkpoints"
VK_CHECKPOINT_FILENAME: Final[str] = "best_val.safetensors"
FINAL_CHECKPOINT_FILENAME: Final[str] = "final_epoch.safetensors"
SHA256_HEX_PATTERN: Final[str] = r"^[0-9a-f]{64}$"

TEACHER_TARGETS: Final[tuple[BaselineTarget, ...]] = ("valence", "arousal", "stress")
CHECKPOINT_TYPES: Final[tuple[CheckpointType, ...]] = ("vk", "final")
ACTIVE_LATENT_ROLES: Final[tuple[str, ...]] = ("train", "val", "test")
R1_2_TEACHER_MODES: Final[tuple[TeacherMode, ...]] = ("multimodal", "eeg_only")
ALL_TEACHER_MODES: Final[tuple[TeacherMode, ...]] = (
    "multimodal",
    "eeg_only",
    "full_multimodal",
)
TEACHER_MODES: Final[tuple[TeacherMode, ...]] = R1_2_TEACHER_MODES


def _is_sha256_hex(value: str) -> bool:
    return len(value) == 64 and all(ch in "0123456789abcdef" for ch in value)


def _assert_finite(value: float, field_name: str) -> float:
    if not math.isfinite(value):
        msg = f"{field_name} must be finite, got {value!r}"
        raise ValueError(msg)
    return value


class TeacherConfusionMatrixCounts(BaseModel):
    """Binary confusion matrix counts (tn, fp, fn, tp) for pooled teacher OOF metrics."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, validate_default=True)

    tn: int = Field(ge=0)
    fp: int = Field(ge=0)
    fn: int = Field(ge=0)
    tp: int = Field(ge=0)


class ModalityInputProvenance(BaseModel):
    """Cryptographic provenance for one active modality's P1-S10 normalized embedding input."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, validate_default=True)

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


class FoldTrainingRecord(BaseModel):
    """Per-(protocol, fold_id) dual-checkpoint training summary and checkpoint digests."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, validate_default=True)

    protocol: SplitProtocol
    fold_id: int = Field(ge=0)
    fold_seed: int = Field(ge=0)
    n_train_windows: int = Field(ge=1)
    n_val_windows: int = Field(ge=1)
    n_test_windows: int = Field(ge=1)
    n_excluded_windows: int = Field(ge=0)
    vk_epoch: int = Field(ge=1)
    vk_val_auroc_mean: float = Field(ge=0.0, le=1.0)
    vk_val_loss: float = Field(ge=0.0)
    final_epoch: int = Field(ge=1)
    final_val_auroc_mean: float = Field(ge=0.0, le=1.0)
    final_val_loss: float = Field(ge=0.0)
    vk_checkpoint_rel_path: str = Field(min_length=1, max_length=256)
    vk_checkpoint_sha256: str = Field(pattern=SHA256_HEX_PATTERN)
    final_checkpoint_rel_path: str = Field(min_length=1, max_length=256)
    final_checkpoint_sha256: str = Field(pattern=SHA256_HEX_PATTERN)
    pos_weight_valence: float = Field(gt=0.0)
    pos_weight_arousal: float = Field(gt=0.0)

    @field_validator(
        "vk_val_auroc_mean",
        "vk_val_loss",
        "final_val_auroc_mean",
        "final_val_loss",
        "pos_weight_valence",
        "pos_weight_arousal",
    )
    @classmethod
    def _validate_finite_float(cls, value: float) -> float:
        return _assert_finite(value, "FoldTrainingRecord field")

    @model_validator(mode="after")
    def _validate_epochs(self) -> "FoldTrainingRecord":
        if self.vk_epoch > self.final_epoch:
            msg = f"vk_epoch ({self.vk_epoch}) must be <= final_epoch ({self.final_epoch})"
            raise ValueError(msg)
        return self


class CheckpointMetricSummary(BaseModel):
    """Pooled out-of-fold evaluation metrics for one (protocol, checkpoint_type, target)."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, validate_default=True)

    protocol: SplitProtocol
    checkpoint_type: CheckpointType
    target: BaselineTarget
    num_folds: int = Field(ge=1)
    n_test_samples: int = Field(ge=1)
    n_subjects: int = Field(ge=1)
    balanced_accuracy: float = Field(ge=0.0, le=1.0)
    macro_f1: float = Field(ge=0.0, le=1.0)
    auroc: float = Field(ge=0.0, le=1.0)
    confusion_matrix: TeacherConfusionMatrixCounts

    @field_validator("balanced_accuracy", "macro_f1", "auroc")
    @classmethod
    def _validate_finite_float(cls, value: float) -> float:
        return _assert_finite(value, "CheckpointMetricSummary field")


class TeacherAuditReport(BaseModel):
    """Persisted provenance, dual-checkpoint metrics, anti-collapse, and audit report."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, validate_default=True)

    schema_version: Literal["1.0"] = "1.0"
    dataset: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)
    mode: TeacherMode
    model_name: TeacherModelName
    trainer: TeacherTrainerName
    backend: ComputeBackendName
    modalities: tuple[Modality, ...]
    modality_provenance: dict[Modality, ModalityInputProvenance]
    latent_dim: int = Field(ge=4, le=1024)
    proj_dim: int = Field(ge=4, le=1024)
    param_count: int = Field(ge=1)
    max_epochs: int = Field(ge=1, le=500)
    seed: int = Field(ge=0)
    is_synthetic: bool
    n_subjects: int = Field(ge=1)
    n_windows: int = Field(ge=1)
    generated_at_utc: str = Field(min_length=1, max_length=64)
    git_sha: str = Field(min_length=1, max_length=64)
    config_hash: str = Field(pattern=SHA256_HEX_PATTERN)
    teacher_config_hash: str = Field(pattern=SHA256_HEX_PATTERN)
    manifest_sha256: str = Field(pattern=SHA256_HEX_PATTERN)
    window_ids_sha256: str = Field(pattern=SHA256_HEX_PATTERN)
    split_sha256_by_protocol: dict[SplitProtocol, str]
    oof_sha256: str = Field(pattern=SHA256_HEX_PATTERN)
    latents_sha256: str = Field(pattern=SHA256_HEX_PATTERN)
    history_sha256: str = Field(pattern=SHA256_HEX_PATTERN)
    fold_records: tuple[FoldTrainingRecord, ...]
    metrics: tuple[CheckpointMetricSummary, ...]
    latent_median_std_by_checkpoint: dict[CheckpointType, float]
    latent_min_fold_median_std_by_checkpoint: dict[CheckpointType, float]
    hardware: HardwareTelemetry
    cache_hit: bool = False
    elapsed_sec: float = Field(gt=0.0)
    dvc_status: DvcStatus
    mlflow_run_id: str | None = Field(default=None, max_length=128)
    passed: bool
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    @field_validator("elapsed_sec")
    @classmethod
    def _validate_elapsed(cls, value: float) -> float:
        return _assert_finite(value, "elapsed_sec")

    @model_validator(mode="after")
    def _validate_invariants(self) -> "TeacherAuditReport":
        if not self.modalities:
            msg = "modalities must be non-empty"
            raise ValueError(msg)
        if set(self.modality_provenance.keys()) != set(self.modalities):
            msg = (
                f"modality_provenance keys {sorted(self.modality_provenance.keys())} "
                f"must match modalities {list(self.modalities)}"
            )
            raise ValueError(msg)
        if not self.split_sha256_by_protocol:
            msg = "split_sha256_by_protocol must be non-empty"
            raise ValueError(msg)
        for proto, digest in self.split_sha256_by_protocol.items():
            if not _is_sha256_hex(digest):
                msg = f"Invalid SHA-256 digest for protocol {proto!r}: {digest!r}"
                raise ValueError(msg)
        for ckpt_map_name, ckpt_map in (
            ("latent_median_std_by_checkpoint", self.latent_median_std_by_checkpoint),
            (
                "latent_min_fold_median_std_by_checkpoint",
                self.latent_min_fold_median_std_by_checkpoint,
            ),
        ):
            if set(ckpt_map.keys()) != set(CHECKPOINT_TYPES):
                msg = f"{ckpt_map_name} must contain keys {list(CHECKPOINT_TYPES)}"
                raise ValueError(msg)
            for ckpt, val in ckpt_map.items():
                _assert_finite(val, f"{ckpt_map_name}[{ckpt}]")
                if val < 0.0:
                    msg = f"{ckpt_map_name}[{ckpt}] must be >= 0.0, got {val}"
                    raise ValueError(msg)
        return self


class TeacherDryRunPlan(BaseModel):
    """Read-only execution plan returned by plan_teacher_dry_run()."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, validate_default=True)

    dataset: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)
    mode: TeacherMode
    model_name: TeacherModelName
    trainer: TeacherTrainerName
    modalities: tuple[Modality, ...]
    encoders_by_modality: dict[Modality, EncoderName]
    is_synthetic: bool
    processed_dir: StrictPath
    splits_dir: StrictPath
    embeddings_root: StrictPath
    normalized_root: StrictPath
    teacher_dir: StrictPath
    manifest_sha256: str = Field(pattern=SHA256_HEX_PATTERN)
    window_ids_sha256: str = Field(pattern=SHA256_HEX_PATTERN)
    split_sha256_by_protocol: dict[SplitProtocol, str]
    estimated_latents_bytes: int = Field(ge=0)
    max_parquet_bytes: int = Field(ge=1024)
    n_subjects: int = Field(ge=1)
    n_windows: int = Field(ge=1)
    total_folds: int = Field(ge=1)


class TeacherVerificationResult(BaseModel):
    """Read-only 5-gate verification outcome for one (dataset, mode) teacher directory."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, validate_default=True)

    passed: bool
    teacher_dir: StrictPath
    mode: TeacherMode
    audit_report: TeacherAuditReport | None = None
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()


class MultiModeTeacherVerificationResult(BaseModel):
    """Aggregated JSON envelope for `samav teacher verify --mode all`."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, validate_default=True)

    passed: bool
    dataset: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)
    is_synthetic: bool
    results: dict[TeacherMode, TeacherVerificationResult]
