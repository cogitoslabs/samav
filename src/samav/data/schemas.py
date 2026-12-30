"""Strict Pydantic v2 schemas and containers for canonical datasets."""

from dataclasses import dataclass
from typing import Final, Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

from samav.config.schema import Modality

Quadrant = Literal["HAHV", "HALV", "LAHV", "LALV"]
SourceType = Literal["local_zip", "auth_url", "local_bids", "openneuro", "synthetic"]
StimulusMappingMode = Literal["ratings_csv", "identity_override", "bids_events_beh"]
DvcStatus = Literal["synced", "modified", "untracked", "unavailable", "skipped"]
S3SyncStatus = Literal["synced", "skipped", "dry_run"]

SUBJECT_ID_PATTERN: Final[str] = r"^s[0-9]{2}$"
SIGNAL_PATH_PATTERN: Final[str] = r"^signals/s[0-9]{2}\.npz$"

AUDIT_FIELD_NAMES: Final[tuple[str, ...]] = (
    "audit_consensus_valence",
    "audit_consensus_arousal",
    "audit_consensus_quadrant",
    "audit_is_concordant",
    "audit_consensus_agreement_ratio",
)


class ChannelMetadata(BaseModel):
    """Ordered channel names, modalities, and temporal constants for a dataset."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    names: tuple[str, ...] = Field(min_length=1)
    modalities: tuple[Modality, ...] = Field(min_length=1)
    sample_rate_hz: int = Field(ge=1)
    baseline_end_sample: int = Field(ge=0)


class TrialRating(BaseModel):
    """Raw continuous SAM ratings and explicit canonical stimulus identity for one trial."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    trial_idx: int = Field(ge=0)
    stimulus_id: int = Field(ge=1)
    valence: float
    arousal: float
    dominance: float
    liking: float


@dataclass(frozen=True, slots=True)
class SubjectRecord:
    """In-memory canonical signal archive and ratings for a single subject."""

    subject_id: str
    signals: NDArray[np.float32]
    ratings: tuple[TrialRating, ...]


class ManifestRow(BaseModel):
    """Strict Pydantic v2 contract mirroring a single row of manifest.parquet."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    window_id: int = Field(ge=0)
    dataset: str = Field(min_length=1)
    subject_id: str = Field(pattern=SUBJECT_ID_PATTERN)
    stimulus_id: int = Field(ge=1)
    trial_idx: int = Field(ge=0)
    window_idx: int = Field(ge=0)
    signal_path: str = Field(pattern=SIGNAL_PATH_PATTERN)
    start_sample: int = Field(ge=0)
    end_sample: int = Field(ge=1)
    baseline_end_sample: int = Field(ge=0)
    sample_rate_hz: int = Field(ge=1)
    valence_raw: float
    arousal_raw: float
    dominance_raw: float
    liking_raw: float
    valence_bin: Literal[0, 1]
    arousal_bin: Literal[0, 1]
    quadrant: Quadrant
    is_neutral_valence: bool
    is_neutral_arousal: bool
    is_valid_signal: bool
    audit_consensus_valence: float = Field(
        json_schema_extra={"evaluation_only": True, "subset_dependent": True},
    )
    audit_consensus_arousal: float = Field(
        json_schema_extra={"evaluation_only": True, "subset_dependent": True},
    )
    audit_consensus_quadrant: Quadrant = Field(
        json_schema_extra={"evaluation_only": True, "subset_dependent": True},
    )
    audit_is_concordant: bool = Field(
        json_schema_extra={"evaluation_only": True, "subset_dependent": True},
    )
    audit_consensus_agreement_ratio: float = Field(
        ge=0.0,
        le=1.0,
        json_schema_extra={"evaluation_only": True, "subset_dependent": True},
    )


MANIFEST_COLUMNS: Final[tuple[str, ...]] = tuple(ManifestRow.model_fields.keys())


class DroppedTrialRecord(BaseModel):
    """Audit record for a raw trial dropped during BIDS event/behavior alignment."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    bids_subject_id: str = Field(min_length=1)
    event_index: int = Field(ge=0)
    label: str
    reason: str = Field(min_length=1)


class ProvenanceManifest(BaseModel):
    """Auditable raw dataset onboarding manifest (provenance.json)."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    schema_version: Literal["1.0"] = "1.0"
    dataset: str = Field(min_length=1)
    version: str = Field(min_length=1)
    onboarded_at_utc: str = Field(min_length=1)
    source_type: SourceType
    source_label: str = Field(min_length=1)
    stimulus_mapping_mode: StimulusMappingMode
    file_count: int = Field(ge=2, le=2048)
    files: dict[str, str]
    s3_uri: str | None = None
    snapshot_tag: str | None = None
    license: str | None = None
    cardiac_source: Literal["ppg", "chest_ecg"] | None = None
    channel_map: dict[str, str] = Field(default_factory=dict)
    excluded_subjects: dict[str, str] = Field(default_factory=dict)
    dropped_trials: tuple[DroppedTrialRecord, ...] = ()
    subject_id_map: dict[str, str] = Field(default_factory=dict)
    stimulus_id_map: dict[str, int] = Field(default_factory=dict)


class DatasetAuditReport(BaseModel):
    """Canonical dataset integrity and label audit summary (audit_report.json)."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    schema_version: Literal["1.0"] = "1.0"
    dataset: str = Field(min_length=1)
    version: str = Field(min_length=1)
    source_type: SourceType
    generated_at_utc: str = Field(min_length=1)
    git_sha: str = Field(min_length=1)
    config_hash: str = Field(min_length=1)
    expected_subjects: int = Field(ge=2)
    actual_subjects: int = Field(ge=0)
    expected_windows: int = Field(ge=0)
    actual_windows: int = Field(ge=0)
    manifest_bytes: int = Field(ge=0)
    schema_valid: bool
    nan_inf_count: int = Field(ge=0)
    flatline_channel_count: int = Field(ge=0)
    invalid_signal_windows: int = Field(ge=0)
    quadrant_counts: dict[Quadrant, int]
    neutral_valence_count: int = Field(ge=0)
    neutral_arousal_count: int = Field(ge=0)
    neutral_valence_ratio: float = Field(ge=0.0, le=1.0)
    neutral_arousal_ratio: float = Field(ge=0.0, le=1.0)
    concordant_window_count: int = Field(ge=0)
    concordant_ratio: float = Field(ge=0.0, le=1.0)
    dvc_status: DvcStatus
    s3_raw_sync_status: S3SyncStatus
    passed: bool
    errors: tuple[str, ...]
    warnings: tuple[str, ...]
    unique_stimuli: int | None = Field(default=None, ge=0)
    min_subjects_per_stimulus: int | None = Field(default=None, ge=0)
    min_trials_per_subject: int | None = Field(default=None, ge=0)
    max_trials_per_subject: int | None = Field(default=None, ge=0)
    excluded_subjects_count: int = Field(default=0, ge=0)
    dropped_trials_count: int = Field(default=0, ge=0)


class DensDryRunPlan(BaseModel):
    """Non-mutating execution plan returned when `run_dens_pipeline(..., dry_run=True)`."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    schema_version: Literal["1.0"] = "1.0"
    dataset: str = Field(min_length=1)
    version: str = Field(min_length=1)
    source_type: SourceType
    raw_dir: str = Field(min_length=1)
    processed_dir: str = Field(min_length=1)
    s3_uri: str | None = None
    s3_raw_sync_status: S3SyncStatus
    expected_subjects: int = Field(ge=2)
    expected_total_trials: int = Field(ge=1)
    expected_windows: int = Field(ge=1)
    excluded_subjects: dict[str, str] = Field(default_factory=dict)
    dropped_trials_count: int = Field(default=0, ge=0)
    apply_eeg_car: bool
    highpass_hz: float | None = Field(default=None, allow_inf_nan=False)
    raw_sample_rate_hz: int = Field(ge=1)
    sample_rate_hz: int = Field(ge=1)
    warnings: tuple[str, ...] = ()
