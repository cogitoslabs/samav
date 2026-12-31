"""Strict Pydantic v2 configuration schemas and domain bounds for SAMAV."""

import re
from pathlib import Path, PurePosixPath
from typing import Annotated, Final, Literal
from urllib.parse import urlparse

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, field_validator, model_validator

SCHEMA_VERSION: Final[str] = "1.0"
MIN_SEED: Final[int] = 0
MAX_SEED: Final[int] = 4_294_967_295
MAX_CONFIG_YAML_BYTES: Final[int] = 1_048_576
MAX_CONFIG_FILES: Final[int] = 64
MAX_CONFIG_DEPTH: Final[int] = 16
MAX_CLI_OVERRIDES: Final[int] = 64
MAX_OVERRIDE_LENGTH: Final[int] = 1_024
SAFE_IDENTIFIER_PATTERN: Final[str] = r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$"
MAX_TRACKING_TAGS: Final[int] = 32
MAX_TAG_VALUE_LENGTH: Final[int] = 256
MAX_TRACKING_TIMEOUT_SECONDS: Final[int] = 300
RESERVED_PROVENANCE_TAGS: Final[frozenset[str]] = frozenset(
    {"env", "git_sha", "git_dirty", "config_hash", "phase", "release", "mlflow.parentRunId"}
)

_SAFE_IDENTIFIER_REGEX: Final[re.Pattern[str]] = re.compile(SAFE_IDENTIFIER_PATTERN)
_LOOPBACK_HOSTS: Final[frozenset[str]] = frozenset({"127.0.0.1", "localhost", "::1"})

LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
SamavEnv = Literal["dev", "qa", "prod"]
ModelAlias = Literal["candidate", "staging", "champion"]
Modality = Literal["eeg", "eda", "ppg"]
SplitProtocol = Literal["loso", "lso", "bi_disjoint"]
BiDisjointMode = Literal["diagonal", "full_grid"]
BaselineModelName = Literal["eeg_classical", "peripheral_classical", "multimodal_classical"]
BaselineTarget = Literal["valence", "arousal", "stress"]
CovEstimator = Literal["lwf", "oas", "scm"]
RiemannMetric = Literal["riemann", "euclid", "logeuclid"]
ComputeBackendName = Literal["local", "colab", "aws_spot"]
GpuType = Literal["CPU", "T4", "L4", "A10G", "A100", "L40S"]
AmpDtype = Literal["bfloat16", "float16", "float32"]
SkyPilotMode = Literal["managed_job", "ephemeral_cluster"]
EncoderName = Literal["luna", "reve", "normwear2", "edamame", "mock"]
EmbeddingModality = Literal["eeg", "ppg", "eda"]
MODALITY_ALLOWED_ENCODERS: Final[dict[EmbeddingModality, frozenset[EncoderName]]] = {
    "eeg": frozenset({"luna", "reve", "mock"}),
    "ppg": frozenset({"normwear2", "mock"}),
    "eda": frozenset({"edamame", "mock"}),
}
BANDPASS_SUPPORTED_ENCODERS: Final[frozenset[EncoderName]] = frozenset({"normwear2"})
PoolingMode = Literal["mean"]
ChannelNormMode = Literal["zscore", "none"]
FoldCalibrationSubset = Literal["all_train", "low_arousal_or_neutral_train"]
TeacherMode = Literal["multimodal", "eeg_only", "full_multimodal"]
TeacherTrainerName = Literal["torch", "mock"]
CheckpointType = Literal["vk", "final"]
TeacherModelName = Literal["multimodal_teacher", "eeg_only_teacher", "full_multimodal_teacher"]
TeacherLatentRole = Literal["train", "val", "test"]
EvalMetricName = Literal["auroc", "balanced_accuracy", "macro_f1"]
ConcordanceMetricName = Literal["balanced_accuracy", "accuracy"]
ConcordanceAggregationMode = Literal["target_mean", "per_slice"]
EvalCandidateMode = Literal["multimodal", "full_multimodal"]
EvalReferenceTeacherMode = Literal["eeg_only", "multimodal"]
EvalCheckpointType = Literal["vk", "final", "none"]
EvalModelName = Literal[
    "multimodal_teacher",
    "full_multimodal_teacher",
    "eeg_only_teacher",
    "multimodal_classical",
    "eeg_classical",
    "peripheral_classical",
    "chance_baseline",
]
TransferMode = Literal["multimodal", "eeg_only"]
TransferModesChoice = Literal["all", "multimodal", "eeg_only"]
IdentityProbeModesChoice = Literal["all", "multimodal", "eeg_only", "full_multimodal"]
IdentityProbeStage = Literal["raw", "normalized", "teacher_latent"]
Gate1CandidateModeChoice = Literal["auto", "multimodal", "full_multimodal"]

HF_COMMIT_SHA_PATTERN: Final[str] = r"^[0-9a-f]{40}$"
HF_REPO_ID_PATTERN: Final[str] = r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$"
_HF_COMMIT_SHA_REGEX: Final[re.Pattern[str]] = re.compile(HF_COMMIT_SHA_PATTERN)
_HF_REPO_ID_REGEX: Final[re.Pattern[str]] = re.compile(HF_REPO_ID_PATTERN)

AWS_REGION_PATTERN: Final[str] = r"^[a-z]{2}-[a-z]+-[0-9]$"
INSTANCE_TYPE_PATTERN: Final[str] = r"^[a-z][a-z0-9]{1,15}\.[a-z0-9]{1,16}$"
ACCELERATOR_SPEC_PATTERN: Final[str] = r"^(?:T4|L4|A10G|A100|L40S):1$"
_AWS_REGION_REGEX: Final[re.Pattern[str]] = re.compile(AWS_REGION_PATTERN)

_HOSTNAME_REGEX: Final[re.Pattern[str]] = re.compile(
    r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?)*$"
)

ENV_DEFAULT_ALIAS: Final[dict[SamavEnv, ModelAlias]] = {
    "dev": "candidate",
    "qa": "staging",
    "prod": "champion",
}


def _parse_strict_path(value: object) -> Path:
    """Validate and parse a filesystem path from str or Path without implicit coercion."""
    if isinstance(value, Path):
        raw_text = str(value)
    elif isinstance(value, str):
        raw_text = value
    else:
        msg = f"Expected str or Path for path field, got {type(value).__name__}"
        raise ValueError(msg)

    if not raw_text or not raw_text.strip():
        msg = "Path value must be non-empty"
        raise ValueError(msg)

    if "\x00" in raw_text or any(ord(ch) < 32 for ch in raw_text):
        msg = "Path value must not contain null bytes or control characters"
        raise ValueError(msg)

    return Path(raw_text)


StrictPath = Annotated[Path, BeforeValidator(_parse_strict_path)]


def _strict_sequence_to_tuple(value: object) -> object:
    """Accept only list or tuple (rejecting str/bytes/mapping) and return an immutable tuple."""
    if isinstance(value, (list, tuple)):
        return tuple(value)
    msg = f"Expected list or tuple, got {type(value).__name__}"
    raise ValueError(msg)


def validate_safe_rel_posix_path(
    value: str,
    *,
    field_name: str,
    max_length: int = 256,
) -> str:
    """Validate a safe relative POSIX path without traversal, drive colon, or control chars."""
    if not value or not value.strip():
        msg = f"{field_name} must be non-empty"
        raise ValueError(msg)
    if len(value) > max_length:
        msg = f"{field_name} exceeds maximum length of {max_length} characters"
        raise ValueError(msg)
    if "\x00" in value or any(ord(ch) < 32 for ch in value):
        msg = f"{field_name} must not contain null bytes or control characters"
        raise ValueError(msg)
    if "\\" in value or value.startswith("/") or ":" in value:
        msg = f"{field_name} must be a relative POSIX path, got {value!r}"
        raise ValueError(msg)
    parts = PurePosixPath(value).parts
    if not parts or any(part in ("..", ".", "") for part in parts):
        msg = f"{field_name} must not contain traversal segments, got {value!r}"
        raise ValueError(msg)
    return value.strip("/")


_validate_safe_rel_posix_path = validate_safe_rel_posix_path


class DatasetChannelSpec(BaseModel):
    """Single canonical channel mapping entry from raw index to named modality."""

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        frozen=True,
        validate_default=True,
    )

    raw_index: int = Field(ge=0)
    raw_name: str | None = Field(default=None, pattern=SAFE_IDENTIFIER_PATTERN)
    name: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)
    modality: Modality


class DatasetConfig(BaseModel):
    """Dataset canonicalization, label mapping, and security bounds configuration."""

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        frozen=True,
        validate_default=True,
    )

    name: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)
    version: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)
    raw_sample_rate_hz: int | None = Field(default=None, ge=1)
    sample_rate_hz: int = Field(ge=1)
    openneuro_dataset_id: str | None = Field(default=None, pattern=r"^ds[0-9]{6}$")
    license: str | None = Field(default=None, pattern=SAFE_IDENTIFIER_PATTERN)
    cardiac_source: Literal["ppg", "chest_ecg"] = "ppg"
    apply_eeg_car: bool = False
    highpass_hz: float | None = Field(default=None, gt=0.0, allow_inf_nan=False)
    resting_baseline_min_sec: float | None = Field(default=None, gt=0.0, allow_inf_nan=False)
    excluded_subjects: Annotated[
        tuple[str, ...],
        BeforeValidator(_strict_sequence_to_tuple),
    ] = ()
    expected_subjects: int = Field(ge=2)
    min_synthetic_subjects: int = Field(ge=2)
    max_synthetic_subjects: int = Field(ge=2)
    expected_trials_per_subject: int = Field(ge=1)
    allow_variable_trials_per_subject: bool = False
    min_trials_per_subject: int | None = Field(default=None, ge=1)
    max_trials_per_subject: int | None = Field(default=None, ge=1)
    expected_total_trials: int | None = Field(default=None, ge=1)
    expected_unique_stimuli: int | None = Field(default=None, ge=1)
    require_stimulus_bijection: bool = True
    synthetic_stimulus_pool_size: int | None = Field(default=None, ge=4)
    expected_samples_per_trial: int = Field(ge=1)
    baseline_sec: int = Field(ge=0)
    trial_sec: int = Field(ge=1)
    window_sec: int = Field(ge=1)
    step_sec: int = Field(ge=1)
    sam_min: float
    sam_max: float
    sam_cutoff: float
    sam_high_inclusive: bool
    neutral_band_low: float
    neutral_band_high: float
    flatline_std_epsilon: float = Field(gt=0.0)
    require_stimulus_mapping: bool
    ratings_match_atol: float = Field(gt=0.0)
    raw_subdir: str
    processed_subdir: str
    synthetic_raw_subdir: str
    synthetic_processed_subdir: str
    raw_s3_prefix: str
    max_zip_members: int = Field(ge=1)
    max_zip_member_bytes: int = Field(ge=1)
    max_zip_total_bytes: int = Field(ge=1)
    max_raw_files: int = Field(default=512, ge=1, le=2048)
    max_raw_file_bytes: int = Field(default=536_870_912, ge=1024)
    max_raw_total_bytes: int = Field(default=8_589_934_592, ge=1024)
    max_manifest_bytes: int = Field(ge=1024)
    download_timeout_seconds: int = Field(ge=1)
    dvc_status_timeout_seconds: int = Field(ge=1)
    terraform_timeout_seconds: int = Field(ge=1)
    lock_timeout_seconds: int = Field(ge=1)
    stale_lock_ttl_seconds: int = Field(ge=1)
    ui_waveform_cache_entries: int = Field(ge=1)
    allowed_download_hosts: Annotated[
        tuple[str, ...],
        BeforeValidator(_strict_sequence_to_tuple),
    ]
    channels: Annotated[
        tuple[DatasetChannelSpec, ...],
        BeforeValidator(_strict_sequence_to_tuple),
    ]

    @model_validator(mode="after")
    def _validate_invariants(self) -> "DatasetConfig":
        """Enforce temporal, label, channel, host, path, and operational bound invariants."""
        if self.expected_samples_per_trial % self.sample_rate_hz != 0:
            msg = "expected_samples_per_trial must be an exact multiple of sample_rate_hz"
            raise ValueError(msg)
        total_sec = self.expected_samples_per_trial // self.sample_rate_hz
        if self.baseline_sec + self.trial_sec != total_sec:
            msg = (
                f"baseline_sec ({self.baseline_sec}) + trial_sec ({self.trial_sec}) "
                f"must equal {total_sec}"
            )
            raise ValueError(msg)
        if self.window_sec > self.trial_sec:
            msg = "window_sec must be <= trial_sec"
            raise ValueError(msg)
        if (self.trial_sec - self.window_sec) % self.step_sec != 0:
            msg = "(trial_sec - window_sec) must be evenly divisible by step_sec"
            raise ValueError(msg)
        if not (
            2
            <= self.min_synthetic_subjects
            <= self.max_synthetic_subjects
            <= self.expected_subjects
        ):
            msg = (
                "Must satisfy 2 <= min_synthetic_subjects <= "
                "max_synthetic_subjects <= expected_subjects"
            )
            raise ValueError(msg)
        if not (
            self.sam_min
            < self.neutral_band_low
            <= self.sam_cutoff
            <= self.neutral_band_high
            < self.sam_max
        ):
            msg = (
                "Must satisfy sam_min < neutral_band_low <= sam_cutoff <= "
                "neutral_band_high < sam_max"
            )
            raise ValueError(msg)
        if self.max_zip_total_bytes < self.max_zip_member_bytes:
            msg = "max_zip_total_bytes must be >= max_zip_member_bytes"
            raise ValueError(msg)
        if self.max_raw_total_bytes < self.max_raw_file_bytes:
            msg = "max_raw_total_bytes must be >= max_raw_file_bytes"
            raise ValueError(msg)
        if self.highpass_hz is not None:
            input_sr = self.raw_sample_rate_hz or self.sample_rate_hz
            if self.highpass_hz >= input_sr / 2.0:
                msg = f"highpass_hz ({self.highpass_hz}) must be < Nyquist ({input_sr / 2.0})"
                raise ValueError(msg)
        if self.allow_variable_trials_per_subject:
            if (
                self.min_trials_per_subject is None
                or self.max_trials_per_subject is None
                or self.expected_total_trials is None
            ):
                msg = (
                    "allow_variable_trials_per_subject=True requires min_trials_per_subject, "
                    "max_trials_per_subject, and expected_total_trials"
                )
                raise ValueError(msg)
            if not (
                1
                <= self.min_trials_per_subject
                <= self.max_trials_per_subject
                <= self.expected_trials_per_subject
            ):
                msg = (
                    "Must satisfy 1 <= min_trials_per_subject <= "
                    "max_trials_per_subject <= expected_trials_per_subject"
                )
                raise ValueError(msg)
            min_total = self.expected_subjects * self.min_trials_per_subject
            max_total = self.expected_subjects * self.max_trials_per_subject
            if not (min_total <= self.expected_total_trials <= max_total):
                msg = (
                    f"expected_total_trials ({self.expected_total_trials}) must lie within "
                    f"[{min_total}, {max_total}]"
                )
                raise ValueError(msg)
        if self.resting_baseline_min_sec is not None:
            min_req_sec = (
                self.max_trials_per_subject or self.expected_trials_per_subject
            ) * self.baseline_sec
            if self.resting_baseline_min_sec < min_req_sec:
                msg = (
                    f"resting_baseline_min_sec ({self.resting_baseline_min_sec}) must be >= "
                    f"{min_req_sec}"
                )
                raise ValueError(msg)
        if len(set(self.excluded_subjects)) != len(self.excluded_subjects):
            msg = "excluded_subjects must contain unique entries"
            raise ValueError(msg)
        for excluded_id in self.excluded_subjects:
            if not _SAFE_IDENTIFIER_REGEX.fullmatch(excluded_id):
                msg = f"Invalid excluded_subjects entry: {excluded_id!r}"
                raise ValueError(msg)
        if self.stale_lock_ttl_seconds < self.lock_timeout_seconds:
            msg = "stale_lock_ttl_seconds must be >= lock_timeout_seconds"
            raise ValueError(msg)

        for field_name in (
            "raw_subdir",
            "processed_subdir",
            "synthetic_raw_subdir",
            "synthetic_processed_subdir",
            "raw_s3_prefix",
        ):
            _validate_safe_rel_posix_path(getattr(self, field_name), field_name=field_name)

        if self.synthetic_raw_subdir == self.raw_subdir:
            msg = "synthetic_raw_subdir must differ from raw_subdir"
            raise ValueError(msg)
        if self.synthetic_processed_subdir == self.processed_subdir:
            msg = "synthetic_processed_subdir must differ from processed_subdir"
            raise ValueError(msg)

        if not self.channels:
            msg = "channels must be non-empty"
            raise ValueError(msg)
        seen_indices: set[int] = set()
        seen_names: set[str] = set()
        seen_raw_names: set[str] = set()
        for ch in self.channels:
            if ch.raw_index in seen_indices:
                msg = f"Duplicate channel raw_index: {ch.raw_index}"
                raise ValueError(msg)
            if ch.name in seen_names:
                msg = f"Duplicate channel name: {ch.name!r}"
                raise ValueError(msg)
            if ch.raw_name is not None:
                if ch.raw_name in seen_raw_names:
                    msg = f"Duplicate channel raw_name: {ch.raw_name!r}"
                    raise ValueError(msg)
                seen_raw_names.add(ch.raw_name)
            seen_indices.add(ch.raw_index)
            seen_names.add(ch.name)

        if not self.allowed_download_hosts:
            msg = "allowed_download_hosts must be non-empty"
            raise ValueError(msg)
        for host in self.allowed_download_hosts:
            if not _HOSTNAME_REGEX.fullmatch(host):
                msg = (
                    f"Invalid allowed_download_hosts entry {host!r}: "
                    "expected lowercase hostname without scheme or path"
                )
                raise ValueError(msg)
        return self

    @property
    def resolved_expected_total_trials(self) -> int:
        """Return total expected trials across all subjects for full-dataset checks."""
        if self.expected_total_trials is not None:
            return self.expected_total_trials
        return self.expected_subjects * self.expected_trials_per_subject


class PathsConfig(BaseModel):
    """Filesystem path settings resolved from Hydra configuration."""

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        frozen=True,
        validate_default=True,
    )

    root_dir: StrictPath
    data_dir: StrictPath
    output_dir: StrictPath


class ExperimentConfig(BaseModel):
    """Experiment metadata block validated under strict Pydantic v2."""

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        frozen=True,
        validate_default=True,
    )

    name: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)
    phase: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)
    release: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)
    description: str = Field(min_length=1, max_length=256)
    dry_run_check: bool

    @field_validator("description")
    @classmethod
    def _validate_non_blank_description(cls, value: str) -> str:
        """Strip whitespace and reject empty or whitespace-only descriptions."""
        stripped = value.strip()
        if not stripped:
            msg = "Experiment description must not be blank or whitespace-only"
            raise ValueError(msg)
        return stripped


class TrackingConfig(BaseModel):
    """Experiment tracking configuration validated under strict Pydantic v2."""

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        frozen=True,
        validate_default=True,
    )

    env: SamavEnv
    tracking_uri: str = Field(min_length=1, max_length=512)
    experiment_name: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)
    model_registry_alias: ModelAlias
    http_request_timeout_seconds: int = Field(ge=1, le=MAX_TRACKING_TIMEOUT_SECONDS)
    default_tags: dict[str, str] = Field(default_factory=dict)

    @field_validator("tracking_uri")
    @classmethod
    def _validate_tracking_uri(cls, value: str) -> str:
        """Enforce safe scheme, zero whitespace/control chars, no credentials, and TLS/loopback."""
        if any(ch.isspace() for ch in value):
            msg = "tracking_uri must not contain whitespace"
            raise ValueError(msg)
        if "\x00" in value or any(ord(ch) < 32 for ch in value):
            msg = "tracking_uri must not contain null bytes or control characters"
            raise ValueError(msg)

        parsed = urlparse(value)
        if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
            msg = "tracking_uri must not contain embedded credentials"
            raise ValueError(msg)

        scheme = parsed.scheme.lower()
        if scheme == "https":
            if not parsed.hostname:
                msg = "https tracking_uri must include a hostname"
                raise ValueError(msg)
            return value
        if scheme == "http":
            host = (parsed.hostname or "").lower()
            if host not in _LOOPBACK_HOSTS:
                msg = (
                    "Plaintext http:// tracking_uri is allowed only for loopback hosts "
                    f"{sorted(_LOOPBACK_HOSTS)}, got {host!r}"
                )
                raise ValueError(msg)
            return value
        if scheme == "sqlite":
            if not value.lower().startswith("sqlite:///") or len(value) <= len("sqlite:///"):
                msg = "sqlite tracking_uri must use 'sqlite:///' followed by a database path"
                raise ValueError(msg)
            return value
        if scheme == "file":
            if not value.lower().startswith("file://") or not (parsed.path or parsed.netloc):
                msg = "file tracking_uri must specify a valid path"
                raise ValueError(msg)
            return value

        msg = (
            f"Unsupported tracking_uri scheme {parsed.scheme!r}; "
            "expected https, sqlite, file, or loopback http"
        )
        raise ValueError(msg)

    @field_validator("default_tags")
    @classmethod
    def _validate_default_tags(cls, tags: dict[str, str]) -> dict[str, str]:
        """Enforce bounded cardinality, safe tag keys, and non-blank bounded tag values."""
        if len(tags) > MAX_TRACKING_TAGS:
            msg = f"default_tags exceeds maximum of {MAX_TRACKING_TAGS} entries"
            raise ValueError(msg)

        validated: dict[str, str] = {}
        for key, raw_val in tags.items():
            if not _SAFE_IDENTIFIER_REGEX.fullmatch(key):
                msg = f"Invalid tracking tag key {key!r}: must match {SAFE_IDENTIFIER_PATTERN}"
                raise ValueError(msg)
            if "\x00" in raw_val or any(ord(ch) < 32 for ch in raw_val):
                msg = f"Tag {key!r} value must not contain null bytes or control characters"
                raise ValueError(msg)
            stripped = raw_val.strip()
            if not stripped:
                msg = f"Tag {key!r} value must not be blank"
                raise ValueError(msg)
            if len(stripped) > MAX_TAG_VALUE_LENGTH:
                msg = f"Tag {key!r} value exceeds {MAX_TAG_VALUE_LENGTH} characters"
                raise ValueError(msg)
            validated[key] = stripped
        return validated


class SplitsConfig(BaseModel):
    """Leak-free split generation, verification, and UI bounds configuration."""

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        frozen=True,
        validate_default=True,
    )

    seed: int = Field(ge=MIN_SEED, le=MAX_SEED)
    k_folds: int = Field(ge=3, le=64)
    loso_folds: int | None = Field(default=None, ge=3, le=64)
    lso_folds: int | None = Field(default=None, ge=3, le=64)
    bi_disjoint_folds: int | None = Field(default=None, ge=3, le=64)
    bi_disjoint_mode: BiDisjointMode
    protocols: Annotated[
        tuple[SplitProtocol, ...],
        BeforeValidator(_strict_sequence_to_tuple),
    ]
    splits_subdir: str
    synthetic_splits_subdir: str
    require_both_classes: bool
    max_split_parquet_bytes: int = Field(ge=1024)
    max_manifest_bytes: int = Field(ge=1024)
    max_audit_json_bytes: int = Field(ge=1024)
    ui_heatmap_cache_entries: int = Field(ge=1)
    lock_timeout_seconds: int = Field(ge=1)
    stale_lock_ttl_seconds: int = Field(ge=1)
    dvc_status_timeout_seconds: int = Field(ge=1)

    @model_validator(mode="after")
    def _validate_invariants(self) -> "SplitsConfig":
        """Enforce protocol uniqueness, safe relative paths, and lock TTL bounds."""
        if not self.protocols:
            msg = "protocols must be non-empty"
            raise ValueError(msg)
        if len(set(self.protocols)) != len(self.protocols):
            msg = "protocols must contain unique entries"
            raise ValueError(msg)
        if self.stale_lock_ttl_seconds < self.lock_timeout_seconds:
            msg = "stale_lock_ttl_seconds must be >= lock_timeout_seconds"
            raise ValueError(msg)

        splits_norm = _validate_safe_rel_posix_path(
            self.splits_subdir,
            field_name="splits_subdir",
        )
        synth_norm = _validate_safe_rel_posix_path(
            self.synthetic_splits_subdir,
            field_name="synthetic_splits_subdir",
        )
        if splits_norm == synth_norm:
            msg = "synthetic_splits_subdir must differ from splits_subdir"
            raise ValueError(msg)
        return self

    def folds_for_protocol(self, protocol: SplitProtocol, override: int | None = None) -> int:
        """Resolve fold count for a protocol, applying an optional uniform override."""
        if override is not None:
            return override
        if protocol == "loso" and self.loso_folds is not None:
            return self.loso_folds
        if protocol == "lso" and self.lso_folds is not None:
            return self.lso_folds
        if protocol == "bi_disjoint" and self.bi_disjoint_folds is not None:
            return self.bi_disjoint_folds
        return self.k_folds


class AuditConfig(BaseModel):
    """Track A vs. Track B leakage audit probe, threshold, and security bounds configuration."""

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        frozen=True,
        validate_default=True,
    )

    seed: int = Field(ge=MIN_SEED, le=MAX_SEED)
    track_a_folds: int = Field(ge=3, le=64)
    probe_max_iter: int = Field(ge=50, le=5000)
    probe_log_var_epsilon: float = Field(gt=0.0, le=1.0)
    min_inflation_delta_acc: float = Field(gt=0.0, lt=1.0)
    audits_subdir: str
    synthetic_audits_subdir: str
    mlflow_experiment_name: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)
    max_report_json_bytes: int = Field(ge=1024)
    max_npz_bytes: int = Field(ge=1024)
    max_windows: int = Field(ge=1)
    ui_cache_entries: int = Field(ge=1, le=256)
    lock_timeout_seconds: int = Field(ge=1)
    stale_lock_ttl_seconds: int = Field(ge=1)

    @model_validator(mode="after")
    def _validate_invariants(self) -> "AuditConfig":
        """Enforce lock TTL bounds and distinct safe relative audit subdirectories."""
        if self.stale_lock_ttl_seconds < self.lock_timeout_seconds:
            msg = "stale_lock_ttl_seconds must be >= lock_timeout_seconds"
            raise ValueError(msg)

        audits_norm = _validate_safe_rel_posix_path(
            self.audits_subdir,
            field_name="audits_subdir",
        )
        synth_norm = _validate_safe_rel_posix_path(
            self.synthetic_audits_subdir,
            field_name="synthetic_audits_subdir",
        )
        if audits_norm == synth_norm:
            msg = "synthetic_audits_subdir must differ from audits_subdir"
            raise ValueError(msg)
        return self


class FrequencyBandSpec(BaseModel):
    """Named EEG frequency band bounds in Hz."""

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        frozen=True,
        validate_default=True,
    )

    name: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)
    low_hz: float = Field(gt=0.0)
    high_hz: float = Field(gt=0.0)

    @model_validator(mode="after")
    def _validate_bounds(self) -> "FrequencyBandSpec":
        """Enforce strictly increasing frequency band bounds."""
        if self.low_hz >= self.high_hz:
            msg = f"Frequency band {self.name!r} low_hz must be < high_hz"
            raise ValueError(msg)
        return self


class BaselinesConfig(BaseModel):
    """Classical EEG & peripheral feature extraction, LightGBM, and security bounds config."""

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        frozen=True,
        validate_default=True,
    )

    seed: int = Field(ge=MIN_SEED, le=MAX_SEED)
    bandpass_low_hz: float = Field(gt=0.0)
    bandpass_high_hz: float = Field(gt=0.0)
    welch_n_fft: int = Field(ge=16)
    welch_n_per_seg: int = Field(ge=16)
    psd_epsilon: float = Field(gt=0.0, le=1.0)
    cov_estimator: CovEstimator
    cov_jitter_epsilon: float = Field(gt=0.0, le=1.0)
    riemann_metric: RiemannMetric
    eeg_bands: Annotated[
        tuple[FrequencyBandSpec, ...],
        BeforeValidator(_strict_sequence_to_tuple),
    ]
    lgbm_n_estimators: int = Field(ge=1, le=2000)
    lgbm_learning_rate: float = Field(gt=0.0, le=1.0)
    lgbm_num_leaves: int = Field(ge=2, le=256)
    lgbm_min_child_samples: int = Field(ge=1)
    lgbm_subsample: float = Field(gt=0.0, le=1.0)
    lgbm_colsample_bytree: float = Field(gt=0.0, le=1.0)
    features_subdir: str
    synthetic_features_subdir: str
    baselines_subdir: str
    synthetic_baselines_subdir: str
    mlflow_experiment_name: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)
    mlflow_parent_run_name: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)
    max_artifact_file_bytes: int = Field(ge=1024)
    max_summary_json_bytes: int = Field(ge=1024)
    max_npz_bytes: int = Field(ge=1024)
    max_windows: int = Field(ge=1)
    ui_cache_entries: int = Field(ge=1, le=256)

    @model_validator(mode="after")
    def _validate_invariants(self) -> "BaselinesConfig":
        """Enforce spectral band, Welch, and safe relative subdirectory invariants."""
        if self.bandpass_high_hz <= self.bandpass_low_hz:
            msg = "bandpass_high_hz must be strictly greater than bandpass_low_hz"
            raise ValueError(msg)
        if self.welch_n_per_seg > self.welch_n_fft:
            msg = "welch_n_per_seg must be <= welch_n_fft"
            raise ValueError(msg)
        if not self.eeg_bands:
            msg = "eeg_bands must be non-empty"
            raise ValueError(msg)
        seen_bands: set[str] = set()
        for band in self.eeg_bands:
            if band.name in seen_bands:
                msg = f"Duplicate EEG band name: {band.name!r}"
                raise ValueError(msg)
            seen_bands.add(band.name)
            if band.low_hz < self.bandpass_low_hz or band.high_hz > self.bandpass_high_hz:
                msg = (
                    f"EEG band {band.name!r} [{band.low_hz}, {band.high_hz}] must fall "
                    f"within [{self.bandpass_low_hz}, {self.bandpass_high_hz}]"
                )
                raise ValueError(msg)

        feat_norm = _validate_safe_rel_posix_path(
            self.features_subdir,
            field_name="features_subdir",
        )
        synth_feat_norm = _validate_safe_rel_posix_path(
            self.synthetic_features_subdir,
            field_name="synthetic_features_subdir",
        )
        if feat_norm == synth_feat_norm:
            msg = "synthetic_features_subdir must differ from features_subdir"
            raise ValueError(msg)

        base_norm = _validate_safe_rel_posix_path(
            self.baselines_subdir,
            field_name="baselines_subdir",
        )
        synth_base_norm = _validate_safe_rel_posix_path(
            self.synthetic_baselines_subdir,
            field_name="synthetic_baselines_subdir",
        )
        if base_norm == synth_base_norm:
            msg = "synthetic_baselines_subdir must differ from baselines_subdir"
            raise ValueError(msg)
        return self


class ComputeFallbackSpec(BaseModel):
    """Single AWS Spot instance/accelerator fallback candidate for SkyPilot."""

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        frozen=True,
        validate_default=True,
    )

    instance_type: str = Field(pattern=INSTANCE_TYPE_PATTERN)
    accelerators: str = Field(pattern=ACCELERATOR_SPEC_PATTERN)
    use_spot: Literal[True] = True


class ComputeConfig(BaseModel):
    """Hybrid ephemeral GPU compute profile, cost guardrails, and operational bounds."""

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        frozen=True,
        validate_default=True,
    )

    profile_name: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)
    backend: ComputeBackendName
    gpu_type: GpuType
    gdrive_cache_dir: str | None = None
    gdrive_jobs_dir: str | None = None
    mount_gdrive_ro: bool = False
    auto_stop_on_exit: Literal[True] = True
    spot_retry_until_up: bool = False
    max_runtime_minutes: int = Field(ge=1, le=720)
    cloud: Literal["local", "colab", "aws"]
    skypilot_mode: SkyPilotMode | None = None
    aws_region: str | None = None
    fallback_regions: Annotated[
        tuple[str, ...],
        BeforeValidator(_strict_sequence_to_tuple),
    ] = ()
    use_spot: bool = False
    any_of: Annotated[
        tuple[ComputeFallbackSpec, ...],
        BeforeValidator(_strict_sequence_to_tuple),
    ] = ()
    max_hourly_cost_usd: float = Field(ge=0.0, le=2.0)
    autostop_idle_minutes: int = Field(ge=1, le=15)
    down: Literal[True] = True
    matmul_size: int = Field(ge=256, le=8192)
    compute_subdir: str
    mlflow_experiment_name: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)
    max_bundle_bytes: int = Field(ge=1024, le=268_435_456)
    max_report_bytes: int = Field(ge=1024, le=10_485_760)
    max_tar_members: int = Field(ge=1, le=16384)
    max_queued_bundles: int = Field(ge=1, le=1024)
    allowed_executables: Annotated[
        tuple[str, ...],
        BeforeValidator(_strict_sequence_to_tuple),
    ]
    cli_probe_timeout_seconds: int = Field(ge=1, le=300)
    provision_timeout_seconds: int = Field(ge=1, le=900)
    teardown_timeout_seconds: int = Field(ge=1, le=600)
    exec_grace_timeout_seconds: int = Field(ge=1, le=900)
    lock_timeout_seconds: int = Field(ge=1)
    stale_lock_ttl_seconds: int = Field(ge=1)

    @property
    def primary_accelerator(self) -> str:
        """Return SkyPilot-style accelerator descriptor derived from gpu_type."""
        return "CPU:0" if self.gpu_type == "CPU" else f"{self.gpu_type}:1"

    @model_validator(mode="after")
    def _validate_invariants(self) -> "ComputeConfig":
        """Enforce backend-specific cost, teardown, path, and anti-drift GPU invariants."""
        if self.stale_lock_ttl_seconds < self.lock_timeout_seconds:
            msg = "stale_lock_ttl_seconds must be >= lock_timeout_seconds"
            raise ValueError(msg)

        _validate_safe_rel_posix_path(self.compute_subdir, field_name="compute_subdir")

        if not (1 <= len(self.allowed_executables) <= 16):
            msg = "allowed_executables must contain between 1 and 16 entries"
            raise ValueError(msg)
        for exe in self.allowed_executables:
            if not _SAFE_IDENTIFIER_REGEX.fullmatch(exe):
                msg = (
                    f"Invalid allowed_executables entry {exe!r}: "
                    f"expected bare executable name matching {SAFE_IDENTIFIER_PATTERN}"
                )
                raise ValueError(msg)

        if self.aws_region is not None and not _AWS_REGION_REGEX.fullmatch(self.aws_region):
            msg = f"Invalid aws_region {self.aws_region!r}: expected format like 'us-east-1'"
            raise ValueError(msg)
        for reg in self.fallback_regions:
            if not _AWS_REGION_REGEX.fullmatch(reg):
                msg = f"Invalid fallback_regions entry {reg!r}: expected format like 'us-east-1'"
                raise ValueError(msg)

        for field_label, raw_dir in (
            ("gdrive_cache_dir", self.gdrive_cache_dir),
            ("gdrive_jobs_dir", self.gdrive_jobs_dir),
        ):
            if raw_dir is None:
                continue
            if len(raw_dir) > 256:
                msg = f"{field_label} must be <= 256 characters"
                raise ValueError(msg)
            if "\x00" in raw_dir or any(ord(ch) < 32 for ch in raw_dir) or "\\" in raw_dir:
                msg = f"{field_label} must not contain control characters or backslashes"
                raise ValueError(msg)
            if not raw_dir.startswith("/content/drive/"):
                msg = f"{field_label} must start with '/content/drive/'"
                raise ValueError(msg)
            parts = PurePosixPath(raw_dir).parts
            if any(part == ".." for part in parts):
                msg = f"{field_label} must not contain '..' traversal segments"
                raise ValueError(msg)

        if self.backend == "colab":
            if self.cloud != "colab":
                msg = "colab backend requires cloud='colab'"
                raise ValueError(msg)
            if self.gpu_type not in {"T4", "L4", "A100"}:
                msg = f"colab backend supports gpu_type in T4/L4/A100, got {self.gpu_type!r}"
                raise ValueError(msg)
            if self.any_of:
                msg = "colab backend must have empty any_of"
                raise ValueError(msg)
            if self.skypilot_mode is not None:
                msg = "colab backend requires skypilot_mode=None"
                raise ValueError(msg)
            if self.aws_region is not None:
                msg = "colab backend requires aws_region=None"
                raise ValueError(msg)
            if self.fallback_regions:
                msg = "colab backend must have empty fallback_regions"
                raise ValueError(msg)
            if self.max_runtime_minutes > 240:
                msg = "colab backend requires max_runtime_minutes <= 240"
                raise ValueError(msg)
            if self.use_spot:
                msg = "colab backend requires use_spot=False"
                raise ValueError(msg)
            if self.max_hourly_cost_usd != 0.0:
                msg = "colab backend requires max_hourly_cost_usd == 0.0"
                raise ValueError(msg)
            if self.mount_gdrive_ro and self.gdrive_cache_dir is None:
                msg = "colab backend with mount_gdrive_ro=True requires gdrive_cache_dir"
                raise ValueError(msg)
            return self

        if self.backend == "aws_spot":
            if self.cloud != "aws":
                msg = "aws_spot backend requires cloud='aws'"
                raise ValueError(msg)
            if self.gpu_type not in {"T4", "L4", "A10G", "L40S"}:
                msg = (
                    f"aws_spot backend supports gpu_type in T4/L4/A10G/L40S, got {self.gpu_type!r}"
                )
                raise ValueError(msg)
            if self.skypilot_mode is None:
                msg = "aws_spot backend requires skypilot_mode to be set"
                raise ValueError(msg)
            if self.aws_region is None:
                msg = "aws_spot backend requires aws_region to be set"
                raise ValueError(msg)
            if not self.use_spot:
                msg = "aws_spot backend requires use_spot=True"
                raise ValueError(msg)
            if not self.any_of:
                msg = "aws_spot backend requires at least one any_of fallback spec"
                raise ValueError(msg)
            expected_accel = f"{self.gpu_type}:1"
            if self.any_of[0].accelerators != expected_accel:
                msg = (
                    f"aws_spot any_of[0].accelerators ({self.any_of[0].accelerators!r}) "
                    f"must match gpu_type ({expected_accel!r})"
                )
                raise ValueError(msg)
            if not (0.0 < self.max_hourly_cost_usd <= 2.0):
                msg = "aws_spot backend requires 0.0 < max_hourly_cost_usd <= 2.0"
                raise ValueError(msg)
            if (
                self.mount_gdrive_ro
                or self.gdrive_cache_dir is not None
                or self.gdrive_jobs_dir is not None
            ):
                msg = (
                    "aws_spot backend forbids mount_gdrive_ro and requires "
                    "gdrive_cache_dir/gdrive_jobs_dir=None"
                )
                raise ValueError(msg)
            return self

        # local backend
        if self.cloud != "local":
            msg = "local backend requires cloud='local'"
            raise ValueError(msg)
        if self.any_of:
            msg = "local backend must have empty any_of"
            raise ValueError(msg)
        if self.skypilot_mode is not None:
            msg = "local backend requires skypilot_mode=None"
            raise ValueError(msg)
        if (
            self.mount_gdrive_ro
            or self.gdrive_cache_dir is not None
            or self.gdrive_jobs_dir is not None
        ):
            msg = (
                "local backend forbids mount_gdrive_ro and requires "
                "gdrive_cache_dir/gdrive_jobs_dir=None"
            )
            raise ValueError(msg)
        if self.use_spot:
            msg = "local backend requires use_spot=False"
            raise ValueError(msg)
        if self.max_hourly_cost_usd != 0.0:
            msg = "local backend requires max_hourly_cost_usd == 0.0"
            raise ValueError(msg)
        return self


class EmbeddingsConfig(BaseModel):
    """Frozen foundation embedding extraction, verification, and security bounds config."""

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        frozen=True,
        validate_default=True,
    )

    modality: EmbeddingModality = "eeg"
    encoder_name: EncoderName
    repo_id: str | None = None
    checkpoint_revision: str | None = None
    checkpoint_filename: str | None = None
    positions_repo_id: str | None = None
    positions_revision: str | None = None
    requires_hf_token: bool = False
    embedding_dim: int = Field(ge=1, le=4096)
    target_sample_rate_hz: int = Field(ge=1, le=4096)
    patch_size: int = Field(ge=1, le=4096)
    model_embed_dim: int | None = Field(default=None, ge=1, le=4096)
    model_num_queries: int | None = Field(default=None, ge=1, le=64)
    model_depth: int | None = Field(default=None, ge=1, le=64)
    model_num_heads: int | None = Field(default=None, ge=1, le=64)
    model_mlp_ratio: float | None = Field(default=None, gt=0.0, le=16.0)
    model_fuse_freq: int | None = Field(default=None, ge=1, le=64)
    model_max_in_length: int | None = Field(default=None, ge=1, le=4096)
    model_trainable_pe: bool | None = None
    model_token_level_fuse: bool | None = None
    model_use_causal: bool | None = None
    model_use_cls: bool | None = None
    model_in_channels: int | None = Field(default=None, ge=1, le=64)
    model_stem_channels: int | None = Field(default=None, ge=1, le=1024)
    model_head_channels: int | None = Field(default=None, ge=1, le=2048)
    model_kernel_size: int | None = Field(default=None, ge=1, le=31)
    model_stride: int | None = Field(default=None, ge=1, le=16)
    model_expand_ratio: int | None = Field(default=None, ge=1, le=16)
    model_se_ratio: float | None = Field(default=None, gt=0.0, le=1.0, allow_inf_nan=False)
    model_dropout: float | None = Field(default=None, ge=0.0, lt=1.0, allow_inf_nan=False)
    eda_tonic_cutoff_hz: float | None = Field(default=None, gt=0.0, allow_inf_nan=False)
    eda_deap_invert_geneva_resistance: bool = False
    eda_deap_geneva_max_subject_idx: int = Field(default=22, ge=1, le=512)
    max_flatline_ratio: float = Field(default=0.50, ge=0.0, le=1.0, allow_inf_nan=False)
    weights_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    bandpass_low_hz: float | None = Field(default=None, gt=0.0)
    bandpass_high_hz: float | None = Field(default=None, gt=0.0)
    bandpass_order: int = Field(default=2, ge=1, le=8)
    batch_size: int = Field(ge=1, le=512)
    pooling_mode: PoolingMode
    channel_norm: ChannelNormMode
    zscore_eps: float = Field(gt=0.0, le=1.0)
    expected_channels: int | None = Field(default=None, ge=1, le=512)
    expected_eeg_channels: int | None = Field(default=32, ge=1, le=512)
    embeddings_subdir: str
    synthetic_embeddings_subdir: str
    mlflow_experiment_name: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)
    min_median_dim_std: float = Field(gt=0.0, le=1.0)
    subject_collapse_std_eps: float = Field(gt=0.0, le=1.0)
    min_l2_norm_eps: float = Field(gt=0.0, le=1.0)
    max_parquet_bytes: int = Field(ge=1024)
    max_manifest_bytes: int = Field(ge=1024)
    max_audit_json_bytes: int = Field(ge=1024)
    max_npz_bytes: int = Field(ge=1024)
    max_windows: int = Field(ge=1)
    lock_timeout_seconds: int = Field(ge=1)
    stale_lock_ttl_seconds: int = Field(ge=1)
    dvc_status_timeout_seconds: int = Field(ge=1)
    ui_cache_entries: int = Field(ge=1, le=256)

    @property
    def resolved_expected_channels(self) -> int | None:
        """Return expected channel count without leaking legacy EEG default into PPG/EDA."""
        if self.modality in {"ppg", "eda"}:
            return self.expected_channels
        return (
            self.expected_channels
            if self.expected_channels is not None
            else self.expected_eeg_channels
        )

    @model_validator(mode="after")
    def _validate_invariants(self) -> "EmbeddingsConfig":
        """Enforce modality pairs, bandpass Nyquist bounds, lock TTL, paths, and SHA pins."""
        allowed_encoders = MODALITY_ALLOWED_ENCODERS[self.modality]
        if self.encoder_name not in allowed_encoders:
            msg = (
                f"Encoder {self.encoder_name!r} is not allowed for modality {self.modality!r}; "
                f"expected one of {sorted(allowed_encoders)}"
            )
            raise ValueError(msg)

        if (
            self.modality == "eeg"
            and self.expected_channels is not None
            and self.expected_eeg_channels is not None
            and self.expected_channels != self.expected_eeg_channels
        ):
            msg = (
                f"Conflicting EEG channel counts: expected_channels={self.expected_channels} "
                f"!= expected_eeg_channels={self.expected_eeg_channels}"
            )
            raise ValueError(msg)

        if (self.bandpass_low_hz is None) != (self.bandpass_high_hz is None):
            msg = "bandpass_low_hz and bandpass_high_hz must either both be set or both be None"
            raise ValueError(msg)
        if self.bandpass_low_hz is not None and self.bandpass_high_hz is not None:
            if self.encoder_name not in BANDPASS_SUPPORTED_ENCODERS:
                msg = (
                    f"Bandpass filtering is not supported for encoder {self.encoder_name!r}; "
                    f"supported encoders: {sorted(BANDPASS_SUPPORTED_ENCODERS)}"
                )
                raise ValueError(msg)
            nyquist_hz = 0.5 * float(self.target_sample_rate_hz)
            if not (0.0 < self.bandpass_low_hz < self.bandpass_high_hz < nyquist_hz):
                msg = (
                    f"Invalid bandpass bounds ({self.bandpass_low_hz}, "
                    f"{self.bandpass_high_hz}) Hz for "
                    f"target_sample_rate_hz={self.target_sample_rate_hz} (Nyquist={nyquist_hz} Hz)"
                )
                raise ValueError(msg)

        if self.stale_lock_ttl_seconds < self.lock_timeout_seconds:
            msg = "stale_lock_ttl_seconds must be >= lock_timeout_seconds"
            raise ValueError(msg)

        emb_norm = _validate_safe_rel_posix_path(
            self.embeddings_subdir,
            field_name="embeddings_subdir",
        )
        synth_norm = _validate_safe_rel_posix_path(
            self.synthetic_embeddings_subdir,
            field_name="synthetic_embeddings_subdir",
        )
        if emb_norm == synth_norm:
            msg = "synthetic_embeddings_subdir must differ from embeddings_subdir"
            raise ValueError(msg)

        if self.encoder_name == "mock":
            if any(
                val is not None
                for val in (
                    self.repo_id,
                    self.checkpoint_revision,
                    self.checkpoint_filename,
                    self.positions_repo_id,
                    self.positions_revision,
                )
            ):
                msg = (
                    "mock encoder requires repo_id, checkpoint_revision, checkpoint_filename, "
                    "positions_repo_id, and positions_revision to be None"
                )
                raise ValueError(msg)
            if self.requires_hf_token:
                msg = "mock encoder requires requires_hf_token=False"
                raise ValueError(msg)
            return self

        if self.repo_id is None or not _HF_REPO_ID_REGEX.fullmatch(self.repo_id):
            msg = (
                f"Encoder {self.encoder_name!r} requires repo_id matching "
                f"{HF_REPO_ID_PATTERN}, got {self.repo_id!r}"
            )
            raise ValueError(msg)
        if self.checkpoint_revision is None or not _HF_COMMIT_SHA_REGEX.fullmatch(
            self.checkpoint_revision
        ):
            msg = (
                f"Encoder {self.encoder_name!r} requires checkpoint_revision pinned to a "
                f"40-char lowercase hex SHA, got {self.checkpoint_revision!r}"
            )
            raise ValueError(msg)
        if (
            self.checkpoint_filename is None
            or not _SAFE_IDENTIFIER_REGEX.fullmatch(self.checkpoint_filename)
            or not self.checkpoint_filename.endswith(".safetensors")
        ):
            msg = (
                f"Encoder {self.encoder_name!r} requires checkpoint_filename to be a safe "
                f"'.safetensors' basename, got {self.checkpoint_filename!r}"
            )
            raise ValueError(msg)

        if self.encoder_name == "reve":
            if self.positions_repo_id is None or not _HF_REPO_ID_REGEX.fullmatch(
                self.positions_repo_id
            ):
                msg = (
                    "reve encoder requires positions_repo_id matching "
                    f"{HF_REPO_ID_PATTERN}, got {self.positions_repo_id!r}"
                )
                raise ValueError(msg)
            if self.positions_revision is None or not _HF_COMMIT_SHA_REGEX.fullmatch(
                self.positions_revision
            ):
                msg = (
                    "reve encoder requires positions_revision pinned to a 40-char "
                    f"lowercase hex SHA, got {self.positions_revision!r}"
                )
                raise ValueError(msg)

        if self.encoder_name == "luna":
            if (
                self.model_embed_dim is None
                or self.model_num_queries is None
                or self.model_depth is None
            ):
                msg = "luna encoder requires model_embed_dim, model_num_queries, and model_depth"
                raise ValueError(msg)
            if self.model_embed_dim * self.model_num_queries != self.embedding_dim:
                msg = (
                    f"luna encoder requires model_embed_dim ({self.model_embed_dim}) * "
                    f"model_num_queries ({self.model_num_queries}) == "
                    f"embedding_dim ({self.embedding_dim})"
                )
                raise ValueError(msg)

        if self.encoder_name == "normwear2":
            required_nw2 = (
                ("model_embed_dim", self.model_embed_dim),
                ("model_depth", self.model_depth),
                ("model_num_heads", self.model_num_heads),
                ("model_mlp_ratio", self.model_mlp_ratio),
                ("model_fuse_freq", self.model_fuse_freq),
                ("model_max_in_length", self.model_max_in_length),
                ("model_trainable_pe", self.model_trainable_pe),
                ("model_token_level_fuse", self.model_token_level_fuse),
                ("model_use_causal", self.model_use_causal),
                ("model_use_cls", self.model_use_cls),
            )
            missing_nw2 = [name for name, val in required_nw2 if val is None]
            if missing_nw2:
                msg = f"normwear2 encoder requires non-None fields: {missing_nw2}"
                raise ValueError(msg)
            if self.model_embed_dim is None or self.model_num_heads is None:
                msg = "normwear2 encoder requires model_embed_dim and model_num_heads"
                raise ValueError(msg)
            if self.model_embed_dim % self.model_num_heads != 0:
                msg = (
                    f"normwear2 encoder requires model_embed_dim ({self.model_embed_dim}) "
                    f"divisible by model_num_heads ({self.model_num_heads})"
                )
                raise ValueError(msg)
            exp_ch = self.resolved_expected_channels
            if exp_ch is not None and self.model_embed_dim * exp_ch != self.embedding_dim:
                msg = (
                    f"normwear2 encoder requires model_embed_dim ({self.model_embed_dim}) * "
                    f"expected_channels ({exp_ch}) == embedding_dim ({self.embedding_dim})"
                )
                raise ValueError(msg)

        if self.encoder_name == "edamame":
            required_eda = (
                ("model_in_channels", self.model_in_channels),
                ("model_stem_channels", self.model_stem_channels),
                ("model_embed_dim", self.model_embed_dim),
                ("model_depth", self.model_depth),
                ("model_head_channels", self.model_head_channels),
                ("model_kernel_size", self.model_kernel_size),
                ("model_stride", self.model_stride),
                ("model_expand_ratio", self.model_expand_ratio),
                ("model_se_ratio", self.model_se_ratio),
                ("model_dropout", self.model_dropout),
                ("eda_tonic_cutoff_hz", self.eda_tonic_cutoff_hz),
                ("weights_sha256", self.weights_sha256),
            )
            missing_eda = [name for name, val in required_eda if val is None]
            if missing_eda:
                msg = f"edamame encoder requires non-None fields: {missing_eda}"
                raise ValueError(msg)
            if self.model_in_channels != 3:
                msg = (
                    f"edamame encoder requires model_in_channels == 3 "
                    f"([mixed, phasic, tonic]), got {self.model_in_channels}"
                )
                raise ValueError(msg)
            if self.resolved_expected_channels != 1:
                msg = (
                    "edamame encoder requires resolved_expected_channels == 1, "
                    f"got {self.resolved_expected_channels}"
                )
                raise ValueError(msg)
            if (
                self.model_stem_channels is None
                or self.model_embed_dim is None
                or self.model_kernel_size is None
                or self.model_se_ratio is None
                or self.eda_tonic_cutoff_hz is None
            ):
                msg = "edamame encoder architecture fields must not be None"
                raise ValueError(msg)
            if self.model_stem_channels != self.model_embed_dim:
                msg = (
                    f"edamame encoder requires model_stem_channels ({self.model_stem_channels}) "
                    f"== model_embed_dim ({self.model_embed_dim})"
                )
                raise ValueError(msg)
            if self.model_kernel_size % 2 != 1:
                msg = (
                    f"edamame encoder requires odd model_kernel_size for symmetric padding, "
                    f"got {self.model_kernel_size}"
                )
                raise ValueError(msg)
            nyquist_hz = 0.5 * float(self.target_sample_rate_hz)
            if not (0.0 < self.eda_tonic_cutoff_hz < nyquist_hz):
                msg = (
                    f"Invalid eda_tonic_cutoff_hz={self.eda_tonic_cutoff_hz} for "
                    f"target_sample_rate_hz={self.target_sample_rate_hz} (Nyquist={nyquist_hz} Hz)"
                )
                raise ValueError(msg)
            if int(self.model_embed_dim * self.model_se_ratio) < 1:
                msg = (
                    f"edamame encoder requires int(model_embed_dim * model_se_ratio) >= 1, "
                    f"got model_embed_dim={self.model_embed_dim}, "
                    f"model_se_ratio={self.model_se_ratio}"
                )
                raise ValueError(msg)
        return self


class ModalityNormalizationConfig(BaseModel):
    """Per-modality baseline centering and fold-local standardization policy."""

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        frozen=True,
        validate_default=True,
    )

    apply_subject_baseline_centering: bool
    apply_fold_local_zscore: bool
    fold_calibration_subset: FoldCalibrationSubset


class NormalizationConfig(BaseModel):
    """Per-subject baseline normalization, fold scaling, and security bounds config."""

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        frozen=True,
        validate_default=True,
    )

    eeg: ModalityNormalizationConfig
    ppg: ModalityNormalizationConfig
    eda: ModalityNormalizationConfig
    min_calibration_windows: int = Field(ge=2)
    min_train_windows_per_fold: int = Field(ge=2)
    min_baselines_per_subject: int = Field(ge=1)
    zscore_eps: float = Field(gt=0.0, le=1.0, allow_inf_nan=False)
    max_abs_zscore_output: float = Field(gt=0.0, allow_inf_nan=False)
    fold_verify_atol: float = Field(gt=0.0, le=1.0, allow_inf_nan=False)
    min_median_dim_std: float = Field(gt=0.0, le=1.0, allow_inf_nan=False)
    subject_collapse_std_eps: float = Field(gt=0.0, le=1.0, allow_inf_nan=False)
    normalized_subdir: str
    synthetic_normalized_subdir: str
    mlflow_experiment_name: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)
    max_parquet_bytes: int = Field(ge=1024)
    max_manifest_bytes: int = Field(ge=1024)
    max_split_parquet_bytes: int = Field(ge=1024)
    max_audit_json_bytes: int = Field(ge=1024)
    max_windows: int = Field(ge=1)
    lock_timeout_seconds: int = Field(ge=1)
    stale_lock_ttl_seconds: int = Field(ge=1)
    dvc_status_timeout_seconds: int = Field(ge=1)
    ui_cache_entries: int = Field(ge=1, le=256)

    @model_validator(mode="after")
    def _validate_invariants(self) -> "NormalizationConfig":
        """Enforce calibration bounds, lock TTL ordering, and distinct safe relative paths."""
        if self.min_calibration_windows < self.min_train_windows_per_fold:
            msg = (
                f"min_calibration_windows ({self.min_calibration_windows}) must be >= "
                f"min_train_windows_per_fold ({self.min_train_windows_per_fold})"
            )
            raise ValueError(msg)
        if self.stale_lock_ttl_seconds < self.lock_timeout_seconds:
            msg = "stale_lock_ttl_seconds must be >= lock_timeout_seconds"
            raise ValueError(msg)

        norm_dir = _validate_safe_rel_posix_path(
            self.normalized_subdir,
            field_name="normalized_subdir",
        )
        synth_dir = _validate_safe_rel_posix_path(
            self.synthetic_normalized_subdir,
            field_name="synthetic_normalized_subdir",
        )
        if norm_dir == synth_dir:
            msg = "synthetic_normalized_subdir must differ from normalized_subdir"
            raise ValueError(msg)
        return self

    def for_modality(self, modality: Modality) -> ModalityNormalizationConfig:
        """Return normalization policy for the requested physiological modality."""
        if modality == "eeg":
            return self.eeg
        if modality == "ppg":
            return self.ppg
        if modality == "eda":
            return self.eda
        msg = f"Unsupported modality for normalization: {modality!r}"
        raise ValueError(msg)


class TeacherConfig(BaseModel):
    """Multimodal and EEG-only teacher architecture, optimization, and security bounds config."""

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        frozen=True,
        validate_default=True,
    )

    mode: TeacherMode
    modalities: Annotated[
        tuple[Modality, ...],
        BeforeValidator(_strict_sequence_to_tuple),
    ]
    latent_dim: int = Field(ge=4, le=1024)
    proj_dim: int = Field(ge=4, le=1024)
    dropout: float = Field(ge=0.0, lt=1.0, allow_inf_nan=False)
    lr: float = Field(gt=0.0, le=1.0, allow_inf_nan=False)
    weight_decay: float = Field(ge=0.0, le=10.0, allow_inf_nan=False)
    batch_size: int = Field(ge=1, le=4096)
    max_epochs: int = Field(ge=1, le=500)
    grad_clip_norm: float = Field(gt=0.0, le=100.0, allow_inf_nan=False)
    label_smoothing: float = Field(ge=0.0, le=0.2, allow_inf_nan=False)
    pos_weight_max: float = Field(ge=1.0, le=100.0, allow_inf_nan=False)
    pred_threshold: float = Field(gt=0.0, lt=1.0, allow_inf_nan=False)
    anti_collapse_min_median_std: float = Field(gt=0.0, le=1.0, allow_inf_nan=False)
    max_param_count: int = Field(ge=16, le=5_000_000)
    teacher_subdir: str
    synthetic_teacher_subdir: str
    mlflow_experiment_name: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)
    max_parquet_bytes: int = Field(ge=1024)
    max_checkpoint_bytes: int = Field(ge=1024)
    max_audit_json_bytes: int = Field(ge=1024)
    ui_cache_entries: int = Field(ge=1, le=256)

    @property
    def model_name(self) -> TeacherModelName:
        """Return canonical model_name aligned with P1-S06/P1-S12 OOF schemas."""
        if self.mode == "multimodal":
            return "multimodal_teacher"
        if self.mode == "full_multimodal":
            return "full_multimodal_teacher"
        return "eeg_only_teacher"

    @model_validator(mode="after")
    def _validate_invariants(self) -> "TeacherConfig":
        """Enforce mode-modality bijection and distinct safe relative subdirectories."""
        if not self.modalities:
            msg = "modalities must be non-empty"
            raise ValueError(msg)
        if len(set(self.modalities)) != len(self.modalities):
            msg = "modalities must be unique"
            raise ValueError(msg)
        if self.mode == "eeg_only" and self.modalities != ("eeg",):
            msg = f"mode='eeg_only' requires modalities=('eeg',), got {self.modalities!r}"
            raise ValueError(msg)
        if self.mode == "multimodal" and self.modalities != ("eeg", "ppg"):
            msg = (
                "mode='multimodal' requires canonical modalities=('eeg', 'ppg'), "
                f"got {self.modalities!r}"
            )
            raise ValueError(msg)
        if self.mode == "full_multimodal" and self.modalities != ("eeg", "ppg", "eda"):
            msg = (
                "mode='full_multimodal' requires canonical modalities=('eeg', 'ppg', 'eda'), "
                f"got {self.modalities!r}"
            )
            raise ValueError(msg)

        teacher_norm = _validate_safe_rel_posix_path(
            self.teacher_subdir,
            field_name="teacher_subdir",
        )
        synth_norm = _validate_safe_rel_posix_path(
            self.synthetic_teacher_subdir,
            field_name="synthetic_teacher_subdir",
        )
        if teacher_norm == synth_norm:
            msg = "synthetic_teacher_subdir must differ from teacher_subdir"
            raise ValueError(msg)
        return self


class EvalConfig(BaseModel):
    """Paired subject-level bootstrap CI, DEAP concordance audit, and Gate 1 policy config."""

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        frozen=True,
        validate_default=True,
    )

    n_bootstrap: int = Field(ge=100, le=50_000)
    bootstrap_chunk_size: int = Field(ge=16, le=4096)
    ci_level: float = Field(gt=0.5, lt=1.0, allow_inf_nan=False)
    min_valid_replicate_ratio: float = Field(gt=0.0, le=1.0, allow_inf_nan=False)
    primary_metric: EvalMetricName
    reported_metrics: Annotated[
        tuple[EvalMetricName, ...],
        BeforeValidator(_strict_sequence_to_tuple),
    ]
    bootstrap_gating_targets: Annotated[
        tuple[BaselineTarget, ...],
        BeforeValidator(_strict_sequence_to_tuple),
    ]
    gating_checkpoints: Annotated[
        tuple[CheckpointType, ...],
        BeforeValidator(_strict_sequence_to_tuple),
    ]
    concordance_enabled: bool
    concordance_min_delta: float = Field(ge=0.0, lt=1.0, allow_inf_nan=False)
    concordance_metric: ConcordanceMetricName
    concordance_reported_metrics: Annotated[
        tuple[ConcordanceMetricName, ...],
        BeforeValidator(_strict_sequence_to_tuple),
    ]
    concordance_gating_targets: Annotated[
        tuple[BaselineTarget, ...],
        BeforeValidator(_strict_sequence_to_tuple),
    ]
    concordance_aggregation: ConcordanceAggregationMode
    concordance_require_ci_low_positive: bool
    concordance_include_references: bool
    candidate_mode: EvalCandidateMode
    reference_teacher_modes: Annotated[
        tuple[EvalReferenceTeacherMode, ...],
        BeforeValidator(_strict_sequence_to_tuple),
    ]
    reference_classical_model: BaselineModelName
    eval_subdir: str
    synthetic_eval_subdir: str
    mlflow_experiment_name: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)
    metric_verify_atol: float = Field(gt=0.0, le=1e-4, allow_inf_nan=False)
    max_parquet_bytes: int = Field(ge=1024)
    max_audit_json_bytes: int = Field(ge=1024)
    ui_cache_entries: int = Field(ge=1, le=256)
    transfer_subdir: str = "eval/transfer"
    synthetic_transfer_subdir: str = "synthetic/eval/transfer"
    transfer_modes: Annotated[
        tuple[TransferMode, ...],
        BeforeValidator(_strict_sequence_to_tuple),
    ] = ("multimodal", "eeg_only")
    transfer_pred_threshold: float = Field(default=0.5, gt=0.0, lt=1.0, allow_inf_nan=False)
    transfer_require_vs_eeg_only: bool = False
    transfer_require_concordance: bool = False
    transfer_target_caveats: Annotated[
        tuple[str, ...],
        BeforeValidator(_strict_sequence_to_tuple),
    ] = (
        "no_eda_channel",
        "cardiac_chest_ecg_to_ppg_slot",
        "upstream_fdt_truncation_recovered_27_of_34_subjects",
    )
    transfer_max_checkpoint_bytes: int = Field(default=67_108_864, ge=1024)
    transfer_max_windows: int = Field(default=100_000, ge=2)
    transfer_max_subjects: int = Field(default=1_000, ge=2)
    transfer_max_source_folds: int = Field(default=64, ge=1, le=256)
    probe_subdir: str = "eval/identity_probe"
    synthetic_probe_subdir: str = "synthetic/eval/identity_probe"
    probe_n_folds: int = Field(default=5, ge=2, le=32)
    probe_ridge_alpha: float = Field(default=10.0, gt=0.0, le=1_000_000.0, allow_inf_nan=False)
    probe_zscore_eps: float = Field(default=1e-6, gt=0.0, le=1.0, allow_inf_nan=False)
    probe_min_suppression_delta: float = Field(default=0.0, ge=-1.0, lt=1.0, allow_inf_nan=False)
    probe_max_latent_balanced_acc: float = Field(default=0.35, gt=0.0, le=1.0, allow_inf_nan=False)
    probe_gating_protocols: Annotated[
        tuple[SplitProtocol, ...],
        BeforeValidator(_strict_sequence_to_tuple),
    ] = ("lso",)
    probe_require_below_cap: bool = False
    gate1_subdir: str = "registry/teacher_champion"
    synthetic_gate1_subdir: str = "synthetic/registry/teacher_champion"
    gate1_candidate_mode: Gate1CandidateModeChoice = "auto"
    gate1_deap_use_r12_equiv_for_full_mm: bool = True
    gate1_require_deap_eval: bool = True
    gate1_require_dens_native: bool = False
    gate1_audit_dens_native: bool = True
    gate1_require_transfer: bool = True
    gate1_require_identity_probe: bool = True
    gate1_mlflow_model_name: str = Field(
        default="samav-teacher-deap",
        pattern=SAFE_IDENTIFIER_PATTERN,
    )
    gate1_max_manifest_json_bytes: int = Field(default=1_048_576, ge=1024, le=16_777_216)
    gate1_max_referenced_checkpoints: int = Field(default=128, ge=1, le=512)

    @property
    def candidate_model_name(self) -> EvalModelName:
        """Return canonical OOF model_name for the configured candidate teacher mode."""
        return (
            "multimodal_teacher"
            if self.candidate_mode == "multimodal"
            else "full_multimodal_teacher"
        )

    @model_validator(mode="after")
    def _validate_invariants(self) -> "EvalConfig":
        """Enforce unique non-empty tuples, gating membership, mode disjointness, and safe paths."""
        tuple_fields: tuple[tuple[str, tuple[object, ...]], ...] = (
            ("reported_metrics", self.reported_metrics),
            ("bootstrap_gating_targets", self.bootstrap_gating_targets),
            ("gating_checkpoints", self.gating_checkpoints),
            ("concordance_reported_metrics", self.concordance_reported_metrics),
            ("concordance_gating_targets", self.concordance_gating_targets),
            ("reference_teacher_modes", self.reference_teacher_modes),
        )
        for field_name, items in tuple_fields:
            if not items:
                msg = f"{field_name} must be non-empty"
                raise ValueError(msg)
            if len(set(items)) != len(items):
                msg = f"{field_name} must contain unique values, got {items!r}"
                raise ValueError(msg)

        if self.primary_metric not in self.reported_metrics:
            msg = (
                f"primary_metric {self.primary_metric!r} must be in "
                f"reported_metrics {self.reported_metrics!r}"
            )
            raise ValueError(msg)
        if self.concordance_metric not in self.concordance_reported_metrics:
            msg = (
                f"concordance_metric {self.concordance_metric!r} must be in "
                f"concordance_reported_metrics {self.concordance_reported_metrics!r}"
            )
            raise ValueError(msg)
        if self.candidate_mode in self.reference_teacher_modes:
            msg = (
                f"candidate_mode {self.candidate_mode!r} must not appear in "
                f"reference_teacher_modes {self.reference_teacher_modes!r}"
            )
            raise ValueError(msg)

        eval_norm = _validate_safe_rel_posix_path(
            self.eval_subdir,
            field_name="eval_subdir",
        )
        synth_norm = _validate_safe_rel_posix_path(
            self.synthetic_eval_subdir,
            field_name="synthetic_eval_subdir",
        )
        if eval_norm == synth_norm:
            msg = "synthetic_eval_subdir must differ from eval_subdir"
            raise ValueError(msg)

        transfer_norm = _validate_safe_rel_posix_path(
            self.transfer_subdir,
            field_name="transfer_subdir",
        )
        synth_transfer_norm = _validate_safe_rel_posix_path(
            self.synthetic_transfer_subdir,
            field_name="synthetic_transfer_subdir",
        )
        if transfer_norm == synth_transfer_norm:
            msg = "synthetic_transfer_subdir must differ from transfer_subdir"
            raise ValueError(msg)
        if not self.transfer_modes:
            msg = "transfer_modes must be non-empty"
            raise ValueError(msg)
        if len(set(self.transfer_modes)) != len(self.transfer_modes):
            msg = f"transfer_modes must contain unique values, got {self.transfer_modes!r}"
            raise ValueError(msg)
        if len(self.transfer_target_caveats) > 16:
            msg = "transfer_target_caveats must contain at most 16 entries"
            raise ValueError(msg)
        if len(set(self.transfer_target_caveats)) != len(self.transfer_target_caveats):
            msg = "transfer_target_caveats must contain unique entries"
            raise ValueError(msg)
        for caveat in self.transfer_target_caveats:
            if not _SAFE_IDENTIFIER_REGEX.fullmatch(caveat):
                msg = (
                    f"Invalid transfer_target_caveats entry {caveat!r}: "
                    f"must match {SAFE_IDENTIFIER_PATTERN}"
                )
                raise ValueError(msg)

        probe_norm = _validate_safe_rel_posix_path(
            self.probe_subdir,
            field_name="probe_subdir",
        )
        synth_probe_norm = _validate_safe_rel_posix_path(
            self.synthetic_probe_subdir,
            field_name="synthetic_probe_subdir",
        )
        if probe_norm == synth_probe_norm:
            msg = "synthetic_probe_subdir must differ from probe_subdir"
            raise ValueError(msg)
        if not self.probe_gating_protocols:
            msg = "probe_gating_protocols must be non-empty"
            raise ValueError(msg)
        if len(set(self.probe_gating_protocols)) != len(self.probe_gating_protocols):
            msg = (
                "probe_gating_protocols must contain unique values, got "
                f"{self.probe_gating_protocols!r}"
            )
            raise ValueError(msg)

        gate1_norm = validate_safe_rel_posix_path(
            self.gate1_subdir,
            field_name="gate1_subdir",
        )
        synth_gate1_norm = validate_safe_rel_posix_path(
            self.synthetic_gate1_subdir,
            field_name="synthetic_gate1_subdir",
        )
        if gate1_norm == synth_gate1_norm:
            msg = "synthetic_gate1_subdir must differ from gate1_subdir"
            raise ValueError(msg)
        if self.gate1_require_dens_native and not self.gate1_audit_dens_native:
            msg = "gate1_require_dens_native=True requires gate1_audit_dens_native=True"
            raise ValueError(msg)
        return self


class SamavConfig(BaseModel):
    """Root validated runtime configuration for SAMAV."""

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        frozen=True,
        validate_default=True,
    )

    project_name: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)
    schema_version: Literal["1.0"]
    seed: int = Field(ge=MIN_SEED, le=MAX_SEED)
    log_level: LogLevel
    paths: PathsConfig
    experiment: ExperimentConfig
    tracking: TrackingConfig | None = None
    dataset: DatasetConfig | None = None
    splits: SplitsConfig | None = None
    audit: AuditConfig | None = None
    baselines: BaselinesConfig | None = None
    compute: ComputeConfig | None = None
    embeddings: EmbeddingsConfig | None = None
    normalization: NormalizationConfig | None = None
    teacher: TeacherConfig | None = None
    eval: EvalConfig | None = None
