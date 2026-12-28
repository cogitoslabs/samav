"""ComputeBackend protocol and strict bounded Pydantic v2 schemas for P1-S07."""

import math
import re
from pathlib import Path, PurePosixPath
from typing import Final, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from samav.config.schema import (
    AWS_REGION_PATTERN,
    MAX_TAG_VALUE_LENGTH,
    RESERVED_PROVENANCE_TAGS,
    SAFE_IDENTIFIER_PATTERN,
    AmpDtype,
    ComputeBackendName,
    ComputeConfig,
    GpuType,
    SamavEnv,
    StrictPath,
    _validate_safe_rel_posix_path,
)

MAX_BUNDLE_TAGS: Final[int] = 16
MAX_BUNDLE_PARAMS: Final[int] = 64
MAX_BUNDLE_METRICS: Final[int] = 128
MAX_BUNDLE_ARTIFACTS: Final[int] = 64
MAX_BUNDLE_DVC_TARGETS: Final[int] = 16
MAX_PARAM_VALUE_LENGTH: Final[int] = 500
RESERVED_BUNDLE_TAG_KEYS: Final[frozenset[str]] = RESERVED_PROVENANCE_TAGS
ALLOWED_PASSTHROUGH_ENV_VARS: Final[frozenset[str]] = frozenset({"HF_TOKEN"})
_SAFE_ID_REGEX: Final[re.Pattern[str]] = re.compile(SAFE_IDENTIFIER_PATTERN)

StorageSource = Literal["gdrive_ro", "s3_mlops", "local_data", "skipped"]
StorageCheckStatus = Literal["pass", "fail", "skipped"]
SyncState = Literal["pending", "synced", "skipped"]
BackendCheckStatus = Literal["ok", "warn", "unconfigured", "error"]


def _is_control_free(value: str) -> bool:
    return "\x00" not in value and all(ord(ch) >= 32 for ch in value)


def _validate_rel_path_tuple(values: tuple[str, ...], *, field_name: str) -> tuple[str, ...]:
    seen: set[str] = set()
    normalized: list[str] = []
    for raw in values:
        clean = _validate_safe_rel_posix_path(raw, field_name=field_name)
        if clean.startswith("-"):
            msg = f"{field_name} entry must not start with '-': {raw!r}"
            raise ValueError(msg)
        if any(part == "." for part in PurePosixPath(clean).parts):
            msg = f"{field_name} entry must not contain '.' segments: {raw!r}"
            raise ValueError(msg)
        if clean in seen:
            msg = f"Duplicate {field_name} entry: {clean!r}"
            raise ValueError(msg)
        seen.add(clean)
        normalized.append(clean)
    return tuple(normalized)


class HardwareTelemetry(BaseModel):
    """Observed CPU/CUDA device metadata and resolved AMP precision."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, validate_default=True)

    device: str = Field(min_length=1, max_length=32)
    cuda_available: bool
    gpu_model: str | None = Field(default=None, max_length=128)
    vram_gb: float | None = Field(default=None, ge=0.0)
    compute_capability: tuple[int, int] | None = None
    amp_dtype: AmpDtype
    torch_version: str | None = Field(default=None, max_length=64)
    cuda_version: str | None = Field(default=None, max_length=64)
    python_version: str = Field(min_length=1, max_length=32)

    @field_validator("vram_gb")
    @classmethod
    def _validate_vram_finite(cls, value: float | None) -> float | None:
        if value is not None and not math.isfinite(value):
            msg = "vram_gb must be finite"
            raise ValueError(msg)
        return round(value, 3) if value is not None else None


class GpuSmokeReport(BaseModel):
    """Persisted result of an end-to-end GPU/local smoke test."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, validate_default=True)

    schema_version: Literal["1.0"] = "1.0"
    bundle_id: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)
    generated_at_utc: str = Field(min_length=1, max_length=64)
    backend: ComputeBackendName
    profile_name: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)
    requested_gpu_type: GpuType
    git_sha: str = Field(min_length=1, max_length=64)
    config_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    telemetry: HardwareTelemetry
    matmul_size: int = Field(ge=256, le=8192)
    matmul_latency_ms: float = Field(gt=0.0)
    matmul_checksum: float
    storage_source: StorageSource
    storage_check_status: StorageCheckStatus
    storage_detail: str = Field(min_length=1, max_length=512)
    auto_teardown_verified: bool
    mlflow_run_id: str | None = Field(default=None, max_length=128)
    status: Literal["pass", "fail"]
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _validate_floats(self) -> "GpuSmokeReport":
        if not math.isfinite(self.matmul_latency_ms):
            msg = "matmul_latency_ms must be finite"
            raise ValueError(msg)
        if not math.isfinite(self.matmul_checksum):
            msg = "matmul_checksum must be finite"
            raise ValueError(msg)
        return self


class GpuSmokeVerificationResult(BaseModel):
    """Read-only verification summary for gpu_smoke_report.json."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, validate_default=True)

    passed: bool
    allow_cpu: bool
    report_path: StrictPath
    report: GpuSmokeReport | None = None
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()


class RunBundle(BaseModel):
    """Untrusted-boundary validated remote run metadata replayed locally into MLflow/DVC."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, validate_default=True)

    schema_version: Literal["1.0"] = "1.0"
    bundle_id: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)
    job_name: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)
    backend: ComputeBackendName
    profile_name: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)
    created_at_utc: str = Field(min_length=1, max_length=64)
    git_sha: str = Field(min_length=1, max_length=64)
    git_dirty: bool | None = None
    config_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    mlflow_experiment_name: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)
    run_name: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)
    tags: dict[str, str] = Field(default_factory=dict, max_length=MAX_BUNDLE_TAGS)
    params: dict[str, str] = Field(default_factory=dict, max_length=MAX_BUNDLE_PARAMS)
    metrics: dict[str, float] = Field(default_factory=dict, max_length=MAX_BUNDLE_METRICS)
    artifact_rel_paths: tuple[str, ...] = Field(default=(), max_length=MAX_BUNDLE_ARTIFACTS)
    dvc_targets: tuple[str, ...] = Field(default=(), max_length=MAX_BUNDLE_DVC_TARGETS)
    sync_state: SyncState = "pending"
    mlflow_run_id: str | None = Field(default=None, max_length=128)
    dvc_pushed: bool = False
    synced_at_utc: str | None = Field(default=None, max_length=64)
    last_sync_error: str | None = Field(default=None, max_length=512)

    @model_validator(mode="after")
    def _validate_invariants(self) -> "RunBundle":
        id_re = _SAFE_ID_REGEX
        if self.run_name != self.job_name and not self.run_name.startswith(f"{self.job_name}-"):
            msg = (
                f"run_name ({self.run_name!r}) must equal job_name ({self.job_name!r}) "
                f"or start with '{self.job_name}-'"
            )
            raise ValueError(msg)

        for key, raw_val in self.tags.items():
            if not id_re.fullmatch(key):
                msg = f"Invalid tag key {key!r}: must match {SAFE_IDENTIFIER_PATTERN}"
                raise ValueError(msg)
            if key.startswith("mlflow."):
                msg = f"Tag key {key!r} cannot use reserved 'mlflow.' prefix"
                raise ValueError(msg)
            if key in RESERVED_BUNDLE_TAG_KEYS:
                msg = f"Tag key {key!r} collides with reserved provenance tag"
                raise ValueError(msg)
            if not _is_control_free(raw_val) or not raw_val.strip():
                msg = f"Tag {key!r} value must be non-blank and control-char-free"
                raise ValueError(msg)
            if len(raw_val) > MAX_TAG_VALUE_LENGTH:
                msg = f"Tag {key!r} exceeds {MAX_TAG_VALUE_LENGTH} chars"
                raise ValueError(msg)

        for key, raw_val in self.params.items():
            if not id_re.fullmatch(key):
                msg = f"Invalid param key {key!r}: must match {SAFE_IDENTIFIER_PATTERN}"
                raise ValueError(msg)
            if not _is_control_free(raw_val):
                msg = f"Param {key!r} value must not contain control characters"
                raise ValueError(msg)
            if len(raw_val) > MAX_PARAM_VALUE_LENGTH:
                msg = f"Param {key!r} exceeds {MAX_PARAM_VALUE_LENGTH} chars"
                raise ValueError(msg)

        for key, metric_val in self.metrics.items():
            if not id_re.fullmatch(key):
                msg = f"Invalid metric key {key!r}: must match {SAFE_IDENTIFIER_PATTERN}"
                raise ValueError(msg)
            if isinstance(metric_val, bool) or not math.isfinite(metric_val):
                msg = f"Metric {key!r} must be a finite float, got {metric_val!r}"
                raise ValueError(msg)

        _validate_rel_path_tuple(self.artifact_rel_paths, field_name="artifact_rel_paths")
        _validate_rel_path_tuple(self.dvc_targets, field_name="dvc_targets")
        return self


class ComputeJobSpec(BaseModel):
    """Generic backend-agnostic compute job submission contract."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, validate_default=True)

    job_name: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)
    command: str = Field(min_length=1, max_length=2048)
    profile: ComputeConfig
    env: SamavEnv = "dev"
    aws_region: str | None = Field(default=None, pattern=AWS_REGION_PATTERN)
    output_rel_paths: tuple[str, ...] = Field(default=(), max_length=MAX_BUNDLE_ARTIFACTS)
    dvc_targets: tuple[str, ...] = Field(default=(), max_length=MAX_BUNDLE_DVC_TARGETS)
    dvc_pull_targets: tuple[str, ...] = Field(default=(), max_length=MAX_BUNDLE_DVC_TARGETS)
    cache_rel_paths: tuple[str, ...] = Field(default=(), max_length=MAX_BUNDLE_DVC_TARGETS)
    passthrough_env_vars: tuple[str, ...] = Field(default=(), max_length=8)
    skip_cloud: bool = False
    skip_dvc: bool = False

    @model_validator(mode="after")
    def _validate_paths(self) -> "ComputeJobSpec":
        _validate_rel_path_tuple(self.output_rel_paths, field_name="output_rel_paths")
        _validate_rel_path_tuple(self.dvc_targets, field_name="dvc_targets")
        _validate_rel_path_tuple(self.dvc_pull_targets, field_name="dvc_pull_targets")
        _validate_rel_path_tuple(self.cache_rel_paths, field_name="cache_rel_paths")
        seen_env: set[str] = set()
        for env_name in self.passthrough_env_vars:
            if env_name not in ALLOWED_PASSTHROUGH_ENV_VARS:
                msg = (
                    f"Disallowed passthrough_env_vars entry {env_name!r}; "
                    f"allowlisted: {sorted(ALLOWED_PASSTHROUGH_ENV_VARS)}"
                )
                raise ValueError(msg)
            if env_name in seen_env:
                msg = f"Duplicate passthrough_env_vars entry: {env_name!r}"
                raise ValueError(msg)
            seen_env.add(env_name)
        return self


class BackendCheckReport(BaseModel):
    """Readiness check report for a single compute backend."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, validate_default=True)

    backend: ComputeBackendName
    status: BackendCheckStatus
    cli_available: bool
    authenticated: bool | None = None
    cu_balance: float | None = None
    cu_summary: str | None = None
    hourly_cost_cap_usd: float | None = None
    spot_prices_usd: dict[str, float] = Field(default_factory=dict)
    iam_ready: bool | None = None
    detail: str
    remediation: str | None = None
    warnings: tuple[str, ...] = ()


class ComputeCheckSummary(BaseModel):
    """Aggregated readiness checks across one or more compute backends."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, validate_default=True)

    checked_at_utc: str
    backends: tuple[BackendCheckReport, ...]


class RuntimeJobRecord(BaseModel):
    """Active or recent runtime/job entry across Colab and SkyPilot."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, validate_default=True)

    backend: ComputeBackendName
    runtime_id: str
    name: str
    status: str
    gpu_or_instance: str | None = None
    note: str | None = None


class ComputeStatusSummary(BaseModel):
    """Snapshot of active runtimes and locally queued RunBundles."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, validate_default=True)

    checked_at_utc: str
    runtimes: tuple[RuntimeJobRecord, ...]
    queued_bundles: tuple[str, ...]
    warnings: tuple[str, ...] = ()


class TeardownResult(BaseModel):
    """Result of tearing down one or all remote compute runtimes."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, validate_default=True)

    backend: ComputeBackendName
    dry_run: bool
    stopped_ids: tuple[str, ...] = ()
    remaining_ids: tuple[str, ...] = ()
    commands: tuple[tuple[str, ...], ...] = ()
    warnings: tuple[str, ...] = ()
    detail: str


class SyncResult(BaseModel):
    """Outcome of syncing one or more locally queued RunBundles into MLflow/DVC."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, validate_default=True)

    dry_run: bool
    synced_bundle_ids: tuple[str, ...] = ()
    skipped_bundle_ids: tuple[str, ...] = ()
    failed_bundle_ids: tuple[str, ...] = ()
    mlflow_run_ids: dict[str, str] = Field(default_factory=dict)
    warnings: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()


class ComputeSubmitResult(BaseModel):
    """Structured result emitted by ComputeBackend.submit."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, validate_default=True)

    job_name: str
    backend: ComputeBackendName
    profile_name: str
    dry_run: bool
    exit_code: int
    rendered_spec: str
    bundle_path: StrictPath | None = None
    smoke_report_path: StrictPath | None = None
    mlflow_run_id: str | None = None
    auto_stopped: bool
    warnings: tuple[str, ...] = ()


class ComputeBackend(Protocol):
    """Backend-agnostic protocol implemented by Local, Colab, and AWS Spot runners."""

    @property
    def name(self) -> ComputeBackendName: ...

    def check(self, *, dry_run: bool = False) -> BackendCheckReport: ...

    def submit(self, spec: ComputeJobSpec, *, dry_run: bool = False) -> ComputeSubmitResult: ...

    def status(self) -> tuple[RuntimeJobRecord, ...]: ...

    def down(
        self,
        *,
        all_jobs: bool = False,
        session_id: str | None = None,
        dry_run: bool = False,
    ) -> TeardownResult: ...

    def sync(
        self,
        bundle_path: Path | None = None,
        *,
        skip_dvc: bool = False,
        dry_run: bool = False,
    ) -> SyncResult: ...
