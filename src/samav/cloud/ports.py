"""Vendor-agnostic control-plane cloud port and strict Pydantic v2 DTOs."""

from typing import Final, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

from samav.config.schema import StrictPath

DEFAULT_SKYPILOT_CONTROLLER_ROLE_NAME: Final[str] = "skypilot-v1"
SSM_COMMAND_TIMEOUT_SECONDS: Final[int] = 300
SSM_POLL_INTERVAL_SECONDS: Final[float] = 2.0
SSM_MAX_POLL_ATTEMPTS: Final[int] = 150
DEPLOY_STAGING_PREFIX: Final[str] = "control-plane-deploy"

InstanceState = Literal[
    "pending",
    "running",
    "stopping",
    "stopped",
    "shutting-down",
    "terminated",
    "unknown",
]
SsmCommandState = Literal["Success", "Failed", "TimedOut", "Cancelled"]


class InstanceRef(BaseModel):
    """Reference to an EC2 control-plane instance in a specific AWS region."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    instance_id: str = Field(pattern=r"^i-[a-f0-9]{8,17}$")
    region: str = Field(pattern=r"^[a-z]{2}-[a-z]+-[0-9]$")


class InstanceStatus(BaseModel):
    """Observed lifecycle state of the control-plane host."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    instance_id: str
    region: str
    state: InstanceState


class DeployStagingUpload(BaseModel):
    """Validated specification for uploading a deployment file to encrypted S3 staging."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    bucket: str = Field(min_length=3, max_length=63)
    key: str = Field(min_length=1, max_length=512)
    kms_key_arn: str = Field(min_length=20, max_length=256)
    local_path: StrictPath
    region: str = Field(pattern=r"^[a-z]{2}-[a-z]+-[0-9]$")


class SsmCommandRequest(BaseModel):
    """Validated shell command batch executed remotely over AWS SSM."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    instance: InstanceRef
    commands: tuple[str, ...] = Field(min_length=1, max_length=64)
    timeout_seconds: int = Field(
        default=SSM_COMMAND_TIMEOUT_SECONDS,
        ge=10,
        le=SSM_COMMAND_TIMEOUT_SECONDS,
    )


class SsmCommandResult(BaseModel):
    """Structured result of a completed SSM shell command."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    command_id: str
    status: SsmCommandState
    exit_code: int
    stdout: str
    stderr: str


class ControlPlaneCloudPort(Protocol):
    """Vendor-agnostic boundary for control-plane lifecycle and SSM deployment."""

    def get_instance_status(self, ref: InstanceRef) -> InstanceStatus: ...

    def start_instance(self, ref: InstanceRef) -> InstanceStatus: ...

    def stop_instance(self, ref: InstanceRef) -> InstanceStatus: ...

    def ensure_ssm_secure_string(
        self,
        *,
        region: str,
        name: str,
        kms_key_arn: str,
        value: str,
    ) -> bool: ...

    def upload_staging_object(self, upload: DeployStagingUpload) -> str: ...

    def run_ssm_shell_command(self, request: SsmCommandRequest) -> SsmCommandResult: ...


class ObjectChecksum(BaseModel):
    """Observed remote object checksum metadata from S3 HEAD."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    bucket: str
    key: str
    sha256: str | None


class S3ObjectUploadRequest(BaseModel):
    """Validated specification for an idempotent SSE-KMS S3 object upload."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    bucket: str = Field(min_length=3, max_length=63)
    key: str = Field(min_length=1, max_length=512)
    kms_key_arn: str = Field(min_length=20, max_length=256)
    local_path: StrictPath
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    region: str = Field(pattern=r"^[a-z]{2}-[a-z]+-[0-9]$")
    max_bytes: int = Field(ge=1)


class S3ObjectDownloadRequest(BaseModel):
    """Validated specification for a bounded S3 object download."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    bucket: str = Field(min_length=3, max_length=63)
    key: str = Field(min_length=1, max_length=512)
    dest_path: StrictPath
    region: str = Field(pattern=r"^[a-z]{2}-[a-z]+-[0-9]$")
    max_bytes: int = Field(ge=1)


class ObjectStoragePort(Protocol):
    """Vendor-agnostic boundary for checksummed, encrypted object storage."""

    def head_object_sha256(
        self,
        bucket: str,
        key: str,
        *,
        region: str,
    ) -> str | None: ...

    def upload_object_kms(self, request: S3ObjectUploadRequest) -> str: ...

    def download_object(self, request: S3ObjectDownloadRequest) -> StrictPath: ...


class SpotPriceQuote(BaseModel):
    """Latest observed EC2 Spot price quote for an instance type."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    instance_type: str
    availability_zone: str
    spot_price_usd_per_hour: float = Field(ge=0.0)
    timestamp_iso: str


class SpotPlacementScore(BaseModel):
    """Predicted EC2 Spot placement score (1-10) for a region / AZ."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    region: str
    availability_zone_id: str | None = None
    score: int = Field(ge=1, le=10)


class SpotIamCheckResult(BaseModel):
    """Pre-flight IAM readiness check result for AWS Spot worker provisioning."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    role_name: str
    instance_profile_exists: bool
    pass_role_allowed: bool | None = None
    run_instances_allowed: bool | None = None
    controller_pass_role_allowed: bool | None = None
    detail: str


class SpotPricingPort(Protocol):
    """Vendor-agnostic boundary for EC2 Spot pricing, placement scores, and IAM readiness."""

    def get_latest_spot_prices(
        self,
        region: str,
        instance_types: tuple[str, ...],
    ) -> tuple[SpotPriceQuote, ...]: ...

    def get_spot_placement_scores(
        self,
        regions: tuple[str, ...],
        instance_types: tuple[str, ...],
    ) -> tuple[SpotPlacementScore, ...]: ...

    def verify_spot_iam_readiness(
        self,
        region: str,
        role_name: str,
        *,
        check_controller_role: bool = False,
        controller_role_name: str = DEFAULT_SKYPILOT_CONTROLLER_ROLE_NAME,
    ) -> SpotIamCheckResult: ...
