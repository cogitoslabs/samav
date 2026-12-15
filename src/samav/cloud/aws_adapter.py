"""Thin boto3 adapter implementing ControlPlaneCloudPort.

This is the ONLY module in ``src/`` permitted to import ``boto3`` or ``botocore``.
"""

import math
import time
from collections.abc import Callable
from typing import TYPE_CHECKING

import boto3
from botocore.exceptions import BotoCoreError, ClientError

from samav.cloud.ports import (
    SSM_MAX_POLL_ATTEMPTS,
    SSM_POLL_INTERVAL_SECONDS,
    DeployStagingUpload,
    InstanceRef,
    InstanceState,
    InstanceStatus,
    S3ObjectUploadRequest,
    SsmCommandRequest,
    SsmCommandResult,
    SsmCommandState,
)
from samav.errors import CloudInfraError

if TYPE_CHECKING:
    from types_boto3_ec2.client import EC2Client
    from types_boto3_s3.client import S3Client
    from types_boto3_ssm.client import SSMClient

_VALID_INSTANCE_STATES: frozenset[str] = frozenset(
    {"pending", "running", "stopping", "stopped", "shutting-down", "terminated"}
)
_TERMINAL_SSM_STATES: frozenset[str] = frozenset({"Success", "Failed", "TimedOut", "Cancelled"})


def _normalize_instance_state(raw_state: str | None) -> InstanceState:
    """Coerce an EC2 state string into the strict InstanceState literal."""
    if raw_state == "pending":
        return "pending"
    if raw_state == "running":
        return "running"
    if raw_state == "stopping":
        return "stopping"
    if raw_state == "stopped":
        return "stopped"
    if raw_state == "shutting-down":
        return "shutting-down"
    if raw_state == "terminated":
        return "terminated"
    return "unknown"


def _normalize_ssm_state(raw_state: str | None) -> SsmCommandState:
    """Coerce a terminal SSM invocation status string into SsmCommandState."""
    if raw_state == "Success":
        return "Success"
    if raw_state == "Failed":
        return "Failed"
    if raw_state == "TimedOut":
        return "TimedOut"
    return "Cancelled"


class AwsControlPlaneAdapter:
    """AWS boto3 implementation of ControlPlaneCloudPort."""

    def __init__(self, *, sleep_fn: Callable[[float], None] = time.sleep) -> None:
        self._sleep = sleep_fn

    def _ec2(self, region: str) -> "EC2Client":
        return boto3.client("ec2", region_name=region)

    def _s3(self, region: str) -> "S3Client":
        return boto3.client("s3", region_name=region)

    def _ssm(self, region: str) -> "SSMClient":
        return boto3.client("ssm", region_name=region)

    def get_instance_status(self, ref: InstanceRef) -> InstanceStatus:
        """Describe a single EC2 instance and return its normalized lifecycle state."""
        try:
            resp = self._ec2(ref.region).describe_instances(InstanceIds=[ref.instance_id])
        except (ClientError, BotoCoreError) as exc:
            msg = f"Failed to describe EC2 instance {ref.instance_id} in {ref.region}: {exc}"
            raise CloudInfraError(msg) from exc

        reservations = resp.get("Reservations", [])
        if not reservations or not reservations[0].get("Instances"):
            msg = f"EC2 instance {ref.instance_id} not found in {ref.region}"
            raise CloudInfraError(msg)

        instance = reservations[0]["Instances"][0]
        raw_state = instance.get("State", {}).get("Name")
        return InstanceStatus(
            instance_id=ref.instance_id,
            region=ref.region,
            state=_normalize_instance_state(raw_state),
        )

    def start_instance(self, ref: InstanceRef) -> InstanceStatus:
        """Start the EC2 control-plane instance and return its current state."""
        try:
            resp = self._ec2(ref.region).start_instances(InstanceIds=[ref.instance_id])
        except (ClientError, BotoCoreError) as exc:
            msg = f"Failed to start EC2 instance {ref.instance_id} in {ref.region}: {exc}"
            raise CloudInfraError(msg) from exc

        starting = resp.get("StartingInstances", [])
        raw_state = starting[0].get("CurrentState", {}).get("Name") if starting else None
        return InstanceStatus(
            instance_id=ref.instance_id,
            region=ref.region,
            state=_normalize_instance_state(raw_state),
        )

    def stop_instance(self, ref: InstanceRef) -> InstanceStatus:
        """Stop the EC2 control-plane instance and return its current state."""
        try:
            resp = self._ec2(ref.region).stop_instances(InstanceIds=[ref.instance_id])
        except (ClientError, BotoCoreError) as exc:
            msg = f"Failed to stop EC2 instance {ref.instance_id} in {ref.region}: {exc}"
            raise CloudInfraError(msg) from exc

        stopping = resp.get("StoppingInstances", [])
        raw_state = stopping[0].get("CurrentState", {}).get("Name") if stopping else None
        return InstanceStatus(
            instance_id=ref.instance_id,
            region=ref.region,
            state=_normalize_instance_state(raw_state),
        )

    def ensure_ssm_secure_string(
        self,
        *,
        region: str,
        name: str,
        kms_key_arn: str,
        value: str,
    ) -> bool:
        """Idempotently ensure a KMS-encrypted SSM SecureString exists; return True if created."""
        ssm = self._ssm(region)
        try:
            ssm.get_parameter(Name=name, WithDecryption=False)
        except ClientError as exc:
            error_code = exc.response.get("Error", {}).get("Code", "")
            if error_code != "ParameterNotFound":
                msg = f"Failed to read SSM parameter {name!r} in {region}: {exc}"
                raise CloudInfraError(msg) from exc
        except BotoCoreError as exc:
            msg = f"Failed to query SSM parameter {name!r} in {region}: {exc}"
            raise CloudInfraError(msg) from exc
        else:
            return False

        try:
            ssm.put_parameter(
                Name=name,
                Value=value,
                Type="SecureString",
                KeyId=kms_key_arn,
                Overwrite=False,
            )
        except (ClientError, BotoCoreError) as exc:
            msg = f"Failed to create SSM SecureString {name!r} in {region}: {exc}"
            raise CloudInfraError(msg) from exc
        return True

    def upload_staging_object(self, upload: DeployStagingUpload) -> str:
        """Upload a local staging artifact to S3 with mandatory SSE-KMS encryption."""
        if not upload.local_path.is_file():
            msg = f"Staging upload file does not exist: {upload.local_path}"
            raise CloudInfraError(msg)

        try:
            self._s3(upload.region).upload_file(
                Filename=str(upload.local_path),
                Bucket=upload.bucket,
                Key=upload.key,
                ExtraArgs={
                    "ServerSideEncryption": "aws:kms",
                    "SSEKMSKeyId": upload.kms_key_arn,
                },
            )
        except (ClientError, BotoCoreError, OSError) as exc:
            msg = f"Failed to upload s3://{upload.bucket}/{upload.key}: {exc}"
            raise CloudInfraError(msg) from exc

        return f"s3://{upload.bucket}/{upload.key}"

    def run_ssm_shell_command(self, request: SsmCommandRequest) -> SsmCommandResult:
        """Execute a shell command on EC2 via SSM Run Command with bounded polling."""
        ssm = self._ssm(request.instance.region)
        try:
            send_resp = ssm.send_command(
                InstanceIds=[request.instance.instance_id],
                DocumentName="AWS-RunShellScript",
                Parameters={"commands": list(request.commands)},
                TimeoutSeconds=request.timeout_seconds,
            )
        except (ClientError, BotoCoreError) as exc:
            msg = (
                f"Failed to dispatch SSM command to {request.instance.instance_id} "
                f"in {request.instance.region}: {exc}"
            )
            raise CloudInfraError(msg) from exc

        command_id = str(send_resp.get("Command", {}).get("CommandId", ""))
        if not command_id:
            msg = "SSM send_command response did not include CommandId"
            raise CloudInfraError(msg)

        max_attempts = min(
            SSM_MAX_POLL_ATTEMPTS,
            max(1, math.ceil(request.timeout_seconds / SSM_POLL_INTERVAL_SECONDS)),
        )
        for _ in range(max_attempts):
            try:
                inv = ssm.get_command_invocation(
                    CommandId=command_id,
                    InstanceId=request.instance.instance_id,
                )
            except ClientError as exc:
                error_code = exc.response.get("Error", {}).get("Code", "")
                if error_code == "InvocationDoesNotExist":
                    self._sleep(SSM_POLL_INTERVAL_SECONDS)
                    continue
                msg = f"Failed to poll SSM command {command_id}: {exc}"
                raise CloudInfraError(msg) from exc
            except BotoCoreError as exc:
                msg = f"Failed to poll SSM command {command_id}: {exc}"
                raise CloudInfraError(msg) from exc

            raw_status = str(inv.get("Status", ""))
            if raw_status not in _TERMINAL_SSM_STATES:
                self._sleep(SSM_POLL_INTERVAL_SECONDS)
                continue

            status = _normalize_ssm_state(raw_status)
            exit_code = int(inv.get("ResponseCode", -1))
            stdout = str(inv.get("StandardOutputContent", ""))
            stderr = str(inv.get("StandardErrorContent", ""))
            if status != "Success" or exit_code != 0:
                detail = stderr.strip() or stdout.strip() or f"status={status}"
                msg = (
                    f"SSM command {command_id} failed (status={status}, exit_code={exit_code}): "
                    f"{detail[:400]}"
                )
                raise CloudInfraError(msg)

            return SsmCommandResult(
                command_id=command_id,
                status=status,
                exit_code=exit_code,
                stdout=stdout,
                stderr=stderr,
            )

        msg = (
            f"SSM command {command_id} on {request.instance.instance_id} did not finish "
            f"within {max_attempts} poll attempts"
        )
        raise CloudInfraError(msg)


class AwsObjectStorageAdapter:
    """AWS boto3 S3 implementation of ObjectStoragePort with SSE-KMS and SHA-256 metadata."""

    def _s3(self, region: str) -> "S3Client":
        return boto3.client("s3", region_name=region)

    def head_object_sha256(
        self,
        bucket: str,
        key: str,
        *,
        region: str,
    ) -> str | None:
        """Return remote sha256 object metadata if present, else None on 404/NoSuchKey."""
        try:
            resp = self._s3(region).head_object(Bucket=bucket, Key=key)
        except ClientError as exc:
            error_code = str(exc.response.get("Error", {}).get("Code", ""))
            if error_code in {"404", "NoSuchKey", "NotFound"}:
                return None
            msg = f"Failed to head s3://{bucket}/{key} in {region}: {exc}"
            raise CloudInfraError(msg) from exc
        except BotoCoreError as exc:
            msg = f"Failed to head s3://{bucket}/{key} in {region}: {exc}"
            raise CloudInfraError(msg) from exc

        metadata = resp.get("Metadata", {})
        digest = metadata.get("sha256")
        if isinstance(digest, str) and digest:
            return digest.lower()
        return None

    def upload_object_kms(self, request: S3ObjectUploadRequest) -> str:
        """Upload a local file to S3 with managed multipart, SSE-KMS, and sha256 metadata."""
        if not request.local_path.is_file():
            msg = f"Upload file does not exist: {request.local_path}"
            raise CloudInfraError(msg)
        size_bytes = request.local_path.stat().st_size
        if size_bytes > request.max_bytes:
            msg = (
                f"Upload file {request.local_path} exceeds max_bytes "
                f"({size_bytes} > {request.max_bytes})"
            )
            raise CloudInfraError(msg)

        try:
            self._s3(request.region).upload_file(
                Filename=str(request.local_path),
                Bucket=request.bucket,
                Key=request.key,
                ExtraArgs={
                    "ServerSideEncryption": "aws:kms",
                    "SSEKMSKeyId": request.kms_key_arn,
                    "Metadata": {"sha256": request.sha256},
                },
            )
        except (ClientError, BotoCoreError, OSError) as exc:
            msg = f"Failed to upload s3://{request.bucket}/{request.key}: {exc}"
            raise CloudInfraError(msg) from exc

        return f"s3://{request.bucket}/{request.key}"
