"""Thin boto3 adapter implementing ControlPlaneCloudPort.

This is the ONLY module in ``src/`` permitted to import ``boto3`` or ``botocore``.
"""

import math
import os
import time
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING

import boto3
from botocore.exceptions import BotoCoreError, ClientError

from samav.cloud.ports import (
    DEFAULT_SKYPILOT_CONTROLLER_ROLE_NAME,
    SSM_MAX_POLL_ATTEMPTS,
    SSM_POLL_INTERVAL_SECONDS,
    DeployStagingUpload,
    InstanceRef,
    InstanceState,
    InstanceStatus,
    S3ObjectDownloadRequest,
    S3ObjectUploadRequest,
    SpotIamCheckResult,
    SpotPlacementScore,
    SpotPriceQuote,
    SsmCommandRequest,
    SsmCommandResult,
    SsmCommandState,
)
from samav.errors import CloudInfraError

if TYPE_CHECKING:
    from types_boto3_ec2.client import EC2Client
    from types_boto3_iam.client import IAMClient
    from types_boto3_iam.type_defs import ContextEntryTypeDef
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

    def download_object(self, request: S3ObjectDownloadRequest) -> Path:
        """Download an S3 object safely with pre-flight ContentLength size bounds."""
        s3 = self._s3(request.region)
        try:
            head_resp = s3.head_object(Bucket=request.bucket, Key=request.key)
            content_length = int(head_resp.get("ContentLength", 0))
        except (ClientError, BotoCoreError, ValueError, TypeError) as exc:
            msg = f"Failed to head s3://{request.bucket}/{request.key} in {request.region}: {exc}"
            raise CloudInfraError(msg) from exc

        if content_length > request.max_bytes:
            msg = (
                f"Remote object s3://{request.bucket}/{request.key} exceeds max_bytes "
                f"({content_length} > {request.max_bytes})"
            )
            raise CloudInfraError(msg)

        dest = request.dest_path
        if dest.is_symlink():
            msg = f"Refusing symlink download destination: {dest}"
            raise CloudInfraError(msg)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = dest.with_name(f"{dest.name}.tmp")
        try:
            s3.download_file(
                Bucket=request.bucket,
                Key=request.key,
                Filename=str(tmp_path),
            )
            actual_size = tmp_path.stat().st_size
            if actual_size > request.max_bytes:
                tmp_path.unlink(missing_ok=True)
                msg = (
                    f"Downloaded object s3://{request.bucket}/{request.key} exceeds max_bytes "
                    f"({actual_size} > {request.max_bytes})"
                )
                raise CloudInfraError(msg)
            os.replace(tmp_path, dest)
        except CloudInfraError:
            raise
        except (ClientError, BotoCoreError, OSError) as exc:
            tmp_path.unlink(missing_ok=True)
            msg = f"Failed to download s3://{request.bucket}/{request.key}: {exc}"
            raise CloudInfraError(msg) from exc

        return dest


def _simulate_policy_action(
    iam: "IAMClient",
    *,
    policy_source_arn: str,
    action_names: list[str],
    resource_arns: list[str],
    context_entries: "list[ContextEntryTypeDef] | None" = None,
) -> dict[str, bool] | None:
    """Return {action: allowed} via simulate_principal_policy, or None if unauthorized."""
    try:
        if context_entries:
            resp = iam.simulate_principal_policy(
                PolicySourceArn=policy_source_arn,
                ActionNames=action_names,
                ResourceArns=resource_arns,
                ContextEntries=context_entries,
            )
        else:
            resp = iam.simulate_principal_policy(
                PolicySourceArn=policy_source_arn,
                ActionNames=action_names,
                ResourceArns=resource_arns,
            )
    except (ClientError, BotoCoreError):
        return None

    results: dict[str, bool] = {}
    for entry in resp.get("EvaluationResults", []):
        action = entry.get("EvalActionName")
        decision = entry.get("EvalDecision")
        if isinstance(action, str):
            results[action] = decision == "allowed"
    return results


class AwsSpotPricingAdapter:
    """AWS boto3 implementation of SpotPricingPort for pricing and IAM readiness."""

    def _ec2(self, region: str) -> "EC2Client":
        return boto3.client("ec2", region_name=region)

    def _iam(self) -> "IAMClient":
        return boto3.client("iam")

    def get_latest_spot_prices(
        self,
        region: str,
        instance_types: tuple[str, ...],
    ) -> tuple[SpotPriceQuote, ...]:
        """Return the minimum current Linux/UNIX Spot price per requested instance type."""
        if not instance_types:
            return ()
        now = datetime.now(tz=UTC)
        lookback_start = now - timedelta(hours=1)
        try:
            resp = self._ec2(region).describe_spot_price_history(
                Filters=[
                    {"Name": "instance-type", "Values": list(instance_types)},
                    {"Name": "product-description", "Values": ["Linux/UNIX"]},
                ],
                StartTime=lookback_start,
                EndTime=now,
            )
        except (ClientError, BotoCoreError) as exc:
            msg = f"Failed to query Spot price history in {region}: {exc}"
            raise CloudInfraError(msg) from exc

        latest_per_az: dict[tuple[str, str], tuple[datetime, SpotPriceQuote]] = {}
        for item in resp.get("SpotPriceHistory", []):
            inst_type = item.get("InstanceType")
            az = item.get("AvailabilityZone")
            raw_price = item.get("SpotPrice")
            raw_ts = item.get("Timestamp")
            if not (
                isinstance(inst_type, str)
                and isinstance(az, str)
                and raw_price is not None
                and isinstance(raw_ts, datetime)
            ):
                continue
            try:
                price_val = float(raw_price)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(price_val) or price_val < 0.0:
                continue
            ts_utc = raw_ts if raw_ts.tzinfo is not None else raw_ts.replace(tzinfo=UTC)
            quote = SpotPriceQuote(
                instance_type=inst_type,
                availability_zone=az,
                spot_price_usd_per_hour=price_val,
                timestamp_iso=ts_utc.isoformat(),
            )
            az_key = (inst_type, az)
            existing_az = latest_per_az.get(az_key)
            if existing_az is None or ts_utc > existing_az[0]:
                latest_per_az[az_key] = (ts_utc, quote)

        best_by_type: dict[str, SpotPriceQuote] = {}
        for _ts, quote in latest_per_az.values():
            existing = best_by_type.get(quote.instance_type)
            if existing is None or quote.spot_price_usd_per_hour < existing.spot_price_usd_per_hour:
                best_by_type[quote.instance_type] = quote

        return tuple(best_by_type[t] for t in sorted(best_by_type))

    def get_spot_placement_scores(
        self,
        regions: tuple[str, ...],
        instance_types: tuple[str, ...],
    ) -> tuple[SpotPlacementScore, ...]:
        """Return the highest EC2 Spot placement score per requested region."""
        if not regions or not instance_types:
            return ()
        query_region = regions[0]
        try:
            resp = self._ec2(query_region).get_spot_placement_scores(
                InstanceTypes=list(instance_types),
                TargetCapacity=1,
                RegionNames=list(regions),
                SingleAvailabilityZone=True,
            )
        except (ClientError, BotoCoreError) as exc:
            msg = f"Failed to query Spot placement scores for {regions}: {exc}"
            raise CloudInfraError(msg) from exc

        best_by_region: dict[str, SpotPlacementScore] = {}
        for item in resp.get("SpotPlacementScores", []):
            reg = item.get("Region")
            raw_score = item.get("Score")
            az_id = item.get("AvailabilityZoneId")
            if not (isinstance(reg, str) and isinstance(raw_score, int) and 1 <= raw_score <= 10):
                continue
            cand = SpotPlacementScore(
                region=reg,
                availability_zone_id=az_id if isinstance(az_id, str) else None,
                score=raw_score,
            )
            existing = best_by_region.get(reg)
            if existing is None or cand.score > existing.score:
                best_by_region[reg] = cand

        return tuple(best_by_region[r] for r in regions if r in best_by_region)

    def verify_spot_iam_readiness(
        self,
        region: str,
        role_name: str,
        *,
        check_controller_role: bool = False,
        controller_role_name: str = DEFAULT_SKYPILOT_CONTROLLER_ROLE_NAME,
    ) -> SpotIamCheckResult:
        """Verify Spot worker instance profile exists and simulate iam:PassRole readiness."""
        del region
        iam = self._iam()
        instance_profile_exists = False
        role_arn: str | None = None
        notes: list[str] = []

        try:
            profile_resp = iam.get_instance_profile(InstanceProfileName=role_name)
            instance_profile_exists = bool(profile_resp.get("InstanceProfile", {}).get("Arn"))
            role_resp = iam.get_role(RoleName=role_name)
            raw_role_arn = role_resp.get("Role", {}).get("Arn")
            role_arn = raw_role_arn if isinstance(raw_role_arn, str) else None
        except ClientError as exc:
            code = str(exc.response.get("Error", {}).get("Code", ""))
            notes.append(f"Instance profile/role check returned {code or 'ClientError'}")
        except BotoCoreError as exc:
            notes.append(f"Instance profile/role check failed: {exc}")

        pass_role_allowed: bool | None = None
        run_instances_allowed: bool | None = None
        controller_pass_role_allowed: bool | None = None

        if role_arn is not None:
            try:
                caller_arn = str(boto3.client("sts").get_caller_identity().get("Arn", ""))
            except (ClientError, BotoCoreError):
                caller_arn = ""

            policy_source_arn: str | None = None
            if caller_arn and ":assumed-role/" in caller_arn:
                assumed_part = caller_arn.split(":assumed-role/", 1)[1]
                assumed_role_name = assumed_part.split("/", 1)[0]
                if assumed_role_name.startswith("AWSReservedSSO_"):
                    notes.append(
                        f"Caller uses AWS SSO reserved role {assumed_role_name!r}; "
                        "skipping caller simulate_principal_policy"
                    )
                elif assumed_role_name:
                    try:
                        caller_role_resp = iam.get_role(RoleName=assumed_role_name)
                        raw_caller_arn = caller_role_resp.get("Role", {}).get("Arn")
                        if isinstance(raw_caller_arn, str) and raw_caller_arn:
                            policy_source_arn = raw_caller_arn
                    except (ClientError, BotoCoreError) as exc:
                        notes.append(
                            f"Could not resolve underlying IAM role {assumed_role_name!r} "
                            f"for caller simulation: {exc}"
                        )
            elif caller_arn:
                policy_source_arn = caller_arn

            pass_role_ctx: list[ContextEntryTypeDef] = [
                {
                    "ContextKeyName": "iam:PassedToService",
                    "ContextKeyValues": ["ec2.amazonaws.com"],
                    "ContextKeyType": "string",
                }
            ]
            if policy_source_arn:
                pass_res = _simulate_policy_action(
                    iam,
                    policy_source_arn=policy_source_arn,
                    action_names=["iam:PassRole"],
                    resource_arns=[role_arn],
                    context_entries=pass_role_ctx,
                )
                if pass_res is not None:
                    pass_role_allowed = pass_res.get("iam:PassRole")
                run_res = _simulate_policy_action(
                    iam,
                    policy_source_arn=policy_source_arn,
                    action_names=["ec2:RunInstances"],
                    resource_arns=["*"],
                )
                if run_res is not None:
                    run_instances_allowed = run_res.get("ec2:RunInstances")

            if check_controller_role:
                try:
                    ctrl_resp = iam.get_role(RoleName=controller_role_name)
                    ctrl_arn = ctrl_resp.get("Role", {}).get("Arn")
                except (ClientError, BotoCoreError):
                    ctrl_arn = None
                    notes.append(f"Controller role {controller_role_name!r} not found")
                if isinstance(ctrl_arn, str) and ctrl_arn:
                    ctrl_res = _simulate_policy_action(
                        iam,
                        policy_source_arn=ctrl_arn,
                        action_names=["iam:PassRole"],
                        resource_arns=[role_arn],
                        context_entries=pass_role_ctx,
                    )
                    if ctrl_res is not None:
                        controller_pass_role_allowed = ctrl_res.get("iam:PassRole")
                        if controller_pass_role_allowed is False:
                            notes.append(
                                f"Controller role {controller_role_name!r} lacks iam:PassRole "
                                f"on {role_name!r}; attach spot_worker_passrole_policy_arn or "
                                "use skypilot_mode=ephemeral_cluster"
                            )

        detail = "; ".join(notes) if notes else "Spot IAM check completed"
        return SpotIamCheckResult(
            role_name=role_name,
            instance_profile_exists=instance_profile_exists,
            pass_role_allowed=pass_role_allowed,
            run_instances_allowed=run_instances_allowed,
            controller_pass_role_allowed=controller_pass_role_allowed,
            detail=detail,
        )
