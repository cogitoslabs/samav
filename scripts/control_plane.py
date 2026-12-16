"""Zero-manual-lookup CLI for SAMAV Terraform, DVC, EC2/SSM, and MLflow stack operations."""

import argparse
import json
import re
import secrets
import shlex
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from samav.cloud import (
    DEPLOY_STAGING_PREFIX,
    ControlPlaneCloudPort,
    DeployStagingUpload,
    InstanceRef,
    SsmCommandRequest,
)
from samav.config.schema import SamavEnv
from samav.errors import CloudInfraError, ConfigValidationError, SamavError

OutputFormat = Literal["text", "json"]
SubcommandName = Literal[
    "bootstrap",
    "apply",
    "sync-dvc",
    "start",
    "stop",
    "status",
    "deploy-stack",
    "tunnel",
]
CommandRunner = Callable[[tuple[str, ...], Path | None], subprocess.CompletedProcess[str]]

DEFAULT_REGION: Final[str] = "us-east-1"
DEFAULT_MLFLOW_PORT: Final[int] = 5000
REGION_PATTERN: Final[re.Pattern[str]] = re.compile(r"^[a-z]{2}-[a-z]+-[0-9]$")
INSTANCE_ID_PATTERN: Final[re.Pattern[str]] = re.compile(r"^i-[a-f0-9]{8,17}$")
BUCKET_PATTERN: Final[re.Pattern[str]] = re.compile(r"^[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]$")
KMS_ARN_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"^arn:aws:kms:[a-z]{2}-[a-z]+-[0-9]:[0-9]{12}:key/[A-Za-z0-9-]+$"
)
BUCKET_ARN_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"^arn:aws:s3:::[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]$"
)
DRY_RUN_PLACEHOLDER_INSTANCE_ID: Final[str] = "i-0000000000000000"
DRY_RUN_PLACEHOLDER_BUCKET: Final[str] = "samav-mlops-dry-run-placeholder"
DRY_RUN_PLACEHOLDER_TFSTATE_BUCKET: Final[str] = "samav-tfstate-dry-run-placeholder"
DRY_RUN_PLACEHOLDER_RAW_ARN: Final[str] = "arn:aws:s3:::samav-raw-shared-dry-run"
DRY_RUN_PLACEHOLDER_KMS_ARN: Final[str] = (
    "arn:aws:kms:us-east-1:000000000000:key/00000000-0000-0000-0000-000000000000"
)
STACK_UPLOAD_FILES: Final[tuple[str, ...]] = (
    "Dockerfile.mlflow",
    "docker-compose.yml",
    "backup_pg.sh",
)


class ControlPlaneActionResult(BaseModel):
    """Structured result emitted by control_plane.py subcommands."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    action: SubcommandName
    env: str
    dry_run: bool
    commands: tuple[tuple[str, ...], ...] = ()
    details: dict[str, str] = Field(default_factory=dict)


def _default_repo_root() -> Path:
    """Resolve the repository root relative to this script."""
    return Path(__file__).resolve().parents[1]


def _default_cloud_port() -> ControlPlaneCloudPort:
    """Lazily instantiate AwsControlPlaneAdapter so module import stays boto3-free."""
    from samav.cloud.aws_adapter import AwsControlPlaneAdapter

    return AwsControlPlaneAdapter()


def _run_subprocess(
    command: tuple[str, ...],
    cwd: Path | None,
    *,
    capture_output: bool,
) -> subprocess.CompletedProcess[str]:
    """Execute a subprocess command with optional capture and clean FileNotFound handling."""
    try:
        return subprocess.run(
            list(command),
            cwd=cwd,
            capture_output=capture_output,
            text=True,
            check=False,
        )
    except FileNotFoundError as exc:
        msg = f"Required executable {command[0]!r} not found on PATH"
        raise CloudInfraError(msg) from exc
    except OSError as exc:
        msg = f"Failed to run command {shlex.join(command)}: {exc}"
        raise CloudInfraError(msg) from exc


def _default_command_runner(
    command: tuple[str, ...],
    cwd: Path | None,
) -> subprocess.CompletedProcess[str]:
    """Execute a subprocess command with bounded capture."""
    return _run_subprocess(command, cwd, capture_output=True)


def _default_interactive_runner(
    command: tuple[str, ...],
    cwd: Path | None,
) -> subprocess.CompletedProcess[str]:
    """Execute an interactive foreground subprocess with inherited stdio."""
    return _run_subprocess(command, cwd, capture_output=False)


def _validate_region(region: str) -> str:
    """Validate an AWS region string."""
    if not REGION_PATTERN.fullmatch(region):
        msg = f"Invalid AWS region {region!r}: expected format like 'us-east-1'"
        raise ConfigValidationError(msg)
    return region


def _validate_instance_id(instance_id: str) -> str:
    """Validate an EC2 instance ID."""
    if not INSTANCE_ID_PATTERN.fullmatch(instance_id):
        msg = f"Invalid EC2 instance ID {instance_id!r}: expected format like 'i-0123456789abcdef0'"
        raise ConfigValidationError(msg)
    return instance_id


def _validate_bucket_name(bucket: str) -> str:
    """Validate an S3 bucket name."""
    if not BUCKET_PATTERN.fullmatch(bucket):
        msg = f"Invalid S3 bucket name {bucket!r}"
        raise ConfigValidationError(msg)
    return bucket


def _validate_kms_arn(kms_arn: str) -> str:
    """Validate an AWS KMS key ARN."""
    if not KMS_ARN_PATTERN.fullmatch(kms_arn):
        msg = f"Invalid KMS key ARN {kms_arn!r}"
        raise ConfigValidationError(msg)
    return kms_arn


def _validate_bucket_arn(bucket_arn: str) -> str:
    """Validate an S3 bucket ARN."""
    if not BUCKET_ARN_PATTERN.fullmatch(bucket_arn):
        msg = f"Invalid S3 bucket ARN {bucket_arn!r}"
        raise ConfigValidationError(msg)
    return bucket_arn


def _validate_env_name(raw_env: str) -> SamavEnv:
    """Validate target environment against dev, qa, prod."""
    if raw_env == "dev":
        return "dev"
    if raw_env == "qa":
        return "qa"
    if raw_env == "prod":
        return "prod"
    msg = f"Invalid environment {raw_env!r}: expected 'dev', 'qa', or 'prod'"
    raise ConfigValidationError(msg)


def _run_checked(
    command: tuple[str, ...],
    *,
    cwd: Path | None,
    runner: CommandRunner,
) -> subprocess.CompletedProcess[str]:
    """Run a CLI command and raise CloudInfraError if exit code is non-zero."""
    proc = runner(command, cwd)
    if proc.returncode != 0:
        stderr_text = (proc.stderr or "").strip()
        stdout_text = (proc.stdout or "").strip()
        detail = stderr_text or stdout_text or f"exit {proc.returncode}"
        msg = f"Command failed ({proc.returncode}): {shlex.join(command)} -> {detail[:400]}"
        raise CloudInfraError(msg)
    return proc


def parse_terraform_outputs_json(raw_json: str, *, stack_label: str) -> dict[str, str]:
    """Parse ``terraform output -json`` payload into a flat string map."""
    try:
        parsed: object = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        msg = f"Malformed Terraform output JSON from {stack_label}: {exc}"
        raise CloudInfraError(msg) from exc

    if not isinstance(parsed, dict):
        msg = f"Terraform output JSON from {stack_label} must be an object"
        raise CloudInfraError(msg)

    resolved: dict[str, str] = {}
    for key, entry in parsed.items():
        if not isinstance(key, str) or not isinstance(entry, Mapping):
            msg = f"Malformed Terraform output entry for {key!r} in {stack_label}"
            raise CloudInfraError(msg)
        if "value" not in entry:
            msg = f"Terraform output {key!r} in {stack_label} is missing 'value'"
            raise CloudInfraError(msg)
        value = entry["value"]
        if not isinstance(value, str) or not value.strip():
            msg = f"Terraform output {key!r} in {stack_label} must be a non-empty string"
            raise CloudInfraError(msg)
        resolved[key] = value.strip()
    return resolved


def read_terraform_outputs(
    stack_dir: Path,
    *,
    runner: CommandRunner,
    allow_empty_in_dry_run: bool,
) -> dict[str, str]:
    """Read Terraform outputs from stack_dir, validating JSON strictly if present."""
    if not stack_dir.is_dir():
        msg = f"Terraform stack directory does not exist: {stack_dir}"
        raise ConfigValidationError(msg)

    try:
        proc = runner(("terraform", f"-chdir={stack_dir}", "output", "-json"), None)
    except CloudInfraError:
        if allow_empty_in_dry_run:
            return {}
        raise
    if proc.returncode != 0:
        if allow_empty_in_dry_run:
            return {}
        detail = proc.stderr.strip() or proc.stdout.strip() or f"exit {proc.returncode}"
        msg = f"Failed to read Terraform outputs from {stack_dir}: {detail[:400]}"
        raise CloudInfraError(msg)

    stdout_text = proc.stdout.strip()
    if not stdout_text:
        if allow_empty_in_dry_run:
            return {}
        msg = f"Empty Terraform output JSON from {stack_dir}"
        raise CloudInfraError(msg)

    return parse_terraform_outputs_json(stdout_text, stack_label=str(stack_dir))


def _require_output(
    outputs: Mapping[str, str],
    key: str,
    *,
    stack_label: str,
    dry_run_fallback: str | None = None,
) -> str:
    """Return a required Terraform output value or raise CloudInfraError."""
    if key in outputs:
        return outputs[key]
    if dry_run_fallback is not None:
        return dry_run_fallback
    msg = f"Missing required Terraform output {key!r} in {stack_label}"
    raise CloudInfraError(msg)


def _build_remote_deploy_commands(
    *,
    env: SamavEnv,
    bucket: str,
    kms_key_arn: str,
    region: str,
) -> tuple[str, ...]:
    """Construct idempotent EC2 SSM shell commands to deploy MLflow + PostgreSQL + backup timer."""
    s3_prefix = f"s3://{bucket}/{DEPLOY_STAGING_PREFIX}/{env}"
    ssm_param = f"/samav/{env}/mlflow/postgres_password"

    backup_service = (
        "[Unit]\n"
        "Description=SAMAV MLflow PostgreSQL nightly backup to S3\n"
        "After=docker.service\n"
        "Requires=docker.service\n\n"
        "[Service]\n"
        "Type=oneshot\n"
        "ExecStart=/opt/samav/control-plane/backup_pg.sh\n"
    )
    backup_timer = (
        "[Unit]\n"
        "Description=Run SAMAV MLflow PostgreSQL backup daily at 02:00 UTC\n\n"
        "[Timer]\n"
        "OnCalendar=*-*-* 02:00:00 UTC\n"
        "Persistent=true\n\n"
        "[Install]\n"
        "WantedBy=timers.target\n"
    )

    script_lines = [
        "set -euo pipefail",
        "export PATH=/usr/local/bin:/usr/bin:/bin",
        "cloud-init status --wait >/dev/null 2>&1 || true",
        "if ! command -v docker >/dev/null 2>&1; then dnf install -y docker; fi",
        "systemctl enable --now docker",
        "mkdir -p /usr/local/lib/docker/cli-plugins /opt/samav/control-plane",
        (
            "if [ ! -x /usr/local/lib/docker/cli-plugins/docker-compose ]; then "
            'ARCH="$(uname -m)"; '
            '[ "$ARCH" = "aarch64" ] && CARCH="aarch64" || CARCH="x86_64"; '
            'curl -fsSL "https://github.com/docker/compose/releases/latest/download/'
            'docker-compose-linux-${CARCH}" '
            "-o /usr/local/lib/docker/cli-plugins/docker-compose; "
            "chmod 0755 /usr/local/lib/docker/cli-plugins/docker-compose; "
            "fi"
        ),
        (
            'BUILDX_VER="v0.39.1"; '
            "if [ ! -x /usr/local/lib/docker/cli-plugins/docker-buildx ] || "
            "! /usr/local/lib/docker/cli-plugins/docker-buildx version 2>/dev/null "
            '| grep -q "${BUILDX_VER}"; then '
            'ARCH="$(uname -m)"; '
            '[ "$ARCH" = "aarch64" ] && BARCH="arm64" || BARCH="amd64"; '
            'curl -fsSL "https://github.com/docker/buildx/releases/download/'
            '${BUILDX_VER}/buildx-${BUILDX_VER}.linux-${BARCH}" '
            "-o /usr/local/lib/docker/cli-plugins/docker-buildx; "
            "chmod 0755 /usr/local/lib/docker/cli-plugins/docker-buildx; "
            "fi"
        ),
        (
            f"aws s3 cp {shlex.quote(s3_prefix)}/Dockerfile.mlflow "
            "/opt/samav/control-plane/Dockerfile.mlflow "
            f"--region {shlex.quote(region)}"
        ),
        (
            f"aws s3 cp {shlex.quote(s3_prefix)}/docker-compose.yml "
            "/opt/samav/control-plane/docker-compose.yml "
            f"--region {shlex.quote(region)}"
        ),
        (
            f"aws s3 cp {shlex.quote(s3_prefix)}/backup_pg.sh "
            "/opt/samav/control-plane/backup_pg.sh "
            f"--region {shlex.quote(region)}"
        ),
        (
            "sed -i 's/\\r$//' "
            "/opt/samav/control-plane/Dockerfile.mlflow "
            "/opt/samav/control-plane/docker-compose.yml "
            "/opt/samav/control-plane/backup_pg.sh"
        ),
        "chmod 0700 /opt/samav/control-plane/backup_pg.sh",
        (
            f'PG_PW="$(aws ssm get-parameter --name {shlex.quote(ssm_param)} '
            "--with-decryption --query Parameter.Value --output text "
            f'--region {shlex.quote(region)})"'
        ),
        "umask 077",
        "cat > /opt/samav/control-plane/.env <<EOF",
        "POSTGRES_DB=mlflow",
        "POSTGRES_USER=mlflow",
        "POSTGRES_PASSWORD=${PG_PW}",
        f"MLFLOW_PORT={DEFAULT_MLFLOW_PORT}",
        f"MLOPS_S3_BUCKET={bucket}",
        f"KMS_KEY_ARN={kms_key_arn}",
        f"AWS_REGION={region}",
        "EOF",
        "chmod 0600 /opt/samav/control-plane/.env",
        "cd /opt/samav/control-plane && docker compose up -d --build",
        "cat > /etc/systemd/system/samav-pg-backup.service <<'EOF'",
        backup_service.rstrip("\n"),
        "EOF",
        "cat > /etc/systemd/system/samav-pg-backup.timer <<'EOF'",
        backup_timer.rstrip("\n"),
        "EOF",
        "systemctl daemon-reload",
        "systemctl enable --now samav-pg-backup.timer",
    ]
    return tuple(script_lines)


def _handle_bootstrap(
    *,
    repo_root: Path,
    region: str,
    dry_run: bool,
    runner: CommandRunner,
) -> ControlPlaneActionResult:
    _validate_region(region)
    bootstrap_dir = repo_root / "infra" / "bootstrap"
    if not bootstrap_dir.is_dir():
        msg = f"Bootstrap Terraform directory not found: {bootstrap_dir}"
        raise ConfigValidationError(msg)

    cmds: tuple[tuple[str, ...], ...] = (
        ("terraform", f"-chdir={bootstrap_dir}", "init", "-input=false"),
        (
            "terraform",
            f"-chdir={bootstrap_dir}",
            "apply",
            "-input=false",
            "-auto-approve",
            f"-var=aws_region={region}",
        ),
    )
    if not dry_run:
        for cmd in cmds:
            _run_checked(cmd, cwd=repo_root, runner=runner)

    return ControlPlaneActionResult(
        action="bootstrap",
        env="shared",
        dry_run=dry_run,
        commands=cmds,
        details={"aws_region": region},
    )


def _handle_apply(
    *,
    repo_root: Path,
    env: SamavEnv,
    confirm_non_dev: bool,
    region_override: str | None,
    tfstate_bucket_override: str | None,
    shared_raw_bucket_arn_override: str | None,
    bootstrap_kms_key_arn_override: str | None,
    dry_run: bool,
    runner: CommandRunner,
) -> ControlPlaneActionResult:
    if env != "dev" and not confirm_non_dev:
        msg = (
            f"Refusing to apply {env!r} in Phase 1 without --confirm-non-dev. "
            "Only 'dev' is provisioned by default."
        )
        raise ConfigValidationError(msg)

    if region_override is not None:
        _validate_region(region_override)
    if tfstate_bucket_override is not None:
        _validate_bucket_name(tfstate_bucket_override)
    if shared_raw_bucket_arn_override is not None:
        _validate_bucket_arn(shared_raw_bucket_arn_override)
    if bootstrap_kms_key_arn_override is not None:
        _validate_kms_arn(bootstrap_kms_key_arn_override)

    bootstrap_dir = repo_root / "infra" / "bootstrap"
    env_dir = repo_root / "infra" / "envs" / env
    if not env_dir.is_dir():
        msg = f"Environment Terraform directory not found: {env_dir}"
        raise ConfigValidationError(msg)

    needs_bootstrap_outputs = any(
        val is None
        for val in (
            region_override,
            tfstate_bucket_override,
            shared_raw_bucket_arn_override,
            bootstrap_kms_key_arn_override,
        )
    )
    bootstrap_outputs = (
        read_terraform_outputs(bootstrap_dir, runner=runner, allow_empty_in_dry_run=dry_run)
        if needs_bootstrap_outputs
        else {}
    )

    region = region_override or _require_output(
        bootstrap_outputs,
        "aws_region",
        stack_label="infra/bootstrap",
        dry_run_fallback=DEFAULT_REGION if dry_run else None,
    )
    tfstate_bucket = tfstate_bucket_override or _require_output(
        bootstrap_outputs,
        "tfstate_bucket_name",
        stack_label="infra/bootstrap",
        dry_run_fallback=DRY_RUN_PLACEHOLDER_TFSTATE_BUCKET if dry_run else None,
    )
    shared_raw_arn = shared_raw_bucket_arn_override or _require_output(
        bootstrap_outputs,
        "shared_raw_bucket_arn",
        stack_label="infra/bootstrap",
        dry_run_fallback=DRY_RUN_PLACEHOLDER_RAW_ARN if dry_run else None,
    )
    bootstrap_kms_arn = bootstrap_kms_key_arn_override or _require_output(
        bootstrap_outputs,
        "bootstrap_kms_key_arn",
        stack_label="infra/bootstrap",
        dry_run_fallback=DRY_RUN_PLACEHOLDER_KMS_ARN if dry_run else None,
    )

    _validate_region(region)
    _validate_bucket_name(tfstate_bucket)
    _validate_bucket_arn(shared_raw_arn)
    _validate_kms_arn(bootstrap_kms_arn)

    cmds: tuple[tuple[str, ...], ...] = (
        (
            "terraform",
            f"-chdir={env_dir}",
            "init",
            "-input=false",
            "-reconfigure",
            f"-backend-config=bucket={tfstate_bucket}",
            f"-backend-config=region={region}",
            f"-backend-config=kms_key_id={bootstrap_kms_arn}",
        ),
        (
            "terraform",
            f"-chdir={env_dir}",
            "apply",
            "-input=false",
            "-auto-approve",
            f"-var=aws_region={region}",
            f"-var=shared_raw_bucket_arn={shared_raw_arn}",
            f"-var=bootstrap_kms_key_arn={bootstrap_kms_arn}",
        ),
    )
    if not dry_run:
        for cmd in cmds:
            _run_checked(cmd, cwd=repo_root, runner=runner)

    return ControlPlaneActionResult(
        action="apply",
        env=env,
        dry_run=dry_run,
        commands=cmds,
        details={
            "aws_region": region,
            "tfstate_bucket_name": tfstate_bucket,
            "shared_raw_bucket_arn": shared_raw_arn,
            "bootstrap_kms_key_arn": bootstrap_kms_arn,
        },
    )


def _handle_sync_dvc(
    *,
    repo_root: Path,
    env: SamavEnv,
    bucket_override: str | None,
    kms_key_arn_override: str | None,
    region_override: str | None,
    dry_run: bool,
    runner: CommandRunner,
) -> ControlPlaneActionResult:
    if bucket_override is not None:
        _validate_bucket_name(bucket_override)
    if kms_key_arn_override is not None:
        _validate_kms_arn(kms_key_arn_override)
    if region_override is not None:
        _validate_region(region_override)

    env_dir = repo_root / "infra" / "envs" / env
    needs_outputs = any(
        val is None for val in (bucket_override, kms_key_arn_override, region_override)
    )
    env_outputs = (
        read_terraform_outputs(env_dir, runner=runner, allow_empty_in_dry_run=dry_run)
        if needs_outputs
        else {}
    )

    bucket = bucket_override or _require_output(
        env_outputs,
        "mlops_bucket_name",
        stack_label=f"infra/envs/{env}",
        dry_run_fallback=DRY_RUN_PLACEHOLDER_BUCKET if dry_run else None,
    )
    kms_key_arn = kms_key_arn_override or _require_output(
        env_outputs,
        "kms_key_arn",
        stack_label=f"infra/envs/{env}",
        dry_run_fallback=DRY_RUN_PLACEHOLDER_KMS_ARN if dry_run else None,
    )
    region = region_override or _require_output(
        env_outputs,
        "aws_region",
        stack_label=f"infra/envs/{env}",
        dry_run_fallback=DEFAULT_REGION if dry_run else None,
    )

    _validate_bucket_name(bucket)
    _validate_kms_arn(kms_key_arn)
    _validate_region(region)

    remote_url = f"s3://{bucket}/dvc-cache"
    dvc_prefix = ("uv", "run", "--frozen", "--group", "mlops", "dvc")
    cmds: tuple[tuple[str, ...], ...] = (
        (*dvc_prefix, "remote", "modify", "--local", env, "url", remote_url),
        (*dvc_prefix, "remote", "modify", "--local", env, "sse", "aws:kms"),
        (*dvc_prefix, "remote", "modify", "--local", env, "sse_kms_key_id", kms_key_arn),
        (*dvc_prefix, "remote", "modify", "--local", env, "region", region),
        (*dvc_prefix, "remote", "default", "--local", env),
    )
    if not dry_run:
        for cmd in cmds:
            _run_checked(cmd, cwd=repo_root, runner=runner)

    return ControlPlaneActionResult(
        action="sync-dvc",
        env=env,
        dry_run=dry_run,
        commands=cmds,
        details={
            "remote": env,
            "url": remote_url,
            "kms_key_arn": kms_key_arn,
            "aws_region": region,
        },
    )


def _resolve_instance_ref(
    *,
    repo_root: Path,
    env: SamavEnv,
    instance_id_override: str | None,
    region_override: str | None,
    dry_run: bool,
    runner: CommandRunner,
) -> InstanceRef:
    """Resolve and strictly validate EC2 InstanceRef from overrides or Terraform outputs."""
    if instance_id_override is not None:
        _validate_instance_id(instance_id_override)
    if region_override is not None:
        _validate_region(region_override)
    if instance_id_override is not None and region_override is not None:
        return InstanceRef(instance_id=instance_id_override, region=region_override)

    env_dir = repo_root / "infra" / "envs" / env
    env_outputs = read_terraform_outputs(env_dir, runner=runner, allow_empty_in_dry_run=dry_run)

    instance_id = instance_id_override or _require_output(
        env_outputs,
        "ec2_instance_id",
        stack_label=f"infra/envs/{env}",
        dry_run_fallback=DRY_RUN_PLACEHOLDER_INSTANCE_ID if dry_run else None,
    )
    region = region_override or _require_output(
        env_outputs,
        "aws_region",
        stack_label=f"infra/envs/{env}",
        dry_run_fallback=DEFAULT_REGION if dry_run else None,
    )
    try:
        return InstanceRef(instance_id=instance_id, region=region)
    except ValidationError as exc:
        msg = f"Invalid resolved EC2 instance reference: {exc}"
        raise ConfigValidationError(msg) from exc


def _handle_instance_lifecycle(
    *,
    action: Literal["start", "stop", "status"],
    repo_root: Path,
    env: SamavEnv,
    instance_id_override: str | None,
    region_override: str | None,
    dry_run: bool,
    runner: CommandRunner,
    cloud_port: ControlPlaneCloudPort | None,
) -> ControlPlaneActionResult:
    ref = _resolve_instance_ref(
        repo_root=repo_root,
        env=env,
        instance_id_override=instance_id_override,
        region_override=region_override,
        dry_run=dry_run,
        runner=runner,
    )
    if dry_run:
        return ControlPlaneActionResult(
            action=action,
            env=env,
            dry_run=True,
            details={
                "instance_id": ref.instance_id,
                "aws_region": ref.region,
                "state": "dry-run",
            },
        )

    active_cloud = cloud_port if cloud_port is not None else _default_cloud_port()
    if action == "start":
        status = active_cloud.start_instance(ref)
    elif action == "stop":
        status = active_cloud.stop_instance(ref)
    else:
        status = active_cloud.get_instance_status(ref)

    return ControlPlaneActionResult(
        action=action,
        env=env,
        dry_run=False,
        details={
            "instance_id": status.instance_id,
            "aws_region": status.region,
            "state": status.state,
        },
    )


def _handle_deploy_stack(
    *,
    repo_root: Path,
    env: SamavEnv,
    instance_id_override: str | None,
    bucket_override: str | None,
    kms_key_arn_override: str | None,
    region_override: str | None,
    dry_run: bool,
    runner: CommandRunner,
    cloud_port: ControlPlaneCloudPort | None,
) -> ControlPlaneActionResult:
    if instance_id_override is not None:
        _validate_instance_id(instance_id_override)
    if bucket_override is not None:
        _validate_bucket_name(bucket_override)
    if kms_key_arn_override is not None:
        _validate_kms_arn(kms_key_arn_override)
    if region_override is not None:
        _validate_region(region_override)

    control_plane_dir = repo_root / "infra" / "control-plane"
    for filename in STACK_UPLOAD_FILES:
        file_path = control_plane_dir / filename
        if not file_path.is_file():
            msg = f"Required control-plane deployment file missing: {file_path}"
            raise ConfigValidationError(msg)

    env_dir = repo_root / "infra" / "envs" / env
    needs_outputs = any(
        val is None
        for val in (instance_id_override, bucket_override, kms_key_arn_override, region_override)
    )
    env_outputs = (
        read_terraform_outputs(env_dir, runner=runner, allow_empty_in_dry_run=dry_run)
        if needs_outputs
        else {}
    )

    instance_id = instance_id_override or _require_output(
        env_outputs,
        "ec2_instance_id",
        stack_label=f"infra/envs/{env}",
        dry_run_fallback=DRY_RUN_PLACEHOLDER_INSTANCE_ID if dry_run else None,
    )
    bucket = bucket_override or _require_output(
        env_outputs,
        "mlops_bucket_name",
        stack_label=f"infra/envs/{env}",
        dry_run_fallback=DRY_RUN_PLACEHOLDER_BUCKET if dry_run else None,
    )
    kms_key_arn = kms_key_arn_override or _require_output(
        env_outputs,
        "kms_key_arn",
        stack_label=f"infra/envs/{env}",
        dry_run_fallback=DRY_RUN_PLACEHOLDER_KMS_ARN if dry_run else None,
    )
    region = region_override or _require_output(
        env_outputs,
        "aws_region",
        stack_label=f"infra/envs/{env}",
        dry_run_fallback=DEFAULT_REGION if dry_run else None,
    )

    _validate_bucket_name(bucket)
    _validate_kms_arn(kms_key_arn)
    try:
        ref = InstanceRef(instance_id=instance_id, region=region)
    except ValidationError as exc:
        msg = f"Invalid EC2 instance reference: {exc}"
        raise ConfigValidationError(msg) from exc

    ssm_param_name = f"/samav/{env}/mlflow/postgres_password"
    remote_commands = _build_remote_deploy_commands(
        env=env,
        bucket=bucket,
        kms_key_arn=kms_key_arn,
        region=region,
    )

    if dry_run:
        return ControlPlaneActionResult(
            action="deploy-stack",
            env=env,
            dry_run=True,
            details={
                "instance_id": ref.instance_id,
                "aws_region": ref.region,
                "bucket": bucket,
                "kms_key_arn": kms_key_arn,
                "ssm_param_name": ssm_param_name,
                "remote_command_count": str(len(remote_commands)),
            },
        )

    active_cloud = cloud_port if cloud_port is not None else _default_cloud_port()
    instance_status = active_cloud.get_instance_status(ref)
    if instance_status.state != "running":
        msg = (
            f"Control-plane EC2 instance {ref.instance_id} is {instance_status.state!r}; "
            f"run 'uv run python scripts/control_plane.py start --env {env}' first."
        )
        raise CloudInfraError(msg)

    created_secret = active_cloud.ensure_ssm_secure_string(
        region=ref.region,
        name=ssm_param_name,
        kms_key_arn=kms_key_arn,
        value=secrets.token_hex(32),
    )

    for filename in STACK_UPLOAD_FILES:
        active_cloud.upload_staging_object(
            DeployStagingUpload(
                bucket=bucket,
                key=f"{DEPLOY_STAGING_PREFIX}/{env}/{filename}",
                kms_key_arn=kms_key_arn,
                local_path=control_plane_dir / filename,
                region=ref.region,
            )
        )

    ssm_result = active_cloud.run_ssm_shell_command(
        SsmCommandRequest(instance=ref, commands=remote_commands)
    )

    return ControlPlaneActionResult(
        action="deploy-stack",
        env=env,
        dry_run=False,
        details={
            "instance_id": ref.instance_id,
            "aws_region": ref.region,
            "bucket": bucket,
            "ssm_param_name": ssm_param_name,
            "ssm_param_created": "true" if created_secret else "false",
            "ssm_command_id": ssm_result.command_id,
            "ssm_status": ssm_result.status,
        },
    )


def _handle_tunnel(
    *,
    repo_root: Path,
    env: SamavEnv,
    instance_id_override: str | None,
    region_override: str | None,
    local_port: int,
    dry_run: bool,
    runner: CommandRunner,
    cloud_port: ControlPlaneCloudPort | None,
) -> ControlPlaneActionResult:
    if isinstance(local_port, bool) or local_port < 1 or local_port > 65535:
        msg = f"Invalid --local-port {local_port!r}: expected integer in [1, 65535]"
        raise ConfigValidationError(msg)

    ref = _resolve_instance_ref(
        repo_root=repo_root,
        env=env,
        instance_id_override=instance_id_override,
        region_override=region_override,
        dry_run=dry_run,
        runner=runner,
    )
    tunnel_params = json.dumps(
        {
            "portNumber": [str(DEFAULT_MLFLOW_PORT)],
            "localPortNumber": [str(local_port)],
        },
        separators=(",", ":"),
    )
    tunnel_cmd: tuple[str, ...] = (
        "aws",
        "ssm",
        "start-session",
        "--target",
        ref.instance_id,
        "--region",
        ref.region,
        "--document-name",
        "AWS-StartPortForwardingSession",
        "--parameters",
        tunnel_params,
    )

    if dry_run:
        return ControlPlaneActionResult(
            action="tunnel",
            env=env,
            dry_run=True,
            commands=(tunnel_cmd,),
            details={
                "instance_id": ref.instance_id,
                "aws_region": ref.region,
                "local_port": str(local_port),
            },
        )

    active_cloud = cloud_port if cloud_port is not None else _default_cloud_port()
    instance_status = active_cloud.get_instance_status(ref)
    if instance_status.state != "running":
        msg = (
            f"Control-plane EC2 instance {ref.instance_id} is {instance_status.state!r}; "
            f"run 'uv run python scripts/control_plane.py start --env {env}' first."
        )
        raise CloudInfraError(msg)

    tunnel_runner = _default_interactive_runner if runner is _default_command_runner else runner
    _run_checked(tunnel_cmd, cwd=repo_root, runner=tunnel_runner)
    return ControlPlaneActionResult(
        action="tunnel",
        env=env,
        dry_run=False,
        commands=(tunnel_cmd,),
        details={
            "instance_id": ref.instance_id,
            "aws_region": ref.region,
            "local_port": str(local_port),
        },
    )


def format_control_plane_result(
    result: ControlPlaneActionResult,
    output_format: OutputFormat,
) -> str:
    """Format ControlPlaneActionResult deterministically for text or JSON stdout."""
    if output_format == "json":
        return result.model_dump_json()

    lines = [
        f"action={result.action}",
        f"env={result.env}",
        f"dry_run={'true' if result.dry_run else 'false'}",
    ]
    for key in sorted(result.details):
        lines.append(f"{key}={result.details[key]}")
    for idx, cmd in enumerate(result.commands, start=1):
        lines.append(f"command_{idx}={shlex.join(cmd)}")
    return "\n".join(lines)


def _add_common_flags(parser: argparse.ArgumentParser) -> None:
    """Attach common formatting and dry-run flags to a subparser."""
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate inputs and print planned operations without mutating AWS or local state.",
    )
    parser.add_argument(
        "--format",
        choices=("text", "json"),
        default="text",
        dest="output_format",
        help="Output format for command summary (default: text).",
    )


def _build_parser() -> argparse.ArgumentParser:
    """Construct the CLI parser with all control-plane lifecycle subcommands."""
    parser = argparse.ArgumentParser(
        prog="control_plane.py",
        description="Zero-manual-lookup SAMAV control-plane provisioning and operations CLI.",
    )
    subparsers = parser.add_subparsers(dest="subcommand", required=True)

    p_boot = subparsers.add_parser("bootstrap", help="Provision one-time S3 state and raw buckets.")
    p_boot.add_argument("--region", type=str, default=DEFAULT_REGION)
    _add_common_flags(p_boot)

    p_apply = subparsers.add_parser("apply", help="Apply an isolated Terraform environment stack.")
    p_apply.add_argument("--env", type=str, default="dev")
    p_apply.add_argument("--confirm-non-dev", action="store_true")
    p_apply.add_argument("--region", type=str, default=None)
    p_apply.add_argument("--tfstate-bucket", type=str, default=None)
    p_apply.add_argument("--shared-raw-bucket-arn", type=str, default=None)
    p_apply.add_argument("--bootstrap-kms-key-arn", type=str, default=None)
    _add_common_flags(p_apply)

    p_dvc = subparsers.add_parser("sync-dvc", help="Configure local DVC remote from Terraform.")
    p_dvc.add_argument("--env", type=str, default="dev")
    p_dvc.add_argument("--bucket", type=str, default=None)
    p_dvc.add_argument("--kms-key-arn", type=str, default=None)
    p_dvc.add_argument("--region", type=str, default=None)
    _add_common_flags(p_dvc)

    for lifecycle_cmd in ("start", "stop", "status"):
        p_lc = subparsers.add_parser(
            lifecycle_cmd,
            help=f"{lifecycle_cmd.title()} control-plane EC2.",
        )
        p_lc.add_argument("--env", type=str, default="dev")
        p_lc.add_argument("--instance-id", type=str, default=None)
        p_lc.add_argument("--region", type=str, default=None)
        _add_common_flags(p_lc)

    p_deploy = subparsers.add_parser(
        "deploy-stack",
        help="Deploy MLflow + PostgreSQL stack and nightly backup timer via SSM.",
    )
    p_deploy.add_argument("--env", type=str, default="dev")
    p_deploy.add_argument("--instance-id", type=str, default=None)
    p_deploy.add_argument("--bucket", type=str, default=None)
    p_deploy.add_argument("--kms-key-arn", type=str, default=None)
    p_deploy.add_argument("--region", type=str, default=None)
    _add_common_flags(p_deploy)

    p_tunnel = subparsers.add_parser("tunnel", help="Open an AWS SSM port-forwarding tunnel.")
    p_tunnel.add_argument("--env", type=str, default="dev")
    p_tunnel.add_argument("--instance-id", type=str, default=None)
    p_tunnel.add_argument("--region", type=str, default=None)
    p_tunnel.add_argument("--local-port", type=int, default=DEFAULT_MLFLOW_PORT)
    _add_common_flags(p_tunnel)

    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    repo_root: Path | None = None,
    cloud_port: ControlPlaneCloudPort | None = None,
    runner: CommandRunner | None = None,
) -> int:
    """Execute control_plane.py CLI and return an integer process exit code."""
    parser = _build_parser()
    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
    except SystemExit as exc:
        return exc.code if isinstance(exc.code, int) else 2

    active_root = repo_root if repo_root is not None else _default_repo_root()
    active_runner = runner if runner is not None else _default_command_runner
    output_format: OutputFormat = "json" if args.output_format == "json" else "text"
    dry_run = bool(args.dry_run)

    try:
        subcommand = str(args.subcommand)
        if subcommand == "bootstrap":
            result = _handle_bootstrap(
                repo_root=active_root,
                region=str(args.region),
                dry_run=dry_run,
                runner=active_runner,
            )
        else:
            env = _validate_env_name(str(args.env))
            if subcommand == "apply":
                result = _handle_apply(
                    repo_root=active_root,
                    env=env,
                    confirm_non_dev=bool(args.confirm_non_dev),
                    region_override=args.region,
                    tfstate_bucket_override=args.tfstate_bucket,
                    shared_raw_bucket_arn_override=args.shared_raw_bucket_arn,
                    bootstrap_kms_key_arn_override=args.bootstrap_kms_key_arn,
                    dry_run=dry_run,
                    runner=active_runner,
                )
            elif subcommand == "sync-dvc":
                result = _handle_sync_dvc(
                    repo_root=active_root,
                    env=env,
                    bucket_override=args.bucket,
                    kms_key_arn_override=args.kms_key_arn,
                    region_override=args.region,
                    dry_run=dry_run,
                    runner=active_runner,
                )
            else:
                if subcommand in ("start", "stop", "status"):
                    lc_action: Literal["start", "stop", "status"] = (
                        "start"
                        if subcommand == "start"
                        else ("stop" if subcommand == "stop" else "status")
                    )
                    result = _handle_instance_lifecycle(
                        action=lc_action,
                        repo_root=active_root,
                        env=env,
                        instance_id_override=args.instance_id,
                        region_override=args.region,
                        dry_run=dry_run,
                        runner=active_runner,
                        cloud_port=cloud_port,
                    )
                elif subcommand == "deploy-stack":
                    result = _handle_deploy_stack(
                        repo_root=active_root,
                        env=env,
                        instance_id_override=args.instance_id,
                        bucket_override=args.bucket,
                        kms_key_arn_override=args.kms_key_arn,
                        region_override=args.region,
                        dry_run=dry_run,
                        runner=active_runner,
                        cloud_port=cloud_port,
                    )
                elif subcommand == "tunnel":
                    result = _handle_tunnel(
                        repo_root=active_root,
                        env=env,
                        instance_id_override=args.instance_id,
                        region_override=args.region,
                        local_port=int(args.local_port),
                        dry_run=dry_run,
                        runner=active_runner,
                        cloud_port=cloud_port,
                    )
                else:
                    msg = f"Unsupported subcommand: {subcommand!r}"
                    raise ConfigValidationError(msg)
    except (ValidationError, ConfigValidationError) as exc:
        print(f"Validation error: {exc}", file=sys.stderr)
        return 2
    except (SamavError, OSError) as exc:
        print(f"Operational error: {exc}", file=sys.stderr)
        return 1

    print(format_control_plane_result(result, output_format))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
