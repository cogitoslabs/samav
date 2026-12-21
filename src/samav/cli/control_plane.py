"""Typer + Rich CLI subcommands for SAMAV control-plane operations."""

import shlex
from collections.abc import Callable
from typing import Annotated

import typer
from pydantic import ValidationError
from rich.console import Console
from rich.table import Table

from samav.cloud.control_plane import (
    DEFAULT_MLFLOW_PORT,
    DEFAULT_REGION,
    ControlPlaneActionResult,
    OutputFormat,
    default_repo_root,
    handle_apply,
    handle_bootstrap,
    handle_deploy_stack,
    handle_instance_lifecycle,
    handle_sync_dvc,
    handle_tunnel,
    validate_env_name,
)
from samav.errors import ConfigValidationError, SamavError

control_plane_app = typer.Typer(
    name="control-plane",
    help="Zero-manual-lookup SAMAV Terraform, DVC, EC2/SSM, and MLflow operations.",
    no_args_is_help=True,
)

_console = Console()
_err_console = Console(stderr=True)

_EnvOption = Annotated[
    str,
    typer.Option("--env", help="Target environment: dev, qa, or prod."),
]
_RegionOption = Annotated[
    str | None,
    typer.Option("--region", help="Override AWS region."),
]
_InstanceIdOption = Annotated[
    str | None,
    typer.Option("--instance-id", help="Override EC2 instance ID."),
]
_BucketOption = Annotated[
    str | None,
    typer.Option("--bucket", help="Override MLOps S3 bucket name."),
]
_KmsKeyArnOption = Annotated[
    str | None,
    typer.Option("--kms-key-arn", help="Override KMS key ARN."),
]
_DryRunOption = Annotated[
    bool,
    typer.Option(
        "--dry-run",
        help="Validate inputs and print planned operations without mutating AWS or local state.",
    ),
]
_FormatOption = Annotated[
    OutputFormat,
    typer.Option("--format", help="Output format: text or json."),
]


def _render_result(result: ControlPlaneActionResult, output_format: OutputFormat) -> None:
    if output_format == "json":
        typer.echo(result.model_dump_json())
        return

    mode_label = "[yellow]DRY-RUN[/yellow]" if result.dry_run else "[bold green]OK[/bold green]"
    table = Table(title=f"Control Plane: {result.action} ({result.env})")
    table.add_column("Field", style="cyan")
    table.add_column("Value")
    table.add_row("Action", result.action)
    table.add_row("Environment", result.env)
    table.add_row("Mode", mode_label)
    for key in sorted(result.details):
        table.add_row(key, result.details[key])
    _console.print(table)

    if result.commands:
        cmd_table = Table(title="Commands")
        cmd_table.add_column("#", style="dim", width=4)
        cmd_table.add_column("Command")
        for idx, cmd in enumerate(result.commands, start=1):
            cmd_table.add_row(str(idx), shlex.join(cmd))
        _console.print(cmd_table)


def _execute(
    fn: Callable[[], ControlPlaneActionResult],
    output_format: OutputFormat,
) -> None:
    try:
        result = fn()
    except (ValidationError, ConfigValidationError) as exc:
        _err_console.print(f"[red]Validation error:[/red] {exc}")
        raise typer.Exit(code=2) from None
    except (SamavError, OSError) as exc:
        _err_console.print(f"[red]Operational error:[/red] {exc}")
        raise typer.Exit(code=1) from None

    _render_result(result, output_format)


@control_plane_app.command("bootstrap")
def bootstrap_cmd(
    region: Annotated[
        str,
        typer.Option("--region", help="AWS region for bootstrap stack."),
    ] = DEFAULT_REGION,
    dry_run: _DryRunOption = False,
    output_format: _FormatOption = "text",
) -> None:
    """Provision one-time S3 state and raw buckets."""
    _execute(
        lambda: handle_bootstrap(
            repo_root=default_repo_root(),
            region=region,
            dry_run=dry_run,
        ),
        output_format,
    )


@control_plane_app.command("apply")
def apply_cmd(
    env: _EnvOption = "dev",
    confirm_non_dev: Annotated[
        bool,
        typer.Option(
            "--confirm-non-dev",
            help="Allow applying qa/prod stacks in Phase 1.",
        ),
    ] = False,
    region: _RegionOption = None,
    tfstate_bucket: Annotated[
        str | None,
        typer.Option("--tfstate-bucket", help="Override Terraform state S3 bucket name."),
    ] = None,
    shared_raw_bucket_arn: Annotated[
        str | None,
        typer.Option("--shared-raw-bucket-arn", help="Override shared raw S3 bucket ARN."),
    ] = None,
    bootstrap_kms_key_arn: Annotated[
        str | None,
        typer.Option("--bootstrap-kms-key-arn", help="Override bootstrap KMS key ARN."),
    ] = None,
    dry_run: _DryRunOption = False,
    output_format: _FormatOption = "text",
) -> None:
    """Apply an isolated Terraform environment stack."""
    _execute(
        lambda: handle_apply(
            repo_root=default_repo_root(),
            env=validate_env_name(env),
            confirm_non_dev=confirm_non_dev,
            region_override=region,
            tfstate_bucket_override=tfstate_bucket,
            shared_raw_bucket_arn_override=shared_raw_bucket_arn,
            bootstrap_kms_key_arn_override=bootstrap_kms_key_arn,
            dry_run=dry_run,
        ),
        output_format,
    )


@control_plane_app.command("sync-dvc")
def sync_dvc_cmd(
    env: _EnvOption = "dev",
    bucket: _BucketOption = None,
    kms_key_arn: _KmsKeyArnOption = None,
    region: _RegionOption = None,
    dry_run: _DryRunOption = False,
    output_format: _FormatOption = "text",
) -> None:
    """Configure local DVC remote from Terraform outputs."""
    _execute(
        lambda: handle_sync_dvc(
            repo_root=default_repo_root(),
            env=validate_env_name(env),
            bucket_override=bucket,
            kms_key_arn_override=kms_key_arn,
            region_override=region,
            dry_run=dry_run,
        ),
        output_format,
    )


@control_plane_app.command("start")
def start_cmd(
    env: _EnvOption = "dev",
    instance_id: _InstanceIdOption = None,
    region: _RegionOption = None,
    dry_run: _DryRunOption = False,
    output_format: _FormatOption = "text",
) -> None:
    """Start control-plane EC2 instance."""
    _execute(
        lambda: handle_instance_lifecycle(
            action="start",
            repo_root=default_repo_root(),
            env=validate_env_name(env),
            instance_id_override=instance_id,
            region_override=region,
            dry_run=dry_run,
        ),
        output_format,
    )


@control_plane_app.command("stop")
def stop_cmd(
    env: _EnvOption = "dev",
    instance_id: _InstanceIdOption = None,
    region: _RegionOption = None,
    dry_run: _DryRunOption = False,
    output_format: _FormatOption = "text",
) -> None:
    """Stop control-plane EC2 instance."""
    _execute(
        lambda: handle_instance_lifecycle(
            action="stop",
            repo_root=default_repo_root(),
            env=validate_env_name(env),
            instance_id_override=instance_id,
            region_override=region,
            dry_run=dry_run,
        ),
        output_format,
    )


@control_plane_app.command("status")
def status_cmd(
    env: _EnvOption = "dev",
    instance_id: _InstanceIdOption = None,
    region: _RegionOption = None,
    dry_run: _DryRunOption = False,
    output_format: _FormatOption = "text",
) -> None:
    """Check control-plane EC2 instance status."""
    _execute(
        lambda: handle_instance_lifecycle(
            action="status",
            repo_root=default_repo_root(),
            env=validate_env_name(env),
            instance_id_override=instance_id,
            region_override=region,
            dry_run=dry_run,
        ),
        output_format,
    )


@control_plane_app.command("deploy-stack")
def deploy_stack_cmd(
    env: _EnvOption = "dev",
    instance_id: _InstanceIdOption = None,
    bucket: _BucketOption = None,
    kms_key_arn: _KmsKeyArnOption = None,
    region: _RegionOption = None,
    dry_run: _DryRunOption = False,
    output_format: _FormatOption = "text",
) -> None:
    """Deploy MLflow + PostgreSQL stack and nightly backup timer via SSM."""
    _execute(
        lambda: handle_deploy_stack(
            repo_root=default_repo_root(),
            env=validate_env_name(env),
            instance_id_override=instance_id,
            bucket_override=bucket,
            kms_key_arn_override=kms_key_arn,
            region_override=region,
            dry_run=dry_run,
        ),
        output_format,
    )


@control_plane_app.command("tunnel")
def tunnel_cmd(
    env: _EnvOption = "dev",
    instance_id: _InstanceIdOption = None,
    region: _RegionOption = None,
    local_port: Annotated[
        int,
        typer.Option("--local-port", help="Local TCP port to forward to remote MLflow port 5000."),
    ] = DEFAULT_MLFLOW_PORT,
    dry_run: _DryRunOption = False,
    output_format: _FormatOption = "text",
) -> None:
    """Open an AWS SSM port-forwarding tunnel to MLflow."""
    _execute(
        lambda: handle_tunnel(
            repo_root=default_repo_root(),
            env=validate_env_name(env),
            instance_id_override=instance_id,
            region_override=region,
            local_port=local_port,
            dry_run=dry_run,
        ),
        output_format,
    )
