"""Compatibility CLI shim for ``samav control-plane`` operations.

Prefer invoking via ``uv run samav control-plane <subcommand>``.
"""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from pydantic import ValidationError

from samav.cloud.control_plane import (
    DEFAULT_MLFLOW_PORT,
    DEFAULT_REGION,
    DRY_RUN_PLACEHOLDER_BUCKET,
    DRY_RUN_PLACEHOLDER_INSTANCE_ID,
    DRY_RUN_PLACEHOLDER_KMS_ARN,
    DRY_RUN_PLACEHOLDER_RAW_ARN,
    DRY_RUN_PLACEHOLDER_TFSTATE_BUCKET,
    STACK_UPLOAD_FILES,
    CommandRunner,
    ControlPlaneActionResult,
    OutputFormat,
    SubcommandName,
    default_command_runner,
    format_control_plane_result,
    handle_apply,
    handle_bootstrap,
    handle_deploy_stack,
    handle_instance_lifecycle,
    handle_sync_dvc,
    handle_tunnel,
    parse_terraform_outputs_json,
    read_terraform_outputs,
    validate_env_name,
)
from samav.cloud.ports import ControlPlaneCloudPort
from samav.errors import ConfigValidationError, SamavError

__all__ = [
    "DEFAULT_MLFLOW_PORT",
    "DEFAULT_REGION",
    "DRY_RUN_PLACEHOLDER_BUCKET",
    "DRY_RUN_PLACEHOLDER_INSTANCE_ID",
    "DRY_RUN_PLACEHOLDER_KMS_ARN",
    "DRY_RUN_PLACEHOLDER_RAW_ARN",
    "DRY_RUN_PLACEHOLDER_TFSTATE_BUCKET",
    "STACK_UPLOAD_FILES",
    "CommandRunner",
    "ControlPlaneActionResult",
    "OutputFormat",
    "SubcommandName",
    "format_control_plane_result",
    "main",
    "parse_terraform_outputs_json",
    "read_terraform_outputs",
]


def _default_repo_root() -> Path:
    """Resolve the repository root relative to this script."""
    return Path(__file__).resolve().parents[1]


def _add_common_flags(parser: argparse.ArgumentParser) -> None:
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
    active_runner = runner if runner is not None else default_command_runner
    output_format: OutputFormat = "json" if args.output_format == "json" else "text"
    dry_run = bool(args.dry_run)

    try:
        subcommand = str(args.subcommand)
        if subcommand == "bootstrap":
            result = handle_bootstrap(
                repo_root=active_root,
                region=str(args.region),
                dry_run=dry_run,
                runner=active_runner,
            )
        else:
            env = validate_env_name(str(args.env))
            if subcommand == "apply":
                result = handle_apply(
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
                result = handle_sync_dvc(
                    repo_root=active_root,
                    env=env,
                    bucket_override=args.bucket,
                    kms_key_arn_override=args.kms_key_arn,
                    region_override=args.region,
                    dry_run=dry_run,
                    runner=active_runner,
                )
            elif subcommand in ("start", "stop", "status"):
                lc_action: Literal["start", "stop", "status"] = (
                    "start"
                    if subcommand == "start"
                    else ("stop" if subcommand == "stop" else "status")
                )
                result = handle_instance_lifecycle(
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
                result = handle_deploy_stack(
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
                result = handle_tunnel(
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
