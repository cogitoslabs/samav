"""Zero-manual-lookup CLI to verify MLflow experiment tracking end-to-end or locally."""

import argparse
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Literal
from urllib.parse import quote

from pydantic import BaseModel, ConfigDict, ValidationError

from samav.config.loader import ConfigLoadRequest, load_config
from samav.config.schema import SamavEnv, TrackingConfig
from samav.errors import ConfigValidationError, SamavError, TrackingError
from samav.tracking import TrackedRunRequest, TrackingBackend, get_tracked_run, mlflow_run
from samav.utils.provenance import get_git_sha, hash_config

OutputFormat = Literal["text", "json"]


class VerifyTrackingResult(BaseModel):
    """Structured summary emitted by verify_tracking.py."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    run_id: str
    experiment_name: str
    tracking_uri: str
    env: SamavEnv
    git_sha: str
    config_hash: str
    status: str
    local_mode: bool
    dry_run: bool


def _default_config_dir() -> Path:
    """Resolve the repository configs directory relative to this script."""
    return Path(__file__).resolve().parents[1] / "configs"


def build_sqlite_tracking_uri(db_path: Path) -> str:
    """Build a cross-platform percent-encoded sqlite:/// tracking URI from a filesystem path."""
    encoded = quote(db_path.resolve().as_posix(), safe="/:")
    return f"sqlite:///{encoded}"


def run_verify_tracking(
    *,
    config_dir: Path,
    config_name: str = "config",
    overrides: tuple[str, ...] = (),
    local: bool = False,
    dry_run: bool = False,
    backend: TrackingBackend | None = None,
) -> VerifyTrackingResult:
    """Validate config and execute (or preview) a provenance-tagged MLflow verification run."""
    cfg = load_config(
        ConfigLoadRequest(
            config_dir=config_dir,
            config_name=config_name,
            overrides=overrides,
        )
    )
    if cfg.tracking is None:
        msg = "Configuration is missing 'tracking' block (configs/tracking/mlflow.yaml)"
        raise TrackingError(msg)

    if dry_run:
        effective_tracking = (
            cfg.tracking.model_copy(
                update={"tracking_uri": build_sqlite_tracking_uri(Path("mlflow-dry-run.db"))}
            )
            if local
            else cfg.tracking
        )
        effective_cfg = (
            cfg.model_copy(update={"tracking": effective_tracking})
            if effective_tracking != cfg.tracking
            else cfg
        )
        return VerifyTrackingResult(
            run_id="dry-run",
            experiment_name=effective_tracking.experiment_name,
            tracking_uri=effective_tracking.tracking_uri,
            env=effective_tracking.env,
            git_sha=get_git_sha(),
            config_hash=hash_config(effective_cfg),
            status="DRY_RUN",
            local_mode=local,
            dry_run=True,
        )

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        tmp_root = Path(tmp_dir)
        active_tracking: TrackingConfig
        if local:
            local_uri = build_sqlite_tracking_uri(tmp_root / "mlflow.db")
            active_tracking = cfg.tracking.model_copy(update={"tracking_uri": local_uri})
        else:
            active_tracking = cfg.tracking

        request = TrackedRunRequest(
            config=cfg,
            tracking=active_tracking,
            run_name="verify-tracking",
        )
        with mlflow_run(request, backend=backend) as run:
            run.log_metric("smoke_metric", 1.0)
            smoke_artifact = tmp_root / "verify_smoke.txt"
            smoke_artifact.write_text("samav-p1-s02-tracking-smoke\n", encoding="utf-8")
            run.log_artifact(smoke_artifact, artifact_path="smoke")

        summary = run.summary
        if summary.status != "FINISHED":
            msg = f"Expected FINISHED tracking run status, got {summary.status!r}"
            raise TrackingError(msg)

        record = get_tracked_run(
            active_tracking.tracking_uri,
            summary.run_id,
            timeout_seconds=active_tracking.http_request_timeout_seconds,
            backend=backend,
        )
        if "config/resolved_config.yaml" not in record.artifact_paths:
            msg = "Verified run is missing 'config/resolved_config.yaml' artifact"
            raise TrackingError(msg)
        if "smoke/verify_smoke.txt" not in record.artifact_paths:
            msg = "Verified run is missing 'smoke/verify_smoke.txt' artifact"
            raise TrackingError(msg)
        if "smoke_metric" not in record.metrics:
            msg = "Verified run is missing 'smoke_metric' metric"
            raise TrackingError(msg)

    return VerifyTrackingResult(
        run_id=summary.run_id,
        experiment_name=summary.experiment_name,
        tracking_uri=summary.tracking_uri,
        env=summary.env,
        git_sha=summary.git_sha,
        config_hash=summary.config_hash,
        status=summary.status,
        local_mode=local,
        dry_run=False,
    )


def format_verify_result(result: VerifyTrackingResult, output_format: OutputFormat) -> str:
    """Format VerifyTrackingResult deterministically for text or JSON stdout."""
    if output_format == "json":
        return result.model_dump_json()

    return "\n".join(
        [
            f"run_id={result.run_id}",
            f"experiment_name={result.experiment_name}",
            f"tracking_uri={result.tracking_uri}",
            f"env={result.env}",
            f"git_sha={result.git_sha}",
            f"config_hash={result.config_hash}",
            f"status={result.status}",
            f"local_mode={'true' if result.local_mode else 'false'}",
            f"dry_run={'true' if result.dry_run else 'false'}",
        ]
    )


def _build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser for verify_tracking.py."""
    parser = argparse.ArgumentParser(
        prog="verify_tracking.py",
        description="Verify SAMAV MLflow tracking integration locally or against a live server.",
    )
    parser.add_argument(
        "--config-dir",
        type=Path,
        default=_default_config_dir(),
        help="Path to the Hydra configuration directory (defaults to repo configs/).",
    )
    parser.add_argument(
        "--config-name",
        type=str,
        default="config",
        help="Root Hydra configuration name without .yaml suffix (default: config).",
    )
    parser.add_argument(
        "--local",
        action="store_true",
        help="Use an isolated temporary SQLite backend and local artifact store (no AWS).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate configuration and print planned tracking metadata without logging.",
    )
    parser.add_argument(
        "--format",
        choices=("text", "json"),
        default="text",
        dest="output_format",
        help="Output format for verification summary (default: text).",
    )
    parser.add_argument(
        "overrides",
        nargs="*",
        help="Optional Hydra key=value overrides (e.g., tracking.experiment_name=smoke).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Execute the tracking verification CLI and return an integer process exit code."""
    parser = _build_parser()
    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
    except SystemExit as exc:
        return exc.code if isinstance(exc.code, int) else 2

    output_format: OutputFormat = "json" if args.output_format == "json" else "text"
    try:
        result = run_verify_tracking(
            config_dir=args.config_dir,
            config_name=args.config_name,
            overrides=tuple(args.overrides),
            local=bool(args.local),
            dry_run=bool(args.dry_run),
        )
    except (ValidationError, ConfigValidationError) as exc:
        print(f"Validation error: {exc}", file=sys.stderr)
        return 2
    except (SamavError, OSError) as exc:
        print(f"Operational error: {exc}", file=sys.stderr)
        return 1

    print(format_verify_result(result, output_format))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
