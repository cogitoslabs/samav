"""Thin CLI entry point for running the SAMAV Day-0 configuration and seeding smoke check."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from pydantic import ValidationError

from samav.errors import ConfigValidationError, SamavError, SeedValidationError
from samav.smoke import (
    OutputFormat,
    SmokeCheckRequest,
    format_smoke_result,
    run_smoke_check,
)


def _default_config_dir() -> Path:
    """Resolve the repository configs directory relative to this script."""
    return Path(__file__).resolve().parents[1] / "configs"


def _build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser for smoke_check."""
    parser = argparse.ArgumentParser(
        prog="smoke_check.py",
        description="Validate Hydra/Pydantic config, provenance, and deterministic seeding.",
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
        "--dry-run",
        action="store_true",
        help="Validate configuration and provenance without mutating RNGs or environment.",
    )
    parser.add_argument(
        "--format",
        choices=("text", "json"),
        default="text",
        dest="output_format",
        help="Output format for smoke check summary (default: text).",
    )
    parser.add_argument(
        "overrides",
        nargs="*",
        help="Optional Hydra key=value overrides (e.g., experiment=smoke seed=123).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Execute the smoke check CLI and return an integer process exit code."""
    parser = _build_parser()
    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
    except SystemExit as exc:
        return exc.code if isinstance(exc.code, int) else 2

    output_format: OutputFormat = "json" if args.output_format == "json" else "text"

    try:
        request = SmokeCheckRequest(
            config_dir=args.config_dir,
            config_name=args.config_name,
            overrides=tuple(args.overrides),
            dry_run=bool(args.dry_run),
        )
        result = run_smoke_check(request)
    except (ValidationError, ConfigValidationError, SeedValidationError) as exc:
        print(f"Validation error: {exc}", file=sys.stderr)
        return 2
    except (SamavError, OSError) as exc:
        print(f"Operational error: {exc}", file=sys.stderr)
        return 1

    print(format_smoke_result(result, output_format))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
