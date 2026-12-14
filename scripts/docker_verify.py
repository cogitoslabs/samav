"""Cross-platform, zero-manual-lookup CLI to build and verify the SAMAV base container."""

import argparse
import shlex
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from samav.config.schema import StrictPath
from samav.errors import ConfigValidationError, SamavError
from samav.utils.provenance import GIT_SHA_PATTERN, UNKNOWN_GIT_SHA, get_git_sha

DOCKER_BUILD_TIMEOUT_SECONDS: Final[float] = 600.0
DOCKER_RUN_TIMEOUT_SECONDS: Final[float] = 300.0
IMAGE_TAG_PATTERN: Final[str] = r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}$"

OutputFormat = Literal["text", "json"]


class DockerVerifyError(SamavError):
    """Raised when Docker build or container test execution fails."""


class DockerVerifyRequest(BaseModel):
    """Validated parameters for building and testing the SAMAV base Docker image."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    image_tag: str = Field(default="samav-base", pattern=IMAGE_TAG_PATTERN)
    dockerfile: StrictPath
    context_dir: StrictPath
    git_sha: str
    skip_build: bool = False
    dry_run: bool = False

    @field_validator("git_sha")
    @classmethod
    def _validate_git_sha(cls, value: str) -> str:
        """Accept either 'unknown' or a valid 7-to-40 char hex Git SHA."""
        stripped = value.strip()
        if stripped == UNKNOWN_GIT_SHA:
            return UNKNOWN_GIT_SHA
        if not GIT_SHA_PATTERN.fullmatch(stripped):
            msg = f"Invalid git_sha {value!r}: expected 7-40 hex chars or {UNKNOWN_GIT_SHA!r}"
            raise ValueError(msg)
        return stripped.lower()


class DockerVerifyResult(BaseModel):
    """Structured result describing Docker verification commands and execution mode."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    image_tag: str
    git_sha: str
    commands: tuple[tuple[str, ...], ...]
    dry_run: bool


def _default_repo_root() -> Path:
    """Resolve the SAMAV repository root relative to this script."""
    return Path(__file__).resolve().parents[1]


def validate_docker_request(request: DockerVerifyRequest) -> None:
    """Verify Dockerfile and build context exist on disk prior to --dry-run branching."""
    if not request.context_dir.is_dir():
        msg = f"Docker context directory does not exist: {request.context_dir}"
        raise ConfigValidationError(msg)
    if not request.dockerfile.is_file():
        msg = f"Dockerfile does not exist: {request.dockerfile}"
        raise ConfigValidationError(msg)


def build_docker_commands(request: DockerVerifyRequest) -> tuple[tuple[str, ...], ...]:
    """Construct the ordered sequence of Docker CLI commands for verification."""
    validate_docker_request(request)

    commands: list[tuple[str, ...]] = []
    if not request.skip_build:
        commands.append(
            (
                "docker",
                "build",
                "-f",
                str(request.dockerfile),
                "--build-arg",
                f"SAMAV_GIT_SHA={request.git_sha}",
                "-t",
                request.image_tag,
                str(request.context_dir),
            )
        )

    commands.append(("docker", "run", "--rm", request.image_tag, "pytest"))
    commands.append(
        (
            "docker",
            "run",
            "--rm",
            request.image_tag,
            "python",
            "scripts/smoke_check.py",
            "experiment=smoke",
        )
    )
    return tuple(commands)


def _command_timeout(command: tuple[str, ...]) -> float:
    """Select the bounded subprocess timeout for a Docker build or run command."""
    if len(command) >= 2 and command[1] == "build":
        return DOCKER_BUILD_TIMEOUT_SECONDS
    return DOCKER_RUN_TIMEOUT_SECONDS


def run_docker_verify(request: DockerVerifyRequest) -> DockerVerifyResult:
    """Validate Docker verification inputs and execute or preview Docker commands."""
    commands = build_docker_commands(request)

    if not request.dry_run:
        for command in commands:
            timeout = _command_timeout(command)
            try:
                proc = subprocess.run(
                    list(command),
                    cwd=request.context_dir,
                    check=False,
                    timeout=timeout,
                )
            except FileNotFoundError as exc:
                msg = "Docker CLI executable ('docker') not found on PATH"
                raise DockerVerifyError(msg) from exc
            except subprocess.TimeoutExpired as exc:
                msg = f"Docker command timed out after {timeout:.0f}s: {shlex.join(command)}"
                raise DockerVerifyError(msg) from exc
            except OSError as exc:
                msg = f"Failed to execute Docker command {shlex.join(command)}: {exc}"
                raise DockerVerifyError(msg) from exc

            if proc.returncode != 0:
                msg = f"Docker command failed (exit {proc.returncode}): {shlex.join(command)}"
                raise DockerVerifyError(msg)

    return DockerVerifyResult(
        image_tag=request.image_tag,
        git_sha=request.git_sha,
        commands=commands,
        dry_run=request.dry_run,
    )


def format_docker_result(result: DockerVerifyResult, output_format: OutputFormat) -> str:
    """Format DockerVerifyResult deterministically for text or JSON stdout output."""
    if output_format == "json":
        return result.model_dump_json()

    dry_run_str = "true" if result.dry_run else "false"
    lines = [
        f"image_tag={result.image_tag}",
        f"git_sha={result.git_sha}",
        f"dry_run={dry_run_str}",
    ]
    for index, command in enumerate(result.commands, start=1):
        lines.append(f"command_{index}={shlex.join(command)}")
    return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser for docker_verify."""
    repo_root = _default_repo_root()
    parser = argparse.ArgumentParser(
        prog="docker_verify.py",
        description="Build docker/Dockerfile.base and run pytest + smoke_check in container.",
    )
    parser.add_argument(
        "--image-tag",
        type=str,
        default="samav-base",
        help="Docker image tag to build and test (default: samav-base).",
    )
    parser.add_argument(
        "--dockerfile",
        type=Path,
        default=repo_root / "docker" / "Dockerfile.base",
        help="Path to Dockerfile.base.",
    )
    parser.add_argument(
        "--context-dir",
        type=Path,
        default=repo_root,
        help="Docker build context directory (default: repository root).",
    )
    parser.add_argument(
        "--git-sha",
        type=str,
        default=None,
        help="Explicit Git SHA override (auto-resolved from repository if omitted).",
    )
    parser.add_argument(
        "--skip-build",
        action="store_true",
        help="Skip docker build and run verification against an existing image tag.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate inputs and print resolved Docker commands without executing docker.",
    )
    parser.add_argument(
        "--format",
        choices=("text", "json"),
        default="text",
        dest="output_format",
        help="Output format for verification summary (default: text).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Execute the Docker verification CLI and return an integer exit code."""
    parser = _build_parser()
    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
    except SystemExit as exc:
        return exc.code if isinstance(exc.code, int) else 2

    output_format: OutputFormat = "json" if args.output_format == "json" else "text"

    try:
        resolved_sha = (
            args.git_sha if args.git_sha is not None else get_git_sha(repo_path=args.context_dir)
        )
        request = DockerVerifyRequest(
            image_tag=args.image_tag,
            dockerfile=args.dockerfile,
            context_dir=args.context_dir,
            git_sha=resolved_sha,
            skip_build=bool(args.skip_build),
            dry_run=bool(args.dry_run),
        )
        result = run_docker_verify(request)
    except (ValidationError, ConfigValidationError) as exc:
        print(f"Validation error: {exc}", file=sys.stderr)
        return 2
    except (SamavError, OSError) as exc:
        print(f"Docker verification error: {exc}", file=sys.stderr)
        return 1

    print(format_docker_result(result, output_format))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
