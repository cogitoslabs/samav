"""Pure orchestration for the SAMAV Day-0 configuration and seeding smoke check."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from samav.config.loader import ConfigLoadRequest, load_config
from samav.config.schema import MAX_CLI_OVERRIDES, StrictPath
from samav.utils.provenance import get_git_sha, hash_config
from samav.utils.seed import set_global_seed

OutputFormat = Literal["text", "json"]


class SmokeCheckRequest(BaseModel):
    """Validated inputs for running the Day-0 smoke verification workflow."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    config_dir: StrictPath
    config_name: str = Field(default="config", pattern=r"^[A-Za-z0-9_-]{1,64}$")
    overrides: tuple[str, ...] = Field(default=(), max_length=MAX_CLI_OVERRIDES)
    dry_run: bool = False


class SmokeCheckResult(BaseModel):
    """Structured output returned by ``run_smoke_check``."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    project_name: str
    experiment_name: str
    seed: int
    config_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    git_sha: str
    dry_run: bool


def run_smoke_check(request: SmokeCheckRequest) -> SmokeCheckResult:
    """Load and validate config, compute provenance, and seed RNGs unless dry-run."""
    config = load_config(
        ConfigLoadRequest(
            config_dir=request.config_dir,
            config_name=request.config_name,
            overrides=request.overrides,
        )
    )
    config_hash = hash_config(config)
    git_sha = get_git_sha()

    if not request.dry_run:
        set_global_seed(config.seed)

    return SmokeCheckResult(
        project_name=config.project_name,
        experiment_name=config.experiment.name,
        seed=config.seed,
        config_hash=config_hash,
        git_sha=git_sha,
        dry_run=request.dry_run,
    )


def format_smoke_result(result: SmokeCheckResult, output_format: OutputFormat) -> str:
    """Format a SmokeCheckResult deterministically for text or JSON CLI output."""
    if output_format == "json":
        return result.model_dump_json()

    dry_run_str = "true" if result.dry_run else "false"
    return "\n".join(
        [
            f"project_name={result.project_name}",
            f"experiment_name={result.experiment_name}",
            f"seed={result.seed}",
            f"config_hash={result.config_hash}",
            f"git_sha={result.git_sha}",
            f"dry_run={dry_run_str}",
        ]
    )
