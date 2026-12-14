"""Strict Pydantic v2 configuration schemas and domain bounds for SAMAV."""

from pathlib import Path
from typing import Annotated, Final, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, field_validator

SCHEMA_VERSION: Final[str] = "1.0"
MIN_SEED: Final[int] = 0
MAX_SEED: Final[int] = 4_294_967_295
MAX_CONFIG_YAML_BYTES: Final[int] = 1_048_576
MAX_CONFIG_FILES: Final[int] = 64
MAX_CONFIG_DEPTH: Final[int] = 16
MAX_CLI_OVERRIDES: Final[int] = 64
MAX_OVERRIDE_LENGTH: Final[int] = 1_024
SAFE_IDENTIFIER_PATTERN: Final[str] = r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$"

LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]


def _parse_strict_path(value: object) -> Path:
    """Validate and parse a filesystem path from str or Path without implicit coercion."""
    if isinstance(value, Path):
        raw_text = str(value)
    elif isinstance(value, str):
        raw_text = value
    else:
        msg = f"Expected str or Path for path field, got {type(value).__name__}"
        raise ValueError(msg)

    if not raw_text or not raw_text.strip():
        msg = "Path value must be non-empty"
        raise ValueError(msg)

    if "\x00" in raw_text or any(ord(ch) < 32 for ch in raw_text):
        msg = "Path value must not contain null bytes or control characters"
        raise ValueError(msg)

    return Path(raw_text)


StrictPath = Annotated[Path, BeforeValidator(_parse_strict_path)]


class PathsConfig(BaseModel):
    """Filesystem path settings resolved from Hydra configuration."""

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        frozen=True,
        validate_default=True,
    )

    root_dir: StrictPath
    data_dir: StrictPath
    output_dir: StrictPath


class ExperimentConfig(BaseModel):
    """Experiment metadata block validated under strict Pydantic v2."""

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        frozen=True,
        validate_default=True,
    )

    name: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)
    phase: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)
    release: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)
    description: str = Field(min_length=1, max_length=256)
    dry_run_check: bool

    @field_validator("description")
    @classmethod
    def _validate_non_blank_description(cls, value: str) -> str:
        """Strip whitespace and reject empty or whitespace-only descriptions."""
        stripped = value.strip()
        if not stripped:
            msg = "Experiment description must not be blank or whitespace-only"
            raise ValueError(msg)
        return stripped


class SamavConfig(BaseModel):
    """Root validated runtime configuration for SAMAV."""

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        frozen=True,
        validate_default=True,
    )

    project_name: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)
    schema_version: Literal["1.0"]
    seed: int = Field(ge=MIN_SEED, le=MAX_SEED)
    log_level: LogLevel
    paths: PathsConfig
    experiment: ExperimentConfig
