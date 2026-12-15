"""Strict Pydantic v2 configuration schemas and domain bounds for SAMAV."""

import re
from pathlib import Path
from typing import Annotated, Final, Literal
from urllib.parse import urlparse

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
MAX_TRACKING_TAGS: Final[int] = 32
MAX_TAG_VALUE_LENGTH: Final[int] = 256
MAX_TRACKING_TIMEOUT_SECONDS: Final[int] = 300

_SAFE_IDENTIFIER_REGEX: Final[re.Pattern[str]] = re.compile(SAFE_IDENTIFIER_PATTERN)
_LOOPBACK_HOSTS: Final[frozenset[str]] = frozenset({"127.0.0.1", "localhost", "::1"})

LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
SamavEnv = Literal["dev", "qa", "prod"]
ModelAlias = Literal["candidate", "staging", "champion"]

ENV_DEFAULT_ALIAS: Final[dict[SamavEnv, ModelAlias]] = {
    "dev": "candidate",
    "qa": "staging",
    "prod": "champion",
}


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


class TrackingConfig(BaseModel):
    """Experiment tracking configuration validated under strict Pydantic v2."""

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        frozen=True,
        validate_default=True,
    )

    env: SamavEnv
    tracking_uri: str = Field(min_length=1, max_length=512)
    experiment_name: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)
    model_registry_alias: ModelAlias
    http_request_timeout_seconds: int = Field(ge=1, le=MAX_TRACKING_TIMEOUT_SECONDS)
    default_tags: dict[str, str] = Field(default_factory=dict)

    @field_validator("tracking_uri")
    @classmethod
    def _validate_tracking_uri(cls, value: str) -> str:
        """Enforce safe scheme, zero whitespace/control chars, no credentials, and TLS/loopback."""
        if any(ch.isspace() for ch in value):
            msg = "tracking_uri must not contain whitespace"
            raise ValueError(msg)
        if "\x00" in value or any(ord(ch) < 32 for ch in value):
            msg = "tracking_uri must not contain null bytes or control characters"
            raise ValueError(msg)

        parsed = urlparse(value)
        if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
            msg = "tracking_uri must not contain embedded credentials"
            raise ValueError(msg)

        scheme = parsed.scheme.lower()
        if scheme == "https":
            if not parsed.hostname:
                msg = "https tracking_uri must include a hostname"
                raise ValueError(msg)
            return value
        if scheme == "http":
            host = (parsed.hostname or "").lower()
            if host not in _LOOPBACK_HOSTS:
                msg = (
                    "Plaintext http:// tracking_uri is allowed only for loopback hosts "
                    f"{sorted(_LOOPBACK_HOSTS)}, got {host!r}"
                )
                raise ValueError(msg)
            return value
        if scheme == "sqlite":
            if not value.lower().startswith("sqlite:///") or len(value) <= len("sqlite:///"):
                msg = "sqlite tracking_uri must use 'sqlite:///' followed by a database path"
                raise ValueError(msg)
            return value
        if scheme == "file":
            if not value.lower().startswith("file://") or not (parsed.path or parsed.netloc):
                msg = "file tracking_uri must specify a valid path"
                raise ValueError(msg)
            return value

        msg = (
            f"Unsupported tracking_uri scheme {parsed.scheme!r}; "
            "expected https, sqlite, file, or loopback http"
        )
        raise ValueError(msg)

    @field_validator("default_tags")
    @classmethod
    def _validate_default_tags(cls, tags: dict[str, str]) -> dict[str, str]:
        """Enforce bounded cardinality, safe tag keys, and non-blank bounded tag values."""
        if len(tags) > MAX_TRACKING_TAGS:
            msg = f"default_tags exceeds maximum of {MAX_TRACKING_TAGS} entries"
            raise ValueError(msg)

        validated: dict[str, str] = {}
        for key, raw_val in tags.items():
            if not _SAFE_IDENTIFIER_REGEX.fullmatch(key):
                msg = f"Invalid tracking tag key {key!r}: must match {SAFE_IDENTIFIER_PATTERN}"
                raise ValueError(msg)
            if "\x00" in raw_val or any(ord(ch) < 32 for ch in raw_val):
                msg = f"Tag {key!r} value must not contain null bytes or control characters"
                raise ValueError(msg)
            stripped = raw_val.strip()
            if not stripped:
                msg = f"Tag {key!r} value must not be blank"
                raise ValueError(msg)
            if len(stripped) > MAX_TAG_VALUE_LENGTH:
                msg = f"Tag {key!r} value exceeds {MAX_TAG_VALUE_LENGTH} characters"
                raise ValueError(msg)
            validated[key] = stripped
        return validated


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
    tracking: TrackingConfig | None = None
