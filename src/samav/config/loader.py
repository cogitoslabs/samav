"""Safe YAML pre-checks and Hydra composition backed by strict Pydantic v2."""

import os
from collections.abc import Mapping, Sequence
from pathlib import Path

from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from hydra.errors import HydraException
from omegaconf import OmegaConf
from omegaconf.errors import OmegaConfBaseException
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from samav.config.schema import (
    MAX_CLI_OVERRIDES,
    MAX_CONFIG_FILES,
    MAX_CONFIG_YAML_BYTES,
    MAX_OVERRIDE_LENGTH,
    SamavConfig,
    StrictPath,
)
from samav.errors import ConfigValidationError


class ConfigLoadRequest(BaseModel):
    """Validated request parameters for loading a Hydra configuration tree."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    config_dir: StrictPath
    config_name: str = Field(default="config", pattern=r"^[A-Za-z0-9_-]{1,64}$")
    overrides: tuple[str, ...] = Field(default=(), max_length=MAX_CLI_OVERRIDES)


def _format_validation_error(exc: ValidationError) -> str:
    """Format Pydantic validation errors with explicit field paths."""
    parts: list[str] = []
    for err in exc.errors():
        loc = ".".join(str(item) for item in err.get("loc", ())) or "<root>"
        msg = err.get("msg", "validation error")
        parts.append(f"{loc}: {msg}")
    return "; ".join(parts)


def _validate_config_directory(config_dir: Path, config_name: str) -> Path:
    """Verify config directory, root YAML file, and bounded YAML file sizes."""
    resolved_dir = config_dir.resolve()
    if not resolved_dir.is_dir():
        msg = f"Config directory does not exist: {config_dir}"
        raise ConfigValidationError(msg)

    root_yaml = resolved_dir / f"{config_name}.yaml"
    if not root_yaml.is_file():
        msg = f"Root config file not found: {root_yaml}"
        raise ConfigValidationError(msg)

    yaml_files: list[Path] = []
    for path in resolved_dir.rglob("*"):
        if path.is_file() and path.suffix.lower() in {".yaml", ".yml"}:
            yaml_files.append(path)
            if len(yaml_files) > MAX_CONFIG_FILES:
                msg = f"Too many YAML config files (> {MAX_CONFIG_FILES})"
                raise ConfigValidationError(msg)
    yaml_files.sort()

    for yaml_path in yaml_files:
        size = yaml_path.stat().st_size
        if size == 0:
            msg = f"Empty YAML config file is not allowed: {yaml_path}"
            raise ConfigValidationError(msg)
        if size > MAX_CONFIG_YAML_BYTES:
            msg = (
                f"YAML config file exceeds {MAX_CONFIG_YAML_BYTES} bytes: "
                f"{yaml_path} ({size} bytes)"
            )
            raise ConfigValidationError(msg)

    return resolved_dir


def _validate_overrides(overrides: tuple[str, ...]) -> None:
    """Reject malformed, flag-like, Hydra-internal, or interpolated CLI overrides."""
    if len(overrides) > MAX_CLI_OVERRIDES:
        msg = f"Too many CLI overrides ({len(overrides)} > {MAX_CLI_OVERRIDES})"
        raise ConfigValidationError(msg)

    for override in overrides:
        if not override or not override.strip():
            msg = "CLI override must not be empty"
            raise ConfigValidationError(msg)
        if len(override) > MAX_OVERRIDE_LENGTH:
            msg = f"CLI override exceeds {MAX_OVERRIDE_LENGTH} characters"
            raise ConfigValidationError(msg)
        if "\x00" in override or "\n" in override or "\r" in override:
            msg = "CLI override contains illegal control characters"
            raise ConfigValidationError(msg)
        if override.startswith("-"):
            msg = f"CLI override cannot start with '-': {override}"
            raise ConfigValidationError(msg)
        if "${" in override:
            msg = f"CLI override must not contain OmegaConf interpolation '${{': {override}"
            raise ConfigValidationError(msg)

        key_part = override.split("=", maxsplit=1)[0].lstrip("+~")
        if key_part == "hydra" or key_part.startswith(("hydra.", "hydra/")):
            msg = f"CLI override cannot target Hydra internals: {override}"
            raise ConfigValidationError(msg)


def validate_config_mapping(raw_config: Mapping[str, object]) -> SamavConfig:
    """Validate an already-resolved mapping against the strict SamavConfig schema."""
    try:
        return SamavConfig.model_validate(dict(raw_config))
    except ValidationError as exc:
        msg = f"Configuration schema validation failed: {_format_validation_error(exc)}"
        raise ConfigValidationError(msg) from exc


def load_config(request: ConfigLoadRequest) -> SamavConfig:
    """Compose Hydra YAML configuration files and validate with strict Pydantic v2."""
    resolved_dir = _validate_config_directory(request.config_dir, request.config_name)
    _validate_overrides(request.overrides)

    GlobalHydra.instance().clear()
    try:
        with initialize_config_dir(version_base="1.3", config_dir=str(resolved_dir)):
            dict_cfg = compose(
                config_name=request.config_name,
                overrides=list(request.overrides),
            )
            resolved_container = OmegaConf.to_container(
                dict_cfg,
                resolve=True,
                throw_on_missing=True,
            )
    except (HydraException, OmegaConfBaseException) as exc:
        msg = f"Failed to compose Hydra configuration '{request.config_name}': {exc}"
        raise ConfigValidationError(msg) from exc
    finally:
        GlobalHydra.instance().clear()

    if not isinstance(resolved_container, Mapping):
        type_name = type(resolved_container).__name__
        msg = f"Resolved Hydra config root must be a mapping, got {type_name}"
        raise ConfigValidationError(msg)

    normalized_mapping: dict[str, object] = {}
    for key, value in resolved_container.items():
        if not isinstance(key, str):
            msg = f"Config root keys must be strings, got {type(key).__name__}"
            raise ConfigValidationError(msg)
        normalized_mapping[key] = value

    return validate_config_mapping(normalized_mapping)


def compose_dataset_split_overrides(
    config_dir: Path,
    dataset: str,
    extra_overrides: Sequence[str] = (),
) -> tuple[str, ...]:
    """Prepend dataset=<name> and splits=<name> when matching configs exist and not overridden."""
    raw_overrides = tuple(extra_overrides)
    keys = {item.lstrip("+~ ").split("=", 1)[0].strip() for item in raw_overrides}
    auto: list[str] = []
    if "dataset" not in keys and (config_dir / "dataset" / f"{dataset}.yaml").is_file():
        auto.append(f"dataset={dataset}")
    if "splits" not in keys and (config_dir / "splits" / f"{dataset}.yaml").is_file():
        auto.append(f"splits={dataset}")
    return (*auto, *raw_overrides)


def resolve_skip_cloud(cli_flag: bool) -> bool:
    """Return True when cli_flag is set or SAMAV_SKIP_CLOUD env var is truthy."""
    if cli_flag:
        return True
    raw_env = os.environ.get("SAMAV_SKIP_CLOUD", "").strip().lower()
    return raw_env in {"1", "true", "yes"}


def resolve_default_config_dir() -> Path:
    """Resolve the Hydra configs directory for both editable and installed-wheel layouts."""
    repo_candidate = Path(__file__).resolve().parents[3] / "configs"
    if repo_candidate.is_dir():
        return repo_candidate
    cwd = Path.cwd().resolve()
    for base in (cwd, *cwd.parents):
        candidate = base / "configs"
        if candidate.is_dir():
            return candidate
    return cwd / "configs"
