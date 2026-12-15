"""Hydra-free configuration schema exports.

Callers needing ``load_config`` or ``ConfigLoadRequest`` must import from
``samav.config.loader`` directly so importing ``samav.config.schema`` never
loads Hydra transitively.
"""

from samav.config.schema import (
    ENV_DEFAULT_ALIAS,
    MAX_CLI_OVERRIDES,
    MAX_CONFIG_DEPTH,
    MAX_CONFIG_FILES,
    MAX_CONFIG_YAML_BYTES,
    MAX_OVERRIDE_LENGTH,
    MAX_SEED,
    MAX_TAG_VALUE_LENGTH,
    MAX_TRACKING_TAGS,
    MAX_TRACKING_TIMEOUT_SECONDS,
    MIN_SEED,
    SAFE_IDENTIFIER_PATTERN,
    SCHEMA_VERSION,
    ExperimentConfig,
    LogLevel,
    ModelAlias,
    PathsConfig,
    SamavConfig,
    SamavEnv,
    StrictPath,
    TrackingConfig,
)

__all__ = [
    "ENV_DEFAULT_ALIAS",
    "MAX_CLI_OVERRIDES",
    "MAX_CONFIG_DEPTH",
    "MAX_CONFIG_FILES",
    "MAX_CONFIG_YAML_BYTES",
    "MAX_OVERRIDE_LENGTH",
    "MAX_SEED",
    "MAX_TAG_VALUE_LENGTH",
    "MAX_TRACKING_TAGS",
    "MAX_TRACKING_TIMEOUT_SECONDS",
    "MIN_SEED",
    "SAFE_IDENTIFIER_PATTERN",
    "SCHEMA_VERSION",
    "ExperimentConfig",
    "LogLevel",
    "ModelAlias",
    "PathsConfig",
    "SamavConfig",
    "SamavEnv",
    "StrictPath",
    "TrackingConfig",
]
