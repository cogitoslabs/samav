"""Hydra-free configuration schema exports.

Callers needing ``load_config`` or ``ConfigLoadRequest`` must import from
``samav.config.loader`` directly so importing ``samav.config.schema`` never
loads Hydra transitively.
"""

from samav.config.schema import (
    MAX_CLI_OVERRIDES,
    MAX_CONFIG_DEPTH,
    MAX_CONFIG_FILES,
    MAX_CONFIG_YAML_BYTES,
    MAX_OVERRIDE_LENGTH,
    MAX_SEED,
    MIN_SEED,
    SAFE_IDENTIFIER_PATTERN,
    SCHEMA_VERSION,
    ExperimentConfig,
    LogLevel,
    PathsConfig,
    SamavConfig,
    StrictPath,
)

__all__ = [
    "MAX_CLI_OVERRIDES",
    "MAX_CONFIG_DEPTH",
    "MAX_CONFIG_FILES",
    "MAX_CONFIG_YAML_BYTES",
    "MAX_OVERRIDE_LENGTH",
    "MAX_SEED",
    "MIN_SEED",
    "SAFE_IDENTIFIER_PATTERN",
    "SCHEMA_VERSION",
    "ExperimentConfig",
    "LogLevel",
    "PathsConfig",
    "SamavConfig",
    "StrictPath",
]
