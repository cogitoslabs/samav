"""Dataset adapters for raw onboarding, parsing, and synthetic generation."""

from samav.data.adapters.deap import (
    DeapAdapter,
    compute_sha256,
    download_deap_archive,
    extract_deap_zip,
    load_deap_dat_file,
    parse_participant_ratings_csv,
    resolve_s3_config_from_env_or_terraform,
)
from samav.data.adapters.deap_synthetic import generate_synthetic_deap_raw

__all__ = [
    "DeapAdapter",
    "compute_sha256",
    "download_deap_archive",
    "extract_deap_zip",
    "generate_synthetic_deap_raw",
    "load_deap_dat_file",
    "parse_participant_ratings_csv",
    "resolve_s3_config_from_env_or_terraform",
]
