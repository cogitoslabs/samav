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
from samav.data.adapters.dens import (
    DensAdapter,
    fetch_openneuro_snapshot,
    parse_dens_subject_trials,
)
from samav.data.adapters.dens_synthetic import generate_synthetic_dens_raw

__all__ = [
    "DeapAdapter",
    "DensAdapter",
    "compute_sha256",
    "download_deap_archive",
    "extract_deap_zip",
    "fetch_openneuro_snapshot",
    "generate_synthetic_deap_raw",
    "generate_synthetic_dens_raw",
    "load_deap_dat_file",
    "parse_dens_subject_trials",
    "parse_participant_ratings_csv",
    "resolve_s3_config_from_env_or_terraform",
]
