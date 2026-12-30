"""Git commit lookup and cross-platform canonical configuration hashing."""

import hashlib
import json
import math
import os
import re
import subprocess
from collections.abc import Mapping
from pathlib import Path, PurePath
from typing import Final

from omegaconf import DictConfig, OmegaConf
from omegaconf.errors import OmegaConfBaseException
from pydantic import ValidationError

from samav.config.schema import MAX_CONFIG_DEPTH, DatasetConfig, SamavConfig
from samav.errors import ProvenanceError

GIT_COMMAND_TIMEOUT_SECONDS: Final[float] = 5.0
GIT_SHA_PATTERN: Final[re.Pattern[str]] = re.compile(r"^[0-9a-fA-F]{7,40}$")
_FULL_GIT_SHA_PATTERN: Final[re.Pattern[str]] = re.compile(r"^[0-9a-fA-F]{40}$")
UNKNOWN_GIT_SHA: Final[str] = "unknown"


def _format_sha(sha: str, *, short: bool) -> str:
    """Normalize a validated hexadecimal SHA to lowercase and optional 7-char prefix."""
    normalized = sha.lower()
    return normalized[:7] if short else normalized


def _validate_timeout_seconds(timeout_seconds: float) -> None:
    """Ensure git command timeout is a finite positive number (rejecting booleans)."""
    if (
        isinstance(timeout_seconds, bool)
        or not isinstance(timeout_seconds, (int, float))
        or not math.isfinite(timeout_seconds)
        or timeout_seconds <= 0
    ):
        msg = f"timeout_seconds must be a finite positive number, got {timeout_seconds!r}"
        raise ProvenanceError(msg)


def _resolve_git_repo_dir(repo_path: Path | None) -> Path | None:
    """Resolve a valid directory containing the target Git repository, or None."""
    if repo_path is not None:
        target_dir = repo_path
    else:
        repo_candidate = Path(__file__).resolve().parents[3]
        if not (repo_candidate / ".git").exists():
            return None
        target_dir = repo_candidate

    if not target_dir.is_dir():
        return None
    return target_dir


def get_git_sha(
    repo_path: Path | None = None,
    *,
    short: bool = False,
    env: Mapping[str, str] | None = None,
    timeout_seconds: float = GIT_COMMAND_TIMEOUT_SECONDS,
) -> str:
    """Resolve the current Git SHA from env overrides or the SAMAV repository root."""
    _validate_timeout_seconds(timeout_seconds)

    active_env: Mapping[str, str] = env if env is not None else os.environ
    for env_key in ("SAMAV_GIT_SHA", "GITHUB_SHA"):
        raw_sha = active_env.get(env_key)
        if raw_sha is not None and raw_sha.strip():
            candidate_sha = raw_sha.strip()
            if not GIT_SHA_PATTERN.fullmatch(candidate_sha):
                msg = f"Invalid {env_key} value: {candidate_sha!r}"
                raise ProvenanceError(msg)
            return _format_sha(candidate_sha, short=short)

    target_dir = _resolve_git_repo_dir(repo_path)
    if target_dir is None:
        return UNKNOWN_GIT_SHA

    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=target_dir,
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout_seconds,
        )
    except (FileNotFoundError, OSError, subprocess.TimeoutExpired):
        return UNKNOWN_GIT_SHA

    stdout_sha = proc.stdout.strip()
    if proc.returncode == 0 and _FULL_GIT_SHA_PATTERN.fullmatch(stdout_sha):
        return _format_sha(stdout_sha, short=short)

    return UNKNOWN_GIT_SHA


def is_git_dirty(
    repo_path: Path | None = None,
    *,
    timeout_seconds: float = GIT_COMMAND_TIMEOUT_SECONDS,
) -> bool | None:
    """Return True if working tree has uncommitted changes, False if clean, None if unavailable."""
    _validate_timeout_seconds(timeout_seconds)

    target_dir = _resolve_git_repo_dir(repo_path)
    if target_dir is None or not (target_dir / ".git").exists():
        return None

    try:
        proc = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=target_dir,
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout_seconds,
        )
    except (FileNotFoundError, OSError, subprocess.TimeoutExpired):
        return None

    if proc.returncode != 0:
        return None
    return proc.stdout.strip() != ""


def _assert_max_depth(value: object, *, depth: int = 0) -> None:
    """Reject mappings or sequences nested deeper than MAX_CONFIG_DEPTH."""
    if depth > MAX_CONFIG_DEPTH:
        msg = f"Configuration nesting depth exceeds maximum of {MAX_CONFIG_DEPTH}"
        raise ProvenanceError(msg)

    if isinstance(value, Mapping):
        for child in value.values():
            _assert_max_depth(child, depth=depth + 1)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _assert_max_depth(item, depth=depth + 1)


def _canonicalize_value(value: object, *, depth: int = 0) -> object:
    """Convert validated config structures into cross-platform JSON-safe primitives."""
    if depth > MAX_CONFIG_DEPTH:
        msg = f"Configuration nesting depth exceeds maximum of {MAX_CONFIG_DEPTH}"
        raise ProvenanceError(msg)

    if value is None or isinstance(value, (bool, int, str)):
        return value

    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            msg = f"Non-finite float {value!r} cannot be canonically hashed"
            raise ProvenanceError(msg)
        return value

    if isinstance(value, PurePath):
        return value.as_posix()

    if isinstance(value, Mapping):
        canonical_map: dict[str, object] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                msg = f"Mapping keys must be str for canonical hashing, got {type(key).__name__}"
                raise ProvenanceError(msg)
            canonical_map[key] = _canonicalize_value(item, depth=depth + 1)
        return canonical_map

    if isinstance(value, (list, tuple)):
        return [_canonicalize_value(item, depth=depth + 1) for item in value]

    msg = f"Unsupported type for canonical config hashing: {type(value).__name__}"
    raise ProvenanceError(msg)


def _to_canonical_samav_config(
    cfg: SamavConfig | DictConfig | Mapping[str, object],
) -> SamavConfig:
    """Normalize SamavConfig, DictConfig, or Mapping inputs into a validated SamavConfig."""
    if isinstance(cfg, SamavConfig):
        return cfg

    raw_mapping: object
    if isinstance(cfg, DictConfig):
        try:
            raw_mapping = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
        except OmegaConfBaseException as exc:
            msg = f"Failed to resolve DictConfig for hashing: {exc}"
            raise ProvenanceError(msg) from exc
    elif isinstance(cfg, Mapping):
        raw_mapping = cfg
    else:
        msg = f"Expected SamavConfig, DictConfig, or Mapping, got {type(cfg).__name__}"
        raise ProvenanceError(msg)

    if not isinstance(raw_mapping, Mapping):
        msg = f"Resolved configuration root must be a mapping, got {type(raw_mapping).__name__}"
        raise ProvenanceError(msg)

    _assert_max_depth(raw_mapping)
    try:
        return SamavConfig.model_validate(dict(raw_mapping))
    except ValidationError as exc:
        msg = f"Invalid configuration payload for hashing: {exc}"
        raise ProvenanceError(msg) from exc


_DATASET_P1_S14_FIELD_NAMES: Final[tuple[str, ...]] = (
    "raw_sample_rate_hz",
    "openneuro_dataset_id",
    "license",
    "cardiac_source",
    "apply_eeg_car",
    "highpass_hz",
    "resting_baseline_min_sec",
    "excluded_subjects",
    "allow_variable_trials_per_subject",
    "min_trials_per_subject",
    "max_trials_per_subject",
    "expected_total_trials",
    "expected_unique_stimuli",
    "require_stimulus_bijection",
    "synthetic_stimulus_pool_size",
    "max_raw_files",
    "max_raw_file_bytes",
    "max_raw_total_bytes",
)
_DATASET_P1_S14_DEFAULTS: Final[dict[str, object]] = {
    name: DatasetConfig.model_fields[name].default for name in _DATASET_P1_S14_FIELD_NAMES
}


def _strip_default_p1_s14_dataset_fields(dumped: dict[str, object]) -> None:
    """Omit P1-S14 optional DatasetConfig fields at default values to preserve DEAP hashes."""
    dataset_obj = dumped.get("dataset")
    if not isinstance(dataset_obj, dict):
        return
    for key, default_val in _DATASET_P1_S14_DEFAULTS.items():
        if key in dataset_obj and dataset_obj[key] == default_val:
            del dataset_obj[key]
    channels = dataset_obj.get("channels")
    if isinstance(channels, (list, tuple)):
        for ch in channels:
            if isinstance(ch, dict) and ch.get("raw_name") is None:
                ch.pop("raw_name", None)


def hash_config(cfg: SamavConfig | DictConfig | Mapping[str, object]) -> str:
    """Compute a deterministic cross-platform SHA-256 hex digest for a configuration."""
    canonical_cfg = _to_canonical_samav_config(cfg)
    dumped = canonical_cfg.model_dump(mode="python")
    _strip_default_p1_s14_dataset_fields(dumped)
    normalized = _canonicalize_value(dumped)
    payload = json.dumps(
        normalized,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()
