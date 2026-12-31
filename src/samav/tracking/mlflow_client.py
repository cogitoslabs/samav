"""Protocol-isolated MLflow tracking client and provenance wrapper for SAMAV."""

import json
import logging
import math
import os
import re
import tempfile
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Final, Literal, Protocol

from omegaconf import OmegaConf
from pydantic import BaseModel, ConfigDict, Field

from samav.config.schema import (
    ENV_DEFAULT_ALIAS,
    MAX_TAG_VALUE_LENGTH,
    MAX_TRACKING_TAGS,
    MAX_TRACKING_TIMEOUT_SECONDS,
    SAFE_IDENTIFIER_PATTERN,
    ModelAlias,
    SamavConfig,
    SamavEnv,
    StrictPath,
    TrackingConfig,
)
from samav.config.schema import RESERVED_PROVENANCE_TAGS as RESERVED_PROVENANCE_TAGS
from samav.errors import TrackingError
from samav.utils.provenance import get_git_sha, hash_config, is_git_dirty

logger = logging.getLogger(__name__)

MAX_RUN_PARAMS: Final[int] = 384
MAX_PARAM_VALUE_LENGTH: Final[int] = 500
MAX_ARTIFACT_BYTES: Final[int] = 100 * 1024 * 1024
MODEL_VERSION_PATTERN: Final[str] = r"^[1-9][0-9]*$"

_SAFE_KEY_REGEX: Final[re.Pattern[str]] = re.compile(SAFE_IDENTIFIER_PATTERN)
_MODEL_VERSION_REGEX: Final[re.Pattern[str]] = re.compile(MODEL_VERSION_PATTERN)
_VALID_ALIASES: Final[frozenset[str]] = frozenset({"candidate", "staging", "champion"})


class TrackedRunRequest(BaseModel):
    """Validated inputs for starting a provenance-tracked MLflow run."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    config: SamavConfig
    tracking: TrackingConfig | None = None
    run_name: str | None = Field(default=None, pattern=SAFE_IDENTIFIER_PATTERN)
    tags: dict[str, str] = Field(default_factory=dict)
    repo_path: StrictPath | None = None
    parent_run_id: str | None = Field(default=None, pattern=SAFE_IDENTIFIER_PATTERN)
    git_sha_override: str | None = Field(default=None, min_length=1, max_length=64)
    git_dirty_override: bool | None = None
    config_hash_override: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")


class TrackedRunSummary(BaseModel):
    """Structured summary of a tracked MLflow run and its resolved provenance."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    run_id: str
    experiment_id: str
    experiment_name: str
    tracking_uri: str
    env: SamavEnv
    git_sha: str
    git_dirty: bool | None
    config_hash: str
    status: Literal["RUNNING", "FINISHED", "FAILED"]


class TrackedRunRecord(BaseModel):
    """Read-back representation of a persisted MLflow run."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    run_id: str
    experiment_id: str
    status: str
    tags: dict[str, str]
    params: dict[str, str]
    metrics: dict[str, float]
    artifact_paths: tuple[str, ...]


class TrackingBackend(Protocol):
    """Minimal vendor-agnostic protocol implemented by the MLflow SDK adapter."""

    def get_or_create_experiment(self, experiment_name: str) -> str: ...

    def start_run(
        self,
        experiment_id: str,
        *,
        run_name: str | None,
        tags: Mapping[str, str],
    ) -> str: ...

    def log_params(self, run_id: str, params: Mapping[str, str]) -> None: ...

    def log_metric(
        self,
        run_id: str,
        key: str,
        value: float,
        *,
        step: int | None = None,
    ) -> None: ...

    def log_artifact(
        self,
        run_id: str,
        local_path: Path,
        *,
        artifact_path: str | None = None,
    ) -> None: ...

    def set_terminated(self, run_id: str, status: Literal["FINISHED", "FAILED"]) -> None: ...

    def register_run_model_version(
        self,
        model_name: str,
        run_id: str,
        artifact_subpath: str,
        *,
        tags: Mapping[str, str] | None = None,
        description: str | None = None,
    ) -> str: ...

    def set_registered_model_alias(self, model_name: str, alias: str, version: str) -> None: ...

    def get_run(self, run_id: str) -> TrackedRunRecord: ...


def _resolve_backend(tracking_uri: str, timeout_seconds: int) -> TrackingBackend:
    """Lazily instantiate the concrete MLflow backend without top-level SDK coupling."""
    from samav.tracking._mlflow_adapter import MlflowTrackingBackend

    return MlflowTrackingBackend(tracking_uri=tracking_uri, timeout_seconds=timeout_seconds)


def _close_owned_backend(backend: TrackingBackend) -> None:
    """Close an internally constructed backend if it exposes a close() hook."""
    close_fn = getattr(backend, "close", None)
    if callable(close_fn):
        close_fn()


def _validate_identifier(value: str, *, label: str) -> str:
    """Validate an identifier key/name against SAFE_IDENTIFIER_PATTERN."""
    if not isinstance(value, str) or not _SAFE_KEY_REGEX.fullmatch(value):
        msg = f"Invalid {label} {value!r}: must match {SAFE_IDENTIFIER_PATTERN}"
        raise TrackingError(msg)
    return value


def _validate_user_tags(tags: Mapping[str, str], *, source: str) -> dict[str, str]:
    """Validate user-supplied tracking tags and reject reserved provenance collisions."""
    if len(tags) > MAX_TRACKING_TAGS:
        msg = f"{source} exceeds maximum of {MAX_TRACKING_TAGS} tags"
        raise TrackingError(msg)

    validated: dict[str, str] = {}
    for key, raw_val in tags.items():
        _validate_identifier(key, label=f"{source} key")
        if key in RESERVED_PROVENANCE_TAGS:
            msg = f"{source} cannot override reserved provenance tag {key!r}"
            raise TrackingError(msg)
        if not isinstance(raw_val, str):
            msg = f"{source} tag {key!r} must be str, got {type(raw_val).__name__}"
            raise TrackingError(msg)
        if "\x00" in raw_val or any(ord(ch) < 32 for ch in raw_val):
            msg = f"{source} tag {key!r} contains null bytes or control characters"
            raise TrackingError(msg)
        stripped = raw_val.strip()
        if not stripped:
            msg = f"{source} tag {key!r} must not be blank"
            raise TrackingError(msg)
        if len(stripped) > MAX_TAG_VALUE_LENGTH:
            msg = f"{source} tag {key!r} exceeds {MAX_TAG_VALUE_LENGTH} characters"
            raise TrackingError(msg)
        validated[key] = stripped
    return validated


def _format_param_scalar(value: object, *, key: str) -> str:
    """Convert a scalar config or parameter value into a bounded, control-free string."""
    if isinstance(value, bool):
        text = "true" if value else "false"
    elif value is None:
        text = "null"
    elif isinstance(value, int):
        text = str(value)
    elif isinstance(value, float):
        if not math.isfinite(value):
            msg = f"Parameter {key!r} must be finite, got {value!r}"
            raise TrackingError(msg)
        text = repr(value)
    elif isinstance(value, str):
        if "\x00" in value or any(ord(ch) < 32 for ch in value):
            msg = f"Parameter {key!r} contains null bytes or control characters"
            raise TrackingError(msg)
        text = value
    else:
        msg = f"Parameter {key!r} must be a scalar value, got {type(value).__name__}"
        raise TrackingError(msg)

    if len(text) > MAX_PARAM_VALUE_LENGTH:
        return text[: MAX_PARAM_VALUE_LENGTH - 3] + "..."
    return text


def _flatten_mapping(
    mapping: Mapping[str, object],
    *,
    prefix: str = "",
    out: dict[str, str] | None = None,
) -> dict[str, str]:
    """Flatten nested config mappings deterministically into dot-separated scalar params."""
    target = out if out is not None else {}
    for key in sorted(mapping):
        val = mapping[key]
        full_key = f"{prefix}.{key}" if prefix else key
        if isinstance(val, Mapping):
            str_map = {str(k): v for k, v in val.items()}
            _flatten_mapping(str_map, prefix=full_key, out=target)
        elif isinstance(val, (list, tuple)):
            if len(target) >= MAX_RUN_PARAMS:
                msg = f"Flattened run parameters exceed maximum of {MAX_RUN_PARAMS}"
                raise TrackingError(msg)
            serialized = json.dumps(val, sort_keys=True, separators=(",", ":"))
            target[full_key] = _format_param_scalar(serialized, key=full_key)
        else:
            if len(target) >= MAX_RUN_PARAMS:
                msg = f"Flattened run parameters exceed maximum of {MAX_RUN_PARAMS}"
                raise TrackingError(msg)
            target[full_key] = _format_param_scalar(val, key=full_key)
    return target


def _validate_metric_value(key: str, value: float, step: int | None) -> float:
    """Validate metric key, finite numeric value (no bool), and non-negative step."""
    _validate_identifier(key, label="metric key")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        msg = f"Metric {key!r} value must be int or float, got {type(value).__name__}"
        raise TrackingError(msg)
    numeric = float(value)
    if not math.isfinite(numeric):
        msg = f"Metric {key!r} must be finite, got {value!r}"
        raise TrackingError(msg)
    if step is not None and (isinstance(step, bool) or not isinstance(step, int) or step < 0):
        msg = f"Metric {key!r} step must be a non-negative int, got {step!r}"
        raise TrackingError(msg)
    return numeric


def _validate_artifact_path(local_path: Path, artifact_path: str | None) -> Path:
    """Validate local artifact file existence, symlink safety, byte limit, and sub-path."""
    if not isinstance(local_path, Path):
        msg = f"local_path must be a Path, got {type(local_path).__name__}"
        raise TrackingError(msg)
    if local_path.is_symlink():
        msg = f"Refusing symlink artifact path: {local_path}"
        raise TrackingError(msg)
    if not local_path.exists():
        msg = f"Artifact file does not exist: {local_path}"
        raise TrackingError(msg)
    if not local_path.is_file():
        msg = f"Artifact path must be a regular file, not a directory: {local_path}"
        raise TrackingError(msg)

    resolved = local_path.resolve()
    size_bytes = resolved.stat().st_size
    if size_bytes > MAX_ARTIFACT_BYTES:
        msg = (
            f"Artifact {resolved} exceeds maximum size of {MAX_ARTIFACT_BYTES} bytes "
            f"({size_bytes} bytes)"
        )
        raise TrackingError(msg)

    if artifact_path is not None:
        if not artifact_path.strip():
            msg = "artifact_path must not be blank when provided"
            raise TrackingError(msg)
        if "\x00" in artifact_path or any(ord(ch) < 32 for ch in artifact_path):
            msg = "artifact_path contains null bytes or control characters"
            raise TrackingError(msg)
        if artifact_path.startswith(("/", "\\")) or ".." in Path(artifact_path).parts:
            msg = f"Invalid relative artifact_path: {artifact_path!r}"
            raise TrackingError(msg)

    return resolved


class TrackedRunHandle:
    """Active tracking handle yielded inside ``mlflow_run``."""

    def __init__(self, summary: TrackedRunSummary, backend: TrackingBackend) -> None:
        self._summary = summary
        self._backend = backend

    @property
    def summary(self) -> TrackedRunSummary:
        """Return the immutable run summary snapshot."""
        return self._summary

    @property
    def backend(self) -> TrackingBackend:
        """Return the active tracking backend for nested child runs."""
        return self._backend

    def _update_status(self, status: Literal["RUNNING", "FINISHED", "FAILED"]) -> None:
        self._summary = self._summary.model_copy(update={"status": status})

    def log_metric(self, key: str, value: float, *, step: int | None = None) -> None:
        """Validate and log a single finite scalar metric."""
        numeric = _validate_metric_value(key, value, step)
        self._backend.log_metric(self._summary.run_id, key, numeric, step=step)

    def log_metrics(self, metrics: Mapping[str, float], *, step: int | None = None) -> None:
        """Validate all metrics in the batch first, then log in sorted key order."""
        validated: list[tuple[str, float]] = []
        for key in sorted(metrics):
            validated.append((key, _validate_metric_value(key, metrics[key], step)))
        for key, numeric in validated:
            self._backend.log_metric(self._summary.run_id, key, numeric, step=step)

    def log_param(self, key: str, value: object) -> None:
        """Validate and log a single scalar parameter."""
        _validate_identifier(key, label="param key")
        formatted = _format_param_scalar(value, key=key)
        self._backend.log_params(self._summary.run_id, {key: formatted})

    def log_artifact(self, local_path: Path, *, artifact_path: str | None = None) -> None:
        """Validate and upload a bounded regular file artifact."""
        resolved = _validate_artifact_path(local_path, artifact_path)
        self._backend.log_artifact(self._summary.run_id, resolved, artifact_path=artifact_path)


@contextmanager
def mlflow_run(
    request: TrackedRunRequest,
    *,
    backend: TrackingBackend | None = None,
) -> Iterator[TrackedRunHandle]:
    """Open a provenance-tagged MLflow run, upload resolved config, and finalize status."""
    if os.environ.get("SAMAV_SKIP_CLOUD", "").strip().lower() in {"1", "true", "yes"}:
        msg = "mlflow_run blocked because SAMAV_SKIP_CLOUD=1 is set in the environment"
        raise TrackingError(msg)

    effective_tracking = request.tracking or request.config.tracking
    if effective_tracking is None:
        msg = "TrackingConfig is required via request.tracking or request.config.tracking"
        raise TrackingError(msg)

    effective_config = (
        request.config.model_copy(update={"tracking": effective_tracking})
        if request.tracking is not None and request.tracking != request.config.tracking
        else request.config
    )

    default_tags = _validate_user_tags(
        effective_tracking.default_tags,
        source="effective_tracking.default_tags",
    )
    request_tags = _validate_user_tags(request.tags, source="request.tags")
    if len({**default_tags, **request_tags}) > MAX_TRACKING_TAGS:
        msg = f"Combined user tags exceed maximum of {MAX_TRACKING_TAGS}"
        raise TrackingError(msg)

    git_sha = (
        request.git_sha_override
        if request.git_sha_override is not None
        else get_git_sha(request.repo_path)
    )
    git_dirty = (
        request.git_dirty_override
        if request.git_dirty_override is not None
        else is_git_dirty(request.repo_path)
    )
    config_hash = (
        request.config_hash_override
        if request.config_hash_override is not None
        else hash_config(effective_config)
    )

    if git_dirty is True:
        logger.warning("Git working tree is dirty; logged results may not be reproducible")

    git_dirty_str = "true" if git_dirty is True else ("false" if git_dirty is False else "unknown")
    merged_tags: dict[str, str] = {
        **default_tags,
        **request_tags,
        "env": effective_tracking.env,
        "git_sha": git_sha,
        "git_dirty": git_dirty_str,
        "config_hash": config_hash,
        "phase": effective_config.experiment.phase,
        "release": effective_config.experiment.release,
    }
    if request.parent_run_id is not None:
        merged_tags["mlflow.parentRunId"] = request.parent_run_id

    dumped_config = effective_config.model_dump(mode="json")
    flat_params = _flatten_mapping(dumped_config)
    yaml_text = OmegaConf.to_yaml(OmegaConf.create(dumped_config), sort_keys=True)

    active_backend = (
        backend
        if backend is not None
        else _resolve_backend(
            effective_tracking.tracking_uri,
            effective_tracking.http_request_timeout_seconds,
        )
    )

    try:
        experiment_id = active_backend.get_or_create_experiment(effective_tracking.experiment_name)
        run_id = active_backend.start_run(
            experiment_id,
            run_name=request.run_name,
            tags=merged_tags,
        )

        summary = TrackedRunSummary(
            run_id=run_id,
            experiment_id=experiment_id,
            experiment_name=effective_tracking.experiment_name,
            tracking_uri=effective_tracking.tracking_uri,
            env=effective_tracking.env,
            git_sha=git_sha,
            git_dirty=git_dirty,
            config_hash=config_hash,
            status="RUNNING",
        )
        handle = TrackedRunHandle(summary=summary, backend=active_backend)

        try:
            if flat_params:
                active_backend.log_params(run_id, flat_params)
            with tempfile.TemporaryDirectory() as tmp_dir:
                resolved_yaml_path = Path(tmp_dir) / "resolved_config.yaml"
                resolved_yaml_path.write_text(yaml_text, encoding="utf-8")
                active_backend.log_artifact(run_id, resolved_yaml_path, artifact_path="config")
            yield handle
        except BaseException:
            try:
                active_backend.set_terminated(run_id, "FAILED")
                handle._update_status("FAILED")
            except TrackingError:
                logger.exception(
                    "Failed to mark MLflow run %s as FAILED during error cleanup", run_id
                )
            raise
        else:
            active_backend.set_terminated(run_id, "FINISHED")
            handle._update_status("FINISHED")
    finally:
        if backend is None:
            _close_owned_backend(active_backend)


def _validate_timeout(timeout_seconds: int) -> int:
    """Ensure tracking timeout is an integer in [1, MAX_TRACKING_TIMEOUT_SECONDS]."""
    if (
        isinstance(timeout_seconds, bool)
        or not isinstance(timeout_seconds, int)
        or timeout_seconds < 1
        or timeout_seconds > MAX_TRACKING_TIMEOUT_SECONDS
    ):
        msg = (
            f"timeout_seconds must be an int in [1, {MAX_TRACKING_TIMEOUT_SECONDS}], "
            f"got {timeout_seconds!r}"
        )
        raise TrackingError(msg)
    return timeout_seconds


def get_tracked_run(
    tracking_uri: str,
    run_id: str,
    *,
    timeout_seconds: int = 30,
    backend: TrackingBackend | None = None,
) -> TrackedRunRecord:
    """Read back a persisted MLflow run without requiring callers to import mlflow."""
    if not isinstance(run_id, str) or not run_id.strip():
        msg = "run_id must be a non-empty string"
        raise TrackingError(msg)
    validated_timeout = _validate_timeout(timeout_seconds)
    active_backend = (
        backend if backend is not None else _resolve_backend(tracking_uri, validated_timeout)
    )
    try:
        return active_backend.get_run(run_id)
    finally:
        if backend is None:
            _close_owned_backend(active_backend)


def resolve_alias_for_env(env: SamavEnv) -> ModelAlias:
    """Return the canonical MLflow 3.x Model Registry alias for an environment."""
    if env not in ENV_DEFAULT_ALIAS:
        msg = f"Unsupported SAMAV environment {env!r}"
        raise TrackingError(msg)
    return ENV_DEFAULT_ALIAS[env]


def normalize_model_alias(alias: str) -> ModelAlias:
    """Strip at most one leading '@' and validate membership in ModelAlias."""
    if not isinstance(alias, str):
        msg = f"alias must be str, got {type(alias).__name__}"
        raise TrackingError(msg)
    stripped = alias.strip()
    candidate = stripped.removeprefix("@")
    if candidate == "candidate":
        return "candidate"
    if candidate == "staging":
        return "staging"
    if candidate == "champion":
        return "champion"
    msg = f"Unsupported model alias {alias!r}; expected one of {sorted(_VALID_ALIASES)}"
    raise TrackingError(msg)


def set_model_alias(
    tracking_uri: str,
    model_name: str,
    version: str,
    alias: str,
    *,
    timeout_seconds: int = 30,
    backend: TrackingBackend | None = None,
) -> ModelAlias:
    """Validate model version/alias and bind the normalized MLflow 3.x Model Registry alias."""
    _validate_identifier(model_name, label="model_name")
    if not isinstance(version, str) or not _MODEL_VERSION_REGEX.fullmatch(version):
        msg = f"Invalid model version {version!r}: expected positive integer string"
        raise TrackingError(msg)
    normalized = normalize_model_alias(alias)
    validated_timeout = _validate_timeout(timeout_seconds)
    active_backend = (
        backend if backend is not None else _resolve_backend(tracking_uri, validated_timeout)
    )
    try:
        active_backend.set_registered_model_alias(model_name, normalized, version)
    finally:
        if backend is None:
            _close_owned_backend(active_backend)
    return normalized


class ChampionRegistrationResult(BaseModel):
    """Structured result of a guarded MLflow 3.x @champion model promotion."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    run_id: str = Field(min_length=1, max_length=128)
    model_name: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)
    version: str = Field(pattern=MODEL_VERSION_PATTERN)
    alias: ModelAlias


def _validate_artifact_subpath(artifact_subpath: str) -> str:
    if not isinstance(artifact_subpath, str) or not artifact_subpath.strip():
        msg = "artifact_subpath must be a non-empty relative POSIX path"
        raise TrackingError(msg)
    if "\x00" in artifact_subpath or any(ord(ch) < 32 for ch in artifact_subpath):
        msg = "artifact_subpath contains null bytes or control characters"
        raise TrackingError(msg)
    if "\\" in artifact_subpath or artifact_subpath.startswith("/") or ":" in artifact_subpath:
        msg = f"Invalid relative artifact_subpath: {artifact_subpath!r}"
        raise TrackingError(msg)
    if ".." in Path(artifact_subpath).parts:
        msg = f"artifact_subpath must not contain traversal segments: {artifact_subpath!r}"
        raise TrackingError(msg)
    return artifact_subpath.strip("/")


def register_champion_teacher(
    *,
    handle: TrackedRunHandle,
    model_name: str,
    artifact_subpath: str,
    is_synthetic: bool,
    gate1_overall_passed: bool,
    bundle_status: Literal["champion", "diagnostic_only"],
    tags: Mapping[str, str] | None = None,
    description: str | None = None,
    existing_version: str | None = None,
) -> ChampionRegistrationResult:
    """Register (or reuse existing_version) and bind @champion alias with hard Gate 1 guards."""
    if os.environ.get("SAMAV_SKIP_CLOUD", "").strip().lower() in {"1", "true", "yes"}:
        msg = "Refusing @champion promotion because SAMAV_SKIP_CLOUD=1 is set in the environment"
        raise TrackingError(msg)
    if is_synthetic:
        msg = "Refusing @champion promotion on synthetic data"
        raise TrackingError(msg)
    if not gate1_overall_passed or bundle_status != "champion":
        msg = "Refusing @champion promotion when Gate 1 has not passed"
        raise TrackingError(msg)

    _validate_identifier(model_name, label="model_name")
    clean_subpath = _validate_artifact_subpath(artifact_subpath)
    validated_tags = _validate_user_tags(tags, source="champion_tags") if tags is not None else {}

    if existing_version is not None:
        if not _MODEL_VERSION_REGEX.fullmatch(existing_version):
            msg = f"Invalid model version {existing_version!r}: expected positive integer string"
            raise TrackingError(msg)
        version = existing_version
    else:
        version = handle.backend.register_run_model_version(
            model_name,
            handle.summary.run_id,
            clean_subpath,
            tags=validated_tags,
            description=description,
        )
        if not isinstance(version, str) or not _MODEL_VERSION_REGEX.fullmatch(version):
            msg = f"Invalid model version {version!r} returned by tracking backend"
            raise TrackingError(msg)

    handle.backend.set_registered_model_alias(model_name, "champion", version)
    return ChampionRegistrationResult(
        run_id=handle.summary.run_id,
        model_name=model_name,
        version=version,
        alias="champion",
    )
