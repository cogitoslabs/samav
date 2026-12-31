"""Thin MLflow SDK adapter implementing TrackingBackend.

This is the ONLY module in the repository permitted to import ``mlflow``.
"""

import os
import threading
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Final, Literal
from urllib.parse import unquote

from mlflow.entities import Param
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient
from pydantic import ValidationError

from samav.config.schema import MAX_TRACKING_TIMEOUT_SECONDS, TrackingConfig
from samav.errors import TrackingError
from samav.tracking.mlflow_client import TrackedRunRecord

_MAX_MLFLOW_BATCH_PARAMS: Final[int] = 100
_TIMEOUT_ENV_KEY: Final[str] = "MLFLOW_HTTP_REQUEST_TIMEOUT"
_TIMEOUT_ENV_LOCK = threading.Lock()


@contextmanager
def _scoped_http_timeout(timeout_seconds: int) -> Iterator[None]:
    """Apply MLFLOW_HTTP_REQUEST_TIMEOUT safely under a lock without permanent mutation."""
    with _TIMEOUT_ENV_LOCK:
        previous = os.environ.get(_TIMEOUT_ENV_KEY)
        os.environ[_TIMEOUT_ENV_KEY] = str(timeout_seconds)
        try:
            yield
        finally:
            if previous is None:
                os.environ.pop(_TIMEOUT_ENV_KEY, None)
            else:
                os.environ[_TIMEOUT_ENV_KEY] = previous


def _validate_tracking_uri(tracking_uri: str) -> str:
    """Reuse TrackingConfig URI rules to reject unsafe schemes or credentials."""
    try:
        validated = TrackingConfig(
            env="dev",
            tracking_uri=tracking_uri,
            experiment_name="validation",
            model_registry_alias="candidate",
            http_request_timeout_seconds=30,
        )
    except ValidationError as exc:
        msg = f"Invalid tracking_uri {tracking_uri!r}: {exc}"
        raise TrackingError(msg) from exc
    return validated.tracking_uri


class MlflowTrackingBackend:
    """Concrete TrackingBackend backed by a per-instance MlflowClient."""

    def __init__(self, tracking_uri: str, timeout_seconds: int = 30) -> None:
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

        self._tracking_uri = _validate_tracking_uri(tracking_uri)
        self._timeout_seconds = timeout_seconds
        try:
            with _scoped_http_timeout(self._timeout_seconds):
                self._client = MlflowClient(tracking_uri=self._tracking_uri)
        except MlflowException as exc:
            msg = f"Failed to initialize MlflowClient for {self._tracking_uri}: {exc}"
            raise TrackingError(msg) from exc

    def _sqlite_artifact_location(self) -> str | None:
        """Colocate artifacts beside local SQLite DBs instead of polluting CWD ./mlruns."""
        if not self._tracking_uri.lower().startswith("sqlite:///"):
            return None
        raw_path = unquote(self._tracking_uri[len("sqlite:///") :])
        if raw_path == ":memory:":
            return None
        return (Path(raw_path).resolve().parent / "mlartifacts").as_uri()

    def get_or_create_experiment(self, experiment_name: str) -> str:
        """Fetch an active experiment ID by name or create it if absent."""
        try:
            with _scoped_http_timeout(self._timeout_seconds):
                existing = self._client.get_experiment_by_name(experiment_name)
                if existing is not None:
                    if existing.lifecycle_stage == "deleted":
                        msg = f"MLflow experiment {experiment_name!r} is in deleted state"
                        raise TrackingError(msg)
                    return str(existing.experiment_id)
                artifact_location = self._sqlite_artifact_location()
                if artifact_location is not None:
                    return str(
                        self._client.create_experiment(
                            experiment_name,
                            artifact_location=artifact_location,
                        )
                    )
                return str(self._client.create_experiment(experiment_name))
        except MlflowException as exc:
            msg = f"Failed to resolve MLflow experiment {experiment_name!r}: {exc}"
            raise TrackingError(msg) from exc

    def close(self) -> None:
        """Dispose pooled SQLAlchemy connections if present (releases Windows SQLite locks)."""
        tracking_client = getattr(self._client, "_tracking_client", None)
        store = getattr(tracking_client, "store", None)
        engine = getattr(store, "engine", None)
        dispose_fn = getattr(engine, "dispose", None)
        if callable(dispose_fn):
            dispose_fn()

    def start_run(
        self,
        experiment_id: str,
        *,
        run_name: str | None,
        tags: Mapping[str, str],
    ) -> str:
        """Create and return a new MLflow run ID."""
        try:
            with _scoped_http_timeout(self._timeout_seconds):
                run = self._client.create_run(
                    experiment_id=experiment_id,
                    run_name=run_name,
                    tags=dict(tags),
                )
                return str(run.info.run_id)
        except MlflowException as exc:
            msg = f"Failed to start MLflow run in experiment {experiment_id!r}: {exc}"
            raise TrackingError(msg) from exc

    def log_params(self, run_id: str, params: Mapping[str, str]) -> None:
        """Log scalar parameters in deterministic batches within MLflow limits."""
        items = [Param(key, str(val)) for key, val in sorted(params.items())]
        if not items:
            return
        try:
            with _scoped_http_timeout(self._timeout_seconds):
                for idx in range(0, len(items), _MAX_MLFLOW_BATCH_PARAMS):
                    chunk = items[idx : idx + _MAX_MLFLOW_BATCH_PARAMS]
                    self._client.log_batch(run_id=run_id, params=chunk, synchronous=True)
        except MlflowException as exc:
            msg = f"Failed to log parameters for MLflow run {run_id!r}: {exc}"
            raise TrackingError(msg) from exc

    def log_metric(
        self,
        run_id: str,
        key: str,
        value: float,
        *,
        step: int | None = None,
    ) -> None:
        """Log a single synchronous metric value."""
        try:
            with _scoped_http_timeout(self._timeout_seconds):
                self._client.log_metric(
                    run_id=run_id,
                    key=key,
                    value=value,
                    step=step,
                    synchronous=True,
                )
        except MlflowException as exc:
            msg = f"Failed to log metric {key!r} for MLflow run {run_id!r}: {exc}"
            raise TrackingError(msg) from exc

    def log_artifact(
        self,
        run_id: str,
        local_path: Path,
        *,
        artifact_path: str | None = None,
    ) -> None:
        """Upload a local artifact file to the MLflow run artifact store."""
        try:
            with _scoped_http_timeout(self._timeout_seconds):
                self._client.log_artifact(
                    run_id=run_id,
                    local_path=str(local_path),
                    artifact_path=artifact_path,
                )
        except MlflowException as exc:
            msg = f"Failed to log artifact {local_path} for MLflow run {run_id!r}: {exc}"
            raise TrackingError(msg) from exc

    def set_terminated(self, run_id: str, status: Literal["FINISHED", "FAILED"]) -> None:
        """Mark an MLflow run as FINISHED or FAILED."""
        try:
            with _scoped_http_timeout(self._timeout_seconds):
                self._client.set_terminated(run_id=run_id, status=status)
        except MlflowException as exc:
            msg = f"Failed to terminate MLflow run {run_id!r} with status {status!r}: {exc}"
            raise TrackingError(msg) from exc

    def register_run_model_version(
        self,
        model_name: str,
        run_id: str,
        artifact_subpath: str,
        *,
        tags: Mapping[str, str] | None = None,
        description: str | None = None,
    ) -> str:
        """Ensure registered model exists (race-safe) and create a version for run artifacts."""
        try:
            with _scoped_http_timeout(self._timeout_seconds):
                try:
                    self._client.get_registered_model(model_name)
                except MlflowException as exc:
                    if exc.error_code != "RESOURCE_DOES_NOT_EXIST":
                        raise
                    try:
                        self._client.create_registered_model(
                            name=model_name,
                            description=description,
                        )
                    except MlflowException as create_exc:
                        if create_exc.error_code != "RESOURCE_ALREADY_EXISTS":
                            raise
                run = self._client.get_run(run_id)
                artifact_uri = str(run.info.artifact_uri).rstrip("/")
                subpath = artifact_subpath.lstrip("/")
                source = f"{artifact_uri}/{subpath}"
                mv = self._client.create_model_version(
                    name=model_name,
                    source=source,
                    run_id=run_id,
                    tags=dict(tags) if tags else None,
                    description=description,
                )
                return str(mv.version)
        except MlflowException as exc:
            msg = (
                f"Failed to register model version {model_name!r} "
                f"from run {run_id!r} ({artifact_subpath}): {exc}"
            )
            raise TrackingError(msg) from exc

    def set_registered_model_alias(self, model_name: str, alias: str, version: str) -> None:
        """Bind a Model Registry alias to a registered model version."""
        try:
            with _scoped_http_timeout(self._timeout_seconds):
                self._client.set_registered_model_alias(
                    name=model_name,
                    alias=alias,
                    version=version,
                )
        except MlflowException as exc:
            msg = f"Failed to set model alias {alias!r} on {model_name!r} v{version}: {exc}"
            raise TrackingError(msg) from exc

    def _collect_artifact_paths(self, run_id: str, prefix: str | None = None) -> list[str]:
        """Recursively enumerate non-directory artifact paths for a run."""
        collected: list[str] = []
        entries = self._client.list_artifacts(run_id=run_id, path=prefix)
        for entry in entries:
            entry_path = str(entry.path)
            if entry.is_dir:
                collected.extend(self._collect_artifact_paths(run_id, prefix=entry_path))
            else:
                collected.append(entry_path)
        return collected

    def get_run(self, run_id: str) -> TrackedRunRecord:
        """Fetch persisted metadata, tags, params, metrics, and artifact paths for a run."""
        try:
            with _scoped_http_timeout(self._timeout_seconds):
                run = self._client.get_run(run_id)
                artifact_paths = tuple(sorted(self._collect_artifact_paths(run_id)))
        except MlflowException as exc:
            msg = f"Failed to read MLflow run {run_id!r}: {exc}"
            raise TrackingError(msg) from exc

        return TrackedRunRecord(
            run_id=str(run.info.run_id),
            experiment_id=str(run.info.experiment_id),
            status=str(run.info.status),
            tags={str(k): str(v) for k, v in run.data.tags.items()},
            params={str(k): str(v) for k, v in run.data.params.items()},
            metrics={str(k): float(v) for k, v in run.data.metrics.items()},
            artifact_paths=artifact_paths,
        )
