"""Offline unit and SQLite integration tests for samav.tracking and verify_tracking.py."""

import json
import logging
import math
import os
import shutil
import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import Literal, cast

import pytest
import verify_tracking

from samav.config.loader import ConfigLoadRequest, load_config
from samav.config.schema import SamavConfig, SamavEnv, TrackingConfig
from samav.errors import ProvenanceError, TrackingError
from samav.tracking import (
    MAX_ARTIFACT_BYTES,
    TrackedRunRecord,
    TrackedRunRequest,
    get_tracked_run,
    mlflow_run,
    normalize_model_alias,
    resolve_alias_for_env,
    set_model_alias,
)
from samav.tracking import mlflow_client as mlflow_client_mod
from samav.tracking._mlflow_adapter import MlflowTrackingBackend, _scoped_http_timeout
from samav.utils.provenance import hash_config, is_git_dirty

REPO_ROOT = Path(__file__).resolve().parents[1]
LIVE_CONFIG_DIR = REPO_ROOT / "configs"


class _FakeTrackingBackend:
    """In-memory TrackingBackend double for fast validation and alias testing."""

    def __init__(self) -> None:
        self.experiments: dict[str, str] = {}
        self.runs: dict[str, dict[str, object]] = {}
        self.aliases: list[tuple[str, str, str]] = []
        self.terminated_statuses: list[tuple[str, str]] = []

    def get_or_create_experiment(self, experiment_name: str) -> str:
        if experiment_name not in self.experiments:
            self.experiments[experiment_name] = str(len(self.experiments) + 1)
        return self.experiments[experiment_name]

    def start_run(
        self,
        experiment_id: str,
        *,
        run_name: str | None,
        tags: Mapping[str, str],
    ) -> str:
        run_id = f"run-{len(self.runs) + 1}"
        self.runs[run_id] = {
            "experiment_id": experiment_id,
            "run_name": run_name,
            "tags": dict(tags),
            "params": {},
            "metrics": {},
            "artifacts": [],
            "status": "RUNNING",
        }
        return run_id

    def log_params(self, run_id: str, params: Mapping[str, str]) -> None:
        param_map = self.runs[run_id]["params"]
        if isinstance(param_map, dict):
            param_map.update(params)

    def log_metric(
        self,
        run_id: str,
        key: str,
        value: float,
        *,
        step: int | None = None,
    ) -> None:
        metric_map = self.runs[run_id]["metrics"]
        if isinstance(metric_map, dict):
            metric_map[key] = value

    def log_artifact(
        self,
        run_id: str,
        local_path: Path,
        *,
        artifact_path: str | None = None,
    ) -> None:
        artifacts = self.runs[run_id]["artifacts"]
        if isinstance(artifacts, list):
            rel = f"{artifact_path}/{local_path.name}" if artifact_path else local_path.name
            artifacts.append(rel)

    def set_terminated(self, run_id: str, status: Literal["FINISHED", "FAILED"]) -> None:
        self.runs[run_id]["status"] = status
        self.terminated_statuses.append((run_id, status))

    def register_run_model_version(
        self,
        model_name: str,
        run_id: str,
        artifact_subpath: str,
        *,
        tags: Mapping[str, str] | None = None,
        description: str | None = None,
    ) -> str:
        _ = (model_name, run_id, artifact_subpath, tags, description)
        return "1"

    def set_registered_model_alias(self, model_name: str, alias: str, version: str) -> None:
        self.aliases.append((model_name, alias, version))

    def get_run(self, run_id: str) -> TrackedRunRecord:
        entry = self.runs[run_id]
        raw_tags = entry["tags"]
        raw_params = entry["params"]
        raw_metrics = entry["metrics"]
        raw_artifacts = entry["artifacts"]
        return TrackedRunRecord(
            run_id=run_id,
            experiment_id=str(entry["experiment_id"]),
            status=str(entry["status"]),
            tags=dict(raw_tags) if isinstance(raw_tags, dict) else {},
            params=dict(raw_params) if isinstance(raw_params, dict) else {},
            metrics=dict(raw_metrics) if isinstance(raw_metrics, dict) else {},
            artifact_paths=tuple(raw_artifacts) if isinstance(raw_artifacts, list) else (),
        )


def _load_live_cfg() -> SamavConfig:
    """Load the repository live Hydra configuration."""
    return load_config(ConfigLoadRequest(config_dir=LIVE_CONFIG_DIR))


def test_sqlite_mlflow_run_integration_and_readback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Execute a real offline MLflow SQLite run and read back tags, params, metrics, artifacts."""
    monkeypatch.setenv("SAMAV_GIT_SHA", "0123456789abcdef0123456789abcdef01234567")
    db_dir = tmp_path / "space dir"
    db_dir.mkdir(parents=True)
    sqlite_uri = verify_tracking.build_sqlite_tracking_uri(db_dir / "mlflow.db")

    base_cfg = _load_live_cfg()
    assert base_cfg.tracking is not None
    override_tracking = base_cfg.tracking.model_copy(
        update={
            "tracking_uri": sqlite_uri,
            "experiment_name": "offline-sqlite-exp",
        }
    )
    expected_cfg = base_cfg.model_copy(update={"tracking": override_tracking})
    expected_hash = hash_config(expected_cfg)

    sample_artifact = tmp_path / "metrics_note.txt"
    sample_artifact.write_text("offline-artifact-payload\n", encoding="utf-8")

    with mlflow_run(
        TrackedRunRequest(
            config=base_cfg,
            tracking=override_tracking,
            run_name="sqlite-smoke",
            tags={"custom_tag": "offline"},
        )
    ) as run:
        initial_status = run.summary.status
        assert initial_status == "RUNNING"
        assert run.summary.tracking_uri == sqlite_uri
        assert run.summary.config_hash == expected_hash
        run.log_metric("val_loss", 0.25, step=1)
        run.log_metrics({"acc": 0.9, "f1": 0.88}, step=1)
        run.log_param("extra_param", "enabled")
        run.log_artifact(sample_artifact, artifact_path="notes")

    assert run.summary.status == "FINISHED"
    record = get_tracked_run(sqlite_uri, run.summary.run_id)
    assert record.status == "FINISHED"
    assert record.tags["env"] == "dev"
    assert record.tags["git_sha"] == "0123456789abcdef0123456789abcdef01234567"
    assert record.tags["git_dirty"] in {"true", "false", "unknown"}
    assert record.tags["config_hash"] == expected_hash
    assert record.tags["phase"] == base_cfg.experiment.phase
    assert record.tags["release"] == base_cfg.experiment.release
    assert record.tags["story_id"] == "P1-S02"
    assert record.tags["dataset"] == "synthetic"
    assert record.tags["custom_tag"] == "offline"
    assert record.params["tracking.experiment_name"] == "offline-sqlite-exp"
    assert record.params["extra_param"] == "enabled"
    assert record.metrics["val_loss"] == pytest.approx(0.25)
    assert record.metrics["acc"] == pytest.approx(0.9)
    assert record.metrics["f1"] == pytest.approx(0.88)
    assert "config/resolved_config.yaml" in record.artifact_paths
    assert "notes/metrics_note.txt" in record.artifact_paths


def test_sqlite_mlflow_run_marks_failed_on_exception(tmp_path: Path) -> None:
    """An exception inside mlflow_run marks the persisted MLflow run FAILED and re-raises."""
    sqlite_uri = verify_tracking.build_sqlite_tracking_uri(tmp_path / "fail.db")
    cfg = _load_live_cfg()
    assert cfg.tracking is not None
    tracking = cfg.tracking.model_copy(update={"tracking_uri": sqlite_uri})

    captured_run_id = ""
    with (
        pytest.raises(RuntimeError, match="boom"),
        mlflow_run(TrackedRunRequest(config=cfg, tracking=tracking)) as run,
    ):
        captured_run_id = run.summary.run_id
        raise RuntimeError("boom")

    record = get_tracked_run(sqlite_uri, captured_run_id)
    assert record.status == "FAILED"


def test_is_git_dirty_and_dirty_tree_warning(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify is_git_dirty() on clean/dirty/absent repos and dirty-tree warning in mlflow_run."""
    if shutil.which("git") is None:
        pytest.skip("git CLI not available in current runtime environment")

    assert is_git_dirty(tmp_path / "missing_repo") is None
    with pytest.raises(ProvenanceError):
        is_git_dirty(tmp_path, timeout_seconds=True)
    with pytest.raises(ProvenanceError):
        is_git_dirty(tmp_path, timeout_seconds=-1.0)

    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "ci@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "CI"], cwd=repo, check=True)
    (repo / "README.md").write_text("clean\n", encoding="utf-8")
    subprocess.run(["git", "add", "README.md"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)

    assert is_git_dirty(repo) is False

    (repo / "uncommitted.txt").write_text("dirty\n", encoding="utf-8")
    assert is_git_dirty(repo) is True

    cfg = _load_live_cfg()
    backend = _FakeTrackingBackend()
    with (
        caplog.at_level(logging.WARNING, logger="samav.tracking.mlflow_client"),
        mlflow_run(TrackedRunRequest(config=cfg, repo_path=repo), backend=backend) as run,
    ):
        assert run.summary.git_dirty is True

    assert "dirty" in caplog.text.lower()
    assert backend.runs[run.summary.run_id]["tags"]
    run_tags = backend.runs[run.summary.run_id]["tags"]
    assert isinstance(run_tags, dict)
    assert run_tags["git_dirty"] == "true"


def test_model_alias_helpers_and_validation() -> None:
    """Verify MLflow 3.x alias resolution, normalization, and validation rules."""
    assert resolve_alias_for_env("dev") == "candidate"
    assert resolve_alias_for_env("qa") == "staging"
    assert resolve_alias_for_env("prod") == "champion"

    assert normalize_model_alias("candidate") == "candidate"
    assert normalize_model_alias("@candidate") == "candidate"
    assert normalize_model_alias("@staging") == "staging"
    assert normalize_model_alias("@champion") == "champion"

    for bad_alias in ("@@candidate", "production", "latest", ""):
        with pytest.raises(TrackingError):
            normalize_model_alias(bad_alias)

    backend = _FakeTrackingBackend()
    applied = set_model_alias(
        "http://127.0.0.1:5000",
        "samav-teacher",
        "3",
        "@staging",
        backend=backend,
    )
    assert applied == "staging"
    assert backend.aliases == [("samav-teacher", "staging", "3")]

    for bad_ver in ("0", "-1", "v1", "1.0", ""):
        with pytest.raises(TrackingError):
            set_model_alias(
                "http://127.0.0.1:5000",
                "samav-teacher",
                bad_ver,
                "candidate",
                backend=backend,
            )

    with pytest.raises(TrackingError):
        set_model_alias("http://127.0.0.1:5000", "bad model!", "1", "candidate", backend=backend)


def test_tracking_validation_guards(tmp_path: Path) -> None:
    """Reject missing tracking config, reserved tag collisions, bad metrics, and bad artifacts."""
    cfg = _load_live_cfg()
    cfg_no_tracking = cfg.model_copy(update={"tracking": None})
    backend = _FakeTrackingBackend()

    with (
        pytest.raises(TrackingError, match="TrackingConfig is required"),
        mlflow_run(TrackedRunRequest(config=cfg_no_tracking), backend=backend),
    ):
        pass

    for reserved in ("env", "git_sha", "git_dirty", "config_hash", "phase", "release"):
        with (
            pytest.raises(TrackingError, match="reserved provenance tag"),
            mlflow_run(
                TrackedRunRequest(config=cfg, tags={reserved: "override"}),
                backend=backend,
            ),
        ):
            pass

        bad_default = TrackingConfig(
            env="dev",
            tracking_uri="http://127.0.0.1:5000",
            experiment_name="samav-phase1",
            model_registry_alias="candidate",
            http_request_timeout_seconds=30,
            default_tags={reserved: "override"},
        )
        with (
            pytest.raises(TrackingError, match="reserved provenance tag"),
            mlflow_run(
                TrackedRunRequest(config=cfg, tracking=bad_default),
                backend=backend,
            ),
        ):
            pass

    dir_artifact = tmp_path / "subdir"
    dir_artifact.mkdir()
    missing_artifact = tmp_path / "missing.txt"
    huge_artifact = tmp_path / "huge.bin"
    huge_artifact.write_bytes(b"0")

    with mlflow_run(TrackedRunRequest(config=cfg), backend=backend) as run:
        for bad_metric in (math.nan, math.inf, -math.inf):
            with pytest.raises(TrackingError):
                run.log_metric("loss", bad_metric)
        with pytest.raises(TrackingError):
            run.log_metric("flag", True)
        with pytest.raises(TrackingError):
            run.log_metric("loss", 0.5, step=-1)
        with pytest.raises(TrackingError):
            run.log_metric("loss", 0.5, step=True)

        with pytest.raises(TrackingError):
            run.log_artifact(missing_artifact)
        with pytest.raises(TrackingError):
            run.log_artifact(dir_artifact)
        with pytest.raises(TrackingError):
            run.log_artifact(huge_artifact, artifact_path="../escape")

    # Symlink artifact rejection (skip if platform denies symlink creation)
    target_file = tmp_path / "real.txt"
    target_file.write_text("real\n", encoding="utf-8")
    symlink_file = tmp_path / "link.txt"
    symlink_created = False
    try:
        symlink_file.symlink_to(target_file)
        symlink_created = True
    except OSError:
        symlink_created = False

    if symlink_created and symlink_file.is_symlink():
        with (
            mlflow_run(TrackedRunRequest(config=cfg), backend=backend) as run,
            pytest.raises(TrackingError, match="symlink"),
        ):
            run.log_artifact(symlink_file)

    assert MAX_ARTIFACT_BYTES == 100 * 1024 * 1024


def test_verify_tracking_cli_local_and_dry_run(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify scripts/verify_tracking.py --local --format json, --dry-run, and validation errors."""
    monkeypatch.setenv("SAMAV_GIT_SHA", "abcdef1234567890")

    dry_code = verify_tracking.main(["--local", "--dry-run", "--format", "json"])
    assert dry_code == 0
    dry_payload = json.loads(capsys.readouterr().out)
    assert dry_payload["status"] == "DRY_RUN"
    assert dry_payload["dry_run"] is True
    assert dry_payload["local_mode"] is True

    local_code = verify_tracking.main(["--local", "--format", "json"])
    assert local_code == 0
    local_payload = json.loads(capsys.readouterr().out)
    assert local_payload["status"] == "FINISHED"
    assert local_payload["env"] == "dev"
    assert local_payload["git_sha"] == "abcdef1234567890"
    assert len(local_payload["config_hash"]) == 64
    assert local_payload["tracking_uri"].startswith("sqlite:///")

    bad_code = verify_tracking.main(["--local", "--dry-run", "seed=-1"])
    _ = capsys.readouterr()
    assert bad_code == 2


def test_tracking_bounds_params_truncation_and_timeout_guards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Enforce artifact byte cap, param bounds/truncation, atomic metrics, and timeout guards."""
    cfg = _load_live_cfg()
    backend = _FakeTrackingBackend()

    oversized = tmp_path / "oversized.bin"
    oversized.write_bytes(b"0123456789abcdef")
    monkeypatch.setattr(mlflow_client_mod, "MAX_ARTIFACT_BYTES", 8)
    with (
        mlflow_run(TrackedRunRequest(config=cfg), backend=backend) as run,
        pytest.raises(TrackingError, match="exceeds maximum size"),
    ):
        run.log_artifact(oversized)

    with mlflow_run(TrackedRunRequest(config=cfg), backend=backend) as run:
        long_val = "x" * (mlflow_client_mod.MAX_PARAM_VALUE_LENGTH + 25)
        run.log_param("long_param", long_val)
        recorded_params = backend.runs[run.summary.run_id]["params"]
        assert isinstance(recorded_params, dict)
        assert len(recorded_params["long_param"]) == mlflow_client_mod.MAX_PARAM_VALUE_LENGTH
        assert recorded_params["long_param"].endswith("...")

        for bad_param_val in (math.nan, "bad\nval", ["not", "scalar"]):
            with pytest.raises(TrackingError):
                run.log_param("bad_param", bad_param_val)
        with pytest.raises(TrackingError):
            run.log_param("bad key!", "ok")

        with pytest.raises(TrackingError):
            run.log_metrics({"a_ok": 1.0, "b_bad": math.nan})
        recorded_metrics = backend.runs[run.summary.run_id]["metrics"]
        assert isinstance(recorded_metrics, dict)
        assert "a_ok" not in recorded_metrics

    monkeypatch.setattr(mlflow_client_mod, "MAX_RUN_PARAMS", 2)
    with (
        pytest.raises(TrackingError, match="exceed maximum"),
        mlflow_run(TrackedRunRequest(config=cfg), backend=backend),
    ):
        pass

    for bad_run_id in ("", "   "):
        with pytest.raises(TrackingError, match="run_id"):
            get_tracked_run("http://127.0.0.1:5000", bad_run_id, backend=backend)

    for bad_timeout in (True, 0, 301):
        with pytest.raises(TrackingError, match="timeout_seconds"):
            get_tracked_run(
                "http://127.0.0.1:5000",
                "run-1",
                timeout_seconds=bad_timeout,
                backend=backend,
            )
        with pytest.raises(TrackingError, match="timeout_seconds"):
            set_model_alias(
                "http://127.0.0.1:5000",
                "samav-teacher",
                "1",
                "candidate",
                timeout_seconds=bad_timeout,
                backend=backend,
            )


def test_mlflow_backend_errors_batching_and_scoped_timeout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify _scoped_http_timeout restoration, param batching (>100), and backend errors."""
    monkeypatch.delenv("MLFLOW_HTTP_REQUEST_TIMEOUT", raising=False)
    with _scoped_http_timeout(15):
        assert os.environ["MLFLOW_HTTP_REQUEST_TIMEOUT"] == "15"
    assert "MLFLOW_HTTP_REQUEST_TIMEOUT" not in os.environ

    monkeypatch.setenv("MLFLOW_HTTP_REQUEST_TIMEOUT", "12")
    with _scoped_http_timeout(45):
        assert os.environ["MLFLOW_HTTP_REQUEST_TIMEOUT"] == "45"
    assert os.environ["MLFLOW_HTTP_REQUEST_TIMEOUT"] == "12"

    for bad_timeout in (True, 0, 301):
        with pytest.raises(TrackingError, match="timeout_seconds"):
            MlflowTrackingBackend("sqlite:///:memory:", timeout_seconds=bad_timeout)

    with pytest.raises(TrackingError, match="Invalid tracking_uri"):
        MlflowTrackingBackend("http://remote.example.com:5000")

    sqlite_uri = verify_tracking.build_sqlite_tracking_uri(tmp_path / "batch.db")
    backend = MlflowTrackingBackend(sqlite_uri, timeout_seconds=30)
    try:
        exp_id = backend.get_or_create_experiment("batch-exp")
        run_id = backend.start_run(exp_id, run_name="batch-run", tags={"env": "dev"})
        many_params = {f"p_{idx:03d}": str(idx) for idx in range(105)}
        backend.log_params(run_id, many_params)
        backend.log_params(run_id, {})
        backend.set_terminated(run_id, "FINISHED")
        record = backend.get_run(run_id)
        assert len(record.params) == 105
        assert record.params["p_104"] == "104"

        with pytest.raises(TrackingError, match="Failed to read MLflow run"):
            backend.get_run("nonexistent-run-id")

        with pytest.raises(TrackingError, match="Failed to set model alias"):
            backend.set_registered_model_alias("missing-model", "candidate", "1")

        # Existing active experiment is reused cleanly.
        assert backend.get_or_create_experiment("batch-exp") == exp_id

        # Deleted experiment is rejected with TrackingError.
        del_exp_id = backend.get_or_create_experiment("deleted-exp")
        backend._client.delete_experiment(del_exp_id)
        with pytest.raises(TrackingError, match="deleted state"):
            backend.get_or_create_experiment("deleted-exp")

        # Real MlflowException wrapping for nonexistent run IDs across backend write methods.
        temp_file = tmp_path / "note.txt"
        temp_file.write_text("hi\n", encoding="utf-8")
        with pytest.raises(TrackingError, match="Failed to start MLflow run"):
            backend.start_run("999999", run_name="bad", tags={})
        with pytest.raises(TrackingError, match="Failed to log parameters"):
            backend.log_params("nonexistent-run-id", {"k": "v"})
        with pytest.raises(TrackingError, match="Failed to log metric"):
            backend.log_metric("nonexistent-run-id", "m", 1.0)
        with pytest.raises(TrackingError, match="Failed to log artifact"):
            backend.log_artifact("nonexistent-run-id", temp_file)
        with pytest.raises(TrackingError, match="Failed to terminate MLflow run"):
            backend.set_terminated("nonexistent-run-id", "FAILED")
    finally:
        backend.close()


def test_verify_tracking_text_format_and_error_exit(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify verify_tracking.py text output and operational error exit code 1."""
    monkeypatch.setenv("SAMAV_GIT_SHA", "abcdef1234567890")

    text_code = verify_tracking.main(["--local", "--dry-run", "--format", "text"])
    assert text_code == 0
    text_out = capsys.readouterr().out
    assert "status=DRY_RUN" in text_out
    assert "local_mode=true" in text_out
    assert "dry_run=true" in text_out

    live_local_text = verify_tracking.main(["--local", "--format", "text"])
    assert live_local_text == 0
    live_out = capsys.readouterr().out
    assert "status=FINISHED" in live_out
    assert "local_mode=true" in live_out
    assert "dry_run=false" in live_out

    no_tracking_dir = Path(__file__).resolve().parent / "fixtures" / "configs" / "valid"
    missing_tracking_code = verify_tracking.main(["--config-dir", str(no_tracking_dir)])
    err = capsys.readouterr().err
    assert missing_tracking_code == 1
    assert "Operational error:" in err

    incomplete_backend = _FakeTrackingBackend()

    def _missing_smoke_artifact(
        self: _FakeTrackingBackend,
        run_id: str,
    ) -> TrackedRunRecord:
        return TrackedRunRecord(
            run_id=run_id,
            experiment_id="1",
            status="FINISHED",
            tags={},
            params={},
            metrics={"smoke_metric": 1.0},
            artifact_paths=("config/resolved_config.yaml",),
        )

    monkeypatch.setattr(_FakeTrackingBackend, "get_run", _missing_smoke_artifact)
    with pytest.raises(TrackingError, match=r"verify_smoke\.txt"):
        verify_tracking.run_verify_tracking(
            config_dir=LIVE_CONFIG_DIR,
            local=True,
            backend=incomplete_backend,
        )


def test_tracking_edge_cases_tag_cap_scalars_and_cleanup_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Cover combined user tag cap, scalar formatting, artifact subpaths, and cleanup failures."""
    cfg = _load_live_cfg()
    assert cfg.tracking is not None
    backend = _FakeTrackingBackend()

    # Combined default_tags + request.tags > MAX_TRACKING_TAGS (32).
    default_17 = {f"d_{idx}": "ok" for idx in range(17)}
    request_17 = {f"r_{idx}": "ok" for idx in range(17)}
    many_default_tracking = cfg.tracking.model_copy(update={"default_tags": default_17})
    with (
        pytest.raises(TrackingError, match="Combined user tags exceed"),
        mlflow_run(
            TrackedRunRequest(config=cfg, tracking=many_default_tracking, tags=request_17),
            backend=backend,
        ),
    ):
        pass

    # Invalid request.tags and artifact_path variants.
    sample_file = tmp_path / "sample.txt"
    sample_file.write_text("ok\n", encoding="utf-8")
    with mlflow_run(TrackedRunRequest(config=cfg), backend=backend) as run:
        run.log_param("lr", 0.001)
        run.log_param("optional_note", None)
        recorded_params = backend.runs[run.summary.run_id]["params"]
        assert isinstance(recorded_params, dict)
        assert recorded_params["lr"] == "0.001"
        assert recorded_params["optional_note"] == "null"

        for bad_subpath in ("   ", "sub\n", "/abs/path"):
            with pytest.raises(TrackingError):
                run.log_artifact(sample_file, artifact_path=bad_subpath)

    for bad_req_tags in ({"ok": "   "}, {"ok": "bad\nval"}, {"ok": "x" * 257}):
        with (
            pytest.raises(TrackingError),
            mlflow_run(TrackedRunRequest(config=cfg, tags=bad_req_tags), backend=backend),
        ):
            pass

    # Invalid env for resolve_alias_for_env.
    with pytest.raises(TrackingError, match="Unsupported SAMAV environment"):
        resolve_alias_for_env(cast(SamavEnv, "staging"))

    # When set_terminated("FAILED") fails during cleanup, original error propagates.
    def _fail_terminate(
        self: _FakeTrackingBackend,
        run_id: str,
        status: Literal["FINISHED", "FAILED"],
    ) -> None:
        raise TrackingError("cannot terminate")

    monkeypatch.setattr(_FakeTrackingBackend, "set_terminated", _fail_terminate)
    with (
        caplog.at_level(logging.ERROR, logger="samav.tracking.mlflow_client"),
        pytest.raises(RuntimeError, match="inner-failure"),
        mlflow_run(TrackedRunRequest(config=cfg), backend=backend),
    ):
        raise RuntimeError("inner-failure")
    assert "Failed to mark MLflow run" in caplog.text
