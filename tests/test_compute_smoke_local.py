"""Offline CLI, smoke/verify, SAMAV_SKIP_CLOUD, sync replay, and lock tests for P1-S07."""

import json
import os
import socket
import subprocess
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from samav.cli.main import app
from samav.cloud.ports import S3ObjectDownloadRequest, S3ObjectUploadRequest
from samav.compute.base import GpuSmokeReport, HardwareTelemetry, RunBundle
from samav.compute.runtime import atomic_write_json
from samav.compute.smoke import _check_storage_access, run_smoke_payload, verify_smoke_report
from samav.compute.sync import (
    SMOKE_REPORT_FILENAME,
    SYNC_LOCK_FILENAME,
    sync_pending_bundles,
    sync_run_bundle,
)
from samav.config.loader import ConfigLoadRequest, load_config, resolve_default_config_dir
from samav.errors import CloudInfraError, ComputeError, TrackingError
from samav.tracking.mlflow_client import (
    TrackedRunRecord,
    TrackedRunRequest,
    mlflow_run,
)

runner = CliRunner()


class _FakeTrackingBackend:
    def __init__(self) -> None:
        self.experiments: dict[str, str] = {}
        self.runs: dict[str, dict[str, object]] = {}
        self._counter = 0

    def get_or_create_experiment(self, experiment_name: str) -> str:
        return self.experiments.setdefault(experiment_name, f"exp-{len(self.experiments) + 1}")

    def start_run(
        self,
        experiment_id: str,
        *,
        run_name: str | None,
        tags: Mapping[str, str],
    ) -> str:
        self._counter += 1
        run_id = f"run-{self._counter}"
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
        existing = self.runs[run_id]["params"]
        assert isinstance(existing, dict)
        existing.update(params)

    def log_metric(self, run_id: str, key: str, value: float, *, step: int | None = None) -> None:
        del step
        existing = self.runs[run_id]["metrics"]
        assert isinstance(existing, dict)
        existing[key] = value

    def log_artifact(
        self,
        run_id: str,
        local_path: Path,
        *,
        artifact_path: str | None = None,
    ) -> None:
        del artifact_path
        existing = self.runs[run_id]["artifacts"]
        assert isinstance(existing, list)
        existing.append(local_path.name)

    def set_terminated(self, run_id: str, status: Literal["FINISHED", "FAILED"]) -> None:
        self.runs[run_id]["status"] = status

    def register_run_model_version(
        self,
        model_name: str,
        run_id: str,
        artifact_subpath: str,
        *,
        tags: Mapping[str, str] | None = None,
        description: str | None = None,
    ) -> str:
        del model_name, run_id, artifact_subpath, tags, description
        return "1"

    def set_registered_model_alias(self, model_name: str, alias: str, version: str) -> None:
        del model_name, alias, version

    def get_run(self, run_id: str) -> TrackedRunRecord:
        rec = self.runs[run_id]
        return TrackedRunRecord(
            run_id=run_id,
            experiment_id=str(rec["experiment_id"]),
            status=str(rec["status"]),
            tags=dict(rec["tags"]) if isinstance(rec["tags"], dict) else {},
            params=dict(rec["params"]) if isinstance(rec["params"], dict) else {},
            metrics=dict(rec["metrics"]) if isinstance(rec["metrics"], dict) else {},
            artifact_paths=tuple(rec["artifacts"]) if isinstance(rec["artifacts"], list) else (),
        )


def test_cli_dry_run_and_local_smoke_verify_chain(tmp_path: Path) -> None:
    """Dry-runs create no files; local smoke + verify --allow-cpu passes; strict GPU fails."""
    data_dir = tmp_path / "data"

    for args in (
        ["compute", "smoke", "--backend", "colab", "--dry-run", "--data-dir", str(data_dir)],
        ["compute", "smoke", "--backend", "aws_spot", "--dry-run", "--data-dir", str(data_dir)],
        [
            "compute",
            "submit",
            "--name",
            "echo-test",
            "--cmd",
            "echo samav-ok",
            "--backend",
            "colab",
            "--dry-run",
            "--data-dir",
            str(data_dir),
        ],
        [
            "compute",
            "submit",
            "--name",
            "echo-test",
            "--cmd",
            "echo samav-ok",
            "--backend",
            "aws_spot",
            "--dry-run",
            "--data-dir",
            str(data_dir),
        ],
    ):
        res = runner.invoke(app, args)
        assert res.exit_code == 0, res.output
        assert not (data_dir / "compute").exists()
        if args[:4] == ["compute", "smoke", "--backend", "colab"]:
            assert "--in-worker" in res.output
            assert "--backend', 'colab'" in res.output
        if args[:4] == ["compute", "smoke", "--backend", "aws_spot"]:
            assert "g6.xlarge" in res.output
            assert "g5.xlarge" in res.output
            assert "--in-worker" in res.output

    # Running --in-worker on a remote backend without CUDA fails cleanly instead of recursing
    in_worker_res = runner.invoke(
        app,
        [
            "compute",
            "smoke",
            "--in-worker",
            "--backend",
            "colab",
            "--gpu",
            "L4",
            "--profile",
            "colab_gpu",
            "--skip-cloud",
            "--data-dir",
            str(data_dir),
            "-o",
            "compute.matmul_size=512",
        ],
    )
    assert in_worker_res.exit_code == 1
    in_worker_report = GpuSmokeReport.model_validate_json(
        (data_dir / "compute" / SMOKE_REPORT_FILENAME).read_text(encoding="utf-8")
    )
    assert in_worker_report.backend == "colab"
    assert in_worker_report.auto_teardown_verified is False
    assert in_worker_report.status == "fail"

    smoke_res = runner.invoke(
        app,
        [
            "compute",
            "smoke",
            "--backend",
            "local",
            "--skip-cloud",
            "--data-dir",
            str(data_dir),
            "-o",
            "compute.matmul_size=512",
        ],
    )
    assert smoke_res.exit_code == 0, smoke_res.output
    report_path = data_dir / "compute" / SMOKE_REPORT_FILENAME
    assert report_path.is_file()

    verify_cpu = runner.invoke(
        app,
        ["compute", "verify", "--allow-cpu", "--data-dir", str(data_dir)],
    )
    assert verify_cpu.exit_code == 0, verify_cpu.output

    # Without --allow-cpu on a CPU report -> exit 1
    verify_gpu = runner.invoke(app, ["compute", "verify", "--data-dir", str(data_dir)])
    assert verify_gpu.exit_code == 1

    # Negative: auto_teardown_verified=False fails verify
    report_obj = GpuSmokeReport.model_validate_json(report_path.read_text(encoding="utf-8"))
    bad_report = report_obj.model_copy(update={"auto_teardown_verified": False})
    bad_report_path = data_dir / "compute" / "bad_report.json"
    atomic_write_json(bad_report_path, bad_report)
    verify_bad = runner.invoke(
        app,
        ["compute", "verify", "--allow-cpu", "--report", str(bad_report_path)],
    )
    assert verify_bad.exit_code == 1

    # Negative: oversized report fails verify
    oversized_path = data_dir / "compute" / "huge.json"
    oversized_path.write_text(" " * (1_048_576 + 10), encoding="utf-8")
    verify_huge = runner.invoke(
        app,
        ["compute", "verify", "--allow-cpu", "--report", str(oversized_path)],
    )
    assert verify_huge.exit_code == 1

    # Negative: symlink report rejected (skip if OS disallows symlink creation)
    sym_path = data_dir / "compute" / "sym.json"
    try:
        sym_path.symlink_to(report_path)
    except OSError:
        pass
    else:
        verify_sym = runner.invoke(
            app,
            ["compute", "verify", "--allow-cpu", "--report", str(sym_path)],
        )
        assert verify_sym.exit_code == 1


def test_samav_skip_cloud_blocks_mlflow_run(monkeypatch: pytest.MonkeyPatch) -> None:
    """Defense-in-depth: mlflow_run refuses direct connections when SAMAV_SKIP_CLOUD=1."""
    cfg = load_config(ConfigLoadRequest(config_dir=resolve_default_config_dir()))
    monkeypatch.setenv("SAMAV_SKIP_CLOUD", "1")
    with (
        pytest.raises(TrackingError, match="SAMAV_SKIP_CLOUD"),
        mlflow_run(TrackedRunRequest(config=cfg), backend=_FakeTrackingBackend()),
    ):
        pass


def test_run_bundle_validation_rejects_untrusted_payloads() -> None:
    """RunBundle rejects mlflow.* tag prefix, NaN/Inf metrics, and unregistered paths."""
    base = {
        "bundle_id": "job-1",
        "job_name": "gpu_smoke_test",
        "backend": "colab",
        "profile_name": "colab_gpu",
        "created_at_utc": "2026-12-21T00:00:00+00:00",
        "git_sha": "a" * 40,
        "config_hash": "b" * 64,
        "mlflow_experiment_name": "samav-compute",
        "run_name": "gpu_smoke_test-colab",
    }
    with pytest.raises(ValidationError):
        RunBundle.model_validate({**base, "tags": {"mlflow.note": "evil"}})
    with pytest.raises(ValidationError):
        RunBundle.model_validate({**base, "metrics": {"bad": float("nan")}})
    with pytest.raises(ValidationError):
        RunBundle.model_validate({**base, "metrics": {"bad": float("inf")}})
    with pytest.raises(ValidationError):
        RunBundle.model_validate({**base, "params": {f"p{i}": "v" for i in range(65)}})
    with pytest.raises(ValidationError):
        RunBundle.model_validate({**base, "dvc_targets": ("-f",)})
    with pytest.raises(ValidationError):
        RunBundle.model_validate({**base, "run_name": "unrelated-name"})


def test_sync_run_bundle_idempotent_dvc_validation_and_locking(tmp_path: Path) -> None:
    """sync replays pending bundle once, backfills report run_id, and handles lock TTL."""
    cfg = load_config(
        ConfigLoadRequest(
            config_dir=resolve_default_config_dir(),
            overrides=(
                "compute.lock_timeout_seconds=1",
                "compute.stale_lock_ttl_seconds=2",
            ),
        )
    )
    assert cfg.compute is not None
    data_dir = tmp_path / "data"
    compute_dir = data_dir / "compute"
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    (repo_root / "dvc.yaml").write_text(
        "stages:\n  deap:\n    outs:\n      - data/processed/deap\n",
        encoding="utf-8",
    )
    (data_dir / "processed" / "deap").mkdir(parents=True)

    bundle_id = "smoke-local-abc123"
    bundle_dir = compute_dir / "runs" / bundle_id
    bundle_dir.mkdir(parents=True)
    report_path = compute_dir / SMOKE_REPORT_FILENAME
    atomic_write_json(
        report_path,
        GpuSmokeReport(
            bundle_id=bundle_id,
            generated_at_utc="2026-12-21T00:00:00+00:00",
            backend="local",
            profile_name="local_cpu",
            requested_gpu_type="CPU",
            git_sha="a" * 40,
            config_hash="b" * 64,
            telemetry=HardwareTelemetry(
                device="cpu",
                cuda_available=False,
                amp_dtype="float32",
                python_version="3.12.9",
            ),
            matmul_size=512,
            matmul_latency_ms=4.2,
            matmul_checksum=0.1,
            storage_source="local_data",
            storage_check_status="pass",
            storage_detail="ok",
            auto_teardown_verified=True,
            status="pass",
        ),
    )

    bundle_path = bundle_dir / "run_bundle.json"
    atomic_write_json(
        bundle_path,
        RunBundle(
            bundle_id=bundle_id,
            job_name="gpu_smoke_test",
            backend="local",
            profile_name="local_cpu",
            created_at_utc="2026-12-21T00:00:00+00:00",
            git_sha="a" * 40,
            config_hash="b" * 64,
            mlflow_experiment_name="samav-compute",
            run_name="gpu_smoke_test-local",
            tags={"compute_backend": "local"},
            params={"smoke_note": "ok"},
            metrics={"matmul_latency_ms": 4.2},
            artifact_rel_paths=(f"compute/{SMOKE_REPORT_FILENAME}",),
            dvc_targets=("processed/deap",),
            sync_state="pending",
        ),
    )

    fake_tracking = _FakeTrackingBackend()
    dvc_calls: list[tuple[str, ...]] = []

    def _fake_dvc(
        cmd: tuple[str, ...],
        cwd: Path | None,
    ) -> subprocess.CompletedProcess[str]:
        del cwd
        dvc_calls.append(cmd)
        return subprocess.CompletedProcess(list(cmd), 0, "", "")

    res1 = sync_run_bundle(
        bundle_path,
        config=cfg,
        repo_root=repo_root,
        data_dir=data_dir,
        tracking_backend=fake_tracking,
        runner=_fake_dvc,
    )
    assert res1.synced_bundle_ids == (bundle_id,)
    assert len(dvc_calls) == 1
    assert "--" in dvc_calls[0]
    assert "data/processed/deap" in dvc_calls[0]
    assert "processed/deap" not in dvc_calls[0]
    updated_report = GpuSmokeReport.model_validate_json(report_path.read_text(encoding="utf-8"))
    assert updated_report.mlflow_run_id == res1.mlflow_run_ids[bundle_id]

    # Second sync is an idempotent no-op
    res2 = sync_run_bundle(
        bundle_path,
        config=cfg,
        repo_root=repo_root,
        data_dir=data_dir,
        tracking_backend=fake_tracking,
        runner=_fake_dvc,
    )
    assert res2.skipped_bundle_ids == (bundle_id,)
    assert len(dvc_calls) == 1

    # Unregistered DVC target rejected
    unreg_path = bundle_dir / "unreg.json"
    atomic_write_json(
        unreg_path,
        RunBundle(
            bundle_id="smoke-local-unreg",
            job_name="gpu_smoke_test",
            backend="local",
            profile_name="local_cpu",
            created_at_utc="2026-12-21T00:00:00+00:00",
            git_sha="a" * 40,
            config_hash="b" * 64,
            mlflow_experiment_name="samav-compute",
            run_name="gpu_smoke_test-local",
            dvc_targets=("unregistered/file.bin",),
            sync_state="pending",
        ),
    )
    with pytest.raises(ComputeError, match="not declared"):
        sync_run_bundle(
            unreg_path,
            config=cfg,
            repo_root=repo_root,
            data_dir=data_dir,
            tracking_backend=fake_tracking,
            runner=_fake_dvc,
        )

    # Fresh active lock raises ComputeError after bounded timeout
    lock_path = compute_dir / SYNC_LOCK_FILENAME
    lock_path.write_text(
        json.dumps(
            {
                "pid": os.getpid(),
                "host": socket.gethostname(),
                "created_at_utc": datetime.now(tz=UTC).isoformat(),
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ComputeError, match="locked"):
        sync_run_bundle(
            bundle_path,
            config=cfg,
            repo_root=repo_root,
            data_dir=data_dir,
            tracking_backend=fake_tracking,
            runner=_fake_dvc,
        )

    # Expired stale lock recovers cleanly
    old_ts = (datetime.now(tz=UTC) - timedelta(seconds=60)).isoformat()
    lock_path.write_text(
        json.dumps(
            {
                "pid": 999999,
                "host": socket.gethostname(),
                "created_at_utc": old_ts,
            }
        ),
        encoding="utf-8",
    )
    res_rec = sync_run_bundle(
        bundle_path,
        config=cfg,
        repo_root=repo_root,
        data_dir=data_dir,
        tracking_backend=fake_tracking,
        runner=_fake_dvc,
    )
    assert res_rec.skipped_bundle_ids == (bundle_id,)
    assert any("Recovered stale" in w for w in res_rec.warnings)


def test_verify_smoke_report_rejects_failed_status_storage_and_cpu_amp(tmp_path: Path) -> None:
    """Verify rejects status=fail, storage fail, and CUDA report with float32 AMP dtype."""
    cfg = load_config(ConfigLoadRequest(config_dir=resolve_default_config_dir()))
    assert cfg.compute is not None
    base = GpuSmokeReport(
        bundle_id="smoke-gpu-1",
        generated_at_utc="2026-12-21T00:00:00+00:00",
        backend="colab",
        profile_name="colab_gpu",
        requested_gpu_type="L4",
        git_sha="a" * 40,
        config_hash="b" * 64,
        telemetry=HardwareTelemetry(
            device="cuda:0",
            cuda_available=True,
            gpu_model="NVIDIA L4",
            vram_gb=22.5,
            compute_capability=(8, 9),
            amp_dtype="bfloat16",
            torch_version="2.16.0",
            cuda_version="12.4",
            python_version="3.12.9",
        ),
        matmul_size=512,
        matmul_latency_ms=2.0,
        matmul_checksum=0.1,
        storage_source="gdrive_ro",
        storage_check_status="pass",
        storage_detail="ok",
        auto_teardown_verified=True,
        status="pass",
    )

    for label, update in (
        ("status_fail", {"status": "fail"}),
        ("storage_fail", {"storage_check_status": "fail", "storage_detail": "denied"}),
        (
            "bad_amp",
            {"telemetry": base.telemetry.model_copy(update={"amp_dtype": "float32"})},
        ),
    ):
        p = tmp_path / f"{label}.json"
        atomic_write_json(p, base.model_copy(update=update))
        res = verify_smoke_report(p, compute_cfg=cfg.compute, allow_cpu=False)
        assert res.passed is False, label


def test_run_bundle_rejects_excess_tags_metrics_and_control_chars() -> None:
    """RunBundle bounds tags (<=16), metrics (<=128), and rejects control chars."""
    base = {
        "bundle_id": "job-2",
        "job_name": "gpu_smoke_test",
        "backend": "colab",
        "profile_name": "colab_gpu",
        "created_at_utc": "2026-12-21T00:00:00+00:00",
        "git_sha": "a" * 40,
        "config_hash": "b" * 64,
        "mlflow_experiment_name": "samav-compute",
        "run_name": "gpu_smoke_test-colab",
    }
    with pytest.raises(ValidationError):
        RunBundle.model_validate({**base, "tags": {f"t{i}": "v" for i in range(17)}})
    with pytest.raises(ValidationError):
        RunBundle.model_validate({**base, "metrics": {f"m{i}": 1.0 for i in range(129)}})
    with pytest.raises(ValidationError):
        RunBundle.model_validate({**base, "params": {"p1": "bad\nval"}})


def test_sync_param_collision_and_dvc_failure_retry_is_idempotent(tmp_path: Path) -> None:
    """Colliding param raises; DVC push failure keeps pending state without dup MLflow runs."""
    cfg = load_config(ConfigLoadRequest(config_dir=resolve_default_config_dir()))
    repo_root = tmp_path / "repo"
    data_dir = repo_root / "data"
    compute_dir = data_dir / "compute"
    repo_root.mkdir()
    (repo_root / "dvc.yaml").write_text(
        "stages:\n  deap:\n    outs:\n      - data/processed/deap\n",
        encoding="utf-8",
    )
    (data_dir / "processed" / "deap").mkdir(parents=True)

    # Collision with differing value raises ComputeError
    coll_path = compute_dir / "runs" / "coll" / "run_bundle.json"
    atomic_write_json(
        coll_path,
        RunBundle(
            bundle_id="coll",
            job_name="gpu_smoke_test",
            backend="local",
            profile_name="local_cpu",
            created_at_utc="2026-12-21T00:00:00+00:00",
            git_sha="a" * 40,
            config_hash="b" * 64,
            mlflow_experiment_name="samav-compute",
            run_name="gpu_smoke_test-local",
            params={"seed": "999"},
            sync_state="pending",
        ),
    )
    fake_tracking = _FakeTrackingBackend()
    with pytest.raises(ComputeError, match="collides"):
        sync_run_bundle(
            coll_path,
            config=cfg,
            repo_root=repo_root,
            data_dir=data_dir,
            tracking_backend=fake_tracking,
        )

    # DVC failure keeps mlflow_run_id persisted; retry skips MLflow & finishes DVC push
    retry_path = compute_dir / "runs" / "retry-1" / "run_bundle.json"
    atomic_write_json(
        retry_path,
        RunBundle(
            bundle_id="retry-1",
            job_name="gpu_smoke_test",
            backend="local",
            profile_name="local_cpu",
            created_at_utc="2026-12-21T00:00:00+00:00",
            git_sha="a" * 40,
            config_hash="b" * 64,
            mlflow_experiment_name="samav-compute",
            run_name="gpu_smoke_test-local",
            params={"seed": str(cfg.seed)},  # identical value deduped
            dvc_targets=("processed/deap",),
            sync_state="pending",
        ),
    )
    attempts = 0

    def _flaky_dvc(
        cmd: tuple[str, ...],
        cwd: Path | None,
    ) -> subprocess.CompletedProcess[str]:
        nonlocal attempts
        del cwd
        attempts += 1
        rc = 1 if attempts == 1 else 0
        return subprocess.CompletedProcess(list(cmd), rc, "", "transient S3 error" if rc else "")

    res_fail = sync_run_bundle(
        retry_path,
        config=cfg,
        repo_root=repo_root,
        data_dir=data_dir,
        tracking_backend=fake_tracking,
        runner=_flaky_dvc,
    )
    assert res_fail.failed_bundle_ids == ("retry-1",)
    assert len(fake_tracking.runs) == 1
    persisted = RunBundle.model_validate_json(retry_path.read_text(encoding="utf-8"))
    assert persisted.sync_state == "pending"
    assert persisted.mlflow_run_id is not None

    res_ok = sync_run_bundle(
        retry_path,
        config=cfg,
        repo_root=repo_root,
        data_dir=data_dir,
        tracking_backend=fake_tracking,
        runner=_flaky_dvc,
    )
    assert res_ok.synced_bundle_ids == ("retry-1",)
    assert len(fake_tracking.runs) == 1  # no duplicate MLflow run on retry


def test_sync_pending_bundles_ordering_and_max_queued_limit(tmp_path: Path) -> None:
    """sync_pending_bundles replays deterministically and enforces max_queued_bundles."""
    cfg = load_config(
        ConfigLoadRequest(
            config_dir=resolve_default_config_dir(),
            overrides=("compute.max_queued_bundles=2",),
        )
    )
    data_dir = tmp_path / "data"
    compute_dir = data_dir / "compute"
    repo_root = tmp_path / "repo"
    repo_root.mkdir()

    for bid, ts in (
        ("b-later", "2026-12-21T02:00:00+00:00"),
        ("b-earlier", "2026-12-21T01:00:00+00:00"),
    ):
        atomic_write_json(
            compute_dir / "runs" / bid / "run_bundle.json",
            RunBundle(
                bundle_id=bid,
                job_name="gpu_smoke_test",
                backend="local",
                profile_name="local_cpu",
                created_at_utc=ts,
                git_sha="a" * 40,
                config_hash="b" * 64,
                mlflow_experiment_name="samav-compute",
                run_name="gpu_smoke_test-local",
                sync_state="pending",
            ),
        )

    fake_tracking = _FakeTrackingBackend()
    res = sync_pending_bundles(
        compute_dir,
        config=cfg,
        repo_root=repo_root,
        data_dir=data_dir,
        tracking_backend=fake_tracking,
    )
    assert res.synced_bundle_ids == ("b-earlier", "b-later")

    atomic_write_json(
        compute_dir / "runs" / "b-third" / "run_bundle.json",
        RunBundle(
            bundle_id="b-third",
            job_name="gpu_smoke_test",
            backend="local",
            profile_name="local_cpu",
            created_at_utc="2026-12-21T03:00:00+00:00",
            git_sha="a" * 40,
            config_hash="b" * 64,
            mlflow_experiment_name="samav-compute",
            run_name="gpu_smoke_test-local",
            sync_state="pending",
        ),
    )
    with pytest.raises(ComputeError, match="max_queued_bundles"):
        sync_pending_bundles(
            compute_dir,
            config=cfg,
            repo_root=repo_root,
            data_dir=data_dir,
            tracking_backend=fake_tracking,
        )


def test_smoke_storage_checks_colab_gdrive_ro_and_aws_s3_probe(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise Colab write-rejection probe and AWS Spot S3 HEAD probe without live cloud."""
    colab_cfg = load_config(
        ConfigLoadRequest(
            config_dir=resolve_default_config_dir(),
            overrides=("compute=colab_gpu", "compute.mount_gdrive_ro=true"),
        )
    )
    assert colab_cfg.compute is not None
    fake_drive = tmp_path / "drive"
    fake_ro = tmp_path / "cache_ro"
    fake_drive.mkdir()
    fake_ro.mkdir()
    monkeypatch.setattr("samav.compute.smoke.GDRIVE_MOUNT_ROOT", fake_drive)
    monkeypatch.setattr("samav.compute.smoke.COLAB_CACHE_RO_DIR", fake_ro)

    # Writable staging dir fails the write-rejection probe
    src, status, detail, _ = _check_storage_access(
        colab_cfg.compute,
        data_dir=tmp_path / "data",
        skip_cloud=False,
    )
    assert src == "gdrive_ro"
    assert status == "fail"
    assert "writable mode bits" in detail

    # Simulating read-only POSIX mode bits (0o555) + PermissionError on open() passes
    orig_open = Path.open
    orig_lstat = Path.lstat

    class _FakeRoStat:
        st_mode = 0o040555

    def _deny_probe_open(self: Path, *args: Any, **kwargs: Any) -> Any:
        if self.name == ".write_probe":
            raise PermissionError("read-only staging dir")
        return orig_open(self, *args, **kwargs)

    def _ro_lstat(self: Path, *args: Any, **kwargs: Any) -> Any:
        if self == fake_ro or self.is_relative_to(fake_ro):
            return _FakeRoStat()
        return orig_lstat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", _deny_probe_open)
    monkeypatch.setattr(Path, "lstat", _ro_lstat)
    src_ok, status_ok, _detail_ok, warns_ok = _check_storage_access(
        colab_cfg.compute,
        data_dir=tmp_path / "data",
        skip_cloud=False,
    )
    assert src_ok == "gdrive_ro"
    assert status_ok == "pass"
    assert any("P1-S08" in w for w in warns_ok)

    # B-4: Simulating uid=0 (Colab root) skips write_probe and passes via mode bits
    monkeypatch.setattr("os.geteuid", lambda: 0, raising=False)
    src_root, status_root, detail_root, warns_root = _check_storage_access(
        colab_cfg.compute,
        data_dir=tmp_path / "data",
        skip_cloud=False,
    )
    assert (src_root, status_root) == ("gdrive_ro", "pass")
    assert "root write probe skipped" in detail_root
    assert any("CAP_DAC_OVERRIDE" in w for w in warns_root)

    spot_cfg = load_config(
        ConfigLoadRequest(
            config_dir=resolve_default_config_dir(),
            overrides=("compute=spot_gpu",),
        )
    )
    assert spot_cfg.compute is not None

    class _FakeProbePort:
        def __init__(self, *, fail: bool) -> None:
            self._fail = fail

        def head_object_sha256(
            self,
            bucket: str,
            key: str,
            *,
            region: str | None = None,
        ) -> str | None:
            del bucket, key, region
            if self._fail:
                raise CloudInfraError("AccessDenied")
            return None

        def upload_object_kms(self, request: S3ObjectUploadRequest) -> str:
            raise AssertionError(request)

        def download_object(self, request: S3ObjectDownloadRequest) -> Path:
            raise AssertionError(request)

    s_src, s_ok, _s_detail, _ = _check_storage_access(
        spot_cfg.compute,
        data_dir=tmp_path / "data",
        skip_cloud=False,
        mlops_bucket="samav-mlops-dev",
        aws_region="us-east-1",
        storage_port=_FakeProbePort(fail=False),
    )
    assert (s_src, s_ok) == ("s3_mlops", "pass")

    s_src_f, s_fail, s_detail_f, _ = _check_storage_access(
        spot_cfg.compute,
        data_dir=tmp_path / "data",
        skip_cloud=False,
        mlops_bucket="samav-mlops-dev",
        aws_region="us-east-1",
        storage_port=_FakeProbePort(fail=True),
    )
    assert (s_src_f, s_fail) == ("s3_mlops", "fail")
    assert "AccessDenied" in s_detail_f


def test_smoke_sub_threshold_latency_clamps_above_zero(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """B-12: Sub-5e-5 ms matmul latency must not round to 0.0 and fail Pydantic validation."""
    cfg = load_config(
        ConfigLoadRequest(
            config_dir=resolve_default_config_dir(),
            overrides=("compute.matmul_size=256",),
        )
    )
    monkeypatch.setattr(
        "samav.compute.smoke._run_matmul_benchmark",
        lambda *_args, **_kwargs: (1e-5, 0.25),
    )
    report, bundle = run_smoke_payload(
        config=cfg,
        data_dir=tmp_path / "data",
        repo_root=Path(__file__).resolve().parents[1],
        skip_cloud=True,
    )
    assert report.matmul_latency_ms > 0.0
    assert bundle.metrics["matmul_latency_ms"] > 0.0


def test_sync_preserves_remote_provenance_and_handles_dvc_compute_error(tmp_path: Path) -> None:
    """B-13: Replay preserves remote git_sha/config_hash and catches ComputeError from DVC."""
    cfg = load_config(ConfigLoadRequest(config_dir=resolve_default_config_dir()))
    repo_root = tmp_path / "repo"
    data_dir = repo_root / "data"
    compute_dir = data_dir / "compute"
    repo_root.mkdir()
    (repo_root / "dvc.yaml").write_text(
        "stages:\n  deap:\n    outs:\n      - data/processed/deap\n",
        encoding="utf-8",
    )
    (data_dir / "processed" / "deap").mkdir(parents=True)

    remote_sha = "c" * 40
    remote_hash = "d" * 64
    bundle_path = compute_dir / "runs" / "rem-1" / "run_bundle.json"
    atomic_write_json(
        bundle_path,
        RunBundle(
            bundle_id="rem-1",
            job_name="gpu_smoke_test",
            backend="colab",
            profile_name="colab_gpu",
            created_at_utc="2026-12-21T00:00:00+00:00",
            git_sha=remote_sha,
            git_dirty=False,
            config_hash=remote_hash,
            mlflow_experiment_name="samav-compute",
            run_name="gpu_smoke_test-colab",
            dvc_targets=("data/processed/deap",),
            sync_state="pending",
        ),
    )

    # Corrupt sibling bundle should be isolated (not abort sync_pending_bundles)
    corrupt_path = compute_dir / "runs" / "zzz-corrupt" / "run_bundle.json"
    corrupt_path.parent.mkdir(parents=True)
    corrupt_path.write_text("{not-json", encoding="utf-8")

    fake_tracking = _FakeTrackingBackend()

    def _raising_dvc(
        cmd: tuple[str, ...],
        cwd: Path | None,
    ) -> subprocess.CompletedProcess[str]:
        del cmd, cwd
        raise ComputeError("dvc binary missing")

    res = sync_pending_bundles(
        compute_dir,
        config=cfg,
        repo_root=repo_root,
        data_dir=data_dir,
        tracking_backend=fake_tracking,
        runner=_raising_dvc,
    )
    assert res.failed_bundle_ids == ("rem-1",)
    assert any("Skipped invalid queued bundle" in w for w in res.warnings)
    run_id = res.mlflow_run_ids["rem-1"]
    logged_tags = fake_tracking.get_run(run_id).tags
    assert logged_tags["git_sha"] == remote_sha
    assert logged_tags["config_hash"] == remote_hash
    assert logged_tags["git_dirty"] == "false"

    # Skipped bundle passed directly returns skipped_bundle_ids without replaying
    skipped_path = compute_dir / "runs" / "skip-1" / "run_bundle.json"
    atomic_write_json(
        skipped_path,
        RunBundle(
            bundle_id="skip-1",
            job_name="gpu_smoke_test",
            backend="local",
            profile_name="local_cpu",
            created_at_utc="2026-12-21T00:00:00+00:00",
            git_sha=remote_sha,
            config_hash=remote_hash,
            mlflow_experiment_name="samav-compute",
            run_name="gpu_smoke_test-local",
            sync_state="skipped",
        ),
    )
    skip_res = sync_run_bundle(
        skipped_path,
        config=cfg,
        repo_root=repo_root,
        data_dir=data_dir,
        tracking_backend=fake_tracking,
    )
    assert skip_res.skipped_bundle_ids == ("skip-1",)


def test_sync_skips_dvc_push_for_failed_job_bundle(tmp_path: Path) -> None:
    """Failed remote jobs (exit_code != 0) must never run dvc push or mark dvc_pushed=True."""
    cfg = load_config(ConfigLoadRequest(config_dir=resolve_default_config_dir()))
    repo_root = tmp_path / "repo"
    data_dir = repo_root / "data"
    compute_dir = data_dir / "compute"
    repo_root.mkdir()
    (repo_root / "dvc.yaml").write_text(
        "stages:\n  embed_eeg_luna:\n    outs:\n      - data/embeddings/deap/eeg/luna\n",
        encoding="utf-8",
    )
    bundle_path = compute_dir / "runs" / "failed-1" / "run_bundle.json"
    atomic_write_json(
        bundle_path,
        RunBundle(
            bundle_id="failed-1",
            job_name="embed-eeg-deap-luna",
            backend="colab",
            profile_name="colab_gpu",
            created_at_utc="2026-12-22T00:00:00+00:00",
            git_sha="a" * 40,
            config_hash="b" * 64,
            mlflow_experiment_name="samav-compute",
            run_name="embed-eeg-deap-luna",
            metrics={"exit_code": 1.0},
            dvc_targets=("data/embeddings/deap/eeg/luna",),
            sync_state="pending",
        ),
    )

    dvc_calls: list[tuple[str, ...]] = []

    def _recording_dvc(
        cmd: tuple[str, ...],
        cwd: Path | None,
    ) -> subprocess.CompletedProcess[str]:
        del cwd
        dvc_calls.append(cmd)
        return subprocess.CompletedProcess(list(cmd), 0, "", "")

    fake_tracking = _FakeTrackingBackend()
    res = sync_run_bundle(
        bundle_path,
        config=cfg,
        repo_root=repo_root,
        data_dir=data_dir,
        tracking_backend=fake_tracking,
        runner=_recording_dvc,
    )
    assert dvc_calls == []
    assert res.synced_bundle_ids == ("failed-1",)
    assert any("Skipping DVC push for failed job" in w for w in res.warnings)
    updated = RunBundle.model_validate_json(bundle_path.read_text(encoding="utf-8"))
    assert updated.dvc_pushed is False
