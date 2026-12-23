"""Offline unit tests for P1-S07 compute profiles, guardrails, ColabBackend, and AwsSpotBackend."""

import io
import subprocess
import tarfile
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from samav.cloud.aws_adapter import AwsSpotPricingAdapter
from samav.cloud.ports import SpotIamCheckResult, SpotPlacementScore, SpotPriceQuote
from samav.compute.aws_spot import AwsSpotBackend, parse_sky_records, render_skypilot_job_yaml
from samav.compute.base import ComputeJobSpec, GpuSmokeReport, HardwareTelemetry, RunBundle
from samav.compute.colab import (
    ColabBackend,
    parse_colab_sessions,
    parse_cu_balance,
    render_colab_bootstrap_script,
    windows_to_wsl_path,
)
from samav.compute.router import resolve_compute_profile
from samav.compute.runtime import (
    assert_archive_secret_free,
    build_clean_source_archive,
    resolve_amp_dtype,
    safe_extract_tarball,
    tokenize_safe_job_command,
)
from samav.compute.smoke import build_smoke_job_command, finalize_smoke_report_teardown
from samav.compute.sync import SMOKE_REPORT_FILENAME
from samav.config.loader import ConfigLoadRequest, load_config, resolve_default_config_dir
from samav.config.schema import ComputeConfig
from samav.errors import ComputeError, ConfigValidationError
from samav.tracking.mlflow_client import MAX_RUN_PARAMS, _flatten_mapping


def _load_profile(profile_name: str) -> Any:
    return load_config(
        ConfigLoadRequest(
            config_dir=resolve_default_config_dir(),
            overrides=(f"compute={profile_name}",),
        )
    )


def _make_fake_smoke_tar(tar_path: Path, *, bundle_id: str, backend: str = "colab") -> None:
    report = GpuSmokeReport(
        bundle_id=bundle_id,
        generated_at_utc="2026-12-21T00:00:00+00:00",
        backend="colab" if backend == "colab" else "aws_spot",
        profile_name="colab_gpu" if backend == "colab" else "spot_gpu",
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
        matmul_size=4096,
        matmul_latency_ms=12.5,
        matmul_checksum=0.123,
        storage_source="gdrive_ro" if backend == "colab" else "s3_mlops",
        storage_check_status="pass",
        storage_detail="ok",
        auto_teardown_verified=False,
        mlflow_run_id=None,
        status="pass",
    )
    payload = (report.model_dump_json(indent=2) + "\n").encode("utf-8")
    with tarfile.open(tar_path, mode="w:gz") as tf:
        info = tarfile.TarInfo(name=f"compute/{SMOKE_REPORT_FILENAME}")
        info.size = len(payload)
        tf.addfile(info, io.BytesIO(payload))


def test_hydra_compute_profiles_and_mlflow_param_budget() -> None:
    """Validate colab_gpu, spot_gpu, heavy_gpu profiles and MAX_RUN_PARAMS headroom."""
    assert len(ComputeConfig.model_fields) == 32

    for name in ("colab_gpu", "spot_gpu", "heavy_gpu"):
        cfg = _load_profile(name)
        assert cfg.compute is not None
        flat = _flatten_mapping(cfg.model_dump(mode="json"))
        assert len(flat) <= MAX_RUN_PARAMS, f"{name} exceeds MAX_RUN_PARAMS: {len(flat)}"
        if name != "colab_gpu":
            assert cfg.compute.gdrive_cache_dir is None
            assert cfg.compute.gdrive_jobs_dir is None
            assert cfg.compute.mount_gdrive_ro is False
        else:
            assert cfg.compute.backend == "colab"
            assert cfg.compute.gdrive_jobs_dir == "/content/drive/MyDrive/samav_jobs"
            assert cfg.compute.mount_gdrive_ro is False


def test_compute_config_guardrail_rejections() -> None:
    """Reject missing auto-teardown, high cost caps, bad Drive paths, and GPU drift."""
    base_colab = _load_profile("colab_gpu").compute
    assert base_colab is not None
    raw = base_colab.model_dump(mode="python")

    for bad_update in (
        {"auto_stop_on_exit": False},
        {"down": False},
        {"autostop_idle_minutes": 16},
        {"max_hourly_cost_usd": 0.50},
        {"gdrive_cache_dir": "/tmp/not_drive"},  # noqa: S108
        {"gdrive_cache_dir": "/content/drive/../escape"},
    ):
        with pytest.raises(ValidationError):
            ComputeConfig.model_validate({**raw, **bad_update})

    spot_raw = _load_profile("spot_gpu").compute.model_dump(mode="python")
    for bad_spot in (
        {"use_spot": False},
        {"max_hourly_cost_usd": 2.5},
        {"gpu_type": "A10G"},  # disagrees with any_of[0].accelerators == 'L4:1'
    ):
        with pytest.raises(ValidationError):
            ComputeConfig.model_validate({**spot_raw, **bad_spot})


def test_router_rewrites_any_of_on_gpu_override() -> None:
    """--gpu A10G reorders any_of so A10G:1 is placed at index 0."""
    cfg = _load_profile("spot_gpu")
    resolved = resolve_compute_profile(cfg, backend="aws_spot", gpu_type="A10G")
    assert resolved.gpu_type == "A10G"
    assert resolved.any_of[0].accelerators == "A10G:1"
    assert resolved.any_of[0].instance_type == "g5.xlarge"


@pytest.mark.parametrize(
    ("cuda_ok", "cc", "name", "expected"),
    [
        (True, (8, 9), "NVIDIA L4", "bfloat16"),
        (True, (8, 9), "NVIDIA L40S", "bfloat16"),
        (True, (8, 0), "NVIDIA A100", "bfloat16"),
        (True, (8, 6), "NVIDIA A10G", "bfloat16"),
        (True, (7, 5), "Tesla T4", "float16"),
        (True, None, "Tesla T4", "float16"),
        (True, None, "NVIDIA L4", "bfloat16"),
        (False, (8, 9), "NVIDIA L4", "float32"),
    ],
)
def test_resolve_amp_dtype_matrix(
    cuda_ok: bool,
    cc: tuple[int, int] | None,
    name: str,
    expected: str,
) -> None:
    assert (
        resolve_amp_dtype(cuda_available=cuda_ok, compute_capability=cc, gpu_name=name) == expected
    )


@pytest.mark.parametrize(
    "cmd",
    [
        "echo samav-ok",
        "samav compute smoke --backend local",
        'samav baselines run deap -o "filter=val>0.5"',
        "uv run --frozen samav baselines run deap",
        "python -m samav.cli.main compute smoke",
    ],
)
def test_tokenize_safe_job_command_allows_valid(cmd: str) -> None:
    argv = tokenize_safe_job_command(
        cmd,
        allowed_executables=("samav", "uv", "python", "python3", "echo"),
    )
    assert len(argv) >= 1


@pytest.mark.parametrize(
    "cmd",
    [
        "echo ok; rm -rf /",
        "echo a && echo b",
        "echo a || echo b",
        "echo a | cat",
        "echo a > /tmp/x",
        "echo ok >&2",
        "echo a |& cat",
        "echo a &> /tmp/x",
        "echo a ;;; echo b",
        "echo a <> /tmp/x",
        "echo $(whoami)",
        "echo `whoami`",
        "uv run bash -c id",
        "python -c '1'",
        "uv run python -c '1'",
    ],
)
def test_tokenize_safe_job_command_rejects_unsafe(cmd: str) -> None:
    with pytest.raises(ComputeError):
        tokenize_safe_job_command(
            cmd,
            allowed_executables=("samav", "uv", "python", "python3", "echo"),
        )


def test_secret_free_archive_and_safe_tar_extraction(tmp_path: Path) -> None:
    """Allowlist archive excludes secrets; safe_extract_tarball rejects traversal/symlinks/size."""
    fake_repo = tmp_path / "repo"
    (fake_repo / "src" / "samav").mkdir(parents=True)
    (fake_repo / "configs").mkdir(parents=True)
    (fake_repo / ".dvc").mkdir(parents=True)
    (fake_repo / ".aws").mkdir(parents=True)
    (fake_repo / "infra").mkdir(parents=True)

    (fake_repo / "pyproject.toml").write_text("[project]\nname='x'\n", encoding="utf-8")
    (fake_repo / "src" / "samav" / "__init__.py").write_text("", encoding="utf-8")
    (fake_repo / "configs" / "config.yaml").write_text("seed: 42\n", encoding="utf-8")
    (fake_repo / ".dvc" / "config").write_text("[core]\n", encoding="utf-8")
    # Secrets that must NEVER be packed:
    (fake_repo / ".env").write_text("SECRET=1\n", encoding="utf-8")
    (fake_repo / ".aws" / "credentials").write_text("KEY=1\n", encoding="utf-8")
    (fake_repo / ".dvc" / "config.local").write_text("TOKEN=1\n", encoding="utf-8")
    (fake_repo / "id.pem").write_text("PEM\n", encoding="utf-8")
    (fake_repo / "infra" / "main.tf").write_text("resource {}\n", encoding="utf-8")

    tar_out = tmp_path / "src.tar.gz"
    build_clean_source_archive(fake_repo, tar_out, max_bytes=1_000_000)
    with tarfile.open(tar_out, mode="r:gz") as tf:
        names = set(tf.getnames())
    assert "pyproject.toml" in names
    assert ".dvc/config" in names
    assert not any(
        bad in n for n in names for bad in (".env", ".aws", "config.local", ".pem", "infra/")
    )

    # Bad tar containing secret should fail assert_archive_secret_free
    bad_secret_tar = tmp_path / "bad_secret.tar.gz"
    with tarfile.open(bad_secret_tar, mode="w:gz") as tf:
        info = tarfile.TarInfo(name=".env")
        info.size = 4
        tf.addfile(info, io.BytesIO(b"A=1\n"))
    with pytest.raises(ComputeError, match="Secret"):
        assert_archive_secret_free(bad_secret_tar, max_bytes=1_000_000)

    # Zip-slip tar rejected
    slip_tar = tmp_path / "slip.tar.gz"
    with tarfile.open(slip_tar, mode="w:gz") as tf:
        info = tarfile.TarInfo(name="../evil.txt")
        info.size = 2
        tf.addfile(info, io.BytesIO(b"hi"))
    with pytest.raises(ComputeError, match="traversal"):
        safe_extract_tarball(
            slip_tar,
            tmp_path / "dest",
            max_members=10,
            max_file_bytes=1024,
            max_total_bytes=2048,
        )

    # Oversized single member rejected
    big_tar = tmp_path / "big.tar.gz"
    with tarfile.open(big_tar, mode="w:gz") as tf:
        info = tarfile.TarInfo(name="a.bin")
        info.size = 2048
        tf.addfile(info, io.BytesIO(b"x" * 2048))
    with pytest.raises(ComputeError, match="max_file_bytes"):
        safe_extract_tarball(
            big_tar,
            tmp_path / "dest_big",
            max_members=10,
            max_file_bytes=1024,
            max_total_bytes=4096,
        )


def test_colab_dry_run_wsl_paths_usage_and_teardown(tmp_path: Path) -> None:
    """ColabBackend dry-run leaves data/compute untouched; finally always calls colab stop."""
    assert windows_to_wsl_path(Path("E:\\dev\\samav\\tmp\\a.tar.gz")) == (
        "/mnt/e/dev/samav/tmp/a.tar.gz"
    )
    assert parse_cu_balance("unparseable text") is None
    assert parse_cu_balance("Remaining: 142.5 compute units") == 142.5
    assert parse_cu_balance("Compute Units used: 19.5 / 200.0 remaining") == 200.0
    assert parse_cu_balance("Compute units used: 19.5") is None
    parsed_sessions = parse_colab_sessions(
        "====================\n"
        "Session   Status  GPU\n"
        "--------------------\n"
        "No sessions found.\n"
        "Total: 0\n"
        "samav-real-1 active L4\n"
    )
    assert [r.runtime_id for r in parsed_sessions] == ["samav-real-1"]

    cfg = _load_profile("colab_gpu")
    assert cfg.compute is not None
    data_dir = tmp_path / "data"
    backend = ColabBackend(
        config=cfg,
        profile=cfg.compute,
        repo_root=Path(__file__).resolve().parents[1],
        data_dir=data_dir,
    )
    spec = ComputeJobSpec(
        job_name="echo-test",
        command="echo samav-ok",
        profile=cfg.compute,
        skip_cloud=True,
    )
    dry_res = backend.submit(spec, dry_run=True)
    assert dry_res.dry_run is True
    assert dry_res.exit_code == 0
    assert "topdown=False" in dry_res.rendered_spec
    assert not (data_dir / "compute").exists()

    smoke_cmd = build_smoke_job_command(cfg.compute)
    assert "--in-worker" in smoke_cmd
    assert "--backend colab" in smoke_cmd
    assert "--skip-cloud" not in smoke_cmd
    assert (
        len(
            tokenize_safe_job_command(
                smoke_cmd,
                allowed_executables=cfg.compute.allowed_executables,
            )
        )
        >= 1
    )

    # Unparseable `colab usage` degrades gracefully
    def _usage_runner(argv: tuple[str, ...], *, timeout: int) -> subprocess.CompletedProcess[str]:
        del timeout
        if "version" in argv:
            return subprocess.CompletedProcess(list(argv), 0, "google-colab-cli 0.8.1\n", "")
        return subprocess.CompletedProcess(list(argv), 0, "Account active (no numeric field)\n", "")

    check_res = ColabBackend(
        config=cfg,
        profile=cfg.compute,
        repo_root=Path(__file__).resolve().parents[1],
        data_dir=data_dir,
        runner=_usage_runner,
    ).check()
    assert check_res.cu_balance is None
    assert check_res.cu_summary is not None

    # Failing `drivemount` still calls `colab stop` in finally:
    seen_cmds: list[tuple[str, ...]] = []

    def _fail_mount_runner(
        argv: tuple[str, ...],
        *,
        timeout: int,
    ) -> subprocess.CompletedProcess[str]:
        del timeout
        seen_cmds.append(argv)
        if "drivemount" in argv:
            return subprocess.CompletedProcess(list(argv), 1, "", "OAuth required")
        return subprocess.CompletedProcess(list(argv), 0, "", "")

    mount_profile = cfg.compute.model_copy(update={"mount_gdrive_ro": True})
    mount_spec = ComputeJobSpec(
        job_name="echo-test",
        command="echo samav-ok",
        profile=mount_profile,
        skip_cloud=True,
    )
    with pytest.raises(ComputeError, match="OAuth"):
        ColabBackend(
            config=cfg,
            profile=mount_profile,
            repo_root=Path(__file__).resolve().parents[1],
            data_dir=data_dir,
            runner=_fail_mount_runner,
        ).submit(mount_spec, dry_run=False)
    assert any("stop" in cmd for cmd in seen_cmds)
    assert any("sessions" in cmd for cmd in seen_cmds)

    # Finalize report sets status='fail' when auto_teardown_verified=False
    fake_tar = tmp_path / "out.tar.gz"
    _make_fake_smoke_tar(fake_tar, bundle_id="smoke-colab-1")
    safe_extract_tarball(
        fake_tar,
        data_dir,
        max_members=16,
        max_file_bytes=100_000,
        max_total_bytes=200_000,
    )
    finalized = finalize_smoke_report_teardown(
        data_dir / "compute" / SMOKE_REPORT_FILENAME,
        auto_teardown_verified=False,
        compute_cfg=cfg.compute,
    )
    assert finalized.auto_teardown_verified is False
    assert finalized.status == "fail"


def test_aws_spot_yaml_security_and_preflight_guards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SkyPilot YAML omits workdir/secrets, includes --group mlops, and enforces cost/IAM."""
    cfg = _load_profile("spot_gpu")
    assert cfg.compute is not None
    spec = ComputeJobSpec(
        job_name="echo-test",
        command="echo samav-ok",
        profile=cfg.compute,
        skip_cloud=True,
    )
    sky_cfg_yaml, task_yaml = render_skypilot_job_yaml(
        spec,
        archive_local_path=tmp_path / "samav_src.tar.gz",
        spot_worker_role_name="samav-dev-spot-worker",
        mlops_bucket_name="samav-mlops-dev",
        kms_key_arn="arn:aws:kms:us-east-1:000000000000:key/00000000-0000-0000-0000-000000000000",
        aws_region="us-east-1",
        git_sha="a" * 40,
        bundle_id="echo-test-12345678",
    )
    task_doc = yaml.safe_load(task_yaml)
    sky_doc = yaml.safe_load(sky_cfg_yaml)
    assert "workdir" not in task_doc
    assert list(task_doc["file_mounts"].keys()) == ["/tmp/samav_src.tar.gz"]  # noqa: S108
    assert "--group mlops" in task_doc["setup"]
    assert "uv run --frozen --no-sync python -c" in task_doc["run"]
    run_script = task_doc["run"]
    assert "JOB_RC=0" in run_script
    assert "tee data/compute/bootstrap.log || JOB_RC=$?" in run_script
    assert 'exit "${JOB_RC}"' in run_script
    job_rc_idx = run_script.index("|| JOB_RC=$?")
    upload_idx = run_script.index("upload_object_kms")
    exit_idx = run_script.index('exit "${JOB_RC}"')
    assert job_rc_idx < upload_idx < exit_idx
    assert "PYTHONPATH=/tmp/samav_work/src python3" not in task_doc["run"]
    assert f"SAMAV_GIT_SHA={'a' * 40}" in task_doc["run"]
    assert sky_doc["aws"]["remote_identity"] == [
        {"sky-jobs-controller-*": "SERVICE_ACCOUNT"},
        {"*": "samav-dev-spot-worker"},
    ]
    assert sky_doc["jobs"]["controller"]["autostop"]["down"] is True

    # Unknown git_sha must NOT be exported to avoid ProvenanceError on remote host
    _, unknown_sha_task = render_skypilot_job_yaml(
        spec,
        archive_local_path=tmp_path / "samav_src.tar.gz",
        spot_worker_role_name="samav-dev-spot-worker",
        mlops_bucket_name="samav-mlops-dev",
        kms_key_arn="arn:aws:kms:us-east-1:000000000000:key/00000000-0000-0000-0000-000000000000",
        aws_region="us-east-1",
        git_sha="unknown",
        bundle_id="echo-test-12345678",
    )
    assert "SAMAV_GIT_SHA" not in yaml.safe_load(unknown_sha_task)["run"]

    # ephemeral_cluster mode has flat remote_identity and no controller autostop block
    eph_cfg = _load_profile("spot_gpu")
    assert eph_cfg.compute is not None
    eph_prof = eph_cfg.compute.model_copy(update={"skypilot_mode": "ephemeral_cluster"})
    eph_sky, _ = render_skypilot_job_yaml(
        spec.model_copy(update={"profile": eph_prof}),
        archive_local_path=tmp_path / "samav_src.tar.gz",
        spot_worker_role_name="samav-dev-spot-worker",
        mlops_bucket_name="samav-mlops-dev",
        kms_key_arn="arn:aws:kms:us-east-1:000000000000:key/00000000-0000-0000-0000-000000000000",
        aws_region="us-east-1",
        git_sha="a" * 40,
        bundle_id="echo-test-12345678",
    )
    assert yaml.safe_load(eph_sky)["aws"]["remote_identity"] == "samav-dev-spot-worker"

    # down(all_jobs=True) issues both sky jobs cancel and sky down
    seen_sky: list[tuple[str, ...]] = []

    def _sky_runner(
        argv: tuple[str, ...],
        *,
        env: dict[str, str],
        timeout: int,
    ) -> subprocess.CompletedProcess[str]:
        del env, timeout
        seen_sky.append(argv)
        return subprocess.CompletedProcess(list(argv), 0, "", "")

    class _FakePricing:
        def __init__(self, *, price: float, pass_ok: bool) -> None:
            self._price = price
            self._pass_ok = pass_ok

        def get_latest_spot_prices(
            self,
            region: str,
            instance_types: tuple[str, ...],
        ) -> tuple[SpotPriceQuote, ...]:
            del region, instance_types
            return (
                SpotPriceQuote(
                    instance_type="g6.xlarge",
                    availability_zone="us-east-1a",
                    spot_price_usd_per_hour=self._price,
                    timestamp_iso="2026-12-21T00:00:00+00:00",
                ),
            )

        def get_spot_placement_scores(
            self,
            regions: tuple[str, ...],
            instance_types: tuple[str, ...],
        ) -> tuple[SpotPlacementScore, ...]:
            del instance_types
            return tuple(SpotPlacementScore(region=r, score=5) for r in regions)

        def verify_spot_iam_readiness(
            self,
            region: str,
            role_name: str,
            *,
            check_controller_role: bool = False,
            controller_role_name: str = "skypilot-v1",
        ) -> SpotIamCheckResult:
            del region, check_controller_role, controller_role_name
            return SpotIamCheckResult(
                role_name=role_name,
                instance_profile_exists=True,
                pass_role_allowed=self._pass_ok,
                controller_pass_role_allowed=self._pass_ok,
                detail="fake iam",
            )

    repo_root = Path(__file__).resolve().parents[1]
    noop_down = AwsSpotBackend(
        config=cfg,
        profile=cfg.compute,
        repo_root=repo_root,
        data_dir=tmp_path / "data",
        runner=_sky_runner,
        pricing_port=_FakePricing(price=0.25, pass_ok=True),
    ).down()
    assert noop_down.stopped_ids == ()
    assert len(seen_sky) == 0

    down_res = AwsSpotBackend(
        config=cfg,
        profile=cfg.compute,
        repo_root=repo_root,
        data_dir=tmp_path / "data",
        runner=_sky_runner,
        pricing_port=_FakePricing(price=0.25, pass_ok=True),
    ).down(all_jobs=True)
    assert any(cmd[:3] == ("sky", "jobs", "cancel") for cmd in seen_sky)
    assert any(cmd[:2] == ("sky", "down") for cmd in seen_sky)
    assert down_res.dry_run is False

    # Live submit fails explicitly when Terraform env dir/outputs are missing (no dry-run fallback)
    missing_tf_repo = tmp_path / "missing_tf_repo"
    missing_tf_repo.mkdir()
    (missing_tf_repo / "pyproject.toml").write_text("[project]\nname='x'\n", encoding="utf-8")
    with pytest.raises(ComputeError, match="Terraform environment directory not found"):
        AwsSpotBackend(
            config=cfg,
            profile=cfg.compute,
            repo_root=missing_tf_repo,
            data_dir=tmp_path / "data",
            runner=_sky_runner,
            pricing_port=_FakePricing(price=0.25, pass_ok=True),
        ).submit(spec, dry_run=False)

    # Pre-flight abort on Spot price exceeding cap (with stubbed Terraform outputs)
    fake_repo = tmp_path / "fake_repo"
    (fake_repo / "infra" / "envs" / "dev").mkdir(parents=True)
    (fake_repo / "pyproject.toml").write_text("[project]\nname='x'\n", encoding="utf-8")
    monkeypatch.setattr(
        "samav.compute.aws_spot.read_terraform_outputs",
        lambda *_args, **_kwargs: {
            "aws_region": "us-east-1",
            "mlops_bucket_name": "samav-mlops-dev",
            "kms_key_arn": (
                "arn:aws:kms:us-east-1:000000000000:key/00000000-0000-0000-0000-000000000000"
            ),
            "spot_worker_role_name": "samav-dev-spot-worker",
        },
    )
    with pytest.raises(ComputeError, match="Spot price"):
        AwsSpotBackend(
            config=cfg,
            profile=cfg.compute,
            repo_root=fake_repo,
            data_dir=tmp_path / "data",
            runner=_sky_runner,
            pricing_port=_FakePricing(price=1.25, pass_ok=True),
        ).submit(spec, dry_run=False)

    # Pre-flight abort on IAM PassRole failure
    with pytest.raises(ComputeError, match="IAM"):
        AwsSpotBackend(
            config=cfg,
            profile=cfg.compute,
            repo_root=fake_repo,
            data_dir=tmp_path / "data",
            runner=_sky_runner,
            pricing_port=_FakePricing(price=0.25, pass_ok=False),
        ).submit(spec, dry_run=False)


def test_config_validation_error_on_bad_override() -> None:
    """Hydra override rejecting auto_stop_on_exit=false surfaces ConfigValidationError."""
    with pytest.raises(ConfigValidationError):
        load_config(
            ConfigLoadRequest(
                config_dir=resolve_default_config_dir(),
                overrides=("compute=colab_gpu", "compute.auto_stop_on_exit=false"),
            )
        )


def test_router_inserts_canonical_spot_instance_and_cross_backend_switch() -> None:
    """Router inserts canonical L40S instance when absent and switches cleanly across backends."""
    spot_cfg = _load_profile("spot_gpu")
    t4_prof = resolve_compute_profile(spot_cfg, backend="aws_spot", gpu_type="T4")
    assert t4_prof.gpu_type == "T4"
    assert t4_prof.any_of[0].instance_type == "g4dn.xlarge"
    assert t4_prof.any_of[0].accelerators == "T4:1"

    l40s_prof = resolve_compute_profile(spot_cfg, backend="aws_spot", gpu_type="L40S")
    assert l40s_prof.gpu_type == "L40S"
    assert l40s_prof.any_of[0].instance_type == "g6e.xlarge"
    assert l40s_prof.any_of[0].accelerators == "L40S:1"

    colab_cfg = _load_profile("colab_gpu")
    to_spot = resolve_compute_profile(colab_cfg, backend="aws_spot")
    assert to_spot.backend == "aws_spot"
    assert to_spot.gdrive_cache_dir is None
    assert to_spot.mount_gdrive_ro is False
    assert to_spot.any_of[0].instance_type == "g6.xlarge"
    assert to_spot.max_hourly_cost_usd == 1.00

    to_heavy = resolve_compute_profile(colab_cfg, backend="aws_spot", gpu_type="L40S")
    assert to_heavy.profile_name == "heavy_gpu"
    assert to_heavy.max_hourly_cost_usd == 1.50
    assert to_heavy.any_of[0].instance_type == "g6e.xlarge"

    to_local = resolve_compute_profile(spot_cfg, backend="local")
    assert to_local.backend == "local"
    assert to_local.gpu_type == "CPU"
    assert to_local.any_of == ()
    assert to_local.max_hourly_cost_usd == 0.0

    # Reject use_spot=True on colab/local
    with pytest.raises(ValidationError):
        ComputeConfig.model_validate(
            {**colab_cfg.compute.model_dump(mode="python"), "use_spot": True}
        )
    with pytest.raises(ValidationError):
        ComputeConfig.model_validate({**to_local.model_dump(mode="python"), "use_spot": True})


def test_safe_extract_tarball_rejects_symlink_abs_path_and_archive_oversize(
    tmp_path: Path,
) -> None:
    """Reject symlinks, absolute tar entries, and source archives exceeding max_bytes."""
    sym_tar = tmp_path / "sym.tar.gz"
    with tarfile.open(sym_tar, mode="w:gz") as tf:
        info = tarfile.TarInfo(name="link")
        info.type = tarfile.SYMTYPE
        info.linkname = "/etc/passwd"
        tf.addfile(info)
    with pytest.raises(ComputeError, match="unsafe tar entry type"):
        safe_extract_tarball(
            sym_tar,
            tmp_path / "dest_sym",
            max_members=10,
            max_file_bytes=1024,
            max_total_bytes=2048,
        )

    abs_tar = tmp_path / "abs.tar.gz"
    with tarfile.open(abs_tar, mode="w:gz") as tf:
        info = tarfile.TarInfo(name="/tmp/evil.txt")  # noqa: S108
        info.size = 2
        tf.addfile(info, io.BytesIO(b"hi"))
    with pytest.raises(ComputeError, match="unsafe tar member name"):
        safe_extract_tarball(
            abs_tar,
            tmp_path / "dest_abs",
            max_members=10,
            max_file_bytes=1024,
            max_total_bytes=2048,
        )

    fake_repo = tmp_path / "repo_big"
    fake_repo.mkdir()
    (fake_repo / "pyproject.toml").write_text("a" * 5000, encoding="utf-8")
    with pytest.raises(ComputeError, match="max_bytes"):
        build_clean_source_archive(fake_repo, tmp_path / "tiny.tar.gz", max_bytes=10)


def test_colab_exec_failure_with_still_active_session_marks_teardown_unverified(
    tmp_path: Path,
) -> None:
    """When colab exec fails and session stays active in `colab sessions`, auto_stopped=False."""
    cfg = _load_profile("colab_gpu")
    assert cfg.compute is not None
    profile = cfg.compute.model_copy(update={"mount_gdrive_ro": False})
    spec = ComputeJobSpec(
        job_name="fail-job",
        command="echo samav-ok",
        profile=profile,
        skip_cloud=True,
    )
    active_session_id: list[str] = []
    seen_stop = False

    def _active_after_stop_runner(
        argv: tuple[str, ...],
        *,
        timeout: int,
    ) -> subprocess.CompletedProcess[str]:
        nonlocal seen_stop
        del timeout
        if "new" in argv:
            idx = argv.index("-s")
            active_session_id.append(argv[idx + 1])
            return subprocess.CompletedProcess(list(argv), 0, "", "")
        if "exec" in argv:
            return subprocess.CompletedProcess(list(argv), 2, "", "boom")
        if "stop" in argv:
            seen_stop = True
            return subprocess.CompletedProcess(list(argv), 0, "", "")
        if "sessions" in argv:
            sid = active_session_id[0] if active_session_id else "samav-unknown"
            return subprocess.CompletedProcess(list(argv), 0, f"{sid} active L4\n", "")
        return subprocess.CompletedProcess(list(argv), 0, "", "")

    res = ColabBackend(
        config=cfg,
        profile=profile,
        repo_root=Path(__file__).resolve().parents[1],
        data_dir=tmp_path / "data",
        runner=_active_after_stop_runner,
    ).submit(spec, dry_run=False)
    assert seen_stop is True
    assert res.exit_code == 2
    assert res.auto_stopped is False


def test_aws_spot_submit_managed_and_ephemeral_launch_modes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify managed_job vs ephemeral_cluster CLI args, --config, S3 fetch, and dvc_pull."""
    cfg = _load_profile("spot_gpu")
    assert cfg.compute is not None
    fake_repo = tmp_path / "fake_repo"
    (fake_repo / "infra" / "envs" / "dev").mkdir(parents=True)
    (fake_repo / "pyproject.toml").write_text("[project]\nname='x'\n", encoding="utf-8")
    monkeypatch.setattr(
        "samav.compute.aws_spot.read_terraform_outputs",
        lambda *_args, **_kwargs: {
            "aws_region": "us-east-1",
            "mlops_bucket_name": "samav-mlops-dev",
            "kms_key_arn": (
                "arn:aws:kms:us-east-1:000000000000:key/00000000-0000-0000-0000-000000000000"
            ),
            "spot_worker_role_name": "samav-dev-spot-worker",
        },
    )

    # dvc_pull_targets renders in task YAML
    _, dvc_task_yaml = render_skypilot_job_yaml(
        ComputeJobSpec(
            job_name="deap-pull",
            command="echo samav-ok",
            profile=cfg.compute,
            dvc_pull_targets=("data/processed/deap",),
            skip_cloud=True,
        ),
        archive_local_path=tmp_path / "samav_src.tar.gz",
        spot_worker_role_name="samav-dev-spot-worker",
        mlops_bucket_name="samav-mlops-dev",
        kms_key_arn="arn:aws:kms:us-east-1:000000000000:key/00000000-0000-0000-0000-000000000000",
        aws_region="us-east-1",
        git_sha="a" * 40,
        bundle_id="deap-pull-12345678",
    )
    dvc_run_script = yaml.safe_load(dvc_task_yaml)["run"]
    assert "core.no_scm true" in dvc_run_script
    assert "s3://${SAMAV_MLOPS_BUCKET}/dvc-cache" in dvc_run_script
    assert "sse_kms_key_id" in dvc_run_script
    assert "dvc pull -- data/processed/deap" in dvc_run_script

    # managed_job src_s3_key omits file_mounts (no skypilot-filemounts-* bucket) and pulls from S3.
    _, s3_src_task_yaml = render_skypilot_job_yaml(
        ComputeJobSpec(
            job_name="deap-src",
            command="echo samav-ok",
            profile=cfg.compute,
            skip_cloud=True,
        ),
        archive_local_path=tmp_path / "samav_src.tar.gz",
        spot_worker_role_name="samav-dev-spot-worker",
        mlops_bucket_name="samav-mlops-dev",
        kms_key_arn="arn:aws:kms:us-east-1:000000000000:key/00000000-0000-0000-0000-000000000000",
        aws_region="us-east-1",
        storage_region="ap-south-1",
        git_sha="a" * 40,
        bundle_id="deap-src-12345678",
        src_s3_key="compute-runs/deap-src-12345678/src.tar.gz",
    )
    s3_src_doc = yaml.safe_load(s3_src_task_yaml)
    assert "file_mounts" not in s3_src_doc
    assert "aws s3 cp --region ap-south-1" in s3_src_doc["setup"]
    assert "s3://samav-mlops-dev/compute-runs/deap-src-12345678/src.tar.gz" in s3_src_doc["setup"]

    class _FakePricingOk:
        def get_latest_spot_prices(
            self,
            region: str,
            instance_types: tuple[str, ...],
        ) -> tuple[SpotPriceQuote, ...]:
            del region, instance_types
            return (
                SpotPriceQuote(
                    instance_type="g6.xlarge",
                    availability_zone="us-east-1a",
                    spot_price_usd_per_hour=0.25,
                    timestamp_iso="2026-12-21T00:00:00+00:00",
                ),
            )

        def get_spot_placement_scores(
            self,
            regions: tuple[str, ...],
            instance_types: tuple[str, ...],
        ) -> tuple[SpotPlacementScore, ...]:
            del instance_types
            return tuple(SpotPlacementScore(region=r, score=5) for r in regions)

        def verify_spot_iam_readiness(
            self,
            region: str,
            role_name: str,
            *,
            check_controller_role: bool = False,
            controller_role_name: str = "skypilot-v1",
        ) -> SpotIamCheckResult:
            del region, check_controller_role, controller_role_name
            return SpotIamCheckResult(
                role_name=role_name,
                instance_profile_exists=True,
                pass_role_allowed=True,
                controller_pass_role_allowed=True,
                detail="ok",
            )

    class _FakeStorage:
        def __init__(self) -> None:
            self.downloaded_keys: list[str] = []
            self.uploaded_keys: list[str] = []

        def head_object_sha256(
            self,
            bucket: str,
            key: str,
            *,
            region: str | None = None,
        ) -> str | None:
            del bucket, key, region
            return None

        def upload_object_kms(self, request: Any) -> Any:
            self.uploaded_keys.append(request.key)
            return request.sha256

        def download_object(self, request: Any) -> Path:
            self.downloaded_keys.append(request.key)
            _make_fake_smoke_tar(request.dest_path, bundle_id="smoke-spot-1", backend="aws_spot")
            return Path(request.dest_path)

    for mode, expected_prefix in (
        ("managed_job", ("sky", "jobs", "launch")),
        ("ephemeral_cluster", ("sky", "launch")),
    ):
        prof = cfg.compute.model_copy(update={"skypilot_mode": mode})
        spec = ComputeJobSpec(
            job_name="spot-smoke",
            command="echo samav-ok",
            profile=prof,
            skip_cloud=True,
        )
        captured: list[tuple[tuple[str, ...], str | None]] = []
        active_name: list[str] = []

        def _launch_runner(
            argv: tuple[str, ...],
            *,
            env: dict[str, str],
            timeout: int,
            _captured: list[tuple[tuple[str, ...], str | None]] = captured,
            _active_name: list[str] = active_name,
            _mode: str = mode,
        ) -> subprocess.CompletedProcess[str]:
            del timeout
            _captured.append((argv, env.get("SKYPILOT_CONFIG")))
            if argv[1:3] == ("jobs", "launch") or argv[1] == "launch":
                flag = "-n" if argv[1] == "jobs" else "-c"
                _active_name.append(argv[argv.index(flag) + 1])
                return subprocess.CompletedProcess(list(argv), 0, "", "")
            if argv[1] == "status" and _active_name and _mode == "ephemeral_cluster":
                # Simulate still-active worker on ephemeral_cluster -> auto_stopped=False
                return subprocess.CompletedProcess(
                    list(argv),
                    0,
                    f"{_active_name[0]} {_active_name[0]} UP\n",
                    "",
                )
            return subprocess.CompletedProcess(list(argv), 0, "", "")

        storage = _FakeStorage()
        data_dir = tmp_path / f"data_{mode}"
        res = AwsSpotBackend(
            config=cfg,
            profile=prof,
            repo_root=fake_repo,
            data_dir=data_dir,
            runner=_launch_runner,
            pricing_port=_FakePricingOk(),
            storage_port=storage,
        ).submit(spec, dry_run=False)
        assert captured[0][0][: len(expected_prefix)] == expected_prefix
        assert "--config" in captured[0][0]
        assert captured[0][1] is None
        assert len(storage.downloaded_keys) == 1
        assert res.smoke_report_path is not None
        rep = GpuSmokeReport.model_validate_json(res.smoke_report_path.read_text(encoding="utf-8"))
        if mode == "managed_job":
            assert len(storage.uploaded_keys) == 1
            assert storage.uploaded_keys[0].endswith("/src.tar.gz")
            assert "--down" not in captured[0][0]
            assert res.auto_stopped is True
            assert rep.auto_teardown_verified is True
            assert rep.status == "pass"
        else:
            assert storage.uploaded_keys == []
            assert "--down" in captured[0][0]
            assert "--idle-minutes-to-autostop" in captured[0][0]
            assert "--retry-until-up" not in captured[0][0]
            assert ("sky", "down", "-y", active_name[0]) in [c[0] for c in captured]
            assert not any(c[0][:3] == ("sky", "jobs", "queue") for c in captured)
            assert res.auto_stopped is False
            assert rep.auto_teardown_verified is False
            assert rep.status == "fail"
            assert res.exit_code == 1


def test_aws_spot_status_error_and_terminal_job_filtering(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """B-2: status probe error sets auto_stopped=False; terminal jobs do not look active."""
    assert (
        parse_sky_records(
            "ID NAME STATUS\n1 samav-done SUCCEEDED\n2 samav-fail FAILED\n3 samav-live RUNNING\n",
            source="managed_job",
        )[0].runtime_id
        == "3"
    )

    cfg = _load_profile("spot_gpu")
    assert cfg.compute is not None
    fake_repo = tmp_path / "fake_repo_b2"
    (fake_repo / "infra" / "envs" / "dev").mkdir(parents=True)
    (fake_repo / "pyproject.toml").write_text("[project]\nname='x'\n", encoding="utf-8")
    monkeypatch.setattr(
        "samav.compute.aws_spot.read_terraform_outputs",
        lambda *_args, **_kwargs: {
            "aws_region": "us-east-1",
            "mlops_bucket_name": "samav-mlops-dev",
            "kms_key_arn": (
                "arn:aws:kms:us-east-1:000000000000:key/00000000-0000-0000-0000-000000000000"
            ),
            "spot_worker_role_name": "samav-dev-spot-worker",
        },
    )

    class _FakePricingOk:
        def get_latest_spot_prices(
            self, region: str, instance_types: tuple[str, ...]
        ) -> tuple[SpotPriceQuote, ...]:
            del region, instance_types
            return (
                SpotPriceQuote(
                    instance_type="g6.xlarge",
                    availability_zone="us-east-1a",
                    spot_price_usd_per_hour=0.25,
                    timestamp_iso="2026-12-21T00:00:00+00:00",
                ),
            )

        def get_spot_placement_scores(
            self,
            regions: tuple[str, ...],
            instance_types: tuple[str, ...],
        ) -> tuple[SpotPlacementScore, ...]:
            del instance_types
            return tuple(SpotPlacementScore(region=r, score=5) for r in regions)

        def verify_spot_iam_readiness(
            self,
            region: str,
            role_name: str,
            *,
            check_controller_role: bool = False,
            controller_role_name: str = "skypilot-v1",
        ) -> SpotIamCheckResult:
            del region, check_controller_role, controller_role_name
            return SpotIamCheckResult(
                role_name=role_name,
                instance_profile_exists=True,
                pass_role_allowed=True,
                controller_pass_role_allowed=True,
                detail="ok",
            )

    class _FakeStorage:
        def head_object_sha256(self, bucket: str, key: str, *, region: str | None = None) -> None:
            del bucket, key, region

        def upload_object_kms(self, request: Any) -> Any:
            return request.sha256

        def download_object(self, request: Any) -> Path:
            _make_fake_smoke_tar(request.dest_path, bundle_id="smoke-spot-b2", backend="aws_spot")
            return Path(request.dest_path)

    def _error_status_runner(
        argv: tuple[str, ...],
        *,
        env: dict[str, str],
        timeout: int,
    ) -> subprocess.CompletedProcess[str]:
        del env, timeout
        if argv[1:3] == ("jobs", "queue"):
            return subprocess.CompletedProcess(list(argv), 1, "", "sky queue failed")
        return subprocess.CompletedProcess(list(argv), 0, "", "")

    res_err = AwsSpotBackend(
        config=cfg,
        profile=cfg.compute,
        repo_root=fake_repo,
        data_dir=tmp_path / "data_err",
        runner=_error_status_runner,
        pricing_port=_FakePricingOk(),
        storage_port=_FakeStorage(),
    ).submit(
        ComputeJobSpec(job_name="b2-job", command="echo ok", profile=cfg.compute, skip_cloud=True),
        dry_run=False,
    )
    assert res_err.auto_stopped is False
    assert res_err.exit_code == 1
    assert any("Could not verify worker teardown" in w for w in res_err.warnings)

    def _terminal_jobs_runner(
        argv: tuple[str, ...],
        *,
        env: dict[str, str],
        timeout: int,
    ) -> subprocess.CompletedProcess[str]:
        del env, timeout
        if argv[1:3] == ("jobs", "queue"):
            return subprocess.CompletedProcess(
                list(argv),
                0,
                "ID NAME STATUS\n1 samav-done SUCCEEDED\n2 samav-fail FAILED\n",
                "",
            )
        return subprocess.CompletedProcess(list(argv), 0, "NAME STATUS\n", "")

    res_term = AwsSpotBackend(
        config=cfg,
        profile=cfg.compute,
        repo_root=fake_repo,
        data_dir=tmp_path / "data_term",
        runner=_terminal_jobs_runner,
        pricing_port=_FakePricingOk(),
        storage_port=_FakeStorage(),
    ).submit(
        ComputeJobSpec(job_name="b2-term", command="echo ok", profile=cfg.compute, skip_cloud=True),
        dry_run=False,
    )
    assert res_term.auto_stopped is True
    assert res_term.exit_code == 0
    assert res_term.smoke_report_path is not None
    term_rep = GpuSmokeReport.model_validate_json(
        res_term.smoke_report_path.read_text(encoding="utf-8")
    )
    assert term_rep.auto_teardown_verified is True
    assert term_rep.status == "pass"


def test_aws_spot_ephemeral_cluster_tears_down_and_skips_jobs_queue(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ephemeral clusters run `sky down -y`, skip `sky jobs queue`, and verify teardown."""
    cfg = _load_profile("spot_gpu")
    assert cfg.compute is not None
    prof = cfg.compute.model_copy(update={"skypilot_mode": "ephemeral_cluster"})
    fake_repo = tmp_path / "fake_repo_eph"
    (fake_repo / "infra" / "envs" / "dev").mkdir(parents=True)
    (fake_repo / "pyproject.toml").write_text("[project]\nname='x'\n", encoding="utf-8")
    monkeypatch.setattr(
        "samav.compute.aws_spot.read_terraform_outputs",
        lambda *_args, **_kwargs: {
            "aws_region": "us-east-1",
            "mlops_bucket_name": "samav-mlops-dev",
            "kms_key_arn": (
                "arn:aws:kms:us-east-1:000000000000:key/00000000-0000-0000-0000-000000000000"
            ),
            "spot_worker_role_name": "samav-dev-spot-worker",
        },
    )

    class _FakePricingOk:
        def get_latest_spot_prices(
            self, region: str, instance_types: tuple[str, ...]
        ) -> tuple[SpotPriceQuote, ...]:
            del region, instance_types
            return (
                SpotPriceQuote(
                    instance_type="g4dn.xlarge",
                    availability_zone="us-east-1f",
                    spot_price_usd_per_hour=0.28,
                    timestamp_iso="2026-12-22T00:00:00+00:00",
                ),
            )

        def get_spot_placement_scores(
            self, regions: tuple[str, ...], instance_types: tuple[str, ...]
        ) -> tuple[SpotPlacementScore, ...]:
            del instance_types
            return tuple(SpotPlacementScore(region=r, score=5) for r in regions)

        def verify_spot_iam_readiness(
            self,
            region: str,
            role_name: str,
            *,
            check_controller_role: bool = False,
            controller_role_name: str = "skypilot-v1",
        ) -> SpotIamCheckResult:
            del region, check_controller_role, controller_role_name
            return SpotIamCheckResult(
                role_name=role_name,
                instance_profile_exists=True,
                pass_role_allowed=True,
                controller_pass_role_allowed=True,
                detail="ok",
            )

    class _FakeStorage:
        def head_object_sha256(self, bucket: str, key: str, *, region: str | None = None) -> None:
            del bucket, key, region

        def upload_object_kms(self, request: Any) -> Any:
            return request.sha256

        def download_object(self, request: Any) -> Path:
            _make_fake_smoke_tar(request.dest_path, bundle_id="smoke-spot-eph", backend="aws_spot")
            return Path(request.dest_path)

    calls: list[tuple[str, ...]] = []
    cluster_up = False
    cluster_name = ""

    def _eph_runner(
        argv: tuple[str, ...], *, env: dict[str, str], timeout: int
    ) -> subprocess.CompletedProcess[str]:
        nonlocal cluster_up, cluster_name
        del env, timeout
        calls.append(argv)
        if argv[1:3] == ("jobs", "queue"):
            return subprocess.CompletedProcess(
                list(argv), 1, "", "ClusterNotUpError: No in-progress managed jobs."
            )
        if argv[1] == "launch":
            cluster_name = argv[argv.index("-c") + 1]
            cluster_up = True
            return subprocess.CompletedProcess(list(argv), 0, "", "")
        if argv[1] == "down" and argv[2] == "-y" and argv[3] == cluster_name:
            cluster_up = False
            return subprocess.CompletedProcess(list(argv), 0, "", "")
        if argv[1] == "status":
            stdout = f"{cluster_name} 1m ago UP\n" if cluster_up else "NAME LAUNCHED STATUS\n"
            return subprocess.CompletedProcess(list(argv), 0, stdout, "")
        return subprocess.CompletedProcess(list(argv), 0, "", "")

    res = AwsSpotBackend(
        config=cfg,
        profile=prof,
        repo_root=fake_repo,
        data_dir=tmp_path / "data_eph",
        runner=_eph_runner,
        pricing_port=_FakePricingOk(),
        storage_port=_FakeStorage(),
    ).submit(
        ComputeJobSpec(job_name="eph-smoke", command="echo ok", profile=prof, skip_cloud=True),
        dry_run=False,
    )

    assert ("sky", "down", "-y", cluster_name) in calls
    assert not any(c[:3] == ("sky", "jobs", "queue") for c in calls)
    assert res.auto_stopped is True
    assert res.exit_code == 0
    assert res.smoke_report_path is not None
    rep = GpuSmokeReport.model_validate_json(res.smoke_report_path.read_text(encoding="utf-8"))
    assert rep.auto_teardown_verified is True
    assert rep.status == "pass"


def test_aws_spot_pricing_uses_lookback_and_latest_per_az(monkeypatch: pytest.MonkeyPatch) -> None:
    """B-5: get_latest_spot_prices picks latest timestamp per AZ before min across AZs."""
    now = datetime.now(tz=UTC)
    captured_kwargs: dict[str, Any] = {}

    class _FakeEc2:
        def describe_spot_price_history(self, **kwargs: Any) -> dict[str, Any]:
            captured_kwargs.update(kwargs)
            return {
                "SpotPriceHistory": [
                    {
                        "InstanceType": "g6.xlarge",
                        "AvailabilityZone": "us-east-1a",
                        "SpotPrice": "0.20",  # stale cheap quote
                        "Timestamp": now - timedelta(minutes=50),
                    },
                    {
                        "InstanceType": "g6.xlarge",
                        "AvailabilityZone": "us-east-1a",
                        "SpotPrice": "0.95",  # current expensive quote in 1a
                        "Timestamp": now - timedelta(minutes=5),
                    },
                    {
                        "InstanceType": "g6.xlarge",
                        "AvailabilityZone": "us-east-1b",
                        "SpotPrice": "0.55",  # current quote in 1b
                        "Timestamp": now - timedelta(minutes=10),
                    },
                ]
            }

    adapter = AwsSpotPricingAdapter()
    monkeypatch.setattr(adapter, "_ec2", lambda _region: _FakeEc2())
    quotes = adapter.get_latest_spot_prices("us-east-1", ("g6.xlarge",))
    assert "StartTime" in captured_kwargs
    assert "EndTime" in captured_kwargs
    assert captured_kwargs["EndTime"] > captured_kwargs["StartTime"]
    assert len(quotes) == 1
    assert quotes[0].availability_zone == "us-east-1b"
    assert quotes[0].spot_price_usd_per_hour == 0.55


def test_colab_bootstrap_git_sha_and_decode_replace() -> None:
    """B-7, B-8 & B-21: valid git_sha export, safe log decode, and fallback RunBundle synthesis."""
    import ast

    cfg = _load_profile("colab_gpu")
    assert cfg.compute is not None
    spec = ComputeJobSpec(job_name="echo-test", command="echo ok", profile=cfg.compute)
    with_sha = render_colab_bootstrap_script(
        spec,
        argv=("echo", "ok"),
        git_sha="b" * 40,
        config_hash="c" * 64,
        bundle_id="echo-test-12345678",
    )
    ast.parse(with_sha)
    assert f"EXPORT_GIT_SHA = '{'b' * 40}'" in with_sha
    assert 'errors="replace"' in with_sha
    assert "followlinks=False" in with_sha
    assert "run_bundle.json" in with_sha
    assert "FALLBACK_BUNDLE_ID = 'echo-test-12345678'" in with_sha
    assert f"FALLBACK_CONFIG_HASH = '{'c' * 64}'" in with_sha
    # Sanity-check schema contract of the fallback payload keys against RunBundle
    sample_bundle = RunBundle(
        bundle_id="echo-test-12345678",
        job_name="echo-test",
        backend="colab",
        profile_name=cfg.compute.profile_name,
        created_at_utc="2026-12-21T00:00:00+00:00",
        git_sha="b" * 40,
        config_hash="c" * 64,
        mlflow_experiment_name=cfg.compute.mlflow_experiment_name,
        run_name="echo-test",
        metrics={"exit_code": 0.0},
        artifact_rel_paths=(f"{cfg.compute.compute_subdir}/bootstrap.log",),
        dvc_targets=(),
    )
    assert sample_bundle.sync_state == "pending"
    without_sha = render_colab_bootstrap_script(spec, argv=("echo", "ok"), git_sha="unknown")
    ast.parse(without_sha)
    assert "EXPORT_GIT_SHA = None" in without_sha

    # Fail-fast missing/empty Drive cache check must precede uv sync --extra gpu,
    # and failed fallback bundles must clear dvc_targets.
    assert '"dvc_targets": DVC_TARGETS if exit_code == 0 else []' in with_sha
    assert "if copied_files == 0:" in with_sha
    assert with_sha.index("Google Drive cache directory not found or invalid") < with_sha.index(
        '"--extra", "gpu"'
    )
    assert with_sha.index("if copied_files == 0:") < with_sha.index('"--extra", "gpu"')


def test_safe_extract_tarball_rejects_drive_letter_and_corrupt_archive(tmp_path: Path) -> None:
    """B-11: Reject Windows drive-letter tar entries and wrap corrupt archives as ComputeError."""
    drv_tar = tmp_path / "drv.tar.gz"
    with tarfile.open(drv_tar, mode="w:gz") as tf:
        info = tarfile.TarInfo(name="C:/evil.txt")
        info.size = 2
        tf.addfile(info, io.BytesIO(b"hi"))
    with pytest.raises(ComputeError, match="unsafe tar member name"):
        safe_extract_tarball(
            drv_tar,
            tmp_path / "dest_drv",
            max_members=10,
            max_file_bytes=1024,
            max_total_bytes=2048,
        )

    bad_gz = tmp_path / "corrupt.tar.gz"
    bad_gz.write_bytes(b"not a gzip archive")
    with pytest.raises(ComputeError, match="Failed to extract tarball"):
        safe_extract_tarball(
            bad_gz,
            tmp_path / "dest_corrupt",
            max_members=10,
            max_file_bytes=1024,
            max_total_bytes=2048,
        )


def test_default_colab_runner_forces_utf8_encoding(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent Windows cp1252 UnicodeEncodeError/DecodeError when colab exec prints Rich output."""
    from samav.compute import colab as colab_mod

    captured: dict[str, object] = {}

    def _fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        captured["cmd"] = cmd
        captured.update(kwargs)
        return subprocess.CompletedProcess(cmd, 0, "╭─ ok ─╮\n", "")

    monkeypatch.delenv("PYTHONUTF8", raising=False)
    monkeypatch.delenv("PYTHONIOENCODING", raising=False)
    monkeypatch.setattr(subprocess, "run", _fake_run)

    proc = colab_mod._default_colab_runner(("colab", "exec"), timeout=30)
    assert proc.returncode == 0
    assert captured["encoding"] == "utf-8"
    assert captured["errors"] == "replace"
    env = captured["env"]
    assert isinstance(env, dict)
    assert env["PYTHONUTF8"] == "1"
    assert env["PYTHONIOENCODING"] == "utf-8"


def test_router_resolves_profile_yaml_when_installed_non_editable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-editable wheel installs inside .venv/site-packages fall back to cwd configs/."""
    from samav.compute import router as router_mod

    fake_file = tmp_path / ".venv" / "lib" / "python3.12" / "site-packages" / "samav" / "compute"
    fake_file = fake_file / "router.py"
    repo_root = Path(__file__).resolve().parents[1]
    monkeypatch.setattr(router_mod, "__file__", str(fake_file))
    monkeypatch.chdir(repo_root)

    resolved = router_mod._resolve_profile_yaml_path("heavy_gpu")
    assert resolved == repo_root / "configs" / "compute" / "heavy_gpu.yaml"
    assert resolved.is_file()


def test_aws_spot_region_probe_ranks_scores_splits_storage_and_retries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rank regions by best placement score, keep S3 in TF region, and retry on capacity error."""
    from samav.compute import aws_spot as spot_mod

    cfg = _load_profile("spot_gpu")
    assert cfg.compute is not None
    assert cfg.compute.fallback_regions == ("ap-south-1", "us-east-1", "eu-west-1")
    assert any(item.instance_type == "g4dn.xlarge" for item in cfg.compute.any_of)

    fake_repo = tmp_path / "fake_repo"
    (fake_repo / "infra" / "envs" / "dev").mkdir(parents=True)
    (fake_repo / "pyproject.toml").write_text("[project]\nname='samav'\n", encoding="utf-8")
    (fake_repo / "src" / "samav").mkdir(parents=True)
    (fake_repo / "src" / "samav" / "__init__.py").write_text("", encoding="utf-8")

    monkeypatch.setattr(
        spot_mod,
        "read_terraform_outputs",
        lambda *_args, **_kwargs: {
            "aws_region": "ap-south-1",
            "mlops_bucket_name": "samav-mlops-dev-ap-south-1",
            "kms_key_arn": "arn:aws:kms:ap-south-1:123456789012:key/demo",
            "spot_worker_role_name": "samav-dev-spot-worker",
        },
    )

    class _MultiRegionPricing:
        def __init__(self, scores: dict[str, int], prices: dict[str, float]) -> None:
            self._scores = scores
            self._prices = prices
            self.queried_score_regions: list[tuple[str, ...]] = []

        def get_latest_spot_prices(
            self, region: str, instance_types: tuple[str, ...]
        ) -> tuple[SpotPriceQuote, ...]:
            del instance_types
            return (
                SpotPriceQuote(
                    instance_type="g4dn.xlarge",
                    availability_zone=f"{region}a",
                    spot_price_usd_per_hour=self._prices[region],
                    timestamp_iso="2026-12-22T00:00:00+00:00",
                ),
            )

        def get_spot_placement_scores(
            self, regions: tuple[str, ...], instance_types: tuple[str, ...]
        ) -> tuple[SpotPlacementScore, ...]:
            del instance_types
            self.queried_score_regions.append(regions)
            return tuple(SpotPlacementScore(region=r, score=self._scores[r]) for r in regions)

        def verify_spot_iam_readiness(
            self,
            region: str,
            role_name: str,
            *,
            check_controller_role: bool = False,
            controller_role_name: str = "skypilot-v1",
        ) -> SpotIamCheckResult:
            del region, check_controller_role, controller_role_name
            return SpotIamCheckResult(
                role_name=role_name,
                instance_profile_exists=True,
                pass_role_allowed=True,
                run_instances_allowed=True,
                controller_pass_role_allowed=True,
                detail="ok",
            )

    class _RecordingStorage:
        def __init__(self) -> None:
            self.download_regions: list[str] = []

        def head_object_sha256(self, *_args: Any, **_kwargs: Any) -> str | None:
            return None

        def upload_object_kms(self, _request: Any) -> str:
            return "a" * 64

        def download_object(self, request: Any) -> Path:
            self.download_regions.append(request.region)
            buf = io.BytesIO()
            with tarfile.open(fileobj=buf, mode="w:gz") as tf:
                payload = b"ok\n"
                info = tarfile.TarInfo(name="compute/bootstrap.log")
                info.size = len(payload)
                tf.addfile(info, io.BytesIO(payload))
            request.dest_path.write_bytes(buf.getvalue())
            return Path(request.dest_path)

    # eu-west-1 has highest score (7), ap-south-1 priced out (1.10 > 1.00), us-east-1 eligible (3).
    pricing = _MultiRegionPricing(
        scores={"ap-south-1": 1, "us-east-1": 3, "eu-west-1": 7},
        prices={"ap-south-1": 1.10, "us-east-1": 0.26, "eu-west-1": 0.35},
    )
    storage = _RecordingStorage()
    launch_regions: list[str] = []

    def _retry_runner(
        argv: tuple[str, ...], *, env: dict[str, str], timeout: int
    ) -> subprocess.CompletedProcess[str]:
        del env, timeout
        if argv[1] == "launch":
            task_doc = yaml.safe_load(Path(argv[-1]).read_text(encoding="utf-8"))
            launch_regions.append(task_doc["resources"]["region"])
            assert "SAMAV_AWS_REGION=ap-south-1" in task_doc["run"]
            upload_lines = [ln for ln in task_doc["run"].splitlines() if ln.startswith("region = ")]
            assert len(upload_lines) == 1
            assert "ap-south-1" in upload_lines[0]
            assert "eu-west-1" not in upload_lines[0]
            if len(launch_regions) == 1:
                return subprocess.CompletedProcess(
                    list(argv), 1, "", "InsufficientInstanceCapacity in eu-west-1"
                )
            return subprocess.CompletedProcess(list(argv), 0, "", "")
        return subprocess.CompletedProcess(list(argv), 0, "", "")

    prof = cfg.compute.model_copy(update={"skypilot_mode": "ephemeral_cluster"})
    spec = ComputeJobSpec(
        job_name="region-probe-test",
        command="echo samav-ok",
        profile=prof,
        skip_cloud=True,
    )
    res = AwsSpotBackend(
        config=cfg,
        profile=prof,
        repo_root=fake_repo,
        data_dir=tmp_path / "data",
        runner=_retry_runner,
        pricing_port=pricing,
        storage_port=storage,
    ).submit(spec, dry_run=False)

    assert res.exit_code == 0
    assert pricing.queried_score_regions == [("us-east-1", "eu-west-1")]
    assert launch_regions == ["eu-west-1", "us-east-1"]
    assert storage.download_regions == ["ap-south-1"]
    assert any("retrying in us-east-1" in w for w in res.warnings)

    # Tie-break keeps configured order: ap-south-1 -> us-east-1 -> eu-west-1.
    tied_pricing = _MultiRegionPricing(
        scores={"ap-south-1": 5, "us-east-1": 5, "eu-west-1": 5},
        prices={"ap-south-1": 0.35, "us-east-1": 0.26, "eu-west-1": 0.30},
    )
    ranked, *_rest = AwsSpotBackend(
        config=cfg,
        profile=prof,
        repo_root=fake_repo,
        pricing_port=tied_pricing,
    )._rank_compute_regions(
        pricing=tied_pricing,
        candidate_regions=("ap-south-1", "us-east-1", "eu-west-1"),
        instance_types=("g4dn.xlarge",),
        max_hourly_cost_usd=0.60,
    )
    assert ranked == ("ap-south-1", "us-east-1", "eu-west-1")

    # Explicit region pins a single region and skips probing the others.
    pinned_pricing = _MultiRegionPricing(
        scores={"ap-south-1": 1, "us-east-1": 3, "eu-west-1": 7},
        prices={"ap-south-1": 0.35, "us-east-1": 0.26, "eu-west-1": 0.30},
    )
    pinned_check = AwsSpotBackend(
        config=cfg,
        profile=prof,
        repo_root=fake_repo,
        region="us-east-1",
        runner=_retry_runner,
        pricing_port=pinned_pricing,
    ).check(dry_run=False)
    assert "us-east-1(score=3)" in pinned_check.detail
    assert pinned_pricing.queried_score_regions == [("us-east-1",)]


def test_render_skypilot_job_yaml_separates_compute_and_storage_region(tmp_path: Path) -> None:
    """Keep storage_region on S3 upload and SAMAV_AWS_REGION while compute uses aws_region."""
    cfg = _load_profile("spot_gpu")
    assert cfg.compute is not None
    spec = ComputeJobSpec(
        job_name="cross-region",
        command="echo samav-ok",
        profile=cfg.compute,
        skip_cloud=True,
    )
    _sky_yaml, task_yaml = render_skypilot_job_yaml(
        spec,
        archive_local_path=tmp_path / "src.tar.gz",
        spot_worker_role_name="samav-dev-spot-worker",
        mlops_bucket_name="samav-mlops-dev-ap-south-1",
        kms_key_arn="arn:aws:kms:ap-south-1:123456789012:key/demo",
        aws_region="eu-west-1",
        storage_region="ap-south-1",
        git_sha="a" * 40,
        bundle_id="cross-region-1234",
    )
    task_doc = yaml.safe_load(task_yaml)
    assert task_doc["resources"]["region"] == "eu-west-1"
    assert "SAMAV_AWS_REGION=ap-south-1" in task_doc["run"]
    upload_lines = [ln for ln in task_doc["run"].splitlines() if ln.startswith("region = ")]
    assert len(upload_lines) == 1
    assert "ap-south-1" in upload_lines[0]
    assert "eu-west-1" not in upload_lines[0]
