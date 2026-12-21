"""End-to-end GPU/local smoke payload, teardown finalizer, and read-only verifier."""

import math
import os
import stat
import time
import uuid
from pathlib import Path
from typing import Final, Literal

import numpy as np

from samav.cloud.ports import ObjectStoragePort
from samav.compute.base import (
    GpuSmokeReport,
    GpuSmokeVerificationResult,
    RunBundle,
    StorageCheckStatus,
    StorageSource,
)
from samav.compute.runtime import (
    atomic_write_json,
    load_optional_torch,
    probe_hardware_telemetry,
    read_bounded_json,
    utc_now_iso,
)
from samav.compute.sync import COMPUTE_LOCK_FILENAME, SMOKE_REPORT_FILENAME, write_run_bundle
from samav.config.schema import ComputeConfig, SamavConfig
from samav.errors import CloudInfraError, ComputeError
from samav.utils.locking import pipeline_lock
from samav.utils.provenance import get_git_sha, hash_config, is_git_dirty

GDRIVE_MOUNT_ROOT: Final[Path] = Path("/content/drive")
COLAB_CACHE_RO_DIR: Final[Path] = Path("/tmp/samav_cache_ro")  # noqa: S108


def build_smoke_job_command(profile: ComputeConfig, *, skip_cloud: bool = False) -> str:
    """Build the canonical smoke command executed locally or inside a remote worker VM."""
    if profile.backend == "local":
        return f"samav compute smoke --backend local -o compute.matmul_size={profile.matmul_size}"
    parts = [
        "uv run --frozen --no-sync samav compute smoke --in-worker",
        f"--backend {profile.backend}",
        f"--gpu {profile.gpu_type}",
        f"--profile {profile.profile_name}",
    ]
    if skip_cloud:
        parts.append("--skip-cloud")
    parts.append(f"-o compute.matmul_size={profile.matmul_size}")
    return " ".join(parts)


def _default_object_storage_port() -> ObjectStoragePort:
    """Lazily instantiate AwsObjectStorageAdapter to preserve cloud boundary isolation."""
    from samav.cloud.aws_adapter import AwsObjectStorageAdapter

    return AwsObjectStorageAdapter()


def _run_matmul_benchmark(
    size: int,
    *,
    seed: int,
    cuda_available: bool,
    amp_dtype: str,
) -> tuple[float, float]:
    """Run deterministic N x N matmul benchmark and return (latency_ms, finite_checksum)."""
    torch_mod = load_optional_torch()
    if torch_mod is not None:
        torch_mod.manual_seed(seed)
        device = "cuda:0" if cuda_available else "cpu"
        a = torch_mod.randn((size, size), device=device)
        b = torch_mod.randn((size, size), device=device)
        if cuda_available:
            dtype_attr = getattr(torch_mod, amp_dtype, torch_mod.float16)
            with torch_mod.autocast(device_type="cuda", dtype=dtype_attr):
                _ = torch_mod.matmul(a, b)
            torch_mod.cuda.synchronize()
            start_ns = time.perf_counter_ns()
            with torch_mod.autocast(device_type="cuda", dtype=dtype_attr):
                out = torch_mod.matmul(a, b)
            torch_mod.cuda.synchronize()
            elapsed_ns = time.perf_counter_ns() - start_ns
        else:
            _ = torch_mod.matmul(a, b)
            start_ns = time.perf_counter_ns()
            out = torch_mod.matmul(a, b)
            elapsed_ns = time.perf_counter_ns() - start_ns
        checksum = float(out.float().mean().item())
        return max(elapsed_ns / 1_000_000.0, 1e-6), checksum

    rng = np.random.default_rng(seed)
    mat_a = rng.standard_normal((size, size), dtype=np.float32)
    mat_b = rng.standard_normal((size, size), dtype=np.float32)
    start_ns = time.perf_counter_ns()
    out_np = np.matmul(mat_a, mat_b)
    elapsed_ns = time.perf_counter_ns() - start_ns
    checksum = float(np.mean(out_np, dtype=np.float64))
    return max(elapsed_ns / 1_000_000.0, 1e-6), checksum


def _check_storage_access(
    compute_cfg: ComputeConfig,
    *,
    data_dir: Path,
    skip_cloud: bool,
    mlops_bucket: str | None = None,
    aws_region: str | None = None,
    storage_port: ObjectStoragePort | None = None,
) -> tuple[StorageSource, StorageCheckStatus, str, list[str]]:
    """Verify read-only Drive cache, S3 access, or local data readability."""
    warnings: list[str] = []
    if skip_cloud:
        return "skipped", "skipped", "Storage check skipped (skip_cloud/SAMAV_SKIP_CLOUD)", warnings

    if compute_cfg.backend == "colab" and compute_cfg.mount_gdrive_ro:
        if not GDRIVE_MOUNT_ROOT.exists():
            return (
                "gdrive_ro",
                "fail",
                f"Google Drive mount not found at {GDRIVE_MOUNT_ROOT}",
                warnings,
            )
        if not COLAB_CACHE_RO_DIR.exists():
            return (
                "gdrive_ro",
                "fail",
                f"Read-only staging directory missing at {COLAB_CACHE_RO_DIR}",
                warnings,
            )
        writable_paths: list[str] = []
        for root_str, dir_names, file_names in os.walk(COLAB_CACHE_RO_DIR, followlinks=False):
            root_path = Path(root_str)
            try:
                if stat.S_IMODE(root_path.lstat().st_mode) & 0o222:
                    writable_paths.append(str(root_path))
            except OSError as exc:
                return (
                    "gdrive_ro",
                    "fail",
                    f"Unable to stat staging directory {root_path}: {exc}",
                    warnings,
                )
            for name in (*dir_names, *file_names):
                child = root_path / name
                try:
                    if stat.S_IMODE(child.lstat().st_mode) & 0o222:
                        writable_paths.append(str(child))
                except OSError:
                    continue
        if writable_paths:
            return (
                "gdrive_ro",
                "fail",
                f"Staging directory {COLAB_CACHE_RO_DIR} has writable mode bits on: "
                f"{writable_paths[:3]}",
                warnings,
            )

        is_root = hasattr(os, "geteuid") and os.geteuid() == 0
        if is_root:
            warnings.append(
                "Running as root (uid=0, CAP_DAC_OVERRIDE bypasses POSIX DAC write rejection); "
                f"verified zero write mode bits on {COLAB_CACHE_RO_DIR}"
            )
            ro_detail = (
                f"Drive mounted (convention RO) and {COLAB_CACHE_RO_DIR} verified "
                "mode 0o555/0o444 (root write probe skipped)"
            )
        else:
            probe_path = COLAB_CACHE_RO_DIR / ".write_probe"
            try:
                with probe_path.open("w", encoding="utf-8") as handle:
                    handle.write("probe")
            except PermissionError:
                pass
            else:
                probe_path.unlink(missing_ok=True)
                return (
                    "gdrive_ro",
                    "fail",
                    f"Staging directory {COLAB_CACHE_RO_DIR} permitted write access",
                    warnings,
                )
            ro_detail = (
                f"Drive mounted (convention RO) and {COLAB_CACHE_RO_DIR} verified write-rejected"
            )

        if compute_cfg.gdrive_cache_dir and not Path(compute_cfg.gdrive_cache_dir).exists():
            warnings.append(
                f"Drive cache path {compute_cfg.gdrive_cache_dir} not yet populated "
                "(DEAP cache staging deferred to P1-S08)"
            )
            return (
                "gdrive_ro",
                "pass",
                f"{ro_detail}; cache folder pending P1-S08",
                warnings,
            )
        return ("gdrive_ro", "pass", ro_detail, warnings)

    if compute_cfg.backend == "aws_spot":
        if not mlops_bucket or not aws_region:
            return (
                "s3_mlops",
                "fail",
                "mlops_bucket and aws_region are required for AWS Spot S3 read probe",
                warnings,
            )
        port = storage_port if storage_port is not None else _default_object_storage_port()
        try:
            port.head_object_sha256(mlops_bucket, "compute-runs/_probe", region=aws_region)
        except CloudInfraError as exc:
            return "s3_mlops", "fail", f"S3 probe failed for {mlops_bucket}: {exc}", warnings
        return (
            "s3_mlops",
            "pass",
            f"Authenticated S3 HEAD probe passed for {mlops_bucket}",
            warnings,
        )

    if data_dir.exists() and data_dir.is_dir():
        return "local_data", "pass", f"Local data directory readable: {data_dir}", warnings
    data_dir.mkdir(parents=True, exist_ok=True)
    return "local_data", "pass", f"Local data directory initialized: {data_dir}", warnings


def run_smoke_payload(
    *,
    config: SamavConfig,
    data_dir: Path | None = None,
    repo_root: Path | None = None,
    skip_cloud: bool = False,
    mlops_bucket: str | None = None,
    aws_region: str | None = None,
    storage_port: ObjectStoragePort | None = None,
) -> tuple[GpuSmokeReport, RunBundle]:
    """Execute end-to-end GPU/local smoke benchmark and persist report + RunBundle."""
    if config.compute is None:
        msg = "SamavConfig.compute is required for GPU smoke test"
        raise ComputeError(msg)
    compute_cfg = config.compute
    effective_data_dir = (data_dir if data_dir is not None else config.paths.data_dir).resolve()
    compute_dir = effective_data_dir / compute_cfg.compute_subdir
    bundle_id = f"smoke-{compute_cfg.backend}-{uuid.uuid4().hex[:10]}"

    telemetry = probe_hardware_telemetry()
    errors: list[str] = []
    warnings: list[str] = []

    if compute_cfg.backend in {"colab", "aws_spot"}:
        if telemetry.torch_version is None:
            errors.append(
                f"Backend {compute_cfg.backend!r} requires PyTorch ([gpu] extra) installed"
            )
        if not telemetry.cuda_available:
            errors.append(f"Backend {compute_cfg.backend!r} requires cuda_available=True")

    if compute_cfg.backend in {"colab", "aws_spot"} and not telemetry.cuda_available:
        latency_ms = 1e-6
        checksum = 0.0
        warnings.append("Skipped matmul benchmark because cuda_available=False on remote backend")
    else:
        latency_ms, checksum = _run_matmul_benchmark(
            compute_cfg.matmul_size,
            seed=config.seed,
            cuda_available=telemetry.cuda_available,
            amp_dtype=telemetry.amp_dtype,
        )
        if not math.isfinite(checksum) or not math.isfinite(latency_ms) or latency_ms <= 0.0:
            errors.append(
                f"Non-finite or invalid matmul benchmark result: {latency_ms}, {checksum}"
            )
            checksum = 0.0 if not math.isfinite(checksum) else checksum
            latency_ms = max(latency_ms, 1e-6) if math.isfinite(latency_ms) else 1e-6

    rounded_latency_ms = max(round(latency_ms, 4), 1e-6)

    storage_source, storage_status, storage_detail, storage_warnings = _check_storage_access(
        compute_cfg,
        data_dir=effective_data_dir,
        skip_cloud=skip_cloud,
        mlops_bucket=mlops_bucket,
        aws_region=aws_region,
        storage_port=storage_port,
    )
    warnings.extend(storage_warnings)
    if storage_status == "fail":
        errors.append(storage_detail)

    git_sha = get_git_sha(repo_root)
    git_dirty = is_git_dirty(repo_root)
    config_hash = hash_config(config)
    now_iso = utc_now_iso()

    # Local runs have no remote VM to stop; remote runs finalize teardown after VM stop check.
    auto_teardown_verified = compute_cfg.backend == "local"
    report_status: Literal["pass", "fail"] = "pass" if not errors else "fail"

    report = GpuSmokeReport(
        bundle_id=bundle_id,
        generated_at_utc=now_iso,
        backend=compute_cfg.backend,
        profile_name=compute_cfg.profile_name,
        requested_gpu_type=compute_cfg.gpu_type,
        git_sha=git_sha,
        config_hash=config_hash,
        telemetry=telemetry,
        matmul_size=compute_cfg.matmul_size,
        matmul_latency_ms=rounded_latency_ms,
        matmul_checksum=checksum,
        storage_source=storage_source,
        storage_check_status=storage_status,
        storage_detail=storage_detail,
        auto_teardown_verified=auto_teardown_verified,
        mlflow_run_id=None,
        status=report_status,
        errors=tuple(errors),
        warnings=tuple(warnings),
    )

    report_rel = f"{compute_cfg.compute_subdir}/{SMOKE_REPORT_FILENAME}"
    bundle = RunBundle(
        bundle_id=bundle_id,
        job_name="gpu_smoke_test",
        backend=compute_cfg.backend,
        profile_name=compute_cfg.profile_name,
        created_at_utc=now_iso,
        git_sha=git_sha,
        git_dirty=git_dirty,
        config_hash=config_hash,
        mlflow_experiment_name=compute_cfg.mlflow_experiment_name,
        run_name=f"gpu_smoke_test-{compute_cfg.backend}",
        tags={
            "compute_backend": compute_cfg.backend,
            "gpu_type": compute_cfg.gpu_type,
            "amp_dtype": telemetry.amp_dtype,
        },
        params={
            "smoke_matmul_size": str(compute_cfg.matmul_size),
            "smoke_device": telemetry.device,
            "smoke_gpu_model": telemetry.gpu_model or "cpu",
        },
        metrics={
            "matmul_latency_ms": rounded_latency_ms,
            "matmul_checksum": checksum,
            "cuda_available": 1.0 if telemetry.cuda_available else 0.0,
        },
        artifact_rel_paths=(report_rel,),
        dvc_targets=(),
        sync_state="skipped" if skip_cloud else "pending",
    )

    lock_warnings: list[str] = []
    with pipeline_lock(
        compute_dir / COMPUTE_LOCK_FILENAME,
        timeout_seconds=compute_cfg.lock_timeout_seconds,
        stale_ttl_seconds=compute_cfg.stale_lock_ttl_seconds,
        warnings=lock_warnings,
        error_cls=ComputeError,
    ):
        if lock_warnings:
            report = report.model_copy(update={"warnings": (*report.warnings, *lock_warnings)})
        atomic_write_json(compute_dir / SMOKE_REPORT_FILENAME, report)
        write_run_bundle(compute_dir / "runs" / bundle_id / "run_bundle.json", bundle)

    return report, bundle


def finalize_smoke_report_teardown(
    report_path: Path,
    *,
    auto_teardown_verified: bool,
    compute_cfg: ComputeConfig,
) -> GpuSmokeReport:
    """Atomically stamp observed teardown status onto gpu_smoke_report.json after stop check."""
    lock_warnings: list[str] = []
    with pipeline_lock(
        report_path.parent / COMPUTE_LOCK_FILENAME,
        timeout_seconds=compute_cfg.lock_timeout_seconds,
        stale_ttl_seconds=compute_cfg.stale_lock_ttl_seconds,
        warnings=lock_warnings,
        error_cls=ComputeError,
    ):
        report = read_bounded_json(
            report_path,
            GpuSmokeReport,
            max_bytes=compute_cfg.max_report_bytes,
        )
        errors = list(report.errors)
        status = report.status
        if not auto_teardown_verified:
            teardown_err = "Remote compute runtime teardown was not verified after job exit"
            if teardown_err not in errors:
                errors.append(teardown_err)
            status = "fail"
        updated = report.model_copy(
            update={
                "auto_teardown_verified": auto_teardown_verified,
                "status": status,
                "errors": tuple(errors),
            }
        )
        atomic_write_json(report_path, updated)
        return updated


def verify_smoke_report(
    report_path: Path,
    *,
    compute_cfg: ComputeConfig,
    allow_cpu: bool = False,
) -> GpuSmokeVerificationResult:
    """Read-only validation of gpu_smoke_report.json against Pydantic and runtime guardrails."""
    try:
        report = read_bounded_json(
            report_path,
            GpuSmokeReport,
            max_bytes=compute_cfg.max_report_bytes,
        )
    except ComputeError as exc:
        return GpuSmokeVerificationResult(
            passed=False,
            allow_cpu=allow_cpu,
            report_path=report_path,
            report=None,
            errors=(str(exc),),
        )

    errors: list[str] = list(report.errors)
    warnings: list[str] = list(report.warnings)
    if report.status != "pass":
        errors.append(f"Report status is {report.status!r}, expected 'pass'")
    if report.storage_check_status == "fail":
        errors.append(f"Storage check failed: {report.storage_detail}")
    if not report.auto_teardown_verified:
        errors.append("auto_teardown_verified is False")

    if not allow_cpu:
        if not report.telemetry.cuda_available:
            errors.append("cuda_available is False (pass --allow-cpu for CPU verification)")
        if not report.telemetry.device.startswith("cuda"):
            errors.append(f"Expected CUDA device, got {report.telemetry.device!r}")
        if report.telemetry.torch_version is None:
            errors.append("torch_version is missing (PyTorch [gpu] extra required)")
        if report.telemetry.amp_dtype not in {"bfloat16", "float16"}:
            errors.append(f"Expected GPU AMP dtype, got {report.telemetry.amp_dtype!r}")

    return GpuSmokeVerificationResult(
        passed=not errors,
        allow_cpu=allow_cpu,
        report_path=report_path,
        report=report,
        errors=tuple(errors),
        warnings=tuple(warnings),
    )
