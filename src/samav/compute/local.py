"""LocalBackend executing zero-cost CPU/local-CUDA jobs and offline CI smoke checks."""

import shlex
import subprocess
import tempfile
from pathlib import Path

from samav.compute.base import (
    BackendCheckReport,
    ComputeJobSpec,
    ComputeSubmitResult,
    RuntimeJobRecord,
    SyncResult,
    TeardownResult,
)
from samav.compute.runtime import (
    ProcessRunner,
    probe_hardware_telemetry,
    tokenize_safe_job_command,
)
from samav.compute.smoke import run_smoke_payload
from samav.compute.sync import SMOKE_REPORT_FILENAME, sync_pending_bundles, sync_run_bundle
from samav.config.loader import resolve_skip_cloud
from samav.config.schema import ComputeBackendName, SamavConfig
from samav.errors import ComputeError


def _default_local_runner(
    argv: tuple[str, ...],
    *,
    cwd: Path,
    timeout: int,
) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            list(argv),
            cwd=cwd,
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout,
        )
    except (FileNotFoundError, OSError, subprocess.TimeoutExpired) as exc:
        msg = f"Local job command failed: {exc}"
        raise ComputeError(msg) from exc


class LocalBackend:
    """Zero-cost local compute backend for dev and CI."""

    def __init__(
        self,
        *,
        config: SamavConfig,
        repo_root: Path,
        data_dir: Path | None = None,
        runner: ProcessRunner | None = None,
    ) -> None:
        self._config = config
        self._repo_root = repo_root.resolve()
        self._data_dir = (data_dir if data_dir is not None else config.paths.data_dir).resolve()
        self._runner = runner

    @property
    def name(self) -> ComputeBackendName:
        return "local"

    def check(self, *, dry_run: bool = False) -> BackendCheckReport:
        del dry_run
        telemetry = probe_hardware_telemetry()
        accel_label = (
            f"{telemetry.gpu_model} ({telemetry.amp_dtype})"
            if telemetry.cuda_available and telemetry.gpu_model
            else "CPU fallback (float32)"
        )
        return BackendCheckReport(
            backend="local",
            status="ok",
            cli_available=True,
            authenticated=True,
            hourly_cost_cap_usd=0.0,
            detail=f"Local runtime ready: Python {telemetry.python_version}, {accel_label}",
        )

    def submit(self, spec: ComputeJobSpec, *, dry_run: bool = False) -> ComputeSubmitResult:
        argv = tokenize_safe_job_command(
            spec.command,
            allowed_executables=spec.profile.allowed_executables,
        )
        rendered = (
            f"backend: local\n"
            f"profile: {spec.profile.profile_name}\n"
            f"job_name: {spec.job_name}\n"
            f"argv: {list(argv)}\n"
            f"command: {shlex.join(argv)}\n"
        )
        if dry_run:
            with tempfile.TemporaryDirectory(prefix="samav_local_dry_"):
                return ComputeSubmitResult(
                    job_name=spec.job_name,
                    backend="local",
                    profile_name=spec.profile.profile_name,
                    dry_run=True,
                    exit_code=0,
                    rendered_spec=rendered,
                    auto_stopped=True,
                )

        effective_skip_cloud = resolve_skip_cloud(spec.skip_cloud)
        compute_dir = self._data_dir / spec.profile.compute_subdir

        if spec.job_name == "gpu_smoke_test":
            effective_cfg = self._config.model_copy(update={"compute": spec.profile})
            report, bundle = run_smoke_payload(
                config=effective_cfg,
                data_dir=self._data_dir,
                repo_root=self._repo_root,
                skip_cloud=effective_skip_cloud,
            )
            bundle_path = compute_dir / "runs" / bundle.bundle_id / "run_bundle.json"
            report_path = compute_dir / SMOKE_REPORT_FILENAME
            mlflow_run_id: str | None = None
            warnings: list[str] = list(report.warnings)
            if not effective_skip_cloud:
                sync_res = sync_run_bundle(
                    bundle_path,
                    config=effective_cfg,
                    repo_root=self._repo_root,
                    data_dir=self._data_dir,
                    skip_dvc=spec.skip_dvc,
                )
                mlflow_run_id = sync_res.mlflow_run_ids.get(bundle.bundle_id)
                warnings.extend(sync_res.warnings)
                warnings.extend(sync_res.errors)
            return ComputeSubmitResult(
                job_name=spec.job_name,
                backend="local",
                profile_name=spec.profile.profile_name,
                dry_run=False,
                exit_code=0 if report.status == "pass" else 1,
                rendered_spec=rendered,
                bundle_path=bundle_path,
                smoke_report_path=report_path,
                mlflow_run_id=mlflow_run_id,
                auto_stopped=True,
                warnings=tuple(warnings),
            )

        timeout_sec = spec.profile.max_runtime_minutes * 60
        if self._runner is not None:
            proc = self._runner(argv, cwd=self._repo_root, timeout=timeout_sec)
        else:
            proc = _default_local_runner(argv, cwd=self._repo_root, timeout=timeout_sec)
        warnings_out: tuple[str, ...] = ()
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()
            warnings_out = (detail[:400],)
        return ComputeSubmitResult(
            job_name=spec.job_name,
            backend="local",
            profile_name=spec.profile.profile_name,
            dry_run=False,
            exit_code=int(proc.returncode),
            rendered_spec=rendered,
            auto_stopped=True,
            warnings=warnings_out,
        )

    def status(self) -> tuple[RuntimeJobRecord, ...]:
        return ()

    def down(
        self,
        *,
        all_jobs: bool = False,
        session_id: str | None = None,
        dry_run: bool = False,
    ) -> TeardownResult:
        del all_jobs, session_id
        return TeardownResult(
            backend="local",
            dry_run=dry_run,
            detail="No remote runtimes managed by LocalBackend",
        )

    def sync(
        self,
        bundle_path: Path | None = None,
        *,
        skip_dvc: bool = False,
        dry_run: bool = False,
    ) -> SyncResult:
        if bundle_path is not None:
            return sync_run_bundle(
                bundle_path,
                config=self._config,
                repo_root=self._repo_root,
                data_dir=self._data_dir,
                skip_dvc=skip_dvc,
                dry_run=dry_run,
            )
        if self._config.compute is None:
            msg = "SamavConfig.compute is required for LocalBackend.sync"
            raise ComputeError(msg)
        compute_dir = self._data_dir / self._config.compute.compute_subdir
        return sync_pending_bundles(
            compute_dir,
            config=self._config,
            repo_root=self._repo_root,
            data_dir=self._data_dir,
            skip_dvc=skip_dvc,
            dry_run=dry_run,
        )
