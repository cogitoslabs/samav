"""ColabBackend automating Google Colab Pro via google-colab-cli (POSIX / WSL2)."""

import os
import re
import shutil
import subprocess
import tempfile
import uuid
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
    build_clean_source_archive,
    safe_extract_tarball,
    tokenize_safe_job_command,
)
from samav.compute.smoke import finalize_smoke_report_teardown
from samav.compute.sync import SMOKE_REPORT_FILENAME, sync_pending_bundles, sync_run_bundle
from samav.config.loader import resolve_skip_cloud
from samav.config.schema import ComputeBackendName, ComputeConfig, SamavConfig
from samav.errors import ComputeError

_WINDOWS_DRIVE_RE = re.compile(r"^([A-Za-z]):[\\/](.*)$")
_CU_BALANCE_RE = re.compile(
    r"(?:remaining|balance|available|compute\s+units?)[^\d]{0,20}(\d+(?:\.\d+)?)",
    re.IGNORECASE,
)


def windows_to_wsl_path(path: Path) -> str:
    """Translate a Windows drive path (e.g. E:\\dev\\a) into its WSL2 /mnt/e/... equivalent."""
    raw = str(path)
    match = _WINDOWS_DRIVE_RE.match(raw)
    if match:
        drive = match.group(1).lower()
        rest = match.group(2).replace("\\", "/")
        return f"/mnt/{drive}/{rest}"
    return raw.replace("\\", "/")


def _default_colab_runner(
    argv: tuple[str, ...],
    *,
    timeout: int,
) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            list(argv),
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout,
        )
    except FileNotFoundError as exc:
        msg = f"Required executable {argv[0]!r} not found on PATH"
        raise ComputeError(msg) from exc
    except (OSError, subprocess.TimeoutExpired) as exc:
        msg = f"Colab CLI command failed ({' '.join(argv[:3])}): {exc}"
        raise ComputeError(msg) from exc


def parse_cu_balance(usage_stdout: str) -> float | None:
    """Best-effort extraction of remaining Colab Compute Units from `colab usage` output."""
    match = _CU_BALANCE_RE.search(usage_stdout)
    if match is None:
        return None
    try:
        value = float(match.group(1))
    except ValueError:
        return None
    return value if value >= 0.0 else None


def parse_colab_sessions(sessions_stdout: str) -> list[RuntimeJobRecord]:
    """Parse `colab sessions` tabular/line output into RuntimeJobRecord entries."""
    records: list[RuntimeJobRecord] = []
    for raw_line in sessions_stdout.splitlines():
        line = raw_line.strip()
        if not line or line.lower().startswith(("session", "name", "---", "no active")):
            continue
        parts = line.split()
        session_id = parts[0]
        status = parts[1] if len(parts) > 1 else "active"
        gpu = parts[2] if len(parts) > 2 else None
        records.append(
            RuntimeJobRecord(
                backend="colab",
                runtime_id=session_id,
                name=session_id,
                status=status,
                gpu_or_instance=gpu,
            )
        )
    return records


def render_colab_bootstrap_script(
    spec: ComputeJobSpec,
    *,
    argv: tuple[str, ...],
    remote_archive_path: str = "/tmp/samav_src.tar.gz",  # noqa: S108
    remote_work_dir: str = "/tmp/samav_work",  # noqa: S108
    remote_out_tar: str = "/tmp/samav_out.tar.gz",  # noqa: S108
) -> str:
    """Render deterministic, secret-free Python bootstrap script executed via `colab exec`."""
    gdrive_dir = spec.profile.gdrive_cache_dir or ""
    mount_gdrive = spec.profile.mount_gdrive_ro
    output_paths = list(spec.output_rel_paths)
    compute_subdir = spec.profile.compute_subdir
    argv_list = list(argv)

    return f'''"""Auto-generated SAMAV P1-S07 Colab Pro bootstrap script."""
import os
import shutil
import subprocess
import tarfile
from pathlib import Path

WORK_DIR = Path({remote_work_dir!r})
SRC_TAR = Path({remote_archive_path!r})
OUT_TAR = Path({remote_out_tar!r})
CACHE_RO = Path("/tmp/samav_cache_ro")
GDRIVE_CACHE_DIR = Path({gdrive_dir!r}) if {bool(gdrive_dir)!r} else None
MOUNT_GDRIVE_RO = {mount_gdrive!r}
COMPUTE_SUBDIR = {compute_subdir!r}
OUTPUT_REL_PATHS = {output_paths!r}
JOB_ARGV = {argv_list!r}

if WORK_DIR.exists():
    shutil.rmtree(WORK_DIR)
WORK_DIR.mkdir(parents=True, exist_ok=True)

with tarfile.open(SRC_TAR, "r:gz") as tf:
    tf.extractall(WORK_DIR, filter="data")

if MOUNT_GDRIVE_RO:
    if CACHE_RO.exists():
        for root, dirs, files in os.walk(CACHE_RO):
            os.chmod(root, 0o755)
            for fname in files:
                os.chmod(Path(root) / fname, 0o644)
        shutil.rmtree(CACHE_RO)
    CACHE_RO.mkdir(parents=True, exist_ok=True)
    # Convention-enforced read-only access on /content/drive; OS-enforced a-w on staging dir.
    if GDRIVE_CACHE_DIR is not None and GDRIVE_CACHE_DIR.is_dir():
        for src_file in sorted(GDRIVE_CACHE_DIR.rglob("*")):
            if src_file.is_file() and not src_file.is_symlink():
                rel = src_file.relative_to(GDRIVE_CACHE_DIR)
                dst = CACHE_RO / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_file, dst)
    for root, dirs, files in os.walk(CACHE_RO, topdown=False):
        for fname in files:
            os.chmod(Path(root) / fname, 0o444)
        for dname in dirs:
            os.chmod(Path(root) / dname, 0o555)
    os.chmod(CACHE_RO, 0o555)

if shutil.which("uv") is None:
    subprocess.run(
        ["python3", "-m", "pip", "install", "-q", "uv"],
        check=True,
    )

subprocess.run(["uv", "python", "install", "3.12"], cwd=WORK_DIR, check=True)
subprocess.run(
    ["uv", "sync", "--frozen", "--extra", "gpu", "--python", "3.12"],
    cwd=WORK_DIR,
    check=True,
)

env = dict(os.environ)
env["SAMAV_SKIP_CLOUD"] = "1"
env["SAMAV_COLAB_CACHE_RO"] = str(CACHE_RO)

compute_dir = WORK_DIR / "data" / COMPUTE_SUBDIR
compute_dir.mkdir(parents=True, exist_ok=True)
log_path = compute_dir / "bootstrap.log"

with log_path.open("w", encoding="utf-8") as log_handle:
    proc = subprocess.run(
        JOB_ARGV,
        cwd=WORK_DIR,
        env=env,
        stdout=log_handle,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )

print(log_path.read_text(encoding="utf-8")[-4000:])

with tarfile.open(OUT_TAR, "w:gz") as out_tf:
    data_dir = WORK_DIR / "data"
    if compute_dir.is_dir():
        for item in sorted(compute_dir.rglob("*")):
            if item.is_file() and not item.is_symlink():
                out_tf.add(item, arcname=item.relative_to(data_dir).as_posix())
    for rel in OUTPUT_REL_PATHS:
        candidate = data_dir / rel
        if candidate.is_file() and not candidate.is_symlink():
            out_tf.add(candidate, arcname=rel)

raise SystemExit(proc.returncode)
'''


class ColabBackend:
    """Google Colab Pro compute backend wrapping google-colab-cli (POSIX or WSL2)."""

    def __init__(
        self,
        *,
        config: SamavConfig,
        profile: ComputeConfig,
        repo_root: Path,
        data_dir: Path | None = None,
        runner: ProcessRunner | None = None,
    ) -> None:
        self._config = config
        self._profile = profile
        self._repo_root = repo_root.resolve()
        self._data_dir = (data_dir if data_dir is not None else config.paths.data_dir).resolve()
        self._runner = runner

    @property
    def name(self) -> ComputeBackendName:
        return "colab"

    def _cli_prefix(self) -> tuple[str, ...]:
        if shutil.which("colab") is not None:
            return ("colab",)
        if os.name == "nt":
            return ("wsl", "--", "colab")
        return ("colab",)

    def _to_cli_path(self, path: Path) -> str:
        prefix = self._cli_prefix()
        if prefix[0] == "wsl":
            return windows_to_wsl_path(path)
        return str(path)

    def _run_cli(self, args: tuple[str, ...], *, timeout: int) -> subprocess.CompletedProcess[str]:
        full_argv = (*self._cli_prefix(), *args)
        if self._runner is not None:
            proc: subprocess.CompletedProcess[str] = self._runner(full_argv, timeout=timeout)
            return proc
        return _default_colab_runner(full_argv, timeout=timeout)

    def check(self, *, dry_run: bool = False) -> BackendCheckReport:
        remediation = "Run in WSL2: uv tool install google-colab-cli && colab usage"
        if dry_run:
            return BackendCheckReport(
                backend="colab",
                status="ok",
                cli_available=shutil.which("colab") is not None or os.name == "nt",
                authenticated=None,
                hourly_cost_cap_usd=0.0,
                detail="Colab dry-run check (live OAuth/CU balance skipped)",
                remediation=remediation,
            )

        timeout = self._profile.cli_probe_timeout_seconds
        try:
            ver_proc = self._run_cli(("version",), timeout=timeout)
        except ComputeError as exc:
            return BackendCheckReport(
                backend="colab",
                status="unconfigured",
                cli_available=False,
                authenticated=False,
                hourly_cost_cap_usd=0.0,
                detail=str(exc),
                remediation=remediation,
            )

        if ver_proc.returncode != 0:
            detail = (ver_proc.stderr or ver_proc.stdout or "colab CLI unavailable").strip()
            return BackendCheckReport(
                backend="colab",
                status="unconfigured",
                cli_available=False,
                authenticated=False,
                hourly_cost_cap_usd=0.0,
                detail=detail[:400],
                remediation=remediation,
            )

        try:
            usage_proc = self._run_cli(("usage",), timeout=timeout)
        except ComputeError as exc:
            return BackendCheckReport(
                backend="colab",
                status="warn",
                cli_available=True,
                authenticated=None,
                hourly_cost_cap_usd=0.0,
                detail=f"colab CLI found but usage probe failed: {exc}",
                remediation=remediation,
            )

        raw_usage = (usage_proc.stdout or usage_proc.stderr or "").strip()
        if usage_proc.returncode != 0:
            return BackendCheckReport(
                backend="colab",
                status="unconfigured",
                cli_available=True,
                authenticated=False,
                hourly_cost_cap_usd=0.0,
                cu_summary=raw_usage[:240] or None,
                detail=f"Colab OAuth not configured: {raw_usage[:300]}",
                remediation=remediation,
            )

        cu_balance = parse_cu_balance(raw_usage)
        warnings: list[str] = []
        if cu_balance is None:
            warnings.append("Could not parse numeric CU balance from `colab usage`; raw text kept")
        return BackendCheckReport(
            backend="colab",
            status="ok" if cu_balance is None or cu_balance > 0.0 else "warn",
            cli_available=True,
            authenticated=True,
            cu_balance=cu_balance,
            cu_summary=raw_usage[:240] or None,
            hourly_cost_cap_usd=0.0,
            detail=f"Colab CLI ready ({ver_proc.stdout.strip() or 'ok'})",
            warnings=tuple(warnings),
        )

    def _copy_extracted_outputs(self, stage_dir: Path) -> tuple[Path | None, Path | None]:
        """Copy extracted remote outputs into self._data_dir and locate report/bundle."""
        smoke_report_path: Path | None = None
        bundle_path: Path | None = None
        for src in sorted(stage_dir.rglob("*")):
            if not src.is_file() or src.is_symlink():
                continue
            rel = src.relative_to(stage_dir)
            dest = (self._data_dir / rel).resolve()
            if not dest.is_relative_to(self._data_dir):
                msg = f"Extracted Colab artifact escapes data_dir: {rel}"
                raise ComputeError(msg)
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_name(f"{dest.name}.tmp")
            shutil.copy2(src, tmp)
            os.replace(tmp, dest)
            if rel.name == SMOKE_REPORT_FILENAME:
                smoke_report_path = dest
            if rel.name == "run_bundle.json":
                bundle_path = dest
        return smoke_report_path, bundle_path

    def submit(self, spec: ComputeJobSpec, *, dry_run: bool = False) -> ComputeSubmitResult:
        argv = tokenize_safe_job_command(
            spec.command,
            allowed_executables=spec.profile.allowed_executables,
        )
        bootstrap_script = render_colab_bootstrap_script(spec, argv=argv)
        planned_session = f"samav-{spec.job_name[:24]}-{uuid.uuid4().hex[:8]}"
        prefix_str = " ".join(self._cli_prefix())
        rendered = (
            f"# Planned Colab Pro execution ({spec.profile.profile_name})\n"
            f"# Session: {planned_session} | GPU: {spec.profile.gpu_type} | "
            f"Auto-stop: finally -> colab stop -s {planned_session}\n"
            f"# Commands:\n"
            f"#   {prefix_str} new -s {planned_session} --gpu {spec.profile.gpu_type}\n"
            + (
                f"#   {prefix_str} drivemount -s {planned_session} /content/drive\n"
                if spec.profile.mount_gdrive_ro
                else ""
            )
            + (
                f"#   {prefix_str} upload -s {planned_session} "
                "<archive.tar.gz> /tmp/samav_src.tar.gz\n"
            )
            + f"#   {prefix_str} upload -s {planned_session} "
            "<bootstrap.py> /tmp/samav_bootstrap.py\n"
            f"#   {prefix_str} exec -s {planned_session} -f /tmp/samav_bootstrap.py\n"
            f"#   {prefix_str} download -s {planned_session} "
            "/tmp/samav_out.tar.gz <local_out.tar.gz>\n"  # noqa: S108
            f"#   {prefix_str} stop -s {planned_session}\n"
            f"\n{bootstrap_script}"
        )

        # Always build and secret-scan the clean source archive inside an auto-cleaned temp dir.
        with tempfile.TemporaryDirectory(prefix="samav_colab_") as tmp_dir_str:
            tmp_dir = Path(tmp_dir_str)
            archive_path = tmp_dir / "samav_src.tar.gz"
            bootstrap_path = tmp_dir / "bootstrap.py"
            build_clean_source_archive(
                self._repo_root,
                archive_path,
                max_bytes=spec.profile.max_bundle_bytes,
            )
            bootstrap_path.write_text(bootstrap_script, encoding="utf-8")

            if dry_run:
                return ComputeSubmitResult(
                    job_name=spec.job_name,
                    backend="colab",
                    profile_name=spec.profile.profile_name,
                    dry_run=True,
                    exit_code=0,
                    rendered_spec=rendered,
                    auto_stopped=True,
                )

            new_proc = self._run_cli(
                ("new", "-s", planned_session, "--gpu", spec.profile.gpu_type),
                timeout=spec.profile.teardown_timeout_seconds,
            )
            if new_proc.returncode != 0:
                detail = (new_proc.stderr or new_proc.stdout or "colab new failed").strip()
                msg = f"Failed to create Colab session {planned_session!r}: {detail[:400]}"
                raise ComputeError(msg)

            local_out_tar = tmp_dir / "samav_out.tar.gz"
            exec_exit_code = 1
            observed_stopped = False
            warnings: list[str] = []
            try:
                if spec.profile.mount_gdrive_ro:
                    try:
                        mount_proc = self._run_cli(
                            ("drivemount", "-s", planned_session, "/content/drive"),
                            timeout=spec.profile.teardown_timeout_seconds,
                        )
                    except ComputeError as exc:
                        msg = (
                            f"Colab Drive mount failed/timed out: {exc}. "
                            "One-time Google Drive OAuth consent required in WSL2 "
                            "(`colab drivemount`), or pass -o compute.mount_gdrive_ro=false"
                        )
                        raise ComputeError(msg) from exc
                    if mount_proc.returncode != 0:
                        msg = (
                            "One-time Google Drive OAuth consent required in WSL2 "
                            "(`colab drivemount`), or pass -o compute.mount_gdrive_ro=false"
                        )
                        raise ComputeError(msg)

                for local_file, remote_path in (
                    (archive_path, "/tmp/samav_src.tar.gz"),  # noqa: S108
                    (bootstrap_path, "/tmp/samav_bootstrap.py"),  # noqa: S108
                ):
                    up_proc = self._run_cli(
                        (
                            "upload",
                            "-s",
                            planned_session,
                            self._to_cli_path(local_file),
                            remote_path,
                        ),
                        timeout=spec.profile.teardown_timeout_seconds,
                    )
                    if up_proc.returncode != 0:
                        detail = (up_proc.stderr or up_proc.stdout or "upload failed").strip()
                        msg = f"Failed to upload {remote_path} to Colab: {detail[:400]}"
                        raise ComputeError(msg)

                exec_timeout = (
                    spec.profile.max_runtime_minutes * 60 + spec.profile.exec_grace_timeout_seconds
                )
                exec_proc = self._run_cli(
                    ("exec", "-s", planned_session, "-f", "/tmp/samav_bootstrap.py"),  # noqa: S108
                    timeout=exec_timeout,
                )
                exec_exit_code = int(exec_proc.returncode)

                dl_proc = self._run_cli(
                    (
                        "download",
                        "-s",
                        planned_session,
                        "/tmp/samav_out.tar.gz",  # noqa: S108
                        self._to_cli_path(local_out_tar),
                    ),
                    timeout=spec.profile.teardown_timeout_seconds,
                )
                if dl_proc.returncode != 0:
                    detail = (dl_proc.stderr or dl_proc.stdout or "download failed").strip()
                    warnings.append(f"Colab output download failed: {detail[:300]}")
            finally:
                try:
                    self._run_cli(
                        ("stop", "-s", planned_session),
                        timeout=spec.profile.teardown_timeout_seconds,
                    )
                except ComputeError as exc:
                    warnings.append(f"colab stop error for {planned_session}: {exc}")
                try:
                    sess_proc = self._run_cli(
                        ("sessions",),
                        timeout=spec.profile.cli_probe_timeout_seconds,
                    )
                    if sess_proc.returncode == 0:
                        active_ids = {
                            rec.runtime_id for rec in parse_colab_sessions(sess_proc.stdout)
                        }
                        observed_stopped = planned_session not in active_ids
                    else:
                        observed_stopped = False
                        warnings.append("Could not verify Colab session list after stop")
                except ComputeError as exc:
                    observed_stopped = False
                    warnings.append(f"colab sessions verification failed: {exc}")

            smoke_report_path: Path | None = None
            bundle_path: Path | None = None
            if local_out_tar.is_file():
                stage_dir = tmp_dir / "extracted"
                safe_extract_tarball(
                    local_out_tar,
                    stage_dir,
                    max_members=spec.profile.max_tar_members,
                    max_file_bytes=spec.profile.max_bundle_bytes,
                    max_total_bytes=spec.profile.max_bundle_bytes * 2,
                )
                smoke_report_path, bundle_path = self._copy_extracted_outputs(stage_dir)

            if smoke_report_path is not None:
                finalized = finalize_smoke_report_teardown(
                    smoke_report_path,
                    auto_teardown_verified=observed_stopped,
                    compute_cfg=spec.profile,
                )
                if finalized.status != "pass":
                    exec_exit_code = 1

            mlflow_run_id: str | None = None
            if bundle_path is not None and not resolve_skip_cloud(spec.skip_cloud):
                effective_cfg = self._config.model_copy(update={"compute": spec.profile})
                sync_res = sync_run_bundle(
                    bundle_path,
                    config=effective_cfg,
                    repo_root=self._repo_root,
                    data_dir=self._data_dir,
                    skip_dvc=spec.skip_dvc,
                )
                mlflow_run_id = next(iter(sync_res.mlflow_run_ids.values()), None)
                warnings.extend(sync_res.warnings)
                warnings.extend(sync_res.errors)

            return ComputeSubmitResult(
                job_name=spec.job_name,
                backend="colab",
                profile_name=spec.profile.profile_name,
                dry_run=False,
                exit_code=exec_exit_code,
                rendered_spec=rendered,
                bundle_path=bundle_path,
                smoke_report_path=smoke_report_path,
                mlflow_run_id=mlflow_run_id,
                auto_stopped=observed_stopped,
                warnings=tuple(warnings),
            )

    def status(self) -> tuple[RuntimeJobRecord, ...]:
        try:
            proc = self._run_cli(("sessions",), timeout=self._profile.cli_probe_timeout_seconds)
        except ComputeError:
            return ()
        if proc.returncode != 0:
            return ()
        return tuple(parse_colab_sessions(proc.stdout or ""))

    def down(
        self,
        *,
        all_jobs: bool = False,
        session_id: str | None = None,
        dry_run: bool = False,
    ) -> TeardownResult:
        targets: list[str] = []
        if session_id is not None:
            targets.append(session_id)
        elif all_jobs:
            targets.extend(rec.runtime_id for rec in self.status())

        if not targets:
            return TeardownResult(
                backend="colab",
                dry_run=dry_run,
                detail="No matching Colab sessions to stop",
            )

        cmds = tuple((*self._cli_prefix(), "stop", "-s", sid) for sid in targets)
        if dry_run:
            return TeardownResult(
                backend="colab",
                dry_run=True,
                stopped_ids=tuple(targets),
                commands=cmds,
                detail=f"Dry-run: would stop {len(targets)} Colab session(s)",
            )

        stopped: list[str] = []
        warnings: list[str] = []
        for sid in targets:
            try:
                proc = self._run_cli(
                    ("stop", "-s", sid),
                    timeout=self._profile.teardown_timeout_seconds,
                )
                if proc.returncode == 0:
                    stopped.append(sid)
                else:
                    warnings.append(f"Failed to stop {sid}: {(proc.stderr or proc.stdout).strip()}")
            except ComputeError as exc:
                warnings.append(f"Failed to stop {sid}: {exc}")

        remaining = tuple(rec.runtime_id for rec in self.status() if rec.runtime_id in set(targets))
        return TeardownResult(
            backend="colab",
            dry_run=False,
            stopped_ids=tuple(stopped),
            remaining_ids=remaining,
            commands=cmds,
            warnings=tuple(warnings),
            detail=f"Stopped {len(stopped)}/{len(targets)} Colab session(s)",
        )

    def sync(
        self,
        bundle_path: Path | None = None,
        *,
        skip_dvc: bool = False,
        dry_run: bool = False,
    ) -> SyncResult:
        effective_cfg = self._config.model_copy(update={"compute": self._profile})
        if bundle_path is not None:
            return sync_run_bundle(
                bundle_path,
                config=effective_cfg,
                repo_root=self._repo_root,
                data_dir=self._data_dir,
                skip_dvc=skip_dvc,
                dry_run=dry_run,
            )
        compute_dir = self._data_dir / self._profile.compute_subdir
        return sync_pending_bundles(
            compute_dir,
            config=effective_cfg,
            repo_root=self._repo_root,
            data_dir=self._data_dir,
            skip_dvc=skip_dvc,
            dry_run=dry_run,
        )
