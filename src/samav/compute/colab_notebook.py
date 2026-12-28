"""Self-contained 1-cell Colab Web notebook export and bundle import (no colab CLI required)."""

import base64
import json
import os
import re
import shutil
import subprocess
import tempfile
import textwrap
import uuid
from collections.abc import Sequence
from pathlib import Path, PurePosixPath
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field

from samav.compute.base import ComputeJobSpec, RunBundle, SyncResult
from samav.compute.colab import render_colab_bootstrap_script
from samav.compute.gdrive import detect_gdrive_mount_root, extract_mydrive_relpath
from samav.compute.runtime import (
    atomic_write_json,
    build_clean_source_archive,
    copy_extracted_outputs,
    read_bounded_json,
    safe_extract_tarball,
    tokenize_safe_job_command,
    utc_now_iso,
)
from samav.compute.smoke import finalize_smoke_report_teardown
from samav.compute.sync import SMOKE_REPORT_FILENAME, sync_run_bundle
from samav.config.loader import resolve_skip_cloud
from samav.config.schema import SAFE_IDENTIFIER_PATTERN, GpuType, SamavConfig, StrictPath
from samav.errors import ComputeError
from samav.utils.provenance import get_git_sha, hash_config, is_git_dirty

EXPORT_MANIFEST_FILENAME: Final[str] = "export_manifest.json"
BOOTSTRAP_SCRIPT_FILENAME: Final[str] = "samav_bootstrap.py"
SOURCE_ARCHIVE_FILENAME: Final[str] = "samav_src.tar.gz"
OUTPUT_ARCHIVE_FILENAME: Final[str] = "samav_out.tar.gz"
DEFAULT_GDRIVE_JOBS_DIR: Final[str] = "/content/drive/MyDrive/samav_jobs"
MAX_EMBEDDED_ARCHIVE_BYTES: Final[int] = 5 * 1024 * 1024
MAX_GDRIVE_CACHE_BYTES: Final[int] = 4 * 1024**3  # Matches colab.py staging cap (4 GiB).
EXCLUDED_CACHE_DIR_PREFIXES: Final[tuple[str, ...]] = (".staging-",)
EXCLUDED_CACHE_FILE_SUFFIXES: Final[tuple[str, ...]] = (".tmp",)
NotebookSyncMode = Literal["auto", "mount", "rclone", "none"]
NotebookOutputMode = Literal["download", "drive"]
_RCLONE_REMOTE_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}:$")


class ColabNotebookExportManifest(BaseModel):
    """Provenance metadata written alongside exported Colab Web notebook bundles."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, validate_default=True)

    schema_version: Literal["1.0"] = "1.0"
    job_id: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)
    bundle_id: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)
    job_name: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)
    backend: Literal["colab"] = "colab"
    profile_name: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)
    gpu_type: GpuType
    git_sha: str = Field(min_length=1, max_length=64)
    git_dirty: bool | None = None
    config_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    gdrive_cache_dir: str | None = None
    gdrive_jobs_dir: str | None = None
    output_mode: NotebookOutputMode = "download"
    source_embedded: bool = True
    mount_gdrive_ro: bool = False
    output_rel_paths: tuple[str, ...] = ()
    dvc_targets: tuple[str, ...] = ()
    auto_disconnect: bool = True
    created_at_utc: str = Field(min_length=1, max_length=64)


class ColabNotebookExportResult(BaseModel):
    """Structured result emitted by export_colab_notebook()."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, validate_default=True)

    job_id: str
    bundle_id: str
    job_name: str
    gpu_type: GpuType
    dry_run: bool
    output_mode: NotebookOutputMode = "download"
    source_embedded: bool = True
    auto_disconnect: bool
    local_dir: StrictPath
    notebook_path: StrictPath
    bootstrap_path: StrictPath | None = None
    archive_path: StrictPath
    manifest_path: StrictPath
    gdrive_remote_dir: str
    gdrive_mount_dir: StrictPath | None = None
    copied_to_gdrive: bool = False
    uploaded_via_rclone: bool = False
    synced_cache_rel_paths: tuple[str, ...] = ()
    rclone_remote: str | None = None
    rclone_hint: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()


class ColabBundleImportResult(BaseModel):
    """Structured result emitted by import_colab_bundle()."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, validate_default=True)

    bundle_tar: StrictPath
    job_id: str | None = None
    bundle_id: str | None = None
    dry_run: bool
    exit_code: int
    extracted_rel_paths: tuple[str, ...] = ()
    bundle_path: StrictPath | None = None
    smoke_report_path: StrictPath | None = None
    mlflow_run_id: str | None = None
    confirm_stopped: bool = False
    sync_result: SyncResult | None = None
    warnings: tuple[str, ...] = ()


def _validate_disjoint_gdrive_dirs(cache_dir: str | None, jobs_dir: str) -> None:
    """Reject jobs_dir nested inside cache_dir (or vice versa) to protect RO cache staging."""
    if cache_dir is None:
        return
    cache_parts = PurePosixPath(cache_dir.rstrip("/")).parts
    jobs_parts = PurePosixPath(jobs_dir.rstrip("/")).parts
    if jobs_parts[: len(cache_parts)] == cache_parts:
        msg = (
            f"gdrive_jobs_dir ({jobs_dir!r}) must not be inside or equal to "
            f"gdrive_cache_dir ({cache_dir!r}); use a sibling directory so "
            "read-only cache staging never copies job tarballs."
        )
        raise ComputeError(msg)
    if cache_parts[: len(jobs_parts)] == jobs_parts:
        msg = f"gdrive_cache_dir ({cache_dir!r}) must not be inside gdrive_jobs_dir ({jobs_dir!r})."
        raise ComputeError(msg)


def _atomic_copy_file(src: Path, dst: Path) -> None:
    if dst.is_symlink():
        msg = f"Refusing to overwrite symlink destination: {dst}"
        raise ComputeError(msg)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst.with_name(f".{dst.name}.samav.tmp")
    try:
        shutil.copy2(src, tmp_path)
        os.replace(tmp_path, dst)
    except OSError as exc:
        tmp_path.unlink(missing_ok=True)
        msg = f"Failed to copy {src} to {dst}: {exc}"
        raise ComputeError(msg) from exc


def render_colab_runner_notebook(
    *,
    job_id: str,
    job_name: str,
    gpu_type: GpuType,
    gdrive_job_dir: str,
    compute_subdir: str,
    bootstrap_script: str,
    source_archive_b64: str | None = None,
    mount_drive_for_cache: bool = False,
    output_mode: NotebookOutputMode = "download",
    auto_disconnect: bool = True,
) -> dict[str, object]:
    """Render a minimal, valid nbformat v4.5 1-cell Colab Web runner notebook."""
    needs_drive = mount_drive_for_cache or output_mode == "drive"
    bootstrap_lines_literal = json.dumps(bootstrap_script.splitlines(keepends=True), indent=2)
    b64_lines_literal = (
        json.dumps(textwrap.wrap(source_archive_b64, width=76), indent=2)
        if source_archive_b64 is not None
        else "None"
    )

    if needs_drive:
        mount_block = (
            'from google.colab import drive\n\ndrive.mount("/content/drive", force_remount=False)\n'
        )
    else:
        mount_block = "drive = None\n"

    if source_archive_b64 is not None:
        base64_import = "import base64\n"
        src_block = (
            f"SRC_ARCHIVE_B64 = {b64_lines_literal}\n"
            'LOCAL_SRC.write_bytes(base64.b64decode("".join(SRC_ARCHIVE_B64)))\n'
            'print(f"[SAMAV] Wrote embedded source archive to {LOCAL_SRC} '
            '({LOCAL_SRC.stat().st_size} bytes)")\n'
        )
        bootstrap_block = (
            f"BOOTSTRAP_LINES = {bootstrap_lines_literal}\n"
            'LOCAL_BOOTSTRAP.write_text("".join(BOOTSTRAP_LINES), encoding="utf-8")\n\n'
        )
    else:
        base64_import = ""
        src_block = (
            f"SRC_ON_DRIVE = JOB_DIR / {SOURCE_ARCHIVE_FILENAME!r}\n"
            f"BOOTSTRAP_ON_DRIVE = JOB_DIR / {BOOTSTRAP_SCRIPT_FILENAME!r}\n"
            "for required_path in (SRC_ON_DRIVE, BOOTSTRAP_ON_DRIVE):\n"
            "    if not required_path.is_file():\n"
            "        raise FileNotFoundError(\n"
            '            f"Required job file not found at {required_path}. "\n'
            '            "Re-run export or wait for Drive sync."\n'
            "        )\n"
            "shutil.copy2(SRC_ON_DRIVE, LOCAL_SRC)\n"
            "shutil.copy2(BOOTSTRAP_ON_DRIVE, LOCAL_BOOTSTRAP)\n"
        )
        bootstrap_block = ""

    if output_mode == "drive":
        output_block = (
            "    if LOCAL_OUT.is_file():\n"
            "        JOB_DIR.mkdir(parents=True, exist_ok=True)\n"
            '        tmp_out = OUT_ON_DRIVE.with_name(f".{OUT_ON_DRIVE.name}.tmp")\n'
            "        shutil.copy2(LOCAL_OUT, tmp_out)\n"
            "        os.replace(tmp_out, OUT_ON_DRIVE)\n"
            '        print(f"[SAMAV] Saved output archive to {OUT_ON_DRIVE}")\n'
            "    else:\n"
            '        print(f"[SAMAV] WARNING: No output archive generated at {LOCAL_OUT}")\n'
            "    if drive is not None:\n"
            "        try:\n"
            "            drive.flush_and_unmount()\n"
            "        except Exception as flush_exc:\n"
            '            print(f"[SAMAV] Drive flush warning: {flush_exc}")\n'
            "    if AUTO_DISCONNECT:\n"
            '        print("[SAMAV] Disconnecting runtime to save Compute Units...")\n'
            "        from google.colab import runtime\n"
            "        runtime.unassign()\n"
            "    elif rc != 0:\n"
            '        raise RuntimeError(f"SAMAV job {JOB_ID} failed with exit code {rc}")\n'
        )
    else:
        output_block = (
            "    if drive is not None:\n"
            "        try:\n"
            "            drive.flush_and_unmount()\n"
            "        except Exception as flush_exc:\n"
            '            print(f"[SAMAV] Drive flush warning: {flush_exc}")\n'
            '    content_out = Path("/content") / LOCAL_OUT.name\n'
            "    if LOCAL_OUT.is_file():\n"
            "        shutil.copy2(LOCAL_OUT, content_out)\n"
            '        print(f"[SAMAV] Saved output archive to {content_out} '
            '({content_out.stat().st_size} bytes)")\n'
            '        print("[SAMAV] Download samav_out.tar.gz via the Files sidebar '
            '(folder icon on left -> right-click -> Download).")\n'
            "        if AUTO_BROWSER_DOWNLOAD:\n"
            "            from google.colab import files\n"
            '            print("[SAMAV] Triggering browser download...")\n'
            "            files.download(str(content_out))\n"
            "    else:\n"
            '        print(f"[SAMAV] WARNING: No output archive generated at {LOCAL_OUT}")\n'
            "    if AUTO_DISCONNECT:\n"
            "        if content_out.is_file():\n"
            "            input(\n"
            '                "[SAMAV] Press Enter once samav_out.tar.gz finishes downloading "\n'
            '                "to disconnect (saves Compute Units)... "\n'
            "            )\n"
            '        print("[SAMAV] Disconnecting runtime to save Compute Units...")\n'
            "        from google.colab import runtime\n"
            "        runtime.unassign()\n"
            "    elif rc != 0:\n"
            '        raise RuntimeError(f"SAMAV job {JOB_ID} failed with exit code {rc}")\n'
        )

    hf_env_block = (
        "try:\n"
        "    from google.colab import userdata\n"
        '    _hf_tok = userdata.get("HF_TOKEN")\n'
        "    if _hf_tok:\n"
        '        os.environ["HF_TOKEN"] = _hf_tok\n'
        '        print("[SAMAV] HF_TOKEN loaded into memory from Colab Secrets")\n'
        "except Exception:\n"
        "    pass  # Optional for un-gated HuggingFace models\n\n"
    )
    cell_code = (
        f"# SAMAV Colab Web Runner — {job_name} ({job_id})\n"
        f"# Open on colab.google.com (under your Colab account), "
        f"select {gpu_type} GPU, then click Run All.\n"
        f"{base64_import}"
        "import os\n"
        "import shutil\n"
        "import subprocess\n"
        "import sys\n"
        "from pathlib import Path\n\n"
        f"AUTO_DISCONNECT = {auto_disconnect!r}\n"
        "AUTO_BROWSER_DOWNLOAD = False  # files.download() can hang in Chrome; use Files sidebar\n"
        f"EXPECTED_GPU = {gpu_type!r}\n"
        f"OUTPUT_MODE = {output_mode!r}\n"
        f"JOB_ID = {job_id!r}\n"
        f"JOB_DIR = Path({gdrive_job_dir!r})\n"
        f"OUT_ON_DRIVE = JOB_DIR / {OUTPUT_ARCHIVE_FILENAME!r}\n"
        f'LOCAL_SRC = Path("/tmp/{SOURCE_ARCHIVE_FILENAME}")\n'
        f'LOCAL_BOOTSTRAP = Path("/tmp/{BOOTSTRAP_SCRIPT_FILENAME}")\n'
        f'LOCAL_OUT = Path("/tmp/{OUTPUT_ARCHIVE_FILENAME}")\n'
        f'LOCAL_LOG = Path("/tmp/samav_work/data") / {compute_subdir!r} / "bootstrap.log"\n\n'
        f"{mount_block}\n"
        "smi = subprocess.run(\n"
        '    ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],\n'
        "    capture_output=True,\n"
        "    text=True,\n"
        "    check=False,\n"
        ")\n"
        'gpu_info = (smi.stdout or "").strip() or "NO GPU DETECTED"\n'
        'print(f"[SAMAV] Active GPU: {gpu_info} (expected: {EXPECTED_GPU})")\n'
        "if EXPECTED_GPU.upper() not in gpu_info.upper():\n"
        '    print(f"[SAMAV] WARNING: Detected GPU does not match expected {EXPECTED_GPU}!")\n\n'
        "if LOCAL_OUT.exists():\n"
        "    LOCAL_OUT.unlink()\n"
        f"{src_block}\n"
        f"{bootstrap_block}"
        f"{hf_env_block}"
        "rc = 1\n"
        "try:\n"
        "    proc = subprocess.run([sys.executable, str(LOCAL_BOOTSTRAP)], check=False)\n"
        "    rc = int(proc.returncode)\n"
        '    print(f"[SAMAV] Job {JOB_ID} finished with exit code {rc}")\n'
        "finally:\n"
        "    if LOCAL_LOG.is_file():\n"
        '        print("\\n--- bootstrap.log (tail) ---")\n'
        '        print(LOCAL_LOG.read_text(encoding="utf-8", errors="replace")[-3000:])\n'
        f"{output_block}"
    )

    source_lines = cell_code.splitlines(keepends=True)
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "colab": {
                "provenance": [],
                "gpuType": gpu_type,
            },
            "accelerator": "GPU",
            "kernelspec": {
                "name": "python3",
                "display_name": "Python 3",
            },
            "language_info": {
                "name": "python",
            },
        },
        "cells": [
            {
                "id": "samav-runner",
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": source_lines,
            }
        ],
    }


def normalize_rclone_remote(raw_remote: str) -> str:
    """Validate and normalize an rclone remote name (e.g. 'colab_gdrive' -> 'colab_gdrive:')."""
    cleaned = raw_remote.strip().rstrip("/")
    if not cleaned:
        msg = "rclone remote name must be non-empty (e.g. 'colab_gdrive:')"
        raise ComputeError(msg)
    if not cleaned.endswith(":"):
        cleaned = f"{cleaned}:"
    if not _RCLONE_REMOTE_RE.fullmatch(cleaned):
        msg = (
            f"Invalid --rclone-remote value {raw_remote!r}. "
            "Expected a bare remote name like 'colab_gdrive:'."
        )
        raise ComputeError(msg)
    return cleaned


def _build_rclone_job_uri(rclone_remote: str, jobs_rel: str, job_id: str) -> str:
    norm = normalize_rclone_remote(rclone_remote)
    return f"{norm}{jobs_rel}/{job_id}"


def _build_rclone_hint(
    local_dir: Path,
    jobs_rel: str,
    job_id: str,
    *,
    rclone_remote: str = "colab_gdrive:",
    exclude_archive: bool = False,
) -> tuple[str, ...]:
    dest = _build_rclone_job_uri(rclone_remote, jobs_rel, job_id)
    cmd = ["rclone", "copy", str(local_dir), dest]
    if exclude_archive:
        cmd.extend(["--exclude", SOURCE_ARCHIVE_FILENAME])
    cmd.append("--progress")
    return tuple(cmd)


def _build_rclone_cache_command(
    src_dir: Path,
    rclone_remote: str,
    cache_rel: str,
    rel_path: str,
) -> tuple[str, ...]:
    norm = normalize_rclone_remote(rclone_remote)
    dest = f"{norm}{cache_rel}/{rel_path}"
    return (
        "rclone",
        "copy",
        str(src_dir),
        dest,
        "--exclude",
        ".staging-*/**",
        "--exclude",
        "*.tmp",
        "--progress",
    )


def _collect_cache_dir_files(
    src_dir: Path,
    *,
    running_bytes: int,
    max_bytes: int,
) -> tuple[list[tuple[Path, str, int]], int]:
    """Collect non-symlink, non-staging files under src_dir while enforcing max_bytes."""
    files: list[tuple[Path, str, int]] = []
    total = running_bytes
    for root_str, dir_names, file_names in os.walk(src_dir, followlinks=False):
        root_path = Path(root_str)
        dir_names[:] = sorted(
            d
            for d in dir_names
            if not d.startswith(EXCLUDED_CACHE_DIR_PREFIXES) and not (root_path / d).is_symlink()
        )
        for fname in sorted(file_names):
            fp = root_path / fname
            if fp.is_symlink() or fname.endswith(EXCLUDED_CACHE_FILE_SUFFIXES) or not fp.is_file():
                continue
            size = int(fp.stat().st_size)
            total += size
            if total > max_bytes:
                msg = (
                    f"Colab cache staging exceeds limit ({total} > {max_bytes} bytes) "
                    f"while scanning {src_dir}."
                )
                raise ComputeError(msg)
            files.append((fp, fp.relative_to(src_dir).as_posix(), size))
    return files, total


def _cache_files_match(src: Path, dst: Path, *, src_size: int) -> bool:
    if not dst.is_file() or dst.is_symlink():
        return False
    dst_stat = dst.stat()
    if dst_stat.st_size != src_size:
        return False
    src_stat = src.stat()
    return abs(dst_stat.st_mtime - src_stat.st_mtime) < 2.0


def _sync_gdrive_cache_inputs(
    spec: ComputeJobSpec,
    *,
    data_dir: Path,
    sync_mode: NotebookSyncMode,
    norm_rclone: str | None,
    mount_root: Path | None,
    dry_run: bool,
    warnings: list[str],
) -> tuple[str, ...]:
    """Idempotently upload spec.cache_rel_paths into Google Drive cache before job launch."""
    if (
        not spec.cache_rel_paths
        or not spec.profile.mount_gdrive_ro
        or spec.profile.gdrive_cache_dir is None
        or sync_mode == "none"
    ):
        return ()

    cache_rel = extract_mydrive_relpath(
        spec.profile.gdrive_cache_dir,
        field_name="compute.gdrive_cache_dir",
    )
    if sync_mode == "auto" and mount_root is None:
        warnings.append(
            "Google Drive mount not detected; skipping automatic cache upload for: "
            + ", ".join(spec.cache_rel_paths)
        )
        return ()

    resolved_data = data_dir.resolve()
    synced: list[str] = []
    running_bytes = 0
    for rel in spec.cache_rel_paths:
        src_dir = resolved_data / Path(rel)
        if src_dir.is_symlink():
            msg = f"Refusing symlink cache directory for Colab upload: {src_dir}"
            raise ComputeError(msg)
        if not src_dir.is_dir():
            if dry_run:
                warnings.append(
                    f"Required Colab cache directory not found locally (would fail live): {src_dir}"
                )
                continue
            msg = (
                f"Required cache directory not found for Colab upload: {src_dir}. "
                "Generate or pull the upstream artifact locally before exporting."
            )
            raise ComputeError(msg)

        files, running_bytes = _collect_cache_dir_files(
            src_dir,
            running_bytes=running_bytes,
            max_bytes=MAX_GDRIVE_CACHE_BYTES,
        )
        if dry_run:
            continue

        if sync_mode == "rclone" and norm_rclone is not None:
            cmd = _build_rclone_cache_command(src_dir, norm_rclone, cache_rel, rel)
            _run_rclone_command(cmd, action=f"upload cache {rel}")
            synced.append(rel)
        elif sync_mode in {"auto", "mount"} and mount_root is not None:
            dst_dir = mount_root / Path(cache_rel) / Path(rel)
            for src_file, file_rel, size in files:
                dst_file = dst_dir / file_rel
                if _cache_files_match(src_file, dst_file, src_size=size):
                    continue
                _atomic_copy_file(src_file, dst_file)
            synced.append(rel)
    return tuple(synced)


def _run_rclone_command(cmd: tuple[str, ...], *, action: str) -> None:
    if shutil.which("rclone") is None:
        msg = (
            f"`rclone` is not installed on PATH (needed to {action}). "
            "Install rclone (Windows: `winget install Rclone.Rclone`), then run "
            "`rclone config` once to add a remote signed into your Colab Google account."
        )
        raise ComputeError(msg)
    try:
        proc = subprocess.run(list(cmd), check=False, capture_output=True, text=True)
    except OSError as exc:
        msg = f"Failed to invoke rclone to {action}: {exc}"
        raise ComputeError(msg) from exc
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()
        msg = f"rclone failed to {action}: {detail[:400]}"
        raise ComputeError(msg)


def export_colab_notebook(
    spec: ComputeJobSpec,
    *,
    config: SamavConfig,
    repo_root: Path,
    out_dir: Path | None = None,
    gdrive_jobs_dir: str | None = None,
    gdrive_root: Path | None = None,
    sync_mode: NotebookSyncMode = "none",
    rclone_remote: str | None = None,
    output_mode: NotebookOutputMode = "download",
    embed_source: bool = True,
    max_embedded_bytes: int = MAX_EMBEDDED_ARCHIVE_BYTES,
    auto_disconnect: bool = True,
    dry_run: bool = False,
) -> ColabNotebookExportResult:
    """Package a secret-free source tarball, bootstrap manifest, and 1-cell Colab Web notebook."""
    if spec.profile.backend != "colab":
        msg = f"Colab notebook export requires backend='colab', got {spec.profile.backend!r}"
        raise ComputeError(msg)

    argv = tokenize_safe_job_command(
        spec.command,
        allowed_executables=spec.profile.allowed_executables,
    )
    resolved_jobs_dir = (
        gdrive_jobs_dir or spec.profile.gdrive_jobs_dir or DEFAULT_GDRIVE_JOBS_DIR
    ).rstrip("/")
    jobs_rel = extract_mydrive_relpath(resolved_jobs_dir, field_name="compute.gdrive_jobs_dir")
    _validate_disjoint_gdrive_dirs(spec.profile.gdrive_cache_dir, resolved_jobs_dir)

    resolved_repo = repo_root.resolve()
    git_sha = get_git_sha(resolved_repo)
    git_dirty = is_git_dirty(resolved_repo)
    effective_cfg = config.model_copy(update={"compute": spec.profile})
    config_hash = hash_config(effective_cfg)

    short_hex = uuid.uuid4().hex[:8]
    safe_prefix = spec.job_name[:50].rstrip("._-")
    job_id = f"{safe_prefix}-{short_hex}"
    bundle_id = job_id
    remote_job_dir = f"{resolved_jobs_dir}/{job_id}"

    base_out_dir = (
        out_dir.resolve()
        if out_dir is not None
        else (config.paths.data_dir.resolve() / spec.profile.compute_subdir / "exports")
    )
    local_dir = base_out_dir / job_id
    archive_path = local_dir / SOURCE_ARCHIVE_FILENAME
    bootstrap_path = local_dir / BOOTSTRAP_SCRIPT_FILENAME
    notebook_path = local_dir / f"run_{job_id}.ipynb"
    manifest_path = local_dir / EXPORT_MANIFEST_FILENAME

    manifest = ColabNotebookExportManifest(
        job_id=job_id,
        bundle_id=bundle_id,
        job_name=spec.job_name,
        profile_name=spec.profile.profile_name,
        gpu_type=spec.profile.gpu_type,
        git_sha=git_sha,
        git_dirty=git_dirty,
        config_hash=config_hash,
        gdrive_cache_dir=spec.profile.gdrive_cache_dir,
        gdrive_jobs_dir=resolved_jobs_dir,
        output_mode=output_mode,
        source_embedded=embed_source,
        mount_gdrive_ro=spec.profile.mount_gdrive_ro,
        output_rel_paths=spec.output_rel_paths,
        dvc_targets=spec.dvc_targets,
        auto_disconnect=auto_disconnect,
        created_at_utc=utc_now_iso(),
    )

    mount_root: Path | None = None
    gdrive_mount_dir: Path | None = None
    if sync_mode in {"auto", "mount"}:
        mount_root = (
            gdrive_root.resolve() if gdrive_root is not None else detect_gdrive_mount_root()
        )
        if mount_root is not None and mount_root.is_dir():
            gdrive_mount_dir = mount_root / Path(jobs_rel) / job_id

    norm_rclone: str | None = None
    if sync_mode == "rclone":
        norm_rclone = normalize_rclone_remote(rclone_remote or "colab_gdrive:")
        remote_job_dir = f"{resolved_jobs_dir}/{job_id}"
    elif rclone_remote is not None:
        norm_rclone = normalize_rclone_remote(rclone_remote)

    warnings: list[str] = []
    rclone_hint: tuple[str, ...] = ()

    if dry_run:
        with tempfile.TemporaryDirectory(prefix="samav_nb_dry_") as tmp_str:
            tmp_archive = build_clean_source_archive(
                resolved_repo,
                Path(tmp_str) / SOURCE_ARCHIVE_FILENAME,
                max_bytes=spec.profile.max_bundle_bytes,
            )
            if embed_source and tmp_archive.stat().st_size > max_embedded_bytes:
                msg = (
                    f"Source archive ({tmp_archive.stat().st_size} bytes) exceeds "
                    f"max_embedded_bytes ({max_embedded_bytes}). Pass --no-embed-source "
                    "to upload samav_src.tar.gz separately."
                )
                raise ComputeError(msg)
        if gdrive_mount_dir is None and sync_mode == "mount":
            msg = (
                "Google Drive 'My Drive' mount not found. "
                "Pass --gdrive-root PATH or use --sync-mode none/auto/rclone."
            )
            raise ComputeError(msg)
        if sync_mode == "rclone" and norm_rclone is not None:
            rclone_hint = _build_rclone_hint(
                local_dir,
                jobs_rel,
                job_id,
                rclone_remote=norm_rclone,
                exclude_archive=embed_source,
            )
        elif gdrive_mount_dir is None and sync_mode == "auto":
            rclone_hint = _build_rclone_hint(
                local_dir,
                jobs_rel,
                job_id,
                rclone_remote=norm_rclone or "colab_gdrive:",
                exclude_archive=embed_source,
            )
            warnings.append("Google Drive mount not detected; would stage locally only.")
        _sync_gdrive_cache_inputs(
            spec,
            data_dir=config.paths.data_dir,
            sync_mode=sync_mode,
            norm_rclone=norm_rclone,
            mount_root=mount_root,
            dry_run=True,
            warnings=warnings,
        )
        return ColabNotebookExportResult(
            job_id=job_id,
            bundle_id=bundle_id,
            job_name=spec.job_name,
            gpu_type=spec.profile.gpu_type,
            dry_run=True,
            output_mode=output_mode,
            source_embedded=embed_source,
            auto_disconnect=auto_disconnect,
            local_dir=local_dir,
            notebook_path=notebook_path,
            bootstrap_path=bootstrap_path,
            archive_path=archive_path,
            manifest_path=manifest_path,
            gdrive_remote_dir=remote_job_dir,
            gdrive_mount_dir=gdrive_mount_dir,
            copied_to_gdrive=False,
            uploaded_via_rclone=False,
            rclone_remote=norm_rclone,
            rclone_hint=rclone_hint,
            warnings=tuple(warnings),
        )

    if sync_mode == "mount" and gdrive_mount_dir is None:
        msg = (
            "Google Drive 'My Drive' mount not found. "
            "Pass --gdrive-root PATH or use --sync-mode none/auto/rclone."
        )
        raise ComputeError(msg)

    local_dir.mkdir(parents=True, exist_ok=True)
    build_clean_source_archive(
        resolved_repo,
        archive_path,
        max_bytes=spec.profile.max_bundle_bytes,
    )
    source_b64: str | None = None
    if embed_source:
        archive_size = archive_path.stat().st_size
        if archive_size > max_embedded_bytes:
            msg = (
                f"Source archive ({archive_size} bytes) exceeds "
                f"max_embedded_bytes ({max_embedded_bytes}). Pass --no-embed-source "
                "to upload samav_src.tar.gz separately."
            )
            raise ComputeError(msg)
        source_b64 = base64.b64encode(archive_path.read_bytes()).decode("ascii")

    bootstrap_script = render_colab_bootstrap_script(
        spec,
        argv=argv,
        git_sha=git_sha,
        git_dirty=git_dirty,
        config_hash=config_hash,
        bundle_id=bundle_id,
    )
    tmp_bs = bootstrap_path.with_name(f"{bootstrap_path.name}.tmp")
    try:
        tmp_bs.write_text(bootstrap_script, encoding="utf-8")
        os.replace(tmp_bs, bootstrap_path)
    except OSError as exc:
        tmp_bs.unlink(missing_ok=True)
        msg = f"Failed to write bootstrap script {bootstrap_path}: {exc}"
        raise ComputeError(msg) from exc

    notebook_obj = render_colab_runner_notebook(
        job_id=job_id,
        job_name=spec.job_name,
        gpu_type=spec.profile.gpu_type,
        gdrive_job_dir=remote_job_dir,
        compute_subdir=spec.profile.compute_subdir,
        bootstrap_script=bootstrap_script,
        source_archive_b64=source_b64,
        mount_drive_for_cache=spec.profile.mount_gdrive_ro,
        output_mode=output_mode,
        auto_disconnect=auto_disconnect,
    )
    tmp_nb = notebook_path.with_name(f"{notebook_path.name}.tmp")
    try:
        tmp_nb.write_text(json.dumps(notebook_obj, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_nb, notebook_path)
    except OSError as exc:
        tmp_nb.unlink(missing_ok=True)
        msg = f"Failed to write notebook {notebook_path}: {exc}"
        raise ComputeError(msg) from exc

    atomic_write_json(manifest_path, manifest)

    copied = False
    uploaded_rclone = False
    synced_cache_rel_paths = _sync_gdrive_cache_inputs(
        spec,
        data_dir=config.paths.data_dir,
        sync_mode=sync_mode,
        norm_rclone=norm_rclone,
        mount_root=mount_root,
        dry_run=False,
        warnings=warnings,
    )
    if sync_mode == "rclone" and norm_rclone is not None:
        rclone_hint = _build_rclone_hint(
            local_dir,
            jobs_rel,
            job_id,
            rclone_remote=norm_rclone,
            exclude_archive=embed_source,
        )
        _run_rclone_command(rclone_hint, action=f"upload job {job_id}")
        uploaded_rclone = True
    elif sync_mode in {"auto", "mount"} and gdrive_mount_dir is not None:
        for src in (archive_path, bootstrap_path, notebook_path, manifest_path):
            _atomic_copy_file(src, gdrive_mount_dir / src.name)
        copied = True
    elif sync_mode == "auto":
        rclone_hint = _build_rclone_hint(
            local_dir,
            jobs_rel,
            job_id,
            rclone_remote=norm_rclone or "colab_gdrive:",
            exclude_archive=embed_source,
        )
        warnings.append(
            "Google Drive mount not detected; upload the exported folder manually "
            "or via the printed rclone command."
        )

    return ColabNotebookExportResult(
        job_id=job_id,
        bundle_id=bundle_id,
        job_name=spec.job_name,
        gpu_type=spec.profile.gpu_type,
        dry_run=False,
        output_mode=output_mode,
        source_embedded=embed_source,
        auto_disconnect=auto_disconnect,
        local_dir=local_dir,
        notebook_path=notebook_path,
        bootstrap_path=bootstrap_path,
        archive_path=archive_path,
        manifest_path=manifest_path,
        gdrive_remote_dir=remote_job_dir,
        gdrive_mount_dir=gdrive_mount_dir,
        copied_to_gdrive=copied,
        uploaded_via_rclone=uploaded_rclone,
        synced_cache_rel_paths=synced_cache_rel_paths,
        rclone_remote=norm_rclone,
        rclone_hint=rclone_hint,
        warnings=tuple(warnings),
    )


def find_export_manifest(job_id: str, search_dirs: Sequence[Path]) -> Path | None:
    """Return the first non-symlink export_manifest.json found for job_id across search_dirs."""
    for root in search_dirs:
        if not root.is_dir() or root.is_symlink():
            continue
        cand = root / job_id / EXPORT_MANIFEST_FILENAME
        if cand.is_file() and not cand.is_symlink():
            return cand
    return None


def resolve_latest_job_id(exports_dir: Path, *, extra_dirs: Sequence[Path] = ()) -> str:
    """Return the most recently exported job_id across exports_dir and extra_dirs."""
    search_dirs = [d for d in (exports_dir, *extra_dirs) if d.is_dir() and not d.is_symlink()]
    if not search_dirs:
        checked = ", ".join(str(d) for d in (exports_dir, *extra_dirs))
        msg = f"No exported jobs found under {checked}. Pass a tarball path or --job-id explicitly."
        raise ComputeError(msg)

    candidates: list[tuple[str, str]] = []
    for root in search_dirs:
        for entry in root.iterdir():
            if not entry.is_dir() or entry.is_symlink():
                continue
            manifest_file = entry / EXPORT_MANIFEST_FILENAME
            if not manifest_file.is_file() or manifest_file.is_symlink():
                continue
            try:
                manifest = read_bounded_json(
                    manifest_file,
                    ColabNotebookExportManifest,
                    max_bytes=1_048_576,
                )
            except ComputeError:
                continue
            candidates.append((manifest.created_at_utc, manifest.job_id))

    if not candidates:
        checked = ", ".join(str(d) for d in search_dirs)
        msg = (
            f"No valid export_manifest.json files found under {checked}. "
            "Pass a tarball path or --job-id explicitly."
        )
        raise ComputeError(msg)
    candidates.sort()
    return candidates[-1][1]


def resolve_full_job_id(
    job_id: str,
    *,
    exports_dir: Path | None = None,
    extra_dirs: Sequence[Path] = (),
    gdrive_jobs_dir: str | None = None,
    gdrive_root: Path | None = None,
) -> str:
    """Resolve an exact job_id or a unique short suffix (e.g. 'ce1eb8cc') to the full job_id."""
    if not re.fullmatch(SAFE_IDENTIFIER_PATTERN, job_id):
        msg = f"Invalid --job-id value {job_id!r}"
        raise ComputeError(msg)

    search_roots: list[Path] = []
    for candidate_root in (exports_dir, *extra_dirs):
        if (
            candidate_root is not None
            and candidate_root.is_dir()
            and not candidate_root.is_symlink()
        ):
            search_roots.append(candidate_root)
    if gdrive_root is not None and gdrive_root.is_dir():
        resolved_jobs_dir = (gdrive_jobs_dir or DEFAULT_GDRIVE_JOBS_DIR).rstrip("/")
        jobs_rel = extract_mydrive_relpath(resolved_jobs_dir, field_name="compute.gdrive_jobs_dir")
        drive_jobs_path = gdrive_root.resolve() / Path(jobs_rel)
        if drive_jobs_path.is_dir() and not drive_jobs_path.is_symlink():
            search_roots.append(drive_jobs_path)

    for root in search_roots:
        exact = root / job_id
        if exact.is_dir() and not exact.is_symlink():
            return job_id

    suffix = f"-{job_id}"
    matches: set[str] = set()
    for root in search_roots:
        for entry in root.iterdir():
            if entry.is_dir() and not entry.is_symlink() and entry.name.endswith(suffix):
                matches.add(entry.name)

    if len(matches) == 1:
        return next(iter(matches))
    if len(matches) > 1:
        msg = f"Ambiguous --job-id suffix {job_id!r}; matches: {sorted(matches)}"
        raise ComputeError(msg)
    return job_id


def pull_colab_bundle_via_rclone(
    *,
    job_id: str,
    rclone_remote: str,
    gdrive_jobs_dir: str | None,
    dest_dir: Path,
    dry_run: bool = False,
) -> tuple[Path, tuple[str, ...]]:
    """Download samav_out.tar.gz (+ export_manifest.json) for job_id via rclone."""
    if not re.fullmatch(SAFE_IDENTIFIER_PATTERN, job_id):
        msg = f"Invalid --job-id value {job_id!r}"
        raise ComputeError(msg)
    resolved_jobs_dir = (gdrive_jobs_dir or DEFAULT_GDRIVE_JOBS_DIR).rstrip("/")
    jobs_rel = extract_mydrive_relpath(resolved_jobs_dir, field_name="compute.gdrive_jobs_dir")
    src_uri = _build_rclone_job_uri(rclone_remote, jobs_rel, job_id)
    cmd = (
        "rclone",
        "copy",
        src_uri,
        str(dest_dir),
        "--include",
        OUTPUT_ARCHIVE_FILENAME,
        "--include",
        EXPORT_MANIFEST_FILENAME,
    )
    if not dry_run:
        dest_dir.mkdir(parents=True, exist_ok=True)
        _run_rclone_command(cmd, action=f"download job {job_id}")
    return dest_dir / OUTPUT_ARCHIVE_FILENAME, cmd


def resolve_job_bundle_tar(
    *,
    bundle_tar: Path | None,
    job_id: str | None,
    gdrive_jobs_dir: str | None,
    gdrive_root: Path | None,
) -> Path:
    """Resolve an output tarball path from an explicit path or a Drive-staged --job-id."""
    if bundle_tar is not None:
        return bundle_tar.resolve()
    if job_id is None:
        msg = "Provide either a tarball path or --job-id."
        raise ComputeError(msg)
    if not re.fullmatch(SAFE_IDENTIFIER_PATTERN, job_id):
        msg = f"Invalid --job-id value {job_id!r}"
        raise ComputeError(msg)
    mount_root = gdrive_root.resolve() if gdrive_root is not None else detect_gdrive_mount_root()
    if mount_root is None or not mount_root.is_dir():
        msg = (
            "Google Drive 'My Drive' mount not found to resolve --job-id. "
            "Pass --gdrive-root PATH or provide the samav_out.tar.gz path directly."
        )
        raise ComputeError(msg)
    resolved_jobs_dir = (gdrive_jobs_dir or DEFAULT_GDRIVE_JOBS_DIR).rstrip("/")
    jobs_rel = extract_mydrive_relpath(resolved_jobs_dir, field_name="compute.gdrive_jobs_dir")
    return mount_root / Path(jobs_rel) / job_id / OUTPUT_ARCHIVE_FILENAME


def import_colab_bundle(
    bundle_tar: Path,
    *,
    config: SamavConfig,
    repo_root: Path,
    data_dir: Path | None = None,
    manifest_path: Path | None = None,
    confirm_stopped: bool = False,
    skip_cloud: bool = False,
    skip_dvc: bool = False,
    dry_run: bool = False,
) -> ColabBundleImportResult:
    """Validate, extract, verify, and replay a Colab Web output tarball into SAMAV."""
    if config.compute is None:
        msg = "SamavConfig.compute is required for Colab bundle import"
        raise ComputeError(msg)
    compute_cfg = config.compute
    eff_data_dir = (data_dir if data_dir is not None else config.paths.data_dir).resolve()

    if bundle_tar.is_symlink() or not bundle_tar.is_file():
        msg = f"Output bundle tarball not found or is a symlink: {bundle_tar}"
        raise ComputeError(msg)
    size_bytes = bundle_tar.stat().st_size
    max_archive_bytes = compute_cfg.max_bundle_bytes * 2
    if size_bytes > max_archive_bytes:
        msg = f"Output bundle tarball exceeds size limit ({size_bytes} > {max_archive_bytes} bytes)"
        raise ComputeError(msg)

    warnings: list[str] = []
    manifest: ColabNotebookExportManifest | None = None
    eff_manifest = manifest_path or (bundle_tar.parent / EXPORT_MANIFEST_FILENAME)
    if eff_manifest.is_file() or manifest_path is not None:
        manifest = read_bounded_json(
            eff_manifest,
            ColabNotebookExportManifest,
            max_bytes=compute_cfg.max_report_bytes,
        )
        current_sha = get_git_sha(repo_root.resolve())
        if manifest.git_sha != current_sha:
            warnings.append(
                f"Exported git_sha ({manifest.git_sha[:12]}) differs from "
                f"local HEAD ({current_sha[:12]})"
            )

    with tempfile.TemporaryDirectory(prefix="samav_nb_imp_") as tmp_dir_str:
        stage_dir = Path(tmp_dir_str) / "extracted"
        extracted = safe_extract_tarball(
            bundle_tar,
            stage_dir,
            max_members=compute_cfg.max_tar_members,
            max_file_bytes=compute_cfg.max_bundle_bytes,
            max_total_bytes=compute_cfg.max_bundle_bytes * 2,
        )
        rel_paths = tuple(sorted(p.relative_to(stage_dir).as_posix() for p in extracted))

        if dry_run:
            return ColabBundleImportResult(
                bundle_tar=bundle_tar,
                job_id=manifest.job_id if manifest is not None else None,
                bundle_id=manifest.bundle_id if manifest is not None else None,
                dry_run=True,
                exit_code=0,
                extracted_rel_paths=rel_paths,
                confirm_stopped=confirm_stopped,
                warnings=tuple(warnings),
            )

        smoke_report_path, bundle_path = copy_extracted_outputs(
            stage_dir,
            eff_data_dir,
            smoke_report_filename=SMOKE_REPORT_FILENAME,
        )

    exit_code = 0
    bundle_id: str | None = manifest.bundle_id if manifest is not None else None
    if bundle_path is not None:
        bundle = read_bounded_json(
            bundle_path,
            RunBundle,
            max_bytes=compute_cfg.max_report_bytes,
        )
        bundle_id = bundle.bundle_id
        if manifest is not None and bundle.bundle_id != manifest.bundle_id:
            warnings.append(
                f"Bundle ID mismatch: tarball has {bundle.bundle_id!r}, "
                f"manifest expected {manifest.bundle_id!r}"
            )
        raw_rc = bundle.metrics.get("exit_code")
        if raw_rc is not None and raw_rc != 0.0:
            exit_code = int(raw_rc) if raw_rc == int(raw_rc) else 1

    if smoke_report_path is not None:
        finalized = finalize_smoke_report_teardown(
            smoke_report_path,
            auto_teardown_verified=confirm_stopped,
            compute_cfg=compute_cfg,
        )
        if not confirm_stopped:
            warnings.append(
                "Smoke report auto_teardown_verified left False because --confirm-stopped "
                "was not passed (disconnect the web runtime before passing --confirm-stopped)."
            )
        if finalized.status != "pass":
            exit_code = 1

    sync_res: SyncResult | None = None
    mlflow_run_id: str | None = None
    if bundle_path is not None and not resolve_skip_cloud(skip_cloud):
        sync_res = sync_run_bundle(
            bundle_path,
            config=config,
            repo_root=repo_root.resolve(),
            data_dir=eff_data_dir,
            skip_dvc=skip_dvc,
        )
        mlflow_run_id = next(iter(sync_res.mlflow_run_ids.values()), None)
        warnings.extend(sync_res.warnings)
        warnings.extend(sync_res.errors)

    return ColabBundleImportResult(
        bundle_tar=bundle_tar,
        job_id=manifest.job_id if manifest is not None else None,
        bundle_id=bundle_id,
        dry_run=False,
        exit_code=exit_code,
        extracted_rel_paths=rel_paths,
        bundle_path=bundle_path,
        smoke_report_path=smoke_report_path,
        mlflow_run_id=mlflow_run_id,
        confirm_stopped=confirm_stopped,
        sync_result=sync_res,
        warnings=tuple(warnings),
    )
