"""Idempotent CLI helper to stage canonical dataset caches into Google Drive for Colab Pro."""

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field

from samav.compute.gdrive import MYDRIVE_PREFIX as MYDRIVE_PREFIX
from samav.compute.gdrive import detect_gdrive_mount_root as detect_gdrive_mount_root
from samav.compute.gdrive import extract_mydrive_relpath as extract_mydrive_relpath
from samav.config.loader import ConfigLoadRequest, load_config, resolve_default_config_dir
from samav.errors import ConfigValidationError, SamavError

MAX_GDRIVE_CACHE_BYTES: Final[int] = 4 * 1024**3  # Matches colab.py staging cap (4 GiB).
EXCLUDED_DIR_PREFIXES: Final[tuple[str, ...]] = (".staging-",)
EXCLUDED_FILE_SUFFIXES: Final[tuple[str, ...]] = (".tmp",)
COPY_CHUNK_BYTES: Final[int] = 1024 * 1024
SyncMode = Literal["auto", "mount", "rclone"]


class SyncPlanEntry(BaseModel):
    """One file planned for sync into Google Drive."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    rel_path: str
    size_bytes: int = Field(ge=0)
    action: Literal["copy", "skip"]


class SyncSummary(BaseModel):
    """Outcome of a Google Drive cache sync (or dry-run plan)."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    mode: Literal["mount", "rclone"]
    dry_run: bool
    source_dir: str
    destination: str
    total_files: int = Field(ge=0)
    copied_files: int = Field(ge=0)
    skipped_files: int = Field(ge=0)
    total_bytes: int = Field(ge=0)
    copied_bytes: int = Field(ge=0)
    rclone_command: tuple[str, ...] = ()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(COPY_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def _should_skip_dir(name: str) -> bool:
    return name.startswith(EXCLUDED_DIR_PREFIXES)


def _should_skip_file(path: Path) -> bool:
    return path.is_symlink() or path.name.endswith(EXCLUDED_FILE_SUFFIXES)


def collect_canonical_files(source_dir: Path, *, max_bytes: int) -> list[tuple[Path, str, int]]:
    """Collect non-symlink canonical files excluding ``.staging-*`` and ``*.tmp`` entries."""
    if source_dir.is_symlink() or not source_dir.is_dir():
        msg = f"Canonical processed directory not found or is a symlink: {source_dir}"
        raise SamavError(msg)
    manifest = source_dir / "manifest.parquet"
    if manifest.is_symlink() or not manifest.is_file():
        msg = (
            f"Required manifest.parquet not found in {source_dir}. "
            "Run canonicalization first (e.g. `uv run samav data run deap --raw-dir ...`)."
        )
        raise SamavError(msg)

    items: list[tuple[Path, str, int]] = []
    total_bytes = 0
    for root_str, dir_names, file_names in os.walk(source_dir, followlinks=False):
        root_path = Path(root_str)
        dir_names[:] = sorted(
            d for d in dir_names if not _should_skip_dir(d) and not (root_path / d).is_symlink()
        )
        for fname in sorted(file_names):
            src_file = root_path / fname
            if _should_skip_file(src_file) or not src_file.is_file():
                continue
            size = int(src_file.stat().st_size)
            total_bytes += size
            if total_bytes > max_bytes:
                msg = (
                    f"Canonical dataset exceeds Colab staging limit ({total_bytes} > {max_bytes} "
                    "bytes). Pass --max-bytes to override if intentional."
                )
                raise SamavError(msg)
            rel = src_file.relative_to(source_dir).as_posix()
            items.append((src_file, rel, size))
    if not items:
        msg = f"No eligible canonical files found under {source_dir}"
        raise SamavError(msg)
    return items


def _files_match(src: Path, dst: Path, *, src_size: int, fast: bool) -> bool:
    if not dst.is_file() or dst.is_symlink():
        return False
    dst_stat = dst.stat()
    if dst_stat.st_size != src_size:
        return False
    if fast:
        src_stat = src.stat()
        return abs(dst_stat.st_mtime - src_stat.st_mtime) < 2.0
    return _sha256_file(src) == _sha256_file(dst)


def _atomic_copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst.with_name(f".{dst.name}.samav.tmp")
    try:
        shutil.copy2(src, tmp_path)
        os.replace(tmp_path, dst)
    except OSError:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def sync_via_mount(
    *,
    source_dir: Path,
    dest_dir: Path,
    dry_run: bool,
    fast: bool,
    max_bytes: int,
) -> SyncSummary:
    """Copy canonical dataset files idempotently into a mounted Google Drive folder."""
    files = collect_canonical_files(source_dir, max_bytes=max_bytes)
    copied_files = 0
    skipped_files = 0
    copied_bytes = 0
    total_bytes = sum(size for _, _, size in files)

    for src_file, rel, size in files:
        dst_file = dest_dir / rel
        if _files_match(src_file, dst_file, src_size=size, fast=fast):
            skipped_files += 1
            continue
        if not dry_run:
            _atomic_copy_file(src_file, dst_file)
        copied_files += 1
        copied_bytes += size

    return SyncSummary(
        mode="mount",
        dry_run=dry_run,
        source_dir=str(source_dir),
        destination=str(dest_dir),
        total_files=len(files),
        copied_files=copied_files,
        skipped_files=skipped_files,
        total_bytes=total_bytes,
        copied_bytes=copied_bytes,
    )


def build_rclone_command(
    *,
    source_dir: Path,
    rclone_remote: str,
    rel_dest: str,
    dry_run: bool,
) -> tuple[str, ...]:
    """Build a safe ``rclone copy`` command excluding staging/temp files and symlinks."""
    remote_root = rclone_remote.rstrip("/")
    if not remote_root.endswith(":"):
        dest_uri = f"{remote_root}/{rel_dest}"
    else:
        dest_uri = f"{remote_root}{rel_dest}"
    cmd = [
        "rclone",
        "copy",
        str(source_dir),
        dest_uri,
        "--exclude",
        ".staging-*/**",
        "--exclude",
        "*.tmp",
        "--progress",
    ]
    if dry_run:
        cmd.append("--dry-run")
    return tuple(cmd)


def sync_via_rclone(
    *,
    source_dir: Path,
    rclone_remote: str,
    rel_dest: str,
    dry_run: bool,
    max_bytes: int,
) -> SyncSummary:
    """Delegate upload to ``rclone copy`` when Google Drive for Desktop is not mounted."""
    files = collect_canonical_files(source_dir, max_bytes=max_bytes)
    total_bytes = sum(size for _, _, size in files)
    cmd = build_rclone_command(
        source_dir=source_dir,
        rclone_remote=rclone_remote,
        rel_dest=rel_dest,
        dry_run=dry_run,
    )
    if shutil.which("rclone") is None:
        if dry_run:
            return SyncSummary(
                mode="rclone",
                dry_run=True,
                source_dir=str(source_dir),
                destination=cmd[3],
                total_files=len(files),
                copied_files=len(files),
                skipped_files=0,
                total_bytes=total_bytes,
                copied_bytes=total_bytes,
                rclone_command=cmd,
            )
        msg = (
            "Neither Google Drive for Desktop ('My Drive') nor `rclone` was found. "
            "Install Google Drive for Desktop (or pass --gdrive-root PATH), or install rclone "
            "and run `rclone config` once."
        )
        raise SamavError(msg)

    proc = subprocess.run(cmd, check=False)
    if proc.returncode != 0:
        msg = f"rclone copy failed with exit code {proc.returncode}"
        raise SamavError(msg)
    return SyncSummary(
        mode="rclone",
        dry_run=dry_run,
        source_dir=str(source_dir),
        destination=cmd[3],
        total_files=len(files),
        copied_files=len(files),
        skipped_files=0,
        total_bytes=total_bytes,
        copied_bytes=total_bytes,
        rclone_command=cmd,
    )


def _format_summary(summary: SyncSummary) -> str:
    verb = "Would copy" if summary.dry_run else "Copied"
    lines = [
        f"Mode:        {summary.mode} ({'dry-run' if summary.dry_run else 'live'})",
        f"Source:      {summary.source_dir}",
        f"Destination: {summary.destination}",
        (
            f"Files:       {summary.total_files} total | "
            f"{verb} {summary.copied_files} ({summary.copied_bytes / (1024**2):.1f} MiB) | "
            f"Skipped {summary.skipped_files}"
        ),
        f"Total Size:  {summary.total_bytes / (1024**2):.1f} MiB",
    ]
    if summary.rclone_command:
        lines.append(f"Command:     {' '.join(summary.rclone_command)}")
    if summary.mode == "mount" and not summary.dry_run and summary.copied_files > 0:
        lines.append(
            "Note:        Wait for Google Drive for Desktop to finish uploading in the background "
            "before launching Colab."
        )
    return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sync_gdrive_cache.py",
        description=(
            "Idempotently copy canonical processed dataset files to Google Drive "
            "for Colab Pro (excludes .staging-* and *.tmp)."
        ),
    )
    parser.add_argument(
        "--dataset",
        default="deap",
        help="Dataset Hydra config name (default: deap).",
    )
    parser.add_argument(
        "--compute-profile",
        default="colab_gpu",
        help="Compute Hydra profile holding gdrive_cache_dir (default: colab_gpu).",
    )
    parser.add_argument(
        "--config-dir",
        type=Path,
        default=resolve_default_config_dir(),
        help="Path to Hydra configs directory.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Override data directory (defaults to config paths.data_dir).",
    )
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=None,
        help="Override canonical processed source directory directly.",
    )
    parser.add_argument(
        "--gdrive-root",
        type=Path,
        default=None,
        help="Override local Google Drive 'My Drive' mount path (auto-detected by default).",
    )
    parser.add_argument(
        "--gdrive-cache-dir",
        default=None,
        help="Override remote Colab path (defaults to compute.gdrive_cache_dir).",
    )
    parser.add_argument(
        "--mode",
        choices=("auto", "mount", "rclone"),
        default="auto",
        help="Upload transport: local Google Drive mount or rclone (default: auto).",
    )
    parser.add_argument(
        "--rclone-remote",
        default="gdrive:",
        help="rclone remote prefix when using --mode rclone (default: gdrive:).",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Skip SHA-256 verification and compare size + mtime instead.",
    )
    parser.add_argument(
        "--max-bytes",
        type=int,
        default=MAX_GDRIVE_CACHE_BYTES,
        help="Maximum allowed dataset size in bytes (default: 4 GiB).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned actions without writing or uploading any files.",
    )
    parser.add_argument(
        "-o",
        "--override",
        action="append",
        default=[],
        help="Optional Hydra key=value override (repeatable).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning 0 on success or 1 on handled error."""
    args = _build_parser().parse_args(argv)
    try:
        overrides = tuple(
            [
                f"dataset={args.dataset}",
                f"compute={args.compute_profile}",
                *args.override,
            ]
        )
        cfg = load_config(
            ConfigLoadRequest(
                config_dir=args.config_dir.resolve(),
                overrides=overrides,
            )
        )
        if cfg.dataset is None or cfg.compute is None:
            msg = "Resolved config must include both dataset and compute sections"
            raise ConfigValidationError(msg)

        data_dir = (args.data_dir if args.data_dir is not None else cfg.paths.data_dir).resolve()
        source_dir = (
            args.source_dir.resolve()
            if args.source_dir is not None
            else (data_dir / cfg.dataset.processed_subdir).resolve()
        )
        remote_cache_dir = args.gdrive_cache_dir or cfg.compute.gdrive_cache_dir
        if not remote_cache_dir:
            msg = (
                "No gdrive_cache_dir configured. Pass --gdrive-cache-dir "
                "or -o compute.gdrive_cache_dir=/content/drive/MyDrive/samav_cache."
            )
            raise SamavError(msg)

        cache_rel = extract_mydrive_relpath(remote_cache_dir)
        dest_rel = f"{cache_rel}/{cfg.dataset.processed_subdir}"

        mode: SyncMode = args.mode
        mount_root = (
            args.gdrive_root.resolve()
            if args.gdrive_root is not None
            else detect_gdrive_mount_root()
        )
        if mode == "auto":
            mode = "mount" if mount_root is not None else "rclone"

        if mode == "mount":
            if mount_root is None or not mount_root.is_dir():
                msg = (
                    "Google Drive 'My Drive' mount not found. "
                    "Pass --gdrive-root PATH or use --mode rclone."
                )
                raise SamavError(msg)
            dest_dir = mount_root / Path(dest_rel)
            summary = sync_via_mount(
                source_dir=source_dir,
                dest_dir=dest_dir,
                dry_run=args.dry_run,
                fast=args.fast,
                max_bytes=args.max_bytes,
            )
        else:
            summary = sync_via_rclone(
                source_dir=source_dir,
                rclone_remote=args.rclone_remote,
                rel_dest=dest_rel,
                dry_run=args.dry_run,
                max_bytes=args.max_bytes,
            )
    except SamavError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(_format_summary(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
