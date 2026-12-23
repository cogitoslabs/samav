"""Offline unit tests for scripts/sync_gdrive_cache.py."""

from pathlib import Path

import pytest
from sync_gdrive_cache import (
    build_rclone_command,
    collect_canonical_files,
    extract_mydrive_relpath,
    sync_via_mount,
)

from samav.errors import SamavError


def _make_fake_processed(root: Path) -> Path:
    processed = root / "processed" / "deap"
    signals = processed / "signals"
    staging = processed / ".staging-abc123"
    signals.mkdir(parents=True)
    staging.mkdir(parents=True)
    (processed / "manifest.parquet").write_bytes(b"manifest-bytes")
    (processed / "audit_report.json").write_text('{"ok": true}\n', encoding="utf-8")
    (signals / "s01.npz").write_bytes(b"signal-s01-bytes")
    (signals / "s02.npz.tmp").write_bytes(b"temp-ignore")
    (staging / "partial.npz").write_bytes(b"staging-ignore")
    return processed


def test_extract_mydrive_relpath_valid_and_invalid() -> None:
    assert extract_mydrive_relpath("/content/drive/MyDrive/samav_cache") == "samav_cache"
    assert extract_mydrive_relpath("/content/drive/MyDrive/a/b/") == "a/b"
    for bad in (
        "/content/drive/SharedDrives/x",
        "/tmp/samav_cache",  # noqa: S108
        "/content/drive/MyDrive/",
        "/content/drive/MyDrive/../escape",
    ):
        with pytest.raises(SamavError):
            extract_mydrive_relpath(bad)


def test_collect_canonical_files_excludes_staging_and_enforces_cap(tmp_path: Path) -> None:
    processed = _make_fake_processed(tmp_path)
    items = collect_canonical_files(processed, max_bytes=1024 * 1024)
    rels = [rel for _, rel, _ in items]
    assert rels == ["audit_report.json", "manifest.parquet", "signals/s01.npz"]

    with pytest.raises(SamavError, match="staging limit"):
        collect_canonical_files(processed, max_bytes=10)


def test_sync_via_mount_dry_run_and_idempotency(tmp_path: Path) -> None:
    processed = _make_fake_processed(tmp_path / "src")
    dest = tmp_path / "gdrive" / "samav_cache" / "processed" / "deap"

    dry = sync_via_mount(
        source_dir=processed,
        dest_dir=dest,
        dry_run=True,
        fast=False,
        max_bytes=1024 * 1024,
    )
    assert dry.dry_run is True
    assert dry.total_files == 3
    assert dry.copied_files == 3
    assert dry.skipped_files == 0
    assert not dest.exists()

    first = sync_via_mount(
        source_dir=processed,
        dest_dir=dest,
        dry_run=False,
        fast=False,
        max_bytes=1024 * 1024,
    )
    assert first.copied_files == 3
    assert first.skipped_files == 0
    assert (dest / "signals" / "s01.npz").read_bytes() == b"signal-s01-bytes"
    assert not (dest / ".staging-abc123").exists()
    assert not (dest / "signals" / "s02.npz.tmp").exists()

    second = sync_via_mount(
        source_dir=processed,
        dest_dir=dest,
        dry_run=False,
        fast=False,
        max_bytes=1024 * 1024,
    )
    assert second.copied_files == 0
    assert second.skipped_files == 3


def test_build_rclone_command_excludes_staging_and_supports_dry_run(tmp_path: Path) -> None:
    cmd = build_rclone_command(
        source_dir=tmp_path / "deap",
        rclone_remote="gdrive:",
        rel_dest="samav_cache/processed/deap",
        dry_run=True,
    )
    assert cmd[0] == "rclone"
    assert cmd[1] == "copy"
    assert cmd[3] == "gdrive:samav_cache/processed/deap"
    assert ".staging-*/**" in cmd
    assert "*.tmp" in cmd
    assert "--dry-run" in cmd
