"""Shared Google Drive mount detection and MyDrive path validation helpers."""

import os
from pathlib import Path
from typing import Final

from samav.errors import ComputeError

MYDRIVE_PREFIX: Final[str] = "/content/drive/MyDrive/"


def extract_mydrive_relpath(
    gdrive_dir: str,
    *,
    field_name: str = "compute.gdrive_cache_dir",
) -> str:
    """Convert ``/content/drive/MyDrive/<subpath>`` into a validated relative POSIX path."""
    normalized = gdrive_dir.replace("\\", "/").rstrip("/")
    if not normalized.startswith(MYDRIVE_PREFIX):
        msg = (
            f"{field_name} must start with {MYDRIVE_PREFIX!r} for auto-sync, got {gdrive_dir!r}"
        )
        raise ComputeError(msg)
    rel = normalized.removeprefix(MYDRIVE_PREFIX).strip("/")
    if not rel or any(part in ("", ".", "..") for part in rel.split("/")):
        msg = f"Invalid Google Drive subpath in {gdrive_dir!r}"
        raise ComputeError(msg)
    return rel


def detect_gdrive_mount_root() -> Path | None:
    """Auto-detect a locally mounted Google Drive for Desktop 'My Drive' directory."""
    if os.name == "nt":
        for letter in "GHIJKLMNOPQRSTUVWXYZFEDCB":
            candidate = Path(f"{letter}:\\My Drive")
            if candidate.is_dir():
                return candidate
        return None

    home_cloud = Path.home() / "Library" / "CloudStorage"
    if home_cloud.is_dir():
        for entry in sorted(home_cloud.glob("GoogleDrive-*")):
            candidate = entry / "My Drive"
            if candidate.is_dir():
                return candidate

    mnt_root = Path("/mnt")
    if mnt_root.is_dir():
        for letter in "ghijklmnopqrstuvwxyzfedcb":
            candidate = mnt_root / letter / "My Drive"
            if candidate.is_dir():
                return candidate
    return None
