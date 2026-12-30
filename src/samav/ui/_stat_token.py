"""Stdlib-only lstat() cache invalidation token helpers for SAMAV Workbench UI."""

from pathlib import Path

StatToken = tuple[str, bool, int | None, int | None]


def stat_token(label: str, path: Path) -> StatToken:
    """Return lstat()-based cache invalidation token without following symlinks."""
    try:
        st_res = path.lstat()
    except OSError:
        return (label, False, None, None)
    return (label, path.is_symlink(), st_res.st_mtime_ns, st_res.st_size)
