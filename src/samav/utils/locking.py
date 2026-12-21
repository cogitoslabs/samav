"""Cross-platform O_CREAT | O_EXCL pipeline locking with stale-lock recovery."""

import ctypes
import ctypes.wintypes
import json
import os
import socket
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

from samav.errors import DataIngestionError, SamavError

_LOCK_RETRY_SECONDS: Final[float] = 0.25
_WIN_PROCESS_QUERY_LIMITED_INFORMATION: Final[int] = 0x1000
_WIN_STILL_ACTIVE: Final[int] = 259
_WIN_ERROR_ACCESS_DENIED: Final[int] = 5


def is_same_host_pid_alive(pid: int) -> bool:
    """Return True if a local process with ``pid`` appears alive."""
    if pid <= 0:
        return False
    if sys.platform == "win32":
        # On Windows, os.kill(pid, 0) sends CTRL_C_EVENT instead of probing liveness.
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.argtypes = [
            ctypes.wintypes.DWORD,
            ctypes.wintypes.BOOL,
            ctypes.wintypes.DWORD,
        ]
        kernel32.OpenProcess.restype = ctypes.wintypes.HANDLE
        kernel32.GetExitCodeProcess.argtypes = [
            ctypes.wintypes.HANDLE,
            ctypes.wintypes.LPDWORD,
        ]
        kernel32.GetExitCodeProcess.restype = ctypes.wintypes.BOOL
        kernel32.CloseHandle.argtypes = [ctypes.wintypes.HANDLE]
        kernel32.CloseHandle.restype = ctypes.wintypes.BOOL
        handle = kernel32.OpenProcess(_WIN_PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            return ctypes.get_last_error() == _WIN_ERROR_ACCESS_DENIED
        try:
            exit_code = ctypes.wintypes.DWORD()
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                return False
            return exit_code.value == _WIN_STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def try_recover_stale_lock(
    lock_path: Path,
    *,
    stale_ttl_seconds: int,
    warnings: list[str],
) -> bool:
    """Remove a stale lockfile if older than TTL or owned by a dead same-host PID."""
    try:
        payload = json.loads(lock_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False

    if not isinstance(payload, dict):
        return False

    created_raw = payload.get("created_at_utc")
    owner_host = payload.get("host")
    owner_pid = payload.get("pid")
    is_stale = False

    if isinstance(created_raw, str):
        try:
            created_dt = datetime.fromisoformat(created_raw)
            age_sec = (datetime.now(tz=UTC) - created_dt).total_seconds()
            if age_sec > stale_ttl_seconds:
                is_stale = True
        except ValueError:
            pass

    if (
        not is_stale
        and owner_host == socket.gethostname()
        and isinstance(owner_pid, int)
        and not isinstance(owner_pid, bool)
        and not is_same_host_pid_alive(owner_pid)
    ):
        is_stale = True

    if is_stale:
        try:
            lock_path.unlink()
            warnings.append(f"Recovered stale pipeline lock: {lock_path}")
            return True
        except OSError:
            return False
    return False


@contextmanager
def pipeline_lock(
    lock_path: Path,
    *,
    timeout_seconds: int,
    stale_ttl_seconds: int,
    warnings: list[str],
    error_cls: type[SamavError] = DataIngestionError,
) -> Iterator[Path]:
    """Acquire an exclusive lockfile with bounded wait and stale-lock recovery."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + timeout_seconds
    acquired = False

    while not acquired:
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            if try_recover_stale_lock(
                lock_path,
                stale_ttl_seconds=stale_ttl_seconds,
                warnings=warnings,
            ):
                continue
            if time.monotonic() >= deadline:
                msg = (
                    f"Pipeline is locked by another process ({lock_path}). "
                    "Wait for it to finish or remove the stale lockfile."
                )
                raise error_cls(msg) from None
            time.sleep(_LOCK_RETRY_SECONDS)
        else:
            try:
                lock_payload = {
                    "pid": os.getpid(),
                    "host": socket.gethostname(),
                    "created_at_utc": datetime.now(tz=UTC).isoformat(),
                }
                os.write(fd, json.dumps(lock_payload).encode("utf-8"))
            finally:
                os.close(fd)
            acquired = True

    try:
        yield lock_path
    finally:
        with suppress(FileNotFoundError):
            lock_path.unlink()
