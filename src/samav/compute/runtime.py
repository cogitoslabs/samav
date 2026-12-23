"""Hardware AMP resolution, safe command guard, secret-free archives, and atomic JSON helpers."""

import importlib
import os
import platform
import re
import shlex
import shutil
import tarfile
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any, Final

from pydantic import BaseModel, ValidationError

from samav.compute.base import HardwareTelemetry
from samav.config.schema import AmpDtype
from samav.errors import ComputeError

FORBIDDEN_OPERATOR_CHARS: Final[frozenset[str]] = frozenset({";", "|", "&", "<", ">", "(", ")"})
_WINDOWS_DRIVE_PREFIX_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z]:")
_ALLOWED_UV_RUN_FLAGS: Final[frozenset[str]] = frozenset({"--frozen", "--no-sync"})
_ALLOWED_UV_RUN_VALUE_FLAGS: Final[frozenset[str]] = frozenset({"--extra", "--group", "--python"})
_BF16_NAME_TOKENS: Final[tuple[str, ...]] = (
    "L40",
    "L4",
    "A100",
    "A10",
    "H100",
    "RTX 30",
    "RTX 40",
)
_FP16_NAME_TOKENS: Final[tuple[str, ...]] = ("T4", "V100", "P100")

_ALLOWLIST_TOP_FILES: Final[tuple[str, ...]] = (
    "pyproject.toml",
    "uv.lock",
    ".python-version",
    "README.md",
    "dvc.yaml",
    "dvc.lock",
    ".dvc/config",
)
_FORBIDDEN_ARCHIVE_PATTERNS: Final[tuple[str, ...]] = (
    ".dvc/config.local",
    ".git/",
    "infra/",
    ".aws/",
    ".venv/",
)
_FORBIDDEN_EXTENSIONS: Final[frozenset[str]] = frozenset({".pem", ".key"})

ProcessRunner = Callable[..., Any]


def utc_now_iso() -> str:
    """Return current UTC timestamp formatted as ISO-8601."""
    return datetime.now(tz=UTC).isoformat()


def load_optional_torch() -> Any | None:
    """Lazily import torch if installed in the active environment; return None otherwise."""
    try:
        return importlib.import_module("torch")
    except ImportError:
        return None


def resolve_amp_dtype(
    *,
    cuda_available: bool | None = None,
    compute_capability: tuple[int, int] | None = None,
    gpu_name: str | None = None,
) -> AmpDtype:
    """Select hardware-appropriate AMP precision without eager torch imports."""
    effective_cuda = cuda_available
    effective_cc = compute_capability
    effective_name = gpu_name

    if effective_cuda is None:
        torch_mod = load_optional_torch()
        if torch_mod is None or not bool(torch_mod.cuda.is_available()):
            effective_cuda = False
        else:
            effective_cuda = True
            if effective_cc is None:
                raw_cc = torch_mod.cuda.get_device_capability(0)
                effective_cc = (int(raw_cc[0]), int(raw_cc[1]))
            if effective_name is None:
                effective_name = str(torch_mod.cuda.get_device_name(0))

    if not effective_cuda:
        return "float32"

    if effective_cc is not None:
        return "bfloat16" if effective_cc[0] >= 8 else "float16"

    if effective_name is not None:
        upper = effective_name.upper()
        if any(token in upper for token in _BF16_NAME_TOKENS):
            return "bfloat16"
        if any(token in upper for token in _FP16_NAME_TOKENS):
            return "float16"

    return "float16"


def probe_hardware_telemetry() -> HardwareTelemetry:
    """Collect active Python/PyTorch/CUDA hardware telemetry and resolved AMP dtype."""
    py_ver = platform.python_version()
    torch_mod = load_optional_torch()
    if torch_mod is None:
        return HardwareTelemetry(
            device="cpu",
            cuda_available=False,
            gpu_model=None,
            vram_gb=None,
            compute_capability=None,
            amp_dtype="float32",
            torch_version=None,
            cuda_version=None,
            python_version=py_ver,
        )

    torch_version = str(getattr(torch_mod, "__version__", "unknown"))
    cuda_ver_raw = getattr(getattr(torch_mod, "version", None), "cuda", None)
    cuda_version = str(cuda_ver_raw) if cuda_ver_raw is not None else None
    cuda_ok = bool(torch_mod.cuda.is_available())

    if not cuda_ok:
        return HardwareTelemetry(
            device="cpu",
            cuda_available=False,
            gpu_model=None,
            vram_gb=None,
            compute_capability=None,
            amp_dtype="float32",
            torch_version=torch_version,
            cuda_version=cuda_version,
            python_version=py_ver,
        )

    gpu_name = str(torch_mod.cuda.get_device_name(0))
    props = torch_mod.cuda.get_device_properties(0)
    total_mem_bytes = int(getattr(props, "total_memory", 0))
    vram_gb = total_mem_bytes / float(1024**3)
    raw_cc = torch_mod.cuda.get_device_capability(0)
    cc = (int(raw_cc[0]), int(raw_cc[1]))
    amp_dtype = resolve_amp_dtype(
        cuda_available=True,
        compute_capability=cc,
        gpu_name=gpu_name,
    )

    return HardwareTelemetry(
        device="cuda:0",
        cuda_available=True,
        gpu_model=gpu_name,
        vram_gb=vram_gb,
        compute_capability=cc,
        amp_dtype=amp_dtype,
        torch_version=torch_version,
        cuda_version=cuda_version,
        python_version=py_ver,
    )


def _check_unquoted_shell_operators(command: str) -> None:
    """Reject unquoted shell operators and unquoted/double-quoted command substitutions."""
    in_single = False
    in_double = False
    escaped = False
    idx = 0
    length = len(command)
    while idx < length:
        ch = command[idx]
        if escaped:
            escaped = False
            idx += 1
            continue
        if ch == "\\" and not in_single:
            escaped = True
            idx += 1
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
            idx += 1
            continue
        if ch == '"' and not in_single:
            in_double = not in_double
            idx += 1
            continue
        if not in_single:
            if ch == "`":
                msg = "Backtick command substitution is forbidden in compute job command"
                raise ComputeError(msg)
            if ch == "$" and idx + 1 < length and command[idx + 1] == "(":
                msg = "Command substitution '$(' is forbidden in compute job command"
                raise ComputeError(msg)
            if not in_double and ch in FORBIDDEN_OPERATOR_CHARS:
                msg = f"Forbidden unquoted shell operator {ch!r} in compute job command"
                raise ComputeError(msg)
        idx += 1


def _validate_python_invocation(target_args: tuple[str, ...]) -> None:
    """Reject inline 'python -c' snippets; require '-m samav...' or 'scripts/<name>.py'."""
    if not target_args:
        msg = "python invocation requires '-m samav...' or 'scripts/<name>.py'"
        raise ComputeError(msg)
    first = target_args[0]
    if first == "-c":
        msg = "Inline 'python -c' execution is forbidden in compute job commands"
        raise ComputeError(msg)
    if first == "-m":
        if len(target_args) < 2 or not (
            target_args[1] == "samav" or target_args[1].startswith("samav.")
        ):
            msg = "python -m target must be 'samav' or a 'samav.*' module"
            raise ComputeError(msg)
        return
    if first.startswith("scripts/") and first.endswith(".py") and ".." not in first:
        return
    msg = f"Unsupported python target {first!r}; expected '-m samav...' or 'scripts/<name>.py'"
    raise ComputeError(msg)


def _validate_uv_inner_command(
    args: tuple[str, ...],
    *,
    allowed_executables: frozenset[str],
) -> None:
    """Validate 'uv run ...' options and enforce allowlist on the inner executable."""
    if not args or args[0] != "run":
        msg = "Only 'uv run ...' subcommands are permitted for uv"
        raise ComputeError(msg)

    idx = 1
    while idx < len(args):
        tok = args[idx]
        if tok == "--":
            idx += 1
            break
        if tok in _ALLOWED_UV_RUN_FLAGS:
            idx += 1
            continue
        if tok in _ALLOWED_UV_RUN_VALUE_FLAGS:
            if idx + 1 >= len(args):
                msg = f"Missing value for uv run option {tok!r}"
                raise ComputeError(msg)
            idx += 2
            continue
        if tok.startswith("-"):
            msg = f"Disallowed uv run option {tok!r}"
            raise ComputeError(msg)
        break

    if idx >= len(args):
        msg = "'uv run' requires an inner executable"
        raise ComputeError(msg)

    inner_exe = args[idx]
    if inner_exe not in allowed_executables:
        msg = (
            f"Inner executable {inner_exe!r} is not in allowed_executables "
            f"{sorted(allowed_executables)}"
        )
        raise ComputeError(msg)
    if inner_exe in {"python", "python3"}:
        _validate_python_invocation(args[idx + 1 :])


def tokenize_safe_job_command(
    command: str,
    *,
    allowed_executables: tuple[str, ...],
) -> tuple[str, ...]:
    """Parse and validate a compute job command into safe argv tokens for shell=False."""
    if not command or not command.strip():
        msg = "Compute job command must be non-empty"
        raise ComputeError(msg)
    if "\x00" in command or any(ord(ch) < 32 for ch in command):
        msg = "Compute job command must not contain null bytes or control characters"
        raise ComputeError(msg)

    _check_unquoted_shell_operators(command)

    try:
        argv = tuple(shlex.split(command, posix=True))
    except ValueError as exc:
        msg = f"Malformed compute job command arguments: {exc}"
        raise ComputeError(msg) from exc

    if not argv:
        msg = "Compute job command produced no executable"
        raise ComputeError(msg)

    allowset = frozenset(allowed_executables)
    exe = argv[0]
    if "/" in exe or "\\" in exe:
        msg = f"Executable must be a bare name without path separators: {exe!r}"
        raise ComputeError(msg)
    if exe not in allowset:
        msg = f"Executable {exe!r} is not in allowed_executables {sorted(allowset)}"
        raise ComputeError(msg)

    if exe == "uv":
        _validate_uv_inner_command(argv[1:], allowed_executables=allowset)
    elif exe in {"python", "python3"}:
        _validate_python_invocation(argv[1:])

    return argv


def _is_forbidden_archive_member(rel_posix: str) -> bool:
    """Return True if an archive relative POSIX path matches any secret/excluded pattern."""
    lower = rel_posix.lower()
    name = PurePosixPath(rel_posix).name.lower()
    if name == ".env" or (name.startswith(".env.") and name != ".env.example"):
        return True
    if name == ".aws" or ".aws/" in lower:
        return True
    if "tfstate" in lower:
        return True
    if PurePosixPath(name).suffix in _FORBIDDEN_EXTENSIONS:
        return True
    return any(
        lower == pat.rstrip("/") or lower.startswith(pat) for pat in _FORBIDDEN_ARCHIVE_PATTERNS
    )


def assert_archive_secret_free(tar_path: Path, *, max_bytes: int) -> None:
    """Verify a packaged source tarball contains zero secret files and respects max_bytes."""
    size_bytes = tar_path.stat().st_size
    if size_bytes > max_bytes:
        msg = f"Source archive {tar_path} exceeds max_bytes ({size_bytes} > {max_bytes})"
        raise ComputeError(msg)

    with tarfile.open(tar_path, mode="r:gz") as archive:
        for member in archive.getmembers():
            if member.issym() or member.islnk() or not (member.isfile() or member.isdir()):
                msg = f"Forbidden non-regular entry in source archive: {member.name!r}"
                raise ComputeError(msg)
            norm = member.name
            while norm.startswith("./"):
                norm = norm[2:]
            norm = norm.lstrip("/")
            if _is_forbidden_archive_member(norm):
                msg = f"Secret or forbidden file detected in source archive: {member.name!r}"
                raise ComputeError(msg)


def _assert_no_symlink_components(repo_root: Path, path: Path) -> None:
    """Ensure neither path nor any intermediate directory under repo_root is a symlink."""
    rel = path.relative_to(repo_root)
    cur = repo_root
    for part in rel.parts:
        cur = cur / part
        if cur.is_symlink():
            msg = f"Refusing symlink in source archive allowlist: {cur}"
            raise ComputeError(msg)


def _iter_allowlisted_source_files(repo_root: Path) -> list[tuple[Path, str]]:
    """Collect sorted (abs_path, rel_posix) tuples strictly from the allowlist."""
    entries: list[tuple[Path, str]] = []
    seen_rel: set[str] = set()

    def _add_file(abs_path: Path, rel_posix: str) -> None:
        _assert_no_symlink_components(repo_root, abs_path)
        if _is_forbidden_archive_member(rel_posix):
            return
        if rel_posix not in seen_rel:
            seen_rel.add(rel_posix)
            entries.append((abs_path, rel_posix))

    for rel in _ALLOWLIST_TOP_FILES:
        candidate = repo_root / rel
        if candidate.is_file():
            _add_file(candidate, rel)

    configs_dir = repo_root / "configs"
    if configs_dir.is_dir() and not configs_dir.is_symlink():
        for path in sorted(configs_dir.rglob("*.yaml")):
            if path.is_file():
                _add_file(path, path.relative_to(repo_root).as_posix())

    pkg_dir = repo_root / "src" / "samav"
    if pkg_dir.is_dir() and not (repo_root / "src").is_symlink() and not pkg_dir.is_symlink():
        for path in sorted(pkg_dir.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(repo_root).as_posix()
            if "__pycache__" in path.parts or path.suffix in {".pyc", ".pyo"}:
                continue
            _add_file(path, rel)

    scripts_dir = repo_root / "scripts"
    if scripts_dir.is_dir() and not scripts_dir.is_symlink():
        for path in sorted(scripts_dir.glob("*.py")):
            if path.is_file():
                _add_file(path, path.relative_to(repo_root).as_posix())

    entries.sort(key=lambda item: item[1])
    return entries


def build_clean_source_archive(
    repo_root: Path,
    dest_tar_gz: Path,
    *,
    max_bytes: int,
) -> Path:
    """Create a deterministic, secret-free, allowlist-only source tarball."""
    resolved_root = repo_root.resolve()
    files = _iter_allowlisted_source_files(resolved_root)
    if not files:
        msg = f"No allowlisted source files found under {resolved_root}"
        raise ComputeError(msg)

    dest_tar_gz.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_tar_gz.with_name(f"{dest_tar_gz.name}.tmp")
    try:
        with tarfile.open(tmp_path, mode="w:gz") as archive:
            for abs_path, rel_posix in files:
                info = archive.gettarinfo(str(abs_path), arcname=rel_posix)
                info.uid = 0
                info.gid = 0
                info.uname = ""
                info.gname = ""
                info.mtime = 0
                with abs_path.open("rb") as handle:
                    archive.addfile(info, handle)
        assert_archive_secret_free(tmp_path, max_bytes=max_bytes)
        os.replace(tmp_path, dest_tar_gz)
    except ComputeError:
        tmp_path.unlink(missing_ok=True)
        raise
    except (OSError, tarfile.TarError) as exc:
        tmp_path.unlink(missing_ok=True)
        msg = f"Failed to build source archive {dest_tar_gz}: {exc}"
        raise ComputeError(msg) from exc

    return dest_tar_gz


def safe_extract_tarball(
    tar_path: Path,
    dest_dir: Path,
    *,
    max_members: int,
    max_file_bytes: int,
    max_total_bytes: int,
) -> list[Path]:
    """Validate every tar member before extracting safely into dest_dir."""
    if tar_path.is_symlink() or not tar_path.is_file():
        msg = f"Invalid tarball path: {tar_path}"
        raise ComputeError(msg)

    dest_resolved = dest_dir.resolve()
    dest_resolved.mkdir(parents=True, exist_ok=True)

    try:
        with tarfile.open(tar_path, mode="r:gz") as archive:
            members = archive.getmembers()
            if len(members) > max_members:
                msg = f"Tarball member count ({len(members)}) exceeds limit ({max_members})"
                raise ComputeError(msg)

            total_bytes = 0
            validated_targets: list[tuple[tarfile.TarInfo, Path]] = []
            for member in members:
                if member.issym() or member.islnk() or member.isdev() or member.isfifo():
                    msg = f"Refusing unsafe tar entry type: {member.name!r}"
                    raise ComputeError(msg)
                if not (member.isfile() or member.isdir()):
                    msg = f"Refusing unsupported tar entry: {member.name!r}"
                    raise ComputeError(msg)
                raw_name = member.name
                if (
                    not raw_name
                    or "\x00" in raw_name
                    or "\\" in raw_name
                    or raw_name.startswith("/")
                    or _WINDOWS_DRIVE_PREFIX_RE.match(raw_name)
                ):
                    msg = f"Refusing unsafe tar member name: {raw_name!r}"
                    raise ComputeError(msg)
                posix_parts = PurePosixPath(raw_name).parts
                if any(part == ".." for part in posix_parts):
                    msg = f"Tar path traversal rejected: {raw_name!r}"
                    raise ComputeError(msg)

                target_path = (dest_resolved / Path(*posix_parts)).resolve()
                if not target_path.is_relative_to(dest_resolved):
                    msg = f"Tar entry escapes destination directory: {raw_name!r}"
                    raise ComputeError(msg)

                if member.isfile():
                    if member.size < 0:
                        msg = f"Tar member {raw_name!r} has negative size ({member.size})"
                        raise ComputeError(msg)
                    if member.size > max_file_bytes:
                        msg = (
                            f"Tar member {raw_name!r} exceeds max_file_bytes "
                            f"({member.size} > {max_file_bytes})"
                        )
                        raise ComputeError(msg)
                    total_bytes += member.size
                    if total_bytes > max_total_bytes:
                        msg = (
                            f"Tarball total uncompressed size ({total_bytes}) "
                            f"exceeds limit ({max_total_bytes})"
                        )
                        raise ComputeError(msg)
                validated_targets.append((member, target_path))

            extracted: list[Path] = []
            for member, target_path in validated_targets:
                if member.isdir():
                    target_path.mkdir(parents=True, exist_ok=True)
                    continue
                target_path.parent.mkdir(parents=True, exist_ok=True)
                src_stream = archive.extractfile(member)
                if src_stream is None:
                    continue
                with src_stream, target_path.open("wb") as out_handle:
                    out_handle.write(src_stream.read())
                extracted.append(target_path)
    except ComputeError:
        raise
    except (tarfile.TarError, EOFError, OSError) as exc:
        msg = f"Failed to extract tarball {tar_path}: {exc}"
        raise ComputeError(msg) from exc

    return extracted


def copy_extracted_outputs(
    stage_dir: Path,
    data_dir: Path,
    *,
    smoke_report_filename: str = "gpu_smoke_report.json",
) -> tuple[Path | None, Path | None]:
    """Copy extracted remote outputs safely into data_dir and locate report and matching bundle."""
    resolved_data = data_dir.resolve()
    smoke_report_path: Path | None = None
    bundle_candidates: list[Path] = []

    for src in sorted(stage_dir.rglob("*")):
        if not src.is_file() or src.is_symlink():
            continue
        rel = src.relative_to(stage_dir)
        raw_dest = resolved_data / rel
        if raw_dest.is_symlink():
            msg = f"Refusing to overwrite symlink destination in data_dir: {rel}"
            raise ComputeError(msg)
        cur = resolved_data
        for part in rel.parts[:-1]:
            cur = cur / part
            if cur.is_symlink():
                msg = f"Refusing symlink parent directory in data_dir: {cur}"
                raise ComputeError(msg)
        dest = raw_dest.resolve()
        if not dest.is_relative_to(resolved_data):
            msg = f"Extracted remote artifact escapes data_dir: {rel}"
            raise ComputeError(msg)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(f"{dest.name}.tmp")
        shutil.copy2(src, tmp)
        os.replace(tmp, dest)
        if rel.name == smoke_report_filename:
            smoke_report_path = dest
        if rel.name == "run_bundle.json":
            bundle_candidates.append(dest)

    bundle_path: Path | None = None
    if bundle_candidates:
        if smoke_report_path is not None:
            try:
                import json

                raw_report = json.loads(smoke_report_path.read_text(encoding="utf-8"))
                report_bid = raw_report.get("bundle_id")
                if isinstance(report_bid, str):
                    for cand in bundle_candidates:
                        if cand.parent.name == report_bid:
                            bundle_path = cand
                            break
            except (OSError, ValueError):
                pass
        if bundle_path is None:
            bundle_path = bundle_candidates[-1]
    return smoke_report_path, bundle_path


def atomic_write_json(path: Path, model: BaseModel) -> Path:
    """Atomically write a Pydantic model as canonical UTF-8 JSON."""
    if path.is_symlink():
        msg = f"Refusing to overwrite symlink path: {path}"
        raise ComputeError(msg)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp")
    payload = model.model_dump_json(indent=2) + "\n"
    try:
        tmp_path.write_text(payload, encoding="utf-8")
        os.replace(tmp_path, path)
    except OSError as exc:
        tmp_path.unlink(missing_ok=True)
        msg = f"Failed to write JSON atomically to {path}: {exc}"
        raise ComputeError(msg) from exc
    return path


def read_bounded_json[T: BaseModel](
    path: Path,
    model_cls: type[T],
    *,
    max_bytes: int,
) -> T:
    """Read and strictly validate a bounded, non-symlink JSON file into a Pydantic model."""
    if path.is_symlink():
        msg = f"Refusing symlink JSON path: {path}"
        raise ComputeError(msg)
    if not path.is_file():
        msg = f"Required JSON file not found: {path}"
        raise ComputeError(msg)
    size_bytes = path.stat().st_size
    if size_bytes > max_bytes:
        msg = f"JSON file {path} exceeds max_bytes ({size_bytes} > {max_bytes})"
        raise ComputeError(msg)
    try:
        raw_text = path.read_text(encoding="utf-8")
        return model_cls.model_validate_json(raw_text)
    except (OSError, ValidationError, ValueError) as exc:
        msg = f"Invalid {model_cls.__name__} JSON in {path}: {exc}"
        raise ComputeError(msg) from exc
