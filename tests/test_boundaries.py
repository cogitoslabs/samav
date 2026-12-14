"""AST and subprocess runtime boundary tests enforcing SAMAV layer isolation."""

import ast
import subprocess
import sys
import tokenize
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCAN_DIRS = (REPO_ROOT / "src", REPO_ROOT / "scripts", REPO_ROOT / "tests")

CLOUD_VENDOR_PREFIXES = (
    "boto3",
    "botocore",
    "s3fs",
    "google.cloud",
    "azure",
)


def _iter_python_files() -> list[Path]:
    """Return sorted Python files across src/, scripts/, and tests/."""
    files: list[Path] = []
    for base_dir in SCAN_DIRS:
        files.extend(sorted(base_dir.rglob("*.py")))
    return files


def _extract_imported_modules(py_file: Path) -> set[str]:
    """Parse a Python file via AST and collect all imported module paths."""
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                modules.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            module_name = node.module or ""
            if module_name:
                modules.add(module_name)
                for alias in node.names:
                    modules.add(f"{module_name}.{alias.name}")
    return modules


def _has_prefix(modules: set[str], prefix: str) -> bool:
    """Return True if any module equals or starts with ``prefix.``."""
    return any(mod == prefix or mod.startswith(f"{prefix}.") for mod in modules)


def test_no_pydantic_v1_imports() -> None:
    """Forbid deprecated pydantic.v1 imports across src/, scripts/, and tests/."""
    for py_file in _iter_python_files():
        modules = _extract_imported_modules(py_file)
        assert not _has_prefix(modules, "pydantic.v1"), (
            f"Forbidden pydantic.v1 import found in {py_file}"
        )


def test_no_type_ignore_comments() -> None:
    """Forbid '# type: ignore' comments across src/, scripts/, and tests/."""
    for py_file in _iter_python_files():
        with py_file.open("rb") as handle:
            for token in tokenize.tokenize(handle.readline):
                if token.type == tokenize.COMMENT:
                    assert "type: ignore" not in token.string, (
                        f"Forbidden '# type: ignore' comment in {py_file}:{token.start[0]}"
                    )


def test_no_cloud_vendor_sdks_in_p1_s01() -> None:
    """Ensure Day-0 P1-S01 code does not import deferred cloud vendor SDKs."""
    for py_file in _iter_python_files():
        modules = _extract_imported_modules(py_file)
        for vendor in CLOUD_VENDOR_PREFIXES:
            assert not _has_prefix(modules, vendor), (
                f"Deferred cloud SDK {vendor!r} imported in {py_file}"
            )


def test_layer_dag_isolation_ast() -> None:
    """Enforce acyclic module dependency boundaries via static AST inspection."""
    src_root = REPO_ROOT / "src" / "samav"

    errors_mods = _extract_imported_modules(src_root / "errors.py")
    assert not _has_prefix(errors_mods, "samav")
    assert not _has_prefix(errors_mods, "pydantic")
    assert not _has_prefix(errors_mods, "hydra")

    for hydra_free_file in (
        src_root / "__init__.py",
        src_root / "config" / "schema.py",
        src_root / "config" / "__init__.py",
    ):
        mods = _extract_imported_modules(hydra_free_file)
        for forbidden in (
            "hydra",
            "omegaconf",
            "samav.config.loader",
            "samav.utils",
            "samav.smoke",
            "scripts",
            "tests",
        ):
            assert not _has_prefix(mods, forbidden), (
                f"{hydra_free_file} must not import {forbidden}"
            )

    for util_file in (src_root / "utils" / "seed.py", src_root / "utils" / "provenance.py"):
        mods = _extract_imported_modules(util_file)
        for forbidden in ("hydra", "samav.config.loader", "samav.smoke", "scripts", "tests"):
            assert not _has_prefix(mods, forbidden), f"{util_file} must not import {forbidden}"

    loader_mods = _extract_imported_modules(src_root / "config" / "loader.py")
    for forbidden in ("samav.utils", "samav.smoke", "scripts", "tests"):
        assert not _has_prefix(loader_mods, forbidden)

    for src_file in sorted(src_root.rglob("*.py")):
        mods = _extract_imported_modules(src_file)
        for forbidden in ("scripts", "smoke_check", "docker_verify", "tests"):
            assert not _has_prefix(mods, forbidden), f"{src_file} must not import {forbidden}"


def test_runtime_import_isolation_subprocesses() -> None:
    """Verify importing schema or utils never loads hydra transitively into sys.modules."""
    schema_probe = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, samav, samav.config.schema; "
                "assert 'hydra' not in sys.modules; "
                "assert 'omegaconf' not in sys.modules"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert schema_probe.returncode == 0, schema_probe.stderr

    utils_probe = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, samav.utils.seed, samav.utils.provenance; "
                "assert 'hydra' not in sys.modules"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert utils_probe.returncode == 0, utils_probe.stderr
