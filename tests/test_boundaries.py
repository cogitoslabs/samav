"""AST and subprocess runtime boundary tests enforcing SAMAV layer isolation."""

import ast
import importlib.util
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
ALLOWED_BOTO_FILE = (REPO_ROOT / "src" / "samav" / "cloud" / "aws_adapter.py").resolve()
ALLOWED_BOTO_TEST_FILES = frozenset(
    {
        (REPO_ROOT / "tests" / "test_deap_ingest.py").resolve(),
        (REPO_ROOT / "tests" / "test_dens_ingest.py").resolve(),
    }
)
ALLOWED_MLFLOW_FILE = (REPO_ROOT / "src" / "samav" / "tracking" / "_mlflow_adapter.py").resolve()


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


def test_cloud_vendor_sdks_isolated_to_cloud_adapter() -> None:
    """Ensure boto3/botocore are imported ONLY in aws_adapter.py (and moto test setup)."""
    for py_file in _iter_python_files():
        resolved = py_file.resolve()
        modules = _extract_imported_modules(py_file)
        for vendor in CLOUD_VENDOR_PREFIXES:
            if resolved == ALLOWED_BOTO_FILE and vendor in ("boto3", "botocore"):
                continue
            if resolved in ALLOWED_BOTO_TEST_FILES and vendor == "boto3":
                continue
            assert not _has_prefix(modules, vendor), (
                f"Cloud SDK {vendor!r} imported outside aws_adapter.py in {py_file}"
            )


def test_mlflow_sdk_isolated_to_tracking_adapter() -> None:
    """Ensure mlflow is imported ONLY in src/samav/tracking/_mlflow_adapter.py."""
    for py_file in _iter_python_files():
        if py_file.resolve() == ALLOWED_MLFLOW_FILE:
            continue
        modules = _extract_imported_modules(py_file)
        assert not _has_prefix(modules, "mlflow"), (
            f"MLflow SDK imported outside _mlflow_adapter.py in {py_file}"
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
        src_root / "cloud" / "ports.py",
        src_root / "cloud" / "__init__.py",
    ):
        mods = _extract_imported_modules(hydra_free_file)
        for forbidden in (
            "hydra",
            "omegaconf",
            "samav.config.loader",
            "samav.utils",
            "samav.smoke",
            "samav.cloud.aws_adapter",
            "scripts",
            "tests",
        ):
            assert not _has_prefix(mods, forbidden), (
                f"{hydra_free_file} must not import {forbidden}"
            )

    for util_file in (
        src_root / "utils" / "seed.py",
        src_root / "utils" / "provenance.py",
        src_root / "utils" / "locking.py",
    ):
        mods = _extract_imported_modules(util_file)
        for forbidden in (
            "hydra",
            "samav.config.loader",
            "samav.smoke",
            "boto3",
            "botocore",
            "mlflow",
            "streamlit",
            "plotly",
            "typer",
            "scripts",
            "tests",
        ):
            assert not _has_prefix(mods, forbidden), f"{util_file} must not import {forbidden}"

    tracking_client_mods = _extract_imported_modules(src_root / "tracking" / "mlflow_client.py")
    for forbidden in ("hydra", "samav.config.loader", "samav.smoke", "samav.cloud", "scripts"):
        assert not _has_prefix(tracking_client_mods, forbidden), (
            f"mlflow_client.py must not import {forbidden}"
        )

    loader_mods = _extract_imported_modules(src_root / "config" / "loader.py")
    for forbidden in ("samav.utils", "samav.smoke", "scripts", "tests"):
        assert not _has_prefix(loader_mods, forbidden)

    data_core_files = [
        src_root / "data" / "schemas.py",
        src_root / "data" / "base.py",
        src_root / "data" / "windowing.py",
        src_root / "data" / "labels.py",
        src_root / "data" / "concordance.py",
        src_root / "data" / "verifier.py",
        src_root / "data" / "adapters" / "deap.py",
        src_root / "data" / "adapters" / "deap_synthetic.py",
        src_root / "data" / "adapters" / "dens.py",
        src_root / "data" / "adapters" / "dens_synthetic.py",
    ]
    for data_file in data_core_files:
        mods = _extract_imported_modules(data_file)
        for forbidden in (
            "hydra",
            "omegaconf",
            "boto3",
            "botocore",
            "mlflow",
            "streamlit",
            "plotly",
            "typer",
            "scripts",
            "tests",
        ):
            assert not _has_prefix(mods, forbidden), f"{data_file} must not import {forbidden}"

    for non_ui_file in [
        *sorted((src_root / "data").rglob("*.py")),
        *sorted((src_root / "splits").rglob("*.py")),
        *sorted((src_root / "audit").rglob("*.py")),
        *sorted((src_root / "cli").rglob("*.py")),
    ]:
        mods = _extract_imported_modules(non_ui_file)
        for forbidden in ("streamlit", "plotly"):
            assert not _has_prefix(mods, forbidden), f"{non_ui_file} must not import {forbidden}"

    # Hard quarantine: leaky_split may only be imported by audit/pipeline.py.
    allowed_leaky_importer = (src_root / "audit" / "pipeline.py").resolve()
    for py_file in [
        *sorted(src_root.rglob("*.py")),
        *sorted((REPO_ROOT / "scripts").rglob("*.py")),
    ]:
        mods = _extract_imported_modules(py_file)
        if py_file.resolve() != allowed_leaky_importer:
            assert not _has_prefix(mods, "samav.audit.leaky_split"), (
                f"Quarantined samav.audit.leaky_split imported in {py_file}"
            )
    audit_init_text = (src_root / "audit" / "__init__.py").read_text(encoding="utf-8")
    assert "leaky_split" not in audit_init_text

    for splits_file_any in sorted((src_root / "splits").rglob("*.py")):
        mods = _extract_imported_modules(splits_file_any)
        assert not _has_prefix(mods, "samav.audit"), (
            f"{splits_file_any} must not import samav.audit"
        )

    audit_schemas_mods = _extract_imported_modules(src_root / "audit" / "schemas.py")
    for forbidden in (
        "numpy",
        "pyarrow",
        "sklearn",
        "hydra",
        "omegaconf",
        "mlflow",
        "streamlit",
        "plotly",
        "typer",
        "pandas",
    ):
        assert not _has_prefix(audit_schemas_mods, forbidden), (
            f"audit/schemas.py must not import {forbidden}"
        )

    for audit_file in (
        src_root / "audit" / "leaky_split.py",
        src_root / "audit" / "probe.py",
        src_root / "audit" / "pipeline.py",
    ):
        mods = _extract_imported_modules(audit_file)
        for forbidden in (
            "hydra",
            "omegaconf",
            "boto3",
            "botocore",
            "mlflow",
            "streamlit",
            "plotly",
            "typer",
            "pandas",
            "scripts",
            "tests",
        ):
            assert not _has_prefix(mods, forbidden), f"{audit_file} must not import {forbidden}"

    splits_core_files = [
        src_root / "splits" / "schemas.py",
        src_root / "splits" / "generator.py",
        src_root / "splits" / "verifier.py",
    ]
    for splits_file in splits_core_files:
        mods = _extract_imported_modules(splits_file)
        for forbidden in (
            "hydra",
            "omegaconf",
            "boto3",
            "botocore",
            "mlflow",
            "streamlit",
            "plotly",
            "typer",
            "pandas",
            "sklearn",
            "scripts",
            "tests",
        ):
            assert not _has_prefix(mods, forbidden), f"{splits_file} must not import {forbidden}"

    splits_pipeline_mods = _extract_imported_modules(src_root / "splits" / "pipeline.py")
    for forbidden in (
        "hydra",
        "omegaconf",
        "boto3",
        "botocore",
        "mlflow",
        "streamlit",
        "plotly",
        "typer",
        "pandas",
        "sklearn",
        "scripts",
        "tests",
    ):
        assert not _has_prefix(splits_pipeline_mods, forbidden), (
            f"splits/pipeline.py must not import {forbidden}"
        )

    for src_file in sorted(src_root.rglob("*.py")):
        if "ui" not in src_file.parts:
            mods = _extract_imported_modules(src_file)
            for forbidden in ("streamlit", "plotly"):
                assert not _has_prefix(mods, forbidden), f"{src_file} must not import {forbidden}"

    for schema_file in (
        src_root / "features" / "schemas.py",
        src_root / "baselines" / "schemas.py",
    ):
        mods = _extract_imported_modules(schema_file)
        for forbidden in (
            "numpy",
            "pyarrow",
            "pandas",
            "sklearn",
            "mne",
            "pyriemann",
            "neurokit2",
            "lightgbm",
            "hydra",
            "omegaconf",
            "mlflow",
            "streamlit",
            "plotly",
            "typer",
        ):
            assert not _has_prefix(mods, forbidden), f"{schema_file} must not import {forbidden}"

    for feat_file in sorted((src_root / "features").glob("*.py")):
        mods = _extract_imported_modules(feat_file)
        for forbidden in (
            "hydra",
            "omegaconf",
            "boto3",
            "botocore",
            "mlflow",
            "streamlit",
            "plotly",
            "typer",
            "samav.baselines",
            "samav.audit",
            "samav.splits",
            "scripts",
            "tests",
        ):
            assert not _has_prefix(mods, forbidden), f"{feat_file} must not import {forbidden}"

    for base_file in sorted((src_root / "baselines").glob("*.py")):
        mods = _extract_imported_modules(base_file)
        for forbidden in (
            "hydra",
            "omegaconf",
            "boto3",
            "botocore",
            "mlflow",
            "streamlit",
            "plotly",
            "typer",
            "samav.audit",
            "scripts",
            "tests",
        ):
            assert not _has_prefix(mods, forbidden), f"{base_file} must not import {forbidden}"

    compute_base_mods = _extract_imported_modules(src_root / "compute" / "base.py")
    for forbidden in (
        "torch",
        "pytorch_lightning",
        "lightning",
        "sky",
        "numpy",
        "pyarrow",
        "pandas",
        "sklearn",
        "hydra",
        "omegaconf",
        "boto3",
        "botocore",
        "mlflow",
        "streamlit",
        "plotly",
        "typer",
    ):
        assert not _has_prefix(compute_base_mods, forbidden), (
            f"compute/base.py must not import {forbidden}"
        )

    for compute_file in sorted((src_root / "compute").glob("*.py")):
        mods = _extract_imported_modules(compute_file)
        for forbidden in (
            "hydra",
            "omegaconf",
            "boto3",
            "botocore",
            "s3fs",
            "google.cloud",
            "azure",
            "mlflow",
            "sky",
            "streamlit",
            "plotly",
            "typer",
            "samav.audit",
            "scripts",
            "tests",
        ):
            assert not _has_prefix(mods, forbidden), f"{compute_file} must not import {forbidden}"

    emb_base_mods = _extract_imported_modules(src_root / "embeddings" / "base.py")
    for forbidden in (
        "torch",
        "braindecode",
        "huggingface_hub",
        "safetensors",
        "scipy",
        "pyarrow",
        "pandas",
        "sklearn",
        "hydra",
        "omegaconf",
        "boto3",
        "botocore",
        "mlflow",
        "streamlit",
        "plotly",
        "typer",
    ):
        assert not _has_prefix(emb_base_mods, forbidden), (
            f"embeddings/base.py must not import {forbidden}"
        )

    for emb_file in sorted((src_root / "embeddings").glob("*.py")):
        mods = _extract_imported_modules(emb_file)
        for forbidden in (
            "hydra",
            "omegaconf",
            "boto3",
            "botocore",
            "s3fs",
            "google.cloud",
            "azure",
            "mlflow",
            "streamlit",
            "plotly",
            "typer",
            "samav.splits",
            "samav.audit",
            "samav.baselines",
            "scripts",
            "tests",
        ):
            assert not _has_prefix(mods, forbidden), f"{emb_file} must not import {forbidden}"
        text = emb_file.read_text(encoding="utf-8")
        assert "trust_remote_code" not in text, (
            f"Forbidden trust_remote_code reference in {emb_file}"
        )
        assert "weights_only=False" not in text, (
            f"Forbidden weights_only=False reference in {emb_file}"
        )
        assert not _has_prefix(mods, "transformers"), f"{emb_file} must not import transformers"

    for torch_free_emb in (
        src_root / "embeddings" / "__init__.py",
        src_root / "embeddings" / "base.py",
        src_root / "embeddings" / "_shards.py",
        src_root / "embeddings" / "job_spec.py",
        src_root / "embeddings" / "eeg_mock.py",
        src_root / "embeddings" / "eeg_pipeline.py",
        src_root / "embeddings" / "ppg_mock.py",
        src_root / "embeddings" / "ppg_pipeline.py",
        src_root / "embeddings" / "eda_mock.py",
        src_root / "embeddings" / "eda_pipeline.py",
        src_root / "embeddings" / "verifier.py",
    ):
        mods = _extract_imported_modules(torch_free_emb)
        for forbidden in ("torch", "braindecode", "huggingface_hub", "safetensors", "scipy"):
            assert not _has_prefix(mods, forbidden), (
                f"{torch_free_emb} must remain torch-free (found {forbidden})"
            )

    # Verify lazy-import GPU adapters have zero top-level [gpu] imports.
    for lazy_file in (
        src_root / "embeddings" / "eda_edamame.py",
        src_root / "embeddings" / "_adapter_utils.py",
    ):
        tree = ast.parse(lazy_file.read_text(encoding="utf-8"), filename=str(lazy_file))
        for stmt in tree.body:
            top_mods: set[str] = set()
            if isinstance(stmt, ast.Import):
                top_mods.update(alias.name for alias in stmt.names)
            elif isinstance(stmt, ast.ImportFrom) and stmt.module:
                top_mods.add(stmt.module)
            for forbidden in (
                "torch",
                "scipy",
                "safetensors",
                "huggingface_hub",
                "samav.embeddings._edamame_backbone",
            ):
                assert not _has_prefix(top_mods, forbidden), (
                    f"{lazy_file} must lazy-import {forbidden} inside functions/methods"
                )

    norm_schemas_mods = _extract_imported_modules(src_root / "normalization" / "schemas.py")
    for forbidden in (
        "numpy",
        "pyarrow",
        "pandas",
        "sklearn",
        "torch",
        "scipy",
        "hydra",
        "omegaconf",
        "boto3",
        "botocore",
        "mlflow",
        "streamlit",
        "plotly",
        "typer",
    ):
        assert not _has_prefix(norm_schemas_mods, forbidden), (
            f"normalization/schemas.py must not import {forbidden}"
        )

    for norm_file in sorted((src_root / "normalization").glob("*.py")):
        mods = _extract_imported_modules(norm_file)
        for forbidden in (
            "torch",
            "pytorch_lightning",
            "lightning",
            "scipy",
            "braindecode",
            "huggingface_hub",
            "safetensors",
            "transformers",
            "mne",
            "pyriemann",
            "neurokit2",
            "lightgbm",
            "sklearn",
            "hydra",
            "omegaconf",
            "boto3",
            "botocore",
            "s3fs",
            "google.cloud",
            "azure",
            "mlflow",
            "streamlit",
            "plotly",
            "typer",
            "samav.audit",
            "samav.baselines",
            "scripts",
            "tests",
        ):
            assert not _has_prefix(mods, forbidden), f"{norm_file} must not import {forbidden}"

    teacher_schemas_mods = _extract_imported_modules(src_root / "teacher" / "schemas.py")
    for forbidden in (
        "numpy",
        "pyarrow",
        "pandas",
        "sklearn",
        "torch",
        "safetensors",
        "pytorch_lightning",
        "lightning",
        "hydra",
        "omegaconf",
        "boto3",
        "botocore",
        "mlflow",
        "streamlit",
        "plotly",
        "typer",
    ):
        assert not _has_prefix(teacher_schemas_mods, forbidden), (
            f"teacher/schemas.py must not import {forbidden}"
        )

    for teacher_file in sorted((src_root / "teacher").glob("*.py")):
        mods = _extract_imported_modules(teacher_file)
        for forbidden in (
            "pandas",
            "pytorch_lightning",
            "lightning",
            "hydra",
            "omegaconf",
            "boto3",
            "botocore",
            "s3fs",
            "google.cloud",
            "azure",
            "mlflow",
            "streamlit",
            "plotly",
            "typer",
            "samav.audit",
            "samav.baselines",
            "pickle",
            "_pickle",
            "dill",
            "cloudpickle",
            "joblib",
            "scripts",
            "tests",
        ):
            assert not _has_prefix(mods, forbidden), f"{teacher_file} must not import {forbidden}"
        text = teacher_file.read_text(encoding="utf-8")
        for forbidden_tok in ("torch.load", "torch.save", "weights_only=False"):
            assert forbidden_tok not in text, (
                f"Forbidden {forbidden_tok!r} reference in {teacher_file}"
            )

    for torch_free_teacher in (
        src_root / "teacher" / "__init__.py",
        src_root / "teacher" / "schemas.py",
        src_root / "teacher" / "_safetensors_io.py",
        src_root / "teacher" / "_metrics.py",
        src_root / "teacher" / "data_loader.py",
        src_root / "teacher" / "trainer_mock.py",
        src_root / "teacher" / "job_spec.py",
        src_root / "teacher" / "pipeline.py",
        src_root / "teacher" / "verifier.py",
        src_root / "cli" / "teacher.py",
    ):
        mods = _extract_imported_modules(torch_free_teacher)
        for forbidden in ("torch", "safetensors", "pytorch_lightning", "lightning"):
            assert not _has_prefix(mods, forbidden), (
                f"{torch_free_teacher} must remain torch-free (found {forbidden})"
            )

    eval_schemas_mods = _extract_imported_modules(src_root / "eval" / "schemas.py")
    for forbidden in (
        "numpy",
        "pyarrow",
        "pandas",
        "sklearn",
        "scipy",
        "torch",
        "safetensors",
        "hydra",
        "omegaconf",
        "boto3",
        "botocore",
        "mlflow",
        "streamlit",
        "plotly",
        "typer",
        "samav.teacher",
        "samav.baselines",
    ):
        assert not _has_prefix(eval_schemas_mods, forbidden), (
            f"eval/schemas.py must not import {forbidden}"
        )

    for eval_file in sorted((src_root / "eval").glob("*.py")):
        mods = _extract_imported_modules(eval_file)
        for forbidden in (
            "torch",
            "safetensors",
            "pytorch_lightning",
            "lightning",
            "pandas",
            "scipy",
            "sklearn",
            "mne",
            "pyriemann",
            "neurokit2",
            "lightgbm",
            "braindecode",
            "huggingface_hub",
            "transformers",
            "boto3",
            "botocore",
            "s3fs",
            "google.cloud",
            "azure",
            "mlflow",
            "streamlit",
            "plotly",
            "typer",
            "hydra",
            "omegaconf",
            "samav.teacher",
            "samav.features",
            "samav.baselines.trainer",
            "samav.baselines.pipeline",
            "samav.baselines.verifier",
            "samav.audit",
            "scripts",
            "tests",
        ):
            assert not _has_prefix(mods, forbidden), f"{eval_file} must not import {forbidden}"

    cli_eval_mods = _extract_imported_modules(src_root / "cli" / "eval.py")
    for forbidden in (
        "torch",
        "safetensors",
        "pytorch_lightning",
        "lightning",
        "pandas",
        "scipy",
        "sklearn",
        "boto3",
        "botocore",
        "mlflow",
        "streamlit",
        "plotly",
        "samav.teacher",
        "samav.baselines.trainer",
        "samav.baselines.pipeline",
        "samav.baselines.verifier",
    ):
        assert not _has_prefix(cli_eval_mods, forbidden), f"cli/eval.py must not import {forbidden}"

    for no_biosignal_file in (
        src_root / "data" / "adapters" / "dens_synthetic.py",
        src_root / "data" / "pipeline.py",
        src_root / "ui" / "dens_inspector_helpers.py",
        src_root / "ui" / "pages" / "12_dens_inspector.py",
    ):
        mods = _extract_imported_modules(no_biosignal_file)
        for forbidden in ("mne", "scipy", "torch"):
            assert not _has_prefix(mods, forbidden), (
                f"{no_biosignal_file} must not import {forbidden}"
            )

    dens_tree = ast.parse((src_root / "data" / "adapters" / "dens.py").read_text(encoding="utf-8"))
    for stmt in dens_tree.body:
        dens_top_mods: set[str] = set()
        if isinstance(stmt, ast.Import):
            dens_top_mods.update(alias.name for alias in stmt.names)
        elif isinstance(stmt, ast.ImportFrom) and stmt.module:
            dens_top_mods.add(stmt.module)
        for forbidden in ("mne", "scipy", "torch"):
            assert not _has_prefix(dens_top_mods, forbidden), (
                f"dens.py must lazy-import {forbidden} inside functions/methods"
            )

    # Quarantine audit_is_concordant strictly to data/, eval/concordance.py, and Page 1/12 UI.
    allowed_audit_dirs = ((src_root / "data").resolve(),)
    allowed_audit_files = (
        (src_root / "eval" / "concordance.py").resolve(),
        (src_root / "ui" / "pages" / "01_deap_inspector.py").resolve(),
        (src_root / "ui" / "dens_inspector_helpers.py").resolve(),
        (src_root / "ui" / "pages" / "12_dens_inspector.py").resolve(),
    )
    for py_file in sorted(src_root.rglob("*.py")):
        resolved = py_file.resolve()
        if resolved in allowed_audit_files or any(
            d in resolved.parents for d in allowed_audit_dirs
        ):
            continue
        with py_file.open("rb") as handle:
            for token in tokenize.tokenize(handle.readline):
                if token.type == tokenize.NAME and token.string == "audit_is_concordant":
                    raise AssertionError(
                        f"Forbidden audit_is_concordant identifier in {py_file}:{token.start[0]}"
                    )
                if token.type == tokenize.STRING and "audit_is_concordant" in token.string:
                    raise AssertionError(
                        "Forbidden audit_is_concordant string literal in "
                        f"{py_file}:{token.start[0]}"
                    )

    for ui_file in sorted((src_root / "ui").rglob("*.py")):
        mods = _extract_imported_modules(ui_file)
        for forbidden in (
            "samav.cli",
            "typer",
            "hydra",
            "omegaconf",
            "boto3",
            "botocore",
            "mlflow",
            "torch",
            "safetensors",
            "braindecode",
            "transformers",
        ):
            assert not _has_prefix(mods, forbidden), f"{ui_file} must not import {forbidden}"

    for src_file in sorted(src_root.rglob("*.py")):
        mods = _extract_imported_modules(src_file)
        for forbidden in (
            "scripts",
            "smoke_check",
            "docker_verify",
            "verify_tracking",
            "control_plane",
            "tests",
        ):
            assert not _has_prefix(mods, forbidden), f"{src_file} must not import {forbidden}"


def test_runtime_import_isolation_subprocesses() -> None:
    """Verify importing schema, utils, cloud ports, or tracking never loads heavy SDKs."""
    schema_probe = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, samav, samav.config.schema; "
                "assert 'hydra' not in sys.modules; "
                "assert 'omegaconf' not in sys.modules; "
                "assert 'boto3' not in sys.modules; "
                "assert 'mlflow' not in sys.modules"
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
                "assert 'hydra' not in sys.modules; "
                "assert 'boto3' not in sys.modules; "
                "assert 'mlflow' not in sys.modules"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert utils_probe.returncode == 0, utils_probe.stderr

    cloud_tracking_probe = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, samav.cloud, samav.cloud.ports, samav.tracking.mlflow_client; "
                "assert 'hydra' not in sys.modules; "
                "assert 'boto3' not in sys.modules; "
                "assert 'samav.cloud.aws_adapter' not in sys.modules; "
                "assert 'mlflow' not in sys.modules"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert cloud_tracking_probe.returncode == 0, cloud_tracking_probe.stderr

    data_core_probe = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, samav.data.schemas, samav.data.base, "
                "samav.data.windowing, samav.data.labels, samav.data.concordance; "
                "assert 'hydra' not in sys.modules; "
                "assert 'boto3' not in sys.modules; "
                "assert 'mlflow' not in sys.modules; "
                "assert 'streamlit' not in sys.modules; "
                "assert 'plotly' not in sys.modules"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert data_core_probe.returncode == 0, data_core_probe.stderr

    splits_core_probe = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, samav.splits.schemas, samav.splits.generator, "
                "samav.splits.verifier, samav.utils.locking; "
                "assert 'hydra' not in sys.modules; "
                "assert 'boto3' not in sys.modules; "
                "assert 'mlflow' not in sys.modules; "
                "assert 'streamlit' not in sys.modules; "
                "assert 'plotly' not in sys.modules; "
                "assert 'pandas' not in sys.modules; "
                "assert 'sklearn' not in sys.modules"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert splits_core_probe.returncode == 0, splits_core_probe.stderr

    audit_schemas_probe = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, samav.audit.schemas; "
                "assert 'hydra' not in sys.modules; "
                "assert 'boto3' not in sys.modules; "
                "assert 'mlflow' not in sys.modules; "
                "assert 'streamlit' not in sys.modules; "
                "assert 'plotly' not in sys.modules; "
                "assert 'pandas' not in sys.modules; "
                "assert 'sklearn' not in sys.modules"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert audit_schemas_probe.returncode == 0, audit_schemas_probe.stderr

    baselines_schemas_probe = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, samav.features.schemas, samav.baselines.schemas, samav.cli.main; "
                "assert 'mne' not in sys.modules; "
                "assert 'pyriemann' not in sys.modules; "
                "assert 'neurokit2' not in sys.modules; "
                "assert 'lightgbm' not in sys.modules; "
                "assert 'streamlit' not in sys.modules; "
                "assert 'plotly' not in sys.modules; "
                "assert 'boto3' not in sys.modules; "
                "assert 'mlflow' not in sys.modules"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert baselines_schemas_probe.returncode == 0, baselines_schemas_probe.stderr

    compute_schemas_probe = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, samav.compute.base, samav.compute.runtime, samav.cli.main; "
                "assert 'torch' not in sys.modules; "
                "assert 'sky' not in sys.modules; "
                "assert 'boto3' not in sys.modules; "
                "assert 'mlflow' not in sys.modules; "
                "assert 'streamlit' not in sys.modules; "
                "assert 'plotly' not in sys.modules"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert compute_schemas_probe.returncode == 0, compute_schemas_probe.stderr

    embeddings_probe = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, samav.embeddings.base, samav.embeddings._shards, "
                "samav.embeddings.job_spec, samav.embeddings.eeg_mock, "
                "samav.embeddings.eeg_pipeline, samav.embeddings.ppg_mock, "
                "samav.embeddings.ppg_pipeline, samav.embeddings.eda_mock, "
                "samav.embeddings.eda_pipeline, samav.embeddings.eda_edamame, "
                "samav.embeddings.verifier; "
                "assert 'torch' not in sys.modules; "
                "assert 'braindecode' not in sys.modules; "
                "assert 'huggingface_hub' not in sys.modules; "
                "assert 'safetensors' not in sys.modules; "
                "assert 'scipy' not in sys.modules; "
                "assert 'transformers' not in sys.modules; "
                "assert 'mlflow' not in sys.modules; "
                "assert 'boto3' not in sys.modules; "
                "assert 'streamlit' not in sys.modules; "
                "assert 'plotly' not in sys.modules"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert embeddings_probe.returncode == 0, embeddings_probe.stderr

    cli_embeddings_probe = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, samav.cli.embed; "
                "assert 'scipy' not in sys.modules; "
                "assert 'torch' not in sys.modules; "
                "assert 'braindecode' not in sys.modules; "
                "assert 'huggingface_hub' not in sys.modules; "
                "assert 'safetensors' not in sys.modules; "
                "assert 'transformers' not in sys.modules; "
                "assert 'mlflow' not in sys.modules; "
                "assert 'boto3' not in sys.modules; "
                "assert 'streamlit' not in sys.modules; "
                "assert 'plotly' not in sys.modules; "
                "import samav.cli.main; "
                "assert 'torch' not in sys.modules; "
                "assert 'braindecode' not in sys.modules; "
                "assert 'huggingface_hub' not in sys.modules; "
                "assert 'safetensors' not in sys.modules; "
                "assert 'transformers' not in sys.modules; "
                "assert 'mlflow' not in sys.modules; "
                "assert 'boto3' not in sys.modules; "
                "assert 'streamlit' not in sys.modules; "
                "assert 'plotly' not in sys.modules"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert cli_embeddings_probe.returncode == 0, cli_embeddings_probe.stderr

    norm_probe = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, samav.normalization.schemas, samav.normalization.centroid, "
                "samav.normalization.fold_scaler, samav.normalization.pipeline, "
                "samav.normalization.verifier, samav.cli.norm; "
                "assert 'torch' not in sys.modules; "
                "assert 'scipy' not in sys.modules; "
                "assert 'sklearn' not in sys.modules; "
                "assert 'mlflow' not in sys.modules; "
                "assert 'boto3' not in sys.modules; "
                "assert 'streamlit' not in sys.modules; "
                "assert 'plotly' not in sys.modules"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert norm_probe.returncode == 0, norm_probe.stderr

    teacher_probe = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, samav.teacher, samav.teacher.schemas, "
                "samav.teacher._safetensors_io, samav.teacher.data_loader, "
                "samav.teacher.trainer_mock, samav.teacher.job_spec, "
                "samav.teacher.pipeline, samav.teacher.verifier, samav.cli.teacher; "
                "assert 'torch' not in sys.modules; "
                "assert 'safetensors' not in sys.modules; "
                "assert 'pandas' not in sys.modules; "
                "assert 'mlflow' not in sys.modules; "
                "assert 'boto3' not in sys.modules; "
                "assert 'streamlit' not in sys.modules; "
                "assert 'plotly' not in sys.modules"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert teacher_probe.returncode == 0, teacher_probe.stderr

    eval_probe = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, samav.eval, samav.eval.schemas, samav.eval._metrics, "
                "samav.eval._safetensors_infer, samav.eval._transfer_io, "
                "samav.eval._transfer_verifier, samav.eval.transfer, "
                "samav.eval._identity_probe_io, samav.eval._identity_probe_verifier, "
                "samav.eval.identity_probe, "
                "samav.eval.bootstrap, samav.eval.concordance, samav.eval.pipeline, "
                "samav.eval.verifier, samav.cli.eval; "
                "assert 'scipy' not in sys.modules; "
                "assert 'sklearn' not in sys.modules; "
                "assert 'torch' not in sys.modules; "
                "assert 'safetensors' not in sys.modules; "
                "assert 'pandas' not in sys.modules; "
                "assert 'mlflow' not in sys.modules; "
                "assert 'boto3' not in sys.modules"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert eval_probe.returncode == 0, eval_probe.stderr

    has_plotly = importlib.util.find_spec("plotly") is not None
    if has_plotly:
        ui_eda_probe = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys, samav.ui.eda_helpers, samav.ui.transfer_helpers, "
                    "samav.ui.identity_probe_helpers; "
                    "assert 'torch' not in sys.modules; "
                    "assert 'safetensors' not in sys.modules; "
                    "assert 'huggingface_hub' not in sys.modules; "
                    "assert 'boto3' not in sys.modules; "
                    "assert 'mlflow' not in sys.modules"
                ),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert ui_eda_probe.returncode == 0, ui_eda_probe.stderr

    dens_imports = (
        "samav.data.adapters.dens, samav.data.adapters.dens_synthetic, samav.data.pipeline"
    )
    if has_plotly:
        dens_imports += ", samav.ui.dens_inspector_helpers"
    dens_probe = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                f"import sys, {dens_imports}; "
                "assert 'mne' not in sys.modules; "
                "assert 'scipy' not in sys.modules; "
                "assert 'torch' not in sys.modules; "
                "assert 'boto3' not in sys.modules; "
                "assert 'mlflow' not in sys.modules"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert dens_probe.returncode == 0, dens_probe.stderr


def test_identity_probe_files_and_boundaries() -> None:
    """Explicitly assert P1-S16 files exist and obey layer/streamlit isolation."""
    src_root = REPO_ROOT / "src" / "samav"
    id_io = src_root / "eval" / "_identity_probe_io.py"
    id_verifier = src_root / "eval" / "_identity_probe_verifier.py"
    id_engine = src_root / "eval" / "identity_probe.py"
    id_helpers = src_root / "ui" / "identity_probe_helpers.py"
    id_page = src_root / "ui" / "pages" / "14_identity_probe.py"
    for path in (id_io, id_verifier, id_engine, id_helpers, id_page):
        assert path.is_file(), f"Missing expected P1-S16 file: {path}"

    for engine_path in (id_io, id_verifier, id_engine):
        engine_mods = _extract_imported_modules(engine_path)
        for forbidden in (
            "torch",
            "safetensors",
            "scipy",
            "sklearn",
            "pandas",
            "mlflow",
            "boto3",
            "streamlit",
            "plotly",
            "typer",
            "hydra",
            "samav.teacher",
            "samav.normalization",
            "samav.embeddings",
        ):
            assert not _has_prefix(engine_mods, forbidden), (
                f"{engine_path.name} must not import {forbidden}"
            )

    helper_mods = _extract_imported_modules(id_helpers)
    for forbidden in ("streamlit", "torch", "safetensors", "typer", "hydra", "mlflow", "boto3"):
        assert not _has_prefix(helper_mods, forbidden), (
            f"identity_probe_helpers.py must not import {forbidden}"
        )

    page_mods = _extract_imported_modules(id_page)
    for forbidden in ("torch", "safetensors", "typer", "hydra", "mlflow", "boto3"):
        assert not _has_prefix(page_mods, forbidden), (
            f"14_identity_probe.py must not import {forbidden}"
        )


def test_gate1_files_and_boundaries() -> None:
    """Assert P1-S17 files exist and obey layer/mlflow/torch/streamlit isolation."""
    src_root = REPO_ROOT / "src" / "samav"
    g1_lineage = src_root / "eval" / "_gate1_lineage.py"
    g1_engine = src_root / "eval" / "gate1.py"
    g1_helpers = src_root / "ui" / "gate1_helpers.py"
    g1_page = src_root / "ui" / "pages" / "15_gate1_freeze.py"
    for path in (g1_lineage, g1_engine, g1_helpers, g1_page):
        assert path.is_file(), f"Missing expected P1-S17 file: {path}"

    for engine_path in (g1_lineage, g1_engine):
        engine_mods = _extract_imported_modules(engine_path)
        for forbidden in (
            "torch",
            "safetensors",
            "scipy",
            "sklearn",
            "pandas",
            "mlflow",
            "boto3",
            "streamlit",
            "plotly",
            "typer",
            "hydra",
            "omegaconf",
            "samav.teacher",
            "samav.normalization",
            "samav.embeddings",
        ):
            assert not _has_prefix(engine_mods, forbidden), (
                f"{engine_path.name} must not import {forbidden}"
            )

    helper_mods = _extract_imported_modules(g1_helpers)
    for forbidden in ("streamlit", "torch", "safetensors", "typer", "hydra", "mlflow", "boto3"):
        assert not _has_prefix(helper_mods, forbidden), (
            f"gate1_helpers.py must not import {forbidden}"
        )

    page_mods = _extract_imported_modules(g1_page)
    for forbidden in ("torch", "safetensors", "typer", "hydra", "mlflow", "boto3"):
        assert not _has_prefix(page_mods, forbidden), (
            f"15_gate1_freeze.py must not import {forbidden}"
        )

    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "import samav.eval.gate1; "
                "banned = ('torch', 'safetensors', 'scipy', 'sklearn', 'pandas', "
                "'mlflow', 'boto3', 'streamlit', 'plotly', 'hydra', 'typer'); "
                "hits = [m for m in banned if any("
                "k == m or k.startswith(m + '.') for k in sys.modules)]; "
                "assert not hits, f'Forbidden runtime imports loaded: {hits}'"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert probe.returncode == 0, probe.stderr

    ui_probe = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "import samav.ui.gate1_helpers; "
                "banned = ('streamlit', 'torch', 'safetensors', 'typer', "
                "'hydra', 'mlflow', 'boto3'); "
                "hits = [m for m in banned if any("
                "k == m or k.startswith(m + '.') for k in sys.modules)]; "
                "assert not hits, f'Forbidden UI helper imports loaded: {hits}'"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ui_probe.returncode == 0, ui_probe.stderr
