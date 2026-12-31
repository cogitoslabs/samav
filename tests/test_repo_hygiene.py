"""Repository hygiene tests verifying .gitignore, .dockerignore, and .env.example."""

import shutil
import subprocess
from pathlib import Path, PurePosixPath

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]

REQUIRED_GITIGNORE_PATTERNS = {
    "*.bdf",
    "*.edf",
    "*.dat",
    "*.mat",
    "*.npz",
    "*.parquet",
    "*.pkl",
    "data/*.csv",
    "data/**/*.csv",
    "data/raw/",
    "data/processed/",
    "data/splits/",
    "data/audits/",
    "data/features/",
    "data/baselines/",
    "data/compute/",
    "data/embeddings/",
    "data/normalized/",
    "data/teacher/",
    "data/eval/",
    "data/registry/",
    "data/synthetic/",
    "*.npy",
    "*.zip",
    "!data/.gitkeep",
    "!data/**/*.dvc",
    "*.pt",
    "*.onnx",
    "*.safetensors",
    "mlruns/",
    "outputs/",
    "multirun/",
    ".env",
    ".env.*",
    "!.env.example",
    "!infra/control-plane/.env.example",
    "infra/control-plane/.env",
    "*.pem",
    "*.key",
    ".aws/",
    "*.tfstate",
    "*.tfstate.*",
    ".terraform/",
    ".dvc/config.local",
    ".dvc/tmp/",
    ".dvc/cache/",
}

REQUIRED_DOCKERIGNORE_PATTERNS = {
    ".git",
    "!.gitignore",
    ".venv",
    ".sdlc",
    ".specs",
    ".guidelines",
    "infra/",
    ".dvc/cache",
    ".dvc/tmp",
    "*.tfstate",
    "*.tfstate.*",
    ".terraform",
    ".env",
    "!.env.example",
    "*.pem",
    "*.key",
    ".aws",
    "data/*",
    "!data/.gitkeep",
    "*.bdf",
    "*.edf",
    "*.dat",
    "*.mat",
    "*.npz",
    "*.parquet",
    "*.pkl",
    "*.pt",
    "*.onnx",
    "*.safetensors",
}


def _non_comment_lines(path: Path) -> set[str]:
    """Read non-empty, non-comment lines from an ignore file."""
    return {
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }


def _parse_env_file(path: Path) -> dict[str, str]:
    """Parse key=value pairs from a dotenv template file."""
    parsed: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        key, sep, value = line.partition("=")
        assert sep == "=", f"Malformed dotenv line in {path}: {raw_line!r}"
        parsed[key.strip()] = value.strip()
    return parsed


def test_gitignore_and_dockerignore_contain_required_guards() -> None:
    """Static hygiene check runnable inside slim containers without git installed."""
    gitignore_lines = _non_comment_lines(REPO_ROOT / ".gitignore")
    missing_git = REQUIRED_GITIGNORE_PATTERNS - gitignore_lines
    assert not missing_git, f"Missing .gitignore patterns: {sorted(missing_git)}"

    dockerignore_lines = _non_comment_lines(REPO_ROOT / ".dockerignore")
    missing_docker = REQUIRED_DOCKERIGNORE_PATTERNS - dockerignore_lines
    assert not missing_docker, f"Missing .dockerignore patterns: {sorted(missing_docker)}"

    dvc_doc = yaml.safe_load((REPO_ROOT / "dvc.yaml").read_text(encoding="utf-8"))
    out_paths: list[PurePosixPath] = []
    for stage_name, stage in dvc_doc.get("stages", {}).items():
        cmd = str(stage.get("cmd", ""))
        assert "--skip-cloud" in cmd, f"DVC stage {stage_name} missing --skip-cloud"
        if stage_name != "canonicalize_deap":
            assert "--skip-dvc" in cmd, f"DVC stage {stage_name} missing --skip-dvc"
        for raw_out in stage.get("outs", ()):
            out_path = PurePosixPath(str(raw_out).rstrip("/"))
            if len(out_path.parts) >= 2 and out_path.parts[0] == "data":
                assert f"data/{out_path.parts[1]}/" in gitignore_lines, (
                    f"DVC output root data/{out_path.parts[1]}/ missing from .gitignore"
                )
            for prev in out_paths:
                assert (
                    out_path != prev
                    and prev not in out_path.parents
                    and out_path not in prev.parents
                ), f"Overlapping DVC outs: {prev} vs {out_path}"
            out_paths.append(out_path)


def test_env_example_contains_no_real_secrets() -> None:
    """Verify .env.example defines only safe non-secret defaults or empty placeholders."""
    safe_defaults = {
        "SAMAV_PROJECT_NAME": {"samav"},
        "SAMAV_SEED": {"42"},
        "SAMAV_LOG_LEVEL": {"INFO"},
        "SAMAV_ROOT_DIR": {"."},
        "SAMAV_DATA_DIR": {"./data"},
        "SAMAV_OUTPUT_DIR": {"./outputs"},
        "SAMAV_GIT_SHA": {""},
        "SAMAV_ENV": {"dev"},
        "SAMAV_MLFLOW_TRACKING_URI": {"http://127.0.0.1:5000"},
        "SAMAV_MLFLOW_EXPERIMENT": {"samav-phase1"},
        "SAMAV_MODEL_ALIAS": {"candidate"},
        "SAMAV_MLFLOW_TIMEOUT_SEC": {"30"},
        "DEAP_USER": {""},
        "DEAP_PASS": {""},
        "SAMAV_RAW_S3_BUCKET": {""},
        "SAMAV_RAW_KMS_KEY_ARN": {""},
        "SAMAV_AWS_REGION": {"us-east-1"},
    }
    parsed = _parse_env_file(REPO_ROOT / ".env.example")
    assert set(parsed.keys()) == set(safe_defaults.keys())
    for key, allowed in safe_defaults.items():
        assert parsed[key] in allowed, f"Unexpected non-placeholder value for {key}: {parsed[key]}"


def test_control_plane_env_example_contains_no_real_secrets() -> None:
    """Verify infra/control-plane/.env.example contains zero secrets when infra/ exists."""
    infra_dir = REPO_ROOT / "infra"
    if not infra_dir.is_dir():
        pytest.skip("infra/ directory omitted in slim container builds")

    safe_defaults = {
        "POSTGRES_DB": {"mlflow"},
        "POSTGRES_USER": {"mlflow"},
        "POSTGRES_PASSWORD": {""},
        "MLFLOW_PORT": {"5000"},
        "MLOPS_S3_BUCKET": {""},
        "KMS_KEY_ARN": {""},
        "AWS_REGION": {"us-east-1"},
    }
    parsed = _parse_env_file(infra_dir / "control-plane" / ".env.example")
    assert set(parsed.keys()) == set(safe_defaults.keys())
    for key, allowed in safe_defaults.items():
        assert parsed[key] in allowed, f"Unexpected value in control-plane .env.example: {key}"


def test_gitignore_sandbox_blocks_biosignals_artifacts_and_secrets(tmp_path: Path) -> None:
    """Initialize an isolated git sandbox and confirm dummy sensitive files are ignored."""
    if shutil.which("git") is None:
        pytest.skip("git CLI not available in current runtime environment")

    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    shutil.copy2(REPO_ROOT / ".gitignore", sandbox / ".gitignore")
    shutil.copy2(REPO_ROOT / ".env.example", sandbox / ".env.example")
    (sandbox / "infra" / "control-plane").mkdir(parents=True)
    (sandbox / "infra" / "control-plane" / ".env.example").write_text(
        "POSTGRES_PASSWORD=\n",
        encoding="utf-8",
    )
    (sandbox / "data" / "sub").mkdir(parents=True)
    (sandbox / "data" / ".gitkeep").write_text("", encoding="utf-8")
    (sandbox / ".aws").mkdir()

    dummy_ignored_paths = [
        "subject01.bdf",
        "trial.edf",
        "s01.dat",
        "eeg.mat",
        "features.npz",
        "data/canonical.parquet",
        "cache.pkl",
        "data/sub/trial.csv",
        "data/raw/deap/s01.dat",
        "data/processed/deap/manifest.parquet",
        "data/splits/deap/bi_disjoint.parquet",
        "data/compute/gpu_smoke_report.json",
        "data/embeddings/deap/eeg/luna/embedding_audit.json",
        "data/normalized/deap/eeg/luna/normalization_audit.json",
        "data/teacher/deap/multimodal/teacher_audit.json",
        "data/eval/deap/multimodal/eval_audit.json",
        "data/registry/teacher_champion/champion_manifest.json",
        "data/synthetic/processed/deap/manifest.parquet",
        "data_preprocessed_python.zip",
        "model.pt",
        "model.onnx",
        "best_val.safetensors",
        ".env",
        "infra/control-plane/.env",
        "id.pem",
        "api.key",
        ".aws/credentials",
        "infra/envs/dev/terraform.tfstate",
        "infra/envs/dev/terraform.tfstate.backup",
        "infra/envs/dev/.terraform/provider",
        ".dvc/config.local",
        ".dvc/tmp/lock",
        ".dvc/cache/ab/1234",
    ]
    for rel_path in dummy_ignored_paths:
        target = sandbox / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("dummy\n", encoding="utf-8")

    subprocess.run(["git", "init"], cwd=sandbox, check=True, capture_output=True)

    status = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=all"],
        cwd=sandbox,
        check=True,
        capture_output=True,
        text=True,
    )
    reported = {line[3:].strip() for line in status.stdout.splitlines() if line.strip()}
    assert reported == {
        ".gitignore",
        ".env.example",
        "data/.gitkeep",
        "infra/control-plane/.env.example",
    }

    for rel_path in dummy_ignored_paths:
        ignored_check = subprocess.run(
            ["git", "check-ignore", "-v", rel_path],
            cwd=sandbox,
            check=False,
            capture_output=True,
            text=True,
        )
        assert ignored_check.returncode == 0, f"Expected {rel_path} to be gitignored"
        rule_part = ignored_check.stdout.strip().split("\t", maxsplit=1)[0].split(":", 2)[-1]
        assert not rule_part.startswith("!"), f"Expected {rel_path} to be ignored, got {rule_part}"

    for tracked_template in (
        ".env.example",
        "data/.gitkeep",
        "infra/control-plane/.env.example",
    ):
        kept_check = subprocess.run(
            ["git", "check-ignore", "-v", tracked_template],
            cwd=sandbox,
            check=False,
            capture_output=True,
            text=True,
        )
        if kept_check.returncode == 0:
            rule_part = kept_check.stdout.strip().split("\t", maxsplit=1)[0].split(":", 2)[-1]
            assert rule_part.startswith("!"), (
                f"Template {tracked_template} must NOT be gitignored: {kept_check.stdout}"
            )
