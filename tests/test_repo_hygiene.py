"""Repository hygiene tests verifying .gitignore, .dockerignore, and .env.example."""

import shutil
import subprocess
from pathlib import Path

import pytest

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
    "!data/.gitkeep",
    "*.pt",
    "*.onnx",
    "mlruns/",
    "outputs/",
    "multirun/",
    ".env",
    ".env.*",
    "!.env.example",
    "*.pem",
    "*.key",
    ".aws/",
}

REQUIRED_DOCKERIGNORE_PATTERNS = {
    ".git",
    "!.gitignore",
    ".venv",
    ".sdlc",
    ".specs",
    ".guidelines",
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
}


def _non_comment_lines(path: Path) -> set[str]:
    """Read non-empty, non-comment lines from an ignore file."""
    return {
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }


def test_gitignore_and_dockerignore_contain_required_guards() -> None:
    """Static hygiene check runnable inside slim containers without git installed."""
    gitignore_lines = _non_comment_lines(REPO_ROOT / ".gitignore")
    missing_git = REQUIRED_GITIGNORE_PATTERNS - gitignore_lines
    assert not missing_git, f"Missing .gitignore patterns: {sorted(missing_git)}"

    dockerignore_lines = _non_comment_lines(REPO_ROOT / ".dockerignore")
    missing_docker = REQUIRED_DOCKERIGNORE_PATTERNS - dockerignore_lines
    assert not missing_docker, f"Missing .dockerignore patterns: {sorted(missing_docker)}"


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
    }
    parsed: dict[str, str] = {}
    for raw_line in (REPO_ROOT / ".env.example").read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        key, sep, value = line.partition("=")
        assert sep == "="
        parsed[key.strip()] = value.strip()

    assert set(parsed.keys()) == set(safe_defaults.keys())
    for key, allowed in safe_defaults.items():
        assert parsed[key] in allowed, f"Unexpected non-placeholder value for {key}: {parsed[key]}"


def test_gitignore_sandbox_blocks_biosignals_artifacts_and_secrets(tmp_path: Path) -> None:
    """Initialize an isolated git sandbox and confirm dummy sensitive files are ignored."""
    if shutil.which("git") is None:
        pytest.skip("git CLI not available in current runtime environment")

    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    shutil.copy2(REPO_ROOT / ".gitignore", sandbox / ".gitignore")
    shutil.copy2(REPO_ROOT / ".env.example", sandbox / ".env.example")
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
        "model.pt",
        "model.onnx",
        ".env",
        "id.pem",
        "api.key",
        ".aws/credentials",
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
    assert reported == {".gitignore", ".env.example", "data/.gitkeep"}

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

    for tracked_template in (".env.example", "data/.gitkeep"):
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
