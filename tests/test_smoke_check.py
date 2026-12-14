"""Offline end-to-end tests for samav.smoke and scripts/smoke_check.py CLI."""

import json
import os
from pathlib import Path

import pytest
import smoke_check
from pydantic import ValidationError

from samav.config.schema import MAX_CLI_OVERRIDES, MAX_OVERRIDE_LENGTH
from samav.smoke import SmokeCheckRequest, SmokeCheckResult, run_smoke_check

REPO_ROOT = Path(__file__).resolve().parents[1]
LIVE_CONFIG_DIR = REPO_ROOT / "configs"


def test_smoke_check_cli_text_and_json_outputs(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify deterministic text and JSON stdout schemas without writing outputs/."""
    out_dir = tmp_path / "outputs"
    monkeypatch.setenv("SAMAV_OUTPUT_DIR", str(out_dir))
    monkeypatch.setenv("SAMAV_GIT_SHA", "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678")

    exit_text = smoke_check.main(["experiment=smoke"])
    assert exit_text == 0
    text_lines = capsys.readouterr().out.strip().splitlines()
    assert len(text_lines) == 6
    assert text_lines[0] == "project_name=samav"
    assert text_lines[1] == "experiment_name=smoke"
    assert text_lines[2] == "seed=42"
    assert text_lines[3].startswith("config_hash=")
    assert len(text_lines[3].removeprefix("config_hash=")) == 64
    assert text_lines[4] == "git_sha=a1b2c3d4e5f60718293a4b5c6d7e8f9012345678"
    assert text_lines[5] == "dry_run=false"
    assert not out_dir.exists()

    exit_json = smoke_check.main(["--dry-run", "--format", "json", "seed=123", "experiment=smoke"])
    assert exit_json == 0
    raw_json = capsys.readouterr().out.strip()
    parsed = SmokeCheckResult.model_validate_json(raw_json)
    assert json.loads(raw_json)["seed"] == 123
    assert parsed.project_name == "samav"
    assert parsed.experiment_name == "smoke"
    assert parsed.dry_run is True
    assert not out_dir.exists()


def test_smoke_check_dry_run_preserves_rng_and_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Valid --dry-run does not mutate PYTHONHASHSEED."""
    monkeypatch.setenv("PYTHONHASHSEED", "987654")
    monkeypatch.setenv("SAMAV_GIT_SHA", "deadbeef")

    exit_code = smoke_check.main(["--dry-run", "seed=77"])
    assert exit_code == 0
    assert os.environ["PYTHONHASHSEED"] == "987654"


def test_smoke_check_validates_before_dry_run_branching(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Invalid overrides and configs fail with exit code 2 even when --dry-run is set."""
    for bad_args in (
        ["--dry-run", "seed=-1"],
        ["--dry-run", "hydra.run.dir=/tmp"],
        ["--dry-run", "project_name=${oc.env:PATH}"],
        ["--dry-run", "--config-dir", str(LIVE_CONFIG_DIR / "does_not_exist")],
        ["--unknown-flag"],
    ):
        code = smoke_check.main(bad_args)
        _ = capsys.readouterr()
        assert code == 2


def test_smoke_check_request_strict_tuple_and_bounds() -> None:
    """SmokeCheckRequest enforces tuple overrides and count/length bounds."""
    with pytest.raises(ValidationError):
        SmokeCheckRequest.model_validate(
            {
                "config_dir": LIVE_CONFIG_DIR,
                "overrides": ["seed=1"],
            }
        )

    too_many = tuple(f"seed={i}" for i in range(MAX_CLI_OVERRIDES + 1))
    with pytest.raises(ValidationError):
        SmokeCheckRequest(config_dir=LIVE_CONFIG_DIR, overrides=too_many)

    assert smoke_check.main(["seed=" + ("1" * MAX_OVERRIDE_LENGTH)]) == 2

    res = run_smoke_check(SmokeCheckRequest(config_dir=LIVE_CONFIG_DIR, dry_run=True))
    assert res.dry_run is True


def test_smoke_check_operational_error_returns_exit_code_1(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """ProvenanceError during smoke_check returns operational exit code 1."""
    monkeypatch.setenv("SAMAV_GIT_SHA", "not-a-valid-sha!")
    exit_code = smoke_check.main(["--dry-run"])
    err = capsys.readouterr().err
    assert exit_code == 1
    assert "Operational error" in err
