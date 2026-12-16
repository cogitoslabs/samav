"""End-to-end offline tests for the unified `samav` Typer CLI."""

import importlib.util
import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from samav.cli.main import app
from samav.config.loader import ConfigLoadRequest, load_config
from samav.config.schema import SamavConfig

runner = CliRunner()


def _compact_load_config(req: ConfigLoadRequest) -> SamavConfig:
    cfg = load_config(req)
    assert cfg.dataset is not None
    compact_ds = cfg.dataset.model_copy(
        update={
            "sample_rate_hz": 8,
            "expected_trials_per_subject": 4,
            "baseline_sec": 1,
            "trial_sec": 4,
            "window_sec": 2,
            "step_sec": 2,
            "expected_samples_per_trial": 40,
        }
    )
    return cfg.model_copy(update={"dataset": compact_ds})


def test_cli_synthetic_run_and_verify_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("samav.cli.main.load_config", _compact_load_config)
    data_dir = tmp_path / "data"
    run_res = runner.invoke(
        app,
        [
            "data",
            "run",
            "deap",
            "--synthetic",
            "--subjects",
            "4",
            "--skip-cloud",
            "--skip-dvc",
            "--data-dir",
            str(data_dir),
        ],
    )
    assert run_res.exit_code == 0, run_res.output
    assert "PASS" in run_res.output

    verify_res = runner.invoke(
        app,
        [
            "data",
            "verify",
            "deap",
            "--synthetic",
            "--skip-dvc",
            "--format",
            "json",
            "--data-dir",
            str(data_dir),
        ],
    )
    assert verify_res.exit_code == 0, verify_res.output
    payload = json.loads(verify_res.output)
    assert payload["passed"] is True
    assert payload["actual_subjects"] == 4
    assert payload["actual_windows"] == 32


def test_cli_verify_fails_on_corrupted_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("samav.cli.main.load_config", _compact_load_config)
    data_dir = tmp_path / "data"
    run_res = runner.invoke(
        app,
        [
            "data",
            "run",
            "deap",
            "--synthetic",
            "--subjects",
            "2",
            "--skip-cloud",
            "--skip-dvc",
            "--data-dir",
            str(data_dir),
        ],
    )
    assert run_res.exit_code == 0, run_res.output

    manifest_path = data_dir / "synthetic" / "processed" / "deap" / "manifest.parquet"
    manifest_path.write_bytes(b"corrupt")

    verify_res = runner.invoke(
        app,
        [
            "data",
            "verify",
            "deap",
            "--synthetic",
            "--skip-dvc",
            "--data-dir",
            str(data_dir),
        ],
    )
    assert verify_res.exit_code == 1


def test_cli_ui_missing_streamlit_message(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(importlib.util, "find_spec", lambda _name: None)
    res = runner.invoke(app, ["ui"])
    assert res.exit_code == 1
    assert "uv sync --group ui" in res.output
