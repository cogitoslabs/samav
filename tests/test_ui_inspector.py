"""Offline rendered UI tests for the P1-S03 DEAP Inspector Streamlit page."""

from pathlib import Path

import pytest

from samav.config.loader import ConfigLoadRequest, load_config
from samav.data.pipeline import DeapPipelineRequest, run_deap_pipeline

st_testing = pytest.importorskip("streamlit.testing.v1")

_REPO_ROOT = Path(__file__).resolve().parents[1]
_CONFIG_DIR = _REPO_ROOT / "configs"
_PAGE_PATH = _REPO_ROOT / "src" / "samav" / "ui" / "pages" / "01_deap_inspector.py"


def test_deap_inspector_renders_synthetic_dataset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base_cfg = load_config(ConfigLoadRequest(config_dir=_CONFIG_DIR))
    assert base_cfg.dataset is not None
    compact_ds = base_cfg.dataset.model_copy(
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
    cfg = base_cfg.model_copy(update={"dataset": compact_ds})
    data_dir = tmp_path / "data"
    run_deap_pipeline(
        DeapPipelineRequest(
            config=cfg,
            data_dir=data_dir,
            synthetic=True,
            subjects=2,
            skip_cloud=True,
            skip_dvc=True,
        )
    )

    isolated_cfg = cfg.model_copy(
        update={"paths": cfg.paths.model_copy(update={"root_dir": tmp_path, "data_dir": data_dir})}
    )
    monkeypatch.setattr("samav.config.loader.load_config", lambda _req: isolated_cfg)

    at = st_testing.AppTest.from_file(str(_PAGE_PATH), default_timeout=30)
    at.run()

    assert not at.exception
    metric_values = [m.value for m in at.metric]
    assert "2/2" in metric_values
    assert "16/16" in metric_values
    assert len(at.success) >= 1


def test_deap_inspector_uses_live_dvc_status_over_stale_audit_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    base_cfg = load_config(ConfigLoadRequest(config_dir=_CONFIG_DIR))
    assert base_cfg.dataset is not None
    compact_ds = base_cfg.dataset.model_copy(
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
    cfg = base_cfg.model_copy(update={"dataset": compact_ds})
    data_dir = tmp_path / "data"
    run_deap_pipeline(
        DeapPipelineRequest(
            config=cfg,
            data_dir=data_dir,
            synthetic=True,
            subjects=2,
            skip_cloud=True,
            skip_dvc=True,
        )
    )

    # Simulate stale audit_report.json written before `dvc commit`.
    report_path = data_dir / compact_ds.synthetic_processed_subdir / "audit_report.json"
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    payload["dvc_status"] = "modified"
    payload["warnings"] = ["dvc status reports modified outputs"]
    report_path.write_text(json.dumps(payload), encoding="utf-8")

    isolated_cfg = cfg.model_copy(
        update={"paths": cfg.paths.model_copy(update={"root_dir": tmp_path, "data_dir": data_dir})}
    )
    monkeypatch.setattr("samav.config.loader.load_config", lambda _req: isolated_cfg)
    monkeypatch.setattr(
        "samav.data.verifier.check_dvc_status",
        lambda _dir, *, timeout_seconds: ("synced", None),
    )

    at = st_testing.AppTest.from_file(str(_PAGE_PATH), default_timeout=30)
    at.run()

    assert not at.exception
    metric_values = [m.value for m in at.metric]
    assert "synced / skipped" in metric_values
    assert not at.warning
