"""Offline AppTest UI tests for P1-S05 SAMAV Workbench Page 3 (03_leakage_audit.py)."""

from pathlib import Path

import pytest

from samav.audit.pipeline import AuditPipelineRequest, run_track_ab_audit_pipeline
from samav.config.loader import ConfigLoadRequest, load_config, resolve_default_config_dir
from samav.data.pipeline import DeapPipelineRequest, run_deap_pipeline
from samav.splits.pipeline import SplitsPipelineRequest, run_splits_pipeline

st_testing = pytest.importorskip("streamlit.testing.v1")

_REPO_ROOT = Path(__file__).resolve().parents[1]
_PAGE_PATH = _REPO_ROOT / "src" / "samav" / "ui" / "pages" / "03_leakage_audit.py"


def test_leakage_audit_page_renders_and_handles_button_and_scope_switch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Page 3 renders Track A/B verdicts, 4 KPIs, 2 Plotly charts, and resets on switch."""
    base_cfg = load_config(ConfigLoadRequest(config_dir=resolve_default_config_dir()))
    assert base_cfg.dataset is not None
    compact_ds = base_cfg.dataset.model_copy(
        update={
            "sample_rate_hz": 8,
            "expected_trials_per_subject": 40,
            "baseline_sec": 1,
            "trial_sec": 4,
            "window_sec": 2,
            "step_sec": 2,
            "expected_samples_per_trial": 40,
        }
    )
    data_dir = tmp_path / "data"
    isolated_cfg = base_cfg.model_copy(
        update={
            "dataset": compact_ds,
            "paths": base_cfg.paths.model_copy(update={"root_dir": tmp_path, "data_dir": data_dir}),
        }
    )
    run_deap_pipeline(
        DeapPipelineRequest(
            config=isolated_cfg,
            data_dir=data_dir,
            synthetic=True,
            subjects=4,
            skip_cloud=True,
            skip_dvc=True,
        )
    )
    run_splits_pipeline(
        SplitsPipelineRequest(
            config=isolated_cfg,
            dataset="deap",
            data_dir=data_dir,
            synthetic=True,
            k_folds_override=4,
            skip_cloud=True,
            skip_dvc=True,
        )
    )
    run_track_ab_audit_pipeline(
        AuditPipelineRequest(
            config=isolated_cfg,
            dataset="deap",
            data_dir=data_dir,
            synthetic=True,
            skip_cloud=True,
        )
    )

    monkeypatch.setattr("samav.config.loader.load_config", lambda _req: isolated_cfg)

    at = st_testing.AppTest.from_file(str(_PAGE_PATH), default_timeout=30)
    at.run()

    assert not at.exception
    assert len(at.error) == 1  # Track A blocked banner
    assert len(at.success) == 1  # Track B pass banner
    assert len(at.metric) == 4  # Valence dAcc, Valence dAUROC, Arousal dAcc, Arousal dAUROC
    assert len(at.get("plotly_chart")) == 2  # Valence & Arousal comparison charts

    # Click 1-click audit button and confirm success banner appears.
    run_btn = next(b for b in at.sidebar.button if b.key == "audit_run_btn")
    run_btn.click()
    at.run()
    assert not at.exception
    assert any("Audit completed" in item.value for item in at.success)

    # Switch scope to Real (no real data present) -> stale banner clears cleanly.
    scope_radio = next(r for r in at.sidebar.radio if r.key == "audit_scope")
    scope_radio.set_value("Real")
    at.run()
    assert not at.exception
    assert not any("Audit completed" in item.value for item in at.success)
    assert any("No valid `track_ab_report.json`" in item.value for item in at.info)
