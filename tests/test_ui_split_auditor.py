"""Offline AppTest UI tests for P1-S04 SAMAV Workbench Page 2 (02_split_auditor.py)."""

from pathlib import Path

import pytest

from samav.config.loader import ConfigLoadRequest, load_config, resolve_default_config_dir
from samav.data.pipeline import DeapPipelineRequest, run_deap_pipeline
from samav.splits.pipeline import SplitsPipelineRequest, run_splits_pipeline

st_testing = pytest.importorskip("streamlit.testing.v1")

_REPO_ROOT = Path(__file__).resolve().parents[1]
_PAGE_PATH = _REPO_ROOT / "src" / "samav" / "ui" / "pages" / "02_split_auditor.py"


def test_split_auditor_renders_gates_charts_and_resets_banner_on_scope_switch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Split Auditor renders green PASS cards, Plotly charts, generate button, and reset."""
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

    monkeypatch.setattr("samav.config.loader.load_config", lambda _req: isolated_cfg)

    at = st_testing.AppTest.from_file(str(_PAGE_PATH), default_timeout=30)
    at.run()

    assert not at.exception
    assert any("Detected 4 subjects (< default k=5)" in item.value for item in at.info)
    success_texts = [item.value for item in at.success]
    assert len(success_texts) == 3
    assert all("PASS" in text for text in success_texts)
    assert len(at.get("plotly_chart")) == 2

    # Switch protocol to bi_disjoint and inspect fold 1.
    at.selectbox(key="splits_inspect_protocol").set_value("bi_disjoint").run()
    at.selectbox(key="splits_inspect_fold").set_value(1).run()
    assert not at.exception
    assert len(at.get("plotly_chart")) == 2

    # Trigger Generate & Verify Splits from the sidebar button.
    at.button(key="splits_generate_btn").click().run()
    assert not at.exception
    assert any("Generated and verified" in item.value for item in at.success)

    # Switching Scope from Synthetic to Real clears stale banner/error state.
    at.radio(key="splits_scope").set_value("Real").run()
    assert not at.exception
    assert not any("Generated and verified" in item.value for item in at.success)
    assert any("No split artifacts found" in item.value for item in at.info)
