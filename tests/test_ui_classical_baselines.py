"""Offline Streamlit AppTest tests for Page 4 (04_classical_baselines.py)."""

import shutil
from pathlib import Path

import pytest

st_testing = pytest.importorskip("streamlit.testing.v1")
pytest.importorskip("lightgbm")
pytest.importorskip("mne")
pytest.importorskip("neurokit2")
pytest.importorskip("pyriemann")

PAGE_PATH = (
    Path(__file__).resolve().parents[1]
    / "src"
    / "samav"
    / "ui"
    / "pages"
    / "04_classical_baselines.py"
)


def test_ui_classical_baselines_renders_and_runs(
    synthetic_deap_classical_env: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Page 4 renders, executes synthetic baselines via button, and displays charts."""
    baselines_root = synthetic_deap_classical_env / "synthetic" / "baselines"
    if baselines_root.exists():
        shutil.rmtree(baselines_root)

    try:
        monkeypatch.setenv("SAMAV_DATA_DIR", synthetic_deap_classical_env.as_posix())
        # 27 baseline runs take ~136s isolated; allow headroom under full-suite load.
        at = st_testing.AppTest.from_file(str(PAGE_PATH), default_timeout=300)
        at.run()
        assert not at.exception
        assert any("No classical baseline artifacts found" in el.value for el in at.info)

        run_btn = next(b for b in at.button if b.key == "baselines_run_btn")
        run_btn.click().run()
        assert not at.exception
        assert len(at.dataframe) >= 1
        assert any("Completed 27 classical baseline runs" in el.value for el in at.success)

        # Switch scope to Real -> stale success banner is cleared cleanly
        scope_radio = next(r for r in at.radio if r.key == "baselines_scope")
        scope_radio.set_value("Real").run()
        assert not at.exception
        assert len(at.success) == 0
    finally:
        if baselines_root.exists():
            shutil.rmtree(baselines_root)
