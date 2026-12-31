"""UI helper and Streamlit AppTest tests for Page 15 (Gate 1 Freeze, P1-S17)."""

import importlib.util
from pathlib import Path

import pytest

_HAS_UI = importlib.util.find_spec("streamlit") is not None
pytestmark = pytest.mark.skipif(not _HAS_UI, reason="streamlit not installed")

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "configs"
PAGE_PATH = REPO_ROOT / "src" / "samav" / "ui" / "pages" / "15_gate1_freeze.py"


def test_gate1_helpers_states(tmp_path: Path) -> None:
    from test_gate1_freeze import _make_phase1_stack

    from samav.config.loader import ConfigLoadRequest, load_config
    from samav.eval.gate1 import Gate1PipelineRequest, run_gate1_pipeline
    from samav.ui.gate1_helpers import (
        cache_tokens_for_gate1,
        format_gate1_cli_command,
        load_gate1_artifacts,
        probe_upstream_readiness,
    )

    cfg = load_config(ConfigLoadRequest(config_dir=CONFIG_DIR, overrides=("eval=gate1",)))
    paths = _make_phase1_stack(tmp_path, cfg=cfg, synthetic=True, include_full_mm=False)

    assert "samav eval gate1" in format_gate1_cli_command(synthetic=True)
    assert len(cache_tokens_for_gate1(paths)) == 8
    readiness = probe_upstream_readiness(paths)
    assert len(readiness) == 6

    state_missing, rep_m, man_m, err_m = load_gate1_artifacts(
        paths.registry_dir, expected_is_synthetic=True
    )
    assert (state_missing, rep_m, man_m, err_m) == ("missing", None, None, None)

    run_gate1_pipeline(
        Gate1PipelineRequest(
            config=cfg,
            synthetic=True,
            skip_cloud=True,
            skip_dvc=True,
            deap_data_dir=paths.deap_data_dir,
            dens_data_dir=paths.dens_data_dir,
            transfer_dir=paths.transfer_dir,
            registry_dir=paths.registry_dir,
        )
    )
    state_ok, rep_ok, man_ok, err_ok = load_gate1_artifacts(
        paths.registry_dir, expected_is_synthetic=True
    )
    assert state_ok == "ok"
    assert rep_ok is not None and man_ok is not None and err_ok is None

    # Corrupt report triggers error state.
    paths.report_path.write_text("{corrupt", encoding="utf-8")
    state_err, _, _, err_msg = load_gate1_artifacts(paths.registry_dir, expected_is_synthetic=True)
    assert state_err == "error"
    assert err_msg is not None


def test_page15_apptest_missing_ok_error_and_context_switch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from streamlit.testing.v1 import AppTest

    from samav.config.loader import ConfigLoadRequest, load_config
    from samav.eval.gate1 import Gate1PipelineRequest, run_gate1_pipeline
    from samav.ui import eeg_embeddings_helpers

    monkeypatch.setenv("SAMAV_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(
        eeg_embeddings_helpers,
        "resolve_ui_repo_root",
        lambda _page_file: tmp_path,
    )

    # 1. Missing state
    at = AppTest.from_file(str(PAGE_PATH), default_timeout=15)
    at.run()
    assert not at.exception
    assert any("No Gate 1 freeze bundle" in i.value for i in at.info)

    # 2. Context switch clears stale banner/error
    at.session_state["g1_last_error"] = "stale error"
    at.session_state["g1_last_banner"] = "stale banner"
    at.selectbox(key="g1_candidate_mode").select("multimodal").run()
    assert not at.exception
    assert at.session_state["g1_last_error"] is None
    assert at.session_state["g1_last_banner"] is None

    # 3. Populated diagnostic_only synthetic state
    from test_gate1_freeze import _make_phase1_stack

    cfg = load_config(ConfigLoadRequest(config_dir=CONFIG_DIR, overrides=("eval=gate1",)))
    stack = _make_phase1_stack(tmp_path / "stack", cfg=cfg, synthetic=True, include_full_mm=False)
    live_reg = tmp_path / "synthetic" / "registry" / "teacher_champion"
    run_gate1_pipeline(
        Gate1PipelineRequest(
            config=cfg,
            synthetic=True,
            skip_cloud=True,
            skip_dvc=True,
            deap_data_dir=stack.deap_data_dir,
            dens_data_dir=stack.dens_data_dir,
            transfer_dir=stack.transfer_dir,
            registry_dir=live_reg,
        )
    )
    at_ok = AppTest.from_file(str(PAGE_PATH), default_timeout=15)
    at_ok.run()
    assert not at_ok.exception
    assert any("DIAGNOSTIC ONLY" in w.value for w in at_ok.warning)
    assert at_ok.checkbox(key="g1_promote_champion").disabled is True
    assert any(m.label == "MLflow @champion" and m.value == "not registered" for m in at_ok.metric)

    # 4. Real @champion state renders green banner, alias metric, and 0-EDA caveat
    from test_gate1_freeze import _FakeGate1Backend

    real_stack = _make_phase1_stack(
        tmp_path / "real_stack", cfg=cfg, synthetic=False, trainer="torch", include_full_mm=True
    )
    real_reg = tmp_path / "registry" / "teacher_champion"
    run_gate1_pipeline(
        Gate1PipelineRequest(
            config=cfg,
            freeze=True,
            synthetic=False,
            skip_cloud=False,
            skip_dvc=True,
            deap_data_dir=real_stack.deap_data_dir,
            dens_data_dir=real_stack.dens_data_dir,
            transfer_dir=real_stack.transfer_dir,
            registry_dir=real_reg,
        ),
        tracking_backend=_FakeGate1Backend(),
    )
    at_champ = AppTest.from_file(str(PAGE_PATH), default_timeout=15)
    at_champ.session_state["g1_synthetic"] = False
    at_champ.run()
    assert not at_champ.exception
    assert any(
        "GATE 1 PASSED" in s.value and "@CHAMPION FROZEN" in s.value for s in at_champ.success
    )
    assert any(m.label == "MLflow @champion" and m.value == "v1 @champion" for m in at_champ.metric)
    assert at_champ.checkbox(key="g1_promote_champion").disabled is True  # skip_cloud defaults True

    # 5. Corrupt report shows st.error
    (live_reg / "gate1_report.json").write_text("{bad", encoding="utf-8")
    at_err = AppTest.from_file(str(PAGE_PATH), default_timeout=15)
    at_err.run()
    assert not at_err.exception
    assert any("Corrupt or invalid" in e.value for e in at_err.error)
