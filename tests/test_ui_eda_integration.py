"""Offline helper unit tests and lightweight Streamlit AppTest checks for Page 11."""

from pathlib import Path

import pytest

pytest.importorskip("plotly")

from samav.eval.schemas import BootstrapComparisonResult
from samav.ui.eda_helpers import (
    check_eda_local_execution_policy,
    compute_marginal_eda_lift_kpis,
    format_eda_embed_cli_command,
    format_eda_eval_cli_command,
    format_eda_norm_cli_command,
    format_eda_teacher_cli_command,
    is_skip_cloud_locked,
    load_eda_audit_status,
)

PAGE_11 = (
    Path(__file__).resolve().parents[1] / "src" / "samav" / "ui" / "pages" / "11_eda_integration.py"
)


def test_eda_ui_helpers_policy_and_cli_formatters(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Validate local mock-only guard, remote end-to-end block, CLI formatters, and KPIs."""
    ok, msg = check_eda_local_execution_policy(
        step_scope="embed",
        eda_encoder="mock",
        dataset="deap",
        backend="local",
        synthetic=True,
    )
    assert ok and msg is None

    blocked, bmsg = check_eda_local_execution_policy(
        step_scope="embed",
        eda_encoder="edamame",
        dataset="deap",
        backend="local",
        synthetic=False,
        gpu_installed=False,
    )
    assert not blocked and bmsg is not None and "edamame" in bmsg

    rem_blocked, rmsg = check_eda_local_execution_policy(
        step_scope="end_to_end",
        eda_encoder="edamame",
        dataset="deap",
        backend="colab",
        synthetic=False,
    )
    assert not rem_blocked and rmsg is not None and "colab" in rmsg

    monkeypatch.setenv("SAMAV_SKIP_CLOUD", "1")
    assert is_skip_cloud_locked(False)
    monkeypatch.delenv("SAMAV_SKIP_CLOUD", raising=False)
    assert is_skip_cloud_locked(True)
    assert not is_skip_cloud_locked(False)

    assert "--encoder edamame" in format_eda_embed_cli_command(
        dataset="deap",
        encoder="edamame",
        backend="colab",
        synthetic=False,
    )
    assert "--eda-encoder mock" in format_eda_norm_cli_command(
        dataset="deap",
        eda_encoder="mock",
        synthetic=True,
    )
    assert "--mode full_multimodal" in format_eda_teacher_cli_command(
        dataset="deap",
        eeg_encoder="luna",
        ppg_encoder="normwear2",
        eda_encoder="edamame",
        trainer="torch",
        backend="colab",
        synthetic=False,
    )
    assert "--candidate-mode full_multimodal" in format_eda_eval_cli_command(
        dataset="deap",
        synthetic=True,
        n_bootstrap=200,
    )

    # Missing vs corrupt audit JSON distinction
    missing_status, missing_obj, missing_err = load_eda_audit_status(tmp_path / "missing")
    assert missing_status == "missing" and missing_obj is None and missing_err is None

    bad_dir = tmp_path / "corrupt"
    bad_dir.mkdir()
    (bad_dir / "embedding_audit.json").write_text("{not-json", encoding="utf-8")
    err_status, err_obj, err_msg = load_eda_audit_status(bad_dir)
    assert err_status == "error" and err_obj is None and err_msg is not None

    # Marginal EDA lift KPI extraction
    row = BootstrapComparisonResult(
        protocol="loso",
        checkpoint_type="vk",
        target="arousal",
        candidate_model="full_multimodal_teacher",
        reference_model="multimodal_teacher",
        metric="auroc",
        candidate_score=0.72,
        reference_score=0.68,
        delta_obs=0.04,
        ci_low=0.01,
        ci_high=0.07,
        p_value_one_sided=0.01,
        n_subjects=32,
        n_windows=5120,
        valid_replicates=200,
        passed=True,
    )
    kpis = compute_marginal_eda_lift_kpis((row,), protocol="loso")
    assert len(kpis) == 1
    assert kpis[0]["target"] == "arousal"
    assert abs(float(kpis[0]["delta_obs"]) - 0.04) < 1e-9


def test_page_11_apptest_empty_corrupt_and_populated(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Page 11 renders st.info on empty, st.error on corrupt, and metrics on populated."""
    st_testing = pytest.importorskip("streamlit.testing.v1")
    from samav.config.loader import ConfigLoadRequest, load_config, resolve_default_config_dir
    from samav.data.pipeline import DeapPipelineRequest, run_deap_pipeline
    from samav.embeddings.eda_pipeline import EdaEmbeddingRequest, run_eda_embedding_pipeline

    monkeypatch.chdir(Path(__file__).resolve().parents[1])

    # 1. Empty isolated workspace -> st.info callouts, zero exceptions.
    empty_data = tmp_path / "empty_data"
    monkeypatch.setenv("SAMAV_DATA_DIR", str(empty_data))
    at_empty = st_testing.AppTest.from_file(str(PAGE_11), default_timeout=20)
    at_empty.run()
    assert not at_empty.exception
    assert len(at_empty.info) >= 1
    assert len(at_empty.subheader) >= 2

    # 2. Corrupt audit JSON -> explicit st.error banner (never swallowed).
    corrupt_data = tmp_path / "corrupt_data"
    corrupt_emb = corrupt_data / "synthetic" / "embeddings" / "deap" / "eda" / "mock"
    corrupt_emb.mkdir(parents=True)
    (corrupt_emb / "embedding_audit.json").write_text("{corrupt", encoding="utf-8")
    monkeypatch.setenv("SAMAV_DATA_DIR", str(corrupt_data))
    at_err = st_testing.AppTest.from_file(str(PAGE_11), default_timeout=20)
    at_err.run()
    assert not at_err.exception
    assert len(at_err.error) >= 1

    # 3. Populated synthetic EDA embeddings -> KPI metrics and diagnostics render cleanly.
    pop_data = tmp_path / "pop_data"
    config_dir = resolve_default_config_dir()
    cfg_base = load_config(ConfigLoadRequest(config_dir=config_dir))
    run_deap_pipeline(
        DeapPipelineRequest(
            config=cfg_base,
            data_dir=pop_data,
            synthetic=True,
            subjects=4,
            skip_cloud=True,
            skip_dvc=True,
        )
    )
    cfg_eda = load_config(
        ConfigLoadRequest(config_dir=config_dir, overrides=("embeddings=eda_mock",))
    )
    run_eda_embedding_pipeline(
        EdaEmbeddingRequest(
            config=cfg_eda,
            synthetic=True,
            skip_cloud=True,
            skip_dvc=True,
            data_dir=pop_data,
        )
    )
    monkeypatch.setenv("SAMAV_DATA_DIR", str(pop_data))
    at_pop = st_testing.AppTest.from_file(str(PAGE_11), default_timeout=30)
    at_pop.run()
    assert not at_pop.exception
    assert len(at_pop.metric) >= 5
    metric_values = {m.label: m.value for m in at_pop.metric}
    assert metric_values.get("EDA embedding gate") == "PASS"

    # Switching Synthetic -> Real updates n_bootstrap without widget default conflict.
    assert at_pop.session_state["eda_int_n_bootstrap"] == 200
    at_pop.radio(key="eda_int_mode_radio").set_value("Real").run()
    assert not at_pop.exception
    assert at_pop.session_state["eda_int_n_bootstrap"] == 2000
