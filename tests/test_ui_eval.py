"""Offline helper and Streamlit AppTest suite for Workbench Page 10 (10_gate1_evaluation.py)."""

from pathlib import Path

import pytest

pytest.importorskip("plotly")

from samav.eval.schemas import (
    EVAL_AUDIT_FILENAME,
    BootstrapComparisonResult,
    ConcordanceAuditResult,
    EvalAuditReport,
    Gate1CheckSummary,
)
from samav.ui.eval_helpers import (
    build_bootstrap_forest_figure,
    build_concordance_bar_figure,
    cache_tokens_for_eval,
    compute_scorecard_kpis,
    format_eval_cli_command,
    load_eval_artifacts,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
PAGE_PATH = REPO_ROOT / "src" / "samav" / "ui" / "pages" / "10_gate1_evaluation.py"


def _sample_report() -> EvalAuditReport:
    digest = "a" * 64
    return EvalAuditReport(
        dataset="deap",
        candidate_mode="multimodal",
        candidate_model="multimodal_teacher",
        reference_teacher_modes=("eeg_only",),
        reference_classical_model="multimodal_classical",
        is_synthetic=True,
        n_subjects=4,
        n_windows=640,
        n_bootstrap=200,
        ci_level=0.95,
        primary_metric="auroc",
        bootstrap_gating_targets=("valence", "arousal"),
        gating_checkpoints=("vk", "final"),
        concordance_enabled=True,
        concordance_metric="balanced_accuracy",
        concordance_min_delta=0.05,
        concordance_gating_targets=("valence", "arousal"),
        concordance_aggregation="target_mean",
        concordance_require_ci_low_positive=False,
        seed=42,
        generated_at_utc="2026-12-29T00:00:00+00:00",
        git_sha="0123456789abcdef",
        config_hash=digest,
        eval_config_hash=digest,
        manifest_sha256=digest,
        split_sha256_by_protocol={"loso": digest, "lso": digest, "bi_disjoint": digest},
        candidate_oof_sha256=digest,
        candidate_teacher_audit_sha256=digest,
        reference_teacher_oof_sha256_by_mode={"eeg_only": digest},
        reference_teacher_audit_sha256_by_mode={"eeg_only": digest},
        reference_classical_oof_sha256=digest,
        reference_classical_summary_sha256=digest,
        bootstrap_parquet_sha256=digest,
        concordance_parquet_sha256=digest,
        bootstrap_row_count=2,
        concordance_row_count=2,
        gate1_summary=Gate1CheckSummary(
            bootstrap_checks_passed=2,
            bootstrap_checks_total=2,
            concordance_checks_passed=1,
            concordance_checks_total=1,
            min_bootstrap_ci_low=0.02,
            min_concordance_delta=0.08,
        ),
        gate1_bootstrap_passed=True,
        gate1_concordance_passed=True,
        gate1_overall_passed=True,
        elapsed_sec=0.5,
        dvc_status="skipped",
        passed=True,
    )


def test_eval_helpers_figures_tokens_and_cli_formatting(tmp_path: Path) -> None:
    """Verify CLI command formatting, cache tokens, missing vs corrupt loader, and Plotly figs."""
    cmd = format_eval_cli_command(
        dataset="deap",
        candidate_mode="multimodal",
        synthetic=True,
        n_bootstrap=200,
        skip_cloud=True,
    )
    assert "uv run samav eval run deap" in cmd
    assert "--synthetic" in cmd
    assert "--skip-cloud" in cmd
    assert "eval.n_bootstrap=200" in cmd

    missing_dir = tmp_path / "missing"
    status, rep, boots, concs, err = load_eval_artifacts(missing_dir)
    assert status == "missing" and rep is None and boots == () and concs == () and err is None

    corrupt_dir = tmp_path / "corrupt"
    corrupt_dir.mkdir()
    (corrupt_dir / EVAL_AUDIT_FILENAME).write_text("{not valid json", encoding="utf-8")
    c_status, _, _, _, c_err = load_eval_artifacts(corrupt_dir)
    assert c_status == "error" and c_err is not None

    tokens = cache_tokens_for_eval(
        eval_dir=missing_dir,
        processed_dir=tmp_path,
        splits_dir=tmp_path,
        baselines_dir=tmp_path,
        teacher_root=tmp_path,
        candidate_mode="multimodal",
        reference_teacher_modes=("eeg_only",),
    )
    assert len(tokens) == 10

    boot_rows = (
        BootstrapComparisonResult(
            protocol="loso",
            checkpoint_type="vk",
            candidate_model="multimodal_teacher",
            reference_model="multimodal_classical",
            target="valence",
            metric="auroc",
            n_subjects=4,
            n_windows=640,
            candidate_score=0.72,
            reference_score=0.62,
            delta_obs=0.10,
            ci_low=0.02,
            ci_high=0.18,
            p_value_one_sided=0.01,
            valid_replicates=200,
            passed=True,
        ),
        BootstrapComparisonResult(
            protocol="loso",
            checkpoint_type="final",
            candidate_model="multimodal_teacher",
            reference_model="eeg_only_teacher",
            target="arousal",
            metric="auroc",
            n_subjects=4,
            n_windows=640,
            candidate_score=0.68,
            reference_score=0.60,
            delta_obs=0.08,
            ci_low=0.03,
            ci_high=0.14,
            p_value_one_sided=0.005,
            valid_replicates=200,
            passed=True,
        ),
    )
    kpis = compute_scorecard_kpis(report=_sample_report(), bootstrap_rows=boot_rows)
    assert kpis["overall_passed"] is True
    assert kpis["classical_passed"] == 1
    assert kpis["eeg_passed"] == 1

    forest = build_bootstrap_forest_figure(
        rows=boot_rows,
        protocol="loso",
        metric="auroc",
        reference_model="multimodal_classical",
    )
    # 2 traces per checkpoint (explicit CI line segment + delta marker)
    assert len(forest.data) == 2
    assert forest.data[0].mode == "lines"
    assert forest.data[1].mode == "markers"

    conc_rows = (
        ConcordanceAuditResult(
            protocol="loso",
            model_name="multimodal_teacher",
            checkpoint_type="vk",
            target="valence",
            metric="balanced_accuracy",
            n_subjects=4,
            n_windows=640,
            n_concordant=400,
            n_discordant=240,
            score_concordant=0.70,
            score_discordant=0.62,
            delta_concordance=0.08,
            ci_low=0.01,
            ci_high=0.15,
            p_value_one_sided=0.02,
            valid_replicates=200,
            passed=True,
        ),
    )
    conc_fig = build_concordance_bar_figure(
        rows=conc_rows,
        protocol="loso",
        model_name="multimodal_teacher",
        checkpoint_type="vk",
        metric="balanced_accuracy",
        concordance_min_delta=0.05,
    )
    assert len(conc_fig.data) == 2


def test_page10_apptest_empty_and_context_switch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Page 10 renders st.info when absent and clears stale error/banner on context switch."""
    st_testing = pytest.importorskip("streamlit.testing.v1")
    monkeypatch.setattr(
        "samav.ui.eeg_embeddings_helpers.resolve_ui_repo_root",
        lambda _p: tmp_path,
    )
    at = st_testing.AppTest.from_file(str(PAGE_PATH), default_timeout=15)
    at.run()
    assert not at.exception
    assert at.info, "Expected st.info callout when eval_audit.json is absent"

    # Inject stale error/banner and switch candidate_mode -> cleared.
    at.session_state["eval_last_error"] = "stale error"
    at.session_state["eval_last_banner"] = "stale banner"
    at.selectbox(key="eval_candidate_mode").select("full_multimodal").run()
    assert not at.exception
    assert at.session_state["eval_last_error"] is None
    assert at.session_state["eval_last_banner"] is None


def test_page10_apptest_corrupt_audit_and_populated_state(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Page 10 renders st.error for corrupt JSON and 4 scorecard metrics when populated."""
    st_testing = pytest.importorskip("streamlit.testing.v1")
    from samav.eval._io import write_bootstrap_parquet, write_concordance_parquet
    from samav.eval.schemas import BOOTSTRAP_FILENAME, CONCORDANCE_FILENAME
    from samav.splits.verifier import compute_file_sha256

    monkeypatch.setattr(
        "samav.ui.eeg_embeddings_helpers.resolve_ui_repo_root",
        lambda _p: tmp_path,
    )
    eval_dir = tmp_path / "data" / "synthetic" / "eval" / "deap" / "multimodal"
    eval_dir.mkdir(parents=True)

    # Corrupt audit -> explicit st.error banner (never swallowed).
    audit_path = eval_dir / EVAL_AUDIT_FILENAME
    audit_path.write_text("{corrupt json", encoding="utf-8")
    at_bad = st_testing.AppTest.from_file(str(PAGE_PATH), default_timeout=15)
    at_bad.run()
    assert not at_bad.exception
    assert at_bad.error, "Expected st.error when eval_audit.json is corrupt"

    # Populated valid artifacts -> 4 KPI metric cards, zero errors/info.
    boot_rows = (
        BootstrapComparisonResult(
            protocol="loso",
            checkpoint_type="vk",
            candidate_model="multimodal_teacher",
            reference_model="multimodal_classical",
            target="valence",
            metric="auroc",
            n_subjects=4,
            n_windows=640,
            candidate_score=0.72,
            reference_score=0.62,
            delta_obs=0.10,
            ci_low=0.02,
            ci_high=0.18,
            p_value_one_sided=0.01,
            valid_replicates=200,
            passed=True,
        ),
        BootstrapComparisonResult(
            protocol="loso",
            checkpoint_type="final",
            candidate_model="multimodal_teacher",
            reference_model="eeg_only_teacher",
            target="arousal",
            metric="auroc",
            n_subjects=4,
            n_windows=640,
            candidate_score=0.68,
            reference_score=0.60,
            delta_obs=0.08,
            ci_low=0.03,
            ci_high=0.14,
            p_value_one_sided=0.005,
            valid_replicates=200,
            passed=True,
        ),
    )
    conc_rows = (
        ConcordanceAuditResult(
            protocol="loso",
            model_name="multimodal_teacher",
            checkpoint_type="vk",
            target="valence",
            metric="balanced_accuracy",
            n_subjects=4,
            n_windows=640,
            n_concordant=400,
            n_discordant=240,
            score_concordant=0.70,
            score_discordant=0.62,
            delta_concordance=0.08,
            ci_low=0.01,
            ci_high=0.15,
            p_value_one_sided=0.02,
            valid_replicates=200,
            passed=True,
        ),
    )
    write_bootstrap_parquet(boot_rows, eval_dir / BOOTSTRAP_FILENAME)
    write_concordance_parquet(conc_rows, eval_dir / CONCORDANCE_FILENAME)
    report = _sample_report().model_copy(
        update={
            "bootstrap_parquet_sha256": compute_file_sha256(eval_dir / BOOTSTRAP_FILENAME),
            "concordance_parquet_sha256": compute_file_sha256(eval_dir / CONCORDANCE_FILENAME),
        }
    )
    audit_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")

    at_ok = st_testing.AppTest.from_file(str(PAGE_PATH), default_timeout=15)
    at_ok.run()
    assert not at_ok.exception
    assert not at_ok.error
    assert len(at_ok.metric) == 4


def test_full_multimodal_kpis_biased_forest_and_loader_checks(tmp_path: Path) -> None:
    """B-5 & B-8d: dynamic ref teacher KPIs, delta_obs outside CI plot, and loader guards."""
    from samav.eval._io import write_bootstrap_parquet, write_concordance_parquet
    from samav.eval.schemas import BOOTSTRAP_FILENAME, CONCORDANCE_FILENAME
    from samav.splits.verifier import compute_file_sha256

    fmm_report = _sample_report().model_copy(
        update={
            "candidate_mode": "full_multimodal",
            "candidate_model": "full_multimodal_teacher",
            "reference_teacher_modes": ("eeg_only", "multimodal"),
            "bootstrap_row_count": 3,
        }
    )
    fmm_boot_rows = tuple(
        BootstrapComparisonResult(
            protocol="loso",
            checkpoint_type="vk",
            candidate_model="full_multimodal_teacher",
            reference_model=ref,
            target="valence",
            metric="auroc",
            n_subjects=4,
            n_windows=640,
            candidate_score=0.72,
            reference_score=0.62,
            delta_obs=0.10,
            ci_low=-0.02,
            ci_high=0.05,  # delta_obs intentionally outside [ci_low, ci_high]
            p_value_one_sided=0.04,
            valid_replicates=200,
            passed=False,
        )
        for ref in ("multimodal_classical", "eeg_only_teacher", "multimodal_teacher")
    )
    kpis = compute_scorecard_kpis(report=fmm_report, bootstrap_rows=fmm_boot_rows)
    assert kpis["classical_total"] == 1
    assert kpis["ref_teachers_total"] == 2
    assert kpis["classical_total"] + kpis["ref_teachers_total"] == 3
    assert "multimodal" in kpis["ref_teachers_label"]
    assert "eeg_only" in kpis["ref_teachers_label"]

    forest = build_bootstrap_forest_figure(
        rows=fmm_boot_rows,
        protocol="loso",
        metric="auroc",
        reference_model="multimodal_classical",
    )
    line_trace = next(t for t in forest.data if t.mode == "lines")
    marker_trace = next(t for t in forest.data if t.mode == "markers")
    assert line_trace.x[0] == pytest.approx(-0.02)
    assert line_trace.x[1] == pytest.approx(0.05)
    assert marker_trace.x[0] == pytest.approx(0.10)
    assert not hasattr(marker_trace, "error_x") or marker_trace.error_x.array is None

    # Loader rejects digest mismatch, report.passed=False, and context mismatch.
    eval_dir = tmp_path / "loader_checks"
    eval_dir.mkdir()
    write_bootstrap_parquet(fmm_boot_rows, eval_dir / BOOTSTRAP_FILENAME)
    write_concordance_parquet((), eval_dir / CONCORDANCE_FILENAME)
    valid_rep = fmm_report.model_copy(
        update={
            "bootstrap_parquet_sha256": compute_file_sha256(eval_dir / BOOTSTRAP_FILENAME),
            "concordance_parquet_sha256": compute_file_sha256(eval_dir / CONCORDANCE_FILENAME),
        }
    )
    (eval_dir / EVAL_AUDIT_FILENAME).write_text(valid_rep.model_dump_json(), encoding="utf-8")

    # Context mismatch
    status, _, _, _, err = load_eval_artifacts(eval_dir, expected_candidate_mode="multimodal")
    assert status == "error" and err is not None and "candidate_mode" in err

    # Digest mismatch
    bad_digest_rep = valid_rep.model_copy(update={"bootstrap_parquet_sha256": "b" * 64})
    (eval_dir / EVAL_AUDIT_FILENAME).write_text(bad_digest_rep.model_dump_json(), encoding="utf-8")
    status, _, _, _, err = load_eval_artifacts(eval_dir)
    assert status == "error" and err is not None and "SHA-256" in err

    # report.passed == False
    failed_rep = valid_rep.model_copy(update={"passed": False})
    (eval_dir / EVAL_AUDIT_FILENAME).write_text(failed_rep.model_dump_json(), encoding="utf-8")
    status, _, _, _, err = load_eval_artifacts(eval_dir)
    assert status == "error" and err is not None and "passed=False" in err

    # Symlinked eval_dir rejected when OS allows symlink creation.
    sym_dir = tmp_path / "sym_eval_dir"
    try:
        sym_dir.symlink_to(eval_dir, target_is_directory=True)
    except OSError:
        pytest.skip("OS disallows unprivileged directory symlink creation")
    status, _, _, _, err = load_eval_artifacts(sym_dir)
    assert status == "error" and err is not None and "symlink" in err.lower()
