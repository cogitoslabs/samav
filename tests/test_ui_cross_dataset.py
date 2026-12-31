"""UI helper and Streamlit AppTest tests for Page 13 & Pages 4/10 DENS parity."""

import importlib.util
import os
from pathlib import Path

import pytest

_HAS_UI = (
    importlib.util.find_spec("streamlit") is not None
    and importlib.util.find_spec("plotly") is not None
)
pytestmark = pytest.mark.skipif(not _HAS_UI, reason="streamlit/plotly not installed")


def _write_populated_transfer_dir(transfer_dir: Path) -> None:
    """Create minimal valid transfer_audit + bootstrap + concordance artifacts for UI tests."""
    from samav.eval._io import write_concordance_parquet
    from samav.eval.schemas import (
        TRANSFER_AUDIT_FILENAME,
        TRANSFER_BOOTSTRAP_FILENAME,
        TRANSFER_CONCORDANCE_FILENAME,
        ConcordanceAuditResult,
        TransferAuditReport,
        TransferBootstrapResult,
        TransferGateSummary,
        TransferModalityParityRecord,
    )
    from samav.eval.transfer import write_transfer_bootstrap_parquet
    from samav.splits.verifier import compute_file_sha256

    transfer_dir.mkdir(parents=True, exist_ok=True)
    digest = "a" * 64
    boot_rows = (
        TransferBootstrapResult(
            source_protocol="loso",
            checkpoint_type="vk",
            candidate_model="multimodal_teacher",
            reference_model="chance_baseline",
            target="valence",
            metric="auroc",
            n_subjects=4,
            n_windows=64,
            candidate_score=0.72,
            candidate_ci_low=0.60,
            candidate_ci_high=0.84,
            reference_score=0.50,
            delta_obs=0.22,
            ci_low=0.10,
            ci_high=0.34,
            p_value_one_sided=0.005,
            valid_replicates=200,
            passed=True,
        ),
        TransferBootstrapResult(
            source_protocol="loso",
            checkpoint_type="vk",
            candidate_model="multimodal_teacher",
            reference_model="eeg_only_teacher",
            target="valence",
            metric="auroc",
            n_subjects=4,
            n_windows=64,
            candidate_score=0.72,
            candidate_ci_low=0.60,
            candidate_ci_high=0.84,
            reference_score=0.64,
            delta_obs=0.08,
            ci_low=0.01,
            ci_high=0.15,
            p_value_one_sided=0.02,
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
            n_windows=64,
            n_concordant=48,
            n_discordant=16,
            score_concordant=0.75,
            score_discordant=0.60,
            delta_concordance=0.15,
            ci_low=0.02,
            ci_high=0.28,
            p_value_one_sided=0.01,
            valid_replicates=200,
            passed=True,
        ),
    )
    write_transfer_bootstrap_parquet(boot_rows, transfer_dir / TRANSFER_BOOTSTRAP_FILENAME)
    write_concordance_parquet(conc_rows, transfer_dir / TRANSFER_CONCORDANCE_FILENAME)
    parity = TransferModalityParityRecord(
        modality="eeg",
        encoder_name="mock",
        embedding_dim=8,
        encoder_config_hash=digest,
        apply_subject_baseline_centering=True,
        apply_fold_local_zscore=True,
        source_fold_stats_sha256=digest,
        source_norm_audit_sha256=digest,
        target_embedding_audit_sha256=digest,
        target_window_embeddings_sha256=digest,
        target_baseline_embeddings_sha256=digest,
    )
    report = TransferAuditReport(
        source_dataset="deap",
        target_dataset="dens",
        evaluated_modes=("multimodal", "eeg_only"),
        trainer="mock",
        modality_parity={"eeg": parity},
        is_synthetic=True,
        target_n_subjects=4,
        target_n_windows=64,
        target_dataset_caveats=("no_eda_channel", "cardiac_chest_ecg_to_ppg_slot"),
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
        transfer_pred_threshold=0.5,
        transfer_require_vs_eeg_only=False,
        transfer_require_concordance=False,
        seed=42,
        generated_at_utc="2026-12-31T00:00:00+00:00",
        git_sha="0123456789abcdef",
        config_hash=digest,
        transfer_config_hash=digest,
        source_manifest_sha256=digest,
        target_manifest_sha256=digest,
        source_teacher_audit_sha256_by_mode={"multimodal": digest, "eeg_only": digest},
        target_embedding_audit_sha256_by_modality={"eeg": digest},
        predictions_parquet_sha256=digest,
        bootstrap_parquet_sha256=compute_file_sha256(transfer_dir / TRANSFER_BOOTSTRAP_FILENAME),
        concordance_parquet_sha256=compute_file_sha256(
            transfer_dir / TRANSFER_CONCORDANCE_FILENAME
        ),
        predictions_row_count=2,
        bootstrap_row_count=2,
        concordance_row_count=1,
        gate_summary=TransferGateSummary(
            vs_chance_checks_passed=1,
            vs_chance_checks_total=1,
            vs_eeg_only_checks_passed=1,
            vs_eeg_only_checks_total=1,
            concordance_checks_passed=1,
            concordance_checks_total=1,
            min_vs_chance_ci_low=0.10,
            min_vs_eeg_only_ci_low=0.01,
            min_concordance_delta=0.15,
        ),
        transfer_vs_chance_passed=True,
        transfer_vs_eeg_only_passed=True,
        transfer_concordance_passed=True,
        transfer_overall_passed=True,
        cache_hit=False,
        elapsed_sec=0.2,
        dvc_status="skipped",
        mlflow_run_id=None,
        passed=True,
        errors=(),
        warnings=(),
    )
    (transfer_dir / TRANSFER_AUDIT_FILENAME).write_text(
        report.model_dump_json(indent=2), encoding="utf-8"
    )


def test_transfer_helpers_missing_and_corrupt(tmp_path: Path) -> None:
    from samav.eval.schemas import TRANSFER_AUDIT_FILENAME
    from samav.ui.transfer_helpers import (
        build_transfer_concordance_figure,
        build_transfer_forest_figure,
        cache_tokens_for_transfer,
        format_transfer_cli_command,
        load_transfer_artifacts,
    )

    missing_dir = tmp_path / "missing_transfer"
    status, rep, boot, conc, err = load_transfer_artifacts(missing_dir)
    assert status == "missing" and rep is None and boot == () and conc == () and err is None

    corrupt_dir = tmp_path / "corrupt_transfer"
    corrupt_dir.mkdir()
    (corrupt_dir / TRANSFER_AUDIT_FILENAME).write_text("{not valid json", encoding="utf-8")
    status2, _, _, _, err2 = load_transfer_artifacts(corrupt_dir)
    assert status2 == "error" and err2 is not None

    tokens = cache_tokens_for_transfer(transfer_dir=corrupt_dir)
    assert len(tokens) == 3

    cmd = format_transfer_cli_command(modes="all", synthetic=True, n_bootstrap=200, skip_cloud=True)
    assert "samav eval transfer" in cmd and "--source deap" in cmd and "--target dens" in cmd

    fig_f = build_transfer_forest_figure(
        rows=(),
        source_protocol="loso",
        metric="auroc",
        candidate_model="multimodal_teacher",
        reference_model="chance_baseline",
    )
    assert fig_f is not None
    fig_c = build_transfer_concordance_figure(
        rows=(),
        source_protocol="loso",
        model_name="multimodal_teacher",
        checkpoint_type="vk",
        metric="balanced_accuracy",
        concordance_min_delta=0.05,
    )
    assert fig_c is not None

    # Populated valid transfer artifacts -> status == "ok" and context mismatch -> "error".
    pop_dir = tmp_path / "pop_transfer"
    _write_populated_transfer_dir(pop_dir)
    ok_status, ok_rep, ok_boot, ok_conc, ok_err = load_transfer_artifacts(
        pop_dir,
        expected_source="deap",
        expected_target="dens",
        expected_is_synthetic=True,
    )
    assert ok_status == "ok" and ok_rep is not None and ok_err is None
    assert len(ok_boot) == 2 and len(ok_conc) == 1

    bad_ctx, _, _, _, bad_ctx_err = load_transfer_artifacts(pop_dir, expected_is_synthetic=False)
    assert bad_ctx == "error" and bad_ctx_err is not None and "is_synthetic" in bad_ctx_err

    fig_f_pop = build_transfer_forest_figure(
        rows=ok_boot,
        source_protocol="loso",
        metric="auroc",
        candidate_model="multimodal_teacher",
        reference_model="chance_baseline",
    )
    assert len(fig_f_pop.data) == 2
    fig_c_pop = build_transfer_concordance_figure(
        rows=ok_conc,
        source_protocol="loso",
        model_name="multimodal_teacher",
        checkpoint_type="vk",
        metric="balanced_accuracy",
        concordance_min_delta=0.05,
    )
    assert len(fig_c_pop.data) == 2

    # Symlink rejection (skip cleanly when OS disallows unprivileged symlink creation).
    sym_dir = tmp_path / "sym_transfer"
    try:
        os.symlink(pop_dir, sym_dir, target_is_directory=True)
    except OSError:
        pytest.skip("OS disallows unprivileged symlink creation")
    sym_status, _, _, _, sym_err = load_transfer_artifacts(sym_dir)
    assert sym_status == "error" and sym_err is not None and "symlink" in sym_err.lower()


def test_page_13_apptest_corrupt_populated_and_lock_warning(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from streamlit.testing.v1 import AppTest

    from samav.errors import EvaluationError
    from samav.eval.schemas import TRANSFER_AUDIT_FILENAME

    page_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "samav"
        / "ui"
        / "pages"
        / "13_cross_dataset_validation.py"
    )
    monkeypatch.setattr(
        "samav.ui.eeg_embeddings_helpers.resolve_ui_repo_root",
        lambda _p: tmp_path,
    )
    transfer_dir = tmp_path / "data" / "synthetic" / "eval" / "transfer" / "deap_to_dens"
    transfer_dir.mkdir(parents=True)
    (transfer_dir / TRANSFER_AUDIT_FILENAME).write_text("{corrupt json", encoding="utf-8")

    at_bad = AppTest.from_file(str(page_path), default_timeout=30).run()
    assert not at_bad.exception
    assert at_bad.error, "Expected st.error for corrupt transfer_audit.json"

    _write_populated_transfer_dir(transfer_dir)
    at_ok = AppTest.from_file(str(page_path), default_timeout=30).run()
    assert not at_ok.exception
    assert not at_ok.error
    assert len(at_ok.metric) >= 5
    assert any("1/1" in m.value for m in at_ok.metric)
    assert any(m.label == "Zero-Shot Overall" for m in at_ok.metric)
    assert any(sb.key == "xds_tr_ckpt" for sb in at_ok.selectbox)

    # B-2: Page 13 composes splits=dens (bi_disjoint_folds=4) when loading config.
    from samav.eval.transfer import TransferPipelineRequest

    captured_cfgs: list[TransferPipelineRequest] = []
    orig_run_transfer = __import__(
        "samav.eval.transfer", fromlist=["run_transfer_pipeline"]
    ).run_transfer_pipeline

    def _busy_transfer(req: TransferPipelineRequest, **_kwargs: object) -> None:
        captured_cfgs.append(req)
        msg = "Pipeline is locked by another process (mock.lock)."
        raise EvaluationError(msg)

    monkeypatch.setattr("samav.eval.transfer.run_transfer_pipeline", _busy_transfer)
    at_busy = AppTest.from_file(str(page_path), default_timeout=30).run()
    at_busy.button(key="xds_run_btn").click().run()
    assert not at_busy.exception
    assert at_busy.warning, "Expected st.warning on real lock-contention message"
    assert len(captured_cfgs) == 1
    assert captured_cfgs[0].config.splits is not None
    assert captured_cfgs[0].config.splits.bi_disjoint_folds == 4

    # B-7c: Unrelated error containing 'block' must render st.error, NOT st.warning.
    def _block_error(*_args: object, **_kwargs: object) -> None:
        msg = "Target resting-block alignment mismatch"
        raise EvaluationError(msg)

    monkeypatch.setattr("samav.eval.transfer.run_transfer_pipeline", _block_error)
    at_err = AppTest.from_file(str(page_path), default_timeout=30).run()
    at_err.button(key="xds_run_btn").click().run()
    assert not at_err.exception
    assert at_err.error, "Expected st.error on non-lock error containing 'block'"
    assert not at_err.warning
    monkeypatch.setattr("samav.eval.transfer.run_transfer_pipeline", orig_run_transfer)


def test_page_13_apptest_renders_and_clears_context() -> None:
    from streamlit.testing.v1 import AppTest

    page_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "samav"
        / "ui"
        / "pages"
        / "13_cross_dataset_validation.py"
    )
    at = AppTest.from_file(str(page_path), default_timeout=30)
    at.session_state["xds_last_error"] = "stale error"
    at.session_state["xds_last_banner"] = "stale banner"
    at.run()
    assert not at.exception
    # Context change on initial load clears stale banners/errors.
    assert at.session_state["xds_last_error"] is None
    assert at.session_state["xds_last_banner"] is None
    assert len(at.info) >= 1  # Caveat banner + missing-track hints


def test_pages_4_and_10_expose_dens_dataset() -> None:
    from streamlit.testing.v1 import AppTest

    pages_dir = Path(__file__).resolve().parents[1] / "src" / "samav" / "ui" / "pages"
    at4 = AppTest.from_file(str(pages_dir / "04_classical_baselines.py"), default_timeout=30).run()
    assert not at4.exception
    ds_box4 = next(sb for sb in at4.selectbox if sb.key == "baselines_dataset")
    assert "dens" in ds_box4.options

    at10 = AppTest.from_file(str(pages_dir / "10_gate1_evaluation.py"), default_timeout=30).run()
    assert not at10.exception
    ds_box10 = next(sb for sb in at10.selectbox if sb.key == "eval_dataset")
    assert "dens" in ds_box10.options
    ds_box10.select("dens").run()
    assert not at10.exception
    mode_box10 = next(sb for sb in at10.selectbox if sb.key == "eval_candidate_mode")
    assert mode_box10.options == ["multimodal"]
