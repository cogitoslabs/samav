"""UI helper and Streamlit AppTest tests for Page 14 (Subject-Identity Linear Probe Audit)."""

import importlib.util
import os
from pathlib import Path

import pytest

_HAS_UI = (
    importlib.util.find_spec("streamlit") is not None
    and importlib.util.find_spec("plotly") is not None
)
pytestmark = pytest.mark.skipif(not _HAS_UI, reason="streamlit/plotly not installed")


def _write_populated_identity_probe_dir(
    probe_dir: Path,
    *,
    dataset: str = "deap",
    is_synthetic: bool = True,
) -> None:
    """Create minimal valid identity-probe artifacts for Page 14 UI tests."""
    from samav.eval.identity_probe import (
        write_per_subject_recall_parquet,
        write_probe_metrics_parquet,
    )
    from samav.eval.schemas import (
        IDENTITY_PROBE_AUDIT_FILENAME,
        PER_SUBJECT_RECALL_FILENAME,
        PROBE_METRICS_FILENAME,
        IdentityProbeAuditReport,
        IdentityProbeMetricRow,
        IdentityProbeModalityProvenance,
        IdentityProbeSummary,
        PerSubjectRecallRow,
    )
    from samav.splits.verifier import compute_file_sha256

    probe_dir.mkdir(parents=True, exist_ok=True)
    digest = "a" * 64
    metric_rows = (
        IdentityProbeMetricRow(
            protocol="lso",
            stage="raw",
            representation="raw_eeg",
            checkpoint_type="none",
            feature_dim=16,
            n_subjects=4,
            n_skipped_subjects=0,
            n_trials=8,
            n_windows=16,
            effective_n_folds=2,
            has_cross_fold_ckpt_confound=False,
            top1_acc=1.0,
            balanced_acc=1.0,
            chance_acc=0.25,
            chance_ratio=4.0,
            suppression_vs_raw_eeg=0.0,
        ),
        IdentityProbeMetricRow(
            protocol="lso",
            stage="normalized",
            representation="norm_eeg",
            checkpoint_type="none",
            feature_dim=16,
            n_subjects=4,
            n_skipped_subjects=0,
            n_trials=8,
            n_windows=16,
            effective_n_folds=2,
            has_cross_fold_ckpt_confound=False,
            top1_acc=0.75,
            balanced_acc=0.75,
            chance_acc=0.25,
            chance_ratio=3.0,
            suppression_vs_raw_eeg=0.25,
        ),
        IdentityProbeMetricRow(
            protocol="lso",
            stage="teacher_latent",
            representation="multimodal",
            checkpoint_type="final",
            feature_dim=8,
            n_subjects=4,
            n_skipped_subjects=0,
            n_trials=8,
            n_windows=16,
            effective_n_folds=2,
            has_cross_fold_ckpt_confound=False,
            top1_acc=0.5,
            balanced_acc=0.5,
            chance_acc=0.25,
            chance_ratio=2.0,
            suppression_vs_raw_eeg=0.5,
        ),
    )
    recall_rows = (
        PerSubjectRecallRow(
            protocol="lso",
            stage="teacher_latent",
            representation="multimodal",
            checkpoint_type="final",
            subject_id="s01",
            n_trials=2,
            n_windows=4,
            n_correct=2,
            recall=0.5,
            top_confused_subject_id="s02",
            top_confused_count=1,
        ),
        PerSubjectRecallRow(
            protocol="lso",
            stage="teacher_latent",
            representation="multimodal",
            checkpoint_type="final",
            subject_id="s02",
            n_trials=2,
            n_windows=4,
            n_correct=4,
            recall=1.0,
            top_confused_subject_id="none",
            top_confused_count=0,
        ),
    )
    write_probe_metrics_parquet(metric_rows, probe_dir / PROBE_METRICS_FILENAME)
    write_per_subject_recall_parquet(recall_rows, probe_dir / PER_SUBJECT_RECALL_FILENAME)
    prov = IdentityProbeModalityProvenance(
        modality="eeg",
        encoder_name="mock",
        embedding_dim=16,
        encoder_config_hash=digest,
        raw_window_embeddings_sha256=digest,
        embedding_audit_sha256=digest,
        centered_artifacts_emitted=True,
        centered_window_embeddings_sha256=digest,
        normalization_audit_sha256=digest,
    )
    report = IdentityProbeAuditReport(
        dataset=dataset,
        evaluated_modes=("multimodal", "eeg_only"),
        gating_modes=("multimodal",),
        trainer="mock",
        is_synthetic=is_synthetic,
        modality_provenance={"eeg": prov},
        probe_n_folds=5,
        probe_ridge_alpha=10.0,
        probe_zscore_eps=1e-6,
        probe_min_suppression_delta=0.0,
        probe_max_latent_balanced_acc=0.35,
        probe_gating_protocols=("lso",),
        probe_require_below_cap=False,
        gating_checkpoints=("vk", "final"),
        seed=42,
        eligible_subjects_by_protocol={"loso": 4, "lso": 4, "bi_disjoint": 4},
        eligible_windows_by_protocol={"loso": 16, "lso": 16, "bi_disjoint": 8},
        effective_folds_by_protocol={"loso": 2, "lso": 2, "bi_disjoint": 2},
        skipped_low_trial_subjects_by_protocol={"loso": (), "lso": (), "bi_disjoint": ()},
        min_distinct_teacher_folds_by_protocol={"loso": 1, "lso": 2, "bi_disjoint": 1},
        median_distinct_teacher_folds_by_protocol={"loso": 1.0, "lso": 2.0, "bi_disjoint": 1.0},
        generated_at_utc="2026-12-31T00:00:00+00:00",
        git_sha="0123456789abcdef",
        config_hash=digest,
        probe_config_hash=digest,
        manifest_sha256=digest,
        split_sha256_by_protocol={"loso": digest, "lso": digest, "bi_disjoint": digest},
        teacher_audit_sha256_by_mode={"multimodal": digest, "eeg_only": digest},
        teacher_latents_sha256_by_mode={"multimodal": digest, "eeg_only": digest},
        probe_metrics_sha256=compute_file_sha256(probe_dir / PROBE_METRICS_FILENAME),
        per_subject_recall_sha256=compute_file_sha256(probe_dir / PER_SUBJECT_RECALL_FILENAME),
        probe_metrics_row_count=len(metric_rows),
        per_subject_recall_row_count=len(recall_rows),
        summary=IdentityProbeSummary(
            suppression_checks_passed=1,
            suppression_checks_total=1,
            below_cap_checks_passed=0,
            below_cap_checks_total=1,
            failed_suppression_slices=(),
            failed_below_cap_slices=("lso/multimodal/final",),
            best_gated_balanced_acc=0.5,
            worst_gated_balanced_acc=0.5,
            best_gated_suppression_vs_raw_eeg=0.5,
            worst_gated_suppression_vs_raw_eeg=0.5,
        ),
        suppression_vs_raw_passed=True,
        latent_id_below_cap_passed=False,
        identity_probe_overall_passed=True,
        cache_hit=False,
        elapsed_sec=0.1,
        dvc_status="skipped",
        mlflow_run_id=None,
        passed=True,
        errors=(),
        warnings=(),
    )
    (probe_dir / IDENTITY_PROBE_AUDIT_FILENAME).write_text(
        report.model_dump_json(indent=2), encoding="utf-8"
    )


def test_identity_probe_helpers_states_and_hash_parity(tmp_path: Path) -> None:
    from samav.config.loader import ConfigLoadRequest, load_config, resolve_default_config_dir
    from samav.eval._io import build_eval_config_overrides
    from samav.eval.identity_probe import compute_probe_config_hash
    from samav.eval.schemas import IDENTITY_PROBE_AUDIT_FILENAME
    from samav.ui.identity_probe_helpers import (
        build_per_subject_recall_figure,
        build_suppression_trajectory_figure,
        cache_tokens_for_identity_probe,
        format_identity_probe_cli_command,
        load_identity_probe_artifacts,
    )

    missing_dir = tmp_path / "missing_idp"
    status, rep, m_rows, r_rows, err = load_identity_probe_artifacts(missing_dir)
    assert status == "missing" and rep is None and m_rows == () and r_rows == () and err is None

    corrupt_dir = tmp_path / "corrupt_idp"
    corrupt_dir.mkdir()
    (corrupt_dir / IDENTITY_PROBE_AUDIT_FILENAME).write_text("{bad json", encoding="utf-8")
    c_status, _, _, _, c_err = load_identity_probe_artifacts(corrupt_dir)
    assert c_status == "error" and c_err is not None

    tokens = cache_tokens_for_identity_probe(probe_dir=corrupt_dir)
    assert len(tokens) == 3

    cmd = format_identity_probe_cli_command(
        dataset="deap", modes="all", synthetic=True, ridge_alpha=25.0, skip_cloud=True
    )
    assert "samav eval identity-probe deap" in cmd
    assert "-o eval.probe_ridge_alpha=25.0" in cmd

    # Verify CLI and UI config composition produce identical probe_config_hash.
    cfg_dir = resolve_default_config_dir()
    cfg_ui = load_config(
        ConfigLoadRequest(
            config_dir=cfg_dir,
            overrides=build_eval_config_overrides(
                dataset="deap",
                candidate_mode=None,
                extra_overrides=("eval=identity_probe", "eval.probe_ridge_alpha=25.0"),
                config_dir=cfg_dir,
            ),
        )
    )
    cfg_cli = load_config(
        ConfigLoadRequest(
            config_dir=cfg_dir,
            overrides=("dataset=deap", "eval=identity_probe", "eval.probe_ridge_alpha=25.0"),
        )
    )
    assert cfg_ui.eval is not None and cfg_cli.eval is not None
    assert compute_probe_config_hash(
        eval_cfg=cfg_ui.eval,
        seed=cfg_ui.seed,
        dataset="deap",
        evaluated_modes=("multimodal",),
        trainer="mock",
    ) == compute_probe_config_hash(
        eval_cfg=cfg_cli.eval,
        seed=cfg_cli.seed,
        dataset="deap",
        evaluated_modes=("multimodal",),
        trainer="mock",
    )

    pop_dir = tmp_path / "pop_idp"
    _write_populated_identity_probe_dir(pop_dir)
    ok_status, ok_rep, ok_m, ok_r, ok_err = load_identity_probe_artifacts(
        pop_dir, expected_dataset="deap", expected_is_synthetic=True
    )
    assert ok_status == "ok" and ok_rep is not None and ok_err is None
    assert len(ok_m) == 3 and len(ok_r) == 2

    bad_ctx, _, _, _, bad_err = load_identity_probe_artifacts(pop_dir, expected_is_synthetic=False)
    assert bad_ctx == "error" and bad_err is not None and "is_synthetic" in bad_err

    # B-6(b): Row-count mismatch between Parquet and audit JSON returns 'error'.
    import json as _json

    audit_path = pop_dir / IDENTITY_PROBE_AUDIT_FILENAME
    orig_audit = audit_path.read_text(encoding="utf-8")
    tampered_audit = _json.loads(orig_audit)
    tampered_audit["probe_metrics_row_count"] = 999
    audit_path.write_text(_json.dumps(tampered_audit), encoding="utf-8")
    rc_status, _, _, _, rc_err = load_identity_probe_artifacts(pop_dir)
    assert rc_status == "error" and rc_err is not None and "row count mismatch" in rc_err
    audit_path.write_text(orig_audit, encoding="utf-8")

    fig_traj = build_suppression_trajectory_figure(
        rows=ok_m, protocol="lso", checkpoint_type="final", max_latent_cap=0.35
    )
    assert len(fig_traj.data) == 3

    fig_rec = build_per_subject_recall_figure(
        rows=ok_r,
        protocol="lso",
        representation="multimodal",
        checkpoint_type="final",
        chance_acc=0.25,
    )
    assert len(fig_rec.data) == 1

    sym_dir = tmp_path / "sym_idp"
    try:
        os.symlink(pop_dir, sym_dir, target_is_directory=True)
    except OSError:
        pytest.skip("OS disallows unprivileged symlink creation")
    sym_status, _, _, _, sym_err = load_identity_probe_artifacts(sym_dir)
    assert sym_status == "error" and sym_err is not None and "symlink" in sym_err.lower()


def test_page_14_apptest_missing_corrupt_populated_and_dens(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from streamlit.testing.v1 import AppTest

    from samav.eval.schemas import IDENTITY_PROBE_AUDIT_FILENAME

    page_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "samav"
        / "ui"
        / "pages"
        / "14_identity_probe.py"
    )
    monkeypatch.setattr(
        "samav.ui.eeg_embeddings_helpers.resolve_ui_repo_root",
        lambda _p: tmp_path,
    )

    # Missing state -> st.info + CLI command.
    at_missing = AppTest.from_file(str(page_path), default_timeout=30).run()
    assert not at_missing.exception
    assert at_missing.info and not at_missing.error

    # Corrupt state -> st.error.
    deap_dir = tmp_path / "data" / "synthetic" / "eval" / "identity_probe" / "deap"
    deap_dir.mkdir(parents=True)
    (deap_dir / IDENTITY_PROBE_AUDIT_FILENAME).write_text("{corrupt", encoding="utf-8")
    at_bad = AppTest.from_file(str(page_path), default_timeout=30).run()
    assert not at_bad.exception
    assert at_bad.error

    # Populated DEAP state -> KPI cards & charts.
    _write_populated_identity_probe_dir(deap_dir, dataset="deap", is_synthetic=True)
    at_ok = AppTest.from_file(str(page_path), default_timeout=30).run()
    assert not at_ok.exception
    assert not at_ok.error
    assert len(at_ok.metric) >= 4
    assert any(m.label == "4-Gate Integrity" and m.value == "PASS" for m in at_ok.metric)
    assert any("Best L_T Bal Acc (multimodal," in m.label for m in at_ok.metric)

    # B-4(a): Changing ridge_alpha clears stale banner and surfaces cached-alpha mismatch note.
    at_ok.number_input(key="idp_ridge_alpha").set_value(25.0).run()
    assert not at_ok.exception
    assert any("alpha `10.0` vs selected `25.0`" in info.value for info in at_ok.info)

    # Switch to DENS -> full_multimodal hidden from modes options.
    ds_box = next(sb for sb in at_ok.selectbox if sb.key == "idp_dataset")
    ds_box.select("dens").run()
    assert not at_ok.exception
    mode_box = next(sb for sb in at_ok.selectbox if sb.key == "idp_modes")
    assert "full_multimodal" not in mode_box.options

    # In-process CPU runner button: success banner + lock-contention warning.
    from samav.errors import EvaluationError
    from samav.eval.identity_probe import IdentityProbeRequest
    from samav.eval.schemas import IDENTITY_PROBE_AUDIT_FILENAME, IdentityProbeAuditReport

    dens_dir = tmp_path / "data" / "synthetic" / "eval" / "identity_probe" / "dens"

    def _fake_runner(req: IdentityProbeRequest) -> IdentityProbeAuditReport:
        _write_populated_identity_probe_dir(dens_dir, dataset=req.dataset, is_synthetic=True)
        return IdentityProbeAuditReport.model_validate_json(
            (dens_dir / IDENTITY_PROBE_AUDIT_FILENAME).read_text(encoding="utf-8")
        )

    monkeypatch.setattr("samav.eval.identity_probe.run_identity_probe_pipeline", _fake_runner)
    run_btn = next(b for b in at_ok.button if b.key == "idp_run_btn")
    run_btn.click().run()
    assert not at_ok.exception
    assert not at_ok.error
    assert any("Identity probe complete (dens)" in s.value for s in at_ok.success)

    def _fake_lock_runner(_req: IdentityProbeRequest) -> IdentityProbeAuditReport:
        raise EvaluationError("pipeline is locked by another process")

    monkeypatch.setattr("samav.eval.identity_probe.run_identity_probe_pipeline", _fake_lock_runner)
    run_btn = next(b for b in at_ok.button if b.key == "idp_run_btn")
    run_btn.click().run()
    assert not at_ok.exception
    assert any("busy" in w.value.lower() for w in at_ok.warning)
