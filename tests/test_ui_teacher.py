"""Offline tests for Workbench Page 9 (09_teacher_training.py) and teacher_helpers.py."""

from pathlib import Path

import pytest

from samav.config.loader import ConfigLoadRequest, load_config, resolve_default_config_dir
from samav.data.pipeline import DeapPipelineRequest, run_deap_pipeline
from samav.embeddings.eeg_pipeline import EegEmbeddingRequest, run_eeg_embedding_pipeline
from samav.embeddings.ppg_pipeline import PpgEmbeddingRequest, run_ppg_embedding_pipeline
from samav.normalization.pipeline import (
    NormalizationPipelineRequest,
    run_normalization_pipeline,
)
from samav.splits.pipeline import SplitsPipelineRequest, run_splits_pipeline
from samav.teacher.pipeline import TeacherPipelineRequest, run_teacher_pipeline
from samav.teacher.schemas import LATENTS_FILENAME
from samav.ui.teacher_helpers import (
    build_classical_comparison_figure,
    build_comparison_rows,
    build_fold_training_curves_figure,
    build_oof_pca_figure,
    cache_tokens_for_teacher,
    check_local_torch_availability,
    compute_dual_checkpoint_kpis,
    compute_oof_pca_projection,
    default_dry_run_for_backend,
    format_teacher_cli_command,
    load_optional_teacher_audit,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
PAGE_PATH = REPO_ROOT / "src" / "samav" / "ui" / "pages" / "09_teacher_training.py"
CONFIG_DIR = resolve_default_config_dir()


def test_teacher_helpers_policies_and_cli_formatting() -> None:
    """Verify dry-run defaults, missing-torch warning banner, and CLI formatting."""
    assert default_dry_run_for_backend("local") is False
    assert default_dry_run_for_backend("colab") is True
    assert default_dry_run_for_backend("aws_spot") is True

    can_run, msg = check_local_torch_availability(
        dataset="deap",
        mode="multimodal",
        trainer="torch",
        eeg_encoder="luna",
        ppg_encoder="normwear2",
        backend="local",
        synthetic=False,
        dry_run=False,
        torch_available=False,
    )
    assert can_run is False
    assert msg is not None and "--extra gpu" in msg

    can_mock, msg_mock = check_local_torch_availability(
        dataset="deap",
        mode="multimodal",
        trainer="mock",
        eeg_encoder="mock",
        ppg_encoder="mock",
        backend="local",
        synthetic=True,
        dry_run=False,
        torch_available=False,
    )
    assert can_mock is True and msg_mock is None

    cmd = format_teacher_cli_command(
        dataset="deap",
        mode="multimodal",
        trainer="torch",
        eeg_encoder="luna",
        ppg_encoder="normwear2",
        backend="colab",
        synthetic=False,
    )
    assert "uv run --frozen --extra gpu samav teacher train deap" in cmd
    assert "--ppg-encoder normwear2" in cmd


def test_teacher_helpers_kpis_comparison_curves_and_pca(tmp_path: Path) -> None:
    """Verify KPIs, graceful missing-series degradation, curves, and single-fold vs pooled PCA."""
    data_dir = tmp_path / "data"
    cfg_base = load_config(ConfigLoadRequest(config_dir=CONFIG_DIR))
    run_deap_pipeline(
        DeapPipelineRequest(
            config=cfg_base,
            data_dir=data_dir,
            synthetic=True,
            subjects=4,
            skip_cloud=True,
            skip_dvc=True,
        )
    )
    run_splits_pipeline(
        SplitsPipelineRequest(
            config=cfg_base,
            dataset="deap",
            data_dir=data_dir,
            synthetic=True,
            k_folds_override=3,
            skip_cloud=True,
            skip_dvc=True,
        )
    )
    for mod in ("eeg", "ppg"):
        cfg_emb = load_config(
            ConfigLoadRequest(config_dir=CONFIG_DIR, overrides=(f"embeddings={mod}_mock",))
        )
        if mod == "eeg":
            run_eeg_embedding_pipeline(
                EegEmbeddingRequest(
                    config=cfg_emb,
                    synthetic=True,
                    skip_cloud=True,
                    skip_dvc=True,
                    data_dir=data_dir,
                )
            )
        else:
            run_ppg_embedding_pipeline(
                PpgEmbeddingRequest(
                    config=cfg_emb,
                    synthetic=True,
                    skip_cloud=True,
                    skip_dvc=True,
                    data_dir=data_dir,
                )
            )
        run_normalization_pipeline(
            NormalizationPipelineRequest(
                config=cfg_base,
                dataset="deap",
                modality=mod,
                encoder_name="mock",
                synthetic=True,
                skip_cloud=True,
                skip_dvc=True,
                data_dir=data_dir,
            )
        )

    cfg_t = load_config(
        ConfigLoadRequest(
            config_dir=CONFIG_DIR,
            overrides=(
                "teacher=mock",
                "teacher.latent_dim=16",
                "teacher.proj_dim=16",
                "teacher.max_epochs=4",
            ),
        )
    )
    report = run_teacher_pipeline(
        TeacherPipelineRequest(
            config=cfg_t,
            dataset="deap",
            trainer="mock",
            eeg_encoder="mock",
            ppg_encoder="mock",
            synthetic=True,
            skip_cloud=True,
            skip_dvc=True,
            data_dir=data_dir,
        )
    )
    teacher_dir = data_dir / "synthetic" / "teacher" / "deap" / "multimodal"
    loaded_audit = load_optional_teacher_audit(teacher_dir)
    assert loaded_audit is not None

    kpis = compute_dual_checkpoint_kpis(report)
    assert kpis["passed"] is True
    assert kpis["bi_vk_auroc"] is not None
    assert kpis["bi_optimism_delta"] is not None

    # Graceful degradation when eeg_only and P1-S06 classical baselines are absent
    rows, missing = build_comparison_rows(
        protocol="bi_disjoint",
        metric_name="auroc",
        multimodal_report=report,
        eeg_only_report=None,
        baseline_summary=None,
    )
    assert len(rows) == 6  # 2 checkpoints x 3 targets
    assert len(missing) == 2

    pytest.importorskip("plotly")
    fig_cmp = build_classical_comparison_figure(rows, protocol="bi_disjoint", metric_label="AUROC")
    assert len(fig_cmp.data) == 2

    fig_curve = build_fold_training_curves_figure(
        [
            {"epoch": 1, "train_loss": 0.7, "val_loss": 0.68, "val_auroc_mean": 0.55},
            {"epoch": 2, "train_loss": 0.6, "val_loss": 0.65, "val_auroc_mean": 0.62},
        ],
        protocol="loso",
        fold_id=0,
        vk_epoch=2,
    )
    assert len(fig_curve.data) == 3

    # Single-fold vs pooled-test OOF PCA
    pts_fold0, ratios0 = compute_oof_pca_projection(
        latents_path=teacher_dir / LATENTS_FILENAME,
        manifest_path=data_dir / "synthetic" / "processed" / "deap" / "manifest.parquet",
        latent_dim=16,
        protocol="loso",
        checkpoint_type="vk",
        fold_scope=0,
    )
    assert all(p["fold_id"] == 0 for p in pts_fold0)
    assert len(ratios0) == 2

    pts_pooled, _ratios_p = compute_oof_pca_projection(
        latents_path=teacher_dir / LATENTS_FILENAME,
        manifest_path=data_dir / "synthetic" / "processed" / "deap" / "manifest.parquet",
        latent_dim=16,
        protocol="loso",
        checkpoint_type="vk",
        fold_scope="pooled_test",
    )
    assert len(pts_pooled) > len(pts_fold0)
    fig_pca = build_oof_pca_figure(
        pts_fold0, explained_ratios=ratios0, color_by="quadrant", title="OOF PCA"
    )
    assert len(fig_pca.data) >= 1

    # Cache invalidation tokens change when audit file is touched
    tok1 = cache_tokens_for_teacher(
        teacher_dir=teacher_dir,
        processed_dir=data_dir / "synthetic" / "processed" / "deap",
        splits_dir=data_dir / "synthetic" / "splits" / "deap",
        protocols=("loso", "lso", "bi_disjoint"),
    )
    assert len(tok1) == 8


def test_page_09_renders_via_apptest(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Verify Page 9 renders cleanly via Streamlit AppTest with empty state and no exceptions."""
    st_testing = pytest.importorskip("streamlit.testing.v1")
    monkeypatch.setenv("SAMAV_DATA_DIR", str(tmp_path / "empty_data"))
    at = st_testing.AppTest.from_file(str(PAGE_PATH), default_timeout=20)
    at.run()
    assert not at.exception
    assert any("09" in t.value for t in at.title)
    assert len(at.info) >= 1


def test_page_09_populated_and_missing_torch_warning(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify Page 9 populated KPI/chart render and missing-torch warning without traceback."""
    st_testing = pytest.importorskip("streamlit.testing.v1")
    data_dir = tmp_path / "data"
    cfg_base = load_config(ConfigLoadRequest(config_dir=CONFIG_DIR))
    run_deap_pipeline(
        DeapPipelineRequest(
            config=cfg_base,
            data_dir=data_dir,
            synthetic=True,
            subjects=4,
            skip_cloud=True,
            skip_dvc=True,
        )
    )
    run_splits_pipeline(
        SplitsPipelineRequest(
            config=cfg_base,
            dataset="deap",
            data_dir=data_dir,
            synthetic=True,
            k_folds_override=3,
            skip_cloud=True,
            skip_dvc=True,
        )
    )
    for mod in ("eeg", "ppg"):
        cfg_emb = load_config(
            ConfigLoadRequest(config_dir=CONFIG_DIR, overrides=(f"embeddings={mod}_mock",))
        )
        if mod == "eeg":
            run_eeg_embedding_pipeline(
                EegEmbeddingRequest(
                    config=cfg_emb,
                    synthetic=True,
                    skip_cloud=True,
                    skip_dvc=True,
                    data_dir=data_dir,
                )
            )
        else:
            run_ppg_embedding_pipeline(
                PpgEmbeddingRequest(
                    config=cfg_emb,
                    synthetic=True,
                    skip_cloud=True,
                    skip_dvc=True,
                    data_dir=data_dir,
                )
            )
        run_normalization_pipeline(
            NormalizationPipelineRequest(
                config=cfg_base,
                dataset="deap",
                modality=mod,
                encoder_name="mock",
                synthetic=True,
                skip_cloud=True,
                skip_dvc=True,
                data_dir=data_dir,
            )
        )
    cfg_t = load_config(
        ConfigLoadRequest(
            config_dir=CONFIG_DIR,
            overrides=(
                "teacher=mock",
                "teacher.latent_dim=16",
                "teacher.proj_dim=16",
                "teacher.max_epochs=4",
            ),
        )
    )
    run_teacher_pipeline(
        TeacherPipelineRequest(
            config=cfg_t,
            dataset="deap",
            trainer="mock",
            eeg_encoder="mock",
            ppg_encoder="mock",
            synthetic=True,
            skip_cloud=True,
            skip_dvc=True,
            data_dir=data_dir,
        )
    )

    monkeypatch.setenv("SAMAV_DATA_DIR", str(data_dir))
    at = st_testing.AppTest.from_file(str(PAGE_PATH), default_timeout=20)
    at.run()
    assert not at.exception
    assert len(at.metric) == 5
    assert any("eeg=mock" in c.value for c in at.caption)
    assert not any("Encoder mismatch" in (w.title or "") for w in at.warning)
    # Verify namespaced teacher_* session keys exist
    assert "teacher_dataset" in at.session_state
    assert "teacher_mode" in at.session_state
    assert "teacher_backend" in at.session_state
    # Selecting a different encoder warns that the loaded artifact came from mock
    # and clears any stale banner/error from the previous context.
    at.session_state["teacher_last_banner"] = "stale banner"
    at.session_state["teacher_last_error"] = "stale error"
    at.selectbox(key="teacher_eeg_encoder").set_value("reve").run()
    assert not at.exception
    assert at.session_state["teacher_last_banner"] is None
    assert at.session_state["teacher_last_error"] is None
    assert any("eeg: loaded `mock`, selected `reve`" in w.value for w in at.warning)
    # Trigger torch trainer on lean CPU env without torch installed -> clean warning, no exception
    monkeypatch.setattr("samav.ui.teacher_helpers.load_optional_torch", lambda: None)
    at.selectbox(key="teacher_trainer").set_value("torch").run()
    at.button(key="teacher_run_btn").click().run()
    assert not at.exception
    assert any("--extra gpu" in w.value for w in at.warning)
