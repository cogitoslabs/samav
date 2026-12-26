"""Offline tests for Workbench Page 8 helpers and Streamlit AppTest render check."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from streamlit.testing.v1 import AppTest

from samav.config.schema import SamavConfig
from samav.normalization.pipeline import NormalizationPipelineRequest, run_normalization_pipeline
from samav.ui.normalization_helpers import (
    build_fold_scale_rows,
    cache_tokens_for_normalization,
    format_norm_cli_command,
    format_norm_empty_state_message,
    load_before_after_pca_bundle,
    stat_token,
)

_WorkspaceFactory = Callable[..., tuple[SamavConfig, Path, Path, Path, Path, Path]]


def test_ui_norm_helpers_and_pca_both_modes(
    tmp_path: Path,
    norm_workspace_factory: _WorkspaceFactory,
) -> None:
    """Test stat_token, cache keys, CLI formatter, empty state, and centered/uncentered PCA."""
    cfg_e, data_e, proc_e, splits_e, emb_e, norm_e = norm_workspace_factory(
        tmp_path / "eeg",
        modality="eeg",
        encoder_name="mock",
    )
    rep_e = run_normalization_pipeline(
        NormalizationPipelineRequest(
            config=cfg_e,
            dataset="deap",
            modality="eeg",
            encoder_name="mock",
            synthetic=True,
            skip_cloud=True,
            skip_dvc=True,
            data_dir=data_e,
            processed_dir=proc_e,
            splits_dir=splits_e,
            embeddings_dir=emb_e,
            normalized_dir=norm_e,
        )
    )
    tokens = cache_tokens_for_normalization(
        normalized_dir=norm_e,
        embeddings_dir=emb_e,
        processed_dir=proc_e,
        splits_dir=splits_e,
        protocol="loso",
    )
    assert len(tokens) == 9
    assert stat_token("missing", tmp_path / "nope.parquet") == ("missing", False, None, None)

    cmd = format_norm_cli_command(
        dataset="deap",
        modality="all",
        eeg_encoder="luna",
        ppg_encoder="normwear2",
        synthetic=False,
        force=True,
        skip_cloud=True,
    )
    assert "uv run samav norm run deap --modality all" in cmd
    assert "--force" in cmd and "--skip-cloud" in cmd

    empty_msg = format_norm_empty_state_message(
        dataset="deap",
        modality="eeg",
        encoder="mock",
        synthetic=True,
    )
    assert "samav norm run" in empty_msg

    fold_rows = build_fold_scale_rows(rep_e, protocol="loso")
    assert len(fold_rows) == 3
    assert set(fold_rows[0]) == {
        "fold_id",
        "n_train_windows",
        "used_fallback",
        "mean_min",
        "mean_median",
        "mean_max",
        "std_min",
        "std_median",
        "std_max",
        "clamped_dim_count",
    }

    before_e, r_b, after_e, r_a, label_e = load_before_after_pca_bundle(
        embeddings_dir=emb_e,
        normalized_dir=norm_e,
        processed_dir=proc_e,
        splits_dir=splits_e,
        embedding_dim=8,
        centered_artifacts_emitted=True,
        apply_zscore_view=False,
        protocol="loso",
        fold_id=0,
        seed=42,
        max_parquet_bytes=10_000_000,
        max_manifest_bytes=10_000_000,
    )
    assert label_e == "Subject-baseline-centered"
    assert len(before_e) == len(after_e) == 32
    assert len(r_b) == 2 and len(r_a) == 2

    _, _, after_ez, _, label_ez = load_before_after_pca_bundle(
        embeddings_dir=emb_e,
        normalized_dir=norm_e,
        processed_dir=proc_e,
        splits_dir=splits_e,
        embedding_dim=8,
        centered_artifacts_emitted=True,
        apply_zscore_view=True,
        protocol="loso",
        fold_id=0,
        seed=42,
        max_parquet_bytes=10_000_000,
        max_manifest_bytes=10_000_000,
    )
    assert label_ez == "Centered + loso fold 0 z-score"
    assert len(after_ez) == 32

    cfg_p, data_p, proc_p, splits_p, emb_p, norm_p = norm_workspace_factory(
        tmp_path / "ppg",
        modality="ppg",
        encoder_name="mock",
    )
    run_normalization_pipeline(
        NormalizationPipelineRequest(
            config=cfg_p,
            dataset="deap",
            modality="ppg",
            encoder_name="mock",
            synthetic=True,
            skip_cloud=True,
            skip_dvc=True,
            data_dir=data_p,
            processed_dir=proc_p,
            splits_dir=splits_p,
            embeddings_dir=emb_p,
            normalized_dir=norm_p,
        )
    )
    _, _, after_p, _, label_p = load_before_after_pca_bundle(
        embeddings_dir=emb_p,
        normalized_dir=norm_p,
        processed_dir=proc_p,
        splits_dir=splits_p,
        embedding_dim=8,
        centered_artifacts_emitted=False,
        apply_zscore_view=True,
        protocol="loso",
        fold_id=0,
        seed=42,
        max_parquet_bytes=10_000_000,
        max_manifest_bytes=10_000_000,
    )
    assert label_p == "loso fold 0 train-standardized"
    assert len(after_p) == 32
    assert {"train", "val", "test"} & {r["role"] for r in after_p}


def test_page8_apptest_renders_cleanly_with_norm_keys() -> None:
    """Page 8 renders cleanly with zero exceptions and namespaced norm_* session keys."""
    page_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "samav"
        / "ui"
        / "pages"
        / "08_baseline_normalization.py"
    )
    at = AppTest.from_file(str(page_path), default_timeout=20)
    at.run()
    assert not at.exception
    assert "norm_last_context" in at.session_state
    assert "norm_last_error" in at.session_state
    assert "norm_last_banner" in at.session_state
