"""Offline tests for Workbench Page 8 helpers and Streamlit AppTest render check."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from samav.config.loader import ConfigLoadRequest, load_config, resolve_default_config_dir
from samav.config.schema import SamavConfig
from samav.errors import NormalizationError
from samav.normalization.pipeline import NormalizationPipelineRequest, run_normalization_pipeline
from samav.normalization.schemas import NORMALIZATION_AUDIT_FILENAME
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
    st_testing = pytest.importorskip("streamlit.testing.v1")
    page_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "samav"
        / "ui"
        / "pages"
        / "08_baseline_normalization.py"
    )
    at = st_testing.AppTest.from_file(str(page_path), default_timeout=20)
    at.run()
    assert not at.exception
    assert "norm_last_context" in at.session_state
    assert "norm_last_error" in at.session_state
    assert "norm_last_banner" in at.session_state


def test_page8_apptest_populated_corrupt_and_context_switch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    norm_workspace_factory: _WorkspaceFactory,
) -> None:
    """Verify populated render, corrupt-audit error display (B-2), and context switch (B-9)."""
    st_testing = pytest.importorskip("streamlit.testing.v1")
    cfg, data_dir, proc_dir, splits_dir, emb_dir, norm_dir = norm_workspace_factory(
        tmp_path / "ui_pop",
        modality="eeg",
        encoder_name="mock",
    )
    run_normalization_pipeline(
        NormalizationPipelineRequest(
            config=cfg,
            dataset="deap",
            modality="eeg",
            encoder_name="mock",
            synthetic=True,
            skip_cloud=True,
            skip_dvc=True,
            data_dir=data_dir,
            processed_dir=proc_dir,
            splits_dir=splits_dir,
            embeddings_dir=emb_dir,
            normalized_dir=norm_dir,
        )
    )
    real_load = load_config

    def _patched_load(req: ConfigLoadRequest) -> SamavConfig:
        base = real_load(
            ConfigLoadRequest(
                config_dir=resolve_default_config_dir(),
                overrides=(
                    *req.overrides,
                    "embeddings.embedding_dim=8",
                    "splits.k_folds=3",
                    "splits.loso_folds=3",
                    "splits.lso_folds=3",
                    "splits.bi_disjoint_folds=3",
                    "splits.require_both_classes=false",
                ),
            )
        )
        return base.model_copy(
            update={"paths": base.paths.model_copy(update={"data_dir": data_dir})}
        )

    monkeypatch.setattr("samav.config.loader.load_config", _patched_load)

    page_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "samav"
        / "ui"
        / "pages"
        / "08_baseline_normalization.py"
    )
    at = st_testing.AppTest.from_file(str(page_path), default_timeout=20)
    at.run()
    assert not at.exception
    assert len(at.metric) == 5
    assert len(at.dataframe) == 1

    # Switch encoder while skip_cloud manually toggled: must clear banner/error, preserve flag
    at.session_state["norm_last_error"] = "stale error"
    at.session_state["norm_last_banner"] = "stale banner"
    at.session_state["norm_skip_cloud"] = False
    at.selectbox(key="norm_eeg_encoder").set_value("luna").run()
    assert not at.exception
    assert at.session_state["norm_last_error"] is None
    assert at.session_state["norm_last_banner"] is None
    assert at.session_state["norm_skip_cloud"] is False

    # Corrupt audit must render st.error rather than empty-state st.info
    audit_path = norm_dir / NORMALIZATION_AUDIT_FILENAME
    audit_path.write_text("{corrupt-json", encoding="utf-8")
    at_bad = st_testing.AppTest.from_file(str(page_path), default_timeout=20)
    at_bad.run()
    assert not at_bad.exception
    assert len(at_bad.error) >= 1
    assert "corrupt" not in " ".join(i.value for i in at_bad.info).lower()

    # Null manifest column raises NormalizationError instead of TypeError
    manifest_path = proc_dir / "manifest.parquet"
    m_tbl = pq.read_table(manifest_path)
    null_quad = pa.array([None] * m_tbl.num_rows, type=pa.string())
    m_bad = m_tbl.set_column(
        m_tbl.schema.get_field_index("quadrant"),
        pa.field("quadrant", pa.string(), nullable=True),
        null_quad,
    )
    pq.write_table(m_bad, manifest_path)
    with pytest.raises(NormalizationError, match="null value"):
        load_before_after_pca_bundle(
            embeddings_dir=emb_dir,
            normalized_dir=norm_dir,
            processed_dir=proc_dir,
            splits_dir=splits_dir,
            embedding_dim=8,
            centered_artifacts_emitted=True,
            apply_zscore_view=False,
            protocol="loso",
            fold_id=0,
            seed=42,
            max_parquet_bytes=10_000_000,
            max_manifest_bytes=10_000_000,
        )
