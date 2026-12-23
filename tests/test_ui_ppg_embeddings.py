"""Offline unit & Streamlit AppTest suite for Page 7 (07_ppg_embeddings.py)."""

import shutil
from pathlib import Path

import numpy as np
import pytest

from samav.config.loader import ConfigLoadRequest, load_config, resolve_default_config_dir
from samav.embeddings.ppg_pipeline import PpgEmbeddingRequest, run_ppg_embedding_pipeline
from samav.ui.ppg_embeddings_helpers import (
    build_subject_norm_rows,
    check_ppg_local_execution_policy,
    compute_pca_2d,
    default_dry_run_for_backend,
    format_arousal_label,
    format_ppg_cli_command,
    format_ppg_empty_state_message,
    load_ppg_window_embeddings_with_manifest,
    stat_token,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
PAGE_PATH = REPO_ROOT / "src" / "samav" / "ui" / "pages" / "07_ppg_embeddings.py"


def test_ppg_ui_helper_contracts() -> None:
    """Verify arousal labels, CLI formatting, dry-run defaults, GPU guard, and PCA."""
    assert default_dry_run_for_backend("colab") is True
    assert default_dry_run_for_backend("aws_spot") is True
    assert default_dry_run_for_backend("local") is False

    assert format_arousal_label(1) == "High Arousal (1)"
    assert format_arousal_label(0) == "Low Arousal (0)"
    assert format_arousal_label(True) == "Unknown"
    assert format_arousal_label(None) == "Unknown"
    assert format_arousal_label("1") == "High Arousal (1)"
    assert format_arousal_label("0") == "Low Arousal (0)"

    assert (
        format_ppg_cli_command(
            dataset="deap",
            encoder="normwear2",
            backend="colab",
            synthetic=False,
        )
        == "uv run --frozen --extra gpu samav embed ppg deap --encoder normwear2 --backend colab"
    )
    assert (
        format_ppg_cli_command(
            dataset="deap",
            encoder="mock",
            backend="local",
            synthetic=True,
            force=True,
            skip_cloud=True,
        )
        == "uv run samav embed ppg deap --encoder mock --backend local "
        "--synthetic --force --skip-cloud"
    )

    allowed_mock, msg_mock = check_ppg_local_execution_policy(
        encoder="mock",
        dataset="deap",
        synthetic=True,
    )
    assert allowed_mock is True
    assert msg_mock is None

    allowed_no_gpu, msg_no_gpu = check_ppg_local_execution_policy(
        encoder="normwear2",
        dataset="deap",
        synthetic=False,
        gpu_installed=False,
    )
    assert allowed_no_gpu is False
    assert msg_no_gpu is not None
    assert "[gpu]" in msg_no_gpu
    assert "scipy" in msg_no_gpu
    assert "uv run --frozen --extra gpu samav embed ppg deap --encoder normwear2" in msg_no_gpu

    allowed_gpu, msg_gpu = check_ppg_local_execution_policy(
        encoder="normwear2",
        dataset="deap",
        synthetic=False,
        gpu_installed=True,
    )
    assert allowed_gpu is False
    assert msg_gpu is not None
    assert "samav embed ppg deap --encoder normwear2" in msg_gpu

    empty_msg = format_ppg_empty_state_message(
        dataset="deap",
        encoder="normwear2",
        synthetic=False,
    )
    assert "deap" in empty_msg and "normwear2" in empty_msg
    assert "compute.gdrive_cache_dir=/content/drive/MyDrive/samav_cache" in empty_msg

    empty_synth_msg = format_ppg_empty_state_message(
        dataset="deap",
        encoder="normwear2",
        synthetic=True,
    )
    assert "--backend local --synthetic" in empty_synth_msg
    assert "--backend colab --synthetic" not in empty_synth_msg

    rng = np.random.default_rng(11)
    mat = rng.standard_normal((24, 16)).astype(np.float32)
    coords_a, ratios_a = compute_pca_2d(mat, seed=42)
    coords_b, ratios_b = compute_pca_2d(mat, seed=42)
    assert coords_a.shape == (24, 2)
    assert np.allclose(coords_a, coords_b)
    assert ratios_a == ratios_b


def test_ppg_manifest_join_and_stat_tokens(
    synthetic_deap_processed_env: Path,
    tmp_path: Path,
) -> None:
    """Verify arousal_bin + quadrant manifest join and lstat token invalidation."""
    cfg = load_config(
        ConfigLoadRequest(
            config_dir=resolve_default_config_dir(),
            overrides=(
                f"paths.data_dir={synthetic_deap_processed_env.as_posix()}",
                "embeddings=ppg_mock",
            ),
        )
    )
    out_dir = tmp_path / "ppg_ui_emb"
    report = run_ppg_embedding_pipeline(
        PpgEmbeddingRequest(
            config=cfg,
            synthetic=True,
            skip_cloud=True,
            skip_dvc=True,
            data_dir=synthetic_deap_processed_env,
            embeddings_dir=out_dir,
            repo_root=REPO_ROOT,
        )
    )
    rows = build_subject_norm_rows(report)
    assert len(rows) == 4
    assert "baseline_window_centroid_cosine" in rows[0]

    matrix, meta_rows, dim_stds = load_ppg_window_embeddings_with_manifest(
        embeddings_dir=out_dir,
        processed_dir=synthetic_deap_processed_env / "synthetic" / "processed" / "deap",
        embedding_dim=64,
    )
    assert matrix.shape == (640, 64)
    assert dim_stds.shape == (64,)
    assert len(meta_rows) == 640
    assert {r["arousal_bin"] for r in meta_rows}.issubset({"Low Arousal (0)", "High Arousal (1)"})
    assert all(r["quadrant"] in {"HAHV", "HALV", "LAHV", "LALV"} for r in meta_rows)

    tok_missing = stat_token("win", tmp_path / "missing.parquet")
    assert tok_missing == ("win", False, None, None)


def test_ui_page7_empty_extract_arousal_pca_and_context_switch(
    synthetic_deap_processed_env: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Page 7 empty state, mock extraction, arousal_bin PCA toggle, and context clear."""
    st_testing = pytest.importorskip("streamlit.testing.v1")
    data_dir = tmp_path / "ui_ppg_data"
    shutil.copytree(
        synthetic_deap_processed_env / "synthetic" / "processed" / "deap",
        data_dir / "synthetic" / "processed" / "deap",
    )
    monkeypatch.setenv("SAMAV_DATA_DIR", data_dir.as_posix())

    at = st_testing.AppTest.from_file(str(PAGE_PATH), default_timeout=120)
    at.run()
    assert not at.exception
    assert any("No cached synthetic PPG embeddings found" in el.value for el in at.info)

    run_btn = next(b for b in at.button if b.key == "ppg_embed_run_btn")
    run_btn.click().run()
    assert not at.exception
    assert any("Extracted & verified 640 windows" in el.value for el in at.success)
    assert len(at.metric) >= 8

    # Switch PCA color_by to arousal_bin and quadrant.
    pca_radio = next(r for r in at.radio if r.key == "ppg_embed_pca_color_by")
    pca_radio.set_value("arousal_bin").run()
    assert not at.exception
    pca_radio = next(r for r in at.radio if r.key == "ppg_embed_pca_color_by")
    pca_radio.set_value("quadrant").run()
    assert not at.exception

    # Switch to normwear2 on local backend -> stale banner clears, clicking shows CLI guard error.
    enc_box = next(s for s in at.selectbox if s.key == "ppg_embed_encoder")
    enc_box.select("normwear2").run()
    assert not at.exception
    assert not at.success
    run_btn = next(b for b in at.button if b.key == "ppg_embed_run_btn")
    run_btn.click().run()
    assert not at.exception
    assert any("samav embed ppg deap --encoder normwear2" in el.value for el in at.error)

    # Switch to colab backend -> dry-run defaults True and stale error clears.
    backend_box = next(s for s in at.selectbox if s.key == "ppg_embed_backend")
    backend_box.select("colab").run()
    assert not at.exception
    assert not at.error
    dry_chk = next(c for c in at.checkbox if c.key == "ppg_embed_dry_run")
    assert dry_chk.value is True

    # Switch Mode from Synthetic to Real -> ppg_embed_skip_cloud resets to False.
    mode_radio = next(r for r in at.radio if r.key == "ppg_embed_mode")
    mode_radio.set_value("Real").run()
    assert not at.exception
    skip_chk = next(c for c in at.checkbox if c.key == "ppg_embed_skip_cloud")
    assert skip_chk.value is False
