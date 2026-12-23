"""Offline unit & Streamlit AppTest suite for Page 6 (06_eeg_embeddings.py)."""

import shutil
from pathlib import Path

import numpy as np
import pytest

from samav.config.loader import ConfigLoadRequest, load_config, resolve_default_config_dir
from samav.embeddings.eeg_pipeline import EegEmbeddingRequest, run_eeg_embedding_pipeline
from samav.ui.eeg_embeddings_helpers import (
    build_subject_norm_rows,
    check_local_execution_policy,
    compute_pca_2d,
    default_dry_run_for_backend,
    format_empty_state_message,
    stat_token,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
PAGE_PATH = REPO_ROOT / "src" / "samav" / "ui" / "pages" / "06_eeg_embeddings.py"


def test_ui_helper_contracts() -> None:
    """Verify dry-run defaults, PCA determinism, GPU extra guard, and empty-state text."""
    assert default_dry_run_for_backend("colab") is True
    assert default_dry_run_for_backend("aws_spot") is True
    assert default_dry_run_for_backend("local") is False

    allowed_mock, msg_mock = check_local_execution_policy(
        encoder="mock",
        dataset="deap",
        synthetic=True,
    )
    assert allowed_mock is True
    assert msg_mock is None

    allowed_luna_no_gpu, msg_no_gpu = check_local_execution_policy(
        encoder="luna",
        dataset="deap",
        synthetic=False,
        gpu_installed=False,
    )
    assert allowed_luna_no_gpu is False
    assert msg_no_gpu is not None
    assert "[gpu]" in msg_no_gpu
    assert "uv run --frozen --extra gpu samav embed eeg deap --encoder luna" in msg_no_gpu

    allowed_reve_gpu, msg_gpu = check_local_execution_policy(
        encoder="reve",
        dataset="deap",
        synthetic=False,
        gpu_installed=True,
    )
    assert allowed_reve_gpu is False
    assert msg_gpu is not None
    assert "samav embed eeg deap --encoder reve" in msg_gpu

    empty_msg = format_empty_state_message(dataset="deap", encoder="luna", synthetic=False)
    assert "deap" in empty_msg and "luna" in empty_msg

    rng = np.random.default_rng(7)
    mat = rng.standard_normal((24, 16)).astype(np.float32)
    coords_a, ratios_a = compute_pca_2d(mat, seed=42)
    coords_b, ratios_b = compute_pca_2d(mat, seed=42)
    assert coords_a.shape == (24, 2)
    assert np.allclose(coords_a, coords_b)
    assert ratios_a == ratios_b
    assert 0.0 <= ratios_a[0] <= 1.0
    assert 0.0 <= ratios_a[1] <= 1.0

    with pytest.raises(ValueError, match="at least 2 rows"):
        compute_pca_2d(np.ones((1, 16), dtype=np.float32), seed=42)
    with pytest.raises(ValueError, match="at least 2 rows"):
        compute_pca_2d(np.ones((4, 1), dtype=np.float32), seed=42)


def test_stat_token_invalidation(tmp_path: Path) -> None:
    """Verify lstat token changes when a file is created or modified."""
    f = tmp_path / "dummy.parquet"
    tok_missing = stat_token("win", f)
    assert tok_missing == ("win", False, None, None)

    f.write_bytes(b"1234")
    tok1 = stat_token("win", f)
    assert tok1[3] == 4

    f.write_bytes(b"12345678")
    tok2 = stat_token("win", f)
    assert tok2 != tok1
    assert tok2[3] == 8


def test_subject_norm_rows(synthetic_deap_processed_env: Path, tmp_path: Path) -> None:
    cfg = load_config(
        ConfigLoadRequest(
            config_dir=resolve_default_config_dir(),
            overrides=(
                f"paths.data_dir={synthetic_deap_processed_env.as_posix()}",
                "embeddings=eeg_mock",
            ),
        )
    )
    report = run_eeg_embedding_pipeline(
        EegEmbeddingRequest(
            config=cfg,
            synthetic=True,
            skip_cloud=True,
            skip_dvc=True,
            data_dir=synthetic_deap_processed_env,
            embeddings_dir=tmp_path / "norm_df_emb",
            repo_root=REPO_ROOT,
        )
    )
    rows = build_subject_norm_rows(report)
    assert len(rows) == 4
    assert "baseline_window_centroid_cosine" in rows[0]
    assert "window_l2_norm_mean" in rows[0]


def test_ui_page6_empty_extract_and_context_switch(
    synthetic_deap_processed_env: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Page 6 empty state, mock extraction, local luna guard, and stale-state clear."""
    st_testing = pytest.importorskip("streamlit.testing.v1")
    data_dir = tmp_path / "ui_data"
    shutil.copytree(
        synthetic_deap_processed_env / "synthetic" / "processed" / "deap",
        data_dir / "synthetic" / "processed" / "deap",
    )
    monkeypatch.setenv("SAMAV_DATA_DIR", data_dir.as_posix())

    at = st_testing.AppTest.from_file(str(PAGE_PATH), default_timeout=120)
    at.run()
    assert not at.exception
    assert any("No cached synthetic EEG embeddings found" in el.value for el in at.info)

    # Trigger mock extraction on local backend.
    run_btn = next(b for b in at.button if b.key == "embed_run_btn")
    run_btn.click().run()
    assert not at.exception
    assert any("Extracted & verified 640 windows" in el.value for el in at.success)
    assert len(at.metric) >= 8

    # Switch to luna on local backend -> stale banner clears, clicking shows CLI guard error.
    enc_box = next(s for s in at.selectbox if s.key == "embed_encoder")
    enc_box.select("luna").run()
    assert not at.exception
    assert not at.success
    run_btn = next(b for b in at.button if b.key == "embed_run_btn")
    run_btn.click().run()
    assert not at.exception
    assert any("samav embed eeg deap --encoder luna" in el.value for el in at.error)

    # Switch to colab backend -> dry-run defaults True and stale error clears.
    backend_box = next(s for s in at.selectbox if s.key == "embed_backend")
    backend_box.select("colab").run()
    assert not at.exception
    assert not at.error
    dry_chk = next(c for c in at.checkbox if c.key == "embed_dry_run")
    assert dry_chk.value is True

    # Switch Mode from Synthetic to Real -> embed_skip_cloud resets to False.
    mode_radio = next(r for r in at.radio if r.key == "embed_mode")
    mode_radio.set_value("Real").run()
    assert not at.exception
    skip_chk = next(c for c in at.checkbox if c.key == "embed_skip_cloud")
    assert skip_chk.value is False
