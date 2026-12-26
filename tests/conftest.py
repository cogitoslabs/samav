"""Shared session-scoped pytest fixtures for SAMAV offline test suites."""

import shutil
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from samav.compute.base import HardwareTelemetry
from samav.compute.runtime import atomic_write_json, utc_now_iso
from samav.config.loader import ConfigLoadRequest, load_config, resolve_default_config_dir
from samav.config.schema import EncoderName, Modality, SamavConfig
from samav.data.pipeline import DeapPipelineRequest, run_deap_pipeline
from samav.embeddings._shards import atomic_write_parquet
from samav.embeddings.base import (
    BASELINE_EMBEDDINGS_FILENAME,
    EMBEDDING_AUDIT_FILENAME,
    WINDOW_EMBEDDINGS_FILENAME,
    EmbeddingAuditReport,
    compute_encoder_config_hash,
)
from samav.embeddings.verifier import (
    build_baseline_arrow_schema,
    build_window_arrow_schema,
    compute_file_sha256,
    compute_window_ids_sha256,
)
from samav.features.cache import extract_or_load_classical_features
from samav.splits.pipeline import SplitsPipelineRequest, run_splits_pipeline
from samav.utils.provenance import get_git_sha, hash_config


def _create_norm_workspace(
    root: Path,
    *,
    modality: Modality = "eeg",
    encoder_name: EncoderName = "mock",
    n_subjects: int = 4,
    n_trials: int = 4,
    windows_per_trial: int = 2,
    embedding_dim: int = 8,
    subject_offset_scale: float = 10.0,
    constant_dim: int | None = None,
    constant_dim_test_spike: bool = False,
    extra_overrides: tuple[str, ...] = (),
    seed: int = 42,
) -> tuple[SamavConfig, Path, Path, Path, Path, Path]:
    """Create a complete offline synthetic workspace (manifest, splits, embeddings)."""
    rng = np.random.default_rng(seed)
    data_dir = root / "data"
    processed_dir = data_dir / "synthetic" / "processed" / "deap"
    splits_dir = data_dir / "synthetic" / "splits" / "deap"
    emb_dir = data_dir / "synthetic" / "embeddings" / "deap" / modality / encoder_name
    norm_dir = data_dir / "synthetic" / "normalized" / "deap" / modality / encoder_name
    processed_dir.mkdir(parents=True, exist_ok=True)
    emb_dir.mkdir(parents=True, exist_ok=True)

    wids: list[int] = []
    sids: list[str] = []
    stims: list[int] = []
    trials: list[int] = []
    widxs: list[int] = []
    vals: list[int] = []
    aros: list[int] = []
    quads: list[str] = []
    is_neut_aro: list[bool] = []
    wid = 0
    for s_idx in range(n_subjects):
        sid = f"s{s_idx + 1:02d}"
        for t_idx in range(n_trials):
            stim_id = t_idx + 1
            val_b = 1 if (t_idx % 2 == 0) else 0
            aro_b = 1 if ((t_idx // 2) % 2 == 0) else 0
            quad = "HAHV" if (aro_b and val_b) else "HALV" if aro_b else "LAHV" if val_b else "LALV"
            neutral_flag = aro_b == 0
            for w_idx in range(windows_per_trial):
                wids.append(wid)
                sids.append(sid)
                stims.append(stim_id)
                trials.append(t_idx)
                widxs.append(w_idx)
                vals.append(val_b)
                aros.append(aro_b)
                quads.append(quad)
                is_neut_aro.append(neutral_flag)
                wid += 1

    manifest_tbl = pa.table(
        {
            "window_id": pa.array(wids, type=pa.int64()),
            "subject_id": pa.array(sids, type=pa.string()),
            "stimulus_id": pa.array(stims, type=pa.int32()),
            "trial_idx": pa.array(trials, type=pa.int32()),
            "window_idx": pa.array(widxs, type=pa.int32()),
            "valence_bin": pa.array(vals, type=pa.int8()),
            "arousal_bin": pa.array(aros, type=pa.int8()),
            "quadrant": pa.array(quads, type=pa.string()),
            "is_neutral_arousal": pa.array(is_neut_aro, type=pa.bool_()),
        }
    )
    manifest_path = processed_dir / "manifest.parquet"
    pq.write_table(manifest_tbl, manifest_path)

    cfg = load_config(
        ConfigLoadRequest(
            config_dir=resolve_default_config_dir(),
            overrides=(
                "dataset=deap",
                f"embeddings={modality}_{encoder_name}",
                f"embeddings.embedding_dim={embedding_dim}",
                "splits.k_folds=3",
                "splits.loso_folds=3",
                "splits.lso_folds=3",
                "splits.bi_disjoint_folds=3",
                "splits.require_both_classes=false",
                *extra_overrides,
            ),
        )
    )
    assert cfg.dataset is not None and cfg.embeddings is not None

    run_splits_pipeline(
        SplitsPipelineRequest(
            config=cfg,
            dataset="deap",
            data_dir=data_dir,
            processed_dir=processed_dir,
            splits_dir=splits_dir,
            synthetic=True,
            skip_cloud=True,
            skip_dvc=True,
        )
    )

    subj_offsets = {
        f"s{s_idx + 1:02d}": rng.normal(loc=0.0, scale=subject_offset_scale, size=embedding_dim)
        for s_idx in range(n_subjects)
    }

    win_mat = np.zeros((len(wids), embedding_dim), dtype=np.float32)
    for row_i, (sid, aro_b) in enumerate(zip(sids, aros, strict=True)):
        emotion_shift = 0.8 if aro_b == 1 else -0.8
        vec = subj_offsets[sid] + rng.normal(loc=emotion_shift, scale=0.4, size=embedding_dim)
        win_mat[row_i] = vec.astype(np.float32)

    base_sids: list[str] = []
    base_trials: list[int] = []
    base_rows: list[np.ndarray] = []
    for s_idx in range(n_subjects):
        sid = f"s{s_idx + 1:02d}"
        for t_idx in range(n_trials):
            base_sids.append(sid)
            base_trials.append(t_idx)
            vec = subj_offsets[sid] + rng.normal(loc=0.0, scale=0.05, size=embedding_dim)
            base_rows.append(vec.astype(np.float32))
    base_mat = np.vstack(base_rows)

    if constant_dim is not None:
        win_mat[:, constant_dim] = 0.0
        base_mat[:, constant_dim] = 0.0
        if constant_dim_test_spike:
            last_sid = f"s{n_subjects:02d}"
            for row_i, sid in enumerate(sids):
                if sid == last_sid:
                    win_mat[row_i, constant_dim] = 5.0

    win_tbl = pa.Table.from_arrays(
        [
            pa.array(wids, type=pa.int64()),
            pa.array(sids, type=pa.string()),
            pa.array([int(t) for t in trials], type=pa.int64()),
            pa.array([int(w) for w in widxs], type=pa.int64()),
            *(pa.array(win_mat[:, d], type=pa.float32()) for d in range(embedding_dim)),
        ],
        schema=build_window_arrow_schema(embedding_dim),
    )
    base_tbl = pa.Table.from_arrays(
        [
            pa.array(base_sids, type=pa.string()),
            pa.array(base_trials, type=pa.int64()),
            *(pa.array(base_mat[:, d], type=pa.float32()) for d in range(embedding_dim)),
        ],
        schema=build_baseline_arrow_schema(embedding_dim),
    )
    atomic_write_parquet(win_tbl, emb_dir / WINDOW_EMBEDDINGS_FILENAME)
    atomic_write_parquet(base_tbl, emb_dir / BASELINE_EMBEDDINGS_FILENAME)

    manifest_sha = compute_file_sha256(manifest_path)
    window_ids_sha = compute_window_ids_sha256(wids)
    emb_audit = EmbeddingAuditReport(
        dataset="deap",
        modality="eeg" if modality == "eeg" else "ppg",
        is_synthetic=True,
        generated_at_utc=utc_now_iso(),
        git_sha=get_git_sha(),
        config_hash=hash_config(cfg),
        encoder_config_hash=compute_encoder_config_hash(cfg.embeddings),
        manifest_sha256=manifest_sha,
        window_ids_sha256=window_ids_sha,
        encoder_name=encoder_name,
        embedding_dim=embedding_dim,
        target_sample_rate_hz=cfg.embeddings.target_sample_rate_hz,
        pooling_mode=cfg.embeddings.pooling_mode,
        expected_subjects=n_subjects,
        actual_subjects=n_subjects,
        expected_windows=len(wids),
        actual_windows=len(wids),
        expected_baselines=len(base_sids),
        actual_baselines=len(base_sids),
        window_nan_inf_count=0,
        baseline_nan_inf_count=0,
        window_median_dim_std=float(np.median(np.std(win_mat, axis=0))),
        baseline_median_dim_std=float(np.median(np.std(base_mat, axis=0))),
        min_median_dim_std=cfg.embeddings.min_median_dim_std,
        constant_subject_count=0,
        collapsed_subjects=(),
        window_min_l2_norm=float(np.min(np.linalg.norm(win_mat, axis=1))),
        window_l2_norm_mean=float(np.mean(np.linalg.norm(win_mat, axis=1))),
        window_l2_norm_std=float(np.std(np.linalg.norm(win_mat, axis=1))),
        baseline_min_l2_norm=float(np.min(np.linalg.norm(base_mat, axis=1))),
        baseline_l2_norm_mean=float(np.mean(np.linalg.norm(base_mat, axis=1))),
        baseline_l2_norm_std=float(np.std(np.linalg.norm(base_mat, axis=1))),
        baseline_window_centroid_cosine_mean=0.9,
        baseline_window_norm_ratio_mean=1.0,
        subject_summaries=(),
        backend="local",
        hardware_telemetry=HardwareTelemetry(
            device="cpu",
            cuda_available=False,
            amp_dtype="float32",
            python_version="3.12",
        ),
        total_subjects=n_subjects,
        computed_subjects=n_subjects,
        skipped_subjects=0,
        elapsed_sec=0.1,
        windows_per_sec=float(len(wids)) / 0.1,
        dvc_status="skipped",
        passed=True,
    )
    atomic_write_json(emb_dir / EMBEDDING_AUDIT_FILENAME, emb_audit)
    return cfg, data_dir, processed_dir, splits_dir, emb_dir, norm_dir


@pytest.fixture
def norm_workspace_factory() -> Callable[..., tuple[SamavConfig, Path, Path, Path, Path, Path]]:
    """Return factory creating isolated synthetic normalization workspaces."""
    return _create_norm_workspace


@pytest.fixture(scope="session")
def synthetic_deap_processed_env(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Create one 4-subject synthetic canonical DEAP dataset (biosignal/mne-free)."""
    data_dir = tmp_path_factory.mktemp("deap_processed_env")
    cfg = load_config(
        ConfigLoadRequest(
            config_dir=resolve_default_config_dir(),
            overrides=(f"paths.data_dir={data_dir.as_posix()}",),
        )
    )
    run_deap_pipeline(DeapPipelineRequest(config=cfg, synthetic=True, subjects=4, skip_cloud=True))
    raw_dir = data_dir / "synthetic" / "raw"
    if raw_dir.exists():
        shutil.rmtree(raw_dir)
    return data_dir


@pytest.fixture(scope="session")
def synthetic_deap_classical_env(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Create one 4-subject synthetic DEAP dataset + splits + cached features per session.

    Removes unused raw `.dat` pickles (~577 MB) immediately after canonical processing so
    temp disk usage stays small (~162 MB instead of >3.6 GB across repeated test setups).
    """
    data_dir = tmp_path_factory.mktemp("deap_classical_env")
    cfg = load_config(
        ConfigLoadRequest(
            config_dir=resolve_default_config_dir(),
            overrides=(f"paths.data_dir={data_dir.as_posix()}", "splits.k_folds=4"),
        )
    )
    data_res = run_deap_pipeline(
        DeapPipelineRequest(config=cfg, synthetic=True, subjects=4, skip_cloud=True)
    )
    raw_dir = data_dir / "synthetic" / "raw"
    if raw_dir.exists():
        shutil.rmtree(raw_dir)

    run_splits_pipeline(
        SplitsPipelineRequest(
            config=cfg,
            dataset="deap",
            synthetic=True,
            skip_cloud=True,
            skip_dvc=True,
        )
    )
    assert cfg.baselines is not None
    extract_or_load_classical_features(
        data_res.processed_dir,
        data_dir / "synthetic" / "features" / "deap",
        cfg.baselines,
        dataset="deap",
        is_synthetic=True,
    )
    return data_dir
