"""Adversarial 5-gate tests proving verifier.py catches leakage, drift, stale files & NaNs."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from samav.config.schema import SamavConfig
from samav.embeddings._shards import atomic_write_parquet
from samav.embeddings.base import EMBEDDING_AUDIT_FILENAME, WINDOW_EMBEDDINGS_FILENAME
from samav.normalization.pipeline import NormalizationPipelineRequest, run_normalization_pipeline
from samav.normalization.schemas import (
    FOLD_STATS_FILENAME,
    NORMALIZATION_AUDIT_FILENAME,
    SUBJECT_CENTROIDS_FILENAME,
    WINDOW_EMBEDDINGS_CENTERED_FILENAME,
)
from samav.normalization.verifier import verify_normalization

_WorkspaceFactory = Callable[..., tuple[SamavConfig, Path, Path, Path, Path, Path]]


def test_gate1_missing_stale_audit_and_hash_drift(
    tmp_path: Path,
    norm_workspace_factory: _WorkspaceFactory,
) -> None:
    """Gate 1 catches stale centered files when disabled, failed upstream audit & hash drift."""
    cfg, data_dir, processed_dir, splits_dir, emb_dir, norm_dir = norm_workspace_factory(
        tmp_path,
        modality="ppg",
        encoder_name="mock",
    )
    assert cfg.dataset is not None and cfg.splits is not None and cfg.normalization is not None
    run_normalization_pipeline(
        NormalizationPipelineRequest(
            config=cfg,
            dataset="deap",
            modality="ppg",
            encoder_name="mock",
            synthetic=True,
            skip_cloud=True,
            skip_dvc=True,
            data_dir=data_dir,
            processed_dir=processed_dir,
            splits_dir=splits_dir,
            embeddings_dir=emb_dir,
            normalized_dir=norm_dir,
        )
    )

    stale_file = norm_dir / WINDOW_EMBEDDINGS_CENTERED_FILENAME
    stale_file.write_bytes(b"stale")
    res_stale = verify_normalization(
        normalized_dir=norm_dir,
        processed_dir=processed_dir,
        splits_dir=splits_dir,
        embeddings_dir=emb_dir,
        dataset_cfg=cfg.dataset,
        splits_cfg=cfg.splits,
        norm_cfg=cfg.normalization,
        embeddings_cfg=cfg.embeddings,
        modality="ppg",
        encoder_name="mock",
        is_synthetic=True,
    )
    assert res_stale.passed is False
    assert any("stale artifact" in e.lower() for e in res_stale.errors)
    stale_file.unlink()

    audit_path = norm_dir / NORMALIZATION_AUDIT_FILENAME
    audit_json = json.loads(audit_path.read_text("utf-8"))
    orig_win_sha = audit_json["window_embeddings_sha256"]
    audit_json["window_embeddings_sha256"] = "0" * 64
    audit_path.write_text(json.dumps(audit_json), encoding="utf-8")
    res_drift = verify_normalization(
        normalized_dir=norm_dir,
        processed_dir=processed_dir,
        splits_dir=splits_dir,
        embeddings_dir=emb_dir,
        dataset_cfg=cfg.dataset,
        splits_cfg=cfg.splits,
        norm_cfg=cfg.normalization,
        embeddings_cfg=cfg.embeddings,
        modality="ppg",
        encoder_name="mock",
        is_synthetic=True,
    )
    assert res_drift.passed is False
    assert any("window_embeddings_sha256 drift" in e for e in res_drift.errors)
    audit_json["window_embeddings_sha256"] = orig_win_sha
    audit_path.write_text(json.dumps(audit_json), encoding="utf-8")

    emb_audit_path = emb_dir / EMBEDDING_AUDIT_FILENAME
    emb_json = json.loads(emb_audit_path.read_text("utf-8"))
    emb_json["passed"] = False
    emb_audit_path.write_text(json.dumps(emb_json), encoding="utf-8")
    res_up = verify_normalization(
        normalized_dir=norm_dir,
        processed_dir=processed_dir,
        splits_dir=splits_dir,
        embeddings_dir=emb_dir,
        dataset_cfg=cfg.dataset,
        splits_cfg=cfg.splits,
        norm_cfg=cfg.normalization,
        embeddings_cfg=cfg.embeddings,
        modality="ppg",
        encoder_name="mock",
        is_synthetic=True,
    )
    assert res_up.passed is False
    assert any("did not pass" in e for e in res_up.errors)


def test_gate2_nan_inf_and_std_below_eps(
    tmp_path: Path,
    norm_workspace_factory: _WorkspaceFactory,
) -> None:
    """Gate 2 catches NaN/Inf values and std below zscore_eps."""
    cfg, data_dir, processed_dir, splits_dir, emb_dir, norm_dir = norm_workspace_factory(
        tmp_path,
        modality="ppg",
        encoder_name="mock",
    )
    assert cfg.dataset is not None and cfg.splits is not None and cfg.normalization is not None
    run_normalization_pipeline(
        NormalizationPipelineRequest(
            config=cfg,
            dataset="deap",
            modality="ppg",
            encoder_name="mock",
            synthetic=True,
            skip_cloud=True,
            skip_dvc=True,
            data_dir=data_dir,
            processed_dir=processed_dir,
            splits_dir=splits_dir,
            embeddings_dir=emb_dir,
            normalized_dir=norm_dir,
        )
    )
    fs_path = norm_dir / FOLD_STATS_FILENAME
    fs_tbl = pq.read_table(fs_path)
    orig_bytes = fs_path.read_bytes()

    bad_mean = fs_tbl.column("mean_0").to_numpy().copy()
    bad_mean[0] = np.float32("nan")
    nan_tbl = fs_tbl.set_column(
        fs_tbl.schema.get_field_index("mean_0"),
        pa.field("mean_0", pa.float32(), nullable=False),
        pa.array(bad_mean, type=pa.float32()),
    )
    atomic_write_parquet(nan_tbl, fs_path)
    res_nan = verify_normalization(
        normalized_dir=norm_dir,
        processed_dir=processed_dir,
        splits_dir=splits_dir,
        embeddings_dir=emb_dir,
        dataset_cfg=cfg.dataset,
        splits_cfg=cfg.splits,
        norm_cfg=cfg.normalization,
        embeddings_cfg=cfg.embeddings,
        modality="ppg",
        encoder_name="mock",
        is_synthetic=True,
    )
    assert res_nan.passed is False
    assert any("NaN/Inf" in e for e in res_nan.errors)

    fs_path.write_bytes(orig_bytes)
    bad_std = fs_tbl.column("std_0").to_numpy().copy()
    bad_std[0] = np.float32(1e-12)
    low_std_tbl = fs_tbl.set_column(
        fs_tbl.schema.get_field_index("std_0"),
        pa.field("std_0", pa.float32(), nullable=False),
        pa.array(bad_std, type=pa.float32()),
    )
    atomic_write_parquet(low_std_tbl, fs_path)
    res_low = verify_normalization(
        normalized_dir=norm_dir,
        processed_dir=processed_dir,
        splits_dir=splits_dir,
        embeddings_dir=emb_dir,
        dataset_cfg=cfg.dataset,
        splits_cfg=cfg.splits,
        norm_cfg=cfg.normalization,
        embeddings_cfg=cfg.embeddings,
        modality="ppg",
        encoder_name="mock",
        is_synthetic=True,
    )
    assert res_low.passed is False
    assert any("zscore_eps" in e for e in res_low.errors)


def test_gate3_collapsed_subject_detected(
    tmp_path: Path,
    norm_workspace_factory: _WorkspaceFactory,
) -> None:
    """Gate 3 detects constant-vector collapsed subjects in centered embeddings."""
    cfg, data_dir, processed_dir, splits_dir, emb_dir, norm_dir = norm_workspace_factory(
        tmp_path,
        modality="eeg",
        encoder_name="mock",
    )
    assert cfg.dataset is not None and cfg.splits is not None and cfg.normalization is not None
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
            processed_dir=processed_dir,
            splits_dir=splits_dir,
            embeddings_dir=emb_dir,
            normalized_dir=norm_dir,
        )
    )
    c_path = norm_dir / WINDOW_EMBEDDINGS_CENTERED_FILENAME
    c_tbl = pq.read_table(c_path)
    sids = c_tbl.column("subject_id").to_pylist()
    cols = []
    for field in c_tbl.schema:
        if field.name.startswith("emb_"):
            arr = c_tbl.column(field.name).to_numpy().copy()
            for i, sid in enumerate(sids):
                if sid == "s01":
                    arr[i] = np.float32(0.5)
            cols.append(pa.array(arr, type=pa.float32()))
        else:
            cols.append(c_tbl.column(field.name))
    atomic_write_parquet(pa.Table.from_arrays(cols, schema=c_tbl.schema), c_path)
    res = verify_normalization(
        normalized_dir=norm_dir,
        processed_dir=processed_dir,
        splits_dir=splits_dir,
        embeddings_dir=emb_dir,
        dataset_cfg=cfg.dataset,
        splits_cfg=cfg.splits,
        norm_cfg=cfg.normalization,
        embeddings_cfg=cfg.embeddings,
        modality="eeg",
        encoder_name="mock",
        is_synthetic=True,
    )
    assert res.passed is False
    assert any("collapsed" in e.lower() and "s01" in e for e in res.errors)


def test_gate4_leakage_and_fallback_mismatch_caught(
    tmp_path: Path,
    norm_workspace_factory: _WorkspaceFactory,
) -> None:
    """Gate 4 catches val/test/high-arousal contamination and calibration_fallback_folds drift."""
    cfg, data_dir, processed_dir, splits_dir, emb_dir, norm_dir = norm_workspace_factory(
        tmp_path,
        modality="ppg",
        encoder_name="mock",
        n_subjects=6,
        n_trials=6,
        windows_per_trial=2,
        extra_overrides=("normalization.min_calibration_windows=2",),
    )
    assert cfg.dataset is not None and cfg.splits is not None and cfg.normalization is not None
    run_normalization_pipeline(
        NormalizationPipelineRequest(
            config=cfg,
            dataset="deap",
            modality="ppg",
            encoder_name="mock",
            synthetic=True,
            skip_cloud=True,
            skip_dvc=True,
            data_dir=data_dir,
            processed_dir=processed_dir,
            splits_dir=splits_dir,
            embeddings_dir=emb_dir,
            normalized_dir=norm_dir,
        )
    )
    fs_path = norm_dir / FOLD_STATS_FILENAME
    orig_fs_bytes = fs_path.read_bytes()
    fs_tbl = pq.read_table(fs_path)

    win_tbl = pq.read_table(emb_dir / WINDOW_EMBEDDINGS_FILENAME)
    leaky_mean = np.float32(np.mean(win_tbl.column("emb_0").to_numpy()))
    bad_mean = fs_tbl.column("mean_0").to_numpy().copy()
    bad_mean[0] = leaky_mean
    leaky_tbl = fs_tbl.set_column(
        fs_tbl.schema.get_field_index("mean_0"),
        pa.field("mean_0", pa.float32(), nullable=False),
        pa.array(bad_mean, type=pa.float32()),
    )
    atomic_write_parquet(leaky_tbl, fs_path)
    res_leak = verify_normalization(
        normalized_dir=norm_dir,
        processed_dir=processed_dir,
        splits_dir=splits_dir,
        embeddings_dir=emb_dir,
        dataset_cfg=cfg.dataset,
        splits_cfg=cfg.splits,
        norm_cfg=cfg.normalization,
        embeddings_cfg=cfg.embeddings,
        modality="ppg",
        encoder_name="mock",
        is_synthetic=True,
    )
    assert res_leak.passed is False
    assert any("possible leakage" in e for e in res_leak.errors)

    fs_path.write_bytes(orig_fs_bytes)
    audit_path = norm_dir / NORMALIZATION_AUDIT_FILENAME
    audit_json = json.loads(audit_path.read_text("utf-8"))
    audit_json["calibration_fallback_folds"] = [
        {
            "protocol": "loso",
            "fold_id": 0,
            "calm_window_count": 1,
            "all_train_window_count": 10,
        }
    ]
    audit_path.write_text(json.dumps(audit_json), encoding="utf-8")
    res_fb = verify_normalization(
        normalized_dir=norm_dir,
        processed_dir=processed_dir,
        splits_dir=splits_dir,
        embeddings_dir=emb_dir,
        dataset_cfg=cfg.dataset,
        splits_cfg=cfg.splits,
        norm_cfg=cfg.normalization,
        embeddings_cfg=cfg.embeddings,
        modality="ppg",
        encoder_name="mock",
        is_synthetic=True,
    )
    assert res_fb.passed is False
    assert any("calibration_fallback_folds mismatch" in e for e in res_fb.errors)


def test_gate5_tampered_centroid_caught(
    tmp_path: Path,
    norm_workspace_factory: _WorkspaceFactory,
) -> None:
    """Gate 5 catches tampered subject_centroids.parquet values."""
    cfg, data_dir, processed_dir, splits_dir, emb_dir, norm_dir = norm_workspace_factory(
        tmp_path,
        modality="eeg",
        encoder_name="mock",
    )
    assert cfg.dataset is not None and cfg.splits is not None and cfg.normalization is not None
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
            processed_dir=processed_dir,
            splits_dir=splits_dir,
            embeddings_dir=emb_dir,
            normalized_dir=norm_dir,
        )
    )
    cent_path = norm_dir / SUBJECT_CENTROIDS_FILENAME
    cent_tbl = pq.read_table(cent_path)
    bad_vals = cent_tbl.column("emb_0").to_numpy().copy()
    bad_vals[0] += np.float32(0.5)
    tampered = cent_tbl.set_column(
        cent_tbl.schema.get_field_index("emb_0"),
        pa.field("emb_0", pa.float32(), nullable=False),
        pa.array(bad_vals, type=pa.float32()),
    )
    atomic_write_parquet(tampered, cent_path)
    res = verify_normalization(
        normalized_dir=norm_dir,
        processed_dir=processed_dir,
        splits_dir=splits_dir,
        embeddings_dir=emb_dir,
        dataset_cfg=cfg.dataset,
        splits_cfg=cfg.splits,
        norm_cfg=cfg.normalization,
        embeddings_cfg=cfg.embeddings,
        modality="eeg",
        encoder_name="mock",
        is_synthetic=True,
    )
    assert res.passed is False
    assert any("Gate 5" in e for e in res.errors)


def test_gate1_missing_artifact_split_audit_and_drift_variants(
    tmp_path: Path,
    norm_workspace_factory: _WorkspaceFactory,
) -> None:
    """Gate 1 catches missing fold_stats, failed split_audit, and manifest/split/baseline drift."""
    cfg, data_dir, processed_dir, splits_dir, emb_dir, norm_dir = norm_workspace_factory(
        tmp_path,
        modality="eeg",
        encoder_name="mock",
    )
    assert cfg.dataset is not None and cfg.splits is not None and cfg.normalization is not None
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
            processed_dir=processed_dir,
            splits_dir=splits_dir,
            embeddings_dir=emb_dir,
            normalized_dir=norm_dir,
        )
    )

    dataset_cfg, splits_cfg, norm_cfg = cfg.dataset, cfg.splits, cfg.normalization

    def _verify() -> tuple[bool, tuple[str, ...]]:
        res = verify_normalization(
            normalized_dir=norm_dir,
            processed_dir=processed_dir,
            splits_dir=splits_dir,
            embeddings_dir=emb_dir,
            dataset_cfg=dataset_cfg,
            splits_cfg=splits_cfg,
            norm_cfg=norm_cfg,
            embeddings_cfg=cfg.embeddings,
            modality="eeg",
            encoder_name="mock",
            is_synthetic=True,
        )
        return res.passed, res.errors

    audit_path = norm_dir / NORMALIZATION_AUDIT_FILENAME
    orig_audit_text = audit_path.read_text("utf-8")
    for field_name, needle in (
        ("manifest_sha256", "manifest_sha256 drift"),
        ("window_ids_sha256", "window_ids_sha256 drift"),
        ("encoder_config_hash", "encoder_config_hash drift"),
        ("baseline_embeddings_sha256", "baseline_embeddings_sha256 drift"),
    ):
        data = json.loads(orig_audit_text)
        data[field_name] = "f" * 64
        audit_path.write_text(json.dumps(data), encoding="utf-8")
        passed, errs = _verify()
        assert passed is False
        assert any(needle in e for e in errs), f"Expected {needle!r} in {errs}"

    data = json.loads(orig_audit_text)
    data["split_sha256_by_protocol"]["loso"] = "f" * 64
    audit_path.write_text(json.dumps(data), encoding="utf-8")
    passed, errs = _verify()
    assert passed is False
    assert any("split_sha256_by_protocol drift" in e for e in errs)
    audit_path.write_text(orig_audit_text, encoding="utf-8")

    fs_path = norm_dir / FOLD_STATS_FILENAME
    orig_fs = fs_path.read_bytes()
    fs_path.unlink()
    passed, errs = _verify()
    assert passed is False
    assert any("missing or symlink" in e for e in errs)
    fs_path.write_bytes(orig_fs)

    split_audit_path = splits_dir / "split_audit.json"
    orig_split_audit = split_audit_path.read_text("utf-8")
    sp_json = json.loads(orig_split_audit)
    sp_json["passed"] = False
    split_audit_path.write_text(json.dumps(sp_json), encoding="utf-8")
    passed, errs = _verify()
    assert passed is False
    assert any("split_audit.json did not pass" in e for e in errs)
    split_audit_path.write_text(orig_split_audit, encoding="utf-8")


def test_gate2_n_train_below_min_and_gate3_collapsed_fold_stats(
    tmp_path: Path,
    norm_workspace_factory: _WorkspaceFactory,
) -> None:
    """Gate 2 catches n_train_windows < min and Gate 3 catches collapsed fold_stats median std."""
    cfg, data_dir, processed_dir, splits_dir, emb_dir, norm_dir = norm_workspace_factory(
        tmp_path,
        modality="ppg",
        encoder_name="mock",
    )
    assert cfg.dataset is not None and cfg.splits is not None and cfg.normalization is not None
    run_normalization_pipeline(
        NormalizationPipelineRequest(
            config=cfg,
            dataset="deap",
            modality="ppg",
            encoder_name="mock",
            synthetic=True,
            skip_cloud=True,
            skip_dvc=True,
            data_dir=data_dir,
            processed_dir=processed_dir,
            splits_dir=splits_dir,
            embeddings_dir=emb_dir,
            normalized_dir=norm_dir,
        )
    )
    fs_path = norm_dir / FOLD_STATS_FILENAME
    orig_fs = fs_path.read_bytes()
    fs_tbl = pq.read_table(fs_path)

    bad_ntrain = fs_tbl.column("n_train_windows").to_numpy().copy()
    bad_ntrain[0] = np.int64(1)
    ntrain_tbl = fs_tbl.set_column(
        fs_tbl.schema.get_field_index("n_train_windows"),
        pa.field("n_train_windows", pa.int64(), nullable=False),
        pa.array(bad_ntrain, type=pa.int64()),
    )
    atomic_write_parquet(ntrain_tbl, fs_path)
    res_n = verify_normalization(
        normalized_dir=norm_dir,
        processed_dir=processed_dir,
        splits_dir=splits_dir,
        embeddings_dir=emb_dir,
        dataset_cfg=cfg.dataset,
        splits_cfg=cfg.splits,
        norm_cfg=cfg.normalization,
        embeddings_cfg=cfg.embeddings,
        modality="ppg",
        encoder_name="mock",
        is_synthetic=True,
    )
    assert res_n.passed is False
    assert any("n_train_windows" in e for e in res_n.errors)

    fs_path.write_bytes(orig_fs)
    collapsed_tbl = fs_tbl
    for d in range(8):
        col_name = f"std_{d}"
        arr = np.full(fs_tbl.num_rows, np.float32(1e-6), dtype=np.float32)
        collapsed_tbl = collapsed_tbl.set_column(
            collapsed_tbl.schema.get_field_index(col_name),
            pa.field(col_name, pa.float32(), nullable=False),
            pa.array(arr, type=pa.float32()),
        )
    atomic_write_parquet(collapsed_tbl, fs_path)
    res_c = verify_normalization(
        normalized_dir=norm_dir,
        processed_dir=processed_dir,
        splits_dir=splits_dir,
        embeddings_dir=emb_dir,
        dataset_cfg=cfg.dataset,
        splits_cfg=cfg.splits,
        norm_cfg=cfg.normalization,
        embeddings_cfg=cfg.embeddings,
        modality="ppg",
        encoder_name="mock",
        is_synthetic=True,
    )
    assert res_c.passed is False
    assert any("min median dim std" in e for e in res_c.errors)


def test_gate4_high_arousal_train_contamination_and_gate5_tampered_centered(
    tmp_path: Path,
    norm_workspace_factory: _WorkspaceFactory,
) -> None:
    """Gate 4 catches all_train high-arousal leak in calm mode; Gate 5 catches centered tamper."""
    cfg_p, data_p, proc_p, splits_p, emb_p, norm_p = norm_workspace_factory(
        tmp_path / "ppg",
        modality="ppg",
        encoder_name="mock",
        n_subjects=6,
        n_trials=6,
        windows_per_trial=2,
        extra_overrides=("normalization.min_calibration_windows=2",),
    )
    assert (
        cfg_p.dataset is not None and cfg_p.splits is not None and cfg_p.normalization is not None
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
    # Contaminate first fold row with all_train mean (including high-arousal windows)
    fs_path = norm_p / FOLD_STATS_FILENAME
    fs_tbl = pq.read_table(fs_path)
    first_proto = str(fs_tbl.column("protocol")[0].as_py())
    first_fold = int(fs_tbl.column("fold_id")[0].as_py())
    sp_tbl = pq.read_table(splits_p / f"{first_proto}.parquet")
    all_train_wids = {
        int(w)
        for f, w, r in zip(
            sp_tbl.column("fold_id").to_pylist(),
            sp_tbl.column("window_id").to_pylist(),
            sp_tbl.column("role").to_pylist(),
            strict=True,
        )
        if int(f) == first_fold and str(r) == "train"
    }
    win_tbl = pq.read_table(emb_p / WINDOW_EMBEDDINGS_FILENAME)
    mask = pa.array([int(w) in all_train_wids for w in win_tbl.column("window_id").to_pylist()])
    all_train_mean0 = np.float32(np.mean(win_tbl.filter(mask).column("emb_0").to_numpy()))
    bad_mean = fs_tbl.column("mean_0").to_numpy().copy()
    bad_mean[0] = all_train_mean0
    bad_tbl = fs_tbl.set_column(
        fs_tbl.schema.get_field_index("mean_0"),
        pa.field("mean_0", pa.float32(), nullable=False),
        pa.array(bad_mean, type=pa.float32()),
    )
    atomic_write_parquet(bad_tbl, fs_path)
    res_ha = verify_normalization(
        normalized_dir=norm_p,
        processed_dir=proc_p,
        splits_dir=splits_p,
        embeddings_dir=emb_p,
        dataset_cfg=cfg_p.dataset,
        splits_cfg=cfg_p.splits,
        norm_cfg=cfg_p.normalization,
        embeddings_cfg=cfg_p.embeddings,
        modality="ppg",
        encoder_name="mock",
        is_synthetic=True,
    )
    assert res_ha.passed is False
    assert any("possible leakage" in e for e in res_ha.errors)

    cfg_e, data_e, proc_e, splits_e, emb_e, norm_e = norm_workspace_factory(
        tmp_path / "eeg",
        modality="eeg",
        encoder_name="mock",
    )
    assert (
        cfg_e.dataset is not None and cfg_e.splits is not None and cfg_e.normalization is not None
    )
    run_normalization_pipeline(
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
    cw_path = norm_e / WINDOW_EMBEDDINGS_CENTERED_FILENAME
    cw_tbl = pq.read_table(cw_path)
    bad_cw = cw_tbl.column("emb_0").to_numpy().copy()
    bad_cw[0] += np.float32(0.5)
    tampered_cw = cw_tbl.set_column(
        cw_tbl.schema.get_field_index("emb_0"),
        pa.field("emb_0", pa.float32(), nullable=False),
        pa.array(bad_cw, type=pa.float32()),
    )
    atomic_write_parquet(tampered_cw, cw_path)
    res_cw = verify_normalization(
        normalized_dir=norm_e,
        processed_dir=proc_e,
        splits_dir=splits_e,
        embeddings_dir=emb_e,
        dataset_cfg=cfg_e.dataset,
        splits_cfg=cfg_e.splits,
        norm_cfg=cfg_e.normalization,
        embeddings_cfg=cfg_e.embeddings,
        modality="eeg",
        encoder_name="mock",
        is_synthetic=True,
    )
    assert res_cw.passed is False
    assert any("Gate 5" in e for e in res_cw.errors)


def test_rework_tampered_counts_summaries_suppression_and_zero_std(
    tmp_path: Path,
    norm_workspace_factory: _WorkspaceFactory,
) -> None:
    """Verify B-1 (tampered audit metadata caught) and B-5 (zero std emits no RuntimeWarning)."""
    import warnings

    cfg, data_dir, processed_dir, splits_dir, emb_dir, norm_dir = norm_workspace_factory(
        tmp_path,
        modality="ppg",
        encoder_name="mock",
    )
    assert cfg.dataset is not None and cfg.splits is not None and cfg.normalization is not None
    run_normalization_pipeline(
        NormalizationPipelineRequest(
            config=cfg,
            dataset="deap",
            modality="ppg",
            encoder_name="mock",
            synthetic=True,
            skip_cloud=True,
            skip_dvc=True,
            data_dir=data_dir,
            processed_dir=processed_dir,
            splits_dir=splits_dir,
            embeddings_dir=emb_dir,
            normalized_dir=norm_dir,
        )
    )
    dataset_cfg, splits_cfg, norm_cfg = cfg.dataset, cfg.splits, cfg.normalization

    def _verify() -> tuple[bool, tuple[str, ...]]:
        res = verify_normalization(
            normalized_dir=norm_dir,
            processed_dir=processed_dir,
            splits_dir=splits_dir,
            embeddings_dir=emb_dir,
            dataset_cfg=dataset_cfg,
            splits_cfg=splits_cfg,
            norm_cfg=norm_cfg,
            embeddings_cfg=cfg.embeddings,
            modality="ppg",
            encoder_name="mock",
            is_synthetic=True,
        )
        return res.passed, res.errors

    audit_path = norm_dir / NORMALIZATION_AUDIT_FILENAME
    orig_audit = audit_path.read_text("utf-8")

    # Tampered n_subjects
    d_cnt = json.loads(orig_audit)
    d_cnt["n_subjects"] = 999
    audit_path.write_text(json.dumps(d_cnt), encoding="utf-8")
    passed, errs = _verify()
    assert passed is False
    assert any("n_subjects mismatch" in e for e in errs)

    # Tampered fold_scale_summaries clamped_dim_count & std_max
    d_sum = json.loads(orig_audit)
    d_sum["fold_scale_summaries"][0]["clamped_dim_count"] = 7
    audit_path.write_text(json.dumps(d_sum), encoding="utf-8")
    passed, errs = _verify()
    assert passed is False
    assert any("fold_scale_summaries metadata mismatch" in e for e in errs)

    d_std = json.loads(orig_audit)
    d_std["fold_scale_summaries"][0]["std_max"] += 1.0
    audit_path.write_text(json.dumps(d_std), encoding="utf-8")
    passed, errs = _verify()
    assert passed is False
    assert any("fold_scale_summaries std_max mismatch" in e for e in errs)

    # Tampered suppression metrics
    d_sup = json.loads(orig_audit)
    d_sup["suppression"]["isvr_reduction_pct"] = 42.0
    audit_path.write_text(json.dumps(d_sup), encoding="utf-8")
    passed, errs = _verify()
    assert passed is False
    assert any("suppression.isvr_reduction_pct mismatch" in e for e in errs)
    audit_path.write_text(orig_audit, encoding="utf-8")

    # Finite std_0 == 0.0 must fail Gate 2 cleanly with zero RuntimeWarning
    fs_path = norm_dir / FOLD_STATS_FILENAME
    fs_tbl = pq.read_table(fs_path)
    zero_std = fs_tbl.column("std_0").to_numpy().copy()
    zero_std[0] = np.float32(0.0)
    zero_tbl = fs_tbl.set_column(
        fs_tbl.schema.get_field_index("std_0"),
        pa.field("std_0", pa.float32(), nullable=False),
        pa.array(zero_std, type=pa.float32()),
    )
    atomic_write_parquet(zero_tbl, fs_path)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        passed, errs = _verify()
    assert passed is False
    assert any("zscore_eps" in e for e in errs)
    assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]
