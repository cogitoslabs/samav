"""Offline tests proving verifier.py catches all integrity, drift, and collapse failures."""

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from typer.testing import CliRunner

from samav.cli.main import app
from samav.config.loader import ConfigLoadRequest, load_config, resolve_default_config_dir
from samav.embeddings.base import (
    BASELINE_EMBEDDINGS_FILENAME,
    EMBEDDING_AUDIT_FILENAME,
    WINDOW_EMBEDDINGS_FILENAME,
)
from samav.embeddings.eeg_pipeline import EegEmbeddingRequest, run_eeg_embedding_pipeline
from samav.embeddings.verifier import verify_eeg_embeddings

REPO_ROOT = Path(__file__).resolve().parents[1]
_RUNNER = CliRunner()


def _load_mock_cfg(data_dir: Path) -> Any:
    return load_config(
        ConfigLoadRequest(
            config_dir=resolve_default_config_dir(),
            overrides=(f"paths.data_dir={data_dir.as_posix()}", "embeddings=eeg_mock"),
        )
    )


@pytest.fixture(scope="module")
def valid_mock_cache(
    synthetic_deap_processed_env: Path,
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[Path, Path, Any]:
    """Generate one verified synthetic mock embedding cache per module."""
    cache_dir = tmp_path_factory.mktemp("valid_mock_emb")
    cfg = _load_mock_cfg(synthetic_deap_processed_env)
    run_eeg_embedding_pipeline(
        EegEmbeddingRequest(
            config=cfg,
            synthetic=True,
            skip_cloud=True,
            skip_dvc=True,
            data_dir=synthetic_deap_processed_env,
            embeddings_dir=cache_dir,
            repo_root=REPO_ROOT,
        )
    )
    proc_dir = synthetic_deap_processed_env / "synthetic" / "processed" / "deap"
    return cache_dir, proc_dir, cfg


def _clone_cache(src: Path, dst: Path) -> Path:
    shutil.copytree(src, dst)
    return dst


def _replace_col_values(table: pa.Table, col_name: str, values: Any, col_type: Any) -> pa.Table:
    idx = table.schema.get_field_index(col_name)
    return table.set_column(idx, table.schema.field(idx), pa.array(values, type=col_type))


def test_verifier_passes_valid_cache_and_populates_diagnostics(
    valid_mock_cache: tuple[Path, Path, Any],
) -> None:
    cache_dir, proc_dir, cfg = valid_mock_cache
    res = verify_eeg_embeddings(
        embeddings_dir=cache_dir,
        processed_dir=proc_dir,
        dataset_cfg=cfg.dataset,
        embeddings_cfg=cfg.embeddings,
        is_synthetic=True,
        skip_dvc=True,
    )
    assert res.passed is True
    assert res.audit_report is not None
    assert -1.0 <= res.audit_report.baseline_window_centroid_cosine_mean <= 1.0
    assert res.audit_report.baseline_window_norm_ratio_mean > 0.0
    assert len(res.audit_report.subject_summaries) == 4


def test_verifier_catches_nan_and_inf(
    valid_mock_cache: tuple[Path, Path, Any],
    tmp_path: Path,
) -> None:
    src, proc_dir, cfg = valid_mock_cache

    # NaN in window embeddings.
    d_nan = _clone_cache(src, tmp_path / "nan_win")
    w_tbl = pq.read_table(d_nan / WINDOW_EMBEDDINGS_FILENAME)
    vals = w_tbl.column("emb_0").to_numpy().astype(np.float32).copy()
    vals[0] = np.nan
    pq.write_table(
        _replace_col_values(w_tbl, "emb_0", vals, pa.float32()), d_nan / WINDOW_EMBEDDINGS_FILENAME
    )
    res_nan = verify_eeg_embeddings(
        embeddings_dir=d_nan,
        processed_dir=proc_dir,
        dataset_cfg=cfg.dataset,
        embeddings_cfg=cfg.embeddings,
        is_synthetic=True,
        skip_dvc=True,
    )
    assert not res_nan.passed
    assert any("NaN/Inf" in e for e in res_nan.errors)

    # Inf in baseline embeddings.
    d_inf = _clone_cache(src, tmp_path / "inf_base")
    b_tbl = pq.read_table(d_inf / BASELINE_EMBEDDINGS_FILENAME)
    bvals = b_tbl.column("emb_1").to_numpy().astype(np.float32).copy()
    bvals[0] = np.inf
    pq.write_table(
        _replace_col_values(b_tbl, "emb_1", bvals, pa.float32()),
        d_inf / BASELINE_EMBEDDINGS_FILENAME,
    )
    res_inf = verify_eeg_embeddings(
        embeddings_dir=d_inf,
        processed_dir=proc_dir,
        dataset_cfg=cfg.dataset,
        embeddings_cfg=cfg.embeddings,
        is_synthetic=True,
        skip_dvc=True,
    )
    assert not res_inf.passed
    assert any("NaN/Inf" in e for e in res_inf.errors)


def test_verifier_catches_key_mismatches_and_duplicates(
    valid_mock_cache: tuple[Path, Path, Any],
    tmp_path: Path,
) -> None:
    src, proc_dir, cfg = valid_mock_cache

    # Missing window_id.
    d_miss = _clone_cache(src, tmp_path / "miss_wid")
    w_tbl = pq.read_table(d_miss / WINDOW_EMBEDDINGS_FILENAME)
    pq.write_table(w_tbl.slice(1), d_miss / WINDOW_EMBEDDINGS_FILENAME)
    res_miss = verify_eeg_embeddings(
        embeddings_dir=d_miss,
        processed_dir=proc_dir,
        dataset_cfg=cfg.dataset,
        embeddings_cfg=cfg.embeddings,
        is_synthetic=True,
        skip_dvc=True,
    )
    assert not res_miss.passed
    assert any("window_id mismatch" in e for e in res_miss.errors)

    # Extra window_id.
    d_extra = _clone_cache(src, tmp_path / "extra_wid")
    extra_row = w_tbl.slice(0, 1)
    extra_row = _replace_col_values(extra_row, "window_id", [999999], pa.int64())
    pq.write_table(pa.concat_tables([w_tbl, extra_row]), d_extra / WINDOW_EMBEDDINGS_FILENAME)
    res_extra = verify_eeg_embeddings(
        embeddings_dir=d_extra,
        processed_dir=proc_dir,
        dataset_cfg=cfg.dataset,
        embeddings_cfg=cfg.embeddings,
        is_synthetic=True,
        skip_dvc=True,
    )
    assert not res_extra.passed
    assert any("window_id mismatch" in e for e in res_extra.errors)

    # Duplicate window_id.
    d_dup = _clone_cache(src, tmp_path / "dup_wid")
    pq.write_table(pa.concat_tables([w_tbl, w_tbl.slice(0, 1)]), d_dup / WINDOW_EMBEDDINGS_FILENAME)
    res_dup = verify_eeg_embeddings(
        embeddings_dir=d_dup,
        processed_dir=proc_dir,
        dataset_cfg=cfg.dataset,
        embeddings_cfg=cfg.embeddings,
        is_synthetic=True,
        skip_dvc=True,
    )
    assert not res_dup.passed
    assert any("duplicate window_id" in e for e in res_dup.errors)

    # Missing baseline key.
    d_bmiss = _clone_cache(src, tmp_path / "miss_base")
    b_tbl = pq.read_table(d_bmiss / BASELINE_EMBEDDINGS_FILENAME)
    pq.write_table(b_tbl.slice(1), d_bmiss / BASELINE_EMBEDDINGS_FILENAME)
    res_bmiss = verify_eeg_embeddings(
        embeddings_dir=d_bmiss,
        processed_dir=proc_dir,
        dataset_cfg=cfg.dataset,
        embeddings_cfg=cfg.embeddings,
        is_synthetic=True,
        skip_dvc=True,
    )
    assert not res_bmiss.passed
    assert any("baseline_embeddings" in e for e in res_bmiss.errors)


def test_verifier_catches_dtype_dim_and_manifest_hash_drift(
    valid_mock_cache: tuple[Path, Path, Any],
    tmp_path: Path,
) -> None:
    src, proc_dir, cfg = valid_mock_cache

    # Wrong dtype (float64).
    d_dtype = _clone_cache(src, tmp_path / "bad_dtype")
    w_tbl = pq.read_table(d_dtype / WINDOW_EMBEDDINGS_FILENAME)
    w_f64 = w_tbl.set_column(
        w_tbl.schema.get_field_index("emb_0"),
        "emb_0",
        w_tbl.column("emb_0").cast(pa.float64()),
    )
    pq.write_table(w_f64, d_dtype / WINDOW_EMBEDDINGS_FILENAME)
    res_dtype = verify_eeg_embeddings(
        embeddings_dir=d_dtype,
        processed_dir=proc_dir,
        dataset_cfg=cfg.dataset,
        embeddings_cfg=cfg.embeddings,
        is_synthetic=True,
        skip_dvc=True,
    )
    assert not res_dtype.passed
    assert any("expected float" in e for e in res_dtype.errors)

    # Wrong dim (drop last col).
    d_dim = _clone_cache(src, tmp_path / "bad_dim")
    w_drop = w_tbl.drop(["emb_63"])
    pq.write_table(w_drop, d_dim / WINDOW_EMBEDDINGS_FILENAME)
    res_dim = verify_eeg_embeddings(
        embeddings_dir=d_dim,
        processed_dir=proc_dir,
        dataset_cfg=cfg.dataset,
        embeddings_cfg=cfg.embeddings,
        is_synthetic=True,
        skip_dvc=True,
    )
    assert not res_dim.passed
    assert any("column mismatch" in e for e in res_dim.errors)

    # manifest_sha256 drift.
    d_hash = _clone_cache(src, tmp_path / "bad_hash")
    audit_path = d_hash / EMBEDDING_AUDIT_FILENAME
    doc = json.loads(audit_path.read_text(encoding="utf-8"))
    doc["manifest_sha256"] = "0" * 64
    audit_path.write_text(json.dumps(doc), encoding="utf-8")
    res_hash = verify_eeg_embeddings(
        embeddings_dir=d_hash,
        processed_dir=proc_dir,
        dataset_cfg=cfg.dataset,
        embeddings_cfg=cfg.embeddings,
        is_synthetic=True,
        skip_dvc=True,
    )
    assert not res_hash.passed
    assert any("manifest_sha256 drift" in e for e in res_hash.errors)


def test_verifier_catches_collapse_and_sub_epsilon_norm(
    valid_mock_cache: tuple[Path, Path, Any],
    tmp_path: Path,
) -> None:
    src, proc_dir, cfg = valid_mock_cache
    w_tbl = pq.read_table(src / WINDOW_EMBEDDINGS_FILENAME)
    b_tbl = pq.read_table(src / BASELINE_EMBEDDINGS_FILENAME)
    dim = cfg.embeddings.embedding_dim

    # Global low median_dim_std.
    d_low = _clone_cache(src, tmp_path / "low_std")
    const_row = np.full(w_tbl.num_rows, 1.0, dtype=np.float32)
    w_const = w_tbl
    for i in range(dim):
        w_const = _replace_col_values(w_const, f"emb_{i}", const_row, pa.float32())
    pq.write_table(w_const, d_low / WINDOW_EMBEDDINGS_FILENAME)
    res_low = verify_eeg_embeddings(
        embeddings_dir=d_low,
        processed_dir=proc_dir,
        dataset_cfg=cfg.dataset,
        embeddings_cfg=cfg.embeddings,
        is_synthetic=True,
        skip_dvc=True,
    )
    assert not res_low.passed
    assert any("median_dim_std" in e for e in res_low.errors)

    # Constant-vector collapsed window subject (s01 only).
    d_swin = _clone_cache(src, tmp_path / "coll_win_subj")
    sids_w = w_tbl.column("subject_id").to_pylist()
    w_coll = w_tbl
    for i in range(dim):
        arr = w_coll.column(f"emb_{i}").to_numpy().astype(np.float32).copy()
        for r_idx, sid in enumerate(sids_w):
            if sid == "s01":
                arr[r_idx] = 0.5 + i * 0.01
        w_coll = _replace_col_values(w_coll, f"emb_{i}", arr, pa.float32())
    pq.write_table(w_coll, d_swin / WINDOW_EMBEDDINGS_FILENAME)
    res_swin = verify_eeg_embeddings(
        embeddings_dir=d_swin,
        processed_dir=proc_dir,
        dataset_cfg=cfg.dataset,
        embeddings_cfg=cfg.embeddings,
        is_synthetic=True,
        skip_dvc=True,
    )
    assert not res_swin.passed
    assert res_swin.audit_report is not None
    assert "s01" in res_swin.audit_report.collapsed_subjects

    # Constant-vector collapsed baseline subject (s02 only).
    d_sbase = _clone_cache(src, tmp_path / "coll_base_subj")
    sids_b = b_tbl.column("subject_id").to_pylist()
    b_coll = b_tbl
    for i in range(dim):
        arr = b_coll.column(f"emb_{i}").to_numpy().astype(np.float32).copy()
        for r_idx, sid in enumerate(sids_b):
            if sid == "s02":
                arr[r_idx] = 0.25 + i * 0.01
        b_coll = _replace_col_values(b_coll, f"emb_{i}", arr, pa.float32())
    pq.write_table(b_coll, d_sbase / BASELINE_EMBEDDINGS_FILENAME)
    res_sbase = verify_eeg_embeddings(
        embeddings_dir=d_sbase,
        processed_dir=proc_dir,
        dataset_cfg=cfg.dataset,
        embeddings_cfg=cfg.embeddings,
        is_synthetic=True,
        skip_dvc=True,
    )
    assert not res_sbase.passed
    assert res_sbase.audit_report is not None
    assert "s02" in res_sbase.audit_report.collapsed_subjects

    # Sub-epsilon L2 norm row.
    d_zero = _clone_cache(src, tmp_path / "zero_norm")
    w_zero = w_tbl
    for i in range(dim):
        arr = w_zero.column(f"emb_{i}").to_numpy().astype(np.float32).copy()
        arr[0] = 0.0
        w_zero = _replace_col_values(w_zero, f"emb_{i}", arr, pa.float32())
    pq.write_table(w_zero, d_zero / WINDOW_EMBEDDINGS_FILENAME)
    res_zero = verify_eeg_embeddings(
        embeddings_dir=d_zero,
        processed_dir=proc_dir,
        dataset_cfg=cfg.dataset,
        embeddings_cfg=cfg.embeddings,
        is_synthetic=True,
        skip_dvc=True,
    )
    assert not res_zero.passed
    assert any("min L2 norm" in e for e in res_zero.errors)

    # CLI exits with code 1 on failing cache.
    cli_fail = _RUNNER.invoke(
        app,
        [
            "embed",
            "verify",
            "deap",
            "--modality",
            "eeg",
            "--encoder",
            "mock",
            "--synthetic",
            "--skip-dvc",
            "--processed-dir",
            str(proc_dir),
            "--embeddings-dir",
            str(d_zero),
        ],
    )
    assert cli_fail.exit_code == 1


def test_verifier_rejects_symlinked_parquet(
    valid_mock_cache: tuple[Path, Path, Any],
    tmp_path: Path,
) -> None:
    src, proc_dir, cfg = valid_mock_cache
    d_sym = _clone_cache(src, tmp_path / "sym_cache")
    target = tmp_path / "real_win.parquet"
    shutil.move(str(d_sym / WINDOW_EMBEDDINGS_FILENAME), str(target))
    link_path = d_sym / WINDOW_EMBEDDINGS_FILENAME
    try:
        link_path.symlink_to(target)
    except OSError:
        pytest.skip("Symlink creation requires elevated privileges on this host")

    res = verify_eeg_embeddings(
        embeddings_dir=d_sym,
        processed_dir=proc_dir,
        dataset_cfg=cfg.dataset,
        embeddings_cfg=cfg.embeddings,
        is_synthetic=True,
        skip_dvc=True,
    )
    assert not res.passed
    assert any("symlink" in e.lower() for e in res.errors)


def test_verifier_catches_unsorted_keys_baseline_extras_window_hash_drift_and_strict_full(
    valid_mock_cache: tuple[Path, Path, Any],
    tmp_path: Path,
) -> None:
    """Catch unsorted window/baseline rows, dup/extra baselines, window_ids_sha256, strict_full."""
    src, proc_dir, cfg = valid_mock_cache
    w_tbl = pq.read_table(src / WINDOW_EMBEDDINGS_FILENAME)
    b_tbl = pq.read_table(src / BASELINE_EMBEDDINGS_FILENAME)
    dim = cfg.embeddings.embedding_dim

    # Unsorted window_embeddings.
    d_wsort = _clone_cache(src, tmp_path / "unsorted_win")
    rev_w_idx = pa.array(list(reversed(range(w_tbl.num_rows))), type=pa.int64())
    pq.write_table(w_tbl.take(rev_w_idx), d_wsort / WINDOW_EMBEDDINGS_FILENAME)
    res_wsort = verify_eeg_embeddings(
        embeddings_dir=d_wsort,
        processed_dir=proc_dir,
        dataset_cfg=cfg.dataset,
        embeddings_cfg=cfg.embeddings,
        is_synthetic=True,
        skip_dvc=True,
    )
    assert not res_wsort.passed
    assert any("not sorted ascending by window_id" in e for e in res_wsort.errors)

    # Unsorted baseline_embeddings.
    d_bsort = _clone_cache(src, tmp_path / "unsorted_base")
    rev_b_idx = pa.array(list(reversed(range(b_tbl.num_rows))), type=pa.int64())
    pq.write_table(b_tbl.take(rev_b_idx), d_bsort / BASELINE_EMBEDDINGS_FILENAME)
    res_bsort = verify_eeg_embeddings(
        embeddings_dir=d_bsort,
        processed_dir=proc_dir,
        dataset_cfg=cfg.dataset,
        embeddings_cfg=cfg.embeddings,
        is_synthetic=True,
        skip_dvc=True,
    )
    assert not res_bsort.passed
    assert any("not sorted ascending by (subject_id, trial_idx)" in e for e in res_bsort.errors)

    # Duplicate baseline key.
    d_bdup = _clone_cache(src, tmp_path / "dup_base")
    pq.write_table(
        pa.concat_tables([b_tbl, b_tbl.slice(0, 1)]), d_bdup / BASELINE_EMBEDDINGS_FILENAME
    )
    res_bdup = verify_eeg_embeddings(
        embeddings_dir=d_bdup,
        processed_dir=proc_dir,
        dataset_cfg=cfg.dataset,
        embeddings_cfg=cfg.embeddings,
        is_synthetic=True,
        skip_dvc=True,
    )
    assert not res_bdup.passed
    assert any("duplicate (subject_id, trial_idx)" in e for e in res_bdup.errors)

    # Extra baseline key.
    d_bextra = _clone_cache(src, tmp_path / "extra_base")
    extra_b = _replace_col_values(b_tbl.slice(0, 1), "trial_idx", [999], pa.int64())
    pq.write_table(pa.concat_tables([b_tbl, extra_b]), d_bextra / BASELINE_EMBEDDINGS_FILENAME)
    res_bextra = verify_eeg_embeddings(
        embeddings_dir=d_bextra,
        processed_dir=proc_dir,
        dataset_cfg=cfg.dataset,
        embeddings_cfg=cfg.embeddings,
        is_synthetic=True,
        skip_dvc=True,
    )
    assert not res_bextra.passed
    assert any(
        "baseline_embeddings (subject_id, trial_idx) mismatch" in e for e in res_bextra.errors
    )

    # window_ids_sha256 drift.
    d_whash = _clone_cache(src, tmp_path / "bad_wid_hash")
    audit_path = d_whash / EMBEDDING_AUDIT_FILENAME
    doc = json.loads(audit_path.read_text(encoding="utf-8"))
    doc["window_ids_sha256"] = "f" * 64
    audit_path.write_text(json.dumps(doc), encoding="utf-8")
    res_whash = verify_eeg_embeddings(
        embeddings_dir=d_whash,
        processed_dir=proc_dir,
        dataset_cfg=cfg.dataset,
        embeddings_cfg=cfg.embeddings,
        is_synthetic=True,
        skip_dvc=True,
    )
    assert not res_whash.passed
    assert any("window_ids_sha256 drift" in e for e in res_whash.errors)

    # strict_full=True fails on 4-subject synthetic cache (DEAP expects 32/5120/1280).
    res_full = verify_eeg_embeddings(
        embeddings_dir=src,
        processed_dir=proc_dir,
        dataset_cfg=cfg.dataset,
        embeddings_cfg=cfg.embeddings,
        is_synthetic=True,
        strict_full=True,
        skip_dvc=True,
    )
    assert not res_full.passed
    assert any("Subject count mismatch" in e for e in res_full.errors)
    assert any("Window count mismatch" in e for e in res_full.errors)
    assert any("Baseline count mismatch" in e for e in res_full.errors)

    # Low baseline median_dim_std.
    d_blow = _clone_cache(src, tmp_path / "low_base_std")
    const_row = np.full(b_tbl.num_rows, 1.0, dtype=np.float32)
    b_const = b_tbl
    for i in range(dim):
        b_const = _replace_col_values(b_const, f"emb_{i}", const_row, pa.float32())
    pq.write_table(b_const, d_blow / BASELINE_EMBEDDINGS_FILENAME)
    res_blow = verify_eeg_embeddings(
        embeddings_dir=d_blow,
        processed_dir=proc_dir,
        dataset_cfg=cfg.dataset,
        embeddings_cfg=cfg.embeddings,
        is_synthetic=True,
        skip_dvc=True,
    )
    assert not res_blow.passed
    assert any("baseline median_dim_std" in e for e in res_blow.errors)


def test_verifier_catches_synthetic_mode_provenance_row_meta_and_nulls(
    valid_mock_cache: tuple[Path, Path, Any],
    tmp_path: Path,
) -> None:
    """Verify real-vs-synthetic check, provenance drift, row metadata mismatch, and null safety."""
    src, proc_dir, cfg = valid_mock_cache

    # 1. Real mode (is_synthetic=False, strict_full=False) must reject a synthetic cache.
    res_mode = verify_eeg_embeddings(
        embeddings_dir=src,
        processed_dir=proc_dir,
        dataset_cfg=cfg.dataset,
        embeddings_cfg=cfg.embeddings,
        is_synthetic=False,
        strict_full=False,
        skip_dvc=True,
    )
    assert not res_mode.passed
    assert any("Audit is_synthetic mismatch" in e for e in res_mode.errors)

    # 2. Provenance field drift (target_sample_rate_hz / encoder_config_hash) must fail.
    d_prov = _clone_cache(src, tmp_path / "prov_drift")
    audit_path = d_prov / EMBEDDING_AUDIT_FILENAME
    doc = json.loads(audit_path.read_text(encoding="utf-8"))
    doc["target_sample_rate_hz"] = 999
    doc["encoder_config_hash"] = "a" * 64
    audit_path.write_text(json.dumps(doc), encoding="utf-8")
    res_prov = verify_eeg_embeddings(
        embeddings_dir=d_prov,
        processed_dir=proc_dir,
        dataset_cfg=cfg.dataset,
        embeddings_cfg=cfg.embeddings,
        is_synthetic=True,
        skip_dvc=True,
    )
    assert not res_prov.passed
    assert any("Audit target_sample_rate_hz mismatch" in e for e in res_prov.errors)
    assert any("Audit encoder_config_hash mismatch" in e for e in res_prov.errors)

    # 3. Row metadata mismatch (altered trial_idx for valid window_id) must fail.
    d_meta = _clone_cache(src, tmp_path / "meta_mismatch")
    w_tbl = pq.read_table(d_meta / WINDOW_EMBEDDINGS_FILENAME)
    trials = w_tbl.column("trial_idx").to_pylist()
    trials[0] = int(trials[0]) + 1
    pq.write_table(
        _replace_col_values(w_tbl, "trial_idx", trials, pa.int64()),
        d_meta / WINDOW_EMBEDDINGS_FILENAME,
    )
    res_meta = verify_eeg_embeddings(
        embeddings_dir=d_meta,
        processed_dir=proc_dir,
        dataset_cfg=cfg.dataset,
        embeddings_cfg=cfg.embeddings,
        is_synthetic=True,
        skip_dvc=True,
    )
    assert not res_meta.passed
    assert any("row metadata mismatch" in e for e in res_meta.errors)

    # 4. Null values in window_id must return passed=False cleanly (no unhandled TypeError).
    d_null = _clone_cache(src, tmp_path / "null_wid")
    w_tbl = pq.read_table(d_null / WINDOW_EMBEDDINGS_FILENAME)
    wids = w_tbl.column("window_id").to_pylist()
    wids[0] = None
    wid_idx = w_tbl.schema.get_field_index("window_id")
    w_null = w_tbl.set_column(
        wid_idx,
        pa.field("window_id", pa.int64(), nullable=True),
        pa.array(wids, type=pa.int64()),
    )
    pq.write_table(w_null, d_null / WINDOW_EMBEDDINGS_FILENAME)
    res_null = verify_eeg_embeddings(
        embeddings_dir=d_null,
        processed_dir=proc_dir,
        dataset_cfg=cfg.dataset,
        embeddings_cfg=cfg.embeddings,
        is_synthetic=True,
        skip_dvc=True,
    )
    assert not res_null.passed
    assert any("null value" in e for e in res_null.errors)


def test_single_trial_subject_not_falsely_flagged_as_collapsed() -> None:
    """Single-baseline subject (b_mat shape (1, D)) has std==0 trivially and must not fail."""
    from samav.embeddings.verifier import _compute_subject_summaries

    win_subjects = ["s01", "s01", "s01", "s01", "s02", "s02", "s03", "s03", "s03", "s03"]
    base_subjects = ["s01", "s02", "s02", "s03"]
    win_mat = np.array(
        [
            # s01: 1 trial (4 distinct windows), 1 baseline -> healthy, must NOT collapse.
            [1.0, 2.0, 3.0, 4.0],
            [1.5, 2.2, 2.8, 3.9],
            [0.8, 1.9, 3.3, 4.1],
            [1.2, 2.5, 3.1, 3.7],
            # s02: 2 distinct windows, 2 identical baselines -> MUST collapse.
            [1.0, 0.5, 2.0, 3.0],
            [2.0, 1.5, 1.0, 0.0],
            # s03: 1 trial (4 identical windows), 1 baseline -> MUST collapse.
            [0.5, 0.5, 0.5, 0.5],
            [0.5, 0.5, 0.5, 0.5],
            [0.5, 0.5, 0.5, 0.5],
            [0.5, 0.5, 0.5, 0.5],
        ],
        dtype=np.float32,
    )
    base_mat = np.array(
        [
            [0.9, 1.8, 2.9, 3.8],
            [0.25, 0.25, 0.25, 0.25],
            [0.25, 0.25, 0.25, 0.25],
            [0.4, 0.6, 0.7, 0.8],
        ],
        dtype=np.float32,
    )
    _, collapsed, _, _, invalid_sids = _compute_subject_summaries(
        win_subjects,
        win_mat,
        base_subjects,
        base_mat,
        subject_collapse_std_eps=1.0e-6,
    )
    assert invalid_sids == []
    assert list(collapsed) == ["s02", "s03"]
