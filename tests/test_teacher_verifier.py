"""Adversarial 5-gate verifier tests for P1-S11 teacher artifacts."""

import json
import shutil
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest
from typer.testing import CliRunner

from samav.cli.main import app as cli_app
from samav.config.loader import ConfigLoadRequest, load_config, resolve_default_config_dir
from samav.data.pipeline import DeapPipelineRequest, run_deap_pipeline
from samav.embeddings.eeg_pipeline import EegEmbeddingRequest, run_eeg_embedding_pipeline
from samav.embeddings.ppg_pipeline import PpgEmbeddingRequest, run_ppg_embedding_pipeline
from samav.embeddings.verifier import compute_file_sha256
from samav.normalization.pipeline import (
    NormalizationPipelineRequest,
    run_normalization_pipeline,
)
from samav.splits.pipeline import SplitsPipelineRequest, run_splits_pipeline
from samav.teacher.pipeline import TeacherPipelineRequest, run_teacher_pipeline
from samav.teacher.schemas import (
    CHECKPOINTS_DIRNAME,
    FINAL_CHECKPOINT_FILENAME,
    HISTORY_FILENAME,
    LATENTS_FILENAME,
    OOF_FILENAME,
    TEACHER_AUDIT_FILENAME,
    VK_CHECKPOINT_FILENAME,
)
from samav.teacher.verifier import verify_teacher

CONFIG_DIR = resolve_default_config_dir()


@pytest.fixture(scope="module")
def verified_teacher_source(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """Produce a clean verified synthetic multimodal teacher directory for mutation tests."""
    root = tmp_path_factory.mktemp("teacher_ver")
    data_dir = root / "data"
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
    teacher_dir = root / "clean_teacher"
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
            teacher_dir=teacher_dir,
        )
    )
    return data_dir, teacher_dir


def _clone_teacher(src: Path, dst: Path) -> Path:
    shutil.copytree(src, dst)
    return dst


def _update_audit_shas(teacher_dir: Path, **updates: object) -> None:
    audit_path = teacher_dir / TEACHER_AUDIT_FILENAME
    raw = json.loads(audit_path.read_text(encoding="utf-8"))
    raw["oof_sha256"] = compute_file_sha256(teacher_dir / OOF_FILENAME)
    raw["latents_sha256"] = compute_file_sha256(teacher_dir / LATENTS_FILENAME)
    raw["history_sha256"] = compute_file_sha256(teacher_dir / HISTORY_FILENAME)
    raw.update(updates)
    audit_path.write_text(json.dumps(raw, indent=2), encoding="utf-8")


def _run_verify(data_dir: Path, teacher_dir: Path) -> tuple[bool, tuple[str, ...]]:
    cfg = load_config(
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
    res = verify_teacher(
        config=cfg,
        dataset="deap",
        eeg_encoder="mock",
        ppg_encoder="mock",
        synthetic=True,
        check_dvc=False,
        data_dir=data_dir,
        teacher_dir=teacher_dir,
    )
    return res.passed, res.errors


def test_verifier_catches_checkpoint_failures(
    verified_teacher_source: tuple[Path, Path],
    tmp_path: Path,
) -> None:
    """Gate 2/3 fails on missing, legacy-header, or orphan checkpoint files."""
    data_dir, src = verified_teacher_source

    # 1. Missing final checkpoint
    d1 = _clone_teacher(src, tmp_path / "missing_final")
    (d1 / CHECKPOINTS_DIRNAME / "loso" / "fold_0" / FINAL_CHECKPOINT_FILENAME).unlink()
    passed, errs = _run_verify(data_dir, d1)
    assert not passed and any("checkpoint" in e.lower() for e in errs)

    # 2. Legacy header bytes in checkpoint
    d2 = _clone_teacher(src, tmp_path / "corrupt_ckpt")
    (d2 / CHECKPOINTS_DIRNAME / "loso" / "fold_0" / VK_CHECKPOINT_FILENAME).write_bytes(
        b"\x80\x04\x95" + b"\x00" * 64
    )
    passed, errs = _run_verify(data_dir, d2)
    assert not passed and any("legacy-serialization" in e.lower() for e in errs)

    # 3. Orphan file inside checkpoints/
    d3 = _clone_teacher(src, tmp_path / "orphan_ckpt")
    (d3 / CHECKPOINTS_DIRNAME / "loso" / "fold_0" / "stray.safetensors").write_bytes(b"extra")
    passed, errs = _run_verify(data_dir, d3)
    assert not passed and any("orphan" in e.lower() for e in errs)


def test_verifier_catches_latents_role_and_collapse_failures(
    verified_teacher_source: tuple[Path, Path],
    tmp_path: Path,
) -> None:
    """Gate 2 & 4 catch leaked 'excluded' rows, missing roles, and single-fold collapse."""
    data_dir, src = verified_teacher_source

    # 1. Leaked 'excluded' role row
    d1 = _clone_teacher(src, tmp_path / "excluded_role")
    lat_tbl = pq.read_table(d1 / LATENTS_FILENAME)
    roles = lat_tbl.column("role").to_pylist()
    roles[0] = "excluded"
    idx_role = lat_tbl.schema.get_field_index("role")
    mutated = lat_tbl.set_column(
        idx_role, pa.field("role", pa.string(), nullable=False), pa.array(roles, type=pa.string())
    )
    pq.write_table(mutated, d1 / LATENTS_FILENAME, compression="zstd")
    _update_audit_shas(d1)
    passed, errs = _run_verify(data_dir, d1)
    assert not passed and any("forbidden role" in e.lower() for e in errs)

    # 2. Single-fold opposite-sign collapsed L_T (pooled std stays large, min_fold_std == 0!)
    d2 = _clone_teacher(src, tmp_path / "fold_collapse")
    lat_tbl2 = pq.read_table(d2 / LATENTS_FILENAME)
    fids = [int(v) for v in lat_tbl2.column("fold_id").to_pylist()]
    roles2 = lat_tbl2.column("role").to_pylist()
    n_rows = lat_tbl2.num_rows
    new_cols: list[pa.Array] = []
    for col_name in lat_tbl2.column_names:
        if col_name.startswith("lt_"):
            arr = lat_tbl2.column(col_name).to_numpy(zero_copy_only=False).copy()
            for i in range(n_rows):
                if roles2[i] == "test":
                    # Constant per fold, opposite signs across folds -> pooled std > 1e-4, fold = 0
                    arr[i] = np.float32(1.0 if (fids[i] % 2 == 0) else -1.0)
            new_cols.append(pa.array(arr, type=pa.float32()))
        else:
            new_cols.append(lat_tbl2.column(col_name).combine_chunks())
    mutated2 = pa.Table.from_arrays(new_cols, schema=lat_tbl2.schema)
    pq.write_table(mutated2, d2 / LATENTS_FILENAME, compression="zstd")
    _update_audit_shas(d2)
    passed, errs = _run_verify(data_dir, d2)
    assert not passed and any("per-fold oof l_t collapsed" in e.lower() for e in errs)


def test_verifier_catches_nan_prob_logit_drift_and_metric_tampering(
    verified_teacher_source: tuple[Path, Path],
    tmp_path: Path,
) -> None:
    """Gate 2, 3, and 5 catch NaN probs, logit-to-prob mismatch, vk_epoch & metric tampering."""
    data_dir, src = verified_teacher_source

    # 1. NaN probability in OOF
    d1 = _clone_teacher(src, tmp_path / "nan_prob")
    oof = pq.read_table(d1 / OOF_FILENAME)
    probs = oof.column("y_prob").to_numpy(zero_copy_only=False).copy()
    probs[0] = np.nan
    idx_p = oof.schema.get_field_index("y_prob")
    mut_oof = oof.set_column(
        idx_p, pa.field("y_prob", pa.float64(), nullable=False), pa.array(probs, type=pa.float64())
    )
    pq.write_table(mut_oof, d1 / OOF_FILENAME, compression="zstd")
    _update_audit_shas(d1)
    passed, errs = _run_verify(data_dir, d1)
    assert not passed and any("nan or inf" in e.lower() for e in errs)

    # 2. Logit-to-y_prob mismatch
    d2 = _clone_teacher(src, tmp_path / "logit_mismatch")
    oof2 = pq.read_table(d2 / OOF_FILENAME)
    probs2 = oof2.column("y_prob").to_numpy(zero_copy_only=False).copy()
    probs2[0] = 0.01 if probs2[0] > 0.5 else 0.99
    mut_oof2 = oof2.set_column(
        idx_p, pa.field("y_prob", pa.float64(), nullable=False), pa.array(probs2, type=pa.float64())
    )
    pq.write_table(mut_oof2, d2 / OOF_FILENAME, compression="zstd")
    _update_audit_shas(d2)
    passed, errs = _run_verify(data_dir, d2)
    assert not passed and any("logit mismatch" in e.lower() for e in errs)

    # 3. Tampered metric + vk_epoch in teacher_audit.json + CLI exit code 1
    d3 = _clone_teacher(src, tmp_path / "tampered_audit")
    audit_path = d3 / TEACHER_AUDIT_FILENAME
    raw = json.loads(audit_path.read_text(encoding="utf-8"))
    raw["metrics"][0]["auroc"] = 0.9999 if raw["metrics"][0]["auroc"] < 0.9 else 0.0001
    raw["fold_records"][0]["vk_epoch"] = 2 if raw["fold_records"][0]["vk_epoch"] == 1 else 1
    audit_path.write_text(json.dumps(raw, indent=2), encoding="utf-8")
    passed, errs = _run_verify(data_dir, d3)
    assert not passed
    assert any("metric recomputation mismatch" in e.lower() for e in errs)
    assert any("vk_epoch mismatch" in e.lower() for e in errs)

    runner = CliRunner()
    cli_res = runner.invoke(
        cli_app,
        [
            "teacher",
            "verify",
            "deap",
            "--mode",
            "multimodal",
            "--eeg-encoder",
            "mock",
            "--ppg-encoder",
            "mock",
            "--synthetic",
            "--skip-dvc",
            "--data-dir",
            str(data_dir),
            "--teacher-dir",
            str(d3),
        ],
    )
    assert cli_res.exit_code == 1


def test_verifier_catches_upstream_manifest_hash_drift(
    verified_teacher_source: tuple[Path, Path],
    tmp_path: Path,
) -> None:
    """Gate 1 fails loudly if teacher_audit.json manifest/split/norm hashes drift."""
    data_dir, src = verified_teacher_source
    d1 = _clone_teacher(src, tmp_path / "manifest_drift")
    _update_audit_shas(d1, manifest_sha256="a" * 64)
    passed, errs = _run_verify(data_dir, d1)
    assert not passed and any("manifest_sha256" in e.lower() for e in errs)

    d2 = _clone_teacher(src, tmp_path / "split_drift")
    raw2 = json.loads((d2 / TEACHER_AUDIT_FILENAME).read_text(encoding="utf-8"))
    raw2["split_sha256_by_protocol"]["loso"] = "b" * 64
    (d2 / TEACHER_AUDIT_FILENAME).write_text(json.dumps(raw2, indent=2), encoding="utf-8")
    passed, errs = _run_verify(data_dir, d2)
    assert not passed and any("split_sha256_by_protocol" in e.lower() for e in errs)

    d3 = _clone_teacher(src, tmp_path / "norm_prov_drift")
    raw3 = json.loads((d3 / TEACHER_AUDIT_FILENAME).read_text(encoding="utf-8"))
    raw3["modality_provenance"]["eeg"]["norm_audit_config_hash"] = "c" * 64
    (d3 / TEACHER_AUDIT_FILENAME).write_text(json.dumps(raw3, indent=2), encoding="utf-8")
    passed, errs = _run_verify(data_dir, d3)
    assert not passed and any("provenance drift" in e.lower() for e in errs)


def test_verifier_catches_pooled_collapse_missing_roles_and_oof_bounds(
    verified_teacher_source: tuple[Path, Path],
    tmp_path: Path,
) -> None:
    """Gates 2, 3, and 4 catch pooled L_T collapse, missing roles/final, and bad y_prob/y_pred."""
    data_dir, src = verified_teacher_source

    # 1. Missing vk checkpoint
    d0 = _clone_teacher(src, tmp_path / "missing_vk")
    (d0 / CHECKPOINTS_DIRNAME / "loso" / "fold_0" / VK_CHECKPOINT_FILENAME).unlink()
    passed, errs = _run_verify(data_dir, d0)
    assert not passed and any("checkpoint" in e.lower() for e in errs)

    # 2. Pooled collapsed L_T (all zeros)
    d1 = _clone_teacher(src, tmp_path / "pooled_collapse")
    lat = pq.read_table(d1 / LATENTS_FILENAME)
    zero_cols = [
        pa.array(np.zeros(lat.num_rows, dtype=np.float32), type=pa.float32())
        if name.startswith("lt_")
        else lat.column(name).combine_chunks()
        for name in lat.column_names
    ]
    pq.write_table(
        pa.Table.from_arrays(zero_cols, schema=lat.schema),
        d1 / LATENTS_FILENAME,
        compression="zstd",
    )
    _update_audit_shas(d1)
    passed, errs = _run_verify(data_dir, d1)
    assert not passed and any("pooled oof l_t collapsed" in e.lower() for e in errs)

    # 3. Missing train rows in teacher_latents.parquet
    d2 = _clone_teacher(src, tmp_path / "missing_train_latents")
    lat2 = pq.read_table(d2 / LATENTS_FILENAME)
    no_train = lat2.filter(pc.not_equal(lat2.column("role"), "train"))
    pq.write_table(no_train, d2 / LATENTS_FILENAME, compression="zstd")
    _update_audit_shas(d2)
    passed, errs = _run_verify(data_dir, d2)
    assert not passed and any("active-role coverage mismatch" in e.lower() for e in errs)

    # 4. Missing final rows in oof_predictions.parquet
    d3 = _clone_teacher(src, tmp_path / "missing_final_oof")
    oof3 = pq.read_table(d3 / OOF_FILENAME)
    only_vk = oof3.filter(pc.not_equal(oof3.column("checkpoint_type"), "final"))
    pq.write_table(only_vk, d3 / OOF_FILENAME, compression="zstd")
    _update_audit_shas(d3)
    passed, errs = _run_verify(data_dir, d3)
    assert not passed and any("coverage mismatch" in e.lower() for e in errs)

    # 5. Out-of-bounds y_prob (> 1.0) and flipped y_pred threshold mismatch
    d4 = _clone_teacher(src, tmp_path / "bad_prob_bounds")
    oof4 = pq.read_table(d4 / OOF_FILENAME)
    probs4 = oof4.column("y_prob").to_numpy(zero_copy_only=False).copy()
    probs4[0] = 1.25
    preds4 = oof4.column("y_pred").to_numpy(zero_copy_only=False).copy()
    preds4[1] = 1 - preds4[1]
    idx_p = oof4.schema.get_field_index("y_prob")
    idx_yp = oof4.schema.get_field_index("y_pred")
    mut4 = oof4.set_column(
        idx_p, pa.field("y_prob", pa.float64(), nullable=False), pa.array(probs4, type=pa.float64())
    ).set_column(
        idx_yp, pa.field("y_pred", pa.int64(), nullable=False), pa.array(preds4, type=pa.int64())
    )
    pq.write_table(mut4, d4 / OOF_FILENAME, compression="zstd")
    _update_audit_shas(d4)
    passed, errs = _run_verify(data_dir, d4)
    assert not passed
    assert any("outside [0.0, 1.0]" in e.lower() for e in errs)
    assert any("threshold mismatch" in e.lower() for e in errs)
