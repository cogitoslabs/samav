"""Offline unit & integration tests for P1-S11 teacher training pipeline, job_spec, and CLI."""

import json
import os
import shutil
import struct
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from samav.baselines.verifier import OOF_ARROW_SCHEMA as BASELINE_OOF_ARROW_SCHEMA
from samav.cli.main import app as cli_app
from samav.compute.sync import sync_run_bundle
from samav.config.loader import ConfigLoadRequest, load_config, resolve_default_config_dir
from samav.config.schema import TeacherConfig
from samav.data.pipeline import DeapPipelineRequest, run_deap_pipeline
from samav.embeddings.eeg_pipeline import EegEmbeddingRequest, run_eeg_embedding_pipeline
from samav.embeddings.ppg_pipeline import PpgEmbeddingRequest, run_ppg_embedding_pipeline
from samav.errors import TeacherError
from samav.normalization.pipeline import (
    NormalizationPipelineRequest,
    run_normalization_pipeline,
)
from samav.splits.pipeline import SplitsPipelineRequest, run_splits_pipeline
from samav.teacher._safetensors_io import (
    expected_checkpoint_tensor_shapes,
    inspect_safetensors_header,
    read_f32_safetensors,
    write_f32_safetensors,
)
from samav.teacher.data_loader import (
    check_latents_byte_budget,
    estimate_local_latents_bytes_from_splits,
    estimate_teacher_latents_bytes,
    resolve_encoders_for_mode,
    resolve_teacher_dirs,
)
from samav.teacher.job_spec import build_remote_teacher_job_spec
from samav.teacher.pipeline import (
    TeacherPipelineRequest,
    plan_teacher_dry_run,
    run_teacher_pipeline,
)
from samav.teacher.schemas import (
    CHECKPOINTS_DIRNAME,
    HISTORY_FILENAME,
    LATENTS_FILENAME,
    OOF_FILENAME,
    TEACHER_AUDIT_FILENAME,
    TEACHER_LOCK_FILENAME,
    VK_CHECKPOINT_FILENAME,
)
from samav.teacher.verifier import verify_teacher
from samav.tracking.mlflow_client import MAX_RUN_PARAMS, _flatten_mapping

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = resolve_default_config_dir()


@pytest.fixture(scope="module")
def synthetic_teacher_workspace(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Build real-shaped synthetic DEAP -> splits -> mock EEG/PPG -> P1-S10 normalized data."""
    data_dir = tmp_path_factory.mktemp("teacher_ws") / "data"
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
    cfg_eeg = load_config(
        ConfigLoadRequest(config_dir=CONFIG_DIR, overrides=("embeddings=eeg_mock",))
    )
    run_eeg_embedding_pipeline(
        EegEmbeddingRequest(
            config=cfg_eeg,
            synthetic=True,
            skip_cloud=True,
            skip_dvc=True,
            data_dir=data_dir,
        )
    )
    cfg_ppg = load_config(
        ConfigLoadRequest(config_dir=CONFIG_DIR, overrides=("embeddings=ppg_mock",))
    )
    run_ppg_embedding_pipeline(
        PpgEmbeddingRequest(
            config=cfg_ppg,
            synthetic=True,
            skip_cloud=True,
            skip_dvc=True,
            data_dir=data_dir,
        )
    )
    for mod in ("eeg", "ppg"):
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
    return data_dir


def test_teacher_config_invariants_and_max_run_params_budget() -> None:
    """Verify TeacherConfig cross-field guards and SamavConfig + RunBundle <= MAX_RUN_PARAMS."""
    for emb_preset in (
        "eeg_luna",
        "eeg_reve",
        "ppg_normwear2",
        "ppg_mock",
        "eda_edamame",
        "eda_mock",
    ):
        for teacher_preset in ("default", "eeg_only", "full_multimodal", "mock"):
            cfg = load_config(
                ConfigLoadRequest(
                    config_dir=CONFIG_DIR,
                    overrides=(f"embeddings={emb_preset}", f"teacher={teacher_preset}"),
                )
            )
            flat = _flatten_mapping(cfg.model_dump(mode="json"))
            assert len(flat) + 8 <= MAX_RUN_PARAMS, (
                f"SamavConfig ({len(flat)}) + RunBundle (8) exceeded "
                f"MAX_RUN_PARAMS ({MAX_RUN_PARAMS})"
            )

    default_cfg = load_config(ConfigLoadRequest(config_dir=CONFIG_DIR))
    assert default_cfg.teacher is not None
    base_kwargs: dict[str, Any] = default_cfg.teacher.model_dump()
    assert base_kwargs["mode"] == "multimodal"


def test_teacher_config_enforces_mode_modality_bijection() -> None:
    """Enforce exact mode-modality bijection across eeg_only, multimodal, and full_multimodal."""
    cfg = load_config(ConfigLoadRequest(config_dir=CONFIG_DIR))
    assert cfg.teacher is not None
    raw = cfg.teacher.model_dump()

    with pytest.raises(ValidationError, match="multimodal"):
        TeacherConfig(**{**raw, "modalities": ("eeg", "ppg", "eda")})

    fm = TeacherConfig(**{**raw, "mode": "full_multimodal", "modalities": ("eeg", "ppg", "eda")})
    assert fm.model_name == "full_multimodal_teacher"

    with pytest.raises(ValidationError, match="full_multimodal"):
        TeacherConfig(**{**raw, "mode": "full_multimodal", "modalities": ("eeg", "ppg")})

    with pytest.raises(ValidationError, match="full_multimodal"):
        TeacherConfig(**{**raw, "mode": "full_multimodal", "modalities": ("eeg", "eda", "ppg")})

    with pytest.raises(ValidationError, match="eeg_only"):
        TeacherConfig(**{**raw, "mode": "eeg_only", "modalities": ("eeg", "ppg")})

    with pytest.raises(ValidationError, match="multimodal"):
        TeacherConfig(**{**raw, "mode": "multimodal", "modalities": ("ppg", "eeg")})

    with pytest.raises(ValidationError, match="unique"):
        TeacherConfig(**{**raw, "modalities": ("eeg", "eeg")})


def test_safetensors_io_round_trip_and_malformed_rejection(tmp_path: Path) -> None:
    """Verify pure-Python F32 safetensors writer/reader and header corruption rejection."""
    out_file = tmp_path / "weights.safetensors"
    tensors = {
        "a": np.asarray([[1.0, -2.5], [3.25, 0.0]], dtype=np.float32),
        "b": np.asarray([0.5, -0.5], dtype=np.float32),
    }
    write_f32_safetensors(out_file, tensors, metadata={"trainer": "mock"})
    shapes = inspect_safetensors_header(
        out_file,
        max_bytes=1024 * 1024,
        expected_shapes={"a": (2, 2), "b": (2,)},
    )
    assert shapes == {"a": (2, 2), "b": (2,)}
    loaded = read_f32_safetensors(out_file, max_bytes=1024 * 1024)
    np.testing.assert_array_equal(loaded["a"], tensors["a"])
    np.testing.assert_array_equal(loaded["b"], tensors["b"])

    # Reject legacy-serialization / ZIP magic bytes
    bad_zip = tmp_path / "bad_zip.safetensors"
    bad_zip.write_bytes(b"PK\x03\x04" + b"\x00" * 32)
    with pytest.raises(TeacherError, match="legacy-serialization or ZIP"):
        inspect_safetensors_header(bad_zip, max_bytes=1024)

    bad_legacy = tmp_path / "bad_legacy.safetensors"
    bad_legacy.write_bytes(b"\x80\x04\x95" + b"\x00" * 32)
    with pytest.raises(TeacherError, match="legacy-serialization or ZIP"):
        inspect_safetensors_header(bad_legacy, max_bytes=1024)

    # Reject oversized file
    with pytest.raises(TeacherError, match="exceeds max_checkpoint_bytes"):
        inspect_safetensors_header(out_file, max_bytes=16)

    # Reject non-finite tensor on write
    bad_nan = tmp_path / "nan.safetensors"
    with pytest.raises(TeacherError, match="non-finite"):
        write_f32_safetensors(bad_nan, {"a": np.asarray([1.0, np.nan], dtype=np.float32)})

    # Reject malformed JSON header, non-F32 dtype, and non-contiguous offset gap
    bad_json = tmp_path / "bad_json.safetensors"
    raw_bad = b"{not-json"
    bad_json.write_bytes(struct.pack("<Q", len(raw_bad)) + raw_bad + b"\x00\x00\x00\x00")
    with pytest.raises(TeacherError, match="Invalid UTF-8 JSON"):
        inspect_safetensors_header(bad_json, max_bytes=1024)

    bad_dtype_hdr = json.dumps(
        {"a": {"dtype": "F16", "shape": [2], "data_offsets": [0, 4]}},
        separators=(",", ":"),
    ).encode("utf-8")
    bad_dtype = tmp_path / "bad_dtype.safetensors"
    bad_dtype.write_bytes(struct.pack("<Q", len(bad_dtype_hdr)) + bad_dtype_hdr + b"\x00" * 4)
    with pytest.raises(TeacherError, match="Unsupported dtype"):
        inspect_safetensors_header(bad_dtype, max_bytes=1024)

    gap_hdr = json.dumps(
        {"a": {"dtype": "F32", "shape": [1], "data_offsets": [4, 8]}},
        separators=(",", ":"),
    ).encode("utf-8")
    bad_gap = tmp_path / "bad_gap.safetensors"
    bad_gap.write_bytes(struct.pack("<Q", len(gap_hdr)) + gap_hdr + b"\x00" * 8)
    with pytest.raises(TeacherError, match="Non-contiguous or overlapping"):
        inspect_safetensors_header(bad_gap, max_bytes=1024)


def test_byte_budget_margin_and_colab_ro_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify 5-fold DEAP byte-budget headroom and 4-tree SAMAV_COLAB_CACHE_RO fallback."""
    # Default 5-fold DEAP: 68,608 active split rows, latent_dim=128 -> ~71.19 MiB <= 128 MiB
    est = estimate_teacher_latents_bytes(total_active_split_rows=68_608, latent_dim=128)
    assert est == 74_645_504
    assert est < 134_217_728
    check_latents_byte_budget(
        estimated_bytes=est, max_allowed_bytes=134_217_728, budget_label="max_bundle_bytes"
    )
    with pytest.raises(TeacherError, match="byte budget exceeded"):
        check_latents_byte_budget(
            estimated_bytes=est, max_allowed_bytes=10_000_000, budget_label="max_bundle_bytes"
        )

    # 4-tree SAMAV_COLAB_CACHE_RO fallback when local data_dir is empty
    local_data = tmp_path / "local_data"
    ro_cache = tmp_path / "gdrive_ro"
    (ro_cache / "processed" / "deap").mkdir(parents=True)
    (ro_cache / "processed" / "deap" / "manifest.parquet").write_bytes(b"stub")
    (ro_cache / "splits" / "deap").mkdir(parents=True)
    for proto in ("loso", "lso", "bi_disjoint"):
        (ro_cache / "splits" / "deap" / f"{proto}.parquet").write_bytes(b"stub")
    (ro_cache / "normalized" / "deap" / "eeg" / "luna").mkdir(parents=True)
    (ro_cache / "normalized" / "deap" / "eeg" / "luna" / "normalization_audit.json").write_text(
        "{}", encoding="utf-8"
    )
    (ro_cache / "normalized" / "deap" / "ppg" / "normwear2").mkdir(parents=True)
    (
        ro_cache / "normalized" / "deap" / "ppg" / "normwear2" / "normalization_audit.json"
    ).write_text("{}", encoding="utf-8")
    (ro_cache / "embeddings" / "deap" / "ppg" / "normwear2").mkdir(parents=True)
    (
        ro_cache / "embeddings" / "deap" / "ppg" / "normwear2" / "window_embeddings.parquet"
    ).write_bytes(b"stub")

    monkeypatch.setenv("SAMAV_COLAB_CACHE_RO", str(ro_cache))
    cfg = load_config(ConfigLoadRequest(config_dir=CONFIG_DIR))
    assert cfg.dataset and cfg.splits and cfg.normalization and cfg.teacher
    enc_map = resolve_encoders_for_mode(cfg.teacher, eeg_encoder="luna", ppg_encoder="normwear2")
    dirs = resolve_teacher_dirs(
        config=cfg,
        dataset_cfg=cfg.dataset,
        splits_cfg=cfg.splits,
        norm_cfg=cfg.normalization,
        teacher_cfg=cfg.teacher,
        dataset="deap",
        encoders_by_modality=enc_map,
        synthetic=False,
        data_dir=local_data,
    )
    assert dirs.processed_dir == (ro_cache / "processed" / "deap").resolve()
    assert dirs.splits_dir == (ro_cache / "splits" / "deap").resolve()
    assert dirs.normalized_root == (ro_cache / "normalized" / "deap").resolve()
    assert dirs.embeddings_root == (ro_cache / "embeddings" / "deap").resolve()


def test_mock_pipeline_cache_hit_staleness_stale_lock_and_atomic_swap(
    synthetic_teacher_workspace: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End-to-end mock pipeline: dry-run, train, cache-hit, staleness, stale lock, and rollback."""
    teacher_dir = tmp_path / "teacher_multimodal"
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
    req = TeacherPipelineRequest(
        config=cfg,
        dataset="deap",
        trainer="mock",
        eeg_encoder="mock",
        ppg_encoder="mock",
        synthetic=True,
        skip_cloud=True,
        skip_dvc=True,
        data_dir=synthetic_teacher_workspace,
        teacher_dir=teacher_dir,
    )

    # 1. Dry-run writes nothing
    plan = plan_teacher_dry_run(req)
    assert plan.total_folds == 9
    assert not teacher_dir.exists()

    # 2. Strict-full rejects 4-subject synthetic data
    with pytest.raises(TeacherError, match="Strict full-dataset check failed"):
        plan_teacher_dry_run(req.model_copy(update={"strict_full": True}))

    # 3. Stale lock recovery recorded in warnings
    teacher_dir.mkdir(parents=True, exist_ok=True)
    stale_lock = teacher_dir / TEACHER_LOCK_FILENAME
    stale_lock.write_text(
        json.dumps(
            {
                "pid": 999_999,
                "host": "stale-worker",
                "created_at_utc": "2020-01-01T00:00:00+00:00",
            }
        ),
        encoding="utf-8",
    )

    report1 = run_teacher_pipeline(req)
    assert report1.passed is True
    assert report1.cache_hit is False
    assert any("stale" in w.lower() for w in report1.warnings)

    # Clean directory check: only the 5 declared artifacts exist (zero lock/staging leftovers)
    top_names = sorted(p.name for p in teacher_dir.iterdir())
    assert top_names == sorted(
        [
            CHECKPOINTS_DIRNAME,
            OOF_FILENAME,
            LATENTS_FILENAME,
            HISTORY_FILENAME,
            TEACHER_AUDIT_FILENAME,
        ]
    )

    # Verify string-only dictionary encoding on teacher_latents.parquet (no float32 dict bloat)
    with pq.ParquetFile(teacher_dir / LATENTS_FILENAME) as pf:
        rg0 = pf.metadata.row_group(0)
        col_encodings = {
            rg0.column(i).path_in_schema: set(rg0.column(i).encodings)
            for i in range(rg0.num_columns)
        }
    assert "RLE_DICTIONARY" not in col_encodings["lt_0"]
    assert "RLE_DICTIONARY" not in col_encodings["logit_valence"]

    # Verify OOF Arrow schema parity with P1-S06 OOF_ARROW_SCHEMA and 18 metric entries
    oof_schema = pq.read_schema(teacher_dir / OOF_FILENAME)
    for field in BASELINE_OOF_ARROW_SCHEMA:
        actual_field = oof_schema.field(field.name)
        assert actual_field.type == field.type, f"Schema drift on {field.name}"
        assert actual_field.nullable is False
    assert len(report1.metrics) == 18

    # 4. Verified cache hit
    report2 = run_teacher_pipeline(req)
    assert report2.cache_hit is True
    assert report2.oof_sha256 == report1.oof_sha256

    # 5a. Staleness invalidation when teacher_config_hash changes (e.g. lr)
    cfg_new_lr = load_config(
        ConfigLoadRequest(
            config_dir=CONFIG_DIR,
            overrides=(
                "teacher=mock",
                "teacher.latent_dim=16",
                "teacher.proj_dim=16",
                "teacher.max_epochs=4",
                "teacher.lr=0.005",
            ),
        )
    )
    report_lr = run_teacher_pipeline(req.model_copy(update={"config": cfg_new_lr}))
    assert report_lr.cache_hit is False
    assert report_lr.teacher_config_hash != report1.teacher_config_hash

    # 5b. Staleness invalidation when seed changes
    cfg_new_seed = load_config(
        ConfigLoadRequest(
            config_dir=CONFIG_DIR,
            overrides=(
                "seed=99",
                "teacher=mock",
                "teacher.latent_dim=16",
                "teacher.proj_dim=16",
                "teacher.max_epochs=4",
            ),
        )
    )
    report3 = run_teacher_pipeline(req.model_copy(update={"config": cfg_new_seed}))
    assert report3.cache_hit is False
    assert report3.seed == 99

    # 6. --force two-step atomic swap succeeds on existing non-empty checkpoints/
    report4 = run_teacher_pipeline(req.model_copy(update={"force": True}))
    assert report4.cache_hit is False
    assert report4.passed is True

    # 7. Mid-promotion failure rolls back ALL 5 artifacts, preserving the prior healthy cache
    real_replace = os.replace

    def _failing_replace(src: Any, dst: Any) -> None:
        if Path(dst) == teacher_dir / OOF_FILENAME and Path(src).name.startswith(".staging_"):
            raise OSError("Simulated mid-promotion disk error")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", _failing_replace)
    with pytest.raises(TeacherError, match="rolled back=complete"):
        run_teacher_pipeline(req.model_copy(update={"force": True}))
    monkeypatch.setattr(os, "replace", real_replace)

    assert (teacher_dir / TEACHER_AUDIT_FILENAME).is_file()
    assert (
        teacher_dir / CHECKPOINTS_DIRNAME / "loso" / "fold_0" / VK_CHECKPOINT_FILENAME
    ).is_file()
    ver_after_fail = verify_teacher(
        config=cfg,
        dataset="deap",
        eeg_encoder="mock",
        ppg_encoder="mock",
        synthetic=True,
        check_dvc=False,
        data_dir=synthetic_teacher_workspace,
        teacher_dir=teacher_dir,
    )
    assert ver_after_fail.passed is True
    assert ver_after_fail.audit_report is not None
    assert ver_after_fail.audit_report.oof_sha256 == report4.oof_sha256
    assert not list(teacher_dir.glob(".backup_*"))


def test_uncentered_ppg_raw_embedding_sha_drift_rejected(
    synthetic_teacher_workspace: Path,
    tmp_path: Path,
) -> None:
    """data_loader rejects uncentered PPG raw embeddings whose SHA-256 drifted after P1-S10."""
    ws_copy = tmp_path / "drift_ws" / "data"
    shutil.copytree(synthetic_teacher_workspace, ws_copy)
    ppg_raw = ws_copy / "synthetic" / "embeddings" / "deap" / "ppg" / "mock"
    emb_path = ppg_raw / "window_embeddings.parquet"
    tbl = pq.read_table(emb_path)
    pq.write_table(tbl, emb_path, compression="snappy")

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
    with pytest.raises(TeacherError, match="SHA-256 drift"):
        plan_teacher_dry_run(
            TeacherPipelineRequest(
                config=cfg,
                dataset="deap",
                trainer="mock",
                eeg_encoder="mock",
                ppg_encoder="mock",
                synthetic=True,
                data_dir=ws_copy,
            )
        )


def test_torch_trainer_and_safetensors_interop(
    synthetic_teacher_workspace: Path,
    tmp_path: Path,
) -> None:
    """Verify TeacherFusionNet + trainer_torch + safetensors.torch interop when available."""
    pytest.importorskip("torch")
    st_torch = pytest.importorskip("safetensors.torch")

    cfg = load_config(
        ConfigLoadRequest(
            config_dir=CONFIG_DIR,
            overrides=(
                "teacher=mock",
                "teacher.latent_dim=16",
                "teacher.proj_dim=16",
                "teacher.max_epochs=3",
            ),
        )
    )
    torch_dir = tmp_path / "teacher_torch"
    rep_torch = run_teacher_pipeline(
        TeacherPipelineRequest(
            config=cfg,
            dataset="deap",
            trainer="torch",
            eeg_encoder="mock",
            ppg_encoder="mock",
            synthetic=True,
            skip_cloud=True,
            skip_dvc=True,
            data_dir=synthetic_teacher_workspace,
            teacher_dir=torch_dir,
        )
    )
    assert rep_torch.passed is True
    assert cfg.teacher is not None
    assert rep_torch.param_count <= cfg.teacher.max_param_count

    # Load torch-written checkpoint via both safetensors.torch and pure-Python _safetensors_io
    vk_torch = torch_dir / CHECKPOINTS_DIRNAME / "loso" / "fold_0" / VK_CHECKPOINT_FILENAME
    loaded_st = st_torch.load_file(str(vk_torch), device="cpu")
    loaded_py = read_f32_safetensors(vk_torch, max_bytes=33_554_432)
    assert set(loaded_st.keys()) == set(loaded_py.keys())

    # Cross-load pure-Python mock-written checkpoint via safetensors.torch.load_file()
    mock_dir = tmp_path / "teacher_mock"
    run_teacher_pipeline(
        TeacherPipelineRequest(
            config=cfg,
            dataset="deap",
            trainer="mock",
            eeg_encoder="mock",
            ppg_encoder="mock",
            synthetic=True,
            skip_cloud=True,
            skip_dvc=True,
            data_dir=synthetic_teacher_workspace,
            teacher_dir=mock_dir,
        )
    )
    vk_mock = mock_dir / CHECKPOINTS_DIRNAME / "loso" / "fold_0" / VK_CHECKPOINT_FILENAME
    loaded_mock_in_torch = st_torch.load_file(str(vk_mock), device="cpu")
    exp_shapes = expected_checkpoint_tensor_shapes(
        ("eeg", "ppg"), {"eeg": 64, "ppg": 64}, proj_dim=16, latent_dim=16
    )
    assert {k: tuple(v.shape) for k, v in loaded_mock_in_torch.items()} == exp_shapes


def test_job_spec_run_bundle_sync_and_cli_mode_all(
    synthetic_teacher_workspace: Path,
    tmp_path: Path,
) -> None:
    """Verify remote job_spec, RunBundle replay with zero param collisions, and CLI --mode all."""
    cfg_mm = load_config(
        ConfigLoadRequest(
            config_dir=CONFIG_DIR,
            overrides=(
                "compute=colab_gpu",
                "compute.gdrive_cache_dir=/content/drive/MyDrive/samav_cache",
            ),
        )
    )
    assert cfg_mm.dataset and cfg_mm.teacher
    colab_spec = build_remote_teacher_job_spec(
        cfg=cfg_mm,
        dataset_cfg=cfg_mm.dataset,
        teacher_cfg=cfg_mm.teacher,
        eeg_encoder="luna",
        ppg_encoder="normwear2",
        trainer="torch",
        backend="colab",
        synthetic=False,
        force=False,
        strict_full=False,
        skip_cloud=False,
        skip_dvc=False,
        estimated_latents_bytes=74_645_504,
    )
    assert colab_spec.profile.mount_gdrive_ro is True
    assert "teacher/deap/multimodal/checkpoints" in colab_spec.output_rel_paths
    assert colab_spec.dvc_targets == ("data/teacher/deap/multimodal",)
    assert colab_spec.dvc_pull_targets == ()
    assert colab_spec.cache_rel_paths == (
        "processed/deap",
        "splits/deap",
        "normalized/deap/eeg/luna",
        "normalized/deap/ppg/normwear2",
        "embeddings/deap/ppg/normwear2",
    )

    cfg_spot = load_config(
        ConfigLoadRequest(config_dir=CONFIG_DIR, overrides=("compute=spot_gpu",))
    )
    assert cfg_spot.dataset and cfg_spot.teacher
    spot_spec = build_remote_teacher_job_spec(
        cfg=cfg_spot,
        dataset_cfg=cfg_spot.dataset,
        teacher_cfg=cfg_spot.teacher,
        eeg_encoder="luna",
        ppg_encoder="normwear2",
        trainer="torch",
        backend="aws_spot",
        synthetic=False,
        force=False,
        strict_full=False,
        skip_cloud=False,
        skip_dvc=False,
    )
    assert "data/embeddings/deap/ppg/normwear2" in spot_spec.dvc_pull_targets
    assert "data/normalized/deap/ppg/normwear2" in spot_spec.dvc_pull_targets

    with pytest.raises(TeacherError, match="Mock teacher trainer"):
        build_remote_teacher_job_spec(
            cfg=cfg_spot,
            dataset_cfg=cfg_spot.dataset,
            teacher_cfg=cfg_spot.teacher,
            eeg_encoder="luna",
            ppg_encoder="normwear2",
            trainer="mock",
            backend="aws_spot",
            synthetic=False,
            force=False,
            strict_full=False,
            skip_cloud=True,
            skip_dvc=True,
        )

    with pytest.raises(TeacherError, match="Synthetic teacher training"):
        build_remote_teacher_job_spec(
            cfg=cfg_spot,
            dataset_cfg=cfg_spot.dataset,
            teacher_cfg=cfg_spot.teacher,
            eeg_encoder="mock",
            ppg_encoder="mock",
            trainer="torch",
            backend="aws_spot",
            synthetic=True,
            force=False,
            strict_full=False,
            skip_cloud=True,
            skip_dvc=True,
        )

    cfg_colab_no_gdrive = load_config(
        ConfigLoadRequest(
            config_dir=CONFIG_DIR,
            overrides=("compute=colab_gpu", "compute.gdrive_cache_dir=null"),
        )
    )
    assert cfg_colab_no_gdrive.dataset and cfg_colab_no_gdrive.teacher
    with pytest.raises(TeacherError, match="gdrive_cache_dir"):
        build_remote_teacher_job_spec(
            cfg=cfg_colab_no_gdrive,
            dataset_cfg=cfg_colab_no_gdrive.dataset,
            teacher_cfg=cfg_colab_no_gdrive.teacher,
            eeg_encoder="luna",
            ppg_encoder="normwear2",
            trainer="torch",
            backend="colab",
            synthetic=False,
            force=False,
            strict_full=False,
            skip_cloud=True,
            skip_dvc=True,
        )

    with pytest.raises(TeacherError, match="byte budget exceeded"):
        build_remote_teacher_job_spec(
            cfg=cfg_mm,
            dataset_cfg=cfg_mm.dataset,
            teacher_cfg=cfg_mm.teacher,
            eeg_encoder="luna",
            ppg_encoder="normwear2",
            trainer="torch",
            backend="colab",
            synthetic=False,
            force=False,
            strict_full=False,
            skip_cloud=True,
            skip_dvc=True,
            estimated_latents_bytes=500_000_000,
        )

    # Emit RunBundle for eeg_only and replay under default (multimodal) SamavConfig
    cfg_eeg_only = load_config(
        ConfigLoadRequest(
            config_dir=CONFIG_DIR,
            overrides=(
                "teacher=eeg_only",
                "teacher.latent_dim=16",
                "teacher.proj_dim=16",
                "teacher.max_epochs=4",
            ),
        )
    )
    run_teacher_pipeline(
        TeacherPipelineRequest(
            config=cfg_eeg_only,
            dataset="deap",
            trainer="mock",
            eeg_encoder="mock",
            ppg_encoder="mock",
            synthetic=True,
            skip_cloud=True,
            skip_dvc=True,
            data_dir=synthetic_teacher_workspace,
            emit_run_bundle=True,
            reported_backend="colab",
            reported_profile="colab_gpu",
        )
    )
    bundles = list((synthetic_teacher_workspace / "compute" / "runs").glob("*/run_bundle.json"))
    assert len(bundles) >= 1
    default_cfg = load_config(ConfigLoadRequest(config_dir=CONFIG_DIR))
    sync_res = sync_run_bundle(
        bundles[-1],
        config=default_cfg,
        repo_root=REPO_ROOT,
        data_dir=synthetic_teacher_workspace,
        skip_dvc=True,
        dry_run=True,
    )
    assert len(sync_res.synced_bundle_ids) == 1

    # CLI: --mode all train + verify (text & json) + remote --export-notebook --dry-run
    runner = CliRunner()
    res_train = runner.invoke(
        cli_app,
        [
            "teacher",
            "train",
            "deap",
            "--mode",
            "all",
            "--trainer",
            "mock",
            "--eeg-encoder",
            "mock",
            "--ppg-encoder",
            "mock",
            "--synthetic",
            "--backend",
            "local",
            "--skip-cloud",
            "--skip-dvc",
            "--data-dir",
            str(synthetic_teacher_workspace),
            "-o",
            "teacher.latent_dim=16",
            "-o",
            "teacher.proj_dim=16",
            "-o",
            "teacher.max_epochs=4",
        ],
    )
    assert res_train.exit_code == 0, res_train.output

    res_verify = runner.invoke(
        cli_app,
        [
            "teacher",
            "verify",
            "deap",
            "--mode",
            "all",
            "--eeg-encoder",
            "mock",
            "--ppg-encoder",
            "mock",
            "--synthetic",
            "--skip-dvc",
            "--data-dir",
            str(synthetic_teacher_workspace),
            "--format",
            "json",
        ],
    )
    assert res_verify.exit_code == 0, res_verify.output
    parsed_ver = json.loads(res_verify.output)
    assert parsed_ver["passed"] is True
    assert set(parsed_ver["results"].keys()) == {"multimodal", "eeg_only"}

    # --mode all rejects --teacher-dir and -o teacher=...
    res_bad = runner.invoke(
        cli_app,
        [
            "teacher",
            "train",
            "deap",
            "--mode",
            "all",
            "--trainer",
            "mock",
            "--teacher-dir",
            str(tmp_path / "custom"),
        ],
    )
    assert res_bad.exit_code == 1

    res_bad_ov = runner.invoke(
        cli_app,
        [
            "teacher",
            "train",
            "deap",
            "--mode",
            "all",
            "--trainer",
            "mock",
            "-o",
            "teacher=mock",
        ],
    )
    assert res_bad_ov.exit_code == 1

    # Local dry-run and text verify output
    dry_dir = tmp_path / "dry_teacher_out"
    res_dry = runner.invoke(
        cli_app,
        [
            "teacher",
            "train",
            "deap",
            "--mode",
            "multimodal",
            "--trainer",
            "mock",
            "--eeg-encoder",
            "mock",
            "--ppg-encoder",
            "mock",
            "--synthetic",
            "--dry-run",
            "--data-dir",
            str(synthetic_teacher_workspace),
            "--teacher-dir",
            str(dry_dir),
        ],
    )
    assert res_dry.exit_code == 0, res_dry.output
    assert "Dry-Run Plan" in res_dry.output
    assert not dry_dir.exists()

    res_ver_txt = runner.invoke(
        cli_app,
        [
            "teacher",
            "verify",
            "deap",
            "--mode",
            "all",
            "--eeg-encoder",
            "mock",
            "--ppg-encoder",
            "mock",
            "--synthetic",
            "--skip-dvc",
            "--data-dir",
            str(synthetic_teacher_workspace),
            "--format",
            "text",
        ],
    )
    assert res_ver_txt.exit_code == 0, res_ver_txt.output
    assert "PASS" in res_ver_txt.output

    # Remote notebook export dry-run
    res_nb = runner.invoke(
        cli_app,
        [
            "teacher",
            "train",
            "deap",
            "--mode",
            "multimodal",
            "--trainer",
            "torch",
            "--eeg-encoder",
            "luna",
            "--ppg-encoder",
            "normwear2",
            "--backend",
            "colab",
            "--export-notebook",
            "--dry-run",
            "--data-dir",
            str(tmp_path / "nb_data"),
            "--out-dir",
            str(tmp_path / "nb_out"),
            "-o",
            "compute.gdrive_cache_dir=/content/drive/MyDrive/samav_cache",
        ],
    )
    assert res_nb.exit_code == 0, res_nb.output


def test_dvc_yaml_registers_split_teacher_stages() -> None:
    """Confirm dvc.yaml declares independent multimodal and eeg_only teacher stages."""
    text = (REPO_ROOT / "dvc.yaml").read_text(encoding="utf-8")
    assert "train_teacher_deap_multimodal:" in text
    assert "data/teacher/deap/multimodal" in text
    assert "data/embeddings/deap/ppg/normwear2" in text
    assert "train_teacher_deap_eeg_only:" in text
    assert "data/teacher/deap/eeg_only" in text


def test_rework_guards_split_only_estimate_config_dvc_paths_and_strict_labels(
    synthetic_teacher_workspace: Path,
    tmp_path: Path,
) -> None:
    """Verify B-3 split-only byte estimate, B-6 config-derived DVC paths/overrides, B-9 labels."""
    cfg = load_config(ConfigLoadRequest(config_dir=CONFIG_DIR))
    assert cfg.splits and cfg.teacher and cfg.dataset

    # B-3: Missing local splits returns None; corrupt split raises TeacherError (not swallowed)
    empty_splits = tmp_path / "no_splits"
    assert (
        estimate_local_latents_bytes_from_splits(
            splits_dir=empty_splits, splits_cfg=cfg.splits, teacher_cfg=cfg.teacher
        )
        is None
    )
    corrupt_splits = tmp_path / "corrupt_splits"
    corrupt_splits.mkdir()
    for proto in cfg.splits.protocols:
        (corrupt_splits / f"{proto}.parquet").write_bytes(b"not a parquet file")
    with pytest.raises(TeacherError, match="Failed reading local split table"):
        estimate_local_latents_bytes_from_splits(
            splits_dir=corrupt_splits, splits_cfg=cfg.splits, teacher_cfg=cfg.teacher
        )

    # B-3: Valid split directory estimates bytes without touching embeddings/manifest
    syn_splits = synthetic_teacher_workspace / "synthetic" / "splits" / "deap"
    est = estimate_local_latents_bytes_from_splits(
        splits_dir=syn_splits, splits_cfg=cfg.splits, teacher_cfg=cfg.teacher
    )
    assert est is not None and est > 0

    # B-6: DVC paths derive from config subdirs and non-compute overrides forward to remote command
    cfg_custom = load_config(
        ConfigLoadRequest(
            config_dir=CONFIG_DIR,
            overrides=(
                "compute=spot_gpu",
                "teacher.teacher_subdir=custom_teacher",
                "splits.splits_subdir=custom_splits",
                "normalization.normalized_subdir=custom_norm",
            ),
        )
    )
    assert cfg_custom.dataset and cfg_custom.teacher
    spec = build_remote_teacher_job_spec(
        cfg=cfg_custom,
        dataset_cfg=cfg_custom.dataset,
        teacher_cfg=cfg_custom.teacher,
        eeg_encoder="luna",
        ppg_encoder="normwear2",
        trainer="torch",
        backend="aws_spot",
        synthetic=False,
        force=False,
        strict_full=False,
        skip_cloud=True,
        skip_dvc=False,
        overrides=("teacher.max_epochs=12", "compute.gpu_type=T4"),
    )
    assert spec.dvc_targets == ("data/custom_teacher/deap/multimodal",)
    assert "data/custom_splits/deap" in spec.dvc_pull_targets
    assert "data/custom_norm/deap/eeg/luna" in spec.dvc_pull_targets
    assert "-o teacher.max_epochs=12" in spec.command
    assert "compute.gpu_type" not in spec.command

    with pytest.raises(TeacherError, match="Unsafe or malformed Hydra override"):
        build_remote_teacher_job_spec(
            cfg=cfg_custom,
            dataset_cfg=cfg_custom.dataset,
            teacher_cfg=cfg_custom.teacher,
            eeg_encoder="luna",
            ppg_encoder="normwear2",
            trainer="torch",
            backend="aws_spot",
            synthetic=False,
            force=False,
            strict_full=False,
            skip_cloud=True,
            skip_dvc=True,
            overrides=("teacher.lr=0.01;rm -rf /",),
        )

    # B-9: Manifest rejects out-of-{0,1} valence_bin at boundary
    ws_bad = tmp_path / "bad_labels_ws" / "data"
    shutil.copytree(synthetic_teacher_workspace, ws_bad)
    manifest_p = ws_bad / "synthetic" / "processed" / "deap" / "manifest.parquet"
    tbl = pq.read_table(manifest_p)
    bad_vals = [
        2 if i == 0 else int(v) for i, v in enumerate(tbl.column("valence_bin").to_pylist())
    ]
    col_idx = tbl.schema.get_field_index("valence_bin")
    tbl_bad = tbl.set_column(col_idx, "valence_bin", [bad_vals])
    pq.write_table(tbl_bad, manifest_p)
    cfg_mock = load_config(ConfigLoadRequest(config_dir=CONFIG_DIR, overrides=("teacher=mock",)))
    with pytest.raises(TeacherError, match="expected exact integer 0 or 1"):
        plan_teacher_dry_run(
            TeacherPipelineRequest(
                config=cfg_mock,
                dataset="deap",
                trainer="mock",
                eeg_encoder="mock",
                ppg_encoder="mock",
                synthetic=True,
                data_dir=ws_bad,
            )
        )
