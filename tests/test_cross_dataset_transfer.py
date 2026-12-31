"""Tests for P1-S15: ECG/0-EDA baselines, pure-NumPy safetensors, and zero-shot transfer."""

import hashlib
import importlib.util
import json
import os
import struct
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from typer.testing import CliRunner

from samav.baselines.pipeline import BaselinesPipelineRequest, run_baselines_pipeline
from samav.cli.main import app
from samav.config.loader import (
    ConfigLoadRequest,
    compose_dataset_split_overrides,
    load_config,
    resolve_default_config_dir,
)
from samav.config.schema import Modality
from samav.data.adapters.dens_synthetic import _synthesize_recording
from samav.data.pipeline import (
    DeapPipelineRequest,
    DensPipelineRequest,
    run_deap_pipeline,
    run_dens_pipeline,
)
from samav.embeddings.base import EmbeddingAuditReport
from samav.embeddings.eeg_pipeline import EegEmbeddingRequest, run_eeg_embedding_pipeline
from samav.embeddings.ppg_pipeline import PpgEmbeddingRequest, run_ppg_embedding_pipeline
from samav.errors import EvaluationError, TeacherError
from samav.eval._io import build_eval_config_overrides
from samav.eval._safetensors_infer import (
    expected_teacher_tensor_shapes,
    forward_teacher_numpy,
    read_verified_f32_safetensors,
)
from samav.eval.bootstrap import (
    PairedBootstrapRequest,
    paired_subject_bootstrap,
    paired_subject_bootstrap_with_candidate_ci,
)
from samav.eval.schemas import (
    TRANSFER_AUDIT_FILENAME,
    TRANSFER_BOOTSTRAP_FILENAME,
    TRANSFER_PREDICTIONS_FILENAME,
    ConcordanceAuditResult,
    TransferBootstrapResult,
    UpstreamEmbeddingProvenance,
    UpstreamNormProvenance,
    UpstreamTransferFoldRecord,
    UpstreamTransferModalityProvenance,
    UpstreamTransferTeacherProvenance,
)
from samav.eval.transfer import (
    TransferPipelineRequest,
    _build_transfer_mlflow_metrics,
    _log_transfer_to_mlflow,
    plan_transfer_dry_run,
    run_transfer_pipeline,
    verify_transfer,
)
from samav.eval.verifier import compute_eval_config_hash
from samav.features.cache import compute_feature_config_hash
from samav.features.peripheral import CARDIAC_FEATURE_COLUMNS, extract_peripheral_window
from samav.normalization.pipeline import NormalizationPipelineRequest, run_normalization_pipeline
from samav.normalization.schemas import NormalizationAuditReport
from samav.splits.pipeline import SplitsPipelineRequest, run_splits_pipeline
from samav.splits.verifier import compute_file_sha256
from samav.teacher._safetensors_io import write_f32_safetensors
from samav.teacher.data_loader import resolve_teacher_context
from samav.teacher.pipeline import TeacherPipelineRequest, run_teacher_pipeline
from samav.teacher.schemas import FoldTrainingRecord, ModalityInputProvenance, TeacherAuditReport
from samav.teacher.trainer_mock import _forward_mock
from samav.tracking.mlflow_client import MAX_RUN_PARAMS, TrackedRunRecord

_HAS_BIOSIGNAL = importlib.util.find_spec("neurokit2") is not None
_HAS_TORCH = importlib.util.find_spec("torch") is not None
_FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
_RUNNER = CliRunner()


def _flatten_dict(data: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in data.items():
        key = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict):
            out.update(_flatten_dict(v, key))
        else:
            out[key] = v
    return out


def _load_cfg(*overrides: str) -> Any:
    return load_config(
        ConfigLoadRequest(
            config_dir=resolve_default_config_dir(),
            overrides=overrides,
        )
    )


def test_config_param_count_and_eval_hash_invariance() -> None:
    cfg = _load_cfg("dataset=deap", "eval=transfer")
    flat = _flatten_dict(cfg.model_dump(mode="json"))
    assert len(flat) <= MAX_RUN_PARAMS, (
        f"Flattened SamavConfig params {len(flat)} > {MAX_RUN_PARAMS}"
    )

    assert cfg.eval is not None
    h_default = compute_eval_config_hash(cfg.eval)
    changed = cfg.eval.model_copy(
        update={
            "transfer_pred_threshold": 0.65,
            "transfer_require_vs_eeg_only": True,
            "transfer_require_concordance": True,
        }
    )
    assert compute_eval_config_hash(changed) == h_default


def test_feature_config_hash_preserves_deap_default() -> None:
    cfg = _load_cfg("dataset=deap")
    assert cfg.baselines is not None
    h_default = compute_feature_config_hash(cfg.baselines, 128)
    h_explicit_deap = compute_feature_config_hash(
        cfg.baselines, 128, cardiac_source="ppg", eda_features_present=True
    )
    h_dens = compute_feature_config_hash(
        cfg.baselines, 128, cardiac_source="chest_ecg", eda_features_present=False
    )
    assert h_default == h_explicit_deap
    assert h_dens != h_default


def test_override_helpers_idempotent_and_explicit_wins() -> None:
    cfg_dir = resolve_default_config_dir()
    deap_ov = compose_dataset_split_overrides(cfg_dir, "deap", [])
    assert deap_ov == ("dataset=deap",)
    assert compose_dataset_split_overrides(cfg_dir, "deap", deap_ov) == deap_ov

    dens_ov = compose_dataset_split_overrides(cfg_dir, "dens", [])
    assert dens_ov == ("dataset=dens", "splits=dens")
    assert compose_dataset_split_overrides(cfg_dir, "dens", dens_ov) == dens_ov

    explicit = compose_dataset_split_overrides(cfg_dir, "dens", ["splits=default", "dataset=deap"])
    assert explicit == ("splits=default", "dataset=deap")

    eval_dens = build_eval_config_overrides(
        dataset="dens", candidate_mode="multimodal", config_dir=cfg_dir
    )
    assert eval_dens == ("dataset=dens", "splits=dens", "eval.candidate_mode=multimodal")
    eval_explicit = build_eval_config_overrides(
        dataset="dens",
        candidate_mode=None,
        extra_overrides=("splits=default",),
        config_dir=cfg_dir,
    )
    assert eval_explicit == ("dataset=dens", "splits=default")


def test_upstream_contract_drift_subsets() -> None:
    for reader_cls, live_cls in (
        (UpstreamTransferTeacherProvenance, TeacherAuditReport),
        (UpstreamTransferModalityProvenance, ModalityInputProvenance),
        (UpstreamTransferFoldRecord, FoldTrainingRecord),
        (UpstreamNormProvenance, NormalizationAuditReport),
        (UpstreamEmbeddingProvenance, EmbeddingAuditReport),
    ):
        req_fields = set(reader_cls.model_fields.keys())
        live_fields = set(live_cls.model_fields.keys())
        missing = req_fields - live_fields
        assert not missing, (
            f"{reader_cls.__name__} expects missing fields on {live_cls.__name__}: {missing}"
        )


def test_golden_pytorch_safetensors_exact_erf_parity() -> None:
    expected = json.loads((_FIXTURES_DIR / "teacher_torch_golden_expected.json").read_text("utf-8"))
    ckpt = _FIXTURES_DIR / "teacher_torch_golden.safetensors"
    modalities: tuple[Modality, ...] = tuple(expected["modalities"])
    dims: dict[Modality, int] = {k: int(v) for k, v in expected["modality_dims"].items()}
    shapes = expected_teacher_tensor_shapes(
        modalities,
        dims,
        proj_dim=int(expected["proj_dim"]),
        latent_dim=int(expected["latent_dim"]),
    )
    state = read_verified_f32_safetensors(
        ckpt,
        expected_sha256=expected["checkpoint_sha256"],
        max_bytes=65_536,
        expected_shapes=shapes,
    )
    inputs = {mod: np.asarray(expected["inputs"][mod], dtype=np.float32) for mod in modalities}
    lv, la = forward_teacher_numpy(inputs, state, modalities=modalities, gelu_mode="exact_erf")
    assert np.max(np.abs(lv - np.asarray(expected["expected_logit_valence"]))) < 1e-6
    assert np.max(np.abs(la - np.asarray(expected["expected_logit_arousal"]))) < 1e-6

    if _HAS_TORCH:
        import torch

        from samav.teacher.model import TeacherFusionNet, load_teacher_checkpoint

        model = TeacherFusionNet(
            modalities=modalities,
            modality_dims=dims,
            proj_dim=int(expected["proj_dim"]),
            latent_dim=int(expected["latent_dim"]),
            dropout=0.2,
            max_param_count=100_000,
        )
        load_teacher_checkpoint(model, ckpt, max_bytes=65_536)
        model.eval()
        with torch.no_grad():
            _, lv_t, la_t = model({m: torch.from_numpy(inputs[m]) for m in modalities})
        assert np.max(np.abs(lv - lv_t.numpy())) < 1e-6
        assert np.max(np.abs(la - la_t.numpy())) < 1e-6


def test_tanh_approx_parity_with_trainer_mock(tmp_path: Path) -> None:
    modalities: tuple[Modality, ...] = ("eeg", "ppg")
    dims: dict[Modality, int] = {"eeg": 6, "ppg": 4}
    shapes = expected_teacher_tensor_shapes(modalities, dims, proj_dim=4, latent_dim=4)
    rng = np.random.default_rng(7)
    state = {k: rng.normal(0.0, 0.2, size=s).astype(np.float32) for k, s in shapes.items()}
    ckpt = tmp_path / "mock.safetensors"
    write_f32_safetensors(ckpt, state)
    sha = hashlib.sha256(ckpt.read_bytes()).hexdigest()
    loaded = read_verified_f32_safetensors(
        ckpt, expected_sha256=sha, max_bytes=65_536, expected_shapes=shapes
    )
    inputs: dict[Modality, np.ndarray] = {
        "eeg": rng.normal(size=(4, 6)).astype(np.float32),
        "ppg": rng.normal(size=(4, 4)).astype(np.float32),
    }
    lv_np, la_np = forward_teacher_numpy(
        inputs, loaded, modalities=modalities, gelu_mode="tanh_approx"
    )
    _, lv_m, la_m = _forward_mock(inputs, state, modalities=modalities)
    assert np.max(np.abs(lv_np - lv_m.astype(np.float64))) < 1e-6
    assert np.max(np.abs(la_np - la_m.astype(np.float64))) < 1e-6


def test_safetensors_reader_security_guards(tmp_path: Path) -> None:
    modalities: tuple[Modality, ...] = ("eeg",)
    dims: dict[Modality, int] = {"eeg": 2}
    shapes = expected_teacher_tensor_shapes(modalities, dims, proj_dim=2, latent_dim=2)
    valid_state = {k: np.zeros(s, dtype=np.float32) for k, s in shapes.items()}
    valid_path = tmp_path / "valid.safetensors"
    write_f32_safetensors(valid_path, valid_state)
    valid_sha = hashlib.sha256(valid_path.read_bytes()).hexdigest()

    # SHA mismatch
    with pytest.raises(EvaluationError, match="SHA-256"):
        read_verified_f32_safetensors(
            valid_path, expected_sha256="0" * 64, max_bytes=65_536, expected_shapes=shapes
        )

    # Oversized
    with pytest.raises(EvaluationError, match="max_bytes"):
        read_verified_f32_safetensors(
            valid_path, expected_sha256=valid_sha, max_bytes=16, expected_shapes=shapes
        )

    # Pickle / ZIP magic
    for name, payload in (
        ("pickle.st", b"\x80\x04" + b"x" * 20),
        ("zip.st", b"PK\x03\x04" + b"x" * 20),
    ):
        bad = tmp_path / name
        bad.write_bytes(payload)
        with pytest.raises(EvaluationError, match="pickle/ZIP"):
            read_verified_f32_safetensors(
                bad,
                expected_sha256=hashlib.sha256(payload).hexdigest(),
                max_bytes=65_536,
                expected_shapes=shapes,
            )

    # Corrupt NaN tensor
    nan_state = {k: v.copy() for k, v in valid_state.items()}
    nan_state["head_valence.bias"][0] = float("nan")
    # Build manually because write_f32_safetensors rejects NaN.
    cursor = 0
    header_obj: dict[str, Any] = {}
    blobs: list[bytes] = []
    for k in sorted(nan_state):
        b = np.ascontiguousarray(nan_state[k], dtype="<f4").tobytes()
        header_obj[k] = {
            "dtype": "F32",
            "shape": list(nan_state[k].shape),
            "data_offsets": [cursor, cursor + len(b)],
        }
        blobs.append(b)
        cursor += len(b)
    hdr_bytes = json.dumps(header_obj).encode("utf-8")
    nan_raw = struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + b"".join(blobs)
    nan_path = tmp_path / "nan.safetensors"
    nan_path.write_bytes(nan_raw)
    with pytest.raises(EvaluationError, match="NaN or Inf"):
        read_verified_f32_safetensors(
            nan_path,
            expected_sha256=hashlib.sha256(nan_raw).hexdigest(),
            max_bytes=65_536,
            expected_shapes=shapes,
        )

    # Extra safetensors header validation checks (B-9c):
    # 1. Trailing unreferenced bytes
    trailing_raw = valid_path.read_bytes() + b"\x00\x00\x00\x00"
    trailing_path = tmp_path / "trailing.safetensors"
    trailing_path.write_bytes(trailing_raw)
    with pytest.raises(EvaluationError, match="Trailing"):
        read_verified_f32_safetensors(
            trailing_path,
            expected_sha256=hashlib.sha256(trailing_raw).hexdigest(),
            max_bytes=65_536,
            expected_shapes=shapes,
        )

    # 2. Missing/extra keys
    extra_hdr = json.dumps(
        {"extra_key": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}
    ).encode("utf-8")
    extra_raw = struct.pack("<Q", len(extra_hdr)) + extra_hdr + b"\x00" * 4
    extra_path = tmp_path / "extra.safetensors"
    extra_path.write_bytes(extra_raw)
    with pytest.raises(EvaluationError, match="key mismatch"):
        read_verified_f32_safetensors(
            extra_path,
            expected_sha256=hashlib.sha256(extra_raw).hexdigest(),
            max_bytes=65_536,
            expected_shapes=shapes,
        )

    # 3. Non-F32 dtype & bool-in-shape & non-contiguous/overlapping offsets
    def _build_raw_st(hdr_obj: dict[str, Any], payload: bytes) -> bytes:
        hb = json.dumps(hdr_obj).encode("utf-8")
        return struct.pack("<Q", len(hb)) + hb + payload

    base_hdr: dict[str, Any] = {}
    base_blobs: list[bytes] = []
    off = 0
    for k in sorted(valid_state):
        b = np.ascontiguousarray(valid_state[k], dtype="<f4").tobytes()
        base_hdr[k] = {
            "dtype": "F32",
            "shape": list(valid_state[k].shape),
            "data_offsets": [off, off + len(b)],
        }
        base_blobs.append(b)
        off += len(b)
    base_payload = b"".join(base_blobs)

    f16_hdr = {k: dict(v) for k, v in base_hdr.items()}
    f16_hdr["head_valence.bias"]["dtype"] = "F16"
    f16_raw = _build_raw_st(f16_hdr, base_payload)
    f16_path = tmp_path / "f16.safetensors"
    f16_path.write_bytes(f16_raw)
    with pytest.raises(EvaluationError, match="dtype='F32'"):
        read_verified_f32_safetensors(
            f16_path,
            expected_sha256=hashlib.sha256(f16_raw).hexdigest(),
            max_bytes=65_536,
            expected_shapes=shapes,
        )

    bool_hdr = {k: dict(v) for k, v in base_hdr.items()}
    bool_hdr["head_valence.bias"]["shape"] = [True]
    bool_raw = _build_raw_st(bool_hdr, base_payload)
    bool_path = tmp_path / "bool_shape.safetensors"
    bool_path.write_bytes(bool_raw)
    with pytest.raises(EvaluationError, match="invalid shape"):
        read_verified_f32_safetensors(
            bool_path,
            expected_sha256=hashlib.sha256(bool_raw).hexdigest(),
            max_bytes=65_536,
            expected_shapes=shapes,
        )

    gap_hdr = {k: dict(v) for k, v in base_hdr.items()}
    last_k = max(valid_state)
    s_off, e_off = gap_hdr[last_k]["data_offsets"]
    gap_hdr[last_k]["data_offsets"] = [s_off + 4, e_off + 4]
    gap_raw = _build_raw_st(gap_hdr, base_payload + b"\x00" * 4)
    gap_path = tmp_path / "gap.safetensors"
    gap_path.write_bytes(gap_raw)
    with pytest.raises(EvaluationError, match="Non-contiguous"):
        read_verified_f32_safetensors(
            gap_path,
            expected_sha256=hashlib.sha256(gap_raw).hexdigest(),
            max_bytes=65_536,
            expected_shapes=shapes,
        )

    # Symlink rejection (skip cleanly if OS forbids unprivileged symlink creation)
    sym_path = tmp_path / "sym.safetensors"
    try:
        os.symlink(valid_path, sym_path)
    except OSError:
        pytest.skip("OS does not permit creating symlinks")
    with pytest.raises(EvaluationError, match="symlink"):
        read_verified_f32_safetensors(
            sym_path, expected_sha256=valid_sha, max_bytes=65_536, expected_shapes=shapes
        )
    # B-3: validate_safe_checkpoint_path rejects symlink inside teacher_dir BEFORE .resolve()
    from samav.eval._transfer_io import validate_safe_checkpoint_path

    with pytest.raises(EvaluationError, match="symlink"):
        validate_safe_checkpoint_path(tmp_path, "sym.safetensors")


def test_validate_safe_checkpoint_path_rejects_symlink_before_resolve(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """B-3: reject symlink component inside teacher_dir before calling .resolve()."""
    from samav.eval._safetensors_infer import _check_no_symlink_chain
    from samav.eval._transfer_io import validate_safe_checkpoint_path

    teacher_dir = tmp_path / "teacher"
    ckpt = teacher_dir / "checkpoints" / "loso" / "fold_0" / "best_val.safetensors"
    ckpt.parent.mkdir(parents=True)
    ckpt.write_bytes(b"ok")

    orig_is_symlink = Path.is_symlink

    def _fake_is_symlink(self: Path) -> bool:
        if self == ckpt:
            return True
        return orig_is_symlink(self)

    monkeypatch.setattr(Path, "is_symlink", _fake_is_symlink)
    with pytest.raises(EvaluationError, match="symlink"):
        validate_safe_checkpoint_path(teacher_dir, "checkpoints/loso/fold_0/best_val.safetensors")

    # Parent symlink OUTSIDE trusted_root must not false-positive when stop_at=teacher_dir.
    def _fake_os_root_symlink(self: Path) -> bool:
        if self == tmp_path:
            return True
        return orig_is_symlink(self)

    monkeypatch.setattr(Path, "is_symlink", _fake_os_root_symlink)
    _check_no_symlink_chain(ckpt, label="checkpoint", stop_at=teacher_dir)


def test_paired_subject_bootstrap_regression_bit_identical() -> None:
    rng = np.random.default_rng(11)
    n = 40
    subjects = tuple(f"s{i // 10:02d}" for i in range(n))
    y_true = rng.integers(0, 2, size=n, dtype=np.int64)
    req = PairedBootstrapRequest(
        protocol="loso",
        checkpoint_type="vk",
        candidate_model="multimodal_teacher",
        reference_model="eeg_only_teacher",
        target="valence",
        fold_ids=np.zeros(n, dtype=np.int64),
        window_ids=np.arange(n, dtype=np.int64),
        subject_ids=subjects,
        y_true=y_true,
        cand_y_prob=np.clip(y_true * 0.6 + rng.uniform(0.05, 0.35, size=n), 0.0, 1.0),
        cand_y_pred=(y_true * 0.6 + 0.2 >= 0.5).astype(np.int64),
        ref_y_prob=np.full(n, 0.5, dtype=np.float64),
        ref_y_pred=np.zeros(n, dtype=np.int64),
        metrics=("auroc", "balanced_accuracy", "macro_f1"),
        n_bootstrap=100,
        chunk_size=32,
        ci_level=0.95,
        min_valid_replicate_ratio=0.5,
        seed=42,
    )
    plain = paired_subject_bootstrap(req)
    with_ci = paired_subject_bootstrap_with_candidate_ci(req)
    assert len(plain) == len(with_ci)
    for row_a, (row_b, c_lo, c_hi) in zip(plain, with_ci, strict=True):
        assert row_a == row_b
        assert 0.0 <= c_lo <= c_hi <= 1.0


@pytest.mark.skipif(not _HAS_BIOSIGNAL, reason="neurokit2 not installed")
def test_chest_ecg_extraction_and_nan_guards() -> None:
    rng = np.random.default_rng(99)
    # Use synthetic DENS recording ECG channel (index 129) downsampled ~2x to 128 Hz for 30 s.
    raw = _synthesize_recording(raw_sr=256, total_samples=256 * 30, rng=rng)
    ecg_128 = raw[129, ::2].astype(np.float64)
    vec, had_nan = extract_peripheral_window(ecg_128, None, 128, cardiac_source="chest_ecg")
    assert vec.shape == (len(CARDIAC_FEATURE_COLUMNS),)
    assert not had_nan
    assert np.all(np.isfinite(vec))

    # Short < 2 s & flatline -> graceful NaN fallback
    short_vec, short_nan = extract_peripheral_window(
        np.ones(128, dtype=np.float64), None, 128, cardiac_source="chest_ecg"
    )
    assert short_vec.shape == (4,) and short_nan and np.all(np.isnan(short_vec))
    flat_vec, flat_nan = extract_peripheral_window(
        np.zeros(128 * 30, dtype=np.float64), None, 128, cardiac_source="chest_ecg"
    )
    assert flat_vec.shape == (4,) and flat_nan and np.all(np.isnan(flat_vec))


def test_teacher_full_multimodal_fails_fast_on_dens() -> None:
    cfg = _load_cfg("dataset=dens", "splits=dens", "teacher=full_multimodal")
    with pytest.raises(TeacherError, match="0 EDA channels"):
        resolve_teacher_context(
            config=cfg,
            dataset="dens",
            eeg_encoder="mock",
            ppg_encoder="mock",
            eda_encoder="mock",
            synthetic=True,
        )


def _build_synthetic_deap_and_dens_pair(tmp_path: Path) -> tuple[Path, Path]:
    """Create minimal synthetic DEAP source tree and synthetic DENS target tree."""
    data_dir = tmp_path / "data"
    deap_cfg = _load_cfg("dataset=deap", "embeddings=eeg_mock")
    run_deap_pipeline(
        DeapPipelineRequest(
            config=deap_cfg,
            synthetic=True,
            subjects=4,
            data_dir=data_dir,
            skip_cloud=True,
            skip_dvc=True,
        )
    )
    run_splits_pipeline(
        SplitsPipelineRequest(
            config=deap_cfg,
            dataset="deap",
            synthetic=True,
            k_folds_override=4,
            data_dir=data_dir,
            skip_cloud=True,
            skip_dvc=True,
        )
    )
    deap_ppg_cfg = _load_cfg("dataset=deap", "embeddings=ppg_mock")
    run_eeg_embedding_pipeline(
        EegEmbeddingRequest(
            config=deap_cfg,
            synthetic=True,
            data_dir=data_dir,
            skip_cloud=True,
            skip_dvc=True,
        )
    )
    run_ppg_embedding_pipeline(
        PpgEmbeddingRequest(
            config=deap_ppg_cfg,
            synthetic=True,
            data_dir=data_dir,
            skip_cloud=True,
            skip_dvc=True,
        )
    )
    mod_targets: tuple[tuple[Modality, Any], ...] = (
        ("eeg", deap_cfg),
        ("ppg", deap_ppg_cfg),
    )
    for mod, cfg_obj in mod_targets:
        run_normalization_pipeline(
            NormalizationPipelineRequest(
                config=cfg_obj,
                dataset="deap",
                modality=mod,
                encoder_name="mock",
                synthetic=True,
                data_dir=data_dir,
                skip_cloud=True,
                skip_dvc=True,
            )
        )
    for preset in ("default", "eeg_only"):
        t_cfg = _load_cfg(
            "dataset=deap",
            f"teacher={preset}",
            "teacher.latent_dim=16",
            "teacher.proj_dim=16",
            "teacher.max_epochs=3",
        )
        run_teacher_pipeline(
            TeacherPipelineRequest(
                config=t_cfg,
                dataset="deap",
                trainer="mock",
                eeg_encoder="mock",
                ppg_encoder="mock",
                synthetic=True,
                data_dir=data_dir,
                skip_cloud=True,
                skip_dvc=True,
            )
        )

    # Synthetic DENS target (notice: NO norm_run needed for zero-shot transfer!)
    dens_eeg_cfg = _load_cfg("dataset=dens", "splits=dens", "embeddings=eeg_mock")
    run_dens_pipeline(
        DensPipelineRequest(
            config=dens_eeg_cfg,
            synthetic=True,
            subjects=4,
            data_dir=data_dir,
            skip_cloud=True,
            skip_dvc=True,
        )
    )
    dens_ppg_cfg = _load_cfg("dataset=dens", "splits=dens", "embeddings=ppg_mock")
    run_eeg_embedding_pipeline(
        EegEmbeddingRequest(
            config=dens_eeg_cfg,
            synthetic=True,
            data_dir=data_dir,
            skip_cloud=True,
            skip_dvc=True,
        )
    )
    run_ppg_embedding_pipeline(
        PpgEmbeddingRequest(
            config=dens_ppg_cfg,
            synthetic=True,
            data_dir=data_dir,
            skip_cloud=True,
            skip_dvc=True,
        )
    )
    return data_dir, data_dir / "synthetic" / "eval" / "transfer" / "deap_to_dens"


@pytest.mark.skipif(not _HAS_BIOSIGNAL, reason="neurokit2 not installed")
def test_end_to_end_transfer_zero_leakage_cache_and_tamper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir, transfer_dir = _build_synthetic_deap_and_dens_pair(tmp_path)

    # Verify synthetic DENS 0-EDA ECG baseline extraction works and emits 4 cardiac cols.
    dens_cfg = _load_cfg("dataset=dens", "splits=dens", f"paths.data_dir={data_dir.as_posix()}")
    run_splits_pipeline(
        SplitsPipelineRequest(
            config=dens_cfg,
            dataset="dens",
            synthetic=True,
            k_folds_override=4,
            data_dir=data_dir,
            skip_cloud=True,
            skip_dvc=True,
        )
    )
    base_res = run_baselines_pipeline(
        BaselinesPipelineRequest(
            config=dens_cfg,
            dataset="dens",
            synthetic=True,
            skip_cloud=True,
            skip_dvc=True,
        )
    )
    assert base_res.summary is not None
    # Verify synthetic DENS manifest contains both concordant and discordant windows.
    manifest_tbl = pq.read_table(
        data_dir / "synthetic" / "processed" / "dens" / "manifest.parquet",
        columns=["audit_is_concordant"],
    )
    flags = manifest_tbl.column("audit_is_concordant").to_pylist()
    assert any(flags) and not all(flags)

    # Remove DENS splits & verify zero-shot transfer still works (proves zero target split read!).
    import shutil

    shutil.rmtree(data_dir / "synthetic" / "splits" / "dens")
    assert not (data_dir / "synthetic" / "normalized" / "dens").exists()

    tr_cfg = _load_cfg("dataset=dens", "splits=dens", "eval=transfer", "eval.n_bootstrap=100")
    req = TransferPipelineRequest(
        config=tr_cfg,
        source_dataset="deap",
        target_dataset="dens",
        modes=("multimodal", "eeg_only"),
        expected_trainer="mock",
        synthetic=True,
        skip_cloud=True,
        skip_dvc=True,
        data_dir=data_dir,
        transfer_dir=transfer_dir,
    )
    plan = plan_transfer_dry_run(req)
    assert plan.expected_bootstrap_rows == 162
    assert plan.expected_concordance_rows == 72

    rep1 = run_transfer_pipeline(req)
    assert rep1.passed and not rep1.cache_hit
    assert rep1.bootstrap_row_count == 162
    assert rep1.concordance_row_count == 72

    # Cache hit
    rep2 = run_transfer_pipeline(req)
    assert rep2.cache_hit

    # Threshold change -> cache miss & Gate 1 failure on verify with new cfg
    tr_cfg_alt = _load_cfg(
        "dataset=dens",
        "splits=dens",
        "eval=transfer",
        "eval.n_bootstrap=100",
        "eval.transfer_pred_threshold=0.6",
    )
    req_alt = TransferPipelineRequest(
        config=tr_cfg_alt,
        source_dataset="deap",
        target_dataset="dens",
        modes=("multimodal", "eeg_only"),
        synthetic=True,
        skip_cloud=True,
        skip_dvc=True,
        data_dir=data_dir,
        transfer_dir=transfer_dir,
    )
    ver_drift = verify_transfer(req_alt, check_dvc=False)
    assert not ver_drift.passed
    assert any(
        "transfer_config_hash" in e or "transfer_pred_threshold" in e for e in ver_drift.errors
    )

    # Full 4-gate verify passes on original config
    ver_ok = verify_transfer(req, check_dvc=False)
    assert ver_ok.passed

    # Tamper detection: orphan file
    orphan = transfer_dir / "orphan.tmp"
    orphan.write_text("junk", encoding="utf-8")
    assert not verify_transfer(req, check_dvc=False).passed
    orphan.unlink()

    # Tamper detection: modify bootstrap passed flag
    boot_path = transfer_dir / TRANSFER_BOOTSTRAP_FILENAME
    orig_boot = boot_path.read_bytes()
    tbl = pq.read_table(boot_path)
    passed_vals = [not bool(v) for v in tbl.column("passed").to_pylist()]
    tampered = tbl.set_column(
        tbl.column_names.index("passed"),
        pa.field("passed", pa.bool_(), nullable=False),
        pa.array(passed_vals, type=pa.bool_()),
    )
    pq.write_table(tampered, boot_path, compression="zstd")
    assert not verify_transfer(req, check_dvc=False).passed
    boot_path.write_bytes(orig_boot)

    # Single-mode (54/36 rows)
    single_dir = tmp_path / "single_transfer"
    single_req = TransferPipelineRequest(
        config=tr_cfg,
        source_dataset="deap",
        target_dataset="dens",
        modes=("multimodal",),
        synthetic=True,
        skip_cloud=True,
        skip_dvc=True,
        data_dir=data_dir,
        transfer_dir=single_dir,
    )
    s_rep = run_transfer_pipeline(single_req)
    assert s_rep.passed
    assert s_rep.bootstrap_row_count == 54
    assert s_rep.concordance_row_count == 36
    assert not s_rep.transfer_vs_eeg_only_passed

    # Validate live serialized upstream JSON dumps against self-contained Upstream* readers.
    t_audit_text = (
        data_dir / "synthetic" / "teacher" / "deap" / "multimodal" / "teacher_audit.json"
    ).read_text("utf-8")
    n_audit_text = (
        data_dir / "synthetic" / "normalized" / "deap" / "eeg" / "mock" / "normalization_audit.json"
    ).read_text("utf-8")
    e_audit_path = (
        data_dir / "synthetic" / "embeddings" / "dens" / "eeg" / "mock" / "embedding_audit.json"
    )
    e_audit_text = e_audit_path.read_text("utf-8")
    e_audit_raw = json.loads(e_audit_text)
    UpstreamTransferTeacherProvenance.model_validate_json(t_audit_text)
    UpstreamNormProvenance.model_validate_json(n_audit_text)
    UpstreamEmbeddingProvenance.model_validate_json(e_audit_text)

    # Encoder-hash mismatch rejection.
    orig_emb_bytes = e_audit_path.read_bytes()
    mutated_emb = dict(e_audit_raw)
    mutated_emb["encoder_config_hash"] = "f" * 64
    e_audit_path.write_text(json.dumps(mutated_emb), encoding="utf-8")
    try:
        with pytest.raises(EvaluationError, match="encoder parity mismatch"):
            plan_transfer_dry_run(req)
    finally:
        e_audit_path.write_bytes(orig_emb_bytes)

    # Gate 4 spy proves paired_subject_bootstrap_with_candidate_ci() is invoked during verify
    # and catches numerical drift even when parquet SHA-256 is re-stamped.
    import samav.eval._transfer_verifier as transfer_ver_mod

    boot_calls = 0
    orig_boot_fn = paired_subject_bootstrap_with_candidate_ci

    def _spy_boot(*args: Any, **kwargs: Any) -> Any:
        nonlocal boot_calls
        boot_calls += 1
        return orig_boot_fn(*args, **kwargs)

    monkeypatch.setattr(transfer_ver_mod, "paired_subject_bootstrap_with_candidate_ci", _spy_boot)
    assert verify_transfer(req, check_dvc=False).passed
    assert boot_calls > 0
    monkeypatch.setattr(
        transfer_ver_mod, "paired_subject_bootstrap_with_candidate_ci", orig_boot_fn
    )

    # Re-stamp SHA-256 after perturbing candidate_score -> Gate 1 passes, Gate 4 catches drift.
    audit_path = transfer_dir / TRANSFER_AUDIT_FILENAME
    orig_audit_bytes = audit_path.read_bytes()
    orig_boot_bytes = boot_path.read_bytes()
    try:
        btbl = pq.read_table(boot_path)
        pvals = [float(v) for v in btbl.column("p_value_one_sided").to_pylist()]
        pvals[0] = pvals[0] + 0.05 if pvals[0] < 0.90 else pvals[0] - 0.05
        btbl_mod = btbl.set_column(
            btbl.column_names.index("p_value_one_sided"),
            pa.field("p_value_one_sided", pa.float64(), nullable=False),
            pa.array(pvals, type=pa.float64()),
        )
        pq.write_table(btbl_mod, boot_path, compression="zstd")
        rep_restamp = json.loads(orig_audit_bytes.decode("utf-8"))
        rep_restamp["bootstrap_parquet_sha256"] = compute_file_sha256(boot_path)
        audit_path.write_text(json.dumps(rep_restamp), encoding="utf-8")
        ver_g4 = verify_transfer(req, check_dvc=False)
        assert not ver_g4.passed
        assert any("Gate 4" in e for e in ver_g4.errors)
    finally:
        boot_path.write_bytes(orig_boot_bytes)
        audit_path.write_bytes(orig_audit_bytes)

    # Gate 2/3 prediction y_pred mismatch (with re-stamped SHA-256).
    pred_path = transfer_dir / TRANSFER_PREDICTIONS_FILENAME
    orig_pred_bytes = pred_path.read_bytes()
    try:
        ptbl = pq.read_table(pred_path)
        yp = [int(v) for v in ptbl.column("y_pred").to_pylist()]
        yp[0] = 1 - yp[0]
        ptbl_mod = ptbl.set_column(
            ptbl.column_names.index("y_pred"),
            pa.field("y_pred", pa.int64(), nullable=False),
            pa.array(yp, type=pa.int64()),
        )
        pq.write_table(ptbl_mod, pred_path, compression="zstd")
        rep_restamp2 = json.loads(orig_audit_bytes.decode("utf-8"))
        rep_restamp2["predictions_parquet_sha256"] = compute_file_sha256(pred_path)
        audit_path.write_text(json.dumps(rep_restamp2), encoding="utf-8")
        ver_g3 = verify_transfer(req, check_dvc=False)
        assert not ver_g3.passed
        assert any("Gate 3" in e for e in ver_g3.errors)
    finally:
        pred_path.write_bytes(orig_pred_bytes)
        audit_path.write_bytes(orig_audit_bytes)

    # Verify MLflow logging contract (run name, tags, <= 64-char metrics, audit artifact).
    import re

    from samav.config.schema import SAFE_IDENTIFIER_PATTERN

    class _FakeTrackingBackend:
        def __init__(self) -> None:
            self.run_name: str | None = None
            self.tags: dict[str, str] = {}
            self.metrics: dict[str, float] = {}
            self.artifacts: list[tuple[Path, str | None]] = []

        def get_or_create_experiment(self, experiment_name: str) -> str:
            _ = experiment_name
            return "exp-1"

        def start_run(self, experiment_id: str, *, run_name: str | None, tags: Any) -> str:
            _ = experiment_id
            self.run_name = run_name
            self.tags = dict(tags)
            return "run-xds-1"

        def log_params(self, run_id: str, params: Any) -> None:
            _ = run_id, params

        def log_metric(
            self, run_id: str, key: str, value: float, *, step: int | None = None
        ) -> None:
            _ = run_id, step
            self.metrics[key] = value

        def log_artifact(
            self, run_id: str, local_path: Path, *, artifact_path: str | None = None
        ) -> None:
            _ = run_id
            self.artifacts.append((local_path, artifact_path))

        def set_terminated(self, run_id: str, status: Any) -> None:
            _ = run_id, status

        def register_run_model_version(
            self,
            model_name: str,
            run_id: str,
            artifact_subpath: str,
            *,
            tags: Mapping[str, str] | None = None,
            description: str | None = None,
        ) -> str:
            _ = model_name, run_id, artifact_subpath, tags, description
            return "1"

        def set_registered_model_alias(self, model_name: str, alias: str, version: str) -> None:
            _ = model_name, alias, version

        def get_run(self, run_id: str) -> TrackedRunRecord:
            return TrackedRunRecord(
                run_id=run_id,
                experiment_id="exp-1",
                status="FINISHED",
                tags=self.tags,
                params={},
                metrics=self.metrics,
                artifact_paths=tuple(p.name for p, _ in self.artifacts),
            )

    boot_tbl_objs = [
        TransferBootstrapResult.model_validate(r) for r in pq.read_table(boot_path).to_pylist()
    ]
    conc_tbl_objs = [
        ConcordanceAuditResult.model_validate(r)
        for r in pq.read_table(transfer_dir / "transfer_concordance.parquet").to_pylist()
    ]
    metric_map = _build_transfer_mlflow_metrics(
        report=rep1,
        boot_rows=tuple(boot_tbl_objs),
        conc_rows=tuple(conc_tbl_objs),
    )
    id_re = re.compile(SAFE_IDENTIFIER_PATTERN)
    assert all(len(k) <= 64 and id_re.fullmatch(k) for k in metric_map)
    fake_backend = _FakeTrackingBackend()
    logged_run_id = _log_transfer_to_mlflow(
        config=tr_cfg,
        report=rep1,
        boot_rows=tuple(boot_tbl_objs),
        conc_rows=tuple(conc_tbl_objs),
        audit_path=audit_path,
        tracking_backend=fake_backend,
    )
    assert logged_run_id == "run-xds-1"
    assert fake_backend.run_name == "transfer-deap-to-dens"
    assert fake_backend.tags["story"] == "P1-S15"
    assert any(p == audit_path for p, _ in fake_backend.artifacts)

    # CLI dry-run, transfer (default exit 0), verify-transfer, fast_ci fallback, --fail-on-gate.
    cli_out_dir = tmp_path / "cli_transfer"
    cli_base = [
        "--source",
        "deap",
        "--target",
        "dens",
        "--modes",
        "all",
        "--synthetic",
        "--source-data-dir",
        str(data_dir),
        "--target-data-dir",
        str(data_dir),
        "--transfer-dir",
        str(cli_out_dir),
        "--skip-dvc",
        "-o",
        "eval=fast_ci",
    ]
    res_dry = _RUNNER.invoke(
        app, ["eval", "transfer", *cli_base, "--dry-run", "--skip-cloud", "--format", "json"]
    )
    assert res_dry.exit_code == 0, res_dry.output
    assert json.loads(res_dry.output)["expected_bootstrap_rows"] == 162
    assert not cli_out_dir.exists()

    res_run = _RUNNER.invoke(
        app, ["eval", "transfer", *cli_base, "--skip-cloud", "--format", "json"]
    )
    assert res_run.exit_code == 0, res_run.output
    cli_rep = json.loads(res_run.output)
    assert cli_rep["passed"] is True

    res_ver = _RUNNER.invoke(app, ["eval", "verify-transfer", *cli_base, "--format", "json"])
    assert res_ver.exit_code == 0, res_ver.output
    assert json.loads(res_ver.output)["passed"] is True

    # --fail-on-gate exits 1 iff transfer_overall_passed is False.
    res_fog = _RUNNER.invoke(
        app, ["eval", "transfer", *cli_base, "--skip-cloud", "--fail-on-gate", "--format", "json"]
    )
    expected_fog_code = 0 if cli_rep["transfer_overall_passed"] else 1
    assert res_fog.exit_code == expected_fog_code, res_fog.output

    # B-1: 0-row valid-schema Parquet tampering with re-stamped SHA-256 & row_count must FAIL.
    for target_fname, count_field, sha_field in (
        (TRANSFER_BOOTSTRAP_FILENAME, "bootstrap_row_count", "bootstrap_parquet_sha256"),
        ("transfer_concordance.parquet", "concordance_row_count", "concordance_parquet_sha256"),
        (TRANSFER_PREDICTIONS_FILENAME, "predictions_row_count", "predictions_parquet_sha256"),
    ):
        t_path = transfer_dir / target_fname
        orig_bytes = t_path.read_bytes()
        try:
            empty_tbl = pq.read_table(t_path).slice(0, 0)
            pq.write_table(empty_tbl, t_path, compression="zstd")
            rep_zero = json.loads(orig_audit_bytes.decode("utf-8"))
            rep_zero[sha_field] = compute_file_sha256(t_path)
            rep_zero[count_field] = 0
            audit_path.write_text(json.dumps(rep_zero), encoding="utf-8")
            ver_zero = verify_transfer(req, check_dvc=False)
            assert not ver_zero.passed, f"Expected 0-row {target_fname} to fail verification"
            assert any("Gate 2" in e for e in ver_zero.errors)
        finally:
            t_path.write_bytes(orig_bytes)
            audit_path.write_bytes(orig_audit_bytes)

    # B-4: --target dens -o dataset=deap must fail fast (CLI, dry-run, and verify).
    mismatch_cfg = _load_cfg("dataset=deap", "eval=transfer")
    mismatch_req = TransferPipelineRequest(
        config=mismatch_cfg,
        source_dataset="deap",
        target_dataset="dens",
        synthetic=True,
        data_dir=data_dir,
        transfer_dir=transfer_dir,
    )
    with pytest.raises(EvaluationError, match="does not match target_dataset"):
        plan_transfer_dry_run(mismatch_req)
    ver_mismatch = verify_transfer(mismatch_req, check_dvc=False)
    assert not ver_mismatch.passed
    assert any("does not match target_dataset" in e for e in ver_mismatch.errors)
    res_ds_mismatch = _RUNNER.invoke(
        app,
        [
            "eval",
            "transfer",
            "--source",
            "deap",
            "--target",
            "dens",
            "--synthetic",
            "--skip-cloud",
            "--skip-dvc",
            "-o",
            "dataset=deap",
            "-o",
            "eval=full_multimodal",
        ],
    )
    assert res_ds_mismatch.exit_code == 1
    assert "does not match" in res_ds_mismatch.output

    # B-5: Tampered n_source_folds & concordance valid_replicates (re-stamped SHA-256) must fail.
    orig_pred_b5 = pred_path.read_bytes()
    try:
        ptbl = pq.read_table(pred_path)
        bad_nf = [int(v) + 1 for v in ptbl.column("n_source_folds").to_pylist()]
        ptbl_bad = ptbl.set_column(
            ptbl.column_names.index("n_source_folds"),
            pa.field("n_source_folds", pa.int64(), nullable=False),
            pa.array(bad_nf, type=pa.int64()),
        )
        pq.write_table(ptbl_bad, pred_path, compression="zstd")
        rep_b5 = json.loads(orig_audit_bytes.decode("utf-8"))
        rep_b5["predictions_parquet_sha256"] = compute_file_sha256(pred_path)
        audit_path.write_text(json.dumps(rep_b5), encoding="utf-8")
        ver_b5 = verify_transfer(req, check_dvc=False)
        assert not ver_b5.passed
        assert any("n_source_folds" in e for e in ver_b5.errors)
    finally:
        pred_path.write_bytes(orig_pred_b5)
        audit_path.write_bytes(orig_audit_bytes)

    conc_path = transfer_dir / "transfer_concordance.parquet"
    orig_conc_b5 = conc_path.read_bytes()
    try:
        ctbl = pq.read_table(conc_path)
        vr_list = [int(v) for v in ctbl.column("valid_replicates").to_pylist()]
        vr_list[0] = max(1, vr_list[0] - 1) if vr_list[0] > 1 else vr_list[0] + 1
        ctbl_bad = ctbl.set_column(
            ctbl.column_names.index("valid_replicates"),
            pa.field("valid_replicates", pa.int64(), nullable=False),
            pa.array(vr_list, type=pa.int64()),
        )
        pq.write_table(ctbl_bad, conc_path, compression="zstd")
        rep_cb5 = json.loads(orig_audit_bytes.decode("utf-8"))
        rep_cb5["concordance_parquet_sha256"] = compute_file_sha256(conc_path)
        audit_path.write_text(json.dumps(rep_cb5), encoding="utf-8")
        ver_cb5 = verify_transfer(req, check_dvc=False)
        assert not ver_cb5.passed
        assert any("Gate 4 concordance" in e for e in ver_cb5.errors)
    finally:
        conc_path.write_bytes(orig_conc_b5)
        audit_path.write_bytes(orig_audit_bytes)

    # B-9b: Unexpected modality ('eda') in source teacher audit rejected.
    mm_audit_path = (
        data_dir / "synthetic" / "teacher" / "deap" / "multimodal" / "teacher_audit.json"
    )
    orig_mm_bytes = mm_audit_path.read_bytes()
    try:
        mm_bad = json.loads(orig_mm_bytes.decode("utf-8"))
        mm_bad["modalities"] = ["eeg", "ppg", "eda"]
        mm_audit_path.write_text(json.dumps(mm_bad), encoding="utf-8")
        with pytest.raises(EvaluationError, match="modalities"):
            plan_transfer_dry_run(req)
    finally:
        mm_audit_path.write_bytes(orig_mm_bytes)

    # CLI full_multimodal rejection on 0-EDA target
    res_bad = _RUNNER.invoke(
        app,
        [
            "eval",
            "transfer",
            "--source",
            "deap",
            "--target",
            "dens",
            "--synthetic",
            "--skip-cloud",
            "--skip-dvc",
            "-o",
            "eval=full_multimodal",
        ],
    )
    assert res_bad.exit_code == 1
    assert "0-EDA" in res_bad.output


def test_synthetic_dens_concordance_both_classes_all_protocols(tmp_path: Path) -> None:
    """Synthetic DENS retains concordant & discordant subsets with both classes for 4 & 8 subj."""
    for n_subj in (4, 8):
        data_dir = tmp_path / f"dens_{n_subj}"
        dens_cfg = _load_cfg("dataset=dens", "splits=dens")
        run_dens_pipeline(
            DensPipelineRequest(
                config=dens_cfg,
                synthetic=True,
                subjects=n_subj,
                data_dir=data_dir,
                skip_cloud=True,
                skip_dvc=True,
            )
        )
        run_splits_pipeline(
            SplitsPipelineRequest(
                config=dens_cfg,
                dataset="dens",
                synthetic=True,
                k_folds_override=4,
                data_dir=data_dir,
                skip_cloud=True,
                skip_dvc=True,
            )
        )
        manifest = pq.read_table(
            data_dir / "synthetic" / "processed" / "dens" / "manifest.parquet",
            columns=["valence_bin", "arousal_bin", "quadrant", "audit_is_concordant"],
        )
        vals = manifest.column("valence_bin").to_pylist()
        aros = manifest.column("arousal_bin").to_pylist()
        strs = [1 if q == "HALV" else 0 for q in manifest.column("quadrant").to_pylist()]
        concs = manifest.column("audit_is_concordant").to_pylist()
        for subset_flag in (True, False):
            idxs = [i for i, c in enumerate(concs) if bool(c) is subset_flag]
            assert idxs, f"n_subj={n_subj}: missing audit_is_concordant={subset_flag}"
            for name, col in (("valence", vals), ("arousal", aros), ("stress", strs)):
                classes = {int(col[i]) for i in idxs}
                assert classes == {0, 1}, (
                    f"n_subj={n_subj}, conc={subset_flag}, target={name}: got {classes}"
                )
