"""Offline unit and integration tests for P1-S09 frozen PPG embedding caching."""

import json
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from samav.cli.main import app
from samav.compute.sync import read_dvc_declared_outputs
from samav.config.loader import ConfigLoadRequest, load_config, resolve_default_config_dir
from samav.config.schema import EmbeddingsConfig, SamavConfig
from samav.embeddings._adapter_utils import (
    bandpass_sos_batch,
    expected_normwear2_encoder_keys,
)
from samav.embeddings._shards import shard_paths
from samav.embeddings.base import (
    BASELINE_EMBEDDINGS_FILENAME,
    EMBEDDING_AUDIT_FILENAME,
    WINDOW_EMBEDDINGS_FILENAME,
    EmbeddingAuditReport,
    compute_encoder_config_hash,
    create_encoder,
    create_ppg_encoder,
)
from samav.embeddings.eeg_pipeline import resolve_embeddings_dir
from samav.embeddings.job_spec import (
    DVC_REGISTERED_MODALITY_ENCODERS,
    build_remote_eeg_job_spec,
    build_remote_embedding_job_spec,
)
from samav.embeddings.ppg_mock import MockPPGEncoder
from samav.embeddings.ppg_normwear2 import NormWear2Encoder
from samav.embeddings.ppg_pipeline import PpgEmbeddingRequest, run_ppg_embedding_pipeline
from samav.embeddings.verifier import verify_embeddings
from samav.errors import EmbeddingError
from samav.tracking.mlflow_client import MAX_RUN_PARAMS, _flatten_mapping

REPO_ROOT = Path(__file__).resolve().parents[1]
_RUNNER = CliRunner()


def _load_cfg(*extra_overrides: str) -> SamavConfig:
    return load_config(
        ConfigLoadRequest(
            config_dir=resolve_default_config_dir(),
            overrides=extra_overrides,
        )
    )


def test_ppg_hydra_configs_and_schema_invariants() -> None:
    """Validate ppg_normwear2/ppg_mock loading and strict modality/Nyquist/SHA guards."""
    nw2_cfg = _load_cfg("embeddings=ppg_normwear2")
    assert nw2_cfg.embeddings is not None
    emb_nw2 = nw2_cfg.embeddings
    assert emb_nw2.modality == "ppg"
    assert emb_nw2.encoder_name == "normwear2"
    assert emb_nw2.embedding_dim == 768
    assert emb_nw2.target_sample_rate_hz == 64
    assert emb_nw2.bandpass_low_hz == 0.5
    assert emb_nw2.bandpass_high_hz == 8.0
    assert emb_nw2.resolved_expected_channels == 1
    assert len(expected_normwear2_encoder_keys(emb_nw2)) == 246

    mock_cfg = _load_cfg("embeddings=ppg_mock")
    assert mock_cfg.embeddings is not None
    emb_mock = mock_cfg.embeddings
    assert emb_mock.modality == "ppg"
    assert emb_mock.encoder_name == "mock"
    assert emb_mock.embedding_dim == 64
    assert emb_mock.bandpass_low_hz is None
    assert emb_mock.resolved_expected_channels == 1

    # PPG config omitting expected_eeg_channels (keeps default 32) must NOT conflict.
    base_dict = emb_mock.model_dump()
    base_dict.pop("expected_eeg_channels")
    rebuilt = EmbeddingsConfig.model_validate(base_dict)
    assert rebuilt.expected_eeg_channels == 32
    assert rebuilt.resolved_expected_channels == 1

    # Conflicting expected_channels vs expected_eeg_channels on modality='eeg' must fail.
    eeg_mock = _load_cfg("embeddings=eeg_mock").embeddings
    assert eeg_mock is not None
    with pytest.raises(ValidationError, match="Conflicting EEG channel counts"):
        EmbeddingsConfig.model_validate({**eeg_mock.model_dump(), "expected_channels": 16})

    # Invalid (modality, encoder_name) pairs.
    with pytest.raises(ValidationError, match="not allowed for modality"):
        EmbeddingsConfig.model_validate({**emb_mock.model_dump(), "encoder_name": "luna"})
    with pytest.raises(ValidationError, match="not allowed for modality"):
        EmbeddingsConfig.model_validate({**eeg_mock.model_dump(), "encoder_name": "normwear2"})

    # Invalid bandpass bounds & unsupported encoders.
    with pytest.raises(ValidationError, match="both be set or both be None"):
        EmbeddingsConfig.model_validate({**emb_mock.model_dump(), "bandpass_low_hz": 0.5})
    for unsupported_preset in ("embeddings=ppg_mock", "embeddings=eeg_mock", "embeddings=eeg_luna"):
        unsup = _load_cfg(unsupported_preset).embeddings
        assert unsup is not None
        with pytest.raises(ValidationError, match="Bandpass filtering is not supported"):
            EmbeddingsConfig.model_validate(
                {**unsup.model_dump(), "bandpass_low_hz": 0.5, "bandpass_high_hz": 8.0}
            )
    with pytest.raises(ValidationError, match="Invalid bandpass bounds"):
        EmbeddingsConfig.model_validate(
            {
                **emb_nw2.model_dump(),
                "bandpass_low_hz": 0.5,
                "bandpass_high_hz": 32.0,  # == Nyquist for 64 Hz
            }
        )
    with pytest.raises(ValidationError, match="Invalid bandpass bounds"):
        EmbeddingsConfig.model_validate(
            {
                **emb_nw2.model_dump(),
                "bandpass_low_hz": 5.0,
                "bandpass_high_hz": 2.0,
            }
        )

    # Non-40-char SHA rejected.
    with pytest.raises(ValidationError, match="40-char lowercase hex SHA"):
        EmbeddingsConfig.model_validate({**emb_nw2.model_dump(), "checkpoint_revision": "main"})

    # num_heads must divide embed_dim.
    with pytest.raises(ValidationError, match="divisible by model_num_heads"):
        EmbeddingsConfig.model_validate({**emb_nw2.model_dump(), "model_num_heads": 7})


def test_encoder_config_hash_backward_compatibility_and_ppg_sensitivity() -> None:
    """Keep P1-S08 EEG hashes stable while invalidating PPG hashes on bandpass/arch edits."""
    import hashlib

    eeg_mock = _load_cfg("embeddings=eeg_mock").embeddings
    assert eeg_mock is not None
    # Exact 16-key P1-S08 payload must produce the identical digest.
    legacy_payload = {
        "modality": eeg_mock.modality,
        "encoder_name": eeg_mock.encoder_name,
        "repo_id": eeg_mock.repo_id,
        "checkpoint_revision": eeg_mock.checkpoint_revision,
        "checkpoint_filename": eeg_mock.checkpoint_filename,
        "positions_repo_id": eeg_mock.positions_repo_id,
        "positions_revision": eeg_mock.positions_revision,
        "embedding_dim": eeg_mock.embedding_dim,
        "target_sample_rate_hz": eeg_mock.target_sample_rate_hz,
        "patch_size": eeg_mock.patch_size,
        "model_embed_dim": eeg_mock.model_embed_dim,
        "model_num_queries": eeg_mock.model_num_queries,
        "model_depth": eeg_mock.model_depth,
        "pooling_mode": eeg_mock.pooling_mode,
        "channel_norm": eeg_mock.channel_norm,
        "zscore_eps": eeg_mock.zscore_eps,
    }
    expected_legacy = hashlib.sha256(
        json.dumps(legacy_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    assert compute_encoder_config_hash(eeg_mock) == expected_legacy

    nw2 = _load_cfg("embeddings=ppg_normwear2").embeddings
    assert nw2 is not None
    base_hash = compute_encoder_config_hash(nw2)
    assert compute_encoder_config_hash(nw2.model_copy(update={"bandpass_low_hz": 0.4})) != base_hash
    assert (
        compute_encoder_config_hash(nw2.model_copy(update={"bandpass_high_hz": 10.0})) != base_hash
    )
    assert compute_encoder_config_hash(nw2.model_copy(update={"bandpass_order": 3})) != base_hash
    assert compute_encoder_config_hash(nw2.model_copy(update={"model_num_heads": 6})) != base_hash


def test_ppg_mock_encoder_determinism_and_no_cross_window_leakage() -> None:
    """Verify pure-NumPy MockPPGEncoder determinism, distinctness vs EEG, and flatline safety."""
    ppg_cfg = _load_cfg("embeddings=ppg_mock").embeddings
    eeg_cfg = _load_cfg("embeddings=eeg_mock").embeddings
    assert ppg_cfg is not None and eeg_cfg is not None

    ppg_enc = create_ppg_encoder(ppg_cfg)
    assert isinstance(ppg_enc, MockPPGEncoder)
    assert isinstance(create_encoder(ppg_cfg), MockPPGEncoder)
    eeg_enc = create_encoder(eeg_cfg)

    rng = np.random.default_rng(123)
    batch = rng.standard_normal((4, 1, 256)).astype(np.float32)
    batch[3] = 5.0  # Flatline finger-PPG segment.

    prep_a = ppg_enc.preprocess(batch, 128, ("PPG",))
    out_a = ppg_enc.encode_batch(prep_a, ("PPG",))
    assert out_a.shape == (4, 64)
    assert out_a.dtype == np.float32
    assert np.all(np.isfinite(out_a))

    # Distinct from EEG mock projection seed.
    eeg_out = eeg_enc.encode_batch(eeg_enc.preprocess(batch, 128, ("PPG",)), ("PPG",))
    assert not np.allclose(out_a, eeg_out)

    # Zero cross-window leakage: mutating row 0 must leave row 1 bit-identical.
    mutated = batch.copy()
    mutated[0] = mutated[0] * 17.0 + 3.5
    out_b = ppg_enc.encode_batch(ppg_enc.preprocess(mutated, 128, ("PPG",)), ("PPG",))
    assert np.array_equal(out_a[1], out_b[1])
    assert np.array_equal(out_a[2], out_b[2])


def test_bandpass_sos_batch_segments_and_guards() -> None:
    """Verify cardiac SOS bandpass on 30 s, 3 s, ultra-short, <4-sample, and flatline inputs."""
    pytest.importorskip("scipy")
    rng = np.random.default_rng(99)
    for length in (1920, 192, 10, 3):
        arr = rng.standard_normal((2, 1, length)).astype(np.float32)
        out = bandpass_sos_batch(arr, sample_rate_hz=64, low_hz=0.5, high_hz=8.0, order=2)
        assert out.shape == arr.shape
        assert out.dtype == np.float32
        assert np.all(np.isfinite(out))

    # Flatline stays finite and DC offset is attenuated on 3 s segments.
    flat = np.full((2, 1, 192), 42.0, dtype=np.float32)
    flat_out = bandpass_sos_batch(flat, sample_rate_hz=64, low_hz=0.5, high_hz=8.0, order=2)
    assert np.all(np.isfinite(flat_out))
    assert float(np.max(np.abs(flat_out))) < 1e-2

    # Zero cross-window leakage.
    base = rng.standard_normal((2, 1, 192)).astype(np.float32)
    alt = base.copy()
    alt[0] += 100.0
    res_base = bandpass_sos_batch(base, sample_rate_hz=64, low_hz=0.5, high_hz=8.0, order=2)
    res_alt = bandpass_sos_batch(alt, sample_rate_hz=64, low_hz=0.5, high_hz=8.0, order=2)
    assert np.array_equal(res_base[1], res_alt[1])

    # Invalid Nyquist bounds raise EmbeddingError.
    with pytest.raises(EmbeddingError, match="Invalid bandpass bounds"):
        bandpass_sos_batch(base, sample_rate_hz=64, low_hz=0.5, high_hz=32.0, order=2)


def test_normwear2_backbone_safetensors_offline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify audited pure-PyTorch NormWear-2 backbone with a reduced synthetic safetensors."""
    torch = pytest.importorskip("torch")
    safetensors_torch = pytest.importorskip("safetensors.torch")

    from samav.embeddings._normwear2_backbone import build_normwear2_backbone

    base = _load_cfg("embeddings=ppg_normwear2").embeddings
    assert base is not None
    small_cfg = base.model_copy(
        update={
            "embedding_dim": 16,
            "patch_size": 16,
            "model_embed_dim": 16,
            "model_depth": 4,
            "model_num_heads": 4,
            "model_fuse_freq": 2,
            "model_max_in_length": 16,
            "bandpass_low_hz": None,
            "bandpass_high_hz": None,
        }
    )

    ref_model = build_normwear2_backbone(small_cfg)
    exp_keys = expected_normwear2_encoder_keys(small_cfg)
    assert set(ref_model.state_dict().keys()) == exp_keys

    # Add representative MAE decoder/mask pretraining tensors (must be ignored).
    full_state = {k: v.clone() for k, v in ref_model.state_dict().items()}
    full_state["decoder_blocks.0.norm1.weight"] = torch.ones(16)
    full_state["decoder_embed.weight"] = torch.zeros(16, 16)
    full_state["decoder_out.0.bias"] = torch.zeros(16)
    full_state["decoder_pos_embed.pe"] = torch.zeros(1, 16, 16)
    full_state["mask_token"] = torch.zeros(1, 1, 16)

    good_ckpt = tmp_path / "model.safetensors"
    safetensors_torch.save_file(full_state, str(good_ckpt))

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda **_kw: str(good_ckpt))
    enc = NormWear2Encoder(small_cfg)
    enc.load_weights()
    assert enc._model is not None
    assert not enc._model.training
    assert all(not p.requires_grad for p in enc._model.parameters())

    rng = np.random.default_rng(7)
    # Exact multiple + non-divisible + ultra-short (2 <= T < patch_size) segments.
    for n_samples in (128, 100, 6):
        batch = rng.standard_normal((2, 1, n_samples)).astype(np.float32)
        prep = enc.preprocess(batch, 64, ("PPG",))
        out = enc.encode_batch(prep, ("PPG",))
        assert out.shape == (2, 16)
        assert out.dtype == np.float32
        assert np.all(np.isfinite(out))

        # Explicit valid-patch mean-pooling parity against backbone forward_features().
        with torch.inference_mode():
            feats = enc._model.forward_features(torch.from_numpy(prep))
            valid_patches = int(np.ceil(n_samples / small_cfg.patch_size))
            assert feats.shape[2] == valid_patches
            expected_pooled = feats[:, :, :valid_patches, :].float().mean(dim=2).flatten(1).numpy()
        assert np.allclose(out, expected_pooled, atol=1e-6)

    # Interleaved preprocess() calls must NOT truncate earlier batches (B-3 regression).
    win_batch = rng.standard_normal((2, 1, 128)).astype(np.float32)
    base_batch = rng.standard_normal((2, 1, 32)).astype(np.float32)
    expected_win = enc.encode_batch(enc.preprocess(win_batch, 64, ("PPG",)), ("PPG",))
    prep_win = enc.preprocess(win_batch, 64, ("PPG",))
    _prep_base = enc.preprocess(base_batch, 64, ("PPG",))
    interleaved_win = enc.encode_batch(prep_win, ("PPG",))
    assert np.array_equal(interleaved_win, expected_win)

    # Causal attention: mutating trailing patch must not alter earlier valid patch features.
    short_arr = torch.from_numpy(rng.standard_normal((1, 1, 64)).astype(np.float32))
    mutated_arr = short_arr.clone()
    mutated_arr[:, :, 48:] += 25.0
    with torch.inference_mode():
        f_orig = enc._model.forward_features(short_arr)
        f_mut = enc._model.forward_features(mutated_arr)
    assert torch.allclose(f_orig[:, :, :3, :], f_mut[:, :, :3, :], atol=1e-6)

    # Rejects missing encoder key.
    missing_state = dict(full_state)
    missing_state.pop("patch_embed.0.weight")
    missing_ckpt = tmp_path / "missing.safetensors"
    safetensors_torch.save_file(missing_state, str(missing_ckpt))
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda **_kw: str(missing_ckpt))
    with pytest.raises(EmbeddingError, match="missing="):
        NormWear2Encoder(small_cfg).load_weights()

    # Rejects unexpected non-decoder key.
    bad_state = dict(full_state)
    bad_state["evil_injected.weight"] = torch.zeros(1)
    bad_ckpt = tmp_path / "bad.safetensors"
    safetensors_torch.save_file(bad_state, str(bad_ckpt))
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda **_kw: str(bad_ckpt))
    with pytest.raises(EmbeddingError, match="unexpected="):
        NormWear2Encoder(small_cfg).load_weights()

    # Rejects segment exceeding model_max_in_length patches.
    too_long = rng.standard_normal((1, 1, 16 * 17)).astype(np.float32)
    with pytest.raises(EmbeddingError, match="exceeds model_max_in_length"):
        enc.preprocess(too_long, 64, ("PPG",))


def test_ppg_pipeline_idempotency_hash_invalidation_and_verifier(
    synthetic_deap_processed_env: Path,
    tmp_path: Path,
) -> None:
    """Verify full PPG mock pipeline, schema parity, dual-shard skip, and hash invalidation."""
    cfg = _load_cfg(
        f"paths.data_dir={synthetic_deap_processed_env.as_posix()}",
        "embeddings=ppg_mock",
    )
    assert cfg.dataset is not None and cfg.embeddings is not None
    out_dir = tmp_path / "ppg_cache"

    report1 = run_ppg_embedding_pipeline(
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
    assert report1.passed is True
    assert report1.modality == "ppg"
    assert report1.encoder_name == "mock"
    assert report1.actual_subjects == 4
    assert report1.computed_subjects == 4
    assert report1.skipped_subjects == 0
    assert report1.actual_windows == 640
    assert report1.actual_baselines == 160
    assert report1.constant_subject_count == 0
    assert (out_dir / WINDOW_EMBEDDINGS_FILENAME).is_file()
    assert (out_dir / BASELINE_EMBEDDINGS_FILENAME).is_file()
    assert (out_dir / EMBEDDING_AUDIT_FILENAME).is_file()

    # Verify exact Arrow schema matches P1-S08 contract.
    win_tbl = pq.read_table(out_dir / WINDOW_EMBEDDINGS_FILENAME)
    base_tbl = pq.read_table(out_dir / BASELINE_EMBEDDINGS_FILENAME)
    assert win_tbl.schema.names[:4] == ["window_id", "subject_id", "trial_idx", "window_idx"]
    assert win_tbl.schema.field("emb_0").type == pa.float32()
    assert base_tbl.schema.names[:2] == ["subject_id", "trial_idx"]
    assert base_tbl.schema.field("emb_0").type == pa.float32()

    # Second run skips all completed dual shards.
    report2 = run_ppg_embedding_pipeline(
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
    assert report2.computed_subjects == 0
    assert report2.skipped_subjects == 4

    # --force recomputes all subjects.
    report3 = run_ppg_embedding_pipeline(
        PpgEmbeddingRequest(
            config=cfg,
            synthetic=True,
            force=True,
            skip_cloud=True,
            skip_dvc=True,
            data_dir=synthetic_deap_processed_env,
            embeddings_dir=out_dir,
            repo_root=REPO_ROOT,
        )
    )
    assert report3.computed_subjects == 4
    assert report3.skipped_subjects == 0

    # Changing target_sample_rate_hz invalidates stale shards cleanly.
    cfg_sr = cfg.model_copy(
        update={"embeddings": cfg.embeddings.model_copy(update={"target_sample_rate_hz": 64})}
    )
    report4 = run_ppg_embedding_pipeline(
        PpgEmbeddingRequest(
            config=cfg_sr,
            synthetic=True,
            skip_cloud=True,
            skip_dvc=True,
            data_dir=synthetic_deap_processed_env,
            embeddings_dir=out_dir,
            repo_root=REPO_ROOT,
        )
    )
    assert report4.computed_subjects == 4
    assert report4.skipped_subjects == 0

    # Restoring original config recomputes and passes read-only verify_embeddings.
    run_ppg_embedding_pipeline(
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
    verify_res = verify_embeddings(
        embeddings_dir=out_dir,
        processed_dir=synthetic_deap_processed_env / "synthetic" / "processed" / "deap",
        dataset_cfg=cfg.dataset,
        embeddings_cfg=cfg.embeddings,
        is_synthetic=True,
        skip_dvc=True,
    )
    assert verify_res.passed is True
    assert verify_res.audit_report is not None
    assert verify_res.audit_report.modality == "ppg"

    # Mutating audit modality causes verify_embeddings to fail.
    audit_path = out_dir / EMBEDDING_AUDIT_FILENAME
    bad_audit = EmbeddingAuditReport.model_validate_json(audit_path.read_text(encoding="utf-8"))
    audit_path.write_text(
        bad_audit.model_copy(update={"modality": "eeg"}).model_dump_json(),
        encoding="utf-8",
    )
    bad_res = verify_embeddings(
        embeddings_dir=out_dir,
        processed_dir=synthetic_deap_processed_env / "synthetic" / "processed" / "deap",
        dataset_cfg=cfg.dataset,
        embeddings_cfg=cfg.embeddings,
        is_synthetic=True,
        skip_dvc=True,
    )
    assert bad_res.passed is False
    assert any("modality" in e for e in bad_res.errors)

    # Corrupting one shard triggers recompute of that subject only.
    _w, _b, meta_p = shard_paths(out_dir / "shards", "s01")
    meta_p.write_text("{corrupt", encoding="utf-8")
    run_ppg_embedding_pipeline(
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
    after_corrupt = verify_embeddings(
        embeddings_dir=out_dir,
        processed_dir=synthetic_deap_processed_env / "synthetic" / "processed" / "deap",
        dataset_cfg=cfg.dataset,
        embeddings_cfg=cfg.embeddings,
        is_synthetic=True,
        skip_dvc=True,
    )
    assert after_corrupt.passed is True


def test_ppg_pipeline_rejects_missing_channel_and_remote_specs(
    synthetic_deap_processed_env: Path,
    tmp_path: Path,
) -> None:
    """Verify missing PPG channel error and remote ComputeJobSpec contracts."""
    proc_copy = tmp_path / "no_ppg_proc"
    shutil.copytree(
        synthetic_deap_processed_env / "synthetic" / "processed" / "deap",
        proc_copy,
    )
    s01_npz = proc_copy / "signals" / "s01.npz"
    with np.load(s01_npz, allow_pickle=False) as arc:
        payload = {k: arc[k] for k in arc.files}
    payload["channel_modalities"] = np.asarray(
        ["eeg" if str(m).lower() == "ppg" else m for m in payload["channel_modalities"].tolist()]
    )
    np.savez_compressed(s01_npz, **payload)

    cfg = _load_cfg("embeddings=ppg_mock")
    with pytest.raises(EmbeddingError, match="modality='ppg'"):
        run_ppg_embedding_pipeline(
            PpgEmbeddingRequest(
                config=cfg,
                synthetic=True,
                skip_cloud=True,
                skip_dvc=True,
                data_dir=tmp_path,
                processed_dir=proc_copy,
                embeddings_dir=tmp_path / "bad_out",
                repo_root=REPO_ROOT,
            )
        )

    assert ("ppg", "normwear2") in DVC_REGISTERED_MODALITY_ENCODERS
    colab_cfg = _load_cfg(
        "embeddings=ppg_normwear2",
        "compute=colab_gpu",
        "compute.gdrive_cache_dir=/content/drive/MyDrive/samav_cache",
    )
    assert colab_cfg.dataset is not None and colab_cfg.embeddings is not None
    colab_spec = build_remote_embedding_job_spec(
        cfg=colab_cfg,
        dataset_cfg=colab_cfg.dataset,
        emb_cfg=colab_cfg.embeddings,
        backend="colab",
        synthetic=False,
        force=False,
        skip_cloud=False,
        skip_dvc=False,
    )
    assert colab_spec.job_name == "embed-ppg-deap-normwear2"
    assert colab_spec.dvc_targets == ("data/embeddings/deap/ppg/normwear2",)
    assert colab_spec.profile.mount_gdrive_ro is True
    assert all("shards/" not in p for p in colab_spec.output_rel_paths)

    aws_cfg = _load_cfg("embeddings=ppg_normwear2", "compute=spot_gpu")
    assert aws_cfg.dataset is not None and aws_cfg.embeddings is not None
    aws_spec = build_remote_embedding_job_spec(
        cfg=aws_cfg,
        dataset_cfg=aws_cfg.dataset,
        emb_cfg=aws_cfg.embeddings,
        backend="aws_spot",
        synthetic=False,
        force=False,
        skip_cloud=False,
        skip_dvc=False,
    )
    assert aws_spec.dvc_pull_targets == ("data/processed/deap",)
    assert aws_spec.dvc_targets == ("data/embeddings/deap/ppg/normwear2",)

    with pytest.raises(EmbeddingError, match="modality='eeg'"):
        build_remote_eeg_job_spec(
            cfg=aws_cfg,
            dataset_cfg=aws_cfg.dataset,
            emb_cfg=aws_cfg.embeddings,
            backend="aws_spot",
            synthetic=False,
            force=False,
            skip_cloud=False,
            skip_dvc=False,
        )
    with pytest.raises(EmbeddingError, match="Synthetic PPG"):
        build_remote_embedding_job_spec(
            cfg=aws_cfg,
            dataset_cfg=aws_cfg.dataset,
            emb_cfg=aws_cfg.embeddings,
            backend="aws_spot",
            synthetic=True,
            force=False,
            skip_cloud=False,
            skip_dvc=False,
        )


def test_ppg_cli_dvc_and_param_budget(
    synthetic_deap_processed_env: Path,
    tmp_path: Path,
) -> None:
    """Verify samav embed ppg/verify CLI parity, cross-modality errors, DVC, and param count."""
    data_dir = tmp_path / "cli_data"
    shutil.copytree(
        synthetic_deap_processed_env / "synthetic" / "processed" / "deap",
        data_dir / "synthetic" / "processed" / "deap",
    )

    res_run = _RUNNER.invoke(
        app,
        [
            "embed",
            "ppg",
            "deap",
            "--encoder",
            "mock",
            "--synthetic",
            "--backend",
            "local",
            "--skip-cloud",
            "--skip-dvc",
            "--data-dir",
            str(data_dir),
        ],
    )
    assert res_run.exit_code == 0, res_run.output

    res_verify = _RUNNER.invoke(
        app,
        [
            "embed",
            "verify",
            "deap",
            "--modality",
            "ppg",
            "--encoder",
            "mock",
            "--synthetic",
            "--skip-dvc",
            "--data-dir",
            str(data_dir),
            "--format",
            "json",
        ],
    )
    assert res_verify.exit_code == 0, res_verify.output
    parsed: dict[str, Any] = json.loads(res_verify.output)
    assert parsed["passed"] is True
    assert parsed["audit_report"]["modality"] == "ppg"

    # Symmetric cross-modality rejection.
    bad_eeg = _RUNNER.invoke(app, ["embed", "eeg", "deap", "--encoder", "normwear2", "--dry-run"])
    assert bad_eeg.exit_code == 1
    bad_ppg_luna = _RUNNER.invoke(app, ["embed", "ppg", "deap", "--encoder", "luna", "--dry-run"])
    assert bad_ppg_luna.exit_code == 1
    bad_ppg_reve = _RUNNER.invoke(app, ["embed", "ppg", "deap", "--encoder", "reve", "--dry-run"])
    assert bad_ppg_reve.exit_code == 1
    # Hydra override cannot bypass subcommand modality guard on remote backend (B-6 regression).
    bad_override = _RUNNER.invoke(
        app,
        [
            "embed",
            "ppg",
            "deap",
            "--backend",
            "aws_spot",
            "--dry-run",
            "-o",
            "embeddings=eeg_luna",
        ],
    )
    assert bad_override.exit_code == 1
    assert "does not match command modality" in bad_override.output

    # Omitted --encoder on verify --modality ppg defaults to normwear2 (fails missing cache).
    default_enc = _RUNNER.invoke(
        app,
        [
            "embed",
            "verify",
            "deap",
            "--modality",
            "ppg",
            "--data-dir",
            str(data_dir),
            "--format",
            "json",
        ],
    )
    assert default_enc.exit_code == 1
    default_payload: dict[str, Any] = json.loads(default_enc.output)
    assert "normwear2" in default_payload["errors"][0]

    # Remote dry-run checks.
    dry_colab = _RUNNER.invoke(
        app,
        [
            "embed",
            "ppg",
            "deap",
            "--encoder",
            "normwear2",
            "--backend",
            "colab",
            "--dry-run",
            "--data-dir",
            str(data_dir),
            "-o",
            "compute.gdrive_cache_dir=/content/drive/MyDrive/samav_cache",
        ],
    )
    assert dry_colab.exit_code == 0, dry_colab.output
    dry_aws = _RUNNER.invoke(
        app,
        [
            "embed",
            "ppg",
            "deap",
            "--encoder",
            "normwear2",
            "--backend",
            "aws_spot",
            "--dry-run",
            "--data-dir",
            str(data_dir),
        ],
    )
    assert dry_aws.exit_code == 0, dry_aws.output

    # DVC declared output includes PPG normwear2 cache.
    dvc_outs = read_dvc_declared_outputs(REPO_ROOT)
    assert "data/embeddings/deap/ppg/normwear2" in dvc_outs

    # Resolved dir isolation check.
    ppg_cfg = _load_cfg("embeddings=ppg_mock")
    assert ppg_cfg.dataset is not None and ppg_cfg.embeddings is not None
    assert (
        resolve_embeddings_dir(
            data_dir=data_dir,
            dataset_cfg=ppg_cfg.dataset,
            embeddings_cfg=ppg_cfg.embeddings,
            synthetic=True,
        )
        == (data_dir / "synthetic" / "embeddings" / "deap" / "ppg" / "mock").resolve()
    )

    # MAX_RUN_PARAMS drift guard (flattened SamavConfig + RunBundle params <= 256).
    for preset in ("embeddings=ppg_normwear2", "embeddings=ppg_mock"):
        full_cfg = _load_cfg(preset)
        flattened = _flatten_mapping(full_cfg.model_dump(mode="json"))
        total_params = len(flattened) + 6  # 5 emb_* bundle params + emb_bandpass_hz
        assert total_params <= MAX_RUN_PARAMS, f"{preset} exceeded MAX_RUN_PARAMS: {total_params}"


class _PpgStubTrackingBackend:
    """In-memory TrackingBackend stub for offline PPG MLflow assertions."""

    def __init__(self) -> None:
        self.experiment: str | None = None
        self.run_name: str | None = None
        self.tags: dict[str, str] = {}
        self.params: dict[str, str] = {}
        self.metrics: dict[str, float] = {}
        self.artifacts: list[tuple[Path, str | None]] = []
        self.status: str = "RUNNING"

    def get_or_create_experiment(self, experiment_name: str) -> str:
        self.experiment = experiment_name
        return "exp-ppg-stub"

    def start_run(
        self,
        experiment_id: str,
        *,
        run_name: str | None,
        tags: Any,
    ) -> str:
        del experiment_id
        self.run_name = run_name
        self.tags.update(dict(tags))
        return "ppg-stub-run-1"

    def log_params(self, run_id: str, params: Any) -> None:
        del run_id
        self.params.update(dict(params))

    def log_metric(
        self,
        run_id: str,
        key: str,
        value: float,
        *,
        step: int | None = None,
    ) -> None:
        del run_id, step
        self.metrics[key] = float(value)

    def log_artifact(
        self,
        run_id: str,
        local_path: Path,
        *,
        artifact_path: str | None = None,
    ) -> None:
        del run_id
        self.artifacts.append((local_path, artifact_path))

    def set_terminated(self, run_id: str, status: Any) -> None:
        del run_id
        self.status = str(status)

    def register_run_model_version(
        self,
        model_name: str,
        run_id: str,
        artifact_subpath: str,
        *,
        tags: Mapping[str, str] | None = None,
        description: str | None = None,
    ) -> str:
        del model_name, run_id, artifact_subpath, tags, description
        return "1"

    def set_registered_model_alias(self, model_name: str, alias: str, version: str) -> None:
        del model_name, alias, version

    def get_run(self, run_id: str) -> Any:
        from samav.tracking.mlflow_client import TrackedRunRecord

        return TrackedRunRecord(
            run_id=run_id,
            experiment_id="exp-ppg-stub",
            status=self.status,
            tags=dict(self.tags),
            params=dict(self.params),
            metrics=dict(self.metrics),
            artifact_paths=tuple(str(p) for p, _ in self.artifacts),
        )


class _FakeNormWear2Encoder:
    """Lightweight pure-NumPy PPGEncoder stub exercising supported normwear2 configs offline."""

    def __init__(self, cfg: EmbeddingsConfig) -> None:
        from samav.embeddings.base import build_encoder_metadata

        self._cfg = cfg
        self._meta = build_encoder_metadata(cfg)
        self._proj = (
            np.random.default_rng(77).standard_normal((3, cfg.embedding_dim)).astype(np.float32)
        )

    def metadata(self) -> Any:
        return self._meta

    def load_weights(self) -> None:
        return None

    def preprocess(
        self,
        ppg_signals: np.ndarray[Any, Any],
        sample_rate_hz: int,
        channel_names: tuple[str, ...],
    ) -> np.ndarray[Any, Any]:
        del sample_rate_hz, channel_names
        return np.ascontiguousarray(ppg_signals, dtype=np.float32)

    def encode_batch(
        self,
        preprocessed_batch: np.ndarray[Any, Any],
        channel_names: tuple[str, ...],
    ) -> np.ndarray[Any, Any]:
        del channel_names
        arr = np.asarray(preprocessed_batch, dtype=np.float32)
        stats = np.stack(
            [arr.mean(axis=(1, 2)), arr.std(axis=(1, 2)), arr.max(axis=(1, 2))],
            axis=1,
        )
        return np.ascontiguousarray(stats @ self._proj, dtype=np.float32)


def test_ppg_mlflow_bundle_bandpass_invalidation_and_npz_guards(
    synthetic_deap_processed_env: Path,
    tmp_path: Path,
) -> None:
    """Verify PPG MLflow/RunBundle emb_bandpass_hz, bandpass shard invalidation, and .npz guards."""
    from samav.compute.base import RunBundle

    base_cfg = _load_cfg("embeddings=ppg_mock", "compute=colab_gpu")
    nw2_base = _load_cfg("embeddings=ppg_normwear2", "compute=colab_gpu")
    assert nw2_base.embeddings is not None
    bp_cfg = nw2_base.model_copy(
        update={
            "embeddings": nw2_base.embeddings.model_copy(
                update={"bandpass_low_hz": 0.5, "bandpass_high_hz": 8.0, "bandpass_order": 2}
            )
        }
    )
    assert bp_cfg.embeddings is not None
    data_dir = tmp_path / "ppg_bp_data"
    out_dir = data_dir / "synthetic" / "embeddings" / "deap" / "ppg" / "normwear2"
    shutil.copytree(
        synthetic_deap_processed_env / "synthetic" / "processed" / "deap",
        data_dir / "synthetic" / "processed" / "deap",
    )
    stub = _PpgStubTrackingBackend()

    report1 = run_ppg_embedding_pipeline(
        PpgEmbeddingRequest(
            config=bp_cfg,
            synthetic=True,
            skip_cloud=False,
            skip_dvc=True,
            emit_run_bundle=True,
            data_dir=data_dir,
            embeddings_dir=out_dir,
            repo_root=REPO_ROOT,
        ),
        encoder=_FakeNormWear2Encoder(bp_cfg.embeddings),
        tracking_backend=stub,
    )
    assert report1.mlflow_run_id == "ppg-stub-run-1"
    assert stub.experiment == "samav-embeddings"
    assert stub.run_name == "embed-ppg-deap-normwear2"
    assert stub.tags["modality"] == "ppg"
    assert stub.params["emb_bandpass_hz"] == "0.5-8.0"
    artifact_pairs = {(p.name, ap) for p, ap in stub.artifacts}
    assert artifact_pairs == {
        ("resolved_config.yaml", "config"),
        (EMBEDDING_AUDIT_FILENAME, "embeddings"),
    }
    assert all(not p.name.endswith(".parquet") for p, _ in stub.artifacts)

    bundle_files = list(data_dir.rglob("run_bundle.json"))
    assert len(bundle_files) == 1
    bundle = RunBundle.model_validate_json(bundle_files[0].read_text(encoding="utf-8"))
    assert bundle.job_name == "embed-ppg-deap-normwear2"
    assert bundle.tags["modality"] == "ppg"
    assert bundle.params["emb_bandpass_hz"] == "0.5-8.0"
    assert all(not p.endswith(".parquet") for p in bundle.artifact_rel_paths)

    # Changing bandpass_low_hz invalidates existing subject shards and recomputes all 4.
    bp_changed = nw2_base.model_copy(
        update={
            "embeddings": nw2_base.embeddings.model_copy(
                update={"bandpass_low_hz": 0.6, "bandpass_high_hz": 8.0, "bandpass_order": 2}
            )
        }
    )
    assert bp_changed.embeddings is not None
    report2 = run_ppg_embedding_pipeline(
        PpgEmbeddingRequest(
            config=bp_changed,
            synthetic=True,
            skip_cloud=True,
            skip_dvc=True,
            data_dir=data_dir,
            embeddings_dir=out_dir,
            repo_root=REPO_ROOT,
        ),
        encoder=_FakeNormWear2Encoder(bp_changed.embeddings),
    )
    assert report2.computed_subjects == 4
    assert report2.skipped_subjects == 0

    # NaN in canonical PPG channel raises EmbeddingError.
    nan_proc = tmp_path / "nan_ppg_proc"
    shutil.copytree(
        synthetic_deap_processed_env / "synthetic" / "processed" / "deap",
        nan_proc,
    )
    s01_npz = nan_proc / "signals" / "s01.npz"
    with np.load(s01_npz, allow_pickle=False) as arc:
        payload = {k: arc[k].copy() for k in arc.files}
    ppg_idx = next(
        i for i, m in enumerate(payload["channel_modalities"].tolist()) if str(m).lower() == "ppg"
    )
    payload["signals"][0, ppg_idx, 0] = np.nan
    np.savez_compressed(s01_npz, **payload)
    with pytest.raises(EmbeddingError, match="NaN or Inf"):
        run_ppg_embedding_pipeline(
            PpgEmbeddingRequest(
                config=base_cfg,
                synthetic=True,
                skip_cloud=True,
                skip_dvc=True,
                data_dir=tmp_path,
                processed_dir=nan_proc,
                embeddings_dir=tmp_path / "nan_ppg_out",
                repo_root=REPO_ROOT,
            )
        )

    # Unexpected PPG channel count (2 when expected_channels=1) raises EmbeddingError.
    two_ppg_proc = tmp_path / "two_ppg_proc"
    shutil.copytree(
        synthetic_deap_processed_env / "synthetic" / "processed" / "deap",
        two_ppg_proc,
    )
    s01_two = two_ppg_proc / "signals" / "s01.npz"
    with np.load(s01_two, allow_pickle=False) as arc:
        payload2 = {k: arc[k].copy() for k in arc.files}
    mods2 = [str(m) for m in payload2["channel_modalities"].tolist()]
    first_eeg = next(i for i, m in enumerate(mods2) if m.lower() == "eeg")
    mods2[first_eeg] = "ppg"
    payload2["channel_modalities"] = np.asarray(mods2)
    np.savez_compressed(s01_two, **payload2)
    with pytest.raises(EmbeddingError, match="Expected 1"):
        run_ppg_embedding_pipeline(
            PpgEmbeddingRequest(
                config=base_cfg,
                synthetic=True,
                skip_cloud=True,
                skip_dvc=True,
                data_dir=tmp_path,
                processed_dir=two_ppg_proc,
                embeddings_dir=tmp_path / "two_ppg_out",
                repo_root=REPO_ROOT,
            )
        )
