"""Offline unit & integration tests for P1-S13 EDA embeddings, UME backbone & CLI."""

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from samav.cli.main import app as cli_app
from samav.compute.runtime import atomic_write_json
from samav.config.loader import ConfigLoadRequest, load_config, resolve_default_config_dir
from samav.config.schema import EmbeddingsConfig
from samav.data.pipeline import DeapPipelineRequest, run_deap_pipeline
from samav.embeddings._adapter_utils import (
    decompose_eda_tonic_phasic,
    expected_edamame_encoder_keys,
    expected_edamame_encoder_specs,
    load_safetensors_backbone,
)
from samav.embeddings.base import (
    EMBEDDING_AUDIT_FILENAME,
    SHARDS_DIRNAME,
    WINDOW_EMBEDDINGS_FILENAME,
    EmbeddingAuditReport,
    ShardCheckpointMeta,
    compute_encoder_config_hash,
)
from samav.embeddings.eda_edamame import EdamameEncoder
from samav.embeddings.eda_mock import MockEDAEncoder
from samav.embeddings.eda_pipeline import EdaEmbeddingRequest, run_eda_embedding_pipeline
from samav.embeddings.eeg_pipeline import (
    EegEmbeddingRequest,
    _should_invert_deap_geneva_eda,
    resolve_embeddings_dir,
    run_eeg_embedding_pipeline,
)
from samav.embeddings.verifier import evaluate_embeddings, verify_embeddings
from samav.errors import EmbeddingError

CONFIG_DIR = resolve_default_config_dir()
GOLDEN_FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "edamame_golden_output.json"


def _load_emb_cfg(preset: str) -> EmbeddingsConfig:
    cfg = load_config(ConfigLoadRequest(config_dir=CONFIG_DIR, overrides=(f"embeddings={preset}",)))
    assert cfg.embeddings is not None
    return cfg.embeddings


@pytest.fixture(scope="module")
def synthetic_deap_data_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    data_dir = tmp_path_factory.mktemp("eda_deap") / "data"
    cfg = load_config(ConfigLoadRequest(config_dir=CONFIG_DIR))
    run_deap_pipeline(
        DeapPipelineRequest(
            config=cfg,
            data_dir=data_dir,
            synthetic=True,
            subjects=4,
            skip_cloud=True,
            skip_dvc=True,
        )
    )
    return data_dir


def test_eda_config_validation_and_hash_backward_compat() -> None:
    """Validate eda_edamame/eda_mock presets, cross-field guards, and P1-S08/S09 hash parity."""
    edamame_cfg = _load_emb_cfg("eda_edamame")
    mock_cfg = _load_emb_cfg("eda_mock")
    assert edamame_cfg.modality == "eda"
    assert edamame_cfg.resolved_expected_channels == 1
    assert mock_cfg.modality == "eda"
    assert mock_cfg.resolved_expected_channels == 1
    assert len(expected_edamame_encoder_keys(edamame_cfg)) == 366

    raw = edamame_cfg.model_dump()
    with pytest.raises(ValidationError, match="model_in_channels"):
        EmbeddingsConfig(**{**raw, "model_in_channels": 1})
    with pytest.raises(ValidationError, match="model_stem_channels"):
        EmbeddingsConfig(**{**raw, "model_stem_channels": 32})
    with pytest.raises(ValidationError, match="odd model_kernel_size"):
        EmbeddingsConfig(**{**raw, "model_kernel_size": 4})
    with pytest.raises(ValidationError, match="eda_tonic_cutoff_hz"):
        EmbeddingsConfig(**{**raw, "eda_tonic_cutoff_hz": 2.0})
    with pytest.raises(ValidationError):
        EmbeddingsConfig(**{**raw, "weights_sha256": "not-a-sha"})
    with pytest.raises(ValidationError):
        EmbeddingsConfig(**{**raw, "max_flatline_ratio": float("nan")})

    # Verify bit-identical hashes for existing P1-S08/P1-S09 presets (legacy formula).
    for preset in ("eeg_luna", "eeg_reve", "ppg_normwear2"):
        c = _load_emb_cfg(preset)
        payload: dict[str, Any] = {
            "modality": c.modality,
            "encoder_name": c.encoder_name,
            "repo_id": c.repo_id,
            "checkpoint_revision": c.checkpoint_revision,
            "checkpoint_filename": c.checkpoint_filename,
            "positions_repo_id": c.positions_repo_id,
            "positions_revision": c.positions_revision,
            "embedding_dim": c.embedding_dim,
            "target_sample_rate_hz": c.target_sample_rate_hz,
            "patch_size": c.patch_size,
            "model_embed_dim": c.model_embed_dim,
            "model_num_queries": c.model_num_queries,
            "model_depth": c.model_depth,
            "pooling_mode": c.pooling_mode,
            "channel_norm": c.channel_norm,
            "zscore_eps": c.zscore_eps,
        }
        if c.bandpass_low_hz is not None or c.bandpass_high_hz is not None:
            payload["bandpass_low_hz"] = c.bandpass_low_hz
            payload["bandpass_high_hz"] = c.bandpass_high_hz
            payload["bandpass_order"] = c.bandpass_order
        for key, val in (
            ("model_num_heads", c.model_num_heads),
            ("model_mlp_ratio", c.model_mlp_ratio),
            ("model_fuse_freq", c.model_fuse_freq),
            ("model_max_in_length", c.model_max_in_length),
            ("model_trainable_pe", c.model_trainable_pe),
            ("model_token_level_fuse", c.model_token_level_fuse),
            ("model_use_causal", c.model_use_causal),
            ("model_use_cls", c.model_use_cls),
        ):
            if val is not None:
                payload[key] = val
        expected_hash = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        assert compute_encoder_config_hash(c) == expected_hash


def test_geneva_polarity_inversion_rule() -> None:
    """Invert s01..max_subject_idx only on real DEAP EDA runs (never synthetic)."""
    cfg = load_config(
        ConfigLoadRequest(config_dir=CONFIG_DIR, overrides=("embeddings=eda_edamame",))
    )
    assert cfg.dataset is not None and cfg.embeddings is not None

    assert _should_invert_deap_geneva_eda(
        subject_id="s01",
        dataset_cfg=cfg.dataset,
        embeddings_cfg=cfg.embeddings,
        is_synthetic=False,
    )
    assert _should_invert_deap_geneva_eda(
        subject_id="s22",
        dataset_cfg=cfg.dataset,
        embeddings_cfg=cfg.embeddings,
        is_synthetic=False,
    )
    assert not _should_invert_deap_geneva_eda(
        subject_id="s23",
        dataset_cfg=cfg.dataset,
        embeddings_cfg=cfg.embeddings,
        is_synthetic=False,
    )
    assert not _should_invert_deap_geneva_eda(
        subject_id="s01",
        dataset_cfg=cfg.dataset,
        embeddings_cfg=cfg.embeddings,
        is_synthetic=True,
    )
    custom_emb = cfg.embeddings.model_copy(update={"eda_deap_geneva_max_subject_idx": 5})
    assert _should_invert_deap_geneva_eda(
        subject_id="s05",
        dataset_cfg=cfg.dataset,
        embeddings_cfg=custom_emb,
        is_synthetic=False,
    )
    assert not _should_invert_deap_geneva_eda(
        subject_id="s06",
        dataset_cfg=cfg.dataset,
        embeddings_cfg=custom_emb,
        is_synthetic=False,
    )


def test_mock_eda_extraction_resume_flatlines_and_legacy_shards(
    synthetic_deap_data_dir: Path,
    tmp_path: Path,
) -> None:
    """Verify mock EDA extraction, shard resume, flatline guards, and legacy shard handling."""
    data_dir = tmp_path / "data"
    import shutil

    shutil.copytree(synthetic_deap_data_dir, data_dir)

    # Inject 1 flatline window and 1 flatline baseline into s01 to test flatline preservation.
    s01_path = data_dir / "synthetic" / "processed" / "deap" / "signals" / "s01.npz"
    with np.load(s01_path, allow_pickle=False) as arc:
        payload = {k: arc[k].copy() for k in arc.files}
    ch_mods = [str(x).strip().lower() for x in payload["channel_modalities"].tolist()]
    eda_idx = ch_mods.index("eda")
    payload["signals"][0, eda_idx, :] = 42.0
    np.savez(s01_path, **payload)

    cfg = load_config(
        ConfigLoadRequest(
            config_dir=CONFIG_DIR,
            overrides=("embeddings=eda_mock",),
        )
    )
    assert cfg.dataset is not None and cfg.embeddings is not None

    report = run_eda_embedding_pipeline(
        EdaEmbeddingRequest(
            config=cfg,
            synthetic=True,
            skip_cloud=True,
            skip_dvc=True,
            data_dir=data_dir,
            emit_run_bundle=True,
        )
    )
    assert report.passed
    assert report.modality == "eda"
    assert report.encoder_name == "mock"
    assert report.flatline_window_count > 0
    assert report.flatline_baseline_count == 1
    assert report.window_min_l2_norm > cfg.embeddings.min_l2_norm_eps

    # RunBundle should record all 4 flatline metrics.
    bundle_files = list((data_dir / "compute" / "runs").rglob("run_bundle.json"))
    assert len(bundle_files) == 1
    bundle_json = json.loads(bundle_files[0].read_text(encoding="utf-8"))
    for metric_key in (
        "flatline_window_count",
        "flatline_baseline_count",
        "flatline_ratio",
        "flatline_baseline_ratio",
    ):
        assert metric_key in bundle_json["metrics"]

    # Shard-cached resume preserves exact flatline counts.
    resumed = run_eda_embedding_pipeline(
        EdaEmbeddingRequest(
            config=cfg,
            synthetic=True,
            skip_cloud=True,
            skip_dvc=True,
            data_dir=data_dir,
        )
    )
    assert resumed.passed
    assert resumed.skipped_subjects == 4
    assert resumed.computed_subjects == 0
    assert resumed.flatline_window_count == report.flatline_window_count
    assert resumed.flatline_baseline_count == report.flatline_baseline_count

    emb_dir = resolve_embeddings_dir(
        data_dir=data_dir,
        dataset_cfg=cfg.dataset,
        embeddings_cfg=cfg.embeddings,
        synthetic=True,
    )
    proc_dir = data_dir / "synthetic" / "processed" / "deap"

    # Read-only verify preserves flatline counts and deduplicates warnings.
    ver = verify_embeddings(
        embeddings_dir=emb_dir,
        processed_dir=proc_dir,
        dataset_cfg=cfg.dataset,
        embeddings_cfg=cfg.embeddings,
        is_synthetic=True,
        skip_dvc=True,
    )
    assert ver.passed
    assert ver.audit_report is not None
    assert ver.audit_report.flatline_window_count == report.flatline_window_count
    assert len(ver.warnings) == len(set(ver.warnings))

    # Tampered flatline_ratio fails verify.
    audit_path = emb_dir / EMBEDDING_AUDIT_FILENAME
    tampered = report.model_copy(update={"flatline_ratio": 0.99})
    atomic_write_json(audit_path, tampered)
    bad_ver = verify_embeddings(
        embeddings_dir=emb_dir,
        processed_dir=proc_dir,
        dataset_cfg=cfg.dataset,
        embeddings_cfg=cfg.embeddings,
        is_synthetic=True,
        skip_dvc=True,
    )
    assert not bad_ver.passed
    assert any("flatline_ratio" in err for err in bad_ver.errors)
    atomic_write_json(audit_path, report)

    # Exceeding max_flatline_ratio fails EDA evaluation on windows AND baselines.
    tight_cfg = cfg.embeddings.model_copy(update={"max_flatline_ratio": 0.0001})
    tight_eval = evaluate_embeddings(
        embeddings_dir=emb_dir,
        manifest_path=proc_dir / "manifest.parquet",
        dataset_cfg=cfg.dataset,
        embeddings_cfg=tight_cfg,
        is_synthetic=True,
        strict_full=False,
        backend="local",
        hardware_telemetry=report.hardware_telemetry,
        git_sha=report.git_sha,
        config_hash=report.config_hash,
        encoder_config_hash=report.encoder_config_hash,
        computed_subjects=4,
        skipped_subjects=0,
        elapsed_sec=0.1,
        dvc_status="skipped",
        flatline_window_count=report.flatline_window_count,
        flatline_baseline_count=report.flatline_baseline_count,
    )
    assert not tight_eval.passed
    assert any("flatline_ratio" in e for e in tight_eval.errors)
    assert any("flatline_baseline_ratio" in e for e in tight_eval.errors)

    # Legacy shard (flatline_counted=False) forces recompute for EDA.
    meta_p = emb_dir / SHARDS_DIRNAME / "s01.meta.json"
    legacy_meta = ShardCheckpointMeta.model_validate_json(meta_p.read_text(encoding="utf-8"))
    atomic_write_json(meta_p, legacy_meta.model_copy(update={"flatline_counted": False}))
    recomputed = run_eda_embedding_pipeline(
        EdaEmbeddingRequest(
            config=cfg,
            synthetic=True,
            skip_cloud=True,
            skip_dvc=True,
            data_dir=data_dir,
        )
    )
    assert recomputed.computed_subjects == 1
    assert recomputed.skipped_subjects == 3

    # Verify legacy shard remains cache-valid for EEG (does not fail verification).
    cfg_eeg = load_config(
        ConfigLoadRequest(config_dir=CONFIG_DIR, overrides=("embeddings=eeg_mock",))
    )
    assert cfg_eeg.embeddings is not None
    run_eeg_embedding_pipeline(
        EegEmbeddingRequest(
            config=cfg_eeg,
            synthetic=True,
            skip_cloud=True,
            skip_dvc=True,
            data_dir=data_dir,
        )
    )
    eeg_dir = resolve_embeddings_dir(
        data_dir=data_dir,
        dataset_cfg=cfg.dataset,
        embeddings_cfg=cfg_eeg.embeddings,
        synthetic=True,
    )
    eeg_meta_p = eeg_dir / SHARDS_DIRNAME / "s01.meta.json"
    eeg_meta = ShardCheckpointMeta.model_validate_json(eeg_meta_p.read_text(encoding="utf-8"))
    atomic_write_json(eeg_meta_p, eeg_meta.model_copy(update={"flatline_counted": False}))
    eeg_resumed = run_eeg_embedding_pipeline(
        EegEmbeddingRequest(
            config=cfg_eeg,
            synthetic=True,
            skip_cloud=True,
            skip_dvc=True,
            data_dir=data_dir,
        )
    )
    assert eeg_resumed.passed
    assert eeg_resumed.skipped_subjects == 4
    assert eeg_resumed.computed_subjects == 0
    assert any("flatline_counted=False" in w for w in eeg_resumed.warnings)


def test_mock_eda_flatline_embedding_nonzero() -> None:
    """All-zero flatline input must produce finite vector with L2 > min_l2_norm_eps."""
    cfg = _load_emb_cfg("eda_mock")
    enc = MockEDAEncoder(cfg)
    enc.load_weights()
    zeros = np.zeros((2, 1, 256), dtype=np.float32)
    prepped = enc.preprocess(zeros, 128, ("EDA",))
    out = enc.encode_batch(prepped, ("EDA",))
    assert out.shape == (2, 64)
    assert np.all(np.isfinite(out))
    assert float(np.min(np.linalg.norm(out, axis=1))) > cfg.min_l2_norm_eps


def test_decompose_eda_tonic_phasic_long_and_short() -> None:
    """Verify 3-channel (mixed, phasic, tonic) split for 30s SOS and 3s mean fallback."""
    pytest.importorskip("scipy")
    t_long = np.arange(120, dtype=np.float32) / 4.0
    slow = np.sin(2.0 * np.pi * 0.01 * t_long)
    fast = 0.5 * np.sin(2.0 * np.pi * 0.5 * t_long)
    z_long = (slow + fast).reshape(1, 1, 120).astype(np.float32)
    out_long = decompose_eda_tonic_phasic(z_long, sample_rate_hz=4, tonic_cutoff_hz=0.05)
    assert out_long.shape == (1, 3, 120)
    assert np.all(np.isfinite(out_long))
    np.testing.assert_allclose(out_long[:, 0, :], out_long[:, 1, :] + out_long[:, 2, :], atol=1e-5)

    # Ramp + phasic sinusoid amplitude-preserving edge error bound on 30s (120-sample) window.
    ramp_tonic = np.linspace(-1.0, 1.0, 120, dtype=np.float32)
    phasic_wave = 0.25 * np.sin(2.0 * np.pi * 0.4 * t_long).astype(np.float32)
    z_ramp = (ramp_tonic + phasic_wave).reshape(1, 1, 120)
    out_ramp = decompose_eda_tonic_phasic(z_ramp, sample_rate_hz=4, tonic_cutoff_hz=0.05)
    interior_err = float(np.max(np.abs(out_ramp[0, 2, 16:-16] - ramp_tonic[16:-16])))
    assert interior_err < 0.25
    assert float(np.max(np.abs(out_ramp[0, 2, :] - ramp_tonic))) < 0.6

    # Short 3s baseline (12 samples < 80) uses segment mean as tonic.
    z_short = np.linspace(-1.0, 1.0, 12, dtype=np.float32).reshape(1, 1, 12)
    out_short = decompose_eda_tonic_phasic(z_short, sample_rate_hz=4, tonic_cutoff_hz=0.05)
    assert out_short.shape == (1, 3, 12)
    np.testing.assert_allclose(out_short[:, 2, :], np.mean(z_short), atol=1e-6)
    np.testing.assert_allclose(out_short[:, 1, :], z_short[:, 0, :] - np.mean(z_short), atol=1e-6)

    # Invalid input guards.
    with pytest.raises(EmbeddingError):
        decompose_eda_tonic_phasic(z_short, sample_rate_hz=4, tonic_cutoff_hz=2.0)
    with pytest.raises(EmbeddingError):
        decompose_eda_tonic_phasic(z_short[0], sample_rate_hz=4, tonic_cutoff_hz=0.05)
    with pytest.raises(EmbeddingError):
        decompose_eda_tonic_phasic(
            np.repeat(z_short, 2, axis=1), sample_rate_hz=4, tonic_cutoff_hz=0.05
        )
    z_nan = z_short.copy()
    z_nan[0, 0, 0] = np.nan
    with pytest.raises(EmbeddingError):
        decompose_eda_tonic_phasic(z_nan, sample_rate_hz=4, tonic_cutoff_hz=0.05)


def test_edamame_backbone_golden_and_safetensors_guards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify UME synthetic golden parity, 366-tensor validation, and SHA-256 mismatch guard."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    pytest.importorskip("scipy")
    from safetensors.torch import save_file

    from samav.embeddings._edamame_backbone import build_edamame_backbone

    cfg = _load_emb_cfg("eda_edamame")
    golden = json.loads(GOLDEN_FIXTURE_PATH.read_text(encoding="utf-8"))
    rng = np.random.default_rng(int(golden["seed"]))
    x_np = rng.standard_normal(tuple(golden["input_shape"])).astype(np.float32)
    assert hashlib.sha256(x_np.tobytes()).hexdigest() == golden["input_sha256"]

    from typing import cast

    synth_model = build_edamame_backbone(cfg)
    synth_any = cast(Any, synth_model)
    with torch.no_grad():
        for name, param in sorted(synth_any.named_parameters()):
            seed_val = int.from_bytes(hashlib.sha256(name.encode()).digest()[:4], "little")
            prng = np.random.default_rng(seed_val)
            param.copy_(
                torch.from_numpy(prng.standard_normal(tuple(param.shape)).astype(np.float32) * 0.05)
            )
        for name, buf in sorted(synth_any.named_buffers()):
            if "running_mean" in name:
                buf.zero_()
            elif "running_var" in name:
                buf.fill_(1.0)
            elif "num_batches_tracked" in name:
                buf.zero_()
    synth_model.eval()

    with torch.inference_mode():
        y_synth = synth_model(torch.from_numpy(x_np)).numpy()
    np.testing.assert_allclose(
        y_synth,
        np.asarray(golden["synthetic_output"], dtype=np.float32),
        atol=1e-5,
    )

    # Save synthetic safetensors and confirm exact 366-key validation + mismatch rejection.
    weights_file = tmp_path / "model.safetensors"
    state_dict = {k: v.detach().cpu().contiguous() for k, v in synth_model.state_dict().items()}
    assert len(state_dict) == 366
    save_file(state_dict, str(weights_file))
    actual_sha = hashlib.sha256(weights_file.read_bytes()).hexdigest()

    specs = expected_edamame_encoder_specs(cfg)
    target_model = build_edamame_backbone(cfg)
    load_safetensors_backbone(
        target_model,
        str(weights_file),
        encoder_name="edamame",
        expected_specs=specs,
    )

    # Missing key rejected
    bad_missing = {k: v for i, (k, v) in enumerate(state_dict.items()) if i > 0}
    missing_file = tmp_path / "missing.safetensors"
    save_file(bad_missing, str(missing_file))
    with pytest.raises(EmbeddingError, match="inventory mismatch"):
        load_safetensors_backbone(
            target_model,
            str(missing_file),
            encoder_name="edamame",
            expected_specs=specs,
        )

    # Extra key rejected
    bad_extra = {**state_dict, "unexpected.weight": torch.zeros(1, dtype=torch.float32)}
    extra_file = tmp_path / "extra.safetensors"
    save_file(bad_extra, str(extra_file))
    with pytest.raises(EmbeddingError, match="inventory mismatch"):
        load_safetensors_backbone(
            target_model,
            str(extra_file),
            encoder_name="edamame",
            expected_specs=specs,
        )

    # Wrong shape rejected
    first_key = next(iter(state_dict))
    bad_shape = dict(state_dict)
    bad_shape[first_key] = torch.zeros((1,), dtype=state_dict[first_key].dtype)
    shape_file = tmp_path / "wrong_shape.safetensors"
    save_file(bad_shape, str(shape_file))
    with pytest.raises(EmbeddingError, match="mismatch: got shape="):
        load_safetensors_backbone(
            target_model,
            str(shape_file),
            encoder_name="edamame",
            expected_specs=specs,
        )

    # Wrong dtype rejected
    wrong_dtype_val = (
        state_dict[first_key].to(torch.float64)
        if state_dict[first_key].dtype == torch.float32
        else state_dict[first_key].to(torch.int32)
    )
    bad_dtype = dict(state_dict)
    bad_dtype[first_key] = wrong_dtype_val
    dtype_file = tmp_path / "wrong_dtype.safetensors"
    save_file(bad_dtype, str(dtype_file))
    with pytest.raises(EmbeddingError, match="mismatch: got shape="):
        load_safetensors_backbone(
            target_model,
            str(dtype_file),
            encoder_name="edamame",
            expected_specs=specs,
        )

    # Offline real-weights golden parity check if pinned model.safetensors is in local HF cache.
    import os

    hf_home = Path(os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface")))
    real_weights = (
        hf_home
        / "hub"
        / "models--PCC-Lab-USI--UME-eda-foundation-model"
        / "snapshots"
        / str(golden["weights_revision"])
        / "model.safetensors"
    )
    if real_weights.is_file():
        assert hashlib.sha256(real_weights.read_bytes()).hexdigest() == golden["weights_sha256"]
        real_model = build_edamame_backbone(cfg)
        load_safetensors_backbone(
            real_model,
            str(real_weights),
            encoder_name="edamame",
            expected_specs=specs,
        )
        real_model.eval()
        with torch.inference_mode():
            y_real = real_model(torch.from_numpy(x_np)).numpy()
        np.testing.assert_allclose(
            y_real,
            np.asarray(golden["real_output"], dtype=np.float32),
            atol=1e-5,
        )

    # EdamameEncoder end-to-end with mocked hf_hub_download + SHA check.
    import huggingface_hub

    monkeypatch.setattr(
        huggingface_hub,
        "hf_hub_download",
        lambda **_kwargs: str(weights_file),
    )
    bad_sha_enc = EdamameEncoder(cfg)
    with pytest.raises(EmbeddingError, match="SHA-256 mismatch"):
        bad_sha_enc.load_weights()

    ok_cfg = cfg.model_copy(update={"weights_sha256": actual_sha})
    ok_enc = EdamameEncoder(ok_cfg)
    ok_enc.load_weights()
    for t_raw in (3840, 384):  # 30s window & 3s baseline @ 128 Hz -> 120 & 12 @ 4 Hz
        raw_sig = rng.standard_normal((2, 1, t_raw)).astype(np.float32)
        prepped = ok_enc.preprocess(raw_sig, 128, ("EDA",))
        assert prepped.shape == (2, 3, t_raw // 32)
        emb = ok_enc.encode_batch(prepped, ("EDA",))
        assert emb.shape == (2, 64)
        assert np.all(np.isfinite(emb))

    # encode_batch() rejects 1-channel input, wrong channel_names count, and NaN.
    with pytest.raises(EmbeddingError, match="invalid"):
        ok_enc.encode_batch(np.zeros((2, 1, 120), dtype=np.float32), ("EDA",))
    with pytest.raises(EmbeddingError, match="1 raw EDA channel"):
        ok_enc.encode_batch(np.zeros((2, 3, 120), dtype=np.float32), ("EDA", "EXTRA"))
    bad_nan_batch = np.zeros((2, 3, 120), dtype=np.float32)
    bad_nan_batch[0, 0, 0] = np.nan
    with pytest.raises(EmbeddingError, match="NaN or Inf"):
        ok_enc.encode_batch(bad_nan_batch, ("EDA",))


def test_embed_eda_cli_and_polarity_script(
    synthetic_deap_data_dir: Path,
    tmp_path: Path,
) -> None:
    """Exercise `samav embed eda` (--format json, remote dry-runs) and polarity audit script."""
    runner = CliRunner()
    res = runner.invoke(
        cli_app,
        [
            "embed",
            "eda",
            "deap",
            "--encoder",
            "mock",
            "--synthetic",
            "--backend",
            "local",
            "--skip-cloud",
            "--skip-dvc",
            "--data-dir",
            str(synthetic_deap_data_dir),
            "--format",
            "json",
        ],
    )
    assert res.exit_code == 0, res.output
    parsed = EmbeddingAuditReport.model_validate_json(res.output)
    assert parsed.passed and parsed.modality == "eda"

    ver_res = runner.invoke(
        cli_app,
        [
            "embed",
            "verify",
            "deap",
            "--modality",
            "eda",
            "--encoder",
            "mock",
            "--synthetic",
            "--skip-dvc",
            "--data-dir",
            str(synthetic_deap_data_dir),
            "--format",
            "json",
        ],
    )
    assert ver_res.exit_code == 0, ver_res.output

    for extra_args in (
        [
            "--backend",
            "colab",
            "--dry-run",
            "-o",
            "compute.gdrive_cache_dir=/content/drive/MyDrive/samav_cache",
        ],
        [
            "--backend",
            "colab",
            "--export-notebook",
            "--dry-run",
            "--out-dir",
            str(tmp_path / "nb"),
            "-o",
            "compute.gdrive_cache_dir=/content/drive/MyDrive/samav_cache",
        ],
        ["--backend", "aws_spot", "--dry-run"],
    ):
        r = runner.invoke(
            cli_app,
            [
                "embed",
                "eda",
                "deap",
                "--encoder",
                "edamame",
                "--data-dir",
                str(tmp_path),
                "--format",
                "json",
                *extra_args,
            ],
        )
        assert r.exit_code == 0, r.output
        assert json.loads(r.output) is not None

    # Polarity audit script CLI smoke test
    import importlib.util

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "audit_deap_eda_polarity.py"
    spec = importlib.util.spec_from_file_location("audit_deap_eda_polarity", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    proc_dir = synthetic_deap_data_dir / "synthetic" / "processed" / "deap"
    pol_dry = runner.invoke(mod.app, ["--data-dir", str(proc_dir), "--dry-run", "--format", "json"])
    assert pol_dry.exit_code == 0, pol_dry.output
    pol_run = runner.invoke(mod.app, ["--data-dir", str(proc_dir), "--format", "json"])
    assert pol_run.exit_code == 0, pol_run.output
    pol_json = json.loads(pol_run.output)
    assert pol_json["subject_count"] == 4
    # Synthetic DEAP uses symmetric Gaussian+sine EDA pulses (~zero derivative skew).
    s01_entry = next(s for s in pol_json["subjects"] if s["subject_id"] == "s01")
    assert abs(float(s01_entry["diff_skew"])) < 0.05
    assert s01_entry["in_geneva_range"] is True
    assert s01_entry["inferred_polarity"] in {"conductance_upward", "resistance_inverted"}

    # Asymmetric SCR fixture exercises both upward conductance and inverted resistance branches.
    asym_dir = tmp_path / "asym_proc" / "signals"
    asym_dir.mkdir(parents=True)
    t_ax = np.arange(512, dtype=np.float64) / 128.0
    scr = np.where(t_ax >= 1.0, (t_ax - 1.0) * np.exp(-(t_ax - 1.0) / 0.8), 0.0)
    up_sig = scr.reshape(1, 1, -1).astype(np.float32)
    ch_mods = np.array(["eda"])
    np.savez(asym_dir / "s01.npz", signals=-up_sig, channel_modalities=ch_mods)
    np.savez(asym_dir / "s23.npz", signals=up_sig, channel_modalities=ch_mods)
    asym_res = runner.invoke(
        mod.app,
        ["--data-dir", str(asym_dir.parent), "--format", "json"],
    )
    assert asym_res.exit_code == 0, asym_res.output
    asym_by_id = {s["subject_id"]: s for s in json.loads(asym_res.output)["subjects"]}
    assert asym_by_id["s01"]["diff_skew"] < 0.0
    assert asym_by_id["s01"]["inferred_polarity"] == "resistance_inverted"
    assert asym_by_id["s23"]["diff_skew"] > 0.0
    assert asym_by_id["s23"]["inferred_polarity"] == "conductance_upward"
    # Touch unused imports cleanly via parquet schema assertion
    win_tbl = pq.read_table(
        synthetic_deap_data_dir
        / "synthetic"
        / "embeddings"
        / "deap"
        / "eda"
        / "mock"
        / WINDOW_EMBEDDINGS_FILENAME
    )
    assert pa.types.is_int64(win_tbl.schema.field("window_id").type)

    # Invalid encoder with --format json exits 1 with structured passed=false JSON payload.
    bad_cli = runner.invoke(
        cli_app,
        [
            "embed",
            "eda",
            "deap",
            "--encoder",
            "luna",
            "--synthetic",
            "--skip-cloud",
            "--skip-dvc",
            "--data-dir",
            str(synthetic_deap_data_dir),
            "--format",
            "json",
        ],
    )
    assert bad_cli.exit_code == 1
    bad_payload = json.loads(bad_cli.output)
    assert bad_payload["passed"] is False
    assert bad_payload["errors"]


def test_mock_eda_error_paths_and_real_mode_geneva_negation(
    synthetic_deap_data_dir: Path,
    tmp_path: Path,
) -> None:
    """Test MockEDAEncoder error guards and real-mode Geneva s01 vs s23 signal negation."""
    import shutil

    eeg_cfg = _load_emb_cfg("eeg_mock")
    with pytest.raises(EmbeddingError, match="modality='eda'"):
        MockEDAEncoder(eeg_cfg)

    eda_cfg = _load_emb_cfg("eda_mock")
    enc = MockEDAEncoder(eda_cfg)
    with pytest.raises(EmbeddingError, match="positive"):
        enc.preprocess(np.zeros((1, 1, 16), dtype=np.float32), 0, ("EDA",))
    bad_sig = np.zeros((1, 1, 16), dtype=np.float32)
    bad_sig[0, 0, 0] = np.nan
    with pytest.raises(EmbeddingError, match="NaN or Inf"):
        enc.preprocess(bad_sig, 128, ("EDA",))

    # Build a minimal real-path processed workspace with s01 and s23 copied from synthetic s01.
    data_dir = tmp_path / "geneva_test"
    real_proc = data_dir / "processed" / "deap"
    real_sig_dir = real_proc / "signals"
    real_sig_dir.mkdir(parents=True)
    syn_proc = synthetic_deap_data_dir / "synthetic" / "processed" / "deap"
    syn_manifest = pq.read_table(syn_proc / "manifest.parquet")
    s01_rows = syn_manifest.filter(pa.compute.equal(syn_manifest["subject_id"], "s01"))
    s23_dict = {col: s01_rows[col].to_pylist() for col in s01_rows.column_names}
    s23_dict["subject_id"] = ["s23"] * s01_rows.num_rows
    s23_dict["window_id"] = [int(w) + 100_000 for w in s23_dict["window_id"]]
    s23_rows = pa.table(s23_dict, schema=syn_manifest.schema)
    pq.write_table(pa.concat_tables([s01_rows, s23_rows]), real_proc / "manifest.parquet")

    shutil.copy2(syn_proc / "signals" / "s01.npz", real_sig_dir / "s01.npz")
    shutil.copy2(syn_proc / "signals" / "s01.npz", real_sig_dir / "s23.npz")

    class _RecordingEDAEncoder(MockEDAEncoder):
        def __init__(self, cfg: EmbeddingsConfig) -> None:
            super().__init__(cfg)
            self.seen_calls: list[tuple[int, float]] = []

        def preprocess(
            self,
            eda_signals: np.ndarray,
            sample_rate_hz: int,
            channel_names: tuple[str, ...],
        ) -> np.ndarray:
            self.seen_calls.append(
                (int(eda_signals.shape[-1]), float(np.mean(eda_signals[0, 0, :])))
            )
            return super().preprocess(eda_signals, sample_rate_hz, channel_names)

    with np.load(real_sig_dir / "s01.npz", allow_pickle=False) as arc:
        ch_mods = [str(x).strip().lower() for x in arc["channel_modalities"].tolist()]
        eda_idx = ch_mods.index("eda")
        raw_s01 = arc["signals"][0, eda_idx, :]
        expected_win_len = int(s01_rows["end_sample"][0].as_py()) - int(
            s01_rows["start_sample"][0].as_py()
        )
        raw_first_mean = float(
            np.mean(raw_s01[int(s01_rows["start_sample"][0].as_py()) :][:expected_win_len])
        )

    cfg = load_config(ConfigLoadRequest(config_dir=CONFIG_DIR, overrides=("embeddings=eda_mock",)))
    assert cfg.dataset is not None
    two_subj_ds = cfg.dataset.model_copy(update={"expected_subjects": 2})
    rec_enc = _RecordingEDAEncoder(eda_cfg.model_copy(update={"batch_size": 256}))
    rep = run_eda_embedding_pipeline(
        EdaEmbeddingRequest(
            config=cfg.model_copy(
                update={
                    "dataset": two_subj_ds,
                    "embeddings": eda_cfg.model_copy(
                        update={
                            "eda_deap_invert_geneva_resistance": True,
                            "batch_size": 256,
                        }
                    ),
                }
            ),
            synthetic=False,
            skip_cloud=True,
            skip_dvc=True,
            data_dir=data_dir,
        ),
        encoder=rec_enc,
    )
    assert rep.passed
    # batch_size=256 >= 160 windows: [s01 win, s01 base, s23 win, s23 base].
    win_means = [mean for length, mean in rec_enc.seen_calls if length == expected_win_len]
    assert len(win_means) == 2
    assert abs(raw_first_mean) > 1e-6
    np.testing.assert_allclose(win_means[0], -raw_first_mean, rtol=1e-4)
    np.testing.assert_allclose(win_means[1], raw_first_mean, rtol=1e-4)


def test_edamame_load_weights_handles_symlinked_hf_snapshot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """EdamameEncoder.load_weights() resolves HF Hub symlinked snapshots to blob files."""
    torch = pytest.importorskip("torch")
    safetensors_torch = pytest.importorskip("safetensors.torch")
    huggingface_hub = pytest.importorskip("huggingface_hub")
    from samav.embeddings._edamame_backbone import build_edamame_backbone
    from samav.embeddings.eda_edamame import EdamameEncoder

    cfg = _load_emb_cfg("eda_edamame")
    model = build_edamame_backbone(cfg)
    state_dict = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}

    blob_dir = tmp_path / "hf" / "blobs"
    snap_dir = tmp_path / "hf" / "snapshots" / str(cfg.checkpoint_revision)
    blob_dir.mkdir(parents=True)
    snap_dir.mkdir(parents=True)
    blob_file = blob_dir / "model_blob.safetensors"
    safetensors_torch.save_file(state_dict, str(blob_file))
    actual_sha = hashlib.sha256(blob_file.read_bytes()).hexdigest()

    link_path = snap_dir / "model.safetensors"
    try:
        link_path.symlink_to(blob_file)
    except OSError:
        pytest.skip("Symlink creation requires elevated privileges on this host")
    assert link_path.is_symlink()

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda **_kwargs: str(link_path))
    enc = EdamameEncoder(cfg.model_copy(update={"weights_sha256": actual_sha}))
    enc.load_weights()
    out = enc.encode_batch(np.zeros((1, 3, 120), dtype=np.float32), ("EDA",))
    assert out.shape == (1, 64)
    assert np.all(np.isfinite(out))
    assert torch.isfinite(torch.from_numpy(out)).all()
