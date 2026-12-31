"""Offline unit & integration tests for P1-S08 EEG embedding extraction and remote specs."""

import json
import os
import shutil
import socket
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from numpy.typing import NDArray
from pydantic import ValidationError
from typer.testing import CliRunner

from samav.cli.main import app
from samav.compute.base import RunBundle
from samav.compute.router import get_compute_backend
from samav.compute.sync import read_dvc_declared_outputs
from samav.config.loader import ConfigLoadRequest, load_config, resolve_default_config_dir
from samav.config.schema import EmbeddingsConfig
from samav.embeddings._shards import shard_paths
from samav.embeddings.base import (
    BASELINE_EMBEDDINGS_FILENAME,
    EMBED_LOCK_FILENAME,
    EMBEDDING_AUDIT_FILENAME,
    SHARDS_DIRNAME,
    WINDOW_EMBEDDINGS_FILENAME,
    EncoderMetadata,
)
from samav.embeddings.eeg_mock import MockEEGEncoder
from samav.embeddings.eeg_pipeline import (
    EegEmbeddingRequest,
    compute_encoder_config_hash,
    resolve_embeddings_dir,
    resolve_processed_dir,
    run_eeg_embedding_pipeline,
)
from samav.embeddings.job_spec import build_remote_eeg_job_spec
from samav.errors import EmbeddingError
from samav.tracking.mlflow_client import MAX_RUN_PARAMS, _flatten_mapping

REPO_ROOT = Path(__file__).resolve().parents[1]
_RUNNER = CliRunner()


def _load_cfg(
    data_dir: Path,
    *,
    encoder: str = "mock",
    extra_overrides: tuple[str, ...] = (),
) -> Any:
    return load_config(
        ConfigLoadRequest(
            config_dir=resolve_default_config_dir(),
            overrides=(
                f"paths.data_dir={data_dir.as_posix()}",
                f"embeddings=eeg_{encoder}",
                *extra_overrides,
            ),
        )
    )


class _CountingMockEncoder:
    """Wrapper around MockEEGEncoder tracking load_weights and encode_batch invocations."""

    def __init__(self, inner: MockEEGEncoder) -> None:
        self._inner = inner
        self.load_calls = 0
        self.encode_calls = 0

    def metadata(self) -> EncoderMetadata:
        return self._inner.metadata()

    def load_weights(self) -> None:
        self.load_calls += 1
        self._inner.load_weights()

    def preprocess(
        self,
        eeg_signals: NDArray[np.float32],
        sample_rate_hz: int,
        channel_names: tuple[str, ...],
    ) -> NDArray[np.float32]:
        return self._inner.preprocess(eeg_signals, sample_rate_hz, channel_names)

    def encode_batch(
        self,
        preprocessed_batch: NDArray[np.float32],
        channel_names: tuple[str, ...],
    ) -> NDArray[np.float32]:
        self.encode_calls += 1
        return self._inner.encode_batch(preprocessed_batch, channel_names)


def test_mock_extraction_idempotent_resume_and_crash_recovery(
    synthetic_deap_processed_env: Path,
    tmp_path: Path,
) -> None:
    """Verify end-to-end extraction, dual-shard resume, corruption recovery, and --force."""
    cfg = _load_cfg(synthetic_deap_processed_env, encoder="mock")
    assert cfg.embeddings is not None
    assert cfg.dataset is not None
    emb_dir = tmp_path / "emb_mock"

    # Run 1: full extraction of 4 synthetic subjects (640 windows, 160 deduplicated baselines).
    enc1 = _CountingMockEncoder(MockEEGEncoder(cfg.embeddings))
    rep1 = run_eeg_embedding_pipeline(
        EegEmbeddingRequest(
            config=cfg,
            synthetic=True,
            skip_cloud=True,
            skip_dvc=True,
            data_dir=synthetic_deap_processed_env,
            embeddings_dir=emb_dir,
            repo_root=REPO_ROOT,
        ),
        encoder=enc1,
    )
    assert rep1.passed
    assert rep1.actual_subjects == 4
    assert rep1.actual_windows == 640
    assert rep1.actual_baselines == 160
    assert rep1.computed_subjects == 4
    assert rep1.skipped_subjects == 0
    assert enc1.load_calls == 1
    assert enc1.encode_calls > 0
    assert (emb_dir / EMBEDDING_AUDIT_FILENAME).is_file()

    win_tbl = pq.read_table(emb_dir / WINDOW_EMBEDDINGS_FILENAME)
    base_tbl = pq.read_table(emb_dir / BASELINE_EMBEDDINGS_FILENAME)
    assert win_tbl.num_rows == 640
    assert base_tbl.num_rows == 160
    assert win_tbl.column("emb_0").type == pa.float32()
    assert base_tbl.column("emb_63").type == pa.float32()
    wids = win_tbl.column("window_id").to_pylist()
    assert wids == sorted(wids)
    bkeys = list(
        zip(
            base_tbl.column("subject_id").to_pylist(),
            base_tbl.column("trial_idx").to_pylist(),
            strict=True,
        )
    )
    assert bkeys == sorted(bkeys)
    assert len(set(bkeys)) == 160

    # Run 2: 100% cache hit skips all subjects without loading weights or encoding.
    enc2 = _CountingMockEncoder(MockEEGEncoder(cfg.embeddings))
    rep2 = run_eeg_embedding_pipeline(
        EegEmbeddingRequest(
            config=cfg,
            synthetic=True,
            skip_cloud=True,
            skip_dvc=True,
            data_dir=synthetic_deap_processed_env,
            embeddings_dir=emb_dir,
            repo_root=REPO_ROOT,
        ),
        encoder=enc2,
    )
    assert rep2.passed
    assert rep2.computed_subjects == 0
    assert rep2.skipped_subjects == 4
    assert enc2.load_calls == 0
    assert enc2.encode_calls == 0

    # Run 3: delete 1 subject's baseline shard -> only 1 subject recomputes.
    shards_dir = emb_dir / SHARDS_DIRNAME
    (shards_dir / "s02_baselines.parquet").unlink()
    enc3 = _CountingMockEncoder(MockEEGEncoder(cfg.embeddings))
    rep3 = run_eeg_embedding_pipeline(
        EegEmbeddingRequest(
            config=cfg,
            synthetic=True,
            skip_cloud=True,
            skip_dvc=True,
            data_dir=synthetic_deap_processed_env,
            embeddings_dir=emb_dir,
            repo_root=REPO_ROOT,
        ),
        encoder=enc3,
    )
    assert rep3.computed_subjects == 1
    assert rep3.skipped_subjects == 3
    assert enc3.load_calls == 1

    # Run 4: corrupt s03 window shard dtype (float64) with same row count -> recomputes only s03.
    s03_win_path = shards_dir / "s03_windows.parquet"
    s03_tbl = pq.read_table(s03_win_path)
    idx_emb0 = s03_tbl.schema.get_field_index("emb_0")
    s03_bad = s03_tbl.set_column(
        idx_emb0,
        "emb_0",
        s03_tbl.column("emb_0").cast(pa.float64()),
    )
    pq.write_table(s03_bad, s03_win_path)
    rep4 = run_eeg_embedding_pipeline(
        EegEmbeddingRequest(
            config=cfg,
            synthetic=True,
            skip_cloud=True,
            skip_dvc=True,
            data_dir=synthetic_deap_processed_env,
            embeddings_dir=emb_dir,
            repo_root=REPO_ROOT,
        ),
    )
    assert rep4.computed_subjects == 1
    assert rep4.skipped_subjects == 3

    # Run 5: corrupt s04 window shard window_id key set (same row count) -> recomputes only s04.
    s04_win_path = shards_dir / "s04_windows.parquet"
    s04_tbl = pq.read_table(s04_win_path)
    bad_wids = [int(v) + 99999 for v in s04_tbl.column("window_id").to_pylist()]
    s04_bad = s04_tbl.set_column(0, "window_id", pa.array(bad_wids, type=pa.int64()))
    pq.write_table(s04_bad, s04_win_path)
    rep5 = run_eeg_embedding_pipeline(
        EegEmbeddingRequest(
            config=cfg,
            synthetic=True,
            skip_cloud=True,
            skip_dvc=True,
            data_dir=synthetic_deap_processed_env,
            embeddings_dir=emb_dir,
            repo_root=REPO_ROOT,
        ),
    )
    assert rep5.computed_subjects == 1
    assert rep5.skipped_subjects == 3

    # Run 6: --force recomputes all 4 subjects.
    rep6 = run_eeg_embedding_pipeline(
        EegEmbeddingRequest(
            config=cfg,
            synthetic=True,
            force=True,
            skip_cloud=True,
            skip_dvc=True,
            data_dir=synthetic_deap_processed_env,
            embeddings_dir=emb_dir,
            repo_root=REPO_ROOT,
        ),
    )
    assert rep6.computed_subjects == 4
    assert rep6.skipped_subjects == 0

    # Run 7: config hash change triggers full recomputation.
    cfg_norm_none = _load_cfg(
        synthetic_deap_processed_env,
        encoder="mock",
        extra_overrides=("embeddings.channel_norm=none",),
    )
    assert cfg_norm_none.embeddings is not None
    assert compute_encoder_config_hash(cfg_norm_none.embeddings) != compute_encoder_config_hash(
        cfg.embeddings
    )
    rep7 = run_eeg_embedding_pipeline(
        EegEmbeddingRequest(
            config=cfg_norm_none,
            synthetic=True,
            skip_cloud=True,
            skip_dvc=True,
            data_dir=synthetic_deap_processed_env,
            embeddings_dir=emb_dir,
            repo_root=REPO_ROOT,
        ),
    )
    assert rep7.computed_subjects == 4
    assert rep7.skipped_subjects == 0


def test_colab_ro_cache_resolution_and_lock_contention(
    synthetic_deap_processed_env: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify SAMAV_COLAB_CACHE_RO resolution (non-synthetic) and .embed.lock contention."""
    cfg = _load_cfg(tmp_path, encoder="mock")
    assert cfg.dataset is not None
    assert cfg.embeddings is not None

    ro_cache = tmp_path / "gdrive_ro"
    target_proc = ro_cache / "processed" / "deap"
    shutil.copytree(
        synthetic_deap_processed_env / "synthetic" / "processed" / "deap",
        target_proc,
    )
    monkeypatch.setenv("SAMAV_COLAB_CACHE_RO", str(ro_cache))
    resolved = resolve_processed_dir(data_dir=tmp_path, dataset_cfg=cfg.dataset, synthetic=False)
    assert resolved == target_proc.resolve()

    # Synthetic mode must ignore SAMAV_COLAB_CACHE_RO.
    resolved_synth = resolve_processed_dir(
        data_dir=tmp_path,
        dataset_cfg=cfg.dataset,
        synthetic=True,
    )
    assert resolved_synth == (tmp_path / "synthetic" / "processed" / "deap").resolve()

    # Active lock by current live PID causes EmbeddingError.
    cfg_fast_lock = _load_cfg(
        synthetic_deap_processed_env,
        encoder="mock",
        extra_overrides=("embeddings.lock_timeout_seconds=1",),
    )
    emb_dir = tmp_path / "locked_emb"
    emb_dir.mkdir(parents=True)
    lock_path = emb_dir / EMBED_LOCK_FILENAME
    lock_path.write_text(
        json.dumps(
            {
                "pid": os.getpid(),
                "host": socket.gethostname(),
                "created_at_utc": datetime.now(tz=UTC).isoformat(),
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(EmbeddingError, match="locked by another process"):
        run_eeg_embedding_pipeline(
            EegEmbeddingRequest(
                config=cfg_fast_lock,
                synthetic=True,
                skip_cloud=True,
                skip_dvc=True,
                data_dir=synthetic_deap_processed_env,
                embeddings_dir=emb_dir,
                repo_root=REPO_ROOT,
            )
        )


def test_emit_run_bundle_for_remote_replay(
    synthetic_deap_processed_env: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify --emit-bundle writes a valid RunBundle referencing only audit JSON (no shards)."""
    data_dir = tmp_path / "data"
    shutil.copytree(
        synthetic_deap_processed_env / "synthetic" / "processed" / "deap",
        data_dir / "synthetic" / "processed" / "deap",
    )
    cfg = _load_cfg(data_dir, encoder="mock")
    monkeypatch.setenv("SAMAV_BUNDLE_ID", "test-embed-bundle-01")
    run_eeg_embedding_pipeline(
        EegEmbeddingRequest(
            config=cfg,
            synthetic=True,
            skip_cloud=True,
            skip_dvc=True,
            data_dir=data_dir,
            repo_root=REPO_ROOT,
            emit_run_bundle=True,
            bundle_dvc_targets=(),
        )
    )
    bundle_path = data_dir / "compute" / "runs" / "test-embed-bundle-01" / "run_bundle.json"
    assert bundle_path.is_file()
    bundle = RunBundle.model_validate_json(bundle_path.read_text(encoding="utf-8"))
    assert bundle.mlflow_experiment_name == "samav-embeddings"
    assert len(bundle.artifact_rel_paths) == 1
    assert bundle.artifact_rel_paths[0].endswith(EMBEDDING_AUDIT_FILENAME)
    assert "shards" not in bundle.artifact_rel_paths[0]


def test_remote_job_specs_dvc_registration_and_hf_token_hygiene(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Colab/AWS Spot ComputeJobSpec, DVC outputs, and secret-free HF_TOKEN handling."""
    declared = read_dvc_declared_outputs(REPO_ROOT)
    assert "data/embeddings/deap/eeg/luna" in declared
    assert "data/embeddings/deap/eeg/reve" in declared

    cfg_luna = _load_cfg(
        tmp_path,
        encoder="luna",
        extra_overrides=("compute.gdrive_cache_dir=/content/drive/MyDrive/samav_cache",),
    )
    assert cfg_luna.dataset is not None and cfg_luna.embeddings is not None

    spec_colab = build_remote_eeg_job_spec(
        cfg=cfg_luna,
        dataset_cfg=cfg_luna.dataset,
        emb_cfg=cfg_luna.embeddings,
        backend="colab",
        synthetic=False,
        force=False,
        skip_cloud=False,
        skip_dvc=False,
    )
    assert spec_colab.profile.mount_gdrive_ro is True
    assert all("shards" not in p for p in spec_colab.output_rel_paths)
    assert spec_colab.dvc_targets == ("data/embeddings/deap/eeg/luna",)
    assert spec_colab.dvc_pull_targets == ()

    spec_spot = build_remote_eeg_job_spec(
        cfg=cfg_luna,
        dataset_cfg=cfg_luna.dataset,
        emb_cfg=cfg_luna.embeddings,
        backend="aws_spot",
        synthetic=False,
        force=False,
        skip_cloud=False,
        skip_dvc=False,
    )
    assert spec_spot.dvc_pull_targets == ("data/processed/deap",)
    assert spec_spot.dvc_targets == ("data/embeddings/deap/eeg/luna",)
    assert all("shards" not in p for p in spec_spot.output_rel_paths)

    # Mock encoder must never emit a DVC target.
    cfg_mock = _load_cfg(tmp_path, encoder="mock")
    assert cfg_mock.dataset is not None and cfg_mock.embeddings is not None
    spec_mock = build_remote_eeg_job_spec(
        cfg=cfg_mock,
        dataset_cfg=cfg_mock.dataset,
        emb_cfg=cfg_mock.embeddings,
        backend="aws_spot",
        synthetic=False,
        force=False,
        skip_cloud=True,
        skip_dvc=False,
    )
    assert spec_mock.dvc_targets == ()

    # Gated encoder pre-flight HF_TOKEN check + zero leakage in rendered AWS Spot YAML.
    cfg_gated = _load_cfg(
        tmp_path,
        encoder="reve",
        extra_overrides=("embeddings.requires_hf_token=true",),
    )
    assert cfg_gated.dataset is not None and cfg_gated.embeddings is not None
    with pytest.raises(EmbeddingError, match="Colab Pro"):
        build_remote_eeg_job_spec(
            cfg=cfg_gated,
            dataset_cfg=cfg_gated.dataset,
            emb_cfg=cfg_gated.embeddings,
            backend="colab",
            synthetic=False,
            force=False,
            skip_cloud=False,
            skip_dvc=False,
        )

    fake_hf_value = "hf_test_dummy_value_for_redaction_check"
    monkeypatch.setenv("HF_TOKEN", fake_hf_value)
    spec_gated_spot = build_remote_eeg_job_spec(
        cfg=cfg_gated,
        dataset_cfg=cfg_gated.dataset,
        emb_cfg=cfg_gated.embeddings,
        backend="aws_spot",
        synthetic=False,
        force=False,
        skip_cloud=False,
        skip_dvc=False,
    )
    assert spec_gated_spot.passthrough_env_vars == ("HF_TOKEN",)
    spot_backend = get_compute_backend(
        cfg_gated,
        profile=spec_gated_spot.profile,
        repo_root=REPO_ROOT,
        data_dir=tmp_path,
    )
    dry_res = spot_backend.submit(spec_gated_spot, dry_run=True)
    assert dry_res.exit_code == 0
    assert fake_hf_value not in dry_res.rendered_spec
    assert "passthrough_env_vars: HF_TOKEN" in dry_res.rendered_spec

    # Missing HF_TOKEN fails CLI pre-flight before launching remote job.
    monkeypatch.delenv("HF_TOKEN", raising=False)
    cli_fail = _RUNNER.invoke(
        app,
        [
            "embed",
            "eeg",
            "deap",
            "--encoder",
            "reve",
            "--backend",
            "aws_spot",
            "--dry-run",
            "--data-dir",
            str(tmp_path),
            "-o",
            "embeddings.requires_hf_token=true",
        ],
    )
    assert cli_fail.exit_code == 1
    assert "HF_TOKEN" in cli_fail.output


def test_max_run_params_drift_guard(tmp_path: Path) -> None:
    """Ensure flattened SamavConfig + RunBundle summary params fit MAX_RUN_PARAMS (256)."""
    bundle_summary_keys = (
        "emb_encoder",
        "emb_dim",
        "emb_target_sr_hz",
        "emb_pooling",
        "emb_manifest_sha256",
    )
    for encoder in ("luna", "reve", "mock"):
        cfg = _load_cfg(tmp_path, encoder=encoder)
        flat = _flatten_mapping(cfg.model_dump(mode="json"))
        total = len(flat) + len(bundle_summary_keys)
        assert total <= MAX_RUN_PARAMS, (
            f"Config ({encoder}) + bundle params ({total}) exceed MAX_RUN_PARAMS ({MAX_RUN_PARAMS})"
        )


def test_embeddings_config_validation_rules(tmp_path: Path) -> None:
    """Reject mutable SHAs, non-safetensors files, colliding paths, and bad TTLs."""
    base_cfg = _load_cfg(tmp_path, encoder="luna").embeddings
    assert base_cfg is not None
    raw = base_cfg.model_dump(mode="python")

    with pytest.raises(ValidationError, match="40-char lowercase hex SHA"):
        EmbeddingsConfig.model_validate({**raw, "checkpoint_revision": "main"})

    with pytest.raises(ValidationError, match=r"\.safetensors"):
        EmbeddingsConfig.model_validate({**raw, "checkpoint_filename": "model.bin"})

    with pytest.raises(ValidationError, match="must differ"):
        EmbeddingsConfig.model_validate(
            {**raw, "synthetic_embeddings_subdir": raw["embeddings_subdir"]}
        )

    with pytest.raises(ValidationError, match="stale_lock_ttl_seconds"):
        EmbeddingsConfig.model_validate(
            {**raw, "lock_timeout_seconds": 60, "stale_lock_ttl_seconds": 30}
        )

    with pytest.raises(ValidationError, match="embedding_dim"):
        EmbeddingsConfig.model_validate({**raw, "embedding_dim": 128})

    mock_raw = _load_cfg(tmp_path, encoder="mock").embeddings.model_dump(mode="python")
    with pytest.raises(ValidationError, match="mock encoder requires"):
        EmbeddingsConfig.model_validate({**mock_raw, "repo_id": "PulpBio/LUNA"})


def test_cli_embed_eeg_and_verify_offline(
    synthetic_deap_processed_env: Path,
    tmp_path: Path,
) -> None:
    """Verify `samav embed eeg` and `samav embed verify` CLI round-trip offline."""
    cfg = _load_cfg(synthetic_deap_processed_env, encoder="mock")
    assert cfg.dataset is not None and cfg.embeddings is not None
    emb_dir = resolve_embeddings_dir(
        data_dir=synthetic_deap_processed_env,
        dataset_cfg=cfg.dataset,
        embeddings_cfg=cfg.embeddings,
        synthetic=True,
        override_dir=tmp_path / "cli_emb",
    )

    res_run = _RUNNER.invoke(
        app,
        [
            "embed",
            "eeg",
            "deap",
            "--encoder",
            "mock",
            "--synthetic",
            "--backend",
            "local",
            "--skip-cloud",
            "--skip-dvc",
            "--data-dir",
            str(synthetic_deap_processed_env),
            "--embeddings-dir",
            str(emb_dir),
        ],
    )
    assert res_run.exit_code == 0, res_run.output

    res_ver = _RUNNER.invoke(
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
            "--data-dir",
            str(synthetic_deap_processed_env),
            "--embeddings-dir",
            str(emb_dir),
            "--format",
            "json",
        ],
    )
    assert res_ver.exit_code == 0, res_ver.output
    payload = json.loads(res_ver.output)
    assert payload["passed"] is True
    assert payload["audit_report"]["actual_windows"] == 640
    assert payload["audit_report"]["actual_baselines"] == 160

    # Local dry-run CLI renders plan without writing files.
    dry_out = tmp_path / "never_written"
    res_local_dry = _RUNNER.invoke(
        app,
        [
            "embed",
            "eeg",
            "deap",
            "--encoder",
            "mock",
            "--synthetic",
            "--backend",
            "local",
            "--dry-run",
            "--data-dir",
            str(synthetic_deap_processed_env),
            "--embeddings-dir",
            str(dry_out),
        ],
    )
    assert res_local_dry.exit_code == 0, res_local_dry.output
    assert "Dry-Run Plan" in res_local_dry.output
    assert not dry_out.exists()

    # Remote Colab & AWS Spot dry-run CLIs succeed offline.
    res_colab_dry = _RUNNER.invoke(
        app,
        [
            "embed",
            "eeg",
            "deap",
            "--encoder",
            "luna",
            "--backend",
            "colab",
            "--dry-run",
            "--data-dir",
            str(tmp_path),
            "-o",
            "compute.gdrive_cache_dir=/content/drive/MyDrive/samav_cache",
        ],
    )
    assert res_colab_dry.exit_code == 0, res_colab_dry.output
    assert "embed-eeg-deap-luna" in res_colab_dry.output

    res_spot_dry = _RUNNER.invoke(
        app,
        [
            "embed",
            "eeg",
            "deap",
            "--encoder",
            "luna",
            "--backend",
            "aws_spot",
            "--dry-run",
            "--data-dir",
            str(tmp_path),
        ],
    )
    assert res_spot_dry.exit_code == 0, res_spot_dry.output
    assert "embed-eeg-deap-luna" in res_spot_dry.output


def test_adapter_utils_and_channel_position_helpers(tmp_path: Path) -> None:
    """Test torch-free adapter helpers, LUNA 10-20 coords, and REVE positions.json loading."""
    from samav.embeddings._adapter_utils import (
        pad_to_patch_boundary,
        resample_poly_batch,
        segment_local_zscore,
        validate_eeg_batch,
    )
    from samav.embeddings.eeg_luna import resolve_luna_channel_positions
    from samav.embeddings.eeg_reve import _load_positions_json, _lookup_reve_positions

    # Patch padding: 3s @ 256 Hz = 768 samples with patch_size=40 -> 800, valid_patches=20.
    sig = np.ones((2, 4, 768), dtype=np.float32)
    padded, valid_patches = pad_to_patch_boundary(sig, patch_size=40)
    assert padded.shape == (2, 4, 800)
    assert valid_patches == 20
    assert np.all(padded[:, :, 768:] == 0.0)

    exact, exact_patches = pad_to_patch_boundary(
        np.ones((1, 2, 80), dtype=np.float32), patch_size=40
    )
    assert exact.shape == (1, 2, 80)
    assert exact_patches == 2

    with pytest.raises(EmbeddingError, match="patch_size"):
        pad_to_patch_boundary(sig, patch_size=0)

    # Segment-local z-score handles flatline channels cleanly without NaN/Inf.
    flat = np.full((1, 2, 16), 5.0, dtype=np.float32)
    flat_z = segment_local_zscore(flat, zscore_eps=1e-6)
    assert np.all(np.isfinite(flat_z))
    assert np.allclose(flat_z, 0.0)

    wave = np.stack([np.arange(16, dtype=np.float32), np.arange(16, dtype=np.float32) * 3.0])[
        None, ...
    ]
    wave_z = segment_local_zscore(wave, zscore_eps=1e-6)
    assert np.allclose(np.mean(wave_z, axis=-1), 0.0, atol=1e-5)
    assert np.allclose(np.std(wave_z, axis=-1), 1.0, atol=1e-5)

    # Resampling no-op when source_sr == target_sr; rejects non-positive sr.
    same = resample_poly_batch(sig, source_sr=128, target_sr=128)
    assert same.shape == sig.shape
    with pytest.raises(EmbeddingError, match="positive"):
        resample_poly_batch(sig, source_sr=0, target_sr=256)

    # validate_eeg_batch error paths.
    with pytest.raises(EmbeddingError, match="3D"):
        validate_eeg_batch(np.ones((4, 16), dtype=np.float32), ("Fp1",))
    with pytest.raises(EmbeddingError, match="T >= 2"):
        validate_eeg_batch(np.ones((1, 1, 1), dtype=np.float32), ("Fp1",))
    with pytest.raises(EmbeddingError, match="channel_names length"):
        validate_eeg_batch(np.ones((1, 2, 8), dtype=np.float32), ("Fp1",))
    bad_nan = np.ones((1, 1, 8), dtype=np.float32)
    bad_nan[0, 0, 2] = np.nan
    with pytest.raises(EmbeddingError, match="NaN or Inf"):
        validate_eeg_batch(bad_nan, ("Fp1",))

    # LUNA 32-channel 10-20 coordinate lookup (case-insensitive) + unmapped error.
    deap_32 = (
        "FP1",
        "AF3",
        "F3",
        "F7",
        "FC5",
        "FC1",
        "C3",
        "T7",
        "CP5",
        "CP1",
        "P3",
        "P7",
        "PO3",
        "O1",
        "Oz",
        "Pz",
        "Fp2",
        "AF4",
        "Fz",
        "F4",
        "F8",
        "FC6",
        "FC2",
        "Cz",
        "C4",
        "T8",
        "CP6",
        "CP2",
        "P4",
        "P8",
        "PO4",
        "O2",
    )
    coords = resolve_luna_channel_positions(deap_32)
    assert len(coords) == 32
    with pytest.raises(EmbeddingError, match="unmapped channels"):
        resolve_luna_channel_positions(("Fp1", "NONEXISTENT_CH"))

    # REVE positions.json loader & lookup.
    pos_file = tmp_path / "positions.json"
    pos_file.write_text(
        json.dumps({"Fp1": [-0.03, 0.08, -0.01], "O2": [0.03, -0.11, 0.01]}),
        encoding="utf-8",
    )
    pos_map = _load_positions_json(str(pos_file))
    arr = _lookup_reve_positions(pos_map, ("FP1", "o2"))
    assert arr.shape == (2, 3)
    assert arr.dtype == np.float32
    with pytest.raises(EmbeddingError, match="missing coordinates"):
        _lookup_reve_positions(pos_map, ("Fp1", "Cz"))

    bad_pos = tmp_path / "bad_positions.json"
    bad_pos.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(EmbeddingError, match=r"positions\.json"):
        _load_positions_json(str(bad_pos))


def test_reve_and_mock_config_validation_and_colab_dataset_fallback(
    synthetic_deap_processed_env: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify REVE position SHA rules, mock token rule, MockEEGEncoder guards, and RO fallback."""
    reve_raw = _load_cfg(tmp_path, encoder="reve").embeddings.model_dump(mode="python")
    with pytest.raises(ValidationError, match="positions_revision"):
        EmbeddingsConfig.model_validate({**reve_raw, "positions_revision": "main"})
    with pytest.raises(ValidationError, match="positions_repo_id"):
        EmbeddingsConfig.model_validate({**reve_raw, "positions_repo_id": None})

    mock_cfg = _load_cfg(tmp_path, encoder="mock").embeddings
    assert mock_cfg is not None
    with pytest.raises(ValidationError, match="mock encoder requires"):
        EmbeddingsConfig.model_validate(
            {**mock_cfg.model_dump(mode="python"), "requires_hf_token": True}
        )

    luna_cfg = _load_cfg(tmp_path, encoder="luna").embeddings
    assert luna_cfg is not None
    with pytest.raises(EmbeddingError, match="encoder_name='mock'"):
        MockEEGEncoder(luna_cfg)
    mock_enc = MockEEGEncoder(mock_cfg)
    with pytest.raises(EmbeddingError, match="sample_rate_hz"):
        mock_enc.preprocess(np.ones((1, 1, 8), dtype=np.float32), 0, ("Fp1",))

    # SAMAV_COLAB_CACHE_RO/<dataset> fallback when processed/<dataset> is absent.
    ro_root = tmp_path / "ro_fallback"
    direct_ds = ro_root / "deap"
    shutil.copytree(
        synthetic_deap_processed_env / "synthetic" / "processed" / "deap",
        direct_ds,
    )
    monkeypatch.setenv("SAMAV_COLAB_CACHE_RO", str(ro_root))
    cfg = _load_cfg(tmp_path, encoder="mock")
    assert cfg.dataset is not None
    resolved = resolve_processed_dir(data_dir=tmp_path, dataset_cfg=cfg.dataset, synthetic=False)
    assert resolved == direct_ds.resolve()


class _StubTrackingBackend:
    """In-memory TrackingBackend stub for offline MLflow lineage verification."""

    def __init__(self) -> None:
        self.experiment: str | None = None
        self.run_name: str | None = None
        self.status: str = "RUNNING"
        self.metrics: dict[str, float] = {}
        self.params: dict[str, str] = {}
        self.tags: dict[str, str] = {}
        self.artifacts: list[tuple[Path, str | None]] = []

    def get_or_create_experiment(self, experiment_name: str) -> str:
        self.experiment = experiment_name
        return "exp-stub-1"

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
        return "stub-run-12345678"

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
            experiment_id="exp-stub-1",
            status=self.status,
            tags=dict(self.tags),
            params=dict(self.params),
            metrics=dict(self.metrics),
            artifact_paths=tuple(str(p) for p, _ in self.artifacts),
        )


def test_local_mlflow_tracking_and_input_guardrails(
    synthetic_deap_processed_env: Path,
    tmp_path: Path,
) -> None:
    """Verify MLflow logs only audit JSON (no Parquet), backfills run_id, and rejects bad inputs."""
    cfg = _load_cfg(synthetic_deap_processed_env, encoder="mock")
    emb_dir = tmp_path / "mlflow_emb"
    stub = _StubTrackingBackend()

    report = run_eeg_embedding_pipeline(
        EegEmbeddingRequest(
            config=cfg,
            synthetic=True,
            skip_cloud=False,
            skip_dvc=True,
            data_dir=synthetic_deap_processed_env,
            embeddings_dir=emb_dir,
            repo_root=REPO_ROOT,
        ),
        tracking_backend=stub,
    )
    assert report.mlflow_run_id == "stub-run-12345678"
    assert stub.experiment == "samav-embeddings"
    assert stub.metrics["actual_windows"] == 640.0
    assert stub.metrics["actual_baselines"] == 160.0
    artifact_pairs = {(p.name, ap) for p, ap in stub.artifacts}
    assert artifact_pairs == {
        ("resolved_config.yaml", "config"),
        (EMBEDDING_AUDIT_FILENAME, "embeddings"),
    }
    assert all(not p.name.endswith(".parquet") for p, _ in stub.artifacts)
    persisted = json.loads((emb_dir / EMBEDDING_AUDIT_FILENAME).read_text(encoding="utf-8"))
    assert persisted["mlflow_run_id"] == "stub-run-12345678"

    # Path traversal signal_path is rejected.
    bad_proc = tmp_path / "bad_proc"
    shutil.copytree(
        synthetic_deap_processed_env / "synthetic" / "processed" / "deap",
        bad_proc,
    )
    man_tbl = pq.read_table(bad_proc / "manifest.parquet")
    bad_paths = ["../escape.npz"] * man_tbl.num_rows
    man_esc = man_tbl.set_column(
        man_tbl.schema.get_field_index("signal_path"),
        "signal_path",
        pa.array(bad_paths, type=pa.string()),
    )
    pq.write_table(man_esc, bad_proc / "manifest.parquet")
    with pytest.raises(EmbeddingError, match="escapes processed_dir"):
        run_eeg_embedding_pipeline(
            EegEmbeddingRequest(
                config=cfg,
                synthetic=True,
                skip_cloud=True,
                skip_dvc=True,
                processed_dir=bad_proc,
                embeddings_dir=tmp_path / "esc_emb",
                repo_root=REPO_ROOT,
            )
        )

    # NaN in canonical .npz EEG waveform is rejected immediately.
    nan_proc = tmp_path / "nan_proc"
    shutil.copytree(
        synthetic_deap_processed_env / "synthetic" / "processed" / "deap",
        nan_proc,
    )
    s01_npz = nan_proc / "signals" / "s01.npz"
    with np.load(s01_npz, allow_pickle=False) as arc:
        payload = {k: arc[k].copy() for k in arc.files}
    payload["signals"][0, 0, 0] = np.nan
    np.savez(s01_npz, **payload)
    with pytest.raises(EmbeddingError, match="NaN or Inf"):
        run_eeg_embedding_pipeline(
            EegEmbeddingRequest(
                config=cfg,
                synthetic=True,
                skip_cloud=True,
                skip_dvc=True,
                processed_dir=nan_proc,
                embeddings_dir=tmp_path / "nan_npz_emb",
                repo_root=REPO_ROOT,
            )
        )


class _FakeTensor:
    """Minimal torch-free tensor shim for testing pool_encoder_output() offline."""

    def __init__(self, array: NDArray[np.float32]) -> None:
        self._arr = np.asarray(array, dtype=np.float32)

    @property
    def ndim(self) -> int:
        return self._arr.ndim

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(int(d) for d in self._arr.shape)

    def float(self) -> "_FakeTensor":
        return self

    def mean(self, dim: int | tuple[int, ...]) -> "_FakeTensor":
        return _FakeTensor(np.mean(self._arr, axis=dim))

    def detach(self) -> "_FakeTensor":
        return self

    def cpu(self) -> "_FakeTensor":
        return self

    def numpy(self) -> NDArray[np.float32]:
        return self._arr

    def __getitem__(self, item: Any) -> "_FakeTensor":
        return _FakeTensor(self._arr[item])


def test_pool_encoder_output_safetensors_hf_token_and_positions_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify patch-axis masking, dict key preference, safetensors check, HF_TOKEN, and coords."""
    import sys
    import types

    from samav.embeddings._adapter_utils import (
        load_safetensors_backbone,
        pool_encoder_output,
        validate_hf_token_if_required,
    )
    from samav.embeddings.eeg_reve import _load_positions_json

    # Dict prefers "features" over pre-pooled "embedding" so valid_patches masking runs.
    feat_3d = np.zeros((2, 4, 3), dtype=np.float32)
    feat_3d[:, :2, :] = 2.0
    feat_3d[:, 2:, :] = 100.0
    pooled_dict = pool_encoder_output(
        {
            "embedding": _FakeTensor(np.full((2, 3), 99.0, dtype=np.float32)),
            "features": _FakeTensor(feat_3d),
        },
        valid_patches=2,
        expected_dim=3,
        encoder_name="luna",
    )
    assert np.allclose(pooled_dict, 2.0)

    # 4D explicit patch_axis_4d=1 (LUNA: B, P, Q, D) vs patch_axis_4d=2 (REVE: B, C, P, D).
    luna_4d = np.zeros((1, 4, 2, 3), dtype=np.float32)
    luna_4d[:, :2, :, :] = 5.0
    luna_4d[:, 2:, :, :] = 50.0
    assert np.allclose(
        pool_encoder_output(
            _FakeTensor(luna_4d),
            valid_patches=2,
            expected_dim=3,
            encoder_name="luna",
            patch_axis_4d=1,
        ),
        5.0,
    )
    reve_4d = np.zeros((1, 2, 4, 3), dtype=np.float32)
    reve_4d[:, :, :2, :] = 7.0
    reve_4d[:, :, 2:, :] = 70.0
    assert np.allclose(
        pool_encoder_output(
            _FakeTensor(reve_4d),
            valid_patches=2,
            expected_dim=3,
            encoder_name="reve",
            patch_axis_4d=2,
        ),
        7.0,
    )

    with pytest.raises(EmbeddingError, match="patch_axis_4d unspecified"):
        pool_encoder_output(
            _FakeTensor(luna_4d),
            valid_patches=2,
            expected_dim=3,
            encoder_name="luna",
        )
    with pytest.raises(EmbeddingError, match="out of bounds"):
        pool_encoder_output(
            _FakeTensor(feat_3d),
            valid_patches=9,
            expected_dim=3,
            encoder_name="luna",
        )
    with pytest.raises(EmbeddingError, match="embedding dim"):
        pool_encoder_output(_FakeTensor(feat_3d), valid_patches=2, expected_dim=9, encoder_name="x")
    bad_nan = feat_3d.copy()
    bad_nan[0, 0, 0] = np.nan
    with pytest.raises(EmbeddingError, match="non-finite"):
        pool_encoder_output(_FakeTensor(bad_nan), valid_patches=2, expected_dim=3, encoder_name="x")

    # load_safetensors_backbone allows head prefixes and rejects backbone mismatches.
    fake_st = types.ModuleType("safetensors")
    fake_st_torch = types.SimpleNamespace(
        load_file=lambda path, device="cpu": {"backbone.w": 1},
    )
    monkeypatch.setitem(sys.modules, "safetensors", fake_st)
    monkeypatch.setitem(sys.modules, "safetensors.torch", fake_st_torch)

    class _FakeModel:
        def __init__(self, missing: list[str], unexpected: list[str]) -> None:
            self._res = types.SimpleNamespace(missing_keys=missing, unexpected_keys=unexpected)

        def load_state_dict(self, sd: Any, strict: bool = False) -> Any:
            del sd, strict
            return self._res

    load_safetensors_backbone(
        _FakeModel(["head.weight"], ["classifier.bias"]),
        "dummy.safetensors",
        encoder_name="luna",
    )
    with pytest.raises(EmbeddingError, match="backbone mismatch"):
        load_safetensors_backbone(
            _FakeModel(["encoder.layer0.weight"], []),
            "dummy.safetensors",
            encoder_name="luna",
        )

    # validate_hf_token_if_required checks missing / blank / present / optional.
    cfg_req = _load_cfg(
        tmp_path,
        encoder="reve",
        extra_overrides=("embeddings.requires_hf_token=true",),
    ).embeddings
    assert cfg_req is not None
    monkeypatch.delenv("HF_TOKEN", raising=False)
    with pytest.raises(EmbeddingError, match="HF_TOKEN"):
        validate_hf_token_if_required(cfg_req)
    monkeypatch.setenv("HF_TOKEN", "   ")
    with pytest.raises(EmbeddingError, match="HF_TOKEN"):
        validate_hf_token_if_required(cfg_req)
    monkeypatch.setenv("HF_TOKEN", "hf_ok_token")
    assert validate_hf_token_if_required(cfg_req) == "hf_ok_token"

    cfg_opt = _load_cfg(tmp_path, encoder="mock").embeddings
    assert cfg_opt is not None
    monkeypatch.delenv("HF_TOKEN", raising=False)
    assert validate_hf_token_if_required(cfg_opt) is None

    # _load_positions_json rejects bool, NaN/Inf, string, wrong length, and empty dict.
    for label, payload in (
        ("empty", {}),
        ("bool", {"Fp1": [True, 0.0, 0.0]}),
        ("string", {"Fp1": ["0.1", 0.0, 0.0]}),
        ("len", {"Fp1": [0.1, 0.2]}),
    ):
        p = tmp_path / f"pos_{label}.json"
        p.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(EmbeddingError, match=r"positions\.json"):
            _load_positions_json(str(p))
    p_nan = tmp_path / "pos_nan.json"
    p_nan.write_text('{"Fp1": [NaN, 0.0, 0.0]}', encoding="utf-8")
    with pytest.raises(EmbeddingError, match="non-finite"):
        _load_positions_json(str(p_nan))


def test_rework_provenance_staging_secrets_and_cli_guards(
    synthetic_deap_processed_env: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify remote provenance, staging overwrite protection, --secret, and CLI guards."""
    cfg_luna = _load_cfg(
        tmp_path,
        encoder="luna",
        extra_overrides=("compute.gdrive_cache_dir=/content/drive/MyDrive/samav_cache",),
    )
    assert cfg_luna.dataset is not None and cfg_luna.embeddings is not None

    # Remote synthetic fails fast locally without provisioning a GPU VM.
    with pytest.raises(EmbeddingError, match="Synthetic EEG embedding extraction"):
        build_remote_eeg_job_spec(
            cfg=cfg_luna,
            dataset_cfg=cfg_luna.dataset,
            emb_cfg=cfg_luna.embeddings,
            backend="colab",
            synthetic=True,
            force=False,
            skip_cloud=True,
            skip_dvc=True,
        )

    # Remote command propagates originating backend/profile provenance.
    spec_spot = build_remote_eeg_job_spec(
        cfg=cfg_luna,
        dataset_cfg=cfg_luna.dataset,
        emb_cfg=cfg_luna.embeddings,
        backend="aws_spot",
        synthetic=False,
        force=False,
        skip_cloud=False,
        skip_dvc=False,
    )
    assert "--reported-backend aws_spot" in spec_spot.command
    assert f"--reported-profile {spec_spot.profile.profile_name}" in spec_spot.command

    # Pipeline stamps reported_backend/reported_profile and logs emb_manifest_sha256 to MLflow.
    local_data_dir = tmp_path / "prov_data"
    shutil.copytree(
        synthetic_deap_processed_env / "synthetic" / "processed" / "deap",
        local_data_dir / "synthetic" / "processed" / "deap",
    )
    cfg_mock = _load_cfg(local_data_dir, encoder="mock")
    emb_dir = local_data_dir / "synthetic" / "embeddings" / "deap" / "eeg" / "mock"
    stub = _StubTrackingBackend()
    report = run_eeg_embedding_pipeline(
        EegEmbeddingRequest(
            config=cfg_mock,
            synthetic=True,
            skip_cloud=False,
            skip_dvc=True,
            backend="local",
            reported_backend="aws_spot",
            reported_profile="aws_spot_l4",
            data_dir=local_data_dir,
            embeddings_dir=emb_dir,
            repo_root=REPO_ROOT,
            emit_run_bundle=True,
        ),
        tracking_backend=stub,
    )
    assert report.backend == "aws_spot"
    assert stub.tags["backend"] == "aws_spot"
    assert stub.params["emb_manifest_sha256"] == report.manifest_sha256
    bundle_files = list((local_data_dir / "compute" / "runs").rglob("run_bundle.json"))
    assert bundle_files
    bundle = RunBundle.model_validate_json(bundle_files[-1].read_text(encoding="utf-8"))
    assert bundle.backend == "aws_spot"
    assert bundle.profile_name == "aws_spot_l4"

    # Staging overwrite protection: failed verification does not clobber existing live cache.
    orig_win_bytes = (emb_dir / WINDOW_EMBEDDINGS_FILENAME).read_bytes()
    orig_base_bytes = (emb_dir / BASELINE_EMBEDDINGS_FILENAME).read_bytes()

    class _CollapsedMockEncoder(MockEEGEncoder):
        def encode_batch(
            self,
            preprocessed_batch: NDArray[np.float32],
            channel_names: tuple[str, ...],
        ) -> NDArray[np.float32]:
            del channel_names
            return np.zeros((preprocessed_batch.shape[0], self._cfg.embedding_dim), np.float32)

    assert cfg_mock.embeddings is not None
    with pytest.raises(EmbeddingError, match="verification failed"):
        run_eeg_embedding_pipeline(
            EegEmbeddingRequest(
                config=cfg_mock,
                synthetic=True,
                force=True,
                skip_cloud=True,
                skip_dvc=True,
                data_dir=local_data_dir,
                embeddings_dir=emb_dir,
                repo_root=REPO_ROOT,
            ),
            encoder=_CollapsedMockEncoder(cfg_mock.embeddings),
        )
    assert (emb_dir / WINDOW_EMBEDDINGS_FILENAME).read_bytes() == orig_win_bytes
    assert (emb_dir / BASELINE_EMBEDDINGS_FILENAME).read_bytes() == orig_base_bytes

    # Unsafe subject_id rejected in shard_paths().
    with pytest.raises(EmbeddingError, match="Invalid subject_id"):
        shard_paths(tmp_path, "../evil")

    # Invalid --bundle-dvc-target fails cleanly with exit code 1.
    bad_dvc = _RUNNER.invoke(
        app,
        [
            "embed",
            "eeg",
            "deap",
            "--encoder",
            "mock",
            "--synthetic",
            "--backend",
            "local",
            "--skip-cloud",
            "--skip-dvc",
            "--data-dir",
            str(synthetic_deap_processed_env),
            "--bundle-dvc-target",
            "../escape",
        ],
    )
    assert bad_dvc.exit_code == 1
    assert "Invalid --bundle-dvc-target" in bad_dvc.output

    # Local --dry-run fails with exit code 1 when manifest.parquet is missing.
    missing_proc = tmp_path / "no_manifest_here"
    res_miss_dry = _RUNNER.invoke(
        app,
        [
            "embed",
            "eeg",
            "deap",
            "--encoder",
            "mock",
            "--synthetic",
            "--backend",
            "local",
            "--dry-run",
            "--data-dir",
            str(synthetic_deap_processed_env),
            "--processed-dir",
            str(missing_proc),
        ],
    )
    assert res_miss_dry.exit_code == 1
    assert "manifest.parquet not found" in res_miss_dry.output

    # AwsSpotBackend renders secrets: block and fails fast if passthrough env var is missing.
    cfg_gated = _load_cfg(
        tmp_path,
        encoder="reve",
        extra_overrides=("embeddings.requires_hf_token=true",),
    )
    assert cfg_gated.dataset is not None and cfg_gated.embeddings is not None
    spec_gated = build_remote_eeg_job_spec(
        cfg=cfg_gated,
        dataset_cfg=cfg_gated.dataset,
        emb_cfg=cfg_gated.embeddings,
        backend="aws_spot",
        synthetic=False,
        force=False,
        skip_cloud=False,
        skip_dvc=False,
    )
    monkeypatch.delenv("HF_TOKEN", raising=False)
    spot_backend = get_compute_backend(
        cfg_gated,
        profile=spec_gated.profile,
        repo_root=REPO_ROOT,
        data_dir=tmp_path,
    )
    dry_res = spot_backend.submit(spec_gated, dry_run=True)
    from samav.errors import ComputeError

    assert "secrets:" in dry_res.rendered_spec
    assert "HF_TOKEN: null" in dry_res.rendered_spec
    with pytest.raises(ComputeError, match="HF_TOKEN"):
        spot_backend.submit(spec_gated, dry_run=False)

    # compute_encoder_config_hash is deterministic and sensitive to field edits.
    h1 = compute_encoder_config_hash(cfg_mock.embeddings)
    h2 = compute_encoder_config_hash(cfg_mock.embeddings)
    h3 = compute_encoder_config_hash(
        cfg_mock.embeddings.model_copy(update={"channel_norm": "none"})
    )
    assert h1 == h2
    assert h1 != h3
