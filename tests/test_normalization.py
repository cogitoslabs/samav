"""Offline unit & integration tests for P1-S10 baseline normalization engine & CLI."""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml
from pydantic import ValidationError
from typer.testing import CliRunner

from samav.cli.main import app
from samav.compute.runtime import atomic_write_json
from samav.config.loader import ConfigLoadRequest, load_config, resolve_default_config_dir
from samav.config.schema import (
    ModalityNormalizationConfig,
    NormalizationConfig,
    SamavConfig,
    SplitProtocol,
)
from samav.embeddings.base import (
    BASELINE_EMBEDDINGS_FILENAME,
    EMBEDDING_AUDIT_FILENAME,
    WINDOW_EMBEDDINGS_FILENAME,
    EmbeddingAuditReport,
    compute_encoder_config_hash,
)
from samav.errors import NormalizationError
from samav.normalization.centroid import center_window_embeddings, compute_subject_centroids
from samav.normalization.fold_scaler import (
    apply_fold_zscore,
    compute_fold_stats,
    extract_fold_zscore_params,
)
from samav.normalization.pipeline import (
    NormalizationPipelineRequest,
    plan_normalization_dry_run,
    run_normalization_pipeline,
)
from samav.normalization.schemas import (
    CENTERED_EMITTED_ARTIFACTS,
    FOLD_STATS_FILENAME,
    NORMALIZATION_AUDIT_FILENAME,
    SUBJECT_CENTROIDS_FILENAME,
    UNCENTERED_EMITTED_ARTIFACTS,
    WINDOW_EMBEDDINGS_CENTERED_FILENAME,
    SubjectSuppressionMetrics,
)
from samav.normalization.verifier import verify_normalization
from samav.tracking.mlflow_client import MAX_RUN_PARAMS, TrackedRunRecord, _flatten_mapping

_RUNNER = CliRunner()
_WorkspaceFactory = Callable[..., tuple[SamavConfig, Path, Path, Path, Path, Path]]


class _StubTrackingBackend:
    """In-memory TrackingBackend for offline MLflow lineage tests."""

    def __init__(self) -> None:
        self.experiments: dict[str, str] = {}
        self.runs: dict[str, dict[str, Any]] = {}
        self.artifacts: list[tuple[str, Path, str | None]] = []

    def get_or_create_experiment(self, experiment_name: str) -> str:
        return self.experiments.setdefault(experiment_name, f"exp-{len(self.experiments) + 1}")

    def start_run(
        self,
        experiment_id: str,
        *,
        run_name: str | None,
        tags: Mapping[str, str],
    ) -> str:
        run_id = f"run-{len(self.runs) + 1}"
        self.runs[run_id] = {
            "experiment_id": experiment_id,
            "run_name": run_name,
            "tags": dict(tags),
            "params": {},
            "metrics": {},
            "status": "RUNNING",
        }
        return run_id

    def log_params(self, run_id: str, params: Mapping[str, str]) -> None:
        self.runs[run_id]["params"].update(params)

    def log_metric(
        self,
        run_id: str,
        key: str,
        value: float,
        *,
        step: int | None = None,
    ) -> None:
        del step
        self.runs[run_id]["metrics"][key] = float(value)

    def log_artifact(
        self,
        run_id: str,
        local_path: Path,
        *,
        artifact_path: str | None = None,
    ) -> None:
        self.artifacts.append((run_id, local_path, artifact_path))

    def set_terminated(self, run_id: str, status: Literal["FINISHED", "FAILED"]) -> None:
        self.runs[run_id]["status"] = status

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

    def get_run(self, run_id: str) -> TrackedRunRecord:
        rec = self.runs[run_id]
        art_paths = tuple(str(p) for rid, p, _ in self.artifacts if rid == run_id)
        return TrackedRunRecord(
            run_id=run_id,
            experiment_id=rec["experiment_id"],
            status=rec["status"],
            tags=rec["tags"],
            params=rec["params"],
            metrics=rec["metrics"],
            artifact_paths=art_paths,
        )


def test_normalization_config_invariants_and_param_budget() -> None:
    """Validate default NormalizationConfig, invalid invariants, and MAX_RUN_PARAMS headroom."""
    cfg = load_config(ConfigLoadRequest(config_dir=resolve_default_config_dir()))
    assert cfg.normalization is not None
    ncfg = cfg.normalization
    assert ncfg.eeg.apply_subject_baseline_centering is True
    assert ncfg.eeg.apply_fold_local_zscore is True
    assert ncfg.eeg.fold_calibration_subset == "all_train"
    assert ncfg.ppg.apply_subject_baseline_centering is False
    assert ncfg.ppg.fold_calibration_subset == "low_arousal_or_neutral_train"
    assert ncfg.eda.apply_subject_baseline_centering is False
    assert ncfg.eda.fold_calibration_subset == "low_arousal_or_neutral_train"

    flat = _flatten_mapping(cfg.model_dump(mode="json"))
    assert len(flat) + 5 <= MAX_RUN_PARAMS

    raw_yaml = (resolve_default_config_dir() / "normalization" / "default.yaml").read_text("utf-8")
    assert "oc.env" not in raw_yaml

    with pytest.raises(ValidationError):
        NormalizationConfig.model_validate(
            {**ncfg.model_dump(), "min_calibration_windows": 2, "min_train_windows_per_fold": 4}
        )
    with pytest.raises(ValidationError):
        NormalizationConfig.model_validate(
            {**ncfg.model_dump(), "synthetic_normalized_subdir": ncfg.normalized_subdir}
        )
    with pytest.raises(ValidationError):
        NormalizationConfig.model_validate(
            {**ncfg.model_dump(), "lock_timeout_seconds": 60, "stale_lock_ttl_seconds": 30}
        )
    with pytest.raises(ValidationError):
        ModalityNormalizationConfig.model_validate(
            {
                "apply_subject_baseline_centering": True,
                "apply_fold_local_zscore": True,
                "fold_calibration_subset": "invalid_subset",
            }
        )


def test_centroid_math_and_subject_guards(
    tmp_path: Path,
    norm_workspace_factory: _WorkspaceFactory,
) -> None:
    """Verify float64->float32 centroids, exact subject-set equality, and baseline count guard."""
    _, _, _, _, emb_dir, _ = norm_workspace_factory(tmp_path)
    win_tbl = pq.read_table(emb_dir / WINDOW_EMBEDDINGS_FILENAME)
    base_tbl = pq.read_table(emb_dir / BASELINE_EMBEDDINGS_FILENAME)

    centroids = compute_subject_centroids(
        base_tbl,
        embedding_dim=8,
        min_baselines_per_subject=1,
        expected_baselines_per_subject=4,
    )
    assert centroids.column("subject_id").to_pylist() == ["s01", "s02", "s03", "s04"]
    centered = center_window_embeddings(win_tbl, centroids, embedding_dim=8)
    assert centered.column("window_id").to_pylist() == win_tbl.column("window_id").to_pylist()

    with pytest.raises(NormalizationError, match="expected 5"):
        compute_subject_centroids(
            base_tbl,
            embedding_dim=8,
            min_baselines_per_subject=1,
            expected_baselines_per_subject=5,
        )

    filtered_win = win_tbl.filter(pa.compute.not_equal(win_tbl.column("subject_id"), "s04"))
    with pytest.raises(NormalizationError, match="subject-set mismatch"):
        center_window_embeddings(filtered_win, centroids, embedding_dim=8)

    filtered_cent = centroids.filter(pa.compute.not_equal(centroids.column("subject_id"), "s04"))
    with pytest.raises(NormalizationError, match="subject-set mismatch"):
        center_window_embeddings(win_tbl, filtered_cent, embedding_dim=8)


def test_fold_scaler_calm_fallback_and_apply_both_types(
    tmp_path: Path,
    norm_workspace_factory: _WorkspaceFactory,
) -> None:
    """Verify calm/neutral subset fallback and apply_fold_zscore on pa.Table and pd.DataFrame."""
    cfg, _, processed_dir, splits_dir, emb_dir, _ = norm_workspace_factory(
        tmp_path,
        n_subjects=6,
        n_trials=6,
        windows_per_trial=2,
        extra_overrides=("normalization.min_calibration_windows=40",),
    )
    assert cfg.splits is not None
    win_tbl = pq.read_table(emb_dir / WINDOW_EMBEDDINGS_FILENAME)
    manifest_tbl = pq.read_table(processed_dir / "manifest.parquet")
    split_tbls: dict[SplitProtocol, pa.Table] = {
        p: pq.read_table(splits_dir / f"{p}.parquet") for p in cfg.splits.protocols
    }

    fs_tbl, fallbacks, summaries = compute_fold_stats(
        target_embeddings=win_tbl,
        split_tables_by_protocol=split_tbls,
        manifest_table=manifest_tbl,
        embedding_dim=8,
        subset="low_arousal_or_neutral_train",
        min_calibration_windows=40,
        min_train_windows_per_fold=2,
        zscore_eps=1e-6,
    )
    assert len(fallbacks) == fs_tbl.num_rows
    assert all(s.used_fallback for s in summaries)

    fs_calm, fb_calm, _ = compute_fold_stats(
        target_embeddings=win_tbl,
        split_tables_by_protocol=split_tbls,
        manifest_table=manifest_tbl,
        embedding_dim=8,
        subset="low_arousal_or_neutral_train",
        min_calibration_windows=2,
        min_train_windows_per_fold=2,
        zscore_eps=1e-6,
    )
    assert not any(fb.protocol == "loso" and fb.fold_id == 0 for fb in fb_calm)
    assert all(fb.calm_window_count < 2 for fb in fb_calm)

    mean_v, std_v = extract_fold_zscore_params(fs_calm, "loso", 0, embedding_dim=8)
    assert mean_v.shape == (8,) and std_v.shape == (8,)
    with pytest.raises(NormalizationError):
        extract_fold_zscore_params(fs_calm, "loso", True, embedding_dim=8)

    loso0 = split_tbls["loso"]
    calm_wids = {
        int(w)
        for w, a, n in zip(
            manifest_tbl.column("window_id").to_pylist(),
            manifest_tbl.column("arousal_bin").to_pylist(),
            manifest_tbl.column("is_neutral_arousal").to_pylist(),
            strict=True,
        )
        if int(a) == 0 or bool(n)
    }
    train_calm_wids = {
        int(w)
        for f, w, r in zip(
            loso0.column("fold_id").to_pylist(),
            loso0.column("window_id").to_pylist(),
            loso0.column("role").to_pylist(),
            strict=True,
        )
        if int(f) == 0 and str(r) == "train" and int(w) in calm_wids
    }
    mask = pa.array([int(w) in train_calm_wids for w in win_tbl.column("window_id").to_pylist()])
    sub_tbl = win_tbl.filter(mask)
    z_tbl = apply_fold_zscore(sub_tbl, fs_calm, "loso", 0)
    assert isinstance(z_tbl, pa.Table)
    assert z_tbl.column_names == sub_tbl.column_names
    z_mat = np.column_stack([z_tbl.column(f"emb_{d}").to_numpy() for d in range(8)])
    assert float(np.max(np.abs(np.mean(z_mat, axis=0)))) <= 1e-5
    assert float(np.max(np.abs(np.std(z_mat, axis=0, ddof=0) - 1.0))) <= 1e-5

    sub_df = sub_tbl.to_pandas()
    z_df = apply_fold_zscore(sub_df, fs_calm.to_pandas(), "loso", 0)
    assert isinstance(z_df, pd.DataFrame)
    assert list(z_df.columns) == list(sub_df.columns)
    z_df_mat = z_df[[f"emb_{d}" for d in range(8)]].to_numpy()
    np.testing.assert_allclose(z_df_mat, z_mat, atol=1e-6)


def test_pipeline_eeg_isvr_suppression_idempotency_and_mlflow(
    tmp_path: Path,
    norm_workspace_factory: _WorkspaceFactory,
) -> None:
    """EEG pipeline achieves >90% ISVR drop, caches cleanly, logs MLflow, leaves zero locks."""
    cfg, data_dir, processed_dir, splits_dir, emb_dir, norm_dir = norm_workspace_factory(
        tmp_path,
        modality="eeg",
        encoder_name="mock",
        subject_offset_scale=12.0,
    )
    stub = _StubTrackingBackend()
    req = NormalizationPipelineRequest(
        config=cfg,
        dataset="deap",
        modality="eeg",
        encoder_name="mock",
        synthetic=True,
        skip_cloud=False,
        skip_dvc=True,
        data_dir=data_dir,
        processed_dir=processed_dir,
        splits_dir=splits_dir,
        embeddings_dir=emb_dir,
        normalized_dir=norm_dir,
    )
    rep = run_normalization_pipeline(req, tracking_backend=stub)
    assert rep.passed is True
    assert rep.cache_hit is False
    assert rep.centered_artifacts_emitted is True
    assert rep.emitted_artifacts == CENTERED_EMITTED_ARTIFACTS
    assert rep.suppression.isvr_reduction_pct > 90.0
    assert rep.mlflow_run_id == "run-1"
    assert sorted(p.name for p in norm_dir.iterdir()) == sorted(CENTERED_EMITTED_ARTIFACTS)

    rep2 = run_normalization_pipeline(req, tracking_backend=stub)
    assert rep2.cache_hit is True

    assert len(stub.artifacts) == 2
    assert any(art[2] == "normalization" for art in stub.artifacts)
    assert any(art[2] == "config" for art in stub.artifacts)
    assert "norm_manifest_sha256" in stub.runs["run-1"]["params"]
    assert stub.runs["run-1"]["tags"]["story_id"] == "P1-S10"


def test_pipeline_ppg_uncentered_stale_cleanup_and_mid_promotion_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    norm_workspace_factory: _WorkspaceFactory,
) -> None:
    """Toggling centering True->False unlinks stale files; mid-promotion failure drops audit."""
    cfg_on, data_dir, processed_dir, splits_dir, emb_dir, norm_dir = norm_workspace_factory(
        tmp_path,
        modality="ppg",
        encoder_name="mock",
        extra_overrides=("normalization.ppg.apply_subject_baseline_centering=true",),
    )
    rep_on = run_normalization_pipeline(
        NormalizationPipelineRequest(
            config=cfg_on,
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
    assert (norm_dir / WINDOW_EMBEDDINGS_CENTERED_FILENAME).is_file()
    assert (norm_dir / SUBJECT_CENTROIDS_FILENAME).is_file()
    assert rep_on.centered_artifacts_emitted is True

    assert cfg_on.normalization is not None
    cfg_off = cfg_on.model_copy(
        update={
            "normalization": cfg_on.normalization.model_copy(
                update={
                    "ppg": cfg_on.normalization.ppg.model_copy(
                        update={"apply_subject_baseline_centering": False}
                    )
                }
            )
        }
    )
    rep_off = run_normalization_pipeline(
        NormalizationPipelineRequest(
            config=cfg_off,
            dataset="deap",
            modality="ppg",
            encoder_name="mock",
            synthetic=True,
            force=True,
            skip_cloud=True,
            skip_dvc=True,
            data_dir=data_dir,
            processed_dir=processed_dir,
            splits_dir=splits_dir,
            embeddings_dir=emb_dir,
            normalized_dir=norm_dir,
        )
    )
    assert rep_off.centered_artifacts_emitted is False
    assert rep_off.emitted_artifacts == UNCENTERED_EMITTED_ARTIFACTS
    assert not (norm_dir / WINDOW_EMBEDDINGS_CENTERED_FILENAME).exists()
    assert not (norm_dir / SUBJECT_CENTROIDS_FILENAME).exists()
    assert sorted(p.name for p in norm_dir.iterdir()) == sorted(UNCENTERED_EMITTED_ARTIFACTS)

    real_replace = os.replace

    def _failing_replace(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        if Path(dst).name == FOLD_STATS_FILENAME:
            msg = "Simulated crash during atomic promotion"
            raise OSError(msg)
        real_replace(src, dst)

    monkeypatch.setattr("samav.normalization.pipeline.os.replace", _failing_replace)
    with pytest.raises(OSError, match="Simulated crash"):
        run_normalization_pipeline(
            NormalizationPipelineRequest(
                config=cfg_off,
                dataset="deap",
                modality="ppg",
                encoder_name="mock",
                synthetic=True,
                force=True,
                skip_cloud=True,
                skip_dvc=True,
                data_dir=data_dir,
                processed_dir=processed_dir,
                splits_dir=splits_dir,
                embeddings_dir=emb_dir,
                normalized_dir=norm_dir,
            )
        )
    assert not (norm_dir / NORMALIZATION_AUDIT_FILENAME).exists()
    assert not list(norm_dir.glob(".staging_*"))
    assert not (norm_dir / ".norm.lock").exists()

    assert cfg_off.dataset is not None and cfg_off.splits is not None
    assert cfg_off.normalization is not None
    res = verify_normalization(
        normalized_dir=norm_dir,
        processed_dir=processed_dir,
        splits_dir=splits_dir,
        embeddings_dir=emb_dir,
        dataset_cfg=cfg_off.dataset,
        splits_cfg=cfg_off.splits,
        norm_cfg=cfg_off.normalization,
        embeddings_cfg=cfg_off.embeddings,
        modality="ppg",
        encoder_name="mock",
        is_synthetic=True,
    )
    assert res.passed is False
    assert res.audit_report is None
    assert "not normalized" in res.errors[0].lower()


def test_constant_train_varying_test_emits_clamp_warning(
    tmp_path: Path,
    norm_workspace_factory: _WorkspaceFactory,
) -> None:
    """Constant-train / varying-test dim stays finite and emits max_abs_zscore_output warning."""
    cfg, data_dir, processed_dir, splits_dir, emb_dir, norm_dir = norm_workspace_factory(
        tmp_path,
        modality="eeg",
        encoder_name="mock",
        n_subjects=4,
        n_trials=4,
        windows_per_trial=2,
        constant_dim=0,
        constant_dim_test_spike=True,
    )
    rep = run_normalization_pipeline(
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
    assert rep.passed is True
    assert rep.nan_inf_count == 0
    assert any(s.clamped_dim_count >= 1 for s in rep.fold_scale_summaries)
    assert any("clamped_dim_count" in w for w in rep.warnings)


def test_dry_run_and_cli_run_verify_multi_and_guards(
    tmp_path: Path,
    norm_workspace_factory: _WorkspaceFactory,
) -> None:
    """Verify dry-run writes zero files, CLI runs/verifies both modalities, and rejects bad args."""
    cfg_eeg, data_dir, processed_dir, splits_dir, eeg_emb, eeg_norm = norm_workspace_factory(
        tmp_path,
        modality="eeg",
        encoder_name="mock",
        extra_overrides=("normalization.min_calibration_windows=2",),
    )
    ppg_emb = data_dir / "synthetic" / "embeddings" / "deap" / "ppg" / "mock"
    ppg_emb.mkdir(parents=True, exist_ok=True)
    for fname in (WINDOW_EMBEDDINGS_FILENAME, BASELINE_EMBEDDINGS_FILENAME):
        (ppg_emb / fname).write_bytes((eeg_emb / fname).read_bytes())
    cfg_ppg = load_config(
        ConfigLoadRequest(
            config_dir=resolve_default_config_dir(),
            overrides=(
                "dataset=deap",
                "embeddings=ppg_mock",
                "embeddings.embedding_dim=8",
            ),
        )
    )
    assert cfg_ppg.embeddings is not None
    orig_audit = EmbeddingAuditReport.model_validate_json(
        (eeg_emb / EMBEDDING_AUDIT_FILENAME).read_text("utf-8")
    )
    ppg_audit = orig_audit.model_copy(
        update={
            "modality": "ppg",
            "encoder_config_hash": compute_encoder_config_hash(cfg_ppg.embeddings),
            "target_sample_rate_hz": cfg_ppg.embeddings.target_sample_rate_hz,
        }
    )
    atomic_write_json(ppg_emb / EMBEDDING_AUDIT_FILENAME, ppg_audit)

    plan = plan_normalization_dry_run(
        NormalizationPipelineRequest(
            config=cfg_eeg,
            dataset="deap",
            modality="eeg",
            encoder_name="mock",
            synthetic=True,
            dry_run=True,
            data_dir=data_dir,
            processed_dir=processed_dir,
            splits_dir=splits_dir,
            embeddings_dir=eeg_emb,
            normalized_dir=eeg_norm,
        )
    )
    assert plan.emitted_artifacts == CENTERED_EMITTED_ARTIFACTS
    assert not eeg_norm.exists()

    bad_res = _RUNNER.invoke(
        app,
        [
            "norm",
            "run",
            "deap",
            "--modality",
            "all",
            "--embeddings-dir",
            str(eeg_emb),
            "--synthetic",
            "--skip-cloud",
            "--skip-dvc",
        ],
    )
    assert bad_res.exit_code == 1
    bad_ov = _RUNNER.invoke(
        app,
        [
            "norm",
            "run",
            "deap",
            "--modality",
            "all",
            "-o",
            "embeddings=eeg_mock",
            "--synthetic",
            "--skip-cloud",
            "--skip-dvc",
        ],
    )
    assert bad_ov.exit_code == 1

    run_res = _RUNNER.invoke(
        app,
        [
            "norm",
            "run",
            "deap",
            "--modality",
            "all",
            "--eeg-encoder",
            "mock",
            "--ppg-encoder",
            "mock",
            "--synthetic",
            "--skip-cloud",
            "--skip-dvc",
            "--data-dir",
            str(data_dir),
            "-o",
            "embeddings.embedding_dim=8",
            "-o",
            "splits.k_folds=3",
            "-o",
            "splits.loso_folds=3",
            "-o",
            "splits.lso_folds=3",
            "-o",
            "splits.bi_disjoint_folds=3",
            "-o",
            "splits.require_both_classes=false",
        ],
    )
    assert run_res.exit_code == 0, run_res.output

    ver_res = _RUNNER.invoke(
        app,
        [
            "norm",
            "verify",
            "deap",
            "--modality",
            "all",
            "--eeg-encoder",
            "mock",
            "--ppg-encoder",
            "mock",
            "--synthetic",
            "--skip-dvc",
            "--data-dir",
            str(data_dir),
            "--format",
            "json",
            "-o",
            "embeddings.embedding_dim=8",
            "-o",
            "splits.k_folds=3",
            "-o",
            "splits.loso_folds=3",
            "-o",
            "splits.lso_folds=3",
            "-o",
            "splits.bi_disjoint_folds=3",
            "-o",
            "splits.require_both_classes=false",
        ],
    )
    assert ver_res.exit_code == 0, ver_res.output
    parsed = json.loads(ver_res.stdout)
    assert parsed["passed"] is True
    assert set(parsed["results"]) == {"eeg", "ppg"}
    assert parsed["results"]["eeg"]["audit_report"]["centered_artifacts_emitted"] is True
    assert parsed["results"]["ppg"]["audit_report"]["centered_artifacts_emitted"] is False


def test_dvc_yaml_declares_leaf_normalize_deap_outputs() -> None:
    """Ensure dvc.yaml defines normalize_deap with leaf per-encoder outs."""
    repo_root = Path(__file__).resolve().parents[1]
    dvc_data = yaml.safe_load((repo_root / "dvc.yaml").read_text(encoding="utf-8"))
    stage = dvc_data["stages"]["normalize_deap"]
    assert stage["outs"] == [
        "data/normalized/deap/eeg/luna",
        "data/normalized/deap/ppg/normwear2",
    ]
    assert "configs/normalization/default.yaml" in stage["deps"]


def test_centroid_exact_math_min_baselines_and_duplicate_guard(
    tmp_path: Path,
    norm_workspace_factory: _WorkspaceFactory,
) -> None:
    """Verify exact float64->float32 centroid subtraction, min_baselines, and duplicate key."""
    _, _, _, _, emb_dir, _ = norm_workspace_factory(tmp_path)
    win_tbl = pq.read_table(emb_dir / WINDOW_EMBEDDINGS_FILENAME)
    base_tbl = pq.read_table(emb_dir / BASELINE_EMBEDDINGS_FILENAME)

    centroids = compute_subject_centroids(
        base_tbl,
        embedding_dim=8,
        min_baselines_per_subject=1,
    )
    centered = center_window_embeddings(win_tbl, centroids, embedding_dim=8)

    base_sids = base_tbl.column("subject_id").to_pylist()
    base_mat = np.column_stack([base_tbl.column(f"emb_{d}").to_numpy() for d in range(8)])
    s01_rows = [i for i, sid in enumerate(base_sids) if sid == "s01"]
    expected_s01 = np.mean(base_mat[s01_rows].astype(np.float64), axis=0).astype(np.float32)
    actual_s01 = np.asarray(
        [centroids.column(f"emb_{d}")[0].as_py() for d in range(8)], dtype=np.float32
    )
    np.testing.assert_array_equal(actual_s01, expected_s01)

    win_mat = np.column_stack([win_tbl.column(f"emb_{d}").to_numpy() for d in range(8)])
    expected_w0 = (win_mat[0].astype(np.float64) - expected_s01.astype(np.float64)).astype(
        np.float32
    )
    actual_w0 = np.asarray(
        [centered.column(f"emb_{d}")[0].as_py() for d in range(8)], dtype=np.float32
    )
    np.testing.assert_array_equal(actual_w0, expected_w0)

    with pytest.raises(NormalizationError, match="below min_baselines_per_subject"):
        compute_subject_centroids(base_tbl, embedding_dim=8, min_baselines_per_subject=5)

    dup_base = pa.concat_tables([base_tbl, base_tbl.slice(0, 1)])
    with pytest.raises(NormalizationError, match="duplicate"):
        compute_subject_centroids(dup_base, embedding_dim=8, min_baselines_per_subject=1)


def test_fold_scaler_all_train_audit_guard_valence_agnostic_and_negative_isvr(
    tmp_path: Path,
    norm_workspace_factory: _WorkspaceFactory,
) -> None:
    """Verify all_train, audit_* guard, calm predicate, negative ISVR, and error guards."""
    cfg, _, processed_dir, splits_dir, emb_dir, _ = norm_workspace_factory(
        tmp_path,
        n_subjects=6,
        n_trials=6,
        windows_per_trial=2,
        constant_dim=0,
    )
    assert cfg.splits is not None
    win_tbl = pq.read_table(emb_dir / WINDOW_EMBEDDINGS_FILENAME)
    manifest_tbl = pq.read_table(processed_dir / "manifest.parquet")
    split_tbls: dict[SplitProtocol, pa.Table] = {
        p: pq.read_table(splits_dir / f"{p}.parquet") for p in cfg.splits.protocols
    }

    # Flip one high-arousal window to is_neutral_arousal=True (must be included in calm set)
    neut_col = manifest_tbl.column("is_neutral_arousal").to_pylist()
    aro_col = manifest_tbl.column("arousal_bin").to_pylist()
    flipped_idx = next(i for i, a in enumerate(aro_col) if int(a) == 1)
    flipped_wid = int(manifest_tbl.column("window_id")[flipped_idx].as_py())
    neut_col[flipped_idx] = True
    mod_manifest = manifest_tbl.set_column(
        manifest_tbl.schema.get_field_index("is_neutral_arousal"),
        pa.field("is_neutral_arousal", pa.bool_(), nullable=False),
        pa.array(neut_col, type=pa.bool_()),
    )
    fs_base, _, _ = compute_fold_stats(
        target_embeddings=win_tbl,
        split_tables_by_protocol=split_tbls,
        manifest_table=manifest_tbl,
        embedding_dim=8,
        subset="low_arousal_or_neutral_train",
        min_calibration_windows=2,
        min_train_windows_per_fold=2,
        zscore_eps=1e-6,
    )
    fs_calm, fb_calm, _ = compute_fold_stats(
        target_embeddings=win_tbl,
        split_tables_by_protocol=split_tbls,
        manifest_table=mod_manifest,
        embedding_dim=8,
        subset="low_arousal_or_neutral_train",
        min_calibration_windows=2,
        min_train_windows_per_fold=2,
        zscore_eps=1e-6,
    )
    assert all(fb.calm_window_count < 2 for fb in fb_calm)
    loso_tbl = split_tbls["loso"]
    target_fold = next(
        int(f)
        for f, w, r in zip(
            loso_tbl.column("fold_id").to_pylist(),
            loso_tbl.column("window_id").to_pylist(),
            loso_tbl.column("role").to_pylist(),
            strict=True,
        )
        if str(r) == "train" and int(w) == flipped_wid
    )
    assert not any(fb.protocol == "loso" and fb.fold_id == target_fold for fb in fb_calm)

    def _find_n_train(fs_tbl: pa.Table, proto: str, fid: int) -> int:
        for p, f, n in zip(
            fs_tbl.column("protocol").to_pylist(),
            fs_tbl.column("fold_id").to_pylist(),
            fs_tbl.column("n_train_windows").to_pylist(),
            strict=True,
        ):
            if str(p) == proto and int(f) == fid:
                return int(n)
        raise AssertionError(f"Missing ({proto}, {fid}) in fold_stats")

    assert _find_n_train(fs_calm, "loso", target_fold) == (
        _find_n_train(fs_base, "loso", target_fold) + 1
    )

    first_proto: SplitProtocol = "loso"
    first_fold = target_fold

    # all_train mode uses all train windows and zero fallbacks
    fs_all, fb_all, _ = compute_fold_stats(
        target_embeddings=win_tbl,
        split_tables_by_protocol=split_tbls,
        manifest_table=mod_manifest,
        embedding_dim=8,
        subset="all_train",
        min_calibration_windows=40,
        min_train_windows_per_fold=2,
        zscore_eps=1e-6,
    )
    assert not fb_all
    assert float(fs_all.column("std_0")[0].as_py()) == pytest.approx(1e-6)

    # Constant dim transformed with zscore_eps stays finite across all rows (incl. val/test)
    z_all = apply_fold_zscore(win_tbl, fs_all, first_proto, first_fold)
    assert np.all(np.isfinite(z_all.column("emb_0").to_numpy()))

    # audit_* column forbidden guard
    audit_manifest = mod_manifest.append_column(
        "audit_is_concordant", pa.array([True] * mod_manifest.num_rows, type=pa.bool_())
    )
    with pytest.raises(NormalizationError, match="forbidden from reading audit column"):
        compute_fold_stats(
            target_embeddings=win_tbl,
            split_tables_by_protocol=split_tbls,
            manifest_table=audit_manifest,
            embedding_dim=8,
            subset="low_arousal_or_neutral_train",
            min_calibration_windows=2,
            min_train_windows_per_fold=2,
            zscore_eps=1e-6,
        )

    # Negative ISVR reduction is valid (unconstrained finite float)
    neg_metrics = SubjectSuppressionMetrics(
        isvr_before=0.2,
        isvr_after=0.35,
        isvr_reduction_pct=-75.0,
        centroid_dist_before=1.0,
        centroid_dist_after=1.4,
        fold_train_isvr_mean=0.25,
    )
    assert neg_metrics.isvr_reduction_pct == -75.0

    # extract_fold_zscore_params & apply_fold_zscore error guards
    with pytest.raises(NormalizationError, match="not found"):
        extract_fold_zscore_params(fs_all, "loso", 99, embedding_dim=8)
    with pytest.raises(NormalizationError, match="does not match expected"):
        extract_fold_zscore_params(fs_all, "loso", 0, embedding_dim=16)
    dup_fs = pa.concat_tables([fs_all, fs_all.slice(0, 1)])
    with pytest.raises(NormalizationError, match="Duplicate fold_stats"):
        extract_fold_zscore_params(dup_fs, "bi_disjoint", 0, embedding_dim=8)
    bad_std_fs = fs_all.set_column(
        fs_all.schema.get_field_index("std_0"),
        pa.field("std_0", pa.float32(), nullable=False),
        pa.array(np.zeros(fs_all.num_rows, dtype=np.float32), type=pa.float32()),
    )
    with pytest.raises(NormalizationError, match="Non-positive std"):
        extract_fold_zscore_params(bad_std_fs, "bi_disjoint", 0, embedding_dim=8)


def test_cli_dry_run_and_verify_text_output(
    tmp_path: Path,
    norm_workspace_factory: _WorkspaceFactory,
) -> None:
    """Verify CLI `samav norm run --dry-run` writes zero files and `verify --format text` works."""
    _, data_dir, _, _, _, norm_dir = norm_workspace_factory(
        tmp_path,
        modality="eeg",
        encoder_name="mock",
    )
    common_args = [
        "deap",
        "--modality",
        "eeg",
        "--eeg-encoder",
        "mock",
        "--synthetic",
        "--data-dir",
        str(data_dir),
        "-o",
        "embeddings.embedding_dim=8",
        "-o",
        "splits.k_folds=3",
        "-o",
        "splits.loso_folds=3",
        "-o",
        "splits.lso_folds=3",
        "-o",
        "splits.bi_disjoint_folds=3",
        "-o",
        "splits.require_both_classes=false",
    ]
    dry_res = _RUNNER.invoke(
        app,
        ["norm", "run", *common_args, "--dry-run", "--skip-cloud", "--skip-dvc"],
    )
    assert dry_res.exit_code == 0, dry_res.output
    assert "DRY RUN" in dry_res.output
    assert not norm_dir.exists()

    run_res = _RUNNER.invoke(app, ["norm", "run", *common_args, "--skip-cloud", "--skip-dvc"])
    assert run_res.exit_code == 0, run_res.output
    ver_res = _RUNNER.invoke(
        app, ["norm", "verify", *common_args, "--skip-dvc", "--format", "text"]
    )
    assert ver_res.exit_code == 0, ver_res.output
    assert "PASS" in ver_res.output


def test_rework_config_inf_dry_run_max_windows_and_dim_drift(
    tmp_path: Path,
    norm_workspace_factory: _WorkspaceFactory,
) -> None:
    """Verify B-3 (dry_run raises), B-4 (dim drift), B-6 (max_windows), and B-10 (inf)."""
    cfg, data_dir, processed_dir, splits_dir, emb_dir, norm_dir = norm_workspace_factory(
        tmp_path,
        modality="eeg",
        encoder_name="mock",
    )
    assert cfg.normalization is not None
    with pytest.raises(ValidationError):
        NormalizationConfig.model_validate(
            {**cfg.normalization.model_dump(), "max_abs_zscore_output": float("inf")}
        )

    with pytest.raises(NormalizationError, match="plan_normalization_dry_run"):
        run_normalization_pipeline(
            NormalizationPipelineRequest(
                config=cfg,
                dataset="deap",
                modality="eeg",
                encoder_name="mock",
                synthetic=True,
                dry_run=True,
                data_dir=data_dir,
                processed_dir=processed_dir,
                splits_dir=splits_dir,
                embeddings_dir=emb_dir,
                normalized_dir=norm_dir,
            )
        )

    tiny_max_cfg = cfg.model_copy(
        update={"normalization": cfg.normalization.model_copy(update={"max_windows": 4})}
    )
    with pytest.raises(NormalizationError, match="exceeds max_windows"):
        run_normalization_pipeline(
            NormalizationPipelineRequest(
                config=tiny_max_cfg,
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
    assert not list(norm_dir.iterdir())

    assert cfg.embeddings is not None
    bad_emb_cfg = cfg.embeddings.model_copy(update={"embedding_dim": 16})
    bad_dim_cfg = cfg.model_copy(update={"embeddings": bad_emb_cfg})
    emb_audit_path = emb_dir / EMBEDDING_AUDIT_FILENAME
    emb_audit = EmbeddingAuditReport.model_validate_json(emb_audit_path.read_text("utf-8"))
    emb_audit_path.write_text(
        emb_audit.model_copy(
            update={"encoder_config_hash": compute_encoder_config_hash(bad_emb_cfg)}
        ).model_dump_json(),
        encoding="utf-8",
    )
    with pytest.raises(NormalizationError, match="embedding_dim mismatch"):
        run_normalization_pipeline(
            NormalizationPipelineRequest(
                config=bad_dim_cfg,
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


def test_rework_direct_api_guards_and_cli_prefix_and_partial_promotion(
    tmp_path: Path,
    norm_workspace_factory: _WorkspaceFactory,
) -> None:
    """Verify B-7 direct-API guards and B-8 CLI override prefixes & partial promotion note."""
    from samav.normalization.centroid import build_subject_centroids_arrow_schema
    from samav.normalization.fold_scaler import (
        build_fold_stats_arrow_schema,
        select_fold_calibration_window_ids,
    )

    with pytest.raises(NormalizationError):
        build_subject_centroids_arrow_schema(True)
    with pytest.raises(NormalizationError):
        build_fold_stats_arrow_schema(True)
    with pytest.raises(NormalizationError):
        select_fold_calibration_window_ids(
            train_window_ids=[0, 1],
            calm_window_id_set=frozenset(),
            subset="all_train",
            min_calibration_windows=2,
            min_train_windows_per_fold=4,
            protocol="loso",
            fold_id=0,
        )

    cfg, data_dir, processed_dir, splits_dir, emb_dir, _ = norm_workspace_factory(
        tmp_path,
        modality="eeg",
        encoder_name="mock",
    )
    assert cfg.splits is not None
    win_tbl = pq.read_table(emb_dir / WINDOW_EMBEDDINGS_FILENAME)
    manifest_tbl = pq.read_table(processed_dir / "manifest.parquet")
    split_tbls: dict[SplitProtocol, pa.Table] = {
        p: pq.read_table(splits_dir / f"{p}.parquet") for p in cfg.splits.protocols
    }

    audit_manifest = manifest_tbl.append_column(
        "audit_is_concordant", pa.array([True] * manifest_tbl.num_rows, type=pa.bool_())
    )
    with pytest.raises(NormalizationError, match="forbidden from reading audit column"):
        compute_fold_stats(
            target_embeddings=win_tbl,
            split_tables_by_protocol=split_tbls,
            manifest_table=audit_manifest,
            embedding_dim=8,
            subset="all_train",
            min_calibration_windows=2,
            min_train_windows_per_fold=2,
            zscore_eps=1e-6,
        )

    bad_role_sp = split_tbls["loso"].set_column(
        split_tbls["loso"].schema.get_field_index("role"),
        pa.field("role", pa.string(), nullable=False),
        pa.array(["bogus"] * split_tbls["loso"].num_rows, type=pa.string()),
    )
    with pytest.raises(NormalizationError, match="Invalid split role"):
        compute_fold_stats(
            target_embeddings=win_tbl,
            split_tables_by_protocol={**split_tbls, "loso": bad_role_sp},
            manifest_table=manifest_tbl,
            embedding_dim=8,
            subset="all_train",
            min_calibration_windows=2,
            min_train_windows_per_fold=2,
            zscore_eps=1e-6,
        )

    first_train_row = next(
        i for i, r in enumerate(split_tbls["loso"].column("role").to_pylist()) if r == "train"
    )
    dup_sp = pa.concat_tables([split_tbls["loso"], split_tbls["loso"].slice(first_train_row, 1)])
    with pytest.raises(NormalizationError, match="duplicate train window_id"):
        compute_fold_stats(
            target_embeddings=win_tbl,
            split_tables_by_protocol={**split_tbls, "loso": dup_sp},
            manifest_table=manifest_tbl,
            embedding_dim=8,
            subset="all_train",
            min_calibration_windows=2,
            min_train_windows_per_fold=2,
            zscore_eps=1e-6,
        )

    fs_tbl, _, _ = compute_fold_stats(
        target_embeddings=win_tbl,
        split_tables_by_protocol=split_tbls,
        manifest_table=manifest_tbl,
        embedding_dim=8,
        subset="all_train",
        min_calibration_windows=2,
        min_train_windows_per_fold=2,
        zscore_eps=1e-6,
    )
    with pytest.raises(NormalizationError, match="not found"):
        extract_fold_zscore_params(
            fs_tbl.set_column(
                fs_tbl.schema.get_field_index("fold_id"),
                pa.field("fold_id", pa.float64(), nullable=False),
                pa.array([float(v) for v in fs_tbl.column("fold_id").to_pylist()]),
            ),
            "loso",
            0,
        )

    for bad_ov in ("~embeddings=eeg_mock", "++embeddings=eeg_mock", " embeddings =eeg_mock"):
        res_bad = _RUNNER.invoke(
            app,
            [
                "norm",
                "run",
                "deap",
                "--modality",
                "all",
                "-o",
                bad_ov,
                "--synthetic",
                "--skip-cloud",
                "--skip-dvc",
            ],
        )
        assert res_bad.exit_code == 1, f"Expected rejection for {bad_ov!r}"

    # eeg succeeds, ppg cache is absent -> CLI must report eeg/mock was already promoted
    res_partial = _RUNNER.invoke(
        app,
        [
            "norm",
            "run",
            "deap",
            "--modality",
            "all",
            "--eeg-encoder",
            "mock",
            "--ppg-encoder",
            "mock",
            "--synthetic",
            "--skip-cloud",
            "--skip-dvc",
            "--data-dir",
            str(data_dir),
            "-o",
            "embeddings.embedding_dim=8",
            "-o",
            "splits.k_folds=3",
            "-o",
            "splits.loso_folds=3",
            "-o",
            "splits.lso_folds=3",
            "-o",
            "splits.bi_disjoint_folds=3",
            "-o",
            "splits.require_both_classes=false",
        ],
    )
    assert res_partial.exit_code == 1
    assert "Already promoted target(s): eeg/mock" in res_partial.output
