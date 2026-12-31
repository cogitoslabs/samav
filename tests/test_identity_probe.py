"""Tests for P1-S16: pure-NumPy trial-disjoint L2-Ridge subject-identity linear probe audit."""

import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, get_args

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from samav.cli.main import app
from samav.config.loader import (
    ConfigLoadRequest,
    load_config,
    resolve_default_config_dir,
)
from samav.config.schema import SAFE_IDENTIFIER_PATTERN, IdentityProbeStage, Modality, SplitProtocol
from samav.data.pipeline import (
    DeapPipelineRequest,
    DensPipelineRequest,
    run_deap_pipeline,
    run_dens_pipeline,
)
from samav.embeddings.eda_pipeline import EdaEmbeddingRequest, run_eda_embedding_pipeline
from samav.embeddings.eeg_pipeline import EegEmbeddingRequest, run_eeg_embedding_pipeline
from samav.embeddings.ppg_pipeline import PpgEmbeddingRequest, run_ppg_embedding_pipeline
from samav.errors import EvaluationError
from samav.eval._identity_probe_verifier import (
    compute_all_probe_rows as _compute_all_probe_rows,
)
from samav.eval._transfer_io import compute_transfer_config_hash
from samav.eval.identity_probe import (
    PER_SUBJECT_RECALL_ARROW_SCHEMA,
    PROBE_METRICS_ARROW_SCHEMA,
    IdentityProbePaths,
    IdentityProbeRequest,
    LoadedIdentityProbeInputs,
    _build_identity_probe_mlflow_metrics,
    _evaluate_gating_rollup,
    _extract_embedding_matrix,
    _log_identity_probe_to_mlflow,
    build_trial_disjoint_folds,
    compute_probe_config_hash,
    plan_identity_probe_dry_run,
    resolve_identity_probe_paths,
    run_identity_probe_pipeline,
    run_ridge_linear_probe,
    verify_identity_probe,
    write_probe_metrics_parquet,
)
from samav.eval.schemas import (
    EVAL_PROTOCOLS,
    IDENTITY_PROBE_AUDIT_FILENAME,
    PER_SUBJECT_RECALL_FILENAME,
    PROBE_METRICS_FILENAME,
    PROBE_STAGE_ORDER,
    IdentityProbeAuditReport,
    IdentityProbeMetricRow,
    IdentityProbeModalityProvenance,
    PerSubjectRecallRow,
)
from samav.eval.verifier import compute_eval_config_hash
from samav.normalization.pipeline import NormalizationPipelineRequest, run_normalization_pipeline
from samav.splits.pipeline import SplitsPipelineRequest, run_splits_pipeline
from samav.teacher.pipeline import TeacherPipelineRequest, run_teacher_pipeline
from samav.tracking.mlflow_client import MAX_RUN_PARAMS, TrackedRunRecord

_RUNNER = CliRunner()
_SAFE_ID_RE = re.compile(SAFE_IDENTIFIER_PATTERN)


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


def _build_synthetic_deap_stack(data_dir: Path) -> Any:
    """Build complete hermetic synthetic DEAP stack (all 3 teacher modes + EDA)."""
    cfg_base = _load_cfg("dataset=deap", "eval=identity_probe")
    run_deap_pipeline(
        DeapPipelineRequest(
            config=cfg_base,
            synthetic=True,
            subjects=4,
            data_dir=data_dir,
            skip_cloud=True,
            skip_dvc=True,
        )
    )
    run_splits_pipeline(
        SplitsPipelineRequest(
            config=cfg_base,
            dataset="deap",
            synthetic=True,
            k_folds_override=4,
            data_dir=data_dir,
            skip_cloud=True,
            skip_dvc=True,
        )
    )
    eeg_cfg = _load_cfg("dataset=deap", "embeddings=eeg_mock")
    ppg_cfg = _load_cfg("dataset=deap", "embeddings=ppg_mock")
    eda_cfg = _load_cfg("dataset=deap", "embeddings=eda_mock")
    run_eeg_embedding_pipeline(
        EegEmbeddingRequest(
            config=eeg_cfg,
            synthetic=True,
            data_dir=data_dir,
            skip_cloud=True,
            skip_dvc=True,
        )
    )
    run_ppg_embedding_pipeline(
        PpgEmbeddingRequest(
            config=ppg_cfg,
            synthetic=True,
            data_dir=data_dir,
            skip_cloud=True,
            skip_dvc=True,
        )
    )
    run_eda_embedding_pipeline(
        EdaEmbeddingRequest(
            config=eda_cfg,
            synthetic=True,
            data_dir=data_dir,
            skip_cloud=True,
            skip_dvc=True,
        )
    )
    deap_norm_targets: tuple[tuple[Modality, Any], ...] = (
        ("eeg", eeg_cfg),
        ("ppg", ppg_cfg),
        ("eda", eda_cfg),
    )
    for mod, cfg_obj in deap_norm_targets:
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
    for preset in ("default", "eeg_only", "full_multimodal"):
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
                eda_encoder="mock",
                synthetic=True,
                data_dir=data_dir,
                skip_cloud=True,
                skip_dvc=True,
            )
        )
    return cfg_base


def _build_synthetic_dens_stack(data_dir: Path) -> Any:
    """Build complete hermetic synthetic 0-EDA DENS stack (multimodal + eeg_only)."""
    cfg_dens = _load_cfg("dataset=dens", "splits=dens", "eval=identity_probe")
    run_dens_pipeline(
        DensPipelineRequest(
            config=cfg_dens,
            synthetic=True,
            subjects=4,
            data_dir=data_dir,
            skip_cloud=True,
            skip_dvc=True,
        )
    )
    run_splits_pipeline(
        SplitsPipelineRequest(
            config=cfg_dens,
            dataset="dens",
            synthetic=True,
            k_folds_override=4,
            data_dir=data_dir,
            skip_cloud=True,
            skip_dvc=True,
        )
    )
    eeg_cfg = _load_cfg("dataset=dens", "splits=dens", "embeddings=eeg_mock")
    ppg_cfg = _load_cfg("dataset=dens", "splits=dens", "embeddings=ppg_mock")
    run_eeg_embedding_pipeline(
        EegEmbeddingRequest(
            config=eeg_cfg,
            synthetic=True,
            data_dir=data_dir,
            skip_cloud=True,
            skip_dvc=True,
        )
    )
    run_ppg_embedding_pipeline(
        PpgEmbeddingRequest(
            config=ppg_cfg,
            synthetic=True,
            data_dir=data_dir,
            skip_cloud=True,
            skip_dvc=True,
        )
    )
    dens_norm_targets: tuple[tuple[Modality, Any], ...] = (
        ("eeg", eeg_cfg),
        ("ppg", ppg_cfg),
    )
    for mod, cfg_obj in dens_norm_targets:
        run_normalization_pipeline(
            NormalizationPipelineRequest(
                config=cfg_obj,
                dataset="dens",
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
            "dataset=dens",
            "splits=dens",
            f"teacher={preset}",
            "teacher.latent_dim=16",
            "teacher.proj_dim=16",
            "teacher.max_epochs=3",
        )
        run_teacher_pipeline(
            TeacherPipelineRequest(
                config=t_cfg,
                dataset="dens",
                trainer="mock",
                eeg_encoder="mock",
                ppg_encoder="mock",
                synthetic=True,
                data_dir=data_dir,
                skip_cloud=True,
                skip_dvc=True,
            )
        )
    return cfg_dens


def test_config_bounds_param_budget_and_eval_hash_invariance() -> None:
    cfg = _load_cfg("dataset=deap", "eval=identity_probe")
    flat = _flatten_dict(cfg.model_dump(mode="json"))
    assert len(flat) <= MAX_RUN_PARAMS, (
        f"Flattened SamavConfig params {len(flat)} > {MAX_RUN_PARAMS}"
    )

    assert cfg.eval is not None
    h_default = compute_eval_config_hash(cfg.eval)
    t_folds: dict[SplitProtocol, tuple[int, int]] = {
        "loso": (0, 1),
        "lso": (0, 1),
        "bi_disjoint": (0, 1),
    }
    h_transfer_default = compute_transfer_config_hash(
        eval_cfg=cfg.eval,
        seed=cfg.seed,
        source_dataset="deap",
        target_dataset="dens",
        evaluated_modes=("multimodal", "eeg_only"),
        trainer="mock",
        source_folds_by_protocol=t_folds,
    )
    mutated = cfg.eval.model_copy(
        update={
            "probe_n_folds": 4,
            "probe_ridge_alpha": 25.0,
            "probe_require_below_cap": True,
            "probe_gating_protocols": ("lso", "loso"),
        }
    )
    assert compute_eval_config_hash(mutated) == h_default
    assert (
        compute_transfer_config_hash(
            eval_cfg=mutated,
            seed=cfg.seed,
            source_dataset="deap",
            target_dataset="dens",
            evaluated_modes=("multimodal", "eeg_only"),
            trainer="mock",
            source_folds_by_protocol=t_folds,
        )
        == h_transfer_default
    )
    assert compute_probe_config_hash(
        eval_cfg=mutated,
        seed=cfg.seed,
        dataset="deap",
        evaluated_modes=("multimodal",),
        trainer="mock",
    ) != compute_probe_config_hash(
        eval_cfg=cfg.eval,
        seed=cfg.seed,
        dataset="deap",
        evaluated_modes=("multimodal",),
        trainer="mock",
    )
    assert compute_probe_config_hash(
        eval_cfg=cfg.eval,
        seed=cfg.seed,
        dataset="deap",
        evaluated_modes=("multimodal",),
        trainer="mock",
    ) != compute_probe_config_hash(
        eval_cfg=cfg.eval,
        seed=cfg.seed,
        dataset="deap",
        evaluated_modes=("multimodal",),
        trainer="torch",
    )

    with pytest.raises(ValidationError):
        cfg.eval.model_validate({**cfg.eval.model_dump(), "probe_n_folds": 1})
    with pytest.raises(ValidationError):
        cfg.eval.model_validate({**cfg.eval.model_dump(), "probe_ridge_alpha": float("nan")})
    with pytest.raises(ValidationError):
        cfg.eval.model_validate({**cfg.eval.model_dump(), "probe_gating_protocols": []})
    with pytest.raises(ValidationError):
        cfg.eval.model_validate({**cfg.eval.model_dump(), "probe_gating_protocols": ["lso", "lso"]})
    with pytest.raises(ValidationError):
        cfg.eval.model_validate(
            {
                **cfg.eval.model_dump(),
                "probe_subdir": "eval/idprobe",
                "synthetic_probe_subdir": "eval/idprobe",
            }
        )


def test_schema_and_constant_parity() -> None:
    assert tuple(PROBE_METRICS_ARROW_SCHEMA.names) == tuple(
        IdentityProbeMetricRow.model_fields.keys()
    )
    assert all(not f.nullable for f in PROBE_METRICS_ARROW_SCHEMA)
    assert tuple(PER_SUBJECT_RECALL_ARROW_SCHEMA.names) == tuple(
        PerSubjectRecallRow.model_fields.keys()
    )
    assert all(not f.nullable for f in PER_SUBJECT_RECALL_ARROW_SCHEMA)
    assert set(PROBE_STAGE_ORDER.keys()) == set(get_args(IdentityProbeStage))

    # Perfect recall row enforces 'none' / 0; imperfect enforces non-'none'.
    ok_perf = PerSubjectRecallRow(
        protocol="lso",
        stage="raw",
        representation="raw_eeg",
        checkpoint_type="none",
        subject_id="s01",
        n_trials=2,
        n_windows=4,
        n_correct=4,
        recall=1.0,
        top_confused_subject_id="none",
        top_confused_count=0,
    )
    assert ok_perf.top_confused_subject_id == "none"
    with pytest.raises(ValidationError):
        PerSubjectRecallRow(
            protocol="lso",
            stage="raw",
            representation="raw_eeg",
            checkpoint_type="none",
            subject_id="s01",
            n_trials=2,
            n_windows=4,
            n_correct=4,
            recall=1.0,
            top_confused_subject_id="s02",
            top_confused_count=1,
        )


def test_trial_disjoint_folds_skip_low_trial_and_zero_leakage() -> None:
    # s01 has 1 trial (skipped), s02..s04 have 2..5 trials.
    wids: list[int] = []
    subjs: list[str] = []
    trials: list[int] = []
    wid = 0
    for sid, n_t in (("s01", 1), ("s02", 2), ("s03", 3), ("s04", 5)):
        for t in range(n_t):
            for _ in range(2):
                wids.append(wid)
                subjs.append(sid)
                trials.append(t)
                wid += 1

    plan1 = build_trial_disjoint_folds(
        window_ids=np.asarray(wids, dtype=np.int64),
        subject_ids=tuple(subjs),
        trial_idxs=np.asarray(trials, dtype=np.int64),
        protocol="lso",
        probe_n_folds=5,
        seed=42,
    )
    plan2 = build_trial_disjoint_folds(
        window_ids=np.asarray(wids, dtype=np.int64),
        subject_ids=tuple(subjs),
        trial_idxs=np.asarray(trials, dtype=np.int64),
        protocol="lso",
        probe_n_folds=5,
        seed=42,
    )
    assert plan1.skipped_low_trial_subjects == ("s01",)
    assert plan1.eligible_subjects == ("s02", "s03", "s04")
    assert plan1.effective_n_folds == 5
    assert np.array_equal(plan1.window_folds, plan2.window_folds)

    for k in range(plan1.effective_n_folds):
        te = plan1.window_folds == k
        tr = ~te
        te_pairs = {(plan1.subject_ids[i], int(plan1.trial_idxs[i])) for i in np.flatnonzero(te)}
        tr_pairs = {(plan1.subject_ids[i], int(plan1.trial_idxs[i])) for i in np.flatnonzero(tr)}
        assert te_pairs.isdisjoint(tr_pairs)

    # Fewer than 2 eligible subjects fails fast.
    with pytest.raises(EvaluationError, match="eligible subjects"):
        build_trial_disjoint_folds(
            window_ids=np.asarray([0, 1, 2, 3], dtype=np.int64),
            subject_ids=("s01", "s01", "s02", "s02"),
            trial_idxs=np.asarray([0, 1, 0, 0], dtype=np.int64),
            protocol="bi_disjoint",
            probe_n_folds=5,
            seed=42,
        )

    # Seeded fold offset spreads 2-trial subjects across all K folds instead of clustering in 0..1.
    bal_wids: list[int] = []
    bal_subjs: list[str] = []
    bal_trials: list[int] = []
    wid_ctr = 0
    for idx in range(20):
        sid = f"s{idx:02d}"
        for t in range(2):
            bal_wids.append(wid_ctr)
            bal_subjs.append(sid)
            bal_trials.append(t)
            wid_ctr += 1
    # One 5-trial anchor subject sets effective_n_folds = 5.
    for t in range(5):
        bal_wids.append(wid_ctr)
        bal_subjs.append("s_anchor")
        bal_trials.append(t)
        wid_ctr += 1
    bal_plan = build_trial_disjoint_folds(
        window_ids=np.asarray(bal_wids, dtype=np.int64),
        subject_ids=tuple(bal_subjs),
        trial_idxs=np.asarray(bal_trials, dtype=np.int64),
        protocol="lso",
        probe_n_folds=5,
        seed=42,
    )
    assert bal_plan.effective_n_folds == 5
    two_trial_folds = [
        int(bal_plan.window_folds[i])
        for i, sid in enumerate(bal_plan.subject_ids)
        if sid != "s_anchor"
    ]
    assert set(two_trial_folds) == {0, 1, 2, 3, 4}


def test_ridge_probe_separable_constant_and_unequal_priors() -> None:
    rng = np.random.default_rng(7)
    # Separable 3-class data + constant column.
    wids: list[int] = []
    subjs: list[str] = []
    trials: list[int] = []
    rows: list[np.ndarray] = []
    wid = 0
    for c, sid in enumerate(("s01", "s02", "s03")):
        for t in range(4):
            for _ in range(3):
                vec = np.zeros(5, dtype=np.float64)
                vec[c] = 10.0
                vec[:4] += rng.normal(0.0, 0.1, size=4)
                vec[4] = 3.14  # constant feature column
                wids.append(wid)
                subjs.append(sid)
                trials.append(t)
                rows.append(vec)
                wid += 1
    plan = build_trial_disjoint_folds(
        window_ids=np.asarray(wids, dtype=np.int64),
        subject_ids=tuple(subjs),
        trial_idxs=np.asarray(trials, dtype=np.int64),
        protocol="lso",
        probe_n_folds=4,
        seed=1,
    )
    out = run_ridge_linear_probe(
        x=np.vstack(rows), fold_plan=plan, ridge_alpha=1.0, zscore_eps=1e-6
    )
    assert out.balanced_acc == 1.0
    assert out.top1_acc == 1.0
    assert all(v == ("none", 0) for v in out.per_subject_top_confused.values())

    # Zero-noise identical features with unequal class counts -> unpenalized bias picks majority.
    u_wids = np.arange(12, dtype=np.int64)
    u_subjs = tuple(["s01"] * 9 + ["s02"] * 3)
    u_trials = np.asarray([0, 0, 0, 1, 1, 1, 2, 2, 2, 0, 1, 2], dtype=np.int64)
    u_plan = build_trial_disjoint_folds(
        window_ids=u_wids,
        subject_ids=u_subjs,
        trial_idxs=u_trials,
        protocol="lso",
        probe_n_folds=3,
        seed=1,
    )
    u_out = run_ridge_linear_probe(
        x=np.zeros((12, 4), dtype=np.float64),
        fold_plan=u_plan,
        ridge_alpha=10.0,
        zscore_eps=1e-6,
    )
    assert np.all(u_out.y_pred == 0)
    assert u_out.per_subject_recall["s01"] == 1.0
    assert u_out.per_subject_recall["s02"] == 0.0
    assert u_out.per_subject_top_confused["s02"] == ("s01", 3)


def test_cross_fold_ckpt_confound_truth_table(tmp_path: Path) -> None:
    """Verify confound flag and min/median fold diagnostics for all-1, mixed, and >=2 folds."""
    cfg = _load_cfg("dataset=deap", "eval=identity_probe")
    assert cfg.eval is not None
    # 4 subjects x 2 trials x 1 window = 8 windows.
    wids = np.arange(8, dtype=np.int64)
    subjs = tuple(f"s{i // 2:02d}" for i in range(8))
    trials = np.asarray([i % 2 for i in range(8)], dtype=np.int64)
    rng = np.random.default_rng(123)
    feat_map = {int(w): rng.normal(size=4).astype(np.float64) for w in wids.tolist()}
    fold_plans = {
        p: build_trial_disjoint_folds(
            window_ids=wids,
            subject_ids=subjs,
            trial_idxs=trials,
            protocol=p,
            probe_n_folds=2,
            seed=cfg.seed,
        )
        for p in EVAL_PROTOCOLS
    }
    digest = "a" * 64
    prov: dict[Modality, IdentityProbeModalityProvenance] = {
        "eeg": IdentityProbeModalityProvenance(
            modality="eeg",
            encoder_name="mock",
            embedding_dim=4,
            encoder_config_hash=digest,
            raw_window_embeddings_sha256=digest,
            embedding_audit_sha256=digest,
            centered_artifacts_emitted=False,
            centered_window_embeddings_sha256=None,
            normalization_audit_sha256=digest,
        )
    }
    paths = IdentityProbePaths(
        processed_dir=tmp_path,
        splits_dir=tmp_path,
        embeddings_root=tmp_path,
        normalized_root=tmp_path,
        teacher_root=tmp_path,
        probe_dir=tmp_path / "out",
    )
    # loso: all subjects 1-fold -> confound True (min=1, med=1.0).
    # bi_disjoint: mixed (s00 has 1 fold; s01,s02,s03 have 2 folds) -> True (min=1, med=2.0).
    # lso: all subjects 2 folds -> confound False (min=2, med=2.0), no gating warning.
    latent_features: dict[tuple[Any, Any, str], dict[int, np.ndarray]] = {}
    latent_fold_ids: dict[tuple[Any, Any, str], dict[int, int]] = {}
    for proto in EVAL_PROTOCOLS:
        for ckpt in ("vk", "final"):
            key = (proto, "multimodal", ckpt)
            latent_features[key] = feat_map
            if proto == "loso":
                latent_fold_ids[key] = {int(w): int(w) // 2 for w in wids.tolist()}
            elif proto == "bi_disjoint":
                latent_fold_ids[key] = {int(w): (0 if w < 2 else int(w) % 2) for w in wids.tolist()}
            else:
                latent_fold_ids[key] = {int(w): int(w) % 2 for w in wids.tolist()}

    inputs = LoadedIdentityProbeInputs(
        dataset="deap",
        is_synthetic=True,
        evaluated_modes=("multimodal",),
        gating_modes=("multimodal",),
        trainer="mock",
        paths=paths,
        manifest_sha256=digest,
        split_sha256_by_protocol={p: digest for p in EVAL_PROTOCOLS},
        teacher_audit_sha256_by_mode={"multimodal": digest},
        teacher_latents_sha256_by_mode={"multimodal": digest},
        modality_provenance=prov,
        fold_plans_by_protocol=fold_plans,
        raw_features_by_mod={"eeg": feat_map},
        centered_features_by_mod={},
        latent_features=latent_features,
        latent_fold_ids=latent_fold_ids,
        warnings=(),
    )
    m_rows, _, min_f, med_f, warns = _compute_all_probe_rows(inputs=inputs, eval_cfg=cfg.eval)
    assert min_f == {"loso": 1, "bi_disjoint": 1, "lso": 2}
    assert med_f == {"loso": 1.0, "bi_disjoint": 2.0, "lso": 2.0}
    confound_by_proto = {
        r.protocol: r.has_cross_fold_ckpt_confound for r in m_rows if r.stage == "teacher_latent"
    }
    assert confound_by_proto == {"loso": True, "bi_disjoint": True, "lso": False}
    assert not any("lso" in w for w in warns)

    # Gating on mixed bi_disjoint triggers confound warning.
    gating_bi = cfg.eval.model_copy(update={"probe_gating_protocols": ("bi_disjoint",)})
    _, _, _, _, bi_warns = _compute_all_probe_rows(inputs=inputs, eval_cfg=gating_bi)
    assert any("bi_disjoint" in w and "confound" in w.lower() for w in bi_warns)


def test_zero_gated_rows_guard() -> None:
    cfg = _load_cfg("dataset=deap", "eval=identity_probe")
    assert cfg.eval is not None
    with pytest.raises(EvaluationError, match="No Stage 3 identity probe rows matched gating"):
        _evaluate_gating_rollup(
            metric_rows=(),
            gating_modes=("multimodal",),
            eval_cfg=cfg.eval,
        )


def test_deap_end_to_end_cache_dry_run_tampering_cli_and_mlflow(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    cfg = _build_synthetic_deap_stack(data_dir)
    req = IdentityProbeRequest(
        config=cfg,
        dataset="deap",
        modes="all",
        expected_trainer="mock",
        synthetic=True,
        skip_cloud=True,
        skip_dvc=True,
        data_dir=data_dir,
    )
    paths = resolve_identity_probe_paths(
        config=cfg, dataset="deap", synthetic=True, data_dir=data_dir
    )

    # Dry run creates zero files.
    plan = plan_identity_probe_dry_run(req)
    assert plan.evaluated_modes == ("multimodal", "eeg_only", "full_multimodal")
    assert not paths.probe_dir.exists()

    # Full run + 4-gate verification.
    report = run_identity_probe_pipeline(req)
    assert report.passed is True
    assert report.cache_hit is False
    assert (paths.probe_dir / PROBE_METRICS_FILENAME).is_file()
    assert (paths.probe_dir / IDENTITY_PROBE_AUDIT_FILENAME).is_file()
    # Stage 2 emitted only for EEG (centered_artifacts_emitted=True), not PPG/EDA.
    m_table = pq.read_table(paths.probe_dir / PROBE_METRICS_FILENAME)
    reps = set(m_table.column("representation").to_pylist())
    assert "norm_eeg" in reps
    assert "norm_ppg" not in reps and "norm_eda" not in reps
    # Confound diagnostics populated for all 3 protocols.
    assert set(report.min_distinct_teacher_folds_by_protocol.keys()) == {
        "loso",
        "lso",
        "bi_disjoint",
    }

    # Cache hit & force bypass.
    cached = run_identity_probe_pipeline(req)
    assert cached.cache_hit is True
    forced = run_identity_probe_pipeline(
        IdentityProbeRequest(
            config=cfg,
            dataset="deap",
            modes="all",
            synthetic=True,
            force=True,
            skip_cloud=True,
            skip_dvc=True,
            data_dir=data_dir,
        )
    )
    assert forced.cache_hit is False

    # Read-only verification passes.
    ver = verify_identity_probe(req, check_dvc=False)
    assert ver.passed is True

    # MLflow metric keys all satisfy <=64-char SAFE_IDENTIFIER_PATTERN.
    metric_rows = tuple(IdentityProbeMetricRow.model_validate(r) for r in m_table.to_pylist())
    mlflow_metrics = _build_identity_probe_mlflow_metrics(report=report, metric_rows=metric_rows)
    for k in mlflow_metrics:
        assert len(k) <= 64 and _SAFE_ID_RE.fullmatch(k), f"Unsafe MLflow key: {k!r}"

    class _FakeTrackingBackend:
        def __init__(self) -> None:
            self.metrics: dict[str, float] = {}
            self.artifacts: list[tuple[Path, str | None]] = []

        def get_or_create_experiment(self, _experiment_name: str) -> str:
            return "exp-1"

        def start_run(
            self,
            _experiment_id: str,
            *,
            run_name: str | None,
            tags: Any,
        ) -> str:
            _ = (run_name, tags)
            return "fake-idp-run"

        def log_params(self, _run_id: str, _params: Any) -> None:
            return None

        def log_metric(
            self,
            _run_id: str,
            key: str,
            value: float,
            *,
            step: int | None = None,
        ) -> None:
            _ = step
            self.metrics[key] = value

        def log_artifact(
            self,
            _run_id: str,
            local_path: Path,
            *,
            artifact_path: str | None = None,
        ) -> None:
            self.artifacts.append((local_path, artifact_path))

        def set_terminated(self, _run_id: str, status: Any) -> None:
            _ = status

        def register_run_model_version(
            self,
            _model_name: str,
            _run_id: str,
            _artifact_subpath: str,
            *,
            tags: Mapping[str, str] | None = None,
            description: str | None = None,
        ) -> str:
            del tags, description
            return "1"

        def set_registered_model_alias(self, _model_name: str, _alias: str, _version: str) -> None:
            return None

        def get_run(self, run_id: str) -> TrackedRunRecord:
            return TrackedRunRecord(
                run_id=run_id,
                experiment_id="exp-1",
                status="FINISHED",
                tags={},
                params={},
                metrics=dict(self.metrics),
                artifact_paths=tuple(str(p) for p, _ in self.artifacts),
            )

    fake_backend = _FakeTrackingBackend()
    run_id = _log_identity_probe_to_mlflow(
        config=cfg,
        report=report,
        metric_rows=metric_rows,
        audit_path=paths.probe_dir / IDENTITY_PROBE_AUDIT_FILENAME,
        tracking_backend=fake_backend,
    )
    assert run_id == "fake-idp-run"
    assert "idp.overall_passed" in fake_backend.metrics
    assert any(ap == "identity_probe" for _, ap in fake_backend.artifacts)

    # Orphan file fails Gate 1 verification.
    orphan = paths.probe_dir / "unexpected.txt"
    orphan.write_text("oops", encoding="utf-8")
    ver_orphan = verify_identity_probe(req, check_dvc=False)
    assert ver_orphan.passed is False and any("orphan" in e.lower() for e in ver_orphan.errors)
    orphan.unlink()

    # Byte tampering in probe_metrics.parquet fails Gate 2.
    m_path = paths.probe_dir / PROBE_METRICS_FILENAME
    orig_bytes = m_path.read_bytes()
    m_path.write_bytes(orig_bytes + b"\x00")
    ver_tamper = verify_identity_probe(req, check_dvc=False)
    assert ver_tamper.passed is False
    m_path.write_bytes(orig_bytes)

    # Byte tampering in per_subject_recall.parquet fails Gate 2.
    r_path = paths.probe_dir / PER_SUBJECT_RECALL_FILENAME
    orig_r_bytes = r_path.read_bytes()
    r_path.write_bytes(orig_r_bytes + b"\x00")
    ver_r_tamper = verify_identity_probe(req, check_dvc=False)
    assert ver_r_tamper.passed is False
    r_path.write_bytes(orig_r_bytes)

    # Gate 4 catches silent metric drift even when audit SHA-256 is re-stamped.
    a_path = paths.probe_dir / IDENTITY_PROBE_AUDIT_FILENAME
    orig_a_text = a_path.read_text(encoding="utf-8")
    drifted_rows = list(metric_rows)
    first = drifted_rows[0]
    drifted_rows[0] = first.model_copy(
        update={"top1_acc": first.top1_acc - 0.1 if first.top1_acc >= 0.1 else first.top1_acc + 0.1}
    )
    write_probe_metrics_parquet(drifted_rows, m_path)
    from samav.splits.verifier import compute_file_sha256

    drifted_audit = IdentityProbeAuditReport.model_validate_json(orig_a_text).model_copy(
        update={"probe_metrics_sha256": compute_file_sha256(m_path)}
    )
    a_path.write_text(drifted_audit.model_dump_json(indent=2), encoding="utf-8")
    ver_g4 = verify_identity_probe(req, check_dvc=False)
    assert ver_g4.passed is False and any(
        "Recomputed top1_acc mismatch" in e for e in ver_g4.errors
    )
    m_path.write_bytes(orig_bytes)
    a_path.write_text(orig_a_text, encoding="utf-8")

    # is_synthetic mismatch in verify_identity_probe fails Gate 2.
    ver_synth = verify_identity_probe(
        IdentityProbeRequest(
            config=cfg,
            dataset="deap",
            modes="all",
            synthetic=False,
            skip_dvc=True,
            data_dir=data_dir,
            probe_dir=paths.probe_dir,
        ),
        check_dvc=False,
    )
    assert ver_synth.passed is False

    # B-1: Direct audit JSON metadata tampering (trainer, probe_ridge_alpha, skipped subjects).
    for field_name, bad_val in (
        ("trainer", "torch"),
        ("probe_ridge_alpha", 99.0),
        (
            "skipped_low_trial_subjects_by_protocol",
            {"loso": ("s99",), "lso": (), "bi_disjoint": ()},
        ),
    ):
        tampered_obj = IdentityProbeAuditReport.model_validate_json(orig_a_text).model_copy(
            update={field_name: bad_val}
        )
        a_path.write_text(tampered_obj.model_dump_json(indent=2), encoding="utf-8")
        ver_meta = verify_identity_probe(req, check_dvc=False)
        assert ver_meta.passed is False and any(field_name in e for e in ver_meta.errors), (
            f"Expected Gate 2 failure on tampered {field_name}, got {ver_meta.errors}"
        )
    a_path.write_text(orig_a_text, encoding="utf-8")

    # CLI smoke: text + json + verify + --fail-on-gate.
    res_json = _RUNNER.invoke(
        app,
        [
            "eval",
            "identity-probe",
            "deap",
            "--modes",
            "all",
            "--synthetic",
            "--skip-cloud",
            "--skip-dvc",
            "--data-dir",
            str(data_dir),
            "--format",
            "json",
        ],
    )
    assert res_json.exit_code == 0, res_json.output

    res_ver = _RUNNER.invoke(
        app,
        [
            "eval",
            "verify-identity-probe",
            "deap",
            "--modes",
            "all",
            "--synthetic",
            "--skip-dvc",
            "--data-dir",
            str(data_dir),
            "--format",
            "text",
        ],
    )
    assert res_ver.exit_code == 0, res_ver.output

    # Force impossible suppression threshold -> default exit 0, --fail-on-gate exit 1.
    res_default = _RUNNER.invoke(
        app,
        [
            "eval",
            "identity-probe",
            "deap",
            "--modes",
            "all",
            "--synthetic",
            "--skip-cloud",
            "--skip-dvc",
            "--data-dir",
            str(data_dir),
            "-o",
            "eval.probe_min_suppression_delta=0.99",
        ],
    )
    assert res_default.exit_code == 0, res_default.output
    assert "Option 1A Suppression" in res_default.output
    assert "diag<=" in res_default.output
    assert "[ckpt-confound]" in res_default.output
    assert "[deconfounded]" in res_default.output

    res_fail_gate = _RUNNER.invoke(
        app,
        [
            "eval",
            "identity-probe",
            "deap",
            "--modes",
            "all",
            "--synthetic",
            "--skip-cloud",
            "--skip-dvc",
            "--fail-on-gate",
            "--data-dir",
            str(data_dir),
            "-o",
            "eval.probe_min_suppression_delta=0.99",
            "-o",
            "eval.probe_require_below_cap=true",
        ],
    )
    assert res_fail_gate.exit_code == 1
    assert "Suppression + Cap Gate" in res_fail_gate.output
    assert "cap<=" in res_fail_gate.output


def test_dens_0_eda_and_trial_idx_mismatch(tmp_path: Path) -> None:
    data_dir = tmp_path / "dens_data"
    cfg_dens = _build_synthetic_dens_stack(data_dir)
    req = IdentityProbeRequest(
        config=cfg_dens,
        dataset="dens",
        modes="all",
        synthetic=True,
        skip_cloud=True,
        skip_dvc=True,
        data_dir=data_dir,
    )
    report = run_identity_probe_pipeline(req)
    assert report.passed is True
    assert report.evaluated_modes == ("multimodal", "eeg_only")
    assert "eda" not in report.modality_provenance
    assert verify_identity_probe(req, check_dvc=False).passed is True

    # full_multimodal on 0-EDA DENS fails fast.
    with pytest.raises(EvaluationError, match="no EDA channels"):
        run_identity_probe_pipeline(
            IdentityProbeRequest(
                config=cfg_dens,
                dataset="dens",
                modes="full_multimodal",
                synthetic=True,
                skip_cloud=True,
                skip_dvc=True,
                data_dir=data_dir,
            )
        )

    # Controlled-ablation encoder mismatch across teacher modes fails fast.
    eeg_only_audit_path = (
        data_dir / "synthetic" / "teacher" / "dens" / "eeg_only" / "teacher_audit.json"
    )
    orig_eeg_only_audit = eeg_only_audit_path.read_text(encoding="utf-8")
    try:
        import json as _json

        bad_audit = _json.loads(orig_eeg_only_audit)
        bad_audit["modality_provenance"]["eeg"]["encoder_name"] = "luna"
        eeg_only_audit_path.write_text(_json.dumps(bad_audit), encoding="utf-8")
        with pytest.raises(EvaluationError, match="Controlled ablation mismatch"):
            run_identity_probe_pipeline(
                IdentityProbeRequest(
                    config=cfg_dens,
                    dataset="dens",
                    modes="all",
                    synthetic=True,
                    force=True,
                    skip_cloud=True,
                    skip_dvc=True,
                    data_dir=data_dir,
                )
            )
    finally:
        eeg_only_audit_path.write_text(orig_eeg_only_audit, encoding="utf-8")

    # Direct subject_id & trial_idx mismatch checks inside _extract_embedding_matrix.
    raw_emb_path = (
        data_dir
        / "synthetic"
        / "embeddings"
        / "dens"
        / "eeg"
        / "mock"
        / "window_embeddings.parquet"
    )
    emb_tbl = pq.read_table(raw_emb_path)
    emb_dim = sum(1 for col in emb_tbl.column_names if col.startswith("emb_"))
    idx_col = emb_tbl.schema.get_field_index("trial_idx")
    assert idx_col >= 0
    first_wid = int(emb_tbl.column("window_id").to_pylist()[0])
    first_tidx = int(emb_tbl.column("trial_idx").to_pylist()[0])
    first_sid = str(emb_tbl.column("subject_id").to_pylist()[0])
    with pytest.raises(EvaluationError, match="subject_id mismatch"):
        _extract_embedding_matrix(
            emb_tbl,
            prefix="emb_",
            dim=emb_dim,
            label="test_raw",
            manifest_subjects={first_wid: f"{first_sid}_bad"},
        )
    with pytest.raises(EvaluationError, match="trial_idx mismatch"):
        _extract_embedding_matrix(
            emb_tbl,
            prefix="emb_",
            dim=emb_dim,
            label="test_raw",
            manifest_trials={first_wid: first_tidx + 999},
        )
    # Corrupted raw embedding Parquet also fails norm SHA check in pipeline.
    bad_trials = [int(v) + 999 for v in emb_tbl.column("trial_idx").to_pylist()]
    emb_tbl = emb_tbl.set_column(idx_col, "trial_idx", pa.array(bad_trials, type=pa.int64()))
    pq.write_table(emb_tbl, raw_emb_path)
    with pytest.raises(EvaluationError, match="SHA-256 mismatch"):
        run_identity_probe_pipeline(
            IdentityProbeRequest(
                config=cfg_dens,
                dataset="dens",
                modes="all",
                synthetic=True,
                force=True,
                skip_cloud=True,
                skip_dvc=True,
                data_dir=data_dir,
            )
        )


def test_upstream_provenance_negative_checks(tmp_path: Path) -> None:
    """Cover B-2 negative checks: norm split SHA/flag drift, teacher counts/modalities & latents."""
    import json as _json

    from samav.eval._identity_probe_io import _validate_teacher_latents_table

    data_dir = tmp_path / "neg_data"
    cfg_dens = _build_synthetic_dens_stack(data_dir)
    req = IdentityProbeRequest(
        config=cfg_dens,
        dataset="dens",
        modes="all",
        synthetic=True,
        skip_cloud=True,
        skip_dvc=True,
        data_dir=data_dir,
    )

    # B-2(d): Unexpected protocol in teacher_latents.parquet fails fast (no silent skip).
    lat_path = data_dir / "synthetic" / "teacher" / "dens" / "eeg_only" / "teacher_latents.parquet"
    lat_tbl = pq.read_table(lat_path)
    proto_idx = lat_tbl.schema.get_field_index("protocol")
    bad_protos = ["bogus_proto", *lat_tbl.column("protocol").to_pylist()[1:]]
    bad_lat_tbl = lat_tbl.set_column(proto_idx, "protocol", pa.array(bad_protos, type=pa.string()))
    lt_dim = sum(1 for col in lat_tbl.column_names if col.startswith("lt_"))
    with pytest.raises(EvaluationError, match="unexpected protocol"):
        _validate_teacher_latents_table(
            table=bad_lat_tbl,
            mode="eeg_only",
            latent_dim=lt_dim,
            test_pairs_by_protocol={
                "loso": frozenset(),
                "lso": frozenset(),
                "bi_disjoint": frozenset(),
            },
            manifest_subjects={},
        )

    # B-2(a): norm_audit split SHA drift & centering emission flag mismatch.
    norm_audit_path = (
        data_dir / "synthetic" / "normalized" / "dens" / "eeg" / "mock" / "normalization_audit.json"
    )
    orig_norm = norm_audit_path.read_text(encoding="utf-8")
    try:
        bad_norm = _json.loads(orig_norm)
        bad_norm["split_sha256_by_protocol"]["lso"] = "0" * 64
        norm_audit_path.write_text(_json.dumps(bad_norm), encoding="utf-8")
        with pytest.raises(EvaluationError, match="split_sha256_by_protocol drift"):
            run_identity_probe_pipeline(req)

        bad_norm = _json.loads(orig_norm)
        bad_norm["centered_artifacts_emitted"] = False
        norm_audit_path.write_text(_json.dumps(bad_norm), encoding="utf-8")
        with pytest.raises(EvaluationError, match="centered_artifacts_emitted"):
            run_identity_probe_pipeline(req)
    finally:
        norm_audit_path.write_text(orig_norm, encoding="utf-8")

    # B-2(b): teacher_audit n_subjects drift & unexpected modality for mode.
    t_audit_path = data_dir / "synthetic" / "teacher" / "dens" / "eeg_only" / "teacher_audit.json"
    orig_t = t_audit_path.read_text(encoding="utf-8")
    try:
        bad_t = _json.loads(orig_t)
        bad_t["n_subjects"] = 999
        t_audit_path.write_text(_json.dumps(bad_t), encoding="utf-8")
        with pytest.raises(EvaluationError, match="manifest count mismatch"):
            run_identity_probe_pipeline(req)

        bad_t = _json.loads(orig_t)
        bad_t["modalities"] = ["eeg", "ppg"]
        t_audit_path.write_text(_json.dumps(bad_t), encoding="utf-8")
        with pytest.raises(EvaluationError, match="unexpected modalities"):
            run_identity_probe_pipeline(req)
    finally:
        t_audit_path.write_text(orig_t, encoding="utf-8")


def test_identity_probe_symlink_rejection(tmp_path: Path) -> None:
    """Explicitly skip when OS disallows unprivileged symlinks; never silently pass."""
    target_dir = tmp_path / "real_dir"
    target_dir.mkdir()
    sym_dir = tmp_path / "sym_dir"
    try:
        os.symlink(target_dir, sym_dir, target_is_directory=True)
    except OSError:
        pytest.skip("OS disallows unprivileged symlink creation")

    cfg = _load_cfg("dataset=deap", "eval=identity_probe")
    ver = verify_identity_probe(
        IdentityProbeRequest(
            config=cfg,
            dataset="deap",
            modes="all",
            synthetic=True,
            skip_dvc=True,
            data_dir=tmp_path / "data",
            probe_dir=sym_dir,
        ),
        check_dvc=False,
    )
    assert ver.passed is False and any("symlink" in e.lower() for e in ver.errors)

    real_file = target_dir / "real_audit.json"
    real_file.write_text("{}", encoding="utf-8")
    sym_audit = target_dir / IDENTITY_PROBE_AUDIT_FILENAME
    os.symlink(real_file, sym_audit)
    ver_audit = verify_identity_probe(
        IdentityProbeRequest(
            config=cfg,
            dataset="deap",
            modes="all",
            synthetic=True,
            skip_dvc=True,
            data_dir=tmp_path / "data",
            probe_dir=target_dir,
        ),
        check_dvc=False,
    )
    assert ver_audit.passed is False and any("symlink" in e.lower() for e in ver_audit.errors)
