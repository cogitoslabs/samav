"""Comprehensive offline tests for P1-S17 Gate 1 Check & @champion Teacher Freeze."""

import json
import os
import struct
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal, get_args

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from samav.cli.main import app
from samav.config.loader import ConfigLoadRequest, load_config
from samav.config.schema import (
    EvalConfig,
    EvalModelName,
    Modality,
    SamavConfig,
    SplitProtocol,
    TeacherMode,
)
from samav.errors import EvaluationError, TrackingError
from samav.eval._gate1_lineage import Gate1Paths, compute_gate1_config_hash, resolve_gate1_paths
from samav.eval._io import write_bootstrap_parquet
from samav.eval._safetensors_infer import expected_teacher_tensor_shapes
from samav.eval.gate1 import (
    Gate1PipelineRequest,
    plan_gate1_dry_run,
    run_gate1_pipeline,
    verify_gate1,
)
from samav.eval.schemas import (
    CHAMPION_MANIFEST_FILENAME,
    DENS_NO_EDA_CAVEAT,
    EVAL_AUDIT_FILENAME,
    EVAL_PROTOCOLS,
    GATE1_CHECK_ORDER,
    GATE1_REPORT_FILENAME,
    IDENTITY_PROBE_AUDIT_FILENAME,
    TRANSFER_AUDIT_FILENAME,
    BootstrapComparisonResult,
    ChampionTeacherManifest,
    EvalAuditReport,
    Gate1CheckName,
    Gate1CheckSummary,
    Gate1Report,
    IdentityProbeAuditReport,
    IdentityProbeModalityProvenance,
    IdentityProbeSummary,
    TransferAuditReport,
    TransferGateSummary,
    TransferModalityParityRecord,
    UpstreamChampionFoldRecord,
    UpstreamChampionModalityProvenance,
    UpstreamChampionTeacherAudit,
)
from samav.eval.verifier import compute_eval_config_hash
from samav.splits.verifier import compute_file_sha256, compute_split_sha256
from samav.tracking.mlflow_client import (
    MAX_RUN_PARAMS,
    TrackedRunRecord,
    TrackedRunRequest,
    _flatten_mapping,
    mlflow_run,
    register_champion_teacher,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "configs"
_HEX_A = "a" * 64
_HEX_B = "b" * 64
_HEX_C = "c" * 64


def _load_gate1_cfg(extra_overrides: tuple[str, ...] = ()) -> SamavConfig:
    return load_config(
        ConfigLoadRequest(
            config_dir=CONFIG_DIR,
            overrides=("eval=gate1", *extra_overrides),
        )
    )


def _write_f32_safetensors(path: Path, shapes: Mapping[str, tuple[int, ...]]) -> str:
    """Write a minimal deterministic valid float32 .safetensors file and return its SHA-256."""
    header: dict[str, Any] = {}
    blobs: list[bytes] = []
    offset = 0
    for key in sorted(shapes):
        shape = shapes[key]
        numel = int(np.prod(shape))
        arr = np.linspace(-0.1, 0.1, num=numel, dtype=np.float32).reshape(shape)
        raw = arr.tobytes()
        header[key] = {
            "dtype": "F32",
            "shape": list(shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        blobs.append(raw)
        offset += len(raw)
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (-len(header_bytes)) % 8
    header_bytes += b" " * pad
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(header_bytes)) + header_bytes + b"".join(blobs))
    return compute_file_sha256(path)


def _write_dummy_split_parquet(path: Path, protocol: str) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.table(
        {
            "protocol": [protocol, protocol],
            "fold_id": [0, 0],
            "window_id": [0, 1],
            "role": ["train", "test"],
        }
    )
    pq.write_table(table, path)
    return compute_split_sha256(table)


def _write_dummy_parquet(path: Path, tag: str) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.table({"tag": [tag], "v": [1]})
    pq.write_table(table, path)
    return compute_file_sha256(path)


def _write_json_and_sha(path: Path, payload: Mapping[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return compute_file_sha256(path)


def _build_bootstrap_rows(
    *,
    candidate_model: EvalModelName,
    ref_models: tuple[EvalModelName, ...],
    eval_cfg: EvalConfig,
    base_score: float,
    passed: bool,
    h2h_delta: float = 0.01,
    h2h_passed: bool = False,
) -> list[BootstrapComparisonResult]:
    rows: list[BootstrapComparisonResult] = []
    for proto in EVAL_PROTOCOLS:
        for ckpt in eval_cfg.gating_checkpoints:
            for target in eval_cfg.bootstrap_gating_targets:
                for ref in ref_models:
                    is_h2h = ref == "multimodal_teacher"
                    delta = h2h_delta if is_h2h else (0.05 if passed else -0.02)
                    ok = h2h_passed if is_h2h else passed
                    ci_lo = 0.01 if ok else -0.05
                    ci_hi = max(delta + 0.04, ci_lo + 0.02)
                    rows.append(
                        BootstrapComparisonResult(
                            protocol=proto,
                            checkpoint_type=ckpt,
                            candidate_model=candidate_model,
                            reference_model=ref,
                            target=target,
                            metric=eval_cfg.primary_metric,
                            n_subjects=4,
                            n_windows=16,
                            candidate_score=base_score,
                            reference_score=max(0.0, min(1.0, base_score - delta)),
                            delta_obs=delta,
                            ci_low=ci_lo,
                            ci_high=ci_hi,
                            p_value_one_sided=0.01 if ok else 0.4,
                            valid_replicates=200,
                            passed=ok,
                        )
                    )
    return rows


def _make_phase1_stack(
    tmp_path: Path,
    *,
    cfg: SamavConfig,
    synthetic: bool = True,
    trainer: Literal["torch", "mock"] = "mock",
    include_full_mm: bool = True,
    mm_score: float = 0.72,
    mm_passed: bool = True,
    fmm_score: float = 0.75,
    fmm_r12_passed: bool = True,
    fmm_h2h_passed: bool = False,
    fmm_concordance_passed: bool = True,
    dens_native_passed: bool = False,
    transfer_passed: bool = True,
    deap_idp_passed: bool = True,
    dens_idp_passed: bool = True,
) -> Gate1Paths:
    """Create a complete, cryptographically consistent Phase 1 artifact stack."""
    assert cfg.eval is not None
    eval_cfg = cfg.eval
    deap_root = tmp_path / "deap_root"
    dens_root = tmp_path / "dens_root"
    transfer_dir = tmp_path / "transfer" / "deap_to_dens"
    registry_dir = tmp_path / "registry" / "teacher_champion"
    paths = resolve_gate1_paths(
        config=cfg,
        synthetic=synthetic,
        deap_data_dir=deap_root,
        dens_data_dir=dens_root,
        transfer_dir=transfer_dir,
        registry_dir=registry_dir,
    )

    deap_manifest_sha = _write_dummy_parquet(paths.deap_manifest_path, "deap_manifest")
    deap_splits_sha: dict[SplitProtocol, str] = {}
    for proto in EVAL_PROTOCOLS:
        deap_splits_sha[proto] = _write_dummy_split_parquet(
            paths.deap_splits_dir / f"{proto}.parquet", proto
        )

    mod_info: dict[Modality, dict[str, Any]] = {}
    mod_specs: tuple[tuple[Modality, str, int], ...] = (
        ("eeg", "mock", 8),
        ("ppg", "mock", 6),
        ("eda", "mock", 4),
    )
    for mod, enc, dim in mod_specs:
        norm_dir = paths.deap_normalized_root / mod / enc
        inp_sha = _write_dummy_parquet(
            norm_dir / "window_embeddings_centered.parquet", f"deap_{mod}_emb"
        )
        fs_sha = _write_dummy_parquet(norm_dir / "fold_stats.parquet", f"deap_{mod}_fs")
        _write_json_and_sha(norm_dir / "normalization_audit.json", {"modality": mod})
        mod_info[mod] = {
            "modality": mod,
            "encoder_name": enc,
            "embedding_dim": dim,
            "norm_audit_config_hash": _HEX_A,
            "encoder_config_hash": _HEX_B,
            "input_parquet_sha256": inp_sha,
            "fold_stats_sha256": fs_sha,
            "apply_subject_baseline_centering": True,
            "apply_fold_local_zscore": True,
            "fold_calibration_subset": "all_train",
        }

    # Build DEAP teachers (eeg_only, multimodal, optional full_multimodal)
    teacher_shas: dict[TeacherMode, str] = {}
    teacher_oof_shas: dict[TeacherMode, str] = {}
    teacher_lat_shas: dict[TeacherMode, str] = {}
    modes_to_build: list[tuple[TeacherMode, tuple[Modality, ...], str]] = [
        ("eeg_only", ("eeg",), "eeg_only_teacher"),
        ("multimodal", ("eeg", "ppg"), "multimodal_teacher"),
    ]
    if include_full_mm:
        modes_to_build.append(("full_multimodal", ("eeg", "ppg", "eda"), "full_multimodal_teacher"))

    for t_mode, mods, model_name in modes_to_build:
        t_dir = paths.deap_teacher_root / t_mode
        oof_sha = _write_dummy_parquet(t_dir / "oof_predictions.parquet", f"oof_{t_mode}")
        lat_sha = _write_dummy_parquet(t_dir / "teacher_latents.parquet", f"lat_{t_mode}")
        shapes = expected_teacher_tensor_shapes(
            mods,
            {m: mod_info[m]["embedding_dim"] for m in mods},
            proj_dim=8,
            latent_dim=8,
        )
        fold_records: list[dict[str, Any]] = []
        for proto in EVAL_PROTOCOLS:
            vk_rel = f"checkpoints/{proto}/fold_0/best_val.safetensors"
            fin_rel = f"checkpoints/{proto}/fold_0/final_epoch.safetensors"
            vk_sha = _write_f32_safetensors(t_dir / vk_rel, shapes)
            fin_sha = _write_f32_safetensors(t_dir / fin_rel, shapes)
            fold_records.append(
                {
                    "protocol": proto,
                    "fold_id": 0,
                    "fold_seed": 42,
                    "n_train_windows": 8,
                    "n_val_windows": 4,
                    "n_test_windows": 4,
                    "vk_epoch": 1,
                    "final_epoch": 2,
                    "vk_checkpoint_rel_path": vk_rel,
                    "vk_checkpoint_sha256": vk_sha,
                    "final_checkpoint_rel_path": fin_rel,
                    "final_checkpoint_sha256": fin_sha,
                    "pos_weight_valence": 1.0,
                    "pos_weight_arousal": 1.0,
                }
            )
        t_payload = {
            "dataset": "deap",
            "mode": t_mode,
            "model_name": model_name,
            "trainer": trainer,
            "modalities": list(mods),
            "modality_provenance": {m: mod_info[m] for m in mods},
            "latent_dim": 8,
            "proj_dim": 8,
            "param_count": 512,
            "seed": 42,
            "is_synthetic": synthetic,
            "n_subjects": 4,
            "n_windows": 16,
            "teacher_config_hash": _HEX_C,
            "manifest_sha256": deap_manifest_sha,
            "window_ids_sha256": _HEX_A,
            "split_sha256_by_protocol": deap_splits_sha,
            "oof_sha256": oof_sha,
            "latents_sha256": lat_sha,
            "fold_records": fold_records,
            "passed": True,
        }
        teacher_shas[t_mode] = _write_json_and_sha(t_dir / "teacher_audit.json", t_payload)
        teacher_oof_shas[t_mode] = oof_sha
        teacher_lat_shas[t_mode] = lat_sha

    # DEAP eval (multimodal)
    mm_boot_rows = _build_bootstrap_rows(
        candidate_model="multimodal_teacher",
        ref_models=("eeg_only_teacher", eval_cfg.reference_classical_model),
        eval_cfg=eval_cfg,
        base_score=mm_score,
        passed=mm_passed,
    )
    paths.deap_eval_multimodal_dir.mkdir(parents=True, exist_ok=True)
    write_bootstrap_parquet(
        mm_boot_rows, paths.deap_eval_multimodal_dir / "bootstrap_comparisons.parquet"
    )
    mm_boot_sha = compute_file_sha256(
        paths.deap_eval_multimodal_dir / "bootstrap_comparisons.parquet"
    )
    mm_eval_payload = EvalAuditReport(
        dataset="deap",
        candidate_mode="multimodal",
        candidate_model="multimodal_teacher",
        reference_teacher_modes=("eeg_only",),
        reference_classical_model=eval_cfg.reference_classical_model,
        is_synthetic=synthetic,
        n_subjects=4,
        n_windows=16,
        n_bootstrap=200,
        ci_level=eval_cfg.ci_level,
        primary_metric=eval_cfg.primary_metric,
        bootstrap_gating_targets=eval_cfg.bootstrap_gating_targets,
        gating_checkpoints=eval_cfg.gating_checkpoints,
        concordance_enabled=eval_cfg.concordance_enabled,
        concordance_metric=eval_cfg.concordance_metric,
        concordance_min_delta=eval_cfg.concordance_min_delta,
        concordance_gating_targets=eval_cfg.concordance_gating_targets,
        concordance_aggregation=eval_cfg.concordance_aggregation,
        concordance_require_ci_low_positive=eval_cfg.concordance_require_ci_low_positive,
        seed=42,
        generated_at_utc="2026-12-31T00:00:00Z",
        git_sha="deadbeef",
        config_hash=_HEX_A,
        eval_config_hash=_HEX_B,
        manifest_sha256=deap_manifest_sha,
        split_sha256_by_protocol=deap_splits_sha,
        candidate_oof_sha256=teacher_oof_shas["multimodal"],
        candidate_teacher_audit_sha256=teacher_shas["multimodal"],
        reference_teacher_oof_sha256_by_mode={"eeg_only": teacher_oof_shas["eeg_only"]},
        reference_teacher_audit_sha256_by_mode={"eeg_only": teacher_shas["eeg_only"]},
        reference_classical_oof_sha256=_HEX_A,
        reference_classical_summary_sha256=_HEX_B,
        bootstrap_parquet_sha256=mm_boot_sha,
        concordance_parquet_sha256=_HEX_C,
        bootstrap_row_count=len(mm_boot_rows),
        concordance_row_count=0,
        gate1_summary=Gate1CheckSummary(
            bootstrap_checks_passed=len(mm_boot_rows) if mm_passed else 0,
            bootstrap_checks_total=len(mm_boot_rows),
            concordance_checks_passed=6 if mm_passed else 0,
            concordance_checks_total=6,
            min_bootstrap_ci_low=0.01 if mm_passed else -0.05,
            min_concordance_delta=0.06 if mm_passed else 0.01,
        ),
        gate1_bootstrap_passed=mm_passed,
        gate1_concordance_passed=mm_passed,
        gate1_overall_passed=mm_passed,
        elapsed_sec=0.1,
        dvc_status="skipped",
        passed=True,
    )
    _write_json_and_sha(
        paths.deap_eval_multimodal_dir / EVAL_AUDIT_FILENAME,
        mm_eval_payload.model_dump(mode="json"),
    )

    # DEAP eval (full_multimodal)
    if include_full_mm:
        fmm_boot_rows = _build_bootstrap_rows(
            candidate_model="full_multimodal_teacher",
            ref_models=(
                "eeg_only_teacher",
                "multimodal_teacher",
                eval_cfg.reference_classical_model,
            ),
            eval_cfg=eval_cfg,
            base_score=fmm_score,
            passed=fmm_r12_passed,
            h2h_delta=0.02,
            h2h_passed=fmm_h2h_passed,
        )
        paths.deap_eval_full_multimodal_dir.mkdir(parents=True, exist_ok=True)
        write_bootstrap_parquet(
            fmm_boot_rows,
            paths.deap_eval_full_multimodal_dir / "bootstrap_comparisons.parquet",
        )
        fmm_boot_sha = compute_file_sha256(
            paths.deap_eval_full_multimodal_dir / "bootstrap_comparisons.parquet"
        )
        fmm_all_boot = fmm_r12_passed and fmm_h2h_passed
        fmm_eval_payload = mm_eval_payload.model_copy(
            update={
                "candidate_mode": "full_multimodal",
                "candidate_model": "full_multimodal_teacher",
                "reference_teacher_modes": ("eeg_only", "multimodal"),
                "candidate_oof_sha256": teacher_oof_shas["full_multimodal"],
                "candidate_teacher_audit_sha256": teacher_shas["full_multimodal"],
                "reference_teacher_oof_sha256_by_mode": {
                    "eeg_only": teacher_oof_shas["eeg_only"],
                    "multimodal": teacher_oof_shas["multimodal"],
                },
                "reference_teacher_audit_sha256_by_mode": {
                    "eeg_only": teacher_shas["eeg_only"],
                    "multimodal": teacher_shas["multimodal"],
                },
                "bootstrap_parquet_sha256": fmm_boot_sha,
                "bootstrap_row_count": len(fmm_boot_rows),
                "gate1_bootstrap_passed": fmm_all_boot,
                "gate1_concordance_passed": fmm_concordance_passed,
                "gate1_overall_passed": fmm_all_boot and fmm_concordance_passed,
            }
        )
        _write_json_and_sha(
            paths.deap_eval_full_multimodal_dir / EVAL_AUDIT_FILENAME,
            fmm_eval_payload.model_dump(mode="json"),
        )

    # DENS native eval & DENS identity probe
    dens_manifest_sha = _HEX_C
    dens_splits_sha: dict[SplitProtocol, str] = {
        "loso": _HEX_A,
        "lso": _HEX_B,
        "bi_disjoint": _HEX_C,
    }
    dens_mm_teacher_sha = "1" * 64
    dens_eeg_teacher_sha = "2" * 64
    dens_emb_shas: dict[Modality, str] = {"eeg": "3" * 64, "ppg": "4" * 64}

    dens_eval_report = EvalAuditReport(
        dataset="dens",
        candidate_mode="multimodal",
        candidate_model="multimodal_teacher",
        reference_teacher_modes=("eeg_only",),
        reference_classical_model=eval_cfg.reference_classical_model,
        is_synthetic=synthetic,
        n_subjects=4,
        n_windows=16,
        n_bootstrap=200,
        ci_level=eval_cfg.ci_level,
        primary_metric=eval_cfg.primary_metric,
        bootstrap_gating_targets=eval_cfg.bootstrap_gating_targets,
        gating_checkpoints=eval_cfg.gating_checkpoints,
        concordance_enabled=eval_cfg.concordance_enabled,
        concordance_metric=eval_cfg.concordance_metric,
        concordance_min_delta=eval_cfg.concordance_min_delta,
        concordance_gating_targets=eval_cfg.concordance_gating_targets,
        concordance_aggregation=eval_cfg.concordance_aggregation,
        concordance_require_ci_low_positive=eval_cfg.concordance_require_ci_low_positive,
        seed=42,
        generated_at_utc="2026-12-31T00:00:00Z",
        git_sha="deadbeef",
        config_hash=_HEX_A,
        eval_config_hash=_HEX_B,
        manifest_sha256=dens_manifest_sha,
        split_sha256_by_protocol=dens_splits_sha,
        candidate_oof_sha256=_HEX_A,
        candidate_teacher_audit_sha256=dens_mm_teacher_sha,
        reference_teacher_oof_sha256_by_mode={"eeg_only": _HEX_B},
        reference_teacher_audit_sha256_by_mode={"eeg_only": dens_eeg_teacher_sha},
        reference_classical_oof_sha256=_HEX_A,
        reference_classical_summary_sha256=_HEX_B,
        bootstrap_parquet_sha256=_HEX_C,
        concordance_parquet_sha256=_HEX_C,
        bootstrap_row_count=0,
        concordance_row_count=0,
        gate1_summary=Gate1CheckSummary(
            bootstrap_checks_passed=24 if dens_native_passed else 4,
            bootstrap_checks_total=24,
            concordance_checks_passed=6 if dens_native_passed else 1,
            concordance_checks_total=6,
            min_bootstrap_ci_low=0.02 if dens_native_passed else -0.2,
            min_concordance_delta=0.06 if dens_native_passed else -0.05,
        ),
        gate1_bootstrap_passed=dens_native_passed,
        gate1_concordance_passed=dens_native_passed,
        gate1_overall_passed=dens_native_passed,
        elapsed_sec=0.1,
        dvc_status="skipped",
        passed=True,
    )
    _write_json_and_sha(
        paths.dens_eval_multimodal_dir / EVAL_AUDIT_FILENAME,
        dens_eval_report.model_dump(mode="json"),
    )

    # Zero-shot DEAP -> DENS Transfer
    tr_report = TransferAuditReport(
        source_dataset="deap",
        target_dataset="dens",
        evaluated_modes=("multimodal", "eeg_only"),
        trainer=trainer,
        modality_parity={
            m: TransferModalityParityRecord(
                modality=m,
                encoder_name="mock",
                embedding_dim=mod_info[m]["embedding_dim"],
                encoder_config_hash=mod_info[m]["encoder_config_hash"],
                apply_subject_baseline_centering=True,
                apply_fold_local_zscore=True,
                source_fold_stats_sha256=mod_info[m]["fold_stats_sha256"],
                source_norm_audit_sha256=mod_info[m]["norm_audit_config_hash"],
                target_embedding_audit_sha256=dens_emb_shas[m],
                target_window_embeddings_sha256=_HEX_A,
            )
            for m in ("eeg", "ppg")
        },
        is_synthetic=synthetic,
        target_n_subjects=4,
        target_n_windows=16,
        target_dataset_caveats=("no_eda_channel",),
        n_bootstrap=200,
        ci_level=eval_cfg.ci_level,
        primary_metric=eval_cfg.primary_metric,
        bootstrap_gating_targets=eval_cfg.bootstrap_gating_targets,
        gating_checkpoints=eval_cfg.gating_checkpoints,
        concordance_enabled=eval_cfg.concordance_enabled,
        concordance_metric=eval_cfg.concordance_metric,
        concordance_min_delta=eval_cfg.concordance_min_delta,
        concordance_gating_targets=eval_cfg.concordance_gating_targets,
        concordance_aggregation=eval_cfg.concordance_aggregation,
        concordance_require_ci_low_positive=eval_cfg.concordance_require_ci_low_positive,
        transfer_pred_threshold=eval_cfg.transfer_pred_threshold,
        transfer_require_vs_eeg_only=eval_cfg.transfer_require_vs_eeg_only,
        transfer_require_concordance=eval_cfg.transfer_require_concordance,
        seed=42,
        generated_at_utc="2026-12-31T00:00:00Z",
        git_sha="deadbeef",
        config_hash=_HEX_A,
        transfer_config_hash=_HEX_B,
        source_manifest_sha256=deap_manifest_sha,
        target_manifest_sha256=dens_manifest_sha,
        source_teacher_audit_sha256_by_mode={
            "multimodal": teacher_shas["multimodal"],
            "eeg_only": teacher_shas["eeg_only"],
        },
        target_embedding_audit_sha256_by_modality=dens_emb_shas,
        predictions_parquet_sha256=_HEX_A,
        bootstrap_parquet_sha256=_HEX_B,
        concordance_parquet_sha256=_HEX_C,
        predictions_row_count=0,
        bootstrap_row_count=0,
        concordance_row_count=0,
        gate_summary=TransferGateSummary(
            vs_chance_checks_passed=12 if transfer_passed else 6,
            vs_chance_checks_total=12,
            vs_eeg_only_checks_passed=0,
            vs_eeg_only_checks_total=12,
            concordance_checks_passed=0,
            concordance_checks_total=6,
            min_vs_chance_ci_low=0.05 if transfer_passed else -0.05,
            min_vs_eeg_only_ci_low=-0.1,
            min_concordance_delta=0.0,
        ),
        transfer_vs_chance_passed=transfer_passed,
        transfer_vs_eeg_only_passed=False,
        transfer_concordance_passed=False,
        transfer_overall_passed=transfer_passed,
        elapsed_sec=0.1,
        dvc_status="skipped",
        passed=True,
    )
    _write_json_and_sha(
        paths.transfer_dir / TRANSFER_AUDIT_FILENAME,
        tr_report.model_dump(mode="json"),
    )

    # DEAP & DENS Identity Probes
    deap_idp_modes: tuple[TeacherMode, ...] = tuple(t_mode for t_mode, _, _ in modes_to_build)
    deap_idp = IdentityProbeAuditReport(
        dataset="deap",
        evaluated_modes=deap_idp_modes,
        gating_modes=("multimodal", "full_multimodal") if include_full_mm else ("multimodal",),
        trainer=trainer,
        is_synthetic=synthetic,
        modality_provenance={
            m: IdentityProbeModalityProvenance(
                modality=m,
                encoder_name="mock",
                embedding_dim=mod_info[m]["embedding_dim"],
                encoder_config_hash=mod_info[m]["encoder_config_hash"],
                raw_window_embeddings_sha256=_HEX_A,
                embedding_audit_sha256=_HEX_A,
                centered_artifacts_emitted=True,
                centered_window_embeddings_sha256=_HEX_B,
                normalization_audit_sha256=_HEX_B,
            )
            for m in ("eeg", "ppg", *(("eda",) if include_full_mm else ()))
        },
        probe_n_folds=5,
        probe_ridge_alpha=10.0,
        probe_zscore_eps=1e-6,
        probe_min_suppression_delta=0.0,
        probe_max_latent_balanced_acc=0.35,
        probe_gating_protocols=("lso",),
        probe_require_below_cap=False,
        gating_checkpoints=eval_cfg.gating_checkpoints,
        seed=42,
        eligible_subjects_by_protocol={"loso": 4, "lso": 4, "bi_disjoint": 4},
        eligible_windows_by_protocol={"loso": 16, "lso": 16, "bi_disjoint": 16},
        effective_folds_by_protocol={"loso": 4, "lso": 4, "bi_disjoint": 4},
        skipped_low_trial_subjects_by_protocol={"loso": (), "lso": (), "bi_disjoint": ()},
        min_distinct_teacher_folds_by_protocol={"loso": 1, "lso": 1, "bi_disjoint": 1},
        median_distinct_teacher_folds_by_protocol={"loso": 1.0, "lso": 1.0, "bi_disjoint": 1.0},
        generated_at_utc="2026-12-31T00:00:00Z",
        git_sha="deadbeef",
        config_hash=_HEX_A,
        probe_config_hash=_HEX_B,
        manifest_sha256=deap_manifest_sha,
        split_sha256_by_protocol=deap_splits_sha,
        teacher_audit_sha256_by_mode=teacher_shas,
        teacher_latents_sha256_by_mode=teacher_lat_shas,
        probe_metrics_sha256=_HEX_A,
        per_subject_recall_sha256=_HEX_B,
        probe_metrics_row_count=0,
        per_subject_recall_row_count=0,
        summary=IdentityProbeSummary(
            suppression_checks_passed=2 if deap_idp_passed else 0,
            suppression_checks_total=2,
            below_cap_checks_passed=2,
            below_cap_checks_total=2,
            best_gated_balanced_acc=0.25,
            worst_gated_balanced_acc=0.30,
            best_gated_suppression_vs_raw_eeg=0.40,
            worst_gated_suppression_vs_raw_eeg=0.20 if deap_idp_passed else -0.10,
        ),
        suppression_vs_raw_passed=deap_idp_passed,
        latent_id_below_cap_passed=True,
        identity_probe_overall_passed=deap_idp_passed,
        elapsed_sec=0.1,
        dvc_status="skipped",
        passed=True,
    )
    _write_json_and_sha(
        paths.deap_identity_probe_dir / IDENTITY_PROBE_AUDIT_FILENAME,
        deap_idp.model_dump(mode="json"),
    )

    dens_idp = deap_idp.model_copy(
        update={
            "dataset": "dens",
            "evaluated_modes": ("multimodal", "eeg_only"),
            "gating_modes": ("multimodal",),
            "modality_provenance": {
                m: IdentityProbeModalityProvenance(
                    modality=m,
                    encoder_name="mock",
                    embedding_dim=mod_info[m]["embedding_dim"],
                    encoder_config_hash=mod_info[m]["encoder_config_hash"],
                    raw_window_embeddings_sha256=_HEX_A,
                    embedding_audit_sha256=dens_emb_shas[m],
                    centered_artifacts_emitted=True,
                    centered_window_embeddings_sha256=_HEX_B,
                    normalization_audit_sha256=_HEX_B,
                )
                for m in ("eeg", "ppg")
            },
            "manifest_sha256": dens_manifest_sha,
            "split_sha256_by_protocol": dens_splits_sha,
            "teacher_audit_sha256_by_mode": {
                "multimodal": dens_mm_teacher_sha,
                "eeg_only": dens_eeg_teacher_sha,
            },
            "teacher_latents_sha256_by_mode": {"multimodal": _HEX_A, "eeg_only": _HEX_B},
            "suppression_vs_raw_passed": dens_idp_passed,
            "identity_probe_overall_passed": dens_idp_passed,
        }
    )
    _write_json_and_sha(
        paths.dens_identity_probe_dir / IDENTITY_PROBE_AUDIT_FILENAME,
        dens_idp.model_dump(mode="json"),
    )
    return paths


class _FakeGate1Backend:
    """In-memory TrackingBackend supporting fault injection for 3-phase commit tests."""

    def __init__(
        self,
        *,
        fail_register_version: bool = False,
        fail_set_alias: bool = False,
    ) -> None:
        self.fail_register_version = fail_register_version
        self.fail_set_alias = fail_set_alias
        self.versions: list[tuple[str, str, str]] = []
        self.aliases: list[tuple[str, str, str]] = []
        self.artifacts: list[tuple[str, str, str | None]] = []
        self.metrics: dict[str, float] = {}
        self.terminated: list[tuple[str, str]] = []
        self._counter = 0

    def get_or_create_experiment(self, experiment_name: str) -> str:
        _ = experiment_name
        return "exp-1"

    def start_run(
        self,
        experiment_id: str,
        *,
        run_name: str | None,
        tags: Mapping[str, str],
    ) -> str:
        _ = (experiment_id, run_name, tags)
        self._counter += 1
        return f"run-{self._counter}"

    def log_params(self, run_id: str, params: Mapping[str, str]) -> None:
        _ = (run_id, params)

    def log_metric(
        self,
        run_id: str,
        key: str,
        value: float,
        *,
        step: int | None = None,
    ) -> None:
        _ = (run_id, step)
        self.metrics[key] = value

    def log_artifact(
        self,
        run_id: str,
        local_path: Path,
        *,
        artifact_path: str | None = None,
    ) -> None:
        self.artifacts.append((run_id, local_path.name, artifact_path))

    def set_terminated(self, run_id: str, status: Literal["FINISHED", "FAILED"]) -> None:
        self.terminated.append((run_id, status))

    def register_run_model_version(
        self,
        model_name: str,
        run_id: str,
        artifact_subpath: str,
        *,
        tags: Mapping[str, str] | None = None,
        description: str | None = None,
    ) -> str:
        _ = (tags, description)
        if self.fail_register_version:
            raise TrackingError("injected version creation failure")
        ver = str(len(self.versions) + 1)
        self.versions.append((model_name, run_id, artifact_subpath))
        return ver

    def set_registered_model_alias(self, model_name: str, alias: str, version: str) -> None:
        if self.fail_set_alias:
            raise TrackingError("injected alias bind failure")
        self.aliases.append((model_name, alias, version))

    def get_run(self, run_id: str) -> TrackedRunRecord:
        return TrackedRunRecord(
            run_id=run_id,
            experiment_id="exp-1",
            status="FINISHED",
            tags={},
            params={},
            metrics=dict(self.metrics),
            artifact_paths=tuple(name for _, name, _ in self.artifacts),
        )


def test_config_schema_drift_and_hash_isolation() -> None:
    cfg = _load_gate1_cfg()
    assert cfg.eval is not None
    flat = _flatten_mapping(cfg.model_dump(mode="json"))
    assert len(flat) <= MAX_RUN_PARAMS

    assert set(GATE1_CHECK_ORDER) == set(get_args(Gate1CheckName))

    base_hash = compute_eval_config_hash(cfg.eval)
    mutated = cfg.eval.model_copy(
        update={"gate1_candidate_mode": "multimodal", "gate1_require_dens_native": True}
    )
    assert compute_eval_config_hash(mutated) == base_hash
    assert compute_gate1_config_hash(mutated) != compute_gate1_config_hash(cfg.eval)

    with pytest.raises(ValidationError):
        EvalConfig.model_validate(
            {
                **cfg.eval.model_dump(mode="json"),
                "gate1_require_dens_native": True,
                "gate1_audit_dens_native": False,
            }
        )


def test_upstream_teacher_schema_field_parity_and_status_validators(tmp_path: Path) -> None:
    """Guard against silent schema drift between samav.teacher and Gate 1 readers."""
    from samav.teacher.schemas import (
        FoldTrainingRecord,
        ModalityInputProvenance,
        TeacherAuditReport,
    )

    assert set(UpstreamChampionTeacherAudit.model_fields).issubset(
        set(TeacherAuditReport.model_fields)
    )
    assert set(UpstreamChampionModalityProvenance.model_fields).issubset(
        set(ModalityInputProvenance.model_fields)
    )
    assert set(UpstreamChampionFoldRecord.model_fields).issubset(
        set(FoldTrainingRecord.model_fields)
    )

    cfg = _load_gate1_cfg()
    paths = _make_phase1_stack(tmp_path, cfg=cfg, synthetic=True, include_full_mm=False)
    rep = run_gate1_pipeline(
        Gate1PipelineRequest(
            config=cfg,
            synthetic=True,
            skip_cloud=True,
            skip_dvc=True,
            deap_data_dir=paths.deap_data_dir,
            dens_data_dir=paths.dens_data_dir,
            transfer_dir=paths.transfer_dir,
            registry_dir=paths.registry_dir,
        )
    )
    manifest = ChampionTeacherManifest.model_validate_json(
        paths.manifest_path.read_text(encoding="utf-8")
    )

    # Split protocol keys must match EVAL_PROTOCOLS.
    bad_splits = dict(manifest.split_sha256_by_protocol)
    bad_splits.pop("loso")
    with pytest.raises(ValidationError):
        ChampionTeacherManifest.model_validate(
            {**manifest.model_dump(mode="json"), "split_sha256_by_protocol": bad_splits}
        )

    # Gate1Report status & mlflow_alias invariants.
    rep_json = rep.model_dump(mode="json")
    with pytest.raises(ValidationError):
        Gate1Report.model_validate({**rep_json, "status": "champion"})
    with pytest.raises(ValidationError):
        Gate1Report.model_validate(
            {
                **rep_json,
                "mlflow_alias": "champion",
                "mlflow_model_name": "samav-teacher-deap",
                "mlflow_model_version": "1",
            }
        )
    with pytest.raises(ValidationError):
        Gate1Report.model_validate({**rep_json, "is_synthetic": False, "status": "diagnostic_only"})


def test_end_to_end_synthetic_selection_and_verify(tmp_path: Path) -> None:
    cfg = _load_gate1_cfg()
    paths = _make_phase1_stack(
        tmp_path,
        cfg=cfg,
        synthetic=True,
        include_full_mm=True,
        mm_score=0.72,
        mm_passed=True,
        fmm_score=0.76,
        fmm_r12_passed=True,
        fmm_h2h_passed=False,
    )
    req = Gate1PipelineRequest(
        config=cfg,
        synthetic=True,
        skip_cloud=True,
        skip_dvc=True,
        deap_data_dir=paths.deap_data_dir,
        dens_data_dir=paths.dens_data_dir,
        transfer_dir=paths.transfer_dir,
        registry_dir=paths.registry_dir,
    )

    plan = plan_gate1_dry_run(req)
    assert not paths.registry_dir.exists()
    assert plan.selected_champion_mode == "full_multimodal"
    assert plan.would_pass_gate1 is True
    assert plan.would_freeze_status == "diagnostic_only"
    assert plan.would_register_mlflow_champion is False

    report = run_gate1_pipeline(req)
    assert report.passed is True
    assert report.gate1_overall_passed is True
    assert report.status == "diagnostic_only"
    assert report.selected_champion_mode == "full_multimodal"
    assert report.marginal_eda_lift_summary is not None
    # Mandatory 0-EDA caveat appended to DENS checks when full_multimodal selected.
    for item in report.checks:
        if item.name in ("dens_native_eval", "deap_to_dens_transfer", "dens_identity_probe"):
            assert DENS_NO_EDA_CAVEAT in item.caveats

    ver = verify_gate1(
        config=cfg,
        synthetic=True,
        check_dvc=False,
        deap_data_dir=paths.deap_data_dir,
        dens_data_dir=paths.dens_data_dir,
        transfer_dir=paths.transfer_dir,
        registry_dir=paths.registry_dir,
    )
    assert ver.passed is True
    assert ver.verified_checkpoint_count == 6

    # Cache hit & stale crash-residue sweep
    stale_dir = paths.registry_dir.parent / ".tmp_gate1_stale_test"
    stale_dir.mkdir(parents=True)
    ttl = cfg.normalization.stale_lock_ttl_seconds if cfg.normalization is not None else 600
    old_ts = time.time() - (ttl + 60)
    os.utime(stale_dir, (old_ts, old_ts))
    cached = run_gate1_pipeline(req)
    assert cached.cache_hit is True
    assert not stale_dir.exists()

    # Force recompute bypasses cache hit
    forced = run_gate1_pipeline(req.model_copy(update={"force": True}))
    assert forced.cache_hit is False


def test_auto_selection_tie_breaker_and_absent_or_corrupt_full_mm(tmp_path: Path) -> None:
    cfg = _load_gate1_cfg()
    # Tie prefers parsimonious multimodal.
    paths = _make_phase1_stack(
        tmp_path / "tie",
        cfg=cfg,
        synthetic=True,
        include_full_mm=True,
        mm_score=0.75,
        fmm_score=0.75,
    )
    rep = run_gate1_pipeline(
        Gate1PipelineRequest(
            config=cfg,
            synthetic=True,
            skip_cloud=True,
            skip_dvc=True,
            deap_data_dir=paths.deap_data_dir,
            dens_data_dir=paths.dens_data_dir,
            transfer_dir=paths.transfer_dir,
            registry_dir=paths.registry_dir,
        )
    )
    assert rep.selected_champion_mode == "multimodal"

    # Absent full_multimodal falls back on auto, fails fast on explicit full_multimodal.
    paths2 = _make_phase1_stack(tmp_path / "absent", cfg=cfg, synthetic=True, include_full_mm=False)
    rep2 = run_gate1_pipeline(
        Gate1PipelineRequest(
            config=cfg,
            synthetic=True,
            skip_cloud=True,
            skip_dvc=True,
            deap_data_dir=paths2.deap_data_dir,
            dens_data_dir=paths2.dens_data_dir,
            transfer_dir=paths2.transfer_dir,
            registry_dir=paths2.registry_dir,
        )
    )
    assert rep2.selected_champion_mode == "multimodal"
    assert rep2.selection_reason == "auto_fallback_full_multimodal_absent"

    with pytest.raises(EvaluationError):
        run_gate1_pipeline(
            Gate1PipelineRequest(
                config=cfg,
                candidate_mode="full_multimodal",
                synthetic=True,
                skip_cloud=True,
                skip_dvc=True,
                deap_data_dir=paths2.deap_data_dir,
                dens_data_dir=paths2.dens_data_dir,
                transfer_dir=paths2.transfer_dir,
                registry_dir=paths2.registry_dir,
            )
        )

    # Corrupt full_multimodal dir MUST fail fast even in auto mode.
    (paths.deap_eval_full_multimodal_dir / EVAL_AUDIT_FILENAME).write_text("{bad", encoding="utf-8")
    with pytest.raises(EvaluationError):
        run_gate1_pipeline(
            Gate1PipelineRequest(
                config=cfg,
                candidate_mode="auto",
                synthetic=True,
                force=True,
                skip_cloud=True,
                skip_dvc=True,
                deap_data_dir=paths.deap_data_dir,
                dens_data_dir=paths.dens_data_dir,
                transfer_dir=paths.transfer_dir,
                registry_dir=paths.registry_dir,
            )
        )


def test_overridden_gating_targets_dynamic_slice_counts(tmp_path: Path) -> None:
    cfg = _load_gate1_cfg(
        ("eval.bootstrap_gating_targets=[valence]", "eval.gating_checkpoints=[final]")
    )
    paths = _make_phase1_stack(tmp_path, cfg=cfg, synthetic=True, include_full_mm=True)
    rep = run_gate1_pipeline(
        Gate1PipelineRequest(
            config=cfg,
            synthetic=True,
            skip_cloud=True,
            skip_dvc=True,
            deap_data_dir=paths.deap_data_dir,
            dens_data_dir=paths.dens_data_dir,
            transfer_dir=paths.transfer_dir,
            registry_dir=paths.registry_dir,
        )
    )
    assert rep.passed is True
    assert "r12_boot=6/6" in rep.checks[0].detail


@pytest.mark.parametrize(
    "drift_kind,expected_substr",
    [
        ("deap_manifest", "deap_eval.manifest_sha256"),
        ("deap_split", "deap_eval.split_sha256_by_protocol"),
        ("deap_teacher_audit", "deap_eval.candidate_teacher_audit_sha256"),
        ("deap_oof", "deap_eval.candidate_oof_sha256"),
        ("deap_latents", "deap_id_probe.teacher_latents_sha256_by_mode"),
        ("trainer", "transfer_audit.trainer"),
        ("transfer_source_audit", "transfer_audit.source_teacher_audit_sha256_by_mode"),
        ("dens_manifest", "DENS manifest_sha256 drift"),
    ],
)
def test_cross_story_lineage_truth_table(
    tmp_path: Path, drift_kind: str, expected_substr: str
) -> None:
    cfg = _load_gate1_cfg()
    paths = _make_phase1_stack(tmp_path, cfg=cfg, synthetic=True, include_full_mm=False)
    alt = "f" * 64

    def _mutate(path: Path, fn: Any) -> None:
        data = json.loads(path.read_text(encoding="utf-8"))
        fn(data)
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    if drift_kind == "deap_manifest":
        _mutate(
            paths.deap_eval_multimodal_dir / EVAL_AUDIT_FILENAME,
            lambda d: d.__setitem__("manifest_sha256", alt),
        )
    elif drift_kind == "deap_split":
        _mutate(
            paths.deap_eval_multimodal_dir / EVAL_AUDIT_FILENAME,
            lambda d: d["split_sha256_by_protocol"].__setitem__("loso", alt),
        )
    elif drift_kind == "deap_teacher_audit":
        _mutate(
            paths.deap_eval_multimodal_dir / EVAL_AUDIT_FILENAME,
            lambda d: d.__setitem__("candidate_teacher_audit_sha256", alt),
        )
    elif drift_kind == "deap_oof":
        _mutate(
            paths.deap_eval_multimodal_dir / EVAL_AUDIT_FILENAME,
            lambda d: d.__setitem__("candidate_oof_sha256", alt),
        )
    elif drift_kind == "deap_latents":
        _mutate(
            paths.deap_identity_probe_dir / IDENTITY_PROBE_AUDIT_FILENAME,
            lambda d: d["teacher_latents_sha256_by_mode"].__setitem__("multimodal", alt),
        )
    elif drift_kind == "trainer":
        _mutate(
            paths.transfer_dir / TRANSFER_AUDIT_FILENAME,
            lambda d: d.__setitem__("trainer", "torch"),
        )
    elif drift_kind == "transfer_source_audit":
        _mutate(
            paths.transfer_dir / TRANSFER_AUDIT_FILENAME,
            lambda d: d["source_teacher_audit_sha256_by_mode"].__setitem__("multimodal", alt),
        )
    elif drift_kind == "dens_manifest":
        _mutate(
            paths.dens_eval_multimodal_dir / EVAL_AUDIT_FILENAME,
            lambda d: d.__setitem__("manifest_sha256", alt),
        )

    rep = run_gate1_pipeline(
        Gate1PipelineRequest(
            config=cfg,
            synthetic=True,
            skip_cloud=True,
            skip_dvc=True,
            deap_data_dir=paths.deap_data_dir,
            dens_data_dir=paths.dens_data_dir,
            transfer_dir=paths.transfer_dir,
            registry_dir=paths.registry_dir,
        )
    )
    assert rep.lineage_parity_passed is False
    assert rep.gate1_overall_passed is False
    assert rep.status == "diagnostic_only"
    assert any(expected_substr in err for err in rep.lineage_errors), rep.lineage_errors


def test_tampered_checkpoint_and_orphan_file_fail_verify(tmp_path: Path) -> None:
    cfg = _load_gate1_cfg()
    paths = _make_phase1_stack(tmp_path, cfg=cfg, synthetic=True, include_full_mm=False)
    req = Gate1PipelineRequest(
        config=cfg,
        synthetic=True,
        skip_cloud=True,
        skip_dvc=True,
        deap_data_dir=paths.deap_data_dir,
        dens_data_dir=paths.dens_data_dir,
        transfer_dir=paths.transfer_dir,
        registry_dir=paths.registry_dir,
    )
    run_gate1_pipeline(req)

    # Orphan file inside registry_dir fails verify.
    orphan = paths.registry_dir / "extra.tmp"
    orphan.write_text("x", encoding="utf-8")
    ver_orphan = verify_gate1(
        config=cfg,
        synthetic=True,
        check_dvc=False,
        deap_data_dir=paths.deap_data_dir,
        dens_data_dir=paths.dens_data_dir,
        transfer_dir=paths.transfer_dir,
        registry_dir=paths.registry_dir,
    )
    assert ver_orphan.passed is False
    orphan.unlink()

    # Tampered .safetensors checkpoint bytes fail verify.
    ckpt = (
        paths.deap_teacher_root
        / "multimodal"
        / "checkpoints"
        / "loso"
        / "fold_0"
        / "best_val.safetensors"
    )
    ckpt.write_bytes(b"\x80\x04pickle_payload_tampered")
    ver_ckpt = verify_gate1(
        config=cfg,
        synthetic=True,
        check_dvc=False,
        deap_data_dir=paths.deap_data_dir,
        dens_data_dir=paths.dens_data_dir,
        transfer_dir=paths.transfer_dir,
        registry_dir=paths.registry_dir,
    )
    assert ver_ckpt.passed is False


def test_mlflow_three_phase_commit_retry_idempotency_and_refusals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _load_gate1_cfg()
    paths = _make_phase1_stack(tmp_path, cfg=cfg, synthetic=False, trainer="torch")
    base_req = Gate1PipelineRequest(
        config=cfg,
        freeze=True,
        synthetic=False,
        skip_cloud=False,
        skip_dvc=True,
        deap_data_dir=paths.deap_data_dir,
        dens_data_dir=paths.dens_data_dir,
        transfer_dir=paths.transfer_dir,
        registry_dir=paths.registry_dir,
    )

    # --freeze with skip_cloud=True warns prominently and leaves mlflow_alias=None.
    offline_rep = run_gate1_pipeline(base_req.model_copy(update={"skip_cloud": True}))
    assert offline_rep.status == "champion"
    assert offline_rep.mlflow_alias is None
    assert any("skip_cloud=True" in w for w in offline_rep.warnings)

    # Direct online --freeze promotes via cached-bundle path AND clears stale offline warning.
    direct_promo_backend = _FakeGate1Backend()
    direct_promoted = run_gate1_pipeline(base_req, tracking_backend=direct_promo_backend)
    assert direct_promoted.cache_hit is True
    assert direct_promoted.mlflow_alias == "champion"
    assert not any("skip_cloud=True" in w for w in direct_promoted.warnings)
    assert ("run-1", CHAMPION_MANIFEST_FILENAME, "champion_bundle") in (
        direct_promo_backend.artifacts
    )
    assert ("run-1", GATE1_REPORT_FILENAME, "champion_bundle") in direct_promo_backend.artifacts

    # Alias-bind failure propagates loudly and leaves committed local bundle retryable.
    failing_alias_backend = _FakeGate1Backend(fail_set_alias=True)
    with pytest.raises(TrackingError, match="alias bind"):
        run_gate1_pipeline(
            base_req.model_copy(update={"force": True}), tracking_backend=failing_alias_backend
        )
    assert (paths.registry_dir / CHAMPION_MANIFEST_FILENAME).is_file()
    assert (paths.registry_dir / GATE1_REPORT_FILENAME).is_file()
    failed_persisted = Gate1Report.model_validate_json(
        (paths.registry_dir / GATE1_REPORT_FILENAME).read_text(encoding="utf-8")
    )
    assert failed_persisted.mlflow_alias is None

    # Retry promotes via cached-bundle path cleanly.
    ok_backend = _FakeGate1Backend()
    promoted = run_gate1_pipeline(base_req, tracking_backend=ok_backend)
    assert promoted.cache_hit is True
    assert promoted.mlflow_alias == "champion"
    assert promoted.mlflow_model_version == "1"
    assert len(ok_backend.versions) == 1
    assert ok_backend.aliases == [("samav-teacher-deap", "champion", "1")]
    assert ("run-1", CHAMPION_MANIFEST_FILENAME, "champion_bundle") in ok_backend.artifacts
    assert ("run-1", GATE1_REPORT_FILENAME, "champion_bundle") in ok_backend.artifacts

    # Repeat --freeze is an idempotent no-op (no double registration).
    repeat = run_gate1_pipeline(base_req, tracking_backend=ok_backend)
    assert repeat.cache_hit is True
    assert len(ok_backend.versions) == 1

    # Hard refusal checks run BEFORE any version creation in MLflow (no orphan versions).
    guard_backend = _FakeGate1Backend()
    with mlflow_run(
        TrackedRunRequest(config=cfg, run_name="refusal-check"),
        backend=guard_backend,
    ) as handle:
        with pytest.raises(TrackingError, match="synthetic"):
            register_champion_teacher(
                handle=handle,
                model_name="samav-teacher-deap",
                artifact_subpath="champion_bundle",
                is_synthetic=True,
                gate1_overall_passed=True,
                bundle_status="champion",
            )
        with pytest.raises(TrackingError, match="Gate 1"):
            register_champion_teacher(
                handle=handle,
                model_name="samav-teacher-deap",
                artifact_subpath="champion_bundle",
                is_synthetic=False,
                gate1_overall_passed=False,
                bundle_status="diagnostic_only",
            )
        with pytest.raises(TrackingError, match="traversal"):
            register_champion_teacher(
                handle=handle,
                model_name="samav-teacher-deap",
                artifact_subpath="../escape",
                is_synthetic=False,
                gate1_overall_passed=True,
                bundle_status="champion",
            )
        monkeypatch.setenv("SAMAV_SKIP_CLOUD", "1")
        with pytest.raises(TrackingError, match="SAMAV_SKIP_CLOUD"):
            register_champion_teacher(
                handle=handle,
                model_name="samav-teacher-deap",
                artifact_subpath="champion_bundle",
                is_synthetic=False,
                gate1_overall_passed=True,
                bundle_status="champion",
            )
    assert guard_backend.versions == []
    assert guard_backend.aliases == []


def test_mlflow_sqlite_end_to_end_champion_registration(tmp_path: Path) -> None:
    pytest.importorskip("mlflow")
    tracking_mod = pytest.importorskip("mlflow.tracking")
    db_path = tmp_path / "mlflow.db"
    tracking_uri = f"sqlite:///{db_path.as_posix()}"
    cfg = _load_gate1_cfg((f"tracking.tracking_uri={tracking_uri}",))
    paths = _make_phase1_stack(tmp_path / "stack", cfg=cfg, synthetic=False, trainer="torch")
    rep = run_gate1_pipeline(
        Gate1PipelineRequest(
            config=cfg,
            freeze=True,
            synthetic=False,
            skip_cloud=False,
            skip_dvc=True,
            deap_data_dir=paths.deap_data_dir,
            dens_data_dir=paths.dens_data_dir,
            transfer_dir=paths.transfer_dir,
            registry_dir=paths.registry_dir,
        )
    )
    assert rep.status == "champion"
    assert rep.mlflow_alias == "champion"
    assert rep.mlflow_model_name == "samav-teacher-deap"
    assert rep.mlflow_model_version == "1"
    client = tracking_mod.MlflowClient(tracking_uri=tracking_uri)
    mv = client.get_model_version_by_alias("samav-teacher-deap", "champion")
    assert str(mv.version) == "1"
    assert str(mv.run_id) == rep.mlflow_run_id


def test_gate1_cli_commands_and_exit_codes(tmp_path: Path) -> None:
    cfg = _load_gate1_cfg()
    paths = _make_phase1_stack(
        tmp_path,
        cfg=cfg,
        synthetic=True,
        mm_passed=False,
        include_full_mm=False,
    )
    runner = CliRunner()
    common_args = [
        "--synthetic",
        "--deap-data-dir",
        str(paths.deap_data_dir),
        "--dens-data-dir",
        str(paths.dens_data_dir),
        "--transfer-dir",
        str(paths.transfer_dir),
        "--registry-dir",
        str(paths.registry_dir),
        "--skip-dvc",
    ]

    dry = runner.invoke(
        app,
        ["eval", "gate1", *common_args, "--dry-run", "--skip-cloud", "--format", "json"],
    )
    assert dry.exit_code == 0, dry.output
    assert json.loads(dry.output)["would_pass_gate1"] is False

    fail_gate = runner.invoke(
        app,
        ["eval", "gate1", *common_args, "--skip-cloud", "--fail-on-gate"],
    )
    assert fail_gate.exit_code == 1

    freeze_blocked = runner.invoke(
        app,
        ["eval", "gate1", *common_args, "--skip-cloud", "--freeze"],
    )
    assert freeze_blocked.exit_code == 1

    freeze_diag = runner.invoke(
        app,
        [
            "eval",
            "gate1",
            *common_args,
            "--skip-cloud",
            "--freeze",
            "--allow-diagnostic-freeze",
            "--format",
            "json",
        ],
    )
    assert freeze_diag.exit_code == 0, freeze_diag.output
    assert json.loads(freeze_diag.output)["status"] == "diagnostic_only"

    ver = runner.invoke(
        app,
        ["eval", "verify-gate1", *common_args, "--format", "json"],
    )
    assert ver.exit_code == 0, ver.output
    assert json.loads(ver.output)["passed"] is True

    # Text rendering path & trainer mismatch exit 1.
    txt_run = runner.invoke(
        app,
        ["eval", "gate1", *common_args, "--skip-cloud", "--format", "text"],
    )
    assert txt_run.exit_code == 0, txt_run.output
    assert "Phase 1 Gate 1 Freeze" in txt_run.output
    bad_trainer = runner.invoke(
        app,
        ["eval", "gate1", *common_args, "--skip-cloud", "--expected-trainer", "torch"],
    )
    assert bad_trainer.exit_code == 1
    assert (
        UpstreamChampionTeacherAudit.model_validate_json(
            (paths.deap_teacher_root / "multimodal" / "teacher_audit.json").read_text(
                encoding="utf-8"
            )
        ).passed
        is True
    )
    assert (
        Gate1Report.model_validate_json(
            (paths.registry_dir / GATE1_REPORT_FILENAME).read_text(encoding="utf-8")
        ).passed
        is True
    )


@pytest.mark.parametrize(
    "drift_kind,expected_substr",
    [
        ("fmm_ref_mm_audit", "deap_eval.reference_teacher_audit_sha256_by_mode[multimodal]"),
        ("fmm_shared_mod_hash", "deap shared modality[eeg].input_parquet_sha256"),
        ("dens_split", "dens_eval vs dens_id_probe split_sha256_by_protocol drift"),
        (
            "dens_teacher_audit",
            "dens_eval.candidate_teacher_audit vs dens_id_probe[multimodal]",
        ),
        (
            "dens_emb_audit",
            "dens transfer vs id_probe embedding_audit_sha256[eeg]",
        ),
    ],
)
def test_full_mm_and_dens_cross_story_lineage_drift(
    tmp_path: Path, drift_kind: str, expected_substr: str
) -> None:
    """Verify full_multimodal controlled-ablation bridge and DENS cross-story drift checks."""
    cfg = _load_gate1_cfg()
    paths = _make_phase1_stack(tmp_path, cfg=cfg, synthetic=True, include_full_mm=True)
    alt = "e" * 64

    def _mutate(path: Path, fn: Any) -> None:
        data = json.loads(path.read_text(encoding="utf-8"))
        fn(data)
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    if drift_kind == "fmm_ref_mm_audit":
        _mutate(
            paths.deap_eval_full_multimodal_dir / EVAL_AUDIT_FILENAME,
            lambda d: d["reference_teacher_audit_sha256_by_mode"].__setitem__("multimodal", alt),
        )
    elif drift_kind == "fmm_shared_mod_hash":
        _mutate(
            paths.deap_teacher_root / "multimodal" / "teacher_audit.json",
            lambda d: d["modality_provenance"]["eeg"].__setitem__("input_parquet_sha256", alt),
        )
    elif drift_kind == "dens_split":
        _mutate(
            paths.dens_identity_probe_dir / IDENTITY_PROBE_AUDIT_FILENAME,
            lambda d: d["split_sha256_by_protocol"].__setitem__("lso", alt),
        )
    elif drift_kind == "dens_teacher_audit":
        _mutate(
            paths.dens_eval_multimodal_dir / EVAL_AUDIT_FILENAME,
            lambda d: d.__setitem__("candidate_teacher_audit_sha256", alt),
        )
    elif drift_kind == "dens_emb_audit":
        _mutate(
            paths.transfer_dir / TRANSFER_AUDIT_FILENAME,
            lambda d: d["target_embedding_audit_sha256_by_modality"].__setitem__("eeg", alt),
        )

    rep = run_gate1_pipeline(
        Gate1PipelineRequest(
            config=cfg,
            candidate_mode="full_multimodal",
            synthetic=True,
            skip_cloud=True,
            skip_dvc=True,
            deap_data_dir=paths.deap_data_dir,
            dens_data_dir=paths.dens_data_dir,
            transfer_dir=paths.transfer_dir,
            registry_dir=paths.registry_dir,
        )
    )
    assert rep.lineage_parity_passed is False
    assert rep.gate1_overall_passed is False
    assert any(expected_substr in err for err in rep.lineage_errors), rep.lineage_errors


def test_mlflow_fault_injection_and_non_fatal_tracking(tmp_path: Path) -> None:
    """Cover version-creation failure, pre-swap failure, non-fatal tracking, and symlink guard."""
    cfg = _load_gate1_cfg()
    paths = _make_phase1_stack(tmp_path / "real", cfg=cfg, synthetic=False, trainer="torch")
    req = Gate1PipelineRequest(
        config=cfg,
        freeze=True,
        synthetic=False,
        skip_cloud=False,
        skip_dvc=True,
        deap_data_dir=paths.deap_data_dir,
        dens_data_dir=paths.dens_data_dir,
        transfer_dir=paths.transfer_dir,
        registry_dir=paths.registry_dir,
    )

    # Version creation failure propagates loudly while leaving local bundle committed w/o alias.
    ver_fail_backend = _FakeGate1Backend(fail_register_version=True)
    with pytest.raises(TrackingError, match="version creation"):
        run_gate1_pipeline(req, tracking_backend=ver_fail_backend)
    assert (paths.registry_dir / CHAMPION_MANIFEST_FILENAME).is_file()
    persisted = Gate1Report.model_validate_json(
        (paths.registry_dir / GATE1_REPORT_FILENAME).read_text(encoding="utf-8")
    )
    assert persisted.mlflow_alias is None
    assert ver_fail_backend.aliases == []

    # Pre-swap verification failure leaves MLflow completely untouched.
    bad_paths = _make_phase1_stack(tmp_path / "preswap", cfg=cfg, synthetic=False, trainer="torch")
    ckpt = (
        bad_paths.deap_teacher_root
        / "full_multimodal"
        / "checkpoints"
        / "loso"
        / "fold_0"
        / "best_val.safetensors"
    )
    ckpt.write_bytes(b"corrupt")
    untouched_backend = _FakeGate1Backend()
    with pytest.raises(EvaluationError):
        run_gate1_pipeline(
            Gate1PipelineRequest(
                config=cfg,
                freeze=True,
                synthetic=False,
                skip_cloud=False,
                skip_dvc=True,
                deap_data_dir=bad_paths.deap_data_dir,
                dens_data_dir=bad_paths.dens_data_dir,
                transfer_dir=bad_paths.transfer_dir,
                registry_dir=bad_paths.registry_dir,
            ),
            tracking_backend=untouched_backend,
        )
    assert untouched_backend.versions == []
    assert untouched_backend.aliases == []
    assert untouched_backend.artifacts == []

    # Non-fatal tracking failure when freeze=False downgrades to warning.
    non_fatal_paths = _make_phase1_stack(
        tmp_path / "nonfatal", cfg=cfg, synthetic=False, trainer="torch"
    )

    class _FailStartBackend(_FakeGate1Backend):
        def start_run(
            self,
            experiment_id: str,
            *,
            run_name: str | None,
            tags: Mapping[str, str],
        ) -> str:
            _ = (experiment_id, run_name, tags)
            raise TrackingError("mlflow server unreachable")

    warn_rep = run_gate1_pipeline(
        Gate1PipelineRequest(
            config=cfg,
            freeze=False,
            synthetic=False,
            skip_cloud=False,
            skip_dvc=True,
            deap_data_dir=non_fatal_paths.deap_data_dir,
            dens_data_dir=non_fatal_paths.dens_data_dir,
            transfer_dir=non_fatal_paths.transfer_dir,
            registry_dir=non_fatal_paths.registry_dir,
        ),
        tracking_backend=_FailStartBackend(),
    )
    assert warn_rep.passed is True
    assert warn_rep.mlflow_alias is None
    assert any("non-fatal" in w for w in warn_rep.warnings)


def test_mlflow_adapter_resource_already_exists_race(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify MlflowTrackingBackend handles RESOURCE_ALREADY_EXISTS race on model creation."""
    pytest.importorskip("mlflow")
    exc_mod = pytest.importorskip("mlflow.exceptions")
    pb2 = pytest.importorskip("mlflow.protos.databricks_pb2")

    from samav.tracking._mlflow_adapter import MlflowTrackingBackend

    db_path = tmp_path / "mlflow_race.db"
    backend = MlflowTrackingBackend(f"sqlite:///{db_path.as_posix()}")
    exp_id = backend.get_or_create_experiment("race-exp")
    run_id = backend.start_run(exp_id, run_name="race-run", tags={})

    orig_create = backend._client.create_registered_model
    orig_get = backend._client.get_registered_model
    calls = {"get": 0}

    def _racy_get(name: str) -> Any:
        calls["get"] += 1
        if calls["get"] == 1:
            raise exc_mod.MlflowException("missing", error_code=pb2.RESOURCE_DOES_NOT_EXIST)
        return orig_get(name)

    def _racy_create(name: str, description: str | None = None, **kwargs: Any) -> Any:
        # Simulate another worker creating the model between get and create.
        orig_create(name=name, description=description, **kwargs)
        raise exc_mod.MlflowException("exists", error_code=pb2.RESOURCE_ALREADY_EXISTS)

    monkeypatch.setattr(backend._client, "get_registered_model", _racy_get)
    monkeypatch.setattr(backend._client, "create_registered_model", _racy_create)

    ver = backend.register_run_model_version("samav-race-model", run_id, "champion_bundle")
    assert ver == "1"


def test_symlink_registry_dir_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify verify_gate1 rejects symlinked registry_dir deterministically on all OSes."""
    cfg = _load_gate1_cfg()
    paths = _make_phase1_stack(tmp_path, cfg=cfg, synthetic=True, include_full_mm=False)
    orig_is_symlink = Path.is_symlink

    def _fake_is_symlink(self: Path) -> bool:
        if self == paths.registry_dir:
            return True
        return orig_is_symlink(self)

    monkeypatch.setattr(Path, "is_symlink", _fake_is_symlink)
    ver = verify_gate1(
        config=cfg,
        synthetic=True,
        check_dvc=False,
        deap_data_dir=paths.deap_data_dir,
        dens_data_dir=paths.dens_data_dir,
        transfer_dir=paths.transfer_dir,
        registry_dir=paths.registry_dir,
    )
    assert ver.passed is False
    assert any("symlink" in e.lower() for e in ver.errors)


def test_rework_traversal_budget_lineage_cap_and_parity(tmp_path: Path) -> None:
    """Cover B-1 traversal rejection, B-2 parity checks, B-5 byte budget, and B-7 error cap."""
    from samav.eval._gate1_lineage import _cap_lineage_errors, verify_and_collect_frozen_bundle
    from samav.eval.schemas import ChampionTeacherManifest, UpstreamChampionFoldRecord

    # B-1: UpstreamChampionFoldRecord rejects traversal checkpoint paths.
    with pytest.raises(ValidationError):
        UpstreamChampionFoldRecord(
            protocol="loso",
            fold_id=0,
            fold_seed=42,
            n_train_windows=8,
            n_val_windows=4,
            n_test_windows=4,
            vk_epoch=1,
            final_epoch=2,
            vk_checkpoint_rel_path="../escape.safetensors",
            vk_checkpoint_sha256=_HEX_A,
            final_checkpoint_rel_path="checkpoints/loso/fold_0/final_epoch.safetensors",
            final_checkpoint_sha256=_HEX_B,
            pos_weight_valence=1.0,
            pos_weight_arousal=1.0,
        )

    # B-7: lineage_errors capping at 64 entries.
    capped = _cap_lineage_errors([f"err-{i}" for i in range(80)])
    assert len(capped) == 64
    assert "+17 more lineage errors" in capped[-1]

    cfg = _load_gate1_cfg()
    assert cfg.eval is not None

    # B-2: dens candidate_mode != "multimodal" fails loudly.
    dens_paths = _make_phase1_stack(
        tmp_path / "dens_mode", cfg=cfg, synthetic=True, include_full_mm=False
    )
    dens_audit_path = dens_paths.dens_eval_multimodal_dir / EVAL_AUDIT_FILENAME
    dens_data = json.loads(dens_audit_path.read_text(encoding="utf-8"))
    dens_data["candidate_mode"] = "full_multimodal"
    dens_audit_path.write_text(json.dumps(dens_data, indent=2), encoding="utf-8")
    with pytest.raises(EvaluationError, match="candidate_mode mismatch"):
        run_gate1_pipeline(
            Gate1PipelineRequest(
                config=cfg,
                synthetic=True,
                skip_cloud=True,
                skip_dvc=True,
                deap_data_dir=dens_paths.deap_data_dir,
                dens_data_dir=dens_paths.dens_data_dir,
                transfer_dir=dens_paths.transfer_dir,
                registry_dir=dens_paths.registry_dir,
            )
        )

    # B-2: multimodal gate1_overall_passed inconsistent with r12_boot_ok raises EvaluationError.
    mm_paths = _make_phase1_stack(
        tmp_path / "mm_r12", cfg=cfg, synthetic=True, mm_passed=False, include_full_mm=False
    )
    mm_audit_path = mm_paths.deap_eval_multimodal_dir / EVAL_AUDIT_FILENAME
    mm_data = json.loads(mm_audit_path.read_text(encoding="utf-8"))
    mm_data["gate1_overall_passed"] = True
    mm_audit_path.write_text(json.dumps(mm_data, indent=2), encoding="utf-8")
    with pytest.raises(EvaluationError, match=r"recomputed R1\.2"):
        run_gate1_pipeline(
            Gate1PipelineRequest(
                config=cfg,
                synthetic=True,
                skip_cloud=True,
                skip_dvc=True,
                deap_data_dir=mm_paths.deap_data_dir,
                dens_data_dir=mm_paths.dens_data_dir,
                transfer_dir=mm_paths.transfer_dir,
                registry_dir=mm_paths.registry_dir,
            )
        )

    # B-2: manifest/report field tampering caught by verify_gate1.
    tamper_paths = _make_phase1_stack(
        tmp_path / "parity", cfg=cfg, synthetic=True, include_full_mm=False
    )
    req = Gate1PipelineRequest(
        config=cfg,
        synthetic=True,
        skip_cloud=True,
        skip_dvc=True,
        deap_data_dir=tamper_paths.deap_data_dir,
        dens_data_dir=tamper_paths.dens_data_dir,
        transfer_dir=tamper_paths.transfer_dir,
        registry_dir=tamper_paths.registry_dir,
    )
    rep = run_gate1_pipeline(req)
    man_path = tamper_paths.registry_dir / CHAMPION_MANIFEST_FILENAME
    rep_path = tamper_paths.registry_dir / GATE1_REPORT_FILENAME
    man = ChampionTeacherManifest.model_validate_json(man_path.read_text(encoding="utf-8"))
    tampered_man = man.model_copy(update={"seed": man.seed + 1})
    man_path.write_text(tampered_man.model_dump_json(), encoding="utf-8")
    tampered_rep = rep.model_copy(
        update={"champion_manifest_sha256": compute_file_sha256(man_path)}
    )
    rep_path.write_text(tampered_rep.model_dump_json(), encoding="utf-8")
    ver = verify_gate1(
        config=cfg,
        synthetic=True,
        check_dvc=False,
        deap_data_dir=tamper_paths.deap_data_dir,
        dens_data_dir=tamper_paths.dens_data_dir,
        transfer_dir=tamper_paths.transfer_dir,
        registry_dir=tamper_paths.registry_dir,
    )
    assert ver.passed is False
    assert any("manifest.seed mismatch" in err for err in ver.errors), ver.errors

    # B-5: byte budget formula covers full_multimodal Parquets + audit JSONs without false trip.
    fmm_paths = _make_phase1_stack(
        tmp_path / "budget", cfg=cfg, synthetic=True, include_full_mm=True
    )
    t_audit_path = fmm_paths.deap_teacher_root / "full_multimodal" / "teacher_audit.json"
    t_audit = UpstreamChampionTeacherAudit.model_validate_json(
        t_audit_path.read_text(encoding="utf-8")
    )
    t_sha = compute_file_sha256(t_audit_path)
    tight_cfg = cfg.eval.model_copy(
        update={
            "gate1_max_referenced_checkpoints": 6,
            "transfer_max_checkpoint_bytes": 1024,
            "max_parquet_bytes": 1024,
            "max_audit_json_bytes": 1024,
        }
    )
    with pytest.raises(EvaluationError, match=r"(?:exceeds size bound|byte budget)"):
        verify_and_collect_frozen_bundle(
            paths=fmm_paths,
            eval_cfg=tight_cfg,
            champion_audit=t_audit,
            champion_audit_path=t_audit_path,
            champion_audit_sha=t_sha,
        )
    # Tight exact budget derived from formula (parquet + audit counts) succeeds.
    parq_sizes = [
        fmm_paths.deap_manifest_path.stat().st_size,
        *((fmm_paths.deap_splits_dir / f"{p}.parquet").stat().st_size for p in EVAL_PROTOCOLS),
        (fmm_paths.deap_teacher_root / "full_multimodal" / "oof_predictions.parquet")
        .stat()
        .st_size,
        (fmm_paths.deap_teacher_root / "full_multimodal" / "teacher_latents.parquet")
        .stat()
        .st_size,
        *(
            (fmm_paths.deap_normalized_root / m / "mock" / fname).stat().st_size
            for m in ("eeg", "ppg", "eda")
            for fname in ("window_embeddings_centered.parquet", "fold_stats.parquet")
        ),
    ]
    audit_sizes = [
        t_audit_path.stat().st_size,
        *(
            (fmm_paths.deap_normalized_root / m / "mock" / "normalization_audit.json")
            .stat()
            .st_size
            for m in ("eeg", "ppg", "eda")
        ),
    ]
    ckpt_sizes = [
        (fmm_paths.deap_teacher_root / "full_multimodal" / rel).stat().st_size
        for rec in t_audit.fold_records
        for rel in (rec.vk_checkpoint_rel_path, rec.final_checkpoint_rel_path)
    ]
    exact_cfg = cfg.eval.model_copy(
        update={
            "gate1_max_referenced_checkpoints": len(ckpt_sizes),
            "transfer_max_checkpoint_bytes": max(ckpt_sizes),
            "max_parquet_bytes": max(parq_sizes),
            "max_audit_json_bytes": max(audit_sizes),
        }
    )
    frozen = verify_and_collect_frozen_bundle(
        paths=fmm_paths,
        eval_cfg=exact_cfg,
        champion_audit=t_audit,
        champion_audit_path=t_audit_path,
        champion_audit_sha=t_sha,
    )
    assert frozen.verified_checkpoint_count == 6


def test_resolve_gate1_paths_does_not_double_deap_processed_subdir(tmp_path: Path) -> None:
    cfg = _load_gate1_cfg()
    real_paths = resolve_gate1_paths(config=cfg, synthetic=False, data_dir=tmp_path)
    syn_paths = resolve_gate1_paths(config=cfg, synthetic=True, data_dir=tmp_path)
    assert real_paths.deap_manifest_path == tmp_path / "processed" / "deap" / "manifest.parquet"
    assert (
        syn_paths.deap_manifest_path
        == tmp_path / "synthetic" / "processed" / "deap" / "manifest.parquet"
    )


def test_verify_and_collect_frozen_bundle_uses_logical_split_sha(tmp_path: Path) -> None:
    from samav.eval._gate1_lineage import verify_and_collect_frozen_bundle

    cfg = _load_gate1_cfg()
    assert cfg.eval is not None
    paths = _make_phase1_stack(tmp_path, cfg=cfg, synthetic=True, trainer="mock")
    t_audit_path = paths.deap_teacher_root / "full_multimodal" / "teacher_audit.json"
    t_audit = UpstreamChampionTeacherAudit.model_validate_json(
        t_audit_path.read_text(encoding="utf-8")
    )
    t_sha = compute_file_sha256(t_audit_path)

    # Rewrite loso.parquet with reversed row order (different raw file bytes, same logical split).
    loso_path = paths.deap_splits_dir / "loso.parquet"
    orig_bytes_sha = compute_file_sha256(loso_path)
    orig_tbl = pq.read_table(loso_path)
    reversed_tbl = orig_tbl.take(pa.array([1, 0]))
    pq.write_table(reversed_tbl, loso_path)
    assert compute_file_sha256(loso_path) != orig_bytes_sha
    assert compute_split_sha256(reversed_tbl) == t_audit.split_sha256_by_protocol["loso"]

    frozen = verify_and_collect_frozen_bundle(
        paths=paths,
        eval_cfg=cfg.eval,
        champion_audit=t_audit,
        champion_audit_path=t_audit_path,
        champion_audit_sha=t_sha,
    )
    assert frozen.split_sha256_by_protocol["loso"] == t_audit.split_sha256_by_protocol["loso"]

    # Mutating a role MUST fail verification even with identical schema and row count.
    tampered_tbl = pa.table(
        {
            "protocol": ["loso", "loso"],
            "fold_id": [0, 0],
            "window_id": [0, 1],
            "role": ["test", "train"],
        }
    )
    pq.write_table(tampered_tbl, loso_path)
    with pytest.raises(EvaluationError, match=r"SHA-256 mismatch.*loso\.parquet"):
        verify_and_collect_frozen_bundle(
            paths=paths,
            eval_cfg=cfg.eval,
            champion_audit=t_audit,
            champion_audit_path=t_audit_path,
            champion_audit_sha=t_sha,
        )
