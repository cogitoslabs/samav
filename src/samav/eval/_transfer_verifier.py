"""Bootstrap, concordance rollup & 4-gate verifier for P1-S15 zero-shot transfer."""

from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
from numpy.typing import NDArray
from pydantic import ValidationError

from samav.compute.runtime import read_bounded_json
from samav.config.schema import (
    BaselineTarget,
    CheckpointType,
    EvalConfig,
    EvalModelName,
    SplitProtocol,
    TransferMode,
)
from samav.data.schemas import DvcStatus
from samav.data.verifier import check_dvc_status
from samav.errors import ComputeError, EvaluationError
from samav.eval._io import (
    CONCORDANCE_ARROW_SCHEMA,
    check_regular_bounded_file,
    read_bounded_eval_parquet_and_sha256,
    validate_arrow_schema_strict,
)
from samav.eval._transfer_io import (
    TRANSFER_BOOTSTRAP_ARROW_SCHEMA,
    TRANSFER_PREDICTIONS_ARROW_SCHEMA,
    LoadedTransferInputs,
    TransferArtifactPaths,
    TransferPipelineRequest,
    check_transfer_dir_hierarchy,
    compute_transfer_config_hash,
    load_transfer_inputs,
    resolve_transfer_paths,
)
from samav.eval.bootstrap import (
    PairedBootstrapRequest,
    build_subject_weight_matrix,
    paired_subject_bootstrap_with_candidate_ci,
)
from samav.eval.concordance import (
    ConcordanceManifest,
    ConcordanceSliceRequest,
    compute_concordance_slice,
    compute_joint_concordance_ci_low,
    load_concordance_manifest,
)
from samav.eval.schemas import (
    EVAL_PROTOCOLS,
    EVAL_TARGETS,
    TEACHER_CHECKPOINTS,
    TEACHER_MODE_TO_MODEL_NAME,
    TRANSFER_AUDIT_FILENAME,
    TRANSFER_BOOTSTRAP_FILENAME,
    TRANSFER_CONCORDANCE_FILENAME,
    TRANSFER_EXPECTED_FILES,
    TRANSFER_PREDICTIONS_FILENAME,
    ConcordanceAuditResult,
    TransferAuditReport,
    TransferBootstrapResult,
    TransferGateSummary,
    TransferVerificationResult,
)

IndexedPredictions = dict[
    tuple[SplitProtocol, EvalModelName, CheckpointType, BaselineTarget],
    tuple[
        NDArray[np.int64],
        tuple[str, ...],
        NDArray[np.int64],
        NDArray[np.float64],
        NDArray[np.int64],
    ],
]


def index_predictions_table(table: pa.Table) -> IndexedPredictions:
    """Index a validated transfer_predictions Arrow table into per-slice NumPy arrays."""
    indexed: IndexedPredictions = {}
    if table.num_rows == 0:
        return indexed
    sorted_tbl = table.sort_by(
        [
            ("source_protocol", "ascending"),
            ("model_name", "ascending"),
            ("checkpoint_type", "ascending"),
            ("target", "ascending"),
            ("window_id", "ascending"),
        ]
    )
    protos = sorted_tbl.column("source_protocol").to_pylist()
    models = sorted_tbl.column("model_name").to_pylist()
    ckpts = sorted_tbl.column("checkpoint_type").to_pylist()
    targets = sorted_tbl.column("target").to_pylist()
    wids = np.asarray(sorted_tbl.column("window_id").to_numpy(zero_copy_only=False), dtype=np.int64)
    subjs = tuple(str(s) for s in sorted_tbl.column("subject_id").to_pylist())
    y_true = np.asarray(sorted_tbl.column("y_true").to_numpy(zero_copy_only=False), dtype=np.int64)
    y_prob = np.asarray(
        sorted_tbl.column("y_prob").to_numpy(zero_copy_only=False), dtype=np.float64
    )
    y_pred = np.asarray(sorted_tbl.column("y_pred").to_numpy(zero_copy_only=False), dtype=np.int64)

    n = sorted_tbl.num_rows
    start = 0
    while start < n:
        key = (protos[start], models[start], ckpts[start], targets[start])
        end = start + 1
        while (
            end < n
            and protos[end] == key[0]
            and models[end] == key[1]
            and ckpts[end] == key[2]
            and targets[end] == key[3]
        ):
            end += 1
        indexed[key] = (
            wids[start:end],
            subjs[start:end],
            y_true[start:end],
            y_prob[start:end],
            y_pred[start:end],
        )
        start = end
    return indexed


def compute_transfer_bootstrap_and_concordance(
    *,
    indexed: IndexedPredictions,
    evaluated_modes: tuple[TransferMode, ...],
    manifest_path: Path,
    max_manifest_bytes: int,
    eval_cfg: EvalConfig,
    seed: int,
    target_subjects_map: dict[int, str],
    target_labels_maps: dict[BaselineTarget, dict[int, int]],
    warnings: list[str] | None = None,
) -> tuple[
    tuple[TransferBootstrapResult, ...],
    tuple[ConcordanceAuditResult, ...],
    ConcordanceManifest | None,
]:
    """Compute paired subject-level bootstrap CIs and target concordance rows."""
    boot_rows: list[TransferBootstrapResult] = []
    conc_rows: list[ConcordanceAuditResult] = []

    conc_manifest: ConcordanceManifest | None = None
    if eval_cfg.concordance_enabled:
        conc_manifest = load_concordance_manifest(
            manifest_path,
            max_bytes=max_manifest_bytes,
            preloaded_subjects=target_subjects_map,
            preloaded_labels=target_labels_maps,
        )

    evaluated_models = [TEACHER_MODE_TO_MODEL_NAME[m] for m in evaluated_modes]
    has_dual = len(evaluated_modes) == 2

    for proto in EVAL_PROTOCOLS:
        sample_key: tuple[SplitProtocol, EvalModelName, CheckpointType, BaselineTarget] = (
            proto,
            evaluated_models[0],
            "vk",
            EVAL_TARGETS[0],
        )
        sample_slice = indexed.get(sample_key)
        if sample_slice is None:
            msg = f"Missing prediction slice {sample_key!r} for transfer bootstrap"
            raise EvaluationError(msg)
        sample_wids, sample_subjs, _, _, _ = sample_slice
        n_win = int(sample_wids.shape[0])
        sorted_subjects = tuple(sorted(set(sample_subjs)))
        _, weights = build_subject_weight_matrix(
            len(sorted_subjects), eval_cfg.n_bootstrap, seed=seed, protocol=proto
        )
        fold_zeros = np.zeros(n_win, dtype=np.int64)
        chance_prob = np.full(n_win, 0.5, dtype=np.float64)
        chance_pred = np.zeros(n_win, dtype=np.int64)
        chance_cache: dict[tuple[str, ...], tuple[NDArray[np.bool_], NDArray[np.float64]]] = {}

        for ckpt in TEACHER_CHECKPOINTS:
            for target in EVAL_TARGETS:
                is_gating_flags = tuple(
                    (
                        m == eval_cfg.primary_metric
                        and ckpt in eval_cfg.gating_checkpoints
                        and target in eval_cfg.bootstrap_gating_targets
                    )
                    for m in eval_cfg.reported_metrics
                )
                for cand_model in evaluated_models:
                    cand_slice = indexed.get((proto, cand_model, ckpt, target))
                    if cand_slice is None:
                        msg = f"Missing prediction slice {(proto, cand_model, ckpt, target)!r}"
                        raise EvaluationError(msg)
                    wids, subjs, y_true, y_prob, y_pred = cand_slice
                    triples = paired_subject_bootstrap_with_candidate_ci(
                        PairedBootstrapRequest(
                            protocol=proto,
                            checkpoint_type=ckpt,
                            candidate_model=cand_model,
                            reference_model="chance_baseline",
                            target=target,
                            fold_ids=fold_zeros,
                            window_ids=wids,
                            subject_ids=subjs,
                            y_true=y_true,
                            cand_y_prob=y_prob,
                            cand_y_pred=y_pred,
                            ref_y_prob=chance_prob,
                            ref_y_pred=chance_pred,
                            metrics=eval_cfg.reported_metrics,
                            n_bootstrap=eval_cfg.n_bootstrap,
                            chunk_size=eval_cfg.bootstrap_chunk_size,
                            ci_level=eval_cfg.ci_level,
                            min_valid_replicate_ratio=eval_cfg.min_valid_replicate_ratio,
                            seed=seed,
                            is_gating_slice=is_gating_flags,
                            reference_auroc_cache=chance_cache,
                            weight_matrix=weights,
                        ),
                        warnings=warnings,
                    )
                    for row, c_lo, c_hi in triples:
                        boot_rows.append(
                            TransferBootstrapResult(
                                source_protocol=row.protocol,
                                checkpoint_type=row.checkpoint_type,
                                candidate_model=row.candidate_model,
                                reference_model=row.reference_model,
                                target=row.target,
                                metric=row.metric,
                                n_subjects=row.n_subjects,
                                n_windows=row.n_windows,
                                candidate_score=row.candidate_score,
                                candidate_ci_low=c_lo,
                                candidate_ci_high=c_hi,
                                reference_score=row.reference_score,
                                delta_obs=row.delta_obs,
                                ci_low=row.ci_low,
                                ci_high=row.ci_high,
                                p_value_one_sided=row.p_value_one_sided,
                                valid_replicates=row.valid_replicates,
                                passed=row.passed,
                            )
                        )

                if has_dual:
                    mm_slice = indexed.get((proto, "multimodal_teacher", ckpt, target))
                    eeg_slice = indexed.get((proto, "eeg_only_teacher", ckpt, target))
                    if mm_slice is None or eeg_slice is None:
                        msg = f"Missing dual-mode prediction slice for {proto}/{ckpt}/{target}"
                        raise EvaluationError(msg)
                    mm_wids, mm_subjs, mm_y, mm_prob, mm_pred = mm_slice
                    _, _, _, eeg_prob, eeg_pred = eeg_slice
                    triples = paired_subject_bootstrap_with_candidate_ci(
                        PairedBootstrapRequest(
                            protocol=proto,
                            checkpoint_type=ckpt,
                            candidate_model="multimodal_teacher",
                            reference_model="eeg_only_teacher",
                            target=target,
                            fold_ids=fold_zeros,
                            window_ids=mm_wids,
                            subject_ids=mm_subjs,
                            y_true=mm_y,
                            cand_y_prob=mm_prob,
                            cand_y_pred=mm_pred,
                            ref_y_prob=eeg_prob,
                            ref_y_pred=eeg_pred,
                            metrics=eval_cfg.reported_metrics,
                            n_bootstrap=eval_cfg.n_bootstrap,
                            chunk_size=eval_cfg.bootstrap_chunk_size,
                            ci_level=eval_cfg.ci_level,
                            min_valid_replicate_ratio=eval_cfg.min_valid_replicate_ratio,
                            seed=seed,
                            is_gating_slice=is_gating_flags,
                            weight_matrix=weights,
                        ),
                        warnings=warnings,
                    )
                    for row, c_lo, c_hi in triples:
                        boot_rows.append(
                            TransferBootstrapResult(
                                source_protocol=row.protocol,
                                checkpoint_type=row.checkpoint_type,
                                candidate_model=row.candidate_model,
                                reference_model=row.reference_model,
                                target=row.target,
                                metric=row.metric,
                                n_subjects=row.n_subjects,
                                n_windows=row.n_windows,
                                candidate_score=row.candidate_score,
                                candidate_ci_low=c_lo,
                                candidate_ci_high=c_hi,
                                reference_score=row.reference_score,
                                delta_obs=row.delta_obs,
                                ci_low=row.ci_low,
                                ci_high=row.ci_high,
                                p_value_one_sided=row.p_value_one_sided,
                                valid_replicates=row.valid_replicates,
                                passed=row.passed,
                            )
                        )

                if conc_manifest is not None:
                    primary_model = evaluated_models[0]
                    for model_name in evaluated_models:
                        m_slice = indexed.get((proto, model_name, ckpt, target))
                        if m_slice is None:
                            msg = f"Missing concordance slice {(proto, model_name, ckpt, target)!r}"
                            raise EvaluationError(msg)
                        wids, subjs, y_true, _, y_pred = m_slice
                        flags = np.asarray(
                            [conc_manifest.is_concordant_by_wid[int(w)] for w in wids.tolist()],
                            dtype=np.bool_,
                        )
                        conc_gating = tuple(
                            (
                                model_name == primary_model
                                and m == eval_cfg.concordance_metric
                                and ckpt in eval_cfg.gating_checkpoints
                                and target in eval_cfg.concordance_gating_targets
                            )
                            for m in eval_cfg.concordance_reported_metrics
                        )
                        conc_rows.extend(
                            compute_concordance_slice(
                                ConcordanceSliceRequest(
                                    protocol=proto,
                                    model_name=model_name,
                                    checkpoint_type=ckpt,
                                    target=target,
                                    window_ids=wids,
                                    subject_ids=subjs,
                                    y_true=y_true,
                                    y_pred=y_pred,
                                    is_concordant=flags,
                                    metrics=eval_cfg.concordance_reported_metrics,
                                    concordance_min_delta=eval_cfg.concordance_min_delta,
                                    concordance_require_ci_low_positive=(
                                        eval_cfg.concordance_require_ci_low_positive
                                    ),
                                    n_bootstrap=eval_cfg.n_bootstrap,
                                    ci_level=eval_cfg.ci_level,
                                    min_valid_replicate_ratio=eval_cfg.min_valid_replicate_ratio,
                                    seed=seed,
                                    is_gating_slice=conc_gating,
                                    weight_matrix=weights,
                                ),
                                warnings=warnings,
                            )
                        )

    boot_rows.sort(
        key=lambda r: (
            r.source_protocol,
            r.checkpoint_type,
            r.candidate_model,
            r.reference_model,
            r.target,
            r.metric,
        )
    )
    conc_rows.sort(key=lambda r: (r.protocol, r.model_name, r.checkpoint_type, r.target, r.metric))
    return tuple(boot_rows), tuple(conc_rows), conc_manifest


def evaluate_transfer_sub_verdicts(
    *,
    boot_rows: tuple[TransferBootstrapResult, ...],
    conc_rows: tuple[ConcordanceAuditResult, ...],
    indexed: IndexedPredictions,
    evaluated_modes: tuple[TransferMode, ...],
    eval_cfg: EvalConfig,
    seed: int,
    conc_manifest: ConcordanceManifest | None,
) -> tuple[TransferGateSummary, bool, bool, bool, bool]:
    """Roll up bootstrap and concordance rows into Option 1A sub-verdicts."""
    primary_model: EvalModelName = (
        "multimodal_teacher" if "multimodal" in evaluated_modes else "eeg_only_teacher"
    )
    has_dual = len(evaluated_modes) == 2

    def _eval_boot(ref_model: EvalModelName) -> tuple[bool, int, int, tuple[str, ...], float]:
        gated = sorted(
            (
                r
                for r in boot_rows
                if r.candidate_model == primary_model
                and r.reference_model == ref_model
                and r.metric == eval_cfg.primary_metric
                and r.checkpoint_type in eval_cfg.gating_checkpoints
                and r.target in eval_cfg.bootstrap_gating_targets
            ),
            key=lambda r: (r.source_protocol, r.checkpoint_type, r.target),
        )
        if not gated:
            return False, 0, 0, (), 0.0
        passed_n = sum(1 for r in gated if r.passed)
        failed = tuple(
            f"{r.source_protocol}/{r.checkpoint_type}/vs_{ref_model}/{r.target}"
            for r in gated
            if not r.passed
        )
        return passed_n == len(gated), passed_n, len(gated), failed, min(r.ci_low for r in gated)

    vs_chance_ok, vc_pass, vc_tot, vc_fail, vc_min_ci = _eval_boot("chance_baseline")
    if has_dual:
        vs_eeg_ok, ve_pass, ve_tot, ve_fail, ve_min_ci = _eval_boot("eeg_only_teacher")
    else:
        vs_eeg_ok, ve_pass, ve_tot, ve_fail, ve_min_ci = False, 0, 0, (), 0.0

    c_fail: tuple[str, ...]
    if not eval_cfg.concordance_enabled:
        conc_ok, c_pass, c_tot, c_fail, c_min_delta = True, 0, 0, (), 0.0
    else:
        conc_map = {
            (r.protocol, r.checkpoint_type, r.target): r
            for r in conc_rows
            if r.model_name == primary_model
            and r.metric == eval_cfg.concordance_metric
            and r.checkpoint_type in eval_cfg.gating_checkpoints
            and r.target in eval_cfg.concordance_gating_targets
        }
        c_pass = 0
        c_tot = 0
        c_failed_list: list[str] = []
        deltas_seen: list[float] = []
        if eval_cfg.concordance_aggregation == "target_mean":
            tgt_lbl = "+".join(eval_cfg.concordance_gating_targets)
            for proto in EVAL_PROTOCOLS:
                sample_slice = indexed.get((proto, primary_model, "vk", EVAL_TARGETS[0]))
                if sample_slice is None:
                    msg = f"Missing prediction slice for {proto}/{primary_model}/vk"
                    raise EvaluationError(msg)
                proto_subjs = tuple(sorted(set(sample_slice[1])))
                subj_to_idx = {s: i for i, s in enumerate(proto_subjs)}
                _, weights = build_subject_weight_matrix(
                    len(proto_subjs), eval_cfg.n_bootstrap, seed=seed, protocol=proto
                )
                for ckpt in eval_cfg.gating_checkpoints:
                    group: list[ConcordanceAuditResult] = []
                    for target in eval_cfg.concordance_gating_targets:
                        row = conc_map.get((proto, ckpt, target))
                        if row is None:
                            msg = f"Missing concordance row for {proto}/{ckpt}/{target}"
                            raise EvaluationError(msg)
                        group.append(row)
                    mean_delta = float(np.mean([r.delta_concordance for r in group]))
                    deltas_seen.append(mean_delta)
                    c_tot += 1
                    ok = mean_delta > eval_cfg.concordance_min_delta
                    if ok and eval_cfg.concordance_require_ci_low_positive:
                        if conc_manifest is None:
                            msg = "conc_manifest required for target_mean CI gating"
                            raise EvaluationError(msg)
                        slices = []
                        for target in eval_cfg.concordance_gating_targets:
                            t_slice = indexed.get((proto, primary_model, ckpt, target))
                            if t_slice is None:
                                msg = f"Missing prediction slice for {proto}/{ckpt}/{target}"
                                raise EvaluationError(msg)
                            wids, subjs, y_t, _, y_p = t_slice
                            s_idx = np.array([subj_to_idx[s] for s in subjs], dtype=np.int64)
                            flags = np.asarray(
                                [conc_manifest.is_concordant_by_wid[int(w)] for w in wids.tolist()],
                                dtype=np.bool_,
                            )
                            slices.append((y_t, y_p, s_idx, flags))
                        ci_lo = compute_joint_concordance_ci_low(
                            slices=slices,
                            n_subjects=len(proto_subjs),
                            weights=weights,
                            metric=eval_cfg.concordance_metric,
                            n_bootstrap=eval_cfg.n_bootstrap,
                            min_valid_replicate_ratio=eval_cfg.min_valid_replicate_ratio,
                            ci_level=eval_cfg.ci_level,
                            label=f"{proto}/{ckpt}",
                        )
                        ok = ci_lo > 0.0
                    if ok:
                        c_pass += 1
                    else:
                        c_failed_list.append(f"{proto}/{ckpt}/mean({tgt_lbl})")
        else:
            for proto in EVAL_PROTOCOLS:
                for ckpt in eval_cfg.gating_checkpoints:
                    for target in eval_cfg.concordance_gating_targets:
                        row = conc_map.get((proto, ckpt, target))
                        if row is None:
                            msg = f"Missing concordance row for {proto}/{ckpt}/{target}"
                            raise EvaluationError(msg)
                        deltas_seen.append(row.delta_concordance)
                        c_tot += 1
                        if row.passed:
                            c_pass += 1
                        else:
                            c_failed_list.append(f"{proto}/{ckpt}/{target}")
        conc_ok = c_pass == c_tot
        c_fail = tuple(c_failed_list)
        c_min_delta = min(deltas_seen) if deltas_seen else 0.0

    overall_ok = (
        vs_chance_ok
        and (not eval_cfg.transfer_require_vs_eeg_only or vs_eeg_ok)
        and (not eval_cfg.transfer_require_concordance or conc_ok)
    )
    summary = TransferGateSummary(
        vs_chance_checks_passed=vc_pass,
        vs_chance_checks_total=vc_tot,
        vs_eeg_only_checks_passed=ve_pass,
        vs_eeg_only_checks_total=ve_tot,
        concordance_checks_passed=c_pass,
        concordance_checks_total=c_tot,
        failed_vs_chance_slices=vc_fail,
        failed_vs_eeg_only_slices=ve_fail,
        failed_concordance_slices=c_fail,
        min_vs_chance_ci_low=vc_min_ci,
        min_vs_eeg_only_ci_low=ve_min_ci,
        min_concordance_delta=c_min_delta,
    )
    return summary, vs_chance_ok, vs_eeg_ok, conc_ok, overall_ok


def _check_transfer_orphans(transfer_dir: Path, errors: list[str]) -> None:
    try:
        check_transfer_dir_hierarchy(transfer_dir)
    except EvaluationError as exc:
        errors.append(f"Gate 1 {exc}")
        return
    if not transfer_dir.is_dir():
        errors.append(f"Gate 1 missing transfer_dir: {transfer_dir}")
        return
    entries = {p.name for p in transfer_dir.iterdir()}
    unexpected = sorted(entries - TRANSFER_EXPECTED_FILES)
    missing = sorted(TRANSFER_EXPECTED_FILES - entries)
    if unexpected:
        errors.append(f"Gate 1 unexpected orphan files in transfer_dir: {unexpected}")
    if missing:
        errors.append(f"Gate 1 missing required files in transfer_dir: {missing}")


def _verify_transfer_gate1_parity(
    *,
    report: TransferAuditReport,
    inputs: LoadedTransferInputs,
    eval_cfg: EvalConfig,
    seed: int,
    pred_sha: str,
    boot_sha: str,
    conc_sha: str,
    pred_count: int,
    boot_count: int,
    conc_count: int,
    errors: list[str],
) -> None:
    exp_hash = compute_transfer_config_hash(
        eval_cfg=eval_cfg,
        seed=seed,
        source_dataset=inputs.source_dataset,
        target_dataset=inputs.target_dataset,
        evaluated_modes=inputs.evaluated_modes,
        trainer=inputs.trainer,
        source_folds_by_protocol=inputs.source_folds_by_protocol,
    )
    checks: list[tuple[str, Any, Any]] = [
        ("source_dataset", report.source_dataset, inputs.source_dataset),
        ("target_dataset", report.target_dataset, inputs.target_dataset),
        ("evaluated_modes", report.evaluated_modes, inputs.evaluated_modes),
        ("trainer", report.trainer, inputs.trainer),
        ("is_synthetic", report.is_synthetic, inputs.is_synthetic),
        ("target_n_subjects", report.target_n_subjects, inputs.target_n_subjects),
        ("target_n_windows", report.target_n_windows, inputs.target_n_windows),
        ("target_dataset_caveats", report.target_dataset_caveats, eval_cfg.transfer_target_caveats),
        (
            "transfer_pred_threshold",
            report.transfer_pred_threshold,
            eval_cfg.transfer_pred_threshold,
        ),
        (
            "transfer_require_vs_eeg_only",
            report.transfer_require_vs_eeg_only,
            eval_cfg.transfer_require_vs_eeg_only,
        ),
        (
            "transfer_require_concordance",
            report.transfer_require_concordance,
            eval_cfg.transfer_require_concordance,
        ),
        ("transfer_config_hash", report.transfer_config_hash, exp_hash),
        ("source_manifest_sha256", report.source_manifest_sha256, inputs.source_manifest_sha256),
        ("target_manifest_sha256", report.target_manifest_sha256, inputs.target_manifest_sha256),
        (
            "source_teacher_audit_sha256_by_mode",
            report.source_teacher_audit_sha256_by_mode,
            inputs.source_teacher_audit_sha256_by_mode,
        ),
        (
            "target_embedding_audit_sha256_by_modality",
            report.target_embedding_audit_sha256_by_modality,
            inputs.target_embedding_audit_sha256_by_modality,
        ),
        ("modality_parity", report.modality_parity, inputs.modality_parity),
        ("predictions_parquet_sha256", report.predictions_parquet_sha256, pred_sha),
        ("bootstrap_parquet_sha256", report.bootstrap_parquet_sha256, boot_sha),
        ("concordance_parquet_sha256", report.concordance_parquet_sha256, conc_sha),
        ("predictions_row_count", report.predictions_row_count, pred_count),
        ("bootstrap_row_count", report.bootstrap_row_count, boot_count),
        ("concordance_row_count", report.concordance_row_count, conc_count),
    ]
    for name, actual, expected in checks:
        if actual != expected:
            errors.append(f"Gate 1 parity mismatch for {name}")


def _verify_predictions_vectorized(
    *,
    pred_table: pa.Table,
    inputs: LoadedTransferInputs,
    eval_cfg: EvalConfig,
    errors: list[str],
) -> None:
    """Vectorized Gate 2/3 verification of transfer_predictions.parquet (zero per-row Pydantic)."""
    models = tuple(TEACHER_MODE_TO_MODEL_NAME[m] for m in inputs.evaluated_modes)
    exp_pred_count = (
        len(EVAL_PROTOCOLS)
        * len(models)
        * len(TEACHER_CHECKPOINTS)
        * len(EVAL_TARGETS)
        * inputs.target_n_windows
    )
    if pred_table.num_rows != exp_pred_count:
        errors.append(
            f"Gate 2 prediction row count mismatch: {pred_table.num_rows} != {exp_pred_count}"
        )
        return

    y_prob = np.asarray(
        pred_table.column("y_prob").to_numpy(zero_copy_only=False), dtype=np.float64
    )
    y_pred = np.asarray(pred_table.column("y_pred").to_numpy(zero_copy_only=False), dtype=np.int64)
    y_true = np.asarray(pred_table.column("y_true").to_numpy(zero_copy_only=False), dtype=np.int64)
    wids = np.asarray(pred_table.column("window_id").to_numpy(zero_copy_only=False), dtype=np.int64)
    n_folds = np.asarray(
        pred_table.column("n_source_folds").to_numpy(zero_copy_only=False), dtype=np.int64
    )
    if not bool(np.all(np.isfinite(y_prob))) or bool(np.any((y_prob < 0.0) | (y_prob > 1.0))):
        errors.append("Gate 3 transfer_predictions y_prob out of [0, 1] or non-finite")
    if bool(np.any((y_true != 0) & (y_true != 1))):
        errors.append("Gate 3 transfer_predictions y_true contains non-binary values")
    if bool(np.any((y_pred != 0) & (y_pred != 1))):
        errors.append("Gate 3 transfer_predictions y_pred contains non-binary values")
    exp_pred = (y_prob >= eval_cfg.transfer_pred_threshold).astype(np.int64)
    if not np.array_equal(y_pred, exp_pred):
        errors.append("Gate 3 y_pred threshold mismatch in transfer_predictions.parquet")

    protos = pred_table.column("source_protocol").to_pylist()
    model_col = pred_table.column("model_name").to_pylist()
    ckpts = pred_table.column("checkpoint_type").to_pylist()
    targets = pred_table.column("target").to_pylist()
    subjs = pred_table.column("subject_id").to_pylist()

    expected_wids = inputs.target_window_ids
    expected_subjs = inputs.target_subject_ids
    n_win = inputs.target_n_windows
    expected_slices: dict[
        tuple[str, str, str, str],
        tuple[SplitProtocol, BaselineTarget],
    ] = {
        (p, m, c, t): (p, t)
        for p in EVAL_PROTOCOLS
        for m in models
        for c in TEACHER_CHECKPOINTS
        for t in EVAL_TARGETS
    }
    seen_slices: set[tuple[str, str, str, str]] = set()
    prev_key: tuple[str, str, str, str] | None = None

    for offset in range(0, pred_table.num_rows, n_win):
        end = offset + n_win
        key = (protos[offset], model_col[offset], ckpts[offset], targets[offset])
        typed_pt = expected_slices.get(key)
        if typed_pt is None:
            errors.append(f"Gate 2 unexpected prediction slice key: {key!r}")
            return
        if prev_key is not None and key <= prev_key:
            errors.append("Gate 2 transfer_predictions.parquet is not canonically sorted")
            return
        prev_key = key
        seen_slices.add(key)

        if (
            len(set(protos[offset:end])) != 1
            or len(set(model_col[offset:end])) != 1
            or len(set(ckpts[offset:end])) != 1
            or len(set(targets[offset:end])) != 1
        ):
            errors.append(f"Gate 2 non-contiguous slice block for {key!r}")
            return
        if not np.array_equal(wids[offset:end], expected_wids):
            errors.append(f"Gate 2 window_id sort/alignment mismatch in slice {key!r}")
            return
        if tuple(str(s) for s in subjs[offset:end]) != expected_subjs:
            errors.append(f"Gate 2 subject_id mismatch in slice {key!r}")
            return
        proto_key, tgt_key = typed_pt
        exp_n_folds = len(inputs.source_folds_by_protocol[proto_key])
        if bool(np.any(n_folds[offset:end] != exp_n_folds)):
            errors.append(f"Gate 2 n_source_folds mismatch in slice {key!r}")
            return
        if not np.array_equal(y_true[offset:end], inputs.target_labels_by_target[tgt_key]):
            errors.append(f"Gate 2 y_true mismatch in slice {key!r}")
            return

    if seen_slices != set(expected_slices.keys()):
        errors.append("Gate 2 missing prediction slices in transfer_predictions.parquet")


def _verify_transfer_gate2_gate3(
    *,
    pred_table: pa.Table,
    boot_rows: tuple[TransferBootstrapResult, ...],
    conc_rows: tuple[ConcordanceAuditResult, ...],
    inputs: LoadedTransferInputs,
    eval_cfg: EvalConfig,
    errors: list[str],
) -> None:
    _verify_predictions_vectorized(
        pred_table=pred_table,
        inputs=inputs,
        eval_cfg=eval_cfg,
        errors=errors,
    )

    models = tuple(TEACHER_MODE_TO_MODEL_NAME[m] for m in inputs.evaluated_modes)
    has_dual = len(inputs.evaluated_modes) == 2
    expected_pairs: list[tuple[EvalModelName, EvalModelName]] = [
        (m, "chance_baseline") for m in models
    ]
    if has_dual:
        expected_pairs.append(("multimodal_teacher", "eeg_only_teacher"))
    exp_boot_keys = {
        (proto, ckpt, cand, ref, target, metric)
        for proto in EVAL_PROTOCOLS
        for ckpt in TEACHER_CHECKPOINTS
        for cand, ref in expected_pairs
        for target in EVAL_TARGETS
        for metric in eval_cfg.reported_metrics
    }
    boot_keys = [
        (
            r.source_protocol,
            r.checkpoint_type,
            r.candidate_model,
            r.reference_model,
            r.target,
            r.metric,
        )
        for r in boot_rows
    ]
    if len(boot_keys) != len(set(boot_keys)) or set(boot_keys) != exp_boot_keys:
        errors.append("Gate 2 transfer_bootstrap_ci.parquet key set mismatch")
    if boot_keys != sorted(boot_keys):
        errors.append("Gate 2 transfer_bootstrap_ci.parquet is not canonically sorted")

    for br in boot_rows:
        if br.n_subjects != inputs.target_n_subjects or br.n_windows != inputs.target_n_windows:
            errors.append("Gate 2 n_subjects/n_windows mismatch in transfer bootstrap row")
        if br.valid_replicates > eval_cfg.n_bootstrap:
            errors.append("Gate 3 valid_replicates > n_bootstrap in transfer bootstrap row")
        if abs((br.candidate_score - br.reference_score) - br.delta_obs) > 1e-9:
            errors.append("Gate 3 delta_obs inconsistency in transfer bootstrap row")
        if br.passed != bool(br.ci_low > 0.0):
            errors.append("Gate 3 tampered passed flag in transfer bootstrap row")

    if not eval_cfg.concordance_enabled:
        if conc_rows:
            errors.append("Gate 2 expected 0 concordance rows when disabled")
        return

    exp_conc_keys = {
        (proto, model_name, ckpt, target, metric)
        for proto in EVAL_PROTOCOLS
        for model_name in models
        for ckpt in TEACHER_CHECKPOINTS
        for target in EVAL_TARGETS
        for metric in eval_cfg.concordance_reported_metrics
    }
    conc_keys = [
        (r.protocol, r.model_name, r.checkpoint_type, r.target, r.metric) for r in conc_rows
    ]
    if len(conc_keys) != len(set(conc_keys)) or set(conc_keys) != exp_conc_keys:
        errors.append("Gate 2 transfer_concordance.parquet key set mismatch")
    if conc_keys != sorted(conc_keys):
        errors.append("Gate 2 transfer_concordance.parquet is not canonically sorted")
    for cr in conc_rows:
        if cr.n_subjects != inputs.target_n_subjects or cr.n_windows != inputs.target_n_windows:
            errors.append("Gate 2 n_subjects/n_windows mismatch in transfer concordance row")
        if cr.valid_replicates > eval_cfg.n_bootstrap:
            errors.append("Gate 3 valid_replicates > n_bootstrap in transfer concordance row")
        if abs((cr.score_concordant - cr.score_discordant) - cr.delta_concordance) > 1e-9:
            errors.append("Gate 3 delta_concordance inconsistency in transfer concordance row")
        exp_c_pass = bool(
            cr.delta_concordance > eval_cfg.concordance_min_delta
            and (not eval_cfg.concordance_require_ci_low_positive or cr.ci_low > 0.0)
        )
        if cr.passed != exp_c_pass:
            errors.append("Gate 3 tampered passed flag in transfer concordance row")


def _verify_transfer_gate4(
    *,
    report: TransferAuditReport,
    pred_table: pa.Table,
    boot_rows: tuple[TransferBootstrapResult, ...],
    conc_rows: tuple[ConcordanceAuditResult, ...],
    inputs: LoadedTransferInputs,
    eval_cfg: EvalConfig,
    errors: list[str],
) -> None:
    atol = eval_cfg.metric_verify_atol
    indexed = index_predictions_table(pred_table)
    re_boot, re_conc, re_manifest = compute_transfer_bootstrap_and_concordance(
        indexed=indexed,
        evaluated_modes=inputs.evaluated_modes,
        manifest_path=inputs.target_manifest_path,
        max_manifest_bytes=inputs.max_manifest_bytes,
        eval_cfg=eval_cfg,
        seed=report.seed,
        target_subjects_map=inputs.target_subjects_map,
        target_labels_maps=inputs.target_labels_maps,
    )
    re_boot_map = {
        (
            r.source_protocol,
            r.checkpoint_type,
            r.candidate_model,
            r.reference_model,
            r.target,
            r.metric,
        ): r
        for r in re_boot
    }
    for row in boot_rows:
        exp = re_boot_map.get(
            (
                row.source_protocol,
                row.checkpoint_type,
                row.candidate_model,
                row.reference_model,
                row.target,
                row.metric,
            )
        )
        if exp is None:
            errors.append("Gate 4 bootstrap key missing in recomputation")
            continue
        for fname in (
            "candidate_score",
            "candidate_ci_low",
            "candidate_ci_high",
            "reference_score",
            "delta_obs",
            "ci_low",
            "ci_high",
            "p_value_one_sided",
        ):
            if abs(getattr(row, fname) - getattr(exp, fname)) > atol:
                errors.append(f"Gate 4 bootstrap drift on {fname}")
                break
        if (
            row.n_subjects != exp.n_subjects
            or row.n_windows != exp.n_windows
            or row.valid_replicates != exp.valid_replicates
            or row.passed != exp.passed
        ):
            errors.append("Gate 4 bootstrap counts/valid_replicates/passed drift")
            break

    re_conc_map = {
        (r.protocol, r.model_name, r.checkpoint_type, r.target, r.metric): r for r in re_conc
    }
    for crow in conc_rows:
        cexp = re_conc_map.get(
            (crow.protocol, crow.model_name, crow.checkpoint_type, crow.target, crow.metric)
        )
        if cexp is None:
            errors.append("Gate 4 concordance key missing in recomputation")
            continue
        for fname in (
            "score_concordant",
            "score_discordant",
            "delta_concordance",
            "ci_low",
            "ci_high",
            "p_value_one_sided",
        ):
            if abs(getattr(crow, fname) - getattr(cexp, fname)) > atol:
                errors.append(f"Gate 4 concordance drift on {fname}")
                break
        if (
            crow.n_subjects != cexp.n_subjects
            or crow.n_windows != cexp.n_windows
            or crow.n_concordant != cexp.n_concordant
            or crow.n_discordant != cexp.n_discordant
            or crow.valid_replicates != cexp.valid_replicates
            or crow.passed != cexp.passed
        ):
            errors.append("Gate 4 concordance counts/valid_replicates/passed drift")
            break

    exp_summary, exp_vc, exp_ve, exp_c, exp_overall = evaluate_transfer_sub_verdicts(
        boot_rows=re_boot,
        conc_rows=re_conc,
        indexed=indexed,
        evaluated_modes=inputs.evaluated_modes,
        eval_cfg=eval_cfg,
        seed=report.seed,
        conc_manifest=re_manifest,
    )
    if (
        report.transfer_vs_chance_passed != exp_vc
        or report.transfer_vs_eeg_only_passed != exp_ve
        or report.transfer_concordance_passed != exp_c
        or report.transfer_overall_passed != exp_overall
        or report.gate_summary != exp_summary
    ):
        errors.append("Gate 4 transfer verdict rollup mismatch against recomputed rows")


def evaluate_transfer_dir(
    *,
    request: TransferPipelineRequest,
    inputs: LoadedTransferInputs | None = None,
    candidate_report: TransferAuditReport | None = None,
    artifact_paths: TransferArtifactPaths | None = None,
    run_recomputation: bool = True,
    check_dvc: bool = True,
) -> TransferVerificationResult:
    """Execute 4-gate verification on live transfer_dir or staged artifact paths."""
    cfg = request.config
    if cfg.eval is None:
        msg = "SamavConfig.eval is required for transfer verification"
        raise EvaluationError(msg)
    eval_cfg = cfg.eval
    _, _, live_transfer_dir = resolve_transfer_paths(
        config=cfg,
        source_dataset=request.source_dataset,
        target_dataset=request.target_dataset,
        synthetic=request.synthetic,
        data_dir=request.data_dir,
        source_data_dir=request.source_data_dir,
        target_data_dir=request.target_data_dir,
        transfer_dir=request.transfer_dir,
    )

    errors: list[str] = []
    warnings: list[str] = []
    dvc_status: DvcStatus = "skipped"
    is_live = artifact_paths is None

    pred_path = (
        artifact_paths.predictions_path
        if artifact_paths
        else live_transfer_dir / TRANSFER_PREDICTIONS_FILENAME
    )
    boot_path = (
        artifact_paths.bootstrap_path
        if artifact_paths
        else live_transfer_dir / TRANSFER_BOOTSTRAP_FILENAME
    )
    conc_path = (
        artifact_paths.concordance_path
        if artifact_paths
        else live_transfer_dir / TRANSFER_CONCORDANCE_FILENAME
    )
    audit_path = (
        artifact_paths.audit_path
        if artifact_paths is not None
        else live_transfer_dir / TRANSFER_AUDIT_FILENAME
    )

    if is_live:
        _check_transfer_orphans(live_transfer_dir, errors)

    report = candidate_report
    if report is None and audit_path is not None:
        try:
            check_regular_bounded_file(
                audit_path, max_bytes=eval_cfg.max_audit_json_bytes, label=TRANSFER_AUDIT_FILENAME
            )
            report = read_bounded_json(
                audit_path, TransferAuditReport, max_bytes=eval_cfg.max_audit_json_bytes
            )
        except (EvaluationError, ComputeError) as exc:
            errors.append(f"Gate 1 invalid {TRANSFER_AUDIT_FILENAME}: {exc}")

    if report is None:
        return TransferVerificationResult(
            source_dataset=request.source_dataset,
            target_dataset=request.target_dataset,
            is_synthetic=request.synthetic,
            transfer_dir=live_transfer_dir,
            passed=False,
            predictions_row_count=0,
            bootstrap_row_count=0,
            concordance_row_count=0,
            transfer_overall_passed=None,
            dvc_status=dvc_status,
            audit_report=None,
            errors=tuple(errors) or ("Missing transfer_audit.json",),
            warnings=tuple(warnings),
        )

    if is_live and not report.passed:
        errors.append("Gate 1 transfer_audit.json records passed=False")

    loaded = inputs
    if loaded is None:
        try:
            loaded = load_transfer_inputs(request)
        except EvaluationError as exc:
            errors.append(f"Gate 1 upstream validation failed: {exc}")

    pred_table: pa.Table | None = None
    boot_table: pa.Table | None = None
    conc_table: pa.Table | None = None
    pred_sha = boot_sha = conc_sha = ""
    for path, lbl, target_var in (
        (pred_path, TRANSFER_PREDICTIONS_FILENAME, "pred"),
        (boot_path, TRANSFER_BOOTSTRAP_FILENAME, "boot"),
        (conc_path, TRANSFER_CONCORDANCE_FILENAME, "conc"),
    ):
        try:
            tbl, sha = read_bounded_eval_parquet_and_sha256(
                path, max_bytes=eval_cfg.max_parquet_bytes, label=lbl
            )
            if target_var == "pred":
                pred_table, pred_sha = tbl, sha
            elif target_var == "boot":
                boot_table, boot_sha = tbl, sha
            else:
                conc_table, conc_sha = tbl, sha
        except EvaluationError as exc:
            errors.append(f"Gate 1 unreadable {lbl}: {exc}")

    pred_schema_ok = False
    boot_schema_ok = False
    conc_schema_ok = False
    boot_rows: tuple[TransferBootstrapResult, ...] = ()
    conc_rows: tuple[ConcordanceAuditResult, ...] = ()

    if pred_table is not None:
        try:
            validate_arrow_schema_strict(
                pred_table, TRANSFER_PREDICTIONS_ARROW_SCHEMA, label=TRANSFER_PREDICTIONS_FILENAME
            )
            pred_schema_ok = True
        except EvaluationError as exc:
            errors.append(f"Gate 2 {exc}")

    if boot_table is not None:
        try:
            validate_arrow_schema_strict(
                boot_table, TRANSFER_BOOTSTRAP_ARROW_SCHEMA, label=TRANSFER_BOOTSTRAP_FILENAME
            )
            boot_rows = tuple(
                TransferBootstrapResult.model_validate(r) for r in boot_table.to_pylist()
            )
            boot_schema_ok = True
        except (EvaluationError, ValidationError, ValueError, TypeError) as exc:
            errors.append(f"Gate 2/3 invalid bootstrap rows: {exc}")

    if conc_table is not None:
        try:
            validate_arrow_schema_strict(
                conc_table, CONCORDANCE_ARROW_SCHEMA, label=TRANSFER_CONCORDANCE_FILENAME
            )
            conc_rows = tuple(
                ConcordanceAuditResult.model_validate(r) for r in conc_table.to_pylist()
            )
            conc_schema_ok = True
        except (EvaluationError, ValidationError, ValueError, TypeError) as exc:
            errors.append(f"Gate 2/3 invalid concordance rows: {exc}")

    pred_count = int(pred_table.num_rows) if pred_table is not None else 0
    if loaded is not None and pred_sha and boot_sha and conc_sha:
        _verify_transfer_gate1_parity(
            report=report,
            inputs=loaded,
            eval_cfg=eval_cfg,
            seed=cfg.seed,
            pred_sha=pred_sha,
            boot_sha=boot_sha,
            conc_sha=conc_sha,
            pred_count=pred_count,
            boot_count=len(boot_rows),
            conc_count=len(conc_rows),
            errors=errors,
        )

    # Gate 2/3 runs whenever all 3 tables have valid schemas — including 0-row tables.
    if (
        loaded is not None
        and pred_table is not None
        and pred_schema_ok
        and boot_schema_ok
        and conc_schema_ok
    ):
        _verify_transfer_gate2_gate3(
            pred_table=pred_table,
            boot_rows=boot_rows,
            conc_rows=conc_rows,
            inputs=loaded,
            eval_cfg=eval_cfg,
            errors=errors,
        )

    if run_recomputation and loaded is not None and pred_table is not None and not errors:
        _verify_transfer_gate4(
            report=report,
            pred_table=pred_table,
            boot_rows=boot_rows,
            conc_rows=conc_rows,
            inputs=loaded,
            eval_cfg=eval_cfg,
            errors=errors,
        )

    if check_dvc and is_live and not request.synthetic and cfg.splits is not None:
        dvc_status, dvc_warn = check_dvc_status(
            live_transfer_dir, timeout_seconds=cfg.splits.dvc_status_timeout_seconds
        )
        if dvc_warn is not None:
            warnings.append(dvc_warn)

    return TransferVerificationResult(
        source_dataset=request.source_dataset,
        target_dataset=request.target_dataset,
        is_synthetic=request.synthetic,
        transfer_dir=live_transfer_dir,
        passed=len(errors) == 0,
        predictions_row_count=pred_count,
        bootstrap_row_count=len(boot_rows),
        concordance_row_count=len(conc_rows),
        transfer_overall_passed=report.transfer_overall_passed,
        dvc_status=dvc_status,
        audit_report=report,
        errors=tuple(errors),
        warnings=tuple(warnings),
    )
