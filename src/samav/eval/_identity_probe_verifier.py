"""Closed-form Ridge probe computation, gating rollup & 4-gate verifier for P1-S16."""

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pyarrow as pa
from numpy.typing import NDArray
from pydantic import ValidationError

from samav.compute.runtime import read_bounded_json
from samav.config.schema import EvalConfig, SplitProtocol, TeacherMode
from samav.data.schemas import DvcStatus
from samav.data.verifier import check_dvc_status
from samav.errors import ComputeError, EvaluationError
from samav.eval._identity_probe_io import (
    MODALITY_ORDER,
    PER_SUBJECT_RECALL_ARROW_SCHEMA,
    PROBE_METRICS_ARROW_SCHEMA,
    IdentityProbeArtifactPaths,
    IdentityProbeRequest,
    LoadedIdentityProbeInputs,
    TrialDisjointFoldPlan,
    check_probe_dir_hierarchy,
    compute_probe_config_hash,
    load_identity_probe_inputs,
    resolve_identity_probe_modes,
    resolve_identity_probe_paths,
)
from samav.eval._io import (
    check_regular_bounded_file,
    read_bounded_eval_parquet_and_sha256,
    validate_arrow_schema_strict,
)
from samav.eval.schemas import (
    EVAL_PROTOCOLS,
    IDENTITY_PROBE_AUDIT_FILENAME,
    IDENTITY_PROBE_EXPECTED_FILES,
    PER_SUBJECT_RECALL_FILENAME,
    PROBE_METRICS_FILENAME,
    PROBE_STAGE_ORDER,
    TEACHER_CHECKPOINTS,
    IdentityProbeAuditReport,
    IdentityProbeMetricRow,
    IdentityProbeSummary,
    IdentityProbeVerificationResult,
    PerSubjectRecallRow,
)

_PendingSlice = tuple[
    Literal["raw", "normalized", "teacher_latent"],
    str,
    Literal["none", "vk", "final"],
    int,
    bool,
    "RidgeProbeOutput",
]


@dataclass(frozen=True, slots=True)
class RidgeProbeOutput:
    """Out-of-fold predictions and summary metrics from one L2-Ridge linear probe."""

    y_pred: NDArray[np.int64]
    top1_acc: float
    balanced_acc: float
    chance_acc: float
    chance_ratio: float
    per_subject_n_correct: dict[str, int]
    per_subject_recall: dict[str, float]
    per_subject_top_confused: dict[str, tuple[str, int]]


def run_ridge_linear_probe(
    *,
    x: NDArray[np.float64],
    fold_plan: TrialDisjointFoldPlan,
    ridge_alpha: float,
    zscore_eps: float,
) -> RidgeProbeOutput:
    """Fit closed-form float64 L2-Ridge multi-class linear probe across trial-disjoint folds."""
    n_rows = len(fold_plan.window_ids)
    n_classes = len(fold_plan.eligible_subjects)
    if x.ndim != 2 or x.shape[0] != n_rows or x.shape[1] < 1:
        msg = f"Probe feature matrix must have shape ({n_rows}, >=1), got {x.shape}"
        raise EvaluationError(msg)
    if not np.all(np.isfinite(x)):
        msg = "Probe feature matrix contains non-finite values (NaN/Inf)"
        raise EvaluationError(msg)
    if ridge_alpha <= 0.0 or not np.isfinite(ridge_alpha):
        msg = f"ridge_alpha must be positive and finite, got {ridge_alpha}"
        raise EvaluationError(msg)
    if zscore_eps <= 0.0 or not np.isfinite(zscore_eps):
        msg = f"zscore_eps must be positive and finite, got {zscore_eps}"
        raise EvaluationError(msg)

    n_feat = x.shape[1]
    y_true = fold_plan.y_true
    y_pred = np.full(n_rows, -1, dtype=np.int64)
    diag_idx = np.arange(n_feat, dtype=np.int64)

    for fold_k in range(fold_plan.effective_n_folds):
        tr = fold_plan.window_folds != fold_k
        te = ~tr
        x_tr = x[tr]
        x_te = x[te]
        mu = x_tr.mean(axis=0)
        sd = np.maximum(x_tr.std(axis=0, ddof=0), zscore_eps)
        z_tr = (x_tr - mu) / sd
        z_te = (x_te - mu) / sd

        z_tr_aug = np.empty((z_tr.shape[0], n_feat + 1), dtype=np.float64)
        z_tr_aug[:, :n_feat] = z_tr
        z_tr_aug[:, n_feat] = 1.0

        z_te_aug = np.empty((z_te.shape[0], n_feat + 1), dtype=np.float64)
        z_te_aug[:, :n_feat] = z_te
        z_te_aug[:, n_feat] = 1.0

        y_oh = np.zeros((z_tr.shape[0], n_classes), dtype=np.float64)
        y_oh[np.arange(z_tr.shape[0]), y_true[tr]] = 1.0

        gram = z_tr_aug.T @ z_tr_aug
        gram[diag_idx, diag_idx] += ridge_alpha  # Leave intercept gram[n_feat, n_feat] unpenalized.
        rhs = z_tr_aug.T @ y_oh
        try:
            weights = np.linalg.solve(gram, rhs)
        except np.linalg.LinAlgError:
            weights, _, _, _ = np.linalg.lstsq(gram, rhs, rcond=None)

        scores = z_te_aug @ weights
        if not np.all(np.isfinite(scores)):
            msg = f"Non-finite Ridge probe scores in fold {fold_k}"
            raise EvaluationError(msg)
        y_pred[te] = np.argmax(scores, axis=1).astype(np.int64)

    if np.any(y_pred < 0):
        msg = "Ridge probe left unassigned predictions"
        raise EvaluationError(msg)

    top1_acc = float(np.mean(y_pred == y_true))
    per_subj_correct: dict[str, int] = {}
    per_subj_recall: dict[str, float] = {}
    per_subj_confused: dict[str, tuple[str, int]] = {}
    recalls: list[float] = []

    for cls_idx, sid in enumerate(fold_plan.eligible_subjects):
        mask_c = y_true == cls_idx
        n_win_c = int(mask_c.sum())
        n_corr_c = int(np.sum(y_pred[mask_c] == cls_idx))
        rec_c = float(n_corr_c) / float(n_win_c)
        per_subj_correct[sid] = n_corr_c
        per_subj_recall[sid] = rec_c
        recalls.append(rec_c)
        if n_corr_c == n_win_c:
            per_subj_confused[sid] = ("none", 0)
        else:
            wrong_preds = y_pred[mask_c & (y_pred != cls_idx)]
            counts = np.bincount(wrong_preds, minlength=n_classes)
            best_confused_cls = int(np.argmax(counts))
            per_subj_confused[sid] = (
                fold_plan.eligible_subjects[best_confused_cls],
                int(counts[best_confused_cls]),
            )

    balanced_acc = float(np.mean(recalls))
    chance_acc = 1.0 / float(n_classes)
    chance_ratio = balanced_acc / chance_acc

    return RidgeProbeOutput(
        y_pred=y_pred,
        top1_acc=top1_acc,
        balanced_acc=balanced_acc,
        chance_acc=chance_acc,
        chance_ratio=chance_ratio,
        per_subject_n_correct=per_subj_correct,
        per_subject_recall=per_subj_recall,
        per_subject_top_confused=per_subj_confused,
    )


def _assemble_aligned_matrix(
    *,
    feature_map: dict[int, NDArray[np.float64]],
    window_ids: NDArray[np.int64],
    label: str,
) -> NDArray[np.float64]:
    try:
        rows = [feature_map[int(w)] for w in window_ids.tolist()]
    except KeyError as exc:
        msg = f"Missing feature vector for window_id={exc} in {label}"
        raise EvaluationError(msg) from exc
    return np.vstack(rows).astype(np.float64, copy=False)


def _build_recall_rows(
    *,
    protocol: SplitProtocol,
    stage: Literal["raw", "normalized", "teacher_latent"],
    representation: str,
    checkpoint_type: Literal["none", "vk", "final"],
    fold_plan: TrialDisjointFoldPlan,
    probe_out: RidgeProbeOutput,
) -> list[PerSubjectRecallRow]:
    return [
        PerSubjectRecallRow(
            protocol=protocol,
            stage=stage,
            representation=representation,
            checkpoint_type=checkpoint_type,
            subject_id=sid,
            n_trials=fold_plan.trials_per_subject[sid],
            n_windows=fold_plan.windows_per_subject[sid],
            n_correct=probe_out.per_subject_n_correct[sid],
            recall=probe_out.per_subject_recall[sid],
            top_confused_subject_id=probe_out.per_subject_top_confused[sid][0],
            top_confused_count=probe_out.per_subject_top_confused[sid][1],
        )
        for sid in fold_plan.eligible_subjects
    ]


def _compute_protocol_probe_rows(
    *,
    proto: SplitProtocol,
    inputs: LoadedIdentityProbeInputs,
    eval_cfg: EvalConfig,
    active_mods: list[str],
    centered_mods: list[str],
) -> tuple[list[IdentityProbeMetricRow], list[PerSubjectRecallRow], int, float, str | None]:
    fold_plan = inputs.fold_plans_by_protocol[proto]
    n_subj = len(fold_plan.eligible_subjects)
    n_skip = len(fold_plan.skipped_low_trial_subjects)
    n_win = len(fold_plan.window_ids)
    pending: list[_PendingSlice] = []
    recall_rows: list[PerSubjectRecallRow] = []

    for stage_name, prefix, mods, source_map in (
        ("raw", "raw_", active_mods, inputs.raw_features_by_mod),
        ("normalized", "norm_", centered_mods, inputs.centered_features_by_mod),
    ):
        stage_lit: Literal["raw", "normalized"] = "raw" if stage_name == "raw" else "normalized"
        for mod in mods:
            rep = f"{prefix}{mod}"
            feat_map = next(v for k, v in source_map.items() if k == mod)
            x_mat = _assemble_aligned_matrix(
                feature_map=feat_map,
                window_ids=fold_plan.window_ids,
                label=f"{proto}/{rep}",
            )
            out = run_ridge_linear_probe(
                x=x_mat,
                fold_plan=fold_plan,
                ridge_alpha=eval_cfg.probe_ridge_alpha,
                zscore_eps=eval_cfg.probe_zscore_eps,
            )
            pending.append((stage_lit, rep, "none", int(x_mat.shape[1]), False, out))
            recall_rows.extend(
                _build_recall_rows(
                    protocol=proto,
                    stage=stage_lit,
                    representation=rep,
                    checkpoint_type="none",
                    fold_plan=fold_plan,
                    probe_out=out,
                )
            )

    proto_min_folds: int | None = None
    proto_median_folds: float | None = None
    for mode in inputs.evaluated_modes:
        for ckpt in TEACHER_CHECKPOINTS:
            key = (proto, mode, ckpt)
            x_lat = _assemble_aligned_matrix(
                feature_map=inputs.latent_features[key],
                window_ids=fold_plan.window_ids,
                label=f"{proto}/{mode}/{ckpt}",
            )
            fid_map = inputs.latent_fold_ids[key]
            subj_fids: dict[str, set[int]] = defaultdict(set)
            for wid_val, sid in zip(
                fold_plan.window_ids.tolist(), fold_plan.subject_ids, strict=True
            ):
                subj_fids[sid].add(fid_map[int(wid_val)])
            distinct_counts = [len(subj_fids[s]) for s in fold_plan.eligible_subjects]
            min_distinct = min(distinct_counts)
            med_distinct = float(np.median(distinct_counts))
            if proto_min_folds is None:
                proto_min_folds = min_distinct
                proto_median_folds = med_distinct
            has_confound = min_distinct < 2
            out = run_ridge_linear_probe(
                x=x_lat,
                fold_plan=fold_plan,
                ridge_alpha=eval_cfg.probe_ridge_alpha,
                zscore_eps=eval_cfg.probe_zscore_eps,
            )
            pending.append(("teacher_latent", mode, ckpt, int(x_lat.shape[1]), has_confound, out))
            recall_rows.extend(
                _build_recall_rows(
                    protocol=proto,
                    stage="teacher_latent",
                    representation=mode,
                    checkpoint_type=ckpt,
                    fold_plan=fold_plan,
                    probe_out=out,
                )
            )

    if proto_min_folds is None or proto_median_folds is None:
        msg = f"No Stage 3 Teacher latent rows evaluated for protocol {proto!r}"
        raise EvaluationError(msg)

    warning: str | None = None
    if proto in eval_cfg.probe_gating_protocols and proto_min_folds < 2:
        warning = (
            f"Gating protocol {proto!r} has cross-fold checkpoint confound "
            f"(min_distinct_teacher_folds={proto_min_folds} < 2)"
        )

    raw_eeg_bal = next(
        out.balanced_acc
        for stage, rep, row_ckpt, _, _, out in pending
        if stage == "raw" and rep == "raw_eeg" and row_ckpt == "none"
    )
    metric_rows = [
        IdentityProbeMetricRow(
            protocol=proto,
            stage=stage,
            representation=rep,
            checkpoint_type=row_ckpt,
            feature_dim=fdim,
            n_subjects=n_subj,
            n_skipped_subjects=n_skip,
            n_trials=fold_plan.n_trials,
            n_windows=n_win,
            effective_n_folds=fold_plan.effective_n_folds,
            has_cross_fold_ckpt_confound=has_confound,
            top1_acc=out.top1_acc,
            balanced_acc=out.balanced_acc,
            chance_acc=out.chance_acc,
            chance_ratio=out.chance_ratio,
            suppression_vs_raw_eeg=(
                0.0 if (stage == "raw" and rep == "raw_eeg") else (raw_eeg_bal - out.balanced_acc)
            ),
        )
        for stage, rep, row_ckpt, fdim, has_confound, out in pending
    ]
    return metric_rows, recall_rows, proto_min_folds, proto_median_folds, warning


def compute_all_probe_rows(
    *,
    inputs: LoadedIdentityProbeInputs,
    eval_cfg: EvalConfig,
) -> tuple[
    tuple[IdentityProbeMetricRow, ...],
    tuple[PerSubjectRecallRow, ...],
    dict[SplitProtocol, int],
    dict[SplitProtocol, float],
    tuple[str, ...],
]:
    """Compute Stage 1/2/3 identity probe metrics and per-subject recalls across all protocols."""
    metric_rows: list[IdentityProbeMetricRow] = []
    recall_rows: list[PerSubjectRecallRow] = []
    min_folds_by_proto: dict[SplitProtocol, int] = {}
    median_folds_by_proto: dict[SplitProtocol, float] = {}
    extra_warnings: list[str] = []

    active_mods: list[str] = [m for m in MODALITY_ORDER if m in inputs.raw_features_by_mod]
    centered_mods: list[str] = [m for m in MODALITY_ORDER if m in inputs.centered_features_by_mod]

    for proto in EVAL_PROTOCOLS:
        p_metrics, p_recall, min_f, med_f, warn = _compute_protocol_probe_rows(
            proto=proto,
            inputs=inputs,
            eval_cfg=eval_cfg,
            active_mods=active_mods,
            centered_mods=centered_mods,
        )
        metric_rows.extend(p_metrics)
        recall_rows.extend(p_recall)
        min_folds_by_proto[proto] = min_f
        median_folds_by_proto[proto] = med_f
        if warn is not None:
            extra_warnings.append(warn)

    metric_rows.sort(
        key=lambda r: (r.protocol, PROBE_STAGE_ORDER[r.stage], r.representation, r.checkpoint_type)
    )
    recall_rows.sort(
        key=lambda r: (
            r.protocol,
            PROBE_STAGE_ORDER[r.stage],
            r.representation,
            r.checkpoint_type,
            r.subject_id,
        )
    )
    return (
        tuple(metric_rows),
        tuple(recall_rows),
        min_folds_by_proto,
        median_folds_by_proto,
        tuple(extra_warnings),
    )


def evaluate_gating_rollup(
    *,
    metric_rows: Sequence[IdentityProbeMetricRow],
    gating_modes: tuple[TeacherMode, ...],
    eval_cfg: EvalConfig,
) -> tuple[IdentityProbeSummary, bool, bool, bool]:
    """Roll up Stage 3 gated slices into Option 1A suppression and diagnostic cap verdicts."""
    gating_mode_set = set(gating_modes)
    gating_proto_set = set(eval_cfg.probe_gating_protocols)
    gating_ckpt_set = set(eval_cfg.gating_checkpoints)
    gated = sorted(
        [
            r
            for r in metric_rows
            if r.stage == "teacher_latent"
            and r.representation in gating_mode_set
            and r.protocol in gating_proto_set
            and r.checkpoint_type in gating_ckpt_set
        ],
        key=lambda r: (r.protocol, r.representation, r.checkpoint_type),
    )
    if not gated:
        msg = (
            "No Stage 3 identity probe rows matched gating criteria "
            f"(modes={gating_modes}, protocols={eval_cfg.probe_gating_protocols}, "
            f"checkpoints={eval_cfg.gating_checkpoints})"
        )
        raise EvaluationError(msg)

    supp_passed = 0
    cap_passed = 0
    failed_supp: list[str] = []
    failed_cap: list[str] = []
    for row in gated:
        label = f"{row.protocol}/{row.representation}/{row.checkpoint_type}"
        if row.suppression_vs_raw_eeg > eval_cfg.probe_min_suppression_delta:
            supp_passed += 1
        else:
            failed_supp.append(label)
        if row.balanced_acc <= eval_cfg.probe_max_latent_balanced_acc:
            cap_passed += 1
        else:
            failed_cap.append(label)

    total = len(gated)
    bal_vals = [r.balanced_acc for r in gated]
    supp_vals = [r.suppression_vs_raw_eeg for r in gated]
    supp_ok = supp_passed == total
    cap_ok = cap_passed == total
    overall_ok = supp_ok and (not eval_cfg.probe_require_below_cap or cap_ok)

    summary = IdentityProbeSummary(
        suppression_checks_passed=supp_passed,
        suppression_checks_total=total,
        below_cap_checks_passed=cap_passed,
        below_cap_checks_total=total,
        failed_suppression_slices=tuple(failed_supp),
        failed_below_cap_slices=tuple(failed_cap),
        best_gated_balanced_acc=min(bal_vals),
        worst_gated_balanced_acc=max(bal_vals),
        best_gated_suppression_vs_raw_eeg=max(supp_vals),
        worst_gated_suppression_vs_raw_eeg=min(supp_vals),
    )
    return summary, supp_ok, cap_ok, overall_ok


def _check_metrics_and_recall_invariants(
    *,
    metric_rows: tuple[IdentityProbeMetricRow, ...],
    recall_rows: tuple[PerSubjectRecallRow, ...],
    report: IdentityProbeAuditReport,
    eval_cfg: EvalConfig,
    errors: list[str],
) -> None:
    expected_m_order = sorted(
        metric_rows,
        key=lambda r: (r.protocol, PROBE_STAGE_ORDER[r.stage], r.representation, r.checkpoint_type),
    )
    if list(metric_rows) != expected_m_order:
        errors.append("probe_metrics.parquet is not canonically sorted")

    expected_r_order = sorted(
        recall_rows,
        key=lambda r: (
            r.protocol,
            PROBE_STAGE_ORDER[r.stage],
            r.representation,
            r.checkpoint_type,
            r.subject_id,
        ),
    )
    if list(recall_rows) != expected_r_order:
        errors.append("per_subject_recall.parquet is not canonically sorted")

    recall_by_slice: dict[tuple[str, str, str, str], list[PerSubjectRecallRow]] = defaultdict(list)
    for r in recall_rows:
        recall_by_slice[(r.protocol, r.stage, r.representation, r.checkpoint_type)].append(r)

    raw_eeg_by_proto: dict[str, float] = {}
    for m in metric_rows:
        if m.stage == "raw" and m.representation == "raw_eeg" and m.checkpoint_type == "none":
            raw_eeg_by_proto[m.protocol] = m.balanced_acc

    atol = eval_cfg.metric_verify_atol
    for m in metric_rows:
        slice_key = (m.protocol, m.stage, m.representation, m.checkpoint_type)
        sub_rows = recall_by_slice.get(slice_key, [])
        if len(sub_rows) != m.n_subjects:
            errors.append(
                f"Per-subject recall row count mismatch for {slice_key}: "
                f"{len(sub_rows)} != {m.n_subjects}"
            )
            continue
        mean_rec = float(np.mean([r.recall for r in sub_rows]))
        if abs(m.balanced_acc - mean_rec) > atol:
            errors.append(
                f"balanced_acc mismatch vs mean recall for {slice_key}: "
                f"{m.balanced_acc} != {mean_rec}"
            )
        exp_chance = 1.0 / float(m.n_subjects)
        if abs(m.chance_acc - exp_chance) > atol:
            errors.append(f"chance_acc mismatch for {slice_key}: {m.chance_acc} != {exp_chance}")
        exp_ratio = m.balanced_acc / exp_chance
        if abs(m.chance_ratio - exp_ratio) > atol:
            errors.append(f"chance_ratio mismatch for {slice_key}: {m.chance_ratio} != {exp_ratio}")
        if m.protocol in raw_eeg_by_proto:
            exp_supp = (
                0.0
                if (m.stage == "raw" and m.representation == "raw_eeg")
                else (raw_eeg_by_proto[m.protocol] - m.balanced_acc)
            )
            if abs(m.suppression_vs_raw_eeg - exp_supp) > atol:
                errors.append(
                    f"suppression_vs_raw_eeg mismatch for {slice_key}: "
                    f"{m.suppression_vs_raw_eeg} != {exp_supp}"
                )

    try:
        summary, supp_ok, cap_ok, overall_ok = evaluate_gating_rollup(
            metric_rows=metric_rows,
            gating_modes=report.gating_modes,
            eval_cfg=eval_cfg,
        )
    except EvaluationError as exc:
        errors.append(str(exc))
        return
    if summary != report.summary:
        errors.append("IdentityProbeSummary mismatch against recomputed gating rollup")
    if (
        supp_ok != report.suppression_vs_raw_passed
        or cap_ok != report.latent_id_below_cap_passed
        or overall_ok != report.identity_probe_overall_passed
    ):
        errors.append("Identity probe boolean verdict mismatch against recomputed rollup")


def _check_audit_provenance_and_config(
    *,
    report: IdentityProbeAuditReport,
    resolved_inputs: LoadedIdentityProbeInputs,
    eval_cfg: EvalConfig,
    seed: int,
    metrics_sha: str,
    recall_sha: str,
    metrics_count: int,
    recall_count: int,
    is_live: bool,
    errors: list[str],
) -> None:
    if is_live and not report.passed:
        errors.append(f"{IDENTITY_PROBE_AUDIT_FILENAME} records passed=False")
    if metrics_sha != report.probe_metrics_sha256:
        errors.append("probe_metrics.parquet SHA-256 mismatch against audit report")
    if recall_sha != report.per_subject_recall_sha256:
        errors.append("per_subject_recall.parquet SHA-256 mismatch against audit report")
    if metrics_count != report.probe_metrics_row_count:
        errors.append("probe_metrics_row_count mismatch against audit report")
    if recall_count != report.per_subject_recall_row_count:
        errors.append("per_subject_recall_row_count mismatch against audit report")

    exp_cfg_hash = compute_probe_config_hash(
        eval_cfg=eval_cfg,
        seed=seed,
        dataset=resolved_inputs.dataset,
        evaluated_modes=resolved_inputs.evaluated_modes,
        trainer=resolved_inputs.trainer,
    )
    if report.probe_config_hash != exp_cfg_hash:
        errors.append("probe_config_hash mismatch against current config/seed/modes/trainer")

    field_checks: tuple[tuple[str, object, object], ...] = (
        ("dataset", report.dataset, resolved_inputs.dataset),
        ("is_synthetic", report.is_synthetic, resolved_inputs.is_synthetic),
        ("trainer", report.trainer, resolved_inputs.trainer),
        ("evaluated_modes", report.evaluated_modes, resolved_inputs.evaluated_modes),
        ("gating_modes", report.gating_modes, resolved_inputs.gating_modes),
        ("manifest_sha256", report.manifest_sha256, resolved_inputs.manifest_sha256),
        (
            "split_sha256_by_protocol",
            report.split_sha256_by_protocol,
            resolved_inputs.split_sha256_by_protocol,
        ),
        (
            "teacher_audit_sha256_by_mode",
            report.teacher_audit_sha256_by_mode,
            resolved_inputs.teacher_audit_sha256_by_mode,
        ),
        (
            "teacher_latents_sha256_by_mode",
            report.teacher_latents_sha256_by_mode,
            resolved_inputs.teacher_latents_sha256_by_mode,
        ),
        ("modality_provenance", report.modality_provenance, resolved_inputs.modality_provenance),
        ("probe_n_folds", report.probe_n_folds, eval_cfg.probe_n_folds),
        ("probe_ridge_alpha", report.probe_ridge_alpha, eval_cfg.probe_ridge_alpha),
        ("probe_zscore_eps", report.probe_zscore_eps, eval_cfg.probe_zscore_eps),
        (
            "probe_min_suppression_delta",
            report.probe_min_suppression_delta,
            eval_cfg.probe_min_suppression_delta,
        ),
        (
            "probe_max_latent_balanced_acc",
            report.probe_max_latent_balanced_acc,
            eval_cfg.probe_max_latent_balanced_acc,
        ),
        (
            "probe_gating_protocols",
            report.probe_gating_protocols,
            eval_cfg.probe_gating_protocols,
        ),
        (
            "probe_require_below_cap",
            report.probe_require_below_cap,
            eval_cfg.probe_require_below_cap,
        ),
        ("gating_checkpoints", report.gating_checkpoints, eval_cfg.gating_checkpoints),
        ("seed", report.seed, seed),
        (
            "eligible_subjects_by_protocol",
            report.eligible_subjects_by_protocol,
            {
                p: len(resolved_inputs.fold_plans_by_protocol[p].eligible_subjects)
                for p in EVAL_PROTOCOLS
            },
        ),
        (
            "eligible_windows_by_protocol",
            report.eligible_windows_by_protocol,
            {p: len(resolved_inputs.fold_plans_by_protocol[p].window_ids) for p in EVAL_PROTOCOLS},
        ),
        (
            "effective_folds_by_protocol",
            report.effective_folds_by_protocol,
            {
                p: resolved_inputs.fold_plans_by_protocol[p].effective_n_folds
                for p in EVAL_PROTOCOLS
            },
        ),
        (
            "skipped_low_trial_subjects_by_protocol",
            report.skipped_low_trial_subjects_by_protocol,
            {
                p: resolved_inputs.fold_plans_by_protocol[p].skipped_low_trial_subjects
                for p in EVAL_PROTOCOLS
            },
        ),
    )
    for field_name, actual, expected in field_checks:
        if actual != expected:
            errors.append(f"Audit {field_name} mismatch: got {actual!r}, expected {expected!r}")


def _compare_recomputed_rows(
    *,
    actual_metrics: tuple[IdentityProbeMetricRow, ...],
    expected_metrics: tuple[IdentityProbeMetricRow, ...],
    actual_recall: tuple[PerSubjectRecallRow, ...],
    expected_recall: tuple[PerSubjectRecallRow, ...],
    atol: float,
    errors: list[str],
) -> None:
    if len(actual_metrics) != len(expected_metrics):
        errors.append(
            f"Recomputed probe_metrics row count mismatch: "
            f"{len(actual_metrics)} != {len(expected_metrics)}"
        )
    else:
        for act, exp in zip(actual_metrics, expected_metrics, strict=True):
            if (
                act.protocol != exp.protocol
                or act.stage != exp.stage
                or act.representation != exp.representation
                or act.checkpoint_type != exp.checkpoint_type
                or act.feature_dim != exp.feature_dim
                or act.n_subjects != exp.n_subjects
                or act.n_skipped_subjects != exp.n_skipped_subjects
                or act.n_trials != exp.n_trials
                or act.n_windows != exp.n_windows
                or act.effective_n_folds != exp.effective_n_folds
                or act.has_cross_fold_ckpt_confound != exp.has_cross_fold_ckpt_confound
            ):
                errors.append(
                    f"Recomputed metadata mismatch at {act.protocol}/{act.stage}/"
                    f"{act.representation}/{act.checkpoint_type}"
                )
                break
            for field_name in (
                "top1_acc",
                "balanced_acc",
                "chance_acc",
                "chance_ratio",
                "suppression_vs_raw_eeg",
            ):
                if abs(getattr(act, field_name) - getattr(exp, field_name)) > atol:
                    errors.append(
                        f"Recomputed {field_name} mismatch at {act.protocol}/"
                        f"{act.representation}/{act.checkpoint_type}"
                    )
                    break

    if len(actual_recall) != len(expected_recall):
        errors.append(
            f"Recomputed per_subject_recall row count mismatch: "
            f"{len(actual_recall)} != {len(expected_recall)}"
        )
    else:
        for act_r, exp_r in zip(actual_recall, expected_recall, strict=True):
            if (
                act_r.protocol != exp_r.protocol
                or act_r.stage != exp_r.stage
                or act_r.representation != exp_r.representation
                or act_r.checkpoint_type != exp_r.checkpoint_type
                or act_r.subject_id != exp_r.subject_id
                or act_r.n_trials != exp_r.n_trials
                or act_r.n_windows != exp_r.n_windows
                or act_r.n_correct != exp_r.n_correct
                or act_r.top_confused_subject_id != exp_r.top_confused_subject_id
                or act_r.top_confused_count != exp_r.top_confused_count
                or abs(act_r.recall - exp_r.recall) > atol
            ):
                errors.append(
                    f"Recomputed per_subject_recall mismatch at {act_r.protocol}/"
                    f"{act_r.representation}/{act_r.checkpoint_type}/{act_r.subject_id}"
                )
                break


def _load_persisted_probe_artifacts(
    *,
    is_live: bool,
    probe_dir: Path,
    metrics_path: Path,
    recall_path: Path,
    audit_path: Path | None,
    candidate_report: IdentityProbeAuditReport | None,
    eval_cfg: EvalConfig,
    errors: list[str],
) -> tuple[
    IdentityProbeAuditReport | None,
    tuple[IdentityProbeMetricRow, ...],
    tuple[PerSubjectRecallRow, ...],
    str,
    str,
]:
    if is_live:
        present = {p.name for p in probe_dir.iterdir()}
        missing_files = sorted(IDENTITY_PROBE_EXPECTED_FILES - present)
        extra_files = sorted(present - IDENTITY_PROBE_EXPECTED_FILES)
        if missing_files:
            errors.append(f"Missing expected artifact(s): {missing_files}")
        if extra_files:
            errors.append(f"Unexpected orphan file(s) in probe_dir: {extra_files}")

    report = candidate_report
    if report is None:
        if audit_path is None:
            errors.append("Missing audit report and audit_path")
        else:
            try:
                check_regular_bounded_file(
                    audit_path,
                    max_bytes=eval_cfg.max_audit_json_bytes,
                    label=IDENTITY_PROBE_AUDIT_FILENAME,
                )
                report = read_bounded_json(
                    audit_path,
                    IdentityProbeAuditReport,
                    max_bytes=eval_cfg.max_audit_json_bytes,
                )
            except (EvaluationError, ComputeError) as exc:
                errors.append(f"Invalid {IDENTITY_PROBE_AUDIT_FILENAME}: {exc}")

    metric_rows: tuple[IdentityProbeMetricRow, ...] = ()
    recall_rows: tuple[PerSubjectRecallRow, ...] = ()
    metrics_sha = ""
    recall_sha = ""
    try:
        m_table, metrics_sha = read_bounded_eval_parquet_and_sha256(
            metrics_path,
            max_bytes=eval_cfg.max_parquet_bytes,
            label=PROBE_METRICS_FILENAME,
        )
        validate_arrow_schema_strict(
            m_table, PROBE_METRICS_ARROW_SCHEMA, label=PROBE_METRICS_FILENAME
        )
        metric_rows = tuple(IdentityProbeMetricRow.model_validate(r) for r in m_table.to_pylist())
    except (EvaluationError, ValidationError, ValueError, pa.ArrowException, OSError) as exc:
        errors.append(f"Invalid {PROBE_METRICS_FILENAME}: {exc}")

    try:
        r_table, recall_sha = read_bounded_eval_parquet_and_sha256(
            recall_path,
            max_bytes=eval_cfg.max_parquet_bytes,
            label=PER_SUBJECT_RECALL_FILENAME,
        )
        validate_arrow_schema_strict(
            r_table, PER_SUBJECT_RECALL_ARROW_SCHEMA, label=PER_SUBJECT_RECALL_FILENAME
        )
        recall_rows = tuple(PerSubjectRecallRow.model_validate(r) for r in r_table.to_pylist())
    except (EvaluationError, ValidationError, ValueError, pa.ArrowException, OSError) as exc:
        errors.append(f"Invalid {PER_SUBJECT_RECALL_FILENAME}: {exc}")
    return report, metric_rows, recall_rows, metrics_sha, recall_sha


def evaluate_identity_probe_dir(
    *,
    request: IdentityProbeRequest,
    inputs: LoadedIdentityProbeInputs | None = None,
    candidate_report: IdentityProbeAuditReport | None = None,
    artifact_paths: IdentityProbeArtifactPaths | None = None,
    run_recomputation: bool = True,
    check_dvc: bool = True,
) -> IdentityProbeVerificationResult:
    """Execute read-only 4-gate verification on staged or persisted identity-probe outputs."""
    cfg = request.config
    if cfg.eval is None or cfg.dataset is None or cfg.splits is None:
        msg = "SamavConfig requires dataset, splits, and eval sections"
        raise EvaluationError(msg)
    eval_cfg = cfg.eval
    splits_cfg = cfg.splits
    evaluated_modes = resolve_identity_probe_modes(dataset_cfg=cfg.dataset, modes=request.modes)
    paths = resolve_identity_probe_paths(
        config=cfg,
        dataset=request.dataset,
        synthetic=request.synthetic,
        data_dir=request.data_dir,
        probe_dir=request.probe_dir,
    )
    errors: list[str] = []
    warnings: list[str] = []
    dvc_status: DvcStatus = "skipped"
    is_live = artifact_paths is None

    try:
        check_probe_dir_hierarchy(paths.probe_dir)
    except EvaluationError as exc:
        return IdentityProbeVerificationResult(
            dataset=request.dataset,
            evaluated_modes=evaluated_modes,
            is_synthetic=request.synthetic,
            probe_dir=paths.probe_dir,
            passed=False,
            probe_metrics_row_count=0,
            per_subject_recall_row_count=0,
            dvc_status=dvc_status,
            errors=(str(exc),),
        )

    if is_live and not paths.probe_dir.is_dir():
        return IdentityProbeVerificationResult(
            dataset=request.dataset,
            evaluated_modes=evaluated_modes,
            is_synthetic=request.synthetic,
            probe_dir=paths.probe_dir,
            passed=False,
            probe_metrics_row_count=0,
            per_subject_recall_row_count=0,
            dvc_status=dvc_status,
            errors=(f"Missing identity probe output directory: {paths.probe_dir}",),
        )

    report, metric_rows, recall_rows, metrics_sha, recall_sha = _load_persisted_probe_artifacts(
        is_live=is_live,
        probe_dir=paths.probe_dir,
        metrics_path=(
            paths.probe_dir / PROBE_METRICS_FILENAME
            if artifact_paths is None
            else artifact_paths.metrics_path
        ),
        recall_path=(
            paths.probe_dir / PER_SUBJECT_RECALL_FILENAME
            if artifact_paths is None
            else artifact_paths.recall_path
        ),
        audit_path=(
            paths.probe_dir / IDENTITY_PROBE_AUDIT_FILENAME
            if artifact_paths is None
            else artifact_paths.audit_path
        ),
        candidate_report=candidate_report,
        eval_cfg=eval_cfg,
        errors=errors,
    )

    resolved_inputs = inputs
    if resolved_inputs is None and not errors:
        try:
            resolved_inputs = load_identity_probe_inputs(request)
        except EvaluationError as exc:
            errors.append(str(exc))

    if report is not None and not errors and resolved_inputs is not None:
        _check_audit_provenance_and_config(
            report=report,
            resolved_inputs=resolved_inputs,
            eval_cfg=eval_cfg,
            seed=cfg.seed,
            metrics_sha=metrics_sha,
            recall_sha=recall_sha,
            metrics_count=len(metric_rows),
            recall_count=len(recall_rows),
            is_live=is_live,
            errors=errors,
        )
        _check_metrics_and_recall_invariants(
            metric_rows=metric_rows,
            recall_rows=recall_rows,
            report=report,
            eval_cfg=eval_cfg,
            errors=errors,
        )
        if run_recomputation and not errors:
            try:
                exp_metrics, exp_recall, exp_min_f, exp_med_f, _ = compute_all_probe_rows(
                    inputs=resolved_inputs,
                    eval_cfg=eval_cfg,
                )
                _compare_recomputed_rows(
                    actual_metrics=metric_rows,
                    expected_metrics=exp_metrics,
                    actual_recall=recall_rows,
                    expected_recall=exp_recall,
                    atol=eval_cfg.metric_verify_atol,
                    errors=errors,
                )
                if exp_min_f != report.min_distinct_teacher_folds_by_protocol:
                    errors.append("min_distinct_teacher_folds_by_protocol mismatch")
                if exp_med_f != report.median_distinct_teacher_folds_by_protocol:
                    errors.append("median_distinct_teacher_folds_by_protocol mismatch")
            except EvaluationError as exc:
                errors.append(f"Recomputation failed: {exc}")

    if check_dvc and not request.synthetic and is_live and paths.probe_dir.is_dir():
        dvc_status, dvc_warn = check_dvc_status(
            paths.probe_dir, timeout_seconds=splits_cfg.dvc_status_timeout_seconds
        )
        if dvc_warn:
            warnings.append(dvc_warn)

    return IdentityProbeVerificationResult(
        dataset=request.dataset,
        evaluated_modes=evaluated_modes,
        is_synthetic=request.synthetic,
        probe_dir=paths.probe_dir,
        passed=(len(errors) == 0),
        probe_metrics_row_count=len(metric_rows),
        per_subject_recall_row_count=len(recall_rows),
        identity_probe_overall_passed=(
            report.identity_probe_overall_passed if report is not None else None
        ),
        dvc_status=dvc_status,
        audit_report=report,
        errors=tuple(errors),
        warnings=tuple(warnings),
    )
