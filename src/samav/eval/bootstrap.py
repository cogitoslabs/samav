"""Generic paired subject-level cluster bootstrap engine (zero torch/scipy/sklearn/pandas)."""

import math
from dataclasses import dataclass
from typing import Final

import numpy as np
import pyarrow as pa
from numpy.typing import NDArray

from samav.config.schema import (
    MAX_SEED,
    BaselineTarget,
    CheckpointType,
    EvalConfig,
    EvalMetricName,
    EvalModelName,
    SplitProtocol,
)
from samav.errors import EvaluationError
from samav.eval._io import EvalInputs, assert_oof_column_types, filter_oof_slice
from samav.eval._metrics import (
    auroc_f64,
    balanced_accuracy_from_counts,
    confusion_counts_per_subject,
    macro_f1_from_counts,
    validate_binary_int_array,
    validate_probability_array,
    weighted_auroc_batch,
)
from samav.eval.schemas import (
    EVAL_PROTOCOLS,
    EVAL_TARGETS,
    TEACHER_CHECKPOINTS,
    TEACHER_MODE_TO_MODEL_NAME,
    BootstrapComparisonResult,
)

PROTOCOL_SEED_OFFSET: Final[dict[SplitProtocol, int]] = {
    "loso": 0,
    "lso": 10_000,
    "bi_disjoint": 20_000,
}


@dataclass(frozen=True, slots=True)
class PairedBootstrapRequest:
    """Model-agnostic aligned test-fold predictions for one paired comparison slice."""

    protocol: SplitProtocol
    checkpoint_type: CheckpointType
    candidate_model: EvalModelName
    reference_model: EvalModelName
    target: BaselineTarget
    fold_ids: NDArray[np.int64]
    window_ids: NDArray[np.int64]
    subject_ids: tuple[str, ...]
    y_true: NDArray[np.int64]
    cand_y_prob: NDArray[np.float64]
    cand_y_pred: NDArray[np.int64]
    ref_y_prob: NDArray[np.float64]
    ref_y_pred: NDArray[np.int64]
    metrics: tuple[EvalMetricName, ...]
    n_bootstrap: int
    chunk_size: int
    ci_level: float
    min_valid_replicate_ratio: float
    seed: int
    is_gating_slice: tuple[bool, ...] | None = None
    expected_test_pairs: frozenset[tuple[int, int]] | None = None
    reference_auroc_cache: (
        dict[tuple[str, ...], tuple[NDArray[np.bool_], NDArray[np.float64]]] | None
    ) = None
    weight_matrix: NDArray[np.int64] | None = None


def build_subject_weight_matrix(
    n_subjects: int,
    n_bootstrap: int,
    *,
    seed: int,
    protocol: SplitProtocol,
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Build deterministic per-protocol subject draws and multiplicity matrix ``W (B, M)``."""
    if n_subjects < 2:
        msg = f"Subject-level bootstrap requires >= 2 subjects, got {n_subjects}"
        raise EvaluationError(msg)
    if n_bootstrap < 1:
        msg = f"n_bootstrap must be >= 1, got {n_bootstrap}"
        raise EvaluationError(msg)
    if isinstance(seed, bool) or not (0 <= seed <= MAX_SEED):
        msg = f"seed must be an int in [0, {MAX_SEED}], got {seed!r}"
        raise EvaluationError(msg)

    protocol_seed = (seed + PROTOCOL_SEED_OFFSET[protocol]) % (MAX_SEED + 1)
    rng = np.random.default_rng(protocol_seed)
    draws = rng.integers(0, n_subjects, size=(n_bootstrap, n_subjects), dtype=np.int64)
    weights = np.zeros((n_bootstrap, n_subjects), dtype=np.int64)
    row_idx = np.arange(n_bootstrap, dtype=np.int64)[:, None]
    np.add.at(weights, (row_idx, draws), 1)
    return draws, weights


def index_subjects_and_weights(
    subject_ids: tuple[str, ...],
    *,
    n_bootstrap: int,
    seed: int,
    protocol: SplitProtocol,
    weight_matrix: NDArray[np.int64] | None = None,
    label: str,
) -> tuple[tuple[str, ...], NDArray[np.int64], NDArray[np.int64]]:
    """Map sorted unique subject_ids to indices and validate or build ``W (B, M)``."""
    sorted_subjects = tuple(sorted(set(subject_ids)))
    n_subjects = len(sorted_subjects)
    if n_subjects < 2:
        msg = f"{label} requires >= 2 unique subjects, got {n_subjects}"
        raise EvaluationError(msg)
    subj_to_idx = {s: idx for idx, s in enumerate(sorted_subjects)}
    subj_idx = np.array([subj_to_idx[s] for s in subject_ids], dtype=np.int64)
    if weight_matrix is not None:
        if weight_matrix.shape != (n_bootstrap, n_subjects):
            msg = (
                f"Provided weight_matrix shape {weight_matrix.shape} != "
                f"expected ({n_bootstrap}, {n_subjects})"
            )
            raise EvaluationError(msg)
        return sorted_subjects, subj_idx, weight_matrix
    _, weights = build_subject_weight_matrix(
        n_subjects,
        n_bootstrap,
        seed=seed,
        protocol=protocol,
    )
    return sorted_subjects, subj_idx, weights


def _validate_request(request: PairedBootstrapRequest) -> None:
    n = int(request.window_ids.shape[0])
    if n < 2:
        msg = f"Paired bootstrap requires >= 2 aligned windows, got {n}"
        raise EvaluationError(msg)
    if (
        request.fold_ids.shape != (n,)
        or len(request.subject_ids) != n
        or request.y_true.shape != (n,)
        or request.cand_y_prob.shape != (n,)
        or request.cand_y_pred.shape != (n,)
        or request.ref_y_prob.shape != (n,)
        or request.ref_y_pred.shape != (n,)
    ):
        msg = "Paired bootstrap arrays must all share equal 1D length"
        raise EvaluationError(msg)

    win_list = [int(w) for w in request.window_ids.tolist()]
    if len(set(win_list)) != n:
        msg = f"Duplicate window_id detected in {request.protocol}/{request.target}"
        raise EvaluationError(msg)

    if request.expected_test_pairs is not None:
        observed_pairs = frozenset(
            zip((int(f) for f in request.fold_ids.tolist()), win_list, strict=True)
        )
        if observed_pairs != request.expected_test_pairs:
            msg = (
                f"OOF (fold_id, window_id) set mismatch for {request.protocol}/{request.target}: "
                f"observed={len(observed_pairs)} vs split_test={len(request.expected_test_pairs)}"
            )
            raise EvaluationError(msg)

    validate_binary_int_array(request.y_true, name="y_true")
    validate_binary_int_array(request.cand_y_pred, name="cand_y_pred")
    validate_binary_int_array(request.ref_y_pred, name="ref_y_pred")
    validate_probability_array(request.cand_y_prob, name="cand_y_prob")
    validate_probability_array(request.ref_y_prob, name="ref_y_prob")

    n_pos = int(np.sum(request.y_true == 1))
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        msg = (
            f"Pooled y_true must contain both classes for {request.protocol}/{request.target}, "
            f"got n_pos={n_pos}, n_neg={n_neg}"
        )
        raise EvaluationError(msg)


def _point_score_from_counts(metric: EvalMetricName, counts: NDArray[np.int64]) -> float:
    total_counts = np.sum(counts, axis=0)
    if metric == "balanced_accuracy":
        return float(balanced_accuracy_from_counts(total_counts))
    return float(macro_f1_from_counts(total_counts))


def _compute_bootstrap_metric_scores(
    *,
    request: PairedBootstrapRequest,
    metric: EvalMetricName,
    subj_idx: NDArray[np.int64],
    c_cand: NDArray[np.int64],
    c_ref: NDArray[np.int64],
    agg_cand: NDArray[np.int64],
    agg_ref: NDArray[np.int64],
    weights: NDArray[np.int64],
    valid_mask: NDArray[np.bool_],
) -> tuple[float, float, NDArray[np.float64], NDArray[np.float64]]:
    if metric == "auroc":
        cand_score = auroc_f64(request.y_true, request.cand_y_prob)
        ref_score = auroc_f64(request.y_true, request.ref_y_prob)
        w_valid = weights[valid_mask]
        cand_rep = weighted_auroc_batch(
            request.y_true,
            request.cand_y_prob,
            subj_idx,
            w_valid,
            chunk_size=request.chunk_size,
        )
        cache_key = (request.protocol, request.reference_model, request.target)
        cached = (
            request.reference_auroc_cache.get(cache_key)
            if request.reference_auroc_cache is not None
            else None
        )
        if cached is not None and np.array_equal(cached[0], valid_mask):
            ref_rep = cached[1]
        else:
            ref_rep = weighted_auroc_batch(
                request.y_true,
                request.ref_y_prob,
                subj_idx,
                w_valid,
                chunk_size=request.chunk_size,
            )
            if request.reference_auroc_cache is not None:
                request.reference_auroc_cache[cache_key] = (valid_mask, ref_rep)
        return cand_score, ref_score, cand_rep, ref_rep

    cand_score = _point_score_from_counts(metric, c_cand)
    ref_score = _point_score_from_counts(metric, c_ref)
    if metric == "balanced_accuracy":
        return (
            cand_score,
            ref_score,
            balanced_accuracy_from_counts(agg_cand[valid_mask]),
            balanced_accuracy_from_counts(agg_ref[valid_mask]),
        )
    return (
        cand_score,
        ref_score,
        macro_f1_from_counts(agg_cand[valid_mask]),
        macro_f1_from_counts(agg_ref[valid_mask]),
    )


def _run_paired_bootstrap_core(
    request: PairedBootstrapRequest,
    *,
    warnings: list[str] | None = None,
) -> tuple[tuple[BootstrapComparisonResult, float, float], ...]:
    """Compute paired bootstrap results along with each candidate's own [ci_low, ci_high]."""
    if not request.metrics:
        msg = "PairedBootstrapRequest.metrics must be non-empty"
        raise EvaluationError(msg)
    if request.is_gating_slice is not None and len(request.is_gating_slice) != len(request.metrics):
        msg = "is_gating_slice length must match metrics length"
        raise EvaluationError(msg)

    _validate_request(request)
    sorted_subjects, subj_idx, weights = index_subjects_and_weights(
        request.subject_ids,
        n_bootstrap=request.n_bootstrap,
        seed=request.seed,
        protocol=request.protocol,
        weight_matrix=request.weight_matrix,
        label="Paired bootstrap",
    )
    n_subjects = len(sorted_subjects)
    n_windows = int(request.window_ids.shape[0])

    c_cand = confusion_counts_per_subject(
        request.y_true, request.cand_y_pred, subj_idx, n_subjects=n_subjects
    )
    c_ref = confusion_counts_per_subject(
        request.y_true, request.ref_y_pred, subj_idx, n_subjects=n_subjects
    )
    agg_cand = weights @ c_cand
    agg_ref = weights @ c_ref

    pos_b = agg_cand[:, 0] + agg_cand[:, 3]
    neg_b = agg_cand[:, 2] + agg_cand[:, 1]
    valid_mask = (pos_b > 0) & (neg_b > 0)
    valid_replicates = int(np.sum(valid_mask))
    if valid_replicates < 1:
        msg = (
            f"Zero valid 2-class bootstrap replicates for "
            f"{request.protocol}/{request.checkpoint_type}/{request.reference_model}/{request.target}"
        )
        raise EvaluationError(msg)

    min_valid_req = math.ceil(request.min_valid_replicate_ratio * request.n_bootstrap)
    alpha_half = 50.0 * (1.0 - request.ci_level)
    results: list[tuple[BootstrapComparisonResult, float, float]] = []

    for metric_idx, metric in enumerate(request.metrics):
        is_gating = (
            True if request.is_gating_slice is None else bool(request.is_gating_slice[metric_idx])
        )
        if valid_replicates < min_valid_req:
            detail = (
                f"Low valid bootstrap replicates ({valid_replicates}/{request.n_bootstrap} "
                f"< {min_valid_req}) for {request.protocol}/{request.checkpoint_type}/"
                f"vs_{request.reference_model}/{request.target}/{metric}"
            )
            if is_gating:
                raise EvaluationError(detail)
            if warnings is not None:
                warnings.append(detail)

        cand_score, ref_score, cand_rep, ref_rep = _compute_bootstrap_metric_scores(
            request=request,
            metric=metric,
            subj_idx=subj_idx,
            c_cand=c_cand,
            c_ref=c_ref,
            agg_cand=agg_cand,
            agg_ref=agg_ref,
            weights=weights,
            valid_mask=valid_mask,
        )
        delta_obs = float(cand_score - ref_score)
        deltas = cand_rep - ref_rep
        ci_low = float(np.percentile(deltas, alpha_half, method="linear"))
        ci_high = float(np.percentile(deltas, 100.0 - alpha_half, method="linear"))
        cand_ci_low = float(np.percentile(cand_rep, alpha_half, method="linear"))
        cand_ci_high = float(np.percentile(cand_rep, 100.0 - alpha_half, method="linear"))
        p_val = float(np.mean(deltas <= 0.0))

        if warnings is not None and (delta_obs < ci_low - 1e-12 or delta_obs > ci_high + 1e-12):
            warnings.append(
                f"Point delta ({delta_obs:.4f}) outside bootstrap CI [{ci_low:.4f}, {ci_high:.4f}] "
                f"for {request.protocol}/{request.checkpoint_type}/vs_{request.reference_model}/"
                f"{request.target}/{metric}"
            )

        res = BootstrapComparisonResult(
            protocol=request.protocol,
            checkpoint_type=request.checkpoint_type,
            candidate_model=request.candidate_model,
            reference_model=request.reference_model,
            target=request.target,
            metric=metric,
            n_subjects=n_subjects,
            n_windows=n_windows,
            candidate_score=cand_score,
            reference_score=ref_score,
            delta_obs=delta_obs,
            ci_low=ci_low,
            ci_high=ci_high,
            p_value_one_sided=p_val,
            valid_replicates=valid_replicates,
            passed=bool(ci_low > 0.0),
        )
        results.append((res, cand_ci_low, cand_ci_high))
    return tuple(results)


def paired_subject_bootstrap_with_candidate_ci(
    request: PairedBootstrapRequest,
    *,
    warnings: list[str] | None = None,
) -> tuple[tuple[BootstrapComparisonResult, float, float], ...]:
    """Compute paired subject-level bootstrap CIs plus candidate [ci_low, ci_high]."""
    return _run_paired_bootstrap_core(request, warnings=warnings)


def paired_subject_bootstrap(
    request: PairedBootstrapRequest,
    *,
    warnings: list[str] | None = None,
) -> tuple[BootstrapComparisonResult, ...]:
    """Compute paired subject-level cluster bootstrap CIs for all requested metrics."""
    return tuple(row for row, _, _ in _run_paired_bootstrap_core(request, warnings=warnings))


def _align_slice_pair(
    *,
    cand_slice: pa.Table,
    ref_slice: pa.Table,
    protocol: SplitProtocol,
    target: BaselineTarget,
    manifest_subjects: dict[int, str],
    manifest_labels: dict[int, int],
    test_pairs: frozenset[tuple[int, int]],
) -> tuple[
    NDArray[np.int64],
    NDArray[np.int64],
    tuple[str, ...],
    NDArray[np.int64],
    NDArray[np.float64],
    NDArray[np.int64],
    NDArray[np.float64],
    NDArray[np.int64],
]:
    assert_oof_column_types(cand_slice, label=f"candidate OOF ({protocol}/{target})")
    assert_oof_column_types(ref_slice, label=f"reference OOF ({protocol}/{target})")
    c_folds = np.asarray(
        cand_slice.column("fold_id").to_numpy(zero_copy_only=False), dtype=np.int64
    )
    c_wids = np.asarray(
        cand_slice.column("window_id").to_numpy(zero_copy_only=False), dtype=np.int64
    )
    c_subjs = tuple(str(s) for s in cand_slice.column("subject_id").to_pylist())
    c_y = np.asarray(cand_slice.column("y_true").to_numpy(zero_copy_only=False), dtype=np.int64)
    c_prob = np.asarray(
        cand_slice.column("y_prob").to_numpy(zero_copy_only=False), dtype=np.float64
    )
    c_pred = np.asarray(cand_slice.column("y_pred").to_numpy(zero_copy_only=False), dtype=np.int64)

    r_folds = np.asarray(ref_slice.column("fold_id").to_numpy(zero_copy_only=False), dtype=np.int64)
    r_wids = np.asarray(
        ref_slice.column("window_id").to_numpy(zero_copy_only=False), dtype=np.int64
    )
    r_subjs = tuple(str(s) for s in ref_slice.column("subject_id").to_pylist())
    r_y = np.asarray(ref_slice.column("y_true").to_numpy(zero_copy_only=False), dtype=np.int64)
    r_prob = np.asarray(ref_slice.column("y_prob").to_numpy(zero_copy_only=False), dtype=np.float64)
    r_pred = np.asarray(ref_slice.column("y_pred").to_numpy(zero_copy_only=False), dtype=np.int64)

    if not (np.array_equal(c_folds, r_folds) and np.array_equal(c_wids, r_wids)):
        msg = f"OOF (fold_id, window_id) alignment mismatch for {protocol}/{target}"
        raise EvaluationError(msg)
    if c_subjs != r_subjs:
        msg = f"OOF subject_id mismatch between candidate and reference for {protocol}/{target}"
        raise EvaluationError(msg)
    if not np.array_equal(c_y, r_y):
        msg = f"OOF y_true mismatch between candidate and reference for {protocol}/{target}"
        raise EvaluationError(msg)

    observed = frozenset(zip(c_folds.tolist(), c_wids.tolist(), strict=True))
    if observed != test_pairs:
        msg = (
            f"OOF test pairs mismatch split table for {protocol}/{target}: "
            f"observed={len(observed)} vs expected={len(test_pairs)}"
        )
        raise EvaluationError(msg)

    for wid, subj, y_val in zip(c_wids.tolist(), c_subjs, c_y.tolist(), strict=True):
        if manifest_subjects.get(wid) != subj:
            msg = f"Manifest subject_id mismatch for window_id={wid} in {protocol}/{target}"
            raise EvaluationError(msg)
        if manifest_labels.get(wid) != y_val:
            msg = f"Manifest y_true mismatch for window_id={wid} in {protocol}/{target}"
            raise EvaluationError(msg)

    return c_folds, c_wids, c_subjs, c_y, c_prob, c_pred, r_prob, r_pred


def _compare_reference_slice(
    *,
    cand_slice: pa.Table,
    ref_slice: pa.Table,
    reference_model: EvalModelName,
    proto: SplitProtocol,
    ckpt: CheckpointType,
    target: BaselineTarget,
    eval_cfg: EvalConfig,
    inputs: EvalInputs,
    test_pairs: frozenset[tuple[int, int]],
    proto_weights: NDArray[np.int64],
    is_gating_flags: tuple[bool, ...],
    seed: int,
    reference_auroc_cache: (
        dict[tuple[str, ...], tuple[NDArray[np.bool_], NDArray[np.float64]]] | None
    ) = None,
    warnings: list[str] | None = None,
) -> tuple[BootstrapComparisonResult, ...]:
    c_folds, c_wids, c_subjs, c_y, c_prob, c_pred, r_prob, r_pred = _align_slice_pair(
        cand_slice=cand_slice,
        ref_slice=ref_slice,
        protocol=proto,
        target=target,
        manifest_subjects=inputs.manifest_subjects,
        manifest_labels=inputs.manifest_labels_by_target[target],
        test_pairs=test_pairs,
    )
    return paired_subject_bootstrap(
        PairedBootstrapRequest(
            protocol=proto,
            checkpoint_type=ckpt,
            candidate_model=eval_cfg.candidate_model_name,
            reference_model=reference_model,
            target=target,
            fold_ids=c_folds,
            window_ids=c_wids,
            subject_ids=c_subjs,
            y_true=c_y,
            cand_y_prob=c_prob,
            cand_y_pred=c_pred,
            ref_y_prob=r_prob,
            ref_y_pred=r_pred,
            metrics=eval_cfg.reported_metrics,
            n_bootstrap=eval_cfg.n_bootstrap,
            chunk_size=eval_cfg.bootstrap_chunk_size,
            ci_level=eval_cfg.ci_level,
            min_valid_replicate_ratio=eval_cfg.min_valid_replicate_ratio,
            seed=seed,
            is_gating_slice=is_gating_flags,
            expected_test_pairs=test_pairs,
            reference_auroc_cache=reference_auroc_cache,
            weight_matrix=proto_weights,
        ),
        warnings=warnings,
    )


def compute_all_bootstrap_comparisons(
    *,
    inputs: EvalInputs,
    eval_cfg: EvalConfig,
    seed: int,
    warnings: list[str] | None = None,
) -> tuple[BootstrapComparisonResult, ...]:
    """Run all configured paired subject-level bootstrap comparisons across protocols."""
    candidate_model = eval_cfg.candidate_model_name
    all_rows: list[BootstrapComparisonResult] = []
    classical_auroc_cache: dict[tuple[str, ...], tuple[NDArray[np.bool_], NDArray[np.float64]]] = {}

    for proto in EVAL_PROTOCOLS:
        test_pairs = inputs.test_pairs_by_protocol[proto]
        sample_subjs = sorted({inputs.manifest_subjects[wid] for _, wid in test_pairs})
        _, proto_weights = build_subject_weight_matrix(
            len(sample_subjs),
            eval_cfg.n_bootstrap,
            seed=seed,
            protocol=proto,
        )

        for target in EVAL_TARGETS:
            class_slice = filter_oof_slice(
                inputs.baseline_oof,
                protocol=proto,
                model_name=eval_cfg.reference_classical_model,
                target=target,
            )

            for ckpt in TEACHER_CHECKPOINTS:
                cand_slice = filter_oof_slice(
                    inputs.candidate_oof,
                    protocol=proto,
                    model_name=candidate_model,
                    target=target,
                    checkpoint_type=ckpt,
                )
                is_gating_flags = tuple(
                    (
                        m == eval_cfg.primary_metric
                        and ckpt in eval_cfg.gating_checkpoints
                        and target in eval_cfg.bootstrap_gating_targets
                    )
                    for m in eval_cfg.reported_metrics
                )
                all_rows.extend(
                    _compare_reference_slice(
                        cand_slice=cand_slice,
                        ref_slice=class_slice,
                        reference_model=eval_cfg.reference_classical_model,
                        proto=proto,
                        ckpt=ckpt,
                        target=target,
                        eval_cfg=eval_cfg,
                        inputs=inputs,
                        test_pairs=test_pairs,
                        proto_weights=proto_weights,
                        is_gating_flags=is_gating_flags,
                        seed=seed,
                        reference_auroc_cache=classical_auroc_cache,
                        warnings=warnings,
                    )
                )
                for ref_mode in eval_cfg.reference_teacher_modes:
                    ref_model = TEACHER_MODE_TO_MODEL_NAME[ref_mode]
                    ref_slice = filter_oof_slice(
                        inputs.reference_teacher_oofs[ref_mode],
                        protocol=proto,
                        model_name=ref_model,
                        target=target,
                        checkpoint_type=ckpt,
                    )
                    all_rows.extend(
                        _compare_reference_slice(
                            cand_slice=cand_slice,
                            ref_slice=ref_slice,
                            reference_model=ref_model,
                            proto=proto,
                            ckpt=ckpt,
                            target=target,
                            eval_cfg=eval_cfg,
                            inputs=inputs,
                            test_pairs=test_pairs,
                            proto_weights=proto_weights,
                            is_gating_flags=is_gating_flags,
                            seed=seed,
                            warnings=warnings,
                        )
                    )

    all_rows.sort(
        key=lambda r: (r.protocol, r.checkpoint_type, r.reference_model, r.target, r.metric)
    )
    return tuple(all_rows)
