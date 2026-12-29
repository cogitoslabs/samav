"""Pure-NumPy (zero scipy/sklearn) float64 binary classification and bootstrap metrics."""

import numpy as np
from numpy.typing import NDArray

from samav.errors import EvaluationError


def validate_binary_int_array(values: NDArray[np.int64], *, name: str) -> None:
    """Assert a 1D integer array contains only 0 or 1."""
    if values.ndim != 1:
        msg = f"{name} must be 1D, got shape {values.shape}"
        raise EvaluationError(msg)
    if values.dtype == np.bool_ or not np.issubdtype(values.dtype, np.integer):
        msg = f"{name} must have integer dtype (not bool), got {values.dtype}"
        raise EvaluationError(msg)
    if values.size > 0 and not bool(np.all((values == 0) | (values == 1))):
        msg = f"{name} must contain only binary values {{0, 1}}"
        raise EvaluationError(msg)


def validate_probability_array(values: NDArray[np.float64], *, name: str) -> None:
    """Assert a 1D float array is finite and within [0.0, 1.0]."""
    if values.ndim != 1:
        msg = f"{name} must be 1D, got shape {values.shape}"
        raise EvaluationError(msg)
    if values.dtype == np.bool_ or not np.issubdtype(values.dtype, np.floating):
        msg = f"{name} must have floating dtype, got {values.dtype}"
        raise EvaluationError(msg)
    if values.size == 0:
        return
    if not bool(np.all(np.isfinite(values))):
        msg = f"{name} contains NaN or Inf values"
        raise EvaluationError(msg)
    if bool(np.any(values < 0.0)) or bool(np.any(values > 1.0)):
        msg = f"{name} values must lie within [0.0, 1.0]"
        raise EvaluationError(msg)


def auroc_f64(y_true: NDArray[np.int64], y_score: NDArray[np.float64]) -> float:
    """Compute exact tie-aware Mann-Whitney AUROC in float64 using mergesort average ranks."""
    n = int(y_true.shape[0])
    if n < 2 or y_score.shape != (n,):
        msg = (
            f"AUROC requires matching 1D arrays of length >= 2, got {y_true.shape}/{y_score.shape}"
        )
        raise EvaluationError(msg)
    n_pos = int(np.sum(y_true == 1))
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        msg = f"AUROC requires both classes present, got n_pos={n_pos}, n_neg={n_neg}"
        raise EvaluationError(msg)

    order = np.argsort(y_score, kind="mergesort")
    sorted_scores = y_score[order]
    sorted_y = y_true[order]

    change = np.empty(n + 1, dtype=np.bool_)
    change[0] = True
    change[-1] = True
    change[1:-1] = sorted_scores[1:] != sorted_scores[:-1]
    idx = np.flatnonzero(change)
    starts = idx[:-1]
    ends = idx[1:]
    avg_ranks = 0.5 * (starts.astype(np.float64) + 1.0 + ends.astype(np.float64))
    ranks = np.repeat(avg_ranks, ends - starts)

    sum_pos_ranks = float(np.sum(ranks[sorted_y == 1], dtype=np.float64))
    denom = float(n_pos) * float(n_neg)
    raw = (sum_pos_ranks - 0.5 * float(n_pos) * (float(n_pos) + 1.0)) / denom
    return float(np.clip(raw, 0.0, 1.0))


def weighted_auroc_batch(
    y_true: NDArray[np.int64],
    y_score: NDArray[np.float64],
    subj_idx: NDArray[np.int64],
    weight_matrix_valid: NDArray[np.int64],
    *,
    chunk_size: int,
) -> NDArray[np.float64]:
    """Compute exact weighted tie-group Mann-Whitney AUROC across valid bootstrap replicates.

    Uses a single stable sort of ``y_score`` and chunked ``np.add.reduceat`` over tie groups
    to match naive subject-concatenation AUROC to < 1e-12 with bounded memory.
    """
    n = int(y_true.shape[0])
    n_valid = int(weight_matrix_valid.shape[0])
    if n_valid == 0:
        return np.empty(0, dtype=np.float64)
    if chunk_size < 1:
        msg = f"chunk_size must be >= 1, got {chunk_size}"
        raise EvaluationError(msg)

    order = np.argsort(y_score, kind="mergesort")
    sorted_scores = y_score[order]
    subj_sorted = subj_idx[order]
    y_sorted = y_true[order].astype(np.float64)

    change = np.empty(n, dtype=np.bool_)
    change[0] = True
    change[1:] = sorted_scores[1:] != sorted_scores[:-1]
    group_starts = np.flatnonzero(change)

    pos_per_subj = np.bincount(
        subj_idx,
        weights=y_true.astype(np.float64),
        minlength=weight_matrix_valid.shape[1],
    )
    neg_per_subj = np.bincount(
        subj_idx,
        weights=(1 - y_true).astype(np.float64),
        minlength=weight_matrix_valid.shape[1],
    )

    out = np.empty(n_valid, dtype=np.float64)
    for start in range(0, n_valid, chunk_size):
        end = min(start + chunk_size, n_valid)
        w_chunk = weight_matrix_valid[start:end]
        n_pos = w_chunk @ pos_per_subj
        n_neg = w_chunk @ neg_per_subj

        w = w_chunk[:, subj_sorted].astype(np.float64)
        total_g = np.add.reduceat(w, group_starts, axis=1)
        pos_g = np.add.reduceat(w * y_sorted, group_starts, axis=1)
        cum_prev = np.cumsum(total_g, axis=1) - total_g
        sum_pos_ranks = np.sum(pos_g * (cum_prev + 0.5 * (total_g + 1.0)), axis=1)
        raw = (sum_pos_ranks - 0.5 * n_pos * (n_pos + 1.0)) / (n_pos * n_neg)
        out[start:end] = np.clip(raw, 0.0, 1.0)
    return out


def confusion_counts_per_subject(
    y_true: NDArray[np.int64],
    y_pred: NDArray[np.int64],
    subj_idx: NDArray[np.int64],
    *,
    n_subjects: int,
) -> NDArray[np.int64]:
    """Return per-subject (TP, FP, TN, FN) counts with shape ``(n_subjects, 4)``."""
    counts = np.zeros((n_subjects, 4), dtype=np.int64)
    tp = (y_true == 1) & (y_pred == 1)
    fp = (y_true == 0) & (y_pred == 1)
    tn = (y_true == 0) & (y_pred == 0)
    fn = (y_true == 1) & (y_pred == 0)
    counts[:, 0] = np.bincount(subj_idx[tp], minlength=n_subjects)
    counts[:, 1] = np.bincount(subj_idx[fp], minlength=n_subjects)
    counts[:, 2] = np.bincount(subj_idx[tn], minlength=n_subjects)
    counts[:, 3] = np.bincount(subj_idx[fn], minlength=n_subjects)
    return counts


def accuracy_from_counts(agg: NDArray[np.int64]) -> NDArray[np.float64]:
    """Compute accuracy from aggregated ``(..., 4)`` (TP, FP, TN, FN) counts."""
    tp = agg[..., 0].astype(np.float64)
    fp = agg[..., 1].astype(np.float64)
    tn = agg[..., 2].astype(np.float64)
    fn = agg[..., 3].astype(np.float64)
    total = tp + fp + tn + fn
    return (tp + tn) / total


def balanced_accuracy_from_counts(agg: NDArray[np.int64]) -> NDArray[np.float64]:
    """Compute balanced accuracy from aggregated ``(..., 4)`` (TP, FP, TN, FN) counts."""
    tp = agg[..., 0].astype(np.float64)
    fp = agg[..., 1].astype(np.float64)
    tn = agg[..., 2].astype(np.float64)
    fn = agg[..., 3].astype(np.float64)
    pos = tp + fn
    neg = tn + fp
    return 0.5 * (tp / pos + tn / neg)


def macro_f1_from_counts(agg: NDArray[np.int64]) -> NDArray[np.float64]:
    """Compute 2-class macro-F1 matching sklearn zero_division=0 from ``(..., 4)`` counts."""
    tp = agg[..., 0].astype(np.float64)
    fp = agg[..., 1].astype(np.float64)
    tn = agg[..., 2].astype(np.float64)
    fn = agg[..., 3].astype(np.float64)
    denom_pos = 2.0 * tp + fp + fn
    denom_neg = 2.0 * tn + fp + fn
    f1_pos = np.where(denom_pos > 0.0, (2.0 * tp) / np.where(denom_pos > 0.0, denom_pos, 1.0), 0.0)
    f1_neg = np.where(denom_neg > 0.0, (2.0 * tn) / np.where(denom_neg > 0.0, denom_neg, 1.0), 0.0)
    return 0.5 * (f1_pos + f1_neg)
