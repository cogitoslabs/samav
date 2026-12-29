"""Unit tests for pure-NumPy metrics, paired subject-level bootstrap CI, and EvalConfig."""

import time

import numpy as np
import pytest
from pydantic import ValidationError
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score

from samav.config.loader import ConfigLoadRequest, load_config, resolve_default_config_dir
from samav.errors import EvaluationError
from samav.eval._metrics import (
    accuracy_from_counts,
    auroc_f64,
    balanced_accuracy_from_counts,
    confusion_counts_per_subject,
    macro_f1_from_counts,
    weighted_auroc_batch,
)
from samav.eval.bootstrap import (
    PairedBootstrapRequest,
    build_subject_weight_matrix,
    paired_subject_bootstrap,
)
from samav.tracking.mlflow_client import MAX_RUN_PARAMS, _flatten_mapping

CONFIG_DIR = resolve_default_config_dir()


def _naive_subject_bootstrap_auroc(
    y_true: np.ndarray,
    y_score: np.ndarray,
    subj_idx: np.ndarray,
    draws: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Reference naive subject-concatenation bootstrap using sklearn.metrics.roc_auc_score."""
    n_boot = draws.shape[0]
    n_subj = draws.shape[1]
    by_subj_y = [y_true[subj_idx == s] for s in range(n_subj)]
    by_subj_p = [y_score[subj_idx == s] for s in range(n_subj)]
    valid = np.zeros(n_boot, dtype=bool)
    scores: list[float] = []
    for b in range(n_boot):
        yb = np.concatenate([by_subj_y[s] for s in draws[b]])
        if np.unique(yb).size < 2:
            continue
        pb = np.concatenate([by_subj_p[s] for s in draws[b]])
        valid[b] = True
        scores.append(float(roc_auc_score(yb, pb)))
    return valid, np.asarray(scores, dtype=np.float64)


def test_metrics_exact_parity_with_sklearn() -> None:
    """Pure-NumPy metrics match sklearn.metrics to < 1e-12 on continuous, tied, and constant."""
    rng = np.random.default_rng(7)
    y_true = rng.integers(0, 2, size=200, dtype=np.int64)
    subj_idx = rng.integers(0, 8, size=200, dtype=np.int64)
    cases = [
        rng.random(200, dtype=np.float64),
        np.round(rng.random(200, dtype=np.float64), 1),  # heavy ties
        np.full(200, 0.5, dtype=np.float64),  # all constant
    ]
    for probs in cases:
        preds = (probs >= 0.5).astype(np.int64)
        counts = np.sum(
            confusion_counts_per_subject(y_true, preds, subj_idx, n_subjects=8),
            axis=0,
        )
        assert abs(auroc_f64(y_true, probs) - float(roc_auc_score(y_true, probs))) < 1e-12
        assert (
            abs(float(accuracy_from_counts(counts)) - float(accuracy_score(y_true, preds))) < 1e-12
        )
        assert (
            abs(
                float(balanced_accuracy_from_counts(counts))
                - float(balanced_accuracy_score(y_true, preds))
            )
            < 1e-12
        )
        assert (
            abs(
                float(macro_f1_from_counts(counts))
                - float(f1_score(y_true, preds, average="macro", zero_division=0))
            )
            < 1e-12
        )


def test_weighted_auroc_worked_vectors_and_naive_parity() -> None:
    """Verify worked tie-group vectors and exact parity vs naive subject concatenation."""
    # Worked vector 1: tied scores (item a: y=1 w=2, item b: y=0 w=1) -> 0.5
    y_vec = np.array([1, 0], dtype=np.int64)
    s_idx = np.array([0, 1], dtype=np.int64)
    w_vec = np.array([[2, 1]], dtype=np.int64)
    res_tied = weighted_auroc_batch(
        y_vec,
        np.array([0.4, 0.4], dtype=np.float64),
        s_idx,
        w_vec,
        chunk_size=16,
    )
    assert abs(float(res_tied[0]) - 0.5) < 1e-13

    # Worked vector 2: ordered scores score(a) > score(b) -> 1.0
    res_ord = weighted_auroc_batch(
        y_vec,
        np.array([0.9, 0.1], dtype=np.float64),
        s_idx,
        w_vec,
        chunk_size=16,
    )
    assert abs(float(res_ord[0]) - 1.0) < 1e-13

    # Random tied panel across 6 subjects, B=120
    rng = np.random.default_rng(123)
    y_true = rng.integers(0, 2, size=180, dtype=np.int64)
    probs = np.round(rng.random(180, dtype=np.float64), 1)
    subj_idx = np.repeat(np.arange(6, dtype=np.int64), 30)
    draws, weights = build_subject_weight_matrix(6, 120, seed=42, protocol="loso")
    naive_valid, naive_scores = _naive_subject_bootstrap_auroc(y_true, probs, subj_idx, draws)
    vec_scores = weighted_auroc_batch(y_true, probs, subj_idx, weights[naive_valid], chunk_size=32)
    assert np.max(np.abs(vec_scores - naive_scores)) < 1e-12


def test_paired_bootstrap_superior_identical_and_determinism() -> None:
    """Superior model passes (ci_low > 0), identical model gives 0.0 (fails), deterministic."""
    rng = np.random.default_rng(99)
    n_subj = 12
    per_subj = 40
    n = n_subj * per_subj
    subj_ids = tuple(f"s{idx + 1:02d}" for idx in range(n_subj) for _ in range(per_subj))
    y_true = np.tile(np.array([0, 1], dtype=np.int64), n // 2)
    cand_prob = np.clip(np.where(y_true == 1, 0.85, 0.15) + rng.normal(0, 0.05, n), 0.0, 1.0)
    ref_prob = np.clip(np.where(y_true == 1, 0.55, 0.45) + rng.normal(0, 0.05, n), 0.0, 1.0)
    folds = np.zeros(n, dtype=np.int64)
    wids = np.arange(n, dtype=np.int64)

    req_sup = PairedBootstrapRequest(
        protocol="loso",
        checkpoint_type="vk",
        candidate_model="multimodal_teacher",
        reference_model="multimodal_classical",
        target="valence",
        fold_ids=folds,
        window_ids=wids,
        subject_ids=subj_ids,
        y_true=y_true,
        cand_y_prob=cand_prob,
        cand_y_pred=(cand_prob >= 0.5).astype(np.int64),
        ref_y_prob=ref_prob,
        ref_y_pred=(ref_prob >= 0.5).astype(np.int64),
        metrics=("auroc", "balanced_accuracy", "macro_f1"),
        n_bootstrap=200,
        chunk_size=64,
        ci_level=0.95,
        min_valid_replicate_ratio=0.85,
        seed=42,
    )
    t0 = time.perf_counter()
    res1 = paired_subject_bootstrap(req_sup)
    elapsed = time.perf_counter() - t0
    res2 = paired_subject_bootstrap(req_sup)
    assert elapsed < 5.0
    assert res1 == res2
    assert all(r.passed and r.ci_low > 0.0 for r in res1)

    req_eq = PairedBootstrapRequest(
        protocol="loso",
        checkpoint_type="vk",
        candidate_model="multimodal_teacher",
        reference_model="eeg_only_teacher",
        target="valence",
        fold_ids=folds,
        window_ids=wids,
        subject_ids=subj_ids,
        y_true=y_true,
        cand_y_prob=ref_prob,
        cand_y_pred=(ref_prob >= 0.5).astype(np.int64),
        ref_y_prob=ref_prob,
        ref_y_pred=(ref_prob >= 0.5).astype(np.int64),
        metrics=("auroc", "balanced_accuracy", "macro_f1"),
        n_bootstrap=200,
        chunk_size=64,
        ci_level=0.95,
        min_valid_replicate_ratio=0.85,
        seed=42,
    )
    res_eq = paired_subject_bootstrap(req_eq)
    assert all(r.delta_obs == 0.0 and not r.passed for r in res_eq)


def test_paired_bootstrap_low_valid_replicates_fatal_vs_warning() -> None:
    """Low valid replicates abort on gating slices and emit warning on diagnostic slices."""
    # Only 1 of 4 subjects has y=1 -> ~31.6% single-class replicates (< 0.85 ratio).
    subj_ids = tuple(f"s{idx + 1:02d}" for idx in range(4) for _ in range(10))
    y_true = np.array([1] * 10 + [0] * 30, dtype=np.int64)
    probs = np.where(y_true == 1, 0.8, 0.2)
    preds = (probs >= 0.5).astype(np.int64)
    folds = np.zeros(40, dtype=np.int64)
    wids = np.arange(40, dtype=np.int64)

    req_gating = PairedBootstrapRequest(
        protocol="bi_disjoint",
        checkpoint_type="vk",
        candidate_model="multimodal_teacher",
        reference_model="multimodal_classical",
        target="valence",
        fold_ids=folds,
        window_ids=wids,
        subject_ids=subj_ids,
        y_true=y_true,
        cand_y_prob=probs,
        cand_y_pred=preds,
        ref_y_prob=probs,
        ref_y_pred=preds,
        metrics=("auroc",),
        n_bootstrap=200,
        chunk_size=64,
        ci_level=0.95,
        min_valid_replicate_ratio=0.85,
        seed=42,
        is_gating_slice=(True,),
    )
    with pytest.raises(EvaluationError, match="Low valid bootstrap replicates"):
        paired_subject_bootstrap(req_gating)

    warns: list[str] = []
    req_diag = PairedBootstrapRequest(
        protocol="bi_disjoint",
        checkpoint_type="vk",
        candidate_model="multimodal_teacher",
        reference_model="multimodal_classical",
        target="stress",
        fold_ids=folds,
        window_ids=wids,
        subject_ids=subj_ids,
        y_true=y_true,
        cand_y_prob=probs,
        cand_y_pred=preds,
        ref_y_prob=probs,
        ref_y_pred=preds,
        metrics=("auroc",),
        n_bootstrap=200,
        chunk_size=64,
        ci_level=0.95,
        min_valid_replicate_ratio=0.85,
        seed=42,
        is_gating_slice=(False,),
    )
    rows = paired_subject_bootstrap(req_diag, warnings=warns)
    assert len(rows) == 1
    assert any("Low valid bootstrap replicates" in w for w in warns)


def test_eval_config_invariants_and_param_budget() -> None:
    """Validate EvalConfig invariants and SamavConfig + EvalConfig + RunBundle <= MAX_RUN_PARAMS."""
    for preset in ("default", "fast_ci", "full_multimodal"):
        cfg = load_config(ConfigLoadRequest(config_dir=CONFIG_DIR, overrides=(f"eval={preset}",)))
        assert cfg.eval is not None
        flat = _flatten_mapping(cfg.model_dump(mode="json"))
        assert len(flat) + 7 <= MAX_RUN_PARAMS

    default_cfg = load_config(ConfigLoadRequest(config_dir=CONFIG_DIR))
    assert default_cfg.eval is not None
    base = default_cfg.eval.model_dump()

    bad_primary = dict(base, reported_metrics=("balanced_accuracy",))
    with pytest.raises(ValidationError, match="primary_metric"):
        type(default_cfg.eval).model_validate(bad_primary)

    bad_mode = dict(base, reference_teacher_modes=("multimodal",))
    with pytest.raises(ValidationError, match="must not appear"):
        type(default_cfg.eval).model_validate(bad_mode)

    bad_dir = dict(base, synthetic_eval_subdir=base["eval_subdir"])
    with pytest.raises(ValidationError, match="must differ"):
        type(default_cfg.eval).model_validate(bad_dir)


def test_paired_bootstrap_order_independence_and_validation_errors() -> None:
    """Row reversal preserves CIs bitwise; malformed inputs raise EvaluationError."""
    rng = np.random.default_rng(2026)
    n_subj = 8
    per_subj = 20
    n = n_subj * per_subj
    subj_ids = tuple(f"s{idx + 1:02d}" for idx in range(n_subj) for _ in range(per_subj))
    y_true = np.tile(np.array([0, 1], dtype=np.int64), n // 2)
    cand_prob = np.clip(np.where(y_true == 1, 0.80, 0.20) + rng.normal(0, 0.08, n), 0.0, 1.0)
    ref_prob = np.clip(np.where(y_true == 1, 0.60, 0.40) + rng.normal(0, 0.08, n), 0.0, 1.0)
    folds = np.zeros(n, dtype=np.int64)
    wids = np.arange(n, dtype=np.int64)

    def _req(
        *,
        order: np.ndarray,
        window_ids: np.ndarray | None = None,
        y_arr: np.ndarray | None = None,
        c_prob: np.ndarray | None = None,
        expected_pairs: frozenset[tuple[int, int]] | None = None,
    ) -> PairedBootstrapRequest:
        return PairedBootstrapRequest(
            protocol="lso",
            checkpoint_type="final",
            candidate_model="multimodal_teacher",
            reference_model="eeg_only_teacher",
            target="arousal",
            fold_ids=folds[order],
            window_ids=wids[order] if window_ids is None else window_ids,
            subject_ids=tuple(subj_ids[i] for i in order.tolist()),
            y_true=y_true[order] if y_arr is None else y_arr,
            cand_y_prob=cand_prob[order] if c_prob is None else c_prob,
            cand_y_pred=(cand_prob[order] >= 0.5).astype(np.int64),
            ref_y_prob=ref_prob[order],
            ref_y_pred=(ref_prob[order] >= 0.5).astype(np.int64),
            metrics=("auroc", "balanced_accuracy", "macro_f1"),
            n_bootstrap=150,
            chunk_size=32,
            ci_level=0.95,
            min_valid_replicate_ratio=0.85,
            seed=42,
            expected_test_pairs=expected_pairs,
        )

    fwd = np.arange(n, dtype=np.int64)
    rev = fwd[::-1]
    res_fwd = paired_subject_bootstrap(_req(order=fwd))
    res_rev = paired_subject_bootstrap(_req(order=rev))
    for rf, rr in zip(res_fwd, res_rev, strict=True):
        assert abs(rf.delta_obs - rr.delta_obs) < 1e-12
        assert abs(rf.ci_low - rr.ci_low) < 1e-12
        assert abs(rf.ci_high - rr.ci_high) < 1e-12
        assert rf.p_value_one_sided == rr.p_value_one_sided

    dup_wids = wids.copy()
    dup_wids[1] = dup_wids[0]
    with pytest.raises(EvaluationError, match="Duplicate window_id"):
        paired_subject_bootstrap(_req(order=fwd, window_ids=dup_wids))

    with pytest.raises(EvaluationError, match="set mismatch"):
        paired_subject_bootstrap(_req(order=fwd, expected_pairs=frozenset({(0, 9999)})))

    bad_y = y_true.copy()
    bad_y[0] = 2
    with pytest.raises(EvaluationError, match="binary"):
        paired_subject_bootstrap(_req(order=fwd, y_arr=bad_y))

    bad_prob = cand_prob.copy()
    bad_prob[0] = float("nan")
    with pytest.raises(EvaluationError, match="NaN or Inf"):
        paired_subject_bootstrap(_req(order=fwd, c_prob=bad_prob))

    oob_prob = cand_prob.copy()
    oob_prob[0] = 1.2
    with pytest.raises(EvaluationError, match=r"\[0\.0, 1\.0\]"):
        paired_subject_bootstrap(_req(order=fwd, c_prob=oob_prob))
