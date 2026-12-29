"""Unit tests for DEAP concordance audit math, base-rate immunity, and Gate 1 aggregation."""

import numpy as np
import pytest

from samav.config.loader import ConfigLoadRequest, load_config, resolve_default_config_dir
from samav.config.schema import BaselineTarget
from samav.errors import EvaluationError
from samav.eval.concordance import (
    ConcordanceSliceRequest,
    compute_concordance_slice,
    evaluate_gate1_concordance,
)
from samav.eval.schemas import EVAL_PROTOCOLS, TEACHER_CHECKPOINTS, ConcordanceAuditResult

CONFIG_DIR = resolve_default_config_dir()


def test_concordance_balanced_accuracy_immune_to_base_rate_skew() -> None:
    """Constant majority dummy yields 0.0 pp balanced_accuracy gap vs huge raw accuracy gap."""
    # Concordant: 80% pos, Discordant: 20% pos across 8 subjects.
    n_subj = 8
    y_true_parts: list[np.ndarray] = []
    conc_parts: list[np.ndarray] = []
    subj_ids: list[str] = []
    for s in range(n_subj):
        y_c = np.array([1] * 8 + [0] * 2, dtype=np.int64)
        y_d = np.array([1] * 2 + [0] * 8, dtype=np.int64)
        y_true_parts.extend([y_c, y_d])
        conc_parts.extend([np.ones(10, dtype=bool), np.zeros(10, dtype=bool)])
        subj_ids.extend([f"s{s + 1:02d}"] * 20)

    y_true = np.concatenate(y_true_parts)
    is_conc = np.concatenate(conc_parts)
    y_dummy = np.ones_like(y_true)  # always predicts 1

    res = compute_concordance_slice(
        ConcordanceSliceRequest(
            protocol="loso",
            model_name="multimodal_teacher",
            checkpoint_type="vk",
            target="arousal",
            window_ids=np.arange(len(y_true), dtype=np.int64),
            subject_ids=tuple(subj_ids),
            y_true=y_true,
            y_pred=y_dummy,
            is_concordant=is_conc,
            metrics=("balanced_accuracy", "accuracy"),
            concordance_min_delta=0.05,
            concordance_require_ci_low_positive=False,
            n_bootstrap=200,
            ci_level=0.95,
            min_valid_replicate_ratio=0.85,
            seed=42,
        )
    )
    by_metric = {r.metric: r for r in res}
    assert abs(by_metric["balanced_accuracy"].delta_concordance) < 1e-12
    assert by_metric["balanced_accuracy"].passed is False
    assert by_metric["accuracy"].delta_concordance > 0.50
    assert by_metric["accuracy"].passed is True


def test_concordance_threshold_boundary_and_low_replicate_policy() -> None:
    """Strict > 0.05 threshold boundary and fatal-vs-warning valid replicate policy."""
    # Build deterministic dataset with balanced_accuracy gap exactly 0.05 (should fail strict >).
    subj_ids = tuple(f"s{s + 1:02d}" for s in range(4) for _ in range(40))
    y_true = np.tile(np.array([1] * 10 + [0] * 10, dtype=np.int64), 8)
    is_conc = np.tile(np.array([True] * 20 + [False] * 20, dtype=bool), 4)
    y_pred = y_true.copy()
    # Flip 2/20 concordant and 3/20 discordant per subject -> 0.90 vs 0.85 (gap = 0.05).
    for s in range(4):
        base = s * 40
        y_pred[base + 0] = 0
        y_pred[base + 10] = 1
        y_pred[base + 20] = 0
        y_pred[base + 21] = 0
        y_pred[base + 30] = 1
    res_eq = compute_concordance_slice(
        ConcordanceSliceRequest(
            protocol="loso",
            model_name="multimodal_classical",
            checkpoint_type="none",
            target="valence",
            window_ids=np.arange(len(y_true), dtype=np.int64),
            subject_ids=subj_ids,
            y_true=y_true,
            y_pred=y_pred,
            is_concordant=is_conc,
            metrics=("balanced_accuracy",),
            concordance_min_delta=0.05,
            concordance_require_ci_low_positive=False,
            n_bootstrap=200,
            ci_level=0.95,
            min_valid_replicate_ratio=0.85,
            seed=42,
        )
    )
    assert abs(res_eq[0].delta_concordance - 0.05) < 1e-12
    assert res_eq[0].passed is False

    # Low valid replicates: only 1 of 4 subjects has concordant pos.
    y_sparse = np.array([1, 0, 1, 0] + [0, 0, 1, 0] * 3, dtype=np.int64)
    conc_sparse = np.array([True, True, False, False] * 4, dtype=bool)
    subjs_sparse = tuple(f"s{s + 1:02d}" for s in range(4) for _ in range(4))

    def _make_req(is_gating: bool) -> ConcordanceSliceRequest:
        return ConcordanceSliceRequest(
            protocol="bi_disjoint",
            model_name="multimodal_teacher",
            checkpoint_type="vk",
            target="valence",
            window_ids=np.arange(len(y_sparse), dtype=np.int64),
            subject_ids=subjs_sparse,
            y_true=y_sparse,
            y_pred=y_sparse,
            is_concordant=conc_sparse,
            metrics=("balanced_accuracy",),
            concordance_min_delta=0.05,
            concordance_require_ci_low_positive=False,
            n_bootstrap=200,
            ci_level=0.95,
            min_valid_replicate_ratio=0.85,
            seed=42,
            is_gating_slice=(is_gating,),
        )

    with pytest.raises(EvaluationError, match="Low valid concordance replicates"):
        compute_concordance_slice(_make_req(True))

    warns: list[str] = []
    diag_rows = compute_concordance_slice(_make_req(False), warnings=warns)
    assert len(diag_rows) == 1
    assert any("Low valid concordance replicates" in w for w in warns)


def test_target_mean_vs_per_slice_aggregation() -> None:
    """target_mean averages (valence, arousal) while per_slice rejects any single weak axis."""
    cfg_mean = load_config(ConfigLoadRequest(config_dir=CONFIG_DIR))
    assert cfg_mean.eval is not None
    cfg_slice = cfg_mean.eval.model_copy(update={"concordance_aggregation": "per_slice"})

    rows: list[ConcordanceAuditResult] = []
    for proto in EVAL_PROTOCOLS:
        for ckpt in TEACHER_CHECKPOINTS:
            # valence = 0.03 (fails alone), arousal = 0.11 (mean = 0.07 > 0.05 passes!).
            target_deltas: tuple[tuple[BaselineTarget, float], ...] = (
                ("valence", 0.03),
                ("arousal", 0.11),
            )
            for target, delta in target_deltas:
                rows.append(
                    ConcordanceAuditResult(
                        protocol=proto,
                        model_name="multimodal_teacher",
                        checkpoint_type=ckpt,
                        target=target,
                        metric="balanced_accuracy",
                        n_subjects=8,
                        n_windows=160,
                        n_concordant=80,
                        n_discordant=80,
                        score_concordant=0.60 + delta,
                        score_discordant=0.60,
                        delta_concordance=delta,
                        ci_low=delta - 0.02,
                        ci_high=delta + 0.02,
                        p_value_one_sided=0.01,
                        valid_replicates=200,
                        passed=(delta > 0.05),
                    )
                )

    out_mean = evaluate_gate1_concordance(rows=tuple(rows), eval_cfg=cfg_mean.eval)
    assert out_mean.passed is True
    assert out_mean.checks_passed == 6 and out_mean.checks_total == 6
    assert abs(out_mean.min_concordance_delta - 0.07) < 1e-12

    out_slice = evaluate_gate1_concordance(rows=tuple(rows), eval_cfg=cfg_slice)
    assert out_slice.passed is False
    assert out_slice.checks_passed == 6 and out_slice.checks_total == 12
    assert len(out_slice.failed_slices) == 6


def test_concordance_require_ci_low_positive_row_and_target_mean() -> None:
    """When concordance_require_ci_low_positive=True, ci_low <= 0 fails even if delta > 0.05."""
    # Half the subjects have strong positive concordance gap, half negative -> mean > 0.05, CI < 0.
    subj_ids_list: list[str] = []
    y_true_list: list[np.ndarray] = []
    y_pred_list: list[np.ndarray] = []
    is_conc_list: list[np.ndarray] = []
    for s in range(8):
        subj_ids_list.extend([f"s{s + 1:02d}"] * 40)
        yt = np.tile(np.array([1] * 10 + [0] * 10, dtype=np.int64), 2)
        ic = np.array([True] * 20 + [False] * 20, dtype=bool)
        yp = yt.copy()
        if s < 5:
            # Concordant 1.00 vs Discordant 0.70 (gap +0.30)
            yp[20:23] = 0
            yp[30:33] = 1
        else:
            # Concordant 0.70 vs Discordant 1.00 (gap -0.30)
            yp[0:3] = 0
            yp[10:13] = 1
        y_true_list.append(yt)
        y_pred_list.append(yp)
        is_conc_list.append(ic)

    y_true = np.concatenate(y_true_list)
    y_pred = np.concatenate(y_pred_list)
    is_conc = np.concatenate(is_conc_list)
    subj_ids = tuple(subj_ids_list)

    res_no_ci = compute_concordance_slice(
        ConcordanceSliceRequest(
            protocol="loso",
            model_name="multimodal_teacher",
            checkpoint_type="vk",
            target="valence",
            window_ids=np.arange(len(y_true), dtype=np.int64),
            subject_ids=subj_ids,
            y_true=y_true,
            y_pred=y_pred,
            is_concordant=is_conc,
            metrics=("balanced_accuracy",),
            concordance_min_delta=0.05,
            concordance_require_ci_low_positive=False,
            n_bootstrap=200,
            ci_level=0.95,
            min_valid_replicate_ratio=0.85,
            seed=42,
        )
    )
    res_with_ci = compute_concordance_slice(
        ConcordanceSliceRequest(
            protocol="loso",
            model_name="multimodal_teacher",
            checkpoint_type="vk",
            target="valence",
            window_ids=np.arange(len(y_true), dtype=np.int64),
            subject_ids=subj_ids,
            y_true=y_true,
            y_pred=y_pred,
            is_concordant=is_conc,
            metrics=("balanced_accuracy",),
            concordance_min_delta=0.05,
            concordance_require_ci_low_positive=True,
            n_bootstrap=200,
            ci_level=0.95,
            min_valid_replicate_ratio=0.85,
            seed=42,
        )
    )
    assert res_no_ci[0].delta_concordance > 0.05
    assert res_no_ci[0].ci_low < 0.0
    assert res_no_ci[0].passed is True
    assert res_with_ci[0].passed is False

    # Missing inputs/manifest/seed with target_mean + require_ci_low_positive raises loudly.
    cfg = load_config(ConfigLoadRequest(config_dir=CONFIG_DIR))
    assert cfg.eval is not None
    cfg_ci = cfg.eval.model_copy(update={"concordance_require_ci_low_positive": True})
    rows = tuple(
        ConcordanceAuditResult(
            protocol=proto,
            model_name="multimodal_teacher",
            checkpoint_type=ckpt,
            target=t,
            metric="balanced_accuracy",
            n_subjects=8,
            n_windows=160,
            n_concordant=80,
            n_discordant=80,
            score_concordant=0.70,
            score_discordant=0.60,
            delta_concordance=0.10,
            ci_low=0.01,
            ci_high=0.19,
            p_value_one_sided=0.02,
            valid_replicates=200,
            passed=True,
        )
        for proto in EVAL_PROTOCOLS
        for ckpt in TEACHER_CHECKPOINTS
        for t in ("valence", "arousal")
    )
    with pytest.raises(EvaluationError, match="requires inputs, manifest, and seed"):
        evaluate_gate1_concordance(rows=rows, eval_cfg=cfg_ci)
