"""DEAP Consensus Concordance Audit — sole evaluation-time consumer of audit_is_concordant."""

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
from numpy.typing import NDArray

from samav.config.schema import (
    BaselineTarget,
    CheckpointType,
    ConcordanceMetricName,
    EvalCheckpointType,
    EvalConfig,
    EvalModelName,
    SplitProtocol,
)
from samav.errors import EvaluationError
from samav.eval._io import (
    EvalInputs,
    assert_arrow_bool_column,
    assert_arrow_int_column,
    assert_arrow_string_column,
    assert_oof_column_types,
    filter_oof_slice,
    read_bounded_eval_parquet,
)
from samav.eval._metrics import (
    accuracy_from_counts,
    balanced_accuracy_from_counts,
    confusion_counts_per_subject,
    validate_binary_int_array,
)
from samav.eval.bootstrap import build_subject_weight_matrix, index_subjects_and_weights
from samav.eval.schemas import (
    EVAL_PROTOCOLS,
    EVAL_TARGETS,
    TEACHER_CHECKPOINTS,
    TEACHER_MODE_TO_MODEL_NAME,
    ConcordanceAuditResult,
)

CONCORDANCE_MANIFEST_COLUMNS: tuple[str, ...] = (
    "window_id",
    "subject_id",
    "valence_bin",
    "arousal_bin",
    "quadrant",
    "audit_is_concordant",
)


@dataclass(frozen=True, slots=True)
class ConcordanceManifest:
    """Projected manifest attributes including evaluation-only audit_is_concordant flags."""

    subject_by_wid: dict[int, str]
    label_by_target: dict[BaselineTarget, dict[int, int]]
    is_concordant_by_wid: dict[int, bool]


@dataclass(frozen=True, slots=True)
class ConcordanceSliceRequest:
    """Aligned predictions for one (protocol, model_name, checkpoint_type, target) slice."""

    protocol: SplitProtocol
    model_name: EvalModelName
    checkpoint_type: EvalCheckpointType
    target: BaselineTarget
    window_ids: NDArray[np.int64]
    subject_ids: tuple[str, ...]
    y_true: NDArray[np.int64]
    y_pred: NDArray[np.int64]
    is_concordant: NDArray[np.bool_]
    metrics: tuple[ConcordanceMetricName, ...]
    concordance_min_delta: float
    concordance_require_ci_low_positive: bool
    n_bootstrap: int
    ci_level: float
    min_valid_replicate_ratio: float
    seed: int
    is_gating_slice: tuple[bool, ...] | None = None
    weight_matrix: NDArray[np.int64] | None = None
    fold_ids: NDArray[np.int64] | None = None
    expected_test_pairs: frozenset[tuple[int, int]] | None = None


@dataclass(frozen=True, slots=True)
class Gate1ConcordanceOutcome:
    """Aggregated Gate 1 concordance verdict and failing check labels."""

    passed: bool
    checks_passed: int
    checks_total: int
    failed_slices: tuple[str, ...]
    min_concordance_delta: float


def load_concordance_manifest(
    manifest_path: Path,
    *,
    max_bytes: int,
    preloaded_subjects: dict[int, str] | None = None,
    preloaded_labels: dict[BaselineTarget, dict[int, int]] | None = None,
) -> ConcordanceManifest:
    """Read evaluation-only audit_is_concordant alongside identity and target labels.

    When ``preloaded_subjects`` and ``preloaded_labels`` are supplied from ``EvalInputs``,
    only ``("window_id", "audit_is_concordant")`` are projected from disk to avoid redundant
    parsing and validation while keeping ``audit_is_concordant`` quarantined to this module.
    """
    use_preloaded = preloaded_subjects is not None and preloaded_labels is not None
    cols = ("window_id", "audit_is_concordant") if use_preloaded else CONCORDANCE_MANIFEST_COLUMNS
    table = read_bounded_eval_parquet(
        manifest_path,
        max_bytes=max_bytes,
        label="manifest.parquet (concordance)",
        columns=cols,
    )
    for col in cols:
        if col not in table.column_names:
            msg = f"manifest.parquet missing required concordance column {col!r}"
            raise EvaluationError(msg)
        if table.column(col).null_count > 0:
            msg = f"manifest.parquet contains null values in column {col!r}"
            raise EvaluationError(msg)

    assert_arrow_int_column(table, "window_id", label="manifest.parquet (concordance)")
    assert_arrow_bool_column(table, "audit_is_concordant", label="manifest.parquet (concordance)")
    wids = table.column("window_id").cast(pa.int64()).to_pylist()
    if len(set(wids)) != len(wids):
        msg = "manifest.parquet contains duplicate window_id values"
        raise EvaluationError(msg)
    conc_flags = [bool(v) for v in table.column("audit_is_concordant").to_pylist()]
    is_conc_map = dict(zip(wids, conc_flags, strict=True))

    if preloaded_subjects is not None and preloaded_labels is not None:
        if set(wids) != set(preloaded_subjects.keys()):
            msg = "manifest.parquet window_id set mismatch during concordance projection"
            raise EvaluationError(msg)
        return ConcordanceManifest(
            subject_by_wid=preloaded_subjects,
            label_by_target=preloaded_labels,
            is_concordant_by_wid=is_conc_map,
        )

    for col in ("valence_bin", "arousal_bin"):
        assert_arrow_int_column(table, col, label="manifest.parquet (concordance)")
    for col in ("subject_id", "quadrant"):
        assert_arrow_string_column(table, col, label="manifest.parquet (concordance)")

    subjs = table.column("subject_id").to_pylist()
    val_bins = table.column("valence_bin").cast(pa.int64()).to_pylist()
    aro_bins = table.column("arousal_bin").cast(pa.int64()).to_pylist()
    quads = table.column("quadrant").to_pylist()

    return ConcordanceManifest(
        subject_by_wid=dict(zip(wids, subjs, strict=True)),
        label_by_target={
            "valence": dict(zip(wids, val_bins, strict=True)),
            "arousal": dict(zip(wids, aro_bins, strict=True)),
            "stress": {wid: 1 if q == "HALV" else 0 for wid, q in zip(wids, quads, strict=True)},
        },
        is_concordant_by_wid=is_conc_map,
    )


def compute_subset_counts_and_deltas(
    *,
    y_true: NDArray[np.int64],
    y_pred: NDArray[np.int64],
    subj_idx: NDArray[np.int64],
    is_concordant: NDArray[np.bool_],
    n_subjects: int,
    weights: NDArray[np.int64],
    metric: ConcordanceMetricName,
) -> tuple[float, float, NDArray[np.bool_], NDArray[np.float64]]:
    conc_mask = is_concordant
    disc_mask = ~is_concordant

    c_conc = confusion_counts_per_subject(
        y_true[conc_mask], y_pred[conc_mask], subj_idx[conc_mask], n_subjects=n_subjects
    )
    c_disc = confusion_counts_per_subject(
        y_true[disc_mask], y_pred[disc_mask], subj_idx[disc_mask], n_subjects=n_subjects
    )
    agg_conc = weights @ c_conc
    agg_disc = weights @ c_disc

    tot_conc = np.sum(c_conc, axis=0)
    tot_disc = np.sum(c_disc, axis=0)

    if metric == "accuracy":
        score_conc = float(accuracy_from_counts(tot_conc))
        score_disc = float(accuracy_from_counts(tot_disc))
        valid_mask = (np.sum(agg_conc, axis=1) > 0) & (np.sum(agg_disc, axis=1) > 0)
        rep_conc = accuracy_from_counts(agg_conc[valid_mask])
        rep_disc = accuracy_from_counts(agg_disc[valid_mask])
    else:
        pos_c_tot = int(tot_conc[0] + tot_conc[3])
        neg_c_tot = int(tot_conc[2] + tot_conc[1])
        pos_d_tot = int(tot_disc[0] + tot_disc[3])
        neg_d_tot = int(tot_disc[2] + tot_disc[1])
        if pos_c_tot == 0 or neg_c_tot == 0 or pos_d_tot == 0 or neg_d_tot == 0:
            msg = (
                "Both concordant and discordant subsets must contain both classes for "
                "balanced_accuracy"
            )
            raise EvaluationError(msg)
        score_conc = float(balanced_accuracy_from_counts(tot_conc))
        score_disc = float(balanced_accuracy_from_counts(tot_disc))
        pos_c = agg_conc[:, 0] + agg_conc[:, 3]
        neg_c = agg_conc[:, 2] + agg_conc[:, 1]
        pos_d = agg_disc[:, 0] + agg_disc[:, 3]
        neg_d = agg_disc[:, 2] + agg_disc[:, 1]
        valid_mask = (pos_c > 0) & (neg_c > 0) & (pos_d > 0) & (neg_d > 0)
        rep_conc = balanced_accuracy_from_counts(agg_conc[valid_mask])
        rep_disc = balanced_accuracy_from_counts(agg_disc[valid_mask])

    return score_conc, score_disc, valid_mask, rep_conc - rep_disc


def _validate_concordance_slice_request(request: ConcordanceSliceRequest) -> tuple[int, int, int]:
    n = int(request.window_ids.shape[0])
    if (
        n < 2
        or len(request.subject_ids) != n
        or request.y_true.shape != (n,)
        or request.y_pred.shape != (n,)
        or request.is_concordant.shape != (n,)
    ):
        msg = "Concordance slice arrays must have equal 1D length >= 2"
        raise EvaluationError(msg)
    if request.window_ids.dtype == np.bool_ or not np.issubdtype(
        request.window_ids.dtype, np.integer
    ):
        msg = f"window_ids must have integer dtype (not bool), got {request.window_ids.dtype}"
        raise EvaluationError(msg)
    win_list = [int(w) for w in request.window_ids.tolist()]
    if len(set(win_list)) != n:
        msg = (
            f"Duplicate window_id detected in concordance slice "
            f"{request.protocol}/{request.model_name}/{request.checkpoint_type}/{request.target}"
        )
        raise EvaluationError(msg)
    if request.fold_ids is not None:
        if request.fold_ids.shape != (n,):
            msg = "fold_ids must share equal 1D length with window_ids"
            raise EvaluationError(msg)
        if request.fold_ids.dtype == np.bool_ or not np.issubdtype(
            request.fold_ids.dtype, np.integer
        ):
            msg = f"fold_ids must have integer dtype (not bool), got {request.fold_ids.dtype}"
            raise EvaluationError(msg)
    if request.expected_test_pairs is not None:
        if request.fold_ids is None:
            msg = "fold_ids is required when expected_test_pairs is provided"
            raise EvaluationError(msg)
        observed_pairs = frozenset(
            zip((int(f) for f in request.fold_ids.tolist()), win_list, strict=True)
        )
        if observed_pairs != request.expected_test_pairs:
            msg = (
                f"Concordance (fold_id, window_id) set mismatch for "
                f"{request.protocol}/{request.target}: "
                f"observed={len(observed_pairs)} vs split_test={len(request.expected_test_pairs)}"
            )
            raise EvaluationError(msg)
    if request.is_gating_slice is not None and len(request.is_gating_slice) != len(request.metrics):
        msg = "is_gating_slice length must match metrics length"
        raise EvaluationError(msg)

    validate_binary_int_array(request.y_true, name="y_true")
    validate_binary_int_array(request.y_pred, name="y_pred")
    if request.is_concordant.dtype != np.bool_:
        msg = f"is_concordant must have bool dtype, got {request.is_concordant.dtype}"
        raise EvaluationError(msg)

    n_conc = int(np.sum(request.is_concordant))
    n_disc = n - n_conc
    if n_conc == 0 or n_disc == 0:
        msg = (
            f"Concordance audit requires both concordant and discordant windows for "
            f"{request.protocol}/{request.model_name}/{request.checkpoint_type}/{request.target}, "
            f"got n_concordant={n_conc}, n_discordant={n_disc}"
        )
        raise EvaluationError(msg)
    return n, n_conc, n_disc


def compute_concordance_slice(
    request: ConcordanceSliceRequest,
    *,
    warnings: list[str] | None = None,
) -> tuple[ConcordanceAuditResult, ...]:
    """Compute Concordant vs. Discordant scores and paired subject-bootstrap CIs for one slice."""
    n, n_conc, n_disc = _validate_concordance_slice_request(request)
    sorted_subjects, subj_idx, weights = index_subjects_and_weights(
        request.subject_ids,
        n_bootstrap=request.n_bootstrap,
        seed=request.seed,
        protocol=request.protocol,
        weight_matrix=request.weight_matrix,
        label="Concordance audit",
    )
    n_subjects = len(sorted_subjects)

    min_valid_req = math.ceil(request.min_valid_replicate_ratio * request.n_bootstrap)
    alpha_half = 50.0 * (1.0 - request.ci_level)
    results: list[ConcordanceAuditResult] = []

    for metric_idx, metric in enumerate(request.metrics):
        is_gating = (
            True if request.is_gating_slice is None else bool(request.is_gating_slice[metric_idx])
        )
        score_conc, score_disc, valid_mask, deltas = compute_subset_counts_and_deltas(
            y_true=request.y_true,
            y_pred=request.y_pred,
            subj_idx=subj_idx,
            is_concordant=request.is_concordant,
            n_subjects=n_subjects,
            weights=weights,
            metric=metric,
        )
        valid_replicates = int(np.sum(valid_mask))
        if valid_replicates < 1:
            msg = (
                f"Zero valid concordance bootstrap replicates for "
                f"{request.protocol}/{request.model_name}/{request.checkpoint_type}/"
                f"{request.target}/{metric}"
            )
            raise EvaluationError(msg)
        if valid_replicates < min_valid_req:
            detail = (
                f"Low valid concordance replicates ({valid_replicates}/{request.n_bootstrap} "
                f"< {min_valid_req}) for {request.protocol}/{request.model_name}/"
                f"{request.checkpoint_type}/{request.target}/{metric}"
            )
            if is_gating:
                raise EvaluationError(detail)
            if warnings is not None:
                warnings.append(detail)

        delta_conc = float(score_conc - score_disc)
        ci_low = float(np.percentile(deltas, alpha_half, method="linear"))
        ci_high = float(np.percentile(deltas, 100.0 - alpha_half, method="linear"))
        p_val = float(np.mean(deltas <= 0.0))

        if warnings is not None and (delta_conc < ci_low - 1e-12 or delta_conc > ci_high + 1e-12):
            warnings.append(
                f"Point concordance delta ({delta_conc:.4f}) outside bootstrap CI "
                f"[{ci_low:.4f}, {ci_high:.4f}] for {request.protocol}/{request.model_name}/"
                f"{request.checkpoint_type}/{request.target}/{metric}"
            )

        passed = bool(
            delta_conc > request.concordance_min_delta
            and (not request.concordance_require_ci_low_positive or ci_low > 0.0)
        )
        results.append(
            ConcordanceAuditResult(
                protocol=request.protocol,
                model_name=request.model_name,
                checkpoint_type=request.checkpoint_type,
                target=request.target,
                metric=metric,
                n_subjects=n_subjects,
                n_windows=n,
                n_concordant=n_conc,
                n_discordant=n_disc,
                score_concordant=score_conc,
                score_discordant=score_disc,
                delta_concordance=delta_conc,
                ci_low=ci_low,
                ci_high=ci_high,
                p_value_one_sided=p_val,
                valid_replicates=valid_replicates,
                passed=passed,
            )
        )
    return tuple(results)


def _extract_aligned_slice(
    *,
    table: pa.Table,
    protocol: SplitProtocol,
    model_name: str,
    target: BaselineTarget,
    checkpoint_type: EvalCheckpointType,
    manifest: ConcordanceManifest,
    expected_test_pairs: frozenset[tuple[int, int]] | None = None,
) -> tuple[
    NDArray[np.int64],
    NDArray[np.int64],
    tuple[str, ...],
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.bool_],
]:
    oof_ckpt = None if checkpoint_type == "none" else checkpoint_type
    sliced = filter_oof_slice(
        table,
        protocol=protocol,
        model_name=model_name,
        target=target,
        checkpoint_type=oof_ckpt,
    )
    assert_oof_column_types(
        sliced,
        label=f"concordance OOF ({protocol}/{model_name}/{checkpoint_type}/{target})",
        include_prob=False,
    )
    fold_ids = np.asarray(sliced.column("fold_id").to_numpy(zero_copy_only=False), dtype=np.int64)
    wids = np.asarray(sliced.column("window_id").to_numpy(zero_copy_only=False), dtype=np.int64)
    subjs = tuple(str(s) for s in sliced.column("subject_id").to_pylist())
    y_true = np.asarray(sliced.column("y_true").to_numpy(zero_copy_only=False), dtype=np.int64)
    y_pred = np.asarray(sliced.column("y_pred").to_numpy(zero_copy_only=False), dtype=np.int64)
    if expected_test_pairs is not None:
        observed = frozenset(zip(fold_ids.tolist(), wids.tolist(), strict=True))
        if observed != expected_test_pairs:
            msg = (
                f"Concordance OOF test pairs mismatch split table for "
                f"{protocol}/{model_name}/{checkpoint_type}/{target}: "
                f"observed={len(observed)} vs expected={len(expected_test_pairs)}"
            )
            raise EvaluationError(msg)
    labels_map = manifest.label_by_target[target]

    flags: list[bool] = []
    for wid, subj, y_val in zip(wids.tolist(), subjs, y_true.tolist(), strict=True):
        if manifest.subject_by_wid.get(wid) != subj:
            msg = f"Concordance manifest subject_id mismatch for window_id={wid}"
            raise EvaluationError(msg)
        if labels_map.get(wid) != y_val:
            msg = f"Concordance manifest y_true mismatch for window_id={wid} ({target})"
            raise EvaluationError(msg)
        flag = manifest.is_concordant_by_wid.get(wid)
        if flag is None:
            msg = f"Missing audit_is_concordant flag for window_id={wid}"
            raise EvaluationError(msg)
        flags.append(flag)

    return fold_ids, wids, subjs, y_true, y_pred, np.asarray(flags, dtype=np.bool_)


def compute_joint_concordance_ci_low(
    *,
    slices: list[tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64], NDArray[np.bool_]]],
    n_subjects: int,
    weights: NDArray[np.int64],
    metric: ConcordanceMetricName,
    n_bootstrap: int,
    min_valid_replicate_ratio: float,
    ci_level: float,
    label: str,
) -> float:
    """Compute lower percentile CI bound for the target-mean concordance gap across slices."""
    if not slices:
        msg = f"concordance_gating_targets is empty for target_mean CI on {label}"
        raise EvaluationError(msg)
    joint_valid: NDArray[np.bool_] | None = None
    full_deltas_list: list[NDArray[np.float64]] = []
    for y_true, y_pred, subj_idx, flags in slices:
        _, _, valid_mask, deltas_valid = compute_subset_counts_and_deltas(
            y_true=y_true,
            y_pred=y_pred,
            subj_idx=subj_idx,
            is_concordant=flags,
            n_subjects=n_subjects,
            weights=weights,
            metric=metric,
        )
        full_deltas = np.full(n_bootstrap, np.nan, dtype=np.float64)
        full_deltas[valid_mask] = deltas_valid
        full_deltas_list.append(full_deltas)
        joint_valid = valid_mask if joint_valid is None else (joint_valid & valid_mask)
    if joint_valid is None:
        msg = f"concordance_gating_targets is empty for target_mean CI on {label}"
        raise EvaluationError(msg)
    valid_joint_count = int(np.sum(joint_valid))
    min_valid_req = math.ceil(min_valid_replicate_ratio * n_bootstrap)
    if valid_joint_count < min_valid_req:
        msg = (
            f"Low joint valid concordance replicates ({valid_joint_count}/{n_bootstrap} "
            f"< {min_valid_req}) for target_mean CI on {label}"
        )
        raise EvaluationError(msg)
    stacked = np.vstack([arr[joint_valid] for arr in full_deltas_list])
    mean_deltas = np.mean(stacked, axis=0)
    alpha_half = 50.0 * (1.0 - ci_level)
    return float(np.percentile(mean_deltas, alpha_half, method="linear"))


def _compute_target_mean_joint_ci_low(
    *,
    protocol: SplitProtocol,
    checkpoint_type: CheckpointType,
    eval_cfg: EvalConfig,
    inputs: EvalInputs,
    manifest: ConcordanceManifest,
    proto_subjects: tuple[str, ...],
    weights: NDArray[np.int64],
) -> float:
    candidate_model = eval_cfg.candidate_model_name
    n_subjects = weights.shape[1]
    if len(proto_subjects) != n_subjects or proto_subjects != tuple(sorted(set(proto_subjects))):
        msg = (
            f"Canonical proto_subjects ({len(proto_subjects)}) does not match "
            f"weight_matrix width ({n_subjects}) on {protocol}/{checkpoint_type}"
        )
        raise EvaluationError(msg)
    subj_to_idx = {s: idx for idx, s in enumerate(proto_subjects)}
    expected_subj_set = set(proto_subjects)
    test_pairs = inputs.test_pairs_by_protocol[protocol]
    slices: list[
        tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64], NDArray[np.bool_]]
    ] = []

    for target in eval_cfg.concordance_gating_targets:
        _, _, subjs, y_true, y_pred, flags = _extract_aligned_slice(
            table=inputs.candidate_oof,
            protocol=protocol,
            model_name=candidate_model,
            target=target,
            checkpoint_type=checkpoint_type,
            manifest=manifest,
            expected_test_pairs=test_pairs,
        )
        if set(subjs) != expected_subj_set:
            msg = (
                f"Subject set mismatch for target_mean CI on {protocol}/{checkpoint_type}/{target}"
            )
            raise EvaluationError(msg)
        subj_idx = np.array([subj_to_idx[s] for s in subjs], dtype=np.int64)
        slices.append((y_true, y_pred, subj_idx, flags))

    return compute_joint_concordance_ci_low(
        slices=slices,
        n_subjects=n_subjects,
        weights=weights,
        metric=eval_cfg.concordance_metric,
        n_bootstrap=eval_cfg.n_bootstrap,
        min_valid_replicate_ratio=eval_cfg.min_valid_replicate_ratio,
        ci_level=eval_cfg.ci_level,
        label=f"{protocol}/{checkpoint_type}",
    )


def compute_concordance_audit(
    *,
    inputs: EvalInputs,
    manifest_path: Path,
    max_manifest_bytes: int,
    eval_cfg: EvalConfig,
    seed: int,
    warnings: list[str] | None = None,
) -> tuple[tuple[ConcordanceAuditResult, ...], Gate1ConcordanceOutcome]:
    """Compute all DEAP concordance rows and evaluate the Gate 1 concordance verdict."""
    if not eval_cfg.concordance_enabled:
        return (), Gate1ConcordanceOutcome(
            passed=True,
            checks_passed=0,
            checks_total=0,
            failed_slices=(),
            min_concordance_delta=0.0,
        )

    manifest = load_concordance_manifest(
        manifest_path,
        max_bytes=max_manifest_bytes,
        preloaded_subjects=inputs.manifest_subjects,
        preloaded_labels=inputs.manifest_labels_by_target,
    )
    candidate_model = eval_cfg.candidate_model_name

    # Build ordered list of (table, model_name, checkpoint_type) entries to audit.
    audit_targets: list[tuple[pa.Table, EvalModelName, EvalCheckpointType]] = [
        (inputs.candidate_oof, candidate_model, t_ckpt) for t_ckpt in TEACHER_CHECKPOINTS
    ]
    if eval_cfg.concordance_include_references:
        for ref_mode in eval_cfg.reference_teacher_modes:
            ref_model = TEACHER_MODE_TO_MODEL_NAME[ref_mode]
            for t_ckpt in TEACHER_CHECKPOINTS:
                audit_targets.append((inputs.reference_teacher_oofs[ref_mode], ref_model, t_ckpt))
        audit_targets.append((inputs.baseline_oof, eval_cfg.reference_classical_model, "none"))

    all_rows: list[ConcordanceAuditResult] = []
    weights_by_proto: dict[SplitProtocol, NDArray[np.int64]] = {}
    subjects_by_proto: dict[SplitProtocol, tuple[str, ...]] = {}

    for proto in EVAL_PROTOCOLS:
        test_pairs = inputs.test_pairs_by_protocol[proto]
        proto_subjects = tuple(sorted({inputs.manifest_subjects[wid] for _, wid in test_pairs}))
        _, weights = build_subject_weight_matrix(
            len(proto_subjects),
            eval_cfg.n_bootstrap,
            seed=seed,
            protocol=proto,
        )
        weights_by_proto[proto] = weights
        subjects_by_proto[proto] = proto_subjects

        for table, model_name, ckpt in audit_targets:
            for target in EVAL_TARGETS:
                fold_ids, wids, subjs, y_true, y_pred, flags = _extract_aligned_slice(
                    table=table,
                    protocol=proto,
                    model_name=model_name,
                    target=target,
                    checkpoint_type=ckpt,
                    manifest=manifest,
                    expected_test_pairs=test_pairs,
                )
                is_gating_flags = tuple(
                    (
                        model_name == candidate_model
                        and metric == eval_cfg.concordance_metric
                        and ckpt in eval_cfg.gating_checkpoints
                        and target in eval_cfg.concordance_gating_targets
                    )
                    for metric in eval_cfg.concordance_reported_metrics
                )
                all_rows.extend(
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
                            is_gating_slice=is_gating_flags,
                            weight_matrix=weights,
                            fold_ids=fold_ids,
                            expected_test_pairs=test_pairs,
                        ),
                        warnings=warnings,
                    )
                )

    all_rows.sort(key=lambda r: (r.protocol, r.model_name, r.checkpoint_type, r.target, r.metric))
    rows_tuple = tuple(all_rows)
    outcome = evaluate_gate1_concordance(
        rows=rows_tuple,
        eval_cfg=eval_cfg,
        inputs=inputs,
        manifest=manifest,
        seed=seed,
        weights_by_proto=weights_by_proto,
        subjects_by_proto=subjects_by_proto,
    )
    return rows_tuple, outcome


def evaluate_gate1_concordance(
    *,
    rows: tuple[ConcordanceAuditResult, ...],
    eval_cfg: EvalConfig,
    inputs: EvalInputs | None = None,
    manifest: ConcordanceManifest | None = None,
    seed: int | None = None,
    weights_by_proto: dict[SplitProtocol, NDArray[np.int64]] | None = None,
    subjects_by_proto: dict[SplitProtocol, tuple[str, ...]] | None = None,
) -> Gate1ConcordanceOutcome:
    """Roll up candidate concordance rows into the Gate 1 verdict per EvalConfig policy."""
    if not eval_cfg.concordance_enabled:
        return Gate1ConcordanceOutcome(
            passed=True,
            checks_passed=0,
            checks_total=0,
            failed_slices=(),
            min_concordance_delta=0.0,
        )

    candidate_model = eval_cfg.candidate_model_name
    row_map: dict[tuple[SplitProtocol, CheckpointType, BaselineTarget], ConcordanceAuditResult] = {}
    for row in rows:
        if (
            row.model_name == candidate_model
            and row.metric == eval_cfg.concordance_metric
            and row.checkpoint_type in eval_cfg.gating_checkpoints
            and row.target in eval_cfg.concordance_gating_targets
        ):
            ckpt_typed: CheckpointType
            if row.checkpoint_type == "vk":
                ckpt_typed = "vk"
            elif row.checkpoint_type == "final":
                ckpt_typed = "final"
            else:
                continue
            row_map[(row.protocol, ckpt_typed, row.target)] = row

    passed_count = 0
    total_count = 0
    failed: list[str] = []
    deltas_seen: list[float] = []

    if eval_cfg.concordance_aggregation == "target_mean":
        target_label = "+".join(eval_cfg.concordance_gating_targets)
        for proto in EVAL_PROTOCOLS:
            for ckpt in eval_cfg.gating_checkpoints:
                group_rows = [
                    row_map[(proto, ckpt, t)] for t in eval_cfg.concordance_gating_targets
                ]
                mean_delta = float(np.mean([r.delta_concordance for r in group_rows]))
                deltas_seen.append(mean_delta)
                total_count += 1
                ok = mean_delta > eval_cfg.concordance_min_delta
                if ok and eval_cfg.concordance_require_ci_low_positive:
                    if inputs is None or manifest is None or seed is None:
                        msg = (
                            "target_mean CI gating requires inputs, manifest, and seed "
                            "when concordance_require_ci_low_positive=True"
                        )
                        raise EvaluationError(msg)
                    w_map = weights_by_proto or {}
                    s_map = subjects_by_proto or {}
                    proto_subjects = s_map.get(proto) or tuple(
                        sorted(
                            {
                                inputs.manifest_subjects[wid]
                                for _, wid in inputs.test_pairs_by_protocol[proto]
                            }
                        )
                    )
                    weights = w_map.get(proto)
                    if weights is None:
                        _, weights = build_subject_weight_matrix(
                            len(proto_subjects),
                            eval_cfg.n_bootstrap,
                            seed=seed,
                            protocol=proto,
                        )
                    ci_low_mean = _compute_target_mean_joint_ci_low(
                        protocol=proto,
                        checkpoint_type=ckpt,
                        eval_cfg=eval_cfg,
                        inputs=inputs,
                        manifest=manifest,
                        proto_subjects=proto_subjects,
                        weights=weights,
                    )
                    ok = ci_low_mean > 0.0
                if ok:
                    passed_count += 1
                else:
                    failed.append(f"{proto}/{ckpt}/mean({target_label})")
    else:
        for proto in EVAL_PROTOCOLS:
            for ckpt in eval_cfg.gating_checkpoints:
                for target in eval_cfg.concordance_gating_targets:
                    row = row_map[(proto, ckpt, target)]
                    deltas_seen.append(row.delta_concordance)
                    total_count += 1
                    if row.passed:
                        passed_count += 1
                    else:
                        failed.append(f"{proto}/{ckpt}/{target}")

    return Gate1ConcordanceOutcome(
        passed=(passed_count == total_count),
        checks_passed=passed_count,
        checks_total=total_count,
        failed_slices=tuple(failed),
        min_concordance_delta=min(deltas_seen) if deltas_seen else 0.0,
    )
