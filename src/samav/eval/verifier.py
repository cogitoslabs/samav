"""Read-only 4-gate verifier for P1-S12 bootstrap CI and DEAP concordance audit outputs."""

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow as pa
from pydantic import ValidationError

from samav.compute.runtime import read_bounded_json
from samav.config.schema import (
    EvalConfig,
    EvalModelName,
    SamavConfig,
    SplitProtocol,
)
from samav.data.schemas import DvcStatus
from samav.data.verifier import check_dvc_status
from samav.errors import ComputeError, EvaluationError
from samav.eval._io import (
    BOOTSTRAP_ARROW_SCHEMA,
    CONCORDANCE_ARROW_SCHEMA,
    EvalContext,
    EvalInputs,
    check_eval_dir_hierarchy,
    check_regular_bounded_file,
    expected_reference_models,
    load_eval_inputs,
    read_bounded_eval_parquet_and_sha256,
    resolve_eval_context,
)
from samav.eval.bootstrap import compute_all_bootstrap_comparisons
from samav.eval.concordance import (
    compute_concordance_audit,
    evaluate_gate1_concordance,
    load_concordance_manifest,
)
from samav.eval.schemas import (
    BOOTSTRAP_FILENAME,
    CONCORDANCE_FILENAME,
    EVAL_AUDIT_FILENAME,
    EVAL_EXPECTED_FILES,
    EVAL_PROTOCOLS,
    EVAL_TARGETS,
    TEACHER_CHECKPOINTS,
    TEACHER_MODE_TO_MODEL_NAME,
    BootstrapComparisonResult,
    ConcordanceAuditResult,
    EvalAuditReport,
    EvalVerificationResult,
    Gate1CheckSummary,
)


@dataclass(frozen=True, slots=True)
class EvalArtifactPaths:
    """Explicit file paths allowing evaluate_eval_dir() to check staged or live outputs."""

    bootstrap_path: Path
    concordance_path: Path
    audit_path: Path | None = None


def compute_eval_config_hash(eval_cfg: EvalConfig) -> str:
    """Return canonical SHA-256 hex digest of EvalConfig (excluding transfer/probe/gate1)."""
    payload_dict = {
        k: v
        for k, v in eval_cfg.model_dump(mode="json").items()
        if not k.startswith(("transfer_", "probe_", "gate1_"))
    }
    payload = json.dumps(
        payload_dict,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def evaluate_gate1_bootstrap(
    *,
    rows: tuple[BootstrapComparisonResult, ...],
    eval_cfg: EvalConfig,
) -> tuple[bool, int, int, tuple[str, ...], float]:
    """Roll up primary-metric candidate bootstrap rows into the Gate 1 bootstrap verdict."""
    candidate_model = eval_cfg.candidate_model_name
    gated = [
        r
        for r in rows
        if r.candidate_model == candidate_model
        and r.metric == eval_cfg.primary_metric
        and r.checkpoint_type in eval_cfg.gating_checkpoints
        and r.target in eval_cfg.bootstrap_gating_targets
    ]
    gated.sort(key=lambda r: (r.protocol, r.checkpoint_type, r.reference_model, r.target))
    passed_count = 0
    failed: list[str] = []
    min_ci = 1.0
    for row in gated:
        if row.ci_low < min_ci:
            min_ci = row.ci_low
        if row.passed:
            passed_count += 1
        else:
            failed.append(
                f"{row.protocol}/{row.checkpoint_type}/vs_{row.reference_model}/{row.target}"
            )
    total = len(gated)
    return (
        (passed_count == total and total > 0),
        passed_count,
        total,
        tuple(failed),
        (min_ci if gated else 0.0),
    )


def _check_schema_exact(
    table: pa.Table, expected: pa.Schema, *, label: str, errors: list[str]
) -> bool:
    if len(table.schema) != len(expected):
        errors.append(
            f"Gate 1 schema column count mismatch for {label}: "
            f"{len(table.schema)} != {len(expected)}"
        )
        return False
    ok = True
    for actual_field, exp_field in zip(table.schema, expected, strict=True):
        if (
            actual_field.name != exp_field.name
            or actual_field.type != exp_field.type
            or actual_field.nullable != exp_field.nullable
        ):
            errors.append(
                f"Gate 1 schema mismatch for {label} field {exp_field.name!r}: "
                f"got ({actual_field.name}, {actual_field.type}, nullable={actual_field.nullable})"
            )
            ok = False
        if table.column(actual_field.name).null_count > 0:
            errors.append(f"Gate 1 null values found in {label}.{actual_field.name}")
            ok = False
    return ok


def _parse_bootstrap_rows(table: pa.Table) -> tuple[BootstrapComparisonResult, ...]:
    raw_rows = table.to_pylist()
    return tuple(BootstrapComparisonResult.model_validate(r) for r in raw_rows)


def _parse_concordance_rows(table: pa.Table) -> tuple[ConcordanceAuditResult, ...]:
    raw_rows = table.to_pylist()
    return tuple(ConcordanceAuditResult.model_validate(r) for r in raw_rows)


def _check_orphan_files(eval_dir: Path, errors: list[str]) -> None:
    try:
        check_eval_dir_hierarchy(eval_dir)
    except EvaluationError as exc:
        errors.append(f"Gate 1 {exc}")
        return
    if not eval_dir.is_dir():
        errors.append(f"Gate 1 missing eval_dir: {eval_dir}")
        return
    entries = {p.name for p in eval_dir.iterdir()}
    unexpected = sorted(entries - EVAL_EXPECTED_FILES)
    missing = sorted(EVAL_EXPECTED_FILES - entries)
    if unexpected:
        errors.append(f"Gate 1 unexpected orphan files in eval_dir: {unexpected}")
    if missing:
        errors.append(f"Gate 1 missing required files in eval_dir: {missing}")


def _verify_gate1_report_parity(
    *,
    report: EvalAuditReport,
    ctx: EvalContext,
    eval_cfg: EvalConfig,
    inputs: EvalInputs,
    boot_sha: str,
    conc_sha: str,
    boot_count: int,
    conc_count: int,
    errors: list[str],
) -> None:
    expected_eval_hash = compute_eval_config_hash(eval_cfg)
    checks: list[tuple[str, Any, Any]] = [
        ("dataset", report.dataset, ctx.dataset),
        ("candidate_mode", report.candidate_mode, eval_cfg.candidate_mode),
        ("candidate_model", report.candidate_model, eval_cfg.candidate_model_name),
        (
            "reference_teacher_modes",
            report.reference_teacher_modes,
            eval_cfg.reference_teacher_modes,
        ),
        (
            "reference_classical_model",
            report.reference_classical_model,
            eval_cfg.reference_classical_model,
        ),
        ("is_synthetic", report.is_synthetic, ctx.is_synthetic),
        ("n_subjects", report.n_subjects, inputs.n_subjects),
        ("n_windows", report.n_windows, inputs.n_windows),
        ("n_bootstrap", report.n_bootstrap, eval_cfg.n_bootstrap),
        ("ci_level", report.ci_level, eval_cfg.ci_level),
        ("primary_metric", report.primary_metric, eval_cfg.primary_metric),
        (
            "bootstrap_gating_targets",
            report.bootstrap_gating_targets,
            eval_cfg.bootstrap_gating_targets,
        ),
        ("gating_checkpoints", report.gating_checkpoints, eval_cfg.gating_checkpoints),
        ("concordance_enabled", report.concordance_enabled, eval_cfg.concordance_enabled),
        ("concordance_metric", report.concordance_metric, eval_cfg.concordance_metric),
        ("concordance_min_delta", report.concordance_min_delta, eval_cfg.concordance_min_delta),
        (
            "concordance_gating_targets",
            report.concordance_gating_targets,
            eval_cfg.concordance_gating_targets,
        ),
        (
            "concordance_aggregation",
            report.concordance_aggregation,
            eval_cfg.concordance_aggregation,
        ),
        (
            "concordance_require_ci_low_positive",
            report.concordance_require_ci_low_positive,
            eval_cfg.concordance_require_ci_low_positive,
        ),
        ("eval_config_hash", report.eval_config_hash, expected_eval_hash),
        ("manifest_sha256", report.manifest_sha256, inputs.manifest_sha256),
        (
            "split_sha256_by_protocol",
            report.split_sha256_by_protocol,
            inputs.split_sha256_by_protocol,
        ),
        ("candidate_oof_sha256", report.candidate_oof_sha256, inputs.candidate_oof_sha256),
        (
            "candidate_teacher_audit_sha256",
            report.candidate_teacher_audit_sha256,
            inputs.candidate_audit_sha256,
        ),
        (
            "reference_teacher_oof_sha256_by_mode",
            report.reference_teacher_oof_sha256_by_mode,
            inputs.reference_teacher_oof_sha256,
        ),
        (
            "reference_teacher_audit_sha256_by_mode",
            report.reference_teacher_audit_sha256_by_mode,
            inputs.reference_teacher_audit_sha256,
        ),
        (
            "reference_classical_oof_sha256",
            report.reference_classical_oof_sha256,
            inputs.baseline_oof_sha256,
        ),
        (
            "reference_classical_summary_sha256",
            report.reference_classical_summary_sha256,
            inputs.baseline_summary_sha256,
        ),
        ("bootstrap_parquet_sha256", report.bootstrap_parquet_sha256, boot_sha),
        ("concordance_parquet_sha256", report.concordance_parquet_sha256, conc_sha),
        ("bootstrap_row_count", report.bootstrap_row_count, boot_count),
        ("concordance_row_count", report.concordance_row_count, conc_count),
    ]
    for name, actual, expected in checks:
        if actual != expected:
            errors.append(
                f"Gate 1 parity mismatch for {name}: got {actual!r} != expected {expected!r}"
            )


def _check_row_replicates_and_bias(
    *,
    kind: str,
    slice_label: str,
    n_bootstrap: int,
    min_valid_req: int,
    valid_replicates: int,
    is_gating: bool,
    score_diff: float,
    reported_delta: float,
    ci_low: float,
    ci_high: float,
    expected_passed: bool,
    actual_passed: bool,
    errors: list[str],
    warnings: list[str],
) -> None:
    if valid_replicates > n_bootstrap:
        errors.append(
            f"Gate 3 valid_replicates ({valid_replicates}) > n_bootstrap ({n_bootstrap}) "
            f"in {kind} row"
        )
    if valid_replicates < min_valid_req:
        msg = (
            f"Low valid {kind} replicates ({valid_replicates}/{n_bootstrap} "
            f"< {min_valid_req}) for {slice_label}"
        )
        if is_gating:
            errors.append(f"Gate 3 {msg}")
        else:
            warnings.append(msg)
    if abs(score_diff - reported_delta) > 1e-9:
        errors.append(f"Gate 3 {kind} delta inconsistency for {slice_label}")
    if reported_delta < ci_low - 1e-12 or reported_delta > ci_high + 1e-12:
        warnings.append(
            f"{kind.capitalize()} point delta ({reported_delta:.4f}) outside CI "
            f"[{ci_low:.4f}, {ci_high:.4f}] for {slice_label}"
        )
    if actual_passed != expected_passed:
        errors.append(f"Gate 3 tampered passed flag on {kind} row {slice_label}")


def _verify_gate2_gate3_bootstrap(
    *,
    boot_rows: tuple[BootstrapComparisonResult, ...],
    eval_cfg: EvalConfig,
    expected_win_counts: dict[SplitProtocol, int],
    expected_subj_counts: dict[SplitProtocol, int],
    min_valid_req: int,
    errors: list[str],
    warnings: list[str],
) -> None:
    expected_refs = expected_reference_models(eval_cfg)
    candidate_model = eval_cfg.candidate_model_name
    expected_boot_keys = {
        (proto, ckpt, candidate_model, ref, target, metric)
        for proto in EVAL_PROTOCOLS
        for ckpt in TEACHER_CHECKPOINTS
        for ref in expected_refs
        for target in EVAL_TARGETS
        for metric in eval_cfg.reported_metrics
    }
    boot_keys = [
        (r.protocol, r.checkpoint_type, r.candidate_model, r.reference_model, r.target, r.metric)
        for r in boot_rows
    ]
    if len(boot_keys) != len(set(boot_keys)):
        errors.append("Gate 2 duplicate keys in bootstrap_comparisons.parquet")
    if set(boot_keys) != expected_boot_keys:
        errors.append(
            f"Gate 2 bootstrap key set mismatch: observed={len(set(boot_keys))} vs "
            f"expected={len(expected_boot_keys)}"
        )
    sort_boot_keys = [
        (r.protocol, r.checkpoint_type, r.reference_model, r.target, r.metric) for r in boot_rows
    ]
    if sort_boot_keys != sorted(sort_boot_keys):
        errors.append("Gate 2 bootstrap_comparisons.parquet is not canonically sorted")

    for row in boot_rows:
        if row.n_windows != expected_win_counts[row.protocol]:
            errors.append(
                f"Gate 2 bootstrap n_windows mismatch for {row.protocol}: "
                f"{row.n_windows} != {expected_win_counts[row.protocol]}"
            )
        if row.n_subjects != expected_subj_counts[row.protocol]:
            errors.append(
                f"Gate 2 bootstrap n_subjects mismatch for {row.protocol}: "
                f"{row.n_subjects} != {expected_subj_counts[row.protocol]}"
            )
        is_gating = (
            row.metric == eval_cfg.primary_metric
            and row.checkpoint_type in eval_cfg.gating_checkpoints
            and row.target in eval_cfg.bootstrap_gating_targets
        )
        _check_row_replicates_and_bias(
            kind="bootstrap",
            slice_label=(
                f"{row.protocol}/{row.checkpoint_type}/"
                f"vs_{row.reference_model}/{row.target}/{row.metric}"
            ),
            n_bootstrap=eval_cfg.n_bootstrap,
            min_valid_req=min_valid_req,
            valid_replicates=row.valid_replicates,
            is_gating=is_gating,
            score_diff=row.candidate_score - row.reference_score,
            reported_delta=row.delta_obs,
            ci_low=row.ci_low,
            ci_high=row.ci_high,
            expected_passed=bool(row.ci_low > 0.0),
            actual_passed=row.passed,
            errors=errors,
            warnings=warnings,
        )


def _verify_gate2_gate3_concordance(
    *,
    conc_rows: tuple[ConcordanceAuditResult, ...],
    eval_cfg: EvalConfig,
    expected_win_counts: dict[SplitProtocol, int],
    expected_subj_counts: dict[SplitProtocol, int],
    min_valid_req: int,
    errors: list[str],
    warnings: list[str],
) -> None:
    if not eval_cfg.concordance_enabled:
        if conc_rows:
            errors.append(f"Gate 2 expected 0 concordance rows when disabled, got {len(conc_rows)}")
        return

    candidate_model = eval_cfg.candidate_model_name
    audited_pairs: list[tuple[EvalModelName, str]] = [
        (candidate_model, ckpt) for ckpt in TEACHER_CHECKPOINTS
    ]
    if eval_cfg.concordance_include_references:
        for ref_mode in eval_cfg.reference_teacher_modes:
            ref_model = TEACHER_MODE_TO_MODEL_NAME[ref_mode]
            for ckpt in TEACHER_CHECKPOINTS:
                audited_pairs.append((ref_model, ckpt))
        audited_pairs.append((eval_cfg.reference_classical_model, "none"))

    expected_conc_keys = {
        (proto, model_name, ckpt, target, metric)
        for proto in EVAL_PROTOCOLS
        for model_name, ckpt in audited_pairs
        for target in EVAL_TARGETS
        for metric in eval_cfg.concordance_reported_metrics
    }
    conc_keys = [
        (r.protocol, r.model_name, r.checkpoint_type, r.target, r.metric) for r in conc_rows
    ]
    if len(conc_keys) != len(set(conc_keys)):
        errors.append("Gate 2 duplicate keys in concordance_audit.parquet")
    if set(conc_keys) != expected_conc_keys:
        errors.append(
            f"Gate 2 concordance key set mismatch: observed={len(set(conc_keys))} vs "
            f"expected={len(expected_conc_keys)}"
        )
    if conc_keys != sorted(conc_keys):
        errors.append("Gate 2 concordance_audit.parquet is not canonically sorted")

    for crow in conc_rows:
        if crow.n_windows != expected_win_counts[crow.protocol]:
            errors.append(
                f"Gate 2 concordance n_windows mismatch for {crow.protocol}: "
                f"{crow.n_windows} != {expected_win_counts[crow.protocol]}"
            )
        if crow.n_subjects != expected_subj_counts[crow.protocol]:
            errors.append(
                f"Gate 2 concordance n_subjects mismatch for {crow.protocol}: "
                f"{crow.n_subjects} != {expected_subj_counts[crow.protocol]}"
            )
        is_gating_c = (
            crow.model_name == candidate_model
            and crow.metric == eval_cfg.concordance_metric
            and crow.checkpoint_type in eval_cfg.gating_checkpoints
            and crow.target in eval_cfg.concordance_gating_targets
        )
        expected_passed = bool(
            crow.delta_concordance > eval_cfg.concordance_min_delta
            and (not eval_cfg.concordance_require_ci_low_positive or crow.ci_low > 0.0)
        )
        _check_row_replicates_and_bias(
            kind="concordance",
            slice_label=(
                f"{crow.protocol}/{crow.model_name}/{crow.checkpoint_type}/"
                f"{crow.target}/{crow.metric}"
            ),
            n_bootstrap=eval_cfg.n_bootstrap,
            min_valid_req=min_valid_req,
            valid_replicates=crow.valid_replicates,
            is_gating=is_gating_c,
            score_diff=crow.score_concordant - crow.score_discordant,
            reported_delta=crow.delta_concordance,
            ci_low=crow.ci_low,
            ci_high=crow.ci_high,
            expected_passed=expected_passed,
            actual_passed=crow.passed,
            errors=errors,
            warnings=warnings,
        )


def _verify_gate2_and_gate3(
    *,
    boot_rows: tuple[BootstrapComparisonResult, ...],
    conc_rows: tuple[ConcordanceAuditResult, ...],
    eval_cfg: EvalConfig,
    inputs: EvalInputs,
    errors: list[str],
    warnings: list[str],
) -> None:
    min_valid_req = math.ceil(eval_cfg.min_valid_replicate_ratio * eval_cfg.n_bootstrap)
    expected_win_counts: dict[SplitProtocol, int] = {
        p: len(inputs.test_pairs_by_protocol[p]) for p in EVAL_PROTOCOLS
    }
    expected_subj_counts: dict[SplitProtocol, int] = {
        p: len({inputs.manifest_subjects[wid] for _, wid in inputs.test_pairs_by_protocol[p]})
        for p in EVAL_PROTOCOLS
    }
    _verify_gate2_gate3_bootstrap(
        boot_rows=boot_rows,
        eval_cfg=eval_cfg,
        expected_win_counts=expected_win_counts,
        expected_subj_counts=expected_subj_counts,
        min_valid_req=min_valid_req,
        errors=errors,
        warnings=warnings,
    )
    _verify_gate2_gate3_concordance(
        conc_rows=conc_rows,
        eval_cfg=eval_cfg,
        expected_win_counts=expected_win_counts,
        expected_subj_counts=expected_subj_counts,
        min_valid_req=min_valid_req,
        errors=errors,
        warnings=warnings,
    )


def _verify_verdict_rollup(
    *,
    report: EvalAuditReport,
    boot_rows: tuple[BootstrapComparisonResult, ...],
    conc_rows: tuple[ConcordanceAuditResult, ...],
    eval_cfg: EvalConfig,
    inputs: EvalInputs,
    manifest_path: Path,
    max_manifest_bytes: int,
    errors: list[str],
) -> None:
    boot_ok, b_pass, b_tot, b_fail, min_ci = evaluate_gate1_bootstrap(
        rows=boot_rows,
        eval_cfg=eval_cfg,
    )
    conc_manifest = None
    if (
        eval_cfg.concordance_enabled
        and eval_cfg.concordance_aggregation == "target_mean"
        and eval_cfg.concordance_require_ci_low_positive
    ):
        conc_manifest = load_concordance_manifest(
            manifest_path,
            max_bytes=max_manifest_bytes,
            preloaded_subjects=inputs.manifest_subjects,
            preloaded_labels=inputs.manifest_labels_by_target,
        )
    conc_outcome = evaluate_gate1_concordance(
        rows=conc_rows,
        eval_cfg=eval_cfg,
        inputs=inputs,
        manifest=conc_manifest,
        seed=report.seed,
    )
    expected_summary = Gate1CheckSummary(
        bootstrap_checks_passed=b_pass,
        bootstrap_checks_total=b_tot,
        concordance_checks_passed=conc_outcome.checks_passed,
        concordance_checks_total=conc_outcome.checks_total,
        failed_bootstrap_slices=b_fail,
        failed_concordance_slices=conc_outcome.failed_slices,
        min_bootstrap_ci_low=min_ci,
        min_concordance_delta=conc_outcome.min_concordance_delta,
    )
    if report.gate1_bootstrap_passed != boot_ok:
        errors.append(
            f"Gate 4 gate1_bootstrap_passed mismatch: {report.gate1_bootstrap_passed} != {boot_ok}"
        )
    if report.gate1_concordance_passed != conc_outcome.passed:
        errors.append(
            f"Gate 4 gate1_concordance_passed mismatch: "
            f"{report.gate1_concordance_passed} != {conc_outcome.passed}"
        )
    expected_overall = boot_ok and conc_outcome.passed
    if report.gate1_overall_passed != expected_overall:
        errors.append(
            f"Gate 4 gate1_overall_passed mismatch: "
            f"{report.gate1_overall_passed} != {expected_overall}"
        )
    s_rep = report.gate1_summary
    if (
        s_rep.bootstrap_checks_passed != expected_summary.bootstrap_checks_passed
        or s_rep.bootstrap_checks_total != expected_summary.bootstrap_checks_total
        or s_rep.concordance_checks_passed != expected_summary.concordance_checks_passed
        or s_rep.concordance_checks_total != expected_summary.concordance_checks_total
        or s_rep.failed_bootstrap_slices != expected_summary.failed_bootstrap_slices
        or s_rep.failed_concordance_slices != expected_summary.failed_concordance_slices
        or abs(s_rep.min_bootstrap_ci_low - expected_summary.min_bootstrap_ci_low)
        > eval_cfg.metric_verify_atol
        or abs(s_rep.min_concordance_delta - expected_summary.min_concordance_delta)
        > eval_cfg.metric_verify_atol
    ):
        errors.append("Gate 4 gate1_summary mismatch against recomputed row verdict")


def _verify_gate4_recomputation(
    *,
    boot_rows: tuple[BootstrapComparisonResult, ...],
    conc_rows: tuple[ConcordanceAuditResult, ...],
    inputs: EvalInputs,
    ctx: EvalContext,
    eval_cfg: EvalConfig,
    max_manifest_bytes: int,
    seed: int,
    errors: list[str],
) -> None:
    atol = eval_cfg.metric_verify_atol
    re_boot = compute_all_bootstrap_comparisons(inputs=inputs, eval_cfg=eval_cfg, seed=seed)
    re_boot_map = {
        (r.protocol, r.checkpoint_type, r.candidate_model, r.reference_model, r.target, r.metric): r
        for r in re_boot
    }
    for row in boot_rows:
        key = (
            row.protocol,
            row.checkpoint_type,
            row.candidate_model,
            row.reference_model,
            row.target,
            row.metric,
        )
        exp = re_boot_map.get(key)
        if exp is None:
            continue
        for fname in (
            "candidate_score",
            "reference_score",
            "delta_obs",
            "ci_low",
            "ci_high",
            "p_value_one_sided",
        ):
            if abs(getattr(row, fname) - getattr(exp, fname)) > atol:
                errors.append(
                    f"Gate 4 bootstrap recomputation drift on {key} field {fname}: "
                    f"{getattr(row, fname)} vs {getattr(exp, fname)}"
                )
        if row.valid_replicates != exp.valid_replicates or row.passed != exp.passed:
            errors.append(f"Gate 4 bootstrap valid_replicates/passed drift on {key}")

    if not eval_cfg.concordance_enabled:
        return

    re_conc, _ = compute_concordance_audit(
        inputs=inputs,
        manifest_path=ctx.manifest_path,
        max_manifest_bytes=max_manifest_bytes,
        eval_cfg=eval_cfg,
        seed=seed,
    )
    re_conc_map = {
        (r.protocol, r.model_name, r.checkpoint_type, r.target, r.metric): r for r in re_conc
    }
    for crow in conc_rows:
        ckey = (crow.protocol, crow.model_name, crow.checkpoint_type, crow.target, crow.metric)
        cexp = re_conc_map.get(ckey)
        if cexp is None:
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
                errors.append(
                    f"Gate 4 concordance recomputation drift on {ckey} field {fname}: "
                    f"{getattr(crow, fname)} vs {getattr(cexp, fname)}"
                )
        if (
            crow.n_concordant != cexp.n_concordant
            or crow.n_discordant != cexp.n_discordant
            or crow.valid_replicates != cexp.valid_replicates
            or crow.passed != cexp.passed
        ):
            errors.append(f"Gate 4 concordance counts/passed drift on {ckey}")


def evaluate_eval_dir(
    *,
    ctx: EvalContext,
    config: SamavConfig,
    strict_full: bool = False,
    run_recomputation: bool = True,
    check_dvc: bool = True,
    candidate_report: EvalAuditReport | None = None,
    artifact_paths: EvalArtifactPaths | None = None,
    preloaded_inputs: EvalInputs | None = None,
) -> EvalVerificationResult:
    """Execute 4-gate verification on live eval_dir or staged artifact paths."""
    if config.dataset is None or config.splits is None or config.eval is None:
        msg = "SamavConfig requires dataset, splits, and eval sections"
        raise EvaluationError(msg)
    eval_cfg = config.eval
    dataset_cfg = config.dataset
    splits_cfg = config.splits

    errors: list[str] = []
    warnings: list[str] = []
    dvc_status: DvcStatus = "skipped"

    is_live = artifact_paths is None
    boot_path = artifact_paths.bootstrap_path if artifact_paths else ctx.bootstrap_path
    conc_path = artifact_paths.concordance_path if artifact_paths else ctx.concordance_path
    audit_path = artifact_paths.audit_path if artifact_paths is not None else ctx.audit_path

    if is_live:
        _check_orphan_files(ctx.eval_dir, errors)

    report = candidate_report
    if report is None and audit_path is not None:
        try:
            check_regular_bounded_file(
                audit_path,
                max_bytes=eval_cfg.max_audit_json_bytes,
                label=EVAL_AUDIT_FILENAME,
            )
            report = read_bounded_json(
                audit_path,
                EvalAuditReport,
                max_bytes=eval_cfg.max_audit_json_bytes,
            )
        except (EvaluationError, ComputeError) as exc:
            errors.append(f"Gate 1 invalid {EVAL_AUDIT_FILENAME}: {exc}")

    if report is None:
        return EvalVerificationResult(
            dataset=ctx.dataset,
            candidate_mode=eval_cfg.candidate_mode,
            is_synthetic=ctx.is_synthetic,
            eval_dir=ctx.eval_dir,
            passed=False,
            bootstrap_row_count=0,
            concordance_row_count=0,
            gate1_overall_passed=None,
            dvc_status=dvc_status,
            audit_report=None,
            errors=tuple(errors) or ("Missing eval_audit.json",),
            warnings=tuple(warnings),
        )

    if is_live and not report.passed:
        errors.append("Gate 1 eval_audit.json records passed=False")

    try:
        inputs = preloaded_inputs or load_eval_inputs(
            ctx=ctx,
            dataset_cfg=dataset_cfg,
            splits_cfg=splits_cfg,
            eval_cfg=eval_cfg,
            strict_full=strict_full,
        )
    except EvaluationError as exc:
        errors.append(f"Gate 1 upstream validation failed: {exc}")
        inputs = None

    boot_table: pa.Table | None = None
    conc_table: pa.Table | None = None
    boot_sha = ""
    conc_sha = ""
    try:
        boot_table, boot_sha = read_bounded_eval_parquet_and_sha256(
            boot_path,
            max_bytes=eval_cfg.max_parquet_bytes,
            label=BOOTSTRAP_FILENAME,
        )
    except EvaluationError as exc:
        errors.append(f"Gate 1 unreadable {BOOTSTRAP_FILENAME}: {exc}")

    try:
        conc_table, conc_sha = read_bounded_eval_parquet_and_sha256(
            conc_path,
            max_bytes=eval_cfg.max_parquet_bytes,
            label=CONCORDANCE_FILENAME,
        )
    except EvaluationError as exc:
        errors.append(f"Gate 1 unreadable {CONCORDANCE_FILENAME}: {exc}")

    boot_rows: tuple[BootstrapComparisonResult, ...] = ()
    conc_rows: tuple[ConcordanceAuditResult, ...] = ()
    boot_count = int(boot_table.num_rows) if boot_table is not None else 0
    conc_count = int(conc_table.num_rows) if conc_table is not None else 0

    if boot_table is not None and _check_schema_exact(
        boot_table, BOOTSTRAP_ARROW_SCHEMA, label=BOOTSTRAP_FILENAME, errors=errors
    ):
        try:
            boot_rows = _parse_bootstrap_rows(boot_table)
        except (ValidationError, ValueError, TypeError) as exc:
            errors.append(f"Gate 3 invalid bootstrap row values: {exc}")

    if conc_table is not None and _check_schema_exact(
        conc_table, CONCORDANCE_ARROW_SCHEMA, label=CONCORDANCE_FILENAME, errors=errors
    ):
        try:
            conc_rows = _parse_concordance_rows(conc_table)
        except (ValidationError, ValueError, TypeError) as exc:
            errors.append(f"Gate 3 invalid concordance row values: {exc}")

    if inputs is not None and boot_sha and conc_sha:
        _verify_gate1_report_parity(
            report=report,
            ctx=ctx,
            eval_cfg=eval_cfg,
            inputs=inputs,
            boot_sha=boot_sha,
            conc_sha=conc_sha,
            boot_count=boot_count,
            conc_count=conc_count,
            errors=errors,
        )
        if (
            boot_table is not None
            and conc_table is not None
            and not any(e.startswith("Gate 3 invalid") for e in errors)
        ):
            _verify_gate2_and_gate3(
                boot_rows=boot_rows,
                conc_rows=conc_rows,
                eval_cfg=eval_cfg,
                inputs=inputs,
                errors=errors,
                warnings=warnings,
            )
            if not any(e.startswith("Gate 2") for e in errors):
                try:
                    _verify_verdict_rollup(
                        report=report,
                        boot_rows=boot_rows,
                        conc_rows=conc_rows,
                        eval_cfg=eval_cfg,
                        inputs=inputs,
                        manifest_path=ctx.manifest_path,
                        max_manifest_bytes=dataset_cfg.max_manifest_bytes,
                        errors=errors,
                    )
                except EvaluationError as exc:
                    errors.append(f"Gate 4 verdict rollup failed: {exc}")
                if run_recomputation and not errors:
                    try:
                        _verify_gate4_recomputation(
                            boot_rows=boot_rows,
                            conc_rows=conc_rows,
                            inputs=inputs,
                            ctx=ctx,
                            eval_cfg=eval_cfg,
                            max_manifest_bytes=dataset_cfg.max_manifest_bytes,
                            seed=report.seed,
                            errors=errors,
                        )
                    except EvaluationError as exc:
                        errors.append(f"Gate 4 recomputation failed: {exc}")

    if check_dvc and not ctx.is_synthetic and is_live:
        dvc_status, dvc_warn = check_dvc_status(
            ctx.eval_dir,
            timeout_seconds=splits_cfg.dvc_status_timeout_seconds,
        )
        if dvc_warn is not None:
            warnings.append(dvc_warn)

    return EvalVerificationResult(
        dataset=ctx.dataset,
        candidate_mode=eval_cfg.candidate_mode,
        is_synthetic=ctx.is_synthetic,
        eval_dir=ctx.eval_dir,
        passed=len(errors) == 0,
        bootstrap_row_count=boot_count,
        concordance_row_count=conc_count,
        gate1_overall_passed=report.gate1_overall_passed,
        dvc_status=dvc_status,
        audit_report=report,
        errors=tuple(errors),
        warnings=tuple(warnings),
    )


def verify_eval(
    *,
    config: SamavConfig,
    dataset: str,
    synthetic: bool = False,
    strict_full: bool = False,
    check_dvc: bool = True,
    data_dir: Path | None = None,
    processed_dir: Path | None = None,
    splits_dir: Path | None = None,
    baselines_dir: Path | None = None,
    teacher_root: Path | None = None,
    eval_dir: Path | None = None,
) -> EvalVerificationResult:
    """Public read-only 4-gate verification entry point for P1-S12 artifacts."""
    ctx = resolve_eval_context(
        config=config,
        dataset=dataset,
        synthetic=synthetic,
        data_dir=data_dir,
        processed_dir=processed_dir,
        splits_dir=splits_dir,
        baselines_dir=baselines_dir,
        teacher_root=teacher_root,
        eval_dir=eval_dir,
    )
    return evaluate_eval_dir(
        ctx=ctx,
        config=config,
        strict_full=strict_full,
        run_recomputation=True,
        check_dvc=check_dvc,
    )
