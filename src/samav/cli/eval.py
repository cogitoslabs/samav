"""Unified Typer + Rich CLI subcommands for `samav eval ...`."""

import json
import re
from pathlib import Path
from typing import Annotated, Any, Final, Literal, cast

import typer
from rich.console import Console
from rich.table import Table

from samav.config.loader import (
    ConfigLoadRequest,
    load_config,
    resolve_default_config_dir,
    resolve_skip_cloud,
)
from samav.config.schema import (
    SAFE_IDENTIFIER_PATTERN,
    EncoderName,
    EvalCandidateMode,
    Gate1CandidateModeChoice,
    IdentityProbeModesChoice,
    SamavConfig,
    TransferMode,
    TransferModesChoice,
)
from samav.errors import EvaluationError, SamavError
from samav.eval._io import (
    build_eval_config_overrides,
    read_bounded_eval_parquet,
    resolve_eval_context,
)
from samav.eval.gate1 import (
    Gate1PipelineRequest,
    plan_gate1_dry_run,
    run_gate1_pipeline,
    verify_gate1,
)
from samav.eval.identity_probe import (
    IdentityProbeRequest,
    plan_identity_probe_dry_run,
    resolve_identity_probe_paths,
    run_identity_probe_pipeline,
    verify_identity_probe,
)
from samav.eval.pipeline import EvalPipelineRequest, plan_eval_dry_run, run_eval_pipeline
from samav.eval.schemas import (
    BOOTSTRAP_FILENAME,
    CONCORDANCE_FILENAME,
    EVAL_PROTOCOLS,
    PROBE_METRICS_FILENAME,
    TEACHER_MODE_TO_MODEL_NAME,
    EvalAuditReport,
    EvalDryRunPlan,
    EvalVerificationResult,
    Gate1DryRunPlan,
    Gate1Report,
    Gate1VerificationResult,
    IdentityProbeAuditReport,
    IdentityProbeDryRunPlan,
    IdentityProbeVerificationResult,
    TransferAuditReport,
    TransferDryRunPlan,
    TransferVerificationResult,
)
from samav.eval.transfer import (
    TransferPipelineRequest,
    plan_transfer_dry_run,
    run_transfer_pipeline,
    verify_transfer,
)
from samav.eval.verifier import verify_eval

_TEACHER_AUDIT_FILENAME: Final[str] = "teacher_audit.json"

eval_app = typer.Typer(
    help="Gate 1 paired subject-level bootstrap CI & DEAP concordance evaluation.",
    no_args_is_help=True,
)
_console = Console()
_SAFE_ID_RE: Final[re.Pattern[str]] = re.compile(SAFE_IDENTIFIER_PATTERN)

DatasetArg = Annotated[str, typer.Argument(help="Dataset identifier (e.g., deap).")]
CandidateModeOpt = Annotated[
    EvalCandidateMode | None,
    typer.Option("--candidate-mode", help="Candidate teacher mode (multimodal|full_multimodal)."),
]
SyntheticOpt = Annotated[
    bool,
    typer.Option("--synthetic", help="Use isolated synthetic upstream and eval directories."),
]
StrictFullOpt = Annotated[
    bool,
    typer.Option("--strict-full", help="Require full expected subjects/windows even if synthetic."),
]
SkipDvcOpt = Annotated[
    bool,
    typer.Option("--skip-dvc", help="Skip dvc status check."),
]
FormatOpt = Annotated[
    Literal["text", "json"],
    typer.Option("--format", help="Output format: text or json."),
]
DataDirOpt = Annotated[Path | None, typer.Option("--data-dir", help="Override root data dir.")]
ProcessedDirOpt = Annotated[
    Path | None, typer.Option("--processed-dir", help="Override processed manifest dir.")
]
SplitsDirOpt = Annotated[Path | None, typer.Option("--splits-dir", help="Override splits dir.")]
BaselinesDirOpt = Annotated[
    Path | None, typer.Option("--baselines-dir", help="Override baselines dir.")
]
TeacherRootOpt = Annotated[
    Path | None, typer.Option("--teacher-root", help="Override teacher dataset root dir.")
]
EvalDirOpt = Annotated[Path | None, typer.Option("--eval-dir", help="Override eval output dir.")]
ConfigDirOpt = Annotated[
    Path | None, typer.Option("--config-dir", help="Override Hydra configs directory.")
]
OverridesOpt = Annotated[
    list[str] | None,
    typer.Option("-o", "--override", help="Repeatable Hydra config override."),
]


def _load_eval_config(
    *,
    dataset: str,
    candidate_mode: EvalCandidateMode | None,
    config_dir: Path | None,
    overrides: list[str] | None,
) -> SamavConfig:
    if not _SAFE_ID_RE.fullmatch(dataset):
        msg = f"Invalid dataset identifier {dataset!r}: must match {SAFE_IDENTIFIER_PATTERN}"
        raise EvaluationError(msg)
    resolved_dir = config_dir if config_dir is not None else resolve_default_config_dir()
    resolved_overrides = build_eval_config_overrides(
        dataset=dataset,
        candidate_mode=candidate_mode,
        extra_overrides=overrides or (),
        config_dir=resolved_dir,
    )
    cfg = load_config(
        ConfigLoadRequest(
            config_dir=resolved_dir,
            overrides=resolved_overrides,
        )
    )
    if cfg.eval is None:
        msg = "SamavConfig.eval is missing from configuration"
        raise EvaluationError(msg)
    return cfg


def _render_dry_run_plan(plan: EvalDryRunPlan) -> None:
    table = Table(title=f"Gate 1 Eval Dry-Run Plan ({plan.dataset} / {plan.candidate_mode})")
    table.add_column("Field", style="cyan")
    table.add_column("Value")
    table.add_row("Candidate Model", f"{plan.candidate_model} ({plan.candidate_mode})")
    table.add_row("Reference Teachers", ", ".join(plan.reference_teacher_modes))
    table.add_row("Reference Classical", plan.reference_classical_model)
    table.add_row("Synthetic", str(plan.is_synthetic))
    table.add_row("Subjects / Windows", f"{plan.n_subjects} / {plan.n_windows}")
    table.add_row("Bootstrap Replicates", str(plan.n_bootstrap))
    table.add_row("Primary Metric", plan.primary_metric)
    table.add_row(
        "Concordance",
        f"enabled={plan.concordance_enabled}, metric={plan.concordance_metric}, "
        f"agg={plan.concordance_aggregation}",
    )
    table.add_row(
        "Expected Rows (Boot / Conc)",
        f"{plan.expected_bootstrap_rows} / {plan.expected_concordance_rows}",
    )
    table.add_row("Eval Dir", str(plan.eval_dir))
    table.add_row("Manifest SHA-256", plan.manifest_sha256[:16])
    _console.print(table)


def _short_ref_label(model_name: str) -> str:
    if model_name.endswith("_classical"):
        return "vs classical"
    if model_name.endswith("_teacher"):
        return f"vs {model_name.removesuffix('_teacher')}"
    return f"vs {model_name}"


def _fmt_signed_3(val: float) -> str:
    text = f"{val:+.3f}"
    return text.replace("+0.", "+.").replace("-0.", "-.")


def _load_encoder_summary(teacher_dir: Path, *, max_bytes: int) -> str | None:
    audit_path = teacher_dir / _TEACHER_AUDIT_FILENAME
    if not audit_path.is_file() or audit_path.is_symlink():
        return None
    try:
        if audit_path.stat().st_size > max_bytes:
            return None
        payload = json.loads(audit_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            return None
        provenance = payload.get("modality_provenance")
        if not isinstance(provenance, dict):
            return None
        parts: list[str] = []
        for mod in sorted(provenance):
            entry = provenance[mod]
            if isinstance(entry, dict) and isinstance(entry.get("encoder_name"), str):
                parts.append(f"{mod}={entry['encoder_name']}")
        return ", ".join(parts) if parts else None
    except (OSError, ValueError):
        return None


def _load_eval_rows(path: Path, *, max_bytes: int) -> list[dict[str, Any]] | None:
    if not path.is_file() or path.is_symlink():
        return None
    try:
        table = read_bounded_eval_parquet(path, max_bytes=max_bytes, label=path.name)
        return cast(list[dict[str, Any]], table.to_pylist())
    except (EvaluationError, OSError, ValueError):
        return None


def _render_bootstrap_matrix(
    report: EvalAuditReport,
    boot_rows: list[dict[str, Any]],
) -> None:
    ref_models = [
        *[TEACHER_MODE_TO_MODEL_NAME[m] for m in report.reference_teacher_modes],
        report.reference_classical_model,
    ]
    gating_ckpts = list(report.gating_checkpoints)
    gating_targets = list(report.bootstrap_gating_targets)
    index: dict[tuple[str, str, str, str], dict[str, Any]] = {
        (
            str(r["protocol"]),
            str(r["checkpoint_type"]),
            str(r["target"]),
            str(r["reference_model"]),
        ): r
        for r in boot_rows
        if str(r["metric"]) == report.primary_metric
    }
    protocols = [p for p in EVAL_PROTOCOLS if any(k[0] == p for k in index)]

    table = Table(
        title=(f"Bootstrap Lift — {report.primary_metric.upper()} (pass requires 95% CI low > 0)")
    )
    table.add_column("Protocol", style="cyan")
    table.add_column("Ckpt", style="magenta")
    table.add_column("Target", style="green")
    table.add_column("Cand", justify="right")
    for ref in ref_models:
        table.add_column(_short_ref_label(ref), justify="right")

    sig_worse_count = 0
    sig_worse_protos: list[str] = []
    closest_row: dict[str, Any] | None = None
    gating_total = 0

    for proto in protocols:
        for ckpt in gating_ckpts:
            for target in gating_targets:
                cand_val: float | None = None
                cells: list[str] = []
                for ref in ref_models:
                    row = index.get((proto, ckpt, target, ref))
                    if row is None:
                        cells.append("-")
                        continue
                    gating_total += 1
                    cand_val = float(row["candidate_score"])
                    delta = float(row["delta_obs"])
                    ci_lo = float(row["ci_low"])
                    ci_hi = float(row["ci_high"])
                    if bool(row["passed"]):
                        tag = "[bold green]OK[/bold green]"
                    elif ci_hi < 0.0:
                        tag = "[bold red]X[/bold red]"
                        sig_worse_count += 1
                        if proto not in sig_worse_protos:
                            sig_worse_protos.append(proto)
                    else:
                        tag = "[yellow]~[/yellow]"
                    cells.append(
                        f"{_fmt_signed_3(delta)} [{_fmt_signed_3(ci_lo)},{_fmt_signed_3(ci_hi)}] "
                        f"{tag}"
                    )
                    if not bool(row["passed"]) and (
                        closest_row is None
                        or (ci_lo, -float(row["p_value_one_sided"]))
                        > (
                            float(closest_row["ci_low"]),
                            -float(closest_row["p_value_one_sided"]),
                        )
                    ):
                        closest_row = row
                cand_str = f"{cand_val:.3f}" if cand_val is not None else "-"
                table.add_row(proto, ckpt, target, cand_str, *cells)

    _console.print(table)
    _console.print(
        "  Legend: [bold green]OK[/bold green] pass (ci_low > 0)   "
        "[yellow]~[/yellow] inconclusive (CI spans 0)   "
        "[bold red]X[/bold red] sig. worse (ci_high < 0)"
    )
    notes: list[str] = []
    if closest_row is not None:
        notes.append(
            f"Closest: {closest_row['protocol']}/{closest_row['checkpoint_type']} "
            f"{closest_row['target']} {_short_ref_label(str(closest_row['reference_model']))} "
            f"({float(closest_row['delta_obs']):+.4f}, "
            f"CI [{float(closest_row['ci_low']):+.4f}, {float(closest_row['ci_high']):+.4f}], "
            f"p={float(closest_row['p_value_one_sided']):.3f})"
        )
    if sig_worse_count:
        notes.append(
            f"Sig. worse: {sig_worse_count}/{gating_total} ({', '.join(sig_worse_protos)})"
        )
    diag_scores = [
        float(r["candidate_score"])
        for r in boot_rows
        if str(r["metric"]) == report.primary_metric
        and str(r["target"]) not in gating_targets
        and str(r["checkpoint_type"]) in gating_ckpts
    ]
    if diag_scores:
        notes.append(f"Diagnostic (non-gating): {min(diag_scores):.3f}-{max(diag_scores):.3f}")
    if notes:
        _console.print("  " + " | ".join(notes))


def _render_concordance_matrix(
    report: EvalAuditReport,
    conc_rows: list[dict[str, Any]],
) -> None:
    gating_ckpts = list(report.gating_checkpoints)
    gating_targets = list(report.concordance_gating_targets)
    index: dict[tuple[str, str, str], dict[str, Any]] = {
        (str(r["protocol"]), str(r["checkpoint_type"]), str(r["target"])): r
        for r in conc_rows
        if str(r["metric"]) == report.concordance_metric
        and str(r["model_name"]) == report.candidate_model
    }
    protocols = [p for p in EVAL_PROTOCOLS if any(k[0] == p for k in index)]
    bar = report.concordance_min_delta
    agg_label = "Mean Δ" if report.concordance_aggregation == "target_mean" else "Min Δ"

    table = Table(
        title=(
            f"DEAP Concordance — {report.concordance_metric} "
            f"(pass requires {report.concordance_aggregation} Δ > {bar:+.3f})"
        )
    )
    table.add_column("Protocol", style="cyan")
    table.add_column("Ckpt", style="magenta")
    for target in gating_targets:
        table.add_column(f"{target} Δ", justify="right")
    table.add_column(agg_label, justify="right")
    table.add_column("vs Bar", justify="right")
    table.add_column("Status", justify="center")

    positive_rows = 0
    total_rows = 0
    closest_label: str | None = None
    closest_gap = float("-inf")
    closest_val = 0.0

    for proto in protocols:
        for ckpt in gating_ckpts:
            deltas: list[float] = []
            ci_lows: list[float] = []
            target_cells: list[str] = []
            for target in gating_targets:
                row = index.get((proto, ckpt, target))
                if row is None:
                    target_cells.append("-")
                    continue
                d_val = float(row["delta_concordance"])
                c_lo = float(row["ci_low"])
                deltas.append(d_val)
                ci_lows.append(c_lo)
                mark = "*" if d_val > bar else ""
                target_cells.append(f"{_fmt_signed_3(d_val)}{mark}")
            if not deltas:
                continue
            total_rows += 1
            agg_val = (
                sum(deltas) / len(deltas)
                if report.concordance_aggregation == "target_mean"
                else min(deltas)
            )
            if agg_val > 0.0:
                positive_rows += 1
            gap = agg_val - bar
            if report.concordance_require_ci_low_positive:
                row_passed = agg_val > bar and all(c > 0.0 for c in ci_lows)
            else:
                row_passed = agg_val > bar
            if not row_passed and gap > closest_gap:
                closest_gap = gap
                closest_label = f"{proto}/{ckpt}"
                closest_val = agg_val
            status_str = "[bold green]PASS[/bold green]" if row_passed else "[yellow]MISS[/yellow]"
            table.add_row(
                proto,
                ckpt,
                *target_cells,
                f"{agg_val:+.4f}",
                f"{gap:+.4f}",
                status_str,
            )

    _console.print(table)
    summary_parts = [f"Positive gaps: {positive_rows}/{total_rows} (* > bar)"]
    if closest_label is not None:
        summary_parts.append(
            f"Closest: {closest_label} ({closest_val:+.4f}, gap {closest_gap:+.4f})"
        )
    _console.print("  " + " | ".join(summary_parts))


def _render_eval_report(
    report: EvalAuditReport,
    *,
    eval_dir: Path | None = None,
    candidate_teacher_dir: Path | None = None,
    max_parquet_bytes: int = 268_435_456,
    max_audit_json_bytes: int = 4_194_304,
) -> None:
    verify_style = "bold green" if report.passed else "bold red"
    gate_style = "bold green" if report.gate1_overall_passed else "bold red"
    s = report.gate1_summary

    encoders_str = (
        _load_encoder_summary(candidate_teacher_dir, max_bytes=max_audit_json_bytes)
        if candidate_teacher_dir is not None
        else None
    )
    meta_parts = [
        f"{report.n_subjects} subj, {report.n_windows} win",
        f"B={report.n_bootstrap}",
    ]
    if encoders_str:
        meta_parts.insert(0, encoders_str)

    _console.print(
        f"[bold]Gate 1 Evaluation — {report.dataset} / {report.candidate_mode}[/bold] "
        f"({' | '.join(meta_parts)})"
    )
    _console.print(
        f"  Integrity Verification : [{verify_style}]"
        f"{'PASS' if report.passed else 'FAIL'}[/{verify_style}]  "
        f"({len(report.errors)} errors, {len(report.warnings)} warnings, "
        f"cache_hit={report.cache_hit}, dvc={report.dvc_status}, "
        f"{report.elapsed_sec:.2f}s, mlflow={report.mlflow_run_id or '-'})"
    )
    _console.print(
        f"  Statistical Gate 1     : [{gate_style}]"
        f"{'PASS' if report.gate1_overall_passed else 'FAIL'}[/{gate_style}]  "
        f"(Bootstrap {s.bootstrap_checks_passed}/{s.bootstrap_checks_total} | "
        f"Concordance {s.concordance_checks_passed}/{s.concordance_checks_total})"
    )

    boot_rows = (
        _load_eval_rows(eval_dir / BOOTSTRAP_FILENAME, max_bytes=max_parquet_bytes)
        if eval_dir is not None
        else None
    )
    conc_rows = (
        _load_eval_rows(eval_dir / CONCORDANCE_FILENAME, max_bytes=max_parquet_bytes)
        if (eval_dir is not None and report.concordance_enabled)
        else None
    )

    if boot_rows is not None:
        _render_bootstrap_matrix(report, boot_rows)
        if report.concordance_enabled and conc_rows is not None:
            _render_concordance_matrix(report, conc_rows)
    else:
        for slice_name in s.failed_bootstrap_slices:
            _console.print(f"[red]BOOT FAIL:[/red] {slice_name}")
        for slice_name in s.failed_concordance_slices:
            _console.print(f"[red]CONC FAIL:[/red] {slice_name}")

    for warn in report.warnings:
        _console.print(f"[yellow]WARN:[/yellow] {warn}")
    for err in report.errors:
        _console.print(f"[red]ERROR:[/red] {err}")


def _render_verification_result(result: EvalVerificationResult) -> None:
    status_style = "bold green" if result.passed else "bold red"
    table = Table(title=f"Gate 1 Eval Verification ({result.dataset} / {result.candidate_mode})")
    table.add_column("Check", style="cyan")
    table.add_column("Value")
    table.add_row(
        "Verification",
        f"[{status_style}]{'PASS' if result.passed else 'FAIL'}[/{status_style}]",
    )
    table.add_row("Eval Dir", str(result.eval_dir))
    table.add_row(
        "Rows (Boot / Conc)",
        f"{result.bootstrap_row_count} / {result.concordance_row_count}",
    )
    table.add_row("Gate 1 Overall", str(result.gate1_overall_passed))
    table.add_row("DVC Status", result.dvc_status)
    _console.print(table)
    for warn in result.warnings:
        _console.print(f"[yellow]WARN:[/yellow] {warn}")
    for err in result.errors:
        _console.print(f"[red]ERROR:[/red] {err}")


@eval_app.command("run")
def eval_run_cmd(
    dataset: DatasetArg,
    candidate_mode: CandidateModeOpt = None,
    synthetic: SyntheticOpt = False,
    strict_full: StrictFullOpt = False,
    force: Annotated[
        bool,
        typer.Option("--force", help="Bypass cache hit and recompute evaluation."),
    ] = False,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Validate upstream artifacts without writing outputs."),
    ] = False,
    skip_cloud: Annotated[
        bool,
        typer.Option("--skip-cloud", help="Skip MLflow logging for offline runs."),
    ] = False,
    skip_dvc: SkipDvcOpt = False,
    fail_on_gate: Annotated[
        bool,
        typer.Option("--fail-on-gate", help="Exit 1 when gate1_overall_passed is False."),
    ] = False,
    output_format: FormatOpt = "text",
    data_dir: DataDirOpt = None,
    processed_dir: ProcessedDirOpt = None,
    splits_dir: SplitsDirOpt = None,
    baselines_dir: BaselinesDirOpt = None,
    teacher_root: TeacherRootOpt = None,
    eval_dir: EvalDirOpt = None,
    config_dir: ConfigDirOpt = None,
    override: OverridesOpt = None,
) -> None:
    """Run paired subject-level bootstrap CI & DEAP concordance evaluation."""
    try:
        cfg = _load_eval_config(
            dataset=dataset,
            candidate_mode=candidate_mode,
            config_dir=config_dir,
            overrides=override,
        )
        req = EvalPipelineRequest(
            config=cfg,
            dataset=dataset,
            synthetic=synthetic,
            strict_full=strict_full,
            force=force,
            skip_cloud=resolve_skip_cloud(skip_cloud),
            skip_dvc=skip_dvc,
            data_dir=data_dir,
            processed_dir=processed_dir,
            splits_dir=splits_dir,
            baselines_dir=baselines_dir,
            teacher_root=teacher_root,
            eval_dir=eval_dir,
        )
        if dry_run:
            plan = plan_eval_dry_run(req)
            if output_format == "json":
                typer.echo(json.dumps(plan.model_dump(mode="json"), indent=2, sort_keys=True))
            else:
                _render_dry_run_plan(plan)
            return
        report = run_eval_pipeline(req)
    except SamavError as exc:
        _console.print(f"[red]ERROR:[/red] {exc}")
        raise typer.Exit(code=1) from None

    if output_format == "json":
        typer.echo(json.dumps(report.model_dump(mode="json"), indent=2, sort_keys=True))
    else:
        ctx = resolve_eval_context(
            config=cfg,
            dataset=dataset,
            synthetic=synthetic,
            data_dir=data_dir,
            processed_dir=processed_dir,
            splits_dir=splits_dir,
            baselines_dir=baselines_dir,
            teacher_root=teacher_root,
            eval_dir=eval_dir,
        )
        eval_cfg = cfg.eval
        _render_eval_report(
            report,
            eval_dir=ctx.eval_dir,
            candidate_teacher_dir=ctx.candidate_teacher_dir,
            max_parquet_bytes=eval_cfg.max_parquet_bytes if eval_cfg is not None else 268_435_456,
            max_audit_json_bytes=eval_cfg.max_audit_json_bytes
            if eval_cfg is not None
            else 4_194_304,
        )

    if not report.passed or (fail_on_gate and not report.gate1_overall_passed):
        raise typer.Exit(code=1)


@eval_app.command("verify")
def eval_verify_cmd(
    dataset: DatasetArg,
    candidate_mode: CandidateModeOpt = None,
    synthetic: SyntheticOpt = False,
    strict_full: StrictFullOpt = False,
    skip_dvc: SkipDvcOpt = False,
    output_format: FormatOpt = "text",
    data_dir: DataDirOpt = None,
    processed_dir: ProcessedDirOpt = None,
    splits_dir: SplitsDirOpt = None,
    baselines_dir: BaselinesDirOpt = None,
    teacher_root: TeacherRootOpt = None,
    eval_dir: EvalDirOpt = None,
    config_dir: ConfigDirOpt = None,
    override: OverridesOpt = None,
) -> None:
    """Read-only 4-gate verification of persisted Gate 1 evaluation outputs."""
    try:
        cfg = _load_eval_config(
            dataset=dataset,
            candidate_mode=candidate_mode,
            config_dir=config_dir,
            overrides=override,
        )
        result = verify_eval(
            config=cfg,
            dataset=dataset,
            synthetic=synthetic,
            strict_full=strict_full,
            check_dvc=not skip_dvc,
            data_dir=data_dir,
            processed_dir=processed_dir,
            splits_dir=splits_dir,
            baselines_dir=baselines_dir,
            teacher_root=teacher_root,
            eval_dir=eval_dir,
        )
    except SamavError as exc:
        _console.print(f"[red]ERROR:[/red] {exc}")
        raise typer.Exit(code=1) from None

    if output_format == "json":
        typer.echo(json.dumps(result.model_dump(mode="json"), indent=2, sort_keys=True))
    else:
        _render_verification_result(result)

    if not result.passed:
        raise typer.Exit(code=1)


def _resolve_transfer_modes(modes: TransferModesChoice) -> tuple[TransferMode, ...]:
    if modes == "all":
        return ("multimodal", "eeg_only")
    return (modes,)


def _load_transfer_config(
    *,
    target: str,
    config_dir: Path | None,
    overrides: list[str] | None,
) -> SamavConfig:
    if not _SAFE_ID_RE.fullmatch(target):
        msg = f"Invalid target dataset identifier {target!r}: must match {SAFE_IDENTIFIER_PATTERN}"
        raise EvaluationError(msg)
    resolved_dir = config_dir if config_dir is not None else resolve_default_config_dir()
    extra = list(overrides or ())
    has_eval_preset = any(ov.lstrip("+~ ").split("=", 1)[0].strip() == "eval" for ov in extra)
    if not has_eval_preset:
        extra = ["eval=transfer", *extra]
    resolved_overrides = build_eval_config_overrides(
        dataset=target,
        candidate_mode=None,
        extra_overrides=extra,
        config_dir=resolved_dir,
    )
    cfg = load_config(
        ConfigLoadRequest(
            config_dir=resolved_dir,
            overrides=resolved_overrides,
        )
    )
    if cfg.eval is None or cfg.dataset is None:
        msg = "SamavConfig requires dataset and eval sections for transfer"
        raise EvaluationError(msg)
    if cfg.dataset.name != target:
        msg = f"Loaded dataset config {cfg.dataset.name!r} does not match target dataset {target!r}"
        raise EvaluationError(msg)
    if cfg.eval.candidate_mode == "full_multimodal" and not any(
        ch.modality == "eda" for ch in cfg.dataset.channels
    ):
        msg = f"full_multimodal is not supported on 0-EDA target dataset {target!r}"
        raise EvaluationError(msg)
    return cfg


def _render_transfer_dry_run_plan(plan: TransferDryRunPlan) -> None:
    table = Table(
        title=f"Zero-Shot Transfer Dry-Run Plan ({plan.source_dataset} -> {plan.target_dataset})"
    )
    table.add_column("Field", style="cyan")
    table.add_column("Value")
    table.add_row("Modes", ", ".join(plan.evaluated_modes))
    table.add_row("Trainer / Synthetic", f"{plan.trainer} / {plan.is_synthetic}")
    table.add_row(
        "Encoders",
        ", ".join(f"{m}={r.encoder_name}" for m, r in sorted(plan.modality_parity.items())),
    )
    table.add_row("Target Subj / Win", f"{plan.target_n_subjects} / {plan.target_n_windows}")
    table.add_row(
        "Source Folds",
        ", ".join(f"{p}={n}" for p, n in sorted(plan.source_folds_by_protocol.items())),
    )
    table.add_row(
        "Expected Rows (Pred/Boot/Conc)",
        (
            f"{plan.expected_prediction_rows} / "
            f"{plan.expected_bootstrap_rows} / "
            f"{plan.expected_concordance_rows}"
        ),
    )
    table.add_row("Transfer Dir", str(plan.transfer_dir))
    _console.print(table)


def _render_transfer_report(report: TransferAuditReport) -> None:
    v_style = "bold green" if report.passed else "bold red"
    o_style = "bold green" if report.transfer_overall_passed else "bold red"
    s = report.gate_summary
    enc_summary = ", ".join(
        f"{m}={r.encoder_name}" for m, r in sorted(report.modality_parity.items())
    )
    _console.print(
        f"[bold]Zero-Shot Transfer — {report.source_dataset} -> {report.target_dataset}[/bold] "
        f"({enc_summary} | {report.target_n_subjects} subj, {report.target_n_windows} win | "
        f"B={report.n_bootstrap})"
    )
    _console.print(
        f"  Integrity Verification : [{v_style}]{'PASS' if report.passed else 'FAIL'}[/{v_style}] "
        f"(cache_hit={report.cache_hit}, dvc={report.dvc_status}, {report.elapsed_sec:.2f}s, "
        f"mlflow={report.mlflow_run_id or '-'})"
    )
    _console.print(
        f"  Transfer Overall       : [{o_style}]"
        f"{'PASS' if report.transfer_overall_passed else 'FAIL'}[/{o_style}] "
        f"(vs_chance={s.vs_chance_checks_passed}/{s.vs_chance_checks_total} | "
        f"vs_eeg_only={s.vs_eeg_only_checks_passed}/{s.vs_eeg_only_checks_total} | "
        f"concordance={s.concordance_checks_passed}/{s.concordance_checks_total})"
    )
    if report.target_dataset_caveats:
        _console.print(f"  Target Caveats         : {', '.join(report.target_dataset_caveats)}")
    for warn in report.warnings:
        _console.print(f"[yellow]WARN:[/yellow] {warn}")
    for err in report.errors:
        _console.print(f"[red]ERROR:[/red] {err}")


def _render_transfer_verification(result: TransferVerificationResult) -> None:
    style = "bold green" if result.passed else "bold red"
    title = f"Zero-Shot Transfer Verification ({result.source_dataset} -> {result.target_dataset})"
    table = Table(title=title)
    table.add_column("Check", style="cyan")
    table.add_column("Value")
    table.add_row("Verification", f"[{style}]{'PASS' if result.passed else 'FAIL'}[/{style}]")
    table.add_row("Transfer Dir", str(result.transfer_dir))
    table.add_row(
        "Rows (Pred/Boot/Conc)",
        (
            f"{result.predictions_row_count} / "
            f"{result.bootstrap_row_count} / "
            f"{result.concordance_row_count}"
        ),
    )
    table.add_row("Transfer Overall", str(result.transfer_overall_passed))
    table.add_row("DVC Status", result.dvc_status)
    _console.print(table)
    for warn in result.warnings:
        _console.print(f"[yellow]WARN:[/yellow] {warn}")
    for err in result.errors:
        _console.print(f"[red]ERROR:[/red] {err}")


@eval_app.command("transfer")
def eval_transfer_cmd(
    source: Annotated[str, typer.Option("--source", help="Source dataset (e.g., deap).")] = "deap",
    target: Annotated[str, typer.Option("--target", help="Target dataset (e.g., dens).")] = "dens",
    modes: Annotated[
        TransferModesChoice,
        typer.Option("--modes", help="Modes to transfer: all, multimodal, or eeg_only."),
    ] = "all",
    expected_trainer: Annotated[
        Literal["torch", "mock"] | None,
        typer.Option("--expected-trainer", help="Assert source trainer (torch|mock)."),
    ] = None,
    eeg_encoder: Annotated[
        EncoderName | None,
        typer.Option("--eeg-encoder", help="Optional assertion on source EEG encoder."),
    ] = None,
    ppg_encoder: Annotated[
        EncoderName | None,
        typer.Option("--ppg-encoder", help="Optional assertion on source PPG encoder."),
    ] = None,
    synthetic: SyntheticOpt = False,
    strict_full: StrictFullOpt = False,
    force: Annotated[
        bool,
        typer.Option("--force", help="Bypass cache hit and recompute zero-shot transfer."),
    ] = False,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Validate upstream inputs without writing outputs."),
    ] = False,
    fail_on_gate: Annotated[
        bool,
        typer.Option("--fail-on-gate", help="Exit 1 when transfer_overall_passed is False."),
    ] = False,
    skip_cloud: Annotated[
        bool,
        typer.Option("--skip-cloud", help="Skip MLflow logging for offline runs."),
    ] = False,
    skip_dvc: SkipDvcOpt = False,
    data_dir: DataDirOpt = None,
    source_data_dir: Annotated[
        Path | None,
        typer.Option("--source-data-dir", help="Override data root for source dataset."),
    ] = None,
    target_data_dir: Annotated[
        Path | None,
        typer.Option("--target-data-dir", help="Override data root for target dataset."),
    ] = None,
    transfer_dir: Annotated[
        Path | None,
        typer.Option("--transfer-dir", help="Override transfer output directory."),
    ] = None,
    config_dir: ConfigDirOpt = None,
    override: OverridesOpt = None,
    output_format: FormatOpt = "text",
) -> None:
    """Evaluate frozen source Teacher checkpoints zero-shot on a target dataset."""
    try:
        cfg = _load_transfer_config(target=target, config_dir=config_dir, overrides=override)
        req = TransferPipelineRequest(
            config=cfg,
            source_dataset=source,
            target_dataset=target,
            modes=_resolve_transfer_modes(modes),
            expected_trainer=expected_trainer,
            eeg_encoder=eeg_encoder,
            ppg_encoder=ppg_encoder,
            synthetic=synthetic,
            strict_full=strict_full,
            force=force,
            skip_cloud=resolve_skip_cloud(skip_cloud),
            skip_dvc=skip_dvc,
            data_dir=data_dir,
            source_data_dir=source_data_dir,
            target_data_dir=target_data_dir,
            transfer_dir=transfer_dir,
        )
        if dry_run:
            plan = plan_transfer_dry_run(req)
            if output_format == "json":
                typer.echo(json.dumps(plan.model_dump(mode="json"), indent=2, sort_keys=True))
            else:
                _render_transfer_dry_run_plan(plan)
            return
        report = run_transfer_pipeline(req)
    except SamavError as exc:
        _console.print(f"[red]ERROR:[/red] {exc}")
        raise typer.Exit(code=1) from None

    if output_format == "json":
        typer.echo(json.dumps(report.model_dump(mode="json"), indent=2, sort_keys=True))
    else:
        _render_transfer_report(report)

    if not report.passed or (fail_on_gate and not report.transfer_overall_passed):
        raise typer.Exit(code=1)


@eval_app.command("verify-transfer")
def eval_verify_transfer_cmd(
    source: Annotated[str, typer.Option("--source", help="Source dataset (e.g., deap).")] = "deap",
    target: Annotated[str, typer.Option("--target", help="Target dataset (e.g., dens).")] = "dens",
    modes: Annotated[
        TransferModesChoice,
        typer.Option("--modes", help="Modes expected: all, multimodal, or eeg_only."),
    ] = "all",
    synthetic: SyntheticOpt = False,
    strict_full: StrictFullOpt = False,
    skip_dvc: SkipDvcOpt = False,
    data_dir: DataDirOpt = None,
    source_data_dir: Annotated[
        Path | None,
        typer.Option("--source-data-dir", help="Override data root for source dataset."),
    ] = None,
    target_data_dir: Annotated[
        Path | None,
        typer.Option("--target-data-dir", help="Override data root for target dataset."),
    ] = None,
    transfer_dir: Annotated[
        Path | None,
        typer.Option("--transfer-dir", help="Override transfer output directory."),
    ] = None,
    config_dir: ConfigDirOpt = None,
    override: OverridesOpt = None,
    output_format: FormatOpt = "text",
) -> None:
    """Read-only 4-gate verification of persisted zero-shot transfer artifacts."""
    try:
        cfg = _load_transfer_config(target=target, config_dir=config_dir, overrides=override)
        req = TransferPipelineRequest(
            config=cfg,
            source_dataset=source,
            target_dataset=target,
            modes=_resolve_transfer_modes(modes),
            synthetic=synthetic,
            strict_full=strict_full,
            skip_dvc=skip_dvc,
            data_dir=data_dir,
            source_data_dir=source_data_dir,
            target_data_dir=target_data_dir,
            transfer_dir=transfer_dir,
        )
        result = verify_transfer(req, check_dvc=not skip_dvc)
    except SamavError as exc:
        _console.print(f"[red]ERROR:[/red] {exc}")
        raise typer.Exit(code=1) from None

    if output_format == "json":
        typer.echo(json.dumps(result.model_dump(mode="json"), indent=2, sort_keys=True))
    else:
        _render_transfer_verification(result)

    if not result.passed:
        raise typer.Exit(code=1)


# ---------------------------------------------------------------------------
# P1-S16 Subject-Identity Linear Probe CLI subcommands
# ---------------------------------------------------------------------------

ProbeModesOpt = Annotated[
    IdentityProbeModesChoice,
    typer.Option(
        "--modes",
        help="Teacher modes to audit: all, multimodal, eeg_only, or full_multimodal.",
    ),
]
ProbeDirOpt = Annotated[
    Path | None,
    typer.Option("--probe-dir", help="Override identity-probe output directory."),
]


def _load_identity_probe_config(
    *,
    dataset: str,
    config_dir: Path | None,
    overrides: list[str] | None,
) -> SamavConfig:
    if not _SAFE_ID_RE.fullmatch(dataset):
        msg = f"Invalid dataset identifier {dataset!r}: must match {SAFE_IDENTIFIER_PATTERN}"
        raise EvaluationError(msg)
    resolved_dir = config_dir if config_dir is not None else resolve_default_config_dir()
    extra = list(overrides or ())
    has_eval_preset = any(ov.lstrip("+~ ").split("=", 1)[0].strip() == "eval" for ov in extra)
    if not has_eval_preset:
        extra = ["eval=identity_probe", *extra]
    resolved_overrides = build_eval_config_overrides(
        dataset=dataset,
        candidate_mode=None,
        extra_overrides=extra,
        config_dir=resolved_dir,
    )
    cfg = load_config(
        ConfigLoadRequest(
            config_dir=resolved_dir,
            overrides=resolved_overrides,
        )
    )
    if cfg.eval is None or cfg.dataset is None:
        msg = "SamavConfig requires dataset and eval sections for identity-probe"
        raise EvaluationError(msg)
    if cfg.dataset.name != dataset:
        msg = f"Loaded dataset config {cfg.dataset.name!r} does not match dataset {dataset!r}"
        raise EvaluationError(msg)
    return cfg


def _render_identity_probe_dry_run_plan(plan: IdentityProbeDryRunPlan) -> None:
    table = Table(title=f"Identity Probe Dry-Run Plan ({plan.dataset})")
    table.add_column("Field", style="cyan")
    table.add_column("Value")
    table.add_row(
        "Modes (Gating)", f"{', '.join(plan.evaluated_modes)} ({', '.join(plan.gating_modes)})"
    )
    table.add_row("Trainer / Synthetic", f"{plan.trainer} / {plan.is_synthetic}")
    table.add_row(
        "Encoders",
        ", ".join(
            f"{m}={r.encoder_name} ({r.embedding_dim}D)"
            for m, r in sorted(plan.modality_provenance.items())
        ),
    )
    table.add_row("Ridge Alpha / K-Folds", f"{plan.probe_ridge_alpha} / {plan.probe_n_folds}")
    table.add_row("Gating Protocols", ", ".join(plan.probe_gating_protocols))
    for proto in EVAL_PROTOCOLS:
        skipped = plan.skipped_low_trial_subjects_by_protocol.get(proto, ())
        skip_str = f" (skipped {len(skipped)})" if skipped else ""
        table.add_row(
            f"Protocol {proto}",
            f"{plan.eligible_subjects_by_protocol[proto]} subj, "
            f"{plan.eligible_windows_by_protocol[proto]} win, "
            f"K_eff={plan.effective_folds_by_protocol[proto]}{skip_str}",
        )
    table.add_row(
        "Expected Rows (Metrics / Recall)",
        f"{plan.expected_metrics_rows} / {plan.expected_recall_rows}",
    )
    table.add_row("Probe Dir", str(plan.probe_dir))
    table.add_row("Manifest SHA-256", plan.manifest_sha256[:16])
    _console.print(table)
    for warn in plan.warnings:
        _console.print(f"[yellow]WARN:[/yellow] {warn}")


def _render_identity_probe_report(
    report: IdentityProbeAuditReport,
    *,
    probe_dir: Path,
    max_parquet_bytes: int,
) -> None:
    v_style = "bold green" if report.passed else "bold red"
    g_style = "bold green" if report.identity_probe_overall_passed else "bold red"
    s = report.summary
    enc_summary = ", ".join(
        f"{m}={r.encoder_name}" for m, r in sorted(report.modality_provenance.items())
    )
    _console.print(
        f"[bold]Subject-Identity Linear Probe — {report.dataset}[/bold] "
        f"({enc_summary} | modes={', '.join(report.evaluated_modes)} | "
        f"alpha={report.probe_ridge_alpha}, K={report.probe_n_folds})"
    )
    _console.print(
        f"  Integrity Verification : [{v_style}]{'PASS' if report.passed else 'FAIL'}[/{v_style}] "
        f"(cache_hit={report.cache_hit}, dvc={report.dvc_status}, {report.elapsed_sec:.2f}s, "
        f"mlflow={report.mlflow_run_id or '-'})"
    )
    gate_label = (
        "Suppression + Cap Gate" if report.probe_require_below_cap else "Option 1A Suppression"
    )
    cap_label = "cap" if report.probe_require_below_cap else "diag"
    _console.print(
        f"  {gate_label:<23}: [{g_style}]"
        f"{'PASS' if report.identity_probe_overall_passed else 'FAIL'}[/{g_style}] "
        f"(suppression={s.suppression_checks_passed}/{s.suppression_checks_total} | "
        f"{cap_label}<={report.probe_max_latent_balanced_acc:.2f}: "
        f"{s.below_cap_checks_passed}/{s.below_cap_checks_total} | "
        f"gating={','.join(report.probe_gating_protocols)})"
    )

    metric_rows = _load_eval_rows(probe_dir / PROBE_METRICS_FILENAME, max_bytes=max_parquet_bytes)
    if metric_rows:
        for proto in EVAL_PROTOCOLS:
            p_rows = [r for r in metric_rows if str(r["protocol"]) == proto]
            if not p_rows:
                continue
            has_confound = any(bool(r["has_cross_fold_ckpt_confound"]) for r in p_rows)
            tag = r" \[ckpt-confound]" if has_confound else r" \[deconfounded]"
            skipped = report.skipped_low_trial_subjects_by_protocol.get(proto, ())
            skip_note = f", skipped={len(skipped)}" if skipped else ""
            table = Table(
                title=(
                    f"{proto}{tag} — "
                    f"{report.eligible_subjects_by_protocol[proto]} subj, "
                    f"{report.eligible_windows_by_protocol[proto]} win, "
                    f"K_eff={report.effective_folds_by_protocol[proto]}{skip_note}"
                )
            )
            table.add_column("Stage", style="cyan")
            table.add_column("Representation")
            table.add_column("Ckpt", style="magenta")
            table.add_column("Dim", justify="right")
            table.add_column("Top-1", justify="right")
            table.add_column("Bal Acc", justify="right")
            table.add_column("Chance x", justify="right")
            table.add_column("Supp vs Raw EEG", justify="right")
            for r in p_rows:
                supp = float(r["suppression_vs_raw_eeg"])
                supp_str = "0.0000" if str(r["representation"]) == "raw_eeg" else f"{supp:+.4f}"
                table.add_row(
                    str(r["stage"]),
                    str(r["representation"]),
                    str(r["checkpoint_type"]),
                    str(r["feature_dim"]),
                    f"{float(r['top1_acc']):.4f}",
                    f"{float(r['balanced_acc']):.4f}",
                    f"{float(r['chance_ratio']):.2f}x",
                    supp_str,
                )
            _console.print(table)
    for warn in report.warnings:
        _console.print(f"[yellow]WARN:[/yellow] {warn}")
    for err in report.errors:
        _console.print(f"[red]ERROR:[/red] {err}")


def _render_identity_probe_verification(result: IdentityProbeVerificationResult) -> None:
    style = "bold green" if result.passed else "bold red"
    table = Table(title=f"Identity Probe Verification ({result.dataset})")
    table.add_column("Check", style="cyan")
    table.add_column("Value")
    table.add_row("Verification", f"[{style}]{'PASS' if result.passed else 'FAIL'}[/{style}]")
    table.add_row("Modes", ", ".join(result.evaluated_modes))
    table.add_row("Probe Dir", str(result.probe_dir))
    table.add_row(
        "Rows (Metrics / Recall)",
        f"{result.probe_metrics_row_count} / {result.per_subject_recall_row_count}",
    )
    table.add_row("Overall Passed", str(result.identity_probe_overall_passed))
    table.add_row("DVC Status", result.dvc_status)
    _console.print(table)
    for warn in result.warnings:
        _console.print(f"[yellow]WARN:[/yellow] {warn}")
    for err in result.errors:
        _console.print(f"[red]ERROR:[/red] {err}")


@eval_app.command("identity-probe")
def eval_identity_probe_cmd(
    dataset: DatasetArg,
    modes: ProbeModesOpt = "all",
    expected_trainer: Annotated[
        Literal["torch", "mock"] | None,
        typer.Option("--expected-trainer", help="Assert teacher trainer (torch|mock)."),
    ] = None,
    eeg_encoder: Annotated[
        EncoderName | None,
        typer.Option("--eeg-encoder", help="Optional assertion on active EEG encoder."),
    ] = None,
    ppg_encoder: Annotated[
        EncoderName | None,
        typer.Option("--ppg-encoder", help="Optional assertion on active PPG encoder."),
    ] = None,
    eda_encoder: Annotated[
        EncoderName | None,
        typer.Option("--eda-encoder", help="Optional assertion on active EDA encoder."),
    ] = None,
    synthetic: SyntheticOpt = False,
    strict_full: StrictFullOpt = False,
    force: Annotated[
        bool,
        typer.Option("--force", help="Bypass cache hit and recompute identity probe."),
    ] = False,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Validate upstream inputs without writing outputs."),
    ] = False,
    fail_on_gate: Annotated[
        bool,
        typer.Option(
            "--fail-on-gate",
            help="Exit 1 when identity_probe_overall_passed is False.",
        ),
    ] = False,
    skip_cloud: Annotated[
        bool,
        typer.Option("--skip-cloud", help="Skip MLflow logging for offline runs."),
    ] = False,
    skip_dvc: SkipDvcOpt = False,
    data_dir: DataDirOpt = None,
    probe_dir: ProbeDirOpt = None,
    config_dir: ConfigDirOpt = None,
    override: OverridesOpt = None,
    output_format: FormatOpt = "text",
) -> None:
    """Run trial-disjoint L2-Ridge subject-identity linear probe audit."""
    try:
        cfg = _load_identity_probe_config(
            dataset=dataset,
            config_dir=config_dir,
            overrides=override,
        )
        req = IdentityProbeRequest(
            config=cfg,
            dataset=dataset,
            modes=modes,
            expected_trainer=expected_trainer,
            eeg_encoder=eeg_encoder,
            ppg_encoder=ppg_encoder,
            eda_encoder=eda_encoder,
            synthetic=synthetic,
            strict_full=strict_full,
            force=force,
            skip_cloud=resolve_skip_cloud(skip_cloud),
            skip_dvc=skip_dvc,
            data_dir=data_dir,
            probe_dir=probe_dir,
        )
        if dry_run:
            plan = plan_identity_probe_dry_run(req)
            if output_format == "json":
                typer.echo(json.dumps(plan.model_dump(mode="json"), indent=2, sort_keys=True))
            else:
                _render_identity_probe_dry_run_plan(plan)
            return
        report = run_identity_probe_pipeline(req)
    except SamavError as exc:
        _console.print(f"[red]ERROR:[/red] {exc}")
        raise typer.Exit(code=1) from None

    if output_format == "json":
        typer.echo(json.dumps(report.model_dump(mode="json"), indent=2, sort_keys=True))
    else:
        paths = resolve_identity_probe_paths(
            config=cfg,
            dataset=dataset,
            synthetic=synthetic,
            data_dir=data_dir,
            probe_dir=probe_dir,
        )
        eval_cfg = cfg.eval
        if eval_cfg is None:
            msg = "SamavConfig requires eval section for identity-probe"
            raise typer.Exit(code=1) from EvaluationError(msg)
        _render_identity_probe_report(
            report,
            probe_dir=paths.probe_dir,
            max_parquet_bytes=eval_cfg.max_parquet_bytes,
        )

    if not report.passed or (fail_on_gate and not report.identity_probe_overall_passed):
        raise typer.Exit(code=1)


@eval_app.command("verify-identity-probe")
def eval_verify_identity_probe_cmd(
    dataset: DatasetArg,
    modes: ProbeModesOpt = "all",
    synthetic: SyntheticOpt = False,
    strict_full: StrictFullOpt = False,
    skip_dvc: SkipDvcOpt = False,
    data_dir: DataDirOpt = None,
    probe_dir: ProbeDirOpt = None,
    config_dir: ConfigDirOpt = None,
    override: OverridesOpt = None,
    output_format: FormatOpt = "text",
) -> None:
    """Read-only 4-gate verification of persisted identity-probe audit artifacts."""
    try:
        cfg = _load_identity_probe_config(
            dataset=dataset,
            config_dir=config_dir,
            overrides=override,
        )
        req = IdentityProbeRequest(
            config=cfg,
            dataset=dataset,
            modes=modes,
            synthetic=synthetic,
            strict_full=strict_full,
            skip_dvc=skip_dvc,
            data_dir=data_dir,
            probe_dir=probe_dir,
        )
        result = verify_identity_probe(req, check_dvc=not skip_dvc)
    except SamavError as exc:
        _console.print(f"[red]ERROR:[/red] {exc}")
        raise typer.Exit(code=1) from None

    if output_format == "json":
        typer.echo(json.dumps(result.model_dump(mode="json"), indent=2, sort_keys=True))
    else:
        _render_identity_probe_verification(result)

    if not result.passed:
        raise typer.Exit(code=1)


# ---------------------------------------------------------------------------
# P1-S17 Automated Gate 1 Check & @champion Teacher Freeze CLI subcommands
# ---------------------------------------------------------------------------

Gate1CandidateOpt = Annotated[
    Gate1CandidateModeChoice | None,
    typer.Option(
        "--candidate-mode",
        help="Champion candidate selection policy: auto, multimodal, or full_multimodal.",
    ),
]
Gate1DeapDirOpt = Annotated[
    Path | None,
    typer.Option("--deap-data-dir", help="Override data root for DEAP artifacts."),
]
Gate1DensDirOpt = Annotated[
    Path | None,
    typer.Option("--dens-data-dir", help="Override data root for DENS artifacts."),
]
Gate1TransferDirOpt = Annotated[
    Path | None,
    typer.Option("--transfer-dir", help="Override DEAP -> DENS transfer directory."),
]
Gate1RegistryDirOpt = Annotated[
    Path | None,
    typer.Option("--registry-dir", help="Override Gate 1 freeze bundle output directory."),
]
Gate1TrainerOpt = Annotated[
    Literal["torch", "mock"] | None,
    typer.Option("--expected-trainer", help="Assert teacher trainer (torch|mock)."),
]


def _load_gate1_config(
    *,
    config_dir: Path | None,
    overrides: list[str] | None,
) -> SamavConfig:
    resolved_dir = config_dir if config_dir is not None else resolve_default_config_dir()
    extra = list(overrides or ())
    has_eval_preset = any(ov.lstrip("+~ ").startswith("eval=") for ov in extra)
    if not has_eval_preset:
        extra.insert(0, "eval=gate1")
    cfg = load_config(ConfigLoadRequest(config_dir=resolved_dir, overrides=tuple(extra)))
    if cfg.eval is None:
        msg = "SamavConfig.eval is missing from configuration"
        raise EvaluationError(msg)
    return cfg


def _render_gate1_dry_run_plan(plan: Gate1DryRunPlan) -> None:
    table = Table(title="Gate 1 Freeze Dry-Run Plan")
    table.add_column("Field", style="cyan")
    table.add_column("Value")
    table.add_row("Requested Mode", plan.selection_mode_requested)
    table.add_row("Selected Champion", plan.selected_champion_mode)
    table.add_row("Selection Reason", plan.selection_reason)
    table.add_row("Trainer / Synthetic", f"{plan.trainer} / {plan.is_synthetic}")
    table.add_row("Expected Frozen Ckpts", str(plan.expected_frozen_checkpoints))
    table.add_row("Would Pass Gate 1", str(plan.would_pass_gate1))
    table.add_row("Would Freeze Status", plan.would_freeze_status)
    table.add_row("Would Register @champion", str(plan.would_register_mlflow_champion))
    table.add_row("Registry Dir", str(plan.registry_dir))
    for name, present in sorted(plan.upstream_audits_found.items()):
        table.add_row(f"Upstream: {name}", "present" if present else "missing")
    _console.print(table)
    for warn in plan.warnings:
        _console.print(f"[yellow]WARN:[/yellow] {warn}")


def _render_gate1_report(report: Gate1Report) -> None:
    g_style = "bold green" if report.gate1_overall_passed else "bold red"
    s_style = "bold green" if report.status == "champion" else "yellow"
    _console.print(
        f"[bold]Phase 1 Gate 1 Freeze — {report.selected_champion_mode}[/bold] "
        f"(trainer={report.trainer}, synthetic={report.is_synthetic}, "
        f"cache_hit={report.cache_hit}, dvc={report.dvc_status}, {report.elapsed_sec:.2f}s)"
    )
    _console.print(
        f"  Overall Gate 1 : [{g_style}]"
        f"{'PASS' if report.gate1_overall_passed else 'BLOCKED'}[/{g_style}] "
        f"({report.required_checks_passed}/{report.required_checks_total} required checks passed)"
    )
    _console.print(
        f"  Bundle Status  : [{s_style}]{report.status}[/{s_style}] | "
        f"MLflow: {report.mlflow_model_name or '-'} "
        f"v{report.mlflow_model_version or '-'} "
        f"@{report.mlflow_alias or 'not registered'}"
    )
    _console.print(f"  Selection      : {report.selection_reason}")
    if report.marginal_eda_lift_summary:
        _console.print(f"  Marginal EDA   : {report.marginal_eda_lift_summary}")

    table = Table(title="Gate 1 Checklist")
    table.add_column("Check", style="cyan")
    table.add_column("Req")
    table.add_column("Integrity")
    table.add_column("Verdict")
    table.add_column("Metric", justify="right")
    table.add_column("Detail")
    for item in report.checks:
        v_str = (
            "[bold green]PASS[/bold green]"
            if item.passed
            else ("[yellow]DIAG[/yellow]" if not item.required else "[bold red]FAIL[/bold red]")
        )
        m_str = f"{item.summary_metric:+.4f}" if item.summary_metric is not None else "-"
        caveat_note = f" [caveats: {', '.join(item.caveats)}]" if item.caveats else ""
        table.add_row(
            item.name,
            "yes" if item.required else "no",
            "OK" if item.integrity_passed else "FAIL",
            v_str,
            m_str,
            f"{item.detail}{caveat_note}",
        )
    _console.print(table)
    for err in report.lineage_errors:
        _console.print(f"[red]LINEAGE:[/red] {err}")
    for warn in report.warnings:
        _console.print(f"[yellow]WARN:[/yellow] {warn}")
    for err in report.errors:
        _console.print(f"[red]ERROR:[/red] {err}")


def _render_gate1_verification(result: Gate1VerificationResult) -> None:
    style = "bold green" if result.passed else "bold red"
    table = Table(title="Gate 1 Freeze Verification")
    table.add_column("Check", style="cyan")
    table.add_column("Value")
    table.add_row("Verification", f"[{style}]{'PASS' if result.passed else 'FAIL'}[/{style}]")
    table.add_row("Registry Dir", str(result.registry_dir))
    table.add_row("Champion Mode", str(result.selected_champion_mode))
    table.add_row("Bundle Status", str(result.status))
    table.add_row("Gate 1 Overall Passed", str(result.gate1_overall_passed))
    table.add_row("Verified Checkpoints", str(result.verified_checkpoint_count))
    table.add_row("Verified Artifacts", str(result.verified_artifact_count))
    table.add_row("DVC Status", result.dvc_status)
    _console.print(table)
    for warn in result.warnings:
        _console.print(f"[yellow]WARN:[/yellow] {warn}")
    for err in result.errors:
        _console.print(f"[red]ERROR:[/red] {err}")


@eval_app.command("gate1")
def eval_gate1_cmd(
    candidate_mode: Gate1CandidateOpt = None,
    expected_trainer: Gate1TrainerOpt = None,
    freeze: Annotated[
        bool,
        typer.Option(
            "--freeze",
            help="Enforce Gate 1 pass and promote @champion in MLflow on real passing runs.",
        ),
    ] = False,
    allow_diagnostic_freeze: Annotated[
        bool,
        typer.Option(
            "--allow-diagnostic-freeze",
            help="Allow --freeze to exit 0 with status='diagnostic_only' when Gate 1 fails.",
        ),
    ] = False,
    fail_on_gate: Annotated[
        bool,
        typer.Option("--fail-on-gate", help="Exit 1 when gate1_overall_passed is False."),
    ] = False,
    synthetic: SyntheticOpt = False,
    strict_full: StrictFullOpt = False,
    force: Annotated[
        bool,
        typer.Option("--force", help="Bypass cache hit and regenerate Gate 1 freeze bundle."),
    ] = False,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Validate upstream audits without writing outputs."),
    ] = False,
    skip_cloud: Annotated[
        bool,
        typer.Option("--skip-cloud", help="Skip MLflow logging and @champion registration."),
    ] = False,
    skip_dvc: SkipDvcOpt = False,
    data_dir: DataDirOpt = None,
    deap_data_dir: Gate1DeapDirOpt = None,
    dens_data_dir: Gate1DensDirOpt = None,
    transfer_dir: Gate1TransferDirOpt = None,
    registry_dir: Gate1RegistryDirOpt = None,
    config_dir: ConfigDirOpt = None,
    override: OverridesOpt = None,
    output_format: FormatOpt = "text",
) -> None:
    """Evaluate unified Phase 1 Gate 1 checklist and materialize Teacher freeze bundle."""
    try:
        cfg = _load_gate1_config(config_dir=config_dir, overrides=override)
        req = Gate1PipelineRequest(
            config=cfg,
            candidate_mode=candidate_mode,
            expected_trainer=expected_trainer,
            freeze=freeze,
            allow_diagnostic_freeze=allow_diagnostic_freeze,
            synthetic=synthetic,
            strict_full=strict_full,
            force=force,
            skip_cloud=resolve_skip_cloud(skip_cloud),
            skip_dvc=skip_dvc,
            data_dir=data_dir,
            deap_data_dir=deap_data_dir,
            dens_data_dir=dens_data_dir,
            transfer_dir=transfer_dir,
            registry_dir=registry_dir,
        )
        if dry_run:
            plan = plan_gate1_dry_run(req)
            if output_format == "json":
                typer.echo(json.dumps(plan.model_dump(mode="json"), indent=2, sort_keys=True))
            else:
                _render_gate1_dry_run_plan(plan)
            return
        report = run_gate1_pipeline(req)
    except SamavError as exc:
        _console.print(f"[red]ERROR:[/red] {exc}")
        raise typer.Exit(code=1) from None

    if output_format == "json":
        typer.echo(json.dumps(report.model_dump(mode="json"), indent=2, sort_keys=True))
    else:
        _render_gate1_report(report)

    if not report.passed:
        raise typer.Exit(code=1)
    if fail_on_gate and not report.gate1_overall_passed:
        raise typer.Exit(code=1)
    if freeze and not report.gate1_overall_passed and not allow_diagnostic_freeze:
        raise typer.Exit(code=1)


@eval_app.command("verify-gate1")
def eval_verify_gate1_cmd(
    candidate_mode: Gate1CandidateOpt = None,
    expected_trainer: Gate1TrainerOpt = None,
    synthetic: SyntheticOpt = False,
    strict_full: StrictFullOpt = False,
    skip_dvc: SkipDvcOpt = False,
    data_dir: DataDirOpt = None,
    deap_data_dir: Gate1DeapDirOpt = None,
    dens_data_dir: Gate1DensDirOpt = None,
    transfer_dir: Gate1TransferDirOpt = None,
    registry_dir: Gate1RegistryDirOpt = None,
    config_dir: ConfigDirOpt = None,
    override: OverridesOpt = None,
    output_format: FormatOpt = "text",
) -> None:
    """Read-only 4-gate verification of persisted Gate 1 freeze bundle."""
    try:
        cfg = _load_gate1_config(config_dir=config_dir, overrides=override)
        result = verify_gate1(
            config=cfg,
            candidate_mode=candidate_mode,
            expected_trainer=expected_trainer,
            synthetic=synthetic,
            strict_full=strict_full,
            check_dvc=not skip_dvc,
            data_dir=data_dir,
            deap_data_dir=deap_data_dir,
            dens_data_dir=dens_data_dir,
            transfer_dir=transfer_dir,
            registry_dir=registry_dir,
        )
    except SamavError as exc:
        _console.print(f"[red]ERROR:[/red] {exc}")
        raise typer.Exit(code=1) from None

    if output_format == "json":
        typer.echo(json.dumps(result.model_dump(mode="json"), indent=2, sort_keys=True))
    else:
        _render_gate1_verification(result)

    if not result.passed:
        raise typer.Exit(code=1)
