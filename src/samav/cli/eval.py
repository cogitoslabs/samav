"""Unified Typer + Rich CLI subcommands for `samav eval ...`."""

import json
import re
from pathlib import Path
from typing import Annotated, Final, Literal

import typer
from rich.console import Console
from rich.table import Table

from samav.config.loader import (
    ConfigLoadRequest,
    load_config,
    resolve_default_config_dir,
    resolve_skip_cloud,
)
from samav.config.schema import SAFE_IDENTIFIER_PATTERN, EvalCandidateMode, SamavConfig
from samav.errors import EvaluationError, SamavError
from samav.eval.pipeline import EvalPipelineRequest, plan_eval_dry_run, run_eval_pipeline
from samav.eval.schemas import EvalAuditReport, EvalDryRunPlan, EvalVerificationResult
from samav.eval.verifier import verify_eval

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
    extra = list(overrides or ())
    base_overrides: list[str] = [f"dataset={dataset}"]
    has_mode_override = any(
        ov.startswith("eval.candidate_mode=") or ov.startswith("eval=") for ov in extra
    )
    if candidate_mode is not None and not has_mode_override:
        base_overrides.append(f"eval.candidate_mode={candidate_mode}")
    cfg = load_config(
        ConfigLoadRequest(
            config_dir=resolved_dir,
            overrides=tuple([*base_overrides, *extra]),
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


def _render_eval_report(report: EvalAuditReport) -> None:
    overall_style = "bold green" if report.gate1_overall_passed else "bold red"
    boot_style = "bold green" if report.gate1_bootstrap_passed else "bold red"
    conc_style = "bold green" if report.gate1_concordance_passed else "bold red"
    table = Table(title=f"Gate 1 Evaluation Scorecard ({report.dataset} / {report.candidate_mode})")
    table.add_column("Check", style="cyan")
    table.add_column("Status")
    table.add_column("Details")
    table.add_row(
        "Overall Gate 1",
        f"[{overall_style}]{'PASS' if report.gate1_overall_passed else 'FAIL'}[/{overall_style}]",
        f"verify_passed={report.passed}, cache_hit={report.cache_hit}, dvc={report.dvc_status}",
    )
    s = report.gate1_summary
    table.add_row(
        f"Bootstrap Lift ({report.primary_metric}, ci_low > 0)",
        f"[{boot_style}]{'PASS' if report.gate1_bootstrap_passed else 'FAIL'}[/{boot_style}]",
        f"{s.bootstrap_checks_passed}/{s.bootstrap_checks_total} "
        f"(min ci_low={s.min_bootstrap_ci_low:+.4f})",
    )
    table.add_row(
        f"DEAP Concordance ({report.concordance_metric} > {report.concordance_min_delta:.2f})",
        f"[{conc_style}]{'PASS' if report.gate1_concordance_passed else 'FAIL'}[/{conc_style}]",
        f"{s.concordance_checks_passed}/{s.concordance_checks_total} "
        f"(min delta={s.min_concordance_delta:+.4f}, agg={report.concordance_aggregation})",
    )
    table.add_row(
        "Rows (Bootstrap / Concordance)",
        f"{report.bootstrap_row_count} / {report.concordance_row_count}",
        f"B={report.n_bootstrap}, elapsed={report.elapsed_sec:.2f}s, "
        f"mlflow={report.mlflow_run_id or '-'}",
    )
    _console.print(table)
    for slice_name in report.gate1_summary.failed_bootstrap_slices:
        _console.print(f"[red]BOOT FAIL:[/red] {slice_name}")
    for slice_name in report.gate1_summary.failed_concordance_slices:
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
        _render_eval_report(report)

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
