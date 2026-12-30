"""Unified Typer + Rich CLI (`samav data ...`, `samav splits ...`, `samav ui`, `samav sdlc ...`)."""

import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from statistics import fmean
from typing import Annotated, Final, Literal

import typer
from rich.console import Console
from rich.table import Table

from samav.audit.pipeline import (
    AuditPipelineRequest,
    run_track_ab_audit_pipeline,
    verify_track_ab_report,
)
from samav.audit.schemas import AuditVerificationResult, TrackABReport
from samav.cli.compute import compute_app
from samav.cli.control_plane import control_plane_app
from samav.cli.embed import embed_app
from samav.cli.eval import eval_app
from samav.cli.norm import norm_app
from samav.cli.teacher import teacher_app
from samav.config.loader import (
    ConfigLoadRequest,
    load_config,
    resolve_default_config_dir,
    resolve_skip_cloud,
)
from samav.config.schema import SAFE_IDENTIFIER_PATTERN
from samav.data.pipeline import (
    DeapPipelineRequest,
    DensPipelineRequest,
    run_deap_pipeline,
    run_dens_pipeline,
)
from samav.data.schemas import DatasetAuditReport, DensDryRunPlan
from samav.data.verifier import verify_dataset
from samav.errors import SamavError
from samav.splits.pipeline import (
    SplitsPipelineRequest,
    resolve_split_roots,
    resolve_splits_config,
    run_splits_pipeline,
)
from samav.splits.schemas import SplitAuditReport
from samav.splits.verifier import verify_splits_dir

app = typer.Typer(
    name="samav",
    help="SAMAV — Emotion Regulation Support Agent CLI.",
    no_args_is_help=True,
)
data_app = typer.Typer(help="Dataset onboarding, canonicalization, and verification commands.")
run_app = typer.Typer(help="Run dataset canonicalization pipelines.")
verify_app = typer.Typer(help="Verify canonical dataset outputs.")
splits_app = typer.Typer(help="Leak-free split generation and verification commands.")
audit_app = typer.Typer(help="Track A vs. Track B leakage verification commands.")
baselines_app = typer.Typer(
    help="Classical EEG & peripheral feature extraction and baseline commands."
)

app.add_typer(data_app, name="data")
data_app.add_typer(run_app, name="run")
data_app.add_typer(verify_app, name="verify")
app.add_typer(splits_app, name="splits")
app.add_typer(audit_app, name="audit")
app.add_typer(baselines_app, name="baselines")
app.add_typer(control_plane_app, name="control-plane")
app.add_typer(compute_app, name="compute")
app.add_typer(embed_app, name="embed")
app.add_typer(norm_app, name="norm")
app.add_typer(teacher_app, name="teacher")
app.add_typer(eval_app, name="eval")

_console = Console()
_SAFE_DATASET_REGEX: Final[re.Pattern[str]] = re.compile(SAFE_IDENTIFIER_PATTERN)


def _render_audit_table(report: DatasetAuditReport, *, title: str) -> None:
    status_style = "bold green" if report.passed else "bold red"
    table = Table(title=title)
    table.add_column("Check", style="cyan")
    table.add_column("Value")
    table.add_row(
        "Status",
        f"[{status_style}]{'PASS' if report.passed else 'FAIL'}[/{status_style}]",
    )
    table.add_row("Source Type", report.source_type)
    table.add_row("Subjects", f"{report.actual_subjects}/{report.expected_subjects}")
    table.add_row("Windows", f"{report.actual_windows}/{report.expected_windows}")
    table.add_row("Schema Valid", str(report.schema_valid))
    table.add_row("Manifest Bytes", str(report.manifest_bytes))
    table.add_row("NaN / Inf Count", str(report.nan_inf_count))
    table.add_row("Flatline Channels", str(report.flatline_channel_count))
    table.add_row("Invalid Windows", str(report.invalid_signal_windows))
    table.add_row("Concordant Ratio", f"{report.concordant_ratio:.4f}")
    table.add_row("DVC Status", report.dvc_status)
    table.add_row("S3 Raw Sync", report.s3_raw_sync_status)
    _console.print(table)
    for warning in report.warnings:
        _console.print(f"[yellow]WARN:[/yellow] {warning}")
    for err in report.errors:
        _console.print(f"[red]ERROR:[/red] {err}")


def _render_dens_dry_run_table(plan: DensDryRunPlan) -> None:
    table = Table(title="DENS Dry-Run Plan")
    table.add_column("Field", style="cyan")
    table.add_column("Value")
    table.add_row("Dataset", f"{plan.dataset} ({plan.version})")
    table.add_row("Source Type", plan.source_type)
    table.add_row("Raw Dir", plan.raw_dir)
    table.add_row("Processed Dir", plan.processed_dir)
    table.add_row("S3 URI", plan.s3_uri or "skipped")
    table.add_row("S3 Sync Status", plan.s3_raw_sync_status)
    table.add_row("Expected Subjects", str(plan.expected_subjects))
    table.add_row("Expected Total Trials", str(plan.expected_total_trials))
    table.add_row("Expected Windows", str(plan.expected_windows))
    table.add_row("Excluded Subjects", str(len(plan.excluded_subjects)))
    table.add_row("Dropped Trials", str(plan.dropped_trials_count))
    table.add_row("CAR / High-Pass", f"{plan.apply_eeg_car} / {plan.highpass_hz} Hz")
    table.add_row("Sample Rate", f"{plan.raw_sample_rate_hz} -> {plan.sample_rate_hz} Hz")
    _console.print(table)
    for warning in plan.warnings:
        _console.print(f"[yellow]WARN:[/yellow] {warning}")


def _compose_dataset_split_overrides(
    config_dir: Path,
    dataset: str,
    user_overrides: list[str] | None,
) -> tuple[str, ...]:
    """Prepend dataset=<name> and splits=<name> when matching configs exist and not overridden."""
    raw_overrides = tuple(user_overrides or ())
    has_dataset = any(item.startswith("dataset=") for item in raw_overrides)
    has_splits = any(item.startswith("splits=") for item in raw_overrides)
    auto: list[str] = []
    if not has_dataset and (config_dir / "dataset" / f"{dataset}.yaml").is_file():
        auto.append(f"dataset={dataset}")
    if not has_splits and (config_dir / "splits" / f"{dataset}.yaml").is_file():
        auto.append(f"splits={dataset}")
    return (*auto, *raw_overrides)


@run_app.command("deap")
def run_deap_cmd(
    source: Annotated[
        Path | None,
        typer.Option("--source", help="Path to local DEAP data_preprocessed_python.zip."),
    ] = None,
    source_url: Annotated[
        str | None,
        typer.Option("--source-url", help="HTTPS DEAP archive URL (uses DEAP_USER/DEAP_PASS env)."),
    ] = None,
    raw_dir: Annotated[
        Path | None,
        typer.Option("--raw-dir", help="Override raw DEAP directory."),
    ] = None,
    processed_dir: Annotated[
        Path | None,
        typer.Option("--processed-dir", help="Override processed DEAP output directory."),
    ] = None,
    ratings_csv: Annotated[
        Path | None,
        typer.Option("--ratings-csv", help="Optional explicit participant_ratings.csv path."),
    ] = None,
    synthetic: Annotated[
        bool,
        typer.Option("--synthetic", help="Generate and canonicalize isolated synthetic DEAP data."),
    ] = False,
    subjects: Annotated[
        int,
        typer.Option("--subjects", help="Subject count for --synthetic mode (2..32)."),
    ] = 32,
    allow_source_type_change: Annotated[
        bool,
        typer.Option(
            "--allow-source-type-change",
            help="Allow overwriting a different source_type.",
        ),
    ] = False,
    allow_invalid_windows: Annotated[
        bool,
        typer.Option(
            "--allow-invalid-windows",
            help="Warn instead of fail on invalid signal windows.",
        ),
    ] = False,
    skip_cloud: Annotated[
        bool,
        typer.Option("--skip-cloud", help="Skip S3 sync and MLflow logging for offline runs."),
    ] = False,
    skip_dvc: Annotated[
        bool,
        typer.Option("--skip-dvc", help="Skip running dvc status check."),
    ] = False,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Validate config and inputs without writing outputs."),
    ] = False,
    raw_bucket: Annotated[
        str | None,
        typer.Option("--raw-bucket", help="Override shared raw S3 bucket name."),
    ] = None,
    kms_key_arn: Annotated[
        str | None,
        typer.Option("--kms-key-arn", help="Override KMS key ARN for SSE-KMS uploads."),
    ] = None,
    region: Annotated[
        str | None,
        typer.Option("--region", help="Override AWS region."),
    ] = None,
    config_dir: Annotated[
        Path | None,
        typer.Option("--config-dir", help="Override Hydra configs directory."),
    ] = None,
    data_dir: Annotated[
        Path | None,
        typer.Option("--data-dir", help="Override base data directory."),
    ] = None,
) -> None:
    """Onboard, canonicalize, and verify the DEAP dataset."""
    if sum(x is not None for x in (source, source_url)) > 1:
        _console.print("[red]ERROR:[/red] Specify at most one of --source or --source-url.")
        raise typer.Exit(code=1)
    if synthetic and (source is not None or source_url is not None):
        _console.print(
            "[red]ERROR:[/red] --synthetic cannot be combined with --source/--source-url."
        )
        raise typer.Exit(code=1)

    resolved_config_dir = config_dir if config_dir is not None else resolve_default_config_dir()
    try:
        config = load_config(ConfigLoadRequest(config_dir=resolved_config_dir))
        result = run_deap_pipeline(
            DeapPipelineRequest(
                config=config,
                data_dir=data_dir,
                raw_dir=raw_dir,
                processed_dir=processed_dir,
                source_path=source,
                source_url=source_url,
                ratings_csv_path=ratings_csv,
                synthetic=synthetic,
                subjects=subjects,
                allow_source_type_change=allow_source_type_change,
                allow_invalid_windows=allow_invalid_windows,
                skip_cloud=resolve_skip_cloud(skip_cloud),
                skip_dvc=skip_dvc,
                dry_run=dry_run,
                raw_bucket=raw_bucket,
                kms_key_arn=kms_key_arn,
                region=region,
            )
        )
    except SamavError as exc:
        _console.print(f"[red]ERROR:[/red] {exc}")
        raise typer.Exit(code=1) from None

    _render_audit_table(result.audit_report, title="DEAP Canonicalization Summary")
    if result.mlflow_run_id:
        _console.print(f"MLflow Run ID: [cyan]{result.mlflow_run_id}[/cyan]")
    if not result.audit_report.passed:
        raise typer.Exit(code=1)


@verify_app.command("deap")
def verify_deap_cmd(
    data_dir: Annotated[
        Path | None,
        typer.Option("--data-dir", help="Override base data directory."),
    ] = None,
    processed_dir: Annotated[
        Path | None,
        typer.Option("--processed-dir", help="Explicit processed DEAP directory override."),
    ] = None,
    synthetic: Annotated[
        bool,
        typer.Option("--synthetic", help="Verify isolated synthetic DEAP processed output."),
    ] = False,
    config_dir: Annotated[
        Path | None,
        typer.Option("--config-dir", help="Override Hydra configs directory."),
    ] = None,
    strict_full: Annotated[
        bool,
        typer.Option("--strict-full", help="Require full 32/32 subjects even on synthetic output."),
    ] = False,
    allow_invalid_windows: Annotated[
        bool,
        typer.Option(
            "--allow-invalid-windows",
            help="Warn instead of fail on invalid signal windows.",
        ),
    ] = False,
    skip_dvc: Annotated[
        bool,
        typer.Option("--skip-dvc", help="Skip running dvc status check."),
    ] = False,
    output_format: Annotated[
        Literal["text", "json"],
        typer.Option("--format", help="Output format: text or json."),
    ] = "text",
) -> None:
    """Read-only integrity verification of canonical DEAP outputs."""
    resolved_config_dir = config_dir if config_dir is not None else resolve_default_config_dir()
    try:
        config = load_config(ConfigLoadRequest(config_dir=resolved_config_dir))
        if config.dataset is None:
            _console.print("[red]ERROR:[/red] SamavConfig.dataset is missing from config.")
            raise typer.Exit(code=1)
        base_data_dir = data_dir if data_dir is not None else config.paths.data_dir
        target_dir = processed_dir or (
            base_data_dir
            / (
                config.dataset.synthetic_processed_subdir
                if synthetic
                else config.dataset.processed_subdir
            )
        )
        report = verify_dataset(
            target_dir,
            config.dataset,
            strict_full=strict_full,
            allow_invalid_windows=allow_invalid_windows,
            check_dvc=not skip_dvc,
        )
    except SamavError as exc:
        _console.print(f"[red]ERROR:[/red] {exc}")
        raise typer.Exit(code=1) from None

    if output_format == "json":
        typer.echo(json.dumps(report.model_dump(mode="json"), indent=2, sort_keys=True))
    else:
        _render_audit_table(report, title="DEAP Verification Report")

    if not report.passed:
        raise typer.Exit(code=1)


@run_app.command("dens")
def run_dens_cmd(
    source: Annotated[
        Path | None,
        typer.Option("--source", help="Path to local DENS BIDS directory (ds003751)."),
    ] = None,
    fetch_openneuro: Annotated[
        bool,
        typer.Option("--fetch-openneuro", help="Fetch pinned OpenNeuro ds003751 over HTTPS."),
    ] = False,
    raw_dir: Annotated[
        Path | None,
        typer.Option("--raw-dir", help="Override raw DENS directory."),
    ] = None,
    processed_dir: Annotated[
        Path | None,
        typer.Option("--processed-dir", help="Override processed DENS output directory."),
    ] = None,
    synthetic: Annotated[
        bool,
        typer.Option("--synthetic", help="Generate and canonicalize isolated synthetic DENS data."),
    ] = False,
    subjects: Annotated[
        int,
        typer.Option("--subjects", help="Subject count for --synthetic mode (dataset range)."),
    ] = 4,
    allow_source_type_change: Annotated[
        bool,
        typer.Option(
            "--allow-source-type-change",
            help="Allow overwriting a different source_type.",
        ),
    ] = False,
    allow_invalid_windows: Annotated[
        bool,
        typer.Option(
            "--allow-invalid-windows",
            help="Warn instead of fail on invalid signal windows.",
        ),
    ] = False,
    skip_cloud: Annotated[
        bool,
        typer.Option("--skip-cloud", help="Skip S3 sync and MLflow logging for offline runs."),
    ] = False,
    skip_dvc: Annotated[
        bool,
        typer.Option("--skip-dvc", help="Skip running dvc status check."),
    ] = False,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Validate config and inputs without writing outputs."),
    ] = False,
    raw_bucket: Annotated[
        str | None,
        typer.Option("--raw-bucket", help="Override shared raw S3 bucket name."),
    ] = None,
    kms_key_arn: Annotated[
        str | None,
        typer.Option("--kms-key-arn", help="Override KMS key ARN for SSE-KMS uploads."),
    ] = None,
    region: Annotated[
        str | None,
        typer.Option("--region", help="Override AWS region."),
    ] = None,
    config_dir: Annotated[
        Path | None,
        typer.Option("--config-dir", help="Override Hydra configs directory."),
    ] = None,
    data_dir: Annotated[
        Path | None,
        typer.Option("--data-dir", help="Override base data directory."),
    ] = None,
    override: Annotated[
        list[str] | None,
        typer.Option("-o", "--override", help="Repeatable Hydra config override."),
    ] = None,
    output_format: Annotated[
        Literal["text", "json"],
        typer.Option("--format", help="Output format: text or json."),
    ] = "text",
) -> None:
    """Onboard, canonicalize, and verify the DENS (ds003751) dataset."""
    if sum((source is not None, fetch_openneuro, synthetic)) > 1:
        _console.print(
            "[red]ERROR:[/red] Specify at most one of --source, --fetch-openneuro, or --synthetic."
        )
        raise typer.Exit(code=1)

    resolved_config_dir = config_dir if config_dir is not None else resolve_default_config_dir()
    overrides = ("dataset=dens", *tuple(override or ()))
    try:
        config = load_config(ConfigLoadRequest(config_dir=resolved_config_dir, overrides=overrides))
        result = run_dens_pipeline(
            DensPipelineRequest(
                config=config,
                data_dir=data_dir,
                raw_dir=raw_dir,
                processed_dir=processed_dir,
                source_path=source,
                fetch_openneuro=fetch_openneuro,
                synthetic=synthetic,
                subjects=subjects,
                allow_source_type_change=allow_source_type_change,
                allow_invalid_windows=allow_invalid_windows,
                skip_cloud=resolve_skip_cloud(skip_cloud),
                skip_dvc=skip_dvc,
                dry_run=dry_run,
                raw_bucket=raw_bucket,
                kms_key_arn=kms_key_arn,
                region=region,
            )
        )
    except SamavError as exc:
        _console.print(f"[red]ERROR:[/red] {exc}")
        raise typer.Exit(code=1) from None

    if result.dry_run_plan is not None:
        if output_format == "json":
            typer.echo(
                json.dumps(result.dry_run_plan.model_dump(mode="json"), indent=2, sort_keys=True)
            )
        else:
            _render_dens_dry_run_table(result.dry_run_plan)
        return

    report = result.audit_report
    if report is None:
        _console.print("[red]ERROR:[/red] DENS pipeline returned neither dry-run plan nor report.")
        raise typer.Exit(code=1)
    if output_format == "json":
        typer.echo(json.dumps(report.model_dump(mode="json"), indent=2, sort_keys=True))
    else:
        _render_audit_table(report, title="DENS Canonicalization Summary")
        if result.mlflow_run_id:
            _console.print(f"MLflow Run ID: [cyan]{result.mlflow_run_id}[/cyan]")
    if not report.passed:
        raise typer.Exit(code=1)


@verify_app.command("dens")
def verify_dens_cmd(
    data_dir: Annotated[
        Path | None,
        typer.Option("--data-dir", help="Override base data directory."),
    ] = None,
    processed_dir: Annotated[
        Path | None,
        typer.Option("--processed-dir", help="Explicit processed DENS directory override."),
    ] = None,
    synthetic: Annotated[
        bool,
        typer.Option("--synthetic", help="Verify isolated synthetic DENS processed output."),
    ] = False,
    config_dir: Annotated[
        Path | None,
        typer.Option("--config-dir", help="Override Hydra configs directory."),
    ] = None,
    override: Annotated[
        list[str] | None,
        typer.Option("-o", "--override", help="Repeatable Hydra config override."),
    ] = None,
    strict_full: Annotated[
        bool,
        typer.Option("--strict-full", help="Require full expected subjects and reject synthetic."),
    ] = False,
    allow_invalid_windows: Annotated[
        bool,
        typer.Option(
            "--allow-invalid-windows",
            help="Warn instead of fail on invalid signal windows.",
        ),
    ] = False,
    skip_dvc: Annotated[
        bool,
        typer.Option("--skip-dvc", help="Skip running dvc status check."),
    ] = False,
    output_format: Annotated[
        Literal["text", "json"],
        typer.Option("--format", help="Output format: text or json."),
    ] = "text",
) -> None:
    """Read-only integrity verification of canonical DENS outputs."""
    resolved_config_dir = config_dir if config_dir is not None else resolve_default_config_dir()
    overrides = ("dataset=dens", *tuple(override or ()))
    try:
        config = load_config(ConfigLoadRequest(config_dir=resolved_config_dir, overrides=overrides))
        if config.dataset is None:
            _console.print("[red]ERROR:[/red] SamavConfig.dataset is missing from config.")
            raise typer.Exit(code=1)
        base_data_dir = data_dir if data_dir is not None else config.paths.data_dir
        target_dir = processed_dir or (
            base_data_dir
            / (
                config.dataset.synthetic_processed_subdir
                if synthetic
                else config.dataset.processed_subdir
            )
        )
        report = verify_dataset(
            target_dir,
            config.dataset,
            strict_full=strict_full,
            allow_invalid_windows=allow_invalid_windows,
            check_dvc=not skip_dvc,
        )
    except SamavError as exc:
        _console.print(f"[red]ERROR:[/red] {exc}")
        raise typer.Exit(code=1) from None

    if output_format == "json":
        typer.echo(json.dumps(report.model_dump(mode="json"), indent=2, sort_keys=True))
    else:
        _render_audit_table(report, title="DENS Verification Report")

    if not report.passed:
        raise typer.Exit(code=1)


def _validate_dataset_arg(dataset: str) -> str:
    if not _SAFE_DATASET_REGEX.fullmatch(dataset):
        _console.print(
            f"[red]ERROR:[/red] Invalid dataset identifier {dataset!r}: "
            f"must match {SAFE_IDENTIFIER_PATTERN}"
        )
        raise typer.Exit(code=1)
    return dataset


def _render_split_audit_table(report: SplitAuditReport, *, title: str) -> None:
    status_style = "bold green" if report.passed else "bold red"
    table = Table(title=title)
    table.add_column("Protocol", style="cyan")
    table.add_column("Folds", justify="right")
    table.add_column("Train Mean", justify="right")
    table.add_column("Val Mean", justify="right")
    table.add_column("Test Mean", justify="right")
    table.add_column("Excluded Mean", justify="right")
    table.add_column("Total Leaks", justify="right")
    table.add_column("SHA-256")
    table.add_column("Status")

    for protocol, summary in sorted(report.protocols.items()):
        total_leaks = (
            summary.window_leaks
            + summary.trial_leaks
            + summary.subject_leaks
            + summary.stimulus_leaks
        )
        if summary.folds:
            train_mean = f"{fmean(f.train.window_count for f in summary.folds):.1f}"
            val_mean = f"{fmean(f.val.window_count for f in summary.folds):.1f}"
            test_mean = f"{fmean(f.test.window_count for f in summary.folds):.1f}"
            excl_mean = f"{fmean(f.excluded_window_count for f in summary.folds):.1f}"
        else:
            train_mean = val_mean = test_mean = excl_mean = "-"
        proto_status = (
            "[bold green]PASS[/bold green]" if summary.passed else "[bold red]FAIL[/bold red]"
        )
        table.add_row(
            protocol,
            str(summary.num_folds),
            train_mean,
            val_mean,
            test_mean,
            excl_mean,
            str(total_leaks),
            summary.split_sha256[:12],
            proto_status,
        )

    _console.print(table)
    _console.print(
        f"Overall: [{status_style}]{'PASS' if report.passed else 'FAIL'}[/{status_style}] | "
        f"Dataset: {report.dataset} ({'synthetic' if report.is_synthetic else 'real'}) | "
        f"Seed: {report.seed} | Mode: {report.bi_disjoint_mode} | DVC: {report.dvc_status}"
    )
    for warning in report.warnings:
        _console.print(f"[yellow]WARN:[/yellow] {warning}")
    for err in report.errors:
        _console.print(f"[red]ERROR:[/red] {err}")


@splits_app.command("generate")
def splits_generate_cmd(
    dataset: Annotated[
        str,
        typer.Argument(help="Dataset identifier (e.g., deap)."),
    ],
    synthetic: Annotated[
        bool,
        typer.Option("--synthetic", help="Use isolated synthetic processed & split roots."),
    ] = False,
    processed_dir: Annotated[
        Path | None,
        typer.Option("--processed-dir", help="Override processed manifest directory."),
    ] = None,
    splits_dir: Annotated[
        Path | None,
        typer.Option("--splits-dir", help="Override output split manifests directory."),
    ] = None,
    data_dir: Annotated[
        Path | None,
        typer.Option("--data-dir", help="Override base data directory."),
    ] = None,
    config_dir: Annotated[
        Path | None,
        typer.Option("--config-dir", help="Override Hydra configs directory."),
    ] = None,
    k_folds: Annotated[
        int | None,
        typer.Option(
            "--k-folds",
            min=3,
            max=64,
            help="Uniformly override k-folds across protocols.",
        ),
    ] = None,
    override: Annotated[
        list[str] | None,
        typer.Option("-o", "--override", help="Repeatable Hydra config override."),
    ] = None,
    skip_cloud: Annotated[
        bool,
        typer.Option("--skip-cloud", help="Skip MLflow logging for offline runs."),
    ] = False,
    skip_dvc: Annotated[
        bool,
        typer.Option("--skip-dvc", help="Skip running dvc status check."),
    ] = False,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Validate manifest and fold bounds without writing splits."),
    ] = False,
) -> None:
    """Generate and verify leak-free LOSO, LSO, and Bi-Disjoint split manifests."""
    _validate_dataset_arg(dataset)
    resolved_config_dir = config_dir if config_dir is not None else resolve_default_config_dir()
    composed_overrides = _compose_dataset_split_overrides(resolved_config_dir, dataset, override)
    try:
        config = load_config(
            ConfigLoadRequest(
                config_dir=resolved_config_dir,
                overrides=composed_overrides,
            )
        )
        result = run_splits_pipeline(
            SplitsPipelineRequest(
                config=config,
                dataset=dataset,
                data_dir=data_dir,
                processed_dir=processed_dir,
                splits_dir=splits_dir,
                synthetic=synthetic,
                k_folds_override=k_folds,
                skip_cloud=resolve_skip_cloud(skip_cloud),
                skip_dvc=skip_dvc,
                dry_run=dry_run,
            )
        )
    except SamavError as exc:
        _console.print(f"[red]ERROR:[/red] {exc}")
        raise typer.Exit(code=1) from None

    _render_split_audit_table(
        result.audit_report,
        title=f"Split Generation Summary ({dataset})",
    )
    if result.mlflow_run_id:
        _console.print(f"MLflow Run ID: [cyan]{result.mlflow_run_id}[/cyan]")
    if not result.audit_report.passed:
        raise typer.Exit(code=1)


@splits_app.command("verify")
def splits_verify_cmd(
    dataset: Annotated[
        str,
        typer.Argument(help="Dataset identifier (e.g., deap)."),
    ],
    synthetic: Annotated[
        bool,
        typer.Option("--synthetic", help="Verify isolated synthetic split manifests."),
    ] = False,
    processed_dir: Annotated[
        Path | None,
        typer.Option("--processed-dir", help="Override processed manifest directory."),
    ] = None,
    splits_dir: Annotated[
        Path | None,
        typer.Option("--splits-dir", help="Override split manifests directory."),
    ] = None,
    data_dir: Annotated[
        Path | None,
        typer.Option("--data-dir", help="Override base data directory."),
    ] = None,
    config_dir: Annotated[
        Path | None,
        typer.Option("--config-dir", help="Override Hydra configs directory."),
    ] = None,
    override: Annotated[
        list[str] | None,
        typer.Option("-o", "--override", help="Repeatable Hydra config override."),
    ] = None,
    skip_dvc: Annotated[
        bool,
        typer.Option("--skip-dvc", help="Skip running dvc status check."),
    ] = False,
    output_format: Annotated[
        Literal["text", "json"],
        typer.Option("--format", help="Output format: text or json."),
    ] = "text",
) -> None:
    """Read-only leakage gate verification across generated split manifests."""
    _validate_dataset_arg(dataset)
    resolved_config_dir = config_dir if config_dir is not None else resolve_default_config_dir()
    composed_overrides = _compose_dataset_split_overrides(resolved_config_dir, dataset, override)
    try:
        config = load_config(
            ConfigLoadRequest(
                config_dir=resolved_config_dir,
                overrides=composed_overrides,
            )
        )
        splits_cfg = resolve_splits_config(config)
        resolved_processed, resolved_splits = resolve_split_roots(
            config=config,
            splits_cfg=splits_cfg,
            dataset=dataset,
            synthetic=synthetic,
            data_dir=data_dir,
            processed_dir=processed_dir,
            splits_dir=splits_dir,
        )
        max_manifest_bytes = (
            config.dataset.max_manifest_bytes
            if config.dataset is not None
            else splits_cfg.max_manifest_bytes
        )
        report = verify_splits_dir(
            resolved_processed,
            resolved_splits,
            splits_cfg,
            dataset=dataset,
            is_synthetic=synthetic,
            max_manifest_bytes=max_manifest_bytes,
            check_dvc=not skip_dvc,
        )
    except SamavError as exc:
        _console.print(f"[red]ERROR:[/red] {exc}")
        raise typer.Exit(code=1) from None

    if output_format == "json":
        typer.echo(json.dumps(report.model_dump(mode="json"), indent=2, sort_keys=True))
    else:
        _render_split_audit_table(report, title=f"Split Verification Report ({dataset})")

    if not report.passed:
        raise typer.Exit(code=1)


def _render_track_ab_table(report: TrackABReport, *, title: str) -> None:
    table = Table(title=title)
    table.add_column("Target", style="cyan")
    table.add_column("Metric")
    table.add_column("Track A (Leaky)", justify="right")
    table.add_column("Track B (Bi-Disjoint)", justify="right")
    table.add_column("Delta (A - B)", justify="right")

    for target_label, comp in (("Valence", report.valence), ("Arousal", report.arousal)):
        rows = (
            ("Accuracy", comp.track_a.accuracy, comp.track_b.accuracy),
            ("Macro-F1", comp.track_a.macro_f1, comp.track_b.macro_f1),
            ("AUROC", comp.track_a.auroc, comp.track_b.auroc),
        )
        for metric_name, val_a, val_b in rows:
            table.add_row(
                target_label,
                metric_name,
                f"{val_a:.4f}",
                f"{val_b:.4f}",
                f"{val_a - val_b:+.4f}",
            )
    _console.print(table)

    gate_a_style = "bold green" if report.track_a_gate_caught_leak else "bold red"
    gate_b_style = "bold green" if report.track_b_gate_passed else "bold red"
    infl_style = "bold green" if report.leakage_inflation_detected else "bold yellow"
    _console.print(
        f"Track A Gate: [{gate_a_style}]"
        f"{'CAUGHT LEAK' if report.track_a_gate_caught_leak else 'MISSED LEAK'}"
        f"[/{gate_a_style}] | "
        f"Track B Gate: [{gate_b_style}]"
        f"{'PASS' if report.track_b_gate_passed else 'FAIL'}"
        f"[/{gate_b_style}] | "
        f"Inflation Detected: [{infl_style}]"
        f"{'YES' if report.leakage_inflation_detected else 'NO'}"
        f"[/{infl_style}]"
    )
    for warning in report.warnings:
        _console.print(f"[yellow]WARN:[/yellow] {warning}")
    for err in report.errors:
        _console.print(f"[red]ERROR:[/red] {err}")


def _render_audit_verification_table(result: AuditVerificationResult, *, title: str) -> None:
    status_style = "bold green" if result.passed else "bold red"
    table = Table(title=title)
    table.add_column("Check", style="cyan")
    table.add_column("Value")
    table.add_row(
        "Status",
        f"[{status_style}]{'PASS' if result.passed else 'FAIL'}[/{status_style}]",
    )
    table.add_row("Report Path", str(result.report_path))
    table.add_row("Split Path", str(result.bi_disjoint_path))
    if result.live_bi_disjoint_sha256 is not None:
        table.add_row("Live Split SHA-256", result.live_bi_disjoint_sha256[:16])
    if result.report is not None:
        table.add_row("Track A Gate Caught Leak", str(result.report.track_a_gate_caught_leak))
        table.add_row("Track B Gate Passed", str(result.report.track_b_gate_passed))
        table.add_row(
            "Inflation Detected",
            f"{result.report.leakage_inflation_detected} "
            f"(dAcc_V={result.report.delta_accuracy_valence:+.4f}, "
            f"dAcc_A={result.report.delta_accuracy_arousal:+.4f})",
        )
    _console.print(table)
    for warning in result.warnings:
        _console.print(f"[yellow]WARN:[/yellow] {warning}")
    for err in result.errors:
        _console.print(f"[red]ERROR:[/red] {err}")


@audit_app.command("leakage")
def audit_leakage_cmd(
    dataset: Annotated[str, typer.Argument(help="Dataset name (e.g., deap).")],
    synthetic: Annotated[
        bool,
        typer.Option("--synthetic", help="Audit isolated synthetic processed/split artifacts."),
    ] = False,
    data_dir: Annotated[
        Path | None,
        typer.Option("--data-dir", help="Override root data directory."),
    ] = None,
    processed_dir: Annotated[
        Path | None,
        typer.Option("--processed-dir", help="Override canonical processed dataset directory."),
    ] = None,
    splits_dir: Annotated[
        Path | None,
        typer.Option("--splits-dir", help="Override splits output directory."),
    ] = None,
    audits_dir: Annotated[
        Path | None,
        typer.Option("--audits-dir", help="Override audits output directory."),
    ] = None,
    config_dir: Annotated[
        Path | None,
        typer.Option("--config-dir", help="Override Hydra configuration directory."),
    ] = None,
    override: Annotated[
        list[str] | None,
        typer.Option("--override", "-o", help="Hydra config override(s)."),
    ] = None,
    skip_cloud: Annotated[
        bool,
        typer.Option("--skip-cloud", help="Skip MLflow logging."),
    ] = False,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Validate paths and manifest without running probe."),
    ] = False,
) -> None:
    """Run Track A (leaky) vs. Track B (bi-disjoint) leakage verification audit."""
    if not _SAFE_DATASET_REGEX.fullmatch(dataset):
        _console.print(
            f"[red]ERROR:[/red] Invalid dataset {dataset!r}: must match {SAFE_IDENTIFIER_PATTERN}"
        )
        raise typer.Exit(code=1)

    try:
        resolved_cfg_dir = config_dir if config_dir is not None else resolve_default_config_dir()
        config = load_config(
            ConfigLoadRequest(config_dir=resolved_cfg_dir, overrides=tuple(override or ()))
        )
        result = run_track_ab_audit_pipeline(
            AuditPipelineRequest(
                config=config,
                dataset=dataset,
                data_dir=data_dir,
                processed_dir=processed_dir,
                splits_dir=splits_dir,
                audits_dir=audits_dir,
                synthetic=synthetic,
                skip_cloud=resolve_skip_cloud(skip_cloud),
                dry_run=dry_run,
            )
        )
    except SamavError as exc:
        _console.print(f"[red]ERROR:[/red] {exc}")
        raise typer.Exit(code=1) from None

    if result.dry_run or result.report is None:
        dry_table = Table(title=f"Track A vs. Track B Audit Dry Run ({dataset})")
        dry_table.add_column("Field", style="cyan")
        dry_table.add_column("Value")
        dry_table.add_row("Status", "[bold green]DRY RUN[/bold green]")
        dry_table.add_row("Processed Dir", str(result.processed_dir))
        dry_table.add_row("Splits Dir", str(result.splits_dir))
        dry_table.add_row("Target Report", str(result.report_path))
        dry_table.add_row("Note", "DRY RUN — no probe executed, no files written")
        _console.print(dry_table)
        return

    _render_track_ab_table(
        result.report,
        title=f"Track A vs. Track B Leakage Audit ({dataset})",
    )
    _console.print(f"Report written: [cyan]{result.report_path}[/cyan]")
    if result.mlflow_run_id:
        _console.print(f"MLflow Run ID: [cyan]{result.mlflow_run_id}[/cyan]")
    if not result.report.passed:
        raise typer.Exit(code=1)


@audit_app.command("verify")
def audit_verify_cmd(
    dataset: Annotated[str, typer.Argument(help="Dataset name (e.g., deap).")],
    synthetic: Annotated[
        bool,
        typer.Option("--synthetic", help="Verify isolated synthetic audit report."),
    ] = False,
    data_dir: Annotated[
        Path | None,
        typer.Option("--data-dir", help="Override root data directory."),
    ] = None,
    splits_dir: Annotated[
        Path | None,
        typer.Option("--splits-dir", help="Override splits directory."),
    ] = None,
    audits_dir: Annotated[
        Path | None,
        typer.Option("--audits-dir", help="Override audits directory."),
    ] = None,
    config_dir: Annotated[
        Path | None,
        typer.Option("--config-dir", help="Override Hydra configuration directory."),
    ] = None,
    output_format: Annotated[
        Literal["text", "json"],
        typer.Option("--format", help="Output format: text or json."),
    ] = "text",
) -> None:
    """Verify persisted track_ab_report.json against schema, deltas, and live split SHA-256."""
    if not _SAFE_DATASET_REGEX.fullmatch(dataset):
        _console.print(
            f"[red]ERROR:[/red] Invalid dataset {dataset!r}: must match {SAFE_IDENTIFIER_PATTERN}"
        )
        raise typer.Exit(code=1)

    try:
        resolved_cfg_dir = config_dir if config_dir is not None else resolve_default_config_dir()
        config = load_config(ConfigLoadRequest(config_dir=resolved_cfg_dir))
        result = verify_track_ab_report(
            config=config,
            dataset=dataset,
            data_dir=data_dir,
            splits_dir=splits_dir,
            audits_dir=audits_dir,
            synthetic=synthetic,
        )
    except SamavError as exc:
        _console.print(f"[red]ERROR:[/red] {exc}")
        raise typer.Exit(code=1) from None

    if output_format == "json":
        typer.echo(result.model_dump_json(indent=2))
    else:
        _render_audit_verification_table(
            result, title=f"Track A vs. Track B Report Verification ({dataset})"
        )

    if not result.passed:
        raise typer.Exit(code=1)


def _render_baselines_leaderboard(entries: tuple[object, ...], *, title: str) -> None:
    from samav.baselines.schemas import BaselineMetricEntry

    table = Table(title=title)
    table.add_column("Protocol", style="cyan")
    table.add_column("Model", style="magenta")
    table.add_column("Target", style="green")
    table.add_column("Bal Acc", justify="right")
    table.add_column("Macro-F1", justify="right")
    table.add_column("AUROC", justify="right")
    for raw_entry in entries:
        if isinstance(raw_entry, BaselineMetricEntry):
            table.add_row(
                raw_entry.protocol,
                raw_entry.model_name,
                raw_entry.target,
                f"{raw_entry.balanced_accuracy:.4f}",
                f"{raw_entry.macro_f1:.4f}",
                f"{raw_entry.auroc:.4f}",
            )
    _console.print(table)


@baselines_app.command("run")
def baselines_run_cmd(
    dataset: Annotated[str, typer.Argument(help="Dataset name (e.g., deap).")],
    synthetic: Annotated[
        bool,
        typer.Option("--synthetic", help="Run on isolated synthetic DEAP data and splits."),
    ] = False,
    data_dir: Annotated[
        Path | None,
        typer.Option("--data-dir", help="Override root data directory."),
    ] = None,
    processed_dir: Annotated[
        Path | None,
        typer.Option("--processed-dir", help="Override processed dataset directory."),
    ] = None,
    splits_dir: Annotated[
        Path | None,
        typer.Option("--splits-dir", help="Override frozen splits directory."),
    ] = None,
    features_dir: Annotated[
        Path | None,
        typer.Option("--features-dir", help="Override classical features cache directory."),
    ] = None,
    baselines_dir: Annotated[
        Path | None,
        typer.Option("--baselines-dir", help="Override baselines output directory."),
    ] = None,
    config_dir: Annotated[
        Path | None,
        typer.Option("--config-dir", help="Override Hydra configuration directory."),
    ] = None,
    override: Annotated[
        list[str] | None,
        typer.Option("-o", "--override", help="Hydra config override (repeatable)."),
    ] = None,
    extract_only: Annotated[
        bool,
        typer.Option("--extract-only", help="Extract & cache window features only, skip training."),
    ] = False,
    force_extract: Annotated[
        bool,
        typer.Option("--force-extract", help="Re-extract classical features ignoring cache."),
    ] = False,
    require_cached_features: Annotated[
        bool,
        typer.Option(
            "--require-cached-features",
            help="Require valid cached features without mutating features_dir.",
        ),
    ] = False,
    skip_cloud: Annotated[
        bool,
        typer.Option("--skip-cloud", help="Skip MLflow parent/child tracking."),
    ] = False,
    skip_dvc: Annotated[
        bool,
        typer.Option("--skip-dvc", help="Skip DVC tracking status check."),
    ] = False,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Validate config and inputs without writing outputs."),
    ] = False,
) -> None:
    """Extract cached classical features and train leak-free EEG/peripheral baselines."""
    if not _SAFE_DATASET_REGEX.fullmatch(dataset):
        _console.print(
            f"[red]ERROR:[/red] Invalid dataset {dataset!r}: must match {SAFE_IDENTIFIER_PATTERN}"
        )
        raise typer.Exit(code=1)

    from samav.baselines.pipeline import BaselinesPipelineRequest, run_baselines_pipeline

    try:
        resolved_cfg_dir = config_dir if config_dir is not None else resolve_default_config_dir()
        overrides = list(override or ())
        if data_dir is not None:
            overrides.append(f"paths.data_dir={data_dir.as_posix()}")
        config = load_config(
            ConfigLoadRequest(config_dir=resolved_cfg_dir, overrides=tuple(overrides))
        )
        result = run_baselines_pipeline(
            BaselinesPipelineRequest(
                config=config,
                dataset=dataset,
                synthetic=synthetic,
                processed_dir=processed_dir,
                splits_dir=splits_dir,
                features_dir=features_dir,
                baselines_dir=baselines_dir,
                extract_only=extract_only,
                force_extract=force_extract,
                require_cached_features=require_cached_features,
                skip_cloud=resolve_skip_cloud(skip_cloud),
                skip_dvc=skip_dvc,
                dry_run=dry_run,
            )
        )
    except (SamavError, ValueError) as exc:
        _console.print(f"[red]ERROR:[/red] {exc}")
        raise typer.Exit(code=1) from None

    if result.dry_run:
        _console.print(f"[green]DRY RUN[/green] valid for baselines ({dataset}).")
        return

    cache_label = "HIT" if result.feature_cache_hit else "MISS (extracted)"
    _console.print(
        f"Feature Cache: [cyan]{cache_label}[/cyan] (hash={result.feature_config_hash[:12]}...)"
    )
    if result.extract_only or result.summary is None:
        _console.print(f"Features Dir: [cyan]{result.features_dir}[/cyan]")
        return

    _render_baselines_leaderboard(
        result.summary.entries,
        title=f"R1.1 Classical Baselines Leaderboard ({dataset})",
    )
    if result.mlflow_parent_run_id:
        _console.print(f"MLflow Parent Run ID: [cyan]{result.mlflow_parent_run_id}[/cyan]")
    for warning in result.warnings:
        _console.print(f"[yellow]WARN:[/yellow] {warning}")


@baselines_app.command("verify")
def baselines_verify_cmd(
    dataset: Annotated[str, typer.Argument(help="Dataset name (e.g., deap).")],
    synthetic: Annotated[
        bool,
        typer.Option("--synthetic", help="Verify isolated synthetic baselines."),
    ] = False,
    data_dir: Annotated[
        Path | None,
        typer.Option("--data-dir", help="Override root data directory."),
    ] = None,
    processed_dir: Annotated[
        Path | None,
        typer.Option("--processed-dir", help="Override processed dataset directory."),
    ] = None,
    splits_dir: Annotated[
        Path | None,
        typer.Option("--splits-dir", help="Override frozen splits directory."),
    ] = None,
    baselines_dir: Annotated[
        Path | None,
        typer.Option("--baselines-dir", help="Override baselines output directory."),
    ] = None,
    config_dir: Annotated[
        Path | None,
        typer.Option("--config-dir", help="Override Hydra configuration directory."),
    ] = None,
    skip_dvc: Annotated[
        bool,
        typer.Option("--skip-dvc", help="Skip DVC status check."),
    ] = False,
    output_format: Annotated[
        Literal["text", "json"],
        typer.Option("--format", help="Output format: text or json."),
    ] = "text",
) -> None:
    """Verify frozen oof_predictions.parquet and baseline_summary.json integrity."""
    if not _SAFE_DATASET_REGEX.fullmatch(dataset):
        _console.print(
            f"[red]ERROR:[/red] Invalid dataset {dataset!r}: must match {SAFE_IDENTIFIER_PATTERN}"
        )
        raise typer.Exit(code=1)

    from samav.baselines.pipeline import resolve_baselines_roots
    from samav.baselines.verifier import verify_baselines_dir

    try:
        resolved_cfg_dir = config_dir if config_dir is not None else resolve_default_config_dir()
        overrides = (f"paths.data_dir={data_dir.as_posix()}",) if data_dir is not None else ()
        config = load_config(ConfigLoadRequest(config_dir=resolved_cfg_dir, overrides=overrides))
        if config.baselines is None or config.splits is None:
            _console.print("[red]ERROR:[/red] config.baselines and config.splits are required")
            raise typer.Exit(code=1)
        proc, splits, _feats, bases = resolve_baselines_roots(
            config,
            dataset=dataset,
            synthetic=synthetic,
            processed_dir=processed_dir,
            splits_dir=splits_dir,
            baselines_dir=baselines_dir,
        )
        result = verify_baselines_dir(
            processed_dir=proc,
            splits_dir=splits,
            baselines_dir=bases,
            baselines_cfg=config.baselines,
            splits_cfg=config.splits,
            dataset=dataset,
            is_synthetic=synthetic,
            check_dvc=not skip_dvc,
        )
    except SamavError as exc:
        _console.print(f"[red]ERROR:[/red] {exc}")
        raise typer.Exit(code=1) from None

    if output_format == "json":
        typer.echo(result.model_dump_json(indent=2))
    else:
        status = "[bold green]PASS[/bold green]" if result.passed else "[bold red]FAIL[/bold red]"
        table = Table(title=f"Classical Baselines Verification ({dataset})")
        table.add_column("Field", style="cyan")
        table.add_column("Value")
        table.add_row("Status", status)
        table.add_row("Entries", str(result.entry_count))
        table.add_row("OOF Rows", str(result.oof_row_count))
        table.add_row("OOF SHA-256", result.oof_sha256)
        _console.print(table)
        for err in result.errors:
            _console.print(f"[red]ERROR:[/red] {err}")

    if not result.passed:
        raise typer.Exit(code=1)


@app.command("ui")
def ui_cmd(
    port: Annotated[
        int,
        typer.Option("--port", min=1, max=65535, help="Port to bind the Streamlit server."),
    ] = 8501,
    host: Annotated[
        str,
        typer.Option("--host", help="Host address to bind (loopback recommended)."),
    ] = "127.0.0.1",
) -> None:
    """Launch the SAMAV Workbench (Streamlit) in the browser."""
    if importlib.util.find_spec("streamlit") is None:
        _console.print("[red]ERROR:[/red] UI dependencies not installed. Run: uv sync --group ui")
        raise typer.Exit(code=1)

    app_path = Path(__file__).resolve().parents[1] / "ui" / "app.py"
    env = dict(os.environ)
    env["SAMAV_UI_HOST"] = host
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(app_path),
        "--server.address",
        host,
        "--server.port",
        str(port),
    ]
    proc = subprocess.run(cmd, env=env, check=False)
    raise typer.Exit(code=proc.returncode)


def _resolve_sdlc_runner() -> Path | None:
    for base in (Path.cwd(), Path(__file__).resolve().parents[3]):
        candidate = base / ".sdlc" / "runner.py"
        if candidate.is_file():
            return candidate
    return None


@app.command("sdlc")
def sdlc_cmd(
    feature: Annotated[
        str | None,
        typer.Argument(help="Feature ID (e.g., P1-S04). Optional when --complete is set."),
    ] = None,
    config: Annotated[
        Path | None,
        typer.Option("--config", help="Path to SDLC config JSON."),
    ] = None,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Print commands without executing."),
    ] = False,
    pause_after_design: Annotated[
        bool,
        typer.Option("--pause-after-design", help="Pause before Build phase."),
    ] = False,
    till_design: Annotated[
        bool,
        typer.Option("--till-design", help="Complete design and exit before Build."),
    ] = False,
    complete: Annotated[
        bool,
        typer.Option(
            "--complete",
            help="Invoke complete_feature.py for the active or given feature.",
        ),
    ] = False,
    start_from: Annotated[
        str | None,
        typer.Option(
            "--start-from",
            help="Start or resume from a specific step ID (e.g., 05_build).",
        ),
    ] = None,
    reset: Annotated[
        bool,
        typer.Option("--reset", help="Ignore saved state.json and restart."),
    ] = False,
) -> None:
    """Run or complete the multi-agent SDLC pipeline via `.sdlc/runner.py`."""
    if not complete and not feature:
        _console.print("[red]ERROR:[/red] Provide FEATURE or pass --complete.")
        raise typer.Exit(code=1)

    runner_path = _resolve_sdlc_runner()
    if runner_path is None:
        _console.print("[red]ERROR:[/red] .sdlc/runner.py not found in workspace.")
        raise typer.Exit(code=1)

    cmd = [sys.executable, str(runner_path)]
    if feature is not None:
        cmd.append(feature)
    if config is not None:
        cmd.extend(["--config", str(config)])
    for enabled, flag in (
        (dry_run, "--dry-run"),
        (pause_after_design, "--pause-after-design"),
        (till_design, "--till-design"),
        (complete, "--complete"),
        (reset, "--reset"),
    ):
        if enabled:
            cmd.append(flag)
    if start_from is not None:
        cmd.extend(["--start-from", start_from])

    env = dict(os.environ)
    env.setdefault("UV_NO_SYNC", "1")
    proc = subprocess.run(cmd, cwd=runner_path.parents[1], env=env, check=False)
    raise typer.Exit(code=proc.returncode)
