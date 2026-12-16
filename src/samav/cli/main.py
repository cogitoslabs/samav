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

from samav.config.loader import ConfigLoadRequest, load_config, resolve_default_config_dir
from samav.config.schema import SAFE_IDENTIFIER_PATTERN
from samav.data.pipeline import DeapPipelineRequest, run_deap_pipeline
from samav.data.schemas import DatasetAuditReport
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

app.add_typer(data_app, name="data")
data_app.add_typer(run_app, name="run")
data_app.add_typer(verify_app, name="verify")
app.add_typer(splits_app, name="splits")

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
                skip_cloud=skip_cloud,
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
    try:
        config = load_config(
            ConfigLoadRequest(
                config_dir=resolved_config_dir,
                overrides=tuple(override or ()),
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
                skip_cloud=skip_cloud,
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
    try:
        config = load_config(ConfigLoadRequest(config_dir=resolved_config_dir))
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

    proc = subprocess.run(cmd, cwd=runner_path.parents[1], check=False)
    raise typer.Exit(code=proc.returncode)
