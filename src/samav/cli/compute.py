"""Unified Typer + Rich CLI subcommands for `samav compute ...`."""

import json
import os
import re
import tempfile
from pathlib import Path
from typing import Annotated, Final, Literal

import typer
from rich.console import Console
from rich.table import Table

from samav.compute.base import (
    BackendCheckReport,
    ComputeCheckSummary,
    ComputeJobSpec,
    ComputeStatusSummary,
    ComputeSubmitResult,
    GpuSmokeVerificationResult,
    RuntimeJobRecord,
    SyncResult,
    TeardownResult,
)
from samav.compute.colab_notebook import (
    EXPORT_MANIFEST_FILENAME,
    ColabNotebookExportResult,
    NotebookOutputMode,
    NotebookSyncMode,
    export_colab_notebook,
    import_colab_bundle,
    pull_colab_bundle_via_rclone,
    resolve_full_job_id,
    resolve_job_bundle_tar,
    resolve_latest_job_id,
)
from samav.compute.router import get_compute_backend, resolve_compute_profile
from samav.compute.runtime import utc_now_iso
from samav.compute.smoke import build_smoke_job_command, run_smoke_payload, verify_smoke_report
from samav.compute.sync import (
    SMOKE_REPORT_FILENAME,
    list_queued_bundles,
    sync_pending_bundles,
    sync_run_bundle,
)
from samav.config.loader import (
    ConfigLoadRequest,
    load_config,
    resolve_default_config_dir,
    resolve_skip_cloud,
)
from samav.config.schema import (
    SAFE_IDENTIFIER_PATTERN,
    ComputeBackendName,
    ComputeConfig,
    GpuType,
    SamavConfig,
    SamavEnv,
)
from samav.errors import ComputeError, SamavError

compute_app = typer.Typer(
    help="Hybrid ephemeral GPU compute (Colab Pro, AWS Spot, Local).",
    no_args_is_help=True,
)
_console = Console()
_SAFE_ID_RE: Final[re.Pattern[str]] = re.compile(SAFE_IDENTIFIER_PATTERN)


def _resolve_repo_root() -> Path:
    cwd = Path.cwd().resolve()
    if (cwd / "pyproject.toml").is_file() and (cwd / "src" / "samav").is_dir():
        return cwd
    return Path(__file__).resolve().parents[3]


def _load_compute_config(
    *,
    config_dir: Path | None,
    profile: str | None = None,
    overrides: list[str] | None = None,
) -> tuple[SamavConfig, ComputeConfig]:
    resolved_dir = config_dir if config_dir is not None else resolve_default_config_dir()
    ov_list = list(overrides or ())
    if profile is not None:
        if not _SAFE_ID_RE.fullmatch(profile):
            msg = f"Invalid profile name {profile!r}"
            raise ComputeError(msg)
        ov_list.insert(0, f"compute={profile}")
    cfg = load_config(ConfigLoadRequest(config_dir=resolved_dir, overrides=tuple(ov_list)))
    if cfg.compute is None:
        msg = "SamavConfig.compute is missing from configuration"
        raise ComputeError(msg)
    return cfg, cfg.compute


def _render_check_table(summary: ComputeCheckSummary) -> None:
    table = Table(title="SAMAV Compute Backend Readiness")
    table.add_column("Backend", style="cyan")
    table.add_column("Status")
    table.add_column("CLI")
    table.add_column("Balance / Cap")
    table.add_column("Detail")
    for rep in summary.backends:
        style = (
            "bold green"
            if rep.status == "ok"
            else ("bold yellow" if rep.status == "warn" else "bold red")
        )
        budget = (
            f"{rep.cu_balance:.1f} CUs"
            if rep.cu_balance is not None
            else (
                f"${rep.hourly_cost_cap_usd:.2f}/hr cap"
                if rep.hourly_cost_cap_usd is not None
                else "-"
            )
        )
        table.add_row(
            rep.backend,
            f"[{style}]{rep.status.upper()}[/{style}]",
            "yes" if rep.cli_available else "no",
            budget,
            rep.detail[:100],
        )
    _console.print(table)
    for rep in summary.backends:
        for warn in rep.warnings:
            _console.print(f"[yellow]WARN ({rep.backend}):[/yellow] {warn}")
        if rep.remediation and rep.status != "ok":
            _console.print(f"[cyan]FIX ({rep.backend}):[/cyan] {rep.remediation}")


def _render_verify_table(result: GpuSmokeVerificationResult) -> None:
    status_style = "bold green" if result.passed else "bold red"
    table = Table(title="GPU Smoke Verification")
    table.add_column("Field", style="cyan")
    table.add_column("Value")
    status_label = "PASS" if result.passed else "FAIL"
    table.add_row("Status", f"[{status_style}]{status_label}[/{status_style}]")
    table.add_row("Report Path", str(result.report_path))
    table.add_row("Allow CPU", str(result.allow_cpu))
    if result.report is not None:
        r = result.report
        table.add_row("Backend / Profile", f"{r.backend} / {r.profile_name}")
        table.add_row("Device / GPU", f"{r.telemetry.device} / {r.telemetry.gpu_model or 'CPU'}")
        table.add_row("AMP Dtype", r.telemetry.amp_dtype)
        vram_str = str(r.telemetry.vram_gb) if r.telemetry.vram_gb is not None else "-"
        table.add_row("VRAM (GB)", vram_str)
        table.add_row("Matmul Size / ms", f"{r.matmul_size} / {r.matmul_latency_ms:.3f} ms")
        table.add_row("Storage Check", f"{r.storage_source}: {r.storage_check_status}")
        table.add_row("Auto-Teardown Verified", str(r.auto_teardown_verified))
        table.add_row("MLflow Run ID", r.mlflow_run_id or "-")
        table.add_row("Git SHA", r.git_sha[:12])
    _console.print(table)
    for warn in result.warnings:
        _console.print(f"[yellow]WARN:[/yellow] {warn}")
    for err in result.errors:
        _console.print(f"[red]ERROR:[/red] {err}")


@compute_app.command("check")
def compute_check_cmd(
    backend: Annotated[
        Literal["colab", "aws_spot", "local", "all"],
        typer.Option("--backend", help="Backend to inspect: colab, aws_spot, local, or all."),
    ] = "all",
    env: Annotated[
        SamavEnv,
        typer.Option("--env", help="Target AWS environment for Spot IAM checks."),
    ] = "dev",
    region: Annotated[
        str | None,
        typer.Option("--region", help="Pin a single AWS compute region (skips auto-probe)."),
    ] = None,
    config_dir: Annotated[
        Path | None,
        typer.Option("--config-dir", help="Override Hydra configs directory."),
    ] = None,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Skip live OAuth, IAM, and Spot pricing calls."),
    ] = False,
    output_format: Annotated[
        Literal["text", "json"],
        typer.Option("--format", help="Output format: text or json."),
    ] = "text",
) -> None:
    """Check Colab Pro OAuth/CU balance, AWS Spot IAM/pricing, and local runtime readiness."""
    try:
        cfg, _compute_cfg = _load_compute_config(config_dir=config_dir)
        repo_root = _resolve_repo_root()
        targets: tuple[ComputeBackendName, ...] = (
            ("colab", "aws_spot", "local") if backend == "all" else (backend,)
        )
        reports: list[BackendCheckReport] = []
        for target in targets:
            prof = resolve_compute_profile(cfg, backend=target)
            runner_obj = get_compute_backend(
                cfg,
                profile=prof,
                repo_root=repo_root,
                env=env,
                region=region if target == "aws_spot" else None,
            )
            reports.append(runner_obj.check(dry_run=dry_run))
        summary = ComputeCheckSummary(checked_at_utc=utc_now_iso(), backends=tuple(reports))
    except SamavError as exc:
        _console.print(f"[red]ERROR:[/red] {exc}")
        raise typer.Exit(code=1) from None

    if output_format == "json":
        typer.echo(summary.model_dump_json(indent=2))
    else:
        _render_check_table(summary)


def _default_profile_for_backend(
    backend: ComputeBackendName,
    gpu: GpuType | None,
    *,
    profile: str | None,
    overrides: list[str] | None,
) -> str | None:
    """Pick the matching YAML compute profile when the caller omits --profile / compute=..."""
    if profile is not None:
        return profile
    if any(ov.startswith("compute=") for ov in (overrides or ())):
        return None
    if backend == "aws_spot":
        return "heavy_gpu" if gpu == "L40S" else "spot_gpu"
    if backend == "colab":
        return "colab_gpu"
    return None


@compute_app.command("smoke")
def compute_smoke_cmd(
    backend: Annotated[
        ComputeBackendName,
        typer.Option("--backend", help="Compute backend: colab, aws_spot, or local."),
    ] = "colab",
    gpu: Annotated[
        GpuType | None,
        typer.Option("--gpu", help="Override GPU type (CPU, T4, L4, A10G, A100, L40S)."),
    ] = None,
    profile: Annotated[
        str | None,
        typer.Option("--profile", help="Hydra compute profile name."),
    ] = None,
    env: Annotated[
        SamavEnv,
        typer.Option("--env", help="Target AWS environment for aws_spot."),
    ] = "dev",
    region: Annotated[
        str | None,
        typer.Option("--region", help="Pin a single AWS compute region (skips auto-probe)."),
    ] = None,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Render execution spec without provisioning or writing."),
    ] = False,
    skip_cloud: Annotated[
        bool,
        typer.Option("--skip-cloud", help="Skip cloud storage check and MLflow sync."),
    ] = False,
    skip_dvc: Annotated[
        bool,
        typer.Option("--skip-dvc", help="Skip DVC push during post-flight sync."),
    ] = False,
    in_worker: Annotated[
        bool,
        typer.Option(
            "--in-worker",
            hidden=True,
            help="Execute smoke payload directly inside the current remote worker VM.",
        ),
    ] = False,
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
    output_format: Annotated[
        Literal["text", "json"],
        typer.Option("--format", help="Output format: text or json."),
    ] = "text",
) -> None:
    """Run the end-to-end GPU/local smoke test on Colab Pro, AWS Spot, or Local."""
    effective_skip_cloud = (
        skip_cloud if (in_worker and backend != "local") else resolve_skip_cloud(skip_cloud)
    )
    selected_profile = _default_profile_for_backend(
        backend,
        gpu,
        profile=profile,
        overrides=override,
    )
    try:
        cfg, _compute_cfg = _load_compute_config(
            config_dir=config_dir,
            profile=selected_profile,
            overrides=override,
        )
        resolved_profile = resolve_compute_profile(cfg, backend=backend, gpu_type=gpu)
        repo_root = _resolve_repo_root()
        eff_data_dir = (data_dir if data_dir is not None else cfg.paths.data_dir).resolve()

        if in_worker:
            effective_cfg = cfg.model_copy(update={"compute": resolved_profile})
            report, bundle = run_smoke_payload(
                config=effective_cfg,
                data_dir=eff_data_dir,
                repo_root=repo_root,
                skip_cloud=effective_skip_cloud,
                mlops_bucket=(
                    os.environ.get("SAMAV_MLOPS_BUCKET") if backend == "aws_spot" else None
                ),
                aws_region=(os.environ.get("SAMAV_AWS_REGION") if backend == "aws_spot" else None),
            )
            compute_dir = eff_data_dir / resolved_profile.compute_subdir
            res = ComputeSubmitResult(
                job_name="gpu_smoke_test",
                backend=resolved_profile.backend,
                profile_name=resolved_profile.profile_name,
                dry_run=False,
                exit_code=0 if report.status == "pass" else 1,
                rendered_spec="",
                bundle_path=compute_dir / "runs" / bundle.bundle_id / "run_bundle.json",
                smoke_report_path=compute_dir / SMOKE_REPORT_FILENAME,
                mlflow_run_id=report.mlflow_run_id,
                auto_stopped=report.auto_teardown_verified,
                warnings=report.warnings,
            )
        else:
            smoke_cmd = build_smoke_job_command(
                resolved_profile,
                skip_cloud=skip_cloud,
            )
            spec = ComputeJobSpec(
                job_name="gpu_smoke_test",
                command=smoke_cmd,
                profile=resolved_profile,
                env=env,
                aws_region=region,
                skip_cloud=effective_skip_cloud,
                skip_dvc=skip_dvc,
            )
            compute_backend = get_compute_backend(
                cfg,
                profile=resolved_profile,
                repo_root=repo_root,
                data_dir=eff_data_dir,
                env=env,
            )
            res = compute_backend.submit(spec, dry_run=dry_run)
    except SamavError as exc:
        _console.print(f"[red]ERROR:[/red] {exc}")
        raise typer.Exit(code=1) from None

    if output_format == "json":
        typer.echo(res.model_dump_json(indent=2))
    else:
        mode = "DRY RUN" if res.dry_run else ("PASS" if res.exit_code == 0 else "FAIL")
        style = "bold green" if res.exit_code == 0 else "bold red"
        _console.print(
            f"GPU Smoke [{style}]{mode}[/{style}] | backend={res.backend} "
            f"profile={res.profile_name} auto_stopped={res.auto_stopped}"
        )
        if res.smoke_report_path:
            _console.print(f"Report: [cyan]{res.smoke_report_path}[/cyan]")
        if res.mlflow_run_id:
            _console.print(f"MLflow Run ID: [cyan]{res.mlflow_run_id}[/cyan]")
        if res.dry_run:
            _console.print(res.rendered_spec, markup=False)
        for warn in res.warnings:
            _console.print(f"[yellow]WARN:[/yellow] {warn}")

    if res.exit_code != 0:
        raise typer.Exit(code=res.exit_code)


@compute_app.command("verify")
def compute_verify_cmd(
    allow_cpu: Annotated[
        bool,
        typer.Option("--allow-cpu", help="Accept CPU-only smoke reports (used in CI)."),
    ] = False,
    report: Annotated[
        Path | None,
        typer.Option("--report", help="Explicit path to gpu_smoke_report.json."),
    ] = None,
    data_dir: Annotated[
        Path | None,
        typer.Option("--data-dir", help="Override base data directory."),
    ] = None,
    config_dir: Annotated[
        Path | None,
        typer.Option("--config-dir", help="Override Hydra configs directory."),
    ] = None,
    output_format: Annotated[
        Literal["text", "json"],
        typer.Option("--format", help="Output format: text or json."),
    ] = "text",
) -> None:
    """Read-only verification of data/compute/gpu_smoke_report.json."""
    try:
        cfg, compute_cfg = _load_compute_config(config_dir=config_dir)
        eff_data_dir = (data_dir if data_dir is not None else cfg.paths.data_dir).resolve()
        report_path = (
            report
            if report is not None
            else eff_data_dir / compute_cfg.compute_subdir / SMOKE_REPORT_FILENAME
        )
        result = verify_smoke_report(
            report_path,
            compute_cfg=compute_cfg,
            allow_cpu=allow_cpu,
        )
    except SamavError as exc:
        _console.print(f"[red]ERROR:[/red] {exc}")
        raise typer.Exit(code=1) from None

    if output_format == "json":
        typer.echo(result.model_dump_json(indent=2))
    else:
        _render_verify_table(result)

    if not result.passed:
        raise typer.Exit(code=1)


@compute_app.command("submit")
def compute_submit_cmd(
    name: Annotated[
        str,
        typer.Option("--name", help="Safe job identifier."),
    ],
    cmd: Annotated[
        str,
        typer.Option("--cmd", help="Command string to execute remotely/locally."),
    ],
    backend: Annotated[
        ComputeBackendName,
        typer.Option("--backend", help="Compute backend: colab, aws_spot, or local."),
    ] = "colab",
    profile: Annotated[
        str | None,
        typer.Option("--profile", help="Hydra compute profile name."),
    ] = None,
    gpu: Annotated[
        GpuType | None,
        typer.Option("--gpu", help="Override GPU type."),
    ] = None,
    env: Annotated[
        SamavEnv,
        typer.Option("--env", help="Target AWS environment for aws_spot."),
    ] = "dev",
    region: Annotated[
        str | None,
        typer.Option("--region", help="Override AWS region."),
    ] = None,
    output_path: Annotated[
        list[str] | None,
        typer.Option("--output-path", help="Relative data/ path to retrieve (repeatable)."),
    ] = None,
    dvc_target: Annotated[
        list[str] | None,
        typer.Option("--dvc-target", help="DVC target to push during sync (repeatable)."),
    ] = None,
    dvc_pull: Annotated[
        list[str] | None,
        typer.Option("--dvc-pull", help="DVC target to pull on AWS Spot worker (repeatable)."),
    ] = None,
    skip_cloud: Annotated[
        bool,
        typer.Option("--skip-cloud", help="Skip local post-flight MLflow/DVC sync."),
    ] = False,
    skip_dvc: Annotated[
        bool,
        typer.Option("--skip-dvc", help="Skip DVC push during post-flight sync."),
    ] = False,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Render execution spec without launching."),
    ] = False,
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
    output_format: Annotated[
        Literal["text", "json"],
        typer.Option("--format", help="Output format: text or json."),
    ] = "text",
) -> None:
    """Launch a generic command on Colab Pro, AWS Spot, or Local."""
    effective_skip_cloud = resolve_skip_cloud(skip_cloud)
    selected_profile = _default_profile_for_backend(
        backend,
        gpu,
        profile=profile,
        overrides=override,
    )
    try:
        cfg, _compute_cfg = _load_compute_config(
            config_dir=config_dir,
            profile=selected_profile,
            overrides=override,
        )
        resolved_profile = resolve_compute_profile(cfg, backend=backend, gpu_type=gpu)
        repo_root = _resolve_repo_root()
        eff_data_dir = (data_dir if data_dir is not None else cfg.paths.data_dir).resolve()
        spec = ComputeJobSpec(
            job_name=name,
            command=cmd,
            profile=resolved_profile,
            env=env,
            aws_region=region,
            output_rel_paths=tuple(output_path or ()),
            dvc_targets=tuple(dvc_target or ()),
            dvc_pull_targets=tuple(dvc_pull or ()),
            skip_cloud=effective_skip_cloud,
            skip_dvc=skip_dvc,
        )
        compute_backend = get_compute_backend(
            cfg,
            profile=resolved_profile,
            repo_root=repo_root,
            data_dir=eff_data_dir,
            env=env,
        )
        res = compute_backend.submit(spec, dry_run=dry_run)
    except (SamavError, ValueError) as exc:
        _console.print(f"[red]ERROR:[/red] {exc}")
        raise typer.Exit(code=1) from None

    if output_format == "json":
        typer.echo(res.model_dump_json(indent=2))
    else:
        mode = "DRY RUN" if res.dry_run else ("OK" if res.exit_code == 0 else "FAIL")
        _console.print(
            f"Submit [{mode}] | job={res.job_name} backend={res.backend} "
            f"profile={res.profile_name} auto_stopped={res.auto_stopped}"
        )
        if res.dry_run:
            _console.print(res.rendered_spec, markup=False)
        for warn in res.warnings:
            _console.print(f"[yellow]WARN:[/yellow] {warn}")

    if res.exit_code != 0:
        raise typer.Exit(code=res.exit_code)


@compute_app.command("sync")
def compute_sync_cmd(
    bundle: Annotated[
        Path | None,
        typer.Option("--bundle", help="Optional explicit run_bundle.json path."),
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
        typer.Option("--skip-dvc", help="Skip DVC push step."),
    ] = False,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Validate queued bundles without writing to MLflow/DVC."),
    ] = False,
    output_format: Annotated[
        Literal["text", "json"],
        typer.Option("--format", help="Output format: text or json."),
    ] = "text",
) -> None:
    """Replay locally queued RunBundles into MLflow and push declared DVC targets."""
    try:
        cfg, compute_cfg = _load_compute_config(config_dir=config_dir)
        repo_root = _resolve_repo_root()
        eff_data_dir = (data_dir if data_dir is not None else cfg.paths.data_dir).resolve()
        res: SyncResult
        if bundle is not None:
            res = sync_run_bundle(
                bundle,
                config=cfg,
                repo_root=repo_root,
                data_dir=eff_data_dir,
                skip_dvc=skip_dvc,
                dry_run=dry_run,
            )
        else:
            compute_dir = eff_data_dir / compute_cfg.compute_subdir
            res = sync_pending_bundles(
                compute_dir,
                config=cfg,
                repo_root=repo_root,
                data_dir=eff_data_dir,
                skip_dvc=skip_dvc,
                dry_run=dry_run,
            )
    except SamavError as exc:
        _console.print(f"[red]ERROR:[/red] {exc}")
        raise typer.Exit(code=1) from None

    if output_format == "json":
        typer.echo(res.model_dump_json(indent=2))
    else:
        _console.print(
            f"Sync | dry_run={res.dry_run} synced={len(res.synced_bundle_ids)} "
            f"skipped={len(res.skipped_bundle_ids)} failed={len(res.failed_bundle_ids)}"
        )
        for err in res.errors:
            _console.print(f"[red]ERROR:[/red] {err}")

    if res.failed_bundle_ids:
        raise typer.Exit(code=1)


@compute_app.command("status")
def compute_status_cmd(
    backend: Annotated[
        Literal["colab", "aws_spot", "all"],
        typer.Option("--backend", help="Backend to inspect: colab, aws_spot, or all."),
    ] = "all",
    env: Annotated[
        SamavEnv,
        typer.Option("--env", help="Target AWS environment for aws_spot."),
    ] = "dev",
    data_dir: Annotated[
        Path | None,
        typer.Option("--data-dir", help="Override base data directory."),
    ] = None,
    config_dir: Annotated[
        Path | None,
        typer.Option("--config-dir", help="Override Hydra configs directory."),
    ] = None,
    output_format: Annotated[
        Literal["text", "json"],
        typer.Option("--format", help="Output format: text or json."),
    ] = "text",
) -> None:
    """List active Colab/SkyPilot runtimes and locally queued RunBundles."""
    try:
        cfg, compute_cfg = _load_compute_config(config_dir=config_dir)
        repo_root = _resolve_repo_root()
        eff_data_dir = (data_dir if data_dir is not None else cfg.paths.data_dir).resolve()
        targets: tuple[ComputeBackendName, ...] = (
            ("colab", "aws_spot") if backend == "all" else (backend,)
        )
        runtimes: list[RuntimeJobRecord] = []
        for target in targets:
            prof = resolve_compute_profile(cfg, backend=target)
            b_impl = get_compute_backend(
                cfg,
                profile=prof,
                repo_root=repo_root,
                data_dir=eff_data_dir,
                env=env,
            )
            runtimes.extend(b_impl.status())
        compute_dir = eff_data_dir / compute_cfg.compute_subdir
        queued = tuple(
            b.bundle_id
            for _p, b in list_queued_bundles(compute_dir, compute_cfg=compute_cfg)
            if b.sync_state == "pending"
        )
        summary = ComputeStatusSummary(
            checked_at_utc=utc_now_iso(),
            runtimes=tuple(runtimes),
            queued_bundles=queued,
        )
    except SamavError as exc:
        _console.print(f"[red]ERROR:[/red] {exc}")
        raise typer.Exit(code=1) from None

    if output_format == "json":
        typer.echo(summary.model_dump_json(indent=2))
        return

    table = Table(title="Active Compute Runtimes")
    table.add_column("Backend", style="cyan")
    table.add_column("ID")
    table.add_column("Name")
    table.add_column("Status")
    table.add_column("Note")
    for rec in summary.runtimes:
        table.add_row(rec.backend, rec.runtime_id, rec.name, rec.status, rec.note or "-")
    if not summary.runtimes:
        table.add_row("-", "-", "No active remote runtimes", "IDLE", "-")
    _console.print(table)
    _console.print(f"Pending local bundles: {len(summary.queued_bundles)}")


@compute_app.command("down")
def compute_down_cmd(
    backend: Annotated[
        Literal["colab", "aws_spot", "all"],
        typer.Option("--backend", help="Backend to tear down: colab, aws_spot, or all."),
    ] = "all",
    session: Annotated[
        str | None,
        typer.Option("--session", help="Specific Colab session ID or SkyPilot job/cluster name."),
    ] = None,
    all_jobs: Annotated[
        bool,
        typer.Option("--all", help="Terminate all active runtimes across selected backend(s)."),
    ] = False,
    env: Annotated[
        SamavEnv,
        typer.Option("--env", help="Target AWS environment for aws_spot."),
    ] = "dev",
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Print teardown commands without executing."),
    ] = False,
    config_dir: Annotated[
        Path | None,
        typer.Option("--config-dir", help="Override Hydra configs directory."),
    ] = None,
    output_format: Annotated[
        Literal["text", "json"],
        typer.Option("--format", help="Output format: text or json."),
    ] = "text",
) -> None:
    """Emergency teardown for active Colab runtimes and SkyPilot jobs/clusters/controller."""
    try:
        cfg, _compute_cfg = _load_compute_config(config_dir=config_dir)
        repo_root = _resolve_repo_root()
        targets: tuple[ComputeBackendName, ...] = (
            ("colab", "aws_spot") if backend == "all" else (backend,)
        )
        results: list[TeardownResult] = []
        for target in targets:
            prof = resolve_compute_profile(cfg, backend=target)
            b_impl = get_compute_backend(cfg, profile=prof, repo_root=repo_root, env=env)
            results.append(b_impl.down(all_jobs=all_jobs, session_id=session, dry_run=dry_run))
    except SamavError as exc:
        _console.print(f"[red]ERROR:[/red] {exc}")
        raise typer.Exit(code=1) from None

    if output_format == "json":
        typer.echo(json.dumps([r.model_dump(mode="json") for r in results], indent=2))
        return

    for res in results:
        _console.print(f"[{res.backend}] {res.detail}")
        for warn in res.warnings:
            _console.print(f"[yellow]WARN ({res.backend}):[/yellow] {warn}")

    if not dry_run and any(r.warnings or r.remaining_ids for r in results):
        raise typer.Exit(code=1)


def _render_notebook_export(res: ColabNotebookExportResult) -> None:
    mode = "DRY RUN" if res.dry_run else "EXPORTED"
    _console.print(
        f"Notebook Export [{mode}] | job_id={res.job_id} gpu={res.gpu_type} "
        f"output_mode={res.output_mode} embedded={res.source_embedded} "
        f"auto_disconnect={res.auto_disconnect}"
    )
    _console.print(f"  Notebook:  {res.notebook_path}")
    if res.bootstrap_path is not None:
        _console.print(f"  Bootstrap: {res.bootstrap_path}")
    _console.print(f"  Archive:   {res.archive_path}")
    _console.print(f"  Manifest:  {res.manifest_path}")
    if res.uploaded_via_rclone and res.rclone_remote is not None:
        _console.print(f"  rclone:   uploaded to {res.rclone_remote} ({res.gdrive_remote_dir})")
    elif res.copied_to_gdrive and res.gdrive_mount_dir is not None:
        _console.print(f"  Drive:    {res.gdrive_mount_dir} (copied)")
    elif res.output_mode == "drive":
        _console.print(f"  Drive:    {res.gdrive_remote_dir} (Colab-account Drive output)")
    if res.rclone_hint and not res.uploaded_via_rclone:
        _console.print(f"  rclone:   {' '.join(res.rclone_hint)}", markup=False)
    for warn in res.warnings:
        _console.print(f"[yellow]WARN:[/yellow] {warn}")
    if not res.dry_run:
        if res.uploaded_via_rclone and res.rclone_remote is not None:
            _console.print(
                f"Next: open {res.notebook_path.name} from Google Drive on colab.google.com, "
                f"select {res.gpu_type} GPU, and Run All.\nThen pull & import automatically:\n"
                f"  uv run samav compute import-bundle --job-id {res.job_id} "
                f"--rclone-remote {res.rclone_remote}"
            )
        else:
            _console.print(
                f"Next: on colab.google.com (under your Colab account), upload "
                f"{res.notebook_path.name}, select {res.gpu_type} GPU, and Run All.\n"
                f"Then import the downloaded samav_out.tar.gz:\n"
                f"  uv run samav compute import-bundle <path-to-samav_out.tar.gz> "
                f"--manifest {res.manifest_path}"
            )


@compute_app.command("export-notebook")
def compute_export_notebook_cmd(
    name: Annotated[
        str,
        typer.Option("--name", help="Safe job identifier."),
    ],
    cmd: Annotated[
        str,
        typer.Option("--cmd", help="Allowlisted command string to run inside Colab Web."),
    ],
    gpu: Annotated[
        GpuType | None,
        typer.Option("--gpu", help="Requested Colab GPU type (T4, L4, A100)."),
    ] = None,
    profile: Annotated[
        str | None,
        typer.Option("--profile", help="Hydra compute profile name (defaults to colab_gpu)."),
    ] = None,
    output_path: Annotated[
        list[str] | None,
        typer.Option("--output-path", help="Relative data/ path to retrieve (repeatable)."),
    ] = None,
    dvc_target: Annotated[
        list[str] | None,
        typer.Option("--dvc-target", help="DVC target to push during import sync (repeatable)."),
    ] = None,
    mount_gdrive_ro: Annotated[
        bool,
        typer.Option(
            "--mount-gdrive-ro",
            help="Stage compute.gdrive_cache_dir read-only to /tmp/samav_cache_ro.",
        ),
    ] = False,
    out_dir: Annotated[
        Path | None,
        typer.Option("--out-dir", help="Local directory for exported bundle folder."),
    ] = None,
    gdrive_jobs_dir: Annotated[
        str | None,
        typer.Option("--gdrive-jobs-dir", help="Remote MyDrive jobs folder."),
    ] = None,
    gdrive_root: Annotated[
        Path | None,
        typer.Option("--gdrive-root", help="Override local Google Drive 'My Drive' mount path."),
    ] = None,
    sync_mode: Annotated[
        NotebookSyncMode | None,
        typer.Option("--sync-mode", help="Transport: none, rclone, auto, or mount."),
    ] = None,
    rclone_remote: Annotated[
        str | None,
        typer.Option(
            "--rclone-remote",
            help="rclone remote for Colab account (e.g. colab_gdrive:); implies rclone sync.",
        ),
    ] = None,
    output_mode: Annotated[
        NotebookOutputMode | None,
        typer.Option(
            "--output-mode",
            help="Output mode: download (browser) or drive (auto-selected for rclone).",
        ),
    ] = None,
    embed_source: Annotated[
        bool | None,
        typer.Option(
            "--embed-source/--no-embed-source",
            help="Embed source+bootstrap in .ipynb (defaults to off for rclone, on otherwise).",
        ),
    ] = None,
    no_auto_disconnect: Annotated[
        bool,
        typer.Option("--no-auto-disconnect", help="Keep Colab Web runtime alive after job exit."),
    ] = False,
    skip_cloud: Annotated[
        bool,
        typer.Option("--skip-cloud", help="Mark job spec to skip cloud sync."),
    ] = False,
    skip_dvc: Annotated[
        bool,
        typer.Option("--skip-dvc", help="Skip DVC push during import sync."),
    ] = False,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Validate and print export plan without writing files."),
    ] = False,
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
    output_format: Annotated[
        Literal["text", "json"],
        typer.Option("--format", help="Output format: text or json."),
    ] = "text",
) -> None:
    """Export a secret-free tarball and 1-cell Colab Web runner notebook (no colab CLI needed)."""
    selected_profile = profile or "colab_gpu"
    try:
        cfg, _compute_cfg = _load_compute_config(
            config_dir=config_dir,
            profile=selected_profile,
            overrides=override,
        )
        if data_dir is not None:
            cfg = cfg.model_copy(
                update={"paths": cfg.paths.model_copy(update={"data_dir": data_dir.resolve()})}
            )
        resolved_profile = resolve_compute_profile(cfg, backend="colab", gpu_type=gpu)
        if mount_gdrive_ro:
            resolved_profile = resolved_profile.model_copy(update={"mount_gdrive_ro": True})
        spec = ComputeJobSpec(
            job_name=name,
            command=cmd,
            profile=resolved_profile,
            env="dev",
            output_rel_paths=tuple(output_path or ()),
            dvc_targets=tuple(dvc_target or ()),
            skip_cloud=resolve_skip_cloud(skip_cloud),
            skip_dvc=skip_dvc,
        )
        eff_sync_mode: NotebookSyncMode = (
            sync_mode if sync_mode is not None else ("rclone" if rclone_remote else "none")
        )
        eff_output_mode: NotebookOutputMode = (
            output_mode
            if output_mode is not None
            else ("drive" if eff_sync_mode == "rclone" else "download")
        )
        eff_embed_source: bool = (
            embed_source if embed_source is not None else (eff_sync_mode != "rclone")
        )
        res = export_colab_notebook(
            spec,
            config=cfg,
            repo_root=_resolve_repo_root(),
            out_dir=out_dir,
            gdrive_jobs_dir=gdrive_jobs_dir,
            gdrive_root=gdrive_root,
            sync_mode=eff_sync_mode,
            rclone_remote=rclone_remote,
            output_mode=eff_output_mode,
            embed_source=eff_embed_source,
            auto_disconnect=not no_auto_disconnect,
            dry_run=dry_run,
        )
    except (SamavError, ValueError) as exc:
        _console.print(f"[red]ERROR:[/red] {exc}")
        raise typer.Exit(code=1) from None

    if output_format == "json":
        typer.echo(res.model_dump_json(indent=2))
        return
    _render_notebook_export(res)


@compute_app.command("import-bundle")
def compute_import_bundle_cmd(
    bundle_tar: Annotated[
        Path | None,
        typer.Argument(help="Path to samav_out.tar.gz downloaded from Google Drive."),
    ] = None,
    job_id: Annotated[
        str | None,
        typer.Option("--job-id", help="Resolve samav_out.tar.gz from mounted Google Drive."),
    ] = None,
    manifest: Annotated[
        Path | None,
        typer.Option("--manifest", help="Optional explicit export_manifest.json path."),
    ] = None,
    gdrive_jobs_dir: Annotated[
        str | None,
        typer.Option("--gdrive-jobs-dir", help="Remote MyDrive jobs folder for --job-id."),
    ] = None,
    gdrive_root: Annotated[
        Path | None,
        typer.Option("--gdrive-root", help="Override local Google Drive 'My Drive' mount path."),
    ] = None,
    rclone_remote: Annotated[
        str | None,
        typer.Option(
            "--rclone-remote",
            help="Download samav_out.tar.gz for --job-id via rclone remote (e.g. colab_gdrive:).",
        ),
    ] = None,
    confirm_stopped: Annotated[
        bool,
        typer.Option(
            "--confirm-stopped",
            help="Attest the Colab Web runtime is disconnected (for smoke report finalization).",
        ),
    ] = False,
    skip_cloud: Annotated[
        bool,
        typer.Option("--skip-cloud", help="Extract outputs locally without MLflow/DVC replay."),
    ] = False,
    skip_dvc: Annotated[
        bool,
        typer.Option("--skip-dvc", help="Skip DVC push during replay."),
    ] = False,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Validate tarball and list members without extracting."),
    ] = False,
    data_dir: Annotated[
        Path | None,
        typer.Option("--data-dir", help="Override base data directory."),
    ] = None,
    config_dir: Annotated[
        Path | None,
        typer.Option("--config-dir", help="Override Hydra configs directory."),
    ] = None,
    output_format: Annotated[
        Literal["text", "json"],
        typer.Option("--format", help="Output format: text or json."),
    ] = "text",
) -> None:
    """Validate, extract, and replay a Colab Web output tarball (samav_out.tar.gz)."""
    try:
        cfg, compute_cfg = _load_compute_config(config_dir=config_dir)
        eff_data_dir = (data_dir if data_dir is not None else cfg.paths.data_dir).resolve()
        exports_dir = eff_data_dir / compute_cfg.compute_subdir / "exports"
        if job_id is not None:
            resolved_job_id: str | None = resolve_full_job_id(
                job_id,
                exports_dir=exports_dir,
                gdrive_jobs_dir=gdrive_jobs_dir or compute_cfg.gdrive_jobs_dir,
                gdrive_root=gdrive_root,
            )
        elif bundle_tar is None:
            resolved_job_id = resolve_latest_job_id(exports_dir)
            if output_format == "text":
                _console.print(f"Auto-selected latest job: {resolved_job_id}")
        else:
            resolved_job_id = None
        if bundle_tar is None and resolved_job_id is not None and rclone_remote is not None:
            with tempfile.TemporaryDirectory(prefix="samav_rclone_imp_") as tmp_str:
                pulled_tar, rclone_cmd = pull_colab_bundle_via_rclone(
                    job_id=resolved_job_id,
                    rclone_remote=rclone_remote,
                    gdrive_jobs_dir=gdrive_jobs_dir or compute_cfg.gdrive_jobs_dir,
                    dest_dir=Path(tmp_str),
                    dry_run=dry_run,
                )
                if dry_run:
                    _console.print(f"Dry-run rclone pull: {' '.join(rclone_cmd)}", markup=False)
                    return
                eff_manifest = manifest
                if (
                    eff_manifest is None
                    and not (Path(tmp_str) / EXPORT_MANIFEST_FILENAME).is_file()
                ):
                    cand = (
                        eff_data_dir
                        / compute_cfg.compute_subdir
                        / "exports"
                        / resolved_job_id
                        / EXPORT_MANIFEST_FILENAME
                    )
                    if cand.is_file():
                        eff_manifest = cand
                res = import_colab_bundle(
                    pulled_tar,
                    config=cfg,
                    repo_root=_resolve_repo_root(),
                    data_dir=eff_data_dir,
                    manifest_path=eff_manifest,
                    confirm_stopped=confirm_stopped,
                    skip_cloud=skip_cloud,
                    skip_dvc=skip_dvc,
                    dry_run=False,
                )
        else:
            resolved_tar = resolve_job_bundle_tar(
                bundle_tar=bundle_tar,
                job_id=resolved_job_id,
                gdrive_jobs_dir=gdrive_jobs_dir or compute_cfg.gdrive_jobs_dir,
                gdrive_root=gdrive_root,
            )
            eff_manifest = manifest
            if eff_manifest is None and bundle_tar is not None and resolved_job_id is not None:
                cand = (
                    eff_data_dir
                    / compute_cfg.compute_subdir
                    / "exports"
                    / resolved_job_id
                    / EXPORT_MANIFEST_FILENAME
                )
                if cand.is_file():
                    eff_manifest = cand
            res = import_colab_bundle(
                resolved_tar,
                config=cfg,
                repo_root=_resolve_repo_root(),
                data_dir=eff_data_dir,
                manifest_path=eff_manifest,
                confirm_stopped=confirm_stopped,
                skip_cloud=skip_cloud,
                skip_dvc=skip_dvc,
                dry_run=dry_run,
            )
    except (SamavError, ValueError) as exc:
        _console.print(f"[red]ERROR:[/red] {exc}")
        raise typer.Exit(code=1) from None

    if output_format == "json":
        typer.echo(res.model_dump_json(indent=2))
    else:
        mode = "DRY RUN" if res.dry_run else ("OK" if res.exit_code == 0 else "FAIL")
        _console.print(
            f"Import [{mode}] | job_id={res.job_id or '-'} bundle_id={res.bundle_id or '-'} "
            f"files={len(res.extracted_rel_paths)} mlflow_run={res.mlflow_run_id or '-'}"
        )
        if res.dry_run:
            for rel in res.extracted_rel_paths:
                _console.print(f"  {rel}")
        for warn in res.warnings:
            _console.print(f"[yellow]WARN:[/yellow] {warn}")

    if res.exit_code != 0:
        raise typer.Exit(code=res.exit_code)
