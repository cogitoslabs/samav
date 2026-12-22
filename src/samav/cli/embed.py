"""Unified Typer + Rich CLI subcommands for `samav embed ...`."""

import json
import re
from pathlib import Path
from typing import Annotated, Final, Literal

import typer
from rich.console import Console
from rich.table import Table

from samav.compute.base import ComputeJobSpec, ComputeSubmitResult
from samav.compute.router import get_compute_backend, resolve_compute_profile
from samav.config.loader import (
    ConfigLoadRequest,
    load_config,
    resolve_default_config_dir,
    resolve_skip_cloud,
)
from samav.config.schema import (
    SAFE_IDENTIFIER_PATTERN,
    ComputeBackendName,
    DatasetConfig,
    EmbeddingsConfig,
    EncoderName,
    SamavConfig,
)
from samav.embeddings._adapter_utils import validate_hf_token_if_required
from samav.embeddings.base import (
    BASELINE_EMBEDDINGS_FILENAME,
    EMBEDDING_AUDIT_FILENAME,
    WINDOW_EMBEDDINGS_FILENAME,
    EmbeddingAuditReport,
    EmbeddingVerificationResult,
)
from samav.embeddings.eeg_pipeline import (
    EegEmbeddingRequest,
    resolve_embeddings_dir,
    resolve_processed_dir,
    run_eeg_embedding_pipeline,
)
from samav.embeddings.verifier import verify_eeg_embeddings
from samav.errors import EmbeddingError, SamavError

embed_app = typer.Typer(
    help="Frozen EEG foundation model embedding extraction and verification.",
    no_args_is_help=True,
)
_console = Console()
_SAFE_ID_RE: Final[re.Pattern[str]] = re.compile(SAFE_IDENTIFIER_PATTERN)
_DVC_REGISTERED_ENCODERS: Final[frozenset[str]] = frozenset({"luna", "reve"})


def _resolve_repo_root() -> Path:
    cwd = Path.cwd().resolve()
    if (cwd / "pyproject.toml").is_file() and (cwd / "src" / "samav").is_dir():
        return cwd
    return Path(__file__).resolve().parents[3]


def _load_embed_config(
    *,
    dataset: str,
    encoder: EncoderName,
    config_dir: Path | None,
    overrides: list[str] | None,
) -> tuple[SamavConfig, DatasetConfig, EmbeddingsConfig]:
    if not _SAFE_ID_RE.fullmatch(dataset):
        msg = f"Invalid dataset name {dataset!r}"
        raise EmbeddingError(msg)
    resolved_dir = config_dir if config_dir is not None else resolve_default_config_dir()
    ov_list = [f"dataset={dataset}", f"embeddings=eeg_{encoder}", *(overrides or ())]
    cfg = load_config(ConfigLoadRequest(config_dir=resolved_dir, overrides=tuple(ov_list)))
    if cfg.dataset is None:
        msg = "SamavConfig.dataset is required"
        raise EmbeddingError(msg)
    if cfg.embeddings is None:
        msg = "SamavConfig.embeddings is required"
        raise EmbeddingError(msg)
    return cfg, cfg.dataset, cfg.embeddings


def _render_audit_table(report: EmbeddingAuditReport, *, title: str) -> None:
    status_style = "bold green" if report.passed else "bold red"
    table = Table(title=title)
    table.add_column("Check", style="cyan")
    table.add_column("Value")
    table.add_row(
        "Status",
        f"[{status_style}]{'PASS' if report.passed else 'FAIL'}[/{status_style}]",
    )
    table.add_row("Dataset / Modality", f"{report.dataset} / {report.modality}")
    table.add_row("Mode", "synthetic" if report.is_synthetic else "real")
    rev_short = report.checkpoint_revision[:7] if report.checkpoint_revision else "-"
    table.add_row("Encoder / Rev", f"{report.encoder_name} ({rev_short})")
    table.add_row(
        "Dim / Sample Rate", f"D={report.embedding_dim} @ {report.target_sample_rate_hz} Hz"
    )
    table.add_row(
        "Subjects (comp/skip)",
        f"{report.actual_subjects} ({report.computed_subjects}/{report.skipped_subjects})",
    )
    table.add_row("Windows", f"{report.actual_windows}/{report.expected_windows}")
    table.add_row("Baselines", f"{report.actual_baselines}/{report.expected_baselines}")
    table.add_row(
        "NaN / Inf (W / B)", f"{report.window_nan_inf_count} / {report.baseline_nan_inf_count}"
    )
    table.add_row(
        "Median Dim Std (W / B)",
        f"{report.window_median_dim_std:.4e} / {report.baseline_median_dim_std:.4e}",
    )
    table.add_row("Collapsed Subjects", str(report.constant_subject_count))
    table.add_row(
        "L2 Norm Mean (W / B)",
        f"{report.window_l2_norm_mean:.4f} / {report.baseline_l2_norm_mean:.4f}",
    )
    table.add_row(
        "Base-Win Cosine / Ratio",
        f"{report.baseline_window_centroid_cosine_mean:.4f} / "
        f"{report.baseline_window_norm_ratio_mean:.4f}",
    )
    hw = report.hardware_telemetry
    table.add_row("Backend / Device / AMP", f"{report.backend} / {hw.device} / {hw.amp_dtype}")
    table.add_row(
        "Elapsed / Throughput", f"{report.elapsed_sec:.2f}s / {report.windows_per_sec:.1f} win/s"
    )
    table.add_row("DVC / MLflow", f"{report.dvc_status} / {report.mlflow_run_id or '-'}")
    _console.print(table)
    for warn in report.warnings:
        _console.print(f"[yellow]WARN:[/yellow] {warn}")
    for err in report.errors:
        _console.print(f"[red]ERROR:[/red] {err}")


def _render_submit_table(result: ComputeSubmitResult) -> None:
    status_style = "bold green" if result.exit_code == 0 else "bold red"
    table = Table(title=f"EEG Embedding Remote Job ({result.backend})")
    table.add_column("Field", style="cyan")
    table.add_column("Value")
    table.add_row("Job Name", result.job_name)
    table.add_row("Backend / Profile", f"{result.backend} / {result.profile_name}")
    table.add_row("Dry Run", str(result.dry_run))
    table.add_row("Exit Code", f"[{status_style}]{result.exit_code}[/{status_style}]")
    table.add_row("Auto Stopped", str(result.auto_stopped))
    table.add_row("MLflow Run ID", result.mlflow_run_id or "-")
    _console.print(table)
    if result.dry_run and result.rendered_spec:
        _console.print(result.rendered_spec)
    for warn in result.warnings:
        _console.print(f"[yellow]WARN:[/yellow] {warn}")


def build_remote_eeg_job_spec(
    *,
    cfg: SamavConfig,
    dataset_cfg: DatasetConfig,
    emb_cfg: EmbeddingsConfig,
    backend: ComputeBackendName,
    synthetic: bool,
    force: bool,
    skip_cloud: bool,
    skip_dvc: bool,
) -> ComputeJobSpec:
    """Build a bounded, shard-free ComputeJobSpec for Colab Pro or AWS Spot execution."""
    if emb_cfg.requires_hf_token and backend == "colab":
        msg = (
            f"Encoder {emb_cfg.encoder_name!r} has requires_hf_token=True, which is not yet "
            "supported via remote env passthrough on Colab Pro. Use --backend aws_spot "
            "(passes --env HF_TOKEN in-memory) or --backend local."
        )
        raise EmbeddingError(msg)

    profile = resolve_compute_profile(cfg, backend=backend)
    if backend == "colab" and not synthetic:
        if profile.gdrive_cache_dir is None:
            msg = (
                "Colab non-synthetic EEG extraction requires compute.gdrive_cache_dir "
                "(e.g. -o compute.gdrive_cache_dir=/content/drive/MyDrive/samav_cache)"
            )
            raise EmbeddingError(msg)
        profile = profile.model_copy(update={"mount_gdrive_ro": True})

    base_subdir = emb_cfg.synthetic_embeddings_subdir if synthetic else emb_cfg.embeddings_subdir
    rel_root = f"{base_subdir}/{dataset_cfg.name}/{emb_cfg.modality}/{emb_cfg.encoder_name}"
    # Strictly exclude intermediate shards/ from remote download tarballs.
    output_rel_paths = (
        f"{rel_root}/{WINDOW_EMBEDDINGS_FILENAME}",
        f"{rel_root}/{BASELINE_EMBEDDINGS_FILENAME}",
        f"{rel_root}/{EMBEDDING_AUDIT_FILENAME}",
    )

    dvc_targets: tuple[str, ...] = ()
    if not synthetic and not skip_dvc and emb_cfg.encoder_name in _DVC_REGISTERED_ENCODERS:
        dvc_targets = (f"data/embeddings/{dataset_cfg.name}/eeg/{emb_cfg.encoder_name}",)

    dvc_pull_targets: tuple[str, ...] = ()
    if backend == "aws_spot" and not synthetic:
        dvc_pull_targets = (f"data/processed/{dataset_cfg.name}",)

    cmd_parts = [
        "uv run --frozen --extra gpu samav embed eeg",
        dataset_cfg.name,
        "--encoder",
        emb_cfg.encoder_name,
        "--backend local --skip-cloud --skip-dvc --emit-bundle",
    ]
    if dvc_targets:
        cmd_parts.extend(["--bundle-dvc-target", dvc_targets[0]])
    if synthetic:
        cmd_parts.append("--synthetic")
    if force:
        cmd_parts.append("--force")

    passthrough_env: tuple[str, ...] = ("HF_TOKEN",) if emb_cfg.requires_hf_token else ()
    env_name = cfg.tracking.env if cfg.tracking is not None else "dev"
    return ComputeJobSpec(
        job_name=f"embed-eeg-{dataset_cfg.name}-{emb_cfg.encoder_name}",
        command=" ".join(cmd_parts),
        profile=profile,
        env=env_name,
        output_rel_paths=output_rel_paths,
        dvc_targets=dvc_targets,
        dvc_pull_targets=dvc_pull_targets,
        passthrough_env_vars=passthrough_env,
        skip_cloud=skip_cloud,
        skip_dvc=skip_dvc,
    )


@embed_app.command("eeg")
def embed_eeg_cmd(
    dataset: Annotated[str, typer.Argument(help="Dataset name (e.g. deap).")],
    encoder: Annotated[
        EncoderName,
        typer.Option("--encoder", help="EEG encoder: luna, reve, or mock."),
    ] = "luna",
    backend: Annotated[
        ComputeBackendName,
        typer.Option("--backend", help="Compute backend: local, colab, or aws_spot."),
    ] = "local",
    synthetic: Annotated[
        bool,
        typer.Option("--synthetic", help="Use isolated synthetic processed/embeddings paths."),
    ] = False,
    force: Annotated[
        bool,
        typer.Option("--force", help="Ignore existing subject shards and recompute all."),
    ] = False,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Render job spec or validate local inputs without writing."),
    ] = False,
    skip_cloud: Annotated[
        bool,
        typer.Option("--skip-cloud", help="Skip MLflow logging and cloud replay."),
    ] = False,
    skip_dvc: Annotated[
        bool,
        typer.Option("--skip-dvc", help="Skip DVC status checks and remote DVC targets."),
    ] = False,
    strict_full: Annotated[
        bool,
        typer.Option("--strict-full", help="Require full dataset subject/window/baseline counts."),
    ] = False,
    emit_bundle: Annotated[
        bool,
        typer.Option("--emit-bundle", help="Write RunBundle JSON for remote post-flight sync."),
    ] = False,
    bundle_dvc_target: Annotated[
        list[str] | None,
        typer.Option("--bundle-dvc-target", help="DVC target to record inside emitted RunBundle."),
    ] = None,
    data_dir: Annotated[
        Path | None,
        typer.Option("--data-dir", help="Override SAMAV data directory."),
    ] = None,
    processed_dir: Annotated[
        Path | None,
        typer.Option("--processed-dir", help="Override canonical processed dataset directory."),
    ] = None,
    embeddings_dir: Annotated[
        Path | None,
        typer.Option("--embeddings-dir", help="Override embeddings output directory."),
    ] = None,
    config_dir: Annotated[
        Path | None,
        typer.Option("--config-dir", help="Override Hydra configs directory."),
    ] = None,
    override: Annotated[
        list[str] | None,
        typer.Option("-o", "--override", help="Additional Hydra KEY=VAL override."),
    ] = None,
) -> None:
    """Extract and cache frozen EEG foundation embeddings for windows and pre-trial baselines."""
    try:
        cfg, dataset_cfg, emb_cfg = _load_embed_config(
            dataset=dataset,
            encoder=encoder,
            config_dir=config_dir,
            overrides=override,
        )
        validate_hf_token_if_required(emb_cfg)
        effective_skip_cloud = resolve_skip_cloud(skip_cloud)
        repo_root = _resolve_repo_root()
        eff_data_dir = (data_dir if data_dir is not None else cfg.paths.data_dir).resolve()

        if backend in {"colab", "aws_spot"}:
            spec = build_remote_eeg_job_spec(
                cfg=cfg,
                dataset_cfg=dataset_cfg,
                emb_cfg=emb_cfg,
                backend=backend,
                synthetic=synthetic,
                force=force,
                skip_cloud=effective_skip_cloud,
                skip_dvc=skip_dvc,
            )
            runner = get_compute_backend(
                cfg,
                profile=spec.profile,
                repo_root=repo_root,
                data_dir=eff_data_dir,
            )
            result = runner.submit(spec, dry_run=dry_run)
            _render_submit_table(result)
            raise typer.Exit(code=result.exit_code)

        if dry_run:
            eff_proc = resolve_processed_dir(
                data_dir=eff_data_dir,
                dataset_cfg=dataset_cfg,
                synthetic=synthetic,
                override_dir=processed_dir,
            )
            eff_out = resolve_embeddings_dir(
                data_dir=eff_data_dir,
                dataset_cfg=dataset_cfg,
                embeddings_cfg=emb_cfg,
                synthetic=synthetic,
                override_dir=embeddings_dir,
            )
            table = Table(title="EEG Embedding Dry-Run Plan (local)")
            table.add_column("Field", style="cyan")
            table.add_column("Value")
            table.add_row("Dataset / Encoder", f"{dataset_cfg.name} / {emb_cfg.encoder_name}")
            table.add_row(
                "Repo / Revision",
                f"{emb_cfg.repo_id or '-'} / {emb_cfg.checkpoint_revision or '-'}",
            )
            table.add_row(
                "Dim / Target SR", f"D={emb_cfg.embedding_dim} @ {emb_cfg.target_sample_rate_hz} Hz"
            )
            table.add_row("Processed Dir", str(eff_proc))
            table.add_row("Manifest Exists", str((eff_proc / "manifest.parquet").is_file()))
            table.add_row("Output Dir", str(eff_out))
            table.add_row("Synthetic / Force", f"{synthetic} / {force}")
            _console.print(table)
            raise typer.Exit(code=0)

        report = run_eeg_embedding_pipeline(
            EegEmbeddingRequest(
                config=cfg,
                synthetic=synthetic,
                force=force,
                skip_cloud=effective_skip_cloud,
                skip_dvc=skip_dvc,
                strict_full=strict_full,
                backend="local",
                data_dir=eff_data_dir,
                processed_dir=processed_dir,
                embeddings_dir=embeddings_dir,
                repo_root=repo_root,
                emit_run_bundle=emit_bundle,
                bundle_dvc_targets=tuple(bundle_dvc_target or ()),
            )
        )
        _render_audit_table(
            report, title=f"EEG Embedding Extraction ({dataset_cfg.name}/{encoder})"
        )
        raise typer.Exit(code=0 if report.passed else 1)
    except typer.Exit:
        raise
    except SamavError as exc:
        _console.print(f"[red]ERROR:[/red] {exc}")
        raise typer.Exit(code=1) from exc


@embed_app.command("verify")
def embed_verify_cmd(
    dataset: Annotated[str, typer.Argument(help="Dataset name (e.g. deap).")],
    modality: Annotated[
        Literal["eeg"],
        typer.Option("--modality", help="Signal modality (currently: eeg)."),
    ] = "eeg",
    encoder: Annotated[
        EncoderName,
        typer.Option("--encoder", help="EEG encoder: luna, reve, or mock."),
    ] = "luna",
    synthetic: Annotated[
        bool,
        typer.Option("--synthetic", help="Verify isolated synthetic embeddings directory."),
    ] = False,
    strict_full: Annotated[
        bool,
        typer.Option("--strict-full", help="Require full dataset subject/window/baseline counts."),
    ] = False,
    skip_dvc: Annotated[
        bool,
        typer.Option("--skip-dvc", help="Skip DVC status check."),
    ] = False,
    data_dir: Annotated[
        Path | None,
        typer.Option("--data-dir", help="Override SAMAV data directory."),
    ] = None,
    processed_dir: Annotated[
        Path | None,
        typer.Option("--processed-dir", help="Override canonical processed dataset directory."),
    ] = None,
    embeddings_dir: Annotated[
        Path | None,
        typer.Option("--embeddings-dir", help="Override embeddings directory."),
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
    """Read-only verification of cached EEG embeddings integrity, alignment, and collapse."""
    del modality
    try:
        cfg, dataset_cfg, emb_cfg = _load_embed_config(
            dataset=dataset,
            encoder=encoder,
            config_dir=config_dir,
            overrides=None,
        )
        eff_data_dir = (data_dir if data_dir is not None else cfg.paths.data_dir).resolve()
        eff_proc = resolve_processed_dir(
            data_dir=eff_data_dir,
            dataset_cfg=dataset_cfg,
            synthetic=synthetic,
            override_dir=processed_dir,
        )
        eff_emb = resolve_embeddings_dir(
            data_dir=eff_data_dir,
            dataset_cfg=dataset_cfg,
            embeddings_cfg=emb_cfg,
            synthetic=synthetic,
            override_dir=embeddings_dir,
        )
        result: EmbeddingVerificationResult = verify_eeg_embeddings(
            embeddings_dir=eff_emb,
            processed_dir=eff_proc,
            dataset_cfg=dataset_cfg,
            embeddings_cfg=emb_cfg,
            is_synthetic=synthetic,
            strict_full=strict_full,
            skip_dvc=skip_dvc,
        )
        if output_format == "json":
            _console.print_json(json.dumps(result.model_dump(mode="json")))
        elif result.audit_report is not None:
            _render_audit_table(
                result.audit_report,
                title=f"EEG Embedding Verification ({dataset_cfg.name}/{encoder})",
            )
        else:
            status_style = "bold green" if result.passed else "bold red"
            _console.print(
                f"[{status_style}]{'PASS' if result.passed else 'FAIL'}[/{status_style}]: "
                f"{result.embeddings_dir}"
            )
            for err in result.errors:
                _console.print(f"[red]ERROR:[/red] {err}")
        raise typer.Exit(code=0 if result.passed else 1)
    except typer.Exit:
        raise
    except SamavError as exc:
        if output_format == "json":
            _console.print_json(json.dumps({"passed": False, "errors": [str(exc)]}))
        else:
            _console.print(f"[red]ERROR:[/red] {exc}")
        raise typer.Exit(code=1) from exc
