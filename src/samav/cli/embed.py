"""Unified Typer + Rich CLI subcommands for `samav embed ...`."""

import json
import re
from pathlib import Path
from typing import Annotated, Final, Literal

import typer
from rich.console import Console
from rich.table import Table

from samav.compute.base import ComputeSubmitResult
from samav.compute.colab_notebook import (
    NotebookOutputMode,
    NotebookSyncMode,
    export_colab_notebook,
)
from samav.compute.router import get_compute_backend
from samav.config.loader import (
    ConfigLoadRequest,
    load_config,
    resolve_default_config_dir,
    resolve_skip_cloud,
)
from samav.config.schema import (
    MODALITY_ALLOWED_ENCODERS,
    SAFE_IDENTIFIER_PATTERN,
    ComputeBackendName,
    DatasetConfig,
    EmbeddingModality,
    EmbeddingsConfig,
    EncoderName,
    GpuType,
    SamavConfig,
    _validate_safe_rel_posix_path,
)
from samav.embeddings._adapter_utils import validate_hf_token_if_required
from samav.embeddings.base import (
    EmbeddingAuditReport,
    EmbeddingVerificationResult,
)
from samav.embeddings.eda_pipeline import (
    EdaEmbeddingRequest,
    run_eda_embedding_pipeline,
)
from samav.embeddings.eeg_pipeline import (
    EegEmbeddingRequest,
    resolve_embeddings_dir,
    resolve_processed_dir,
    run_eeg_embedding_pipeline,
)
from samav.embeddings.job_spec import (
    build_remote_eeg_job_spec as build_remote_eeg_job_spec,
)
from samav.embeddings.job_spec import build_remote_embedding_job_spec
from samav.embeddings.ppg_pipeline import (
    PpgEmbeddingRequest,
    run_ppg_embedding_pipeline,
)
from samav.embeddings.verifier import verify_embeddings
from samav.errors import EmbeddingError, SamavError

embed_app = typer.Typer(
    help="Frozen EEG, PPG & EDA foundation model embedding extraction and verification.",
    no_args_is_help=True,
)
_console = Console()
_SAFE_ID_RE: Final[re.Pattern[str]] = re.compile(SAFE_IDENTIFIER_PATTERN)
_DEFAULT_ENCODER_BY_MODALITY: Final[dict[EmbeddingModality, EncoderName]] = {
    "eeg": "luna",
    "ppg": "normwear2",
    "eda": "edamame",
}


def _resolve_repo_root() -> Path:
    cwd = Path.cwd().resolve()
    if (cwd / "pyproject.toml").is_file() and (cwd / "src" / "samav").is_dir():
        return cwd
    return Path(__file__).resolve().parents[3]


def _validate_modality_encoder(modality: EmbeddingModality, encoder: EncoderName) -> None:
    allowed = MODALITY_ALLOWED_ENCODERS[modality]
    if encoder not in allowed:
        msg = (
            f"Encoder {encoder!r} is not supported for modality {modality!r}; "
            f"choose one of: {', '.join(sorted(allowed))}"
        )
        raise EmbeddingError(msg)


def _load_embed_config(
    *,
    dataset: str,
    modality: EmbeddingModality,
    encoder: EncoderName,
    config_dir: Path | None,
    overrides: list[str] | None,
    backend: ComputeBackendName | None = None,
    gpu: GpuType | None = None,
) -> tuple[SamavConfig, DatasetConfig, EmbeddingsConfig]:
    if not _SAFE_ID_RE.fullmatch(dataset):
        msg = f"Invalid dataset name {dataset!r}"
        raise EmbeddingError(msg)
    _validate_modality_encoder(modality, encoder)
    resolved_dir = config_dir if config_dir is not None else resolve_default_config_dir()
    extra_overrides = list(overrides or ())
    if not any(ov.startswith("compute=") for ov in extra_overrides):
        if backend == "aws_spot":
            default_compute = "heavy_gpu" if gpu == "L40S" else "spot_gpu"
            extra_overrides.insert(0, f"compute={default_compute}")
        elif backend == "colab":
            extra_overrides.insert(0, "compute=colab_gpu")
    ov_list = [f"dataset={dataset}", f"embeddings={modality}_{encoder}", *extra_overrides]
    cfg = load_config(ConfigLoadRequest(config_dir=resolved_dir, overrides=tuple(ov_list)))
    if cfg.dataset is None:
        msg = "SamavConfig.dataset is required"
        raise EmbeddingError(msg)
    if cfg.embeddings is None:
        msg = "SamavConfig.embeddings is required"
        raise EmbeddingError(msg)
    if cfg.embeddings.modality != modality:
        msg = (
            f"Loaded embeddings config modality {cfg.embeddings.modality!r} does not match "
            f"command modality {modality!r} (check -o embeddings=... overrides)"
        )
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
        "Flatlines (W / B)",
        f"{report.flatline_window_count} ({report.flatline_ratio:.1%}) / "
        f"{report.flatline_baseline_count} ({report.flatline_baseline_ratio:.1%})",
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


def _render_submit_table(result: ComputeSubmitResult, *, modality: EmbeddingModality) -> None:
    status_style = "bold green" if result.exit_code == 0 else "bold red"
    table = Table(title=f"{modality.upper()} Embedding Remote Job ({result.backend})")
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


def _validate_bundle_dvc_targets(raw_targets: list[str] | None) -> tuple[str, ...]:
    if not raw_targets:
        return ()
    validated: list[str] = []
    for raw in raw_targets:
        try:
            clean = _validate_safe_rel_posix_path(raw, field_name="bundle_dvc_target")
        except ValueError as exc:
            msg = f"Invalid --bundle-dvc-target: {exc}"
            raise EmbeddingError(msg) from exc
        if clean.startswith("-"):
            msg = f"Invalid --bundle-dvc-target entry starting with '-': {raw!r}"
            raise EmbeddingError(msg)
        validated.append(clean)
    return tuple(validated)


def _run_embed_command(
    *,
    modality: EmbeddingModality,
    dataset: str,
    encoder: EncoderName,
    backend: ComputeBackendName,
    gpu: GpuType | None,
    export_notebook: bool,
    out_dir: Path | None,
    gdrive_root: Path | None,
    sync_mode: NotebookSyncMode | None,
    rclone_remote: str | None,
    output_mode: NotebookOutputMode | None,
    embed_source: bool | None,
    no_auto_disconnect: bool,
    synthetic: bool,
    force: bool,
    dry_run: bool,
    skip_cloud: bool,
    skip_dvc: bool,
    strict_full: bool,
    emit_bundle: bool,
    bundle_dvc_target: list[str] | None,
    reported_backend: ComputeBackendName | None,
    reported_profile: str | None,
    data_dir: Path | None,
    processed_dir: Path | None,
    embeddings_dir: Path | None,
    config_dir: Path | None,
    override: list[str] | None,
    output_format: Literal["text", "json"] = "text",
) -> None:
    """Shared implementation for `samav embed {eeg,ppg,eda}`."""
    modality_label = modality.upper()
    try:
        cfg, dataset_cfg, emb_cfg = _load_embed_config(
            dataset=dataset,
            modality=modality,
            encoder=encoder,
            config_dir=config_dir,
            overrides=override,
            backend=backend,
            gpu=gpu,
        )
        validate_hf_token_if_required(emb_cfg)
        effective_skip_cloud = resolve_skip_cloud(skip_cloud)
        repo_root = _resolve_repo_root()
        eff_data_dir = (data_dir if data_dir is not None else cfg.paths.data_dir).resolve()

        if export_notebook and backend != "colab":
            msg = "--export-notebook requires --backend colab"
            raise EmbeddingError(msg)

        if backend in {"colab", "aws_spot"}:
            spec = build_remote_embedding_job_spec(
                cfg=cfg,
                dataset_cfg=dataset_cfg,
                emb_cfg=emb_cfg,
                backend=backend,
                gpu_type=gpu,
                synthetic=synthetic,
                force=force,
                skip_cloud=effective_skip_cloud,
                skip_dvc=skip_dvc,
            )
            if export_notebook:
                eff_cfg = cfg.model_copy(
                    update={"paths": cfg.paths.model_copy(update={"data_dir": eff_data_dir})}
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
                nb_res = export_colab_notebook(
                    spec,
                    config=eff_cfg,
                    repo_root=repo_root,
                    out_dir=out_dir,
                    gdrive_root=gdrive_root,
                    sync_mode=eff_sync_mode,
                    rclone_remote=rclone_remote,
                    output_mode=eff_output_mode,
                    embed_source=eff_embed_source,
                    auto_disconnect=not no_auto_disconnect,
                    dry_run=dry_run,
                )
                mode = "DRY RUN" if nb_res.dry_run else "EXPORTED"
                if output_format == "json":
                    _console.print_json(json.dumps(nb_res.model_dump(mode="json")))
                    raise typer.Exit(code=0)
                _console.print(
                    f"Notebook Export [{mode}] | job_id={nb_res.job_id} gpu={nb_res.gpu_type} "
                    f"output_mode={nb_res.output_mode} embedded={nb_res.source_embedded} "
                    f"auto_disconnect={nb_res.auto_disconnect}"
                )
                _console.print(f"  Notebook:  {nb_res.notebook_path}")
                if nb_res.bootstrap_path is not None:
                    _console.print(f"  Bootstrap: {nb_res.bootstrap_path}")
                _console.print(f"  Archive:   {nb_res.archive_path}")
                _console.print(f"  Manifest:  {nb_res.manifest_path}")
                if nb_res.synced_cache_rel_paths:
                    _console.print(f"  Cache:    {', '.join(nb_res.synced_cache_rel_paths)}")
                if nb_res.uploaded_via_rclone and nb_res.rclone_remote is not None:
                    _console.print(
                        f"  rclone:   uploaded to {nb_res.rclone_remote} "
                        f"({nb_res.gdrive_remote_dir})"
                    )
                elif nb_res.copied_to_gdrive and nb_res.gdrive_mount_dir is not None:
                    _console.print(f"  Drive:    {nb_res.gdrive_mount_dir} (copied)")
                elif nb_res.output_mode == "drive":
                    _console.print(
                        f"  Drive:    {nb_res.gdrive_remote_dir} (Colab-account Drive output)"
                    )
                if nb_res.rclone_hint and not nb_res.uploaded_via_rclone:
                    _console.print(f"  rclone:   {' '.join(nb_res.rclone_hint)}", markup=False)
                for warn in nb_res.warnings:
                    _console.print(f"[yellow]WARN:[/yellow] {warn}")
                if not nb_res.dry_run:
                    if nb_res.uploaded_via_rclone and nb_res.rclone_remote is not None:
                        _console.print(
                            f"Next: open {nb_res.notebook_path.name} from Google Drive on "
                            f"colab.google.com, select {nb_res.gpu_type} GPU, and Run All.\n"
                            f"Then pull & import automatically:\n"
                            f"  uv run samav compute import-bundle --job-id {nb_res.job_id} "
                            f"--rclone-remote {nb_res.rclone_remote}"
                        )
                    else:
                        _console.print(
                            f"Next: on colab.google.com (under your Colab account), upload "
                            f"{nb_res.notebook_path.name}, select {nb_res.gpu_type} GPU, "
                            f"and Run All.\nThen import the downloaded samav_out.tar.gz:\n"
                            f"  uv run samav compute import-bundle <path-to-samav_out.tar.gz> "
                            f"--manifest {nb_res.manifest_path}"
                        )
                raise typer.Exit(code=0)
            runner = get_compute_backend(
                cfg,
                profile=spec.profile,
                repo_root=repo_root,
                data_dir=eff_data_dir,
            )
            result = runner.submit(spec, dry_run=dry_run)
            if output_format == "json":
                _console.print_json(json.dumps(result.model_dump(mode="json")))
            else:
                _render_submit_table(result, modality=modality)
            raise typer.Exit(code=result.exit_code)

        if reported_profile is not None and not _SAFE_ID_RE.fullmatch(reported_profile):
            msg = f"Invalid --reported-profile value {reported_profile!r}"
            raise EmbeddingError(msg)
        validated_dvc_targets = _validate_bundle_dvc_targets(bundle_dvc_target)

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
            manifest_exists = (eff_proc / "manifest.parquet").is_file()
            is_symlink_out = eff_out.is_symlink()
            if output_format == "json":
                if is_symlink_out:
                    msg = f"Refusing symlink embeddings directory: {eff_out}"
                    raise EmbeddingError(msg)
                if not manifest_exists:
                    msg = f"Canonical manifest.parquet not found: {eff_proc / 'manifest.parquet'}"
                    raise EmbeddingError(msg)
                plan_payload = {
                    "dry_run": True,
                    "backend": "local",
                    "modality": modality,
                    "dataset": dataset_cfg.name,
                    "encoder_name": emb_cfg.encoder_name,
                    "repo_id": emb_cfg.repo_id,
                    "checkpoint_revision": emb_cfg.checkpoint_revision,
                    "embedding_dim": emb_cfg.embedding_dim,
                    "target_sample_rate_hz": emb_cfg.target_sample_rate_hz,
                    "processed_dir": str(eff_proc),
                    "manifest_exists": manifest_exists,
                    "embeddings_dir": str(eff_out),
                    "synthetic": synthetic,
                    "force": force,
                }
                _console.print_json(json.dumps(plan_payload))
                raise typer.Exit(code=0)
            table = Table(title=f"{modality_label} Embedding Dry-Run Plan (local)")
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
            table.add_row("Manifest Exists", str(manifest_exists))
            table.add_row("Output Dir", str(eff_out))
            table.add_row("Synthetic / Force", f"{synthetic} / {force}")
            _console.print(table)
            if is_symlink_out:
                msg = f"Refusing symlink embeddings directory: {eff_out}"
                raise EmbeddingError(msg)
            if not manifest_exists:
                msg = f"Canonical manifest.parquet not found: {eff_proc / 'manifest.parquet'}"
                raise EmbeddingError(msg)
            raise typer.Exit(code=0)

        if modality == "eda":
            report = run_eda_embedding_pipeline(
                EdaEmbeddingRequest(
                    config=cfg,
                    synthetic=synthetic,
                    force=force,
                    skip_cloud=effective_skip_cloud,
                    skip_dvc=skip_dvc,
                    strict_full=strict_full,
                    backend="local",
                    reported_backend=reported_backend,
                    reported_profile=reported_profile,
                    data_dir=eff_data_dir,
                    processed_dir=processed_dir,
                    embeddings_dir=embeddings_dir,
                    repo_root=repo_root,
                    emit_run_bundle=emit_bundle,
                    bundle_dvc_targets=validated_dvc_targets,
                )
            )
        elif modality == "ppg":
            report = run_ppg_embedding_pipeline(
                PpgEmbeddingRequest(
                    config=cfg,
                    synthetic=synthetic,
                    force=force,
                    skip_cloud=effective_skip_cloud,
                    skip_dvc=skip_dvc,
                    strict_full=strict_full,
                    backend="local",
                    reported_backend=reported_backend,
                    reported_profile=reported_profile,
                    data_dir=eff_data_dir,
                    processed_dir=processed_dir,
                    embeddings_dir=embeddings_dir,
                    repo_root=repo_root,
                    emit_run_bundle=emit_bundle,
                    bundle_dvc_targets=validated_dvc_targets,
                )
            )
        else:
            report = run_eeg_embedding_pipeline(
                EegEmbeddingRequest(
                    config=cfg,
                    synthetic=synthetic,
                    force=force,
                    skip_cloud=effective_skip_cloud,
                    skip_dvc=skip_dvc,
                    strict_full=strict_full,
                    backend="local",
                    reported_backend=reported_backend,
                    reported_profile=reported_profile,
                    data_dir=eff_data_dir,
                    processed_dir=processed_dir,
                    embeddings_dir=embeddings_dir,
                    repo_root=repo_root,
                    emit_run_bundle=emit_bundle,
                    bundle_dvc_targets=validated_dvc_targets,
                )
            )
        if output_format == "json":
            _console.print_json(json.dumps(report.model_dump(mode="json")))
        else:
            _render_audit_table(
                report,
                title=f"{modality_label} Embedding Extraction ({dataset_cfg.name}/{encoder})",
            )
        raise typer.Exit(code=0 if report.passed else 1)
    except typer.Exit:
        raise
    except SamavError as exc:
        if output_format == "json":
            _console.print_json(json.dumps({"passed": False, "errors": [str(exc)]}))
        else:
            _console.print(f"[red]ERROR:[/red] {exc}")
        raise typer.Exit(code=1) from exc


_DatasetArg = Annotated[str, typer.Argument(help="Dataset name (e.g. deap).")]
_BackendOpt = Annotated[
    ComputeBackendName,
    typer.Option("--backend", help="Compute backend: local, colab, or aws_spot."),
]
_GpuOpt = Annotated[
    GpuType | None,
    typer.Option("--gpu", help="Optional GPU override for remote backend (e.g. L4, T4)."),
]
_ExportNotebookOpt = Annotated[
    bool,
    typer.Option(
        "--export-notebook",
        help="Export a 1-cell Colab Web runner notebook instead of invoking colab CLI.",
    ),
]
_OutDirOpt = Annotated[
    Path | None,
    typer.Option("--out-dir", help="Local output folder when using --export-notebook."),
]
_GdriveRootOpt = Annotated[
    Path | None,
    typer.Option("--gdrive-root", help="Override local Google Drive 'My Drive' mount path."),
]
_SyncModeOpt = Annotated[
    NotebookSyncMode | None,
    typer.Option("--sync-mode", help="Transport: none, rclone, auto, or mount."),
]
_RcloneRemoteOpt = Annotated[
    str | None,
    typer.Option(
        "--rclone-remote",
        help="rclone remote for Colab account (e.g. colab_gdrive:); implies rclone sync.",
    ),
]
_OutputModeOpt = Annotated[
    NotebookOutputMode | None,
    typer.Option(
        "--output-mode",
        help="Output mode: download (browser) or drive (auto-selected for rclone).",
    ),
]
_EmbedSourceOpt = Annotated[
    bool | None,
    typer.Option(
        "--embed-source/--no-embed-source",
        help="Embed source+bootstrap in .ipynb (defaults to off for rclone, on otherwise).",
    ),
]
_NoAutoDisconnectOpt = Annotated[
    bool,
    typer.Option("--no-auto-disconnect", help="Keep Colab Web runtime alive after job exit."),
]
_SyntheticOpt = Annotated[
    bool,
    typer.Option("--synthetic", help="Use isolated synthetic processed/embeddings paths."),
]
_ForceOpt = Annotated[
    bool,
    typer.Option("--force", help="Ignore existing subject shards and recompute all."),
]
_DryRunOpt = Annotated[
    bool,
    typer.Option("--dry-run", help="Render job spec or validate local inputs without writing."),
]
_SkipCloudOpt = Annotated[
    bool,
    typer.Option("--skip-cloud", help="Skip MLflow logging and cloud replay."),
]
_SkipDvcOpt = Annotated[
    bool,
    typer.Option("--skip-dvc", help="Skip DVC status checks and remote DVC targets."),
]
_StrictFullOpt = Annotated[
    bool,
    typer.Option("--strict-full", help="Require full dataset subject/window/baseline counts."),
]
_EmitBundleOpt = Annotated[
    bool,
    typer.Option("--emit-bundle", help="Write RunBundle JSON for remote post-flight sync."),
]
_BundleDvcTargetOpt = Annotated[
    list[str] | None,
    typer.Option("--bundle-dvc-target", help="DVC target to record inside emitted RunBundle."),
]
_ReportedBackendOpt = Annotated[
    ComputeBackendName | None,
    typer.Option(
        "--reported-backend",
        help="Originating backend name recorded in audit/RunBundle provenance.",
    ),
]
_ReportedProfileOpt = Annotated[
    str | None,
    typer.Option(
        "--reported-profile",
        help="Originating compute profile recorded in RunBundle provenance.",
    ),
]
_DataDirOpt = Annotated[
    Path | None,
    typer.Option("--data-dir", help="Override SAMAV data directory."),
]
_ProcessedDirOpt = Annotated[
    Path | None,
    typer.Option("--processed-dir", help="Override canonical processed dataset directory."),
]
_EmbeddingsDirOpt = Annotated[
    Path | None,
    typer.Option("--embeddings-dir", help="Override embeddings output directory."),
]
_ConfigDirOpt = Annotated[
    Path | None,
    typer.Option("--config-dir", help="Override Hydra configs directory."),
]
_OverrideOpt = Annotated[
    list[str] | None,
    typer.Option("-o", "--override", help="Additional Hydra KEY=VAL override."),
]
_FormatOpt = Annotated[
    Literal["text", "json"],
    typer.Option("--format", help="Output format: text or json."),
]


@embed_app.command("eeg")
def embed_eeg_cmd(
    dataset: _DatasetArg,
    encoder: Annotated[
        EncoderName,
        typer.Option("--encoder", help="EEG encoder: luna, reve, or mock."),
    ] = "luna",
    backend: _BackendOpt = "local",
    gpu: _GpuOpt = None,
    export_notebook: _ExportNotebookOpt = False,
    out_dir: _OutDirOpt = None,
    gdrive_root: _GdriveRootOpt = None,
    sync_mode: _SyncModeOpt = None,
    rclone_remote: _RcloneRemoteOpt = None,
    output_mode: _OutputModeOpt = None,
    embed_source: _EmbedSourceOpt = None,
    no_auto_disconnect: _NoAutoDisconnectOpt = False,
    synthetic: _SyntheticOpt = False,
    force: _ForceOpt = False,
    dry_run: _DryRunOpt = False,
    skip_cloud: _SkipCloudOpt = False,
    skip_dvc: _SkipDvcOpt = False,
    strict_full: _StrictFullOpt = False,
    emit_bundle: _EmitBundleOpt = False,
    bundle_dvc_target: _BundleDvcTargetOpt = None,
    reported_backend: _ReportedBackendOpt = None,
    reported_profile: _ReportedProfileOpt = None,
    data_dir: _DataDirOpt = None,
    processed_dir: _ProcessedDirOpt = None,
    embeddings_dir: _EmbeddingsDirOpt = None,
    config_dir: _ConfigDirOpt = None,
    override: _OverrideOpt = None,
    output_format: _FormatOpt = "text",
) -> None:
    """Extract and cache frozen EEG foundation embeddings for windows and pre-trial baselines."""
    _run_embed_command(
        modality="eeg",
        dataset=dataset,
        encoder=encoder,
        backend=backend,
        gpu=gpu,
        export_notebook=export_notebook,
        out_dir=out_dir,
        gdrive_root=gdrive_root,
        sync_mode=sync_mode,
        rclone_remote=rclone_remote,
        output_mode=output_mode,
        embed_source=embed_source,
        no_auto_disconnect=no_auto_disconnect,
        synthetic=synthetic,
        force=force,
        dry_run=dry_run,
        skip_cloud=skip_cloud,
        skip_dvc=skip_dvc,
        strict_full=strict_full,
        emit_bundle=emit_bundle,
        bundle_dvc_target=bundle_dvc_target,
        reported_backend=reported_backend,
        reported_profile=reported_profile,
        data_dir=data_dir,
        processed_dir=processed_dir,
        embeddings_dir=embeddings_dir,
        config_dir=config_dir,
        override=override,
        output_format=output_format,
    )


@embed_app.command("ppg")
def embed_ppg_cmd(
    dataset: _DatasetArg,
    encoder: Annotated[
        EncoderName,
        typer.Option("--encoder", help="PPG encoder: normwear2 or mock."),
    ] = "normwear2",
    backend: _BackendOpt = "local",
    gpu: _GpuOpt = None,
    export_notebook: _ExportNotebookOpt = False,
    out_dir: _OutDirOpt = None,
    gdrive_root: _GdriveRootOpt = None,
    sync_mode: _SyncModeOpt = None,
    rclone_remote: _RcloneRemoteOpt = None,
    output_mode: _OutputModeOpt = None,
    embed_source: _EmbedSourceOpt = None,
    no_auto_disconnect: _NoAutoDisconnectOpt = False,
    synthetic: _SyntheticOpt = False,
    force: _ForceOpt = False,
    dry_run: _DryRunOpt = False,
    skip_cloud: _SkipCloudOpt = False,
    skip_dvc: _SkipDvcOpt = False,
    strict_full: _StrictFullOpt = False,
    emit_bundle: _EmitBundleOpt = False,
    bundle_dvc_target: _BundleDvcTargetOpt = None,
    reported_backend: _ReportedBackendOpt = None,
    reported_profile: _ReportedProfileOpt = None,
    data_dir: _DataDirOpt = None,
    processed_dir: _ProcessedDirOpt = None,
    embeddings_dir: _EmbeddingsDirOpt = None,
    config_dir: _ConfigDirOpt = None,
    override: _OverrideOpt = None,
    output_format: _FormatOpt = "text",
) -> None:
    """Extract and cache frozen PPG foundation embeddings for windows and pre-trial baselines."""
    _run_embed_command(
        modality="ppg",
        dataset=dataset,
        encoder=encoder,
        backend=backend,
        gpu=gpu,
        export_notebook=export_notebook,
        out_dir=out_dir,
        gdrive_root=gdrive_root,
        sync_mode=sync_mode,
        rclone_remote=rclone_remote,
        output_mode=output_mode,
        embed_source=embed_source,
        no_auto_disconnect=no_auto_disconnect,
        synthetic=synthetic,
        force=force,
        dry_run=dry_run,
        skip_cloud=skip_cloud,
        skip_dvc=skip_dvc,
        strict_full=strict_full,
        emit_bundle=emit_bundle,
        bundle_dvc_target=bundle_dvc_target,
        reported_backend=reported_backend,
        reported_profile=reported_profile,
        data_dir=data_dir,
        processed_dir=processed_dir,
        embeddings_dir=embeddings_dir,
        config_dir=config_dir,
        override=override,
        output_format=output_format,
    )


@embed_app.command("eda")
def embed_eda_cmd(
    dataset: _DatasetArg,
    encoder: Annotated[
        EncoderName,
        typer.Option("--encoder", help="EDA encoder: edamame or mock."),
    ] = "edamame",
    backend: _BackendOpt = "local",
    gpu: _GpuOpt = None,
    export_notebook: _ExportNotebookOpt = False,
    out_dir: _OutDirOpt = None,
    gdrive_root: _GdriveRootOpt = None,
    sync_mode: _SyncModeOpt = None,
    rclone_remote: _RcloneRemoteOpt = None,
    output_mode: _OutputModeOpt = None,
    embed_source: _EmbedSourceOpt = None,
    no_auto_disconnect: _NoAutoDisconnectOpt = False,
    synthetic: _SyntheticOpt = False,
    force: _ForceOpt = False,
    dry_run: _DryRunOpt = False,
    skip_cloud: _SkipCloudOpt = False,
    skip_dvc: _SkipDvcOpt = False,
    strict_full: _StrictFullOpt = False,
    emit_bundle: _EmitBundleOpt = False,
    bundle_dvc_target: _BundleDvcTargetOpt = None,
    reported_backend: _ReportedBackendOpt = None,
    reported_profile: _ReportedProfileOpt = None,
    data_dir: _DataDirOpt = None,
    processed_dir: _ProcessedDirOpt = None,
    embeddings_dir: _EmbeddingsDirOpt = None,
    config_dir: _ConfigDirOpt = None,
    override: _OverrideOpt = None,
    output_format: _FormatOpt = "text",
) -> None:
    """Extract and cache frozen EDA foundation embeddings for windows and pre-trial baselines."""
    _run_embed_command(
        modality="eda",
        dataset=dataset,
        encoder=encoder,
        backend=backend,
        gpu=gpu,
        export_notebook=export_notebook,
        out_dir=out_dir,
        gdrive_root=gdrive_root,
        sync_mode=sync_mode,
        rclone_remote=rclone_remote,
        output_mode=output_mode,
        embed_source=embed_source,
        no_auto_disconnect=no_auto_disconnect,
        synthetic=synthetic,
        force=force,
        dry_run=dry_run,
        skip_cloud=skip_cloud,
        skip_dvc=skip_dvc,
        strict_full=strict_full,
        emit_bundle=emit_bundle,
        bundle_dvc_target=bundle_dvc_target,
        reported_backend=reported_backend,
        reported_profile=reported_profile,
        data_dir=data_dir,
        processed_dir=processed_dir,
        embeddings_dir=embeddings_dir,
        config_dir=config_dir,
        override=override,
        output_format=output_format,
    )


@embed_app.command("verify")
def embed_verify_cmd(
    dataset: Annotated[str, typer.Argument(help="Dataset name (e.g. deap).")],
    modality: Annotated[
        EmbeddingModality,
        typer.Option("--modality", help="Signal modality: eeg, ppg, or eda."),
    ] = "eeg",
    encoder: Annotated[
        EncoderName | None,
        typer.Option(
            "--encoder",
            help=(
                "Encoder name (defaults to 'luna' for eeg, 'normwear2' for ppg, 'edamame' for eda)."
            ),
        ),
    ] = None,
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
    """Read-only verification of cached EEG/PPG embeddings integrity, alignment, and collapse."""
    resolved_encoder: EncoderName = (
        encoder if encoder is not None else _DEFAULT_ENCODER_BY_MODALITY[modality]
    )
    modality_label = modality.upper()
    try:
        cfg, dataset_cfg, emb_cfg = _load_embed_config(
            dataset=dataset,
            modality=modality,
            encoder=resolved_encoder,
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
        result: EmbeddingVerificationResult = verify_embeddings(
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
                title=f"{modality_label} Embedding Verification "
                f"({dataset_cfg.name}/{resolved_encoder})",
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
