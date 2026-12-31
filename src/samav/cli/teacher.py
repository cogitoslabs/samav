"""Unified Typer + Rich CLI subcommands for `samav teacher ...`."""

import json
import re
from pathlib import Path
from typing import Annotated, Any, Final, Literal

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
from samav.compute.runtime import atomic_write_json, read_bounded_json
from samav.config.loader import (
    ConfigLoadRequest,
    compose_dataset_split_overrides,
    load_config,
    resolve_default_config_dir,
    resolve_skip_cloud,
)
from samav.config.schema import (
    SAFE_IDENTIFIER_PATTERN,
    ComputeBackendName,
    DatasetConfig,
    EncoderName,
    GpuType,
    SamavConfig,
    TeacherConfig,
    TeacherMode,
    TeacherTrainerName,
    _validate_safe_rel_posix_path,
)
from samav.errors import ComputeError, SamavError, TeacherError
from samav.teacher.data_loader import (
    estimate_local_latents_bytes_from_splits,
    resolve_teacher_context,
)
from samav.teacher.job_spec import build_remote_teacher_job_spec
from samav.teacher.pipeline import (
    TeacherPipelineRequest,
    plan_teacher_dry_run,
    run_teacher_pipeline,
)
from samav.teacher.schemas import (
    ALL_TEACHER_MODES,
    R1_2_TEACHER_MODES,
    TEACHER_AUDIT_FILENAME,
    TEACHER_LOCK_FILENAME,
    MultiModeTeacherVerificationResult,
    TeacherAuditReport,
    TeacherDryRunPlan,
    TeacherVerificationResult,
)
from samav.teacher.verifier import verify_teacher
from samav.utils.locking import pipeline_lock

teacher_app = typer.Typer(
    help="Multimodal, Full-Multimodal & EEG-only Teacher training and 5-gate verification.",
    no_args_is_help=True,
)
_console = Console()
_SAFE_ID_RE: Final[re.Pattern[str]] = re.compile(SAFE_IDENTIFIER_PATTERN)
CliTeacherMode = Literal["multimodal", "eeg_only", "full_multimodal", "all"]
_TEACHER_PRESET_BY_MODE: Final[dict[TeacherMode, str]] = {
    "multimodal": "default",
    "eeg_only": "eeg_only",
    "full_multimodal": "full_multimodal",
}


def _resolve_repo_root() -> Path:
    cwd = Path.cwd().resolve()
    if (cwd / "pyproject.toml").is_file() and (cwd / "src" / "samav").is_dir():
        return cwd
    return Path(__file__).resolve().parents[3]


def _validate_bundle_dvc_targets(raw_targets: list[str] | None) -> tuple[str, ...]:
    if not raw_targets:
        return ()
    validated: list[str] = []
    for raw in raw_targets:
        try:
            clean = _validate_safe_rel_posix_path(raw, field_name="bundle_dvc_target")
        except ValueError as exc:
            msg = f"Invalid --bundle-dvc-target: {exc}"
            raise TeacherError(msg) from exc
        if clean.startswith("-"):
            msg = f"Invalid --bundle-dvc-target entry starting with '-': {raw!r}"
            raise TeacherError(msg)
        validated.append(clean)
    return tuple(validated)


def _load_teacher_config(
    *,
    dataset: str,
    mode: TeacherMode,
    trainer: TeacherTrainerName | None,
    config_dir: Path | None,
    overrides: list[str] | None,
    backend: ComputeBackendName | None = None,
    gpu: GpuType | None = None,
) -> tuple[SamavConfig, DatasetConfig, TeacherConfig]:
    if not _SAFE_ID_RE.fullmatch(dataset):
        msg = f"Invalid dataset name {dataset!r}"
        raise TeacherError(msg)
    resolved_dir = config_dir if config_dir is not None else resolve_default_config_dir()
    extra_overrides = list(overrides or ())
    has_teacher_group = any(ov.startswith("teacher=") for ov in extra_overrides)

    base_overrides: list[str] = []
    if not has_teacher_group:
        preset = _TEACHER_PRESET_BY_MODE[mode]
        base_overrides.append(f"teacher={preset}")
    if trainer == "mock" and not has_teacher_group:
        base_overrides.extend(
            [
                "teacher.latent_dim=32",
                "teacher.proj_dim=32",
                "teacher.max_epochs=6",
            ]
        )
    if not any(ov.startswith("compute=") for ov in extra_overrides):
        if backend == "aws_spot":
            default_compute = "heavy_gpu" if gpu == "L40S" else "spot_gpu"
            base_overrides.append(f"compute={default_compute}")
        elif backend == "colab":
            base_overrides.append("compute=colab_gpu")

    composed = compose_dataset_split_overrides(
        resolved_dir,
        dataset,
        [*base_overrides, *extra_overrides],
    )
    cfg = load_config(
        ConfigLoadRequest(
            config_dir=resolved_dir,
            overrides=composed,
        )
    )
    if (
        cfg.dataset is None
        or cfg.teacher is None
        or cfg.splits is None
        or cfg.normalization is None
    ):
        msg = "SamavConfig requires dataset, splits, normalization, and teacher blocks"
        raise TeacherError(msg)
    if cfg.teacher.mode != mode:
        msg = (
            f"Loaded teacher config mode {cfg.teacher.mode!r} does not match "
            f"requested mode {mode!r} (check -o teacher=... overrides)"
        )
        raise TeacherError(msg)
    if "eda" in cfg.teacher.modalities and not any(
        ch.modality == "eda" for ch in cfg.dataset.channels
    ):
        msg = (
            f"Teacher mode {cfg.teacher.mode!r} requires modality 'eda', "
            f"but dataset {cfg.dataset.name!r} has 0 EDA channels."
        )
        raise TeacherError(msg)
    return cfg, cfg.dataset, cfg.teacher


def _render_dry_run_plan(plan: TeacherDryRunPlan) -> None:
    table = Table(title=f"Teacher Dry-Run Plan ({plan.dataset} / {plan.mode})")
    table.add_column("Field", style="cyan")
    table.add_column("Value")
    table.add_row("Dataset / Mode", f"{plan.dataset} / {plan.mode} ({plan.model_name})")
    table.add_row("Trainer / Synthetic", f"{plan.trainer} / {plan.is_synthetic}")
    table.add_row(
        "Encoders",
        ", ".join(f"{m}={enc}" for m, enc in sorted(plan.encoders_by_modality.items())),
    )
    table.add_row("Subjects / Windows", f"{plan.n_subjects} / {plan.n_windows}")
    table.add_row("Total Folds", str(plan.total_folds))
    table.add_row(
        "Est. Latents Bytes",
        f"{plan.estimated_latents_bytes:,} / {plan.max_parquet_bytes:,}",
    )
    table.add_row("Teacher Dir", str(plan.teacher_dir))
    table.add_row("Manifest SHA-256", plan.manifest_sha256[:16])
    _console.print(table)


def _render_audit_leaderboard(report: TeacherAuditReport, *, title: str) -> None:
    status_style = "bold green" if report.passed else "bold red"
    table = Table(title=title)
    table.add_column("Protocol", style="cyan")
    table.add_column("Ckpt", style="magenta")
    table.add_column("Target", style="green")
    table.add_column("Bal Acc", justify="right")
    table.add_column("Macro-F1", justify="right")
    table.add_column("AUROC", justify="right")
    for m in report.metrics:
        table.add_row(
            m.protocol,
            m.checkpoint_type,
            m.target,
            f"{m.balanced_accuracy:.4f}",
            f"{m.macro_f1:.4f}",
            f"{m.auroc:.4f}",
        )
    _console.print(table)
    _console.print(
        f"Status: [{status_style}]{'PASS' if report.passed else 'FAIL'}[/{status_style}] | "
        f"Mode: {report.mode} | Trainer: {report.trainer} | Params: {report.param_count:,} | "
        f"Cache Hit: {report.cache_hit} | "
        f"OOF L_T std (vk/final): "
        f"{report.latent_median_std_by_checkpoint['vk']:.4e}/"
        f"{report.latent_median_std_by_checkpoint['final']:.4e} | "
        f"Min-fold std: "
        f"{report.latent_min_fold_median_std_by_checkpoint['vk']:.4e}/"
        f"{report.latent_min_fold_median_std_by_checkpoint['final']:.4e} | "
        f"DVC: {report.dvc_status} | MLflow: {report.mlflow_run_id or '-'}"
    )
    for warn in report.warnings:
        _console.print(f"[yellow]WARN:[/yellow] {warn}")
    for err in report.errors:
        _console.print(f"[red]ERROR:[/red] {err}")


def _render_submit_table(result: ComputeSubmitResult, *, mode: TeacherMode) -> None:
    status_style = "bold green" if result.exit_code == 0 else "bold red"
    table = Table(title=f"Teacher Remote Job ({mode} / {result.backend})")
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


def _render_verification_table(result: TeacherVerificationResult, *, title: str) -> None:
    status_style = "bold green" if result.passed else "bold red"
    table = Table(title=title)
    table.add_column("Check", style="cyan")
    table.add_column("Value")
    table.add_row(
        "Status",
        f"[{status_style}]{'PASS' if result.passed else 'FAIL'}[/{status_style}]",
    )
    table.add_row("Mode", result.mode)
    table.add_row("Teacher Dir", str(result.teacher_dir))
    if result.audit_report is not None:
        rep = result.audit_report
        table.add_row("Model / Trainer", f"{rep.model_name} / {rep.trainer}")
        table.add_row("Params / Epochs", f"{rep.param_count:,} / {rep.max_epochs}")
        table.add_row(
            "Pooled L_T std (vk/final)",
            f"{rep.latent_median_std_by_checkpoint['vk']:.4e} / "
            f"{rep.latent_median_std_by_checkpoint['final']:.4e}",
        )
        table.add_row(
            "Min-fold L_T std (vk/final)",
            f"{rep.latent_min_fold_median_std_by_checkpoint['vk']:.4e} / "
            f"{rep.latent_min_fold_median_std_by_checkpoint['final']:.4e}",
        )
    _console.print(table)
    for warn in result.warnings:
        _console.print(f"[yellow]WARN:[/yellow] {warn}")
    for err in result.errors:
        _console.print(f"[red]ERROR:[/red] {err}")


def _backfill_remote_mlflow_run_id(
    *,
    cfg: SamavConfig,
    teacher_cfg: TeacherConfig,
    teacher_dir: Path,
    mlflow_run_id: str,
) -> None:
    if cfg.splits is None:
        return
    audit_path = teacher_dir / TEACHER_AUDIT_FILENAME
    if not audit_path.is_file() or audit_path.is_symlink():
        return
    lock_warnings: list[str] = []
    with pipeline_lock(
        teacher_dir / TEACHER_LOCK_FILENAME,
        timeout_seconds=cfg.splits.lock_timeout_seconds,
        stale_ttl_seconds=cfg.splits.stale_lock_ttl_seconds,
        warnings=lock_warnings,
        error_cls=TeacherError,
    ):
        try:
            existing = read_bounded_json(
                audit_path,
                TeacherAuditReport,
                max_bytes=teacher_cfg.max_audit_json_bytes,
            )
        except ComputeError:
            return
        updated = existing.model_copy(update={"mlflow_run_id": mlflow_run_id})
        atomic_write_json(audit_path, updated)


def _submit_remote_teacher(
    *,
    cfg: SamavConfig,
    dataset: str,
    mode: TeacherMode,
    trainer: TeacherTrainerName,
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
    eeg_encoder: EncoderName,
    ppg_encoder: EncoderName,
    eda_encoder: EncoderName | None,
    synthetic: bool,
    strict_full: bool,
    force: bool,
    dry_run: bool,
    effective_skip_cloud: bool,
    skip_dvc: bool,
    eff_data_dir: Path,
    repo_root: Path,
    processed_dir: Path | None,
    splits_dir: Path | None,
    embeddings_dir: Path | None,
    normalized_dir: Path | None,
    teacher_dir: Path | None,
    override: list[str] | None,
    output_format: Literal["text", "json"] = "text",
) -> tuple[int, dict[str, Any]]:
    ctx = resolve_teacher_context(
        config=cfg,
        dataset=dataset,
        eeg_encoder=eeg_encoder,
        ppg_encoder=ppg_encoder,
        eda_encoder=eda_encoder,
        synthetic=synthetic,
        data_dir=eff_data_dir,
        processed_dir=processed_dir,
        splits_dir=splits_dir,
        embeddings_dir=embeddings_dir,
        normalized_dir=normalized_dir,
        teacher_dir=teacher_dir,
    )
    estimated_bytes = estimate_local_latents_bytes_from_splits(
        splits_dir=ctx.dirs.splits_dir,
        splits_cfg=ctx.splits_cfg,
        teacher_cfg=ctx.teacher_cfg,
    )
    spec = build_remote_teacher_job_spec(
        cfg=cfg,
        dataset_cfg=ctx.dataset_cfg,
        teacher_cfg=ctx.teacher_cfg,
        eeg_encoder=eeg_encoder,
        ppg_encoder=ppg_encoder,
        eda_encoder=eda_encoder,
        trainer=trainer,
        backend=backend,
        gpu_type=gpu,
        synthetic=synthetic,
        force=force,
        strict_full=strict_full,
        skip_cloud=effective_skip_cloud,
        skip_dvc=skip_dvc,
        estimated_latents_bytes=estimated_bytes,
        overrides=tuple(override or ()),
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
        tag = "DRY RUN" if nb_res.dry_run else "EXPORTED"
        nb_payload = nb_res.model_dump(mode="json")
        if output_format == "json":
            return 0, nb_payload
        _console.print(
            f"Notebook Export [{tag}] | job_id={nb_res.job_id} gpu={nb_res.gpu_type} "
            f"output_mode={nb_res.output_mode} embedded={nb_res.source_embedded}"
        )
        _console.print(f"  Notebook: {nb_res.notebook_path}")
        _console.print(f"  Manifest: {nb_res.manifest_path}")
        if nb_res.synced_cache_rel_paths:
            _console.print(f"  Cache:    {', '.join(nb_res.synced_cache_rel_paths)}")
        for warn in nb_res.warnings:
            _console.print(f"[yellow]WARN:[/yellow] {warn}")
        return 0, nb_payload

    runner = get_compute_backend(
        cfg,
        profile=spec.profile,
        repo_root=repo_root,
        data_dir=eff_data_dir,
    )
    submit_res = runner.submit(spec, dry_run=dry_run)
    submit_payload: dict[str, Any] = submit_res.model_dump(mode="json")
    if output_format != "json":
        _render_submit_table(submit_res, mode=mode)
    if not dry_run and submit_res.exit_code == 0:
        if submit_res.mlflow_run_id is not None:
            _backfill_remote_mlflow_run_id(
                cfg=cfg,
                teacher_cfg=ctx.teacher_cfg,
                teacher_dir=ctx.dirs.teacher_dir,
                mlflow_run_id=submit_res.mlflow_run_id,
            )
        ver = verify_teacher(
            config=cfg,
            dataset=dataset,
            eeg_encoder=eeg_encoder,
            ppg_encoder=ppg_encoder,
            eda_encoder=eda_encoder,
            synthetic=synthetic,
            strict_full=strict_full,
            check_dvc=not skip_dvc,
            data_dir=eff_data_dir,
            processed_dir=processed_dir,
            splits_dir=splits_dir,
            embeddings_dir=embeddings_dir,
            normalized_dir=normalized_dir,
            teacher_dir=teacher_dir,
        )
        submit_payload["verification"] = ver.model_dump(mode="json")
        if output_format != "json":
            _render_verification_table(ver, title=f"Post-Submit Verification ({dataset}/{mode})")
        return (0 if ver.passed else 1), submit_payload
    return submit_res.exit_code, submit_payload


def _run_local_teacher(
    *,
    cfg: SamavConfig,
    dataset: str,
    mode: TeacherMode,
    trainer: TeacherTrainerName,
    eeg_encoder: EncoderName,
    ppg_encoder: EncoderName,
    eda_encoder: EncoderName | None,
    synthetic: bool,
    strict_full: bool,
    force: bool,
    dry_run: bool,
    effective_skip_cloud: bool,
    skip_dvc: bool,
    emit_bundle: bool,
    reported_backend: ComputeBackendName | None,
    reported_profile: str | None,
    bundle_dvc_target: list[str] | None,
    eff_data_dir: Path,
    repo_root: Path,
    processed_dir: Path | None,
    splits_dir: Path | None,
    embeddings_dir: Path | None,
    normalized_dir: Path | None,
    teacher_dir: Path | None,
    output_format: Literal["text", "json"] = "text",
) -> tuple[int, dict[str, Any]]:
    if reported_profile is not None and not _SAFE_ID_RE.fullmatch(reported_profile):
        msg = f"Invalid --reported-profile value {reported_profile!r}"
        raise TeacherError(msg)
    validated_dvc_targets = _validate_bundle_dvc_targets(bundle_dvc_target)

    req = TeacherPipelineRequest(
        config=cfg,
        dataset=dataset,
        trainer=trainer,
        eeg_encoder=eeg_encoder,
        ppg_encoder=ppg_encoder,
        eda_encoder=eda_encoder,
        synthetic=synthetic,
        strict_full=strict_full,
        force=force,
        skip_cloud=effective_skip_cloud,
        skip_dvc=skip_dvc,
        backend="local",
        reported_backend=reported_backend,
        reported_profile=reported_profile,
        data_dir=eff_data_dir,
        processed_dir=processed_dir,
        splits_dir=splits_dir,
        embeddings_dir=embeddings_dir,
        normalized_dir=normalized_dir,
        teacher_dir=teacher_dir,
        repo_root=repo_root,
        emit_run_bundle=emit_bundle,
        bundle_dvc_targets=validated_dvc_targets,
    )
    if dry_run:
        plan = plan_teacher_dry_run(req)
        plan_payload = plan.model_dump(mode="json")
        if output_format != "json":
            _render_dry_run_plan(plan)
        return 0, plan_payload

    report = run_teacher_pipeline(req)
    report_payload = report.model_dump(mode="json")
    if output_format != "json":
        _render_audit_leaderboard(report, title=f"Teacher Training Summary ({dataset} / {mode})")
    return (0 if report.passed else 1), report_payload


def _train_single_mode(
    *,
    dataset: str,
    mode: TeacherMode,
    trainer: TeacherTrainerName,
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
    eeg_encoder: EncoderName,
    ppg_encoder: EncoderName,
    eda_encoder: EncoderName | None,
    synthetic: bool,
    strict_full: bool,
    force: bool,
    dry_run: bool,
    skip_cloud: bool,
    skip_dvc: bool,
    emit_bundle: bool,
    reported_backend: ComputeBackendName | None,
    reported_profile: str | None,
    bundle_dvc_target: list[str] | None,
    data_dir: Path | None,
    processed_dir: Path | None,
    splits_dir: Path | None,
    embeddings_dir: Path | None,
    normalized_dir: Path | None,
    teacher_dir: Path | None,
    config_dir: Path | None,
    override: list[str] | None,
    output_format: Literal["text", "json"] = "text",
) -> tuple[int, dict[str, Any]]:
    cfg, _, _ = _load_teacher_config(
        dataset=dataset,
        mode=mode,
        trainer=trainer,
        config_dir=config_dir,
        overrides=override,
        backend=backend,
        gpu=gpu,
    )
    effective_skip_cloud = resolve_skip_cloud(skip_cloud)
    repo_root = _resolve_repo_root()
    eff_data_dir = (data_dir if data_dir is not None else cfg.paths.data_dir).resolve()

    if export_notebook and backend != "colab":
        msg = "--export-notebook requires --backend colab"
        raise TeacherError(msg)

    if backend in {"colab", "aws_spot"}:
        return _submit_remote_teacher(
            cfg=cfg,
            dataset=dataset,
            mode=mode,
            trainer=trainer,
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
            eeg_encoder=eeg_encoder,
            ppg_encoder=ppg_encoder,
            eda_encoder=eda_encoder,
            synthetic=synthetic,
            strict_full=strict_full,
            force=force,
            dry_run=dry_run,
            effective_skip_cloud=effective_skip_cloud,
            skip_dvc=skip_dvc,
            eff_data_dir=eff_data_dir,
            repo_root=repo_root,
            processed_dir=processed_dir,
            splits_dir=splits_dir,
            embeddings_dir=embeddings_dir,
            normalized_dir=normalized_dir,
            teacher_dir=teacher_dir,
            override=override,
            output_format=output_format,
        )

    return _run_local_teacher(
        cfg=cfg,
        dataset=dataset,
        mode=mode,
        trainer=trainer,
        eeg_encoder=eeg_encoder,
        ppg_encoder=ppg_encoder,
        eda_encoder=eda_encoder,
        synthetic=synthetic,
        strict_full=strict_full,
        force=force,
        dry_run=dry_run,
        effective_skip_cloud=effective_skip_cloud,
        skip_dvc=skip_dvc,
        emit_bundle=emit_bundle,
        reported_backend=reported_backend,
        reported_profile=reported_profile,
        bundle_dvc_target=bundle_dvc_target,
        eff_data_dir=eff_data_dir,
        repo_root=repo_root,
        processed_dir=processed_dir,
        splits_dir=splits_dir,
        embeddings_dir=embeddings_dir,
        normalized_dir=normalized_dir,
        teacher_dir=teacher_dir,
        output_format=output_format,
    )


def _validate_mode_all_flags(
    *,
    teacher_dir: Path | None,
    override: list[str] | None,
    export_notebook: bool = False,
    emit_bundle: bool = False,
) -> None:
    if teacher_dir is not None:
        msg = "--teacher-dir cannot be combined with --mode all"
        raise TeacherError(msg)
    if any(ov.startswith("teacher=") for ov in (override or ())):
        msg = "-o teacher=... group override cannot be combined with --mode all"
        raise TeacherError(msg)
    if export_notebook:
        msg = "--export-notebook cannot be combined with --mode all; run one mode at a time"
        raise TeacherError(msg)
    if emit_bundle:
        msg = "--emit-bundle cannot be combined with --mode all"
        raise TeacherError(msg)


def _verify_single_mode(
    *,
    dataset: str,
    mode: TeacherMode,
    eeg_encoder: EncoderName,
    ppg_encoder: EncoderName,
    eda_encoder: EncoderName | None,
    synthetic: bool,
    strict_full: bool,
    skip_dvc: bool,
    data_dir: Path | None,
    processed_dir: Path | None,
    splits_dir: Path | None,
    embeddings_dir: Path | None,
    normalized_dir: Path | None,
    teacher_dir: Path | None,
    config_dir: Path | None,
    override: list[str] | None,
) -> TeacherVerificationResult:
    cfg, _, _ = _load_teacher_config(
        dataset=dataset,
        mode=mode,
        trainer=None,
        config_dir=config_dir,
        overrides=override,
    )
    return verify_teacher(
        config=cfg,
        dataset=dataset,
        eeg_encoder=eeg_encoder,
        ppg_encoder=ppg_encoder,
        eda_encoder=eda_encoder,
        synthetic=synthetic,
        strict_full=strict_full,
        check_dvc=not skip_dvc,
        data_dir=data_dir,
        processed_dir=processed_dir,
        splits_dir=splits_dir,
        embeddings_dir=embeddings_dir,
        normalized_dir=normalized_dir,
        teacher_dir=teacher_dir,
    )


@teacher_app.command("train")
def teacher_train_cmd(
    dataset: Annotated[str, typer.Argument(help="Dataset identifier (e.g., deap).")],
    mode: Annotated[
        CliTeacherMode,
        typer.Option("--mode", help="Teacher mode: multimodal, eeg_only, full_multimodal, or all."),
    ] = "multimodal",
    trainer: Annotated[
        TeacherTrainerName,
        typer.Option("--trainer", help="Fold trainer implementation: torch or mock."),
    ] = "torch",
    backend: Annotated[
        ComputeBackendName,
        typer.Option("--backend", help="Execution backend: local, colab, or aws_spot."),
    ] = "local",
    gpu: Annotated[
        GpuType | None,
        typer.Option("--gpu", help="Optional GPU type override (CPU|T4|L4|A10G|A100|L40S)."),
    ] = None,
    export_notebook: Annotated[
        bool,
        typer.Option("--export-notebook", help="Export 1-cell Colab Web .ipynb notebook."),
    ] = False,
    out_dir: Annotated[
        Path | None,
        typer.Option("--out-dir", help="Output directory for --export-notebook."),
    ] = None,
    gdrive_root: Annotated[
        Path | None,
        typer.Option(
            "--gdrive-root", help="Optional mounted Google Drive root for notebook export."
        ),
    ] = None,
    sync_mode: Annotated[
        NotebookSyncMode | None,
        typer.Option("--sync-mode", help="Notebook sync mode: auto, mount, rclone, or none."),
    ] = None,
    rclone_remote: Annotated[
        str | None,
        typer.Option("--rclone-remote", help="Optional rclone remote name for Drive sync."),
    ] = None,
    output_mode: Annotated[
        NotebookOutputMode | None,
        typer.Option("--output-mode", help="Notebook output mode: download or drive."),
    ] = None,
    embed_source: Annotated[
        bool | None,
        typer.Option("--embed-source/--no-embed-source", help="Embed source archive in notebook."),
    ] = None,
    no_auto_disconnect: Annotated[
        bool,
        typer.Option("--no-auto-disconnect", help="Keep Colab runtime alive after notebook run."),
    ] = False,
    eeg_encoder: Annotated[
        EncoderName,
        typer.Option("--eeg-encoder", help="Upstream EEG foundation encoder (luna|reve|mock)."),
    ] = "luna",
    ppg_encoder: Annotated[
        EncoderName,
        typer.Option("--ppg-encoder", help="Upstream PPG foundation encoder (normwear2|mock)."),
    ] = "normwear2",
    eda_encoder: Annotated[
        EncoderName | None,
        typer.Option(
            "--eda-encoder",
            help=(
                "Upstream EDA foundation encoder (edamame|mock); "
                "enables full_multimodal on --mode all."
            ),
        ),
    ] = None,
    synthetic: Annotated[
        bool,
        typer.Option("--synthetic", help="Train on isolated synthetic dataset artifacts."),
    ] = False,
    strict_full: Annotated[
        bool,
        typer.Option("--strict-full", help="Require full expected subject/window counts."),
    ] = False,
    force: Annotated[
        bool,
        typer.Option("--force", help="Force retraining even if verified cache hit exists."),
    ] = False,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Validate inputs and print execution plan without writes."),
    ] = False,
    skip_cloud: Annotated[
        bool,
        typer.Option("--skip-cloud", help="Skip MLflow logging for offline runs."),
    ] = False,
    skip_dvc: Annotated[
        bool,
        typer.Option("--skip-dvc", help="Skip DVC status check and DVC targets."),
    ] = False,
    data_dir: Annotated[
        Path | None,
        typer.Option("--data-dir", help="Override root data directory."),
    ] = None,
    processed_dir: Annotated[
        Path | None,
        typer.Option("--processed-dir", help="Override dataset-scoped processed directory."),
    ] = None,
    splits_dir: Annotated[
        Path | None,
        typer.Option("--splits-dir", help="Override dataset-scoped splits directory."),
    ] = None,
    embeddings_dir: Annotated[
        Path | None,
        typer.Option("--embeddings-dir", help="Override dataset-scoped embeddings root."),
    ] = None,
    normalized_dir: Annotated[
        Path | None,
        typer.Option("--normalized-dir", help="Override dataset-scoped normalized root."),
    ] = None,
    teacher_dir: Annotated[
        Path | None,
        typer.Option("--teacher-dir", help="Override mode-scoped teacher output directory."),
    ] = None,
    config_dir: Annotated[
        Path | None,
        typer.Option("--config-dir", help="Override Hydra configuration directory."),
    ] = None,
    override: Annotated[
        list[str] | None,
        typer.Option("-o", "--override", help="Repeatable Hydra config override (KEY=VAL)."),
    ] = None,
    emit_bundle: Annotated[
        bool,
        typer.Option("--emit-bundle", hidden=True),
    ] = False,
    reported_backend: Annotated[
        ComputeBackendName | None,
        typer.Option("--reported-backend", hidden=True),
    ] = None,
    reported_profile: Annotated[
        str | None,
        typer.Option("--reported-profile", hidden=True),
    ] = None,
    bundle_dvc_target: Annotated[
        list[str] | None,
        typer.Option("--bundle-dvc-target", hidden=True),
    ] = None,
    output_format: Annotated[
        Literal["text", "json"],
        typer.Option("--format", help="Output format: text or json."),
    ] = "text",
) -> None:
    """Train and verify the Multimodal, Full-Multimodal, and/or EEG-Only Teacher."""
    try:
        if mode == "all":
            _validate_mode_all_flags(
                teacher_dir=teacher_dir,
                override=override,
                export_notebook=export_notebook,
                emit_bundle=emit_bundle,
            )
            modes_to_run: tuple[TeacherMode, ...] = (
                ALL_TEACHER_MODES if eda_encoder is not None else R1_2_TEACHER_MODES
            )
        else:
            modes_to_run = (mode,)

        resolved_eda_enc: EncoderName | None = (
            eda_encoder
            if eda_encoder is not None
            else ("edamame" if "full_multimodal" in modes_to_run else None)
        )

        exit_code = 0
        payloads: list[dict[str, Any]] = []
        for single_mode in modes_to_run:
            code, payload = _train_single_mode(
                dataset=dataset,
                mode=single_mode,
                trainer=trainer,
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
                eeg_encoder=eeg_encoder,
                ppg_encoder=ppg_encoder,
                eda_encoder=resolved_eda_enc,
                synthetic=synthetic,
                strict_full=strict_full,
                force=force,
                dry_run=dry_run,
                skip_cloud=skip_cloud,
                skip_dvc=skip_dvc,
                emit_bundle=emit_bundle,
                reported_backend=reported_backend,
                reported_profile=reported_profile,
                bundle_dvc_target=bundle_dvc_target,
                data_dir=data_dir,
                processed_dir=processed_dir,
                splits_dir=splits_dir,
                embeddings_dir=embeddings_dir,
                normalized_dir=normalized_dir,
                teacher_dir=teacher_dir,
                config_dir=config_dir,
                override=override,
                output_format=output_format,
            )
            payloads.append(payload)
            if code != 0:
                exit_code = code
        if output_format == "json":
            json_out: dict[str, Any] | list[dict[str, Any]] = (
                payloads if mode == "all" else payloads[0]
            )
            typer.echo(json.dumps(json_out, indent=2, sort_keys=True))
        raise typer.Exit(code=exit_code)
    except typer.Exit:
        raise
    except SamavError as exc:
        if output_format == "json":
            typer.echo(json.dumps({"passed": False, "errors": [str(exc)]}, indent=2))
        else:
            _console.print(f"[red]ERROR:[/red] {exc}")
        raise typer.Exit(code=1) from None


@teacher_app.command("verify")
def teacher_verify_cmd(
    dataset: Annotated[str, typer.Argument(help="Dataset identifier (e.g., deap).")],
    mode: Annotated[
        CliTeacherMode,
        typer.Option("--mode", help="Teacher mode: multimodal, eeg_only, full_multimodal, or all."),
    ] = "multimodal",
    eeg_encoder: Annotated[
        EncoderName,
        typer.Option("--eeg-encoder", help="Upstream EEG encoder (luna|reve|mock)."),
    ] = "luna",
    ppg_encoder: Annotated[
        EncoderName,
        typer.Option("--ppg-encoder", help="Upstream PPG encoder (normwear2|mock)."),
    ] = "normwear2",
    eda_encoder: Annotated[
        EncoderName | None,
        typer.Option(
            "--eda-encoder",
            help="Upstream EDA encoder (edamame|mock); enables full_multimodal on --mode all.",
        ),
    ] = None,
    synthetic: Annotated[
        bool,
        typer.Option("--synthetic", help="Verify isolated synthetic teacher outputs."),
    ] = False,
    strict_full: Annotated[
        bool,
        typer.Option("--strict-full", help="Require full expected subject/window counts."),
    ] = False,
    skip_dvc: Annotated[
        bool,
        typer.Option("--skip-dvc", help="Skip DVC status check."),
    ] = False,
    data_dir: Annotated[
        Path | None,
        typer.Option("--data-dir", help="Override root data directory."),
    ] = None,
    processed_dir: Annotated[
        Path | None,
        typer.Option("--processed-dir", help="Override dataset-scoped processed directory."),
    ] = None,
    splits_dir: Annotated[
        Path | None,
        typer.Option("--splits-dir", help="Override dataset-scoped splits directory."),
    ] = None,
    embeddings_dir: Annotated[
        Path | None,
        typer.Option("--embeddings-dir", help="Override dataset-scoped embeddings root."),
    ] = None,
    normalized_dir: Annotated[
        Path | None,
        typer.Option("--normalized-dir", help="Override dataset-scoped normalized root."),
    ] = None,
    teacher_dir: Annotated[
        Path | None,
        typer.Option("--teacher-dir", help="Override mode-scoped teacher output directory."),
    ] = None,
    config_dir: Annotated[
        Path | None,
        typer.Option("--config-dir", help="Override Hydra configuration directory."),
    ] = None,
    override: Annotated[
        list[str] | None,
        typer.Option("-o", "--override", help="Repeatable Hydra config override (KEY=VAL)."),
    ] = None,
    output_format: Annotated[
        Literal["text", "json"],
        typer.Option("--format", help="Output format: text or json."),
    ] = "text",
) -> None:
    """Read-only 5-gate verification of persisted Teacher artifacts."""
    try:
        if mode == "all":
            _validate_mode_all_flags(teacher_dir=teacher_dir, override=override)
            modes_to_verify: tuple[TeacherMode, ...] = (
                ALL_TEACHER_MODES if eda_encoder is not None else R1_2_TEACHER_MODES
            )
            resolved_eda_v: EncoderName | None = (
                eda_encoder
                if eda_encoder is not None
                else ("edamame" if "full_multimodal" in modes_to_verify else None)
            )
            results: dict[TeacherMode, TeacherVerificationResult] = {
                single_mode: _verify_single_mode(
                    dataset=dataset,
                    mode=single_mode,
                    eeg_encoder=eeg_encoder,
                    ppg_encoder=ppg_encoder,
                    eda_encoder=resolved_eda_v,
                    synthetic=synthetic,
                    strict_full=strict_full,
                    skip_dvc=skip_dvc,
                    data_dir=data_dir,
                    processed_dir=processed_dir,
                    splits_dir=splits_dir,
                    embeddings_dir=embeddings_dir,
                    normalized_dir=normalized_dir,
                    teacher_dir=None,
                    config_dir=config_dir,
                    override=override,
                )
                for single_mode in modes_to_verify
            }
            envelope = MultiModeTeacherVerificationResult(
                passed=all(r.passed for r in results.values()),
                dataset=dataset,
                is_synthetic=synthetic,
                results=results,
            )
            if output_format == "json":
                typer.echo(json.dumps(envelope.model_dump(mode="json"), indent=2, sort_keys=True))
            else:
                for single_mode, res in results.items():
                    _render_verification_table(
                        res, title=f"Teacher Verification ({dataset} / {single_mode})"
                    )
            raise typer.Exit(code=0 if envelope.passed else 1)

        resolved_eda_single: EncoderName | None = (
            eda_encoder
            if eda_encoder is not None
            else ("edamame" if mode == "full_multimodal" else None)
        )
        res = _verify_single_mode(
            dataset=dataset,
            mode=mode,
            eeg_encoder=eeg_encoder,
            ppg_encoder=ppg_encoder,
            eda_encoder=resolved_eda_single,
            synthetic=synthetic,
            strict_full=strict_full,
            skip_dvc=skip_dvc,
            data_dir=data_dir,
            processed_dir=processed_dir,
            splits_dir=splits_dir,
            embeddings_dir=embeddings_dir,
            normalized_dir=normalized_dir,
            teacher_dir=teacher_dir,
            config_dir=config_dir,
            override=override,
        )
        if output_format == "json":
            typer.echo(json.dumps(res.model_dump(mode="json"), indent=2, sort_keys=True))
        else:
            _render_verification_table(res, title=f"Teacher Verification ({dataset} / {mode})")
        raise typer.Exit(code=0 if res.passed else 1)
    except typer.Exit:
        raise
    except SamavError as exc:
        _console.print(f"[red]ERROR:[/red] {exc}")
        raise typer.Exit(code=1) from None
