"""Unified Typer + Rich CLI subcommands for `samav norm ...`."""

import json
import re
from pathlib import Path
from typing import Annotated, Final, Literal

import typer
from rich.console import Console
from rich.table import Table

from samav.config.loader import (
    ConfigLoadRequest,
    compose_dataset_split_overrides,
    load_config,
    resolve_default_config_dir,
    resolve_skip_cloud,
)
from samav.config.schema import (
    MODALITY_ALLOWED_ENCODERS,
    SAFE_IDENTIFIER_PATTERN,
    DatasetConfig,
    EmbeddingModality,
    EncoderName,
    NormalizationConfig,
    SamavConfig,
    SplitsConfig,
)
from samav.errors import NormalizationError, SamavError
from samav.normalization.pipeline import (
    NormalizationDryRunPlan,
    NormalizationPipelineRequest,
    plan_normalization_dry_run,
    resolve_normalization_dirs,
    run_normalization_pipeline,
)
from samav.normalization.schemas import (
    MultiModalityNormalizationVerificationResult,
    NormalizationAuditReport,
    NormalizationVerificationResult,
)
from samav.normalization.verifier import verify_normalization

norm_app = typer.Typer(
    help="Per-subject baseline normalization and fold-local standardization commands.",
    no_args_is_help=True,
)
_console = Console()
_SAFE_ID_RE: Final[re.Pattern[str]] = re.compile(SAFE_IDENTIFIER_PATTERN)

ModalityChoice = Literal["eeg", "ppg", "eda", "all"]


def _resolve_repo_root() -> Path:
    cwd = Path.cwd().resolve()
    if (cwd / "pyproject.toml").is_file() and (cwd / "src" / "samav").is_dir():
        return cwd
    return Path(__file__).resolve().parents[3]


def _is_embeddings_group_override(override_expr: str) -> bool:
    key = override_expr.lstrip("+~ ").split("=", 1)[0].strip()
    return key == "embeddings"


def _resolve_targets(
    *,
    dataset: str,
    modality: ModalityChoice,
    eeg_encoder: EncoderName,
    ppg_encoder: EncoderName,
    eda_encoder: EncoderName | None = None,
    embeddings_dir: Path | None,
    normalized_dir: Path | None,
    overrides: list[str] | None,
) -> list[tuple[EmbeddingModality, EncoderName]]:
    if not _SAFE_ID_RE.fullmatch(dataset):
        msg = f"Invalid dataset identifier {dataset!r}: must match {SAFE_IDENTIFIER_PATTERN}"
        raise NormalizationError(msg)

    extra_overrides = list(overrides or ())
    if modality == "all":
        if embeddings_dir is not None:
            msg = "--embeddings-dir cannot be used with --modality all; select eeg, ppg, or eda."
            raise NormalizationError(msg)
        if normalized_dir is not None:
            msg = "--normalized-dir cannot be used with --modality all; select eeg, ppg, or eda."
            raise NormalizationError(msg)
        if any(_is_embeddings_group_override(ov) for ov in extra_overrides):
            msg = (
                "-o embeddings=... override cannot be used with --modality all; "
                "select eeg, ppg, or eda."
            )
            raise NormalizationError(msg)
        targets: list[tuple[EmbeddingModality, EncoderName]] = [
            ("eeg", eeg_encoder),
            ("ppg", ppg_encoder),
        ]
        if eda_encoder is not None:
            targets.append(("eda", eda_encoder))
    elif modality == "eeg":
        targets = [("eeg", eeg_encoder)]
    elif modality == "ppg":
        targets = [("ppg", ppg_encoder)]
    else:
        resolved_eda: EncoderName = eda_encoder if eda_encoder is not None else "edamame"
        targets = [("eda", resolved_eda)]

    for mod, enc in targets:
        allowed = MODALITY_ALLOWED_ENCODERS[mod]
        if enc not in allowed:
            msg = (
                f"Encoder {enc!r} is not supported for modality {mod!r}; "
                f"choose one of: {', '.join(sorted(allowed))}"
            )
            raise NormalizationError(msg)
    return targets


def _load_target_config(
    *,
    dataset: str,
    modality: EmbeddingModality,
    encoder: EncoderName,
    config_dir: Path | None,
    overrides: list[str] | None,
) -> tuple[SamavConfig, DatasetConfig, SplitsConfig, NormalizationConfig]:
    resolved_dir = config_dir if config_dir is not None else resolve_default_config_dir()
    extra_overrides = list(overrides or ())
    ov_list = compose_dataset_split_overrides(
        resolved_dir,
        dataset,
        [f"embeddings={modality}_{encoder}", *extra_overrides],
    )
    cfg = load_config(ConfigLoadRequest(config_dir=resolved_dir, overrides=ov_list))
    if cfg.dataset is None or cfg.splits is None or cfg.normalization is None:
        msg = "dataset, splits, and normalization config sections are all required"
        raise NormalizationError(msg)
    return cfg, cfg.dataset, cfg.splits, cfg.normalization


def _build_pipeline_request(
    *,
    cfg: SamavConfig,
    dataset: str,
    modality: EmbeddingModality,
    encoder: EncoderName,
    synthetic: bool,
    strict_full: bool,
    force: bool,
    dry_run: bool,
    skip_cloud: bool,
    skip_dvc: bool,
    data_dir: Path | None,
    processed_dir: Path | None,
    splits_dir: Path | None,
    embeddings_dir: Path | None,
    normalized_dir: Path | None,
    repo_root: Path,
) -> NormalizationPipelineRequest:
    return NormalizationPipelineRequest(
        config=cfg,
        dataset=dataset,
        modality=modality,
        encoder_name=encoder,
        synthetic=synthetic,
        strict_full=strict_full,
        force=force,
        dry_run=dry_run,
        skip_cloud=skip_cloud,
        skip_dvc=skip_dvc,
        data_dir=data_dir,
        processed_dir=processed_dir,
        splits_dir=splits_dir,
        embeddings_dir=embeddings_dir,
        normalized_dir=normalized_dir,
        repo_root=repo_root,
    )


def _verify_single_target(
    *,
    dataset: str,
    modality: EmbeddingModality,
    encoder: EncoderName,
    synthetic: bool,
    strict_full: bool,
    data_dir: Path | None,
    processed_dir: Path | None,
    splits_dir: Path | None,
    embeddings_dir: Path | None,
    normalized_dir: Path | None,
    config_dir: Path | None,
    overrides: list[str] | None,
) -> NormalizationVerificationResult:
    cfg, dataset_cfg, splits_cfg, norm_cfg = _load_target_config(
        dataset=dataset,
        modality=modality,
        encoder=encoder,
        config_dir=config_dir,
        overrides=overrides,
    )
    resolved_proc, resolved_splits, resolved_emb, resolved_norm = resolve_normalization_dirs(
        config=cfg,
        dataset_cfg=dataset_cfg,
        splits_cfg=splits_cfg,
        norm_cfg=norm_cfg,
        dataset=dataset,
        modality=modality,
        encoder_name=encoder,
        synthetic=synthetic,
        data_dir=data_dir,
        processed_dir=processed_dir,
        splits_dir=splits_dir,
        embeddings_dir=embeddings_dir,
        normalized_dir=normalized_dir,
    )
    return verify_normalization(
        normalized_dir=resolved_norm,
        processed_dir=resolved_proc,
        splits_dir=resolved_splits,
        embeddings_dir=resolved_emb,
        dataset_cfg=dataset_cfg,
        splits_cfg=splits_cfg,
        norm_cfg=norm_cfg,
        embeddings_cfg=cfg.embeddings,
        modality=modality,
        encoder_name=encoder,
        is_synthetic=synthetic,
        strict_full=strict_full,
    )


def _render_run_table(reports: list[NormalizationAuditReport], *, title: str) -> None:
    table = Table(title=title)
    table.add_column("Modality", style="cyan")
    table.add_column("Encoder")
    table.add_column("Centering")
    table.add_column("Fold Z-Score")
    table.add_column("Calibration Subset")
    table.add_column("ISVR Before -> After", justify="right")
    table.add_column("Fallbacks", justify="right")
    table.add_column("Cache Hit")
    table.add_column("DVC")
    table.add_column("MLflow Run")
    table.add_column("Status")

    for rep in reports:
        if rep.centered_artifacts_emitted:
            isvr_text = (
                f"{rep.suppression.isvr_before:.4f} -> {rep.suppression.isvr_after:.4f} "
                f"({rep.suppression.isvr_reduction_pct:+.1f}%)"
            )
        else:
            isvr_text = f"{rep.suppression.isvr_before:.4f} (fold-zscore)"
        status_text = "[bold green]PASS[/bold green]" if rep.passed else "[bold red]FAIL[/bold red]"
        table.add_row(
            rep.modality,
            rep.encoder_name,
            "yes" if rep.apply_subject_baseline_centering else "no",
            "yes" if rep.apply_fold_local_zscore else "no",
            rep.fold_calibration_subset,
            isvr_text,
            str(len(rep.calibration_fallback_folds)),
            "yes" if rep.cache_hit else "no",
            rep.dvc_status,
            rep.mlflow_run_id or "-",
            status_text,
        )
    _console.print(table)
    for rep in reports:
        for warn in rep.warnings:
            _console.print(f"[yellow]WARN ({rep.modality}):[/yellow] {warn}")
        for err in rep.errors:
            _console.print(f"[red]ERROR ({rep.modality}):[/red] {err}")


def _render_dry_run_table(plans: list[NormalizationDryRunPlan], *, dataset: str) -> None:
    table = Table(title=f"Normalization Dry Run ({dataset})")
    table.add_column("Modality", style="cyan")
    table.add_column("Encoder")
    table.add_column("Centering")
    table.add_column("Fold Z-Score")
    table.add_column("Calibration Subset")
    table.add_column("Emitted Artifacts")
    table.add_column("Target Dir")
    for plan in plans:
        table.add_row(
            plan.modality,
            plan.encoder_name,
            "yes" if plan.apply_subject_baseline_centering else "no",
            "yes" if plan.apply_fold_local_zscore else "no",
            plan.fold_calibration_subset,
            ", ".join(plan.emitted_artifacts),
            str(plan.normalized_dir),
        )
    _console.print(table)
    _console.print("[green]DRY RUN:[/green] Upstream inputs validated; no locks or writes made.")


def _render_verify_table(
    results: list[tuple[EmbeddingModality, EncoderName, NormalizationVerificationResult]],
    *,
    title: str,
) -> None:
    table = Table(title=title)
    table.add_column("Modality", style="cyan")
    table.add_column("Encoder")
    table.add_column("Centered Files")
    table.add_column("Fold Subset")
    table.add_column("Max Diff (mean/std)", justify="right")
    table.add_column("ISVR Reduction", justify="right")
    table.add_column("NaN/Inf", justify="right")
    table.add_column("Fallbacks", justify="right")
    table.add_column("Status")

    for mod, enc, res in results:
        rep = res.audit_report
        status_text = "[bold green]PASS[/bold green]" if res.passed else "[bold red]FAIL[/bold red]"
        if rep is None:
            table.add_row(mod, enc, "-", "-", "-", "-", "-", "-", status_text)
        else:
            isvr_txt = (
                f"{rep.suppression.isvr_reduction_pct:+.1f}%"
                if rep.centered_artifacts_emitted
                else "n/a (fold-zscore)"
            )
            table.add_row(
                mod,
                enc,
                "yes" if rep.centered_artifacts_emitted else "no",
                rep.fold_calibration_subset,
                f"{rep.fold_max_abs_diff_mean:.2e} / {rep.fold_max_abs_diff_std:.2e}",
                isvr_txt,
                str(rep.nan_inf_count),
                str(len(rep.calibration_fallback_folds)),
                status_text,
            )
    _console.print(table)
    for mod, _enc, res in results:
        for warn in res.warnings:
            _console.print(f"[yellow]WARN ({mod}):[/yellow] {warn}")
        for err in res.errors:
            _console.print(f"[red]ERROR ({mod}):[/red] {err}")


@norm_app.command("run")
def norm_run_cmd(
    dataset: Annotated[str, typer.Argument(help="Dataset identifier (e.g., deap).")],
    modality: Annotated[
        ModalityChoice,
        typer.Option("--modality", help="Modality to normalize: eeg, ppg, eda, or all."),
    ] = "all",
    eeg_encoder: Annotated[
        EncoderName,
        typer.Option("--eeg-encoder", help="EEG encoder name (luna, reve, mock)."),
    ] = "luna",
    ppg_encoder: Annotated[
        EncoderName,
        typer.Option("--ppg-encoder", help="PPG encoder name (normwear2, mock)."),
    ] = "normwear2",
    eda_encoder: Annotated[
        EncoderName | None,
        typer.Option(
            "--eda-encoder",
            help="EDA encoder name (edamame, mock); defaults to 'edamame' for --modality eda.",
        ),
    ] = None,
    synthetic: Annotated[
        bool,
        typer.Option("--synthetic", help="Use isolated synthetic data/embeddings/splits roots."),
    ] = False,
    strict_full: Annotated[
        bool,
        typer.Option("--strict-full", help="Enforce full dataset counts even under --synthetic."),
    ] = False,
    force: Annotated[
        bool,
        typer.Option("--force", help="Recompute outputs even if verified cache exists."),
    ] = False,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Validate upstream inputs without acquiring locks/writing."),
    ] = False,
    skip_cloud: Annotated[
        bool,
        typer.Option("--skip-cloud", help="Skip MLflow logging for offline runs."),
    ] = False,
    skip_dvc: Annotated[
        bool,
        typer.Option("--skip-dvc", help="Skip DVC status checks."),
    ] = False,
    data_dir: Annotated[
        Path | None,
        typer.Option("--data-dir", help="Override root data directory."),
    ] = None,
    processed_dir: Annotated[
        Path | None,
        typer.Option("--processed-dir", help="Override processed manifest directory."),
    ] = None,
    splits_dir: Annotated[
        Path | None,
        typer.Option("--splits-dir", help="Override splits directory."),
    ] = None,
    embeddings_dir: Annotated[
        Path | None,
        typer.Option("--embeddings-dir", help="Override embeddings directory (single modality)."),
    ] = None,
    normalized_dir: Annotated[
        Path | None,
        typer.Option("--normalized-dir", help="Override normalized directory (single modality)."),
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
    """Run per-subject baseline normalization and fold-local scaling."""
    promoted: list[str] = []
    try:
        targets = _resolve_targets(
            dataset=dataset,
            modality=modality,
            eeg_encoder=eeg_encoder,
            ppg_encoder=ppg_encoder,
            eda_encoder=eda_encoder,
            embeddings_dir=embeddings_dir,
            normalized_dir=normalized_dir,
            overrides=override,
        )
        repo_root = _resolve_repo_root()
        resolved_skip_cloud = resolve_skip_cloud(skip_cloud)

        if dry_run:
            plans: list[NormalizationDryRunPlan] = []
            for mod, enc in targets:
                cfg, _, _, _ = _load_target_config(
                    dataset=dataset,
                    modality=mod,
                    encoder=enc,
                    config_dir=config_dir,
                    overrides=override,
                )
                req = _build_pipeline_request(
                    cfg=cfg,
                    dataset=dataset,
                    modality=mod,
                    encoder=enc,
                    synthetic=synthetic,
                    strict_full=strict_full,
                    force=force,
                    dry_run=True,
                    skip_cloud=resolved_skip_cloud,
                    skip_dvc=skip_dvc,
                    data_dir=data_dir,
                    processed_dir=processed_dir,
                    splits_dir=splits_dir,
                    embeddings_dir=embeddings_dir,
                    normalized_dir=normalized_dir,
                    repo_root=repo_root,
                )
                plans.append(plan_normalization_dry_run(req))
            if output_format == "json":
                payload = (
                    [p.model_dump(mode="json") for p in plans]
                    if modality == "all"
                    else plans[0].model_dump(mode="json")
                )
                typer.echo(json.dumps(payload, indent=2, sort_keys=True))
            else:
                _render_dry_run_table(plans, dataset=dataset)
            return

        reports: list[NormalizationAuditReport] = []
        for mod, enc in targets:
            cfg, _, _, _ = _load_target_config(
                dataset=dataset,
                modality=mod,
                encoder=enc,
                config_dir=config_dir,
                overrides=override,
            )
            req = _build_pipeline_request(
                cfg=cfg,
                dataset=dataset,
                modality=mod,
                encoder=enc,
                synthetic=synthetic,
                strict_full=strict_full,
                force=force,
                dry_run=False,
                skip_cloud=resolved_skip_cloud,
                skip_dvc=skip_dvc,
                data_dir=data_dir,
                processed_dir=processed_dir,
                splits_dir=splits_dir,
                embeddings_dir=embeddings_dir,
                normalized_dir=normalized_dir,
                repo_root=repo_root,
            )
            rep = run_normalization_pipeline(req)
            reports.append(rep)
            promoted.append(f"{mod}/{enc}")
    except SamavError as exc:
        if output_format == "json":
            typer.echo(json.dumps({"passed": False, "errors": [str(exc)]}, indent=2))
        else:
            if promoted:
                _console.print(
                    f"[yellow]NOTE:[/yellow] Already promoted target(s): {', '.join(promoted)}"
                )
            _console.print(f"[red]ERROR:[/red] {exc}")
        raise typer.Exit(code=1) from None

    if output_format == "json":
        payload = (
            [rep.model_dump(mode="json") for rep in reports]
            if modality == "all"
            else reports[0].model_dump(mode="json")
        )
        typer.echo(json.dumps(payload, indent=2, sort_keys=True))
    else:
        _render_run_table(
            reports,
            title=(
                f"Baseline Normalization Summary ({dataset}, "
                f"{'synthetic' if synthetic else 'real'})"
            ),
        )
    if not all(rep.passed for rep in reports):
        raise typer.Exit(code=1)


@norm_app.command("verify")
def norm_verify_cmd(
    dataset: Annotated[str, typer.Argument(help="Dataset identifier (e.g., deap).")],
    modality: Annotated[
        ModalityChoice,
        typer.Option("--modality", help="Modality to verify: eeg, ppg, eda, or all."),
    ] = "all",
    eeg_encoder: Annotated[
        EncoderName,
        typer.Option("--eeg-encoder", help="EEG encoder name (luna, reve, mock)."),
    ] = "luna",
    ppg_encoder: Annotated[
        EncoderName,
        typer.Option("--ppg-encoder", help="PPG encoder name (normwear2, mock)."),
    ] = "normwear2",
    eda_encoder: Annotated[
        EncoderName | None,
        typer.Option(
            "--eda-encoder",
            help="EDA encoder name (edamame, mock); defaults to 'edamame' for --modality eda.",
        ),
    ] = None,
    synthetic: Annotated[
        bool,
        typer.Option("--synthetic", help="Verify isolated synthetic normalized outputs."),
    ] = False,
    strict_full: Annotated[
        bool,
        typer.Option("--strict-full", help="Enforce full dataset counts even under --synthetic."),
    ] = False,
    skip_dvc: Annotated[
        bool,
        typer.Option("--skip-dvc", help="Skip DVC status checks."),
    ] = False,
    data_dir: Annotated[
        Path | None,
        typer.Option("--data-dir", help="Override root data directory."),
    ] = None,
    processed_dir: Annotated[
        Path | None,
        typer.Option("--processed-dir", help="Override processed manifest directory."),
    ] = None,
    splits_dir: Annotated[
        Path | None,
        typer.Option("--splits-dir", help="Override splits directory."),
    ] = None,
    embeddings_dir: Annotated[
        Path | None,
        typer.Option("--embeddings-dir", help="Override embeddings directory (single modality)."),
    ] = None,
    normalized_dir: Annotated[
        Path | None,
        typer.Option("--normalized-dir", help="Override normalized directory (single modality)."),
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
    """Read-only 5-gate verification of normalized embedding caches."""
    del skip_dvc
    try:
        targets = _resolve_targets(
            dataset=dataset,
            modality=modality,
            eeg_encoder=eeg_encoder,
            ppg_encoder=ppg_encoder,
            eda_encoder=eda_encoder,
            embeddings_dir=embeddings_dir,
            normalized_dir=normalized_dir,
            overrides=override,
        )
        results = [
            (
                mod,
                enc,
                _verify_single_target(
                    dataset=dataset,
                    modality=mod,
                    encoder=enc,
                    synthetic=synthetic,
                    strict_full=strict_full,
                    data_dir=data_dir,
                    processed_dir=processed_dir,
                    splits_dir=splits_dir,
                    embeddings_dir=embeddings_dir,
                    normalized_dir=normalized_dir,
                    config_dir=config_dir,
                    overrides=override,
                ),
            )
            for mod, enc in targets
        ]
    except SamavError as exc:
        _console.print(f"[red]ERROR:[/red] {exc}")
        raise typer.Exit(code=1) from None

    all_passed = all(res.passed for _, _, res in results)
    if output_format == "json":
        if modality == "all":
            envelope = MultiModalityNormalizationVerificationResult(
                passed=all_passed,
                dataset=dataset,
                is_synthetic=synthetic,
                results={mod: res for mod, _, res in results},
            )
            typer.echo(json.dumps(envelope.model_dump(mode="json"), indent=2, sort_keys=True))
        else:
            typer.echo(json.dumps(results[0][2].model_dump(mode="json"), indent=2, sort_keys=True))
    else:
        _render_verify_table(
            results,
            title=(
                f"Baseline Normalization Verification ({dataset}, "
                f"{'synthetic' if synthetic else 'real'})"
            ),
        )

    if not all_passed:
        raise typer.Exit(code=1)
