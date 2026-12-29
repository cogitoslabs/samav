"""Pure helper functions for Workbench Page 11 (11_eda_integration.py)."""

import importlib.util
import os
from pathlib import Path
from typing import Any, Final, Literal

from samav.compute.runtime import read_bounded_json
from samav.config.schema import (
    ComputeBackendName,
    EncoderName,
    EvalCandidateMode,
    SplitProtocol,
    TeacherTrainerName,
)
from samav.embeddings.base import (
    BASELINE_EMBEDDINGS_FILENAME,
    EMBEDDING_AUDIT_FILENAME,
    WINDOW_EMBEDDINGS_FILENAME,
    EmbeddingAuditReport,
)
from samav.errors import ComputeError
from samav.eval.schemas import (
    BOOTSTRAP_FILENAME,
    CONCORDANCE_FILENAME,
    EVAL_AUDIT_FILENAME,
    BootstrapComparisonResult,
)
from samav.normalization.schemas import (
    FOLD_STATS_FILENAME,
    NORMALIZATION_AUDIT_FILENAME,
    NormalizationAuditReport,
)
from samav.teacher.schemas import (
    TEACHER_AUDIT_FILENAME,
    TeacherAuditReport,
)
from samav.ui.eeg_embeddings_helpers import (
    REMOTE_BACKENDS,
    StatToken,
    build_dim_std_figure,
    build_norm_figure,
    compute_pca_2d,
    default_dry_run_for_backend,
    load_window_embeddings_with_manifest,
    resolve_ui_repo_root,
    stat_token,
)
from samav.ui.eval_helpers import (
    build_bootstrap_forest_figure,
    load_eval_artifacts,
)
from samav.ui.teacher_helpers import check_local_torch_availability

EdaStepScope = Literal[
    "end_to_end",
    "embed",
    "norm",
    "teacher",
    "eval",
]

EDA_LOCAL_GPU_PACKAGES: Final[tuple[str, ...]] = (
    "torch",
    "huggingface_hub",
    "safetensors",
    "scipy",
)

__all__ = [
    "EDA_LOCAL_GPU_PACKAGES",
    "EdaStepScope",
    "StatToken",
    "build_bootstrap_forest_figure",
    "build_dim_std_figure",
    "build_norm_figure",
    "cache_tokens_for_eda_page",
    "check_eda_local_execution_policy",
    "check_local_torch_availability",
    "compute_marginal_eda_lift_kpis",
    "compute_pca_2d",
    "default_dry_run_for_backend",
    "format_eda_embed_cli_command",
    "format_eda_eval_cli_command",
    "format_eda_norm_cli_command",
    "format_eda_teacher_cli_command",
    "is_eda_gpu_extra_installed",
    "is_skip_cloud_locked",
    "load_eda_audit_status",
    "load_eval_artifacts",
    "load_norm_audit_status",
    "load_teacher_audit_status",
    "load_window_embeddings_with_manifest",
    "resolve_ui_repo_root",
    "stat_token",
]


def is_skip_cloud_locked(synthetic: bool) -> bool:
    """Return True when cloud tracking must stay disabled (synthetic or SAMAV_SKIP_CLOUD=1)."""
    if synthetic:
        return True
    raw = os.environ.get("SAMAV_SKIP_CLOUD", "").strip().lower()
    return raw in {"1", "true", "yes"}


def is_eda_gpu_extra_installed() -> bool:
    """Probe EDA GPU/DSP extras via find_spec without importing them."""
    return all(importlib.util.find_spec(pkg) is not None for pkg in EDA_LOCAL_GPU_PACKAGES)


def cache_tokens_for_eda_page(
    *,
    embeddings_dir: Path,
    normalized_dir: Path,
    teacher_dir: Path,
    eval_dir: Path,
    processed_dir: Path,
) -> tuple[StatToken, ...]:
    """Return lstat()-based cache invalidation tokens across all 4 P1-S13 stage directories."""
    return (
        stat_token("eda_win", embeddings_dir / WINDOW_EMBEDDINGS_FILENAME),
        stat_token("eda_base", embeddings_dir / BASELINE_EMBEDDINGS_FILENAME),
        stat_token("eda_audit", embeddings_dir / EMBEDDING_AUDIT_FILENAME),
        stat_token("norm_stats", normalized_dir / FOLD_STATS_FILENAME),
        stat_token("norm_audit", normalized_dir / NORMALIZATION_AUDIT_FILENAME),
        stat_token("teacher_audit", teacher_dir / TEACHER_AUDIT_FILENAME),
        stat_token("eval_audit", eval_dir / EVAL_AUDIT_FILENAME),
        stat_token("eval_boot", eval_dir / BOOTSTRAP_FILENAME),
        stat_token("eval_conc", eval_dir / CONCORDANCE_FILENAME),
        stat_token("manifest", processed_dir / "manifest.parquet"),
    )


def format_eda_embed_cli_command(
    *,
    dataset: str,
    encoder: EncoderName,
    backend: ComputeBackendName,
    synthetic: bool,
    force: bool = False,
    skip_cloud: bool = False,
) -> str:
    prefix = (
        "uv run --frozen --extra gpu samav embed eda"
        if encoder == "edamame"
        else "uv run samav embed eda"
    )
    parts = [prefix, dataset, "--encoder", encoder, "--backend", backend]
    if synthetic:
        parts.append("--synthetic")
    if force:
        parts.append("--force")
    if skip_cloud:
        parts.append("--skip-cloud")
    return " ".join(parts)


def format_eda_norm_cli_command(
    *,
    dataset: str,
    eda_encoder: EncoderName,
    synthetic: bool,
    force: bool = False,
    skip_cloud: bool = False,
) -> str:
    parts = [
        "uv run samav norm run",
        dataset,
        "--modality eda",
        "--eda-encoder",
        eda_encoder,
    ]
    if synthetic:
        parts.append("--synthetic")
    if force:
        parts.append("--force")
    if skip_cloud:
        parts.append("--skip-cloud")
    return " ".join(parts)


def format_eda_teacher_cli_command(
    *,
    dataset: str,
    eeg_encoder: EncoderName,
    ppg_encoder: EncoderName,
    eda_encoder: EncoderName,
    trainer: TeacherTrainerName,
    backend: ComputeBackendName,
    synthetic: bool,
    force: bool = False,
    skip_cloud: bool = False,
) -> str:
    prefix = (
        "uv run --frozen --extra gpu samav teacher train"
        if trainer == "torch"
        else "uv run samav teacher train"
    )
    parts = [
        prefix,
        dataset,
        "--mode full_multimodal",
        "--trainer",
        trainer,
        "--eeg-encoder",
        eeg_encoder,
        "--ppg-encoder",
        ppg_encoder,
        "--eda-encoder",
        eda_encoder,
        "--backend",
        backend,
    ]
    if synthetic:
        parts.append("--synthetic")
    if force:
        parts.append("--force")
    if skip_cloud:
        parts.append("--skip-cloud")
    return " ".join(parts)


def format_eda_eval_cli_command(
    *,
    dataset: str,
    candidate_mode: EvalCandidateMode = "full_multimodal",
    synthetic: bool,
    n_bootstrap: int | None = None,
    force: bool = False,
    skip_cloud: bool = False,
) -> str:
    parts = [
        "uv run samav eval run",
        dataset,
        "--candidate-mode",
        candidate_mode,
    ]
    if synthetic:
        parts.append("--synthetic")
    if force:
        parts.append("--force")
    if skip_cloud:
        parts.append("--skip-cloud")
    if n_bootstrap is not None:
        parts.extend(["-o", f"eval.n_bootstrap={n_bootstrap}"])
    return " ".join(parts)


def check_eda_local_execution_policy(
    *,
    step_scope: EdaStepScope,
    eda_encoder: EncoderName,
    dataset: str,
    backend: ComputeBackendName,
    synthetic: bool,
    force: bool = False,
    skip_cloud: bool = False,
    gpu_installed: bool | None = None,
) -> tuple[bool, str | None]:
    """Guard local in-process EDA extraction (mock-only) and remote end-to-end scope."""
    if step_scope == "end_to_end" and backend in REMOTE_BACKENDS:
        return (
            False,
            f"End-to-end 4-step execution is blocked on remote backend '{backend}'. "
            "Run step 1 (`Extract EDA Embeddings`) and step 3 (`Train Full-Multimodal Teacher`) "
            "separately on remote GPUs, then run steps 2 and 4 locally.",
        )

    if step_scope in {"end_to_end", "embed"} and backend == "local" and eda_encoder != "mock":
        has_gpu = is_eda_gpu_extra_installed() if gpu_installed is None else gpu_installed
        cli_cmd = format_eda_embed_cli_command(
            dataset=dataset,
            encoder=eda_encoder,
            backend="local",
            synthetic=synthetic,
            force=force,
            skip_cloud=skip_cloud,
        )
        if not has_gpu:
            return (
                False,
                f"In-process local extraction is disabled for '{eda_encoder}', and required "
                f"extras ({', '.join(EDA_LOCAL_GPU_PACKAGES)}) are missing. Install via "
                f"`uv sync --extra gpu` and run: `{cli_cmd}` — or switch Backend to "
                f"'colab' or 'aws_spot'.",
            )
        return (
            False,
            f"In-process local extraction is restricted to 'mock' in the Workbench UI. "
            f"Run '{eda_encoder}' locally via CLI: `{cli_cmd}` — or switch Backend to "
            f"'colab' or 'aws_spot'.",
        )
    return True, None


def _load_audit_generic(
    directory: Path,
    filename: str,
    model_cls: type[Any],
    *,
    max_bytes: int,
) -> tuple[str, Any | None, str | None]:
    if directory.is_symlink():
        return ("error", None, f"Refusing symlink directory: {directory}")
    audit_path = directory / filename
    if audit_path.is_symlink():
        return ("error", None, f"Refusing symlink audit file: {audit_path}")
    if not audit_path.exists():
        return ("missing", None, None)
    try:
        obj = read_bounded_json(audit_path, model_cls, max_bytes=max_bytes)
    except (ComputeError, ValueError, OSError) as exc:
        return ("error", None, f"Corrupt or unreadable {filename}: {exc}")
    return ("ok", obj, None)


def load_eda_audit_status(
    embeddings_dir: Path,
    *,
    max_bytes: int = 1_048_576,
) -> tuple[str, EmbeddingAuditReport | None, str | None]:
    return _load_audit_generic(
        embeddings_dir,
        EMBEDDING_AUDIT_FILENAME,
        EmbeddingAuditReport,
        max_bytes=max_bytes,
    )


def load_norm_audit_status(
    normalized_dir: Path,
    *,
    max_bytes: int = 1_048_576,
) -> tuple[str, NormalizationAuditReport | None, str | None]:
    return _load_audit_generic(
        normalized_dir,
        NORMALIZATION_AUDIT_FILENAME,
        NormalizationAuditReport,
        max_bytes=max_bytes,
    )


def load_teacher_audit_status(
    teacher_dir: Path,
    *,
    max_bytes: int = 4_194_304,
) -> tuple[str, TeacherAuditReport | None, str | None]:
    return _load_audit_generic(
        teacher_dir,
        TEACHER_AUDIT_FILENAME,
        TeacherAuditReport,
        max_bytes=max_bytes,
    )


def compute_marginal_eda_lift_kpis(
    bootstrap_rows: tuple[BootstrapComparisonResult, ...],
    *,
    protocol: SplitProtocol,
    checkpoint_type: str = "vk",
    reference_model: str = "multimodal_teacher",
    metric: str = "auroc",
) -> list[dict[str, Any]]:
    """Extract marginal EDA lift (full_multimodal - multimodal) rows for arousal/valence/stress."""
    matching = [
        r
        for r in bootstrap_rows
        if r.protocol == protocol
        and r.checkpoint_type == checkpoint_type
        and r.reference_model == reference_model
        and r.metric == metric
    ]
    matching.sort(key=lambda r: r.target)
    return [
        {
            "target": r.target,
            "delta_obs": r.delta_obs,
            "ci_low": r.ci_low,
            "ci_high": r.ci_high,
            "p_value_one_sided": r.p_value_one_sided,
            "passed": r.passed,
        }
        for r in matching
    ]
