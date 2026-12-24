"""Pure helper functions for Workbench Page 7 (07_ppg_embeddings.py)."""

import importlib.util
from pathlib import Path
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from samav.config.schema import ComputeBackendName, EncoderName
from samav.ui.eeg_embeddings_helpers import (
    StatToken as StatToken,
)
from samav.ui.eeg_embeddings_helpers import (
    build_dim_std_figure as build_dim_std_figure,
)
from samav.ui.eeg_embeddings_helpers import (
    build_norm_figure as build_norm_figure,
)
from samav.ui.eeg_embeddings_helpers import (
    build_subject_norm_rows as build_subject_norm_rows,
)
from samav.ui.eeg_embeddings_helpers import (
    cache_tokens_for_embeddings as cache_tokens_for_embeddings,
)
from samav.ui.eeg_embeddings_helpers import (
    compute_pca_2d as compute_pca_2d,
)
from samav.ui.eeg_embeddings_helpers import (
    default_dry_run_for_backend as default_dry_run_for_backend,
)
from samav.ui.eeg_embeddings_helpers import (
    load_window_embeddings_with_manifest,
)
from samav.ui.eeg_embeddings_helpers import (
    resolve_ui_repo_root as resolve_ui_repo_root,
)
from samav.ui.eeg_embeddings_helpers import (
    stat_token as stat_token,
)

PPG_GPU_EXTRA_MODULES: Final[tuple[str, ...]] = (
    "torch",
    "huggingface_hub",
    "safetensors",
    "scipy",
)


def format_arousal_label(value: int | str | None) -> str:
    """Map binary autonomic arousal label (0/1) to a clear display string."""
    if value is None or isinstance(value, bool):
        return "Unknown"
    if isinstance(value, int):
        if value == 1:
            return "High Arousal (1)"
        if value == 0:
            return "Low Arousal (0)"
        return "Unknown"
    normalized = value.strip().lower()
    if normalized in {"1", "high", "high arousal (1)"}:
        return "High Arousal (1)"
    if normalized in {"0", "low", "low arousal (0)"}:
        return "Low Arousal (0)"
    return "Unknown"


def format_ppg_cli_command(
    *,
    dataset: str,
    encoder: EncoderName,
    backend: ComputeBackendName,
    synthetic: bool,
    force: bool = False,
    skip_cloud: bool = False,
) -> str:
    """Format the exact reproducible CLI command matching selected Page 7 UI options."""
    prefix = (
        "uv run --frozen --extra gpu samav embed ppg"
        if encoder == "normwear2"
        else "uv run samav embed ppg"
    )
    parts = [prefix, dataset, "--encoder", encoder, "--backend", backend]
    if synthetic:
        parts.append("--synthetic")
    if force:
        parts.append("--force")
    if skip_cloud:
        parts.append("--skip-cloud")
    return " ".join(parts)


def is_ppg_gpu_extra_installed() -> bool:
    """Probe PPG [gpu] dependencies via find_spec without importing them."""
    return all(importlib.util.find_spec(mod) is not None for mod in PPG_GPU_EXTRA_MODULES)


def check_ppg_local_execution_policy(
    *,
    encoder: EncoderName,
    dataset: str,
    synthetic: bool,
    force: bool = False,
    skip_cloud: bool = False,
    gpu_installed: bool | None = None,
) -> tuple[bool, str | None]:
    """Allow in-process UI extraction only for mock; guide users for local normwear2."""
    if encoder == "mock":
        return True, None
    has_gpu = is_ppg_gpu_extra_installed() if gpu_installed is None else gpu_installed
    cli_cmd = format_ppg_cli_command(
        dataset=dataset,
        encoder=encoder,
        backend="local",
        synthetic=synthetic,
        force=force,
        skip_cloud=skip_cloud,
    )
    if not has_gpu:
        missing_list = ", ".join(PPG_GPU_EXTRA_MODULES)
        return (
            False,
            f"In-process local extraction is disabled for encoder '{encoder}' to avoid freezing "
            f"the UI, and '[gpu]' extras ({missing_list}) are not installed in this "
            f"environment. Run via CLI after installing extras (`uv sync --extra gpu`): "
            f"`{cli_cmd}` — or switch the Backend selector to 'colab' or 'aws_spot'.",
        )
    return (
        False,
        f"In-process local extraction is restricted to 'mock' in the Workbench UI. "
        f"Run '{encoder}' locally via CLI: `{cli_cmd}` — or switch Backend to "
        f"'colab' or 'aws_spot'.",
    )


def format_ppg_empty_state_message(
    *,
    dataset: str,
    encoder: EncoderName,
    synthetic: bool,
) -> str:
    """Build actionable empty-state guidance when cached PPG embeddings are absent."""
    mode = "synthetic" if synthetic else "real"
    if synthetic:
        cli_cmd = format_ppg_cli_command(
            dataset=dataset,
            encoder=encoder,
            backend="local",
            synthetic=True,
            skip_cloud=True,
        )
        if encoder == "normwear2":
            return (
                f"No cached {mode} PPG embeddings found for dataset '{dataset}' with encoder "
                f"'{encoder}'. Synthetic runs are local-only (remote GPU backends reject "
                f"`--synthetic`). Run locally with `[gpu]` extras: `{cli_cmd}` — or switch "
                f"Encoder to 'mock' for offline CPU extraction."
            )
    else:
        backend: ComputeBackendName = "local" if encoder == "mock" else "colab"
        cli_cmd = format_ppg_cli_command(
            dataset=dataset,
            encoder=encoder,
            backend=backend,
            synthetic=False,
            skip_cloud=encoder == "mock",
        )
        if backend == "colab":
            cli_cmd = f"{cli_cmd} -o compute.gdrive_cache_dir=/content/drive/MyDrive/samav_cache"
    return (
        f"No cached {mode} PPG embeddings found for dataset '{dataset}' with encoder '{encoder}'. "
        f"Use the sidebar button **Extract & verify PPG embeddings** or run: `{cli_cmd}`"
    )


def load_ppg_window_embeddings_with_manifest(
    *,
    embeddings_dir: Path,
    processed_dir: Path,
    embedding_dim: int,
    max_parquet_bytes: int = 268_435_456,
    max_manifest_bytes: int = 2_097_152,
) -> tuple[NDArray[np.float32], list[dict[str, Any]], NDArray[np.float64]]:
    """Load PPG window embeddings joined with manifest arousal_bin and quadrant."""
    return load_window_embeddings_with_manifest(
        embeddings_dir=embeddings_dir,
        processed_dir=processed_dir,
        embedding_dim=embedding_dim,
        max_parquet_bytes=max_parquet_bytes,
        max_manifest_bytes=max_manifest_bytes,
        include_arousal=True,
        arousal_formatter=format_arousal_label,
    )
