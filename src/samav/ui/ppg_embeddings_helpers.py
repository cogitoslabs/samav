"""Pure helper functions for Workbench Page 7 (07_ppg_embeddings.py)."""

import importlib.util
from pathlib import Path
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from samav.config.schema import ComputeBackendName, EncoderName
from samav.embeddings.base import WINDOW_EMBEDDINGS_FILENAME
from samav.embeddings.verifier import read_bounded_parquet
from samav.ui.eeg_embeddings_helpers import (
    StatToken as StatToken,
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
    cli_cmd = format_ppg_cli_command(
        dataset=dataset,
        encoder=encoder,
        backend="local" if encoder == "mock" else "colab",
        synthetic=synthetic,
        skip_cloud=encoder == "mock",
    )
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
    win_tbl = read_bounded_parquet(
        embeddings_dir / WINDOW_EMBEDDINGS_FILENAME,
        max_bytes=max_parquet_bytes,
        label="window_embeddings",
    )
    man_tbl = read_bounded_parquet(
        processed_dir / "manifest.parquet",
        max_bytes=max_manifest_bytes,
        label="manifest",
    )
    man_names = set(man_tbl.schema.names)
    man_wids = [int(v) for v in man_tbl.column("window_id").to_pylist()]
    man_quads = (
        [str(v) for v in man_tbl.column("quadrant").to_pylist()]
        if "quadrant" in man_names
        else ["UNKNOWN"] * len(man_wids)
    )
    man_arousals: list[int | str | None] = (
        man_tbl.column("arousal_bin").to_pylist()
        if "arousal_bin" in man_names
        else [None] * len(man_wids)
    )
    labels_by_wid: dict[int, tuple[str, str]] = {
        wid: (format_arousal_label(arousal), quad)
        for wid, arousal, quad in zip(man_wids, man_arousals, man_quads, strict=True)
    }

    cols = [win_tbl.column(f"emb_{i}").to_numpy(zero_copy_only=False) for i in range(embedding_dim)]
    matrix = np.ascontiguousarray(np.column_stack(cols), dtype=np.float32)
    dim_stds = np.std(matrix.astype(np.float64, copy=False), axis=0)

    wids = [int(v) for v in win_tbl.column("window_id").to_pylist()]
    sids = [str(v) for v in win_tbl.column("subject_id").to_pylist()]
    trials = [int(v) for v in win_tbl.column("trial_idx").to_pylist()]
    w_idxs = [int(v) for v in win_tbl.column("window_idx").to_pylist()]
    meta_rows: list[dict[str, Any]] = []
    for wid, sid, t_idx, w_idx in zip(wids, sids, trials, w_idxs, strict=True):
        arousal_label, quad_label = labels_by_wid.get(wid, ("Unknown", "UNKNOWN"))
        meta_rows.append(
            {
                "window_id": wid,
                "subject_id": sid,
                "trial_idx": t_idx,
                "window_idx": w_idx,
                "arousal_bin": arousal_label,
                "quadrant": quad_label,
            }
        )
    return matrix, meta_rows, np.asarray(dim_stds, dtype=np.float64)
