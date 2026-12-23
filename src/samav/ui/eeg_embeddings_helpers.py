"""Pure helper functions for Workbench Page 6 (06_eeg_embeddings.py)."""

import importlib.util
from pathlib import Path
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray
from sklearn.decomposition import PCA

from samav.config.schema import ComputeBackendName, EncoderName
from samav.embeddings.base import (
    BASELINE_EMBEDDINGS_FILENAME,
    EMBEDDING_AUDIT_FILENAME,
    WINDOW_EMBEDDINGS_FILENAME,
    EmbeddingAuditReport,
)
from samav.embeddings.verifier import read_bounded_parquet

REMOTE_BACKENDS: Final[frozenset[ComputeBackendName]] = frozenset({"colab", "aws_spot"})
StatToken = tuple[str, bool, int | None, int | None]


def stat_token(label: str, path: Path) -> StatToken:
    """Return lstat()-based cache invalidation token without following symlinks."""
    try:
        st_res = path.lstat()
    except OSError:
        return (label, False, None, None)
    return (label, path.is_symlink(), st_res.st_mtime_ns, st_res.st_size)


def cache_tokens_for_embeddings(
    embeddings_dir: Path,
    processed_dir: Path,
) -> tuple[StatToken, ...]:
    """Return cache invalidation tokens for all embedding cache + manifest artifacts."""
    return (
        stat_token("win", embeddings_dir / WINDOW_EMBEDDINGS_FILENAME),
        stat_token("base", embeddings_dir / BASELINE_EMBEDDINGS_FILENAME),
        stat_token("audit", embeddings_dir / EMBEDDING_AUDIT_FILENAME),
        stat_token("manifest", processed_dir / "manifest.parquet"),
    )


def default_dry_run_for_backend(backend: ComputeBackendName) -> bool:
    """Default dry-run to True for remote GPU backends (cost safety) and False for local."""
    return backend in REMOTE_BACKENDS


def format_cli_command(
    *,
    dataset: str,
    encoder: EncoderName,
    backend: ComputeBackendName,
    synthetic: bool,
    force: bool = False,
    skip_cloud: bool = False,
) -> str:
    """Format the exact reproducible CLI command matching the selected UI options."""
    prefix = (
        "uv run --frozen --extra gpu samav embed eeg"
        if encoder in {"luna", "reve"}
        else "uv run samav embed eeg"
    )
    parts = [prefix, dataset, "--encoder", encoder, "--backend", backend]
    if synthetic:
        parts.append("--synthetic")
    if force:
        parts.append("--force")
    if skip_cloud:
        parts.append("--skip-cloud")
    return " ".join(parts)


def is_gpu_extra_installed() -> bool:
    """Probe torch and braindecode availability via find_spec without importing them."""
    return (
        importlib.util.find_spec("torch") is not None
        and importlib.util.find_spec("braindecode") is not None
    )


def check_local_execution_policy(
    *,
    encoder: EncoderName,
    dataset: str,
    synthetic: bool,
    force: bool = False,
    skip_cloud: bool = False,
    gpu_installed: bool | None = None,
) -> tuple[bool, str | None]:
    """Allow in-process UI extraction only for mock; guide users for local luna/reve."""
    if encoder == "mock":
        return True, None
    has_gpu = is_gpu_extra_installed() if gpu_installed is None else gpu_installed
    cli_cmd = format_cli_command(
        dataset=dataset,
        encoder=encoder,
        backend="local",
        synthetic=synthetic,
        force=force,
        skip_cloud=skip_cloud,
    )
    if not has_gpu:
        return (
            False,
            f"In-process local extraction is disabled for encoder '{encoder}' to avoid freezing "
            f"the UI, and '[gpu]' extras (torch, braindecode) are not installed in this "
            f"environment. Run via CLI after installing extras (`uv sync --extra gpu`): "
            f"`{cli_cmd}` — or switch the Backend selector to 'colab' or 'aws_spot'.",
        )
    return (
        False,
        f"In-process local extraction is restricted to 'mock' in the Workbench UI. "
        f"Run '{encoder}' locally via CLI: `{cli_cmd}` — or switch Backend to "
        f"'colab' or 'aws_spot'.",
    )


def format_empty_state_message(
    *,
    dataset: str,
    encoder: EncoderName,
    synthetic: bool,
) -> str:
    """Build actionable empty-state guidance when cached embeddings are absent."""
    mode = "synthetic" if synthetic else "real"
    cli_cmd = format_cli_command(
        dataset=dataset,
        encoder=encoder,
        backend="local" if encoder == "mock" else "colab",
        synthetic=synthetic,
        skip_cloud=encoder == "mock",
    )
    return (
        f"No cached {mode} EEG embeddings found for dataset '{dataset}' with encoder '{encoder}'. "
        f"Use the sidebar button **Extract & Verify EEG Embeddings** or run: `{cli_cmd}`"
    )


def compute_pca_2d(
    embeddings: NDArray[np.float32],
    *,
    seed: int = 42,
) -> tuple[NDArray[np.float64], tuple[float, float]]:
    """Compute deterministic 2D PCA coordinates and explained-variance ratios."""
    mat = np.asarray(embeddings, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[0] < 2 or mat.shape[1] < 2:
        msg = f"PCA requires at least 2 rows and 2 dimensions, got shape {mat.shape}"
        raise ValueError(msg)
    pca = PCA(n_components=2, random_state=seed)
    coords = np.asarray(pca.fit_transform(mat), dtype=np.float64)
    ratios = pca.explained_variance_ratio_
    return coords, (float(ratios[0]), float(ratios[1]))


def load_window_embeddings_with_manifest(
    *,
    embeddings_dir: Path,
    processed_dir: Path,
    embedding_dim: int,
    max_parquet_bytes: int = 268_435_456,
    max_manifest_bytes: int = 2_097_152,
) -> tuple[NDArray[np.float32], list[dict[str, Any]], NDArray[np.float64]]:
    """Load window embeddings aligned with manifest quadrant and compute per-dim std."""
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
    quad_by_wid = {
        int(wid): str(quad)
        for wid, quad in zip(
            man_tbl.column("window_id").to_pylist(),
            man_tbl.column("quadrant").to_pylist(),
            strict=True,
        )
    }
    cols = [win_tbl.column(f"emb_{i}").to_numpy(zero_copy_only=False) for i in range(embedding_dim)]
    matrix = np.ascontiguousarray(np.column_stack(cols), dtype=np.float32)
    dim_stds = np.std(matrix.astype(np.float64, copy=False), axis=0)

    wids = [int(v) for v in win_tbl.column("window_id").to_pylist()]
    sids = [str(v) for v in win_tbl.column("subject_id").to_pylist()]
    trials = [int(v) for v in win_tbl.column("trial_idx").to_pylist()]
    w_idxs = [int(v) for v in win_tbl.column("window_idx").to_pylist()]
    meta_rows: list[dict[str, Any]] = [
        {
            "window_id": wid,
            "subject_id": sid,
            "trial_idx": t_idx,
            "window_idx": w_idx,
            "quadrant": quad_by_wid.get(wid, "UNKNOWN"),
        }
        for wid, sid, t_idx, w_idx in zip(wids, sids, trials, w_idxs, strict=True)
    ]
    return matrix, meta_rows, np.asarray(dim_stds, dtype=np.float64)


def build_subject_norm_rows(report: EmbeddingAuditReport) -> list[dict[str, Any]]:
    """Flatten EmbeddingAuditReport.subject_summaries into displayable row dicts."""
    return [
        {
            "subject_id": s.subject_id,
            "window_count": s.window_count,
            "baseline_count": s.baseline_count,
            "window_l2_norm_mean": s.window_l2_norm_mean,
            "window_l2_norm_std": s.window_l2_norm_std,
            "baseline_l2_norm_mean": s.baseline_l2_norm_mean,
            "baseline_window_centroid_cosine": s.baseline_window_centroid_cosine,
            "baseline_window_norm_ratio": s.baseline_window_norm_ratio,
        }
        for s in report.subject_summaries
    ]
