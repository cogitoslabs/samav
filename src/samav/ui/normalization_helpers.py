"""Pure helper functions for Workbench Page 8 (08_baseline_normalization.py)."""

from pathlib import Path
from typing import Any, Literal

import numpy as np
import pyarrow.parquet as pq
from numpy.typing import NDArray

from samav.config.schema import EmbeddingModality, EncoderName, SplitProtocol
from samav.embeddings.base import (
    BASELINE_EMBEDDINGS_FILENAME,
    EMBEDDING_AUDIT_FILENAME,
    WINDOW_EMBEDDINGS_FILENAME,
)
from samav.embeddings.verifier import extract_embedding_matrix, read_bounded_parquet
from samav.errors import NormalizationError
from samav.normalization.fold_scaler import apply_fold_zscore
from samav.normalization.schemas import (
    FOLD_STATS_FILENAME,
    NORMALIZATION_AUDIT_FILENAME,
    SUBJECT_CENTROIDS_FILENAME,
    WINDOW_EMBEDDINGS_CENTERED_FILENAME,
    NormalizationAuditReport,
)
from samav.ui.eeg_embeddings_helpers import (
    StatToken as StatToken,
)
from samav.ui.eeg_embeddings_helpers import (
    compute_pca_2d as compute_pca_2d,
)
from samav.ui.eeg_embeddings_helpers import (
    resolve_ui_repo_root as resolve_ui_repo_root,
)
from samav.ui.eeg_embeddings_helpers import (
    stat_token as stat_token,
)

ModalityOption = Literal["eeg", "ppg", "eda", "all"]
PcaColorOption = Literal["subject_id", "quadrant", "arousal_bin", "valence_bin"]


def cache_tokens_for_normalization(
    *,
    normalized_dir: Path,
    embeddings_dir: Path,
    processed_dir: Path,
    splits_dir: Path,
    protocol: SplitProtocol,
) -> tuple[StatToken, ...]:
    """Return lstat()-based cache invalidation tokens for all Page 8 input artifacts."""
    return (
        stat_token("raw_win", embeddings_dir / WINDOW_EMBEDDINGS_FILENAME),
        stat_token("raw_base", embeddings_dir / BASELINE_EMBEDDINGS_FILENAME),
        stat_token("emb_audit", embeddings_dir / EMBEDDING_AUDIT_FILENAME),
        stat_token("centered_win", normalized_dir / WINDOW_EMBEDDINGS_CENTERED_FILENAME),
        stat_token("centroids", normalized_dir / SUBJECT_CENTROIDS_FILENAME),
        stat_token("fold_stats", normalized_dir / FOLD_STATS_FILENAME),
        stat_token("norm_audit", normalized_dir / NORMALIZATION_AUDIT_FILENAME),
        stat_token("manifest", processed_dir / "manifest.parquet"),
        stat_token("split", splits_dir / f"{protocol}.parquet"),
    )


def format_norm_cli_command(
    *,
    dataset: str,
    modality: ModalityOption,
    eeg_encoder: EncoderName,
    ppg_encoder: EncoderName,
    eda_encoder: EncoderName | None = None,
    synthetic: bool,
    force: bool = False,
    skip_cloud: bool = False,
) -> str:
    """Format the exact reproducible `samav norm run` CLI command matching UI controls."""
    parts = [
        "uv run samav norm run",
        dataset,
        "--modality",
        modality,
        "--eeg-encoder",
        eeg_encoder,
        "--ppg-encoder",
        ppg_encoder,
    ]
    if eda_encoder is not None:
        parts.extend(["--eda-encoder", eda_encoder])
    if synthetic:
        parts.append("--synthetic")
    if force:
        parts.append("--force")
    if skip_cloud:
        parts.append("--skip-cloud")
    return " ".join(parts)


def format_norm_empty_state_message(
    *,
    dataset: str,
    modality: EmbeddingModality,
    encoder: EncoderName,
    synthetic: bool,
) -> str:
    """Build actionable empty-state guidance when normalized artifacts are absent."""
    mode = "synthetic" if synthetic else "real"
    eeg_enc: EncoderName = encoder if modality == "eeg" else ("mock" if synthetic else "luna")
    ppg_enc: EncoderName = encoder if modality == "ppg" else ("mock" if synthetic else "normwear2")
    eda_enc: EncoderName | None = encoder if modality == "eda" else None
    cli_cmd = format_norm_cli_command(
        dataset=dataset,
        modality=modality,
        eeg_encoder=eeg_enc,
        ppg_encoder=ppg_enc,
        eda_encoder=eda_enc,
        synthetic=synthetic,
        skip_cloud=True,
    )
    return (
        f"No normalized {mode} outputs found for dataset '{dataset}', modality '{modality}', "
        f"encoder '{encoder}'. Use the sidebar button **Run & verify normalization** "
        f"or run: `{cli_cmd}`"
    )


def build_fold_scale_rows(
    report: NormalizationAuditReport,
    *,
    protocol: SplitProtocol,
) -> list[dict[str, Any]]:
    """Build display rows for the Page 8 Fold-Local Scale Audit Table."""
    rows: list[dict[str, Any]] = []
    for summary in sorted(
        (s for s in report.fold_scale_summaries if s.protocol == protocol),
        key=lambda item: item.fold_id,
    ):
        rows.append(
            {
                "fold_id": summary.fold_id,
                "n_train_windows": summary.n_train_windows,
                "used_fallback": "yes (all_train)" if summary.used_fallback else "no",
                "mean_min": round(summary.mean_min, 5),
                "mean_median": round(summary.mean_median, 5),
                "mean_max": round(summary.mean_max, 5),
                "std_min": round(summary.std_min, 5),
                "std_median": round(summary.std_median, 5),
                "std_max": round(summary.std_max, 5),
                "clamped_dim_count": summary.clamped_dim_count,
            }
        )
    return rows


def load_before_after_pca_bundle(
    *,
    embeddings_dir: Path,
    normalized_dir: Path,
    processed_dir: Path,
    splits_dir: Path,
    embedding_dim: int,
    centered_artifacts_emitted: bool,
    apply_zscore_view: bool,
    protocol: SplitProtocol,
    fold_id: int,
    seed: int,
    max_parquet_bytes: int,
    max_manifest_bytes: int,
) -> tuple[
    list[dict[str, Any]], tuple[float, float], list[dict[str, Any]], tuple[float, float], str
]:
    """Load raw vs. normalized matrices, join manifest & split roles, and compute 2D PCA."""
    raw_tbl = read_bounded_parquet(
        embeddings_dir / WINDOW_EMBEDDINGS_FILENAME,
        max_bytes=max_parquet_bytes,
        label="window_embeddings",
    )
    if centered_artifacts_emitted:
        after_tbl = read_bounded_parquet(
            normalized_dir / WINDOW_EMBEDDINGS_CENTERED_FILENAME,
            max_bytes=max_parquet_bytes,
            label="window_embeddings_centered",
        )
        after_label = "Subject-baseline-centered"
    else:
        after_tbl = raw_tbl
        after_label = "Raw (uncentered)"

    if apply_zscore_view:
        fold_stats_tbl = read_bounded_parquet(
            normalized_dir / FOLD_STATS_FILENAME,
            max_bytes=max_parquet_bytes,
            label="fold_stats",
        )
        after_tbl = apply_fold_zscore(after_tbl, fold_stats_tbl, protocol, fold_id)
        if centered_artifacts_emitted:
            after_label = f"Centered + {protocol} fold {fold_id} z-score"
        else:
            after_label = f"{protocol} fold {fold_id} train-standardized"

    manifest_path = processed_dir / "manifest.parquet"
    if manifest_path.is_symlink() or not manifest_path.is_file():
        msg = f"manifest.parquet missing or symlink: {manifest_path}"
        raise NormalizationError(msg)
    if manifest_path.stat().st_size > max_manifest_bytes:
        msg = f"manifest.parquet exceeds max_manifest_bytes ({max_manifest_bytes})"
        raise NormalizationError(msg)

    manifest_cols = (
        "window_id",
        "subject_id",
        "trial_idx",
        "quadrant",
        "arousal_bin",
        "valence_bin",
    )
    manifest_tbl = pq.read_table(manifest_path, columns=list(manifest_cols))
    for col_name in manifest_cols:
        null_count = int(manifest_tbl.column(col_name).null_count)
        if null_count > 0:
            msg = f"manifest.parquet column {col_name!r} contains {null_count} null value(s)"
            raise NormalizationError(msg)
    manifest_by_wid: dict[int, dict[str, Any]] = {
        int(wid): {
            "window_id": int(wid),
            "subject_id": str(sid),
            "trial_idx": int(t_idx),
            "quadrant": str(quad),
            "arousal_bin": "High (1)" if int(aro) == 1 else "Low (0)",
            "valence_bin": "High (1)" if int(val) == 1 else "Low (0)",
        }
        for wid, sid, t_idx, quad, aro, val in zip(
            manifest_tbl.column("window_id").to_pylist(),
            manifest_tbl.column("subject_id").to_pylist(),
            manifest_tbl.column("trial_idx").to_pylist(),
            manifest_tbl.column("quadrant").to_pylist(),
            manifest_tbl.column("arousal_bin").to_pylist(),
            manifest_tbl.column("valence_bin").to_pylist(),
            strict=True,
        )
    }

    split_tbl = read_bounded_parquet(
        splits_dir / f"{protocol}.parquet",
        max_bytes=max_parquet_bytes,
        label=f"split {protocol}",
    )
    role_by_wid: dict[int, str] = {}
    for fid, wid, role in zip(
        split_tbl.column("fold_id").to_pylist(),
        split_tbl.column("window_id").to_pylist(),
        split_tbl.column("role").to_pylist(),
        strict=True,
    ):
        if int(fid) == fold_id:
            role_by_wid[int(wid)] = str(role)

    raw_wids = [int(v) for v in raw_tbl.column("window_id").to_pylist()]
    meta_rows: list[dict[str, Any]] = []
    for wid in raw_wids:
        base = manifest_by_wid.get(wid)
        if base is None:
            msg = f"window_id={wid} missing from manifest.parquet"
            raise NormalizationError(msg)
        meta_rows.append({**base, "role": role_by_wid.get(wid, "unknown")})

    raw_mat: NDArray[np.float32] = extract_embedding_matrix(raw_tbl, embedding_dim=embedding_dim)
    after_mat: NDArray[np.float32] = extract_embedding_matrix(
        after_tbl,
        embedding_dim=embedding_dim,
    )
    raw_coords, raw_ratios = compute_pca_2d(raw_mat, seed=seed)
    after_coords, after_ratios = compute_pca_2d(after_mat, seed=seed)

    before_rows = [
        {**meta, "pc1": float(raw_coords[i, 0]), "pc2": float(raw_coords[i, 1])}
        for i, meta in enumerate(meta_rows)
    ]
    after_rows = [
        {**meta, "pc1": float(after_coords[i, 0]), "pc2": float(after_coords[i, 1])}
        for i, meta in enumerate(meta_rows)
    ]
    return before_rows, raw_ratios, after_rows, after_ratios, after_label
