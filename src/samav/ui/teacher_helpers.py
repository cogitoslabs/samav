"""Pure helper functions for Workbench Page 9 (Multimodal & EEG-Only Teacher Training)."""

from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from samav.baselines.schemas import BaselineSummary
from samav.baselines.verifier import BASELINE_SUMMARY_FILENAME
from samav.compute.runtime import load_optional_torch, read_bounded_json
from samav.config.schema import (
    CheckpointType,
    ComputeBackendName,
    EncoderName,
    SplitProtocol,
    TeacherTrainerName,
)
from samav.errors import ComputeError
from samav.splits.verifier import MANIFEST_VERIFY_COLUMNS
from samav.teacher.schemas import (
    CHECKPOINT_TYPES,
    HISTORY_FILENAME,
    LATENTS_FILENAME,
    OOF_FILENAME,
    TEACHER_AUDIT_FILENAME,
    TEACHER_TARGETS,
    TeacherAuditReport,
)
from samav.ui.eeg_embeddings_helpers import (
    StatToken,
    compute_pca_2d,
    default_dry_run_for_backend,
    stat_token,
)

__all__ = [
    "StatToken",
    "build_classical_comparison_figure",
    "build_comparison_rows",
    "build_fold_training_curves_figure",
    "build_oof_pca_figure",
    "cache_tokens_for_teacher",
    "check_local_torch_availability",
    "compute_dual_checkpoint_kpis",
    "compute_oof_pca_projection",
    "default_dry_run_for_backend",
    "format_teacher_cli_command",
    "load_optional_baseline_summary",
    "load_optional_teacher_audit",
    "stat_token",
]


def cache_tokens_for_teacher(
    *,
    teacher_dir: Path,
    processed_dir: Path,
    splits_dir: Path,
    protocols: tuple[SplitProtocol, ...],
    peer_eeg_only_dir: Path | None = None,
    baselines_dir: Path | None = None,
) -> tuple[StatToken, ...]:
    """Return lstat()-based cache invalidation tokens for all Page 9 inputs."""
    tokens: list[StatToken] = [
        stat_token("audit", teacher_dir / TEACHER_AUDIT_FILENAME),
        stat_token("oof", teacher_dir / OOF_FILENAME),
        stat_token("latents", teacher_dir / LATENTS_FILENAME),
        stat_token("history", teacher_dir / HISTORY_FILENAME),
        stat_token("manifest", processed_dir / "manifest.parquet"),
    ]
    for proto in protocols:
        tokens.append(stat_token(f"split_{proto}", splits_dir / f"{proto}.parquet"))
    if peer_eeg_only_dir is not None:
        tokens.append(stat_token("peer_eeg_audit", peer_eeg_only_dir / TEACHER_AUDIT_FILENAME))
    if baselines_dir is not None:
        tokens.append(stat_token("baselines_summary", baselines_dir / BASELINE_SUMMARY_FILENAME))
    return tuple(tokens)


def format_teacher_cli_command(
    *,
    dataset: str,
    mode: str,
    trainer: TeacherTrainerName,
    eeg_encoder: EncoderName,
    ppg_encoder: EncoderName,
    eda_encoder: EncoderName | None = None,
    backend: ComputeBackendName,
    synthetic: bool,
    force: bool = False,
    skip_cloud: bool = False,
) -> str:
    """Format the exact reproducible `samav teacher train` CLI command."""
    prefix = (
        "uv run --frozen --extra gpu samav teacher train"
        if trainer == "torch"
        else "uv run samav teacher train"
    )
    parts = [
        prefix,
        dataset,
        "--mode",
        mode,
        "--trainer",
        trainer,
        "--eeg-encoder",
        eeg_encoder,
    ]
    if mode in {"multimodal", "full_multimodal", "all"}:
        parts.extend(["--ppg-encoder", ppg_encoder])
    if mode == "full_multimodal" or (mode == "all" and eda_encoder is not None):
        parts.extend(["--eda-encoder", eda_encoder or "edamame"])
    parts.extend(["--backend", backend])
    if synthetic:
        parts.append("--synthetic")
    if force:
        parts.append("--force")
    if skip_cloud:
        parts.append("--skip-cloud")
    return " ".join(parts)


def check_local_torch_availability(
    *,
    dataset: str,
    mode: str,
    trainer: TeacherTrainerName,
    eeg_encoder: EncoderName,
    ppg_encoder: EncoderName,
    eda_encoder: EncoderName | None = None,
    backend: ComputeBackendName,
    synthetic: bool,
    dry_run: bool,
    torch_available: bool | None = None,
) -> tuple[bool, str | None]:
    """Return (can_run, warning_message) guarding local torch execution without tracebacks."""
    if trainer != "torch" or backend != "local" or dry_run:
        return True, None
    has_torch = (load_optional_torch() is not None) if torch_available is None else torch_available
    if has_torch:
        return True, None
    cli_cmd = format_teacher_cli_command(
        dataset=dataset,
        mode=mode,
        trainer="torch",
        eeg_encoder=eeg_encoder,
        ppg_encoder=ppg_encoder,
        eda_encoder=eda_encoder,
        backend="local",
        synthetic=synthetic,
    )
    return (
        False,
        "PyTorch (`[gpu]` extra) is not installed in this environment. "
        f"Install via `uv sync --extra gpu` and run: `{cli_cmd}` — "
        "or switch Trainer to `mock` or Backend to `colab` / `aws_spot`.",
    )


def load_optional_teacher_audit(
    teacher_dir: Path,
    *,
    max_bytes: int = 4_194_304,
) -> TeacherAuditReport | None:
    """Load teacher_audit.json if present and valid; return None if missing or invalid."""
    audit_path = teacher_dir / TEACHER_AUDIT_FILENAME
    if not audit_path.is_file() or audit_path.is_symlink():
        return None
    try:
        return read_bounded_json(audit_path, TeacherAuditReport, max_bytes=max_bytes)
    except ComputeError:
        return None


def load_optional_baseline_summary(
    baselines_dir: Path,
    *,
    max_bytes: int = 4_194_304,
) -> BaselineSummary | None:
    """Load P1-S06 baseline_summary.json if present and valid; return None otherwise."""
    summary_path = baselines_dir / BASELINE_SUMMARY_FILENAME
    if not summary_path.is_file() or summary_path.is_symlink():
        return None
    try:
        return read_bounded_json(summary_path, BaselineSummary, max_bytes=max_bytes)
    except ComputeError:
        return None


def compute_dual_checkpoint_kpis(report: TeacherAuditReport) -> dict[str, Any]:
    """Extract Bi-Disjoint & LOSO dual-checkpoint KPIs and V_K-vs-Final optimism deltas."""

    def _mean_metric(proto: SplitProtocol, ckpt: CheckpointType, attr: str) -> float | None:
        vals = [
            float(getattr(m, attr))
            for m in report.metrics
            if m.protocol == proto and m.checkpoint_type == ckpt
        ]
        return float(np.mean(vals)) if vals else None

    bi_vk_auroc = _mean_metric("bi_disjoint", "vk", "auroc")
    bi_final_auroc = _mean_metric("bi_disjoint", "final", "auroc")
    bi_vk_f1 = _mean_metric("bi_disjoint", "vk", "macro_f1")
    bi_final_f1 = _mean_metric("bi_disjoint", "final", "macro_f1")

    loso_vk_auroc = _mean_metric("loso", "vk", "auroc")
    loso_final_auroc = _mean_metric("loso", "final", "auroc")
    loso_vk_f1 = _mean_metric("loso", "vk", "macro_f1")
    loso_final_f1 = _mean_metric("loso", "final", "macro_f1")

    bi_delta = (
        bi_vk_auroc - bi_final_auroc
        if (bi_vk_auroc is not None and bi_final_auroc is not None)
        else None
    )
    loso_delta = (
        loso_vk_auroc - loso_final_auroc
        if (loso_vk_auroc is not None and loso_final_auroc is not None)
        else None
    )
    return {
        "passed": report.passed,
        "param_count": report.param_count,
        "bi_vk_auroc": bi_vk_auroc,
        "bi_final_auroc": bi_final_auroc,
        "bi_vk_f1": bi_vk_f1,
        "bi_final_f1": bi_final_f1,
        "bi_optimism_delta": bi_delta,
        "loso_vk_auroc": loso_vk_auroc,
        "loso_final_auroc": loso_final_auroc,
        "loso_vk_f1": loso_vk_f1,
        "loso_final_f1": loso_final_f1,
        "loso_optimism_delta": loso_delta,
        "pooled_std_vk": report.latent_median_std_by_checkpoint["vk"],
        "pooled_std_final": report.latent_median_std_by_checkpoint["final"],
        "min_fold_std_vk": report.latent_min_fold_median_std_by_checkpoint["vk"],
        "min_fold_std_final": report.latent_min_fold_median_std_by_checkpoint["final"],
    }


def build_comparison_rows(
    *,
    protocol: SplitProtocol,
    metric_name: str,
    multimodal_report: TeacherAuditReport | None,
    eeg_only_report: TeacherAuditReport | None,
    baseline_summary: BaselineSummary | None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Join Multimodal Teacher, EEG-Only Teacher, and P1-S06 Classical Baseline metrics."""
    rows: list[dict[str, Any]] = []
    missing_notes: list[str] = []

    if multimodal_report is not None:
        for ckpt in CHECKPOINT_TYPES:
            label = f"Multimodal Teacher ({ckpt.upper()})"
            for m in multimodal_report.metrics:
                if m.protocol == protocol and m.checkpoint_type == ckpt:
                    rows.append(
                        {
                            "series": label,
                            "target": m.target,
                            "value": float(getattr(m, metric_name)),
                        }
                    )
    else:
        missing_notes.append("Multimodal Teacher audit not found.")

    if eeg_only_report is not None:
        for ckpt in CHECKPOINT_TYPES:
            label = f"EEG-Only Teacher ({ckpt.upper()})"
            for m in eeg_only_report.metrics:
                if m.protocol == protocol and m.checkpoint_type == ckpt:
                    rows.append(
                        {
                            "series": label,
                            "target": m.target,
                            "value": float(getattr(m, metric_name)),
                        }
                    )
    else:
        missing_notes.append(
            "EEG-Only Teacher artifacts not yet trained; "
            "run with `--mode eeg_only` or `--mode all`."
        )

    if baseline_summary is not None:
        for entry in baseline_summary.entries:
            if entry.protocol == protocol:
                rows.append(
                    {
                        "series": f"Classical ({entry.model_name})",
                        "target": entry.target,
                        "value": float(getattr(entry, metric_name)),
                    }
                )
    else:
        missing_notes.append(
            "P1-S06 classical baseline summary not found; run `samav baselines run` to compare."
        )

    return rows, missing_notes


def build_classical_comparison_figure(
    rows: list[dict[str, Any]],
    *,
    protocol: SplitProtocol,
    metric_label: str,
) -> Any:
    """Build grouped Plotly bar chart comparing Teachers vs. P1-S06 Classical Baselines."""
    import plotly.graph_objects as go

    fig = go.Figure()
    series_order = list(dict.fromkeys(str(r["series"]) for r in rows))
    for series_name in series_order:
        by_target = {
            str(r["target"]): float(r["value"]) for r in rows if str(r["series"]) == series_name
        }
        fig.add_trace(
            go.Bar(
                name=series_name,
                x=list(TEACHER_TARGETS),
                y=[by_target.get(t, 0.0) for t in TEACHER_TARGETS],
            )
        )
    fig.update_layout(
        title=f"{metric_label} by target ({protocol})",
        barmode="group",
        xaxis_title="Target",
        yaxis_title=metric_label,
        yaxis={"range": [0.0, 1.0]},
        height=380,
        margin={"l": 20, "r": 20, "t": 45, "b": 40},
    )
    return fig


def build_fold_training_curves_figure(
    history_rows: list[dict[str, Any]],
    *,
    protocol: SplitProtocol,
    fold_id: int,
    vk_epoch: int,
) -> Any:
    """Build Plotly figure showing train_loss, val_loss, and val_auroc_mean with vk_epoch marker."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    ordered = sorted(history_rows, key=lambda r: int(r["epoch"]))
    epochs = [int(r["epoch"]) for r in ordered]
    train_loss = [float(r["train_loss"]) for r in ordered]
    val_loss = [float(r["val_loss"]) for r in ordered]
    val_auroc = [float(r["val_auroc_mean"]) for r in ordered]

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Scatter(x=epochs, y=train_loss, mode="lines+markers", name="Train loss"),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(x=epochs, y=val_loss, mode="lines+markers", name="Val loss"),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=epochs,
            y=val_auroc,
            mode="lines+markers",
            name="Val AUROC (mean)",
            line={"dash": "dot"},
        ),
        secondary_y=True,
    )
    fig.add_vline(
        x=vk_epoch,
        line_dash="dash",
        line_color="green",
        annotation_text=f"V_K (epoch {vk_epoch})",
        annotation_position="top right",
    )
    fig.update_layout(
        title=f"Training & validation curves ({protocol}, fold {fold_id})",
        xaxis_title="Epoch",
        height=360,
        margin={"l": 20, "r": 20, "t": 45, "b": 40},
    )
    fig.update_yaxes(title_text="BCE loss", secondary_y=False)
    fig.update_yaxes(title_text="Validation AUROC", range=[0.0, 1.0], secondary_y=True)
    return fig


def compute_oof_pca_projection(
    *,
    latents_path: Path,
    manifest_path: Path,
    latent_dim: int,
    protocol: SplitProtocol,
    checkpoint_type: CheckpointType,
    fold_scope: int | str,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], tuple[float, float]]:
    """Filter teacher_latents.parquet to role=='test', join manifest metadata, and run 2D PCA."""
    lat_tbl = pq.read_table(latents_path)
    man_tbl = pq.read_table(manifest_path, columns=list(MANIFEST_VERIFY_COLUMNS))

    man_by_wid: dict[int, dict[str, Any]] = {}
    for row in man_tbl.to_pylist():
        man_by_wid[int(row["window_id"])] = {
            "quadrant": str(row["quadrant"]),
            "valence_bin": str(int(row["valence_bin"])),
            "arousal_bin": str(int(row["arousal_bin"])),
            "subject_id": str(row["subject_id"]),
        }

    protos = lat_tbl.column("protocol").to_pylist()
    fids = [int(v) for v in lat_tbl.column("fold_id").to_pylist()]
    ckpts = lat_tbl.column("checkpoint_type").to_pylist()
    roles = lat_tbl.column("role").to_pylist()
    wids = [int(v) for v in lat_tbl.column("window_id").to_pylist()]
    sids = lat_tbl.column("subject_id").to_pylist()

    keep_idxs: list[int] = []
    for idx, (p, f, ck, role) in enumerate(zip(protos, fids, ckpts, roles, strict=True)):
        if str(p) != protocol or str(ck) != checkpoint_type or str(role) != "test":
            continue
        if isinstance(fold_scope, int) and f != fold_scope:
            continue
        keep_idxs.append(idx)

    if len(keep_idxs) < 2:
        msg = (
            f"Not enough OOF test rows ({len(keep_idxs)}) for 2D PCA "
            f"(protocol={protocol}, ckpt={checkpoint_type}, fold_scope={fold_scope})"
        )
        raise ValueError(msg)

    lt_cols = [
        lat_tbl.column(f"lt_{d}").to_numpy(zero_copy_only=False)[keep_idxs]
        for d in range(latent_dim)
    ]
    mat = np.column_stack(lt_cols).astype(np.float32, copy=False)
    coords, ratios = compute_pca_2d(mat, seed=seed)

    points: list[dict[str, Any]] = []
    for pos, row_idx in enumerate(keep_idxs):
        wid = wids[row_idx]
        meta = man_by_wid.get(
            wid,
            {
                "quadrant": "unknown",
                "valence_bin": "unknown",
                "arousal_bin": "unknown",
                "subject_id": str(sids[row_idx]),
            },
        )
        points.append(
            {
                "pc1": float(coords[pos, 0]),
                "pc2": float(coords[pos, 1]),
                "window_id": wid,
                "fold_id": fids[row_idx],
                "subject_id": str(sids[row_idx]),
                "quadrant": meta["quadrant"],
                "valence_bin": meta["valence_bin"],
                "arousal_bin": meta["arousal_bin"],
            }
        )
    return points, ratios


def build_oof_pca_figure(
    points: list[dict[str, Any]],
    *,
    explained_ratios: tuple[float, float],
    color_by: str,
    title: str,
) -> Any:
    """Build 2D Plotly scatter figure for OOF Teacher latent vectors L_T."""
    import plotly.graph_objects as go

    fig = go.Figure()
    groups: dict[str, list[dict[str, Any]]] = {}
    for pt in points:
        groups.setdefault(str(pt.get(color_by, "unknown")), []).append(pt)
    for grp in sorted(groups):
        grp_pts = groups[grp]
        fig.add_trace(
            go.Scatter(
                x=[p["pc1"] for p in grp_pts],
                y=[p["pc2"] for p in grp_pts],
                mode="markers",
                name=grp,
                marker={"size": 6, "opacity": 0.78},
                text=[
                    f"win={p['window_id']} fold={p['fold_id']} subj={p['subject_id']}"
                    for p in grp_pts
                ],
            )
        )
    fig.update_layout(
        title=title,
        xaxis_title=f"PC1 ({explained_ratios[0] * 100:.1f}% var)",
        yaxis_title=f"PC2 ({explained_ratios[1] * 100:.1f}% var)",
        height=420,
        margin={"l": 20, "r": 20, "t": 45, "b": 40},
    )
    return fig
