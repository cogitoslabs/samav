"""Pure helper functions for Workbench Page 14 (Subject-Identity Linear Probe Audit)."""

from pathlib import Path
from typing import Literal

import plotly.graph_objects as go
import pyarrow as pa

from samav.compute.runtime import read_bounded_json
from samav.config.schema import IdentityProbeModesChoice, SplitProtocol
from samav.errors import ComputeError, EvaluationError
from samav.eval._io import (
    check_not_symlink_dir,
    check_regular_bounded_file,
    read_bounded_eval_parquet_and_sha256,
    validate_arrow_schema_strict,
)
from samav.eval.identity_probe import (
    PER_SUBJECT_RECALL_ARROW_SCHEMA,
    PROBE_METRICS_ARROW_SCHEMA,
)
from samav.eval.schemas import (
    IDENTITY_PROBE_AUDIT_FILENAME,
    PER_SUBJECT_RECALL_FILENAME,
    PROBE_METRICS_FILENAME,
    PROBE_STAGE_ORDER,
    IdentityProbeAuditReport,
    IdentityProbeMetricRow,
    PerSubjectRecallRow,
)
from samav.ui.eeg_embeddings_helpers import StatToken, stat_token

__all__ = [
    "StatToken",
    "build_per_subject_recall_figure",
    "build_suppression_trajectory_figure",
    "cache_tokens_for_identity_probe",
    "format_identity_probe_cli_command",
    "load_identity_probe_artifacts",
    "stat_token",
]

_STAGE_COLORS: dict[str, str] = {
    "raw": "#d62728",
    "normalized": "#ff7f0e",
    "teacher_latent": "#1f77b4",
}
_STAGE_LABELS: dict[str, str] = {
    "raw": "Stage 1: Raw Foundation",
    "normalized": "Stage 2: Centered",
    "teacher_latent": "Stage 3: Teacher L_T",
}


def cache_tokens_for_identity_probe(*, probe_dir: Path) -> tuple[StatToken, ...]:
    """Return lstat()-based cache invalidation tokens for Page 14 identity-probe artifacts."""
    return (
        stat_token("identity_probe_audit", probe_dir / IDENTITY_PROBE_AUDIT_FILENAME),
        stat_token("probe_metrics", probe_dir / PROBE_METRICS_FILENAME),
        stat_token("per_subject_recall", probe_dir / PER_SUBJECT_RECALL_FILENAME),
    )


def format_identity_probe_cli_command(
    *,
    dataset: str = "deap",
    modes: IdentityProbeModesChoice = "all",
    synthetic: bool = True,
    ridge_alpha: float | None = None,
    force: bool = False,
    skip_cloud: bool = False,
) -> str:
    """Format the exact reproducible `samav eval identity-probe` CLI command."""
    parts = [
        "uv run samav eval identity-probe",
        dataset,
        f"--modes {modes}",
    ]
    if synthetic:
        parts.append("--synthetic")
    if force:
        parts.append("--force")
    if skip_cloud:
        parts.append("--skip-cloud")
    if ridge_alpha is not None:
        parts.extend(["-o", f"eval.probe_ridge_alpha={ridge_alpha}"])
    return " ".join(parts)


def load_identity_probe_artifacts(
    probe_dir: Path,
    *,
    max_audit_json_bytes: int = 4_194_304,
    max_parquet_bytes: int = 67_108_864,
    expected_dataset: str | None = None,
    expected_is_synthetic: bool | None = None,
) -> tuple[
    Literal["ok", "missing", "error"],
    IdentityProbeAuditReport | None,
    tuple[IdentityProbeMetricRow, ...],
    tuple[PerSubjectRecallRow, ...],
    str | None,
]:
    """Load persisted identity-probe artifacts, distinguishing 'missing' vs 'error'."""
    try:
        check_not_symlink_dir(probe_dir.parent, label="probe_dir parent")
        check_not_symlink_dir(probe_dir, label="probe_dir")
    except EvaluationError as exc:
        return ("error", None, (), (), str(exc))

    audit_path = probe_dir / IDENTITY_PROBE_AUDIT_FILENAME
    if audit_path.is_symlink():
        return ("error", None, (), (), f"Refusing symlinked audit file: {audit_path}")
    if not audit_path.exists():
        return ("missing", None, (), (), None)

    try:
        check_regular_bounded_file(
            audit_path,
            max_bytes=max_audit_json_bytes,
            label=IDENTITY_PROBE_AUDIT_FILENAME,
        )
        report = read_bounded_json(
            audit_path,
            IdentityProbeAuditReport,
            max_bytes=max_audit_json_bytes,
        )
        if not report.passed:
            msg = f"{IDENTITY_PROBE_AUDIT_FILENAME} records passed=False"
            raise EvaluationError(msg)
        if expected_dataset is not None and report.dataset != expected_dataset:
            msg = f"dataset mismatch: {report.dataset!r} != {expected_dataset!r}"
            raise EvaluationError(msg)
        if expected_is_synthetic is not None and report.is_synthetic != expected_is_synthetic:
            msg = f"is_synthetic mismatch: {report.is_synthetic!r} != {expected_is_synthetic!r}"
            raise EvaluationError(msg)

        metrics_table, metrics_sha = read_bounded_eval_parquet_and_sha256(
            probe_dir / PROBE_METRICS_FILENAME,
            max_bytes=max_parquet_bytes,
            label=PROBE_METRICS_FILENAME,
        )
        recall_table, recall_sha = read_bounded_eval_parquet_and_sha256(
            probe_dir / PER_SUBJECT_RECALL_FILENAME,
            max_bytes=max_parquet_bytes,
            label=PER_SUBJECT_RECALL_FILENAME,
        )
        if metrics_sha != report.probe_metrics_sha256:
            msg = f"{PROBE_METRICS_FILENAME} SHA-256 mismatch"
            raise EvaluationError(msg)
        if recall_sha != report.per_subject_recall_sha256:
            msg = f"{PER_SUBJECT_RECALL_FILENAME} SHA-256 mismatch"
            raise EvaluationError(msg)
        validate_arrow_schema_strict(
            metrics_table, PROBE_METRICS_ARROW_SCHEMA, label=PROBE_METRICS_FILENAME
        )
        validate_arrow_schema_strict(
            recall_table, PER_SUBJECT_RECALL_ARROW_SCHEMA, label=PER_SUBJECT_RECALL_FILENAME
        )
        metric_rows = tuple(
            IdentityProbeMetricRow.model_validate(r) for r in metrics_table.to_pylist()
        )
        recall_rows = tuple(PerSubjectRecallRow.model_validate(r) for r in recall_table.to_pylist())
        if len(metric_rows) != report.probe_metrics_row_count:
            msg = (
                f"{PROBE_METRICS_FILENAME} row count mismatch: "
                f"{len(metric_rows)} != {report.probe_metrics_row_count}"
            )
            raise EvaluationError(msg)
        if len(recall_rows) != report.per_subject_recall_row_count:
            msg = (
                f"{PER_SUBJECT_RECALL_FILENAME} row count mismatch: "
                f"{len(recall_rows)} != {report.per_subject_recall_row_count}"
            )
            raise EvaluationError(msg)
    except (EvaluationError, ComputeError, ValueError, pa.ArrowException, OSError) as exc:
        return ("error", None, (), (), f"Corrupt or unreadable identity-probe artifacts: {exc}")

    return ("ok", report, metric_rows, recall_rows, None)


def build_suppression_trajectory_figure(
    *,
    rows: tuple[IdentityProbeMetricRow, ...],
    protocol: SplitProtocol,
    checkpoint_type: str,
    max_latent_cap: float,
) -> go.Figure:
    """Build stage-ordered bar chart comparing Raw -> Centered -> Teacher L_T balanced accuracy."""
    filtered = sorted(
        [
            r
            for r in rows
            if r.protocol == protocol
            and (r.stage != "teacher_latent" or r.checkpoint_type == checkpoint_type)
        ],
        key=lambda r: (PROBE_STAGE_ORDER[r.stage], r.representation),
    )
    fig = go.Figure()
    if filtered:
        chance_acc = filtered[0].chance_acc
        x_order = [r.representation for r in filtered]
        for stage_key in ("raw", "normalized", "teacher_latent"):
            subset = [r for r in filtered if r.stage == stage_key]
            if not subset:
                continue
            fig.add_trace(
                go.Bar(
                    name=_STAGE_LABELS[stage_key],
                    x=[r.representation for r in subset],
                    y=[r.balanced_acc for r in subset],
                    marker_color=_STAGE_COLORS[stage_key],
                    customdata=[
                        (
                            r.feature_dim,
                            r.top1_acc,
                            r.chance_ratio,
                            r.suppression_vs_raw_eeg,
                            "YES" if r.has_cross_fold_ckpt_confound else "NO",
                        )
                        for r in subset
                    ],
                    hovertemplate=(
                        "Representation: %{x}<br>"
                        "Balanced Acc: %{y:.4f}<br>"
                        "Top-1 Acc: %{customdata[1]:.4f}<br>"
                        "Dim: %{customdata[0]}D<br>"
                        "Chance Ratio: %{customdata[2]:.2f}x<br>"
                        "Supp vs Raw EEG: %{customdata[3]:+.4f}<br>"
                        "Ckpt Confound: %{customdata[4]}<extra>%{fullData.name}</extra>"
                    ),
                )
            )
        fig.add_hline(
            y=chance_acc,
            line_dash="dash",
            line_color="#2ca02c",
            annotation_text=f"Chance (1/N = {chance_acc:.3f})",
            annotation_position="top left",
        )
        fig.add_hline(
            y=max_latent_cap,
            line_dash="dot",
            line_color="#9467bd",
            annotation_text=f"Diagnostic cap ({max_latent_cap:.2f})",
            annotation_position="top right",
        )
        fig.update_xaxes(categoryorder="array", categoryarray=x_order)

    fig.update_layout(
        title=(f"Subject-ID Suppression Trajectory ({protocol}, Stage 3 ckpt={checkpoint_type})"),
        xaxis_title="Representation Stage",
        yaxis_title="Balanced Accuracy (Trial-Disjoint OOF)",
        yaxis={"range": [0.0, 1.08]},
        barmode="group",
        legend_title="Stage",
        height=400,
        margin={"l": 60, "r": 20, "t": 55, "b": 60},
    )
    return fig


def build_per_subject_recall_figure(
    *,
    rows: tuple[PerSubjectRecallRow, ...],
    protocol: SplitProtocol,
    representation: str,
    checkpoint_type: str,
    chance_acc: float,
) -> go.Figure:
    """Build per-subject recall bar chart with top-confused subject hover metadata."""
    filtered = sorted(
        [
            r
            for r in rows
            if r.protocol == protocol
            and r.representation == representation
            and r.checkpoint_type == checkpoint_type
        ],
        key=lambda r: (r.recall, r.subject_id),
    )
    fig = go.Figure()
    if filtered:
        fig.add_trace(
            go.Bar(
                name="Recall",
                x=[r.subject_id for r in filtered],
                y=[r.recall for r in filtered],
                marker_color="#1f77b4",
                customdata=[
                    (
                        r.n_trials,
                        r.n_windows,
                        r.n_correct,
                        r.top_confused_subject_id,
                        r.top_confused_count,
                    )
                    for r in filtered
                ],
                hovertemplate=(
                    "Subject: %{x}<br>"
                    "Recall: %{y:.4f} (%{customdata[2]}/%{customdata[1]})<br>"
                    "Trials: %{customdata[0]}<br>"
                    "Top Confused: %{customdata[3]} (%{customdata[4]})<extra></extra>"
                ),
            )
        )
        fig.add_hline(
            y=chance_acc,
            line_dash="dash",
            line_color="#2ca02c",
            annotation_text=f"Chance ({chance_acc:.3f})",
            annotation_position="top left",
        )
    fig.update_layout(
        title=(f"Per-Subject Recall ({protocol} / {representation} / ckpt={checkpoint_type})"),
        xaxis_title="Subject ID",
        yaxis_title="Recall",
        yaxis={"range": [0.0, 1.08]},
        height=360,
        margin={"l": 60, "r": 20, "t": 50, "b": 70},
    )
    return fig
