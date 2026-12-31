"""Pure helper functions for Workbench Page 13 (Cross-Dataset Validation: DEAP -> DENS)."""

from pathlib import Path

import plotly.graph_objects as go
import pyarrow as pa

from samav.compute.runtime import read_bounded_json
from samav.config.schema import EvalMetricName, SplitProtocol, TransferModesChoice
from samav.errors import ComputeError, EvaluationError
from samav.eval._io import (
    CONCORDANCE_ARROW_SCHEMA,
    check_not_symlink_dir,
    check_regular_bounded_file,
    read_bounded_eval_parquet_and_sha256,
)
from samav.eval.schemas import (
    TRANSFER_AUDIT_FILENAME,
    TRANSFER_BOOTSTRAP_FILENAME,
    TRANSFER_CONCORDANCE_FILENAME,
    ConcordanceAuditResult,
    TransferAuditReport,
    TransferBootstrapResult,
)
from samav.eval.transfer import TRANSFER_BOOTSTRAP_ARROW_SCHEMA
from samav.ui.eeg_embeddings_helpers import StatToken, stat_token

__all__ = [
    "StatToken",
    "build_transfer_concordance_figure",
    "build_transfer_forest_figure",
    "cache_tokens_for_transfer",
    "format_transfer_cli_command",
    "load_transfer_artifacts",
    "stat_token",
]


def cache_tokens_for_transfer(*, transfer_dir: Path) -> tuple[StatToken, ...]:
    """Return lstat()-based cache invalidation tokens for Page 13 transfer artifacts."""
    return (
        stat_token("transfer_audit", transfer_dir / TRANSFER_AUDIT_FILENAME),
        stat_token("transfer_bootstrap", transfer_dir / TRANSFER_BOOTSTRAP_FILENAME),
        stat_token("transfer_concordance", transfer_dir / TRANSFER_CONCORDANCE_FILENAME),
    )


def format_transfer_cli_command(
    *,
    source_dataset: str = "deap",
    target_dataset: str = "dens",
    modes: TransferModesChoice = "all",
    synthetic: bool = True,
    n_bootstrap: int | None = None,
    force: bool = False,
    skip_cloud: bool = False,
) -> str:
    """Format the exact reproducible `samav eval transfer` CLI command."""
    parts = [
        "uv run samav eval transfer",
        f"--source {source_dataset}",
        f"--target {target_dataset}",
        f"--modes {modes}",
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


def _validate_arrow_schema_strict(table: pa.Table, expected: pa.Schema, *, label: str) -> None:
    if len(table.schema) != len(expected):
        msg = f"{label} schema column count mismatch: {len(table.schema)} != {len(expected)}"
        raise EvaluationError(msg)
    for actual_f, exp_f in zip(table.schema, expected, strict=True):
        if (
            actual_f.name != exp_f.name
            or actual_f.type != exp_f.type
            or actual_f.nullable != exp_f.nullable
        ):
            msg = (
                f"{label} schema mismatch for {exp_f.name!r}: "
                f"got ({actual_f.name}, {actual_f.type}, nullable={actual_f.nullable})"
            )
            raise EvaluationError(msg)
        if table.column(actual_f.name).null_count > 0:
            msg = f"{label} contains null values in column {actual_f.name!r}"
            raise EvaluationError(msg)


def load_transfer_artifacts(
    transfer_dir: Path,
    *,
    max_audit_json_bytes: int = 4_194_304,
    max_parquet_bytes: int = 67_108_864,
    expected_source: str | None = None,
    expected_target: str | None = None,
    expected_is_synthetic: bool | None = None,
) -> tuple[
    str,
    TransferAuditReport | None,
    tuple[TransferBootstrapResult, ...],
    tuple[ConcordanceAuditResult, ...],
    str | None,
]:
    """Load persisted zero-shot transfer artifacts, distinguishing 'missing' vs 'error'."""
    try:
        check_not_symlink_dir(transfer_dir.parent, label="transfer_dir parent")
        check_not_symlink_dir(transfer_dir, label="transfer_dir")
    except EvaluationError as exc:
        return ("error", None, (), (), str(exc))

    audit_path = transfer_dir / TRANSFER_AUDIT_FILENAME
    if audit_path.is_symlink():
        return ("error", None, (), (), f"Refusing symlinked audit file: {audit_path}")
    if not audit_path.exists():
        return ("missing", None, (), (), None)

    try:
        check_regular_bounded_file(
            audit_path,
            max_bytes=max_audit_json_bytes,
            label=TRANSFER_AUDIT_FILENAME,
        )
        report = read_bounded_json(
            audit_path,
            TransferAuditReport,
            max_bytes=max_audit_json_bytes,
        )
        if not report.passed:
            msg = f"{TRANSFER_AUDIT_FILENAME} records passed=False"
            raise EvaluationError(msg)
        if expected_source is not None and report.source_dataset != expected_source:
            msg = f"source_dataset mismatch: {report.source_dataset!r} != {expected_source!r}"
            raise EvaluationError(msg)
        if expected_target is not None and report.target_dataset != expected_target:
            msg = f"target_dataset mismatch: {report.target_dataset!r} != {expected_target!r}"
            raise EvaluationError(msg)
        if expected_is_synthetic is not None and report.is_synthetic != expected_is_synthetic:
            msg = f"is_synthetic mismatch: {report.is_synthetic!r} != {expected_is_synthetic!r}"
            raise EvaluationError(msg)

        boot_table, boot_sha = read_bounded_eval_parquet_and_sha256(
            transfer_dir / TRANSFER_BOOTSTRAP_FILENAME,
            max_bytes=max_parquet_bytes,
            label=TRANSFER_BOOTSTRAP_FILENAME,
        )
        conc_table, conc_sha = read_bounded_eval_parquet_and_sha256(
            transfer_dir / TRANSFER_CONCORDANCE_FILENAME,
            max_bytes=max_parquet_bytes,
            label=TRANSFER_CONCORDANCE_FILENAME,
        )
        if boot_sha != report.bootstrap_parquet_sha256:
            msg = f"{TRANSFER_BOOTSTRAP_FILENAME} SHA-256 mismatch"
            raise EvaluationError(msg)
        if conc_sha != report.concordance_parquet_sha256:
            msg = f"{TRANSFER_CONCORDANCE_FILENAME} SHA-256 mismatch"
            raise EvaluationError(msg)
        _validate_arrow_schema_strict(
            boot_table, TRANSFER_BOOTSTRAP_ARROW_SCHEMA, label=TRANSFER_BOOTSTRAP_FILENAME
        )
        _validate_arrow_schema_strict(
            conc_table, CONCORDANCE_ARROW_SCHEMA, label=TRANSFER_CONCORDANCE_FILENAME
        )
        boot_rows = tuple(TransferBootstrapResult.model_validate(r) for r in boot_table.to_pylist())
        conc_rows = tuple(ConcordanceAuditResult.model_validate(r) for r in conc_table.to_pylist())
    except (EvaluationError, ComputeError, ValueError, pa.ArrowException, OSError) as exc:
        return ("error", None, (), (), f"Corrupt or unreadable transfer artifacts: {exc}")

    return ("ok", report, boot_rows, conc_rows, None)


def build_transfer_forest_figure(
    *,
    rows: tuple[TransferBootstrapResult, ...],
    source_protocol: SplitProtocol,
    metric: EvalMetricName,
    candidate_model: str,
    reference_model: str,
) -> go.Figure:
    """Build horizontal Plotly forest plot of zero-shot paired bootstrap 95% CIs."""
    filtered = [
        r
        for r in rows
        if r.source_protocol == source_protocol
        and r.metric == metric
        and r.candidate_model == candidate_model
        and r.reference_model == reference_model
    ]
    fig = go.Figure()
    color_map = {"vk": "#1f77b4", "final": "#ff7f0e"}
    label_map = {"vk": "V_K (Best Val)", "final": "Fixed Final Epoch"}
    y_offset_map = {"vk": -0.10, "final": 0.10}
    target_order = sorted({r.target for r in filtered})
    y_pos = {t: float(idx) for idx, t in enumerate(target_order)}

    for ckpt in ("vk", "final"):
        subset = sorted([r for r in filtered if r.checkpoint_type == ckpt], key=lambda r: r.target)
        if not subset:
            continue
        offset = y_offset_map[ckpt]
        seg_x: list[float | None] = []
        seg_y: list[float | None] = []
        for r in subset:
            yv = y_pos[r.target] + offset
            seg_x.extend([r.ci_low, r.ci_high, None])
            seg_y.extend([yv, yv, None])
        fig.add_trace(
            go.Scatter(
                x=seg_x,
                y=seg_y,
                mode="lines",
                name=f"{label_map[ckpt]} 95% CI",
                legendgroup=ckpt,
                showlegend=False,
                hoverinfo="skip",
                line={"color": color_map[ckpt], "width": 2.5},
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[r.delta_obs for r in subset],
                y=[y_pos[r.target] + offset for r in subset],
                mode="markers",
                name=label_map[ckpt],
                legendgroup=ckpt,
                marker={"size": 10, "color": color_map[ckpt]},
                customdata=[
                    (
                        r.target.capitalize(),
                        r.candidate_score,
                        r.candidate_ci_low,
                        r.candidate_ci_high,
                        r.ci_low,
                        r.ci_high,
                        "PASS" if r.passed else "FAIL",
                    )
                    for r in subset
                ],
                hovertemplate=(
                    "Target: %{customdata[0]}<br>"
                    "Score: %{customdata[1]:.4f} "
                    "[%{customdata[2]:.4f}, %{customdata[3]:.4f}]<br>"
                    "Delta: %{x:+.4f} [%{customdata[4]:+.4f}, %{customdata[5]:+.4f}]<br>"
                    "Gate: %{customdata[6]}<extra>%{fullData.name}</extra>"
                ),
            )
        )
    fig.add_vline(x=0.0, line_width=2, line_dash="dash", line_color="#d62728")
    fig.update_layout(
        title=(
            f"Zero-Shot Transfer Bootstrap CI ({source_protocol}, {metric}: "
            f"{candidate_model} vs {reference_model})"
        ),
        xaxis_title="Delta (Candidate - Reference)",
        yaxis={
            "title": "Target",
            "tickmode": "array",
            "tickvals": [y_pos[t] for t in target_order],
            "ticktext": [t.capitalize() for t in target_order],
        },
        legend_title="Checkpoint",
        height=380,
        margin={"l": 60, "r": 20, "t": 50, "b": 50},
    )
    return fig


def build_transfer_concordance_figure(
    *,
    rows: tuple[ConcordanceAuditResult, ...],
    source_protocol: SplitProtocol,
    model_name: str,
    checkpoint_type: str,
    metric: str,
    concordance_min_delta: float,
) -> go.Figure:
    """Build grouped Plotly bar chart for DENS Concordant vs Discordant scores."""
    filtered = sorted(
        [
            r
            for r in rows
            if r.protocol == source_protocol
            and r.model_name == model_name
            and r.checkpoint_type == checkpoint_type
            and r.metric == metric
        ],
        key=lambda r: r.target,
    )
    targets = [r.target.capitalize() for r in filtered]
    fig = go.Figure()
    if filtered:
        hover_data = [
            (r.delta_concordance, r.ci_low, r.ci_high, "PASS" if r.passed else "FAIL")
            for r in filtered
        ]
        fig.add_trace(
            go.Bar(
                name="Concordant",
                x=targets,
                y=[r.score_concordant for r in filtered],
                marker_color="#2ca02c",
                customdata=hover_data,
                hovertemplate=(
                    "Target: %{x}<br>Concordant: %{y:.4f}<br>"
                    "Gap: %{customdata[0]:+.4f} "
                    "[%{customdata[1]:+.4f}, %{customdata[2]:+.4f}]<br>"
                    "Row Gate: %{customdata[3]}<extra></extra>"
                ),
            )
        )
        fig.add_trace(
            go.Bar(
                name="Discordant",
                x=targets,
                y=[r.score_discordant for r in filtered],
                marker_color="#9467bd",
                customdata=hover_data,
                hovertemplate=(
                    "Target: %{x}<br>Discordant: %{y:.4f}<br>"
                    "Gap: %{customdata[0]:+.4f} "
                    "[%{customdata[1]:+.4f}, %{customdata[2]:+.4f}]<br>"
                    "Row Gate: %{customdata[3]}<extra></extra>"
                ),
            )
        )
        threshold_pp = concordance_min_delta * 100.0
        fig.add_annotation(
            x=0.5,
            y=1.08,
            xref="paper",
            yref="paper",
            text=f"Required gap (Concordant - Discordant): > +{threshold_pp:.1f} pp",
            showarrow=False,
            font={"size": 12, "color": "#444444"},
        )
    fig.update_layout(
        barmode="group",
        title=(
            f"DENS Concordance Audit ({source_protocol}, {model_name}, "
            f"ckpt={checkpoint_type}, {metric})"
        ),
        xaxis_title="Target",
        yaxis_title=metric.replace("_", " ").title(),
        yaxis={"range": [0.0, 1.05]},
        height=380,
        margin={"l": 60, "r": 20, "t": 65, "b": 50},
    )
    return fig
