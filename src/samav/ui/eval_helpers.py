"""Pure helper functions for Workbench Page 10 (Gate 1 Bootstrap CI & DEAP Concordance)."""

from pathlib import Path
from typing import Any

import plotly.graph_objects as go
import pyarrow as pa

from samav.compute.runtime import read_bounded_json
from samav.config.schema import (
    EvalCandidateMode,
    EvalMetricName,
    EvalReferenceTeacherMode,
    SplitProtocol,
)
from samav.errors import ComputeError, EvaluationError
from samav.eval._io import (
    BASELINE_SUMMARY_FILENAME,
    TEACHER_AUDIT_FILENAME,
    check_regular_bounded_file,
    read_bounded_eval_parquet,
)
from samav.eval.schemas import (
    BOOTSTRAP_FILENAME,
    CONCORDANCE_FILENAME,
    EVAL_AUDIT_FILENAME,
    EVAL_PROTOCOLS,
    BootstrapComparisonResult,
    ConcordanceAuditResult,
    EvalAuditReport,
)
from samav.ui.eeg_embeddings_helpers import StatToken, stat_token

__all__ = [
    "StatToken",
    "build_bootstrap_forest_figure",
    "build_concordance_bar_figure",
    "cache_tokens_for_eval",
    "compute_scorecard_kpis",
    "format_eval_cli_command",
    "load_eval_artifacts",
    "stat_token",
]


def cache_tokens_for_eval(
    *,
    eval_dir: Path,
    processed_dir: Path,
    splits_dir: Path,
    baselines_dir: Path,
    teacher_root: Path,
    candidate_mode: EvalCandidateMode,
    reference_teacher_modes: tuple[EvalReferenceTeacherMode, ...],
) -> tuple[StatToken, ...]:
    """Return lstat()-based cache invalidation tokens for all Page 10 upstream & output files."""
    tokens: list[StatToken] = [
        stat_token("eval_audit", eval_dir / EVAL_AUDIT_FILENAME),
        stat_token("bootstrap", eval_dir / BOOTSTRAP_FILENAME),
        stat_token("concordance", eval_dir / CONCORDANCE_FILENAME),
        stat_token("manifest", processed_dir / "manifest.parquet"),
        stat_token("baseline_summary", baselines_dir / BASELINE_SUMMARY_FILENAME),
        stat_token(
            "candidate_teacher_audit",
            teacher_root / candidate_mode / TEACHER_AUDIT_FILENAME,
        ),
    ]
    for proto in EVAL_PROTOCOLS:
        tokens.append(stat_token(f"split_{proto}", splits_dir / f"{proto}.parquet"))
    for ref_mode in reference_teacher_modes:
        tokens.append(
            stat_token(
                f"ref_teacher_audit_{ref_mode}",
                teacher_root / ref_mode / TEACHER_AUDIT_FILENAME,
            )
        )
    return tuple(tokens)


def format_eval_cli_command(
    *,
    dataset: str,
    candidate_mode: EvalCandidateMode,
    synthetic: bool,
    n_bootstrap: int | None = None,
    force: bool = False,
    skip_cloud: bool = False,
) -> str:
    """Format the exact reproducible `samav eval run` CLI command."""
    parts = ["uv run samav eval run", dataset, "--candidate-mode", candidate_mode]
    if synthetic:
        parts.append("--synthetic")
    if force:
        parts.append("--force")
    if skip_cloud:
        parts.append("--skip-cloud")
    if n_bootstrap is not None:
        parts.extend(["-o", f"eval.n_bootstrap={n_bootstrap}"])
    return " ".join(parts)


def load_eval_artifacts(
    eval_dir: Path,
    *,
    max_audit_json_bytes: int = 4_194_304,
    max_parquet_bytes: int = 67_108_864,
) -> tuple[
    str,
    EvalAuditReport | None,
    tuple[BootstrapComparisonResult, ...],
    tuple[ConcordanceAuditResult, ...],
    str | None,
]:
    """Load persisted Gate 1 artifacts, distinguishing 'missing' from 'error' states.

    Returns ``(status, report, bootstrap_rows, concordance_rows, error_message)`` where
    ``status`` is one of ``"missing"``, ``"error"``, or ``"ok"``.
    """
    audit_path = eval_dir / EVAL_AUDIT_FILENAME
    if audit_path.is_symlink():
        return ("error", None, (), (), f"Refusing symlinked audit file: {audit_path}")
    if not audit_path.exists():
        return ("missing", None, (), (), None)

    try:
        check_regular_bounded_file(
            audit_path,
            max_bytes=max_audit_json_bytes,
            label=EVAL_AUDIT_FILENAME,
        )
        report = read_bounded_json(
            audit_path,
            EvalAuditReport,
            max_bytes=max_audit_json_bytes,
        )
        boot_table = read_bounded_eval_parquet(
            eval_dir / BOOTSTRAP_FILENAME,
            max_bytes=max_parquet_bytes,
            label=BOOTSTRAP_FILENAME,
        )
        conc_table = read_bounded_eval_parquet(
            eval_dir / CONCORDANCE_FILENAME,
            max_bytes=max_parquet_bytes,
            label=CONCORDANCE_FILENAME,
        )
        boot_rows = tuple(
            BootstrapComparisonResult.model_validate(r) for r in boot_table.to_pylist()
        )
        conc_rows = tuple(ConcordanceAuditResult.model_validate(r) for r in conc_table.to_pylist())
    except (EvaluationError, ComputeError, ValueError, pa.ArrowException, OSError) as exc:
        return ("error", None, (), (), f"Corrupt or unreadable Gate 1 artifacts: {exc}")

    return ("ok", report, boot_rows, conc_rows, None)


def compute_scorecard_kpis(
    *,
    report: EvalAuditReport,
    bootstrap_rows: tuple[BootstrapComparisonResult, ...],
) -> dict[str, Any]:
    """Compute summary KPI values for the 4-card Gate 1 Scorecard banner."""

    def _ref_summary(ref_model: str) -> tuple[int, int, float | None]:
        matching = [
            r
            for r in bootstrap_rows
            if r.candidate_model == report.candidate_model
            and r.reference_model == ref_model
            and r.metric == report.primary_metric
            and r.checkpoint_type in report.gating_checkpoints
            and r.target in report.bootstrap_gating_targets
        ]
        if not matching:
            return 0, 0, None
        passed = sum(1 for r in matching if r.passed)
        min_ci = min(r.ci_low for r in matching)
        return passed, len(matching), min_ci

    cls_pass, cls_tot, cls_min_ci = _ref_summary(report.reference_classical_model)
    eeg_pass, eeg_tot, eeg_min_ci = _ref_summary("eeg_only_teacher")
    return {
        "overall_passed": report.gate1_overall_passed,
        "classical_passed": cls_pass,
        "classical_total": cls_tot,
        "classical_min_ci": cls_min_ci,
        "eeg_passed": eeg_pass,
        "eeg_total": eeg_tot,
        "eeg_min_ci": eeg_min_ci,
        "concordance_passed": report.gate1_summary.concordance_checks_passed,
        "concordance_total": report.gate1_summary.concordance_checks_total,
        "concordance_min_delta": report.gate1_summary.min_concordance_delta,
    }


def build_bootstrap_forest_figure(
    *,
    rows: tuple[BootstrapComparisonResult, ...],
    protocol: SplitProtocol,
    metric: EvalMetricName,
    reference_model: str,
) -> go.Figure:
    """Build horizontal Plotly Forest Plot of paired bootstrap 95% CIs (vk vs final)."""
    filtered = [
        r
        for r in rows
        if r.protocol == protocol and r.metric == metric and r.reference_model == reference_model
    ]
    fig = go.Figure()
    color_map = {"vk": "#1f77b4", "final": "#ff7f0e"}
    label_map = {"vk": "V_K (Best Val)", "final": "Fixed Final Epoch"}
    for ckpt in ("vk", "final"):
        subset = [r for r in filtered if r.checkpoint_type == ckpt]
        subset.sort(key=lambda r: r.target)
        if not subset:
            continue
        fig.add_trace(
            go.Scatter(
                x=[r.delta_obs for r in subset],
                y=[r.target.capitalize() for r in subset],
                mode="markers",
                name=label_map[ckpt],
                marker={"size": 10, "color": color_map[ckpt]},
                error_x={
                    "type": "data",
                    "symmetric": False,
                    "array": [r.ci_high - r.delta_obs for r in subset],
                    "arrayminus": [r.delta_obs - r.ci_low for r in subset],
                },
                customdata=[
                    (r.ci_low, r.ci_high, r.p_value_one_sided, "PASS" if r.passed else "FAIL")
                    for r in subset
                ],
                hovertemplate=(
                    "Target: %{y}<br>"
                    "Delta: %{x:+.4f}<br>"
                    "95% CI: [%{customdata[0]:+.4f}, %{customdata[1]:+.4f}]<br>"
                    "p (one-sided): %{customdata[2]:.4f}<br>"
                    "Gate: %{customdata[3]}<extra>%{fullData.name}</extra>"
                ),
            )
        )
    fig.add_vline(x=0.0, line_width=2, line_dash="dash", line_color="#d62728")
    fig.update_layout(
        title=f"Paired Subject-Level Bootstrap CI ({protocol}, {metric}, vs {reference_model})",
        xaxis_title="Delta (Candidate - Reference)",
        yaxis_title="Target",
        legend_title="Checkpoint",
        height=380,
        margin={"l": 60, "r": 20, "t": 50, "b": 50},
    )
    return fig


def build_concordance_bar_figure(
    *,
    rows: tuple[ConcordanceAuditResult, ...],
    protocol: SplitProtocol,
    model_name: str,
    checkpoint_type: str,
    metric: str,
    concordance_min_delta: float,
) -> go.Figure:
    """Build grouped Plotly bar chart comparing Concordant vs Discordant scores."""
    filtered = [
        r
        for r in rows
        if r.protocol == protocol
        and r.model_name == model_name
        and r.checkpoint_type == checkpoint_type
        and r.metric == metric
    ]
    filtered.sort(key=lambda r: r.target)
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
                    "Target: %{x}<br>"
                    "Concordant: %{y:.4f}<br>"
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
                    "Target: %{x}<br>"
                    "Discordant: %{y:.4f}<br>"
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
            f"DEAP Concordance Audit ({protocol}, {model_name}, ckpt={checkpoint_type}, {metric})"
        ),
        xaxis_title="Target",
        yaxis_title=metric.replace("_", " ").title(),
        yaxis={"range": [0.0, 1.05]},
        height=380,
        margin={"l": 60, "r": 20, "t": 65, "b": 50},
    )
    return fig
