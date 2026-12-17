"""P1-S05 SAMAV Workbench Page 3: Track A vs. Track B Leakage Audit."""

from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

from samav.audit.pipeline import (
    AuditPipelineRequest,
    resolve_audit_config,
    resolve_audit_roots,
    run_track_ab_audit_pipeline,
    verify_track_ab_report,
)
from samav.audit.schemas import AuditVerificationResult, TargetTrackComparison, TrackABReport
from samav.config.loader import ConfigLoadRequest, load_config, resolve_default_config_dir
from samav.config.schema import AuditConfig, SamavConfig
from samav.errors import SamavError

st.set_page_config(page_title="Leakage Audit — SAMAV Workbench", layout="wide")


def _load_audit_runtime_config() -> tuple[SamavConfig, AuditConfig]:
    cfg = load_config(ConfigLoadRequest(config_dir=resolve_default_config_dir()))
    audit_cfg = resolve_audit_config(cfg)
    return cfg, audit_cfg


def _resolve_audit_cache_entries() -> int:
    try:
        _, audit_cfg = _load_audit_runtime_config()
    except SamavError:
        return 32
    return audit_cfg.ui_cache_entries


def _stat_token(label: str, path: Path) -> tuple[str, bool, int | None, int | None]:
    """Return a fast (label, is_symlink, mtime_ns, size) cache-invalidation token."""
    try:
        st_res = path.lstat()
    except OSError:
        return (label, False, None, None)
    return (label, path.is_symlink(), st_res.st_mtime_ns, st_res.st_size)


@st.cache_data(max_entries=_resolve_audit_cache_entries(), ttl=30, show_spinner=False)
def _cached_verify_audit(
    _cfg: SamavConfig,
    dataset: str,
    is_synthetic: bool,
    splits_dir_str: str,
    audits_dir_str: str,
    report_stat: tuple[str, bool, int | None, int | None],
    split_stat: tuple[str, bool, int | None, int | None],
) -> AuditVerificationResult:
    del report_stat, split_stat
    return verify_track_ab_report(
        config=_cfg,
        dataset=dataset,
        splits_dir=Path(splits_dir_str),
        audits_dir=Path(audits_dir_str),
        synthetic=is_synthetic,
    )


def _build_target_bar_chart(
    target_label: str,
    comparison: TargetTrackComparison,
) -> go.Figure:
    metrics = ["Accuracy", "Macro-F1", "AUROC"]
    track_a_vals = [
        comparison.track_a.accuracy,
        comparison.track_a.macro_f1,
        comparison.track_a.auroc,
    ]
    track_b_vals = [
        comparison.track_b.accuracy,
        comparison.track_b.macro_f1,
        comparison.track_b.auroc,
    ]
    fig = go.Figure(
        data=[
            go.Bar(
                name="Track A (Leaky)",
                x=metrics,
                y=track_a_vals,
                marker_color="#dc2626",
                text=[f"{v:.3f}" for v in track_a_vals],
                textposition="outside",
            ),
            go.Bar(
                name="Track B (Bi-Disjoint)",
                x=metrics,
                y=track_b_vals,
                marker_color="#16a34a",
                text=[f"{v:.3f}" for v in track_b_vals],
                textposition="outside",
            ),
        ]
    )
    fig.update_layout(
        title=f"{target_label}: Track A vs. Track B",
        barmode="group",
        yaxis={"range": [0.0, 1.05], "title": "Score"},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1.0},
        margin={"l": 40, "r": 20, "t": 60, "b": 40},
        height=380,
    )
    return fig


def _render_gate_banners(report: TrackABReport) -> None:
    col_a, col_b = st.columns(2)
    with col_a, st.container(border=True):
        if report.track_a_gate_caught_leak:
            st.error(
                report.track_a_gate_reason or "Leakage detected and blocked by assert_no_leakage.",
                title="Track A (Leaky Segment Split) — BLOCKED",
            )
        else:
            st.warning(
                "Track A was not blocked by assert_no_leakage.",
                title="Track A (Leaky Segment Split) — GATE MISSED",
            )

    with col_b, st.container(border=True):
        if report.track_b_gate_passed:
            st.success(
                "0 window, trial, subject, or stimulus leaks verified.",
                title="Track B (Bi-Disjoint Split) — PASS",
            )
        else:
            st.error(
                report.track_b_gate_reason or "Track B failed assert_no_leakage.",
                title="Track B (Bi-Disjoint Split) — FAIL",
            )
        st.caption("Frozen Bi-Disjoint Split SHA-256")
        st.code(report.bi_disjoint_split_sha256, language=None)


def _render_kpi_cards(report: TrackABReport) -> None:
    threshold = report.min_inflation_delta_acc
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric(
            "Valence Δ Accuracy",
            f"{report.delta_accuracy_valence:+.1%}",
            delta=(
                "Artificial Inflation"
                if report.delta_accuracy_valence > threshold
                else "Within Threshold"
            ),
            delta_color="inverse" if report.delta_accuracy_valence > threshold else "off",
            border=True,
        )
    with c2:
        st.metric(
            "Valence Δ AUROC",
            f"{report.delta_auroc_valence:+.1%}",
            border=True,
        )
    with c3:
        st.metric(
            "Arousal Δ Accuracy",
            f"{report.delta_accuracy_arousal:+.1%}",
            delta=(
                "Artificial Inflation"
                if report.delta_accuracy_arousal > threshold
                else "Within Threshold"
            ),
            delta_color="inverse" if report.delta_accuracy_arousal > threshold else "off",
            border=True,
        )
    with c4:
        st.metric(
            "Arousal Δ AUROC",
            f"{report.delta_auroc_arousal:+.1%}",
            border=True,
        )


def main() -> None:
    """Render SAMAV Workbench Page 3 for Track A vs. Track B Leakage Audit."""
    st.title("Track A vs. Track B Leakage Audit")
    st.caption(
        "Empirical proof that SAMAV's leakage gate blocks segment-level splits (Track A) "
        "and exposes artificial accuracy inflation relative to Bi-Disjoint splits (Track B)."
    )

    st.session_state.setdefault("audit_last_error", None)
    st.session_state.setdefault("audit_last_banner", None)
    st.session_state.setdefault("audit_last_context", None)

    try:
        cfg, _ = _load_audit_runtime_config()
    except SamavError as exc:
        st.error(f"Failed loading SAMAV configuration: {exc}")
        return

    with st.sidebar:
        st.header("Audit Controls")
        dataset = st.selectbox("Dataset", options=["deap"], key="audit_dataset")
        scope = st.radio("Scope", options=("Synthetic", "Real"), key="audit_scope")
        is_synthetic = scope == "Synthetic"

        current_context = (dataset, scope)
        if st.session_state["audit_last_context"] != current_context:
            st.session_state["audit_last_context"] = current_context
            st.session_state["audit_last_error"] = None
            st.session_state["audit_last_banner"] = None
            st.session_state.pop("audit_skip_cloud", None)

        skip_cloud = st.checkbox(
            "Skip Cloud (MLflow)",
            value=is_synthetic,
            disabled=is_synthetic,
            help="Synthetic runs never log to MLflow.",
            key="audit_skip_cloud",
        )
        run_clicked = st.button(
            "Run Track A vs. Track B Audit",
            type="primary",
            icon=":material/security:",
            width="stretch",
            key="audit_run_btn",
        )

    try:
        _, splits_dir, audits_dir = resolve_audit_roots(
            config=cfg,
            dataset=dataset,
            synthetic=is_synthetic,
        )
    except SamavError as exc:
        st.error(f"Failed resolving audit directories: {exc}")
        return

    if run_clicked:
        st.session_state["audit_last_error"] = None
        st.session_state["audit_last_banner"] = None
        try:
            with st.spinner("Running Track A vs. Track B CPU probe audit..."):
                res = run_track_ab_audit_pipeline(
                    AuditPipelineRequest(
                        config=cfg,
                        dataset=dataset,
                        synthetic=is_synthetic,
                        skip_cloud=skip_cloud,
                    )
                )
            st.cache_data.clear()
            if res.report is not None:
                st.session_state["audit_last_banner"] = (
                    f"Audit completed ({'PASS' if res.report.passed else 'FAIL'}): "
                    f"{res.report_path}"
                )
        except SamavError as exc:
            st.session_state["audit_last_error"] = str(exc)

    if st.session_state["audit_last_error"]:
        st.error(st.session_state["audit_last_error"], title="Audit Execution Error")
    if st.session_state["audit_last_banner"]:
        st.success(st.session_state["audit_last_banner"], title="Audit Run Complete")

    report_path = audits_dir / "track_ab_report.json"
    bi_disjoint_path = splits_dir / "bi_disjoint.parquet"
    verification = _cached_verify_audit(
        cfg,
        dataset,
        is_synthetic,
        str(splits_dir),
        str(audits_dir),
        _stat_token("track_ab_report.json", report_path),
        _stat_token("bi_disjoint.parquet", bi_disjoint_path),
    )

    if verification.report is None:
        st.info(
            "No valid `track_ab_report.json` found for this scope yet. "
            "Click **Run Track A vs. Track B Audit** in the sidebar to generate one."
        )
        for err in verification.errors:
            st.warning(err)
        return

    report = verification.report
    if not verification.passed:
        for err in verification.errors:
            st.error(err, title="Verification Warning")
    for warn in verification.warnings:
        st.warning(warn)

    _render_gate_banners(report)
    _render_kpi_cards(report)

    chart_col_v, chart_col_a = st.columns(2)
    with chart_col_v:
        fig_v = _build_target_bar_chart("Valence", report.valence)
        st.plotly_chart(
            fig_v,
            width="stretch",
            alt=(
                "Grouped bar chart comparing Valence Accuracy, Macro-F1, and AUROC "
                "between leaky Track A and bi-disjoint Track B."
            ),
        )
    with chart_col_a:
        fig_a = _build_target_bar_chart("Arousal", report.arousal)
        st.plotly_chart(
            fig_a,
            width="stretch",
            alt=(
                "Grouped bar chart comparing Arousal Accuracy, Macro-F1, and AUROC "
                "between leaky Track A and bi-disjoint Track B."
            ),
        )


main()
