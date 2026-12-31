"""P1-S06 SAMAV Workbench Page 4: Classical EEG & Peripheral Baselines."""

from pathlib import Path
from typing import Literal

import plotly.graph_objects as go
import streamlit as st

from samav.baselines.pipeline import (
    BaselinesPipelineRequest,
    resolve_baselines_roots,
    run_baselines_pipeline,
)
from samav.baselines.schemas import (
    BASELINE_MODELS,
    BASELINE_PROTOCOLS,
    BASELINE_TARGETS,
    BaselineMetricEntry,
    BaselineSummary,
    BaselineVerificationResult,
    SubjectModelScore,
)
from samav.baselines.verifier import (
    BASELINE_SUMMARY_FILENAME,
    OOF_FILENAME,
    compute_per_subject_scores,
    verify_baselines_dir,
)
from samav.config.loader import (
    ConfigLoadRequest,
    compose_dataset_split_overrides,
    load_config,
    resolve_default_config_dir,
)
from samav.config.schema import (
    BaselineModelName,
    BaselinesConfig,
    BaselineTarget,
    SamavConfig,
    SplitProtocol,
)
from samav.errors import SamavError

st.set_page_config(page_title="Classical Baselines — SAMAV Workbench", layout="wide")


def _load_runtime_config(dataset: str = "deap") -> tuple[SamavConfig, BaselinesConfig]:
    config_dir = resolve_default_config_dir()
    overrides = compose_dataset_split_overrides(config_dir, dataset)
    cfg = load_config(ConfigLoadRequest(config_dir=config_dir, overrides=overrides))
    if cfg.baselines is None or cfg.splits is None:
        msg = "config.baselines and config.splits are required"
        raise SamavError(msg)
    return cfg, cfg.baselines


def _resolve_cache_entries() -> int:
    try:
        _, b_cfg = _load_runtime_config()
    except SamavError:
        return 32
    return b_cfg.ui_cache_entries


def _stat_token(label: str, path: Path) -> tuple[str, bool, int | None, int | None]:
    try:
        st_res = path.lstat()
    except OSError:
        return (label, False, None, None)
    return (label, path.is_symlink(), st_res.st_mtime_ns, st_res.st_size)


@st.cache_data(max_entries=_resolve_cache_entries(), ttl=30, show_spinner=False)
def _cached_verify_baselines(
    _cfg: SamavConfig,
    dataset: str,
    is_synthetic: bool,
    processed_dir_str: str,
    splits_dir_str: str,
    baselines_dir_str: str,
    summary_stat: tuple[str, bool, int | None, int | None],
    oof_stat: tuple[str, bool, int | None, int | None],
) -> BaselineVerificationResult:
    del summary_stat, oof_stat
    if _cfg.baselines is None or _cfg.splits is None:
        msg = "config.baselines and config.splits are required"
        raise SamavError(msg)
    return verify_baselines_dir(
        processed_dir=Path(processed_dir_str),
        splits_dir=Path(splits_dir_str),
        baselines_dir=Path(baselines_dir_str),
        baselines_cfg=_cfg.baselines,
        splits_cfg=_cfg.splits,
        dataset=dataset,
        is_synthetic=is_synthetic,
        check_dvc=False,
    )


@st.cache_data(max_entries=_resolve_cache_entries(), ttl=30, show_spinner=False)
def _cached_subject_scores(
    oof_path_str: str,
    protocol: SplitProtocol,
    target: BaselineTarget,
    max_bytes: int,
    oof_stat: tuple[str, bool, int | None, int | None],
) -> list[SubjectModelScore]:
    del oof_stat
    return compute_per_subject_scores(
        Path(oof_path_str),
        protocol=protocol,
        target=target,
        max_bytes=max_bytes,
    )


def _build_modality_bar_chart(
    entries: tuple[BaselineMetricEntry, ...],
    *,
    protocol: SplitProtocol,
    metric: Literal["balanced_accuracy", "macro_f1", "auroc"],
) -> go.Figure:
    lookup = {
        (e.model_name, e.target): float(getattr(e, metric))
        for e in entries
        if e.protocol == protocol
    }
    colors = {
        "eeg_classical": "#2563eb",
        "peripheral_classical": "#d97706",
        "multimodal_classical": "#16a34a",
    }
    fig = go.Figure()
    x_labels = [t.capitalize() for t in BASELINE_TARGETS]
    for model in BASELINE_MODELS:
        y_vals = [lookup.get((model, t), 0.0) for t in BASELINE_TARGETS]
        fig.add_trace(
            go.Bar(
                name=model,
                x=x_labels,
                y=y_vals,
                marker_color=colors[model],
                text=[f"{v:.3f}" for v in y_vals],
                textposition="outside",
            )
        )
    fig.update_layout(
        title=f"Modality Comparison ({protocol.upper()} — {metric})",
        barmode="group",
        yaxis={"range": [0.0, 1.08], "title": metric},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1.0},
        margin={"l": 40, "r": 20, "t": 60, "b": 40},
        height=380,
    )
    return fig


def _build_confusion_matrix_chart(entry: BaselineMetricEntry) -> go.Figure:
    cm = entry.confusion_matrix
    z = [[cm.tn, cm.fp], [cm.fn, cm.tp]]
    text = [[f"TN: {cm.tn}", f"FP: {cm.fp}"], [f"FN: {cm.fn}", f"TP: {cm.tp}"]]
    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=["Pred 0", "Pred 1"],
            y=["True 0", "True 1"],
            text=text,
            texttemplate="%{text}",
            colorscale="Blues",
            showscale=False,
        )
    )
    fig.update_layout(
        title=f"Confusion Matrix ({entry.protocol} / {entry.model_name} / {entry.target})",
        yaxis={"autorange": "reversed"},
        margin={"l": 40, "r": 20, "t": 60, "b": 40},
        height=360,
    )
    return fig


def _build_subject_boxplot(
    scores: list[SubjectModelScore],
    *,
    protocol: SplitProtocol,
    target: BaselineTarget,
) -> go.Figure:
    fig = go.Figure()
    for model in BASELINE_MODELS:
        vals = [s.balanced_accuracy for s in scores if s.model_name == model]
        fig.add_trace(
            go.Box(
                y=vals,
                name=model,
                boxpoints="all",
                jitter=0.3,
                pointpos=-1.6,
            )
        )
    fig.update_layout(
        title=f"Per-Subject Balanced Accuracy ({protocol.upper()} / {target})",
        yaxis={"range": [0.0, 1.05], "title": "Balanced Accuracy"},
        margin={"l": 40, "r": 20, "t": 60, "b": 40},
        height=360,
    )
    return fig


def _render_summary(
    summary: BaselineSummary,
    oof_path: Path,
    baselines_cfg: BaselinesConfig,
) -> None:
    st.subheader("R1.1 Classical Baselines Leaderboard")
    f_col1, f_col2 = st.columns(2)
    with f_col1:
        selected_proto: str = st.selectbox(
            "Filter Protocol",
            options=["all", *BASELINE_PROTOCOLS],
            index=0,
            key="baselines_filter_proto",
        )
    with f_col2:
        selected_target: str = st.selectbox(
            "Filter Target",
            options=["all", *BASELINE_TARGETS],
            index=0,
            key="baselines_filter_target",
        )

    rows = [
        {
            "protocol": e.protocol,
            "model_name": e.model_name,
            "target": e.target,
            "num_folds": e.num_folds,
            "n_test_samples": e.n_test_samples,
            "n_subjects": e.n_subjects,
            "balanced_accuracy": round(e.balanced_accuracy, 4),
            "macro_f1": round(e.macro_f1, 4),
            "auroc": round(e.auroc, 4),
        }
        for e in summary.entries
        if (selected_proto == "all" or e.protocol == selected_proto)
        and (selected_target == "all" or e.target == selected_target)
    ]
    st.dataframe(rows, width="stretch", hide_index=True)

    st.subheader("Modality Comparison")
    c_col1, c_col2 = st.columns(2)
    with c_col1:
        chart_proto: SplitProtocol = st.selectbox(
            "Chart Protocol",
            options=list(BASELINE_PROTOCOLS),
            index=0,
            key="baselines_chart_proto",
        )
    with c_col2:
        chart_metric: Literal["balanced_accuracy", "macro_f1", "auroc"] = st.selectbox(
            "Metric",
            options=["balanced_accuracy", "macro_f1", "auroc"],
            index=0,
            key="baselines_chart_metric",
        )
    st.plotly_chart(
        _build_modality_bar_chart(summary.entries, protocol=chart_proto, metric=chart_metric),
        width="stretch",
    )

    st.subheader("Confusion Matrix & Per-Subject Distribution")
    d_col1, d_col2 = st.columns(2)
    with d_col1:
        detail_target: BaselineTarget = st.selectbox(
            "Target",
            options=list(BASELINE_TARGETS),
            index=0,
            key="baselines_detail_target",
        )
    with d_col2:
        detail_model: BaselineModelName = st.selectbox(
            "Confusion Matrix Model",
            options=list(BASELINE_MODELS),
            index=2,
            key="baselines_detail_model",
        )

    matched_entry = next(
        (
            e
            for e in summary.entries
            if e.protocol == chart_proto
            and e.model_name == detail_model
            and e.target == detail_target
        ),
        None,
    )
    left_fig, right_fig = st.columns(2)
    with left_fig:
        if matched_entry is not None:
            st.plotly_chart(_build_confusion_matrix_chart(matched_entry), width="stretch")
    with right_fig:
        oof_stat = _stat_token("oof", oof_path)
        scores = _cached_subject_scores(
            str(oof_path),
            chart_proto,
            detail_target,
            baselines_cfg.max_artifact_file_bytes,
            oof_stat,
        )
        st.plotly_chart(
            _build_subject_boxplot(scores, protocol=chart_proto, target=detail_target),
            width="stretch",
        )


def main() -> None:
    st.title("Classical EEG & Peripheral Baselines (R1.1)")

    with st.sidebar:
        st.header("Baseline Controls")
        dataset = st.selectbox(
            "Dataset",
            options=["deap", "dens"],
            index=0,
            key="baselines_dataset",
        )
        try:
            cfg, baselines_cfg = _load_runtime_config(dataset)
        except SamavError as exc:
            st.error(f"Failed to load SAMAV configuration: {exc}")
            return
        scope = st.radio(
            "Scope",
            options=["Synthetic", "Real"],
            index=0,
            key="baselines_scope",
        )
        is_synthetic = scope == "Synthetic"
        skip_cloud = st.checkbox(
            "Skip Cloud (MLflow)",
            value=bool(is_synthetic),
            disabled=is_synthetic,
            key="baselines_skip_cloud",
        )
        force_extract = st.checkbox(
            "Force Re-extract Features",
            value=False,
            key="baselines_force_extract",
        )
        run_clicked = st.button(
            "Run Classical Baselines",
            type="primary",
            width="stretch",
            key="baselines_run_btn",
        )

    context_key = f"{dataset}:{scope}"
    if st.session_state.get("baselines_last_context") != context_key:
        st.session_state["baselines_last_context"] = context_key
        st.session_state["baselines_last_error"] = None
        st.session_state["baselines_last_banner"] = None

    processed_dir, splits_dir, _features_dir, baselines_dir = resolve_baselines_roots(
        cfg,
        dataset=dataset,
        synthetic=is_synthetic,
    )

    if run_clicked:
        st.session_state["baselines_last_error"] = None
        st.session_state["baselines_last_banner"] = None
        try:
            with st.spinner("Extracting cached features and training classical baselines..."):
                res = run_baselines_pipeline(
                    BaselinesPipelineRequest(
                        config=cfg,
                        dataset=dataset,
                        synthetic=is_synthetic,
                        force_extract=force_extract,
                        skip_cloud=True if is_synthetic else skip_cloud,
                        skip_dvc=True,
                    )
                )
            st.cache_data.clear()
            cache_note = "cache hit" if res.feature_cache_hit else "extracted"
            st.session_state["baselines_last_banner"] = (
                f"Completed 27 classical baseline runs ({cache_note})."
            )
        except (SamavError, ValueError) as exc:
            st.session_state["baselines_last_error"] = str(exc)

    if st.session_state.get("baselines_last_error"):
        st.error(st.session_state["baselines_last_error"])
    if st.session_state.get("baselines_last_banner"):
        st.success(st.session_state["baselines_last_banner"])

    summary_path = baselines_dir / BASELINE_SUMMARY_FILENAME
    oof_path = baselines_dir / OOF_FILENAME
    if not summary_path.is_file() or not oof_path.is_file():
        st.info(
            f"No classical baseline artifacts found at `{baselines_dir}`. "
            "Click **Run Classical Baselines** in the sidebar to generate them."
        )
        return

    verification = _cached_verify_baselines(
        cfg,
        dataset,
        is_synthetic,
        str(processed_dir),
        str(splits_dir),
        str(baselines_dir),
        _stat_token("summary", summary_path),
        _stat_token("oof", oof_path),
    )
    if not verification.passed or verification.summary is None:
        st.error(f"Baseline verification failed: {'; '.join(verification.errors)}")
        return

    _render_summary(verification.summary, oof_path, baselines_cfg)


main()
