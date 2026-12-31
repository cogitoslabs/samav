"""Page 10: Gate 1 Paired Subject-Level Bootstrap CI & DEAP Concordance Scorecard."""

from pathlib import Path
from typing import Any

import streamlit as st

from samav.config.loader import (
    ConfigLoadRequest,
    load_config,
    resolve_default_config_dir,
    resolve_skip_cloud,
)
from samav.config.schema import (
    EvalCandidateMode,
    EvalMetricName,
    EvalReferenceTeacherMode,
    SplitProtocol,
)
from samav.errors import SamavError
from samav.eval._io import build_eval_config_overrides, resolve_eval_context
from samav.eval.pipeline import EvalPipelineRequest, run_eval_pipeline
from samav.eval.schemas import (
    EVAL_PROTOCOLS,
    BootstrapComparisonResult,
    ConcordanceAuditResult,
    EvalAuditReport,
)
from samav.ui.eeg_embeddings_helpers import resolve_ui_repo_root
from samav.ui.eval_helpers import (
    StatToken,
    build_bootstrap_forest_figure,
    build_concordance_bar_figure,
    cache_tokens_for_eval,
    compute_scorecard_kpis,
    format_eval_cli_command,
    load_eval_artifacts,
)

st.set_page_config(
    page_title="10 Gate 1 Evaluation — SAMAV Workbench",
    page_icon="📊",
    layout="wide",
)

st.title("10 — Gate 1 evaluation: bootstrap CI & DEAP concordance")
st.caption(
    "Paired subject-level cluster bootstrap 95% confidence intervals (Delta CI_low > 0) "
    "and DEAP consensus concordance gap (> 5 pp) across LOSO, LSO, and Bi-Disjoint splits."
)

# Initialize namespaced session state keys once.
for key, default in (
    ("eval_dataset", "deap"),
    ("eval_synthetic", True),
    ("eval_candidate_mode", "multimodal"),
    ("eval_n_bootstrap", 2000),
    ("eval_force", False),
    ("eval_skip_cloud", True),
    ("eval_last_error", None),
    ("eval_last_banner", None),
    ("eval_prev_context", None),
):
    if key not in st.session_state:
        st.session_state[key] = default

config_dir = resolve_default_config_dir()
repo_root = resolve_ui_repo_root(Path(__file__))

with st.sidebar:
    st.header("Gate 1 eval controls")
    dataset: str = st.selectbox("Dataset", options=["deap", "dens"], key="eval_dataset")
    synthetic: bool = st.toggle("Synthetic mode", key="eval_synthetic")
    ds_probe_cfg = load_config(
        ConfigLoadRequest(
            config_dir=config_dir,
            overrides=build_eval_config_overrides(
                dataset=dataset,
                candidate_mode=None,
                config_dir=config_dir,
            ),
        )
    )
    has_eda = ds_probe_cfg.dataset is not None and any(
        ch.modality == "eda" for ch in ds_probe_cfg.dataset.channels
    )
    allowed_modes: list[EvalCandidateMode] = (
        ["multimodal", "full_multimodal"] if has_eda else ["multimodal"]
    )
    if st.session_state.get("eval_candidate_mode") not in allowed_modes:
        st.session_state["eval_candidate_mode"] = "multimodal"
    candidate_mode: EvalCandidateMode = st.selectbox(
        "Candidate teacher mode",
        options=allowed_modes,
        key="eval_candidate_mode",
    )

    cur_context = (dataset, synthetic, candidate_mode)
    if st.session_state["eval_prev_context"] != cur_context:
        st.session_state["eval_prev_context"] = cur_context
        st.session_state["eval_last_error"] = None
        st.session_state["eval_last_banner"] = None

    n_bootstrap: int = int(
        st.number_input(
            "Bootstrap replicates (B)",
            min_value=100,
            max_value=50_000,
            step=100,
            key="eval_n_bootstrap",
        )
    )
    force_rerun: bool = st.checkbox("Force recompute", key="eval_force")
    skip_cloud_locked = synthetic or resolve_skip_cloud(False)
    if skip_cloud_locked:
        st.session_state["eval_skip_cloud"] = True
    skip_cloud: bool = st.checkbox(
        "Skip MLflow cloud logging",
        disabled=skip_cloud_locked,
        key="eval_skip_cloud",
    )
    run_clicked = st.button("Run Gate 1 evaluation", width="stretch", key="eval_run_btn")

overrides = build_eval_config_overrides(
    dataset=dataset,
    candidate_mode=candidate_mode,
    extra_overrides=(f"eval.n_bootstrap={n_bootstrap}",),
    config_dir=config_dir,
)

cfg = load_config(ConfigLoadRequest(config_dir=config_dir, overrides=overrides))
if cfg.eval is None or cfg.dataset is None or cfg.splits is None:
    st.error("Required config sections (dataset, splits, eval) are missing.")
    st.stop()
eval_cfg = cfg.eval

ctx = resolve_eval_context(
    config=cfg,
    dataset=dataset,
    synthetic=synthetic,
    data_dir=repo_root / "data",
)

if run_clicked:
    st.session_state["eval_last_error"] = None
    st.session_state["eval_last_banner"] = None
    with st.spinner(f"Running Gate 1 evaluation (B={n_bootstrap:,})..."):
        try:
            run_report = run_eval_pipeline(
                EvalPipelineRequest(
                    config=cfg,
                    dataset=dataset,
                    synthetic=synthetic,
                    force=force_rerun,
                    skip_cloud=resolve_skip_cloud(skip_cloud or synthetic),
                    skip_dvc=synthetic,
                    data_dir=repo_root / "data",
                )
            )
            gate_label = "PASS" if run_report.gate1_overall_passed else "FAIL"
            st.session_state["eval_last_banner"] = (
                f"Evaluation complete: Gate 1={gate_label}, "
                f"cache_hit={run_report.cache_hit}, elapsed={run_report.elapsed_sec:.2f}s"
            )
        except SamavError as exc:
            st.session_state["eval_last_error"] = str(exc)

if st.session_state["eval_last_error"]:
    st.error(st.session_state["eval_last_error"])
if st.session_state["eval_last_banner"]:
    st.success(st.session_state["eval_last_banner"])


@st.cache_data(max_entries=eval_cfg.ui_cache_entries)
def _cached_load(
    eval_dir_str: str,
    tokens: tuple[StatToken, ...],
    max_audit_bytes: int,
    max_pq_bytes: int,
    expected_dataset: str,
    expected_candidate_mode: EvalCandidateMode,
    expected_is_synthetic: bool,
) -> tuple[str, dict[str, Any] | None, list[dict[str, Any]], list[dict[str, Any]], str | None]:
    _ = tokens
    status, rep, boots, concs, err = load_eval_artifacts(
        Path(eval_dir_str),
        max_audit_json_bytes=max_audit_bytes,
        max_parquet_bytes=max_pq_bytes,
        expected_dataset=expected_dataset,
        expected_candidate_mode=expected_candidate_mode,
        expected_is_synthetic=expected_is_synthetic,
    )
    return (
        status,
        rep.model_dump(mode="python") if rep is not None else None,
        [b.model_dump(mode="python") for b in boots],
        [c.model_dump(mode="python") for c in concs],
        err,
    )


ref_modes: tuple[EvalReferenceTeacherMode, ...] = eval_cfg.reference_teacher_modes
tokens = cache_tokens_for_eval(
    eval_dir=ctx.eval_dir,
    processed_dir=ctx.processed_dir,
    splits_dir=ctx.splits_dir,
    baselines_dir=ctx.baselines_dir,
    teacher_root=ctx.teacher_root,
    candidate_mode=candidate_mode,
    reference_teacher_modes=ref_modes,
)

status, rep_dict, boot_dicts, conc_dicts, load_err = _cached_load(
    str(ctx.eval_dir),
    tokens,
    eval_cfg.max_audit_json_bytes,
    eval_cfg.max_parquet_bytes,
    dataset,
    candidate_mode,
    synthetic,
)

if status == "error":
    st.error(load_err or "Failed to load Gate 1 evaluation artifacts.")
    st.stop()

if status == "missing" or rep_dict is None:
    cmd = format_eval_cli_command(
        dataset=dataset,
        candidate_mode=candidate_mode,
        synthetic=synthetic,
        n_bootstrap=n_bootstrap,
        skip_cloud=skip_cloud or synthetic,
    )
    st.info(
        f"No Gate 1 evaluation artifacts found at `{ctx.eval_dir}`.\n\n"
        f"Click **Run Gate 1 evaluation** in the sidebar or run:\n\n```bash\n{cmd}\n```"
    )
    st.stop()

report = EvalAuditReport.model_validate(rep_dict)
bootstrap_rows = tuple(BootstrapComparisonResult.model_validate(d) for d in boot_dicts)
concordance_rows = tuple(ConcordanceAuditResult.model_validate(d) for d in conc_dicts)

kpis = compute_scorecard_kpis(report=report, bootstrap_rows=bootstrap_rows)
c1, c2, c3, c4 = st.columns(4)
c1.metric(
    "Overall Gate 1",
    "PASS" if kpis["overall_passed"] else "FAIL",
    f"B={report.n_bootstrap:,} | {report.primary_metric}",
)
c2.metric(
    f"vs. {report.reference_classical_model}",
    f"{kpis['classical_passed']}/{kpis['classical_total']}",
    (
        f"min CI_low={kpis['classical_min_ci']:+.4f}"
        if kpis["classical_min_ci"] is not None
        else "N/A"
    ),
)
c3.metric(
    kpis["ref_teachers_label"],
    f"{kpis['ref_teachers_passed']}/{kpis['ref_teachers_total']}",
    (
        f"min CI_low={kpis['ref_teachers_min_ci']:+.4f}"
        if kpis["ref_teachers_min_ci"] is not None
        else "N/A"
    ),
)
c4.metric(
    f"DEAP Concordance (>{report.concordance_min_delta * 100:.0f} pp)",
    f"{kpis['concordance_passed']}/{kpis['concordance_total']}",
    f"min delta={kpis['concordance_min_delta']:+.4f} ({report.concordance_aggregation})",
)
st.caption(
    f"Mode: `{report.candidate_mode}` | Synthetic: `{report.is_synthetic}` | "
    f"DVC: `{report.dvc_status}` | Cache Hit: `{report.cache_hit}` | "
    f"MLflow Run: `{report.mlflow_run_id or 'none'}`"
)

st.divider()
st.subheader("Paired subject-level bootstrap 95% CI forest plot")
f1, f2, f3 = st.columns(3)
sel_proto: SplitProtocol = f1.selectbox(
    "Protocol",
    options=list(EVAL_PROTOCOLS),
    key="eval_forest_proto",
)
sel_metric: EvalMetricName = f2.selectbox(
    "Metric",
    options=list(eval_cfg.reported_metrics),
    index=list(eval_cfg.reported_metrics).index(eval_cfg.primary_metric),
    key="eval_forest_metric",
)
ref_options = sorted({r.reference_model for r in bootstrap_rows})
sel_ref: str = f3.selectbox(
    "Reference model",
    options=ref_options,
    key="eval_forest_ref",
)
forest_fig = build_bootstrap_forest_figure(
    rows=bootstrap_rows,
    protocol=sel_proto,
    metric=sel_metric,
    reference_model=sel_ref,
)
st.plotly_chart(forest_fig, width="stretch")

with st.expander("Bootstrap comparisons table", expanded=False):
    st.dataframe(boot_dicts, width="stretch")

st.divider()
st.subheader("DEAP consensus concordance audit")
if not concordance_rows:
    st.info("Concordance audit was disabled for this run (`concordance_enabled=false`).")
else:
    g1, g2, g3, g4 = st.columns(4)
    c_proto: SplitProtocol = g1.selectbox(
        "Protocol",
        options=list(EVAL_PROTOCOLS),
        key="eval_conc_proto",
    )
    model_opts = sorted({r.model_name for r in concordance_rows})
    c_model: str = g2.selectbox(
        "Model",
        options=model_opts,
        index=model_opts.index(report.candidate_model)
        if report.candidate_model in model_opts
        else 0,
        key="eval_conc_model",
    )
    ckpt_opts = sorted({r.checkpoint_type for r in concordance_rows if r.model_name == c_model})
    c_ckpt: str = g3.selectbox(
        "Checkpoint",
        options=ckpt_opts,
        key="eval_conc_ckpt",
    )
    c_metric_opts = sorted({r.metric for r in concordance_rows})
    c_metric: str = g4.selectbox(
        "Metric",
        options=c_metric_opts,
        index=(
            c_metric_opts.index(report.concordance_metric)
            if report.concordance_metric in c_metric_opts
            else 0
        ),
        key="eval_conc_metric",
    )
    conc_fig = build_concordance_bar_figure(
        rows=concordance_rows,
        protocol=c_proto,
        model_name=c_model,
        checkpoint_type=c_ckpt,
        metric=c_metric,
        concordance_min_delta=report.concordance_min_delta,
    )
    st.plotly_chart(conc_fig, width="stretch")

    with st.expander("Concordance audit table", expanded=False):
        st.dataframe(conc_dicts, width="stretch")
