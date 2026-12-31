"""Page 13: Cross-Dataset Teacher Validation (Native DENS + Zero-Shot DEAP -> DENS)."""

from pathlib import Path
from typing import Any

import streamlit as st

from samav.config.loader import (
    ConfigLoadRequest,
    load_config,
    resolve_default_config_dir,
    resolve_skip_cloud,
)
from samav.config.schema import EvalMetricName, SplitProtocol, TransferMode, TransferModesChoice
from samav.errors import SamavError
from samav.eval._io import build_eval_config_overrides, resolve_eval_context
from samav.eval.schemas import EVAL_PROTOCOLS, EvalAuditReport
from samav.eval.transfer import (
    TransferPipelineRequest,
    resolve_transfer_paths,
    run_transfer_pipeline,
)
from samav.ui.eeg_embeddings_helpers import resolve_ui_repo_root
from samav.ui.eval_helpers import (
    build_bootstrap_forest_figure,
    build_concordance_bar_figure,
    cache_tokens_for_eval,
    format_eval_cli_command,
    load_eval_artifacts,
)
from samav.ui.transfer_helpers import (
    StatToken,
    build_transfer_concordance_figure,
    build_transfer_forest_figure,
    cache_tokens_for_transfer,
    format_transfer_cli_command,
    load_transfer_artifacts,
)

st.set_page_config(
    page_title="13 Cross-Dataset Validation — SAMAV Workbench",
    page_icon="🌐",
    layout="wide",
)

st.title("13 — Cross-dataset teacher validation (DEAP -> DENS)")
st.caption(
    "Side-by-side scorecard comparing Track A (Native DENS training & Gate 1 eval) "
    "and Track B (Zero-Shot DEAP -> DENS pure-NumPy transfer with zero target splits/labels "
    "used during scaling)."
)

for key, default in (
    ("xds_synthetic", True),
    ("xds_modes", "all"),
    ("xds_n_bootstrap", 2000),
    ("xds_force", False),
    ("xds_skip_cloud", True),
    ("xds_last_error", None),
    ("xds_last_warning", None),
    ("xds_last_banner", None),
    ("xds_prev_context", None),
):
    if key not in st.session_state:
        st.session_state[key] = default

with st.sidebar:
    st.header("Cross-dataset controls")
    synthetic: bool = st.toggle("Synthetic mode", key="xds_synthetic")
    modes_choice: TransferModesChoice = st.selectbox(
        "Transfer modes",
        options=["all", "multimodal", "eeg_only"],
        key="xds_modes",
    )

    cur_context = (synthetic, modes_choice)
    if st.session_state["xds_prev_context"] != cur_context:
        st.session_state["xds_prev_context"] = cur_context
        st.session_state["xds_last_error"] = None
        st.session_state["xds_last_warning"] = None
        st.session_state["xds_last_banner"] = None

    n_bootstrap: int = int(
        st.number_input(
            "Bootstrap replicates (B)",
            min_value=100,
            max_value=50_000,
            step=100,
            key="xds_n_bootstrap",
        )
    )
    force_rerun: bool = st.checkbox("Force recompute", key="xds_force")
    skip_cloud_locked = synthetic or resolve_skip_cloud(False)
    if skip_cloud_locked:
        st.session_state["xds_skip_cloud"] = True
    skip_cloud: bool = st.checkbox(
        "Skip MLflow cloud logging",
        disabled=skip_cloud_locked,
        key="xds_skip_cloud",
    )
    run_clicked = st.button(
        "Run Zero-Shot DEAP -> DENS Transfer",
        width="stretch",
        key="xds_run_btn",
    )

config_dir = resolve_default_config_dir()
repo_root = resolve_ui_repo_root(Path(__file__))
data_dir = repo_root / "data"

overrides = build_eval_config_overrides(
    dataset="dens",
    candidate_mode="multimodal",
    extra_overrides=("eval=transfer", f"eval.n_bootstrap={n_bootstrap}"),
    config_dir=config_dir,
)
cfg = load_config(ConfigLoadRequest(config_dir=config_dir, overrides=overrides))
if cfg.eval is None or cfg.dataset is None or cfg.splits is None:
    st.error("Required config sections (dataset, splits, eval) are missing.")
    st.stop()
eval_cfg = cfg.eval

eval_ctx = resolve_eval_context(
    config=cfg,
    dataset="dens",
    synthetic=synthetic,
    data_dir=data_dir,
)
_, _, transfer_dir = resolve_transfer_paths(
    config=cfg,
    source_dataset="deap",
    target_dataset="dens",
    synthetic=synthetic,
    data_dir=data_dir,
)

resolved_modes: tuple[TransferMode, ...] = (
    ("multimodal", "eeg_only") if modes_choice == "all" else (modes_choice,)
)
if run_clicked:
    st.session_state["xds_last_error"] = None
    st.session_state["xds_last_warning"] = None
    st.session_state["xds_last_banner"] = None
    with st.spinner(f"Running zero-shot DEAP -> DENS transfer (B={n_bootstrap:,})..."):
        try:
            run_report = run_transfer_pipeline(
                TransferPipelineRequest(
                    config=cfg,
                    source_dataset="deap",
                    target_dataset="dens",
                    modes=resolved_modes,
                    synthetic=synthetic,
                    force=force_rerun,
                    skip_cloud=resolve_skip_cloud(skip_cloud or synthetic),
                    skip_dvc=synthetic,
                    data_dir=data_dir,
                )
            )
            verdict = "PASS" if run_report.transfer_overall_passed else "FAIL"
            st.session_state["xds_last_banner"] = (
                f"Transfer complete: overall={verdict}, cache_hit={run_report.cache_hit}, "
                f"elapsed={run_report.elapsed_sec:.2f}s"
            )
        except SamavError as exc:
            err_text = str(exc)
            if "pipeline is locked by another process" in err_text.lower():
                st.session_state["xds_last_warning"] = f"Transfer runner busy: {err_text}"
            else:
                st.session_state["xds_last_error"] = err_text

if st.session_state["xds_last_error"]:
    st.error(st.session_state["xds_last_error"])
if st.session_state["xds_last_warning"]:
    st.warning(st.session_state["xds_last_warning"])
if st.session_state["xds_last_banner"]:
    st.success(st.session_state["xds_last_banner"])

if eval_cfg.transfer_target_caveats:
    st.info(
        "**DENS dataset caveats:** " + ", ".join(f"`{c}`" for c in eval_cfg.transfer_target_caveats)
    )


@st.cache_data(max_entries=eval_cfg.ui_cache_entries, show_spinner=False)
def _cached_load_native_dens(
    eval_dir_str: str,
    tokens: tuple[StatToken, ...],
    max_audit_bytes: int,
    max_pq_bytes: int,
    expected_synthetic: bool,
) -> tuple[str, dict[str, Any] | None, list[dict[str, Any]], list[dict[str, Any]], str | None]:
    _ = tokens
    status, rep, boot_rows, conc_rows, err = load_eval_artifacts(
        Path(eval_dir_str),
        max_audit_json_bytes=max_audit_bytes,
        max_parquet_bytes=max_pq_bytes,
        expected_dataset="dens",
        expected_candidate_mode="multimodal",
        expected_is_synthetic=expected_synthetic,
    )
    return (
        status,
        rep.model_dump(mode="python") if rep is not None else None,
        [r.model_dump(mode="python") for r in boot_rows],
        [r.model_dump(mode="python") for r in conc_rows],
        err,
    )


@st.cache_data(max_entries=eval_cfg.ui_cache_entries, show_spinner=False)
def _cached_load_transfer(
    transfer_dir_str: str,
    tokens: tuple[StatToken, ...],
    max_audit_bytes: int,
    max_pq_bytes: int,
    expected_synthetic: bool,
) -> tuple[str, dict[str, Any] | None, list[dict[str, Any]], list[dict[str, Any]], str | None]:
    _ = tokens
    status, rep, boot_rows, conc_rows, err = load_transfer_artifacts(
        Path(transfer_dir_str),
        max_audit_json_bytes=max_audit_bytes,
        max_parquet_bytes=max_pq_bytes,
        expected_source="deap",
        expected_target="dens",
        expected_is_synthetic=expected_synthetic,
    )
    return (
        status,
        rep.model_dump(mode="python") if rep is not None else None,
        [r.model_dump(mode="python") for r in boot_rows],
        [r.model_dump(mode="python") for r in conc_rows],
        err,
    )


native_tokens = cache_tokens_for_eval(
    eval_dir=eval_ctx.eval_dir,
    processed_dir=eval_ctx.processed_dir,
    splits_dir=eval_ctx.splits_dir,
    baselines_dir=eval_ctx.baselines_dir,
    teacher_root=eval_ctx.teacher_root,
    candidate_mode="multimodal",
    reference_teacher_modes=eval_cfg.reference_teacher_modes,
)
n_status, n_rep_dict, n_boot_dicts, n_conc_dicts, n_err = _cached_load_native_dens(
    str(eval_ctx.eval_dir),
    native_tokens,
    eval_cfg.max_audit_json_bytes,
    eval_cfg.max_parquet_bytes,
    synthetic,
)

t_tokens = cache_tokens_for_transfer(transfer_dir=transfer_dir)
t_status, t_rep_dict, t_boot_dicts, t_conc_dicts, t_err = _cached_load_transfer(
    str(transfer_dir),
    t_tokens,
    eval_cfg.max_audit_json_bytes,
    eval_cfg.max_parquet_bytes,
    synthetic,
)

# Top KPI summary header
k1, k2, k3, k4, k5 = st.columns(5)
if n_status == "ok" and n_rep_dict is not None:
    n_rep = EvalAuditReport.model_validate(n_rep_dict)
    k1.metric(
        "Native DENS Gate 1",
        "PASS" if n_rep.gate1_overall_passed else "FAIL",
        f"integrity={'PASS' if n_rep.passed else 'FAIL'}",
    )
else:
    k1.metric("Native DENS Gate 1", "ERROR" if n_status == "error" else "MISSING")

if t_status == "ok" and t_rep_dict is not None:
    from samav.eval.schemas import ConcordanceAuditResult as ConcRow
    from samav.eval.schemas import TransferAuditReport, TransferBootstrapResult

    t_rep = TransferAuditReport.model_validate(t_rep_dict)
    ts = t_rep.gate_summary
    k2.metric(
        "Zero-Shot Overall",
        "PASS" if t_rep.transfer_overall_passed else "FAIL",
        f"integrity={'PASS' if t_rep.passed else 'FAIL'}",
    )
    k3.metric(
        "Zero-Shot vs Chance 0.50",
        f"{ts.vs_chance_checks_passed}/{ts.vs_chance_checks_total}",
        "PASS" if t_rep.transfer_vs_chance_passed else "FAIL",
    )
    k4.metric(
        "Zero-Shot vs EEG-Only",
        f"{ts.vs_eeg_only_checks_passed}/{ts.vs_eeg_only_checks_total}",
        "PASS" if t_rep.transfer_vs_eeg_only_passed else "FAIL",
    )
    k5.metric(
        "DENS Concordance (>5 pp)",
        f"{ts.concordance_checks_passed}/{ts.concordance_checks_total}",
        f"min Δ={ts.min_concordance_delta:+.4f}",
    )
    enc_badge = ", ".join(f"{m}={r.encoder_name}" for m, r in sorted(t_rep.modality_parity.items()))
    st.caption(
        f"Transfer encoders: `{enc_badge}` | Trainer: `{t_rep.trainer}` | "
        f"Modes: `{', '.join(t_rep.evaluated_modes)}` | "
        f"Target: `{t_rep.target_n_subjects}` subj / `{t_rep.target_n_windows}` win | "
        f"Synthetic: `{t_rep.is_synthetic}`"
    )
    if set(t_rep.evaluated_modes) != set(resolved_modes):
        st.info(
            f"Showing cached transfer artifacts evaluated for modes "
            f"`{', '.join(t_rep.evaluated_modes)}` (selected: `{modes_choice}`). "
            "Re-run transfer to update for the selected modes."
        )
else:
    label = "ERROR" if t_status == "error" else "MISSING"
    k2.metric("Zero-Shot Overall", label)
    k3.metric("Zero-Shot vs Chance 0.50", label)
    k4.metric("Zero-Shot vs EEG-Only", label)
    k5.metric("DENS Concordance (>5 pp)", label)

tab_native, tab_transfer = st.tabs(
    ["Tab 1 — Native DENS Scorecard", "Tab 2 — Zero-Shot DEAP -> DENS Transfer"]
)

with tab_native:
    if n_status == "error":
        st.error(n_err or "Corrupt Native DENS evaluation artifacts.")
    elif n_status == "missing" or n_rep_dict is None:
        cmd = format_eval_cli_command(
            dataset="dens",
            candidate_mode="multimodal",
            synthetic=synthetic,
            n_bootstrap=n_bootstrap,
            skip_cloud=skip_cloud or synthetic,
        )
        st.info(f"Native DENS evaluation artifacts not found. Generate via:\n\n```bash\n{cmd}\n```")
    else:
        from samav.eval.schemas import BootstrapComparisonResult, ConcordanceAuditResult

        n_rep = EvalAuditReport.model_validate(n_rep_dict)
        n_boot = tuple(BootstrapComparisonResult.model_validate(r) for r in n_boot_dicts)
        n_conc = tuple(ConcordanceAuditResult.model_validate(r) for r in n_conc_dicts)
        c_p, c_m, c_r, c_ck = st.columns(4)
        n_proto: SplitProtocol = c_p.selectbox(
            "Protocol", options=list(EVAL_PROTOCOLS), key="xds_native_proto"
        )
        n_metric: EvalMetricName = c_m.selectbox(
            "Metric",
            options=sorted({r.metric for r in n_boot}),
            key="xds_native_metric",
        )
        n_ref: str = c_r.selectbox(
            "Reference model",
            options=sorted({r.reference_model for r in n_boot}),
            key="xds_native_ref",
        )
        n_ckpt_opts = sorted({r.checkpoint_type for r in n_conc}) or ["vk"]
        n_ckpt: str = c_ck.selectbox(
            "Concordance checkpoint", options=n_ckpt_opts, key="xds_native_ckpt"
        )
        st.plotly_chart(
            build_bootstrap_forest_figure(
                rows=n_boot,
                protocol=n_proto,
                metric=n_metric,
                reference_model=n_ref,
            ),
            width="stretch",
        )
        if n_conc:
            st.plotly_chart(
                build_concordance_bar_figure(
                    rows=n_conc,
                    protocol=n_proto,
                    model_name=n_rep.candidate_model,
                    checkpoint_type=n_ckpt,
                    metric=n_rep.concordance_metric,
                    concordance_min_delta=n_rep.concordance_min_delta,
                ),
                width="stretch",
            )

with tab_transfer:
    cli_preview = format_transfer_cli_command(
        modes=modes_choice,
        synthetic=synthetic,
        n_bootstrap=n_bootstrap,
        force=force_rerun,
        skip_cloud=skip_cloud or synthetic,
    )
    if t_status == "error":
        st.error(t_err or "Corrupt zero-shot transfer artifacts.")
    elif t_status == "missing" or t_rep_dict is None:
        st.info(
            f"Zero-shot transfer artifacts not found. Generate via:\n\n```bash\n{cli_preview}\n```"
        )
    else:
        t_rep = TransferAuditReport.model_validate(t_rep_dict)
        t_boot = tuple(TransferBootstrapResult.model_validate(r) for r in t_boot_dicts)
        t_conc = tuple(ConcRow.model_validate(r) for r in t_conc_dicts)

        fc1, fc2, fc3, fc4, fc5 = st.columns(5)
        t_proto: SplitProtocol = fc1.selectbox(
            "Source protocol", options=list(EVAL_PROTOCOLS), key="xds_tr_proto"
        )
        t_metric: EvalMetricName = fc2.selectbox(
            "Metric", options=sorted({r.metric for r in t_boot}), key="xds_tr_metric"
        )
        t_cand: str = fc3.selectbox(
            "Candidate model",
            options=sorted({r.candidate_model for r in t_boot}),
            key="xds_tr_cand",
        )
        ref_opts = sorted({r.reference_model for r in t_boot if r.candidate_model == t_cand})
        t_ref: str = fc4.selectbox("Reference model", options=ref_opts, key="xds_tr_ref")
        t_ckpt_opts = sorted({r.checkpoint_type for r in t_boot}) or ["vk"]
        t_ckpt: str = fc5.selectbox("Checkpoint", options=t_ckpt_opts, key="xds_tr_ckpt")

        abs_rows = [
            r
            for r in t_boot
            if r.source_protocol == t_proto
            and r.candidate_model == t_cand
            and r.reference_model == t_ref
            and r.checkpoint_type == t_ckpt
            and r.metric == t_metric
        ]
        if abs_rows:
            abs_cols = st.columns(len(abs_rows))
            for col, row in zip(abs_cols, sorted(abs_rows, key=lambda r: r.target), strict=True):
                col.metric(
                    f"{row.target.capitalize()} {t_metric.upper()} ({t_ckpt})",
                    f"{row.candidate_score:.3f}",
                    f"95% CI [{row.candidate_ci_low:.3f}, {row.candidate_ci_high:.3f}]",
                )

        st.plotly_chart(
            build_transfer_forest_figure(
                rows=t_boot,
                source_protocol=t_proto,
                metric=t_metric,
                candidate_model=t_cand,
                reference_model=t_ref,
            ),
            width="stretch",
        )
        if t_conc:
            st.plotly_chart(
                build_transfer_concordance_figure(
                    rows=t_conc,
                    source_protocol=t_proto,
                    model_name=t_cand,
                    checkpoint_type=t_ckpt,
                    metric=t_rep.concordance_metric,
                    concordance_min_delta=t_rep.concordance_min_delta,
                ),
                width="stretch",
            )
    with st.expander("Reproducible CLI command"):
        st.code(cli_preview, language="bash")
