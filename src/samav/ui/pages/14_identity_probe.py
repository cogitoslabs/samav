"""Page 14: Subject-Identity Linear Probe Audit (P1-S16)."""

from pathlib import Path
from typing import Any

import streamlit as st

from samav.config.loader import (
    ConfigLoadRequest,
    load_config,
    resolve_default_config_dir,
    resolve_skip_cloud,
)
from samav.config.schema import IdentityProbeModesChoice, SplitProtocol
from samav.errors import SamavError
from samav.eval._io import build_eval_config_overrides
from samav.eval.identity_probe import (
    IdentityProbeRequest,
    resolve_identity_probe_modes,
    resolve_identity_probe_paths,
    run_identity_probe_pipeline,
)
from samav.eval.schemas import (
    EVAL_PROTOCOLS,
    IdentityProbeAuditReport,
    IdentityProbeMetricRow,
    PerSubjectRecallRow,
)
from samav.ui.eeg_embeddings_helpers import resolve_ui_repo_root
from samav.ui.identity_probe_helpers import (
    StatToken,
    build_per_subject_recall_figure,
    build_suppression_trajectory_figure,
    cache_tokens_for_identity_probe,
    format_identity_probe_cli_command,
    load_identity_probe_artifacts,
)

st.set_page_config(
    page_title="14 Identity Probe Audit — SAMAV Workbench",
    page_icon="🛡️",
    layout="wide",
)

st.title("14 — Subject-identity linear probe audit")
st.caption(
    "Pure-NumPy trial-disjoint L2-Ridge linear probe auditing whether the Multimodal Teacher's "
    "shared latent space (L_T) suppresses personal anatomical fingerprints relative to raw and "
    "baseline-centered foundation embeddings."
)

_MAX_TABLE_ROWS = 200

for key, default in (
    ("idp_dataset", "deap"),
    ("idp_synthetic", True),
    ("idp_modes", "all"),
    ("idp_protocol", "lso"),
    ("idp_checkpoint", "final"),
    ("idp_ridge_alpha", 10.0),
    ("idp_force", False),
    ("idp_skip_cloud", True),
    ("idp_last_error", None),
    ("idp_last_warning", None),
    ("idp_last_banner", None),
    ("idp_prev_context", None),
):
    if key not in st.session_state:
        st.session_state[key] = default

with st.sidebar:
    st.header("Identity probe controls")
    dataset: str = st.selectbox("Dataset", options=["deap", "dens"], key="idp_dataset")
    synthetic: bool = st.toggle("Synthetic mode", key="idp_synthetic")
    mode_options: list[IdentityProbeModesChoice] = (
        ["all", "multimodal", "eeg_only"]
        if dataset == "dens"
        else ["all", "multimodal", "eeg_only", "full_multimodal"]
    )
    if st.session_state["idp_modes"] not in mode_options:
        st.session_state["idp_modes"] = "all"
    modes_choice: IdentityProbeModesChoice = st.selectbox(
        "Teacher modes",
        options=mode_options,
        key="idp_modes",
    )

    protocol: SplitProtocol = st.selectbox(
        "Protocol view",
        options=["lso", "loso", "bi_disjoint"],
        key="idp_protocol",
    )
    checkpoint_type: str = st.selectbox(
        "Stage 3 checkpoint",
        options=["final", "vk"],
        key="idp_checkpoint",
    )
    ridge_alpha: float = float(
        st.number_input(
            "Ridge alpha",
            min_value=1e-6,
            max_value=1_000_000.0,
            step=1.0,
            format="%.4g",
            key="idp_ridge_alpha",
        )
    )
    cur_context = (dataset, synthetic, modes_choice, ridge_alpha)
    if st.session_state["idp_prev_context"] != cur_context:
        st.session_state["idp_prev_context"] = cur_context
        st.session_state["idp_last_error"] = None
        st.session_state["idp_last_warning"] = None
        st.session_state["idp_last_banner"] = None
    force_rerun: bool = st.checkbox("Force recompute", key="idp_force")
    skip_cloud_locked = synthetic or resolve_skip_cloud(False)
    if skip_cloud_locked:
        st.session_state["idp_skip_cloud"] = True
    skip_cloud: bool = st.checkbox(
        "Skip MLflow cloud logging",
        disabled=skip_cloud_locked,
        key="idp_skip_cloud",
    )
    run_clicked = st.button(
        "Run Identity Probe Audit",
        width="stretch",
        key="idp_run_btn",
    )

config_dir = resolve_default_config_dir()
repo_root = resolve_ui_repo_root(Path(__file__))
data_dir = repo_root / "data"

overrides = build_eval_config_overrides(
    dataset=dataset,
    candidate_mode=None,
    extra_overrides=("eval=identity_probe", f"eval.probe_ridge_alpha={ridge_alpha}"),
    config_dir=config_dir,
)
cfg = load_config(ConfigLoadRequest(config_dir=config_dir, overrides=overrides))
if cfg.eval is None or cfg.dataset is None or cfg.splits is None:
    st.error("Required config sections (dataset, splits, eval) are missing.")
    st.stop()
eval_cfg = cfg.eval

paths = resolve_identity_probe_paths(
    config=cfg,
    dataset=dataset,
    synthetic=synthetic,
    data_dir=data_dir,
)

if run_clicked:
    st.session_state["idp_last_error"] = None
    st.session_state["idp_last_warning"] = None
    st.session_state["idp_last_banner"] = None
    with st.spinner("Running trial-disjoint identity probe..."):
        try:
            run_report = run_identity_probe_pipeline(
                IdentityProbeRequest(
                    config=cfg,
                    dataset=dataset,
                    modes=modes_choice,
                    synthetic=synthetic,
                    force=force_rerun,
                    skip_cloud=resolve_skip_cloud(skip_cloud or synthetic),
                    skip_dvc=synthetic,
                    data_dir=data_dir,
                )
            )
            verdict = "PASS" if run_report.identity_probe_overall_passed else "FAIL"
            st.session_state["idp_last_banner"] = (
                f"Identity probe complete ({dataset}): overall={verdict}, "
                f"cache_hit={run_report.cache_hit}, elapsed={run_report.elapsed_sec:.2f}s"
            )
            st.rerun()
        except SamavError as exc:
            err_text = str(exc)
            if "pipeline is locked by another process" in err_text.lower():
                st.session_state["idp_last_warning"] = f"Identity probe runner busy: {err_text}"
            else:
                st.session_state["idp_last_error"] = err_text

if st.session_state["idp_last_error"]:
    st.error(st.session_state["idp_last_error"])
if st.session_state["idp_last_warning"]:
    st.warning(st.session_state["idp_last_warning"])
if st.session_state["idp_last_banner"]:
    st.success(st.session_state["idp_last_banner"])


@st.cache_data(max_entries=eval_cfg.ui_cache_entries, show_spinner=False)
def _cached_load_identity_probe(
    probe_dir_str: str,
    tokens: tuple[StatToken, ...],
    max_audit_bytes: int,
    max_pq_bytes: int,
    expected_dataset: str,
    expected_synthetic: bool,
) -> tuple[str, dict[str, Any] | None, list[dict[str, Any]], list[dict[str, Any]], str | None]:
    _ = tokens
    status, rep, m_rows, r_rows, err = load_identity_probe_artifacts(
        Path(probe_dir_str),
        max_audit_json_bytes=max_audit_bytes,
        max_parquet_bytes=max_pq_bytes,
        expected_dataset=expected_dataset,
        expected_is_synthetic=expected_synthetic,
    )
    return (
        status,
        rep.model_dump(mode="python") if rep is not None else None,
        [r.model_dump(mode="python") for r in m_rows],
        [r.model_dump(mode="python") for r in r_rows],
        err,
    )


tokens = cache_tokens_for_identity_probe(probe_dir=paths.probe_dir)
status, rep_dict, metric_dicts, recall_dicts, err_msg = _cached_load_identity_probe(
    str(paths.probe_dir),
    tokens,
    eval_cfg.max_audit_json_bytes,
    eval_cfg.max_parquet_bytes,
    dataset,
    synthetic,
)

cli_preview = format_identity_probe_cli_command(
    dataset=dataset,
    modes=modes_choice,
    synthetic=synthetic,
    ridge_alpha=ridge_alpha,
    force=force_rerun,
    skip_cloud=skip_cloud or synthetic,
)

if status == "error":
    st.error(err_msg or "Corrupt identity-probe artifacts.")
elif status == "missing" or rep_dict is None:
    st.info("Identity-probe artifacts not yet generated for this selection. Run via:")
    st.code(cli_preview, language="bash")
else:
    report = IdentityProbeAuditReport.model_validate(rep_dict)
    metric_rows = tuple(IdentityProbeMetricRow.model_validate(r) for r in metric_dicts)
    recall_rows = tuple(PerSubjectRecallRow.model_validate(r) for r in recall_dicts)
    s = report.summary

    resolved_modes = resolve_identity_probe_modes(dataset_cfg=cfg.dataset, modes=modes_choice)
    stale_notes: list[str] = []
    if set(report.evaluated_modes) != set(resolved_modes):
        stale_notes.append(
            f"modes `{', '.join(report.evaluated_modes)}` vs selected `{modes_choice}`"
        )
    if abs(report.probe_ridge_alpha - ridge_alpha) > 1e-12:
        stale_notes.append(f"alpha `{report.probe_ridge_alpha}` vs selected `{ridge_alpha}`")
    if stale_notes:
        st.info(
            "Showing cached identity-probe artifacts generated with "
            + " and ".join(stale_notes)
            + ". Re-run to update for the current sidebar selection."
        )

    proto_latent_rows = [
        r
        for r in metric_rows
        if r.protocol == protocol
        and r.stage == "teacher_latent"
        and r.checkpoint_type == checkpoint_type
    ]
    best_row = min(proto_latent_rows, key=lambda r: r.balanced_acc) if proto_latent_rows else None

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "4-Gate Integrity",
        "PASS" if report.passed else "FAIL",
        f"alpha={report.probe_ridge_alpha}, K={report.probe_n_folds}",
    )
    k2.metric(
        "Option 1A Suppression Gate",
        "PASS" if report.identity_probe_overall_passed else "FAIL",
        (
            f"supp={s.suppression_checks_passed}/{s.suppression_checks_total} | "
            f"cap={s.below_cap_checks_passed}/{s.below_cap_checks_total}"
        ),
    )
    if best_row is not None:
        k3.metric(
            f"Best L_T Bal Acc ({best_row.representation}, {protocol}/{checkpoint_type})",
            f"{best_row.balanced_acc:.3f}",
            f"chance {best_row.chance_acc:.3f} ({best_row.chance_ratio:.1f}x)",
        )
        k4.metric(
            f"Suppression vs Raw EEG ({best_row.representation})",
            f"{best_row.suppression_vs_raw_eeg:+.3f}",
            f"{best_row.n_subjects} subj / {best_row.n_windows} win",
        )
    else:
        k3.metric(f"Best L_T Bal Acc ({protocol}/{checkpoint_type})", "N/A")
        k4.metric("Suppression vs Raw EEG", "N/A")

    enc_badge = ", ".join(
        f"{m}={p.encoder_name} ({p.embedding_dim}D)"
        for m, p in sorted(report.modality_provenance.items())
    )
    st.caption(
        f"Dataset: `{report.dataset}` | Encoders: `{enc_badge}` | "
        f"Modes: `{', '.join(report.evaluated_modes)}` | Trainer: `{report.trainer}` | "
        f"Gating protocols: `{', '.join(report.probe_gating_protocols)}` | "
        f"Synthetic: `{report.is_synthetic}`"
    )

    if any(r.has_cross_fold_ckpt_confound for r in proto_latent_rows):
        min_f = report.min_distinct_teacher_folds_by_protocol.get(protocol, 1)
        st.warning(
            f"**Cross-fold checkpoint confound detected on `{protocol}`** "
            f"(min distinct Teacher fold MLPs per subject = `{min_f}`). "
            "Pooling OOF latents across unaligned fold MLPs correlates `subject_id` with "
            "`fold_id`. Prefer **`lso`** for checkpoint-deconfounded suppression gating."
        )

    skipped = report.skipped_low_trial_subjects_by_protocol.get(protocol, ())
    if skipped:
        st.warning(
            f"Skipped **{len(skipped)}** subject(s) with `< 2` test trials under `{protocol}`: "
            + ", ".join(f"`{sid}`" for sid in skipped)
        )

    st.plotly_chart(
        build_suppression_trajectory_figure(
            rows=metric_rows,
            protocol=protocol,
            checkpoint_type=checkpoint_type,
            max_latent_cap=report.probe_max_latent_balanced_acc,
        ),
        width="stretch",
    )

    st.subheader("Per-subject identifiability")
    proto_slices = sorted(
        {(r.representation, r.checkpoint_type) for r in recall_rows if r.protocol == protocol}
    )
    if proto_slices:
        slice_labels = [f"{rep} ({ckpt})" for rep, ckpt in proto_slices]
        if st.session_state.get("idp_recall_slice") not in slice_labels:
            st.session_state["idp_recall_slice"] = slice_labels[-1]
        selected_label = st.selectbox(
            "Representation slice",
            options=slice_labels,
            key="idp_recall_slice",
        )
        sel_rep, sel_ckpt = proto_slices[slice_labels.index(selected_label)]
        sel_metric = next(
            (
                m
                for m in metric_rows
                if m.protocol == protocol
                and m.representation == sel_rep
                and m.checkpoint_type == sel_ckpt
            ),
            None,
        )
        chance_val = sel_metric.chance_acc if sel_metric is not None else 0.0
        st.plotly_chart(
            build_per_subject_recall_figure(
                rows=recall_rows,
                protocol=protocol,
                representation=sel_rep,
                checkpoint_type=sel_ckpt,
                chance_acc=chance_val,
            ),
            width="stretch",
        )

        filtered_recall = sorted(
            [
                r
                for r in recall_rows
                if r.protocol == protocol
                and r.representation == sel_rep
                and r.checkpoint_type == sel_ckpt
            ],
            key=lambda r: (r.recall, r.subject_id),
        )
        display_rows = [
            {
                "subject_id": r.subject_id,
                "n_trials": r.n_trials,
                "n_windows": r.n_windows,
                "n_correct": r.n_correct,
                "recall": round(r.recall, 4),
                "top_confused_subject_id": r.top_confused_subject_id,
                "top_confused_count": r.top_confused_count,
            }
            for r in filtered_recall[:_MAX_TABLE_ROWS]
        ]
        st.dataframe(display_rows, width="stretch", hide_index=True)
        if len(filtered_recall) > _MAX_TABLE_ROWS:
            st.caption(
                f"Showing first {_MAX_TABLE_ROWS} of {len(filtered_recall)} per-subject rows."
            )

    with st.expander("Protocol summary & diagnostics"):
        st.json(
            {
                "evaluated_protocols": list(EVAL_PROTOCOLS),
                "eligible_subjects_by_protocol": report.eligible_subjects_by_protocol,
                "eligible_windows_by_protocol": report.eligible_windows_by_protocol,
                "effective_folds_by_protocol": report.effective_folds_by_protocol,
                "min_distinct_teacher_folds_by_protocol": (
                    report.min_distinct_teacher_folds_by_protocol
                ),
                "median_distinct_teacher_folds_by_protocol": (
                    report.median_distinct_teacher_folds_by_protocol
                ),
                "failed_suppression_slices": list(s.failed_suppression_slices),
                "failed_below_cap_slices": list(s.failed_below_cap_slices),
            }
        )

with st.expander("Reproducible CLI command"):
    st.code(cli_preview, language="bash")
