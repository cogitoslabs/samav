"""Page 11: P1-S13 Frozen EDA Integration, Full-Multimodal Teacher & Marginal Lift Scorecard."""

from pathlib import Path
from typing import Any, Final

import plotly.graph_objects as go
import streamlit as st

from samav.compute.router import get_compute_backend
from samav.config.loader import ConfigLoadRequest, load_config, resolve_default_config_dir
from samav.config.schema import (
    ComputeBackendName,
    EncoderName,
    EvalMetricName,
    SplitProtocol,
    TeacherTrainerName,
)
from samav.embeddings.eda_pipeline import EdaEmbeddingRequest, run_eda_embedding_pipeline
from samav.embeddings.eeg_pipeline import resolve_embeddings_dir, resolve_processed_dir
from samav.embeddings.job_spec import build_remote_embedding_job_spec
from samav.errors import SamavError
from samav.eval.pipeline import EvalPipelineRequest, run_eval_pipeline
from samav.normalization.pipeline import (
    NormalizationPipelineRequest,
    resolve_normalized_dir,
    run_normalization_pipeline,
)
from samav.splits.pipeline import resolve_split_roots
from samav.teacher.data_loader import resolve_teacher_dirs
from samav.teacher.job_spec import build_remote_teacher_job_spec
from samav.teacher.pipeline import TeacherPipelineRequest, run_teacher_pipeline
from samav.ui.eda_helpers import (
    EdaStepScope,
    StatToken,
    build_bootstrap_forest_figure,
    build_dim_std_figure,
    build_norm_figure,
    cache_tokens_for_eda_page,
    check_eda_local_execution_policy,
    check_local_torch_availability,
    compute_marginal_eda_lift_kpis,
    compute_pca_2d,
    default_dry_run_for_backend,
    format_eda_embed_cli_command,
    format_eda_eval_cli_command,
    format_eda_norm_cli_command,
    format_eda_teacher_cli_command,
    is_skip_cloud_locked,
    load_eda_audit_status,
    load_eval_artifacts,
    load_norm_audit_status,
    load_teacher_audit_status,
    load_window_embeddings_with_manifest,
    resolve_ui_repo_root,
)

st.set_page_config(
    page_title="11 EDA Integration — SAMAV Workbench",
    page_icon="💧",
    layout="wide",
)

_STEP_SCOPE_OPTIONS: Final[dict[str, EdaStepScope]] = {
    "End-to-End Local (Embed -> Norm -> Full-Multimodal Teacher -> Lift Eval)": "end_to_end",
    "1. Extract EDA Embeddings": "embed",
    "2. Normalize EDA": "norm",
    "3. Train Full-Multimodal Teacher": "teacher",
    "4. Run EDA Lift Eval": "eval",
}

st.title("11 — Frozen EDA integration & marginal lift scorecard")
st.caption(
    "Inspect frozen EDAMAME/UME EDA embeddings, flatline sensor health, P1-S10 calm/neutral "
    "normalization, 3-modality Full-Multimodal Teacher status, and paired subject-level "
    "bootstrap EDA lift over the R1.2 multimodal Teacher."
)

for key, default in (
    ("eda_int_dataset", "deap"),
    ("eda_int_synthetic", True),
    ("eda_int_step_scope", next(iter(_STEP_SCOPE_OPTIONS))),
    ("eda_int_eda_encoder", "mock"),
    ("eda_int_eeg_encoder", "mock"),
    ("eda_int_ppg_encoder", "mock"),
    ("eda_int_trainer", "mock"),
    ("eda_int_backend", "local"),
    ("eda_int_n_bootstrap", 200),
    ("eda_int_dry_run", False),
    ("eda_int_force", False),
    ("eda_int_skip_cloud", True),
    ("eda_int_prev_context", None),
    ("eda_int_last_banner", None),
    ("eda_int_last_error", None),
):
    if key not in st.session_state:
        st.session_state[key] = default

with st.sidebar:
    st.header("EDA pipeline controls")
    dataset: str = st.selectbox("Dataset", options=["deap"], key="eda_int_dataset")
    mode_label = st.radio(
        "Mode",
        options=("Synthetic", "Real"),
        index=0 if st.session_state["eda_int_synthetic"] else 1,
        key="eda_int_mode_radio",
    )
    synthetic = mode_label == "Synthetic"
    st.session_state["eda_int_synthetic"] = synthetic
    step_label: str = st.selectbox(
        "Step scope",
        options=list(_STEP_SCOPE_OPTIONS),
        key="eda_int_step_scope",
    )
    step_scope = _STEP_SCOPE_OPTIONS[step_label]
    eda_encoder: EncoderName = st.selectbox(
        "EDA encoder",
        options=["mock", "edamame"],
        key="eda_int_eda_encoder",
    )
    eeg_encoder: EncoderName = st.selectbox(
        "EEG encoder",
        options=["mock", "luna", "reve"],
        key="eda_int_eeg_encoder",
    )
    ppg_encoder: EncoderName = st.selectbox(
        "PPG encoder",
        options=["mock", "normwear2"],
        key="eda_int_ppg_encoder",
    )
    trainer: TeacherTrainerName = st.selectbox(
        "Trainer",
        options=["mock", "torch"],
        key="eda_int_trainer",
    )
    backend: ComputeBackendName = st.selectbox(
        "Backend",
        options=["local", "colab", "aws_spot"],
        key="eda_int_backend",
    )
    n_bootstrap: int = st.number_input(
        "Bootstrap replicates (B)",
        min_value=100,
        max_value=50000,
        value=200 if synthetic else 2000,
        step=100,
        key="eda_int_n_bootstrap",
    )

    cur_ctx = (dataset, synthetic, step_scope, eda_encoder, backend)
    if st.session_state["eda_int_prev_context"] != cur_ctx:
        st.session_state["eda_int_prev_context"] = cur_ctx
        st.session_state["eda_int_last_banner"] = None
        st.session_state["eda_int_last_error"] = None
        st.session_state["eda_int_dry_run"] = default_dry_run_for_backend(backend)

    dry_run: bool = st.checkbox("Dry-run", key="eda_int_dry_run")
    force: bool = st.checkbox("Force recompute", key="eda_int_force")
    skip_cloud_locked = is_skip_cloud_locked(synthetic)
    if skip_cloud_locked:
        st.session_state["eda_int_skip_cloud"] = True
    skip_cloud: bool = st.checkbox(
        "Skip cloud (MLflow/DVC)",
        disabled=skip_cloud_locked,
        key="eda_int_skip_cloud",
    )
    run_clicked = st.button("Run selected step", type="primary", width="stretch", key="eda_int_run")

config_dir = resolve_default_config_dir()
repo_root = resolve_ui_repo_root(Path(__file__))


def _load_eda_cfg(
    *,
    teacher_preset: str = "full_multimodal",
    include_compute: bool = True,
) -> Any:
    ovs = [
        f"dataset={dataset}",
        f"embeddings=eda_{eda_encoder}",
        f"teacher={teacher_preset}",
        "eval=full_multimodal",
        f"eval.n_bootstrap={int(n_bootstrap)}",
    ]
    if trainer == "mock":
        ovs.extend(["teacher.latent_dim=32", "teacher.proj_dim=32", "teacher.max_epochs=6"])
    if include_compute:
        if backend == "colab":
            ovs.append("compute=colab_gpu")
        elif backend == "aws_spot":
            ovs.append("compute=spot_gpu")
    return load_config(ConfigLoadRequest(config_dir=config_dir, overrides=tuple(ovs)))


if run_clicked:
    st.session_state["eda_int_last_banner"] = None
    st.session_state["eda_int_last_error"] = None
    can_run, eda_msg = check_eda_local_execution_policy(
        step_scope=step_scope,
        eda_encoder=eda_encoder,
        dataset=dataset,
        backend=backend,
        synthetic=synthetic,
        force=force,
        skip_cloud=skip_cloud,
    )
    if not can_run and eda_msg is not None:
        st.session_state["eda_int_last_error"] = eda_msg
    else:
        torch_ok = True
        if step_scope in {"end_to_end", "teacher"}:
            torch_ok, torch_msg = check_local_torch_availability(
                dataset=dataset,
                mode="full_multimodal",
                trainer=trainer,
                eeg_encoder=eeg_encoder,
                ppg_encoder=ppg_encoder,
                backend=backend,
                synthetic=synthetic,
                dry_run=dry_run,
            )
            if not torch_ok and torch_msg is not None:
                st.session_state["eda_int_last_error"] = torch_msg
        if torch_ok:
            try:
                run_cfg = _load_eda_cfg()
                msgs: list[str] = []
                if step_scope in {"end_to_end", "embed"}:
                    if backend in {"colab", "aws_spot"}:
                        if run_cfg.dataset is None or run_cfg.embeddings is None:
                            raise SamavError("Missing dataset/embeddings config")
                        spec = build_remote_embedding_job_spec(
                            cfg=run_cfg,
                            dataset_cfg=run_cfg.dataset,
                            emb_cfg=run_cfg.embeddings,
                            backend=backend,
                            synthetic=synthetic,
                            force=force,
                            skip_cloud=skip_cloud,
                            skip_dvc=skip_cloud or synthetic,
                        )
                        runner = get_compute_backend(
                            run_cfg,
                            profile=spec.profile,
                            repo_root=repo_root,
                            data_dir=run_cfg.paths.data_dir,
                        )
                        res = runner.submit(spec, dry_run=dry_run)
                        msgs.append(f"embed: remote {backend} exit={res.exit_code}")
                    elif dry_run:
                        msgs.append("embed: dry-run OK (local)")
                    else:
                        emb_rep = run_eda_embedding_pipeline(
                            EdaEmbeddingRequest(
                                config=run_cfg,
                                synthetic=synthetic,
                                force=force,
                                skip_cloud=skip_cloud,
                                skip_dvc=skip_cloud or synthetic,
                                repo_root=repo_root,
                            )
                        )
                        msgs.append(
                            f"embed: {'PASS' if emb_rep.passed else 'FAIL'} "
                            f"({emb_rep.actual_windows} windows, "
                            f"{emb_rep.flatline_window_count} flatline)"
                        )
                if step_scope in {"end_to_end", "norm"}:
                    if dry_run:
                        msgs.append("norm: dry-run OK")
                    else:
                        n_rep = run_normalization_pipeline(
                            NormalizationPipelineRequest(
                                config=run_cfg,
                                dataset=dataset,
                                modality="eda",
                                encoder_name=eda_encoder,
                                synthetic=synthetic,
                                force=force,
                                skip_cloud=skip_cloud,
                                skip_dvc=skip_cloud or synthetic,
                                repo_root=repo_root,
                            )
                        )
                        msgs.append(f"norm: {'PASS' if n_rep.passed else 'FAIL'}")
                if step_scope in {"end_to_end", "teacher"}:
                    if backend in {"colab", "aws_spot"}:
                        if run_cfg.dataset is None or run_cfg.teacher is None:
                            raise SamavError("Missing dataset/teacher config")
                        t_spec = build_remote_teacher_job_spec(
                            cfg=run_cfg,
                            dataset_cfg=run_cfg.dataset,
                            teacher_cfg=run_cfg.teacher,
                            eeg_encoder=eeg_encoder,
                            ppg_encoder=ppg_encoder,
                            eda_encoder=eda_encoder,
                            trainer=trainer,
                            backend=backend,
                            synthetic=synthetic,
                            force=force,
                            strict_full=False,
                            skip_cloud=skip_cloud,
                            skip_dvc=skip_cloud or synthetic,
                        )
                        t_runner = get_compute_backend(
                            run_cfg,
                            profile=t_spec.profile,
                            repo_root=repo_root,
                            data_dir=run_cfg.paths.data_dir,
                        )
                        t_res = t_runner.submit(t_spec, dry_run=dry_run)
                        msgs.append(f"teacher: remote {backend} exit={t_res.exit_code}")
                    elif dry_run:
                        msgs.append("teacher: dry-run OK (local)")
                    else:
                        t_rep = run_teacher_pipeline(
                            TeacherPipelineRequest(
                                config=run_cfg,
                                dataset=dataset,
                                trainer=trainer,
                                eeg_encoder=eeg_encoder,
                                ppg_encoder=ppg_encoder,
                                eda_encoder=eda_encoder,
                                synthetic=synthetic,
                                force=force,
                                skip_cloud=skip_cloud,
                                skip_dvc=skip_cloud or synthetic,
                                repo_root=repo_root,
                            )
                        )
                        msgs.append(
                            f"teacher: {'PASS' if t_rep.passed else 'FAIL'} "
                            f"(params={t_rep.param_count:,})"
                        )
                if step_scope in {"end_to_end", "eval"}:
                    if dry_run:
                        msgs.append("eval: dry-run OK")
                    else:
                        e_rep = run_eval_pipeline(
                            EvalPipelineRequest(
                                config=run_cfg,
                                dataset=dataset,
                                synthetic=synthetic,
                                force=force,
                                skip_cloud=skip_cloud,
                                skip_dvc=skip_cloud or synthetic,
                            )
                        )
                        msgs.append(f"eval: {'PASS' if e_rep.passed else 'FAIL'}")
                st.session_state["eda_int_last_banner"] = " | ".join(msgs)
            except SamavError as exc:
                st.session_state["eda_int_last_error"] = str(exc)

if st.session_state["eda_int_last_error"]:
    st.error(str(st.session_state["eda_int_last_error"]))
if st.session_state["eda_int_last_banner"]:
    st.success(str(st.session_state["eda_int_last_banner"]))

try:
    cfg = _load_eda_cfg()
except SamavError as exc:
    st.error(f"Configuration error: {exc}")
    st.stop()

if (
    cfg.dataset is None
    or cfg.embeddings is None
    or cfg.splits is None
    or cfg.normalization is None
    or cfg.teacher is None
    or cfg.eval is None
):
    st.error("Missing required config sections for Page 11.")
    st.stop()

base_data_dir = cfg.paths.data_dir.resolve()
processed_dir = resolve_processed_dir(
    data_dir=base_data_dir,
    dataset_cfg=cfg.dataset,
    synthetic=synthetic,
)
embeddings_dir = resolve_embeddings_dir(
    data_dir=base_data_dir,
    dataset_cfg=cfg.dataset,
    embeddings_cfg=cfg.embeddings,
    synthetic=synthetic,
)
normalized_dir = resolve_normalized_dir(
    data_dir=base_data_dir,
    dataset=dataset,
    modality="eda",
    encoder_name=eda_encoder,
    norm_cfg=cfg.normalization,
    synthetic=synthetic,
)
_proc_unused, _splits_dir = resolve_split_roots(
    config=cfg,
    splits_cfg=cfg.splits,
    dataset=dataset,
    synthetic=synthetic,
    data_dir=base_data_dir,
    processed_dir=processed_dir,
)
teacher_dirs = resolve_teacher_dirs(
    config=cfg,
    dataset_cfg=cfg.dataset,
    splits_cfg=cfg.splits,
    norm_cfg=cfg.normalization,
    teacher_cfg=cfg.teacher,
    dataset=dataset,
    encoders_by_modality={"eeg": eeg_encoder, "ppg": ppg_encoder, "eda": eda_encoder},
    synthetic=synthetic,
)
eval_sub = cfg.eval.synthetic_eval_subdir if synthetic else cfg.eval.eval_subdir
eval_dir = (base_data_dir / eval_sub / dataset / "full_multimodal").resolve()

tokens = cache_tokens_for_eda_page(
    embeddings_dir=embeddings_dir,
    normalized_dir=normalized_dir,
    teacher_dir=teacher_dirs.teacher_dir,
    eval_dir=eval_dir,
    processed_dir=processed_dir,
)


@st.cache_data(max_entries=cfg.embeddings.ui_cache_entries, ttl=60, show_spinner=False)
def _cached_eda_bundle(
    emb_dir_s: str,
    norm_dir_s: str,
    teacher_dir_s: str,
    eval_dir_s: str,
    expected_dataset: str,
    expected_synthetic: bool,
    emb_max_bytes: int,
    norm_max_bytes: int,
    teacher_max_bytes: int,
    eval_max_audit: int,
    eval_max_parquet: int,
    _tokens: tuple[StatToken, ...],
) -> tuple[Any, Any, Any, Any]:
    return (
        load_eda_audit_status(Path(emb_dir_s), max_bytes=emb_max_bytes),
        load_norm_audit_status(Path(norm_dir_s), max_bytes=norm_max_bytes),
        load_teacher_audit_status(Path(teacher_dir_s), max_bytes=teacher_max_bytes),
        load_eval_artifacts(
            Path(eval_dir_s),
            max_audit_json_bytes=eval_max_audit,
            max_parquet_bytes=eval_max_parquet,
            expected_dataset=expected_dataset,
            expected_candidate_mode="full_multimodal",
            expected_is_synthetic=expected_synthetic,
        ),
    )


eda_res, norm_res, teacher_res, eval_res = _cached_eda_bundle(
    str(embeddings_dir),
    str(normalized_dir),
    str(teacher_dirs.teacher_dir),
    str(eval_dir),
    dataset,
    synthetic,
    cfg.embeddings.max_audit_json_bytes,
    cfg.normalization.max_audit_json_bytes,
    cfg.teacher.max_audit_json_bytes,
    cfg.eval.max_audit_json_bytes,
    cfg.eval.max_parquet_bytes,
    tokens,
)

eda_status, eda_report, eda_err = eda_res
norm_status, norm_report, norm_err = norm_res
teacher_status, teacher_report, teacher_err = teacher_res
eval_status, eval_report, boot_rows, conc_rows, eval_err = eval_res

st.subheader("EDA cache, flatline & pipeline health")
c1, c2, c3, c4, c5 = st.columns(5)
if eda_status == "ok" and eda_report is not None:
    c1.metric("EDA embedding gate", "PASS" if eda_report.passed else "FAIL")
    c2.metric(
        "Windows / baselines",
        f"{eda_report.actual_windows:,} / {eda_report.actual_baselines:,}",
    )
    c3.metric(
        "Flatline windows",
        f"{eda_report.flatline_window_count:,} ({eda_report.flatline_ratio:.1%})",
        help=(
            f"Baselines: {eda_report.flatline_baseline_count:,} "
            f"({eda_report.flatline_baseline_ratio:.1%})"
        ),
    )
    c4.metric(
        "Anti-collapse (median std)",
        f"{eda_report.window_median_dim_std:.3e}",
        delta=f"{eda_report.constant_subject_count} collapsed subjects",
        delta_color="off",
    )
else:
    c1.metric("EDA embedding gate", "ERROR" if eda_status == "error" else "MISSING")
    c2.metric("Windows / baselines", "-")
    c3.metric("Flatline windows", "-")
    c4.metric("Anti-collapse (median std)", "-")

stage_summary = (
    f"Norm: {norm_status.upper()} | Teacher: {teacher_status.upper()} | Eval: {eval_status.upper()}"
)
c5.metric(
    "Downstream stages",
    "READY"
    if (norm_status == "ok" and teacher_status == "ok" and eval_status == "ok")
    else "PARTIAL",
    help=stage_summary,
)

for label, status, err_msg, cli_cmd in (
    (
        "EDA embeddings",
        eda_status,
        eda_err,
        format_eda_embed_cli_command(
            dataset=dataset,
            encoder=eda_encoder,
            backend="local" if eda_encoder == "mock" else "colab",
            synthetic=synthetic,
            skip_cloud=skip_cloud,
        ),
    ),
    (
        "EDA normalization",
        norm_status,
        norm_err,
        format_eda_norm_cli_command(
            dataset=dataset,
            eda_encoder=eda_encoder,
            synthetic=synthetic,
            skip_cloud=skip_cloud,
        ),
    ),
    (
        "Full-Multimodal Teacher",
        teacher_status,
        teacher_err,
        format_eda_teacher_cli_command(
            dataset=dataset,
            eeg_encoder=eeg_encoder,
            ppg_encoder=ppg_encoder,
            eda_encoder=eda_encoder,
            trainer=trainer,
            backend=backend,
            synthetic=synthetic,
            skip_cloud=skip_cloud,
        ),
    ),
    (
        "EDA lift eval",
        eval_status,
        eval_err,
        format_eda_eval_cli_command(
            dataset=dataset,
            synthetic=synthetic,
            n_bootstrap=int(n_bootstrap),
            skip_cloud=skip_cloud,
        ),
    ),
):
    if status == "error":
        st.error(f"{label} error: {err_msg}")
    elif status == "missing":
        st.info(f"{label} not found yet. Run: `{cli_cmd}`")

if eda_status == "ok" and eda_report is not None and eda_report.passed:
    st.subheader("EDA embedding diagnostics")
    try:
        mat, meta_rows, dim_stds = load_window_embeddings_with_manifest(
            embeddings_dir=embeddings_dir,
            processed_dir=processed_dir,
            embedding_dim=eda_report.embedding_dim,
            max_parquet_bytes=cfg.embeddings.max_parquet_bytes,
            max_manifest_bytes=cfg.embeddings.max_manifest_bytes,
            include_arousal=True,
        )
        coords, ratios = compute_pca_2d(mat, seed=cfg.seed)
        color_by: str = (
            st.segmented_control(
                "Color PCA by",
                options=("subject_id", "arousal_bin", "quadrant"),
                default="subject_id",
                key="eda_int_pca_color",
            )
            or "subject_id"
        )
        import numpy as np

        norms = np.linalg.norm(mat.astype(np.float64), axis=1)
        plot_rows = [
            {
                **meta_rows[i],
                "pc1": float(coords[i, 0]),
                "pc2": float(coords[i, 1]),
                "l2_norm": float(norms[i]),
            }
            for i in range(len(meta_rows))
        ]
        groups: dict[str, list[dict[str, Any]]] = {}
        for row in plot_rows:
            groups.setdefault(str(row[color_by]), []).append(row)
        pca_fig = go.Figure()
        for grp in sorted(groups):
            pts = groups[grp]
            pca_fig.add_trace(
                go.Scatter(
                    x=[p["pc1"] for p in pts],
                    y=[p["pc2"] for p in pts],
                    mode="markers",
                    name=grp,
                    marker={"size": 6, "opacity": 0.78},
                )
            )
        pca_fig.update_layout(
            title=f"EDA window embeddings 2D PCA ({eda_encoder})",
            xaxis_title=f"PC1 ({ratios[0] * 100:.1f}%)",
            yaxis_title=f"PC2 ({ratios[1] * 100:.1f}%)",
            height=380,
            margin={"l": 20, "r": 20, "t": 45, "b": 40},
        )
        st.plotly_chart(pca_fig, width="stretch")

        diag_l, diag_r = st.columns(2)
        with diag_l:
            st.plotly_chart(
                build_norm_figure(plot_rows, title="EDA Window L2 Norm by Subject"),
                width="stretch",
            )
        with diag_r:
            st.plotly_chart(
                build_dim_std_figure(
                    [float(v) for v in dim_stds.tolist()],
                    eda_report.min_median_dim_std,
                    title="EDA Per-Dimension Std vs. Floor",
                ),
                width="stretch",
            )
    except (OSError, ValueError, SamavError) as exc:
        st.error(f"Could not render EDA embedding diagnostics: {exc}")

st.subheader("EDA lift scorecard (full_multimodal vs. reference models)")
if eval_status == "ok" and eval_report is not None:
    ec1, ec2, ec3 = st.columns(3)
    sel_proto: SplitProtocol = ec1.selectbox(
        "Protocol",
        options=list(cfg.splits.protocols),
        index=len(cfg.splits.protocols) - 1,
        key="eda_int_eval_proto",
    )
    sel_metric: EvalMetricName = ec2.selectbox(
        "Metric",
        options=["auroc", "balanced_accuracy", "macro_f1"],
        key="eda_int_eval_metric",
    )
    ref_options = sorted({r.reference_model for r in boot_rows}) or ["multimodal_teacher"]
    default_ref_idx = (
        ref_options.index("multimodal_teacher") if "multimodal_teacher" in ref_options else 0
    )
    sel_ref: str = ec3.selectbox(
        "Reference model",
        options=ref_options,
        index=default_ref_idx,
        key="eda_int_eval_ref",
    )

    lift_rows = compute_marginal_eda_lift_kpis(
        boot_rows,
        protocol=sel_proto,
        checkpoint_type="vk",
        reference_model="multimodal_teacher",
        metric=sel_metric,
    )
    if lift_rows:
        lc = st.columns(len(lift_rows))
        for col, item in zip(lc, lift_rows, strict=True):
            col.metric(
                f"Marginal EDA lift ({item['target']}, {sel_proto})",
                f"{item['delta_obs']:+.4f}",
                delta=f"95% CI [{item['ci_low']:+.4f}, {item['ci_high']:+.4f}]",
                delta_color="normal" if item["passed"] else "off",
            )

    forest_fig = build_bootstrap_forest_figure(
        rows=boot_rows,
        protocol=sel_proto,
        metric=sel_metric,
        reference_model=sel_ref,
    )
    st.plotly_chart(forest_fig, width="stretch")

    with st.expander("Paired bootstrap comparison table"):
        st.dataframe(
            [r.model_dump(mode="json") for r in boot_rows if r.protocol == sel_proto],
            width="stretch",
            hide_index=True,
        )
    with st.expander("DEAP concordance audit table"):
        st.dataframe(
            [r.model_dump(mode="json") for r in conc_rows if r.protocol == sel_proto],
            width="stretch",
            hide_index=True,
        )
