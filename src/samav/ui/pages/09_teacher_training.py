"""Page 9: Multimodal & EEG-Only Teacher Training and Dual-Checkpoint Inspector."""

from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import streamlit as st

from samav.compute.router import get_compute_backend
from samav.config.loader import ConfigLoadRequest, load_config, resolve_default_config_dir
from samav.config.schema import (
    CheckpointType,
    ComputeBackendName,
    EncoderName,
    SplitProtocol,
    TeacherMode,
    TeacherTrainerName,
)
from samav.errors import SamavError
from samav.teacher.data_loader import resolve_encoders_for_mode, resolve_teacher_dirs
from samav.teacher.job_spec import build_remote_teacher_job_spec
from samav.teacher.pipeline import (
    TeacherPipelineRequest,
    plan_teacher_dry_run,
    run_teacher_pipeline,
)
from samav.teacher.schemas import (
    HISTORY_FILENAME,
    LATENTS_FILENAME,
    TEACHER_MODES,
)
from samav.ui.eeg_embeddings_helpers import resolve_ui_repo_root
from samav.ui.teacher_helpers import (
    StatToken,
    build_classical_comparison_figure,
    build_comparison_rows,
    build_fold_training_curves_figure,
    build_oof_pca_figure,
    cache_tokens_for_teacher,
    check_local_torch_availability,
    compute_dual_checkpoint_kpis,
    compute_oof_pca_projection,
    default_dry_run_for_backend,
    format_teacher_cli_command,
    load_optional_baseline_summary,
    load_optional_teacher_audit,
)

st.set_page_config(
    page_title="09 Teacher Training — SAMAV Workbench",
    page_icon="🧠",
    layout="wide",
)

st.title("09 — Multimodal teacher training & dual checkpoints")
st.caption(
    "Inspect dual-checkpoint (V_K vs. Fixed Final Epoch) OOF leaderboards, "
    "Multimodal vs. EEG-Only vs. P1-S06 Classical comparisons, per-fold curves, and OOF L_T PCA."
)

# Initialize namespaced session state keys once
for key, default in (
    ("teacher_dataset", "deap"),
    ("teacher_synthetic", True),
    ("teacher_mode", "multimodal"),
    ("teacher_eeg_encoder", "mock"),
    ("teacher_ppg_encoder", "mock"),
    ("teacher_eda_encoder", "mock"),
    ("teacher_trainer", "mock"),
    ("teacher_backend", "local"),
    ("teacher_dry_run", False),
    ("teacher_last_error", None),
    ("teacher_last_banner", None),
    ("teacher_prev_context", None),
):
    if key not in st.session_state:
        st.session_state[key] = default

with st.sidebar:
    st.header("Teacher controls")
    dataset: str = st.selectbox("Dataset", options=["deap"], key="teacher_dataset")
    synthetic: bool = st.toggle("Synthetic mode", key="teacher_synthetic")
    mode_choice: str = st.selectbox(
        "Teacher variant",
        options=["multimodal", "full_multimodal", "eeg_only", "all"],
        key="teacher_mode",
    )
    eeg_encoder: EncoderName = st.selectbox(
        "EEG encoder",
        options=["mock", "luna", "reve"],
        key="teacher_eeg_encoder",
    )
    ppg_encoder: EncoderName = st.selectbox(
        "PPG encoder",
        options=["mock", "normwear2"],
        key="teacher_ppg_encoder",
    )
    eda_encoder: EncoderName = st.selectbox(
        "EDA encoder",
        options=["mock", "edamame"],
        disabled=(mode_choice != "full_multimodal"),
        help="Applies to full_multimodal mode. Use CLI --eda-encoder with --mode all.",
        key="teacher_eda_encoder",
    )
    trainer: TeacherTrainerName = st.selectbox(
        "Trainer",
        options=["mock", "torch"],
        key="teacher_trainer",
    )
    backend: ComputeBackendName = st.selectbox(
        "Backend",
        options=["local", "colab", "aws_spot"],
        key="teacher_backend",
    )

    cur_context = (
        dataset,
        synthetic,
        mode_choice,
        eeg_encoder,
        ppg_encoder,
        eda_encoder,
        trainer,
        backend,
    )
    prev_context = st.session_state["teacher_prev_context"]
    if prev_context != cur_context:
        st.session_state["teacher_prev_context"] = cur_context
        st.session_state["teacher_last_error"] = None
        st.session_state["teacher_last_banner"] = None
        if prev_context is None or prev_context[-1] != backend:
            st.session_state["teacher_dry_run"] = default_dry_run_for_backend(backend)

    dry_run: bool = st.checkbox("Dry-run", key="teacher_dry_run")
    force_retrain: bool = st.checkbox("Force retrain", value=False, key="teacher_force")
    run_clicked = st.button("Train & verify teacher", width="stretch", key="teacher_run_btn")

inspect_mode: TeacherMode = (
    "eeg_only"
    if mode_choice == "eeg_only"
    else ("full_multimodal" if mode_choice == "full_multimodal" else "multimodal")
)
_preset_by_mode: dict[TeacherMode, str] = {
    "multimodal": "default",
    "eeg_only": "eeg_only",
    "full_multimodal": "full_multimodal",
}
config_dir = resolve_default_config_dir()
repo_root = resolve_ui_repo_root(Path(__file__))

base_overrides: list[str] = [
    f"dataset={dataset}",
    f"teacher={_preset_by_mode[inspect_mode]}",
]
if trainer == "mock":
    base_overrides.extend(["teacher.latent_dim=32", "teacher.proj_dim=32", "teacher.max_epochs=6"])
if backend == "colab":
    base_overrides.append("compute=colab_gpu")
elif backend == "aws_spot":
    base_overrides.append("compute=spot_gpu")

cfg = load_config(ConfigLoadRequest(config_dir=config_dir, overrides=tuple(base_overrides)))
if cfg.dataset is None or cfg.splits is None or cfg.normalization is None or cfg.teacher is None:
    st.error("Required config sections (dataset, splits, normalization, teacher) are missing.")
    st.stop()
teacher_cfg = cfg.teacher

# Handle action button before rendering KPIs/charts
if run_clicked:
    st.session_state["teacher_last_error"] = None
    st.session_state["teacher_last_banner"] = None
    can_run, policy_msg = check_local_torch_availability(
        dataset=dataset,
        mode=mode_choice,
        trainer=trainer,
        eeg_encoder=eeg_encoder,
        ppg_encoder=ppg_encoder,
        eda_encoder=eda_encoder if mode_choice == "full_multimodal" else None,
        backend=backend,
        synthetic=synthetic,
        dry_run=dry_run,
    )
    if not can_run and policy_msg is not None:
        st.session_state["teacher_last_error"] = policy_msg
    else:
        modes_to_run: tuple[TeacherMode, ...] = (
            TEACHER_MODES if mode_choice == "all" else (inspect_mode,)
        )
        try:
            messages: list[str] = []
            for single_mode in modes_to_run:
                run_ov = [
                    f"dataset={dataset}",
                    f"teacher={_preset_by_mode[single_mode]}",
                ]
                if trainer == "mock":
                    run_ov.extend(
                        ["teacher.latent_dim=32", "teacher.proj_dim=32", "teacher.max_epochs=6"]
                    )
                if backend == "colab":
                    run_ov.append("compute=colab_gpu")
                elif backend == "aws_spot":
                    run_ov.append("compute=spot_gpu")
                run_cfg = load_config(
                    ConfigLoadRequest(config_dir=config_dir, overrides=tuple(run_ov))
                )
                if run_cfg.dataset is None or run_cfg.teacher is None:
                    st.error("Loaded config is missing dataset or teacher block.")
                    st.stop()

                if backend in {"colab", "aws_spot"}:
                    spec = build_remote_teacher_job_spec(
                        cfg=run_cfg,
                        dataset_cfg=run_cfg.dataset,
                        teacher_cfg=run_cfg.teacher,
                        eeg_encoder=eeg_encoder,
                        ppg_encoder=ppg_encoder,
                        eda_encoder=eda_encoder if single_mode == "full_multimodal" else None,
                        trainer=trainer,
                        backend=backend,
                        synthetic=synthetic,
                        force=force_retrain,
                        strict_full=False,
                        skip_cloud=True,
                        skip_dvc=True,
                    )
                    runner = get_compute_backend(
                        run_cfg,
                        profile=spec.profile,
                        repo_root=repo_root,
                        data_dir=run_cfg.paths.data_dir,
                    )
                    sub_res = runner.submit(spec, dry_run=dry_run)
                    messages.append(
                        f"{single_mode}: remote {backend} exit_code={sub_res.exit_code} "
                        f"(dry_run={sub_res.dry_run})"
                    )
                else:
                    req = TeacherPipelineRequest(
                        config=run_cfg,
                        dataset=dataset,
                        trainer=trainer,
                        eeg_encoder=eeg_encoder,
                        ppg_encoder=ppg_encoder,
                        eda_encoder=eda_encoder if single_mode == "full_multimodal" else None,
                        synthetic=synthetic,
                        force=force_retrain,
                        skip_cloud=True,
                        skip_dvc=True,
                        repo_root=repo_root,
                    )
                    if dry_run:
                        plan = plan_teacher_dry_run(req)
                        messages.append(
                            f"{single_mode}: dry-run OK ({plan.total_folds} folds, "
                            f"est. {plan.estimated_latents_bytes:,} bytes)"
                        )
                    else:
                        rep = run_teacher_pipeline(req)
                        messages.append(
                            f"{single_mode}: {'PASS' if rep.passed else 'FAIL'} "
                            f"(cache_hit={rep.cache_hit}, params={rep.param_count:,})"
                        )
            st.session_state["teacher_last_banner"] = " | ".join(messages)
        except SamavError as exc:
            st.session_state["teacher_last_error"] = str(exc)

if st.session_state["teacher_last_error"]:
    st.warning(str(st.session_state["teacher_last_error"]))
if st.session_state["teacher_last_banner"]:
    st.success(str(st.session_state["teacher_last_banner"]))

encoders_by_mod = resolve_encoders_for_mode(
    teacher_cfg,
    eeg_encoder=eeg_encoder,
    ppg_encoder=ppg_encoder,
    eda_encoder=eda_encoder if teacher_cfg.mode == "full_multimodal" else None,
)
dirs = resolve_teacher_dirs(
    config=cfg,
    dataset_cfg=cfg.dataset,
    splits_cfg=cfg.splits,
    norm_cfg=cfg.normalization,
    teacher_cfg=teacher_cfg,
    dataset=dataset,
    encoders_by_modality=encoders_by_mod,
    synthetic=synthetic,
)

base_data_dir = cfg.paths.data_dir.resolve()
teacher_sub = teacher_cfg.synthetic_teacher_subdir if synthetic else teacher_cfg.teacher_subdir
multimodal_dir = (base_data_dir / teacher_sub / dataset / "multimodal").resolve()
eeg_only_dir = (base_data_dir / teacher_sub / dataset / "eeg_only").resolve()
baselines_dir: Path | None = None
if cfg.baselines is not None:
    base_sub = (
        cfg.baselines.synthetic_baselines_subdir if synthetic else cfg.baselines.baselines_subdir
    )
    baselines_dir = (base_data_dir / base_sub / dataset).resolve()

audit_report = load_optional_teacher_audit(
    dirs.teacher_dir,
    max_bytes=teacher_cfg.max_audit_json_bytes,
)

if audit_report is None:
    cli_cmd = format_teacher_cli_command(
        dataset=dataset,
        mode=mode_choice,
        trainer=trainer,
        eeg_encoder=eeg_encoder,
        ppg_encoder=ppg_encoder,
        eda_encoder=eda_encoder if mode_choice == "full_multimodal" else None,
        backend=backend,
        synthetic=synthetic,
        skip_cloud=True,
    )
    st.info(
        f"No trained {inspect_mode} teacher audit found in `{dirs.teacher_dir}`. "
        f"Click **Train & verify teacher** in the sidebar or run:\n\n`{cli_cmd}`"
    )
else:
    loaded_encoders = {
        mod: prov.encoder_name for mod, prov in audit_report.modality_provenance.items()
    }
    loaded_summary = ", ".join(f"{mod}={enc}" for mod, enc in sorted(loaded_encoders.items()))
    st.caption(
        f"Loaded {audit_report.mode} artifact (`{dirs.teacher_dir}`) — "
        f"encoders: `{loaded_summary}` | trainer: `{audit_report.trainer}` | "
        f"generated: `{audit_report.generated_at_utc}`"
    )
    encoder_mismatches = [
        f"{mod}: loaded `{loaded_encoders[mod]}`, selected `{selected_enc}`"
        for mod, selected_enc in sorted(encoders_by_mod.items())
        if mod in loaded_encoders and loaded_encoders[mod] != selected_enc
    ]
    if encoder_mismatches:
        st.warning(
            f"Showing artifacts trained with different encoders ({'; '.join(encoder_mismatches)}). "
            "Teacher outputs are stored per dataset and mode only, so the latest run overwrites "
            "previous encoders.",
            icon=":material/warning:",
            title="Encoder mismatch",
        )

    kpis = compute_dual_checkpoint_kpis(audit_report)

    # 1. Dual-checkpoint KPI cards
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("5-gate status", "PASS" if kpis["passed"] else "FAIL")
    c2.metric(
        "Bi-Disjoint AUROC (V_K)",
        f"{kpis['bi_vk_auroc']:.4f}" if kpis["bi_vk_auroc"] is not None else "-",
        delta=(
            f"{kpis['bi_optimism_delta']:+.4f} vs final"
            if kpis["bi_optimism_delta"] is not None
            else None
        ),
    )
    c3.metric(
        "LOSO AUROC (V_K)",
        f"{kpis['loso_vk_auroc']:.4f}" if kpis["loso_vk_auroc"] is not None else "-",
        delta=(
            f"{kpis['loso_optimism_delta']:+.4f} vs final"
            if kpis["loso_optimism_delta"] is not None
            else None
        ),
    )
    c4.metric(
        "OOF L_T std (pooled / min-fold)",
        f"{kpis['pooled_std_vk']:.3e}",
        delta=f"min fold {kpis['min_fold_std_vk']:.3e}",
        delta_color="off",
    )
    c5.metric("Parameters", f"{kpis['param_count']:,}")

    # 2. Leaderboard & Classical Comparison Chart
    st.subheader("Dual-checkpoint leaderboard vs. P1-S06 classical baselines")
    ctrl_col1, ctrl_col2 = st.columns(2)
    selected_protocol: SplitProtocol = ctrl_col1.selectbox(
        "Evaluation protocol",
        options=list(cfg.splits.protocols),
        index=len(cfg.splits.protocols) - 1,
        key="teacher_cmp_protocol",
    )
    selected_metric: str = ctrl_col2.selectbox(
        "Metric",
        options=["auroc", "macro_f1", "balanced_accuracy"],
        key="teacher_cmp_metric",
    )

    mm_report = load_optional_teacher_audit(
        multimodal_dir, max_bytes=teacher_cfg.max_audit_json_bytes
    )
    eeg_report = load_optional_teacher_audit(
        eeg_only_dir, max_bytes=teacher_cfg.max_audit_json_bytes
    )
    base_summary = (
        load_optional_baseline_summary(baselines_dir) if baselines_dir is not None else None
    )
    cmp_rows, missing_notes = build_comparison_rows(
        protocol=selected_protocol,
        metric_name=selected_metric,
        multimodal_report=mm_report,
        eeg_only_report=eeg_report,
        baseline_summary=base_summary,
    )
    for note in missing_notes:
        st.info(note)
    if cmp_rows:
        cmp_fig = build_classical_comparison_figure(
            cmp_rows,
            protocol=selected_protocol,
            metric_label=selected_metric.upper(),
        )
        st.plotly_chart(cmp_fig, width="stretch")

    # 3. Per-Fold Training Curves
    st.subheader("Per-fold training & validation curves")
    history_path = dirs.teacher_dir / HISTORY_FILENAME
    if history_path.is_file() and not history_path.is_symlink():
        fold_records_for_proto = [
            r for r in audit_report.fold_records if r.protocol == selected_protocol
        ]
        if fold_records_for_proto:
            fold_ids = sorted(r.fold_id for r in fold_records_for_proto)
            sel_fold: int = st.selectbox(
                "Fold ID",
                options=fold_ids,
                key="teacher_curve_fold",
            )
            vk_epoch = next(r.vk_epoch for r in fold_records_for_proto if r.fold_id == sel_fold)
            hist_tbl = pq.read_table(history_path)
            fold_hist = [
                row
                for row in hist_tbl.to_pylist()
                if str(row["protocol"]) == selected_protocol and int(row["fold_id"]) == sel_fold
            ]
            curve_fig = build_fold_training_curves_figure(
                fold_hist,
                protocol=selected_protocol,
                fold_id=sel_fold,
                vk_epoch=vk_epoch,
            )
            st.plotly_chart(curve_fig, width="stretch")

    # 4. 2D PCA of OOF (role == 'test') L_T
    st.subheader("OOF Teacher latent space (2D PCA of L_T)")

    @st.cache_data(max_entries=teacher_cfg.ui_cache_entries)
    def _cached_oof_pca(
        _tokens: tuple[StatToken, ...],
        latents_file: str,
        manifest_file: str,
        latent_dim: int,
        proto: SplitProtocol,
        ckpt: str,
        fold_scope_val: int | str,
        seed: int,
    ) -> tuple[list[dict[str, Any]], tuple[float, float]]:
        ckpt_typed: CheckpointType = "vk" if ckpt == "vk" else "final"
        return compute_oof_pca_projection(
            latents_path=Path(latents_file),
            manifest_path=Path(manifest_file),
            latent_dim=latent_dim,
            protocol=proto,
            checkpoint_type=ckpt_typed,
            fold_scope=fold_scope_val,
            seed=seed,
        )

    p1, p2, p3 = st.columns(3)
    pca_ckpt: str = p1.selectbox("Checkpoint", options=["vk", "final"], key="teacher_pca_ckpt")
    fold_ids_proto = sorted(
        r.fold_id for r in audit_report.fold_records if r.protocol == selected_protocol
    )
    fold_scope_options: list[int | str] = [*fold_ids_proto, "pooled_test"]
    pca_fold_scope: int | str = p2.selectbox(
        "Fold basis scope",
        options=fold_scope_options,
        index=0,
        key="teacher_pca_fold_scope",
    )
    pca_color: str = p3.selectbox(
        "Color by",
        options=["quadrant", "subject_id", "valence_bin", "arousal_bin"],
        key="teacher_pca_color",
    )
    if pca_fold_scope == "pooled_test":
        st.caption(
            "Note: pooled test mode combines independently trained fold latent bases, "
            "so cross-fold rotation/reflection may separate folds geometrically."
        )

    latents_path = dirs.teacher_dir / LATENTS_FILENAME
    manifest_path = dirs.processed_dir / "manifest.parquet"
    if latents_path.is_file() and manifest_path.is_file():
        tokens = cache_tokens_for_teacher(
            teacher_dir=dirs.teacher_dir,
            processed_dir=dirs.processed_dir,
            splits_dir=dirs.splits_dir,
            protocols=cfg.splits.protocols,
            peer_eeg_only_dir=eeg_only_dir,
            baselines_dir=baselines_dir,
        )
        try:
            pts, ratios = _cached_oof_pca(
                tokens,
                str(latents_path),
                str(manifest_path),
                audit_report.latent_dim,
                selected_protocol,
                pca_ckpt,
                pca_fold_scope,
                cfg.seed,
            )
            pca_fig = build_oof_pca_figure(
                pts,
                explained_ratios=ratios,
                color_by=pca_color,
                title=(
                    f"OOF L_T 2D PCA ({selected_protocol} / {pca_ckpt.upper()} / "
                    f"scope={pca_fold_scope})"
                ),
            )
            st.plotly_chart(pca_fig, width="stretch")
        except ValueError as exc:
            st.warning(str(exc))
