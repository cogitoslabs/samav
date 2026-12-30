"""P1-S10 SAMAV Workbench Page 8: Baseline Normalization & Subject-Suppression Inspector."""

from pathlib import Path
from typing import Any, Final

import plotly.graph_objects as go
import pyarrow as pa
import streamlit as st

from samav.config.loader import ConfigLoadRequest, load_config, resolve_default_config_dir
from samav.config.schema import (
    DatasetConfig,
    EmbeddingModality,
    EncoderName,
    NormalizationConfig,
    SamavConfig,
    SplitProtocol,
    SplitsConfig,
)
from samav.embeddings.eeg_pipeline import resolve_embeddings_dir, resolve_processed_dir
from samav.errors import SamavError
from samav.normalization.pipeline import (
    NormalizationPipelineRequest,
    resolve_normalized_dir,
    run_normalization_pipeline,
)
from samav.normalization.schemas import (
    NORMALIZATION_AUDIT_FILENAME,
    NormalizationVerificationResult,
)
from samav.normalization.verifier import verify_normalization
from samav.splits.pipeline import resolve_split_roots
from samav.ui.normalization_helpers import (
    ModalityOption,
    PcaColorOption,
    StatToken,
    build_fold_scale_rows,
    cache_tokens_for_normalization,
    format_norm_empty_state_message,
    load_before_after_pca_bundle,
    resolve_ui_repo_root,
)

st.set_page_config(page_title="Baseline normalization — SAMAV Workbench", layout="wide")

_DATASET_OPTIONS: Final[tuple[str, ...]] = ("deap",)
_MODALITY_OPTIONS: Final[tuple[ModalityOption, ...]] = ("eeg", "ppg", "eda", "all")
_EEG_ENCODER_OPTIONS: Final[tuple[EncoderName, ...]] = ("luna", "reve", "mock")
_PPG_ENCODER_OPTIONS: Final[tuple[EncoderName, ...]] = ("normwear2", "mock")
_EDA_ENCODER_OPTIONS: Final[tuple[EncoderName, ...]] = ("edamame", "mock")
_PCA_COLOR_OPTIONS: Final[tuple[PcaColorOption, ...]] = (
    "subject_id",
    "quadrant",
    "arousal_bin",
    "valence_bin",
)


def _resolve_repo_root() -> Path:
    return resolve_ui_repo_root(Path(__file__))


def _load_target_config(
    dataset: str,
    modality: EmbeddingModality,
    encoder: EncoderName,
) -> tuple[SamavConfig, DatasetConfig, SplitsConfig, NormalizationConfig]:
    cfg = load_config(
        ConfigLoadRequest(
            config_dir=resolve_default_config_dir(),
            overrides=(f"dataset={dataset}", f"embeddings={modality}_{encoder}"),
        )
    )
    if cfg.dataset is None or cfg.splits is None or cfg.normalization is None:
        msg = "dataset, splits, and normalization config sections are all required"
        raise SamavError(msg)
    return cfg, cfg.dataset, cfg.splits, cfg.normalization


def _resolve_ui_cache_entries() -> int:
    try:
        _, _, _, norm_cfg = _load_target_config(_DATASET_OPTIONS[0], "eeg", "mock")
    except SamavError:
        return 8
    return norm_cfg.ui_cache_entries


@st.cache_data(max_entries=_resolve_ui_cache_entries(), ttl=60, show_spinner=False)
def _cached_verify(
    _cfg: SamavConfig,
    normalized_dir_str: str,
    processed_dir_str: str,
    splits_dir_str: str,
    embeddings_dir_str: str,
    modality: EmbeddingModality,
    encoder: EncoderName,
    synthetic: bool,
    tokens: tuple[StatToken, ...],
) -> NormalizationVerificationResult:
    del tokens
    if _cfg.dataset is None or _cfg.splits is None or _cfg.normalization is None:
        msg = "dataset, splits, and normalization configs are required"
        raise SamavError(msg)
    return verify_normalization(
        normalized_dir=Path(normalized_dir_str),
        processed_dir=Path(processed_dir_str),
        splits_dir=Path(splits_dir_str),
        embeddings_dir=Path(embeddings_dir_str),
        dataset_cfg=_cfg.dataset,
        splits_cfg=_cfg.splits,
        norm_cfg=_cfg.normalization,
        embeddings_cfg=_cfg.embeddings,
        modality=modality,
        encoder_name=encoder,
        is_synthetic=synthetic,
    )


@st.cache_data(max_entries=_resolve_ui_cache_entries(), ttl=60, show_spinner=False)
def _cached_pca_bundle(
    embeddings_dir_str: str,
    normalized_dir_str: str,
    processed_dir_str: str,
    splits_dir_str: str,
    embedding_dim: int,
    centered_artifacts_emitted: bool,
    apply_zscore_view: bool,
    protocol: SplitProtocol,
    fold_id: int,
    seed: int,
    max_parquet_bytes: int,
    max_manifest_bytes: int,
    tokens: tuple[StatToken, ...],
) -> tuple[
    list[dict[str, Any]], tuple[float, float], list[dict[str, Any]], tuple[float, float], str
]:
    del tokens
    return load_before_after_pca_bundle(
        embeddings_dir=Path(embeddings_dir_str),
        normalized_dir=Path(normalized_dir_str),
        processed_dir=Path(processed_dir_str),
        splits_dir=Path(splits_dir_str),
        embedding_dim=embedding_dim,
        centered_artifacts_emitted=centered_artifacts_emitted,
        apply_zscore_view=apply_zscore_view,
        protocol=protocol,
        fold_id=fold_id,
        seed=seed,
        max_parquet_bytes=max_parquet_bytes,
        max_manifest_bytes=max_manifest_bytes,
    )


def _init_session_state() -> None:
    for key, default in (
        ("norm_last_context", None),
        ("norm_last_mode", None),
        ("norm_last_error", None),
        ("norm_last_banner", None),
    ):
        if key not in st.session_state:
            st.session_state[key] = default


def _build_pca_scatter(
    rows: list[dict[str, Any]],
    ratios: tuple[float, float],
    *,
    title: str,
    color_by: PcaColorOption,
) -> go.Figure:
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(str(row[color_by]), []).append(row)
    fig = go.Figure()
    for group_key in sorted(groups):
        grp_rows = groups[group_key]
        fig.add_trace(
            go.Scatter(
                x=[float(r["pc1"]) for r in grp_rows],
                y=[float(r["pc2"]) for r in grp_rows],
                mode="markers",
                name=group_key,
                opacity=0.8,
                text=[
                    f"wid={r['window_id']} {r['subject_id']} t={r['trial_idx']} "
                    f"role={r['role']} {r['quadrant']} "
                    f"A={r['arousal_bin']} V={r['valence_bin']}"
                    for r in grp_rows
                ],
                hoverinfo="text+x+y",
            )
        )
    fig.update_layout(
        title=title,
        xaxis_title=f"PC1 ({ratios[0] * 100.0:.1f}%)",
        yaxis_title=f"PC2 ({ratios[1] * 100.0:.1f}%)",
        height=440,
        margin={"l": 20, "r": 20, "t": 45, "b": 40},
    )
    return fig


_init_session_state()
st.title("08 Baseline normalization")
st.caption(
    "Per-subject pre-trial baseline centering, strictly train-only fold standardization, "
    "subject-cluster suppression (ISVR), and zero-leakage verification (P1-S10)."
)

with st.sidebar:
    st.header("Normalization controls")
    dataset = st.selectbox("Dataset", options=_DATASET_OPTIONS, key="norm_dataset")
    mode_label = st.radio("Mode", options=("Synthetic", "Real"), key="norm_mode")
    synthetic = mode_label == "Synthetic"
    modality_sel = st.selectbox(
        "Modality",
        options=_MODALITY_OPTIONS,
        index=0,
        key="norm_modality",
    )
    eeg_default_idx = 2 if synthetic else 0
    ppg_default_idx = 1 if synthetic else 0
    eeg_encoder = st.selectbox(
        "EEG encoder",
        options=_EEG_ENCODER_OPTIONS,
        index=eeg_default_idx,
        key="norm_eeg_encoder",
    )
    ppg_encoder = st.selectbox(
        "PPG encoder",
        options=_PPG_ENCODER_OPTIONS,
        index=ppg_default_idx,
        key="norm_ppg_encoder",
    )
    eda_default_idx = 1 if synthetic else 0
    eda_encoder = st.selectbox(
        "EDA encoder",
        options=_EDA_ENCODER_OPTIONS,
        index=eda_default_idx,
        disabled=(modality_sel != "eda"),
        help="Applies when Modality is set to 'eda'. 'all' stays scoped to EEG + PPG.",
        key="norm_eda_encoder",
    )

    context_key = (dataset, synthetic, modality_sel, eeg_encoder, ppg_encoder, eda_encoder)
    if st.session_state["norm_last_context"] != context_key:
        st.session_state["norm_last_context"] = context_key
        st.session_state["norm_last_error"] = None
        st.session_state["norm_last_banner"] = None
    if st.session_state["norm_last_mode"] != synthetic:
        st.session_state["norm_last_mode"] = synthetic
        st.session_state["norm_skip_cloud"] = synthetic

    force = st.checkbox("Force recompute", value=False, key="norm_force")
    skip_cloud = st.checkbox(
        "Skip cloud (MLflow/DVC)",
        value=synthetic,
        key="norm_skip_cloud",
    )
    trigger = st.button(
        "Run & verify normalization",
        type="primary",
        key="norm_run_btn",
        width="stretch",
    )

repo_root = _resolve_repo_root()
targets_to_run: list[tuple[EmbeddingModality, EncoderName]] = (
    [("eeg", eeg_encoder), ("ppg", ppg_encoder)]
    if modality_sel == "all"
    else [("eeg", eeg_encoder)]
    if modality_sel == "eeg"
    else [("ppg", ppg_encoder)]
    if modality_sel == "ppg"
    else [("eda", eda_encoder)]
)

if trigger:
    st.session_state["norm_last_error"] = None
    st.session_state["norm_last_banner"] = None
    completed: list[str] = []
    try:
        for mod, enc in targets_to_run:
            run_cfg, _ds_cfg, _sp_cfg, _n_cfg = _load_target_config(dataset, mod, enc)
            rep = run_normalization_pipeline(
                NormalizationPipelineRequest(
                    config=run_cfg,
                    dataset=dataset,
                    modality=mod,
                    encoder_name=enc,
                    synthetic=synthetic,
                    force=force,
                    skip_cloud=skip_cloud,
                    skip_dvc=skip_cloud or synthetic,
                    repo_root=repo_root,
                )
            )
            tag = "cache hit" if rep.cache_hit else "recomputed"
            completed.append(f"{mod}/{enc} ({tag})")
        st.session_state["norm_last_banner"] = (
            "Normalized & verified: " + ", ".join(completed) + "."
        )
        _cached_verify.clear()
        _cached_pca_bundle.clear()
    except SamavError as exc:
        prefix = f"Already promoted: {', '.join(completed)}. " if completed else ""
        st.session_state["norm_last_error"] = f"{prefix}{exc}"

if st.session_state["norm_last_error"]:
    st.error(str(st.session_state["norm_last_error"]))
if st.session_state["norm_last_banner"]:
    st.success(str(st.session_state["norm_last_banner"]))

if modality_sel == "all":
    inspect_modality: EmbeddingModality = (
        st.segmented_control(
            "Inspect modality",
            options=("eeg", "ppg"),
            default="eeg",
            key="norm_inspect_modality",
        )
        or "eeg"
    )
else:
    inspect_modality = modality_sel
inspect_encoder: EncoderName = (
    eeg_encoder
    if inspect_modality == "eeg"
    else (ppg_encoder if inspect_modality == "ppg" else eda_encoder)
)

try:
    cfg, dataset_cfg, splits_cfg, norm_cfg = _load_target_config(
        dataset,
        inspect_modality,
        inspect_encoder,
    )
except SamavError as exc:
    st.error(f"Configuration error: {exc}")
    st.stop()

data_dir = cfg.paths.data_dir.resolve()
processed_dir = resolve_processed_dir(
    data_dir=data_dir,
    dataset_cfg=dataset_cfg,
    synthetic=synthetic,
)
_proc_unused, splits_dir = resolve_split_roots(
    config=cfg,
    splits_cfg=splits_cfg,
    dataset=dataset,
    synthetic=synthetic,
    data_dir=data_dir,
    processed_dir=processed_dir,
)
splits_dir = splits_dir.resolve()
if cfg.embeddings is None:
    st.error("Embeddings configuration is required for Page 8.")
    st.stop()
embeddings_dir = resolve_embeddings_dir(
    data_dir=data_dir,
    dataset_cfg=dataset_cfg,
    embeddings_cfg=cfg.embeddings,
    synthetic=synthetic,
)
normalized_dir = resolve_normalized_dir(
    data_dir=data_dir,
    dataset=dataset,
    modality=inspect_modality,
    encoder_name=inspect_encoder,
    norm_cfg=norm_cfg,
    synthetic=synthetic,
)

audit_file = normalized_dir / NORMALIZATION_AUDIT_FILENAME
if normalized_dir.is_symlink():
    st.error(f"Refusing symlink normalized directory: {normalized_dir}")
    st.stop()
if audit_file.is_symlink():
    st.error(f"Refusing symlink {NORMALIZATION_AUDIT_FILENAME}: {audit_file}")
    st.stop()
if not audit_file.is_file():
    st.info(
        format_norm_empty_state_message(
            dataset=dataset,
            modality=inspect_modality,
            encoder=inspect_encoder,
            synthetic=synthetic,
        )
    )
    st.stop()

protocol_options = splits_cfg.protocols
selected_protocol: SplitProtocol = (
    st.segmented_control(
        "Split protocol",
        options=protocol_options,
        default=protocol_options[0],
        key="norm_protocol",
    )
    or protocol_options[0]
)

tokens = cache_tokens_for_normalization(
    normalized_dir=normalized_dir,
    embeddings_dir=embeddings_dir,
    processed_dir=processed_dir,
    splits_dir=splits_dir,
    protocol=selected_protocol,
)

verification = _cached_verify(
    cfg,
    str(normalized_dir),
    str(processed_dir),
    str(splits_dir),
    str(embeddings_dir),
    inspect_modality,
    inspect_encoder,
    synthetic,
    tokens,
)
report = verification.audit_report
if report is None:
    err_text = "; ".join(verification.errors)
    if "not normalized" in err_text.lower() or "not found" in err_text.lower():
        st.info(
            format_norm_empty_state_message(
                dataset=dataset,
                modality=inspect_modality,
                encoder=inspect_encoder,
                synthetic=synthetic,
            )
        )
    else:
        st.error(f"Verification failed before producing an audit report: {err_text}")
    st.stop()

max_fold_diff = max(report.fold_max_abs_diff_mean, report.fold_max_abs_diff_std)
gate4_passed = not any(err.startswith("Gate 4") for err in verification.errors)
total_clamped = sum(s.clamped_dim_count for s in report.fold_scale_summaries)
max_clamped = max((s.clamped_dim_count for s in report.fold_scale_summaries), default=0)

kpi_row = st.columns(5)
kpi_row[0].metric("Overall gate", "PASS" if verification.passed else "FAIL")
kpi_row[1].metric(
    "Zero fold leakage",
    f"{'PASS' if gate4_passed else 'FAIL'} ({max_fold_diff:.2e})",
    help=(
        f"Subset: {report.fold_calibration_subset} | "
        f"Fallback folds: {len(report.calibration_fallback_folds)}"
    ),
)
if report.centered_artifacts_emitted:
    isvr_value = f"{report.suppression.isvr_before:.3f} -> {report.suppression.isvr_after:.3f}"
    isvr_help = f"ISVR reduction: {report.suppression.isvr_reduction_pct:+.1f}%"
else:
    isvr_value = "Fold-zscore only"
    isvr_help = f"Raw ISVR: {report.suppression.isvr_before:.3f}"
kpi_row[2].metric("ISVR before -> after", isvr_value, help=isvr_help)
kpi_row[3].metric(
    "Numerical hygiene",
    f"{report.nan_inf_count} NaN/Inf",
    help=f"Clamped dims total/max: {total_clamped}/{max_clamped}",
)
split_summary_text = ",".join(
    f"{k}:{v[:8]}" for k, v in sorted(report.split_sha256_by_protocol.items())
)
kpi_row[4].metric(
    "Provenance SHA-256",
    f"{report.manifest_sha256[:8]} / {report.encoder_config_hash[:8]}",
    help=(
        f"manifest={report.manifest_sha256[:12]} | "
        f"encoder={report.encoder_config_hash[:12]} | "
        f"splits={split_summary_text}"
    ),
)

if verification.errors:
    st.error("Verification errors: " + "; ".join(verification.errors))
for warn in verification.warnings:
    st.warning(warn)

fold_rows = build_fold_scale_rows(report, protocol=selected_protocol)
fold_ids = [int(r["fold_id"]) for r in fold_rows] or [0]

if not verification.passed:
    st.warning("Before/after PCA plots are skipped until verification passes.")
else:
    st.subheader("Before vs. after 2D PCA projection")
    ctrl_cols = st.columns([2, 1, 2], vertical_alignment="bottom")
    with ctrl_cols[0]:
        color_by: PcaColorOption = (
            st.segmented_control(
                "Color points by",
                options=_PCA_COLOR_OPTIONS,
                default="subject_id",
                key="norm_pca_color_by",
            )
            or "subject_id"
        )
    with ctrl_cols[1]:
        selected_fold = st.selectbox(
            "Fold ID",
            options=fold_ids,
            index=0,
            key="norm_fold_id",
        )
    with ctrl_cols[2]:
        if report.centered_artifacts_emitted:
            apply_zscore_view = st.checkbox(
                "Apply selected fold post-centering z-score",
                value=False,
                key="norm_apply_fold_zscore_view",
            )
        else:
            apply_zscore_view = True
            st.caption(
                "Showing raw vs. selected fold train-standardized view (centering disabled)."
            )

    try:
        before_rows, raw_ratios, after_rows, after_ratios, after_label = _cached_pca_bundle(
            str(embeddings_dir),
            str(normalized_dir),
            str(processed_dir),
            str(splits_dir),
            report.embedding_dim,
            report.centered_artifacts_emitted,
            apply_zscore_view,
            selected_protocol,
            selected_fold,
            cfg.seed,
            norm_cfg.max_parquet_bytes,
            norm_cfg.max_manifest_bytes,
            tokens,
        )
    except (OSError, ValueError, KeyError, SamavError, pa.ArrowException) as exc:
        st.warning(f"Could not render before/after 2D PCA plots: {exc}")
    else:
        col_before, col_after = st.columns(2)
        with col_before:
            st.plotly_chart(
                _build_pca_scatter(
                    before_rows,
                    raw_ratios,
                    title=f"Raw embeddings ({inspect_modality}/{inspect_encoder})",
                    color_by=color_by,
                ),
                width="stretch",
                alt=(
                    f"2D PCA scatter plot of raw {inspect_modality} embeddings "
                    f"colored by {color_by}"
                ),
            )
        with col_after:
            st.plotly_chart(
                _build_pca_scatter(
                    after_rows,
                    after_ratios,
                    title=after_label,
                    color_by=color_by,
                ),
                width="stretch",
                alt=(
                    f"2D PCA scatter plot of normalized {inspect_modality} embeddings "
                    f"({after_label}) colored by {color_by}"
                ),
            )

st.subheader("Fold-local scale audit table")
st.dataframe(
    fold_rows,
    width="stretch",
    hide_index=True,
    alt=f"Fold-local mean and std scale audit table for protocol {selected_protocol}",
)
