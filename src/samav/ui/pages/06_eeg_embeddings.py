"""P1-S08 SAMAV Workbench Page 6: Frozen EEG Foundation Embedding Cache & PCA Inspector."""

from pathlib import Path
from typing import Any, Final, Literal

import numpy as np
import plotly.graph_objects as go
import pyarrow as pa
import streamlit as st

from samav.compute.router import get_compute_backend
from samav.config.loader import ConfigLoadRequest, load_config, resolve_default_config_dir
from samav.config.schema import (
    ComputeBackendName,
    DatasetConfig,
    EmbeddingsConfig,
    EncoderName,
    SamavConfig,
)
from samav.embeddings._adapter_utils import validate_hf_token_if_required
from samav.embeddings.base import EmbeddingVerificationResult
from samav.embeddings.eeg_pipeline import (
    EegEmbeddingRequest,
    resolve_embeddings_dir,
    resolve_processed_dir,
    run_eeg_embedding_pipeline,
)
from samav.embeddings.job_spec import build_remote_eeg_job_spec
from samav.embeddings.verifier import verify_eeg_embeddings
from samav.errors import SamavError
from samav.ui.eeg_embeddings_helpers import (
    StatToken,
    build_subject_norm_rows,
    cache_tokens_for_embeddings,
    check_local_execution_policy,
    compute_pca_2d,
    default_dry_run_for_backend,
    format_empty_state_message,
    load_window_embeddings_with_manifest,
)

st.set_page_config(page_title="EEG Embeddings — SAMAV Workbench", layout="wide")

_DATASET_OPTIONS: Final[tuple[str, ...]] = ("deap",)
_ENCODER_OPTIONS: Final[tuple[EncoderName, ...]] = ("luna", "reve", "mock")
_BACKEND_OPTIONS: Final[tuple[ComputeBackendName, ...]] = ("colab", "aws_spot", "local")


def _resolve_repo_root() -> Path:
    cwd = Path.cwd().resolve()
    if (cwd / "pyproject.toml").is_file() and (cwd / "src" / "samav").is_dir():
        return cwd
    return Path(__file__).resolve().parents[4]


def _load_runtime_config(
    dataset: str,
    encoder: EncoderName,
) -> tuple[SamavConfig, DatasetConfig, EmbeddingsConfig]:
    cfg = load_config(
        ConfigLoadRequest(
            config_dir=resolve_default_config_dir(),
            overrides=(f"dataset={dataset}", f"embeddings=eeg_{encoder}"),
        )
    )
    if cfg.dataset is None or cfg.embeddings is None:
        msg = "Both dataset and embeddings config sections are required"
        raise SamavError(msg)
    return cfg, cfg.dataset, cfg.embeddings


def _resolve_ui_cache_entries() -> int:
    try:
        _, _, emb_cfg = _load_runtime_config(_DATASET_OPTIONS[0], _ENCODER_OPTIONS[0])
    except SamavError:
        return 8
    return emb_cfg.ui_cache_entries


@st.cache_data(max_entries=_resolve_ui_cache_entries(), ttl=60, show_spinner=False)
def _cached_verify(
    _cfg: SamavConfig,
    embeddings_dir_str: str,
    processed_dir_str: str,
    synthetic: bool,
    tokens: tuple[StatToken, ...],
) -> EmbeddingVerificationResult:
    del tokens
    if _cfg.dataset is None or _cfg.embeddings is None:
        msg = "dataset and embeddings configs are required"
        raise SamavError(msg)
    return verify_eeg_embeddings(
        embeddings_dir=Path(embeddings_dir_str),
        processed_dir=Path(processed_dir_str),
        dataset_cfg=_cfg.dataset,
        embeddings_cfg=_cfg.embeddings,
        is_synthetic=synthetic,
        skip_dvc=synthetic,
    )


@st.cache_data(max_entries=_resolve_ui_cache_entries(), ttl=60, show_spinner=False)
def _cached_pca_bundle(
    embeddings_dir_str: str,
    processed_dir_str: str,
    embedding_dim: int,
    seed: int,
    max_parquet_bytes: int,
    max_manifest_bytes: int,
    tokens: tuple[StatToken, ...],
) -> tuple[list[dict[str, Any]], tuple[float, float], list[float]]:
    del tokens
    matrix, meta_rows, dim_stds = load_window_embeddings_with_manifest(
        embeddings_dir=Path(embeddings_dir_str),
        processed_dir=Path(processed_dir_str),
        embedding_dim=embedding_dim,
        max_parquet_bytes=max_parquet_bytes,
        max_manifest_bytes=max_manifest_bytes,
    )
    coords, ratios = compute_pca_2d(matrix, seed=seed)
    norms = np.linalg.norm(matrix.astype(np.float64, copy=False), axis=1)
    enriched: list[dict[str, Any]] = []
    for idx, row in enumerate(meta_rows):
        enriched.append(
            {
                **row,
                "pc1": float(coords[idx, 0]),
                "pc2": float(coords[idx, 1]),
                "l2_norm": float(norms[idx]),
            }
        )
    return enriched, ratios, [float(v) for v in dim_stds]


def _init_session_state() -> None:
    for key, default in (
        ("embed_last_context", None),
        ("embed_last_error", None),
        ("embed_last_banner", None),
        ("embed_last_dry_run_spec", None),
    ):
        if key not in st.session_state:
            st.session_state[key] = default


def _build_norm_figure(rows: list[dict[str, Any]]) -> go.Figure:
    by_subj: dict[str, list[float]] = {}
    for row in rows:
        by_subj.setdefault(str(row["subject_id"]), []).append(float(row["l2_norm"]))
    fig = go.Figure()
    for sid in sorted(by_subj):
        fig.add_trace(go.Box(y=by_subj[sid], name=sid, boxpoints="outliers"))
    fig.update_layout(
        title="Window L2 Norm Distribution by Subject",
        xaxis_title="Subject",
        yaxis_title="L2 Norm",
        showlegend=False,
        height=340,
        margin={"l": 20, "r": 20, "t": 45, "b": 40},
    )
    return fig


def _build_dim_std_figure(dim_stds: list[float], threshold: float) -> go.Figure:
    fig = go.Figure(data=[go.Histogram(x=dim_stds, nbinsx=24, name="Dim Std")])
    fig.add_vline(
        x=threshold,
        line_dash="dash",
        line_color="red",
        annotation_text=f"min={threshold:.1e}",
        annotation_position="top right",
    )
    fig.update_layout(
        title="Per-Dimension Standard Deviation vs. Anti-Collapse Threshold",
        xaxis_title="Feature Dimension Std",
        yaxis_title="Dimension Count",
        height=340,
        margin={"l": 20, "r": 20, "t": 45, "b": 40},
    )
    return fig


def _build_pca_figure(
    rows: list[dict[str, Any]],
    ratios: tuple[float, float],
    color_by: Literal["subject_id", "quadrant"],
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
                    f"wid={r['window_id']} {r['subject_id']} t={r['trial_idx']} {r['quadrant']}"
                    for r in grp_rows
                ],
                hoverinfo="text+x+y",
            )
        )
    fig.update_layout(
        title=f"2D PCA of Cached Window Embeddings (colored by {color_by})",
        xaxis_title=f"PC1 ({ratios[0] * 100.0:.1f}%)",
        yaxis_title=f"PC2 ({ratios[1] * 100.0:.1f}%)",
        height=460,
        margin={"l": 20, "r": 20, "t": 45, "b": 40},
    )
    return fig


def main() -> None:
    _init_session_state()
    st.title("06 EEG Foundation Embeddings")
    st.caption(
        "Frozen EEG foundation embedding cache health, provenance, L2 norm diagnostics, "
        "and interactive 2D PCA inspection (P1-S08)."
    )

    with st.sidebar:
        st.header("EEG Embedding Controls")
        dataset = st.selectbox("Dataset", options=_DATASET_OPTIONS, key="embed_dataset")
        mode_label = st.radio("Mode", options=("Synthetic", "Real"), key="embed_mode")
        synthetic = mode_label == "Synthetic"
        encoder = st.selectbox("Encoder", options=_ENCODER_OPTIONS, index=2, key="embed_encoder")
        backend = st.selectbox("Backend", options=_BACKEND_OPTIONS, index=2, key="embed_backend")

        context_key = (dataset, synthetic, encoder, backend)
        if st.session_state["embed_last_context"] != context_key:
            st.session_state["embed_last_context"] = context_key
            st.session_state["embed_last_error"] = None
            st.session_state["embed_last_banner"] = None
            st.session_state["embed_last_dry_run_spec"] = None
            st.session_state["embed_dry_run"] = default_dry_run_for_backend(backend)
            st.session_state["embed_skip_cloud"] = synthetic

        dry_run = st.checkbox(
            "Dry-run (render spec / check inputs)",
            value=default_dry_run_for_backend(backend),
            key="embed_dry_run",
        )
        force = st.checkbox("Force recompute", value=False, key="embed_force")
        skip_cloud = st.checkbox("Skip cloud (MLflow/DVC)", value=synthetic, key="embed_skip_cloud")
        trigger = st.button(
            "Extract & Verify EEG Embeddings",
            type="primary",
            key="embed_run_btn",
            use_container_width=True,
        )

    try:
        cfg, dataset_cfg, emb_cfg = _load_runtime_config(dataset, encoder)
    except SamavError as exc:
        st.error(f"Configuration error: {exc}")
        return

    data_dir = cfg.paths.data_dir.resolve()
    processed_dir = resolve_processed_dir(
        data_dir=data_dir,
        dataset_cfg=dataset_cfg,
        synthetic=synthetic,
    )
    embeddings_dir = resolve_embeddings_dir(
        data_dir=data_dir,
        dataset_cfg=dataset_cfg,
        embeddings_cfg=emb_cfg,
        synthetic=synthetic,
    )
    repo_root = _resolve_repo_root()

    if trigger:
        st.session_state["embed_last_error"] = None
        st.session_state["embed_last_banner"] = None
        st.session_state["embed_last_dry_run_spec"] = None
        try:
            if backend in {"colab", "aws_spot"}:
                validate_hf_token_if_required(emb_cfg)
                spec = build_remote_eeg_job_spec(
                    cfg=cfg,
                    dataset_cfg=dataset_cfg,
                    emb_cfg=emb_cfg,
                    backend=backend,
                    synthetic=synthetic,
                    force=force,
                    skip_cloud=skip_cloud,
                    skip_dvc=skip_cloud or synthetic,
                )
                runner = get_compute_backend(
                    cfg,
                    profile=spec.profile,
                    repo_root=repo_root,
                    data_dir=data_dir,
                )
                res = runner.submit(spec, dry_run=dry_run)
                if res.dry_run:
                    st.session_state["embed_last_banner"] = (
                        f"Rendered {backend} dry-run job spec for {spec.job_name}."
                    )
                    st.session_state["embed_last_dry_run_spec"] = res.rendered_spec
                elif res.exit_code == 0:
                    st.session_state["embed_last_banner"] = (
                        f"Completed {backend} job {spec.job_name} (exit 0)."
                    )
                else:
                    st.session_state["embed_last_error"] = (
                        f"Remote {backend} job exited with code {res.exit_code}."
                    )
            else:
                allowed, guidance = check_local_execution_policy(
                    encoder=encoder,
                    dataset=dataset,
                    synthetic=synthetic,
                    force=force,
                    skip_cloud=skip_cloud,
                )
                if not allowed:
                    st.session_state["embed_last_error"] = guidance
                elif dry_run:
                    manifest_exists = (processed_dir / "manifest.parquet").is_file()
                    st.session_state["embed_last_banner"] = (
                        f"Local dry-run OK: manifest_exists={manifest_exists}, "
                        f"output_dir={embeddings_dir}"
                    )
                else:
                    extracted_report = run_eeg_embedding_pipeline(
                        EegEmbeddingRequest(
                            config=cfg,
                            synthetic=synthetic,
                            force=force,
                            skip_cloud=skip_cloud,
                            skip_dvc=skip_cloud or synthetic,
                            backend="local",
                            data_dir=data_dir,
                            processed_dir=processed_dir,
                            embeddings_dir=embeddings_dir,
                            repo_root=repo_root,
                        )
                    )
                    st.session_state["embed_last_banner"] = (
                        f"Extracted & verified {extracted_report.actual_windows} windows and "
                        f"{extracted_report.actual_baselines} baselines "
                        f"({extracted_report.encoder_name}, "
                        f"D={extracted_report.embedding_dim})."
                    )
                    _cached_verify.clear()
                    _cached_pca_bundle.clear()
        except SamavError as exc:
            st.session_state["embed_last_error"] = str(exc)

    if st.session_state["embed_last_error"]:
        st.error(str(st.session_state["embed_last_error"]))
    if st.session_state["embed_last_banner"]:
        st.success(str(st.session_state["embed_last_banner"]))
    if st.session_state["embed_last_dry_run_spec"]:
        with st.expander("Rendered Remote Job Spec", expanded=True):
            st.code(str(st.session_state["embed_last_dry_run_spec"]), language="yaml")

    tokens = cache_tokens_for_embeddings(embeddings_dir, processed_dir)
    if not (embeddings_dir / "embedding_audit.json").is_file():
        st.info(
            format_empty_state_message(
                dataset=dataset,
                encoder=encoder,
                synthetic=synthetic,
            )
        )
        return

    verification = _cached_verify(
        cfg,
        str(embeddings_dir),
        str(processed_dir),
        synthetic,
        tokens,
    )
    report = verification.audit_report
    if report is None:
        st.error(
            "Verification failed before producing an audit report: "
            + "; ".join(verification.errors)
        )
        return

    row1 = st.columns(4)
    row1[0].metric("Overall Gate", "PASS" if verification.passed else "FAIL")
    row1[1].metric("Windows Cached", f"{report.actual_windows}/{report.expected_windows}")
    row1[2].metric("Baselines Cached", f"{report.actual_baselines}/{report.expected_baselines}")
    hygiene_total = report.window_nan_inf_count + report.baseline_nan_inf_count
    row1[3].metric("Numerical Hygiene", f"{hygiene_total} NaN/Inf")

    row2 = st.columns(4)
    row2[0].metric(
        "Anti-Collapse (W median std)",
        f"{report.window_median_dim_std:.3e}",
        help=f"Collapsed subjects: {report.constant_subject_count}",
    )
    rev_short = report.checkpoint_revision[:7] if report.checkpoint_revision else "local-mock"
    row2[1].metric("Encoder / Rev", f"{report.encoder_name} ({rev_short})")
    hw = report.hardware_telemetry
    row2[2].metric("Device / AMP", f"{hw.device} / {hw.amp_dtype}")
    row2[3].metric(
        "DVC / MLflow",
        f"{report.dvc_status} / {report.mlflow_run_id[:8] if report.mlflow_run_id else 'none'}",
    )

    if verification.errors:
        st.error("Verification errors: " + "; ".join(verification.errors))
    for warn in verification.warnings:
        st.warning(warn)

    if not verification.passed:
        st.warning("Embedding diagnostics and 2D PCA charts are skipped until verification passes.")
        return

    try:
        pca_rows, ratios, dim_stds = _cached_pca_bundle(
            str(embeddings_dir),
            str(processed_dir),
            report.embedding_dim,
            cfg.seed,
            emb_cfg.max_parquet_bytes,
            emb_cfg.max_manifest_bytes,
            tokens,
        )
    except (OSError, ValueError, KeyError, SamavError, pa.ArrowException) as exc:
        st.warning(f"Could not render embedding diagnostics/PCA charts: {exc}")
        return

    st.subheader("Norm & Variance Diagnostics")
    col_left, col_right = st.columns(2)
    with col_left:
        st.plotly_chart(_build_norm_figure(pca_rows), use_container_width=True)
    with col_right:
        st.plotly_chart(
            _build_dim_std_figure(dim_stds, report.min_median_dim_std),
            use_container_width=True,
        )

    st.subheader("Interactive 2D PCA Projection")
    color_mode = st.radio(
        "Color points by",
        options=("subject_id", "quadrant"),
        horizontal=True,
        key="embed_pca_color_by",
    )
    color_col: Literal["subject_id", "quadrant"] = (
        "quadrant" if color_mode == "quadrant" else "subject_id"
    )
    st.plotly_chart(_build_pca_figure(pca_rows, ratios, color_col), use_container_width=True)

    with st.expander("Per-Subject Norm & Baseline/Window Diagnostics", expanded=False):
        st.dataframe(build_subject_norm_rows(report), width="stretch", hide_index=True)


main()
