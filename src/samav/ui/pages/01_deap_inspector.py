"""P1-S03 SAMAV Workbench Page: DEAP Canonicalization, Label Audit & Waveform Inspector."""

import os
from collections import defaultdict
from pathlib import Path
from typing import Final

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from numpy.typing import NDArray
from plotly.subplots import make_subplots

from samav.config.loader import ConfigLoadRequest, load_config
from samav.config.schema import DatasetConfig, SamavConfig
from samav.data.pipeline import DeapPipelineRequest, run_deap_pipeline
from samav.data.verifier import (
    check_dvc_status,
    load_audit_report,
    load_manifest_table,
    load_subject_signals,
)
from samav.errors import DataIngestionError, SamavError

_LOOPBACK_HOSTS: Final[frozenset[str]] = frozenset({"127.0.0.1", "localhost", "::1"})
_WAVEFORM_CHANNELS: Final[tuple[str, ...]] = ("Fp1", "Fp2", "Cz", "PPG", "EDA")

st.set_page_config(page_title="DEAP Inspector — SAMAV Workbench", layout="wide")


def _is_loopback_host(host: str) -> bool:
    return host.strip().lower() in _LOOPBACK_HOSTS


def _validate_workspace_path(raw_path: str, *, allowed_roots: tuple[Path, ...]) -> Path:
    candidate = Path(raw_path).expanduser().resolve()
    for root in allowed_roots:
        if candidate.is_relative_to(root.resolve()):
            return candidate
    msg = f"Local path must reside within workspace roots: {[str(r) for r in allowed_roots]}"
    raise DataIngestionError(msg)


@st.cache_data(max_entries=16, show_spinner=False)
def _cached_load_subject_signals(
    proc_str: str,
    sig_rel: str,
) -> tuple[NDArray[np.float32], tuple[str, ...], int, int]:
    return load_subject_signals(Path(proc_str), sig_rel)


def _load_deap_config() -> tuple[SamavConfig, DatasetConfig]:
    default_config_dir = Path(__file__).resolve().parents[4] / "configs"
    cfg = load_config(ConfigLoadRequest(config_dir=default_config_dir))
    if cfg.dataset is None:
        msg = "SamavConfig.dataset is missing from Hydra configuration."
        raise SamavError(msg)
    return cfg, cfg.dataset


def _render_health_cards(processed_dir: Path, dataset_cfg: DatasetConfig) -> None:
    report = load_audit_report(processed_dir)
    live_dvc_status, live_dvc_warning = check_dvc_status(
        processed_dir,
        timeout_seconds=dataset_cfg.dvc_status_timeout_seconds,
    )
    if report.passed:
        st.success(f"DEAP verification PASSED ({report.source_type})")
    else:
        st.error(f"DEAP verification FAILED ({len(report.errors)} errors)")
        for err in report.errors:
            st.error(err)

    warnings = [
        warn
        for warn in report.warnings
        if not warn.startswith("dvc status ") and not warn.startswith("dvc binary not installed")
    ]
    if live_dvc_warning is not None:
        warnings.append(live_dvc_warning)
    for warn in warnings:
        st.warning(warn)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Subjects", f"{report.actual_subjects}/{report.expected_subjects}")
    c2.metric("Windows", f"{report.actual_windows}/{report.expected_windows}")
    c3.metric("Schema Valid", "YES" if report.schema_valid else "NO")
    c4.metric(
        "NaN/Inf | Flatlines",
        f"{report.nan_inf_count} | {report.flatline_channel_count}",
    )
    c5.metric("DVC / S3", f"{live_dvc_status} / {report.s3_raw_sync_status}")


def _render_label_audit_tab(rows: list[dict[str, object]], dataset_cfg: DatasetConfig) -> None:
    exclude_neutral = st.checkbox(
        "Preview excluding neutral-band rows (non-destructive)",
        value=False,
    )
    active_rows = (
        [
            row
            for row in rows
            if not bool(row["is_neutral_valence"]) and not bool(row["is_neutral_arousal"])
        ]
        if exclude_neutral
        else rows
    )

    if not active_rows:
        st.info("No rows remain under the active preview filter.")
        return

    valences = [float(str(r["valence_raw"])) for r in active_rows]
    arousals = [float(str(r["arousal_raw"])) for r in active_rows]
    quads = [str(r["quadrant"]) for r in active_rows]
    hover = [
        f"{r['subject_id']} | stim {r['stimulus_id']} | win {r['window_idx']} | {r['quadrant']}"
        for r in active_rows
    ]

    scatter = go.Figure()
    for quad_name, color in (
        ("HAHV", "#2ca02c"),
        ("HALV", "#d62728"),
        ("LAHV", "#1f77b4"),
        ("LALV", "#7f7f7f"),
    ):
        xs = [v for v, q in zip(valences, quads, strict=True) if q == quad_name]
        ys = [a for a, q in zip(arousals, quads, strict=True) if q == quad_name]
        texts = [t for t, q in zip(hover, quads, strict=True) if q == quad_name]
        if xs:
            scatter.add_trace(
                go.Scatter(
                    x=xs,
                    y=ys,
                    mode="markers",
                    name=quad_name,
                    text=texts,
                    hovertemplate="%{text}<br>V=%{x:.2f}, A=%{y:.2f}<extra></extra>",
                    marker={"size": 6, "color": color, "opacity": 0.65},
                )
            )

    scatter.add_vrect(
        x0=dataset_cfg.neutral_band_low,
        x1=dataset_cfg.neutral_band_high,
        fillcolor="rgba(180,180,180,0.18)",
        line_width=0,
    )
    scatter.add_hrect(
        y0=dataset_cfg.neutral_band_low,
        y1=dataset_cfg.neutral_band_high,
        fillcolor="rgba(180,180,180,0.18)",
        line_width=0,
    )
    scatter.add_vline(x=dataset_cfg.sam_cutoff, line_dash="dash", line_color="#333333")
    scatter.add_hline(y=dataset_cfg.sam_cutoff, line_dash="dash", line_color="#333333")
    scatter.update_layout(
        title="SAM Valence-Arousal Distribution (locked 5.0 cutoff, shaded [4.5, 5.5] band)",
        xaxis_title="Valence (SAM 1-9)",
        yaxis_title="Arousal (SAM 1-9)",
        xaxis={"range": [dataset_cfg.sam_min, dataset_cfg.sam_max]},
        yaxis={"range": [dataset_cfg.sam_min, dataset_cfg.sam_max]},
        height=460,
    )

    col_left, col_right = st.columns([3, 2])
    with col_left:
        st.plotly_chart(scatter, width="stretch")

    with col_right:
        counts = {
            q: sum(1 for item in quads if item == q) for q in ("HAHV", "HALV", "LAHV", "LALV")
        }
        bar = go.Figure(
            data=[
                go.Bar(
                    x=list(counts.keys()),
                    y=list(counts.values()),
                    marker_color=["#2ca02c", "#d62728", "#1f77b4", "#7f7f7f"],
                )
            ]
        )
        bar.update_layout(
            title="4-Quadrant Class Balance",
            xaxis_title="Quadrant",
            yaxis_title="Windows",
            height=460,
        )
        st.plotly_chart(bar, width="stretch")

    st.subheader("Concordant vs. Discordant Breakdown by stimulus_id (evaluation-only)")
    by_stim: dict[int, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        by_stim[int(str(row["stimulus_id"]))].append(row)

    summary_rows: list[dict[str, object]] = []
    for stim_id in sorted(by_stim):
        grp = by_stim[stim_id]
        concordant = sum(1 for item in grp if bool(item["audit_is_concordant"]))
        discordant = len(grp) - concordant
        mean_agree = sum(float(str(item["audit_consensus_agreement_ratio"])) for item in grp) / len(
            grp
        )
        summary_rows.append(
            {
                "stimulus_id": stim_id,
                "windows": len(grp),
                "concordant": concordant,
                "discordant": discordant,
                "concordant_ratio": round(concordant / len(grp), 4),
                "mean_peer_agreement": round(mean_agree, 4),
            }
        )
    st.dataframe(summary_rows, width="stretch", hide_index=True)


def _render_waveform_tab(
    processed_dir: Path,
    rows: list[dict[str, object]],
    dataset_cfg: DatasetConfig,
) -> None:
    subjects = sorted({str(r["subject_id"]) for r in rows})
    if not subjects:
        st.info("No subjects available.")
        return

    c1, c2, c3 = st.columns(3)
    sel_subject = c1.selectbox("Subject", subjects)
    subj_rows = [r for r in rows if str(r["subject_id"]) == sel_subject]
    stimuli = sorted({int(str(r["stimulus_id"])) for r in subj_rows})
    sel_stimulus = c2.selectbox("Stimulus ID", stimuli)
    stim_rows = [r for r in subj_rows if int(str(r["stimulus_id"])) == sel_stimulus]
    win_indices = sorted({int(str(r["window_idx"])) for r in stim_rows})
    sel_window_idx = c3.selectbox("Window Index", win_indices)

    matched = [r for r in stim_rows if int(str(r["window_idx"])) == sel_window_idx]
    if not matched:
        st.warning("No matching window found.")
        return
    target = matched[0]
    signal_path = str(target["signal_path"])
    trial_idx = int(str(target["trial_idx"]))
    start_sample = int(str(target["start_sample"]))
    end_sample = int(str(target["end_sample"]))
    baseline_end = int(str(target["baseline_end_sample"]))

    try:
        signals, channel_names, sr_hz, _ = _cached_load_subject_signals(
            str(processed_dir),
            signal_path,
        )
    except SamavError as exc:
        st.error(f"Failed to load waveforms: {exc}")
        return

    name_to_idx = {name: idx for idx, name in enumerate(channel_names)}
    chosen = [name for name in _WAVEFORM_CHANNELS if name in name_to_idx]
    if not chosen:
        st.warning("Expected EEG/PPG/EDA channels not found in archive.")
        return

    base_t = (np.arange(baseline_end, dtype=np.float64) - baseline_end) / float(sr_hz)
    win_t = np.arange(
        start_sample - baseline_end, end_sample - baseline_end, dtype=np.float64
    ) / float(sr_hz)

    fig = make_subplots(rows=len(chosen), cols=1, shared_xaxes=True, subplot_titles=chosen)
    for row_idx, ch_name in enumerate(chosen, start=1):
        ch_idx = name_to_idx[ch_name]
        base_sig = signals[trial_idx, ch_idx, :baseline_end]
        win_sig = signals[trial_idx, ch_idx, start_sample:end_sample]
        fig.add_trace(
            go.Scatter(
                x=base_t,
                y=base_sig,
                mode="lines",
                name=f"{ch_name} baseline",
                line={"color": "#636efa"},
            ),
            row=row_idx,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=win_t,
                y=win_sig,
                mode="lines",
                name=f"{ch_name} window",
                line={"color": "#00cc96"},
            ),
            row=row_idx,
            col=1,
        )
        fig.add_vrect(
            x0=float(base_t[0]),
            x1=0.0,
            fillcolor="rgba(99,110,250,0.12)",
            line_width=0,
            row=row_idx,
            col=1,
        )

    fig.update_layout(
        title=(
            f"Subject {sel_subject} | Stimulus {sel_stimulus} (trial_idx={trial_idx}) | "
            f"Window {sel_window_idx} ({target['quadrant']})"
        ),
        xaxis_title="Time relative to trial start (s)",
        showlegend=False,
        height=180 * len(chosen) + 120,
    )
    st.plotly_chart(fig, width="stretch")


def main() -> None:
    st.session_state.setdefault("deap_last_error", None)
    st.session_state.setdefault("deap_last_banner", None)
    st.session_state.setdefault("deap_last_scope", None)

    st.title("DEAP Canonicalization & Label Inspector")

    try:
        cfg, dataset_cfg = _load_deap_config()
    except SamavError as exc:
        st.error(str(exc))
        return

    ui_host = os.environ.get("SAMAV_UI_HOST", "127.0.0.1")
    is_loopback = _is_loopback_host(ui_host)

    with st.sidebar:
        st.header("Pipeline Controls")
        scope = st.radio("Dataset Scope", ("Synthetic DEAP", "Real DEAP"))
        if st.session_state["deap_last_scope"] is None:
            st.session_state["deap_last_scope"] = scope
        elif st.session_state["deap_last_scope"] != scope:
            st.session_state["deap_last_scope"] = scope
            st.session_state["deap_last_error"] = None
            st.session_state["deap_last_banner"] = None
        is_synthetic = scope == "Synthetic DEAP"
        subjects = st.slider(
            "Synthetic Subjects",
            min_value=dataset_cfg.min_synthetic_subjects,
            max_value=dataset_cfg.max_synthetic_subjects,
            value=min(4, dataset_cfg.max_synthetic_subjects),
            disabled=not is_synthetic,
        )
        zip_path_str = ""
        if not is_synthetic:
            if is_loopback:
                zip_path_str = st.text_input(
                    "Local DEAP .zip path (workspace-confined)",
                    value="",
                    placeholder="data/raw/deap/data_preprocessed_python.zip",
                )
            else:
                st.info("Local path input disabled on non-loopback host.")
        skip_cloud = st.checkbox("Skip Cloud (S3 / MLflow)", value=is_synthetic)

        if st.button("Run Canonicalization", type="primary"):
            st.session_state["deap_last_error"] = None
            st.session_state["deap_last_banner"] = None
            try:
                source_path: Path | None = None
                if not is_synthetic and zip_path_str.strip():
                    source_path = _validate_workspace_path(
                        zip_path_str.strip(),
                        allowed_roots=(cfg.paths.root_dir, cfg.paths.data_dir),
                    )
                with st.status("Running DEAP canonicalization pipeline...", expanded=True):
                    result = run_deap_pipeline(
                        DeapPipelineRequest(
                            config=cfg,
                            source_path=source_path,
                            synthetic=is_synthetic,
                            subjects=subjects,
                            skip_cloud=skip_cloud,
                        )
                    )
                st.cache_data.clear()
                st.session_state["deap_last_banner"] = (
                    f"Completed {scope}: {result.audit_report.actual_subjects} subjects, "
                    f"{result.audit_report.actual_windows} windows."
                )
            except DataIngestionError as exc:
                st.session_state["deap_last_error"] = str(exc)
            except SamavError as exc:
                st.session_state["deap_last_error"] = str(exc)

    if st.session_state["deap_last_error"]:
        st.warning(st.session_state["deap_last_error"])
    if st.session_state["deap_last_banner"]:
        st.success(st.session_state["deap_last_banner"])

    processed_dir = cfg.paths.data_dir / (
        dataset_cfg.synthetic_processed_subdir if is_synthetic else dataset_cfg.processed_subdir
    )
    if not (processed_dir / "audit_report.json").is_file():
        st.info(
            f"No canonical DEAP outputs found at `{processed_dir}`. "
            "Use the sidebar button or run `uv run samav data run deap --synthetic --skip-cloud`."
        )
        return

    try:
        _render_health_cards(processed_dir, dataset_cfg)
        table = load_manifest_table(processed_dir)
        rows = table.to_pylist()
    except SamavError as exc:
        st.error(f"Failed to load canonical DEAP dataset: {exc}")
        return

    tab_labels, tab_waveforms = st.tabs(["Label & Concordance Audit", "Waveform Sanity Inspector"])
    with tab_labels:
        _render_label_audit_tab(rows, dataset_cfg)
    with tab_waveforms:
        _render_waveform_tab(processed_dir, rows, dataset_cfg)


main()
