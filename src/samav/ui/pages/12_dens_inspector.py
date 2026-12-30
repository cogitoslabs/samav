"""P1-S14 SAMAV Workbench Page: DENS (ds003751) Inspector & DEAP Parity Card."""

import os
from pathlib import Path

import numpy as np
import streamlit as st
from numpy.typing import NDArray

from samav.config.loader import ConfigLoadRequest, load_config, resolve_default_config_dir
from samav.config.schema import DatasetConfig, SamavConfig
from samav.data.pipeline import DensPipelineRequest, run_dens_pipeline
from samav.data.verifier import check_dvc_status, load_manifest_table, load_subject_signals
from samav.errors import SamavError
from samav.ui.dens_inspector_helpers import (
    DensArtifactBundle,
    StatToken,
    build_concordance_table,
    build_quadrant_bar_figure,
    build_va_scatter_figure,
    build_waveform_figure,
    compute_deap_parity_summary,
    dens_cache_tokens,
    is_loopback_host,
    load_dens_audit_and_provenance,
    stat_token,
    validate_workspace_bids_dir,
)

st.set_page_config(page_title="DENS Inspector — SAMAV Workbench", layout="wide")


@st.cache_data(max_entries=8, show_spinner=False)
def _cached_load_bundle(
    proc_str: str,
    raw_str: str,
    tokens: tuple[StatToken, ...],
) -> DensArtifactBundle:
    _ = tokens
    return load_dens_audit_and_provenance(Path(proc_str), Path(raw_str))


@st.cache_data(max_entries=8, show_spinner=False)
def _cached_load_manifest_rows(
    proc_str: str,
    manifest_token: StatToken,
) -> list[dict[str, object]]:
    _ = manifest_token
    table = load_manifest_table(Path(proc_str))
    return list(table.to_pylist())


def _default_waveform_cache_entries() -> int:
    try:
        cfg_dir = resolve_default_config_dir()
        cfg = load_config(ConfigLoadRequest(config_dir=cfg_dir, overrides=("dataset=dens",)))
        if cfg.dataset is not None:
            return cfg.dataset.ui_waveform_cache_entries
    except SamavError:
        pass
    return 4


@st.cache_data(max_entries=_default_waveform_cache_entries(), show_spinner=False)
def _cached_load_subject_signals(
    proc_str: str,
    sig_rel: str,
    npz_token: StatToken,
) -> tuple[NDArray[np.float32], tuple[str, ...], int, int]:
    _ = npz_token
    return load_subject_signals(Path(proc_str), sig_rel)


def _load_configs() -> tuple[SamavConfig, DatasetConfig, DatasetConfig]:
    cfg_dir = resolve_default_config_dir()
    dens_samav_cfg = load_config(ConfigLoadRequest(config_dir=cfg_dir, overrides=("dataset=dens",)))
    deap_samav_cfg = load_config(ConfigLoadRequest(config_dir=cfg_dir, overrides=("dataset=deap",)))
    if dens_samav_cfg.dataset is None or deap_samav_cfg.dataset is None:
        msg = "SamavConfig.dataset missing for DEAP or DENS configuration."
        raise SamavError(msg)
    return dens_samav_cfg, dens_samav_cfg.dataset, deap_samav_cfg.dataset


def _render_cards(
    bundle: DensArtifactBundle,
    processed_dir: Path,
    deap_cfg: DatasetConfig,
    dens_cfg: DatasetConfig,
) -> None:
    report = bundle.audit_report
    if report is None:
        st.error(bundle.error_message or "Missing DENS audit report.")
        return
    live_dvc_status, live_dvc_warning = check_dvc_status(
        processed_dir,
        timeout_seconds=dens_cfg.dvc_status_timeout_seconds,
    )
    if report.passed:
        st.success(f"DENS verification PASSED ({report.source_type})")
    else:
        st.error(f"DENS verification FAILED ({len(report.errors)} errors)")
        for err in report.errors:
            st.error(err)
    if bundle.error_message:
        st.error(bundle.error_message)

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
    c1.metric(
        "Subjects",
        (
            f"{report.actual_subjects}/{report.expected_subjects} "
            f"(excl: {report.excluded_subjects_count})"
        ),
    )
    c2.metric("Windows", f"{report.actual_windows}/{report.expected_windows}")
    c3.metric("NaN/Inf | Flatlines", f"{report.nan_inf_count} | {report.flatline_channel_count}")
    c4.metric("Dropped Trials", str(report.dropped_trials_count))
    c5.metric("DVC / S3", f"{live_dvc_status} / {report.s3_raw_sync_status}")

    parity = compute_deap_parity_summary(processed_dir, deap_cfg, dens_cfg)
    p1, p2, p3, p4 = st.columns(4)
    p1.metric("Schema Parity vs DEAP", "PASS" if parity.passed else "FAIL")
    p2.metric(
        "Modality Profile",
        (
            f"{parity.n_eeg_channels} EEG + {parity.n_cardiac_channels} ECG [ppg], "
            f"{parity.n_eda_channels} EDA"
        ),
    )
    stim_density_label = (
        f"{report.unique_stimuli} stim | min {report.min_subjects_per_stimulus} subj/stim"
        if report.unique_stimuli is not None and report.min_subjects_per_stimulus is not None
        else "N/A"
    )
    p3.metric("Stimulus Density", stim_density_label)
    trials_range_label = (
        f"{report.min_trials_per_subject}..{report.max_trials_per_subject}"
        if report.min_trials_per_subject is not None and report.max_trials_per_subject is not None
        else "N/A"
    )
    p4.metric("Trials / Subject", trials_range_label)
    for detail in parity.details:
        st.warning(f"Parity check note: {detail}")


def _render_label_tab(
    rows: list[dict[str, object]],
    dens_cfg: DatasetConfig,
    stimulus_id_map: dict[str, int] | None,
) -> None:
    exclude_neutral = st.checkbox(
        "Preview excluding neutral-band rows (non-destructive)",
        value=False,
        key="dens_exclude_neutral",
    )
    active_rows = (
        [r for r in rows if not bool(r["is_neutral_valence"]) and not bool(r["is_neutral_arousal"])]
        if exclude_neutral
        else rows
    )
    if not active_rows:
        st.info("No rows remain under the active preview filter.")
        return

    col_left, col_right = st.columns(2)
    with col_left:
        st.plotly_chart(build_va_scatter_figure(active_rows, dens_cfg), width="stretch")
    with col_right:
        st.plotly_chart(build_quadrant_bar_figure(active_rows), width="stretch")

    st.subheader("Concordant vs. Discordant Breakdown by Stimulus")
    st.dataframe(build_concordance_table(active_rows, stimulus_id_map), width="stretch")


def _render_waveform_tab(processed_dir: Path, rows: list[dict[str, object]]) -> None:
    subjects = sorted({str(r["subject_id"]) for r in rows})
    if not subjects:
        st.info("No subjects available for waveform inspection.")
        return
    c1, c2, c3 = st.columns(3)
    sel_subject = c1.selectbox("Subject", subjects, key="dens_subject_id")
    subj_rows = [r for r in rows if str(r["subject_id"]) == sel_subject]
    stim_options = sorted({int(str(r["stimulus_id"])) for r in subj_rows})
    sel_stim = c2.selectbox("Stimulus ID", stim_options, key="dens_stimulus_id")
    stim_rows = [r for r in subj_rows if int(str(r["stimulus_id"])) == sel_stim]
    win_options = sorted({int(str(r["window_idx"])) for r in stim_rows})
    sel_win = c3.selectbox("Window Index", win_options, key="dens_window_idx")

    target = next(r for r in stim_rows if int(str(r["window_idx"])) == sel_win)
    sig_rel = str(target["signal_path"])
    try:
        signals, ch_names, sr_hz, baseline_end = _cached_load_subject_signals(
            str(processed_dir),
            sig_rel,
            stat_token("npz", processed_dir / sig_rel),
        )
    except SamavError as exc:
        st.error(f"Failed to load waveforms: {exc}")
        return

    fig = build_waveform_figure(
        signals,
        ch_names,
        trial_idx=int(str(target["trial_idx"])),
        start_sample=int(str(target["start_sample"])),
        end_sample=int(str(target["end_sample"])),
        baseline_end_sample=baseline_end,
        sample_rate_hz=sr_hz,
        title=(
            f"DENS {sel_subject} | Stimulus {sel_stim} (trial={target['trial_idx']}) | "
            f"Window {sel_win} ({target['quadrant']})"
        ),
    )
    st.plotly_chart(fig, width="stretch")


def main() -> None:
    st.session_state.setdefault("dens_last_error", None)
    st.session_state.setdefault("dens_last_banner", None)
    st.session_state.setdefault("dens_last_scope", None)

    st.title("DENS (ds003751) Inspector & DEAP Parity")
    try:
        dens_samav_cfg, dens_cfg, deap_cfg = _load_configs()
    except SamavError as exc:
        st.error(str(exc))
        return

    is_loopback = is_loopback_host(os.environ.get("SAMAV_UI_HOST", "127.0.0.1"))
    with st.sidebar:
        st.header("DENS Pipeline Controls")
        scope = st.radio("Dataset Scope", ("Synthetic DENS", "Real DENS"), key="dens_scope")
        if st.session_state["dens_last_scope"] is None:
            st.session_state["dens_last_scope"] = scope
        elif st.session_state["dens_last_scope"] != scope:
            st.session_state["dens_last_scope"] = scope
            st.session_state["dens_last_error"] = None
            st.session_state["dens_last_banner"] = None
            st.session_state["dens_skip_cloud"] = scope == "Synthetic DENS"
        is_synthetic = scope == "Synthetic DENS"

        subjects = st.slider(
            "Synthetic Subjects",
            min_value=dens_cfg.min_synthetic_subjects,
            max_value=dens_cfg.max_synthetic_subjects,
            value=min(4, dens_cfg.max_synthetic_subjects),
            disabled=not is_synthetic,
            key="dens_synth_subjects",
        )
        local_bids_str = ""
        if not is_synthetic:
            if is_loopback:
                local_bids_str = st.text_input(
                    "Local DENS BIDS dir (workspace-confined)",
                    value="",
                    placeholder="data/raw/dens",
                    key="dens_local_bids_dir",
                )
            else:
                st.info("Local path input disabled on non-loopback host.")
        skip_cloud = st.checkbox(
            "Skip Cloud (S3 / MLflow)",
            value=is_synthetic,
            key="dens_skip_cloud",
        )

        if st.button("Run DENS Canonicalization", type="primary", key="dens_run_btn"):
            st.session_state["dens_last_error"] = None
            st.session_state["dens_last_banner"] = None
            try:
                source_path: Path | None = None
                if not is_synthetic and local_bids_str.strip():
                    source_path = validate_workspace_bids_dir(
                        local_bids_str.strip(),
                        allowed_roots=(
                            dens_samav_cfg.paths.root_dir,
                            dens_samav_cfg.paths.data_dir,
                        ),
                    )
                with st.status("Running DENS canonicalization pipeline...", expanded=True):
                    result = run_dens_pipeline(
                        DensPipelineRequest(
                            config=dens_samav_cfg,
                            source_path=source_path,
                            synthetic=is_synthetic,
                            subjects=subjects,
                            skip_cloud=skip_cloud,
                        )
                    )
                st.cache_data.clear()
                if result.audit_report is None:
                    st.session_state["dens_last_error"] = "Pipeline returned no audit report."
                else:
                    st.session_state["dens_last_banner"] = (
                        f"Completed {scope}: {result.audit_report.actual_subjects} subjects, "
                        f"{result.audit_report.actual_windows} windows."
                    )
            except SamavError as exc:
                st.session_state["dens_last_error"] = str(exc)

    if st.session_state["dens_last_error"]:
        st.error(st.session_state["dens_last_error"])
    if st.session_state["dens_last_banner"]:
        st.success(st.session_state["dens_last_banner"])

    processed_dir = dens_samav_cfg.paths.data_dir / (
        dens_cfg.synthetic_processed_subdir if is_synthetic else dens_cfg.processed_subdir
    )
    raw_dir = dens_samav_cfg.paths.data_dir / (
        dens_cfg.synthetic_raw_subdir if is_synthetic else dens_cfg.raw_subdir
    )
    bundle = _cached_load_bundle(
        str(processed_dir),
        str(raw_dir),
        dens_cache_tokens(processed_dir, raw_dir),
    )
    if bundle.status == "missing":
        st.info(
            f"No canonical DENS outputs found at `{processed_dir}`. "
            "Use the sidebar button or run "
            "`uv run samav data run dens --synthetic --subjects 4 --skip-cloud --skip-dvc`."
        )
        return
    if bundle.status == "corrupt":
        st.error(bundle.error_message or "Corrupt or symlinked DENS artifacts detected.")
        return

    _render_cards(bundle, processed_dir, deap_cfg, dens_cfg)
    try:
        rows = _cached_load_manifest_rows(
            str(processed_dir),
            stat_token("manifest", processed_dir / "manifest.parquet"),
        )
    except SamavError as exc:
        st.error(f"Failed to load canonical DENS manifest: {exc}")
        return

    stim_map = bundle.provenance.stimulus_id_map if bundle.provenance is not None else None
    tab_labels, tab_waveforms = st.tabs(["Label & Concordance Audit", "Waveform Sanity Inspector"])
    with tab_labels:
        _render_label_tab(rows, dens_cfg, stim_map)
    with tab_waveforms:
        _render_waveform_tab(processed_dir, rows)


main()
