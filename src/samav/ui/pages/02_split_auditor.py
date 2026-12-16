"""P1-S04 SAMAV Workbench Page 2: Leak-Free Split Auditor & Subject x Stimulus Heatmap."""

from pathlib import Path
from typing import Final

import plotly.graph_objects as go
import pyarrow.parquet as pq
import streamlit as st

from samav.config.loader import ConfigLoadRequest, load_config, resolve_default_config_dir
from samav.config.schema import SamavConfig, SplitProtocol, SplitsConfig
from samav.errors import SamavError
from samav.splits.pipeline import (
    SplitsPipelineRequest,
    resolve_split_roots,
    resolve_splits_config,
    run_splits_pipeline,
)
from samav.splits.schemas import FoldHeatmapData, RoleClassStats, SplitAuditReport
from samav.splits.verifier import (
    MANIFEST_VERIFY_COLUMNS,
    build_fold_heatmap_data,
    compute_fold_class_balance,
    load_manifest_for_splits,
    verify_splits_dir,
)

_CODE_TO_ROLE_NAME: Final[dict[int, str]] = {
    -1: "Absent",
    0: "Excluded",
    1: "Train",
    2: "Val",
    3: "Test",
}
# Discrete 5-band Plotly colorscale mapping [-1, 0, 1, 2, 3] over normalized [0, 1].
_HEATMAP_COLORSCALE: Final[list[list[object]]] = [
    [0.0, "#e5e7eb"],
    [0.2, "#e5e7eb"],
    [0.2, "#9ca3af"],
    [0.4, "#9ca3af"],
    [0.4, "#2563eb"],
    [0.6, "#2563eb"],
    [0.6, "#f59e0b"],
    [0.8, "#f59e0b"],
    [0.8, "#16a34a"],
    [1.0, "#16a34a"],
]

st.set_page_config(page_title="Split Auditor — SAMAV Workbench", layout="wide")


def _load_splits_runtime_config() -> tuple[SamavConfig, SplitsConfig]:
    cfg = load_config(ConfigLoadRequest(config_dir=resolve_default_config_dir()))
    splits_cfg = resolve_splits_config(cfg)
    return cfg, splits_cfg


def _resolve_heatmap_cache_entries() -> int:
    try:
        _, splits_cfg = _load_splits_runtime_config()
    except SamavError:
        return 32
    return splits_cfg.ui_heatmap_cache_entries


@st.cache_data(max_entries=_resolve_heatmap_cache_entries(), show_spinner=False)
def _load_fold_view(
    processed_dir_str: str,
    splits_dir_str: str,
    protocol: SplitProtocol,
    fold_id: int,
    max_manifest_bytes: int,
    max_split_bytes: int,
) -> tuple[FoldHeatmapData, dict[str, RoleClassStats]]:
    processed_path = Path(processed_dir_str)
    split_path = Path(splits_dir_str) / f"{protocol}.parquet"
    if split_path.stat().st_size > max_split_bytes:
        msg = f"{split_path.name} exceeds max_split_parquet_bytes ({max_split_bytes})"
        raise SamavError(msg)
    manifest_table, _ = load_manifest_for_splits(
        processed_path,
        columns=MANIFEST_VERIFY_COLUMNS,
        max_manifest_bytes=max_manifest_bytes,
    )
    split_table = pq.read_table(split_path)
    heatmap = build_fold_heatmap_data(manifest_table, split_table, fold_id)
    balance = compute_fold_class_balance(manifest_table, split_table, fold_id)
    return heatmap, balance


def _discover_datasets(data_dir: Path) -> list[str]:
    found: set[str] = set()
    for base in (data_dir / "processed", data_dir / "synthetic" / "processed"):
        if base.is_dir():
            for child in sorted(base.iterdir()):
                if child.is_dir() and not child.name.startswith("."):
                    found.add(child.name)
    if not found:
        return ["deap"]
    ordered = sorted(found)
    if "deap" in ordered:
        ordered.remove("deap")
        ordered.insert(0, "deap")
    return ordered


def _render_gate_cards(report: SplitAuditReport, protocols: tuple[SplitProtocol, ...]) -> None:
    cols = st.columns(len(protocols))
    for col, protocol in zip(cols, protocols, strict=True):
        summary = report.protocols.get(protocol)
        with col, st.container(border=True):
            st.subheader(protocol.upper())
            if summary is None:
                st.error("FAIL: Missing protocol audit summary")
                continue
            if summary.passed:
                st.success(f"PASS ({summary.num_folds} folds)")
            else:
                st.error(f"FAIL ({len(summary.errors)} errors)")
            c1, c2 = st.columns(2)
            c1.metric("Window / Trial leaks", f"{summary.window_leaks} / {summary.trial_leaks}")
            c2.metric(
                "Subject / Stimulus leaks",
                f"{summary.subject_leaks} / {summary.stimulus_leaks}",
            )
            st.caption(f"DVC status: `{report.dvc_status}` | Size: {summary.file_bytes:,} bytes")
            st.caption("Canonical SHA-256")
            st.code(summary.split_sha256, language=None)
            for err in summary.errors:
                st.error(err)


def _render_heatmap(heatmap: FoldHeatmapData, *, protocol: SplitProtocol) -> None:
    z_rows = [list(row) for row in heatmap.role_codes]
    hover_rows: list[list[str]] = []
    for r_idx, subj_id in enumerate(heatmap.subject_ids):
        hover_row: list[str] = []
        for c_idx, stim_id in enumerate(heatmap.stimulus_ids):
            code = heatmap.role_codes[r_idx][c_idx]
            role_label = _CODE_TO_ROLE_NAME.get(code, "Unknown")
            win_count = heatmap.window_counts[r_idx][c_idx]
            hover_row.append(
                f"Subject: {subj_id}<br>Stimulus: {stim_id}<br>"
                f"Role: {role_label}<br>Windows: {win_count}"
            )
        hover_rows.append(hover_row)

    fig = go.Figure(
        data=[
            go.Heatmap(
                z=z_rows,
                x=[str(stim_id) for stim_id in heatmap.stimulus_ids],
                y=list(heatmap.subject_ids),
                zmin=-1,
                zmax=3,
                colorscale=_HEATMAP_COLORSCALE,
                text=hover_rows,
                hoverinfo="text",
                colorbar={
                    "title": "Role",
                    "tickvals": [-1, 0, 1, 2, 3],
                    "ticktext": ["Absent", "Excluded", "Train", "Val", "Test"],
                },
                xgap=1,
                ygap=1,
            )
        ]
    )
    fig.update_layout(
        title=(
            f"{protocol.upper()} — Fold {heatmap.fold_id} Subject x Stimulus Matrix "
            f"({len(heatmap.subject_ids)} x {len(heatmap.stimulus_ids)})"
        ),
        xaxis_title="Stimulus ID",
        yaxis_title="Subject ID",
        yaxis={"autorange": "reversed"},
        height=max(360, min(720, 22 * len(heatmap.subject_ids) + 180)),
    )
    st.plotly_chart(
        fig,
        width="stretch",
        alt=(
            f"Subject by stimulus fold role heatmap for {protocol} fold {heatmap.fold_id}, "
            "showing disjoint train, validation, test, and excluded blocks."
        ),
    )


def _render_class_balance_chart(
    balance: dict[str, RoleClassStats],
    *,
    protocol: SplitProtocol,
    fold_id: int,
) -> None:
    categories = ["Valence=1", "Arousal=1", "HAHV", "HALV", "LAHV", "LALV"]
    role_colors = {"train": "#2563eb", "val": "#f59e0b", "test": "#16a34a"}

    fig = go.Figure()
    for role in ("train", "val", "test"):
        stats = balance[role]
        denom = stats.window_count if stats.window_count > 0 else 1
        proportions = [
            stats.valence_pos_count / denom,
            stats.arousal_pos_count / denom,
            stats.quadrant_counts["HAHV"] / denom,
            stats.quadrant_counts["HALV"] / denom,
            stats.quadrant_counts["LAHV"] / denom,
            stats.quadrant_counts["LALV"] / denom,
        ]
        fig.add_trace(
            go.Bar(
                name=f"{role.capitalize()} (n={stats.window_count})",
                x=categories,
                y=proportions,
                marker_color=role_colors[role],
                hovertemplate="%{x}: %{y:.1%}<extra>%{fullData.name}</extra>",
            )
        )

    fig.update_layout(
        title=f"{protocol.upper()} — Fold {fold_id} Class Balance Proportions",
        barmode="group",
        xaxis_title="Label / Quadrant",
        yaxis_title="Proportion of Role Windows",
        yaxis={"range": [0.0, 1.0], "tickformat": ".0%"},
        height=420,
    )
    st.plotly_chart(
        fig,
        width="stretch",
        alt=(
            f"Grouped bar chart comparing valence, arousal, and quadrant proportions across "
            f"train, validation, and test splits for {protocol} fold {fold_id}."
        ),
    )


st.session_state.setdefault("splits_last_error", None)
st.session_state.setdefault("splits_last_banner", None)
st.session_state.setdefault("splits_last_context", None)

st.title("Leak-Free Split Auditor")

try:
    cfg, splits_cfg = _load_splits_runtime_config()
except SamavError as exc:
    st.error(str(exc))
    st.stop()

max_manifest_bytes = (
    cfg.dataset.max_manifest_bytes if cfg.dataset is not None else splits_cfg.max_manifest_bytes
)
dataset_options = _discover_datasets(cfg.paths.data_dir)

with st.sidebar:
    st.header("Split controls")
    selected_dataset = st.selectbox("Dataset", dataset_options, key="splits_dataset")
    scope = st.radio("Scope", ("Synthetic", "Real"), key="splits_scope")
    is_synthetic = scope == "Synthetic"

    current_context = (selected_dataset, scope)
    if st.session_state["splits_last_context"] is None:
        st.session_state["splits_last_context"] = current_context
    elif st.session_state["splits_last_context"] != current_context:
        st.session_state["splits_last_context"] = current_context
        st.session_state["splits_last_error"] = None
        st.session_state["splits_last_banner"] = None

    processed_dir, splits_dir = resolve_split_roots(
        config=cfg,
        splits_cfg=splits_cfg,
        dataset=selected_dataset,
        synthetic=is_synthetic,
    )

    available_subjects: int | None = None
    if (processed_dir / "manifest.parquet").is_file():
        try:
            subj_tbl, _ = load_manifest_for_splits(
                processed_dir,
                columns=("subject_id",),
                max_manifest_bytes=max_manifest_bytes,
            )
            available_subjects = len(set(subj_tbl.column("subject_id").to_pylist()))
        except SamavError:
            available_subjects = None

    if available_subjects is not None and available_subjects >= 3:
        default_k = min(splits_cfg.k_folds, available_subjects)
        max_k = min(64, available_subjects)
        if available_subjects < splits_cfg.k_folds:
            st.info(
                f"Detected {available_subjects} subjects (< default k={splits_cfg.k_folds}); "
                f"fold count initialized to k={default_k}."
            )
    else:
        default_k = splits_cfg.k_folds
        max_k = 64

    selected_k = int(
        st.number_input(
            "Fold count (k)",
            min_value=3,
            max_value=max_k,
            value=default_k,
            step=1,
            key="splits_k_folds",
        )
    )
    skip_cloud = st.checkbox(
        "Skip Cloud (MLflow)",
        value=is_synthetic,
        key="splits_skip_cloud",
    )

    if st.button(
        "Generate & Verify Splits",
        type="primary",
        icon=":material/verified:",
        width="stretch",
        key="splits_generate_btn",
    ):
        st.session_state["splits_last_error"] = None
        st.session_state["splits_last_banner"] = None
        try:
            with st.status("Generating and verifying leak-free splits...", expanded=True):
                result = run_splits_pipeline(
                    SplitsPipelineRequest(
                        config=cfg,
                        dataset=selected_dataset,
                        synthetic=is_synthetic,
                        k_folds_override=selected_k,
                        skip_cloud=skip_cloud,
                    )
                )
            st.cache_data.clear()
            st.session_state["splits_last_banner"] = (
                f"Generated and verified {len(result.audit_report.protocols)} protocols "
                f"for {selected_dataset} ({scope}, k={selected_k})."
            )
        except SamavError as exc:
            st.session_state["splits_last_error"] = str(exc)

if st.session_state["splits_last_error"]:
    st.error(st.session_state["splits_last_error"])
if st.session_state["splits_last_banner"]:
    st.success(st.session_state["splits_last_banner"])

if not (splits_dir / "split_audit.json").is_file():
    st.info(
        f"No split artifacts found at `{splits_dir}`. "
        "Click **Generate & Verify Splits** in the sidebar or run "
        f"`uv run samav splits generate {selected_dataset}"
        f"{' --synthetic --k-folds 4' if is_synthetic else ''} --skip-cloud`."
    )
    st.stop()

report = verify_splits_dir(
    processed_dir,
    splits_dir,
    splits_cfg,
    dataset=selected_dataset,
    is_synthetic=is_synthetic,
    max_manifest_bytes=max_manifest_bytes,
    check_dvc=True,
)

for warn in report.warnings:
    st.warning(warn)
if not report.passed:
    for err in report.errors:
        st.error(err)

_render_gate_cards(report, splits_cfg.protocols)

available_protocols = [
    p for p in splits_cfg.protocols if p in report.protocols and report.protocols[p].passed
]
if not available_protocols:
    st.warning("No valid split protocols available to inspect.")
    st.stop()

sel_col1, sel_col2 = st.columns(2)
selected_protocol = sel_col1.selectbox(
    "Protocol",
    available_protocols,
    format_func=lambda p: p.upper(),
    key="splits_inspect_protocol",
)
num_folds = report.protocols[selected_protocol].num_folds
selected_fold = int(
    sel_col2.selectbox(
        "Fold ID",
        list(range(num_folds)),
        key="splits_inspect_fold",
    )
)

try:
    heatmap_data, balance_data = _load_fold_view(
        str(processed_dir),
        str(splits_dir),
        selected_protocol,
        selected_fold,
        max_manifest_bytes,
        splits_cfg.max_split_parquet_bytes,
    )
except SamavError as exc:
    st.error(f"Failed to load fold inspection view: {exc}")
    st.stop()

_render_heatmap(heatmap_data, protocol=selected_protocol)
_render_class_balance_chart(balance_data, protocol=selected_protocol, fold_id=selected_fold)
