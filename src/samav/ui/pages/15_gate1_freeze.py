"""Page 15: Automated Gate 1 Check & @champion Teacher Freeze (P1-S17)."""

from pathlib import Path
from typing import Literal

import streamlit as st

from samav.config.loader import (
    ConfigLoadRequest,
    load_config,
    resolve_default_config_dir,
    resolve_skip_cloud,
)
from samav.config.schema import Gate1CandidateModeChoice, SamavConfig
from samav.errors import SamavError
from samav.eval.gate1 import (
    Gate1PipelineRequest,
    resolve_gate1_paths,
    run_gate1_pipeline,
)
from samav.eval.schemas import ChampionTeacherManifest, Gate1Report
from samav.ui.eeg_embeddings_helpers import resolve_ui_repo_root
from samav.ui.gate1_helpers import (
    StatToken,
    cache_tokens_for_gate1,
    format_gate1_cli_command,
    load_gate1_artifacts,
    probe_upstream_readiness,
)

st.set_page_config(
    page_title="15 Gate 1 Freeze — SAMAV Workbench",
    page_icon="🏁",
    layout="wide",
)

st.title("15 — Gate 1 check & @champion teacher freeze")
st.caption(
    "Unified Phase 1 Go/No-Go scorecard aggregating DEAP bootstrap CI & concordance, "
    "DENS native evaluation, zero-shot DEAP -> DENS transfer, subject-identity suppression probes, "
    "and cross-story cryptographic SHA-256 lineage."
)

for key, default in (
    ("g1_synthetic", True),
    ("g1_candidate_mode", "auto"),
    ("g1_force", False),
    ("g1_skip_cloud", True),
    ("g1_promote_champion", False),
    ("g1_is_running", False),
    ("g1_last_error", None),
    ("g1_last_warning", None),
    ("g1_last_banner", None),
    ("g1_prev_context", None),
):
    if key not in st.session_state:
        st.session_state[key] = default

with st.sidebar:
    st.header("Gate 1 freeze controls")
    synthetic: bool = st.toggle("Synthetic mode", key="g1_synthetic")
    candidate_mode: Gate1CandidateModeChoice = st.selectbox(
        "Candidate mode",
        options=["auto", "full_multimodal", "multimodal"],
        key="g1_candidate_mode",
    )

    cur_context = (synthetic, candidate_mode)
    if st.session_state["g1_prev_context"] != cur_context:
        st.session_state["g1_prev_context"] = cur_context
        st.session_state["g1_last_error"] = None
        st.session_state["g1_last_warning"] = None
        st.session_state["g1_last_banner"] = None

    force_rerun: bool = st.checkbox("Force recompute", key="g1_force")
    skip_cloud_locked = synthetic or resolve_skip_cloud(False)
    if skip_cloud_locked:
        st.session_state["g1_skip_cloud"] = True
    skip_cloud: bool = st.checkbox(
        "Skip cloud (offline local freeze)",
        disabled=skip_cloud_locked,
        key="g1_skip_cloud",
    )
    promote_locked = synthetic or skip_cloud
    if promote_locked:
        st.session_state["g1_promote_champion"] = False
    promote_champion: bool = st.checkbox(
        "Register @champion in MLflow",
        disabled=promote_locked,
        key="g1_promote_champion",
    )
    run_clicked = st.button(
        "Run Gate 1 Check",
        type="primary",
        disabled=bool(st.session_state["g1_is_running"]),
        key="g1_run_btn",
    )


def _load_ui_gate1_config() -> SamavConfig:
    cfg_dir = resolve_default_config_dir()
    return load_config(ConfigLoadRequest(config_dir=cfg_dir, overrides=("eval=gate1",)))


try:
    cfg = _load_ui_gate1_config()
    repo_root = resolve_ui_repo_root(Path(__file__))
    data_root = cfg.paths.data_dir
    if not data_root.is_absolute():
        data_root = repo_root / data_root
    paths = resolve_gate1_paths(config=cfg, synthetic=synthetic, data_dir=data_root)
    eval_cfg = cfg.eval
    if eval_cfg is None:
        st.error("Missing SamavConfig.eval configuration.")
        st.stop()
except SamavError as exc:
    st.error(f"Failed to load Gate 1 configuration: {exc}")
    st.stop()

if run_clicked:
    st.session_state["g1_is_running"] = True
    st.session_state["g1_last_error"] = None
    st.session_state["g1_last_warning"] = None
    st.session_state["g1_last_banner"] = None
    try:
        with st.spinner("Running Gate 1 verification..."):
            report_out = run_gate1_pipeline(
                Gate1PipelineRequest(
                    config=cfg,
                    candidate_mode=candidate_mode,
                    freeze=promote_champion,
                    allow_diagnostic_freeze=not promote_champion,
                    synthetic=synthetic,
                    force=force_rerun,
                    skip_cloud=resolve_skip_cloud(skip_cloud),
                    skip_dvc=True,
                    data_dir=data_root,
                )
            )
        banner_level: Literal["success", "warning", "info"] = (
            "success"
            if report_out.status == "champion"
            else ("warning" if report_out.gate1_overall_passed else "info")
        )
        cache_note = " (cache hit)" if report_out.cache_hit else ""
        st.session_state["g1_last_banner"] = (
            banner_level,
            f"Completed Gate 1 check{cache_note}: status={report_out.status}, "
            f"{report_out.required_checks_passed}/{report_out.required_checks_total} "
            "required checks passed.",
        )
        if report_out.warnings:
            st.session_state["g1_last_warning"] = " | ".join(report_out.warnings[:3])
    except SamavError as exc:
        st.session_state["g1_last_error"] = str(exc)
    finally:
        st.session_state["g1_is_running"] = False

if st.session_state["g1_last_error"]:
    st.error(str(st.session_state["g1_last_error"]))
if st.session_state["g1_last_warning"]:
    st.warning(str(st.session_state["g1_last_warning"]))
if st.session_state["g1_last_banner"]:
    raw_banner = st.session_state["g1_last_banner"]
    if isinstance(raw_banner, tuple) and len(raw_banner) == 2:
        b_level, b_text = raw_banner
        if b_level == "success":
            st.success(str(b_text))
        elif b_level == "warning":
            st.warning(str(b_text))
        else:
            st.info(str(b_text))
    else:
        st.info(str(raw_banner))


@st.cache_data(max_entries=16, show_spinner=False)
def _cached_load_gate1(
    registry_dir_str: str,
    tokens: tuple[StatToken, ...],
    max_manifest_json_bytes: int,
    expected_is_synthetic: bool,
) -> tuple[
    Literal["ok", "missing", "error"],
    Gate1Report | None,
    ChampionTeacherManifest | None,
    str | None,
]:
    _ = tokens
    return load_gate1_artifacts(
        Path(registry_dir_str),
        max_manifest_json_bytes=max_manifest_json_bytes,
        expected_is_synthetic=expected_is_synthetic,
    )


tokens = cache_tokens_for_gate1(paths)
state, report, manifest, err_msg = _cached_load_gate1(
    str(paths.registry_dir),
    tokens,
    eval_cfg.gate1_max_manifest_json_bytes,
    synthetic,
)

cli_cmd = format_gate1_cli_command(
    candidate_mode=candidate_mode,
    synthetic=synthetic,
    freeze=promote_champion,
    skip_cloud=skip_cloud,
    force=force_rerun,
)

if state == "missing":
    st.info(
        f"No Gate 1 freeze bundle found at `{paths.registry_dir}`. "
        "Run the command below (or click **Run Gate 1 Check** in the sidebar)."
    )
    st.code(cli_cmd, language="bash")
    st.subheader("Upstream Phase 1 audit readiness")
    st.dataframe(
        list(probe_upstream_readiness(paths, max_audit_json_bytes=eval_cfg.max_audit_json_bytes)),
        width="stretch",
        hide_index=True,
    )
    st.stop()

if state == "error" or report is None or manifest is None:
    st.error(f"Corrupt or invalid Gate 1 freeze bundle at `{paths.registry_dir}`: {err_msg}")
    st.code(cli_cmd, language="bash")
    st.stop()

if report.status == "champion":
    st.success("GATE 1 PASSED — @CHAMPION FROZEN FOR PHASE 2")
elif report.gate1_overall_passed and report.is_synthetic:
    st.warning("GATE 1 PASSED (SYNTHETIC) — DIAGNOSTIC ONLY (NOT PROMOTED TO @CHAMPION)")
else:
    st.error("GATE 1 BLOCKED — DIAGNOSTIC ONLY")

mean_auroc = report.candidate_mean_primary_metric_by_mode.get(report.selected_champion_mode, 0.0)
alias_display = (
    f"v{report.mlflow_model_version} @{report.mlflow_alias}"
    if report.mlflow_alias is not None and report.mlflow_model_version is not None
    else "not registered"
)

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Champion Mode", report.selected_champion_mode)
c2.metric("Required Checks", f"{report.required_checks_passed}/{report.required_checks_total}")
c3.metric("DEAP Mean AUROC", f"{mean_auroc:.4f}")
c4.metric("Bundle Status", report.status)
c5.metric("MLflow @champion", alias_display)

st.caption(f"Selection reason: `{report.selection_reason}`")
if report.marginal_eda_lift_summary:
    st.caption(f"Marginal EDA lift: {report.marginal_eda_lift_summary}")

st.subheader("Gate 1 checklist")
checklist_rows = [
    {
        "Check": item.name,
        "Required": "yes" if item.required else "no",
        "Integrity": "PASS" if item.integrity_passed else "FAIL",
        "Gate Verdict": "PASS" if item.passed else ("DIAG" if not item.required else "FAIL"),
        "Metric": f"{item.summary_metric:+.4f}" if item.summary_metric is not None else "-",
        "Detail": item.detail,
        "Caveats": ", ".join(item.caveats) if item.caveats else "-",
        "Audit SHA-256": item.source_audit_sha256[:12] if item.source_audit_sha256 else "-",
    }
    for item in report.checks
]
st.dataframe(checklist_rows, width="stretch", hide_index=True)

st.subheader("Cross-story lineage SHA-256 parity")
col_l1, col_l2, col_l3 = st.columns(3)
col_l1.metric("Lineage Parity", "PASS" if report.lineage_parity_passed else "FAIL")
col_l2.metric("DEAP manifest SHA-256", report.deap_manifest_sha256[:12])
col_l3.metric(
    "DENS manifest SHA-256",
    report.dens_manifest_sha256[:12] if report.dens_manifest_sha256 else "-",
)
if report.lineage_errors:
    for l_err in report.lineage_errors:
        st.error(l_err)

with st.expander("Frozen Phase 2 bundle digests & checkpoints", expanded=False):
    st.write(
        f"Git SHA: `{manifest.git_sha}` | Trainer: `{manifest.trainer}` | "
        f"Latent/Proj dim: `{manifest.latent_dim}/{manifest.proj_dim}` | "
        f"Params: `{manifest.param_count}`"
    )
    st.write(
        f"`champion_manifest.json` SHA-256: `{report.champion_manifest_sha256}` | "
        f"`teacher_latents.parquet` SHA-256: `{manifest.teacher_latents_sha256[:16]}...`"
    )
    mod_rows = [
        {
            "Modality": mod,
            "Encoder": rec.encoder_name,
            "Dim": rec.embedding_dim,
            "Encoder Config SHA": rec.encoder_config_hash[:12],
            "Input Parquet": rec.input_parquet_rel_path,
            "Input SHA": rec.input_parquet_sha256[:12],
            "Fold Stats SHA": rec.fold_stats_sha256[:12],
        }
        for mod, rec in sorted(manifest.modality_records.items())
    ]
    st.markdown("**Modalities**")
    st.dataframe(mod_rows, width="stretch", hide_index=True)

    ckpt_rows = [
        {
            "Protocol": fc.protocol,
            "Fold": fc.fold_id,
            "VK Epoch": fc.vk_epoch,
            "Final Epoch": fc.final_epoch,
            "VK Path": fc.vk_checkpoint_rel_path,
            "VK SHA": fc.vk_checkpoint_sha256[:12],
            "Final Path": fc.final_checkpoint_rel_path,
            "Final SHA": fc.final_checkpoint_sha256[:12],
        }
        for fc in manifest.fold_checkpoints
    ]
    st.markdown(f"**Fold checkpoints ({len(ckpt_rows) * 2} `.safetensors` files)**")
    st.dataframe(ckpt_rows, width="stretch", hide_index=True)

with st.expander("Upstream audit readiness", expanded=False):
    st.dataframe(
        list(probe_upstream_readiness(paths, max_audit_json_bytes=eval_cfg.max_audit_json_bytes)),
        width="stretch",
        hide_index=True,
    )
