"""P1-S07 SAMAV Workbench Page 5: Hybrid Ephemeral GPU Compute Launcher & Verifier."""

from pathlib import Path
from typing import Final

import plotly.graph_objects as go
import streamlit as st

from samav.compute.base import (
    BackendCheckReport,
    ComputeJobSpec,
    GpuSmokeVerificationResult,
)
from samav.compute.router import get_compute_backend, resolve_compute_profile
from samav.compute.smoke import build_smoke_job_command, verify_smoke_report
from samav.compute.sync import SMOKE_REPORT_FILENAME, list_queued_bundles, sync_pending_bundles
from samav.config.loader import ConfigLoadRequest, load_config, resolve_default_config_dir
from samav.config.schema import ComputeBackendName, ComputeConfig, GpuType, SamavConfig
from samav.errors import SamavError

st.set_page_config(page_title="Compute Launcher — SAMAV Workbench", layout="wide")

_BACKEND_OPTIONS: Final[tuple[ComputeBackendName, ...]] = ("colab", "aws_spot", "local")
_REMOTE_BACKENDS: Final[tuple[ComputeBackendName, ...]] = ("colab", "aws_spot")
_GPU_BY_BACKEND: Final[dict[ComputeBackendName, tuple[GpuType, ...]]] = {
    "colab": ("L4", "T4", "A100"),
    "aws_spot": ("L4", "T4", "A10G", "L40S"),
    "local": ("CPU",),
}
_BACKEND_LABELS: Final[dict[ComputeBackendName, str]] = {
    "colab": "Colab Pro",
    "aws_spot": "AWS Spot",
    "local": "Local",
}


def _resolve_repo_root() -> Path:
    cwd = Path.cwd().resolve()
    if (cwd / "pyproject.toml").is_file() and (cwd / "src" / "samav").is_dir():
        return cwd
    return Path(__file__).resolve().parents[4]


def _load_runtime_config(profile_name: str | None = None) -> tuple[SamavConfig, ComputeConfig]:
    overrides: tuple[str, ...] = (f"compute={profile_name}",) if profile_name is not None else ()
    cfg = load_config(
        ConfigLoadRequest(
            config_dir=resolve_default_config_dir(),
            overrides=overrides,
        )
    )
    if cfg.compute is None:
        msg = "config.compute is required for Compute Launcher"
        raise SamavError(msg)
    return cfg, cfg.compute


def _stat_token(label: str, path: Path) -> tuple[str, bool, int | None, int | None]:
    try:
        st_res = path.lstat()
    except OSError:
        return (label, False, None, None)
    return (label, path.is_symlink(), st_res.st_mtime_ns, st_res.st_size)


@st.cache_data(max_entries=16, ttl=30, show_spinner=False)
def _cached_verify_smoke(
    _cfg: SamavConfig,
    report_path_str: str,
    allow_cpu: bool,
    smoke_stat: tuple[str, bool, int | None, int | None],
) -> GpuSmokeVerificationResult:
    del smoke_stat
    if _cfg.compute is None:
        msg = "config.compute is required"
        raise SamavError(msg)
    return verify_smoke_report(
        Path(report_path_str),
        compute_cfg=_cfg.compute,
        allow_cpu=allow_cpu,
    )


@st.cache_data(max_entries=8, ttl=30, show_spinner=False)
def _cached_backend_check(
    _cfg: SamavConfig,
    backend_name: ComputeBackendName,
    repo_root_str: str,
    dry_run: bool,
) -> BackendCheckReport:
    prof = resolve_compute_profile(_cfg, backend=backend_name)
    backend = get_compute_backend(_cfg, profile=prof, repo_root=Path(repo_root_str))
    return backend.check(dry_run=dry_run)


def _build_latency_chart(latency_ms: float, vram_gb: float | None) -> go.Figure:
    labels = ["Matmul Latency (ms)"]
    values = [latency_ms]
    if vram_gb is not None:
        labels.append("VRAM (GB)")
        values.append(vram_gb)
    fig = go.Figure(data=[go.Bar(x=labels, y=values)])
    fig.update_layout(
        title="Smoke Benchmark & Hardware Snapshot",
        height=260,
        margin={"l": 20, "r": 20, "t": 40, "b": 20},
    )
    return fig


def _format_mlflow_run_value(run_id: str | None, tracking_uri: str | None) -> tuple[str, bool]:
    if not run_id:
        return "None", False
    if tracking_uri and tracking_uri.startswith(("http://", "https://")):
        base = tracking_uri.rstrip("/")
        return f"{base}/#/experiments?searchFilter={run_id}", True
    return run_id, False


def main() -> None:
    st.session_state.setdefault("compute_last_context", None)
    st.session_state.setdefault("compute_last_error", None)
    st.session_state.setdefault("compute_last_banner", None)
    st.session_state.setdefault("compute_last_dry_run_spec", None)
    st.session_state.setdefault("compute_last_teardown_cmds", None)

    st.title("Compute Launcher")
    st.caption("Hybrid ephemeral GPU compute — Google Colab Pro, AWS Spot (SkyPilot), and Local.")

    try:
        cfg, _base_compute = _load_runtime_config()
    except SamavError as exc:
        st.error(str(exc), title="Configuration Error")
        return

    repo_root = _resolve_repo_root()
    data_dir = cfg.paths.data_dir.resolve()

    with st.sidebar:
        st.header("Smoke Test Controls")
        selected_backend_raw = st.selectbox(
            "Compute Backend",
            options=list(_BACKEND_OPTIONS),
            format_func=lambda b: _BACKEND_LABELS.get(b, str(b)),
            key="compute_backend_select",
        )
        selected_backend: ComputeBackendName = (
            selected_backend_raw if selected_backend_raw in _BACKEND_OPTIONS else "colab"
        )
        gpu_choices = _GPU_BY_BACKEND[selected_backend]
        selected_gpu_raw = st.selectbox(
            "GPU Type",
            options=list(gpu_choices),
            key=f"compute_gpu_select_{selected_backend}",
        )
        selected_gpu: GpuType = (
            selected_gpu_raw if selected_gpu_raw in gpu_choices else gpu_choices[0]
        )
        dry_run = st.toggle("Dry-run (render spec only)", value=True, key="compute_dry_run")
        skip_cloud = st.checkbox(
            "Skip cloud sync (MLflow/DVC)",
            value=selected_backend == "local",
            key="compute_skip_cloud",
        )
        run_clicked = st.button(
            "Run GPU Smoke Test",
            icon=":material/rocket_launch:",
            type="primary",
            width="stretch",
        )

    context_key = f"{selected_backend}:{selected_gpu}:{dry_run}:{skip_cloud}"
    if st.session_state["compute_last_context"] != context_key:
        st.session_state["compute_last_context"] = context_key
        st.session_state["compute_last_error"] = None
        st.session_state["compute_last_banner"] = None
        st.session_state["compute_last_dry_run_spec"] = None
        st.session_state["compute_last_teardown_cmds"] = None

    try:
        if selected_backend == "aws_spot":
            profile_name = "heavy_gpu" if selected_gpu == "L40S" else "spot_gpu"
            cfg, _base_compute = _load_runtime_config(profile_name)
        elif selected_backend == "colab":
            cfg, _base_compute = _load_runtime_config("colab_gpu")
        profile = resolve_compute_profile(cfg, backend=selected_backend, gpu_type=selected_gpu)
    except SamavError as exc:
        st.error(str(exc), title="Profile Validation Failed")
        return

    compute_dir = data_dir / profile.compute_subdir
    report_path = compute_dir / SMOKE_REPORT_FILENAME

    # Handle actions BEFORE reading cached state.
    if run_clicked:
        try:
            smoke_cmd = build_smoke_job_command(
                profile,
                skip_cloud=skip_cloud,
            )
            spec = ComputeJobSpec(
                job_name="gpu_smoke_test",
                command=smoke_cmd,
                profile=profile,
                skip_cloud=skip_cloud,
            )
            backend_impl = get_compute_backend(
                cfg,
                profile=profile,
                repo_root=repo_root,
                data_dir=data_dir,
            )
            res = backend_impl.submit(spec, dry_run=dry_run)
            st.cache_data.clear()
            if res.dry_run:
                st.session_state["compute_last_dry_run_spec"] = res.rendered_spec
                st.session_state["compute_last_banner"] = (
                    f"Dry-run spec rendered for {selected_backend} ({selected_gpu})."
                )
            elif res.exit_code == 0:
                st.session_state["compute_last_dry_run_spec"] = None
                st.session_state["compute_last_banner"] = (
                    f"Smoke test passed on {selected_backend} ({selected_gpu})."
                )
            else:
                st.session_state["compute_last_error"] = (
                    f"Smoke test exited with code {res.exit_code}."
                )
        except SamavError as exc:
            st.session_state["compute_last_error"] = str(exc)

    col_refresh, col_sync, col_down = st.columns(3)
    with col_refresh:
        refresh_clicked = st.button(
            "Refresh Status",
            icon=":material/refresh:",
            width="stretch",
        )
    with col_sync:
        sync_clicked = st.button(
            "Sync Queued Bundles to MLflow/DVC",
            icon=":material/sync:",
            width="stretch",
        )
    with col_down:
        confirm_terminate = st.checkbox(
            "Confirm terminate all runtimes",
            value=False,
            key="compute_confirm_terminate",
        )
        down_clicked = st.button(
            "Terminate All Runtimes",
            icon=":material/power_settings_new:",
            width="stretch",
        )

    if refresh_clicked:
        st.cache_data.clear()
        st.session_state["compute_last_banner"] = "Refreshed compute status and smoke report."

    if sync_clicked:
        try:
            sync_res = sync_pending_bundles(
                compute_dir,
                config=cfg,
                repo_root=repo_root,
                data_dir=data_dir,
            )
            st.cache_data.clear()
            summary_msg = (
                f"Sync complete: synced={len(sync_res.synced_bundle_ids)}, "
                f"skipped={len(sync_res.skipped_bundle_ids)}, "
                f"failed={len(sync_res.failed_bundle_ids)}"
            )
            if sync_res.failed_bundle_ids:
                err_details = "; ".join(sync_res.errors) if sync_res.errors else "unknown error"
                st.session_state["compute_last_banner"] = None
                st.session_state["compute_last_error"] = f"{summary_msg} ({err_details})"
            else:
                st.session_state["compute_last_error"] = None
                st.session_state["compute_last_banner"] = summary_msg
        except SamavError as exc:
            st.session_state["compute_last_banner"] = None
            st.session_state["compute_last_error"] = str(exc)

    if down_clicked:
        if not dry_run and not confirm_terminate:
            st.session_state["compute_last_banner"] = None
            st.session_state["compute_last_teardown_cmds"] = None
            st.warning(
                "Check 'Confirm terminate all runtimes' before terminating live runtimes.",
                title="Confirmation Required",
            )
        else:
            try:
                msgs: list[str] = []
                planned_cmds: list[str] = []
                had_warnings = False
                for target in _REMOTE_BACKENDS:
                    t_prof = resolve_compute_profile(cfg, backend=target)
                    t_impl = get_compute_backend(
                        cfg,
                        profile=t_prof,
                        repo_root=repo_root,
                        data_dir=data_dir,
                    )
                    t_res = t_impl.down(all_jobs=True, dry_run=dry_run)
                    msgs.append(f"{target}: {t_res.detail}")
                    for cmd in t_res.commands:
                        planned_cmds.append(" ".join(cmd))
                    if t_res.warnings or t_res.remaining_ids:
                        had_warnings = True
                st.cache_data.clear()
                st.session_state["compute_last_teardown_cmds"] = (
                    "\n".join(planned_cmds) if (dry_run and planned_cmds) else None
                )
                if had_warnings and not dry_run:
                    st.session_state["compute_last_banner"] = None
                    st.session_state["compute_last_error"] = " | ".join(msgs)
                else:
                    st.session_state["compute_last_error"] = None
                    st.session_state["compute_last_banner"] = " | ".join(msgs)
            except SamavError as exc:
                st.session_state["compute_last_banner"] = None
                st.session_state["compute_last_error"] = str(exc)

    if st.session_state["compute_last_error"]:
        st.error(st.session_state["compute_last_error"], title="Compute Action Error")
    if st.session_state["compute_last_banner"]:
        if dry_run and st.session_state["compute_last_teardown_cmds"]:
            st.info(st.session_state["compute_last_banner"], title="Teardown Dry-Run")
            st.code(st.session_state["compute_last_teardown_cmds"], language="bash")
        else:
            st.success(st.session_state["compute_last_banner"], title="Compute Status")

    verify_res = _cached_verify_smoke(
        cfg,
        str(report_path),
        selected_backend == "local",
        _stat_token("smoke", report_path),
    )
    check_res = _cached_backend_check(cfg, selected_backend, str(repo_root), dry_run)

    if selected_backend == "colab":
        budget_value = (
            f"{check_res.cu_balance:.1f} CUs"
            if check_res.cu_balance is not None
            else f"Unconfigured ({profile.max_runtime_minutes} min cap)"
        )
        teardown_value = "ON (finally: colab stop)"
    elif selected_backend == "aws_spot":
        mode_note = "worker + controller" if profile.skypilot_mode == "managed_job" else "worker"
        budget_value = f"${profile.max_hourly_cost_usd:.2f}/hr cap"
        teardown_value = f"ON ({mode_note} {profile.autostop_idle_minutes}m idle -> down)"
    else:
        budget_value = "$0.00/hr"
        teardown_value = "ON (local)"

    if verify_res.report is None:
        verdict_text = "NOT RUN"
    elif verify_res.passed and verify_res.report.telemetry.cuda_available:
        verdict_text = f"PASS (CUDA {verify_res.report.telemetry.amp_dtype})"
    elif verify_res.passed:
        verdict_text = f"PASS (CPU {verify_res.report.backend})"
    else:
        verdict_text = "FAIL"

    with st.container(border=True):
        k1, k2, k3, k4 = st.columns(4)
        k1.metric(
            "Backend / Profile",
            f"{_BACKEND_LABELS[selected_backend]} / {profile.profile_name}",
        )
        k2.metric("Budget / CU Guardrail", budget_value)
        k3.metric("Auto-Teardown", teardown_value)
        k4.metric("Last Smoke Verdict", verdict_text)

    if st.session_state["compute_last_dry_run_spec"]:
        with st.expander("Dry-Run Execution Spec Preview", expanded=True):
            st.code(st.session_state["compute_last_dry_run_spec"], language="yaml")

    st.subheader("Smoke Verification Summary")
    if verify_res.report is not None:
        rep = verify_res.report
        if rep.backend != selected_backend:
            st.warning(
                f"Loaded smoke report is from backend {rep.backend!r}, "
                f"not selected backend {selected_backend!r}.",
                title="Backend Mismatch",
            )
        tracking_uri = cfg.tracking.tracking_uri if cfg.tracking is not None else None
        run_display, is_link = _format_mlflow_run_value(rep.mlflow_run_id, tracking_uri)
        summary_rows = [
            {"Metric": "Backend", "Value": rep.backend},
            {"Metric": "GPU Model", "Value": rep.telemetry.gpu_model or "CPU"},
            {
                "Metric": "VRAM (GB)",
                "Value": f"{rep.telemetry.vram_gb:.2f}"
                if rep.telemetry.vram_gb is not None
                else "N/A",
            },
            {"Metric": "AMP Dtype", "Value": rep.telemetry.amp_dtype},
            {"Metric": "Matmul Latency (ms)", "Value": f"{rep.matmul_latency_ms:.3f}"},
            {
                "Metric": "Storage Check",
                "Value": f"{rep.storage_source}: {rep.storage_check_status}",
            },
            {"Metric": "Auto-Teardown Verified", "Value": str(rep.auto_teardown_verified)},
            {"Metric": "MLflow Run ID", "Value": rep.mlflow_run_id or "None"},
        ]
        c_tbl, c_chart = st.columns([1.2, 1.0])
        with c_tbl:
            st.dataframe(
                summary_rows,
                width="stretch",
                hide_index=True,
                alt=(
                    "Latest GPU smoke test hardware telemetry, AMP precision, matmul latency, "
                    "storage check, and MLflow run ID"
                ),
            )
            if is_link and rep.mlflow_run_id:
                st.markdown(f"[Open MLflow run `{rep.mlflow_run_id[:12]}`]({run_display})")
        with c_chart:
            st.plotly_chart(
                _build_latency_chart(rep.matmul_latency_ms, rep.telemetry.vram_gb),
                width="stretch",
                alt="Bar chart showing smoke test matmul latency and VRAM",
            )
    else:
        st.info(
            "No smoke report found yet. Trigger a dry-run or local smoke test from the sidebar.",
            title="Smoke Report Missing",
        )

    st.subheader("Active Runtimes & Queued Bundles")
    active_rows: list[dict[str, str]] = []
    status_warnings: list[str] = []
    if not dry_run:
        for target in _REMOTE_BACKENDS:
            try:
                t_prof = resolve_compute_profile(cfg, backend=target)
                t_impl = get_compute_backend(
                    cfg,
                    profile=t_prof,
                    repo_root=repo_root,
                    data_dir=data_dir,
                )
                for rec in t_impl.status():
                    active_rows.append(
                        {
                            "Backend": rec.backend,
                            "ID": rec.runtime_id,
                            "Name": rec.name,
                            "Status": rec.status,
                            "Note": rec.note or "",
                        }
                    )
            except SamavError as exc:
                status_warnings.append(f"{target} status probe failed: {exc}")
    for warn_msg in status_warnings:
        st.warning(warn_msg, title="Status Probe Warning")
    runtimes_rows = active_rows or [
        {"Backend": "-", "ID": "-", "Name": "None active", "Status": "IDLE", "Note": ""}
    ]
    st.dataframe(
        runtimes_rows,
        width="stretch",
        hide_index=True,
        alt="Active and recent Colab and SkyPilot compute runtimes",
    )

    try:
        queued_pairs = list_queued_bundles(compute_dir, compute_cfg=profile)
    except SamavError:
        queued_pairs = []
    queued_rows = [
        {
            "Bundle ID": b.bundle_id,
            "Job": b.job_name,
            "Backend": b.backend,
            "Sync State": b.sync_state,
            "MLflow Run ID": b.mlflow_run_id or "",
        }
        for _p, b in queued_pairs
    ]
    bundles_rows = queued_rows or [
        {
            "Bundle ID": "-",
            "Job": "None queued",
            "Backend": "-",
            "Sync State": "-",
            "MLflow Run ID": "",
        }
    ]
    st.dataframe(
        bundles_rows,
        width="stretch",
        hide_index=True,
        alt="Locally queued compute run bundles awaiting MLflow or DVC sync",
    )


main()
