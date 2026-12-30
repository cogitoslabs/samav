"""Pure helper functions for SAMAV Workbench Page 12 (DENS Inspector)."""

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal

import numpy as np
import plotly.graph_objects as go
import pyarrow.parquet as pq
from numpy.typing import NDArray
from plotly.subplots import make_subplots
from pydantic import ValidationError

from samav.config.schema import DatasetConfig
from samav.data.schemas import DatasetAuditReport, ProvenanceManifest
from samav.data.verifier import MANIFEST_ARROW_SCHEMA
from samav.errors import DataIngestionError
from samav.ui._stat_token import StatToken as StatToken
from samav.ui._stat_token import stat_token as stat_token

DENS_WAVEFORM_CHANNELS: Final[tuple[str, ...]] = ("Fp1", "Fp2", "Cz", "ECG")


_LOOPBACK_HOSTS: Final[frozenset[str]] = frozenset({"127.0.0.1", "localhost", "::1"})
_QUADRANTS: Final[tuple[str, ...]] = ("HAHV", "HALV", "LAHV", "LALV")
LoadStatus = Literal["ok", "missing", "corrupt"]


@dataclass(frozen=True, slots=True)
class DensArtifactBundle:
    """Audit report and optional provenance status distinguishing missing vs corrupt."""

    status: LoadStatus
    audit_report: DatasetAuditReport | None = None
    provenance: ProvenanceManifest | None = None
    error_message: str | None = None


@dataclass(frozen=True, slots=True)
class DeapParitySummary:
    """DEAP vs. DENS canonical schema, EEG channel order, and modality profile parity."""

    passed: bool
    manifest_schema_matches: bool
    sample_rate_hz: int | None
    baseline_end_sample: int | None
    eeg_names_match: bool
    n_eeg_channels: int
    n_cardiac_channels: int
    n_eda_channels: int
    cardiac_source: str
    details: tuple[str, ...]


def is_loopback_host(host: str) -> bool:
    """Return True if host refers to a local loopback interface."""
    return host.strip().lower() in _LOOPBACK_HOSTS


def dens_cache_tokens(processed_dir: Path, raw_dir: Path) -> tuple[StatToken, ...]:
    """Build lstat()-based cache invalidation tokens for DENS UI reads."""
    return (
        stat_token("audit", processed_dir / "audit_report.json"),
        stat_token("manifest", processed_dir / "manifest.parquet"),
        stat_token("provenance", raw_dir / "provenance.json"),
    )


def validate_workspace_bids_dir(raw_path: str, *, allowed_roots: tuple[Path, ...]) -> Path:
    """Validate a workspace-confined non-symlink local BIDS directory path."""
    raw = Path(raw_path).expanduser()
    current = raw
    while True:
        if current.is_symlink():
            msg = f"Refusing symlink BIDS directory: {current}"
            raise DataIngestionError(msg)
        if current.parent == current:
            break
        current = current.parent
    candidate = raw.resolve()
    for root in allowed_roots:
        if candidate.is_relative_to(root.resolve()):
            if not candidate.is_dir():
                msg = f"Local BIDS directory does not exist: {candidate}"
                raise DataIngestionError(msg)
            return candidate
    msg = f"Local path must reside within workspace roots: {[str(r) for r in allowed_roots]}"
    raise DataIngestionError(msg)


def load_dens_audit_and_provenance(
    processed_dir: Path,
    raw_dir: Path,
    *,
    max_audit_bytes: int = 2_097_152,
) -> DensArtifactBundle:
    """Load DENS audit_report.json & optional provenance.json distinguishing missing vs corrupt."""
    audit_path = processed_dir / "audit_report.json"
    if audit_path.is_symlink():
        return DensArtifactBundle(
            status="corrupt",
            error_message=f"Refusing symlink audit_report.json: {audit_path}",
        )
    if not audit_path.exists():
        return DensArtifactBundle(status="missing")
    if not audit_path.is_file():
        return DensArtifactBundle(
            status="corrupt",
            error_message=f"audit_report.json is not a regular file: {audit_path}",
        )
    if audit_path.stat().st_size > max_audit_bytes:
        return DensArtifactBundle(
            status="corrupt",
            error_message=f"audit_report.json exceeds max size ({max_audit_bytes} bytes).",
        )
    try:
        report = DatasetAuditReport.model_validate_json(audit_path.read_text(encoding="utf-8"))
    except (OSError, ValidationError, ValueError) as exc:
        return DensArtifactBundle(
            status="corrupt",
            error_message=f"Corrupt audit_report.json at {audit_path}: {exc}",
        )

    provenance: ProvenanceManifest | None = None
    prov_path = raw_dir / "provenance.json"
    if prov_path.is_symlink():
        return DensArtifactBundle(
            status="corrupt",
            audit_report=report,
            error_message=f"Refusing symlink provenance.json: {prov_path}",
        )
    if prov_path.is_file():
        try:
            if prov_path.stat().st_size > max_audit_bytes:
                return DensArtifactBundle(
                    status="corrupt",
                    audit_report=report,
                    error_message=f"provenance.json exceeds max size ({max_audit_bytes} bytes).",
                )
            provenance = ProvenanceManifest.model_validate_json(
                prov_path.read_text(encoding="utf-8")
            )
        except (OSError, ValidationError, ValueError) as exc:
            return DensArtifactBundle(
                status="corrupt",
                audit_report=report,
                error_message=f"Corrupt provenance.json at {prov_path}: {exc}",
            )
    return DensArtifactBundle(status="ok", audit_report=report, provenance=provenance)


def compute_deap_parity_summary(
    processed_dir: Path,
    deap_cfg: DatasetConfig,
    dens_cfg: DatasetConfig,
) -> DeapParitySummary:
    """Compare canonical DENS manifest/signal metadata against DEAP P1-S03 contract."""
    details: list[str] = []
    manifest_path = processed_dir / "manifest.parquet"
    schema_ok = False
    if manifest_path.is_file() and not manifest_path.is_symlink():
        try:
            manifest_size = manifest_path.stat().st_size
            if manifest_size > dens_cfg.max_manifest_bytes:
                details.append(
                    f"manifest.parquet size ({manifest_size} bytes) exceeds cap "
                    f"({dens_cfg.max_manifest_bytes} bytes)"
                )
            else:
                table = pq.read_table(manifest_path)
                schema_ok = table.schema.equals(MANIFEST_ARROW_SCHEMA, check_metadata=False)
                if not schema_ok:
                    details.append("manifest.parquet schema differs from MANIFEST_ARROW_SCHEMA")
        except OSError as exc:
            details.append(f"Failed reading manifest.parquet: {exc}")
    else:
        details.append("manifest.parquet missing or symlinked")

    expected_eeg = tuple(ch.name for ch in deap_cfg.channels if ch.modality == "eeg")
    sample_rate_hz: int | None = None
    baseline_end: int | None = None
    eeg_names_match = False
    n_eeg = 0
    n_cardiac = 0
    n_eda = 0
    all_npz_ok = False

    signals_dir = processed_dir / "signals"
    all_npz_entries = (
        sorted(signals_dir.glob("s*.npz"))
        if signals_dir.is_dir() and not signals_dir.is_symlink()
        else []
    )
    if not all_npz_entries:
        details.append("No signals/s*.npz files found for parity check")
    else:
        exp_base = deap_cfg.baseline_sec * deap_cfg.sample_rate_hz
        all_npz_ok = True
        for idx, npz_path in enumerate(all_npz_entries):
            if npz_path.is_symlink():
                details.append(f"Refusing symlink signal archive: {npz_path.name}")
                all_npz_ok = False
                continue
            try:
                with np.load(npz_path, allow_pickle=False) as archive:
                    ch_names = tuple(str(x) for x in archive["channel_names"].tolist())
                    ch_mods = tuple(str(x) for x in archive["channel_modalities"].tolist())
                    cur_sr = int(archive["sample_rate_hz"])
                    cur_base = int(archive["baseline_end_sample"])
                actual_eeg = tuple(n for n, m in zip(ch_names, ch_mods, strict=True) if m == "eeg")
                cur_eeg_match = actual_eeg == expected_eeg
                cur_cardiac = sum(1 for m in ch_mods if m == "ppg")
                cur_eda = sum(1 for m in ch_mods if m == "eda")
                if idx == 0:
                    sample_rate_hz = cur_sr
                    baseline_end = cur_base
                    eeg_names_match = cur_eeg_match
                    n_eeg = len(actual_eeg)
                    n_cardiac = cur_cardiac
                    n_eda = cur_eda
                if not cur_eeg_match:
                    details.append(
                        f"{npz_path.name}: EEG channel sequence does not match DEAP 32-ch order"
                    )
                    all_npz_ok = False
                if cur_sr != deap_cfg.sample_rate_hz:
                    details.append(
                        f"{npz_path.name}: sample_rate_hz ({cur_sr}) "
                        f"!= DEAP ({deap_cfg.sample_rate_hz})"
                    )
                    all_npz_ok = False
                if cur_base != exp_base:
                    details.append(
                        f"{npz_path.name}: baseline_end_sample ({cur_base}) != DEAP ({exp_base})"
                    )
                    all_npz_ok = False
                if cur_cardiac != 1:
                    details.append(
                        f"{npz_path.name}: unexpected cardiac channel count: {cur_cardiac}"
                    )
                    all_npz_ok = False
                if cur_eda != 0:
                    details.append(f"{npz_path.name}: unexpected EDA channel count: {cur_eda}")
                    all_npz_ok = False
            except (OSError, ValueError, KeyError) as exc:
                details.append(f"Failed inspecting {npz_path.name}: {exc}")
                all_npz_ok = False

    passed = (
        schema_ok
        and all_npz_ok
        and eeg_names_match
        and sample_rate_hz == deap_cfg.sample_rate_hz
        and baseline_end == deap_cfg.baseline_sec * deap_cfg.sample_rate_hz
        and n_cardiac == 1
        and n_eda == 0
    )
    return DeapParitySummary(
        passed=passed,
        manifest_schema_matches=schema_ok,
        sample_rate_hz=sample_rate_hz,
        baseline_end_sample=baseline_end,
        eeg_names_match=eeg_names_match,
        n_eeg_channels=n_eeg,
        n_cardiac_channels=n_cardiac,
        n_eda_channels=n_eda,
        cardiac_source=dens_cfg.cardiac_source,
        details=tuple(details),
    )


def build_va_scatter_figure(
    rows: list[dict[str, object]],
    dens_cfg: DatasetConfig,
) -> go.Figure:
    """Build Valence-Arousal scatter plot with SAM cutoffs and shaded neutral band."""
    fig = go.Figure()
    if rows:
        fig.add_trace(
            go.Scatter(
                x=[float(str(r["valence_raw"])) for r in rows],
                y=[float(str(r["arousal_raw"])) for r in rows],
                mode="markers",
                text=[
                    f"{r['subject_id']} | stim {r['stimulus_id']} | win {r['window_idx']} | "
                    f"{r['quadrant']}"
                    for r in rows
                ],
                hoverinfo="text",
                marker={"size": 7, "opacity": 0.72, "color": "#1f77b4"},
                name="Windows",
            )
        )
    fig.add_vrect(
        x0=dens_cfg.neutral_band_low,
        x1=dens_cfg.neutral_band_high,
        fillcolor="rgba(255, 193, 7, 0.16)",
        line_width=0,
    )
    fig.add_hrect(
        y0=dens_cfg.neutral_band_low,
        y1=dens_cfg.neutral_band_high,
        fillcolor="rgba(255, 193, 7, 0.16)",
        line_width=0,
    )
    fig.add_vline(x=dens_cfg.sam_cutoff, line_dash="dash", line_color="#666")
    fig.add_hline(y=dens_cfg.sam_cutoff, line_dash="dash", line_color="#666")
    fig.update_layout(
        title="DENS Valence-Arousal Distribution",
        xaxis_title="Valence (SAM 1-9)",
        yaxis_title="Arousal (SAM 1-9)",
        xaxis={"range": [dens_cfg.sam_min - 0.2, dens_cfg.sam_max + 0.2]},
        yaxis={"range": [dens_cfg.sam_min - 0.2, dens_cfg.sam_max + 0.2]},
        height=400,
    )
    return fig


def build_quadrant_bar_figure(rows: list[dict[str, object]]) -> go.Figure:
    """Build 4-quadrant window count bar chart."""
    counts = {q: 0 for q in _QUADRANTS}
    for row in rows:
        quad = str(row["quadrant"])
        if quad in counts:
            counts[quad] += 1
    fig = go.Figure(
        data=[
            go.Bar(
                x=list(_QUADRANTS),
                y=[counts[q] for q in _QUADRANTS],
                marker_color=["#2ca02c", "#d62728", "#1f77b4", "#9467bd"],
            )
        ]
    )
    fig.update_layout(
        title="Quadrant Balance",
        xaxis_title="Quadrant",
        yaxis_title="Windows",
        height=400,
    )
    return fig


def build_concordance_table(
    rows: list[dict[str, object]],
    stimulus_id_map: dict[str, int] | None = None,
) -> list[dict[str, object]]:
    """Aggregate Concordant vs Discordant window counts per stimulus_id."""
    inv_map = {v: k for k, v in (stimulus_id_map or {}).items()}
    grouped: dict[int, list[bool]] = defaultdict(list)
    for row in rows:
        stim_id = int(str(row["stimulus_id"]))
        grouped[stim_id].append(bool(row["audit_is_concordant"]))

    table_rows: list[dict[str, object]] = []
    for stim_id in sorted(grouped):
        flags = grouped[stim_id]
        n_total = len(flags)
        n_conc = sum(flags)
        n_disc = n_total - n_conc
        table_rows.append(
            {
                "stimulus_id": stim_id,
                "stimulus_stem": inv_map.get(stim_id, f"stim_{stim_id}"),
                "windows": n_total,
                "concordant": n_conc,
                "discordant": n_disc,
                "concordant_ratio": round(n_conc / n_total, 4) if n_total else 0.0,
            }
        )
    return table_rows


def build_waveform_figure(
    signals: NDArray[np.float32],
    channel_names: tuple[str, ...],
    *,
    trial_idx: int,
    start_sample: int,
    end_sample: int,
    baseline_end_sample: int,
    sample_rate_hz: int,
    title: str,
) -> go.Figure:
    """Build baseline (-3..0s) vs 30s window waveform subplots for Fp1, Fp2, Cz, ECG."""
    name_to_idx = {name: idx for idx, name in enumerate(channel_names)}
    chosen = [name for name in DENS_WAVEFORM_CHANNELS if name in name_to_idx]
    if not chosen:
        return go.Figure()

    base_t = (np.arange(baseline_end_sample, dtype=np.float64) - baseline_end_sample) / float(
        sample_rate_hz
    )
    win_t = np.arange(
        start_sample - baseline_end_sample,
        end_sample - baseline_end_sample,
        dtype=np.float64,
    ) / float(sample_rate_hz)

    fig = make_subplots(rows=len(chosen), cols=1, shared_xaxes=True, subplot_titles=chosen)
    for row_idx, ch_name in enumerate(chosen, start=1):
        ch_idx = name_to_idx[ch_name]
        base_sig = signals[trial_idx, ch_idx, :baseline_end_sample]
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
        title=title,
        xaxis_title="Time relative to trial start (s)",
        showlegend=False,
        height=180 * len(chosen) + 120,
    )
    return fig
