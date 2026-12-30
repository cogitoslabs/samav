"""Unit tests and Streamlit AppTest smoke checks for Page 12 (DENS Inspector)."""

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("plotly")
pytest.importorskip("streamlit.testing.v1")
from streamlit.testing.v1 import AppTest

from samav.config.loader import ConfigLoadRequest, load_config, resolve_default_config_dir
from samav.config.schema import SamavConfig
from samav.data.pipeline import DensPipelineRequest, run_dens_pipeline
from samav.errors import DataIngestionError
from samav.ui.dens_inspector_helpers import (
    build_concordance_table,
    build_quadrant_bar_figure,
    build_va_scatter_figure,
    build_waveform_figure,
    compute_deap_parity_summary,
    load_dens_audit_and_provenance,
    stat_token,
    validate_workspace_bids_dir,
)

_PAGE_PATH = str(
    Path(__file__).resolve().parents[1] / "src" / "samav" / "ui" / "pages" / "12_dens_inspector.py"
)


def test_helpers_missing_corrupt_parity_and_plots(tmp_path: Path) -> None:
    """Validate missing vs corrupt status, workspace path guard, parity summary & figures."""
    cfg_dir = resolve_default_config_dir()
    dens_samav = load_config(ConfigLoadRequest(config_dir=cfg_dir, overrides=("dataset=dens",)))
    deap_samav = load_config(ConfigLoadRequest(config_dir=cfg_dir, overrides=("dataset=deap",)))
    assert dens_samav.dataset is not None and deap_samav.dataset is not None

    empty_proc = tmp_path / "empty_proc"
    empty_raw = tmp_path / "empty_raw"
    assert load_dens_audit_and_provenance(empty_proc, empty_raw).status == "missing"

    corrupt_proc = tmp_path / "corrupt_proc"
    corrupt_proc.mkdir(parents=True)
    (corrupt_proc / "audit_report.json").write_text("{not-json", encoding="utf-8")
    corrupt_bundle = load_dens_audit_and_provenance(corrupt_proc, empty_raw)
    assert corrupt_bundle.status == "corrupt"
    assert corrupt_bundle.error_message is not None

    with pytest.raises(DataIngestionError):
        validate_workspace_bids_dir(str(tmp_path.parent / "outside"), allowed_roots=(tmp_path,))

    result = run_dens_pipeline(
        DensPipelineRequest(
            config=dens_samav,
            data_dir=tmp_path,
            synthetic=True,
            subjects=4,
            skip_cloud=True,
            skip_dvc=True,
        )
    )
    ok_bundle = load_dens_audit_and_provenance(result.processed_dir, result.raw_dir)
    assert ok_bundle.status == "ok"
    assert ok_bundle.provenance is not None

    parity = compute_deap_parity_summary(
        result.processed_dir,
        deap_samav.dataset,
        dens_samav.dataset,
    )
    assert parity.passed, parity.details
    assert parity.n_eeg_channels == 32
    assert parity.n_cardiac_channels == 1
    assert parity.n_eda_channels == 0

    rows = [
        {
            "subject_id": "s01",
            "stimulus_id": 1,
            "window_idx": 0,
            "valence_raw": 7.0,
            "arousal_raw": 7.0,
            "quadrant": "HAHV",
            "audit_is_concordant": True,
        },
        {
            "subject_id": "s02",
            "stimulus_id": 1,
            "window_idx": 0,
            "valence_raw": 3.0,
            "arousal_raw": 3.0,
            "quadrant": "LALV",
            "audit_is_concordant": False,
        },
    ]
    assert len(build_va_scatter_figure(rows, dens_samav.dataset).data) == 1
    assert len(build_quadrant_bar_figure(rows).data) == 1
    conc = build_concordance_table(rows, {"stim_01": 1})
    assert conc[0]["stimulus_stem"] == "stim_01"
    assert conc[0]["concordant"] == 1
    assert conc[0]["discordant"] == 1

    sigs = np.zeros((1, 4, 8064), dtype=np.float32)
    fig = build_waveform_figure(
        sigs,
        ("Fp1", "Fp2", "Cz", "ECG"),
        trial_idx=0,
        start_sample=384,
        end_sample=4224,
        baseline_end_sample=384,
        sample_rate_hz=128,
        title="Smoke",
    )
    assert len(fig.data) == 8

    # StatToken updates when file contents change.
    probe_file = tmp_path / "token_probe.json"
    probe_file.write_text('{"v":1}', encoding="utf-8")
    tok1 = stat_token("audit", probe_file)
    probe_file.write_text('{"v":123456}', encoding="utf-8")
    tok2 = stat_token("audit", probe_file)
    assert tok1 != tok2

    # Symlinked audit_report.json returns corrupt status when OS permits symlinks.
    sym_proc = tmp_path / "sym_proc"
    sym_proc.mkdir()
    real_audit = result.processed_dir / "audit_report.json"
    sym_audit = sym_proc / "audit_report.json"
    try:
        sym_audit.symlink_to(real_audit)
    except OSError:
        pass
    else:
        sym_bundle = load_dens_audit_and_provenance(sym_proc, empty_raw)
        assert sym_bundle.status == "corrupt"
        assert "symlink" in (sym_bundle.error_message or "").lower()


def test_app_test_dens_inspector_empty_and_scope_switch() -> None:
    """Verify Page 12 loads cleanly, renders info when missing, and clears banner on switch."""
    at = AppTest.from_file(_PAGE_PATH, default_timeout=15)
    at.run()
    assert not at.exception
    assert len(at.info) >= 1 or len(at.success) >= 1

    at.session_state["dens_last_banner"] = "stale banner"
    at.radio[0].set_value("Real DENS").run()
    assert not at.exception
    assert at.session_state["dens_last_banner"] is None


def test_app_test_dens_inspector_corrupt_and_populated_states(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify Page 12 renders st.error for corrupt JSON and metrics/charts for populated data."""
    cfg_dir = resolve_default_config_dir()
    dens_samav = load_config(ConfigLoadRequest(config_dir=cfg_dir, overrides=("dataset=dens",)))
    assert dens_samav.dataset is not None

    # Inject a temporary data_dir so AppTest stays completely isolated from repo data/.
    orig_load = load_config

    def _patched_load(req: ConfigLoadRequest) -> SamavConfig:
        cfg = orig_load(req)
        return cfg.model_copy(update={"paths": cfg.paths.model_copy(update={"data_dir": tmp_path})})

    monkeypatch.setattr("samav.config.loader.load_config", _patched_load)

    # Corrupt state -> st.error.
    corrupt_proc = tmp_path / dens_samav.dataset.synthetic_processed_subdir
    corrupt_proc.mkdir(parents=True, exist_ok=True)
    (corrupt_proc / "audit_report.json").write_text("{corrupt", encoding="utf-8")
    at_corrupt = AppTest.from_file(_PAGE_PATH, default_timeout=15)
    at_corrupt.run()
    assert not at_corrupt.exception
    assert len(at_corrupt.error) >= 1

    # Corrupt provenance.json with valid audit_report.json -> AppTest shows st.error, no PASSED.
    run_dens_pipeline(
        DensPipelineRequest(
            config=dens_samav,
            data_dir=tmp_path,
            synthetic=True,
            subjects=4,
            skip_cloud=True,
            skip_dvc=True,
        )
    )
    corrupt_raw = tmp_path / dens_samav.dataset.synthetic_raw_subdir
    prov_path = corrupt_raw / "provenance.json"
    orig_prov = prov_path.read_text(encoding="utf-8")
    prov_path.write_text("{corrupt", encoding="utf-8")
    at_corrupt_prov = AppTest.from_file(_PAGE_PATH, default_timeout=15)
    at_corrupt_prov.run()
    assert not at_corrupt_prov.exception
    assert len(at_corrupt_prov.error) >= 1
    assert not any("PASSED" in str(msg.value) for msg in at_corrupt_prov.success)
    prov_path.write_text(orig_prov, encoding="utf-8")

    # Populated synthetic state -> success banner, metrics, and Plotly charts.
    at_ok = AppTest.from_file(_PAGE_PATH, default_timeout=15)
    at_ok.run()
    assert not at_ok.exception
    assert len(at_ok.success) >= 1
    assert len(at_ok.metric) >= 9

    # Scope switch updates skip_cloud checkbox value to match target scope.
    assert at_ok.checkbox(key="dens_skip_cloud").value is True
    at_ok.radio[0].set_value("Real DENS").run()
    assert not at_ok.exception
    assert at_ok.checkbox(key="dens_skip_cloud").value is False
