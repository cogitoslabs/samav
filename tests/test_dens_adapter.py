"""Tests for DENS CAR/Cz reconstruction, schema parity, variable-trial checks & downstream smoke."""

import importlib.util
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from samav.cli.main import app
from samav.config.loader import (
    ConfigLoadRequest,
    compose_dataset_split_overrides,
    load_config,
    resolve_default_config_dir,
)
from samav.config.schema import DatasetConfig, SamavConfig
from samav.data.adapters.dens import _condition_and_resample_real
from samav.data.concordance import TrialLabelInput, compute_loso_concordance
from samav.data.pipeline import DensPipelineRequest, run_dens_pipeline
from samav.data.verifier import MANIFEST_ARROW_SCHEMA, verify_dataset


def _load_cfg(dataset: str) -> tuple[SamavConfig, DatasetConfig]:
    cfg = load_config(
        ConfigLoadRequest(
            config_dir=resolve_default_config_dir(),
            overrides=(f"dataset={dataset}",),
        )
    )
    assert cfg.dataset is not None
    return cfg, cfg.dataset


def test_synthetic_dens_car_cz_parity_and_strict_full_guard(tmp_path: Path) -> None:
    """Verify CAR recovers non-zero Cz, matches DEAP 32-ch EEG order & schema, rejects strict."""
    dens_samav_cfg, dens_cfg = _load_cfg("dens")
    _, deap_cfg = _load_cfg("deap")

    result = run_dens_pipeline(
        DensPipelineRequest(
            config=dens_samav_cfg,
            data_dir=tmp_path,
            synthetic=True,
            subjects=4,
            skip_cloud=True,
            skip_dvc=True,
        )
    )
    assert result.audit_report is not None
    report = result.audit_report
    assert report.passed, report.errors
    assert report.actual_subjects == 4
    assert report.unique_stimuli == 12
    assert report.min_subjects_per_stimulus == 2
    assert report.min_trials_per_subject == 10
    assert report.max_trials_per_subject == 11

    proc_dir = result.processed_dir
    table = pq.read_table(proc_dir / "manifest.parquet")
    assert table.schema.equals(MANIFEST_ARROW_SCHEMA, check_metadata=False)

    expected_eeg = tuple(ch.name for ch in deap_cfg.channels if ch.modality == "eeg")
    with np.load(proc_dir / "signals" / "s01.npz", allow_pickle=False) as archive:
        signals = archive["signals"]
        ch_names = tuple(str(x) for x in archive["channel_names"].tolist())
        ch_mods = tuple(str(x) for x in archive["channel_modalities"].tolist())
        assert int(archive["sample_rate_hz"]) == 128
        assert int(archive["baseline_end_sample"]) == 384

    assert signals.shape == (10, 33, 8064)
    assert signals.dtype == np.float32
    assert ch_names[:32] == expected_eeg
    assert ch_names[32] == "ECG"
    assert ch_mods == (("eeg",) * 32) + ("ppg",)
    assert "eda" not in ch_mods

    # Raw E129 (Cz) was identically 0.0; CAR reconstruction must produce non-zero std.
    cz_idx = ch_names.index("Cz")
    assert float(np.std(signals[:, cz_idx, :])) > 0.5
    assert np.all(np.isfinite(signals))

    # Non-overlapping 3s (384-sample) resting baseline slices must differ across trials.
    assert not np.allclose(signals[0, :, :384], signals[1, :, :384])

    # Confirm stimulus_id > expected_trials_per_subject (12 > 11) flows cleanly through helpers.
    rows = table.to_pylist()
    max_stim_id = max(int(r["stimulus_id"]) for r in rows)
    assert max_stim_id == 12
    assert max_stim_id > dens_cfg.expected_trials_per_subject
    trial_inputs = list(
        {
            (str(r["subject_id"]), int(r["stimulus_id"])): TrialLabelInput(
                subject_id=str(r["subject_id"]),
                stimulus_id=int(r["stimulus_id"]),
                valence_raw=float(r["valence_raw"]),
                arousal_raw=float(r["arousal_raw"]),
                quadrant=r["quadrant"],
            )
            for r in rows
        }.values()
    )
    conc_map = compute_loso_concordance(trial_inputs, cutoff=5.0, high_inclusive=True)
    assert any(stim_id == 12 for _, stim_id in conc_map)
    if importlib.util.find_spec("plotly") is not None:
        from samav.ui.dens_inspector_helpers import build_concordance_table

        conc_table = build_concordance_table(rows, result.provenance.stimulus_id_map)
        assert any(int(str(entry["stimulus_id"])) == 12 for entry in conc_table)

    # strict_full=True must reject synthetic audit_report.json.
    strict_report = verify_dataset(proc_dir, dens_cfg, strict_full=True, check_dvc=False)
    assert not strict_report.passed
    assert any("synthetic" in e.lower() for e in strict_report.errors)


def test_variable_trial_config_invariants_and_verifier_rejection(tmp_path: Path) -> None:
    """Validate resolved_expected_total_trials, schema invariants & verifier bounds."""
    dens_samav_cfg, dens_cfg = _load_cfg("dens")
    _, deap_cfg = _load_cfg("deap")
    assert deap_cfg.resolved_expected_total_trials == 32 * 40
    assert dens_cfg.resolved_expected_total_trials == 159

    base_payload = dens_cfg.model_dump(mode="python")
    with pytest.raises(ValidationError):
        DatasetConfig.model_validate(
            {**base_payload, "min_trials_per_subject": 12, "max_trials_per_subject": 11}
        )
    with pytest.raises(ValidationError):
        DatasetConfig.model_validate({**base_payload, "expected_total_trials": 999})
    with pytest.raises(ValidationError):
        DatasetConfig.model_validate({**base_payload, "min_trials_per_subject": None})

    result = run_dens_pipeline(
        DensPipelineRequest(
            config=dens_samav_cfg,
            data_dir=tmp_path,
            synthetic=True,
            subjects=4,
            skip_cloud=True,
            skip_dvc=True,
        )
    )
    assert result.audit_report is not None
    # Restricting min_trials_per_subject above actual synthetic subject trials (10) must fail.
    tight_cfg = dens_cfg.model_copy(update={"min_trials_per_subject": 11})
    tight_report = verify_dataset(
        result.processed_dir,
        tight_cfg,
        strict_full=False,
        check_dvc=False,
        source_type_override="synthetic",
        expected_subjects_override=4,
    )
    assert not tight_report.passed
    assert any("outside" in err.lower() for err in tight_report.errors)


def test_compose_dataset_split_overrides() -> None:
    """Auto-compose dataset=dens & splits=dens without altering DEAP defaults."""
    cfg_dir = resolve_default_config_dir()
    assert compose_dataset_split_overrides(cfg_dir, "dens") == (
        "dataset=dens",
        "splits=dens",
    )
    assert compose_dataset_split_overrides(cfg_dir, "deap") == ("dataset=deap",)
    assert compose_dataset_split_overrides(cfg_dir, "dens", ["splits=default"]) == (
        "dataset=dens",
        "splits=default",
    )


def test_real_condition_and_resample_highpass_polyphase() -> None:
    """Real-path 0.5 Hz Butterworth SOS high-pass removes DC offset and resamples 250->128 Hz."""
    pytest.importorskip("scipy")
    rng = np.random.default_rng(7)
    raw_sr = 250
    t = np.arange(raw_sr * 10, dtype=np.float64) / float(raw_sr)
    sig = -4000.0 + 10.0 * np.sin(2.0 * np.pi * 10.0 * t) + rng.normal(0.0, 1.0, size=t.size)
    out = _condition_and_resample_real(
        sig[np.newaxis, :],
        raw_sr=raw_sr,
        out_sr=128,
        highpass_hz=0.5,
    )
    assert out.dtype == np.float32
    assert out.shape == (1, 1280)
    assert abs(float(np.mean(out[0, 128:-128]))) < 1.0
    assert float(np.std(out[0, 128:-128])) > 5.0


def test_cli_end_to_end_synthetic_dens_smoke_and_zero_eda_fail_fast(tmp_path: Path) -> None:
    """Run synthetic DENS data -> splits (auto splits=dens) -> embed eeg/ppg -> norm -> eda fail."""
    runner = CliRunner()
    d = str(tmp_path)

    res = runner.invoke(
        app,
        [
            "data",
            "run",
            "dens",
            "--synthetic",
            "--subjects",
            "5",
            "--data-dir",
            d,
            "--skip-cloud",
            "--skip-dvc",
        ],
    )
    assert res.exit_code == 0, res.stdout

    res = runner.invoke(
        app,
        [
            "data",
            "verify",
            "dens",
            "--synthetic",
            "--data-dir",
            d,
            "--skip-dvc",
            "--format",
            "json",
        ],
    )
    assert res.exit_code == 0, res.stdout

    # Omit --k-folds to exercise auto-composed configs/splits/dens.yaml (bi_disjoint=4).
    res = runner.invoke(
        app,
        [
            "splits",
            "generate",
            "dens",
            "--synthetic",
            "--data-dir",
            d,
            "--skip-cloud",
            "--skip-dvc",
        ],
    )
    assert res.exit_code == 0, res.stdout

    res = runner.invoke(
        app,
        ["splits", "verify", "dens", "--synthetic", "--data-dir", d, "--skip-dvc"],
    )
    assert res.exit_code == 0, res.stdout

    for mod in ("eeg", "ppg"):
        res = runner.invoke(
            app,
            [
                "embed",
                mod,
                "dens",
                "--encoder",
                "mock",
                "--synthetic",
                "--backend",
                "local",
                "--data-dir",
                d,
                "--skip-cloud",
                "--skip-dvc",
            ],
        )
        assert res.exit_code == 0, res.stdout
        res = runner.invoke(
            app,
            [
                "embed",
                "verify",
                "dens",
                "--modality",
                mod,
                "--encoder",
                "mock",
                "--synthetic",
                "--data-dir",
                d,
                "--skip-dvc",
            ],
        )
        assert res.exit_code == 0, res.stdout

    res = runner.invoke(
        app,
        [
            "norm",
            "run",
            "dens",
            "--modality",
            "all",
            "--eeg-encoder",
            "mock",
            "--ppg-encoder",
            "mock",
            "--synthetic",
            "--data-dir",
            d,
            "--skip-cloud",
            "--skip-dvc",
        ],
    )
    assert res.exit_code == 0, res.stdout

    res = runner.invoke(
        app,
        [
            "norm",
            "verify",
            "dens",
            "--modality",
            "all",
            "--eeg-encoder",
            "mock",
            "--ppg-encoder",
            "mock",
            "--synthetic",
            "--data-dir",
            d,
            "--skip-dvc",
        ],
    )
    assert res.exit_code == 0, res.stdout

    # 0-EDA fail-fast guard.
    res_eda = runner.invoke(
        app,
        [
            "embed",
            "eda",
            "dens",
            "--encoder",
            "mock",
            "--synthetic",
            "--backend",
            "local",
            "--data-dir",
            d,
            "--skip-cloud",
            "--skip-dvc",
        ],
    )
    assert res_eda.exit_code != 0
    assert "eda" in res_eda.stdout.lower()
