"""Offline unit tests for canonicalization, labels, concordance, verifier, locking, and MLflow."""

import json
import os
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal

import numpy as np
import pytest

from samav.config.loader import ConfigLoadRequest, load_config
from samav.config.schema import SamavConfig
from samav.data.concordance import TrialLabelInput, compute_loso_concordance
from samav.data.labels import map_sam_labels
from samav.data.pipeline import (
    DeapPipelineRequest,
    _log_audit_to_mlflow,
    run_deap_pipeline,
)
from samav.data.schemas import AUDIT_FIELD_NAMES, MANIFEST_COLUMNS, ManifestRow
from samav.data.verifier import (
    MANIFEST_ARROW_SCHEMA,
    load_audit_report,
    load_manifest_table,
    validate_signal_relpath,
    verify_dataset,
    write_manifest_table,
)
from samav.data.windowing import compute_window_slices
from samav.errors import DataIngestionError, DataVerificationError
from samav.tracking.mlflow_client import TrackedRunRecord

_CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


def test_load_config_includes_validated_dataset_config() -> None:
    cfg = load_config(ConfigLoadRequest(config_dir=_CONFIG_DIR))
    assert cfg.dataset is not None
    assert cfg.dataset.name == "deap"
    assert isinstance(cfg.dataset.channels, tuple)
    assert isinstance(cfg.dataset.allowed_download_hosts, tuple)
    assert len(cfg.dataset.channels) == 34


def test_manifest_arrow_schema_matches_pydantic_contract() -> None:
    arrow_names = tuple(field.name for field in MANIFEST_ARROW_SCHEMA)
    assert arrow_names == MANIFEST_COLUMNS
    for field_name in AUDIT_FIELD_NAMES:
        assert field_name in arrow_names
        assert field_name.startswith("audit_")
        extra = ManifestRow.model_fields[field_name].json_schema_extra
        assert isinstance(extra, dict)
        assert extra.get("evaluation_only") is True
        assert extra.get("subset_dependent") is True


def test_windowing_and_sam_labels_float32_boundary() -> None:
    slices = compute_window_slices(
        total_samples=8064,
        baseline_end_sample=384,
        sample_rate_hz=128,
        window_sec=30,
        step_sec=10,
    )
    assert [(s.window_idx, s.start_sample, s.end_sample) for s in slices] == [
        (0, 384, 4224),
        (1, 1664, 5504),
        (2, 2944, 6784),
        (3, 4224, 8064),
    ]

    low = map_sam_labels(
        4.99,
        4.5,
        cutoff=5.0,
        high_inclusive=True,
        neutral_low=4.5,
        neutral_high=5.5,
        sam_min=1.0,
        sam_max=9.0,
    )
    assert low.valence_bin == 0
    assert low.arousal_bin == 0
    assert low.quadrant == "LALV"
    assert low.is_neutral_valence is True
    assert low.is_neutral_arousal is True

    # 4.9999999 rounds to 5.0 in float32 — derived label must use float32 value.
    boundary = map_sam_labels(
        4.9999999,
        5.0,
        cutoff=5.0,
        high_inclusive=True,
        neutral_low=4.5,
        neutral_high=5.5,
        sam_min=1.0,
        sam_max=9.0,
    )
    assert boundary.valence_raw == 5.0
    assert boundary.valence_bin == 1
    assert boundary.quadrant == "HAHV"


def test_loso_concordance_median_and_agreement_ratio() -> None:
    rows = [
        TrialLabelInput("s01", 1, 2.0, 2.0, "LALV"),
        TrialLabelInput("s02", 1, 7.0, 7.0, "HAHV"),
        TrialLabelInput("s03", 1, 8.0, 8.0, "HAHV"),
        TrialLabelInput("s04", 1, 6.0, 3.0, "LAHV"),
    ]
    conc = compute_loso_concordance(rows, cutoff=5.0, high_inclusive=True)
    # For s01, peers are s02(7,7 HAHV), s03(8,8 HAHV), s04(6,3 LAHV) -> median(7, 7) => HAHV.
    m1 = conc[("s01", 1)]
    assert m1.audit_consensus_valence == 7.0
    assert m1.audit_consensus_arousal == 7.0
    assert m1.audit_consensus_quadrant == "HAHV"
    assert m1.audit_is_concordant is False
    assert abs(m1.audit_consensus_agreement_ratio - (2.0 / 3.0)) < 1e-5


def test_synthetic_end_to_end_canonicalization_and_isolation(tmp_path: Path) -> None:
    cfg = load_config(ConfigLoadRequest(config_dir=_CONFIG_DIR))
    assert cfg.dataset is not None
    data_dir = tmp_path / "data"

    result = run_deap_pipeline(
        DeapPipelineRequest(
            config=cfg,
            data_dir=data_dir,
            synthetic=True,
            subjects=4,
            skip_cloud=True,
            skip_dvc=True,
        ),
        clock=lambda: "2026-12-15T00:00:00+00:00",
    )

    assert result.audit_report.passed is True
    assert result.audit_report.actual_subjects == 4
    assert result.audit_report.actual_windows == 4 * 40 * 4
    assert "synthetic" in str(result.processed_dir).lower()
    assert not (data_dir / cfg.dataset.processed_subdir).exists()

    # Verify one .npz archive shape and dtype.
    with np.load(result.processed_dir / "signals" / "s01.npz", allow_pickle=False) as archive:
        signals = archive["signals"]
        assert signals.shape == (40, 34, 8064)
        assert signals.dtype == np.float32
        assert int(archive["baseline_end_sample"]) == 384

    # Verify manifest Arrow schema & self-contained verification without raw_dir/provenance.json.
    table = load_manifest_table(result.processed_dir)
    assert table.num_rows == 640
    assert table.schema.equals(MANIFEST_ARROW_SCHEMA, check_metadata=False)

    (result.raw_dir / "provenance.json").unlink()
    report = verify_dataset(result.processed_dir, cfg.dataset, check_dvc=False)
    assert report.passed is True

    # Source-type overwrite guard refuses real run over synthetic dir without opt-in.
    with pytest.raises(DataIngestionError, match="allow-source-type-change"):
        run_deap_pipeline(
            DeapPipelineRequest(
                config=cfg,
                raw_dir=result.raw_dir,
                processed_dir=result.processed_dir,
                synthetic=False,
                skip_cloud=True,
                skip_dvc=True,
            )
        )


def _compact_cfg(cfg: SamavConfig, *, expected_subjects: int | None = None) -> SamavConfig:
    assert cfg.dataset is not None
    updates: dict[str, object] = {
        "sample_rate_hz": 8,
        "expected_trials_per_subject": 4,
        "baseline_sec": 1,
        "trial_sec": 4,
        "window_sec": 2,
        "step_sec": 2,
        "expected_samples_per_trial": 40,
    }
    if expected_subjects is not None:
        updates["expected_subjects"] = expected_subjects
    return cfg.model_copy(update={"dataset": cfg.dataset.model_copy(update=updates)})


def test_lock_contention_and_stale_lock_recovery(tmp_path: Path) -> None:
    cfg = _compact_cfg(load_config(ConfigLoadRequest(config_dir=_CONFIG_DIR)))
    assert cfg.dataset is not None
    short_lock_cfg = cfg.model_copy(
        update={"dataset": cfg.dataset.model_copy(update={"lock_timeout_seconds": 1})}
    )
    data_dir = tmp_path / "data"
    proc_dir = data_dir / cfg.dataset.synthetic_processed_subdir
    proc_dir.mkdir(parents=True)
    lock_path = proc_dir / ".pipeline.lock"

    # Active lock owned by current PID blocks pipeline.
    lock_path.write_text(
        json.dumps(
            {
                "pid": os.getpid(),
                "host": "different-host",
                "created_at_utc": datetime.now(tz=UTC).isoformat(),
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(DataIngestionError, match="locked"):
        run_deap_pipeline(
            DeapPipelineRequest(
                config=short_lock_cfg,
                data_dir=data_dir,
                synthetic=True,
                subjects=2,
                skip_cloud=True,
                skip_dvc=True,
            )
        )

    # Stale lock older than TTL is recovered automatically.
    old_ts = (datetime.now(tz=UTC) - timedelta(hours=5)).isoformat()
    lock_path.write_text(
        json.dumps({"pid": 999999, "host": "other-host", "created_at_utc": old_ts}),
        encoding="utf-8",
    )
    res = run_deap_pipeline(
        DeapPipelineRequest(
            config=short_lock_cfg,
            data_dir=data_dir,
            synthetic=True,
            subjects=2,
            skip_cloud=True,
            skip_dvc=True,
        )
    )
    assert res.audit_report.passed is True
    assert any("stale pipeline lock" in w.lower() for w in res.audit_report.warnings)


def test_verifier_detects_nan_and_unsafe_signal_path(tmp_path: Path) -> None:
    cfg = _compact_cfg(load_config(ConfigLoadRequest(config_dir=_CONFIG_DIR)))
    assert cfg.dataset is not None
    res = run_deap_pipeline(
        DeapPipelineRequest(
            config=cfg,
            data_dir=tmp_path / "data",
            synthetic=True,
            subjects=2,
            skip_cloud=True,
            skip_dvc=True,
        )
    )
    npz_path = res.processed_dir / "signals" / "s01.npz"
    with np.load(npz_path, allow_pickle=False) as archive:
        data = {k: archive[k].copy() for k in archive.files}
    data["signals"][0, 0, 12] = np.nan
    np.savez_compressed(npz_path, **data)

    # Always fails because is_valid_signal in manifest mismatches computed health.
    bad_report = verify_dataset(res.processed_dir, cfg.dataset, check_dvc=False)
    assert bad_report.passed is False
    assert bad_report.nan_inf_count >= 1
    assert bad_report.invalid_signal_windows >= 1

    with pytest.raises(DataVerificationError, match="Unsafe signal_path"):
        validate_signal_relpath(res.processed_dir, "../escape.npz")


class _FakeTrackingBackend:
    def __init__(self) -> None:
        self.tags: dict[str, str] = {}
        self.metrics: dict[str, float] = {}
        self.artifacts: list[Path] = []

    def get_or_create_experiment(self, experiment_name: str) -> str:
        return "exp-1"

    def start_run(
        self,
        experiment_id: str,
        *,
        run_name: str | None,
        tags: Mapping[str, str],
    ) -> str:
        self.tags = dict(tags)
        return "run-123"

    def log_params(self, run_id: str, params: Mapping[str, str]) -> None:
        pass

    def log_metric(
        self,
        run_id: str,
        key: str,
        value: float,
        *,
        step: int | None = None,
    ) -> None:
        self.metrics[key] = value

    def log_artifact(
        self,
        run_id: str,
        local_path: Path,
        *,
        artifact_path: str | None = None,
    ) -> None:
        self.artifacts.append(local_path)

    def set_terminated(self, run_id: str, status: Literal["FINISHED", "FAILED"]) -> None:
        pass

    def register_run_model_version(
        self,
        model_name: str,
        run_id: str,
        artifact_subpath: str,
        *,
        tags: Mapping[str, str] | None = None,
        description: str | None = None,
    ) -> str:
        _ = (model_name, run_id, artifact_subpath, tags, description)
        return "1"

    def set_registered_model_alias(self, model_name: str, alias: str, version: str) -> None:
        pass

    def get_run(self, run_id: str) -> TrackedRunRecord:
        return TrackedRunRecord(
            run_id=run_id,
            experiment_id="exp-1",
            status="FINISHED",
            tags=self.tags,
            params={},
            metrics=self.metrics,
            artifact_paths=(),
        )


def test_mlflow_audit_logging_uses_non_reserved_tags(tmp_path: Path) -> None:
    cfg = _compact_cfg(load_config(ConfigLoadRequest(config_dir=_CONFIG_DIR)))
    assert cfg.dataset is not None
    res = run_deap_pipeline(
        DeapPipelineRequest(
            config=cfg,
            data_dir=tmp_path / "data",
            synthetic=True,
            subjects=2,
            skip_cloud=True,
            skip_dvc=True,
        )
    )
    fake_backend = _FakeTrackingBackend()
    run_id = _log_audit_to_mlflow(
        cfg,
        res.audit_report,
        res.processed_dir / "audit_report.json",
        tracking_backend=fake_backend,
    )
    assert run_id == "run-123"
    assert fake_backend.tags["dataset_name"] == "deap"
    assert fake_backend.tags["git_sha"] == res.audit_report.git_sha
    assert fake_backend.tags["config_hash"] == res.audit_report.config_hash
    assert fake_backend.metrics["actual_windows"] == float(res.audit_report.actual_windows)
    assert any(p.name == "audit_report.json" for p in fake_backend.artifacts)


def test_verifier_flatline_allow_invalid_and_strict_full(tmp_path: Path) -> None:
    import pickle

    from samav.data.adapters.deap import load_deap_dat_file
    from samav.data.adapters.deap_synthetic import generate_synthetic_deap_raw

    cfg = _compact_cfg(load_config(ConfigLoadRequest(config_dir=_CONFIG_DIR)), expected_subjects=2)
    assert cfg.dataset is not None
    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "processed"
    generate_synthetic_deap_raw(raw_dir, cfg.dataset, num_subjects=2, seed=17)

    # Inject a flatline channel into s01.dat trial 0, channel 0.
    dat_path = raw_dir / "s01.dat"
    raw_data, raw_labels = load_deap_dat_file(dat_path)
    raw_data[0, 0, :] = 1.0
    with dat_path.open("wb") as handle:
        pickle.dump({"data": raw_data, "labels": raw_labels}, handle, protocol=2)

    two_subj_ds = cfg.dataset
    two_subj_cfg = cfg
    res = run_deap_pipeline(
        DeapPipelineRequest(
            config=two_subj_cfg,
            raw_dir=raw_dir,
            processed_dir=proc_dir,
            allow_invalid_windows=True,
            skip_cloud=True,
            skip_dvc=True,
        )
    )
    assert res.audit_report.passed is True
    assert res.audit_report.flatline_channel_count >= 1
    assert res.audit_report.invalid_signal_windows >= 1

    strict_report = verify_dataset(
        proc_dir, two_subj_ds, allow_invalid_windows=False, check_dvc=False
    )
    assert strict_report.passed is False

    full_report = verify_dataset(
        proc_dir,
        two_subj_ds.model_copy(update={"expected_subjects": 32}),
        strict_full=True,
        allow_invalid_windows=True,
        check_dvc=False,
    )
    assert full_report.passed is False
    assert any("Subject count 2 != expected 32" in err for err in full_report.errors)


def test_verifier_rejects_out_of_range_trial_idx_and_non_bijective_stimulus(
    tmp_path: Path,
) -> None:
    cfg = _compact_cfg(load_config(ConfigLoadRequest(config_dir=_CONFIG_DIR)))
    assert cfg.dataset is not None
    res = run_deap_pipeline(
        DeapPipelineRequest(
            config=cfg,
            data_dir=tmp_path / "data",
            synthetic=True,
            subjects=2,
            skip_cloud=True,
            skip_dvc=True,
        )
    )
    table = load_manifest_table(res.processed_dir)
    rows = [ManifestRow.model_validate(r) for r in table.to_pylist()]
    corrupted = [
        rows[0].model_copy(update={"trial_idx": 999, "start_sample": 0, "end_sample": 1}),
        rows[1].model_copy(
            update={"window_idx": rows[2].window_idx, "stimulus_id": rows[2].stimulus_id}
        ),
        *rows[2:],
    ]
    write_manifest_table(corrupted, res.processed_dir / "manifest.parquet")

    report = verify_dataset(res.processed_dir, cfg.dataset, check_dvc=False)
    assert report.passed is False
    assert any("trial_idx=999 out of range" in err for err in report.errors)
    assert any("do not match expected" in err for err in report.errors)


def test_pipeline_failed_verification_does_not_overwrite_healthy_processed_dir(
    tmp_path: Path,
) -> None:
    import pickle

    from samav.data.adapters.deap import load_deap_dat_file
    from samav.data.adapters.deap_synthetic import generate_synthetic_deap_raw

    cfg = _compact_cfg(load_config(ConfigLoadRequest(config_dir=_CONFIG_DIR)), expected_subjects=2)
    assert cfg.dataset is not None
    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "processed"
    generate_synthetic_deap_raw(raw_dir, cfg.dataset, num_subjects=2, seed=31)

    ok_res = run_deap_pipeline(
        DeapPipelineRequest(
            config=cfg,
            raw_dir=raw_dir,
            processed_dir=proc_dir,
            skip_cloud=True,
            skip_dvc=True,
        ),
        clock=lambda: "2026-12-15T00:00:00+00:00",
    )
    assert ok_res.audit_report.passed is True
    healthy_manifest_bytes = (proc_dir / "manifest.parquet").read_bytes()

    # Corrupt s01.dat with a flatline and re-run with allow_invalid_windows=False.
    dat_path = raw_dir / "s01.dat"
    raw_data, raw_labels = load_deap_dat_file(dat_path)
    raw_data[0, 0, :] = 0.5
    with dat_path.open("wb") as handle:
        pickle.dump({"data": raw_data, "labels": raw_labels}, handle, protocol=2)

    fail_res = run_deap_pipeline(
        DeapPipelineRequest(
            config=cfg,
            raw_dir=raw_dir,
            processed_dir=proc_dir,
            allow_invalid_windows=False,
            skip_cloud=True,
            skip_dvc=True,
        ),
        clock=lambda: "2026-12-15T01:00:00+00:00",
    )
    assert fail_res.audit_report.passed is False
    assert (proc_dir / "manifest.parquet").read_bytes() == healthy_manifest_bytes
    assert load_audit_report(proc_dir).generated_at_utc == "2026-12-15T00:00:00+00:00"
