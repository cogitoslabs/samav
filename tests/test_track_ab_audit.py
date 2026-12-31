"""Offline end-to-end tests for P1-S05 Track A vs. Track B leakage verification."""

import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Literal

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from samav.audit.pipeline import (
    AuditPipelineRequest,
    run_track_ab_audit_pipeline,
    verify_track_ab_report,
)
from samav.audit.schemas import TrackABReport
from samav.cli.main import app
from samav.config.loader import ConfigLoadRequest, load_config, resolve_default_config_dir
from samav.config.schema import SamavConfig
from samav.data.pipeline import DeapPipelineRequest, run_deap_pipeline
from samav.errors import AuditError
from samav.splits.pipeline import SplitsPipelineRequest, run_splits_pipeline
from samav.tracking.mlflow_client import TrackedRunRecord


class _FakeTrackingBackend:
    """In-memory TrackingBackend double verifying MLflow logging contracts."""

    def __init__(self) -> None:
        self.experiments: dict[str, str] = {}
        self.runs: dict[str, dict[str, object]] = {}
        self.metrics: dict[str, dict[str, float]] = {}
        self.artifacts: list[tuple[str, Path, str | None]] = []

    def get_or_create_experiment(self, experiment_name: str) -> str:
        exp_id = self.experiments.setdefault(experiment_name, f"exp-{len(self.experiments) + 1}")
        return exp_id

    def start_run(
        self,
        experiment_id: str,
        *,
        run_name: str | None,
        tags: Mapping[str, str],
    ) -> str:
        run_id = f"run-{len(self.runs) + 1}"
        self.runs[run_id] = {
            "experiment_id": experiment_id,
            "run_name": run_name,
            "tags": dict(tags),
            "status": "RUNNING",
        }
        self.metrics[run_id] = {}
        return run_id

    def log_params(self, run_id: str, params: Mapping[str, str]) -> None:
        self.runs[run_id]["params"] = dict(params)

    def log_metric(
        self,
        run_id: str,
        key: str,
        value: float,
        *,
        step: int | None = None,
    ) -> None:
        del step
        self.metrics[run_id][key] = value

    def log_artifact(
        self,
        run_id: str,
        local_path: Path,
        *,
        artifact_path: str | None = None,
    ) -> None:
        self.artifacts.append((run_id, local_path, artifact_path))

    def set_terminated(self, run_id: str, status: Literal["FINISHED", "FAILED"]) -> None:
        self.runs[run_id]["status"] = status

    def register_run_model_version(
        self,
        model_name: str,
        run_id: str,
        artifact_subpath: str,
        *,
        tags: Mapping[str, str] | None = None,
        description: str | None = None,
    ) -> str:
        del model_name, run_id, artifact_subpath, tags, description
        return "1"

    def set_registered_model_alias(self, model_name: str, alias: str, version: str) -> None:
        del model_name, alias, version

    def get_run(self, run_id: str) -> TrackedRunRecord:
        meta = self.runs[run_id]
        raw_tags = meta["tags"]
        raw_params = meta.get("params", {})
        return TrackedRunRecord(
            run_id=run_id,
            experiment_id=str(meta["experiment_id"]),
            status=str(meta["status"]),
            tags=dict(raw_tags) if isinstance(raw_tags, dict) else {},
            params=dict(raw_params) if isinstance(raw_params, dict) else {},
            metrics=dict(self.metrics[run_id]),
            artifact_paths=tuple(p for rid, _, p in self.artifacts if rid == run_id and p),
        )


def _build_compact_config(tmp_path: Path) -> tuple[SamavConfig, Path]:
    base_cfg = load_config(ConfigLoadRequest(config_dir=resolve_default_config_dir()))
    assert base_cfg.dataset is not None
    compact_ds = base_cfg.dataset.model_copy(
        update={
            "sample_rate_hz": 8,
            "expected_trials_per_subject": 40,
            "baseline_sec": 1,
            "trial_sec": 4,
            "window_sec": 2,
            "step_sec": 2,
            "expected_samples_per_trial": 40,
        }
    )
    data_dir = tmp_path / "data"
    isolated_cfg = base_cfg.model_copy(
        update={
            "dataset": compact_ds,
            "paths": base_cfg.paths.model_copy(update={"root_dir": tmp_path, "data_dir": data_dir}),
        }
    )
    return isolated_cfg, data_dir


def _prepare_synthetic_data_and_splits(cfg: SamavConfig, data_dir: Path) -> tuple[Path, Path]:
    deap_res = run_deap_pipeline(
        DeapPipelineRequest(
            config=cfg,
            data_dir=data_dir,
            synthetic=True,
            subjects=4,
            skip_cloud=True,
            skip_dvc=True,
        )
    )
    splits_res = run_splits_pipeline(
        SplitsPipelineRequest(
            config=cfg,
            dataset="deap",
            data_dir=data_dir,
            synthetic=True,
            k_folds_override=4,
            skip_cloud=True,
            skip_dvc=True,
        )
    )
    return deap_res.processed_dir, splits_res.splits_dir


def test_end_to_end_cli_leakage_audit_and_quarantine(tmp_path: Path) -> None:
    """Verify CLI audit leakage + verify pass, catch Track A leak, and preserve quarantine."""
    cfg, data_dir = _build_compact_config(tmp_path)
    processed_dir, splits_dir = _prepare_synthetic_data_and_splits(cfg, data_dir)
    audits_dir = data_dir / "synthetic" / "audits" / "deap"

    runner = CliRunner()
    dry_res = runner.invoke(
        app,
        [
            "audit",
            "leakage",
            "deap",
            "--synthetic",
            "--processed-dir",
            str(processed_dir),
            "--splits-dir",
            str(splits_dir),
            "--audits-dir",
            str(audits_dir),
            "--skip-cloud",
            "--dry-run",
        ],
    )
    assert dry_res.exit_code == 0, dry_res.output
    assert "DRY RUN" in dry_res.output
    assert not (audits_dir / "track_ab_report.json").exists()

    leak_res = runner.invoke(
        app,
        [
            "audit",
            "leakage",
            "deap",
            "--synthetic",
            "--processed-dir",
            str(processed_dir),
            "--splits-dir",
            str(splits_dir),
            "--audits-dir",
            str(audits_dir),
            "--skip-cloud",
        ],
    )
    assert leak_res.exit_code == 0, leak_res.output
    assert "CAUGHT LEAK" in leak_res.output

    report_path = audits_dir / "track_ab_report.json"
    assert report_path.is_file()
    report = TrackABReport.model_validate_json(report_path.read_text(encoding="utf-8"))
    assert report.passed is True
    assert report.track_a_gate_caught_leak is True
    assert report.track_b_gate_passed is True
    assert report.leakage_inflation_detected is True
    assert report.delta_accuracy_valence > 0.05
    assert report.n_features == 68

    # Hard quarantine: zero Track A files written inside splits_dir.
    split_files = {p.name for p in splits_dir.iterdir()}
    assert not any("track_a" in name.lower() or "leaky" in name.lower() for name in split_files)

    verify_res = runner.invoke(
        app,
        [
            "audit",
            "verify",
            "deap",
            "--synthetic",
            "--splits-dir",
            str(splits_dir),
            "--audits-dir",
            str(audits_dir),
            "--format",
            "json",
        ],
    )
    assert verify_res.exit_code == 0, verify_res.output
    parsed_verify = json.loads(verify_res.output)
    assert parsed_verify["passed"] is True


def test_determinism_and_audit_column_invariance(tmp_path: Path) -> None:
    """Verify identical runs produce identical metrics and audit_* columns do not affect probe."""
    cfg, data_dir = _build_compact_config(tmp_path)
    processed_dir, _ = _prepare_synthetic_data_and_splits(cfg, data_dir)

    res1 = run_track_ab_audit_pipeline(
        AuditPipelineRequest(
            config=cfg,
            dataset="deap",
            data_dir=data_dir,
            synthetic=True,
            skip_cloud=True,
        ),
        clock=lambda: "2026-12-16T00:00:00Z",
    )
    assert res1.report is not None

    # Mutate an audit_* column in manifest.parquet; probe must remain identical.
    manifest_path = processed_dir / "manifest.parquet"
    table = pq.read_table(manifest_path)
    audit_col = table.column("audit_is_concordant").to_pylist()
    flipped = [not bool(v) for v in audit_col]
    mutated = table.set_column(
        table.schema.get_field_index("audit_is_concordant"),
        "audit_is_concordant",
        pa.array(flipped, type=pa.bool_()),
    )
    pq.write_table(mutated, manifest_path)

    res2 = run_track_ab_audit_pipeline(
        AuditPipelineRequest(
            config=cfg,
            dataset="deap",
            data_dir=data_dir,
            synthetic=True,
            skip_cloud=True,
        ),
        clock=lambda: "2026-12-16T00:00:00Z",
    )
    assert res2.report is not None
    assert res2.report.valence == res1.report.valence
    assert res2.report.arousal == res1.report.arousal
    assert res2.report.delta_accuracy_valence == res1.report.delta_accuracy_valence
    assert res2.report.delta_accuracy_arousal == res1.report.delta_accuracy_arousal


def test_negative_tampering_oversize_and_symlink_guards(tmp_path: Path) -> None:
    """Verify tampered deltas, tampered split parquet, oversize JSON, and symlink .npz fail."""
    cfg, data_dir = _build_compact_config(tmp_path)
    processed_dir, splits_dir = _prepare_synthetic_data_and_splits(cfg, data_dir)
    res = run_track_ab_audit_pipeline(
        AuditPipelineRequest(
            config=cfg,
            dataset="deap",
            data_dir=data_dir,
            synthetic=True,
            skip_cloud=True,
        )
    )
    assert res.report is not None

    # 1. Tampered delta rejected by Pydantic validator.
    tampered_dict = json.loads(res.report_path.read_text(encoding="utf-8"))
    tampered_dict["delta_accuracy_valence"] = 0.99
    with pytest.raises(ValidationError):
        TrackABReport.model_validate(tampered_dict)

    # 2. Tampered report JSON on disk fails verify_track_ab_report cleanly (no crash).
    orig_json = res.report_path.read_text(encoding="utf-8")
    res.report_path.write_text(json.dumps(tampered_dict), encoding="utf-8")
    tampered_verify = verify_track_ab_report(
        config=cfg,
        dataset="deap",
        data_dir=data_dir,
        synthetic=True,
    )
    assert tampered_verify.passed is False
    assert tampered_verify.report is None
    res.report_path.write_text(orig_json, encoding="utf-8")

    # 3. Oversize report JSON rejected.
    assert cfg.audit is not None
    small_cfg = cfg.model_copy(
        update={"audit": cfg.audit.model_copy(update={"max_report_json_bytes": 1024})}
    )
    oversize_verify = verify_track_ab_report(
        config=small_cfg,
        dataset="deap",
        data_dir=data_dir,
        synthetic=True,
    )
    assert oversize_verify.passed is False
    assert any("exceeds max_report_json_bytes" in e for e in oversize_verify.errors)

    # 4. Tampered bi_disjoint.parquet fails SHA-256 verification.
    bi_path = splits_dir / "bi_disjoint.parquet"
    bi_table = pq.read_table(bi_path)
    pq.write_table(bi_table.slice(0, bi_table.num_rows - 1), bi_path)
    sha_verify = verify_track_ab_report(
        config=cfg,
        dataset="deap",
        data_dir=data_dir,
        synthetic=True,
    )
    assert sha_verify.passed is False
    assert any("SHA-256 mismatch" in e for e in sha_verify.errors)

    # 5. Symlink .npz rejected during probe extraction.
    npz_path = processed_dir / "signals" / "s01.npz"
    real_npz = processed_dir / "signals" / "s01_real.npz"
    npz_path.replace(real_npz)
    try:
        os.symlink(real_npz, npz_path)
    except OSError:
        real_npz.replace(npz_path)
        pytest.skip("Symlink creation requires elevated privileges on this Windows host")
    with pytest.raises(AuditError, match="symlink"):
        run_track_ab_audit_pipeline(
            AuditPipelineRequest(
                config=cfg,
                dataset="deap",
                data_dir=data_dir,
                synthetic=True,
                skip_cloud=True,
            )
        )


def test_mlflow_logging_contract_with_mock_backend(tmp_path: Path) -> None:
    """Verify MLflow experiment override, tags, all 16 metrics, and artifact upload."""
    cfg, data_dir = _build_compact_config(tmp_path)
    processed_dir, splits_dir = _prepare_synthetic_data_and_splits(cfg, data_dir)
    audits_dir = data_dir / "audits" / "deap"
    backend = _FakeTrackingBackend()

    res = run_track_ab_audit_pipeline(
        AuditPipelineRequest(
            config=cfg,
            dataset="deap",
            processed_dir=processed_dir,
            splits_dir=splits_dir,
            audits_dir=audits_dir,
            synthetic=False,
            skip_cloud=False,
        ),
        tracking_backend=backend,
    )
    assert res.mlflow_run_id is not None
    assert "samav-leakage-audit" in backend.experiments

    run_meta = backend.runs[res.mlflow_run_id]
    assert run_meta["run_name"] == "audit-track-ab-deap"
    tags = run_meta["tags"]
    assert isinstance(tags, dict)
    assert tags["story_id"] == "P1-S05"
    assert tags["dataset"] == "deap"
    assert tags["passed"] == "true"
    assert "bi_disjoint_split_sha256" in tags
    assert "manifest_sha256" in tags

    expected_metrics = {
        "track_a_valence_accuracy",
        "track_a_valence_macro_f1",
        "track_a_valence_auroc",
        "track_b_valence_accuracy",
        "track_b_valence_macro_f1",
        "track_b_valence_auroc",
        "track_a_arousal_accuracy",
        "track_a_arousal_macro_f1",
        "track_a_arousal_auroc",
        "track_b_arousal_accuracy",
        "track_b_arousal_macro_f1",
        "track_b_arousal_auroc",
        "delta_accuracy_valence",
        "delta_auroc_valence",
        "delta_accuracy_arousal",
        "delta_auroc_arousal",
    }
    assert set(backend.metrics[res.mlflow_run_id].keys()) == expected_metrics
    assert any(
        run_id == res.mlflow_run_id and path.name == "track_ab_report.json" and art_dir == "audit"
        for run_id, path, art_dir in backend.artifacts
    )
