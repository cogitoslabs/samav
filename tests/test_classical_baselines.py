"""Offline tests for P1-S06 leak-free classical baselines, CLI, tamper checks, and MLflow."""

import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Literal

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from typer.testing import CliRunner

from samav.baselines.pipeline import (
    BaselinesPipelineRequest,
    resolve_baselines_roots,
    run_baselines_pipeline,
)
from samav.baselines.schemas import OOF_COLUMNS
from samav.baselines.verifier import BASELINE_SUMMARY_FILENAME, OOF_FILENAME
from samav.cli.main import app
from samav.config.loader import ConfigLoadRequest, load_config, resolve_default_config_dir
from samav.tracking.mlflow_client import MAX_RUN_PARAMS, TrackedRunRecord, _flatten_mapping

pytest.importorskip("lightgbm")
pytest.importorskip("mne")
pytest.importorskip("neurokit2")
pytest.importorskip("pyriemann")


class _FakeTrackingBackend:
    """In-memory TrackingBackend double verifying parent/child MLflow runs."""

    def __init__(self) -> None:
        self.experiments: dict[str, str] = {}
        self.runs: dict[str, dict[str, object]] = {}
        self.metrics: dict[str, dict[str, float]] = {}
        self.artifacts: list[tuple[str, Path, str | None]] = []

    def get_or_create_experiment(self, experiment_name: str) -> str:
        return self.experiments.setdefault(experiment_name, f"exp-{len(self.experiments) + 1}")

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
        raw_tags = meta.get("tags")
        raw_params = meta.get("params")
        tags = dict(raw_tags) if isinstance(raw_tags, dict) else {}
        params = dict(raw_params) if isinstance(raw_params, dict) else {}
        return TrackedRunRecord(
            run_id=run_id,
            experiment_id=str(meta["experiment_id"]),
            status=str(meta["status"]),
            tags=tags,
            params=params,
            metrics=dict(self.metrics[run_id]),
            artifact_paths=(),
        )


def test_config_param_budget_within_mlflow_limit() -> None:
    """Verify full SamavConfig with BaselinesConfig flattens to <= MAX_RUN_PARAMS (128)."""
    cfg = load_config(ConfigLoadRequest(config_dir=resolve_default_config_dir()))
    flat = _flatten_mapping(cfg.model_dump(mode="json"))
    assert len(flat) <= MAX_RUN_PARAMS


def test_cli_baselines_run_verify_and_tamper_detection(
    synthetic_deap_classical_env: Path,
) -> None:
    """End-to-end offline CLI run/verify on 4-subject synthetic DEAP + tamper rejection."""
    data_dir = synthetic_deap_classical_env
    baselines_root = data_dir / "synthetic" / "baselines"
    if baselines_root.exists():
        shutil.rmtree(baselines_root)
    runner = CliRunner()

    try:
        run_res = runner.invoke(
            app,
            [
                "baselines",
                "run",
                "deap",
                "--synthetic",
                "--data-dir",
                data_dir.as_posix(),
                "-o",
                "baselines.lgbm_n_estimators=15",
                "--skip-cloud",
                "--skip-dvc",
            ],
        )
        assert run_res.exit_code == 0, run_res.output
        assert "R1.1 Classical Baselines Leaderboard" in run_res.output

        verify_res = runner.invoke(
            app,
            [
                "baselines",
                "verify",
                "deap",
                "--synthetic",
                "--data-dir",
                data_dir.as_posix(),
                "--skip-dvc",
                "--format",
                "json",
            ],
        )
        assert verify_res.exit_code == 0, verify_res.output
        assert '"passed": true' in verify_res.output
        assert '"entry_count": 27' in verify_res.output

        # Verify exact oof_predictions.parquet schema for P1-S12
        oof_path = data_dir / "synthetic" / "baselines" / "deap" / OOF_FILENAME
        oof_table = pq.read_table(oof_path)
        assert tuple(oof_table.column_names) == OOF_COLUMNS
        for col in OOF_COLUMNS:
            assert oof_table.column(col).null_count == 0

        # Tamper summary JSON -> verify must fail with exit code 1
        summary_path = data_dir / "synthetic" / "baselines" / "deap" / BASELINE_SUMMARY_FILENAME
        summary_path.write_text(
            summary_path.read_text(encoding="utf-8").replace('"passed": true', '"passed": false'),
            encoding="utf-8",
        )
        tampered_res = runner.invoke(
            app,
            [
                "baselines",
                "verify",
                "deap",
                "--synthetic",
                "--data-dir",
                data_dir.as_posix(),
                "--skip-dvc",
            ],
        )
        assert tampered_res.exit_code == 1
    finally:
        if baselines_root.exists():
            shutil.rmtree(baselines_root)


def test_leakage_gate_blocks_tampered_split(synthetic_deap_classical_env: Path) -> None:
    """Confirm assert_no_leakage runs before training and blocks tampered splits."""
    data_dir = synthetic_deap_classical_env
    loso_path = data_dir / "synthetic" / "splits" / "deap" / "loso.parquet"
    original_bytes = loso_path.read_bytes()
    try:
        tbl = pq.read_table(loso_path)
        # Corrupt role column so split fails assert_no_leakage
        corrupted = tbl.set_column(
            tbl.column_names.index("role"),
            "role",
            pa.array(["train"] * tbl.num_rows, type=pa.string()),
        )
        pq.write_table(corrupted, loso_path)

        runner = CliRunner()
        res = runner.invoke(
            app,
            [
                "baselines",
                "run",
                "deap",
                "--synthetic",
                "--data-dir",
                data_dir.as_posix(),
                "--skip-cloud",
                "--skip-dvc",
            ],
        )
        assert res.exit_code == 1
    finally:
        loso_path.write_bytes(original_bytes)


def test_mlflow_parent_and_27_child_runs(
    synthetic_deap_classical_env: Path,
    tmp_path: Path,
) -> None:
    """Verify 1 parent run + 27 nested child runs via _FakeTrackingBackend."""
    data_dir = synthetic_deap_classical_env
    cfg = load_config(
        ConfigLoadRequest(
            config_dir=resolve_default_config_dir(),
            overrides=(
                f"paths.data_dir={data_dir.as_posix()}",
                "baselines.lgbm_n_estimators=10",
            ),
        )
    )
    proc, splits, feats, _ = resolve_baselines_roots(cfg, dataset="deap", synthetic=True)
    backend = _FakeTrackingBackend()

    # Run with synthetic=False pointing at isolated dirs to exercise MLflow logging
    res = run_baselines_pipeline(
        BaselinesPipelineRequest(
            config=cfg,
            dataset="deap",
            synthetic=False,
            processed_dir=proc,
            splits_dir=splits,
            features_dir=feats,
            baselines_dir=tmp_path / "baselines",
            skip_cloud=False,
            skip_dvc=True,
        ),
        tracking_backend=backend,
    )
    assert res.mlflow_parent_run_id is not None
    assert len(backend.runs) == 28

    parent_id = res.mlflow_parent_run_id
    parent_run = backend.runs[parent_id]
    assert parent_run["run_name"] == "r1.1-classical-baselines"
    assert parent_run["status"] == "FINISHED"

    child_runs = [r for rid, r in backend.runs.items() if rid != parent_id]
    assert len(child_runs) == 27
    for child in child_runs:
        tags = child["tags"]
        assert isinstance(tags, dict)
        assert tags.get("mlflow.parentRunId") == parent_id
        assert "split_sha256" in tags
        assert child["status"] == "FINISHED"
