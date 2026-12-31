"""Offline tests for deterministic split generation, audit isolation, CLI, and MLflow."""

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Literal

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from typer.testing import CliRunner

from samav.cli.main import app
from samav.config.loader import ConfigLoadRequest, load_config, resolve_default_config_dir
from samav.config.schema import SamavConfig
from samav.data.pipeline import DeapPipelineRequest, run_deap_pipeline
from samav.data.verifier import MANIFEST_ARROW_SCHEMA
from samav.errors import SplitGenerationError
from samav.splits import (
    SPLIT_ARROW_SCHEMA,
    SplitsPipelineRequest,
    assert_no_leakage,
    compute_split_sha256,
    generate_protocol_split,
    run_splits_pipeline,
)
from samav.tracking.mlflow_client import TrackedRunRecord

runner = CliRunner()


class _FakeTrackingBackend:
    """In-memory TrackingBackend stub for offline split MLflow logging verification."""

    def __init__(self) -> None:
        self.experiments: dict[str, str] = {}
        self.runs: dict[str, dict[str, object]] = {}

    def get_or_create_experiment(self, experiment_name: str) -> str:
        if experiment_name not in self.experiments:
            self.experiments[experiment_name] = str(len(self.experiments) + 1)
        return self.experiments[experiment_name]

    def start_run(
        self,
        experiment_id: str,
        *,
        run_name: str | None,
        tags: Mapping[str, str],
    ) -> str:
        run_id = f"split-run-{len(self.runs) + 1}"
        self.runs[run_id] = {
            "experiment_id": experiment_id,
            "run_name": run_name,
            "tags": dict(tags),
            "params": {},
            "metrics": {},
            "artifacts": [],
            "status": "RUNNING",
        }
        return run_id

    def log_params(self, run_id: str, params: Mapping[str, str]) -> None:
        param_map = self.runs[run_id]["params"]
        if isinstance(param_map, dict):
            param_map.update(params)

    def log_metric(
        self,
        run_id: str,
        key: str,
        value: float,
        *,
        step: int | None = None,
    ) -> None:
        del step
        metric_map = self.runs[run_id]["metrics"]
        if isinstance(metric_map, dict):
            metric_map[key] = value

    def log_artifact(
        self,
        run_id: str,
        local_path: Path,
        *,
        artifact_path: str | None = None,
    ) -> None:
        artifacts = self.runs[run_id]["artifacts"]
        if isinstance(artifacts, list):
            rel = f"{artifact_path}/{local_path.name}" if artifact_path else local_path.name
            artifacts.append(rel)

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
        raw = self.runs[run_id]
        tags = raw["tags"] if isinstance(raw["tags"], dict) else {}
        params = raw["params"] if isinstance(raw["params"], dict) else {}
        metrics = raw["metrics"] if isinstance(raw["metrics"], dict) else {}
        artifacts = raw["artifacts"] if isinstance(raw["artifacts"], list) else []
        return TrackedRunRecord(
            run_id=run_id,
            experiment_id=str(raw["experiment_id"]),
            status=str(raw["status"]),
            tags={str(k): str(v) for k, v in tags.items()},
            params={str(k): str(v) for k, v in params.items()},
            metrics={str(k): float(v) for k, v in metrics.items()},
            artifact_paths=tuple(str(item) for item in artifacts),
        )


def _compact_config() -> SamavConfig:
    cfg = load_config(ConfigLoadRequest(config_dir=resolve_default_config_dir()))
    assert cfg.dataset is not None
    compact_ds = cfg.dataset.model_copy(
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
    return cfg.model_copy(update={"dataset": compact_ds})


def _make_manifest_table(
    *,
    num_subjects: int,
    num_stimuli: int,
    windows_per_trial: int = 2,
    audit_flip: bool = False,
) -> pa.Table:
    """Create a schema-exact MANIFEST_ARROW_SCHEMA table without running raw signal synthesis."""
    rows: dict[str, list[object]] = {field.name: [] for field in MANIFEST_ARROW_SCHEMA}
    wid = 0
    for subj_num in range(1, num_subjects + 1):
        subject_id = f"s{subj_num:02d}"
        for trial_idx in range(num_stimuli):
            stim_id = ((trial_idx + subj_num - 1) % num_stimuli) + 1
            val_bin = (subj_num + stim_id) % 2
            aro_bin = (subj_num + stim_id // 2) % 2
            if val_bin == 1 and aro_bin == 1:
                quad = "HAHV"
            elif val_bin == 1 and aro_bin == 0:
                quad = "HALV"
            elif val_bin == 0 and aro_bin == 1:
                quad = "LAHV"
            else:
                quad = "LALV"
            val_raw = 7.0 if val_bin == 1 else 3.0
            aro_raw = 7.0 if aro_bin == 1 else 3.0

            for win_idx in range(windows_per_trial):
                rows["window_id"].append(wid)
                rows["dataset"].append("deap")
                rows["subject_id"].append(subject_id)
                rows["stimulus_id"].append(stim_id)
                rows["trial_idx"].append(trial_idx)
                rows["window_idx"].append(win_idx)
                rows["signal_path"].append(f"signals/{subject_id}.npz")
                rows["start_sample"].append(10 + win_idx * 10)
                rows["end_sample"].append(20 + win_idx * 10)
                rows["baseline_end_sample"].append(8)
                rows["sample_rate_hz"].append(8)
                rows["valence_raw"].append(val_raw)
                rows["arousal_raw"].append(aro_raw)
                rows["dominance_raw"].append(5.0)
                rows["liking_raw"].append(5.0)
                rows["valence_bin"].append(val_bin)
                rows["arousal_bin"].append(aro_bin)
                rows["quadrant"].append(quad)
                rows["is_neutral_valence"].append(False)
                rows["is_neutral_arousal"].append(False)
                rows["is_valid_signal"].append(True)
                rows["audit_consensus_valence"].append(1.0 if audit_flip else 6.0)
                rows["audit_consensus_arousal"].append(1.0 if audit_flip else 6.0)
                rows["audit_consensus_quadrant"].append("LALV" if audit_flip else "HAHV")
                rows["audit_is_concordant"].append(not audit_flip)
                rows["audit_consensus_agreement_ratio"].append(0.1 if audit_flip else 0.9)
                wid += 1

    arrays = [pa.array(rows[field.name], type=field.type) for field in MANIFEST_ARROW_SCHEMA]
    return pa.Table.from_arrays(arrays, schema=MANIFEST_ARROW_SCHEMA)


def test_protocols_full_deap_scale_diagonal_full_grid_and_32_loso() -> None:
    """Verify LOSO (k=32), LSO (k=5), and Bi-Disjoint (diagonal=5, full_grid=25) on 32 subjects."""
    manifest = _make_manifest_table(num_subjects=32, num_stimuli=40, windows_per_trial=2)

    loso_32 = generate_protocol_split(manifest, protocol="loso", num_folds=32, seed=42)
    assert loso_32.schema.equals(SPLIT_ARROW_SCHEMA, check_metadata=False)
    assert loso_32.num_rows == 32 * manifest.num_rows
    loso_summary = assert_no_leakage(manifest, loso_32, "loso")
    assert loso_summary.num_folds == 32
    assert loso_summary.window_leaks == 0
    assert loso_summary.subject_leaks == 0

    lso_5 = generate_protocol_split(manifest, protocol="lso", num_folds=5, seed=42)
    lso_summary = assert_no_leakage(manifest, lso_5, "lso")
    assert lso_summary.num_folds == 5
    assert lso_summary.stimulus_leaks == 0

    bi_diag = generate_protocol_split(
        manifest,
        protocol="bi_disjoint",
        num_folds=5,
        seed=42,
        bi_disjoint_mode="diagonal",
    )
    bi_diag_summary = assert_no_leakage(manifest, bi_diag, "bi_disjoint")
    assert bi_diag_summary.num_folds == 5
    assert all(f.excluded_window_count > 0 for f in bi_diag_summary.folds)

    bi_full = generate_protocol_split(
        manifest,
        protocol="bi_disjoint",
        num_folds=5,
        seed=42,
        bi_disjoint_mode="full_grid",
    )
    assert bi_full.num_rows == 25 * manifest.num_rows
    bi_full_summary = assert_no_leakage(manifest, bi_full, "bi_disjoint")
    assert bi_full_summary.num_folds == 25
    assert bi_full_summary.subject_leaks == 0
    assert bi_full_summary.stimulus_leaks == 0


def test_deterministic_reproducibility_and_audit_column_isolation() -> None:
    """Repeated runs and audit_* column mutations/drops produce identical SHA-256 hashes."""
    manifest_a = _make_manifest_table(num_subjects=8, num_stimuli=10, audit_flip=False)
    manifest_b = _make_manifest_table(num_subjects=8, num_stimuli=10, audit_flip=True)
    non_audit_cols = [c for c in manifest_a.column_names if not c.startswith("audit_")]
    manifest_no_audit = manifest_a.select(non_audit_cols)

    for proto in ("loso", "lso", "bi_disjoint"):
        split_1 = generate_protocol_split(manifest_a, protocol=proto, num_folds=4, seed=42)
        split_2 = generate_protocol_split(manifest_a, protocol=proto, num_folds=4, seed=42)
        split_flipped = generate_protocol_split(manifest_b, protocol=proto, num_folds=4, seed=42)
        split_dropped = generate_protocol_split(
            manifest_no_audit,
            protocol=proto,
            num_folds=4,
            seed=42,
        )

        sha_1 = compute_split_sha256(split_1)
        assert sha_1 == compute_split_sha256(split_2)
        assert sha_1 == compute_split_sha256(split_flipped)
        assert sha_1 == compute_split_sha256(split_dropped)


def test_strict_k_validation_no_silent_clamping() -> None:
    """Generator raises SplitGenerationError when k < 3 or k > N entities."""
    manifest = _make_manifest_table(num_subjects=4, num_stimuli=8)
    with pytest.raises(SplitGenerationError, match=">= 3"):
        generate_protocol_split(manifest, protocol="loso", num_folds=2, seed=42)
    with pytest.raises(SplitGenerationError, match="Cannot partition 4 unique subjects"):
        generate_protocol_split(manifest, protocol="loso", num_folds=5, seed=42)
    with pytest.raises(SplitGenerationError, match="Cannot partition 4 unique subjects"):
        generate_protocol_split(manifest, protocol="bi_disjoint", num_folds=5, seed=42)


def test_pipeline_dry_run_atomic_swap_mlflow_and_determinism(tmp_path: Path) -> None:
    """Verify dry-run, stale file cleanup via atomic swap, determinism, and MLflow logging."""
    cfg = _compact_config()
    data_dir = tmp_path / "data"
    proc_dir = data_dir / "processed" / "deap"
    proc_dir.mkdir(parents=True)
    manifest = _make_manifest_table(num_subjects=8, num_stimuli=40)
    pq.write_table(manifest, proc_dir / "manifest.parquet", compression="zstd")

    # Dry-run writes nothing.
    dry_res = run_splits_pipeline(
        SplitsPipelineRequest(
            config=cfg,
            dataset="deap",
            data_dir=data_dir,
            synthetic=False,
            skip_cloud=True,
            skip_dvc=True,
            dry_run=True,
        ),
        clock=lambda: "2026-12-16T00:00:00+00:00",
    )
    assert dry_res.audit_report.passed is True
    assert not dry_res.splits_dir.exists()

    # Pre-seed a stale leftover parquet that atomic swap must remove.
    dry_res.splits_dir.mkdir(parents=True)
    stale_file = dry_res.splits_dir / "stale_protocol.parquet"
    stale_file.write_bytes(b"stale")

    fake_backend = _FakeTrackingBackend()
    res_1 = run_splits_pipeline(
        SplitsPipelineRequest(
            config=cfg,
            dataset="deap",
            data_dir=data_dir,
            synthetic=False,
            skip_cloud=False,
            skip_dvc=True,
        ),
        tracking_backend=fake_backend,
        clock=lambda: "2026-12-16T00:00:01+00:00",
    )
    assert res_1.audit_report.passed is True
    assert not stale_file.exists()
    assert res_1.mlflow_run_id is not None

    tracked = fake_backend.get_run(res_1.mlflow_run_id)
    assert tracked.status == "FINISHED"
    assert tracked.tags["story_id"] == "P1-S04"
    assert tracked.tags["dataset_name"] == "deap"
    assert tracked.tags["split_sha256_bi_disjoint"] == (
        res_1.audit_report.protocols["bi_disjoint"].split_sha256
    )
    assert "splits/split_audit.json" in tracked.artifact_paths
    assert tracked.metrics["bi_disjoint_total_leaks"] == 0.0

    # Second run produces identical split_sha256 across all protocols.
    res_2 = run_splits_pipeline(
        SplitsPipelineRequest(
            config=cfg,
            dataset="deap",
            data_dir=data_dir,
            synthetic=False,
            skip_cloud=True,
            skip_dvc=True,
        ),
        clock=lambda: "2026-12-16T00:00:02+00:00",
    )
    for proto in ("loso", "lso", "bi_disjoint"):
        assert (
            res_1.audit_report.protocols[proto].split_sha256
            == res_2.audit_report.protocols[proto].split_sha256
        )


def test_cli_splits_generate_and_verify_synthetic_end_to_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CLI `samav splits generate` and `verify` work offline on synthetic 4-subject DEAP."""
    cfg = _compact_config()
    monkeypatch.setattr("samav.cli.main.load_config", lambda _req: cfg)

    data_dir = tmp_path / "data"
    run_deap_pipeline(
        DeapPipelineRequest(
            config=cfg,
            data_dir=data_dir,
            synthetic=True,
            subjects=4,
            skip_cloud=True,
            skip_dvc=True,
        )
    )

    gen_res = runner.invoke(
        app,
        [
            "splits",
            "generate",
            "deap",
            "--synthetic",
            "--k-folds",
            "4",
            "--skip-cloud",
            "--skip-dvc",
            "--data-dir",
            str(data_dir),
        ],
    )
    assert gen_res.exit_code == 0, gen_res.output
    assert "PASS" in gen_res.output

    ver_text = runner.invoke(
        app,
        [
            "splits",
            "verify",
            "deap",
            "--synthetic",
            "--skip-dvc",
            "--data-dir",
            str(data_dir),
        ],
    )
    assert ver_text.exit_code == 0, ver_text.output
    assert "Split Verification Report (deap)" in ver_text.output

    ver_json = runner.invoke(
        app,
        [
            "splits",
            "verify",
            "deap",
            "--synthetic",
            "--skip-dvc",
            "--format",
            "json",
            "--data-dir",
            str(data_dir),
        ],
    )
    assert ver_json.exit_code == 0, ver_json.output
    payload = json.loads(ver_json.output)
    assert payload["passed"] is True
    assert set(payload["protocols"].keys()) == {"loso", "lso", "bi_disjoint"}

    # Default k=5 on 4-subject synthetic manifest must fail loudly with exit code 1.
    too_many_folds = runner.invoke(
        app,
        [
            "splits",
            "generate",
            "deap",
            "--synthetic",
            "--skip-cloud",
            "--skip-dvc",
            "--data-dir",
            str(data_dir),
        ],
    )
    assert too_many_folds.exit_code == 1

    # Missing splits directory fails verify with exit code 1.
    missing_verify = runner.invoke(
        app,
        [
            "splits",
            "verify",
            "mahnob",
            "--synthetic",
            "--skip-dvc",
            "--data-dir",
            str(data_dir),
        ],
    )
    assert missing_verify.exit_code == 1

    bad_ds = runner.invoke(app, ["splits", "verify", "../escape", "--data-dir", str(data_dir)])
    assert bad_ds.exit_code == 1


def test_dataset_agnostic_non_deap_pipeline(tmp_path: Path) -> None:
    """Split pipeline works identically for any canonical manifest dataset (e.g., mahnob)."""
    cfg = _compact_config()
    data_dir = tmp_path / "data"
    proc_dir = data_dir / "processed" / "mahnob"
    proc_dir.mkdir(parents=True)
    manifest = _make_manifest_table(num_subjects=8, num_stimuli=40)
    pq.write_table(manifest, proc_dir / "manifest.parquet", compression="zstd")

    res = run_splits_pipeline(
        SplitsPipelineRequest(
            config=cfg,
            dataset="mahnob",
            data_dir=data_dir,
            synthetic=False,
            skip_cloud=True,
            skip_dvc=True,
        ),
        clock=lambda: "2026-12-16T00:00:00+00:00",
    )
    assert res.splits_dir == data_dir / "splits" / "mahnob"
    assert res.audit_report.passed is True
    assert set(res.audit_report.protocols.keys()) == {"loso", "lso", "bi_disjoint"}


def test_pipeline_validates_manifest_before_dry_run_rejects_symlinks_and_checks_dvc_post_swap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify B-2 (manifest validation in dry_run), B-3 (symlink guards), B-4 (post-swap DVC)."""
    cfg = _compact_config()
    data_dir = tmp_path / "data"
    proc_dir = data_dir / "processed" / "deap"
    proc_dir.mkdir(parents=True)

    # B-2: null subject_id and conflicting (subject_id, trial_idx) fail dry_run cleanly.
    valid_manifest = _make_manifest_table(num_subjects=8, num_stimuli=40)
    null_rows = valid_manifest.to_pylist()
    null_rows[0]["subject_id"] = None
    null_tbl = pa.Table.from_pylist(null_rows)
    pq.write_table(null_tbl, proc_dir / "manifest.parquet", compression="zstd")

    with pytest.raises(SplitGenerationError, match="null values"):
        run_splits_pipeline(
            SplitsPipelineRequest(
                config=cfg,
                dataset="deap",
                data_dir=data_dir,
                skip_cloud=True,
                skip_dvc=True,
                dry_run=True,
            )
        )

    conflict_rows = valid_manifest.to_pylist()
    # Flip stimulus_id on the second window of trial 0 for s01.
    conflict_rows[1]["stimulus_id"] = int(conflict_rows[0]["stimulus_id"]) + 1
    conflict_cols = {
        field.name: pa.array([row[field.name] for row in conflict_rows], type=field.type)
        for field in MANIFEST_ARROW_SCHEMA
    }
    pq.write_table(
        pa.Table.from_arrays(list(conflict_cols.values()), schema=MANIFEST_ARROW_SCHEMA),
        proc_dir / "manifest.parquet",
        compression="zstd",
    )
    with pytest.raises(SplitGenerationError, match="conflicting stimuli"):
        run_splits_pipeline(
            SplitsPipelineRequest(
                config=cfg,
                dataset="deap",
                data_dir=data_dir,
                skip_cloud=True,
                skip_dvc=True,
                dry_run=True,
            )
        )

    # Restore valid manifest for B-3 and B-4 checks.
    pq.write_table(valid_manifest, proc_dir / "manifest.parquet", compression="zstd")

    # B-3: Reject symlinked processed_dir and splits_dir.
    orig_is_symlink = Path.is_symlink
    monkeypatch.setattr(Path, "is_symlink", lambda self: self == proc_dir or orig_is_symlink(self))
    with pytest.raises(SplitGenerationError, match="Refusing symlink processed directory"):
        run_splits_pipeline(
            SplitsPipelineRequest(
                config=cfg,
                dataset="deap",
                data_dir=data_dir,
                skip_cloud=True,
                skip_dvc=True,
            )
        )

    splits_dir = data_dir / "splits" / "deap"
    monkeypatch.setattr(
        Path, "is_symlink", lambda self: self == splits_dir or orig_is_symlink(self)
    )
    with pytest.raises(SplitGenerationError, match="Refusing symlink splits directory"):
        run_splits_pipeline(
            SplitsPipelineRequest(
                config=cfg,
                dataset="deap",
                data_dir=data_dir,
                skip_cloud=True,
                skip_dvc=True,
            )
        )
    monkeypatch.setattr(Path, "is_symlink", orig_is_symlink)

    # B-4: check_dvc_status runs AFTER atomic swap so splits_dir already contains new files.
    observed_files_during_dvc: list[bool] = []

    def _fake_dvc_status(target_dir: Path, *, timeout_seconds: int) -> tuple[str, str | None]:
        del timeout_seconds
        observed_files_during_dvc.append(
            (target_dir / "loso.parquet").is_file() and (target_dir / "split_audit.json").is_file()
        )
        return "synced", None

    monkeypatch.setattr("samav.splits.pipeline.check_dvc_status", _fake_dvc_status)
    res = run_splits_pipeline(
        SplitsPipelineRequest(
            config=cfg,
            dataset="deap",
            data_dir=data_dir,
            skip_cloud=True,
            skip_dvc=False,
        ),
        clock=lambda: "2026-12-16T00:00:00+00:00",
    )
    assert observed_files_during_dvc == [True]
    assert res.audit_report.dvc_status == "synced"
    persisted = json.loads((res.splits_dir / "split_audit.json").read_text(encoding="utf-8"))
    assert persisted["dvc_status"] == "synced"
