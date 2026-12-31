"""Offline tests for DENS onboarding, security guards, OpenNeuro fetch, S3 sync & provenance."""

import hashlib
import io
import json
import urllib.request
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import boto3
import pytest
from moto import mock_aws

from samav.cloud.aws_adapter import AwsObjectStorageAdapter
from samav.cloud.ports import S3ObjectDownloadRequest, S3ObjectUploadRequest
from samav.config.loader import ConfigLoadRequest, load_config, resolve_default_config_dir
from samav.config.schema import DatasetConfig, SamavConfig
from samav.data.adapters import dens as dens_mod
from samav.data.adapters.dens import (
    OPENNEURO_GRAPHQL_URL,
    DensAdapter,
    _validate_set_datfile_reference,
    fetch_openneuro_snapshot,
    parse_dens_subject_trials,
)
from samav.data.adapters.dens_synthetic import generate_synthetic_dens_raw
from samav.data.pipeline import DensPipelineRequest, run_dens_pipeline
from samav.data.schemas import DroppedTrialRecord, ProvenanceManifest
from samav.errors import DataIngestionError
from samav.tracking.mlflow_client import MAX_RUN_PARAMS, TrackedRunRecord, _flatten_mapping
from samav.utils.provenance import hash_config


def _load_dens_config() -> tuple[SamavConfig, DatasetConfig]:
    cfg = load_config(
        ConfigLoadRequest(
            config_dir=resolve_default_config_dir(),
            overrides=("dataset=dens",),
        )
    )
    assert cfg.dataset is not None
    return cfg, cfg.dataset


def _load_deap_config() -> tuple[SamavConfig, DatasetConfig]:
    cfg = load_config(
        ConfigLoadRequest(
            config_dir=resolve_default_config_dir(),
            overrides=("dataset=deap",),
        )
    )
    assert cfg.dataset is not None
    return cfg, cfg.dataset


class _FakeHttpResponse(io.BytesIO):
    def __enter__(self) -> "_FakeHttpResponse":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


class _FakeOpener(urllib.request.OpenerDirector):
    def __init__(self, handler: Any) -> None:
        self._handler = handler
        self.requests: list[urllib.request.Request] = []

    def open(self, fullurl: Any, data: Any = None, timeout: Any = None) -> Any:
        _ = (data, timeout)
        if isinstance(fullurl, urllib.request.Request):
            req = fullurl
        else:
            req = urllib.request.Request(str(fullurl))  # noqa: S310
        self.requests.append(req)
        return self._handler(req)


def test_excluded_and_unrated_subjects_and_mixed_case_discovery(tmp_path: Path) -> None:
    """Exclude configured sub-mit074 & missing-beh folders while tracking provenance."""
    _, dens_cfg = _load_dens_config()
    raw_dir = tmp_path / "raw_dens"
    generate_synthetic_dens_raw(raw_dir, dens_cfg, num_subjects=4, seed=42)

    # Configured excluded subject (sub-mit074) without beh/.
    excl_dir = raw_dir / "sub-mit074" / "eeg"
    excl_dir.mkdir(parents=True)
    (excl_dir / "sub-mit074_task-emotion_events.tsv").write_text("onset\n0\n", encoding="utf-8")

    # Unconfigured subject missing beh/.
    unrated_dir = raw_dir / "sub-unrated99" / "eeg"
    unrated_dir.mkdir(parents=True)
    (unrated_dir / "sub-unrated99_task-emotion_events.tsv").write_text(
        "onset\n0\n", encoding="utf-8"
    )

    # Rename one retained subject's beh file to lowercase to verify case-insensitive lookup.
    beh_file = raw_dir / "sub-syn001" / "beh" / "sub-syn001_task-Emotion_beh.tsv"
    beh_file.rename(beh_file.with_name("sub-syn001_task-emotion_beh.tsv"))

    adapter = DensAdapter(raw_dir=raw_dir, dataset_cfg=dens_cfg, source_type="synthetic")
    manifest = adapter.onboard(source_path=raw_dir, s3_uri=None, dry_run=False)

    assert manifest.excluded_subjects == {
        "sub-mit074": "configured_exclusion",
        "sub-unrated99": "missing_beh_ratings",
    }
    assert sorted(manifest.subject_id_map.keys()) == ["s01", "s02", "s03", "s04"]
    assert manifest.subject_id_map["s01"] == "sub-syn001"
    assert manifest.cardiac_source == "chest_ecg"
    assert manifest.license == "CC0-1.0_ODbL-1.0"
    assert manifest.snapshot_tag == "1.0.6"
    assert manifest.channel_map["E129"] == "Cz"
    assert manifest.channel_map["ECG"] == "ECG"


def test_events_stem_alignment_drops_unrated_and_truncated_trials(tmp_path: Path) -> None:
    """Drop missing_beh_rating, duplicate_stimulus, and truncated_trial records."""
    _, dens_cfg = _load_dens_config()
    raw_sr = dens_cfg.raw_sample_rate_hz or 250
    total_samples = 21_000 + 11 * 16_000

    beh_path = tmp_path / "sub-test_task-Emotion_beh.tsv"
    beh_lines = ["stimuliName\tvalence\tarousal\tdominance\tliking"]
    for i in range(1, 10):
        beh_lines.append(f"{i}.mp4\t6.0\t5.5\t5.0\t3.5")
    beh_path.write_text("\n".join(beh_lines) + "\n", encoding="utf-8")

    events_path = tmp_path / "sub-test_task-emotion_events.tsv"
    ev_lines = [
        "onset\tduration\ttrial_type\tlabel",
        "500\t0\tbase\tbase",
        f"{500 + 80 * raw_sr}\t0\tbend\tbend",
    ]
    onset = 21_000
    for i in range(1, 10):
        ev_lines.append(f"{onset}\t0\tstm\t{i}_Click")
        onset += 16_000
    # Unrated stimulus (missing from beh.tsv).
    ev_lines.append(f"{onset}\t0\tstm\t99_Click")
    # Duplicate stimulus.
    ev_lines.append(f"{onset}\t0\tstm\t1_Click")
    # Truncated trial (< 60s remaining).
    ev_lines.append(f"{total_samples - 5000}\t0\tstm\t10_Click")
    beh_lines.append("10.mp4\t5.0\t5.0\t5.0\t3.0")
    beh_path.write_text("\n".join(beh_lines) + "\n", encoding="utf-8")
    events_path.write_text("\n".join(ev_lines) + "\n", encoding="utf-8")

    aligned = parse_dens_subject_trials(
        bids_subject_id="sub-test",
        events_path=events_path,
        beh_path=beh_path,
        total_samples=total_samples,
        dataset_cfg=dens_cfg,
    )
    assert len(aligned.trials) == 9
    reasons = [d.reason for d in aligned.dropped_trials]
    assert reasons == ["missing_beh_rating", "duplicate_stimulus", "truncated_trial"]


def test_events_onset_seconds_mistake_rejected(tmp_path: Path) -> None:
    """Out-of-bounds event onset fails fast."""
    _, dens_cfg = _load_dens_config()
    beh_path = tmp_path / "beh.tsv"
    beh_path.write_text("stimuliName\tvalence\tarousal\tdominance\tliking\n1.mp4\t5\t5\t5\t3\n")
    events_path = tmp_path / "events.tsv"
    events_path.write_text(
        "onset\tduration\ttrial_type\tlabel\n0\t0\tbase\tbase\n25000\t0\tbend\tbend\n"
    )
    with pytest.raises(DataIngestionError, match="out of recording bounds"):
        parse_dens_subject_trials(
            bids_subject_id="sub-x",
            events_path=events_path,
            beh_path=beh_path,
            total_samples=22_000,
            dataset_cfg=dens_cfg,
        )


def test_datfile_traversal_and_symlink_rejected(tmp_path: Path) -> None:
    """Reject traversal, separators, and symlinks in EEGLAB .set datfile references."""
    set_path = tmp_path / "sub-01_task-Emotion_eeg.set"
    set_path.write_text("{}", encoding="utf-8")
    for bad in ("../secret.fdt", "sub/file.fdt", "a\\b.fdt", ""):
        with pytest.raises(DataIngestionError, match="Unsafe EEGLAB datfile"):
            _validate_set_datfile_reference(set_path, bad, max_file_bytes=1024)

    real_fdt = tmp_path / "real.fdt"
    real_fdt.write_bytes(b"\x00" * 16)
    link_fdt = tmp_path / "link.fdt"
    try:
        link_fdt.symlink_to(real_fdt)
    except OSError:
        pytest.skip("Symlink creation requires elevated privileges on this Windows host")
    with pytest.raises(DataIngestionError, match="symlink"):
        _validate_set_datfile_reference(set_path, "link.fdt", max_file_bytes=1024)


def test_openneuro_fetch_mocked_and_host_allowlist(tmp_path: Path) -> None:
    """Fetch pinned snapshot through mocked OpenerDirector and reject disallowed hosts."""
    _, dens_cfg = _load_dens_config()
    file_bytes = b'{"Name":"DENS"}\n'

    def _ok_handler(req: urllib.request.Request) -> _FakeHttpResponse:
        if req.full_url == OPENNEURO_GRAPHQL_URL:
            return _FakeHttpResponse(
                json.dumps(
                    {
                        "data": {
                            "snapshot": {
                                "files": [
                                    {
                                        "id": "abc",
                                        "filename": "dataset_description.json",
                                        "size": len(file_bytes),
                                        "directory": False,
                                        "urls": [
                                            "https://s3.amazonaws.com/openneuro.org/ds003751/dd.json"
                                        ],
                                    },
                                    {
                                        "id": "excl",
                                        "filename": "sub-mit074",
                                        "size": 0,
                                        "directory": True,
                                        "urls": [],
                                    },
                                ]
                            }
                        }
                    }
                ).encode("utf-8")
            )
        return _FakeHttpResponse(file_bytes)

    opener = _FakeOpener(_ok_handler)
    dest = tmp_path / "openneuro_raw"
    hashes = fetch_openneuro_snapshot(dest, dens_cfg, opener=opener)
    assert list(hashes.keys()) == ["dataset_description.json"]
    assert hashes["dataset_description.json"] == hashlib.sha256(file_bytes).hexdigest()
    assert len(opener.requests) == 2

    # Re-run skips already downloaded file with matching size.
    opener2 = _FakeOpener(_ok_handler)
    fetch_openneuro_snapshot(dest, dens_cfg, opener=opener2)
    assert len(opener2.requests) == 1

    # Disallowed host rejected before download.
    def _bad_host_handler(_req: urllib.request.Request) -> _FakeHttpResponse:
        return _FakeHttpResponse(
            json.dumps(
                {
                    "data": {
                        "snapshot": {
                            "files": [
                                {
                                    "id": "bad",
                                    "filename": "dataset_description.json",
                                    "size": 4,
                                    "directory": False,
                                    "urls": ["https://evil.example.com/dd.json"],
                                }
                            ]
                        }
                    }
                }
            ).encode("utf-8")
        )

    with pytest.raises(DataIngestionError, match="not in allowed_download_hosts"):
        fetch_openneuro_snapshot(tmp_path / "bad", dens_cfg, opener=_FakeOpener(_bad_host_handler))


def test_dry_run_plan_does_not_mutate_processed_dir(tmp_path: Path) -> None:
    """Dry-run returns DensDryRunPlan with audit_report=None and leaves processed_dir empty."""
    samav_cfg, _ = _load_dens_config()
    proc_dir = tmp_path / "processed"
    raw_dir = tmp_path / "raw"
    result = run_dens_pipeline(
        DensPipelineRequest(
            config=samav_cfg,
            raw_dir=raw_dir,
            processed_dir=proc_dir,
            synthetic=True,
            subjects=4,
            skip_cloud=True,
            skip_dvc=True,
            dry_run=True,
        )
    )
    assert result.audit_report is None
    assert result.dry_run_plan is not None
    assert result.dry_run_plan.expected_subjects == 4
    assert result.dry_run_plan.expected_total_trials == 42
    assert result.dry_run_plan.expected_windows == 168
    assert result.dry_run_plan.apply_eeg_car is True
    assert not (proc_dir / "manifest.parquet").exists()
    assert not (proc_dir / "audit_report.json").exists()


@mock_aws
def test_dens_moto_sse_kms_idempotent_s3_sync(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify idempotent SSE-KMS upload of raw DENS BIDS files + provenance.json."""
    region = "us-east-1"
    bucket = "samav-raw-dens-test"
    monkeypatch.setenv("AWS_DEFAULT_REGION", region)
    s3 = boto3.client("s3", region_name=region)
    s3.create_bucket(Bucket=bucket)
    kms = boto3.client("kms", region_name=region)
    key_arn = kms.create_key(Description="test")["KeyMetadata"]["Arn"]

    _, dens_cfg = _load_dens_config()
    raw_dir = tmp_path / "raw_dens"
    generate_synthetic_dens_raw(raw_dir, dens_cfg, num_subjects=4, seed=42)

    adapter_spy = _SpyStorageAdapter(AwsObjectStorageAdapter())
    adapter = DensAdapter(
        raw_dir=raw_dir,
        dataset_cfg=dens_cfg,
        source_type="synthetic",
        storage_port=adapter_spy,
        kms_key_arn=key_arn,
        aws_region=region,
        clock=lambda: "2026-12-30T00:00:00+00:00",
    )
    s3_uri = f"s3://{bucket}/dens/raw/1.0.6"
    manifest = adapter.onboard(source_path=raw_dir, s3_uri=s3_uri, dry_run=False)
    listed = s3.list_objects_v2(Bucket=bucket, Prefix="dens/raw/1.0.6/")
    uploaded_keys = {obj["Key"] for obj in listed.get("Contents", [])}
    assert "dens/raw/1.0.6/provenance.json" in uploaded_keys
    assert len(uploaded_keys) == len(manifest.files) + 1
    assert adapter_spy.upload_count == len(manifest.files) + 1

    # Confirm SSE-KMS encryption and idempotent re-run skips all uploads.
    head = s3.head_object(Bucket=bucket, Key="dens/raw/1.0.6/provenance.json")
    assert head["ServerSideEncryption"] == "aws:kms"
    manifest_re = adapter.onboard(source_path=raw_dir, s3_uri=s3_uri, dry_run=False)
    assert manifest_re == manifest
    assert adapter_spy.upload_count == len(manifest.files) + 1


class _SpyStorageAdapter:
    def __init__(self, inner: AwsObjectStorageAdapter) -> None:
        self._inner = inner
        self.upload_count = 0

    def head_object_sha256(self, bucket: str, key: str, *, region: str) -> str | None:
        return self._inner.head_object_sha256(bucket, key, region=region)

    def upload_object_kms(self, request: S3ObjectUploadRequest) -> str:
        self.upload_count += 1
        return self._inner.upload_object_kms(request)

    def download_object(self, request: S3ObjectDownloadRequest) -> Path:
        return self._inner.download_object(request)


class _FakeTrackingBackend:
    def __init__(self) -> None:
        self.tags: dict[str, str] = {}
        self.params: dict[str, str] = {}
        self.metrics: dict[str, float] = {}
        self.artifacts: list[tuple[Path, str | None]] = []

    def get_or_create_experiment(self, experiment_name: str) -> str:
        _ = experiment_name
        return "exp-1"

    def start_run(
        self,
        experiment_id: str,
        *,
        run_name: str | None,
        tags: Mapping[str, str],
    ) -> str:
        _ = (experiment_id, run_name)
        self.tags = dict(tags)
        return "run-dens-1"

    def log_params(self, run_id: str, params: Mapping[str, str]) -> None:
        _ = run_id
        self.params.update(params)

    def log_metric(self, run_id: str, key: str, value: float, *, step: int | None = None) -> None:
        _ = (run_id, step)
        self.metrics[key] = value

    def log_artifact(
        self, run_id: str, local_path: Path, *, artifact_path: str | None = None
    ) -> None:
        _ = run_id
        self.artifacts.append((local_path, artifact_path))

    def set_terminated(self, run_id: str, status: Literal["FINISHED", "FAILED"]) -> None:
        _ = (run_id, status)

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
        _ = (model_name, alias, version)

    def get_run(self, run_id: str) -> TrackedRunRecord:
        return TrackedRunRecord(
            run_id=run_id,
            experiment_id="exp-1",
            status="FINISHED",
            tags=dict(self.tags),
            params=dict(self.params),
            metrics=dict(self.metrics),
            artifact_paths=tuple(p.name for p, _ in self.artifacts),
        )


def test_openneuro_fetch_caps_enforced(tmp_path: Path) -> None:
    """Enforce max_raw_file_bytes, max_raw_total_bytes, and max_raw_files during fetch."""
    _, dens_cfg = _load_dens_config()

    def _make_manifest_opener(files: list[dict[str, Any]]) -> _FakeOpener:
        def _handler(req: urllib.request.Request) -> _FakeHttpResponse:
            if req.full_url == OPENNEURO_GRAPHQL_URL:
                return _FakeHttpResponse(
                    json.dumps({"data": {"snapshot": {"files": files}}}).encode("utf-8")
                )
            return _FakeHttpResponse(b"ok")

        return _FakeOpener(_handler)

    # Exceed max_raw_file_bytes.
    tiny_file_cfg = dens_cfg.model_copy(
        update={"max_raw_file_bytes": 1024, "max_raw_total_bytes": 2048}
    )
    with pytest.raises(DataIngestionError, match="max_raw_file_bytes"):
        fetch_openneuro_snapshot(
            tmp_path / "cap_file",
            tiny_file_cfg,
            opener=_make_manifest_opener(
                [
                    {
                        "id": "1",
                        "filename": "dataset_description.json",
                        "size": 2048,
                        "directory": False,
                        "urls": ["https://s3.amazonaws.com/openneuro.org/ds003751/dd.json"],
                    }
                ]
            ),
        )

    # Exceed max_raw_total_bytes.
    with pytest.raises(DataIngestionError, match="max_raw_total_bytes"):
        fetch_openneuro_snapshot(
            tmp_path / "cap_total",
            tiny_file_cfg,
            opener=_make_manifest_opener(
                [
                    {
                        "id": "1",
                        "filename": "dataset_description.json",
                        "size": 900,
                        "directory": False,
                        "urls": ["https://s3.amazonaws.com/openneuro.org/ds003751/dd.json"],
                    },
                    {
                        "id": "2",
                        "filename": "participants.tsv",
                        "size": 900,
                        "directory": False,
                        "urls": ["https://s3.amazonaws.com/openneuro.org/ds003751/p.tsv"],
                    },
                    {
                        "id": "3",
                        "filename": "README",
                        "size": 900,
                        "directory": False,
                        "urls": ["https://s3.amazonaws.com/openneuro.org/ds003751/README"],
                    },
                ]
            ),
        )

    # Exceed max_raw_files.
    few_files_cfg = dens_cfg.model_copy(update={"max_raw_files": 1})
    with pytest.raises(DataIngestionError, match="max_raw_files"):
        fetch_openneuro_snapshot(
            tmp_path / "cap_count",
            few_files_cfg,
            opener=_make_manifest_opener(
                [
                    {
                        "id": "1",
                        "filename": "dataset_description.json",
                        "size": 10,
                        "directory": False,
                        "urls": ["https://s3.amazonaws.com/openneuro.org/ds003751/dd.json"],
                    },
                    {
                        "id": "2",
                        "filename": "participants.tsv",
                        "size": 10,
                        "directory": False,
                        "urls": ["https://s3.amazonaws.com/openneuro.org/ds003751/p.tsv"],
                    },
                ]
            ),
        )


def test_resampled_128hz_boundary_drops_truncated_trial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Drop trial as truncated_trial when 128 Hz resampled slice falls 1 sample short."""
    _, dens_cfg = _load_dens_config()
    raw_dir = tmp_path / "raw_128_edge"
    generate_synthetic_dens_raw(raw_dir, dens_cfg, num_subjects=4, seed=42)

    # Make subject 1's last trial end right at total_samples (passes 250 Hz check).
    set_path = raw_dir / "sub-syn001" / "eeg" / "sub-syn001_task-Emotion_eeg.set"
    events_path = raw_dir / "sub-syn001" / "eeg" / "sub-syn001_task-emotion_events.tsv"
    header = json.loads(set_path.read_text(encoding="utf-8"))
    raw_sr = dens_cfg.raw_sample_rate_hz or 250
    trial_raw = dens_cfg.trial_sec * raw_sr
    total_samples = int(header["pnts"])

    lines = events_path.read_text(encoding="utf-8").splitlines()
    stm_indices = [i for i, ln in enumerate(lines) if "\tstm\t" in ln]
    last_idx = stm_indices[-1]
    parts = lines[last_idx].split("\t")
    parts[0] = str(total_samples - trial_raw)
    lines[last_idx] = "\t".join(parts)
    events_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Simulate resampling returning 1 sample fewer than expected, clipping the final trial.
    orig_fn = dens_mod._condition_and_resample_synthetic

    def _short_resample(signals: Any, *, raw_sr: int, out_sr: int) -> Any:
        out = orig_fn(signals, raw_sr=raw_sr, out_sr=out_sr)
        return out[:, :-1]

    monkeypatch.setattr(dens_mod, "_condition_and_resample_synthetic", _short_resample)
    adapter = DensAdapter(raw_dir=raw_dir, dataset_cfg=dens_cfg, source_type="synthetic")
    adapter.onboard(source_path=raw_dir, s3_uri=None, dry_run=False)
    rec = adapter.load_subject("s01")
    # Original subject 1 had 10 trials; last trial dropped -> 9 valid (>= min 9).
    assert rec.signals.shape[0] == 9
    assert len(adapter.runtime_dropped_trials) == 1
    assert adapter.runtime_dropped_trials[0].reason == "truncated_trial"
    assert adapter.runtime_dropped_trials[0].bids_subject_id == "sub-syn001"


@mock_aws
def test_pipeline_audit_counts_and_mlflow_provenance_artifact(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify run_dens_pipeline logs excluded counts, tags, density metrics & provenance.json."""
    region = "us-east-1"
    bucket = "samav-raw-dens-mlflow-test"
    monkeypatch.setenv("AWS_DEFAULT_REGION", region)
    s3 = boto3.client("s3", region_name=region)
    s3.create_bucket(Bucket=bucket)
    kms = boto3.client("kms", region_name=region)
    key_arn = kms.create_key(Description="test")["KeyMetadata"]["Arn"]

    samav_cfg, dens_cfg = _load_dens_config()
    raw_dir = tmp_path / "local_bids"
    proc_dir = tmp_path / "processed"
    generate_synthetic_dens_raw(raw_dir, dens_cfg, num_subjects=4, seed=42)

    # Add configured excluded subject (sub-mit074) and unrated subject (missing beh/).
    (raw_dir / "sub-mit074" / "eeg").mkdir(parents=True)
    (raw_dir / "sub-unrated99" / "eeg").mkdir(parents=True)

    # Configure local_bids run matching 4 synthetic subjects (42 total trials, 12 stimuli).
    local_ds_cfg = dens_cfg.model_copy(
        update={
            "expected_subjects": 4,
            "max_synthetic_subjects": 4,
            "expected_total_trials": 42,
            "expected_unique_stimuli": 12,
        }
    )
    local_samav_cfg = samav_cfg.model_copy(update={"dataset": local_ds_cfg})
    tracker = _FakeTrackingBackend()

    managed_raw = tmp_path / "managed_raw"
    result = run_dens_pipeline(
        DensPipelineRequest(
            config=local_samav_cfg,
            raw_dir=managed_raw,
            source_path=raw_dir,
            processed_dir=proc_dir,
            skip_cloud=False,
            skip_dvc=True,
            raw_bucket=bucket,
            kms_key_arn=key_arn,
            region=region,
        ),
        storage_port=AwsObjectStorageAdapter(),
        tracking_backend=tracker,
    )
    # Source BIDS directory must not be mutated with provenance.json.
    assert not (raw_dir / "provenance.json").exists()
    assert (managed_raw / "provenance.json").is_file()
    assert result.audit_report is not None
    assert result.audit_report.passed, result.audit_report.errors
    assert result.audit_report.excluded_subjects_count == 2
    assert result.mlflow_run_id == "run-dens-1"
    assert tracker.tags["dataset_name"] == "dens"
    assert tracker.tags["dataset_version"] == "1.0.6"
    assert tracker.tags["dataset_source_type"] == "local_bids"
    assert tracker.tags["dataset_license"] == "CC0-1.0_ODbL-1.0"
    assert tracker.tags["cardiac_source"] == "chest_ecg"
    assert tracker.metrics["excluded_subjects_count"] == 2.0
    assert tracker.metrics["unique_stimuli"] == 12.0
    assert tracker.metrics["min_subjects_per_stimulus"] == 2.0
    logged_names = {p.name for p, _ in tracker.artifacts}
    assert {"audit_report.json", "provenance.json"} <= logged_names
    prov_art = next(p for p, _ in tracker.artifacts if p.name == "provenance.json")
    prov_obj = ProvenanceManifest.model_validate_json(prov_art.read_text(encoding="utf-8"))
    assert prov_obj.channel_map["E129"] == "Cz"
    assert prov_obj.channel_map["ECG"] == "ECG"


def test_mlflow_param_budget_and_deap_hash_stability() -> None:
    """Confirm DENS stays under MAX_RUN_PARAMS and DEAP hash_config is unaffected by P1-S14."""
    dens_cfg, _ = _load_dens_config()
    flattened = _flatten_mapping(dens_cfg.model_dump(mode="json"))
    assert len(flattened) < MAX_RUN_PARAMS, f"{len(flattened)} >= {MAX_RUN_PARAMS}"

    deap_cfg, _ = _load_deap_config()
    dumped = deap_cfg.model_dump(mode="python")
    # Remove P1-S14 optional defaults manually and ensure hash_config matches exact baseline.
    for key in (
        "raw_sample_rate_hz",
        "openneuro_dataset_id",
        "license",
        "cardiac_source",
        "apply_eeg_car",
        "highpass_hz",
        "resting_baseline_min_sec",
        "excluded_subjects",
        "allow_variable_trials_per_subject",
        "min_trials_per_subject",
        "max_trials_per_subject",
        "expected_total_trials",
        "expected_unique_stimuli",
        "require_stimulus_bijection",
        "synthetic_stimulus_pool_size",
        "max_raw_files",
        "max_raw_file_bytes",
        "max_raw_total_bytes",
    ):
        dumped["dataset"].pop(key, None)
    for ch in dumped["dataset"]["channels"]:
        ch.pop("raw_name", None)
    baseline_payload = json.dumps(
        dumped,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
        default=lambda p: p.as_posix() if isinstance(p, Path) else str(p),
    ).encode("utf-8")
    assert hash_config(deap_cfg) == hashlib.sha256(baseline_payload).hexdigest()


def test_openneuro_rejects_bad_sizes_duplicates_and_oversized_graphql(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject negative/bool/string sizes, duplicate rel_posix, and oversized GraphQL payloads."""
    _, dens_cfg = _load_dens_config()

    for bad_size in (-1, True, "12"):

        def _bad_size_handler(
            req: urllib.request.Request, _sz: Any = bad_size
        ) -> _FakeHttpResponse:
            assert req.full_url == OPENNEURO_GRAPHQL_URL
            body = {
                "data": {
                    "snapshot": {
                        "files": [
                            {
                                "id": "f1",
                                "filename": "README",
                                "size": _sz,
                                "directory": False,
                                "urls": ["https://s3.amazonaws.com/openneuro.org/README"],
                            }
                        ]
                    }
                }
            }
            return _FakeHttpResponse(json.dumps(body).encode("utf-8"))

        with pytest.raises(DataIngestionError, match="Invalid file size"):
            fetch_openneuro_snapshot(
                tmp_path / "bad_size", dens_cfg, opener=_FakeOpener(_bad_size_handler)
            )

    def _dup_handler(_req: urllib.request.Request) -> _FakeHttpResponse:
        entry = {
            "id": "f1",
            "filename": "README",
            "size": 4,
            "directory": False,
            "urls": ["https://s3.amazonaws.com/openneuro.org/README"],
        }
        return _FakeHttpResponse(
            json.dumps({"data": {"snapshot": {"files": [entry, entry]}}}).encode("utf-8")
        )

    with pytest.raises(DataIngestionError, match="Duplicate OpenNeuro file entry"):
        fetch_openneuro_snapshot(tmp_path / "dup", dens_cfg, opener=_FakeOpener(_dup_handler))

    def _bad_scheme_handler(_req: urllib.request.Request) -> _FakeHttpResponse:
        body = {
            "data": {
                "snapshot": {
                    "files": [
                        {
                            "id": "f1",
                            "filename": "README",
                            "size": 4,
                            "directory": False,
                            "urls": ["http://s3.amazonaws.com/openneuro.org/README"],
                        }
                    ]
                }
            }
        }
        return _FakeHttpResponse(json.dumps(body).encode("utf-8"))

    with pytest.raises(DataIngestionError, match="DENS download URL must use https://"):
        fetch_openneuro_snapshot(
            tmp_path / "bad_scheme", dens_cfg, opener=_FakeOpener(_bad_scheme_handler)
        )

    monkeypatch.setattr(dens_mod, "_MAX_GRAPHQL_RESPONSE_BYTES", 32)
    with pytest.raises(DataIngestionError, match="exceeded 32 bytes"):
        fetch_openneuro_snapshot(tmp_path / "big_gql", dens_cfg, opener=_FakeOpener(_dup_handler))


def test_duplicate_beh_stem_and_malformed_synthetic_set_rejected(tmp_path: Path) -> None:
    """Reject duplicate _beh.tsv stems and bool/malformed synthetic .set header fields."""
    _, dens_cfg = _load_dens_config()
    raw_dir = tmp_path / "raw"
    generate_synthetic_dens_raw(raw_dir, dens_cfg, num_subjects=4, seed=42)
    subj_dir = raw_dir / "sub-syn001"
    beh_path = subj_dir / "beh" / "sub-syn001_task-Emotion_beh.tsv"
    events_path = subj_dir / "eeg" / "sub-syn001_task-emotion_events.tsv"
    beh_lines = beh_path.read_text(encoding="utf-8").strip().splitlines()
    beh_lines.append(beh_lines[1])
    beh_path.write_text("\n".join(beh_lines) + "\n", encoding="utf-8")
    with pytest.raises(DataIngestionError, match="Duplicate stimulus stem"):
        parse_dens_subject_trials(
            bids_subject_id="sub-syn001",
            events_path=events_path,
            beh_path=beh_path,
            total_samples=250_000,
            dataset_cfg=dens_cfg,
        )

    set_path = subj_dir / "eeg" / "sub-syn001_task-Emotion_eeg.set"
    header = json.loads(set_path.read_text(encoding="utf-8"))
    header["nbchan"] = True
    with pytest.raises(DataIngestionError, match="Invalid nbchan"):
        dens_mod._load_synthetic_fdt_recording(
            set_path,
            header,
            max_file_bytes=dens_cfg.max_raw_file_bytes,
            expected_sfreq=250.0,
        )


def test_onboard_clears_runtime_dropped_trials_and_enforces_bend_bound(tmp_path: Path) -> None:
    """Adapter rerun clears stale runtime_dropped_trials and load_subject enforces bend_128."""
    _, dens_cfg = _load_dens_config()
    raw_dir = tmp_path / "raw"
    generate_synthetic_dens_raw(raw_dir, dens_cfg, num_subjects=4, seed=42)
    adapter = DensAdapter(raw_dir=raw_dir, dataset_cfg=dens_cfg, source_type="synthetic")
    adapter.onboard(source_path=None, s3_uri=None)
    # Force stale runtime drop and ensure second onboard() clears it.
    adapter._runtime_dropped_trials.append(
        DroppedTrialRecord(
            bids_subject_id="sub-syn001",
            event_index=99,
            label="stale",
            reason="truncated_trial",
        )
    )
    adapter.onboard(source_path=None, s3_uri=None)
    assert adapter.runtime_dropped_trials == ()

    # Shrink baseline_end_sample below required n_trials * 384 samples -> fails bend_128 guard.
    orig_align = adapter._alignment_by_sid["s01"]
    adapter._alignment_by_sid["s01"] = dens_mod.DensSubjectAlignment(
        bids_subject_id=orig_align.bids_subject_id,
        baseline_start_sample=orig_align.baseline_start_sample,
        baseline_end_sample=orig_align.baseline_start_sample + 250 * 5,
        trials=orig_align.trials,
        dropped_trials=orig_align.dropped_trials,
    )
    with pytest.raises(DataIngestionError, match="bend_128"):
        adapter.load_subject("s01")
