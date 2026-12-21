"""Offline unit tests for DEAP onboarding, security guards, S3 sync, and Terraform resolution."""

import io
import json
import os
import pickle
import shutil
import subprocess
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import boto3
import numpy as np
import pytest
from moto import mock_aws

from samav.cloud.aws_adapter import AwsObjectStorageAdapter
from samav.config.loader import ConfigLoadRequest, load_config
from samav.config.schema import DatasetConfig
from samav.data.adapters.deap import (
    DeapAdapter,
    _AllowlistedRedirectHandler,
    compute_sha256,
    download_deap_archive,
    extract_deap_zip,
    load_deap_dat_file,
    parse_participant_ratings_csv,
    resolve_s3_config_from_env_or_terraform,
)
from samav.data.adapters.deap_synthetic import generate_synthetic_deap_raw
from samav.errors import DataIngestionError


def _load_dataset_cfg(*, compact: bool = True) -> DatasetConfig:
    config_dir = Path(__file__).resolve().parents[1] / "configs"
    cfg = load_config(ConfigLoadRequest(config_dir=config_dir))
    assert cfg.dataset is not None
    if not compact:
        return cfg.dataset
    return cfg.dataset.model_copy(
        update={
            "sample_rate_hz": 8,
            "expected_trials_per_subject": 4,
            "baseline_sec": 1,
            "trial_sec": 4,
            "window_sec": 2,
            "step_sec": 2,
            "expected_samples_per_trial": 40,
        }
    )


def _make_zip_from_dir(source_dir: Path, zip_path: Path, *, prefix: str = "") -> Path:
    with zipfile.ZipFile(zip_path, mode="w", compression=zipfile.ZIP_STORED) as archive:
        for item in sorted(source_dir.iterdir()):
            if item.is_file():
                arcname = f"{prefix}{item.name}" if prefix else item.name
                archive.write(item, arcname=arcname)
    return zip_path


@pytest.mark.parametrize("prefix", ["", "data_preprocessed_python/"])
def test_extract_and_onboard_flat_and_nested_zip(tmp_path: Path, prefix: str) -> None:
    cfg = _load_dataset_cfg()
    synth_src = tmp_path / "synth_src"
    generate_synthetic_deap_raw(synth_src, cfg, num_subjects=2, seed=7)
    zip_path = _make_zip_from_dir(synth_src, tmp_path / "deap.zip", prefix=prefix)

    raw_dir = tmp_path / "raw_deap"
    adapter = DeapAdapter(
        raw_dir=raw_dir,
        dataset_cfg=cfg,
        source_type="synthetic",
        clock=lambda: "2026-12-15T00:00:00+00:00",
    )
    manifest = adapter.onboard(source_path=zip_path, s3_uri=None)

    assert manifest.schema_version == "1.0"
    assert manifest.onboarded_at_utc == "2026-12-15T00:00:00+00:00"
    assert manifest.file_count == 2
    assert manifest.stimulus_mapping_mode == "ratings_csv"
    assert set(manifest.files.keys()) == {"s01.dat", "s02.dat", "participant_ratings.csv"}
    assert manifest.files["s01.dat"] == compute_sha256(raw_dir / "s01.dat")
    assert (raw_dir / "provenance.json").is_file()


def test_stimulus_mapping_missing_csv_fails(tmp_path: Path) -> None:
    cfg = _load_dataset_cfg()
    raw_dir = tmp_path / "raw_deap"
    generate_synthetic_deap_raw(raw_dir, cfg, num_subjects=2, seed=3)
    (raw_dir / "participant_ratings.csv").unlink()

    adapter = DeapAdapter(raw_dir=raw_dir, dataset_cfg=cfg, source_type="synthetic")
    with pytest.raises(DataIngestionError, match=r"Missing participant_ratings\.csv"):
        adapter.onboard(source_path=None, s3_uri=None)


def test_stimulus_mapping_non_bijective_fails(tmp_path: Path) -> None:
    cfg = _load_dataset_cfg()
    raw_dir = tmp_path / "raw_deap"
    generate_synthetic_deap_raw(raw_dir, cfg, num_subjects=2, seed=5)
    csv_path = raw_dir / "participant_ratings.csv"
    lines = csv_path.read_text(encoding="utf-8").splitlines()
    # Duplicate Experiment_id by copying row 1's Experiment_id into row 2.
    r1 = lines[1].split(",")
    r2 = lines[2].split(",")
    r2[2] = r1[2]
    lines[2] = ",".join(r2)
    csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    with pytest.raises(DataIngestionError, match="bijection"):
        parse_participant_ratings_csv(csv_path, expected_trials=cfg.expected_trials_per_subject)


def test_load_subject_rating_mismatch_fails(tmp_path: Path) -> None:
    cfg = _load_dataset_cfg()
    raw_dir = tmp_path / "raw_deap"
    generate_synthetic_deap_raw(raw_dir, cfg, num_subjects=2, seed=9)
    csv_path = raw_dir / "participant_ratings.csv"
    lines = csv_path.read_text(encoding="utf-8").splitlines()
    r1 = lines[1].split(",")
    r1[3] = "8.999999"
    lines[1] = ",".join(r1)
    csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    adapter = DeapAdapter(raw_dir=raw_dir, dataset_cfg=cfg, source_type="synthetic")
    with pytest.raises(DataIngestionError, match="Rating mismatch"):
        adapter.load_subject("s01")


def test_zip_slip_and_member_size_rejected(tmp_path: Path) -> None:
    cfg = _load_dataset_cfg()
    slip_zip = tmp_path / "slip.zip"
    with zipfile.ZipFile(slip_zip, mode="w") as zf:
        zf.writestr("../evil.dat", b"boom")
    with pytest.raises(DataIngestionError, match="traversal"):
        extract_deap_zip(slip_zip, tmp_path / "out_slip", cfg)

    small_cfg = cfg.model_copy(update={"max_zip_member_bytes": 10, "max_zip_total_bytes": 20})
    bomb_zip = tmp_path / "bomb.zip"
    with zipfile.ZipFile(bomb_zip, mode="w") as zf:
        zf.writestr("s01.dat", b"x" * 64)
    with pytest.raises(DataIngestionError, match="exceeds limit"):
        extract_deap_zip(bomb_zip, tmp_path / "out_bomb", small_cfg)


class _MaliciousPickle:
    def __reduce__(self) -> tuple[Any, tuple[str]]:
        return (os.system, ("echo pwned",))


def test_restricted_unpickler_rejects_arbitrary_global(tmp_path: Path) -> None:
    evil_path = tmp_path / "s01.dat"
    with evil_path.open("wb") as handle:
        pickle.dump(_MaliciousPickle(), handle, protocol=2)
    with pytest.raises(DataIngestionError, match="Disallowed pickle global"):
        load_deap_dat_file(evil_path)


def test_protocol2_dat_roundtrip(tmp_path: Path) -> None:
    dat_path = tmp_path / "s01.dat"
    data = np.ones((2, 40, 16), dtype=np.float64)
    labels = np.full((2, 4), 5.5, dtype=np.float64)
    with dat_path.open("wb") as handle:
        pickle.dump({"data": data, "labels": labels}, handle, protocol=2)
    loaded_data, loaded_labels = load_deap_dat_file(dat_path)
    assert loaded_data.shape == (2, 40, 16)
    assert loaded_labels.shape == (2, 4)


@pytest.mark.parametrize(
    "bad_url",
    [
        "http://www.eecs.qmul.ac.uk/mmv/datasets/deap/data.zip",
        "https://evil.example.com/data.zip",
        "https://user:pass@www.eecs.qmul.ac.uk/data.zip",
    ],
)
def test_download_url_security_rejections(tmp_path: Path, bad_url: str) -> None:
    cfg = _load_dataset_cfg()
    with pytest.raises(DataIngestionError):
        download_deap_archive(
            bad_url,
            tmp_path / "out.zip",
            cfg,
            env={"DEAP_USER": "u", "DEAP_PASS": "p"},
        )


def test_download_missing_credentials_fails_cleanly(tmp_path: Path) -> None:
    cfg = _load_dataset_cfg()
    with pytest.raises(DataIngestionError, match="DEAP_USER"):
        download_deap_archive(
            "https://www.eecs.qmul.ac.uk/mmv/datasets/deap/data.zip",
            tmp_path / "out.zip",
            cfg,
            env={},
        )


def test_download_basic_auth_header_and_byte_cap(tmp_path: Path) -> None:
    cfg = _load_dataset_cfg().model_copy(update={"max_zip_total_bytes": 16})
    captured_auth: list[str] = []

    class _FakeOpener(urllib.request.OpenerDirector):
        def open(
            self,
            fullurl: str | urllib.request.Request,
            data: Any = None,
            timeout: float | None = None,
        ) -> Any:
            assert isinstance(fullurl, urllib.request.Request)
            captured_auth.append(fullurl.get_header("Authorization") or "")
            return io.BytesIO(b"x" * 64)

    with pytest.raises(DataIngestionError, match="max_zip_total_bytes"):
        download_deap_archive(
            "https://www.eecs.qmul.ac.uk/mmv/datasets/deap/data.zip",
            tmp_path / "out.zip",
            cfg,
            env={"DEAP_USER": "alice", "DEAP_PASS": "secret"},
            opener=_FakeOpener(),
        )
    assert captured_auth and captured_auth[0].startswith("Basic ")


def test_idempotent_s3_sync_with_moto(tmp_path: Path) -> None:
    cfg = _load_dataset_cfg()
    raw_dir = tmp_path / "raw_deap"
    generate_synthetic_deap_raw(raw_dir, cfg, num_subjects=2, seed=11)

    bucket = "samav-test-raw"
    region = "us-east-1"
    kms_arn = "arn:aws:kms:us-east-1:000000000000:key/12345678-1234-1234-1234-123456789012"

    with mock_aws():
        s3 = boto3.client("s3", region_name=region)
        s3.create_bucket(Bucket=bucket)

        storage = AwsObjectStorageAdapter()
        adapter = DeapAdapter(
            raw_dir=raw_dir,
            dataset_cfg=cfg,
            source_type="synthetic",
            storage_port=storage,
            kms_key_arn=kms_arn,
            aws_region=region,
            clock=lambda: "2026-12-15T00:00:00+00:00",
        )
        manifest = adapter.onboard(source_path=None, s3_uri=f"s3://{bucket}/deap/raw/v1")

        head = s3.head_object(Bucket=bucket, Key="deap/raw/v1/s01.dat")
        assert head["ServerSideEncryption"] == "aws:kms"
        assert head["SSEKMSKeyId"] == kms_arn
        assert head["Metadata"]["sha256"] == manifest.files["s01.dat"]

        # Second sync must skip uploading unchanged objects.
        class _CountingStorage:
            def __init__(self, inner: AwsObjectStorageAdapter) -> None:
                self._inner = inner
                self.uploads = 0

            def head_object_sha256(self, b: str, k: str, *, region: str) -> str | None:
                return self._inner.head_object_sha256(b, k, region=region)

            def upload_object_kms(self, request: Any) -> str:
                self.uploads += 1
                return self._inner.upload_object_kms(request)

            def download_object(self, request: Any) -> Path:
                return self._inner.download_object(request)

        counting = _CountingStorage(storage)
        adapter2 = DeapAdapter(
            raw_dir=raw_dir,
            dataset_cfg=cfg,
            source_type="synthetic",
            storage_port=counting,
            kms_key_arn=kms_arn,
            aws_region=region,
            clock=lambda: "2026-12-15T00:00:00+00:00",
        )
        adapter2.onboard(source_path=None, s3_uri=f"s3://{bucket}/deap/raw/v1")
        assert counting.uploads == 0


def test_resolve_s3_config_terraform_and_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    # CLI flags override everything without calling terraform.
    assert resolve_s3_config_from_env_or_terraform(
        raw_bucket="b1",
        kms_key_arn="k1",
        region="us-west-2",
        env={},
    ) == ("b1", "k1", "us-west-2")

    # Missing terraform binary raises actionable error.
    monkeypatch.setattr(shutil, "which", lambda _cmd: None)
    with pytest.raises(DataIngestionError, match="terraform binary not found"):
        resolve_s3_config_from_env_or_terraform(env={})

    # Valid terraform output JSON resolves cleanly.
    monkeypatch.setattr(shutil, "which", lambda _cmd: "/usr/bin/terraform")
    tf_payload = {
        "shared_raw_bucket_name": {"value": "tf-bucket"},
        "bootstrap_kms_key_arn": {"value": "arn:aws:kms:us-east-1:123:key/abc"},
        "aws_region": {"value": "us-east-1"},
    }
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *_a, **_kw: subprocess.CompletedProcess(
            args=["terraform"], returncode=0, stdout=json.dumps(tf_payload), stderr=""
        ),
    )
    assert resolve_s3_config_from_env_or_terraform(env={}) == (
        "tf-bucket",
        "arn:aws:kms:us-east-1:123:key/abc",
        "us-east-1",
    )

    # Invalid JSON raises DataIngestionError.
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *_a, **_kw: subprocess.CompletedProcess(
            args=["terraform"], returncode=0, stdout="{bad-json", stderr=""
        ),
    )
    with pytest.raises(DataIngestionError, match="Invalid JSON"):
        resolve_s3_config_from_env_or_terraform(env={})


def test_redirect_handler_rejects_off_domain_and_non_https() -> None:
    cfg = _load_dataset_cfg()
    handler = _AllowlistedRedirectHandler(cfg.allowed_download_hosts)
    req = urllib.request.Request("https://www.eecs.qmul.ac.uk/mmv/datasets/deap/data.zip")
    for bad_target in (
        "https://evil.example.com/data.zip",
        "http://www.eecs.qmul.ac.uk/mmv/datasets/deap/data.zip",
    ):
        with pytest.raises(DataIngestionError):
            handler.redirect_request(req, io.BytesIO(b""), 302, "Found", {}, bad_target)


def test_dry_run_on_empty_raw_dir_all_sources(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _load_dataset_cfg().model_copy(update={"expected_subjects": 2})

    # 1. Synthetic dry-run on non-existent raw_dir succeeds without writing files.
    synth_raw = tmp_path / "empty_synth_raw"
    synth_adapter = DeapAdapter(
        raw_dir=synth_raw,
        dataset_cfg=cfg,
        source_type="synthetic",
        expected_synthetic_subjects=3,
        clock=lambda: "2026-12-15T00:00:00+00:00",
    )
    synth_manifest = synth_adapter.onboard(source_path=None, s3_uri=None, dry_run=True)
    assert synth_manifest.file_count == 3
    assert not synth_raw.exists()

    # 2. Zip dry-run validates zip contents without extracting into raw_dir.
    synth_src = tmp_path / "zip_src"
    generate_synthetic_deap_raw(synth_src, cfg, num_subjects=2, seed=21)
    zip_path = _make_zip_from_dir(synth_src, tmp_path / "deap_dry.zip")
    zip_raw = tmp_path / "empty_zip_raw"
    zip_adapter = DeapAdapter(
        raw_dir=zip_raw,
        dataset_cfg=cfg,
        source_type="local_zip",
        clock=lambda: "2026-12-15T00:00:00+00:00",
    )
    zip_manifest = zip_adapter.onboard(source_path=zip_path, s3_uri=None, dry_run=True)
    assert zip_manifest.file_count == 2
    assert not zip_raw.exists()

    # 3. URL dry-run validates allowlisted URL and env credentials without downloading.
    url = "https://www.eecs.qmul.ac.uk/mmv/datasets/deap/data_preprocessed_python.zip"
    url_raw = tmp_path / "empty_url_raw"
    url_adapter = DeapAdapter(
        raw_dir=url_raw,
        dataset_cfg=cfg,
        source_type="auth_url",
        source_url=url,
        clock=lambda: "2026-12-15T00:00:00+00:00",
    )
    monkeypatch.delenv("DEAP_USER", raising=False)
    monkeypatch.delenv("DEAP_PASS", raising=False)
    with pytest.raises(DataIngestionError, match="DEAP_USER"):
        url_adapter.onboard(source_path=None, s3_uri=None, dry_run=True)

    monkeypatch.setenv("DEAP_USER", "alice")
    monkeypatch.setenv("DEAP_PASS", "secret")
    url_manifest = url_adapter.onboard(source_path=None, s3_uri=None, dry_run=True)
    assert url_manifest.file_count == 2
    assert not url_raw.exists()


def test_parse_participant_ratings_csv_utf8_bom(tmp_path: Path) -> None:
    cfg = _load_dataset_cfg()
    raw_dir = tmp_path / "raw_deap"
    generate_synthetic_deap_raw(raw_dir, cfg, num_subjects=2, seed=11)
    csv_path = raw_dir / "participant_ratings.csv"
    csv_path.write_bytes(b"\xef\xbb\xbf" + csv_path.read_bytes())

    parsed = parse_participant_ratings_csv(
        csv_path,
        expected_trials=cfg.expected_trials_per_subject,
    )
    assert set(parsed.keys()) == {"s01", "s02"}
    assert len(parsed["s01"]) == cfg.expected_trials_per_subject


def test_load_subject_accepts_inverted_valence_arousal_and_uses_csv_ratings(
    tmp_path: Path,
) -> None:
    cfg = _load_dataset_cfg()
    raw_dir = tmp_path / "raw_deap"
    generate_synthetic_deap_raw(raw_dir, cfg, num_subjects=2, seed=13)

    # Set s01 Experiment_id=1 (index 0 in .dat) CSV Valence=9.0, Arousal=7.6,
    # and invert Valence/Arousal in s01.dat to (9.0 - csv) = (0.0, 1.4).
    dat_path = raw_dir / "s01.dat"
    data, labels = load_deap_dat_file(dat_path)
    labels[0, 0] = 0.0
    labels[0, 1] = 1.4
    with dat_path.open("wb") as handle:
        pickle.dump({"data": data, "labels": labels}, handle, protocol=2)

    csv_path = raw_dir / "participant_ratings.csv"
    lines = csv_path.read_text(encoding="utf-8").splitlines()
    for idx in range(1, len(lines)):
        parts = lines[idx].split(",")
        if parts[0] == "1" and parts[2] == "1":
            parts[3] = "9.000000"
            parts[4] = "7.600000"
            parts[5] = f"{labels[0, 2]:.6f}"
            parts[6] = f"{labels[0, 3]:.6f}"
            lines[idx] = ",".join(parts)
            break
    csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    adapter = DeapAdapter(raw_dir=raw_dir, dataset_cfg=cfg, source_type="synthetic")
    record = adapter.load_subject("s01")
    assert record.ratings[0].stimulus_id == 1
    assert record.ratings[0].valence == pytest.approx(9.0)
    assert record.ratings[0].arousal == pytest.approx(7.6)

    # Dominance should NOT accept 9.0 - csv inversion.
    labels[0, 2] = 9.0 - float(labels[0, 2])
    if abs(labels[0, 2] - 4.5) < 0.01:
        labels[0, 2] = 1.0
    with dat_path.open("wb") as handle:
        pickle.dump({"data": data, "labels": labels}, handle, protocol=2)
    with pytest.raises(DataIngestionError, match="Rating mismatch"):
        adapter.load_subject("s01")
