"""DEAP raw onboarding, restricted .dat unpickler, stimulus mapping, and S3 sync adapter."""

import base64
import csv
import hashlib
import json
import os
import pickle
import re
import shutil
import stat
import subprocess
import urllib.error
import urllib.request
import zipfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any, BinaryIO, Final
from urllib.parse import urlparse

import numpy as np
from numpy.typing import NDArray

from samav.cloud.ports import ObjectStoragePort, S3ObjectUploadRequest
from samav.config.schema import DatasetConfig
from samav.data.schemas import (
    ChannelMetadata,
    ProvenanceManifest,
    SourceType,
    StimulusMappingMode,
    SubjectRecord,
    TrialRating,
)
from samav.errors import CloudInfraError, DataIngestionError

_SUBJECT_DAT_REGEX: Final[re.Pattern[str]] = re.compile(r"^s[0-9]{2}\.dat$")
_ALLOWED_PICKLE_GLOBALS: Final[frozenset[tuple[str, str]]] = frozenset(
    {
        ("numpy.core.multiarray", "_reconstruct"),
        ("numpy._core.multiarray", "_reconstruct"),
        ("numpy", "ndarray"),
        ("numpy", "dtype"),
        ("_codecs", "encode"),
        ("builtins", "bytearray"),
        ("builtins", "bytes"),
    }
)
_STREAM_CHUNK_BYTES: Final[int] = 1024 * 1024
_TERRAFORM_BOOTSTRAP_DIR: Final[Path] = Path("infra/bootstrap")


def _utc_now_iso() -> str:
    return datetime.now(tz=UTC).isoformat()


def compute_sha256(path: Path) -> str:
    """Stream a file in 1 MiB chunks and return its lowercase SHA-256 hex digest."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_STREAM_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


class _RestrictedDeapUnpickler(pickle.Unpickler):
    """Restricted unpickler allowlisting only NumPy array/dtype reconstruction globals."""

    def find_class(self, module: str, name: str) -> Any:
        if (module, name) not in _ALLOWED_PICKLE_GLOBALS:
            msg = f"Disallowed pickle global in DEAP .dat file: {module}.{name}"
            raise DataIngestionError(msg)
        return super().find_class(module, name)


def load_deap_dat_file(dat_path: Path) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Safely unpickle a DEAP Python 2 .dat file into (data, labels) float64 arrays."""
    if not dat_path.is_file() or dat_path.is_symlink():
        msg = f"Invalid or missing DEAP .dat file: {dat_path}"
        raise DataIngestionError(msg)

    try:
        with dat_path.open("rb") as handle:
            unpickler = _RestrictedDeapUnpickler(handle, encoding="latin1")
            payload: Any = unpickler.load()
    except DataIngestionError:
        raise
    except (OSError, pickle.UnpicklingError, EOFError, ValueError, TypeError) as exc:
        msg = f"Failed to deserialize DEAP .dat file {dat_path}: {exc}"
        raise DataIngestionError(msg) from exc

    if not isinstance(payload, dict) or "data" not in payload or "labels" not in payload:
        msg = f"DEAP .dat file {dat_path} missing required 'data' or 'labels' keys"
        raise DataIngestionError(msg)

    data = np.asarray(payload["data"], dtype=np.float64)
    labels = np.asarray(payload["labels"], dtype=np.float64)
    return data, labels


def _validate_zip_member_name(raw_name: str) -> str | None:
    """Validate a zip entry name for Zip Slip safety and return its basename if allowed."""
    if not raw_name or "\x00" in raw_name or "\\" in raw_name:
        msg = f"Unsafe zip member name: {raw_name!r}"
        raise DataIngestionError(msg)
    if raw_name.startswith("/"):
        msg = f"Absolute zip member path rejected: {raw_name!r}"
        raise DataIngestionError(msg)

    posix = PurePosixPath(raw_name)
    if any(part == ".." for part in posix.parts):
        msg = f"Zip Slip path traversal rejected: {raw_name!r}"
        raise DataIngestionError(msg)

    if raw_name.endswith("/"):
        return None
    if len(posix.parts) > 2:
        msg = f"Unexpected nested directory depth in zip member: {raw_name!r}"
        raise DataIngestionError(msg)

    basename = posix.name
    if basename == "participant_ratings.csv" or _SUBJECT_DAT_REGEX.fullmatch(basename):
        return basename

    msg = f"Unexpected file in DEAP zip archive: {raw_name!r}"
    raise DataIngestionError(msg)


def _collect_validated_zip_members(
    archive: zipfile.ZipFile,
    dataset_cfg: DatasetConfig,
) -> list[tuple[zipfile.ZipInfo, str]]:
    """Validate zip member names, symlinks, and uncompressed size limits."""
    infos = archive.infolist()
    if len(infos) > dataset_cfg.max_zip_members:
        msg = f"Zip member count ({len(infos)}) exceeds limit ({dataset_cfg.max_zip_members})"
        raise DataIngestionError(msg)

    selected: list[tuple[zipfile.ZipInfo, str]] = []
    total_bytes = 0
    for info in infos:
        mode = info.external_attr >> 16
        if stat.S_ISLNK(mode):
            msg = f"Refusing symlink member in zip archive: {info.filename!r}"
            raise DataIngestionError(msg)

        basename = _validate_zip_member_name(info.filename)
        if basename is None:
            continue

        if info.file_size > dataset_cfg.max_zip_member_bytes:
            msg = (
                f"Zip member {info.filename!r} uncompressed size ({info.file_size}) "
                f"exceeds limit ({dataset_cfg.max_zip_member_bytes})"
            )
            raise DataIngestionError(msg)

        total_bytes += info.file_size
        if total_bytes > dataset_cfg.max_zip_total_bytes:
            msg = (
                f"Zip total uncompressed size ({total_bytes}) exceeds limit "
                f"({dataset_cfg.max_zip_total_bytes})"
            )
            raise DataIngestionError(msg)

        selected.append((info, basename))
    return selected


def validate_deap_zip(zip_path: Path, dataset_cfg: DatasetConfig) -> tuple[list[str], bool]:
    """Validate a DEAP zip archive without extracting files to disk."""
    if not zip_path.is_file() or zip_path.is_symlink():
        msg = f"DEAP zip archive not found or is a symlink: {zip_path}"
        raise DataIngestionError(msg)

    try:
        with zipfile.ZipFile(zip_path, mode="r") as archive:
            members = _collect_validated_zip_members(archive, dataset_cfg)
    except DataIngestionError:
        raise
    except (zipfile.BadZipFile, OSError) as exc:
        msg = f"Failed to inspect DEAP zip archive {zip_path}: {exc}"
        raise DataIngestionError(msg) from exc

    dat_names = sorted(name for _, name in members if name != "participant_ratings.csv")
    has_ratings = any(name == "participant_ratings.csv" for _, name in members)
    return dat_names, has_ratings


def extract_deap_zip(
    zip_path: Path,
    dest_dir: Path,
    dataset_cfg: DatasetConfig,
) -> tuple[list[Path], Path | None]:
    """Safely extract DEAP .dat files and optional participant_ratings.csv from a zip."""
    if not zip_path.is_file() or zip_path.is_symlink():
        msg = f"DEAP zip archive not found or is a symlink: {zip_path}"
        raise DataIngestionError(msg)

    dest_dir.mkdir(parents=True, exist_ok=True)
    extracted_dats: list[Path] = []
    ratings_path: Path | None = None

    try:
        with zipfile.ZipFile(zip_path, mode="r") as archive:
            for info, basename in _collect_validated_zip_members(archive, dataset_cfg):
                target = dest_dir / basename
                with archive.open(info, mode="r") as src, target.open("wb") as dst:
                    copied = 0
                    while chunk := src.read(_STREAM_CHUNK_BYTES):
                        copied += len(chunk)
                        if copied > dataset_cfg.max_zip_member_bytes:
                            msg = f"Zip member {info.filename!r} exceeded byte cap during extract"
                            raise DataIngestionError(msg)
                        dst.write(chunk)

                if basename == "participant_ratings.csv":
                    ratings_path = target
                else:
                    extracted_dats.append(target)
    except DataIngestionError:
        raise
    except (zipfile.BadZipFile, OSError) as exc:
        msg = f"Failed to extract DEAP zip archive {zip_path}: {exc}"
        raise DataIngestionError(msg) from exc

    return sorted(extracted_dats), ratings_path


def _validate_https_download_url(
    url: str,
    allowed_hosts: tuple[str, ...],
    *,
    label: str = "DEAP",
) -> str:
    """Enforce https://, no embedded userinfo credentials, and allowlisted hostname."""
    if not url or any(ch.isspace() for ch in url) or "\x00" in url:
        msg = f"{label} download URL must be non-empty and free of whitespace/control chars"
        raise DataIngestionError(msg)

    parsed = urlparse(url)
    if parsed.scheme.lower() != "https":
        msg = f"{label} download URL must use https://, got scheme {parsed.scheme!r}"
        raise DataIngestionError(msg)
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        msg = f"{label} download URL must not contain embedded userinfo credentials"
        raise DataIngestionError(msg)
    hostname = (parsed.hostname or "").lower()
    if hostname not in allowed_hosts:
        msg = (
            f"{label} download host {hostname!r} is not in allowed_download_hosts "
            f"{sorted(allowed_hosts)}"
        )
        raise DataIngestionError(msg)
    return url


class _AllowlistedRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Redirect handler that re-validates every redirect target against HTTPS + host allowlist."""

    def __init__(self, allowed_hosts: tuple[str, ...], *, label: str = "DEAP") -> None:
        self._allowed_hosts = allowed_hosts
        self._label = label

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        _validate_https_download_url(newurl, self._allowed_hosts, label=self._label)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _require_deap_credentials(env: Mapping[str, str] | None = None) -> tuple[str, str]:
    active_env = env if env is not None else os.environ
    user = active_env.get("DEAP_USER", "").strip()
    password = active_env.get("DEAP_PASS", "").strip()
    if not user or not password:
        msg = (
            "Missing DEAP_USER or DEAP_PASS environment variables required for --source-url. "
            "Use --source /path/to/data_preprocessed_python.zip or --synthetic instead."
        )
        raise DataIngestionError(msg)
    return user, password


def download_deap_archive(
    url: str,
    dest_zip: Path,
    dataset_cfg: DatasetConfig,
    *,
    env: Mapping[str, str] | None = None,
    opener: urllib.request.OpenerDirector | None = None,
) -> Path:
    """Download a DEAP zip archive via HTTPS Basic Auth using env credentials only."""
    _validate_https_download_url(url, dataset_cfg.allowed_download_hosts)
    user, password = _require_deap_credentials(env)

    token = base64.b64encode(f"{user}:{password}".encode()).decode("ascii")
    request = urllib.request.Request(
        url,
        headers={"Authorization": f"Basic {token}"},
    )
    active_opener = (
        opener
        if opener is not None
        else urllib.request.build_opener(
            _AllowlistedRedirectHandler(dataset_cfg.allowed_download_hosts)
        )
    )

    dest_zip.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_zip.with_suffix(".zip.part")
    bytes_written = 0
    try:
        response: BinaryIO
        with active_opener.open(request, timeout=dataset_cfg.download_timeout_seconds) as response:
            with tmp_path.open("wb") as out:
                while chunk := response.read(_STREAM_CHUNK_BYTES):
                    bytes_written += len(chunk)
                    if bytes_written > dataset_cfg.max_zip_total_bytes:
                        msg = (
                            f"Download exceeded max_zip_total_bytes "
                            f"({dataset_cfg.max_zip_total_bytes})"
                        )
                        raise DataIngestionError(msg)
                    out.write(chunk)
        os.replace(tmp_path, dest_zip)
    except DataIngestionError:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    except (urllib.error.URLError, OSError, ValueError) as exc:
        if tmp_path.exists():
            tmp_path.unlink()
        msg = f"Failed to download DEAP archive from {urlparse(url).hostname}: {exc}"
        raise DataIngestionError(msg) from exc

    return dest_zip


@dataclass(frozen=True, slots=True)
class CsvRatingEntry:
    """Single row parsed from DEAP participant_ratings.csv."""

    subject_id: str
    trial_idx: int
    stimulus_id: int
    valence: float
    arousal: float
    dominance: float
    liking: float


def parse_participant_ratings_csv(
    csv_path: Path,
    *,
    expected_trials: int,
) -> dict[str, dict[int, CsvRatingEntry]]:
    """Parse DEAP participant_ratings.csv and validate per-subject stimulus_id bijection."""
    if not csv_path.is_file() or csv_path.is_symlink():
        msg = f"Invalid or missing participant_ratings.csv: {csv_path}"
        raise DataIngestionError(msg)

    by_subject: dict[str, dict[int, CsvRatingEntry]] = {}
    seen_trials_by_subject: dict[str, set[int]] = {}
    required_cols = {
        "Participant_id",
        "Trial",
        "Experiment_id",
        "Valence",
        "Arousal",
        "Dominance",
        "Liking",
    }

    try:
        with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            fieldnames = set(reader.fieldnames or [])
            missing = required_cols - fieldnames
            if missing:
                msg = f"participant_ratings.csv missing required columns: {sorted(missing)}"
                raise DataIngestionError(msg)

            for row_num, row in enumerate(reader, start=2):
                pid = int(row["Participant_id"])
                trial_one_based = int(row["Trial"])
                experiment_id = int(row["Experiment_id"])
                subject_id = f"s{pid:02d}"
                trial_idx = trial_one_based - 1
                if trial_idx < 0 or trial_idx >= expected_trials:
                    msg = (
                        f"participant_ratings.csv row {row_num}: Trial {trial_one_based} "
                        f"outside 1..{expected_trials}"
                    )
                    raise DataIngestionError(msg)
                if experiment_id < 1 or experiment_id > expected_trials:
                    msg = (
                        f"participant_ratings.csv row {row_num}: Experiment_id {experiment_id} "
                        f"outside 1..{expected_trials}"
                    )
                    raise DataIngestionError(msg)

                subj_map = by_subject.setdefault(subject_id, {})
                seen_trials = seen_trials_by_subject.setdefault(subject_id, set())
                if trial_idx in seen_trials:
                    msg = f"Duplicate (Participant_id={pid}, Trial={trial_one_based}) in ratings CSV"
                    raise DataIngestionError(msg)
                seen_trials.add(trial_idx)

                # DEAP data_preprocessed_python sXX.dat trials are ordered by Experiment_id (1..N),
                # not presentation Trial order, so index subj_map by experiment_id - 1.
                exp_idx = experiment_id - 1
                if exp_idx in subj_map:
                    msg = (
                        f"participant_ratings.csv subject {subject_id} Experiment_id values do not "
                        f"form a bijection over 1..{expected_trials}"
                    )
                    raise DataIngestionError(msg)
                subj_map[exp_idx] = CsvRatingEntry(
                    subject_id=subject_id,
                    trial_idx=exp_idx,
                    stimulus_id=experiment_id,
                    valence=float(row["Valence"]),
                    arousal=float(row["Arousal"]),
                    dominance=float(row["Dominance"]),
                    liking=float(row["Liking"]),
                )
    except DataIngestionError:
        raise
    except (OSError, ValueError, KeyError) as exc:
        msg = f"Failed to parse participant_ratings.csv at {csv_path}: {exc}"
        raise DataIngestionError(msg) from exc

    expected_set = set(range(1, expected_trials + 1))
    for subject_id, subj_map in sorted(by_subject.items()):
        if len(subj_map) != expected_trials:
            msg = (
                f"participant_ratings.csv subject {subject_id} has {len(subj_map)} trials, "
                f"expected {expected_trials}"
            )
            raise DataIngestionError(msg)
        stim_ids = {entry.stimulus_id for entry in subj_map.values()}
        if stim_ids != expected_set:
            msg = (
                f"participant_ratings.csv subject {subject_id} Experiment_id values do not form "
                f"a bijection over 1..{expected_trials}"
            )
            raise DataIngestionError(msg)

    return by_subject


def resolve_s3_config_from_env_or_terraform(
    *,
    raw_bucket: str | None = None,
    kms_key_arn: str | None = None,
    region: str | None = None,
    timeout_seconds: int = 30,
    env: Mapping[str, str] | None = None,
    terraform_dir: Path | None = None,
) -> tuple[str, str, str]:
    """Resolve (bucket, kms_key_arn, region) from CLI flags -> env -> Terraform output JSON."""
    active_env = env if env is not None else os.environ
    resolved_bucket = raw_bucket or active_env.get("SAMAV_RAW_S3_BUCKET", "").strip() or None
    resolved_kms = kms_key_arn or active_env.get("SAMAV_RAW_KMS_KEY_ARN", "").strip() or None
    resolved_region = region or active_env.get("SAMAV_AWS_REGION", "").strip() or None

    if resolved_bucket and resolved_kms and resolved_region:
        return resolved_bucket, resolved_kms, resolved_region

    if shutil.which("terraform") is None:
        msg = (
            "Could not resolve raw S3 bucket/KMS config: terraform binary not found on PATH. "
            "Set SAMAV_RAW_S3_BUCKET, SAMAV_RAW_KMS_KEY_ARN, SAMAV_AWS_REGION or pass --skip-cloud."
        )
        raise DataIngestionError(msg)

    tf_dir = terraform_dir if terraform_dir is not None else _TERRAFORM_BOOTSTRAP_DIR
    try:
        proc = subprocess.run(
            ["terraform", f"-chdir={tf_dir}", "output", "-json"],
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout_seconds,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        msg = f"terraform output -json failed or timed out for {tf_dir}: {exc}"
        raise DataIngestionError(msg) from exc

    if proc.returncode != 0:
        detail = proc.stderr.strip() or proc.stdout.strip() or f"exit {proc.returncode}"
        msg = f"terraform output -json failed in {tf_dir}: {detail[:300]}"
        raise DataIngestionError(msg)

    try:
        outputs = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        msg = f"Invalid JSON returned by terraform output -json in {tf_dir}: {exc}"
        raise DataIngestionError(msg) from exc

    if not isinstance(outputs, dict):
        msg = f"Unexpected terraform output payload type: {type(outputs).__name__}"
        raise DataIngestionError(msg)

    def _extract(key: str) -> str | None:
        entry = outputs.get(key)
        if isinstance(entry, dict) and isinstance(entry.get("value"), str):
            val = entry["value"].strip()
            return val or None
        return None

    final_bucket = resolved_bucket or _extract("shared_raw_bucket_name")
    final_kms = resolved_kms or _extract("bootstrap_kms_key_arn")
    final_region = resolved_region or _extract("aws_region")

    missing_keys = [
        name
        for name, val in (
            ("shared_raw_bucket_name", final_bucket),
            ("bootstrap_kms_key_arn", final_kms),
            ("aws_region", final_region),
        )
        if not val
    ]
    if missing_keys:
        msg = f"Missing required Terraform outputs in {tf_dir}: {missing_keys}"
        raise DataIngestionError(msg)

    return str(final_bucket), str(final_kms), str(final_region)


def _parse_s3_uri(s3_uri: str) -> tuple[str, str]:
    parsed = urlparse(s3_uri)
    if parsed.scheme != "s3" or not parsed.netloc:
        msg = f"Invalid S3 URI: {s3_uri!r}"
        raise DataIngestionError(msg)
    return parsed.netloc, parsed.path.strip("/")


class DeapAdapter:
    """Thin DEAP adapter implementing DatasetAdapter protocol."""

    def __init__(
        self,
        raw_dir: Path,
        dataset_cfg: DatasetConfig,
        *,
        source_type: SourceType = "local_zip",
        source_url: str | None = None,
        ratings_csv_path: Path | None = None,
        storage_port: ObjectStoragePort | None = None,
        kms_key_arn: str | None = None,
        aws_region: str | None = None,
        clock: Callable[[], str] | None = None,
        expected_synthetic_subjects: int | None = None,
    ) -> None:
        self._raw_dir = raw_dir
        self._cfg = dataset_cfg
        self._source_type = source_type
        self._source_url = source_url
        self._ratings_csv_path = ratings_csv_path
        self._storage_port = storage_port
        self._kms_key_arn = kms_key_arn
        self._aws_region = aws_region
        self._clock = clock or _utc_now_iso
        self._expected_synthetic_subjects = expected_synthetic_subjects
        self._ratings_cache: dict[str, dict[int, CsvRatingEntry]] | None = None

    def channel_metadata(self) -> ChannelMetadata:
        """Return ordered DEAP canonical channel metadata."""
        return ChannelMetadata(
            names=tuple(ch.name for ch in self._cfg.channels),
            modalities=tuple(ch.modality for ch in self._cfg.channels),
            sample_rate_hz=self._cfg.sample_rate_hz,
            baseline_end_sample=self._cfg.baseline_sec * self._cfg.sample_rate_hz,
        )

    def _resolve_ratings_path(self) -> Path | None:
        if self._ratings_csv_path is not None:
            return self._ratings_csv_path
        candidate = self._raw_dir / "participant_ratings.csv"
        return candidate if candidate.is_file() else None

    def _validate_subject_count(self, count: int, location: str) -> None:
        if self._source_type == "synthetic":
            if not (self._cfg.min_synthetic_subjects <= count <= self._cfg.max_synthetic_subjects):
                msg = (
                    f"Synthetic subject count {count} outside "
                    f"[{self._cfg.min_synthetic_subjects}, {self._cfg.max_synthetic_subjects}]"
                )
                raise DataIngestionError(msg)
        elif count != self._cfg.expected_subjects:
            msg = (
                f"Expected {self._cfg.expected_subjects} DEAP .dat files in {location}, "
                f"found {count}"
            )
            raise DataIngestionError(msg)

    def _onboard_dry_run(
        self,
        source_path: Path | None,
        s3_uri: str | None,
    ) -> ProvenanceManifest:
        if self._ratings_csv_path is not None:
            if not self._ratings_csv_path.is_file():
                msg = f"Ratings CSV file not found: {self._ratings_csv_path}"
                raise DataIngestionError(msg)
            parse_participant_ratings_csv(
                self._ratings_csv_path,
                expected_trials=self._cfg.expected_trials_per_subject,
            )

        if self._source_url is not None:
            _validate_https_download_url(self._source_url, self._cfg.allowed_download_hosts)
            _require_deap_credentials()
            parsed = urlparse(self._source_url)
            mapping_mode: StimulusMappingMode = (
                "ratings_csv"
                if (self._ratings_csv_path is not None or self._cfg.require_stimulus_mapping)
                else "identity_override"
            )
            return ProvenanceManifest(
                dataset=self._cfg.name,
                version=self._cfg.version,
                onboarded_at_utc=self._clock(),
                source_type=self._source_type,
                source_label=f"{parsed.hostname}{parsed.path}",
                stimulus_mapping_mode=mapping_mode,
                file_count=self._cfg.expected_subjects,
                files={},
                s3_uri=s3_uri,
            )

        if source_path is not None and source_path.is_file() and source_path.suffix.lower() == ".zip":
            dat_names, has_ratings_in_zip = validate_deap_zip(source_path, self._cfg)
            if not dat_names:
                msg = f"No DEAP sXX.dat files found in {source_path}"
                raise DataIngestionError(msg)
            self._validate_subject_count(len(dat_names), str(source_path))
            has_ratings = self._ratings_csv_path is not None or has_ratings_in_zip
            if not has_ratings and self._cfg.require_stimulus_mapping:
                msg = (
                    f"Missing participant_ratings.csv in {source_path}. "
                    "Supply --ratings-csv or include participant_ratings.csv in the DEAP zip."
                )
                raise DataIngestionError(msg)
            zip_mapping: StimulusMappingMode = (
                "ratings_csv" if has_ratings else "identity_override"
            )
            return ProvenanceManifest(
                dataset=self._cfg.name,
                version=self._cfg.version,
                onboarded_at_utc=self._clock(),
                source_type=self._source_type,
                source_label=source_path.name,
                stimulus_mapping_mode=zip_mapping,
                file_count=len(dat_names),
                files={},
                s3_uri=s3_uri,
            )

        if source_path is None and self._source_type == "synthetic":
            synth_count = (
                self._expected_synthetic_subjects
                if self._expected_synthetic_subjects is not None
                else self._cfg.min_synthetic_subjects
            )
            self._validate_subject_count(synth_count, str(self._raw_dir))
            synth_mapping: StimulusMappingMode = (
                "ratings_csv" if self._cfg.require_stimulus_mapping else "identity_override"
            )
            return ProvenanceManifest(
                dataset=self._cfg.name,
                version=self._cfg.version,
                onboarded_at_utc=self._clock(),
                source_type=self._source_type,
                source_label=self._raw_dir.name,
                stimulus_mapping_mode=synth_mapping,
                file_count=synth_count,
                files={},
                s3_uri=s3_uri,
            )

        msg = f"Unsupported DEAP source path: {source_path}"
        raise DataIngestionError(msg)

    def onboard(
        self,
        source_path: Path | None,
        s3_uri: str | None,
        *,
        dry_run: bool = False,
    ) -> ProvenanceManifest:
        """Validate/unpack raw DEAP files, write provenance.json, and optionally sync to S3."""
        if dry_run and not (source_path is not None and source_path.is_dir()):
            if source_path is not None or self._source_url is not None or self._source_type == "synthetic":
                return self._onboard_dry_run(source_path, s3_uri)

        if not dry_run:
            self._raw_dir.mkdir(parents=True, exist_ok=True)
        source_label = self._raw_dir.name

        if self._source_url is not None:
            zip_dest = self._raw_dir / "data_preprocessed_python.zip"
            download_deap_archive(self._source_url, zip_dest, self._cfg)
            extract_deap_zip(zip_dest, self._raw_dir, self._cfg)
            parsed = urlparse(self._source_url)
            source_label = f"{parsed.hostname}{parsed.path}"
        elif source_path is not None:
            if source_path.is_file() and source_path.suffix.lower() == ".zip":
                extract_deap_zip(source_path, self._raw_dir, self._cfg)
                source_label = source_path.name
            elif source_path.is_dir():
                source_label = source_path.name
                self._raw_dir = source_path
            else:
                msg = f"Unsupported DEAP source path: {source_path}"
                raise DataIngestionError(msg)

        if self._ratings_csv_path is not None and self._ratings_csv_path.is_file():
            dest_ratings = self._raw_dir / "participant_ratings.csv"
            if not dry_run and self._ratings_csv_path.resolve() != dest_ratings.resolve():
                shutil.copy2(self._ratings_csv_path, dest_ratings)

        dat_files = sorted(
            path
            for path in self._raw_dir.iterdir()
            if path.is_file() and _SUBJECT_DAT_REGEX.fullmatch(path.name)
        )
        if not dat_files:
            msg = f"No DEAP sXX.dat files found in {self._raw_dir}"
            raise DataIngestionError(msg)

        self._validate_subject_count(len(dat_files), str(self._raw_dir))

        for dat_file in dat_files:
            if dat_file.stat().st_size == 0:
                msg = f"DEAP .dat file is empty: {dat_file}"
                raise DataIngestionError(msg)

        ratings_file = self._resolve_ratings_path()
        mapping_mode: StimulusMappingMode = "ratings_csv"
        if ratings_file is not None:
            parsed_ratings = parse_participant_ratings_csv(
                ratings_file,
                expected_trials=self._cfg.expected_trials_per_subject,
            )
            self._ratings_cache = parsed_ratings
        elif self._cfg.require_stimulus_mapping:
            msg = (
                f"Missing participant_ratings.csv in {self._raw_dir}. "
                "Supply --ratings-csv or include participant_ratings.csv in the DEAP zip."
            )
            raise DataIngestionError(msg)
        else:
            mapping_mode = "identity_override"

        files_map: dict[str, str] = {}
        for dat_file in dat_files:
            files_map[dat_file.name] = compute_sha256(dat_file)
        if ratings_file is not None and ratings_file.is_file():
            files_map["participant_ratings.csv"] = compute_sha256(ratings_file)

        manifest = ProvenanceManifest(
            dataset=self._cfg.name,
            version=self._cfg.version,
            onboarded_at_utc=self._clock(),
            source_type=self._source_type,
            source_label=source_label,
            stimulus_mapping_mode=mapping_mode,
            file_count=len(dat_files),
            files=dict(sorted(files_map.items())),
            s3_uri=s3_uri,
        )

        provenance_path = self._raw_dir / "provenance.json"
        if not dry_run:
            provenance_path.write_text(
                json.dumps(manifest.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )

        if s3_uri is not None and not dry_run:
            self._sync_to_s3(s3_uri, manifest, provenance_path)

        return manifest

    def _sync_to_s3(
        self,
        s3_uri: str,
        manifest: ProvenanceManifest,
        provenance_path: Path,
    ) -> None:
        if self._storage_port is None or not self._kms_key_arn or not self._aws_region:
            msg = "S3 sync requires storage_port, kms_key_arn, and aws_region"
            raise DataIngestionError(msg)

        bucket, prefix = _parse_s3_uri(s3_uri)
        files_to_sync = dict(manifest.files)
        files_to_sync["provenance.json"] = compute_sha256(provenance_path)

        for filename, local_sha in sorted(files_to_sync.items()):
            local_file = self._raw_dir / filename
            key = f"{prefix}/{filename}" if prefix else filename
            try:
                remote_sha = self._storage_port.head_object_sha256(
                    bucket,
                    key,
                    region=self._aws_region,
                )
                if remote_sha == local_sha:
                    continue
                self._storage_port.upload_object_kms(
                    S3ObjectUploadRequest(
                        bucket=bucket,
                        key=key,
                        kms_key_arn=self._kms_key_arn,
                        local_path=local_file,
                        sha256=local_sha,
                        region=self._aws_region,
                        max_bytes=self._cfg.max_zip_total_bytes,
                    )
                )
            except CloudInfraError as exc:
                msg = f"Idempotent S3 sync failed for {filename}: {exc}"
                raise DataIngestionError(msg) from exc

    def _load_ratings_map(self) -> dict[str, dict[int, CsvRatingEntry]] | None:
        if self._ratings_cache is not None:
            return self._ratings_cache
        ratings_file = self._resolve_ratings_path()
        if ratings_file is None:
            if self._cfg.require_stimulus_mapping:
                msg = f"Missing participant_ratings.csv in {self._raw_dir}"
                raise DataIngestionError(msg)
            return None
        self._ratings_cache = parse_participant_ratings_csv(
            ratings_file,
            expected_trials=self._cfg.expected_trials_per_subject,
        )
        return self._ratings_cache

    def load_subject(self, subject_id: str) -> SubjectRecord:
        """Load one DEAP .dat file, slice 34 target channels as float32, and map stimulus_id."""
        dat_path = self._raw_dir / f"{subject_id}.dat"
        data, labels = load_deap_dat_file(dat_path)

        expected_trials = self._cfg.expected_trials_per_subject
        expected_samples = self._cfg.expected_samples_per_trial
        if data.ndim != 3 or data.shape[0] != expected_trials or data.shape[2] != expected_samples:
            msg = (
                f"{dat_path} data shape {data.shape} invalid; expected "
                f"({expected_trials}, >=39, {expected_samples})"
            )
            raise DataIngestionError(msg)
        if labels.shape != (expected_trials, 4):
            msg = f"{dat_path} labels shape {labels.shape} != ({expected_trials}, 4)"
            raise DataIngestionError(msg)

        channel_indices = [ch.raw_index for ch in self._cfg.channels]
        if max(channel_indices) >= data.shape[1]:
            msg = (
                f"{dat_path} has {data.shape[1]} channels, need index {max(channel_indices)}"
            )
            raise DataIngestionError(msg)

        sliced = np.asarray(data[:, channel_indices, :], dtype=np.float32)

        ratings_map = self._load_ratings_map()
        subj_ratings = ratings_map.get(subject_id) if ratings_map is not None else None
        if ratings_map is not None and subj_ratings is None:
            msg = f"participant_ratings.csv missing entries for subject {subject_id}"
            raise DataIngestionError(msg)

        trial_ratings: list[TrialRating] = []
        for trial_idx in range(expected_trials):
            valence, arousal, dominance, liking = (
                float(labels[trial_idx, 0]),
                float(labels[trial_idx, 1]),
                float(labels[trial_idx, 2]),
                float(labels[trial_idx, 3]),
            )
            if subj_ratings is not None:
                entry = subj_ratings[trial_idx]
                atol = self._cfg.ratings_match_atol
                # Some DEAP data_preprocessed_python .dat files store Valence/Arousal as
                # (9.0 - rating) on high-rating trials (which can even produce 0.0 < sam_min),
                # while participant_ratings.csv retains the true [1.0, 9.0] SAM ratings.
                # Accept either exact match or (9.0 - csv) for Valence/Arousal, and use the
                # authoritative participant_ratings.csv values for downstream TrialRating.
                for rating_name, dat_val, csv_val, allow_nine_complement in (
                    ("Valence", valence, entry.valence, True),
                    ("Arousal", arousal, entry.arousal, True),
                    ("Dominance", dominance, entry.dominance, False),
                    ("Liking", liking, entry.liking, False),
                ):
                    matches_direct = abs(dat_val - csv_val) <= atol
                    matches_inverted = (
                        allow_nine_complement and abs(dat_val - (9.0 - csv_val)) <= atol
                    )
                    if not (matches_direct or matches_inverted):
                        msg = (
                            f"Rating mismatch for {subject_id} trial_idx={trial_idx} "
                            f"{rating_name}: .dat={dat_val} vs csv={csv_val}"
                        )
                        raise DataIngestionError(msg)
                valence = entry.valence
                arousal = entry.arousal
                dominance = entry.dominance
                liking = entry.liking
                stimulus_id = entry.stimulus_id
            else:
                stimulus_id = trial_idx + 1

            trial_ratings.append(
                TrialRating(
                    trial_idx=trial_idx,
                    stimulus_id=stimulus_id,
                    valence=valence,
                    arousal=arousal,
                    dominance=dominance,
                    liking=liking,
                )
            )

        return SubjectRecord(
            subject_id=subject_id,
            signals=sliced,
            ratings=tuple(trial_ratings),
        )
