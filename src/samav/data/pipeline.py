"""End-to-end streaming DEAP canonicalization pipeline with atomic swap and locking."""

import json
import os
import shutil
import socket
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Final, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from samav.cloud.ports import ObjectStoragePort
from samav.config.schema import DatasetConfig, SamavConfig
from samav.data.adapters.deap import DeapAdapter, resolve_s3_config_from_env_or_terraform
from samav.data.adapters.deap_synthetic import generate_synthetic_deap_raw
from samav.data.concordance import TrialLabelInput, compute_loso_concordance
from samav.data.labels import map_sam_labels
from samav.data.schemas import (
    DatasetAuditReport,
    ManifestRow,
    ProvenanceManifest,
    Quadrant,
    S3SyncStatus,
    SourceType,
)
from samav.data.verifier import (
    inspect_window_health,
    utc_now_iso,
    verify_dataset,
    write_manifest_table,
)
from samav.data.windowing import compute_window_slices
from samav.errors import DataIngestionError
from samav.tracking.mlflow_client import TrackedRunRequest, TrackingBackend, mlflow_run
from samav.utils.provenance import get_git_sha, hash_config

_LOCK_FILENAME: Final[str] = ".pipeline.lock"
_LOCK_RETRY_SECONDS: Final[float] = 0.25


@dataclass(frozen=True, slots=True)
class _PendingWindow:
    """Staged per-window record before LOSO concordance fields are attached."""

    dataset: str
    subject_id: str
    stimulus_id: int
    trial_idx: int
    window_idx: int
    signal_path: str
    start_sample: int
    end_sample: int
    baseline_end_sample: int
    sample_rate_hz: int
    valence_raw: float
    arousal_raw: float
    dominance_raw: float
    liking_raw: float
    valence_bin: Literal[0, 1]
    arousal_bin: Literal[0, 1]
    quadrant: Quadrant
    is_neutral_valence: bool
    is_neutral_arousal: bool
    is_valid_signal: bool


class DeapPipelineRequest(BaseModel):
    """Validated inputs for running the DEAP canonicalization pipeline."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    config: SamavConfig
    data_dir: Path | None = None
    raw_dir: Path | None = None
    processed_dir: Path | None = None
    source_path: Path | None = None
    source_url: str | None = None
    ratings_csv_path: Path | None = None
    synthetic: bool = False
    subjects: int = Field(default=32, ge=2, le=32)
    allow_source_type_change: bool = False
    allow_invalid_windows: bool = False
    skip_cloud: bool = False
    skip_dvc: bool = False
    dry_run: bool = False
    raw_bucket: str | None = None
    kms_key_arn: str | None = None
    region: str | None = None


class DeapPipelineResult(BaseModel):
    """Structured result returned by run_deap_pipeline."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    raw_dir: Path
    processed_dir: Path
    provenance: ProvenanceManifest
    audit_report: DatasetAuditReport
    mlflow_run_id: str | None = None


def _resolve_dataset_config(config: SamavConfig) -> DatasetConfig:
    if config.dataset is None:
        msg = "SamavConfig.dataset is required for DEAP pipeline execution"
        raise DataIngestionError(msg)
    return config.dataset


def _resolve_roots(request: DeapPipelineRequest, dataset_cfg: DatasetConfig) -> tuple[Path, Path]:
    base_data_dir = request.data_dir if request.data_dir is not None else request.config.paths.data_dir
    if request.synthetic:
        raw_dir = request.raw_dir or (base_data_dir / dataset_cfg.synthetic_raw_subdir)
        processed_dir = request.processed_dir or (
            base_data_dir / dataset_cfg.synthetic_processed_subdir
        )
    else:
        raw_dir = request.raw_dir or (base_data_dir / dataset_cfg.raw_subdir)
        processed_dir = request.processed_dir or (base_data_dir / dataset_cfg.processed_subdir)
    return raw_dir, processed_dir


def _is_same_host_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _try_recover_stale_lock(
    lock_path: Path,
    *,
    stale_ttl_seconds: int,
    warnings: list[str],
) -> bool:
    """Remove a stale lockfile if older than TTL or owned by a dead same-host PID."""
    try:
        payload = json.loads(lock_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False

    if not isinstance(payload, dict):
        return False

    created_raw = payload.get("created_at_utc")
    owner_host = payload.get("host")
    owner_pid = payload.get("pid")
    is_stale = False

    if isinstance(created_raw, str):
        try:
            created_dt = datetime.fromisoformat(created_raw)
            age_sec = (datetime.now(tz=UTC) - created_dt).total_seconds()
            if age_sec > stale_ttl_seconds:
                is_stale = True
        except ValueError:
            pass

    if (
        not is_stale
        and owner_host == socket.gethostname()
        and isinstance(owner_pid, int)
        and not isinstance(owner_pid, bool)
        and not _is_same_host_pid_alive(owner_pid)
    ):
        is_stale = True

    if is_stale:
        try:
            lock_path.unlink()
            warnings.append(f"Recovered stale pipeline lock: {lock_path}")
            return True
        except OSError:
            return False
    return False


@contextmanager
def _pipeline_lock(
    processed_dir: Path,
    *,
    timeout_seconds: int,
    stale_ttl_seconds: int,
    warnings: list[str],
) -> Iterator[Path]:
    """Cross-platform O_CREAT | O_EXCL lockfile with bounded wait and stale recovery."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    lock_path = processed_dir / _LOCK_FILENAME
    deadline = time.monotonic() + timeout_seconds
    acquired = False

    while not acquired:
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            if _try_recover_stale_lock(
                lock_path,
                stale_ttl_seconds=stale_ttl_seconds,
                warnings=warnings,
            ):
                continue
            if time.monotonic() >= deadline:
                msg = (
                    f"Pipeline is locked by another process ({lock_path}). "
                    "Wait for it to finish or remove the stale lockfile."
                )
                raise DataIngestionError(msg) from None
            time.sleep(_LOCK_RETRY_SECONDS)
        else:
            try:
                lock_payload = {
                    "pid": os.getpid(),
                    "host": socket.gethostname(),
                    "created_at_utc": utc_now_iso(),
                }
                os.write(fd, json.dumps(lock_payload).encode("utf-8"))
            finally:
                os.close(fd)
            acquired = True

    try:
        yield lock_path
    finally:
        try:
            lock_path.unlink()
        except FileNotFoundError:
            pass


def _check_source_type_guard(
    processed_dir: Path,
    incoming_source_type: SourceType,
    *,
    allow_change: bool,
) -> None:
    report_path = processed_dir / "audit_report.json"
    if not report_path.is_file() or report_path.is_symlink():
        return
    try:
        existing = DatasetAuditReport.model_validate_json(report_path.read_text(encoding="utf-8"))
    except (OSError, ValidationError):
        return

    if existing.source_type != incoming_source_type and not allow_change:
        msg = (
            f"Refusing to overwrite {processed_dir} containing source_type={existing.source_type!r} "
            f"with source_type={incoming_source_type!r}. Pass --allow-source-type-change to override."
        )
        raise DataIngestionError(msg)


def _create_default_storage_port() -> ObjectStoragePort:
    from samav.cloud.aws_adapter import AwsObjectStorageAdapter

    return AwsObjectStorageAdapter()


def _log_audit_to_mlflow(
    config: SamavConfig,
    audit_report: DatasetAuditReport,
    audit_report_path: Path,
    *,
    tracking_backend: TrackingBackend | None,
) -> str | None:
    if config.tracking is None:
        return None
    tags = {
        "dataset_name": audit_report.dataset,
        "dataset_version": audit_report.version,
        "dataset_source_type": audit_report.source_type,
    }
    request = TrackedRunRequest(
        config=config,
        run_name=f"deap-canon-{audit_report.source_type}",
        tags=tags,
    )
    with mlflow_run(request, backend=tracking_backend) as handle:
        metrics: dict[str, float] = {
            "actual_subjects": float(audit_report.actual_subjects),
            "actual_windows": float(audit_report.actual_windows),
            "manifest_bytes": float(audit_report.manifest_bytes),
            "nan_inf_count": float(audit_report.nan_inf_count),
            "flatline_channel_count": float(audit_report.flatline_channel_count),
            "invalid_signal_windows": float(audit_report.invalid_signal_windows),
            "neutral_valence_ratio": float(audit_report.neutral_valence_ratio),
            "neutral_arousal_ratio": float(audit_report.neutral_arousal_ratio),
            "concordant_ratio": float(audit_report.concordant_ratio),
        }
        for quad, count in sorted(audit_report.quadrant_counts.items()):
            metrics[f"quadrant_{quad.lower()}_count"] = float(count)
        handle.log_metrics(metrics)
        if audit_report_path.is_file():
            handle.log_artifact(audit_report_path, artifact_path="audit")
        return handle.summary.run_id


def run_deap_pipeline(
    request: DeapPipelineRequest,
    *,
    storage_port: ObjectStoragePort | None = None,
    tracking_backend: TrackingBackend | None = None,
    clock: Callable[[], str] | None = None,
) -> DeapPipelineResult:
    """Execute end-to-end DEAP onboarding, streaming canonicalization, verification, and sync."""
    dataset_cfg = _resolve_dataset_config(request.config)
    now_fn = clock or utc_now_iso

    if request.synthetic and not (
        dataset_cfg.min_synthetic_subjects
        <= request.subjects
        <= dataset_cfg.max_synthetic_subjects
    ):
        msg = (
            f"--subjects ({request.subjects}) outside "
            f"[{dataset_cfg.min_synthetic_subjects}, {dataset_cfg.max_synthetic_subjects}]"
        )
        raise DataIngestionError(msg)

    raw_dir, processed_dir = _resolve_roots(request, dataset_cfg)
    incoming_source_type: SourceType = (
        "synthetic"
        if request.synthetic
        else ("auth_url" if request.source_url is not None else "local_zip")
    )
    warnings: list[str] = []

    with _pipeline_lock(
        processed_dir,
        timeout_seconds=dataset_cfg.lock_timeout_seconds,
        stale_ttl_seconds=dataset_cfg.stale_lock_ttl_seconds,
        warnings=warnings,
    ):
        _check_source_type_guard(
            processed_dir,
            incoming_source_type,
            allow_change=request.allow_source_type_change,
        )

        git_sha = get_git_sha()
        config_hash = hash_config(request.config)

        # Resolve optional S3 cloud config (never for synthetic or --skip-cloud).
        s3_uri: str | None = None
        kms_key_arn: str | None = None
        aws_region: str | None = None
        s3_status: S3SyncStatus = "skipped"
        active_storage_port = storage_port

        if not request.skip_cloud and not request.synthetic:
            bucket, kms_key_arn, aws_region = resolve_s3_config_from_env_or_terraform(
                raw_bucket=request.raw_bucket,
                kms_key_arn=request.kms_key_arn,
                region=request.region,
                timeout_seconds=dataset_cfg.terraform_timeout_seconds,
            )
            s3_uri = f"s3://{bucket}/{dataset_cfg.raw_s3_prefix}"
            s3_status = "dry_run" if request.dry_run else "synced"
            if not request.dry_run and active_storage_port is None:
                active_storage_port = _create_default_storage_port()
        elif request.dry_run:
            s3_status = "dry_run"

        # Step 0: Onboard raw files & write provenance.json.
        if request.synthetic and not request.dry_run:
            generate_synthetic_deap_raw(
                raw_dir,
                dataset_cfg,
                num_subjects=request.subjects,
                seed=request.config.seed,
            )

        adapter = DeapAdapter(
            raw_dir=raw_dir,
            dataset_cfg=dataset_cfg,
            source_type=incoming_source_type,
            source_url=request.source_url,
            ratings_csv_path=request.ratings_csv_path,
            storage_port=active_storage_port,
            kms_key_arn=kms_key_arn,
            aws_region=aws_region,
            clock=now_fn,
            expected_synthetic_subjects=request.subjects if request.synthetic else None,
        )
        provenance = adapter.onboard(
            source_path=None if (request.synthetic or request.source_url) else request.source_path,
            s3_uri=s3_uri,
            dry_run=request.dry_run,
        )

        if request.dry_run:
            dry_report = DatasetAuditReport(
                dataset=dataset_cfg.name,
                version=dataset_cfg.version,
                source_type=incoming_source_type,
                generated_at_utc=now_fn(),
                git_sha=git_sha,
                config_hash=config_hash,
                expected_subjects=provenance.file_count,
                actual_subjects=0,
                expected_windows=0,
                actual_windows=0,
                manifest_bytes=0,
                schema_valid=True,
                nan_inf_count=0,
                flatline_channel_count=0,
                invalid_signal_windows=0,
                quadrant_counts={"HAHV": 0, "HALV": 0, "LAHV": 0, "LALV": 0},
                neutral_valence_count=0,
                neutral_arousal_count=0,
                neutral_valence_ratio=0.0,
                neutral_arousal_ratio=0.0,
                concordant_window_count=0,
                concordant_ratio=0.0,
                dvc_status="skipped",
                s3_raw_sync_status=s3_status,
                passed=True,
                errors=(),
                warnings=("Dry run requested; no canonical files written.",),
            )
            return DeapPipelineResult(
                raw_dir=raw_dir,
                processed_dir=processed_dir,
                provenance=provenance,
                audit_report=dry_report,
                mlflow_run_id=None,
            )

        # Step 1: Streaming single-subject build into sibling staging dir.
        channel_meta = adapter.channel_metadata()
        window_slices = compute_window_slices(
            total_samples=dataset_cfg.expected_samples_per_trial,
            baseline_end_sample=channel_meta.baseline_end_sample,
            sample_rate_hz=channel_meta.sample_rate_hz,
            window_sec=dataset_cfg.window_sec,
            step_sec=dataset_cfg.step_sec,
        )

        staging_dir = processed_dir / f".staging-{uuid.uuid4().hex}"
        staging_signals_dir = staging_dir / "signals"
        staging_signals_dir.mkdir(parents=True, exist_ok=True)

        subject_ids = sorted(
            name.removesuffix(".dat") for name in provenance.files if name.endswith(".dat")
        )
        trial_inputs: list[TrialLabelInput] = []
        pending_windows: list[_PendingWindow] = []

        try:
            channel_names_arr = np.asarray(channel_meta.names, dtype="<U16")
            channel_modalities_arr = np.asarray(channel_meta.modalities, dtype="<U8")
            sr_arr = np.int32(channel_meta.sample_rate_hz)
            baseline_arr = np.int32(channel_meta.baseline_end_sample)

            for subject_id in subject_ids:
                record = adapter.load_subject(subject_id)
                rel_signal_path = f"signals/{subject_id}.npz"
                out_npz = staging_dir / rel_signal_path
                np.savez_compressed(
                    out_npz,
                    signals=record.signals,
                    channel_names=channel_names_arr,
                    channel_modalities=channel_modalities_arr,
                    sample_rate_hz=sr_arr,
                    baseline_end_sample=baseline_arr,
                )

                for rating in sorted(record.ratings, key=lambda item: item.trial_idx):
                    mapped = map_sam_labels(
                        rating.valence,
                        rating.arousal,
                        cutoff=dataset_cfg.sam_cutoff,
                        high_inclusive=dataset_cfg.sam_high_inclusive,
                        neutral_low=dataset_cfg.neutral_band_low,
                        neutral_high=dataset_cfg.neutral_band_high,
                        sam_min=dataset_cfg.sam_min,
                        sam_max=dataset_cfg.sam_max,
                    )
                    trial_inputs.append(
                        TrialLabelInput(
                            subject_id=subject_id,
                            stimulus_id=rating.stimulus_id,
                            valence_raw=mapped.valence_raw,
                            arousal_raw=mapped.arousal_raw,
                            quadrant=mapped.quadrant,
                        )
                    )
                    dom_f32 = float(np.float32(rating.dominance))
                    lik_f32 = float(np.float32(rating.liking))
                    baseline_slice = record.signals[
                        rating.trial_idx, :, : channel_meta.baseline_end_sample
                    ]

                    for wslice in window_slices:
                        window_slice = record.signals[
                            rating.trial_idx, :, wslice.start_sample : wslice.end_sample
                        ]
                        _, _, is_valid = inspect_window_health(
                            baseline_slice,
                            window_slice,
                            flatline_std_epsilon=dataset_cfg.flatline_std_epsilon,
                        )
                        pending_windows.append(
                            _PendingWindow(
                                dataset=dataset_cfg.name,
                                subject_id=subject_id,
                                stimulus_id=rating.stimulus_id,
                                trial_idx=rating.trial_idx,
                                window_idx=wslice.window_idx,
                                signal_path=rel_signal_path,
                                start_sample=wslice.start_sample,
                                end_sample=wslice.end_sample,
                                baseline_end_sample=channel_meta.baseline_end_sample,
                                sample_rate_hz=channel_meta.sample_rate_hz,
                                valence_raw=mapped.valence_raw,
                                arousal_raw=mapped.arousal_raw,
                                dominance_raw=dom_f32,
                                liking_raw=lik_f32,
                                valence_bin=mapped.valence_bin,
                                arousal_bin=mapped.arousal_bin,
                                quadrant=mapped.quadrant,
                                is_neutral_valence=mapped.is_neutral_valence,
                                is_neutral_arousal=mapped.is_neutral_arousal,
                                is_valid_signal=is_valid,
                            )
                        )

            # Step 2: Concordance, manifest write & staging verification.
            concordance_map = compute_loso_concordance(
                trial_inputs,
                cutoff=dataset_cfg.sam_cutoff,
                high_inclusive=dataset_cfg.sam_high_inclusive,
            )

            pending_windows.sort(
                key=lambda row: (row.subject_id, row.trial_idx, row.window_idx)
            )
            manifest_rows: list[ManifestRow] = []
            for window_id, raw_row in enumerate(pending_windows):
                conc = concordance_map[(raw_row.subject_id, raw_row.stimulus_id)]
                manifest_rows.append(
                    ManifestRow(
                        window_id=window_id,
                        dataset=raw_row.dataset,
                        subject_id=raw_row.subject_id,
                        stimulus_id=raw_row.stimulus_id,
                        trial_idx=raw_row.trial_idx,
                        window_idx=raw_row.window_idx,
                        signal_path=raw_row.signal_path,
                        start_sample=raw_row.start_sample,
                        end_sample=raw_row.end_sample,
                        baseline_end_sample=raw_row.baseline_end_sample,
                        sample_rate_hz=raw_row.sample_rate_hz,
                        valence_raw=raw_row.valence_raw,
                        arousal_raw=raw_row.arousal_raw,
                        dominance_raw=raw_row.dominance_raw,
                        liking_raw=raw_row.liking_raw,
                        valence_bin=raw_row.valence_bin,
                        arousal_bin=raw_row.arousal_bin,
                        quadrant=raw_row.quadrant,
                        is_neutral_valence=raw_row.is_neutral_valence,
                        is_neutral_arousal=raw_row.is_neutral_arousal,
                        is_valid_signal=raw_row.is_valid_signal,
                        audit_consensus_valence=conc.audit_consensus_valence,
                        audit_consensus_arousal=conc.audit_consensus_arousal,
                        audit_consensus_quadrant=conc.audit_consensus_quadrant,
                        audit_is_concordant=conc.audit_is_concordant,
                        audit_consensus_agreement_ratio=conc.audit_consensus_agreement_ratio,
                    )
                )

            staged_manifest_path = staging_dir / "manifest.parquet"
            write_manifest_table(manifest_rows, staged_manifest_path)

            audit_report = verify_dataset(
                staging_dir,
                dataset_cfg,
                strict_full=False,
                allow_invalid_windows=request.allow_invalid_windows,
                check_dvc=not request.skip_dvc,
                source_type_override=incoming_source_type,
                expected_subjects_override=len(subject_ids),
                git_sha=git_sha,
                config_hash=config_hash,
                now_utc=now_fn,
            )
            merged_warnings = tuple(dict.fromkeys([*warnings, *audit_report.warnings]))
            audit_report = audit_report.model_copy(
                update={
                    "s3_raw_sync_status": s3_status,
                    "warnings": merged_warnings,
                }
            )
            staged_audit_path = staging_dir / "audit_report.json"
            staged_audit_path.write_text(
                json.dumps(audit_report.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )

            # Step 3: Atomic swap into processed_dir only when verification passes.
            if audit_report.passed:
                dest_signals_dir = processed_dir / "signals"
                dest_signals_dir.mkdir(parents=True, exist_ok=True)
                active_npz_names: set[str] = set()
                for subject_id in subject_ids:
                    npz_name = f"{subject_id}.npz"
                    active_npz_names.add(npz_name)
                    os.replace(staging_signals_dir / npz_name, dest_signals_dir / npz_name)

                os.replace(staged_manifest_path, processed_dir / "manifest.parquet")
                os.replace(staged_audit_path, processed_dir / "audit_report.json")

                for old_npz in dest_signals_dir.glob("s*.npz"):
                    if old_npz.name not in active_npz_names:
                        old_npz.unlink()
        finally:
            if staging_dir.exists():
                shutil.rmtree(staging_dir, ignore_errors=True)

        # Step 4: Optional MLflow audit logging.
        mlflow_run_id: str | None = None
        if audit_report.passed and not request.skip_cloud and not request.synthetic:
            mlflow_run_id = _log_audit_to_mlflow(
                request.config,
                audit_report,
                processed_dir / "audit_report.json",
                tracking_backend=tracking_backend,
            )

        return DeapPipelineResult(
            raw_dir=raw_dir,
            processed_dir=processed_dir,
            provenance=provenance,
            audit_report=audit_report,
            mlflow_run_id=mlflow_run_id,
        )
