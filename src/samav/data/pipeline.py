"""End-to-end streaming DEAP canonicalization pipeline with atomic swap and locking."""

import json
import os
import shutil
import urllib.request
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from samav.cloud.ports import ObjectStoragePort
from samav.config.schema import DatasetConfig, SamavConfig
from samav.data.adapters.deap import DeapAdapter, resolve_s3_config_from_env_or_terraform
from samav.data.adapters.deap_synthetic import generate_synthetic_deap_raw
from samav.data.adapters.dens import DensAdapter
from samav.data.adapters.dens_synthetic import generate_synthetic_dens_raw
from samav.data.concordance import TrialLabelInput, compute_loso_concordance
from samav.data.labels import map_sam_labels
from samav.data.schemas import (
    DatasetAuditReport,
    DensDryRunPlan,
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
from samav.utils.locking import pipeline_lock
from samav.utils.provenance import get_git_sha, hash_config

_LOCK_FILENAME: Final[str] = ".pipeline.lock"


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


class DensPipelineRequest(BaseModel):
    """Validated inputs for running the DENS canonicalization pipeline."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    config: SamavConfig
    data_dir: Path | None = None
    raw_dir: Path | None = None
    processed_dir: Path | None = None
    source_path: Path | None = None
    fetch_openneuro: bool = False
    synthetic: bool = False
    subjects: int = Field(default=4, ge=2, le=34)
    allow_source_type_change: bool = False
    allow_invalid_windows: bool = False
    skip_cloud: bool = False
    skip_dvc: bool = False
    dry_run: bool = False
    raw_bucket: str | None = None
    kms_key_arn: str | None = None
    region: str | None = None


class DensPipelineResult(BaseModel):
    """Structured result returned by run_dens_pipeline."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    raw_dir: Path
    processed_dir: Path
    provenance: ProvenanceManifest
    audit_report: DatasetAuditReport | None = None
    dry_run_plan: DensDryRunPlan | None = None
    mlflow_run_id: str | None = None

    @model_validator(mode="after")
    def _validate_exclusive_output(self) -> "DensPipelineResult":
        if (self.audit_report is None) == (self.dry_run_plan is None):
            msg = "Exactly one of audit_report or dry_run_plan must be populated"
            raise ValueError(msg)
        return self


def _resolve_dataset_config(config: SamavConfig) -> DatasetConfig:
    if config.dataset is None:
        msg = "SamavConfig.dataset is required for DEAP pipeline execution"
        raise DataIngestionError(msg)
    return config.dataset


def _resolve_roots_common(
    *,
    config: SamavConfig,
    dataset_cfg: DatasetConfig,
    data_dir: Path | None,
    raw_dir: Path | None,
    processed_dir: Path | None,
    synthetic: bool,
) -> tuple[Path, Path]:
    base_data_dir = data_dir if data_dir is not None else config.paths.data_dir
    if synthetic:
        resolved_raw = raw_dir or (base_data_dir / dataset_cfg.synthetic_raw_subdir)
        resolved_proc = processed_dir or (base_data_dir / dataset_cfg.synthetic_processed_subdir)
    else:
        resolved_raw = raw_dir or (base_data_dir / dataset_cfg.raw_subdir)
        resolved_proc = processed_dir or (base_data_dir / dataset_cfg.processed_subdir)
    return resolved_raw, resolved_proc


def _resolve_roots(request: DeapPipelineRequest, dataset_cfg: DatasetConfig) -> tuple[Path, Path]:
    return _resolve_roots_common(
        config=request.config,
        dataset_cfg=dataset_cfg,
        data_dir=request.data_dir,
        raw_dir=request.raw_dir,
        processed_dir=request.processed_dir,
        synthetic=request.synthetic,
    )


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
    provenance: ProvenanceManifest | None = None,
    provenance_path: Path | None = None,
    run_name_prefix: str = "deap-canon",
) -> str | None:
    if config.tracking is None:
        return None
    tags: dict[str, str] = {
        "dataset_name": audit_report.dataset,
        "dataset_version": audit_report.version,
        "dataset_source_type": audit_report.source_type,
    }
    if provenance is not None:
        if provenance.license:
            tags["dataset_license"] = provenance.license
        if provenance.cardiac_source:
            tags["cardiac_source"] = provenance.cardiac_source
    request = TrackedRunRequest(
        config=config,
        run_name=f"{run_name_prefix}-{audit_report.source_type}",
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
        if audit_report.unique_stimuli is not None:
            metrics["unique_stimuli"] = float(audit_report.unique_stimuli)
        if audit_report.min_subjects_per_stimulus is not None:
            metrics["min_subjects_per_stimulus"] = float(audit_report.min_subjects_per_stimulus)
        if audit_report.min_trials_per_subject is not None:
            metrics["min_trials_per_subject"] = float(audit_report.min_trials_per_subject)
        if audit_report.max_trials_per_subject is not None:
            metrics["max_trials_per_subject"] = float(audit_report.max_trials_per_subject)
        if audit_report.excluded_subjects_count > 0:
            metrics["excluded_subjects_count"] = float(audit_report.excluded_subjects_count)
        if audit_report.dropped_trials_count > 0:
            metrics["dropped_trials_count"] = float(audit_report.dropped_trials_count)
        for quad, count in sorted(audit_report.quadrant_counts.items()):
            metrics[f"quadrant_{quad.lower()}_count"] = float(count)
        handle.log_metrics(metrics)
        if audit_report_path.is_file():
            handle.log_artifact(audit_report_path, artifact_path="audit")
        if provenance_path is not None and provenance_path.is_file():
            handle.log_artifact(provenance_path, artifact_path="audit")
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

    with pipeline_lock(
        processed_dir / _LOCK_FILENAME,
        timeout_seconds=dataset_cfg.lock_timeout_seconds,
        stale_ttl_seconds=dataset_cfg.stale_lock_ttl_seconds,
        warnings=warnings,
        error_cls=DataIngestionError,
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


def _stage_and_promote_subjects(
    *,
    adapter: DensAdapter,
    dataset_cfg: DatasetConfig,
    processed_dir: Path,
    subject_ids: list[str],
    incoming_source_type: SourceType,
    s3_status: S3SyncStatus,
    provenance: ProvenanceManifest,
    allow_invalid_windows: bool,
    check_dvc: bool,
    git_sha: str,
    config_hash: str,
    warnings: list[str],
    now_fn: Callable[[], str],
) -> DatasetAuditReport:
    """Stream subjects into staging, verify, and atomically swap into processed_dir."""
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
            np.savez(
                staging_dir / rel_signal_path,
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

        concordance_map = compute_loso_concordance(
            trial_inputs,
            cutoff=dataset_cfg.sam_cutoff,
            high_inclusive=dataset_cfg.sam_high_inclusive,
        )
        pending_windows.sort(key=lambda row: (row.subject_id, row.trial_idx, row.window_idx))
        manifest_rows = [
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
                audit_consensus_valence=concordance_map[
                    (raw_row.subject_id, raw_row.stimulus_id)
                ].audit_consensus_valence,
                audit_consensus_arousal=concordance_map[
                    (raw_row.subject_id, raw_row.stimulus_id)
                ].audit_consensus_arousal,
                audit_consensus_quadrant=concordance_map[
                    (raw_row.subject_id, raw_row.stimulus_id)
                ].audit_consensus_quadrant,
                audit_is_concordant=concordance_map[
                    (raw_row.subject_id, raw_row.stimulus_id)
                ].audit_is_concordant,
                audit_consensus_agreement_ratio=concordance_map[
                    (raw_row.subject_id, raw_row.stimulus_id)
                ].audit_consensus_agreement_ratio,
            )
            for window_id, raw_row in enumerate(pending_windows)
        ]

        staged_manifest_path = staging_dir / "manifest.parquet"
        write_manifest_table(manifest_rows, staged_manifest_path)

        audit_report = verify_dataset(
            staging_dir,
            dataset_cfg,
            strict_full=False,
            allow_invalid_windows=allow_invalid_windows,
            check_dvc=False,
            source_type_override=incoming_source_type,
            expected_subjects_override=len(subject_ids),
            git_sha=git_sha,
            config_hash=config_hash,
            now_utc=now_fn,
        )
        dropped_total = len(provenance.dropped_trials) + len(adapter.runtime_dropped_trials)
        merged_warnings = tuple(dict.fromkeys([*warnings, *audit_report.warnings]))
        audit_report = audit_report.model_copy(
            update={
                "s3_raw_sync_status": s3_status,
                "excluded_subjects_count": len(provenance.excluded_subjects),
                "dropped_trials_count": dropped_total,
                "warnings": merged_warnings,
            }
        )
        staged_audit_path = staging_dir / "audit_report.json"
        staged_audit_path.write_text(
            json.dumps(audit_report.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

        if audit_report.passed:
            dest_signals_dir = processed_dir / "signals"
            dest_signals_dir.mkdir(parents=True, exist_ok=True)
            backup_dir = processed_dir / f".backup-{uuid.uuid4().hex}"
            backup_signals_dir = backup_dir / "signals"
            active_npz_names = {f"{sid}.npz" for sid in subject_ids}
            old_npz_files = [
                p for p in sorted(dest_signals_dir.glob("s*.npz"))
                if p.name not in active_npz_names
            ]
            moved_from_dest: list[tuple[Path, Path]] = []
            created_in_dest: list[Path] = []
            try:
                backup_signals_dir.mkdir(parents=True, exist_ok=True)
                for sid in subject_ids:
                    dest_npz = dest_signals_dir / f"{sid}.npz"
                    if dest_npz.exists():
                        bak_npz = backup_signals_dir / dest_npz.name
                        os.replace(dest_npz, bak_npz)
                        moved_from_dest.append((bak_npz, dest_npz))
                    else:
                        created_in_dest.append(dest_npz)
                    os.replace(staging_signals_dir / dest_npz.name, dest_npz)

                for meta_name, staged_src in (
                    ("manifest.parquet", staged_manifest_path),
                    ("audit_report.json", staged_audit_path),
                ):
                    dest_meta = processed_dir / meta_name
                    if dest_meta.exists():
                        bak_meta = backup_dir / meta_name
                        os.replace(dest_meta, bak_meta)
                        moved_from_dest.append((bak_meta, dest_meta))
                    else:
                        created_in_dest.append(dest_meta)
                    os.replace(staged_src, dest_meta)

                for old_npz in old_npz_files:
                    bak_old = backup_signals_dir / old_npz.name
                    os.replace(old_npz, bak_old)
                    moved_from_dest.append((bak_old, old_npz))
            except Exception:
                for created_path in reversed(created_in_dest):
                    if created_path.exists():
                        created_path.unlink(missing_ok=True)
                for bak_path, orig_path in reversed(moved_from_dest):
                    if bak_path.exists():
                        os.replace(bak_path, orig_path)
                raise
            finally:
                if backup_dir.exists():
                    shutil.rmtree(backup_dir, ignore_errors=True)
    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)

    if audit_report.passed and check_dvc:
        from samav.data.verifier import check_dvc_status

        dvc_status, dvc_warning = check_dvc_status(
            processed_dir,
            timeout_seconds=dataset_cfg.dvc_status_timeout_seconds,
        )
        post_warnings = tuple(
            dict.fromkeys(
                [*audit_report.warnings, *([dvc_warning] if dvc_warning else [])]
            )
        )
        audit_report = audit_report.model_copy(
            update={"dvc_status": dvc_status, "warnings": post_warnings}
        )
        (processed_dir / "audit_report.json").write_text(
            json.dumps(audit_report.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    return audit_report


def run_dens_pipeline(
    request: DensPipelineRequest,
    *,
    storage_port: ObjectStoragePort | None = None,
    tracking_backend: TrackingBackend | None = None,
    opener: urllib.request.OpenerDirector | None = None,
    clock: Callable[[], str] | None = None,
) -> DensPipelineResult:
    """Execute end-to-end DENS onboarding, CAR canonicalization, verification, and sync."""
    dataset_cfg = _resolve_dataset_config(request.config)
    now_fn = clock or utc_now_iso

    modes_selected = sum(
        (request.source_path is not None, request.fetch_openneuro, request.synthetic)
    )
    if modes_selected > 1:
        msg = "Specify at most one of --source, --fetch-openneuro, or --synthetic."
        raise DataIngestionError(msg)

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

    raw_dir, processed_dir = _resolve_roots_common(
        config=request.config,
        dataset_cfg=dataset_cfg,
        data_dir=request.data_dir,
        raw_dir=request.raw_dir,
        processed_dir=request.processed_dir,
        synthetic=request.synthetic,
    )
    incoming_source_type: SourceType = (
        "synthetic"
        if request.synthetic
        else ("openneuro" if request.fetch_openneuro else "local_bids")
    )
    warnings: list[str] = []

    with pipeline_lock(
        processed_dir / _LOCK_FILENAME,
        timeout_seconds=dataset_cfg.lock_timeout_seconds,
        stale_ttl_seconds=dataset_cfg.stale_lock_ttl_seconds,
        warnings=warnings,
        error_cls=DataIngestionError,
    ):
        _check_source_type_guard(
            processed_dir,
            incoming_source_type,
            allow_change=request.allow_source_type_change,
        )

        git_sha = get_git_sha()
        config_hash = hash_config(request.config)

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

        if request.synthetic and not request.dry_run:
            generate_synthetic_dens_raw(
                raw_dir,
                dataset_cfg,
                num_subjects=request.subjects,
                seed=request.config.seed,
            )

        adapter = DensAdapter(
            raw_dir=raw_dir,
            dataset_cfg=dataset_cfg,
            source_type=incoming_source_type,
            storage_port=active_storage_port,
            kms_key_arn=kms_key_arn,
            aws_region=aws_region,
            opener=opener,
            clock=now_fn,
            expected_synthetic_subjects=request.subjects if request.synthetic else None,
        )
        provenance = adapter.onboard(
            source_path=request.source_path,
            s3_uri=s3_uri,
            dry_run=request.dry_run,
        )

        if request.dry_run:
            windows_per_trial = (
                (dataset_cfg.trial_sec - dataset_cfg.window_sec) // dataset_cfg.step_sec
            ) + 1
            if request.synthetic:
                exp_subjects = request.subjects
                exp_trials = exp_subjects * (
                    dataset_cfg.min_trials_per_subject or dataset_cfg.expected_trials_per_subject
                )
            else:
                exp_subjects = (
                    len(provenance.subject_id_map)
                    if provenance.subject_id_map
                    else dataset_cfg.expected_subjects
                )
                exp_trials = dataset_cfg.resolved_expected_total_trials
            plan = DensDryRunPlan(
                dataset=dataset_cfg.name,
                version=dataset_cfg.version,
                source_type=incoming_source_type,
                raw_dir=str(request.source_path or raw_dir),
                processed_dir=str(processed_dir),
                s3_uri=s3_uri,
                s3_raw_sync_status=s3_status,
                expected_subjects=exp_subjects,
                expected_total_trials=exp_trials,
                expected_windows=exp_trials * windows_per_trial,
                excluded_subjects=dict(provenance.excluded_subjects),
                dropped_trials_count=len(provenance.dropped_trials),
                apply_eeg_car=dataset_cfg.apply_eeg_car,
                highpass_hz=dataset_cfg.highpass_hz,
                raw_sample_rate_hz=dataset_cfg.raw_sample_rate_hz or dataset_cfg.sample_rate_hz,
                sample_rate_hz=dataset_cfg.sample_rate_hz,
                warnings=("Dry run requested; no canonical files written.", *warnings),
            )
            return DensPipelineResult(
                raw_dir=request.source_path or raw_dir,
                processed_dir=processed_dir,
                provenance=provenance,
                audit_report=None,
                dry_run_plan=plan,
                mlflow_run_id=None,
            )

        subject_ids = sorted(provenance.subject_id_map.keys())
        audit_report = _stage_and_promote_subjects(
            adapter=adapter,
            dataset_cfg=dataset_cfg,
            processed_dir=processed_dir,
            subject_ids=subject_ids,
            incoming_source_type=incoming_source_type,
            s3_status=s3_status,
            provenance=provenance,
            allow_invalid_windows=request.allow_invalid_windows,
            check_dvc=not request.skip_dvc,
            git_sha=git_sha,
            config_hash=config_hash,
            warnings=warnings,
            now_fn=now_fn,
        )

        mlflow_run_id: str | None = None
        if audit_report.passed and not request.skip_cloud and not request.synthetic:
            effective_raw_dir = request.source_path or raw_dir
            mlflow_run_id = _log_audit_to_mlflow(
                request.config,
                audit_report,
                processed_dir / "audit_report.json",
                tracking_backend=tracking_backend,
                provenance=provenance,
                provenance_path=effective_raw_dir / "provenance.json",
                run_name_prefix="dens-canon",
            )

        return DensPipelineResult(
            raw_dir=request.source_path or raw_dir,
            processed_dir=processed_dir,
            provenance=provenance,
            audit_report=audit_report,
            dry_run_plan=None,
            mlflow_run_id=mlflow_run_id,
        )
