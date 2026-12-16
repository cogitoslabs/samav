"""Orchestrated split generation pipeline with locking, atomic swap, and MLflow logging."""

import json
import os
import shutil
import uuid
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from statistics import fmean

import pyarrow.parquet as pq
from pydantic import BaseModel, ConfigDict, Field

from samav.config.schema import SAFE_IDENTIFIER_PATTERN, SamavConfig, SplitProtocol, SplitsConfig
from samav.data.verifier import check_dvc_status, utc_now_iso
from samav.errors import LeakageError, SplitGenerationError
from samav.splits.generator import generate_protocol_split
from samav.splits.schemas import ProtocolAuditSummary, SplitAuditReport
from samav.splits.verifier import (
    MANIFEST_VERIFY_COLUMNS,
    _extract_manifest_map,
    assert_no_leakage,
    load_manifest_for_splits,
)
from samav.tracking.mlflow_client import TrackedRunRequest, TrackingBackend, mlflow_run
from samav.utils.locking import pipeline_lock
from samav.utils.provenance import get_git_sha, hash_config


class SplitsPipelineRequest(BaseModel):
    """Validated inputs for running the leak-free split generation pipeline."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    config: SamavConfig
    dataset: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)
    data_dir: Path | None = None
    processed_dir: Path | None = None
    splits_dir: Path | None = None
    synthetic: bool = False
    k_folds_override: int | None = Field(default=None, ge=3, le=64)
    skip_cloud: bool = False
    skip_dvc: bool = False
    dry_run: bool = False


class SplitsPipelineResult(BaseModel):
    """Structured result returned by run_splits_pipeline."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    processed_dir: Path
    splits_dir: Path
    audit_report: SplitAuditReport
    mlflow_run_id: str | None = None


def resolve_splits_config(config: SamavConfig) -> SplitsConfig:
    """Resolve required SplitsConfig from SamavConfig."""
    if config.splits is None:
        msg = "SamavConfig.splits is required for split pipeline execution"
        raise SplitGenerationError(msg)
    return config.splits


def resolve_split_roots(
    *,
    config: SamavConfig,
    splits_cfg: SplitsConfig,
    dataset: str,
    synthetic: bool,
    data_dir: Path | None = None,
    processed_dir: Path | None = None,
    splits_dir: Path | None = None,
) -> tuple[Path, Path]:
    """Resolve canonical processed_dir and splits_dir for real or synthetic scope."""
    base_data_dir = data_dir if data_dir is not None else config.paths.data_dir

    if processed_dir is not None:
        resolved_processed = processed_dir
    elif config.dataset is not None and config.dataset.name == dataset:
        subdir = (
            config.dataset.synthetic_processed_subdir
            if synthetic
            else config.dataset.processed_subdir
        )
        resolved_processed = base_data_dir / subdir
    else:
        prefix = "synthetic/processed" if synthetic else "processed"
        resolved_processed = base_data_dir / prefix / dataset

    if splits_dir is not None:
        resolved_splits = splits_dir
    else:
        subdir = splits_cfg.synthetic_splits_subdir if synthetic else splits_cfg.splits_subdir
        resolved_splits = base_data_dir / subdir / dataset

    return resolved_processed, resolved_splits


def _effective_max_manifest_bytes(config: SamavConfig, splits_cfg: SplitsConfig) -> int:
    if config.dataset is not None:
        return config.dataset.max_manifest_bytes
    return splits_cfg.max_manifest_bytes


def _log_splits_to_mlflow(
    config: SamavConfig,
    audit_report: SplitAuditReport,
    audit_json_path: Path,
    *,
    tracking_backend: TrackingBackend | None,
) -> str | None:
    if config.tracking is None:
        return None
    tags: dict[str, str] = {
        "story_id": "P1-S04",
        "dataset_name": audit_report.dataset,
        "splits_seed": str(audit_report.seed),
        "bi_disjoint_mode": audit_report.bi_disjoint_mode,
        "manifest_sha256": audit_report.manifest_sha256,
    }
    for protocol, summary in sorted(audit_report.protocols.items()):
        tags[f"split_sha256_{protocol}"] = summary.split_sha256

    req = TrackedRunRequest(
        config=config,
        run_name=f"splits-{audit_report.dataset}",
        tags=tags,
    )
    with mlflow_run(req, backend=tracking_backend) as handle:
        metrics: dict[str, float] = {}
        for protocol, summary in sorted(audit_report.protocols.items()):
            metrics[f"{protocol}_num_folds"] = float(summary.num_folds)
            metrics[f"{protocol}_mean_train_windows"] = fmean(
                f.train.window_count for f in summary.folds
            )
            metrics[f"{protocol}_mean_val_windows"] = fmean(
                f.val.window_count for f in summary.folds
            )
            metrics[f"{protocol}_mean_test_windows"] = fmean(
                f.test.window_count for f in summary.folds
            )
            metrics[f"{protocol}_total_leaks"] = float(
                summary.window_leaks
                + summary.trial_leaks
                + summary.subject_leaks
                + summary.stimulus_leaks
            )
        handle.log_metrics(metrics)
        if audit_json_path.is_file():
            handle.log_artifact(audit_json_path, artifact_path="splits")
        return handle.summary.run_id


def _write_audit_json_atomic(
    target_path: Path,
    audit_report: SplitAuditReport,
    *,
    max_audit_json_bytes: int,
) -> None:
    """Serialize SplitAuditReport, enforce byte cap, and atomically replace target_path."""
    payload = json.dumps(audit_report.model_dump(mode="json"), indent=2, sort_keys=True) + "\n"
    payload_bytes = payload.encode("utf-8")
    if len(payload_bytes) > max_audit_json_bytes:
        msg = (
            f"split_audit.json size ({len(payload_bytes)} bytes) exceeds cap "
            f"({max_audit_json_bytes} bytes)"
        )
        raise SplitGenerationError(msg)

    tmp_path = target_path.parent / f".{target_path.name}.{uuid.uuid4().hex}.tmp"
    try:
        tmp_path.write_bytes(payload_bytes)
        os.replace(tmp_path, target_path)
    except OSError as exc:
        msg = f"Failed writing {target_path}: {exc}"
        raise SplitGenerationError(msg) from exc
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _atomic_swap_directory(staging_dir: Path, splits_dir: Path, dataset: str) -> None:
    """Atomically replace splits_dir with staging_dir using a sibling backup."""
    if splits_dir.is_symlink():
        msg = f"Refusing symlink splits directory: {splits_dir}"
        raise SplitGenerationError(msg)
    backup_dir = splits_dir.parent / f".{dataset}.old-{uuid.uuid4().hex}"
    moved_existing = False
    try:
        if splits_dir.exists():
            splits_dir.rename(backup_dir)
            moved_existing = True
        staging_dir.rename(splits_dir)
    except OSError as exc:
        if moved_existing and backup_dir.exists() and not splits_dir.exists():
            with suppress(OSError):
                backup_dir.rename(splits_dir)
        msg = f"Failed atomic swap of splits directory {splits_dir}: {exc}"
        raise SplitGenerationError(msg) from exc
    finally:
        if backup_dir.exists():
            shutil.rmtree(backup_dir, ignore_errors=True)


def run_splits_pipeline(
    request: SplitsPipelineRequest,
    *,
    tracking_backend: TrackingBackend | None = None,
    clock: Callable[[], str] | None = None,
) -> SplitsPipelineResult:
    """Generate, verify, atomically persist, and optionally log leak-free splits."""
    splits_cfg = resolve_splits_config(request.config)
    now_fn = clock or utc_now_iso
    processed_dir, splits_dir = resolve_split_roots(
        config=request.config,
        splits_cfg=splits_cfg,
        dataset=request.dataset,
        synthetic=request.synthetic,
        data_dir=request.data_dir,
        processed_dir=request.processed_dir,
        splits_dir=request.splits_dir,
    )
    max_manifest_bytes = _effective_max_manifest_bytes(request.config, splits_cfg)
    if processed_dir.is_symlink():
        msg = f"Refusing symlink processed directory: {processed_dir}"
        raise SplitGenerationError(msg)
    if splits_dir.is_symlink():
        msg = f"Refusing symlink splits directory: {splits_dir}"
        raise SplitGenerationError(msg)
    warnings: list[str] = []

    lock_path = splits_dir.parent / f".{request.dataset}.splits.lock"
    with pipeline_lock(
        lock_path,
        timeout_seconds=splits_cfg.lock_timeout_seconds,
        stale_ttl_seconds=splits_cfg.stale_lock_ttl_seconds,
        warnings=warnings,
        error_cls=SplitGenerationError,
    ):
        git_sha = get_git_sha()
        config_hash = hash_config(request.config)

        try:
            manifest_table, manifest_sha256 = load_manifest_for_splits(
                processed_dir,
                columns=MANIFEST_VERIFY_COLUMNS,
                max_manifest_bytes=max_manifest_bytes,
            )
            manifest_map = _extract_manifest_map(manifest_table)
        except LeakageError as exc:
            raise SplitGenerationError(str(exc)) from exc

        n_subjects = len({info.subject_id for info in manifest_map.values()})
        n_stimuli = len({info.stimulus_id for info in manifest_map.values()})
        n_windows = len(manifest_map)

        if request.dry_run:
            for protocol in splits_cfg.protocols:
                k = splits_cfg.folds_for_protocol(protocol, override=request.k_folds_override)
                if protocol in ("loso", "bi_disjoint") and n_subjects < k:
                    msg = f"Cannot partition {n_subjects} subjects into k={k} folds for {protocol}"
                    raise SplitGenerationError(msg)
                if protocol in ("lso", "bi_disjoint") and n_stimuli < k:
                    msg = f"Cannot partition {n_stimuli} stimuli into k={k} folds for {protocol}"
                    raise SplitGenerationError(msg)

            dry_report = SplitAuditReport(
                dataset=request.dataset,
                is_synthetic=request.synthetic,
                generated_at_utc=now_fn(),
                git_sha=git_sha,
                config_hash=config_hash,
                seed=splits_cfg.seed,
                bi_disjoint_mode=splits_cfg.bi_disjoint_mode,
                manifest_sha256=manifest_sha256,
                manifest_window_count=n_windows,
                manifest_subject_count=n_subjects,
                manifest_stimulus_count=n_stimuli,
                protocols={},
                dvc_status="skipped",
                passed=True,
                errors=(),
                warnings=(*warnings, "Dry run requested; no split files written."),
            )
            return SplitsPipelineResult(
                processed_dir=processed_dir,
                splits_dir=splits_dir,
                audit_report=dry_report,
                mlflow_run_id=None,
            )

        staging_dir = splits_dir.parent / f".{request.dataset}.staging-{uuid.uuid4().hex}"
        staging_dir.mkdir(parents=True, exist_ok=True)

        protocol_summaries: dict[SplitProtocol, ProtocolAuditSummary] = {}
        try:
            for protocol in splits_cfg.protocols:
                num_folds = splits_cfg.folds_for_protocol(
                    protocol,
                    override=request.k_folds_override,
                )
                split_table = generate_protocol_split(
                    manifest_table,
                    protocol=protocol,
                    num_folds=num_folds,
                    seed=splits_cfg.seed,
                    bi_disjoint_mode=splits_cfg.bi_disjoint_mode,
                )
                staged_parquet = staging_dir / f"{protocol}.parquet"
                pq.write_table(split_table, staged_parquet, compression="zstd")
                file_bytes = staged_parquet.stat().st_size
                if file_bytes > splits_cfg.max_split_parquet_bytes:
                    msg = (
                        f"{staged_parquet.name} size ({file_bytes} bytes) exceeds cap "
                        f"({splits_cfg.max_split_parquet_bytes} bytes)"
                    )
                    raise SplitGenerationError(msg)

                summary = assert_no_leakage(
                    manifest_table,
                    split_table,
                    protocol,
                    require_both_classes=splits_cfg.require_both_classes,
                    file_bytes=file_bytes,
                )
                protocol_summaries[protocol] = summary

            audit_report = SplitAuditReport(
                dataset=request.dataset,
                is_synthetic=request.synthetic,
                generated_at_utc=now_fn(),
                git_sha=git_sha,
                config_hash=config_hash,
                seed=splits_cfg.seed,
                bi_disjoint_mode=splits_cfg.bi_disjoint_mode,
                manifest_sha256=manifest_sha256,
                manifest_window_count=n_windows,
                manifest_subject_count=n_subjects,
                manifest_stimulus_count=n_stimuli,
                protocols=protocol_summaries,
                dvc_status="skipped",
                passed=True,
                errors=(),
                warnings=tuple(dict.fromkeys(warnings)),
            )

            _write_audit_json_atomic(
                staging_dir / "split_audit.json",
                audit_report,
                max_audit_json_bytes=splits_cfg.max_audit_json_bytes,
            )

            _atomic_swap_directory(staging_dir, splits_dir, request.dataset)
        finally:
            if staging_dir.exists():
                shutil.rmtree(staging_dir, ignore_errors=True)

        if not request.skip_dvc:
            dvc_status, dvc_warning = check_dvc_status(
                splits_dir,
                timeout_seconds=splits_cfg.dvc_status_timeout_seconds,
            )
            if dvc_warning:
                warnings.append(dvc_warning)
            audit_report = audit_report.model_copy(
                update={
                    "dvc_status": dvc_status,
                    "warnings": tuple(dict.fromkeys(warnings)),
                }
            )
            _write_audit_json_atomic(
                splits_dir / "split_audit.json",
                audit_report,
                max_audit_json_bytes=splits_cfg.max_audit_json_bytes,
            )

    mlflow_run_id: str | None = None
    if (
        audit_report.passed
        and not request.skip_cloud
        and not request.synthetic
        and request.config.tracking is not None
    ):
        mlflow_run_id = _log_splits_to_mlflow(
            request.config,
            audit_report,
            splits_dir / "split_audit.json",
            tracking_backend=tracking_backend,
        )

    return SplitsPipelineResult(
        processed_dir=processed_dir,
        splits_dir=splits_dir,
        audit_report=audit_report,
        mlflow_run_id=mlflow_run_id,
    )
