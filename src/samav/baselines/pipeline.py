"""End-to-end orchestrator for classical feature caching, leak-free training, and MLflow."""

import os
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import BaseModel, ConfigDict, Field, model_validator

from samav.baselines.schemas import (
    BASELINE_MODELS,
    BASELINE_PROTOCOLS,
    BASELINE_TARGETS,
    BaselineMetricEntry,
    BaselineSummary,
    OofPrediction,
)
from samav.baselines.trainer import target_label_from_manifest_row, train_evaluate_combination
from samav.baselines.verifier import (
    BASELINE_SUMMARY_FILENAME,
    OOF_ARROW_SCHEMA,
    OOF_FILENAME,
    verify_baselines_dir,
)
from samav.config.schema import (
    SAFE_IDENTIFIER_PATTERN,
    BaselinesConfig,
    SamavConfig,
    SplitProtocol,
    StrictPath,
)
from samav.data.verifier import check_dvc_status
from samav.errors import BaselineError, LeakageError
from samav.features.cache import extract_or_load_classical_features
from samav.splits.verifier import (
    MANIFEST_VERIFY_COLUMNS,
    assert_no_leakage,
    compute_file_sha256,
    compute_split_sha256,
    load_manifest_for_splits,
)
from samav.tracking.mlflow_client import TrackedRunRequest, TrackingBackend, mlflow_run
from samav.utils.locking import pipeline_lock
from samav.utils.provenance import get_git_sha, hash_config


class BaselinesPipelineRequest(BaseModel):
    """Validated inputs for running P1-S06 classical feature extraction and baseline training."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    config: SamavConfig
    dataset: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)
    synthetic: bool = False
    processed_dir: StrictPath | None = None
    splits_dir: StrictPath | None = None
    features_dir: StrictPath | None = None
    baselines_dir: StrictPath | None = None
    extract_only: bool = False
    force_extract: bool = False
    require_cached_features: bool = False
    skip_cloud: bool = False
    skip_dvc: bool = False
    dry_run: bool = False

    @model_validator(mode="after")
    def _validate_flags(self) -> "BaselinesPipelineRequest":
        if self.require_cached_features and (self.extract_only or self.force_extract):
            msg = "Cannot combine require_cached_features=True with extract_only or force_extract"
            raise ValueError(msg)
        return self


class BaselinesPipelineResult(BaseModel):
    """Structured result returned by ``run_baselines_pipeline``."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    dataset: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)
    is_synthetic: bool
    dry_run: bool
    extract_only: bool
    feature_cache_hit: bool
    feature_config_hash: str
    features_dir: Path
    baselines_dir: Path
    oof_path: Path | None = None
    summary_path: Path | None = None
    mlflow_parent_run_id: str | None = None
    summary: BaselineSummary | None = None
    warnings: tuple[str, ...] = ()


def resolve_baselines_roots(
    config: SamavConfig,
    *,
    dataset: str,
    synthetic: bool,
    processed_dir: Path | None = None,
    splits_dir: Path | None = None,
    features_dir: Path | None = None,
    baselines_dir: Path | None = None,
) -> tuple[Path, Path, Path, Path]:
    """Resolve real vs. synthetic processed, splits, features, and baselines directories."""
    if config.dataset is None or config.splits is None or config.baselines is None:
        msg = "config.dataset, config.splits, and config.baselines are required"
        raise BaselineError(msg)

    data_root = config.paths.data_dir
    if processed_dir is not None:
        proc = processed_dir
    elif config.dataset.name == dataset:
        proc = data_root / (
            config.dataset.synthetic_processed_subdir
            if synthetic
            else config.dataset.processed_subdir
        )
    else:
        proc = data_root / ("synthetic/processed" if synthetic else "processed") / dataset
    splits = (
        splits_dir
        if splits_dir is not None
        else data_root
        / (config.splits.synthetic_splits_subdir if synthetic else config.splits.splits_subdir)
        / dataset
    )
    feats = (
        features_dir
        if features_dir is not None
        else data_root
        / (
            config.baselines.synthetic_features_subdir
            if synthetic
            else config.baselines.features_subdir
        )
        / dataset
    )
    bases = (
        baselines_dir
        if baselines_dir is not None
        else data_root
        / (
            config.baselines.synthetic_baselines_subdir
            if synthetic
            else config.baselines.baselines_subdir
        )
        / dataset
    )
    return proc, splits, feats, bases


def _atomic_write_oof_and_summary(
    baselines_dir: Path,
    oof_rows: list[OofPrediction],
    summary: BaselineSummary,
) -> tuple[Path, Path]:
    """Atomically write oof_predictions.parquet and baseline_summary.json."""
    baselines_dir.mkdir(parents=True, exist_ok=True)
    if baselines_dir.is_symlink():
        msg = f"Refusing symlink baselines_dir: {baselines_dir}"
        raise BaselineError(msg)

    oof_path = baselines_dir / OOF_FILENAME
    summary_path = baselines_dir / BASELINE_SUMMARY_FILENAME
    for path in (oof_path, summary_path):
        if path.is_symlink():
            msg = f"Refusing symlink output file: {path}"
            raise BaselineError(msg)

    oof_rows_sorted = sorted(
        oof_rows,
        key=lambda r: (r.protocol, r.model_name, r.target, r.fold_id, r.window_id),
    )
    table = pa.Table.from_arrays(
        [
            pa.array([r.protocol for r in oof_rows_sorted], type=pa.string()),
            pa.array([r.model_name for r in oof_rows_sorted], type=pa.string()),
            pa.array([r.target for r in oof_rows_sorted], type=pa.string()),
            pa.array([r.fold_id for r in oof_rows_sorted], type=pa.int64()),
            pa.array([r.window_id for r in oof_rows_sorted], type=pa.int64()),
            pa.array([r.subject_id for r in oof_rows_sorted], type=pa.string()),
            pa.array([r.y_true for r in oof_rows_sorted], type=pa.int64()),
            pa.array([r.y_prob for r in oof_rows_sorted], type=pa.float64()),
            pa.array([r.y_pred for r in oof_rows_sorted], type=pa.int64()),
        ],
        schema=OOF_ARROW_SCHEMA,
    )

    tmp_oof = baselines_dir / f".{OOF_FILENAME}.{os.getpid()}.tmp"
    pq.write_table(table, tmp_oof, compression="zstd")
    os.replace(tmp_oof, oof_path)

    oof_sha256 = compute_file_sha256(oof_path)
    final_summary = summary.model_copy(update={"oof_sha256": oof_sha256})

    tmp_summary = baselines_dir / f".{BASELINE_SUMMARY_FILENAME}.{os.getpid()}.tmp"
    tmp_summary.write_text(final_summary.model_dump_json(indent=2), encoding="utf-8")
    os.replace(tmp_summary, summary_path)

    return oof_path, summary_path


def _log_mlflow_parent_and_children(
    *,
    config: SamavConfig,
    baselines_cfg: BaselinesConfig,
    dataset: str,
    summary: BaselineSummary,
    summary_path: Path,
    oof_path: Path,
    tracking_backend: TrackingBackend | None,
) -> str | None:
    """Log 1 parent MLflow run and 27 nested child runs reusing a single TrackingBackend."""
    if config.tracking is None:
        return None

    effective_tracking = config.tracking.model_copy(
        update={"experiment_name": baselines_cfg.mlflow_experiment_name}
    )
    parent_request = TrackedRunRequest(
        config=config,
        tracking=effective_tracking,
        run_name=baselines_cfg.mlflow_parent_run_name,
        tags={
            "dataset": dataset,
            "feature_config_hash": summary.feature_config_hash,
        },
    )
    with mlflow_run(parent_request, backend=tracking_backend) as parent_handle:
        parent_run_id = parent_handle.summary.run_id
        parent_handle.log_artifact(summary_path, artifact_path="baselines")
        parent_handle.log_artifact(oof_path, artifact_path="baselines")

        shared_backend = parent_handle.backend
        for entry in summary.entries:
            child_name = f"{entry.protocol}-{entry.model_name}-{entry.target}"
            child_req = TrackedRunRequest(
                config=config,
                tracking=effective_tracking,
                run_name=child_name,
                parent_run_id=parent_run_id,
                tags={
                    "dataset": dataset,
                    "protocol": entry.protocol,
                    "model_name": entry.model_name,
                    "target": entry.target,
                    "split_sha256": summary.split_sha256_by_protocol[entry.protocol],
                    "feature_config_hash": summary.feature_config_hash,
                },
            )
            with mlflow_run(child_req, backend=shared_backend) as child_handle:
                child_handle.log_metrics(
                    {
                        "balanced_accuracy": entry.balanced_accuracy,
                        "macro_f1": entry.macro_f1,
                        "auroc": entry.auroc,
                        "num_folds": float(entry.num_folds),
                        "n_test_samples": float(entry.n_test_samples),
                        "n_subjects": float(entry.n_subjects),
                    }
                )
        return parent_run_id


def run_baselines_pipeline(
    request: BaselinesPipelineRequest,
    *,
    tracking_backend: TrackingBackend | None = None,
    clock: Callable[[], datetime] | None = None,
) -> BaselinesPipelineResult:
    """Execute P1-S06 feature extraction/caching, leak-free training, verification, and MLflow."""
    if request.config.baselines is None or request.config.dataset is None:
        msg = "config.baselines and config.dataset are required"
        raise BaselineError(msg)
    if not request.extract_only and request.config.splits is None:
        msg = "config.splits is required for baseline training"
        raise BaselineError(msg)

    baselines_cfg = request.config.baselines
    dataset_cfg = request.config.dataset
    splits_cfg = request.config.splits

    processed_dir, splits_dir, features_dir, baselines_dir = resolve_baselines_roots(
        request.config,
        dataset=request.dataset,
        synthetic=request.synthetic,
        processed_dir=request.processed_dir,
        splits_dir=request.splits_dir,
        features_dir=request.features_dir,
        baselines_dir=request.baselines_dir,
    )

    max_manifest_bytes = (
        splits_cfg.max_manifest_bytes if splits_cfg is not None else dataset_cfg.max_manifest_bytes
    )
    lock_timeout = (
        splits_cfg.lock_timeout_seconds
        if splits_cfg is not None
        else dataset_cfg.lock_timeout_seconds
    )
    stale_ttl = (
        splits_cfg.stale_lock_ttl_seconds
        if splits_cfg is not None
        else dataset_cfg.stale_lock_ttl_seconds
    )

    if request.dry_run:
        manifest_path = processed_dir / "manifest.parquet"
        if not manifest_path.is_file():
            msg = f"Dry-run failed: missing manifest.parquet at {manifest_path}"
            raise BaselineError(msg)
        if not request.extract_only:
            for proto in BASELINE_PROTOCOLS:
                split_path = splits_dir / f"{proto}.parquet"
                if not split_path.is_file():
                    msg = f"Dry-run failed: missing split file {split_path}"
                    raise BaselineError(msg)
        return BaselinesPipelineResult(
            dataset=request.dataset,
            is_synthetic=request.synthetic,
            dry_run=True,
            extract_only=request.extract_only,
            feature_cache_hit=False,
            feature_config_hash="dry-run",
            features_dir=features_dir,
            baselines_dir=baselines_dir,
        )

    cardiac_source = dataset_cfg.cardiac_source
    eda_features_present = any(ch.modality == "eda" for ch in dataset_cfg.channels)
    bundle = extract_or_load_classical_features(
        processed_dir,
        features_dir,
        baselines_cfg,
        dataset=request.dataset,
        is_synthetic=request.synthetic,
        cardiac_source=cardiac_source,
        eda_features_present=eda_features_present,
        force_extract=request.force_extract,
        require_cache=request.require_cached_features,
        max_manifest_bytes=max_manifest_bytes,
        lock_timeout_seconds=lock_timeout,
        stale_lock_ttl_seconds=stale_ttl,
        clock=clock,
    )

    warnings: list[str] = list(bundle.warnings)
    if request.extract_only:
        return BaselinesPipelineResult(
            dataset=request.dataset,
            is_synthetic=request.synthetic,
            dry_run=False,
            extract_only=True,
            feature_cache_hit=bundle.cache_hit,
            feature_config_hash=bundle.metadata.feature_config_hash,
            features_dir=features_dir,
            baselines_dir=baselines_dir,
            warnings=tuple(warnings),
        )

    if splits_cfg is None:
        msg = "config.splits is required for baseline training"
        raise BaselineError(msg)
    lock_path = baselines_dir.parent / f".{request.dataset}.baselines.lock"
    with pipeline_lock(
        lock_path,
        timeout_seconds=splits_cfg.lock_timeout_seconds,
        stale_ttl_seconds=splits_cfg.stale_lock_ttl_seconds,
        warnings=warnings,
    ):
        manifest_table, manifest_sha = load_manifest_for_splits(
            processed_dir,
            columns=MANIFEST_VERIFY_COLUMNS,
            max_manifest_bytes=splits_cfg.max_manifest_bytes,
        )
        split_tables: dict[SplitProtocol, pa.Table] = {}
        split_sha_map: dict[SplitProtocol, str] = {}
        for proto in BASELINE_PROTOCOLS:
            split_path = splits_dir / f"{proto}.parquet"
            if split_path.is_symlink() or not split_path.is_file():
                msg = f"Missing or symlinked split file: {split_path}"
                raise BaselineError(msg)
            file_bytes = split_path.stat().st_size
            if file_bytes > splits_cfg.max_split_parquet_bytes:
                msg = f"Split file {split_path} exceeds max_split_parquet_bytes"
                raise BaselineError(msg)
            tbl = pq.read_table(split_path)
            try:
                assert_no_leakage(
                    manifest_table,
                    tbl,
                    proto,
                    require_both_classes=splits_cfg.require_both_classes,
                    file_bytes=file_bytes,
                )
            except LeakageError as exc:
                msg = f"Leakage gate failed for {proto}: {exc}"
                raise BaselineError(msg) from exc
            split_tables[proto] = tbl
            split_sha_map[proto] = compute_split_sha256(tbl)

        manifest_wids = manifest_table.column("window_id").to_pylist()
        manifest_subs = manifest_table.column("subject_id").to_pylist()
        manifest_vals = manifest_table.column("valence_bin").to_pylist()
        manifest_aros = manifest_table.column("arousal_bin").to_pylist()
        manifest_quads = manifest_table.column("quadrant").to_pylist()

        all_oof: list[OofPrediction] = []
        all_entries: list[BaselineMetricEntry] = []

        for target in BASELINE_TARGETS:
            target_labels: dict[int, tuple[str, Literal[0, 1]]] = {
                int(wid): (
                    str(sub),
                    target_label_from_manifest_row(target, int(val), int(aro), str(quad)),
                )
                for wid, sub, val, aro, quad in zip(
                    manifest_wids,
                    manifest_subs,
                    manifest_vals,
                    manifest_aros,
                    manifest_quads,
                    strict=True,
                )
            }
            for proto in BASELINE_PROTOCOLS:
                for model_name in BASELINE_MODELS:
                    oof_rows, entry, combo_warnings = train_evaluate_combination(
                        protocol=proto,
                        model_name=model_name,
                        target=target,
                        split_table=split_tables[proto],
                        feature_bundle=bundle,
                        manifest_labels=target_labels,
                        cfg=baselines_cfg,
                    )
                    all_oof.extend(oof_rows)
                    all_entries.append(entry)
                    warnings.extend(combo_warnings)

        all_entries.sort(key=lambda e: (e.protocol, e.model_name, e.target))
        if not request.skip_dvc and not request.synthetic:
            dvc_status, _dvc_detail = check_dvc_status(
                baselines_dir,
                timeout_seconds=splits_cfg.dvc_status_timeout_seconds,
            )
        else:
            dvc_status = "skipped"

        now_utc = (clock() if clock is not None else datetime.now(tz=UTC)).isoformat()
        placeholder_summary = BaselineSummary(
            schema_version="1.0",
            dataset=request.dataset,
            is_synthetic=request.synthetic,
            generated_at_utc=now_utc,
            git_sha=get_git_sha(),
            config_hash=hash_config(request.config),
            feature_config_hash=bundle.metadata.feature_config_hash,
            seed=baselines_cfg.seed,
            manifest_sha256=manifest_sha,
            split_sha256_by_protocol=split_sha_map,
            oof_sha256="0" * 64,
            entries=tuple(all_entries),
            dvc_status=dvc_status,
            passed=True,
            errors=(),
            warnings=tuple(warnings),
        )
        oof_path, summary_path = _atomic_write_oof_and_summary(
            baselines_dir,
            all_oof,
            placeholder_summary,
        )

        verification = verify_baselines_dir(
            processed_dir=processed_dir,
            splits_dir=splits_dir,
            baselines_dir=baselines_dir,
            baselines_cfg=baselines_cfg,
            splits_cfg=splits_cfg,
            dataset=request.dataset,
            is_synthetic=request.synthetic,
            check_dvc=not request.skip_dvc,
        )
        if not verification.passed or verification.summary is None:
            msg = (
                f"Self-verification of classical baselines failed: {'; '.join(verification.errors)}"
            )
            raise BaselineError(msg)

    mlflow_parent_run_id: str | None = None
    if not request.skip_cloud and not request.synthetic and request.config.tracking is not None:
        mlflow_parent_run_id = _log_mlflow_parent_and_children(
            config=request.config,
            baselines_cfg=baselines_cfg,
            dataset=request.dataset,
            summary=verification.summary,
            summary_path=summary_path,
            oof_path=oof_path,
            tracking_backend=tracking_backend,
        )

    return BaselinesPipelineResult(
        dataset=request.dataset,
        is_synthetic=request.synthetic,
        dry_run=False,
        extract_only=False,
        feature_cache_hit=bundle.cache_hit,
        feature_config_hash=bundle.metadata.feature_config_hash,
        features_dir=features_dir,
        baselines_dir=baselines_dir,
        oof_path=oof_path,
        summary_path=summary_path,
        mlflow_parent_run_id=mlflow_parent_run_id,
        summary=verification.summary,
        warnings=tuple(warnings),
    )
