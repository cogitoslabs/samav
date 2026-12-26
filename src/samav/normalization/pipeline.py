"""Lock-guarded, idempotent baseline normalization orchestrator with MLflow lineage."""

import os
import time
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from samav.compute.runtime import atomic_write_json, read_bounded_json, utc_now_iso
from samav.config.schema import (
    SAFE_IDENTIFIER_PATTERN,
    DatasetConfig,
    EncoderName,
    Modality,
    NormalizationConfig,
    SamavConfig,
    SplitProtocol,
    SplitsConfig,
    StrictPath,
)
from samav.data.schemas import DvcStatus
from samav.data.verifier import check_dvc_status
from samav.embeddings._shards import atomic_write_parquet
from samav.embeddings.base import (
    BASELINE_EMBEDDINGS_FILENAME,
    EMBEDDING_AUDIT_FILENAME,
    WINDOW_EMBEDDINGS_FILENAME,
    EmbeddingAuditReport,
    compute_encoder_config_hash,
)
from samav.embeddings.eeg_pipeline import resolve_embeddings_dir, resolve_processed_dir
from samav.embeddings.verifier import (
    compute_file_sha256,
    compute_window_ids_sha256,
    read_bounded_parquet,
)
from samav.errors import ComputeError, EmbeddingError, NormalizationError
from samav.normalization.centroid import center_window_embeddings, compute_subject_centroids
from samav.normalization.fold_scaler import compute_fold_stats
from samav.normalization.schemas import (
    CENTERED_EMITTED_ARTIFACTS,
    FOLD_STATS_FILENAME,
    NORM_LOCK_FILENAME,
    NORMALIZATION_AUDIT_FILENAME,
    SUBJECT_CENTROIDS_FILENAME,
    UNCENTERED_EMITTED_ARTIFACTS,
    WINDOW_EMBEDDINGS_CENTERED_FILENAME,
    NormalizationAuditReport,
    SubjectSuppressionMetrics,
)
from samav.normalization.verifier import (
    compute_subject_suppression_metrics,
    evaluate_normalization,
    load_and_verify_splits,
    load_manifest_for_normalization,
    verify_normalization,
)
from samav.splits.pipeline import resolve_split_roots
from samav.tracking.mlflow_client import TrackedRunRequest, TrackingBackend, mlflow_run
from samav.utils.locking import pipeline_lock
from samav.utils.provenance import get_git_sha, hash_config


class NormalizationPipelineRequest(BaseModel):
    """Validated inputs for running per-subject baseline normalization."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    config: SamavConfig
    dataset: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)
    modality: Modality
    encoder_name: EncoderName
    synthetic: bool = False
    strict_full: bool = False
    force: bool = False
    dry_run: bool = False
    skip_cloud: bool = False
    skip_dvc: bool = False
    data_dir: StrictPath | None = None
    processed_dir: StrictPath | None = None
    splits_dir: StrictPath | None = None
    embeddings_dir: StrictPath | None = None
    normalized_dir: StrictPath | None = None
    repo_root: StrictPath | None = None


class NormalizationDryRunPlan(BaseModel):
    """Validated read-only execution plan returned by plan_normalization_dry_run()."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    dataset: str
    modality: Modality
    encoder_name: EncoderName
    is_synthetic: bool
    processed_dir: StrictPath
    splits_dir: StrictPath
    embeddings_dir: StrictPath
    normalized_dir: StrictPath
    apply_subject_baseline_centering: bool
    apply_fold_local_zscore: bool
    fold_calibration_subset: str
    emitted_artifacts: tuple[str, ...]
    manifest_sha256: str
    encoder_config_hash: str
    split_sha256_by_protocol: dict[SplitProtocol, str]


def resolve_normalized_dir(
    *,
    data_dir: Path,
    dataset: str,
    modality: Modality,
    encoder_name: EncoderName,
    norm_cfg: NormalizationConfig,
    synthetic: bool,
    override_dir: Path | None = None,
) -> Path:
    """Resolve leaf per-encoder output dir: data/[synthetic/]normalized/<dataset>/<mod>/<enc>."""
    if override_dir is not None:
        return override_dir.resolve()
    subdir = norm_cfg.synthetic_normalized_subdir if synthetic else norm_cfg.normalized_subdir
    return (data_dir / subdir / dataset / modality / encoder_name).resolve()


def _resolve_required_configs(
    cfg: SamavConfig,
) -> tuple[DatasetConfig, SplitsConfig, NormalizationConfig]:
    if cfg.dataset is None:
        msg = "SamavConfig.dataset is required for normalization"
        raise NormalizationError(msg)
    if cfg.splits is None:
        msg = "SamavConfig.splits is required for normalization"
        raise NormalizationError(msg)
    if cfg.normalization is None:
        msg = "SamavConfig.normalization is required for normalization"
        raise NormalizationError(msg)
    return cfg.dataset, cfg.splits, cfg.normalization


def _resolve_pipeline_dirs(
    request: NormalizationPipelineRequest,
    dataset_cfg: DatasetConfig,
    splits_cfg: SplitsConfig,
    norm_cfg: NormalizationConfig,
) -> tuple[Path, Path, Path, Path]:
    base_data_dir = (
        request.data_dir if request.data_dir is not None else request.config.paths.data_dir
    )
    processed_dir = resolve_processed_dir(
        data_dir=base_data_dir,
        dataset_cfg=dataset_cfg,
        synthetic=request.synthetic,
        override_dir=request.processed_dir,
    )
    _, splits_dir = resolve_split_roots(
        config=request.config,
        splits_cfg=splits_cfg,
        dataset=request.dataset,
        synthetic=request.synthetic,
        data_dir=base_data_dir,
        processed_dir=processed_dir,
        splits_dir=request.splits_dir,
    )
    splits_dir = splits_dir.resolve()

    if request.embeddings_dir is not None:
        embeddings_dir = request.embeddings_dir.resolve()
    elif (
        request.config.embeddings is not None
        and request.config.embeddings.modality == request.modality
        and request.config.embeddings.encoder_name == request.encoder_name
    ):
        embeddings_dir = resolve_embeddings_dir(
            data_dir=base_data_dir,
            dataset_cfg=dataset_cfg,
            embeddings_cfg=request.config.embeddings,
            synthetic=request.synthetic,
            override_dir=None,
        )
    else:
        base_sub = "synthetic/embeddings" if request.synthetic else "embeddings"
        embeddings_dir = (
            base_data_dir / base_sub / request.dataset / request.modality / request.encoder_name
        ).resolve()

    normalized_dir = resolve_normalized_dir(
        data_dir=base_data_dir,
        dataset=request.dataset,
        modality=request.modality,
        encoder_name=request.encoder_name,
        norm_cfg=norm_cfg,
        synthetic=request.synthetic,
        override_dir=request.normalized_dir,
    )

    for label, path in (
        ("processed_dir", processed_dir),
        ("splits_dir", splits_dir),
        ("embeddings_dir", embeddings_dir),
        ("normalized_dir", normalized_dir),
    ):
        if path.is_symlink():
            msg = f"Refusing symlink {label}: {path}"
            raise NormalizationError(msg)
    return processed_dir, splits_dir, embeddings_dir, normalized_dir


def _assert_upstream_embedding_audit(
    *,
    embeddings_dir: Path,
    request: NormalizationPipelineRequest,
    norm_cfg: NormalizationConfig,
    manifest_sha: str,
    window_ids_sha: str,
) -> EmbeddingAuditReport:
    if not embeddings_dir.is_dir():
        msg = f"Required embeddings directory not found: {embeddings_dir}"
        raise NormalizationError(msg)
    audit_path = embeddings_dir / EMBEDDING_AUDIT_FILENAME
    try:
        emb_audit = read_bounded_json(
            audit_path,
            EmbeddingAuditReport,
            max_bytes=norm_cfg.max_audit_json_bytes,
        )
    except (ComputeError, OSError, ValueError) as exc:
        msg = f"Failed to read upstream {EMBEDDING_AUDIT_FILENAME}: {exc}"
        raise NormalizationError(msg) from exc

    if not emb_audit.passed:
        msg = f"Upstream {EMBEDDING_AUDIT_FILENAME} did not pass: {emb_audit.errors}"
        raise NormalizationError(msg)
    if emb_audit.dataset != request.dataset or emb_audit.modality != request.modality:
        msg = (
            f"Upstream embedding_audit identity mismatch: "
            f"({emb_audit.dataset}, {emb_audit.modality}) != "
            f"({request.dataset}, {request.modality})"
        )
        raise NormalizationError(msg)
    if emb_audit.encoder_name != request.encoder_name:
        msg = (
            f"Upstream embedding_audit encoder_name mismatch: "
            f"{emb_audit.encoder_name!r} != {request.encoder_name!r}"
        )
        raise NormalizationError(msg)
    if emb_audit.is_synthetic != request.synthetic:
        msg = (
            f"Upstream embedding_audit is_synthetic mismatch: "
            f"{emb_audit.is_synthetic} != {request.synthetic}"
        )
        raise NormalizationError(msg)
    if emb_audit.manifest_sha256 != manifest_sha:
        msg = "Upstream embedding_audit manifest_sha256 differs from live manifest"
        raise NormalizationError(msg)
    if emb_audit.window_ids_sha256 != window_ids_sha:
        msg = "Upstream embedding_audit window_ids_sha256 differs from live manifest"
        raise NormalizationError(msg)

    emb_cfg = request.config.embeddings
    if (
        emb_cfg is not None
        and emb_cfg.modality == request.modality
        and emb_cfg.encoder_name == request.encoder_name
    ):
        expected_hash = compute_encoder_config_hash(emb_cfg)
        if emb_audit.encoder_config_hash != expected_hash:
            msg = (
                f"Upstream embedding_audit encoder_config_hash mismatch: "
                f"{emb_audit.encoder_config_hash} != {expected_hash}"
            )
            raise NormalizationError(msg)
    return emb_audit


def plan_normalization_dry_run(request: NormalizationPipelineRequest) -> NormalizationDryRunPlan:
    """Validate upstream artifacts and return a dry-run plan without locks or writes."""
    dataset_cfg, splits_cfg, norm_cfg = _resolve_required_configs(request.config)
    modality_cfg = norm_cfg.for_modality(request.modality)
    processed_dir, splits_dir, embeddings_dir, normalized_dir = _resolve_pipeline_dirs(
        request, dataset_cfg, splits_cfg, norm_cfg
    )
    manifest_tbl, manifest_sha = load_manifest_for_normalization(
        processed_dir,
        max_manifest_bytes=norm_cfg.max_manifest_bytes,
    )
    wids = [int(v) for v in manifest_tbl.column("window_id").to_pylist()]
    window_ids_sha = compute_window_ids_sha256(wids)

    emb_audit = _assert_upstream_embedding_audit(
        embeddings_dir=embeddings_dir,
        request=request,
        norm_cfg=norm_cfg,
        manifest_sha=manifest_sha,
        window_ids_sha=window_ids_sha,
    )
    _, split_shas, _ = load_and_verify_splits(
        splits_dir=splits_dir,
        manifest_table=manifest_tbl,
        splits_cfg=splits_cfg,
        norm_cfg=norm_cfg,
    )

    win_path = embeddings_dir / WINDOW_EMBEDDINGS_FILENAME
    if win_path.is_symlink() or not win_path.is_file():
        msg = f"Required {WINDOW_EMBEDDINGS_FILENAME} missing or symlink: {win_path}"
        raise NormalizationError(msg)
    if modality_cfg.apply_subject_baseline_centering:
        base_path = embeddings_dir / BASELINE_EMBEDDINGS_FILENAME
        if base_path.is_symlink() or not base_path.is_file():
            msg = f"Required {BASELINE_EMBEDDINGS_FILENAME} missing or symlink: {base_path}"
            raise NormalizationError(msg)

    emitted = (
        CENTERED_EMITTED_ARTIFACTS
        if modality_cfg.apply_subject_baseline_centering
        else UNCENTERED_EMITTED_ARTIFACTS
    )
    return NormalizationDryRunPlan(
        dataset=request.dataset,
        modality=request.modality,
        encoder_name=request.encoder_name,
        is_synthetic=request.synthetic,
        processed_dir=processed_dir,
        splits_dir=splits_dir,
        embeddings_dir=embeddings_dir,
        normalized_dir=normalized_dir,
        apply_subject_baseline_centering=modality_cfg.apply_subject_baseline_centering,
        apply_fold_local_zscore=modality_cfg.apply_fold_local_zscore,
        fold_calibration_subset=modality_cfg.fold_calibration_subset,
        emitted_artifacts=emitted,
        manifest_sha256=manifest_sha,
        encoder_config_hash=emb_audit.encoder_config_hash,
        split_sha256_by_protocol=split_shas,
    )


def _log_normalization_to_mlflow(
    *,
    request: NormalizationPipelineRequest,
    norm_cfg: NormalizationConfig,
    report: NormalizationAuditReport,
    audit_path: Path,
    tracking_backend: TrackingBackend | None,
) -> str | None:
    if request.config.tracking is None:
        return None
    tracking_cfg = request.config.tracking.model_copy(
        update={"experiment_name": norm_cfg.mlflow_experiment_name}
    )
    tags: dict[str, str] = {
        "story_id": "P1-S10",
        "dataset": report.dataset,
        "modality": report.modality,
        "encoder_name": report.encoder_name,
        "synthetic": str(report.is_synthetic).lower(),
        "apply_centering": str(report.apply_subject_baseline_centering).lower(),
        "apply_fold_local_zscore": str(report.apply_fold_local_zscore).lower(),
        "calibration_subset": report.fold_calibration_subset,
    }
    params: dict[str, str] = {
        "norm_manifest_sha256": report.manifest_sha256,
        "norm_encoder_config_hash": report.encoder_config_hash,
    }
    for proto in ("loso", "lso", "bi_disjoint"):
        digest = report.split_sha256_by_protocol.get(proto)
        if digest is not None:
            params[f"norm_split_{proto}_sha256"] = digest

    metrics: dict[str, float] = {
        "isvr_before": report.suppression.isvr_before,
        "isvr_after": report.suppression.isvr_after,
        "isvr_reduction_pct": report.suppression.isvr_reduction_pct,
        "fold_train_isvr_mean": report.suppression.fold_train_isvr_mean,
        "centroid_dist_before": report.suppression.centroid_dist_before,
        "centroid_dist_after": report.suppression.centroid_dist_after,
        "fold_max_abs_diff": max(report.fold_max_abs_diff_mean, report.fold_max_abs_diff_std),
        "fallback_fold_count": float(len(report.calibration_fallback_folds)),
        "elapsed_sec": report.elapsed_sec,
    }
    run_name = f"norm-{report.dataset}-{report.modality}-{report.encoder_name}"
    with mlflow_run(
        TrackedRunRequest(
            config=request.config,
            tracking=tracking_cfg,
            run_name=run_name,
            tags=tags,
            repo_path=request.repo_root,
        ),
        backend=tracking_backend,
    ) as handle:
        for key, value in sorted(params.items()):
            handle.log_param(key, value)
        handle.log_metrics(metrics)
        handle.log_artifact(audit_path, artifact_path="normalization")
        return handle.summary.run_id


def _refuse_symlink_targets(paths: list[Path]) -> None:
    for path in paths:
        if path.is_symlink():
            msg = f"Refusing symlink output target: {path}"
            raise NormalizationError(msg)


def run_normalization_pipeline(
    request: NormalizationPipelineRequest,
    *,
    tracking_backend: TrackingBackend | None = None,
) -> NormalizationAuditReport:
    """Execute lock-guarded, stage-verified, idempotent baseline normalization."""
    start_ts = time.monotonic()
    dataset_cfg, splits_cfg, norm_cfg = _resolve_required_configs(request.config)
    modality_cfg = norm_cfg.for_modality(request.modality)
    processed_dir, splits_dir, embeddings_dir, normalized_dir = _resolve_pipeline_dirs(
        request, dataset_cfg, splits_cfg, norm_cfg
    )

    if request.dry_run:
        plan = plan_normalization_dry_run(request)
        elapsed = max(time.monotonic() - start_ts, 1e-6)
        dummy_suppression = SubjectSuppressionMetrics(
            isvr_before=0.0,
            isvr_after=0.0,
            isvr_reduction_pct=0.0,
            centroid_dist_before=0.0,
            centroid_dist_after=0.0,
            fold_train_isvr_mean=0.0,
        )
        return NormalizationAuditReport(
            dataset=plan.dataset,
            modality=plan.modality,
            encoder_name=plan.encoder_name,
            is_synthetic=plan.is_synthetic,
            generated_at_utc=utc_now_iso(),
            git_sha=get_git_sha(request.repo_root),
            config_hash=hash_config(request.config),
            encoder_config_hash=plan.encoder_config_hash,
            manifest_sha256=plan.manifest_sha256,
            window_ids_sha256="0" * 64,
            window_embeddings_sha256="0" * 64,
            baseline_embeddings_sha256=("0" * 64)
            if modality_cfg.apply_subject_baseline_centering
            else None,
            split_sha256_by_protocol=plan.split_sha256_by_protocol,
            embedding_dim=1,
            apply_subject_baseline_centering=modality_cfg.apply_subject_baseline_centering,
            apply_fold_local_zscore=modality_cfg.apply_fold_local_zscore,
            fold_calibration_subset=modality_cfg.fold_calibration_subset,
            min_calibration_windows=norm_cfg.min_calibration_windows,
            centered_artifacts_emitted=modality_cfg.apply_subject_baseline_centering,
            emitted_artifacts=plan.emitted_artifacts,
            n_subjects=1,
            n_windows=1,
            n_baselines=0,
            n_fold_stats_rows=1,
            suppression=dummy_suppression,
            fold_scale_summaries=(),
            fold_max_abs_diff_mean=0.0,
            fold_max_abs_diff_std=0.0,
            fold_min_median_dim_std=0.0,
            nan_inf_count=0,
            elapsed_sec=elapsed,
            dvc_status="skipped",
            passed=True,
        )

    lock_warnings: list[str] = []
    lock_path = normalized_dir / NORM_LOCK_FILENAME
    audit_path = normalized_dir / NORMALIZATION_AUDIT_FILENAME
    fold_stats_path = normalized_dir / FOLD_STATS_FILENAME
    centroids_path = normalized_dir / SUBJECT_CENTROIDS_FILENAME
    centered_win_path = normalized_dir / WINDOW_EMBEDDINGS_CENTERED_FILENAME

    with pipeline_lock(
        lock_path,
        timeout_seconds=norm_cfg.lock_timeout_seconds,
        stale_ttl_seconds=norm_cfg.stale_lock_ttl_seconds,
        warnings=lock_warnings,
        error_cls=NormalizationError,
    ):
        if not request.force and audit_path.is_file():
            existing = verify_normalization(
                normalized_dir=normalized_dir,
                processed_dir=processed_dir,
                splits_dir=splits_dir,
                embeddings_dir=embeddings_dir,
                dataset_cfg=dataset_cfg,
                splits_cfg=splits_cfg,
                norm_cfg=norm_cfg,
                embeddings_cfg=request.config.embeddings,
                modality=request.modality,
                encoder_name=request.encoder_name,
                is_synthetic=request.synthetic,
                strict_full=request.strict_full,
            )
            if existing.passed and existing.audit_report is not None:
                return existing.audit_report.model_copy(update={"cache_hit": True})

        manifest_tbl, manifest_sha = load_manifest_for_normalization(
            processed_dir,
            max_manifest_bytes=norm_cfg.max_manifest_bytes,
        )
        manifest_wids = [int(v) for v in manifest_tbl.column("window_id").to_pylist()]
        window_ids_sha = compute_window_ids_sha256(manifest_wids)

        emb_audit = _assert_upstream_embedding_audit(
            embeddings_dir=embeddings_dir,
            request=request,
            norm_cfg=norm_cfg,
            manifest_sha=manifest_sha,
            window_ids_sha=window_ids_sha,
        )
        split_tables, split_shas, _ = load_and_verify_splits(
            splits_dir=splits_dir,
            manifest_table=manifest_tbl,
            splits_cfg=splits_cfg,
            norm_cfg=norm_cfg,
        )

        embedding_dim = emb_audit.embedding_dim
        raw_win_path = embeddings_dir / WINDOW_EMBEDDINGS_FILENAME
        raw_base_path = embeddings_dir / BASELINE_EMBEDDINGS_FILENAME
        try:
            raw_win_sha = compute_file_sha256(raw_win_path)
            raw_win_tbl = read_bounded_parquet(
                raw_win_path,
                max_bytes=norm_cfg.max_parquet_bytes,
                label="window_embeddings",
            )
            raw_base_sha: str | None = None
            raw_base_tbl = None
            if modality_cfg.apply_subject_baseline_centering:
                raw_base_sha = compute_file_sha256(raw_base_path)
                raw_base_tbl = read_bounded_parquet(
                    raw_base_path,
                    max_bytes=norm_cfg.max_parquet_bytes,
                    label="baseline_embeddings",
                )
        except EmbeddingError as exc:
            raise NormalizationError(str(exc)) from exc

        dvc_status: DvcStatus = "skipped"
        run_warnings: list[str] = list(lock_warnings)
        if not request.skip_dvc and not request.synthetic:
            dvc_status, dvc_warn = check_dvc_status(
                normalized_dir,
                timeout_seconds=norm_cfg.dvc_status_timeout_seconds,
            )
            if dvc_warn:
                run_warnings.append(dvc_warn)

        staging_fold_stats = normalized_dir / f".staging_{FOLD_STATS_FILENAME}"
        staging_centroids = normalized_dir / f".staging_{SUBJECT_CENTROIDS_FILENAME}"
        staging_centered_win = normalized_dir / f".staging_{WINDOW_EMBEDDINGS_CENTERED_FILENAME}"
        staging_files = [staging_fold_stats, staging_centroids, staging_centered_win]

        try:
            if modality_cfg.apply_subject_baseline_centering:
                if raw_base_tbl is None:
                    msg = "baseline_embeddings table must be loaded when centering is enabled"
                    raise NormalizationError(msg)
                expected_baselines_per_subj = (
                    dataset_cfg.expected_trials_per_subject
                    if (request.strict_full or not request.synthetic)
                    else None
                )
                centroids_tbl = compute_subject_centroids(
                    raw_base_tbl,
                    embedding_dim=embedding_dim,
                    min_baselines_per_subject=norm_cfg.min_baselines_per_subject,
                    expected_baselines_per_subject=expected_baselines_per_subj,
                )
                target_tbl = center_window_embeddings(
                    raw_win_tbl,
                    centroids_tbl,
                    embedding_dim=embedding_dim,
                )
                atomic_write_parquet(centroids_tbl, staging_centroids)
                atomic_write_parquet(target_tbl, staging_centered_win)
                n_baselines = raw_base_tbl.num_rows
            else:
                target_tbl = raw_win_tbl
                n_baselines = 0

            fold_stats_tbl, fallbacks, summaries = compute_fold_stats(
                target_embeddings=target_tbl,
                split_tables_by_protocol=split_tables,
                manifest_table=manifest_tbl,
                embedding_dim=embedding_dim,
                subset=modality_cfg.fold_calibration_subset,
                min_calibration_windows=norm_cfg.min_calibration_windows,
                min_train_windows_per_fold=norm_cfg.min_train_windows_per_fold,
                zscore_eps=norm_cfg.zscore_eps,
            )
            atomic_write_parquet(fold_stats_tbl, staging_fold_stats)

            for fb in fallbacks:
                run_warnings.append(
                    f"Calm calibration fallback to all_train for protocol={fb.protocol} "
                    f"fold_id={fb.fold_id}: calm_window_count={fb.calm_window_count} < "
                    f"min_calibration_windows={norm_cfg.min_calibration_windows} "
                    f"(all_train={fb.all_train_window_count})"
                )

            suppression = compute_subject_suppression_metrics(
                raw_window_table=raw_win_tbl,
                target_window_table=target_tbl,
                fold_stats_table=fold_stats_tbl,
                split_tables_by_protocol=split_tables,
                embedding_dim=embedding_dim,
                apply_subject_baseline_centering=modality_cfg.apply_subject_baseline_centering,
                apply_fold_local_zscore=modality_cfg.apply_fold_local_zscore,
            )

            emitted_artifacts = (
                CENTERED_EMITTED_ARTIFACTS
                if modality_cfg.apply_subject_baseline_centering
                else UNCENTERED_EMITTED_ARTIFACTS
            )
            staging_map: dict[str, Path] = {FOLD_STATS_FILENAME: staging_fold_stats}
            if modality_cfg.apply_subject_baseline_centering:
                staging_map[SUBJECT_CENTROIDS_FILENAME] = staging_centroids
                staging_map[WINDOW_EMBEDDINGS_CENTERED_FILENAME] = staging_centered_win

            n_subjects = len({str(v) for v in raw_win_tbl.column("subject_id").to_pylist()})
            elapsed_pre = max(time.monotonic() - start_ts, 1e-6)
            candidate_report = NormalizationAuditReport(
                dataset=request.dataset,
                modality=request.modality,
                encoder_name=request.encoder_name,
                is_synthetic=request.synthetic,
                generated_at_utc=utc_now_iso(),
                git_sha=get_git_sha(request.repo_root),
                config_hash=hash_config(request.config),
                encoder_config_hash=emb_audit.encoder_config_hash,
                manifest_sha256=manifest_sha,
                window_ids_sha256=window_ids_sha,
                window_embeddings_sha256=raw_win_sha,
                baseline_embeddings_sha256=raw_base_sha,
                split_sha256_by_protocol=split_shas,
                embedding_dim=embedding_dim,
                apply_subject_baseline_centering=modality_cfg.apply_subject_baseline_centering,
                apply_fold_local_zscore=modality_cfg.apply_fold_local_zscore,
                fold_calibration_subset=modality_cfg.fold_calibration_subset,
                min_calibration_windows=norm_cfg.min_calibration_windows,
                centered_artifacts_emitted=modality_cfg.apply_subject_baseline_centering,
                emitted_artifacts=emitted_artifacts,
                n_subjects=n_subjects,
                n_windows=raw_win_tbl.num_rows,
                n_baselines=n_baselines,
                n_fold_stats_rows=fold_stats_tbl.num_rows,
                calibration_fallback_folds=fallbacks,
                suppression=suppression,
                fold_scale_summaries=summaries,
                fold_max_abs_diff_mean=0.0,
                fold_max_abs_diff_std=0.0,
                centered_max_abs_diff=0.0
                if modality_cfg.apply_subject_baseline_centering
                else None,
                centered_median_dim_std=0.0
                if modality_cfg.apply_subject_baseline_centering
                else None,
                fold_min_median_dim_std=0.0,
                nan_inf_count=0,
                collapsed_subjects=(),
                cache_hit=False,
                elapsed_sec=elapsed_pre,
                dvc_status=dvc_status,
                mlflow_run_id=None,
                passed=False,
                errors=(),
                warnings=tuple(run_warnings),
            )

            eval_res = evaluate_normalization(
                normalized_dir=normalized_dir,
                processed_dir=processed_dir,
                splits_dir=splits_dir,
                embeddings_dir=embeddings_dir,
                dataset_cfg=dataset_cfg,
                splits_cfg=splits_cfg,
                norm_cfg=norm_cfg,
                embeddings_cfg=request.config.embeddings,
                modality=request.modality,
                encoder_name=request.encoder_name,
                is_synthetic=request.synthetic,
                strict_full=request.strict_full,
                candidate_report=candidate_report,
                artifact_paths=staging_map,
            )
            if not eval_res.passed or eval_res.audit_report is None:
                err_msg = "; ".join(eval_res.errors) or "Staging verification failed"
                raise NormalizationError(err_msg)

            final_report = eval_res.audit_report.model_copy(
                update={"elapsed_sec": max(time.monotonic() - start_ts, 1e-6)}
            )

            # Commit-marker-ordered atomic promotion + stale centered artifact cleanup
            _refuse_symlink_targets(
                [audit_path, fold_stats_path, centroids_path, centered_win_path]
            )
            audit_path.unlink(missing_ok=True)
            os.replace(staging_fold_stats, fold_stats_path)
            if modality_cfg.apply_subject_baseline_centering:
                os.replace(staging_centroids, centroids_path)
                os.replace(staging_centered_win, centered_win_path)
            else:
                centroids_path.unlink(missing_ok=True)
                centered_win_path.unlink(missing_ok=True)
            atomic_write_json(audit_path, final_report)
        except EmbeddingError as exc:
            raise NormalizationError(str(exc)) from exc
        except ComputeError as exc:
            raise NormalizationError(str(exc)) from exc
        finally:
            for s_path in staging_files:
                s_path.unlink(missing_ok=True)

        if not request.skip_cloud:
            run_id = _log_normalization_to_mlflow(
                request=request,
                norm_cfg=norm_cfg,
                report=final_report,
                audit_path=audit_path,
                tracking_backend=tracking_backend,
            )
            if run_id is not None:
                final_report = final_report.model_copy(update={"mlflow_run_id": run_id})
                try:
                    atomic_write_json(audit_path, final_report)
                except ComputeError as exc:
                    raise NormalizationError(str(exc)) from exc

        return final_report
