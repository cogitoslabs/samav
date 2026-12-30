"""Window-weighted subject-suppression diagnostics and 5-gate zero-leakage verifier."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from numpy.typing import NDArray
from pydantic import ValidationError

from samav.compute.runtime import read_bounded_json
from samav.config.schema import (
    DatasetConfig,
    EmbeddingsConfig,
    EncoderName,
    Modality,
    NormalizationConfig,
    SplitProtocol,
    SplitsConfig,
)
from samav.embeddings.base import (
    BASELINE_EMBEDDINGS_FILENAME,
    EMBEDDING_AUDIT_FILENAME,
    WINDOW_EMBEDDINGS_FILENAME,
    EmbeddingAuditReport,
    compute_encoder_config_hash,
)
from samav.embeddings.verifier import (
    compute_file_sha256,
    compute_window_ids_sha256,
    extract_embedding_matrix,
    read_bounded_parquet,
    validate_embedding_table_schema,
)
from samav.errors import ComputeError, EmbeddingError, LeakageError, NormalizationError
from samav.normalization.centroid import (
    center_window_embeddings,
    compute_subject_centroids,
    validate_subject_centroids_schema,
)
from samav.normalization.fold_scaler import (
    apply_fold_zscore,
    compute_fold_stats,
    validate_fold_stats_schema,
)
from samav.normalization.schemas import (
    CENTERED_EMITTED_ARTIFACTS,
    FOLD_STATS_FILENAME,
    NORMALIZATION_AUDIT_FILENAME,
    SUBJECT_CENTROIDS_FILENAME,
    UNCENTERED_EMITTED_ARTIFACTS,
    WINDOW_EMBEDDINGS_CENTERED_FILENAME,
    FoldScaleSummary,
    NormalizationAuditReport,
    NormalizationVerificationResult,
    SubjectSuppressionMetrics,
)
from samav.splits.schemas import SplitAuditReport
from samav.splits.verifier import assert_no_leakage, compute_split_sha256

NORM_MANIFEST_COLUMNS: Final[tuple[str, ...]] = (
    "window_id",
    "subject_id",
    "stimulus_id",
    "trial_idx",
    "window_idx",
    "valence_bin",
    "arousal_bin",
    "quadrant",
    "is_neutral_arousal",
)
_VAR_TOTAL_EPS: Final[float] = 1e-12
_ZSCORE_CHUNK_ROWS: Final[int] = 512


@dataclass(frozen=True)
class _LoadedGate1Artifacts:
    manifest_tbl: pa.Table
    split_tables: dict[SplitProtocol, pa.Table]
    embedding_dim: int
    raw_win_tbl: pa.Table
    raw_base_tbl: pa.Table | None
    fold_stats_tbl: pa.Table
    centered_tbl: pa.Table | None
    centroids_tbl: pa.Table | None


@dataclass(frozen=True)
class _Gate2Result:
    nan_inf_count: int
    fs_keys: list[tuple[str, int]]
    fs_n_trains: list[int]
    fs_mean_mat: NDArray[np.float32]
    fs_std_mat: NDArray[np.float32]
    target_tbl: pa.Table
    c_win_mat: NDArray[np.float32] | None
    errors: list[str]
    warnings: list[str]


def _read_parquet_safe(path: Path, *, max_bytes: int, label: str) -> pa.Table:
    try:
        return read_bounded_parquet(path, max_bytes=max_bytes, label=label)
    except EmbeddingError as exc:
        raise NormalizationError(str(exc)) from exc


def _compute_file_sha256_safe(path: Path) -> str:
    try:
        return compute_file_sha256(path)
    except (EmbeddingError, OSError) as exc:
        raise NormalizationError(str(exc)) from exc


def load_manifest_for_normalization(
    processed_dir: Path,
    *,
    max_manifest_bytes: int,
    columns: Sequence[str] = NORM_MANIFEST_COLUMNS,
) -> tuple[pa.Table, str]:
    """Load strictly non-audit manifest columns with symlink and byte-size enforcement."""
    for col in columns:
        if col.startswith("audit_"):
            msg = f"Normalization is forbidden from reading audit column {col!r}"
            raise NormalizationError(msg)

    manifest_path = processed_dir / "manifest.parquet"
    if manifest_path.is_symlink():
        msg = f"Refusing symlink manifest.parquet: {manifest_path}"
        raise NormalizationError(msg)
    if not manifest_path.is_file():
        msg = f"Required manifest.parquet not found: {manifest_path}"
        raise NormalizationError(msg)

    size_bytes = manifest_path.stat().st_size
    if size_bytes > max_manifest_bytes:
        msg = (
            f"manifest.parquet exceeds max_manifest_bytes "
            f"({size_bytes} > {max_manifest_bytes}): {manifest_path}"
        )
        raise NormalizationError(msg)

    manifest_sha = _compute_file_sha256_safe(manifest_path)
    try:
        table = pq.read_table(manifest_path, columns=list(columns))
    except (OSError, pa.ArrowException, ValueError) as exc:
        msg = f"Failed to read manifest.parquet {manifest_path}: {exc}"
        raise NormalizationError(msg) from exc

    for col in columns:
        null_count = int(table.column(col).null_count)
        if null_count > 0:
            msg = f"manifest.parquet column {col!r} contains {null_count} null value(s)"
            raise NormalizationError(msg)
    return table, manifest_sha


def load_and_verify_splits(
    *,
    splits_dir: Path,
    manifest_table: pa.Table,
    splits_cfg: SplitsConfig,
    norm_cfg: NormalizationConfig,
) -> tuple[dict[SplitProtocol, pa.Table], dict[SplitProtocol, str], SplitAuditReport]:
    """Load split_audit.json and protocol Parquet tables, running assert_no_leakage()."""
    if splits_dir.is_symlink():
        msg = f"Refusing symlink splits directory: {splits_dir}"
        raise NormalizationError(msg)
    if not splits_dir.is_dir():
        msg = f"Required splits directory not found: {splits_dir}"
        raise NormalizationError(msg)

    split_audit_path = splits_dir / "split_audit.json"
    try:
        split_audit = read_bounded_json(
            split_audit_path,
            SplitAuditReport,
            max_bytes=norm_cfg.max_audit_json_bytes,
        )
    except (ComputeError, ValidationError, OSError) as exc:
        msg = f"Failed to read split_audit.json: {exc}"
        raise NormalizationError(msg) from exc

    if not split_audit.passed:
        msg = f"Upstream split_audit.json did not pass: {split_audit.errors}"
        raise NormalizationError(msg)

    tables: dict[SplitProtocol, pa.Table] = {}
    shas: dict[SplitProtocol, str] = {}
    for protocol in splits_cfg.protocols:
        split_tbl = _read_parquet_safe(
            splits_dir / f"{protocol}.parquet",
            max_bytes=norm_cfg.max_split_parquet_bytes,
            label=f"split {protocol}",
        )
        try:
            assert_no_leakage(
                manifest_table,
                split_tbl,
                protocol,
                require_both_classes=splits_cfg.require_both_classes,
            )
            live_sha = compute_split_sha256(split_tbl)
        except LeakageError as exc:
            msg = f"Upstream split leakage/validation failure for protocol={protocol}: {exc}"
            raise NormalizationError(msg) from exc

        recorded_proto = split_audit.protocols.get(protocol)
        if recorded_proto is None:
            msg = f"split_audit.json missing protocol entry: {protocol!r}"
            raise NormalizationError(msg)
        if recorded_proto.split_sha256 != live_sha:
            msg = (
                f"split_sha256 drift for protocol={protocol}: "
                f"audit={recorded_proto.split_sha256}, live={live_sha}"
            )
            raise NormalizationError(msg)

        tables[protocol] = split_tbl
        shas[protocol] = live_sha

    return tables, shas, split_audit


def validate_upstream_embedding_audit(
    *,
    embeddings_dir: Path,
    norm_cfg: NormalizationConfig,
    embeddings_cfg: EmbeddingsConfig | None,
    dataset_name: str,
    modality: Modality,
    encoder_name: EncoderName,
    is_synthetic: bool,
    manifest_sha: str,
    window_ids_sha: str,
) -> tuple[EmbeddingAuditReport, list[str]]:
    """Load and validate upstream embedding_audit.json against live metadata & hashes."""
    if embeddings_dir.is_symlink():
        msg = f"Refusing symlink embeddings directory: {embeddings_dir}"
        raise NormalizationError(msg)
    if not embeddings_dir.is_dir():
        msg = f"Required embeddings directory not found: {embeddings_dir}"
        raise NormalizationError(msg)

    emb_audit_path = embeddings_dir / EMBEDDING_AUDIT_FILENAME
    try:
        emb_audit = read_bounded_json(
            emb_audit_path,
            EmbeddingAuditReport,
            max_bytes=norm_cfg.max_audit_json_bytes,
        )
    except (ComputeError, ValidationError, OSError) as exc:
        msg = f"Failed to read upstream {EMBEDDING_AUDIT_FILENAME}: {exc}"
        raise NormalizationError(msg) from exc

    errors: list[str] = []
    if not emb_audit.passed:
        errors.append(f"Upstream {EMBEDDING_AUDIT_FILENAME} did not pass: {emb_audit.errors}")
    for field_name, actual, expected in (
        ("dataset", emb_audit.dataset, dataset_name),
        ("modality", emb_audit.modality, modality),
        ("encoder_name", emb_audit.encoder_name, encoder_name),
        ("is_synthetic", emb_audit.is_synthetic, is_synthetic),
    ):
        if actual != expected:
            errors.append(
                f"Upstream embedding_audit {field_name} mismatch: "
                f"got {actual!r}, expected {expected!r}"
            )
    if emb_audit.manifest_sha256 != manifest_sha:
        errors.append("Upstream embedding_audit manifest_sha256 differs from live manifest")
    if emb_audit.window_ids_sha256 != window_ids_sha:
        errors.append("Upstream embedding_audit window_ids_sha256 differs from live manifest")

    if (
        embeddings_cfg is not None
        and embeddings_cfg.modality == modality
        and embeddings_cfg.encoder_name == encoder_name
    ):
        expected_enc_hash = compute_encoder_config_hash(embeddings_cfg)
        if emb_audit.encoder_config_hash != expected_enc_hash:
            errors.append(
                "Upstream embedding_audit encoder_config_hash mismatch: "
                f"got {emb_audit.encoder_config_hash}, expected {expected_enc_hash}"
            )
        if emb_audit.embedding_dim != embeddings_cfg.embedding_dim:
            errors.append(
                "Upstream embedding_audit embedding_dim mismatch: "
                f"got {emb_audit.embedding_dim}, expected {embeddings_cfg.embedding_dim}"
            )
    return emb_audit, errors


def _compute_isvr_and_centroid_dist(
    matrix: NDArray[np.float32],
    subject_ids: Sequence[str],
) -> tuple[float, float]:
    """Compute window-weighted (ISVR, mean_subject_centroid_distance) in float64."""
    if matrix.shape[0] == 0 or len(subject_ids) != matrix.shape[0]:
        return 0.0, 0.0
    mat64 = matrix.astype(np.float64, copy=False)
    global_mean = np.mean(mat64, axis=0)
    diffs = mat64 - global_mean
    var_total = float(np.mean(np.sum(diffs * diffs, axis=1)))

    idx_by_subj: dict[str, list[int]] = {}
    for idx, sid in enumerate(subject_ids):
        idx_by_subj.setdefault(sid, []).append(idx)

    n_total = float(mat64.shape[0])
    var_between = 0.0
    centroid_dist_sum = 0.0
    for idxs in idx_by_subj.values():
        weight = float(len(idxs)) / n_total
        subj_mean = np.mean(mat64[idxs], axis=0)
        delta = subj_mean - global_mean
        sq_dist = float(np.dot(delta, delta))
        var_between += weight * sq_dist
        centroid_dist_sum += weight * float(np.sqrt(max(sq_dist, 0.0)))

    if var_total <= _VAR_TOTAL_EPS:
        return 0.0, centroid_dist_sum
    return min(1.0, max(0.0, var_between / var_total)), centroid_dist_sum


def compute_subject_suppression_metrics(
    *,
    raw_window_table: pa.Table,
    target_window_table: pa.Table,
    fold_stats_table: pa.Table,
    split_tables_by_protocol: Mapping[SplitProtocol, pa.Table],
    embedding_dim: int,
    apply_subject_baseline_centering: bool,
    apply_fold_local_zscore: bool,
) -> SubjectSuppressionMetrics:
    """Compute deterministic window-weighted ISVR and centroid-distance diagnostics."""
    raw_mat = extract_embedding_matrix(raw_window_table, embedding_dim=embedding_dim)
    raw_sids = [str(v) for v in raw_window_table.column("subject_id").to_pylist()]
    isvr_before, dist_before = _compute_isvr_and_centroid_dist(raw_mat, raw_sids)

    if apply_subject_baseline_centering:
        tgt_mat = extract_embedding_matrix(target_window_table, embedding_dim=embedding_dim)
        tgt_sids = [str(v) for v in target_window_table.column("subject_id").to_pylist()]
        isvr_after, dist_after = _compute_isvr_and_centroid_dist(tgt_mat, tgt_sids)
        reduction_pct = (
            100.0 * (isvr_before - isvr_after) / isvr_before
            if isvr_before > _VAR_TOTAL_EPS
            else 0.0
        )
    else:
        tgt_mat, tgt_sids = raw_mat, raw_sids
        isvr_after, dist_after, reduction_pct = isvr_before, dist_before, 0.0

    tgt_wids = [int(v) for v in target_window_table.column("window_id").to_pylist()]
    wid_to_row = {wid: idx for idx, wid in enumerate(tgt_wids)}

    fold_isvrs: list[float] = []
    for protocol in sorted(split_tables_by_protocol):
        split_tbl = split_tables_by_protocol[protocol]
        train_by_fold: dict[int, list[int]] = {}
        for fid, wid, role in zip(
            split_tbl.column("fold_id").to_pylist(),
            split_tbl.column("window_id").to_pylist(),
            split_tbl.column("role").to_pylist(),
            strict=True,
        ):
            if role == "train":
                train_by_fold.setdefault(int(fid), []).append(int(wid))

        for fid in sorted(train_by_fold):
            row_idxs = [wid_to_row[wid] for wid in train_by_fold[fid]]
            fold_sub_sids = [tgt_sids[i] for i in row_idxs]
            if apply_fold_local_zscore:
                sub_tbl = target_window_table.take(pa.array(row_idxs, type=pa.int64()))
                z_tbl = apply_fold_zscore(sub_tbl, fold_stats_table, protocol, fid)
                z_mat = extract_embedding_matrix(z_tbl, embedding_dim=embedding_dim)
            else:
                z_mat = tgt_mat[np.asarray(row_idxs, dtype=np.int64)]
            f_isvr, _ = _compute_isvr_and_centroid_dist(z_mat, fold_sub_sids)
            fold_isvrs.append(f_isvr)

    fold_train_isvr_mean = float(np.mean(fold_isvrs)) if fold_isvrs else 0.0
    return SubjectSuppressionMetrics(
        isvr_before=isvr_before,
        isvr_after=isvr_after,
        isvr_reduction_pct=reduction_pct,
        centroid_dist_before=dist_before,
        centroid_dist_after=dist_after,
        fold_train_isvr_mean=min(1.0, max(0.0, fold_train_isvr_mean)),
    )


def _check_window_alignment_with_manifest(
    *,
    win_table: pa.Table,
    manifest_table: pa.Table,
    label: str,
) -> list[str]:
    """Check 100% ascending window_id and (subject_id, trial_idx, window_idx) alignment."""
    manifest_map: dict[int, tuple[str, int, int]] = {
        int(wid): (str(sid), int(t_idx), int(w_idx))
        for wid, sid, t_idx, w_idx in zip(
            manifest_table.column("window_id").to_pylist(),
            manifest_table.column("subject_id").to_pylist(),
            manifest_table.column("trial_idx").to_pylist(),
            manifest_table.column("window_idx").to_pylist(),
            strict=True,
        )
    }
    expected_wids = sorted(manifest_map)
    actual_wids = [int(v) for v in win_table.column("window_id").to_pylist()]
    if actual_wids != expected_wids:
        return [
            f"{label} window_id alignment mismatch vs manifest.parquet "
            f"(actual={len(actual_wids)}, expected={len(expected_wids)})"
        ]

    mismatches = sum(
        1
        for wid, sid, t_idx, w_idx in zip(
            actual_wids,
            (str(v) for v in win_table.column("subject_id").to_pylist()),
            (int(v) for v in win_table.column("trial_idx").to_pylist()),
            (int(v) for v in win_table.column("window_idx").to_pylist()),
            strict=True,
        )
        if manifest_map[wid] != (sid, t_idx, w_idx)
    )
    if mismatches > 0:
        return [
            f"{label} (subject_id, trial_idx, window_idx) mismatch vs manifest for "
            f"{mismatches} row(s)"
        ]
    return []


def _extract_fold_stats_matrices(
    table: pa.Table,
    *,
    embedding_dim: int,
) -> tuple[list[tuple[str, int]], list[int], NDArray[np.float32], NDArray[np.float32]]:
    protos = [str(v) for v in table.column("protocol").to_pylist()]
    fids = [int(v) for v in table.column("fold_id").to_pylist()]
    n_trains = [int(v) for v in table.column("n_train_windows").to_pylist()]
    mean_mat = np.asarray(
        np.column_stack(
            [table.column(f"mean_{d}").to_numpy(zero_copy_only=False) for d in range(embedding_dim)]
        ),
        dtype=np.float32,
    )
    std_mat = np.asarray(
        np.column_stack(
            [table.column(f"std_{d}").to_numpy(zero_copy_only=False) for d in range(embedding_dim)]
        ),
        dtype=np.float32,
    )
    return list(zip(protos, fids, strict=True)), n_trains, mean_mat, std_mat


def _check_report_metadata_and_artifacts(
    *,
    report: NormalizationAuditReport,
    dataset_cfg: DatasetConfig,
    splits_cfg: SplitsConfig,
    norm_cfg: NormalizationConfig,
    modality: Modality,
    encoder_name: EncoderName,
    is_synthetic: bool,
    is_staging: bool,
    normalized_dir: Path,
    resolve_artifact: Mapping[str, Path] | None,
) -> list[str]:
    del splits_cfg
    modality_cfg = norm_cfg.for_modality(modality)
    expected_emitted = (
        CENTERED_EMITTED_ARTIFACTS
        if modality_cfg.apply_subject_baseline_centering
        else UNCENTERED_EMITTED_ARTIFACTS
    )
    errors: list[str] = []
    for field_name, actual, expected in (
        ("dataset", report.dataset, dataset_cfg.name),
        ("modality", report.modality, modality),
        ("encoder_name", report.encoder_name, encoder_name),
        ("is_synthetic", report.is_synthetic, is_synthetic),
        (
            "apply_subject_baseline_centering",
            report.apply_subject_baseline_centering,
            modality_cfg.apply_subject_baseline_centering,
        ),
        (
            "apply_fold_local_zscore",
            report.apply_fold_local_zscore,
            modality_cfg.apply_fold_local_zscore,
        ),
        (
            "fold_calibration_subset",
            report.fold_calibration_subset,
            modality_cfg.fold_calibration_subset,
        ),
        (
            "min_calibration_windows",
            report.min_calibration_windows,
            norm_cfg.min_calibration_windows,
        ),
        (
            "centered_artifacts_emitted",
            report.centered_artifacts_emitted,
            modality_cfg.apply_subject_baseline_centering,
        ),
        ("emitted_artifacts", report.emitted_artifacts, expected_emitted),
    ):
        if actual != expected:
            errors.append(f"Gate 1 {field_name} mismatch: report={actual!r}, expected={expected!r}")

    if not is_staging and not report.centered_artifacts_emitted:
        for stale_name in (WINDOW_EMBEDDINGS_CENTERED_FILENAME, SUBJECT_CENTROIDS_FILENAME):
            stale_path = normalized_dir / stale_name
            if stale_path.exists() or stale_path.is_symlink():
                errors.append(
                    f"Gate 1 stale artifact present while centered_artifacts_emitted=False: "
                    f"{stale_path}"
                )

    for art_name in expected_emitted:
        if is_staging and art_name == NORMALIZATION_AUDIT_FILENAME:
            continue
        art_path = (
            resolve_artifact[art_name]
            if resolve_artifact is not None and art_name in resolve_artifact
            else normalized_dir / art_name
        )
        if art_path.is_symlink() or not art_path.is_file():
            errors.append(f"Gate 1 required artifact missing or symlink: {art_path}")
    return errors


def _load_and_validate_gate1_inputs(
    *,
    report: NormalizationAuditReport,
    processed_dir: Path,
    splits_dir: Path,
    embeddings_dir: Path,
    normalized_dir: Path,
    dataset_cfg: DatasetConfig,
    splits_cfg: SplitsConfig,
    norm_cfg: NormalizationConfig,
    embeddings_cfg: EmbeddingsConfig | None,
    modality: Modality,
    encoder_name: EncoderName,
    is_synthetic: bool,
    artifact_paths: Mapping[str, Path] | None,
) -> tuple[_LoadedGate1Artifacts, list[str]]:
    def _path(name: str) -> Path:
        if artifact_paths is not None and name in artifact_paths:
            return artifact_paths[name]
        return normalized_dir / name

    errors: list[str] = []
    modality_cfg = norm_cfg.for_modality(modality)
    manifest_tbl, manifest_sha = load_manifest_for_normalization(
        processed_dir,
        max_manifest_bytes=norm_cfg.max_manifest_bytes,
    )
    manifest_wids = [int(v) for v in manifest_tbl.column("window_id").to_pylist()]
    window_ids_sha = compute_window_ids_sha256(manifest_wids)
    if len(manifest_wids) > norm_cfg.max_windows:
        errors.append(
            f"Gate 1 window count ({len(manifest_wids)}) exceeds max_windows "
            f"({norm_cfg.max_windows})"
        )

    emb_audit, emb_errs = validate_upstream_embedding_audit(
        embeddings_dir=embeddings_dir,
        norm_cfg=norm_cfg,
        embeddings_cfg=embeddings_cfg,
        dataset_name=dataset_cfg.name,
        modality=modality,
        encoder_name=encoder_name,
        is_synthetic=is_synthetic,
        manifest_sha=manifest_sha,
        window_ids_sha=window_ids_sha,
    )
    errors.extend(f"Gate 1 {e}" for e in emb_errs)

    split_tables, live_split_shas, _ = load_and_verify_splits(
        splits_dir=splits_dir,
        manifest_table=manifest_tbl,
        splits_cfg=splits_cfg,
        norm_cfg=norm_cfg,
    )

    embedding_dim = emb_audit.embedding_dim
    for label, actual, expected in (
        ("embedding_dim", report.embedding_dim, embedding_dim),
        ("manifest_sha256", report.manifest_sha256, manifest_sha),
        ("window_ids_sha256", report.window_ids_sha256, window_ids_sha),
        ("encoder_config_hash", report.encoder_config_hash, emb_audit.encoder_config_hash),
        ("split_sha256_by_protocol", report.split_sha256_by_protocol, live_split_shas),
    ):
        if actual != expected:
            suffix = "drift" if "sha256" in label or "hash" in label else "mismatch"
            errors.append(f"Gate 1 {label} {suffix} vs live upstream artifact")

    raw_win_path = embeddings_dir / WINDOW_EMBEDDINGS_FILENAME
    if report.window_embeddings_sha256 != _compute_file_sha256_safe(raw_win_path):
        errors.append("Gate 1 window_embeddings_sha256 drift vs live cache")
    raw_win_tbl = _read_parquet_safe(
        raw_win_path,
        max_bytes=norm_cfg.max_parquet_bytes,
        label="window_embeddings",
    )
    raw_win_schema_errs = validate_embedding_table_schema(
        raw_win_tbl, kind="window", embedding_dim=embedding_dim
    )
    errors.extend(f"Gate 1 {e}" for e in raw_win_schema_errs)
    if not raw_win_schema_errs:
        errors.extend(
            f"Gate 1 {e}"
            for e in _check_window_alignment_with_manifest(
                win_table=raw_win_tbl,
                manifest_table=manifest_tbl,
                label="window_embeddings",
            )
        )

    raw_base_tbl: pa.Table | None = None
    if modality_cfg.apply_subject_baseline_centering:
        raw_base_path = embeddings_dir / BASELINE_EMBEDDINGS_FILENAME
        if report.baseline_embeddings_sha256 != _compute_file_sha256_safe(raw_base_path):
            errors.append("Gate 1 baseline_embeddings_sha256 drift vs live cache")
        raw_base_tbl = _read_parquet_safe(
            raw_base_path,
            max_bytes=norm_cfg.max_parquet_bytes,
            label="baseline_embeddings",
        )
        errors.extend(
            f"Gate 1 {e}"
            for e in validate_embedding_table_schema(
                raw_base_tbl, kind="baseline", embedding_dim=embedding_dim
            )
        )

    fold_stats_tbl = _read_parquet_safe(
        _path(FOLD_STATS_FILENAME),
        max_bytes=norm_cfg.max_parquet_bytes,
        label="fold_stats",
    )
    errors.extend(
        f"Gate 1 {e}"
        for e in validate_fold_stats_schema(fold_stats_tbl, embedding_dim=embedding_dim)
    )

    centered_tbl: pa.Table | None = None
    centroids_tbl: pa.Table | None = None
    if modality_cfg.apply_subject_baseline_centering:
        centered_tbl = _read_parquet_safe(
            _path(WINDOW_EMBEDDINGS_CENTERED_FILENAME),
            max_bytes=norm_cfg.max_parquet_bytes,
            label="window_embeddings_centered",
        )
        centroids_tbl = _read_parquet_safe(
            _path(SUBJECT_CENTROIDS_FILENAME),
            max_bytes=norm_cfg.max_parquet_bytes,
            label="subject_centroids",
        )
        cent_win_errs = validate_embedding_table_schema(
            centered_tbl, kind="window", embedding_dim=embedding_dim
        )
        errors.extend(f"Gate 1 {e}" for e in cent_win_errs)
        errors.extend(
            f"Gate 1 {e}"
            for e in validate_subject_centroids_schema(centroids_tbl, embedding_dim=embedding_dim)
        )
        if not cent_win_errs:
            errors.extend(
                f"Gate 1 {e}"
                for e in _check_window_alignment_with_manifest(
                    win_table=centered_tbl,
                    manifest_table=manifest_tbl,
                    label="window_embeddings_centered",
                )
            )

    if not raw_win_schema_errs:
        live_n_subjects = len({str(v) for v in raw_win_tbl.column("subject_id").to_pylist()})
        expected_n_baselines = raw_base_tbl.num_rows if raw_base_tbl is not None else 0
        for count_name, actual, expected in (
            ("n_subjects", report.n_subjects, live_n_subjects),
            ("n_windows", report.n_windows, raw_win_tbl.num_rows),
            ("n_baselines", report.n_baselines, expected_n_baselines),
            ("n_fold_stats_rows", report.n_fold_stats_rows, fold_stats_tbl.num_rows),
        ):
            if actual != expected:
                errors.append(f"Gate 1 {count_name} mismatch: report={actual}, live={expected}")

    artifacts = _LoadedGate1Artifacts(
        manifest_tbl=manifest_tbl,
        split_tables=split_tables,
        embedding_dim=embedding_dim,
        raw_win_tbl=raw_win_tbl,
        raw_base_tbl=raw_base_tbl,
        fold_stats_tbl=fold_stats_tbl,
        centered_tbl=centered_tbl,
        centroids_tbl=centroids_tbl,
    )
    return artifacts, errors


def _max_abs_zscore_chunked(
    target_mat64: NDArray[np.float64],
    mean64: NDArray[np.float64],
    std64: NDArray[np.float64],
) -> float:
    max_abs = 0.0
    n_rows = target_mat64.shape[0]
    for start in range(0, n_rows, _ZSCORE_CHUNK_ROWS):
        chunk = (target_mat64[start : start + _ZSCORE_CHUNK_ROWS] - mean64) / std64
        chunk_max = float(np.max(np.abs(chunk)))
        if chunk_max > max_abs:
            max_abs = chunk_max
    return max_abs


def _check_gate2_numerical_hygiene(
    *,
    artifacts: _LoadedGate1Artifacts,
    norm_cfg: NormalizationConfig,
    modality: Modality,
) -> _Gate2Result:
    modality_cfg = norm_cfg.for_modality(modality)
    errors: list[str] = []
    warnings: list[str] = []
    nan_inf_count = 0
    zscore_eps_f32 = np.float32(norm_cfg.zscore_eps)
    fs_keys, fs_n_trains, fs_mean_mat, fs_std_mat = _extract_fold_stats_matrices(
        artifacts.fold_stats_tbl,
        embedding_dim=artifacts.embedding_dim,
    )
    nan_inf_count += int(np.count_nonzero(~np.isfinite(fs_mean_mat)))
    nan_inf_count += int(np.count_nonzero(~np.isfinite(fs_std_mat)))
    if np.any(fs_std_mat < zscore_eps_f32):
        errors.append(f"Gate 2 fold_stats contains std < zscore_eps ({norm_cfg.zscore_eps:.3e})")
    for (proto, fid), n_tr in zip(fs_keys, fs_n_trains, strict=True):
        if n_tr < norm_cfg.min_train_windows_per_fold:
            errors.append(
                f"Gate 2 protocol={proto} fold_id={fid} n_train_windows ({n_tr}) < "
                f"min_train_windows_per_fold ({norm_cfg.min_train_windows_per_fold})"
            )

    c_win_mat: NDArray[np.float32] | None = None
    if artifacts.centered_tbl is not None and artifacts.centroids_tbl is not None:
        c_win_mat = extract_embedding_matrix(
            artifacts.centered_tbl, embedding_dim=artifacts.embedding_dim
        )
        c_sub_mat = extract_embedding_matrix(
            artifacts.centroids_tbl, embedding_dim=artifacts.embedding_dim
        )
        nan_inf_count += int(np.count_nonzero(~np.isfinite(c_win_mat)))
        nan_inf_count += int(np.count_nonzero(~np.isfinite(c_sub_mat)))

    if nan_inf_count > 0:
        errors.append(f"Gate 2 detected {nan_inf_count} NaN/Inf value(s) across emitted tables")

    target_tbl = (
        artifacts.centered_tbl if artifacts.centered_tbl is not None else artifacts.raw_win_tbl
    )
    if modality_cfg.apply_fold_local_zscore and nan_inf_count == 0:
        target_mat = extract_embedding_matrix(target_tbl, embedding_dim=artifacts.embedding_dim)
        target_mat64 = target_mat.astype(np.float64, copy=False)
        for row_idx, (proto, fid) in enumerate(fs_keys):
            std64 = fs_std_mat[row_idx].astype(np.float64)
            if np.any(std64 <= 0.0):
                continue
            mean64 = fs_mean_mat[row_idx].astype(np.float64)
            max_abs_out = _max_abs_zscore_chunked(target_mat64, mean64, std64)
            clamped_cnt = int(np.count_nonzero(fs_std_mat[row_idx] <= zscore_eps_f32))
            if clamped_cnt > 0 or max_abs_out > norm_cfg.max_abs_zscore_output:
                warnings.append(
                    f"Gate 2 extreme/clamped z-score warning for protocol={proto} fold_id={fid}: "
                    f"clamped_dim_count={clamped_cnt}, max_abs_output={max_abs_out:.3f} "
                    f"(threshold={norm_cfg.max_abs_zscore_output:.3f})"
                )

    return _Gate2Result(
        nan_inf_count=nan_inf_count,
        fs_keys=fs_keys,
        fs_n_trains=fs_n_trains,
        fs_mean_mat=fs_mean_mat,
        fs_std_mat=fs_std_mat,
        target_tbl=target_tbl,
        c_win_mat=c_win_mat,
        errors=errors,
        warnings=warnings,
    )


def _check_gate3_anti_collapse(
    *,
    artifacts: _LoadedGate1Artifacts,
    gate2: _Gate2Result,
    norm_cfg: NormalizationConfig,
) -> tuple[float, float | None, list[str], list[str]]:
    errors: list[str] = []
    fold_medians = [
        float(np.median(gate2.fs_std_mat[i].astype(np.float64))) for i in range(len(gate2.fs_keys))
    ]
    fold_min_median_dim_std = min(fold_medians) if fold_medians else 0.0
    if fold_min_median_dim_std <= norm_cfg.min_median_dim_std:
        errors.append(
            f"Gate 3 fold_stats min median dim std ({fold_min_median_dim_std:.3e}) <= "
            f"min_median_dim_std ({norm_cfg.min_median_dim_std:.3e})"
        )

    centered_median_dim_std: float | None = None
    collapsed_subjects: list[str] = []
    if (
        gate2.c_win_mat is not None
        and artifacts.centered_tbl is not None
        and gate2.nan_inf_count == 0
    ):
        dim_stds = np.std(gate2.c_win_mat.astype(np.float64, copy=False), axis=0, ddof=0)
        centered_median_dim_std = float(np.median(dim_stds))
        if centered_median_dim_std <= norm_cfg.min_median_dim_std:
            errors.append(
                f"Gate 3 centered median dim std ({centered_median_dim_std:.3e}) <= "
                f"min_median_dim_std ({norm_cfg.min_median_dim_std:.3e})"
            )
        c_sids = [str(v) for v in artifacts.centered_tbl.column("subject_id").to_pylist()]
        idx_by_sid: dict[str, list[int]] = {}
        for idx, sid in enumerate(c_sids):
            idx_by_sid.setdefault(sid, []).append(idx)
        for sid in sorted(idx_by_sid):
            sub_mat = gate2.c_win_mat[idx_by_sid[sid]].astype(np.float64, copy=False)
            if float(np.max(np.std(sub_mat, axis=0, ddof=0))) <= norm_cfg.subject_collapse_std_eps:
                collapsed_subjects.append(sid)
        if collapsed_subjects:
            errors.append(
                f"Gate 3 collapsed constant-vector subject(s) detected: {collapsed_subjects}"
            )
    return fold_min_median_dim_std, centered_median_dim_std, collapsed_subjects, errors


def _compare_fold_scale_summaries(
    reported: Sequence[FoldScaleSummary],
    recomputed: Sequence[FoldScaleSummary],
    *,
    atol: float,
) -> list[str]:
    if len(reported) != len(recomputed):
        return [
            f"Gate 4 fold_scale_summaries count mismatch: "
            f"report={len(reported)}, recomputed={len(recomputed)}"
        ]
    errors: list[str] = []
    for rep, rec in zip(reported, recomputed, strict=True):
        key_rep = (rep.protocol, rep.fold_id)
        key_rec = (rec.protocol, rec.fold_id)
        if (
            key_rep != key_rec
            or rep.n_train_windows != rec.n_train_windows
            or rep.used_fallback != rec.used_fallback
            or rep.clamped_dim_count != rec.clamped_dim_count
        ):
            errors.append(
                f"Gate 4 fold_scale_summaries metadata mismatch at {key_rec}: "
                f"report=({key_rep}, n={rep.n_train_windows}, fb={rep.used_fallback}, "
                f"clamped={rep.clamped_dim_count}), "
                f"recomputed=({key_rec}, n={rec.n_train_windows}, fb={rec.used_fallback}, "
                f"clamped={rec.clamped_dim_count})"
            )
            continue
        for field_name in (
            "mean_min",
            "mean_median",
            "mean_max",
            "std_min",
            "std_median",
            "std_max",
        ):
            diff = abs(float(getattr(rep, field_name)) - float(getattr(rec, field_name)))
            if diff > atol:
                errors.append(
                    f"Gate 4 fold_scale_summaries {field_name} mismatch at {key_rec}: "
                    f"diff={diff:.3e} > atol={atol:.3e}"
                )
    return errors


def _compare_suppression_metrics(
    reported: SubjectSuppressionMetrics,
    recomputed: SubjectSuppressionMetrics,
    *,
    atol: float,
) -> list[str]:
    errors: list[str] = []
    for field_name in (
        "isvr_before",
        "isvr_after",
        "centroid_dist_before",
        "centroid_dist_after",
        "fold_train_isvr_mean",
    ):
        diff = abs(float(getattr(reported, field_name)) - float(getattr(recomputed, field_name)))
        if diff > atol:
            errors.append(
                f"Gate 4 suppression.{field_name} mismatch: diff={diff:.3e} > atol={atol:.3e}"
            )
    pct_atol = 100.0 * atol
    pct_diff = abs(reported.isvr_reduction_pct - recomputed.isvr_reduction_pct)
    if pct_diff > pct_atol:
        errors.append(
            f"Gate 4 suppression.isvr_reduction_pct mismatch: "
            f"diff={pct_diff:.3e} > atol={pct_atol:.3e}"
        )
    return errors


def _check_gate4_fold_leakage_and_summaries(
    *,
    report: NormalizationAuditReport,
    artifacts: _LoadedGate1Artifacts,
    gate2: _Gate2Result,
    norm_cfg: NormalizationConfig,
    modality: Modality,
) -> tuple[float, float, list[str]]:
    modality_cfg = norm_cfg.for_modality(modality)
    errors: list[str] = []
    fold_max_abs_diff_mean = 0.0
    fold_max_abs_diff_std = 0.0
    try:
        recomp_fs, recomp_fallbacks, recomp_summaries = compute_fold_stats(
            target_embeddings=gate2.target_tbl,
            split_tables_by_protocol=artifacts.split_tables,
            manifest_table=artifacts.manifest_tbl,
            embedding_dim=artifacts.embedding_dim,
            subset=modality_cfg.fold_calibration_subset,
            min_calibration_windows=norm_cfg.min_calibration_windows,
            min_train_windows_per_fold=norm_cfg.min_train_windows_per_fold,
            zscore_eps=norm_cfg.zscore_eps,
        )
        if recomp_fallbacks != report.calibration_fallback_folds:
            errors.append(
                "Gate 4 calibration_fallback_folds mismatch: "
                f"report={report.calibration_fallback_folds}, recomputed={recomp_fallbacks}"
            )
        errors.extend(
            _compare_fold_scale_summaries(
                report.fold_scale_summaries,
                recomp_summaries,
                atol=norm_cfg.fold_verify_atol,
            )
        )
        r_keys, r_n_trains, r_mean_mat, r_std_mat = _extract_fold_stats_matrices(
            recomp_fs, embedding_dim=artifacts.embedding_dim
        )
        if gate2.fs_keys != r_keys:
            errors.append(
                f"Gate 4 fold_stats (protocol, fold_id) mismatch: "
                f"actual={gate2.fs_keys}, expected={r_keys}"
            )
        elif gate2.fs_n_trains != r_n_trains:
            errors.append(
                f"Gate 4 fold_stats n_train_windows mismatch: "
                f"actual={gate2.fs_n_trains}, expected={r_n_trains}"
            )
        else:
            fold_max_abs_diff_mean = float(
                np.max(np.abs(gate2.fs_mean_mat.astype(np.float64) - r_mean_mat.astype(np.float64)))
            )
            fold_max_abs_diff_std = float(
                np.max(np.abs(gate2.fs_std_mat.astype(np.float64) - r_std_mat.astype(np.float64)))
            )
            if fold_max_abs_diff_mean > norm_cfg.fold_verify_atol:
                errors.append(
                    f"Gate 4 fold_stats mean max_abs_diff ({fold_max_abs_diff_mean:.3e}) > "
                    f"fold_verify_atol ({norm_cfg.fold_verify_atol:.3e}) — possible leakage"
                )
            if fold_max_abs_diff_std > norm_cfg.fold_verify_atol:
                errors.append(
                    f"Gate 4 fold_stats std max_abs_diff ({fold_max_abs_diff_std:.3e}) > "
                    f"fold_verify_atol ({norm_cfg.fold_verify_atol:.3e}) — possible leakage"
                )

        if gate2.nan_inf_count == 0 and bool(np.all(gate2.fs_std_mat > 0.0)):
            recomp_suppression = compute_subject_suppression_metrics(
                raw_window_table=artifacts.raw_win_tbl,
                target_window_table=gate2.target_tbl,
                fold_stats_table=recomp_fs,
                split_tables_by_protocol=artifacts.split_tables,
                embedding_dim=artifacts.embedding_dim,
                apply_subject_baseline_centering=modality_cfg.apply_subject_baseline_centering,
                apply_fold_local_zscore=modality_cfg.apply_fold_local_zscore,
            )
            errors.extend(
                _compare_suppression_metrics(
                    report.suppression,
                    recomp_suppression,
                    atol=norm_cfg.fold_verify_atol,
                )
            )
    except NormalizationError as exc:
        errors.append(f"Gate 4 {exc}")
    return fold_max_abs_diff_mean, fold_max_abs_diff_std, errors


def _check_gate5_centroids(
    *,
    artifacts: _LoadedGate1Artifacts,
    dataset_cfg: DatasetConfig,
    norm_cfg: NormalizationConfig,
    is_synthetic: bool,
    strict_full: bool,
) -> tuple[float | None, list[str]]:
    if artifacts.raw_base_tbl is None or artifacts.centroids_tbl is None:
        msg = "Gate 5 requires raw_base_tbl, centroids_tbl, and centered_tbl"
        raise NormalizationError(msg)
    if artifacts.centered_tbl is None:
        msg = "Gate 5 requires raw_base_tbl, centroids_tbl, and centered_tbl"
        raise NormalizationError(msg)

    is_full_check = strict_full or not is_synthetic
    expected_baselines_per_subj = (
        dataset_cfg.expected_trials_per_subject
        if (is_full_check and not dataset_cfg.allow_variable_trials_per_subject)
        else None
    )
    errors: list[str] = []
    centered_max_abs_diff: float | None = None
    try:
        recomp_centroids = compute_subject_centroids(
            artifacts.raw_base_tbl,
            embedding_dim=artifacts.embedding_dim,
            min_baselines_per_subject=norm_cfg.min_baselines_per_subject,
            expected_baselines_per_subject=expected_baselines_per_subj,
        )
        if is_full_check and dataset_cfg.allow_variable_trials_per_subject:
            min_b = dataset_cfg.min_trials_per_subject or 1
            max_b = dataset_cfg.max_trials_per_subject or dataset_cfg.expected_trials_per_subject
            counts = [int(v) for v in recomp_centroids.column("n_baselines").to_pylist()]
            if any(not (min_b <= c <= max_b) for c in counts):
                errors.append(f"Gate 5 per-subject baseline counts outside [{min_b}, {max_b}]")
            if sum(counts) != dataset_cfg.resolved_expected_total_trials:
                errors.append(
                    f"Gate 5 total baselines {sum(counts)} != expected "
                    f"{dataset_cfg.resolved_expected_total_trials}"
                )
        recomp_centered = center_window_embeddings(
            artifacts.raw_win_tbl,
            recomp_centroids,
            embedding_dim=artifacts.embedding_dim,
        )
        act_cent_sids = [str(v) for v in artifacts.centroids_tbl.column("subject_id").to_pylist()]
        exp_cent_sids = [str(v) for v in recomp_centroids.column("subject_id").to_pylist()]
        act_n_base = [int(v) for v in artifacts.centroids_tbl.column("n_baselines").to_pylist()]
        exp_n_base = [int(v) for v in recomp_centroids.column("n_baselines").to_pylist()]

        if act_cent_sids != exp_cent_sids:
            errors.append("Gate 5 subject_centroids subject_id set/order mismatch vs baselines")
        elif act_n_base != exp_n_base:
            errors.append("Gate 5 subject_centroids n_baselines mismatch vs raw baselines")
        else:
            act_cent_mat = extract_embedding_matrix(
                artifacts.centroids_tbl, embedding_dim=artifacts.embedding_dim
            )
            exp_cent_mat = extract_embedding_matrix(
                recomp_centroids, embedding_dim=artifacts.embedding_dim
            )
            cent_diff = float(
                np.max(np.abs(act_cent_mat.astype(np.float64) - exp_cent_mat.astype(np.float64)))
            )
            act_win_mat = extract_embedding_matrix(
                artifacts.centered_tbl, embedding_dim=artifacts.embedding_dim
            )
            exp_win_mat = extract_embedding_matrix(
                recomp_centered, embedding_dim=artifacts.embedding_dim
            )
            win_diff = float(
                np.max(np.abs(act_win_mat.astype(np.float64) - exp_win_mat.astype(np.float64)))
            )
            centered_max_abs_diff = max(cent_diff, win_diff)
            if centered_max_abs_diff > norm_cfg.fold_verify_atol:
                errors.append(
                    f"Gate 5 centered/centroid max_abs_diff ({centered_max_abs_diff:.3e}) > "
                    f"fold_verify_atol ({norm_cfg.fold_verify_atol:.3e})"
                )
    except NormalizationError as exc:
        errors.append(f"Gate 5 {exc}")
    return centered_max_abs_diff, errors


def _load_candidate_or_persisted_report(
    *,
    normalized_dir: Path,
    norm_cfg: NormalizationConfig,
    candidate_report: NormalizationAuditReport | None,
) -> tuple[NormalizationAuditReport | None, str | None]:
    if candidate_report is not None:
        return candidate_report, None
    audit_path = normalized_dir / NORMALIZATION_AUDIT_FILENAME
    if audit_path.is_symlink():
        return None, f"Refusing symlink {NORMALIZATION_AUDIT_FILENAME}: {audit_path}"
    if not audit_path.is_file():
        return None, f"Normalization audit not found (directory not normalized): {audit_path}"
    try:
        report = read_bounded_json(
            audit_path,
            NormalizationAuditReport,
            max_bytes=norm_cfg.max_audit_json_bytes,
        )
    except (ComputeError, ValidationError, OSError) as exc:
        return None, f"Invalid {NORMALIZATION_AUDIT_FILENAME}: {exc}"
    return report, None


def evaluate_normalization(
    *,
    normalized_dir: Path,
    processed_dir: Path,
    splits_dir: Path,
    embeddings_dir: Path,
    dataset_cfg: DatasetConfig,
    splits_cfg: SplitsConfig,
    norm_cfg: NormalizationConfig,
    embeddings_cfg: EmbeddingsConfig | None,
    modality: Modality,
    encoder_name: EncoderName,
    is_synthetic: bool,
    strict_full: bool = False,
    candidate_report: NormalizationAuditReport | None = None,
    artifact_paths: Mapping[str, Path] | None = None,
) -> NormalizationVerificationResult:
    """Evaluate all 5 FR-3 integrity, anti-collapse, and zero-leakage verification gates."""
    is_staging = candidate_report is not None
    if normalized_dir.is_symlink():
        return NormalizationVerificationResult(
            passed=False,
            normalized_dir=normalized_dir,
            errors=(f"Refusing symlink normalized directory: {normalized_dir}",),
        )

    report, load_err = _load_candidate_or_persisted_report(
        normalized_dir=normalized_dir,
        norm_cfg=norm_cfg,
        candidate_report=candidate_report,
    )
    if report is None:
        return NormalizationVerificationResult(
            passed=False,
            normalized_dir=normalized_dir,
            audit_report=None,
            errors=(load_err or f"Invalid {NORMALIZATION_AUDIT_FILENAME}",),
        )

    modality_cfg = norm_cfg.for_modality(modality)
    errors = _check_report_metadata_and_artifacts(
        report=report,
        dataset_cfg=dataset_cfg,
        splits_cfg=splits_cfg,
        norm_cfg=norm_cfg,
        modality=modality,
        encoder_name=encoder_name,
        is_synthetic=is_synthetic,
        is_staging=is_staging,
        normalized_dir=normalized_dir,
        resolve_artifact=artifact_paths,
    )
    if errors and any("missing or symlink" in e for e in errors):
        return NormalizationVerificationResult(
            passed=False,
            normalized_dir=normalized_dir,
            audit_report=report,
            errors=tuple(errors),
        )

    try:
        artifacts, gate1_errs = _load_and_validate_gate1_inputs(
            report=report,
            processed_dir=processed_dir,
            splits_dir=splits_dir,
            embeddings_dir=embeddings_dir,
            normalized_dir=normalized_dir,
            dataset_cfg=dataset_cfg,
            splits_cfg=splits_cfg,
            norm_cfg=norm_cfg,
            embeddings_cfg=embeddings_cfg,
            modality=modality,
            encoder_name=encoder_name,
            is_synthetic=is_synthetic,
            artifact_paths=artifact_paths,
        )
        errors.extend(gate1_errs)
    except NormalizationError as exc:
        errors.append(f"Gate 1 {exc}")
        return NormalizationVerificationResult(
            passed=False,
            normalized_dir=normalized_dir,
            audit_report=report,
            errors=tuple(errors),
        )

    if any("schema column mismatch" in e or "has type" in e or "null value" in e for e in errors):
        return NormalizationVerificationResult(
            passed=False,
            normalized_dir=normalized_dir,
            audit_report=report,
            errors=tuple(errors),
        )

    gate2 = _check_gate2_numerical_hygiene(
        artifacts=artifacts, norm_cfg=norm_cfg, modality=modality
    )
    errors.extend(gate2.errors)
    warnings = list(gate2.warnings)

    fold_min_median_dim_std, centered_median_dim_std, collapsed_subjects, gate3_errs = (
        _check_gate3_anti_collapse(artifacts=artifacts, gate2=gate2, norm_cfg=norm_cfg)
    )
    errors.extend(gate3_errs)

    fold_max_abs_diff_mean, fold_max_abs_diff_std, gate4_errs = (
        _check_gate4_fold_leakage_and_summaries(
            report=report,
            artifacts=artifacts,
            gate2=gate2,
            norm_cfg=norm_cfg,
            modality=modality,
        )
    )
    errors.extend(gate4_errs)

    centered_max_abs_diff: float | None = None
    if modality_cfg.apply_subject_baseline_centering:
        centered_max_abs_diff, gate5_errs = _check_gate5_centroids(
            artifacts=artifacts,
            dataset_cfg=dataset_cfg,
            norm_cfg=norm_cfg,
            is_synthetic=is_synthetic,
            strict_full=strict_full,
        )
        errors.extend(gate5_errs)

    dedup_warnings = tuple(dict.fromkeys((*report.warnings, *warnings)))
    all_errors = (*report.errors, *errors) if not is_staging else tuple(errors)
    dedup_errors = tuple(dict.fromkeys(all_errors))

    updated_report = report.model_copy(
        update={
            "fold_max_abs_diff_mean": fold_max_abs_diff_mean,
            "fold_max_abs_diff_std": fold_max_abs_diff_std,
            "centered_max_abs_diff": centered_max_abs_diff,
            "centered_median_dim_std": centered_median_dim_std,
            "fold_min_median_dim_std": fold_min_median_dim_std,
            "nan_inf_count": gate2.nan_inf_count,
            "collapsed_subjects": tuple(collapsed_subjects),
            "passed": len(dedup_errors) == 0,
            "errors": dedup_errors,
            "warnings": dedup_warnings,
        }
    )
    return NormalizationVerificationResult(
        passed=updated_report.passed,
        normalized_dir=normalized_dir,
        audit_report=updated_report,
        errors=dedup_errors,
        warnings=dedup_warnings,
    )


def verify_normalization(
    *,
    normalized_dir: Path,
    processed_dir: Path,
    splits_dir: Path,
    embeddings_dir: Path,
    dataset_cfg: DatasetConfig,
    splits_cfg: SplitsConfig,
    norm_cfg: NormalizationConfig,
    embeddings_cfg: EmbeddingsConfig | None,
    modality: Modality,
    encoder_name: EncoderName,
    is_synthetic: bool,
    strict_full: bool = False,
) -> NormalizationVerificationResult:
    """Read-only 5-gate verification of persisted normalized embeddings and audit report."""
    return evaluate_normalization(
        normalized_dir=normalized_dir,
        processed_dir=processed_dir,
        splits_dir=splits_dir,
        embeddings_dir=embeddings_dir,
        dataset_cfg=dataset_cfg,
        splits_cfg=splits_cfg,
        norm_cfg=norm_cfg,
        embeddings_cfg=embeddings_cfg,
        modality=modality,
        encoder_name=encoder_name,
        is_synthetic=is_synthetic,
        strict_full=strict_full,
        candidate_report=None,
        artifact_paths=None,
    )
