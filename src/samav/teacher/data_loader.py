"""Dataset-scoped directory resolver, provenance validator, and fold assembler for P1-S11."""

import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
import pyarrow as pa
from numpy.typing import NDArray

from samav.compute.runtime import read_bounded_json
from samav.config.schema import (
    MODALITY_ALLOWED_ENCODERS,
    DatasetConfig,
    EncoderName,
    Modality,
    NormalizationConfig,
    SamavConfig,
    SplitProtocol,
    SplitsConfig,
    TeacherConfig,
)
from samav.embeddings.base import WINDOW_EMBEDDINGS_FILENAME
from samav.embeddings.verifier import (
    compute_file_sha256,
    compute_window_ids_sha256,
    extract_embedding_matrix,
    read_bounded_parquet,
)
from samav.errors import (
    ComputeError,
    EmbeddingError,
    LeakageError,
    NormalizationError,
    TeacherError,
)
from samav.normalization.fold_scaler import extract_fold_zscore_params
from samav.normalization.schemas import (
    FOLD_STATS_FILENAME,
    NORMALIZATION_AUDIT_FILENAME,
    WINDOW_EMBEDDINGS_CENTERED_FILENAME,
    NormalizationAuditReport,
)
from samav.splits.verifier import (
    MANIFEST_VERIFY_COLUMNS,
    assert_no_leakage,
    compute_split_sha256,
    load_manifest_for_splits,
)
from samav.teacher.schemas import ModalityInputProvenance

_COLAB_CACHE_ENV_VAR: Final[str] = "SAMAV_COLAB_CACHE_RO"
_ACTIVE_ROLES: Final[frozenset[str]] = frozenset({"train", "val", "test"})


@dataclass(frozen=True)
class TeacherResolvedDirs:
    """Resolved dataset-scoped upstream and output directories for teacher training/verification."""

    processed_dir: Path
    splits_dir: Path
    embeddings_root: Path
    normalized_root: Path
    teacher_dir: Path
    embeddings_ro_root: Path | None = None


@dataclass(frozen=True)
class TeacherResolvedContext:
    """Resolved configs, modality-to-encoder mapping, and directories for one teacher mode."""

    dataset_cfg: DatasetConfig
    splits_cfg: SplitsConfig
    norm_cfg: NormalizationConfig
    teacher_cfg: TeacherConfig
    encoders_by_modality: dict[Modality, EncoderName]
    dirs: TeacherResolvedDirs


@dataclass(frozen=True)
class FoldSplitIndices:
    """Pre-grouped sorted window IDs and base-matrix row indices for one (protocol, fold_id)."""

    train_window_ids: NDArray[np.int64]
    val_window_ids: NDArray[np.int64]
    test_window_ids: NDArray[np.int64]
    train_row_idx: NDArray[np.int64]
    val_row_idx: NDArray[np.int64]
    test_row_idx: NDArray[np.int64]
    n_excluded_windows: int


@dataclass(frozen=True)
class LoadedModalityInput:
    """Validated per-modality P1-S10 normalized embeddings, fold stats, and provenance."""

    modality: Modality
    encoder_name: EncoderName
    embedding_dim: int
    norm_audit: NormalizationAuditReport
    base_embeddings_table: pa.Table
    base_matrix: NDArray[np.float32]
    fold_stats_table: pa.Table
    provenance: ModalityInputProvenance


@dataclass(frozen=True)
class LoadedTeacherInputs:
    """Complete verified upstream bundle for teacher dry-run, training, and verification."""

    dirs: TeacherResolvedDirs
    manifest_table: pa.Table
    manifest_sha256: str
    window_ids_sha256: str
    window_ids_sorted: tuple[int, ...]
    subject_ids_by_window: dict[int, str]
    valence_by_window: dict[int, int]
    arousal_by_window: dict[int, int]
    stress_by_window: dict[int, int]
    n_subjects: int
    n_windows: int
    split_tables_by_protocol: dict[SplitProtocol, pa.Table]
    split_sha256_by_protocol: dict[SplitProtocol, str]
    fold_indices_by_protocol: dict[SplitProtocol, dict[int, FoldSplitIndices]]
    modality_inputs: dict[Modality, LoadedModalityInput]
    total_folds: int
    total_active_split_rows: int
    estimated_latents_bytes: int


@dataclass(frozen=True)
class FoldMatrices:
    """Fold-local scaled input matrices, labels, and active-role metadata for one fold."""

    protocol: SplitProtocol
    fold_id: int
    train_x: dict[Modality, NDArray[np.float32]]
    val_x: dict[Modality, NDArray[np.float32]]
    test_x: dict[Modality, NDArray[np.float32]]
    y_train_valence: NDArray[np.int64]
    y_train_arousal: NDArray[np.int64]
    y_val_valence: NDArray[np.int64]
    y_val_arousal: NDArray[np.int64]
    y_test_valence: NDArray[np.int64]
    y_test_arousal: NDArray[np.int64]
    y_test_stress: NDArray[np.int64]
    train_window_ids: NDArray[np.int64]
    val_window_ids: NDArray[np.int64]
    test_window_ids: NDArray[np.int64]
    train_subject_ids: tuple[str, ...]
    val_subject_ids: tuple[str, ...]
    test_subject_ids: tuple[str, ...]
    n_excluded_windows: int


def resolve_encoders_for_mode(
    teacher_cfg: TeacherConfig,
    *,
    eeg_encoder: EncoderName,
    ppg_encoder: EncoderName,
    eda_encoder: EncoderName | None = None,
) -> dict[Modality, EncoderName]:
    """Validate encoder membership and map active teacher modalities to encoders."""
    if eeg_encoder not in MODALITY_ALLOWED_ENCODERS["eeg"]:
        msg = (
            f"Unsupported EEG encoder {eeg_encoder!r}; "
            f"expected one of {sorted(MODALITY_ALLOWED_ENCODERS['eeg'])}"
        )
        raise TeacherError(msg)
    if "ppg" in teacher_cfg.modalities and ppg_encoder not in MODALITY_ALLOWED_ENCODERS["ppg"]:
        msg = (
            f"Unsupported PPG encoder {ppg_encoder!r}; "
            f"expected one of {sorted(MODALITY_ALLOWED_ENCODERS['ppg'])}"
        )
        raise TeacherError(msg)
    if "eda" in teacher_cfg.modalities and (
        eda_encoder is None or eda_encoder not in MODALITY_ALLOWED_ENCODERS["eda"]
    ):
        msg = (
            f"Unsupported EDA encoder {eda_encoder!r}; "
            f"expected one of {sorted(MODALITY_ALLOWED_ENCODERS['eda'])}"
        )
        raise TeacherError(msg)

    mapping: dict[Modality, EncoderName] = {}
    for modality in teacher_cfg.modalities:
        if modality == "eeg":
            mapping["eeg"] = eeg_encoder
        elif modality == "ppg":
            mapping["ppg"] = ppg_encoder
        elif modality == "eda":
            if eda_encoder is None:
                msg = "eda_encoder is required when 'eda' is in teacher modalities"
                raise TeacherError(msg)
            mapping["eda"] = eda_encoder
        else:
            msg = f"Unsupported teacher modality: {modality!r}"
            raise TeacherError(msg)
    return mapping


def _check_not_symlink(path: Path, *, label: str) -> None:
    if path.is_symlink():
        msg = f"Refusing symlink {label}: {path}"
        raise TeacherError(msg)


def _colab_cache_root(synthetic: bool) -> Path | None:
    if synthetic:
        return None
    raw = os.environ.get(_COLAB_CACHE_ENV_VAR, "").strip()
    if not raw:
        return None
    root = Path(raw)
    if root.is_symlink():
        msg = f"Refusing symlink {_COLAB_CACHE_ENV_VAR}: {root}"
        raise TeacherError(msg)
    return root


def _has_processed_sentinel(candidate: Path) -> bool:
    return (candidate / "manifest.parquet").is_file()


def _has_splits_sentinel(candidate: Path, protocols: tuple[SplitProtocol, ...]) -> bool:
    return all((candidate / f"{proto}.parquet").is_file() for proto in protocols)


def _has_normalized_sentinel(
    candidate: Path,
    encoders_by_modality: Mapping[Modality, EncoderName],
) -> bool:
    return all(
        (candidate / modality / encoder / NORMALIZATION_AUDIT_FILENAME).is_file()
        for modality, encoder in encoders_by_modality.items()
    )


def _has_embeddings_sentinel(
    candidate: Path,
    encoders_by_modality: Mapping[Modality, EncoderName],
    norm_cfg: NormalizationConfig,
) -> bool:
    """Require all uncentered modalities' window_embeddings.parquet under candidate."""
    uncentered = [
        (modality, encoder)
        for modality, encoder in encoders_by_modality.items()
        if not norm_cfg.for_modality(modality).apply_subject_baseline_centering
    ]
    if not uncentered:
        return True
    return all(
        (candidate / modality / encoder / WINDOW_EMBEDDINGS_FILENAME).is_file()
        for modality, encoder in uncentered
    )


def _resolve_with_ro_fallback(
    *,
    override: Path | None,
    local_path: Path,
    ro_candidates: Sequence[Path],
    sentinel_fn: Callable[[Path], bool],
    label: str,
) -> Path:
    if override is not None:
        _check_not_symlink(override, label=label)
        return override.resolve()
    _check_not_symlink(local_path, label=label)
    resolved = local_path.resolve()
    if not sentinel_fn(resolved):
        for cand in ro_candidates:
            if not cand.is_symlink() and sentinel_fn(cand):
                return cand.resolve()
    return resolved


def resolve_teacher_dirs(
    *,
    config: SamavConfig,
    dataset_cfg: DatasetConfig,
    splits_cfg: SplitsConfig,
    norm_cfg: NormalizationConfig,
    teacher_cfg: TeacherConfig,
    dataset: str,
    encoders_by_modality: Mapping[Modality, EncoderName],
    synthetic: bool,
    data_dir: Path | None = None,
    processed_dir: Path | None = None,
    splits_dir: Path | None = None,
    embeddings_dir: Path | None = None,
    normalized_dir: Path | None = None,
    teacher_dir: Path | None = None,
) -> TeacherResolvedDirs:
    """Resolve dataset-scoped upstream/output roots with 4-tree Colab RO cache fallback."""
    base_data_dir = (data_dir if data_dir is not None else config.paths.data_dir).resolve()
    ro_root = _colab_cache_root(synthetic)

    proc_sub = dataset_cfg.synthetic_processed_subdir if synthetic else dataset_cfg.processed_subdir
    resolved_processed = _resolve_with_ro_fallback(
        override=processed_dir,
        local_path=base_data_dir / proc_sub,
        ro_candidates=(ro_root / proc_sub, ro_root / dataset) if ro_root is not None else (),
        sentinel_fn=_has_processed_sentinel,
        label="processed_dir",
    )

    splits_sub = splits_cfg.synthetic_splits_subdir if synthetic else splits_cfg.splits_subdir
    resolved_splits = _resolve_with_ro_fallback(
        override=splits_dir,
        local_path=base_data_dir / splits_sub / dataset,
        ro_candidates=(ro_root / splits_sub / dataset,) if ro_root is not None else (),
        sentinel_fn=lambda p: _has_splits_sentinel(p, splits_cfg.protocols),
        label="splits_dir",
    )

    emb_sub = (
        config.embeddings.synthetic_embeddings_subdir
        if (config.embeddings is not None and synthetic)
        else (
            config.embeddings.embeddings_subdir
            if config.embeddings is not None
            else ("synthetic/embeddings" if synthetic else "embeddings")
        )
    )
    embeddings_ro_root = (
        (ro_root / emb_sub / dataset) if (ro_root is not None and embeddings_dir is None) else None
    )
    resolved_emb_root = _resolve_with_ro_fallback(
        override=embeddings_dir,
        local_path=base_data_dir / emb_sub / dataset,
        ro_candidates=(embeddings_ro_root,) if embeddings_ro_root is not None else (),
        sentinel_fn=lambda p: _has_embeddings_sentinel(p, encoders_by_modality, norm_cfg),
        label="embeddings_dir",
    )

    norm_sub = norm_cfg.synthetic_normalized_subdir if synthetic else norm_cfg.normalized_subdir
    resolved_norm_root = _resolve_with_ro_fallback(
        override=normalized_dir,
        local_path=base_data_dir / norm_sub / dataset,
        ro_candidates=(ro_root / norm_sub / dataset,) if ro_root is not None else (),
        sentinel_fn=lambda p: _has_normalized_sentinel(p, encoders_by_modality),
        label="normalized_dir",
    )

    teacher_sub = teacher_cfg.synthetic_teacher_subdir if synthetic else teacher_cfg.teacher_subdir
    if teacher_dir is not None:
        _check_not_symlink(teacher_dir, label="teacher_dir")
        resolved_teacher = teacher_dir.resolve()
    else:
        local_teacher = base_data_dir / teacher_sub / dataset / teacher_cfg.mode
        _check_not_symlink(local_teacher, label="teacher_dir")
        resolved_teacher = local_teacher.resolve()

    for modality, encoder in encoders_by_modality.items():
        _check_not_symlink(
            resolved_emb_root / modality / encoder,
            label=f"embeddings/{modality}/{encoder}",
        )
        _check_not_symlink(
            resolved_norm_root / modality / encoder,
            label=f"normalized/{modality}/{encoder}",
        )

    return TeacherResolvedDirs(
        processed_dir=resolved_processed,
        splits_dir=resolved_splits,
        embeddings_root=resolved_emb_root,
        normalized_root=resolved_norm_root,
        teacher_dir=resolved_teacher,
        embeddings_ro_root=embeddings_ro_root,
    )


def resolve_teacher_context(
    *,
    config: SamavConfig,
    dataset: str,
    eeg_encoder: EncoderName,
    ppg_encoder: EncoderName,
    eda_encoder: EncoderName | None = None,
    synthetic: bool,
    data_dir: Path | None = None,
    processed_dir: Path | None = None,
    splits_dir: Path | None = None,
    embeddings_dir: Path | None = None,
    normalized_dir: Path | None = None,
    teacher_dir: Path | None = None,
) -> TeacherResolvedContext:
    """Validate required config blocks and resolve encoders + dataset-scoped directories."""
    if config.dataset is None:
        msg = "SamavConfig.dataset is required for teacher training"
        raise TeacherError(msg)
    if config.splits is None:
        msg = "SamavConfig.splits is required for teacher training"
        raise TeacherError(msg)
    if config.normalization is None:
        msg = "SamavConfig.normalization is required for teacher training"
        raise TeacherError(msg)
    if config.teacher is None:
        msg = "SamavConfig.teacher is required for teacher training"
        raise TeacherError(msg)

    if "eda" in config.teacher.modalities and not any(
        ch.modality == "eda" for ch in config.dataset.channels
    ):
        msg = (
            f"Teacher mode {config.teacher.mode!r} requires modality 'eda', "
            f"but dataset {config.dataset.name!r} has 0 EDA channels."
        )
        raise TeacherError(msg)

    encoders_by_mod = resolve_encoders_for_mode(
        config.teacher,
        eeg_encoder=eeg_encoder,
        ppg_encoder=ppg_encoder,
        eda_encoder=eda_encoder,
    )
    dirs = resolve_teacher_dirs(
        config=config,
        dataset_cfg=config.dataset,
        splits_cfg=config.splits,
        norm_cfg=config.normalization,
        teacher_cfg=config.teacher,
        dataset=dataset,
        encoders_by_modality=encoders_by_mod,
        synthetic=synthetic,
        data_dir=data_dir,
        processed_dir=processed_dir,
        splits_dir=splits_dir,
        embeddings_dir=embeddings_dir,
        normalized_dir=normalized_dir,
        teacher_dir=teacher_dir,
    )
    return TeacherResolvedContext(
        dataset_cfg=config.dataset,
        splits_cfg=config.splits,
        norm_cfg=config.normalization,
        teacher_cfg=config.teacher,
        encoders_by_modality=encoders_by_mod,
        dirs=dirs,
    )


def estimate_teacher_latents_bytes(
    *,
    total_active_split_rows: int,
    latent_dim: int,
) -> int:
    """Estimate active-role teacher_latents.parquet byte size before GPU spend."""
    return total_active_split_rows * 2 * (latent_dim + 2) * 4 + total_active_split_rows * 48


def check_latents_byte_budget(
    *,
    estimated_bytes: int,
    max_allowed_bytes: int,
    budget_label: str,
) -> None:
    """Fail fast before training if estimated active-role latents exceed byte ceiling."""
    if estimated_bytes > max_allowed_bytes:
        msg = (
            f"Pre-flight active-role teacher_latents.parquet byte budget exceeded: "
            f"estimated {estimated_bytes:,} bytes > {budget_label} ({max_allowed_bytes:,} bytes). "
            "Reduce k_folds or latent_dim, or raise max_parquet_bytes / max_bundle_bytes."
        )
        raise TeacherError(msg)


def _count_split_folds_and_active_rows(
    split_tables: Mapping[SplitProtocol, pa.Table],
) -> tuple[int, int]:
    total_folds = 0
    total_active = 0
    for split_tbl in split_tables.values():
        fids = {int(f) for f in split_tbl.column("fold_id").to_pylist()}
        total_folds += len(fids)
        roles = split_tbl.column("role").to_pylist()
        total_active += sum(1 for r in roles if r in _ACTIVE_ROLES)
    return total_folds, total_active


def estimate_local_latents_bytes_from_splits(
    *,
    splits_dir: Path,
    splits_cfg: SplitsConfig,
    teacher_cfg: TeacherConfig,
) -> int | None:
    """Estimate latents bytes from local split tables only (returns None if splits are absent)."""
    split_paths: dict[SplitProtocol, Path] = {}
    for proto in splits_cfg.protocols:
        split_path = splits_dir / f"{proto}.parquet"
        _check_not_symlink(split_path, label=f"{proto}.parquet")
        if not split_path.exists():
            return None
        split_paths[proto] = split_path

    split_tables: dict[SplitProtocol, pa.Table] = {}
    for proto, split_path in split_paths.items():
        try:
            split_tables[proto] = read_bounded_parquet(
                split_path,
                max_bytes=splits_cfg.max_split_parquet_bytes,
                label=f"{proto}.parquet",
            )
        except EmbeddingError as exc:
            msg = f"Failed reading local split table for byte-budget estimate ({proto}): {exc}"
            raise TeacherError(msg) from exc

    _, total_active = _count_split_folds_and_active_rows(split_tables)
    return estimate_teacher_latents_bytes(
        total_active_split_rows=total_active,
        latent_dim=teacher_cfg.latent_dim,
    )


def _parse_binary_label(raw_value: object, *, column_name: str, window_id: int) -> int:
    if isinstance(raw_value, bool) or not isinstance(raw_value, int) or raw_value not in (0, 1):
        msg = (
            f"Invalid manifest {column_name} value {raw_value!r} for window_id={window_id}: "
            "expected exact integer 0 or 1"
        )
        raise TeacherError(msg)
    return raw_value


@dataclass(frozen=True)
class _ValidatedManifestData:
    table: pa.Table
    manifest_sha256: str
    window_ids_sha256: str
    window_ids_sorted: tuple[int, ...]
    wid_to_row: dict[int, int]
    subject_ids_by_window: dict[int, str]
    valence_by_window: dict[int, int]
    arousal_by_window: dict[int, int]
    stress_by_window: dict[int, int]
    n_subjects: int
    n_windows: int


def _load_and_validate_manifest(
    *,
    processed_dir: Path,
    dataset: str,
    dataset_cfg: DatasetConfig,
    synthetic: bool,
    strict_full: bool,
) -> _ValidatedManifestData:
    manifest_path = processed_dir / "manifest.parquet"
    _check_not_symlink(manifest_path, label="manifest.parquet")
    try:
        manifest_tbl, manifest_sha = load_manifest_for_splits(
            processed_dir,
            columns=MANIFEST_VERIFY_COLUMNS,
            max_manifest_bytes=dataset_cfg.max_manifest_bytes,
        )
    except LeakageError as exc:
        msg = f"Failed to load canonical manifest.parquet: {exc}"
        raise TeacherError(msg) from exc

    for col_name in manifest_tbl.column_names:
        if col_name.startswith("audit_") or col_name not in MANIFEST_VERIFY_COLUMNS:
            msg = f"Unexpected or forbidden manifest column projected: {col_name!r}"
            raise TeacherError(msg)

    wids_raw = [int(v) for v in manifest_tbl.column("window_id").to_pylist()]
    sids_raw = [str(v) for v in manifest_tbl.column("subject_id").to_pylist()]
    val_raw = manifest_tbl.column("valence_bin").to_pylist()
    aro_raw = manifest_tbl.column("arousal_bin").to_pylist()
    quad_raw = [str(v) for v in manifest_tbl.column("quadrant").to_pylist()]

    if len(set(wids_raw)) != len(wids_raw):
        msg = f"Duplicate window_id values in {manifest_path}"
        raise TeacherError(msg)

    window_ids_sorted = tuple(sorted(wids_raw))
    window_ids_sha = compute_window_ids_sha256(list(window_ids_sorted))
    wid_to_row = {wid: idx for idx, wid in enumerate(window_ids_sorted)}

    subject_ids_by_window: dict[int, str] = {}
    valence_by_window: dict[int, int] = {}
    arousal_by_window: dict[int, int] = {}
    stress_by_window: dict[int, int] = {}
    for wid, sid, vb, ab, quad in zip(wids_raw, sids_raw, val_raw, aro_raw, quad_raw, strict=True):
        subject_ids_by_window[wid] = sid
        valence_by_window[wid] = _parse_binary_label(vb, column_name="valence_bin", window_id=wid)
        arousal_by_window[wid] = _parse_binary_label(ab, column_name="arousal_bin", window_id=wid)
        stress_by_window[wid] = 1 if quad == "HALV" else 0

    n_subjects = len(set(sids_raw))
    n_windows = len(wids_raw)
    if strict_full or not synthetic:
        windows_per_trial = (
            dataset_cfg.trial_sec - dataset_cfg.window_sec
        ) // dataset_cfg.step_sec + 1
        expected_windows = dataset_cfg.resolved_expected_total_trials * windows_per_trial
        if n_subjects != dataset_cfg.expected_subjects or n_windows != expected_windows:
            msg = (
                f"Strict full-dataset check failed for {dataset!r}: "
                f"got {n_subjects} subjects / {n_windows} windows, "
                f"expected {dataset_cfg.expected_subjects} subjects / {expected_windows} windows"
            )
            raise TeacherError(msg)

    return _ValidatedManifestData(
        table=manifest_tbl,
        manifest_sha256=manifest_sha,
        window_ids_sha256=window_ids_sha,
        window_ids_sorted=window_ids_sorted,
        wid_to_row=wid_to_row,
        subject_ids_by_window=subject_ids_by_window,
        valence_by_window=valence_by_window,
        arousal_by_window=arousal_by_window,
        stress_by_window=stress_by_window,
        n_subjects=n_subjects,
        n_windows=n_windows,
    )


def _group_split_table_by_fold(
    split_tbl: pa.Table,
    *,
    protocol: SplitProtocol,
    wid_to_row: Mapping[int, int],
) -> dict[int, FoldSplitIndices]:
    fids = split_tbl.column("fold_id").to_pylist()
    wids = split_tbl.column("window_id").to_pylist()
    roles = split_tbl.column("role").to_pylist()

    per_fold_roles: dict[int, dict[str, list[int]]] = {}
    excluded_counts: dict[int, int] = {}
    for f_raw, wid_raw, role in zip(fids, wids, roles, strict=True):
        fid = int(f_raw)
        bucket = per_fold_roles.setdefault(fid, {"train": [], "val": [], "test": []})
        if role == "excluded":
            excluded_counts[fid] = excluded_counts.get(fid, 0) + 1
        elif role in bucket:
            bucket[role].append(int(wid_raw))

    grouped: dict[int, FoldSplitIndices] = {}
    for fid in sorted(per_fold_roles):
        role_wids = per_fold_roles[fid]
        for role_name in ("train", "val", "test"):
            role_wids[role_name].sort()
            if not role_wids[role_name]:
                msg = f"Empty {role_name!r} split for protocol={protocol!r} fold_id={fid}"
                raise TeacherError(msg)
        grouped[fid] = FoldSplitIndices(
            train_window_ids=np.asarray(role_wids["train"], dtype=np.int64),
            val_window_ids=np.asarray(role_wids["val"], dtype=np.int64),
            test_window_ids=np.asarray(role_wids["test"], dtype=np.int64),
            train_row_idx=np.asarray([wid_to_row[w] for w in role_wids["train"]], dtype=np.int64),
            val_row_idx=np.asarray([wid_to_row[w] for w in role_wids["val"]], dtype=np.int64),
            test_row_idx=np.asarray([wid_to_row[w] for w in role_wids["test"]], dtype=np.int64),
            n_excluded_windows=excluded_counts.get(fid, 0),
        )
    return grouped


def _load_and_verify_splits(
    *,
    splits_dir: Path,
    manifest_data: _ValidatedManifestData,
    splits_cfg: SplitsConfig,
) -> tuple[
    dict[SplitProtocol, pa.Table],
    dict[SplitProtocol, str],
    dict[SplitProtocol, dict[int, FoldSplitIndices]],
]:
    split_tables: dict[SplitProtocol, pa.Table] = {}
    split_shas: dict[SplitProtocol, str] = {}
    fold_indices: dict[SplitProtocol, dict[int, FoldSplitIndices]] = {}
    for protocol in splits_cfg.protocols:
        split_path = splits_dir / f"{protocol}.parquet"
        _check_not_symlink(split_path, label=f"{protocol}.parquet")
        try:
            split_tbl = read_bounded_parquet(
                split_path,
                max_bytes=splits_cfg.max_split_parquet_bytes,
                label=f"{protocol}.parquet",
            )
            assert_no_leakage(
                manifest_data.table,
                split_tbl,
                protocol,
                require_both_classes=splits_cfg.require_both_classes,
            )
        except (EmbeddingError, LeakageError) as exc:
            msg = f"Split verification failed for protocol={protocol!r}: {exc}"
            raise TeacherError(msg) from exc
        split_tables[protocol] = split_tbl
        split_shas[protocol] = compute_split_sha256(split_tbl)
        fold_indices[protocol] = _group_split_table_by_fold(
            split_tbl,
            protocol=protocol,
            wid_to_row=manifest_data.wid_to_row,
        )
    return split_tables, split_shas, fold_indices


def _load_single_modality_input(
    *,
    dirs: TeacherResolvedDirs,
    dataset: str,
    modality: Modality,
    encoder_name: EncoderName,
    synthetic: bool,
    teacher_cfg: TeacherConfig,
    manifest_data: _ValidatedManifestData,
    split_shas: Mapping[SplitProtocol, str],
) -> LoadedModalityInput:
    norm_dir = dirs.normalized_root / modality / encoder_name
    emb_dir = dirs.embeddings_root / modality / encoder_name
    audit_path = norm_dir / NORMALIZATION_AUDIT_FILENAME
    fold_stats_path = norm_dir / FOLD_STATS_FILENAME

    _check_not_symlink(
        audit_path, label=f"{modality}/{encoder_name}/{NORMALIZATION_AUDIT_FILENAME}"
    )
    _check_not_symlink(fold_stats_path, label=f"{modality}/{encoder_name}/{FOLD_STATS_FILENAME}")

    try:
        norm_audit = read_bounded_json(
            audit_path,
            NormalizationAuditReport,
            max_bytes=teacher_cfg.max_audit_json_bytes,
        )
    except ComputeError as exc:
        msg = f"Failed reading P1-S10 normalization_audit.json for {modality}/{encoder_name}: {exc}"
        raise TeacherError(msg) from exc

    if not norm_audit.passed:
        msg = f"Upstream P1-S10 normalization audit failed for {modality}/{encoder_name}"
        raise TeacherError(msg)
    if norm_audit.dataset != dataset:
        msg = f"Normalization audit dataset mismatch: {norm_audit.dataset!r} != {dataset!r}"
        raise TeacherError(msg)
    if norm_audit.modality != modality or norm_audit.encoder_name != encoder_name:
        msg = (
            f"Normalization audit modality/encoder mismatch: "
            f"{norm_audit.modality}/{norm_audit.encoder_name} != {modality}/{encoder_name}"
        )
        raise TeacherError(msg)
    if norm_audit.is_synthetic != synthetic:
        msg = (
            f"Normalization audit synthetic flag mismatch for {modality}/{encoder_name}: "
            f"{norm_audit.is_synthetic} != {synthetic}"
        )
        raise TeacherError(msg)
    if norm_audit.manifest_sha256 != manifest_data.manifest_sha256:
        msg = (
            f"Manifest SHA-256 drift for {modality}/{encoder_name}: "
            f"norm={norm_audit.manifest_sha256[:12]} != live={manifest_data.manifest_sha256[:12]}"
        )
        raise TeacherError(msg)
    if norm_audit.window_ids_sha256 != manifest_data.window_ids_sha256:
        msg = f"window_ids SHA-256 drift for {modality}/{encoder_name}"
        raise TeacherError(msg)
    if norm_audit.split_sha256_by_protocol != dict(split_shas):
        msg = f"Split SHA-256 drift for {modality}/{encoder_name}"
        raise TeacherError(msg)

    try:
        fold_stats_tbl = read_bounded_parquet(
            fold_stats_path,
            max_bytes=teacher_cfg.max_parquet_bytes,
            label=f"{modality}/{encoder_name}/{FOLD_STATS_FILENAME}",
        )
    except EmbeddingError as exc:
        msg = f"Failed reading fold_stats.parquet for {modality}/{encoder_name}: {exc}"
        raise TeacherError(msg) from exc
    fold_stats_sha = compute_file_sha256(fold_stats_path)

    if norm_audit.centered_artifacts_emitted:
        input_parquet_path = norm_dir / WINDOW_EMBEDDINGS_CENTERED_FILENAME
    else:
        local_emb_path = emb_dir / WINDOW_EMBEDDINGS_FILENAME
        _check_not_symlink(local_emb_path, label=f"{modality}/{encoder_name} embeddings")
        input_parquet_path = local_emb_path
        if not local_emb_path.is_file() and not synthetic and dirs.embeddings_ro_root is not None:
            ro_mod_dir = dirs.embeddings_ro_root / modality
            _check_not_symlink(ro_mod_dir, label=f"RO embeddings/{modality}")
            ro_emb_dir = ro_mod_dir / encoder_name
            _check_not_symlink(ro_emb_dir, label=f"RO embeddings/{modality}/{encoder_name}")
            ro_emb_path = ro_emb_dir / WINDOW_EMBEDDINGS_FILENAME
            _check_not_symlink(ro_emb_path, label=f"RO {modality}/{encoder_name} embeddings")
            if ro_emb_path.is_file():
                input_parquet_path = ro_emb_path
    _check_not_symlink(input_parquet_path, label=f"{modality}/{encoder_name} embeddings")

    try:
        base_emb_tbl = read_bounded_parquet(
            input_parquet_path,
            max_bytes=teacher_cfg.max_parquet_bytes,
            label=str(input_parquet_path.name),
        )
    except EmbeddingError as exc:
        msg = f"Failed reading base embeddings for {modality}/{encoder_name}: {exc}"
        raise TeacherError(msg) from exc

    input_parquet_sha = compute_file_sha256(input_parquet_path)
    if not norm_audit.centered_artifacts_emitted and (
        input_parquet_sha != norm_audit.window_embeddings_sha256
    ):
        msg = (
            f"Uncentered raw embeddings SHA-256 drift for {modality}/{encoder_name}: "
            f"live={input_parquet_sha[:12]} != norm={norm_audit.window_embeddings_sha256[:12]}"
        )
        raise TeacherError(msg)

    emb_wids = tuple(int(v) for v in base_emb_tbl.column("window_id").to_pylist())
    if emb_wids != manifest_data.window_ids_sorted:
        msg = (
            f"Window ID sequence mismatch between manifest and {input_parquet_path} "
            f"for {modality}/{encoder_name}"
        )
        raise TeacherError(msg)

    base_mat = extract_embedding_matrix(base_emb_tbl, embedding_dim=norm_audit.embedding_dim)
    if not bool(np.all(np.isfinite(base_mat))):
        msg = f"Non-finite values in base embeddings matrix for {modality}/{encoder_name}"
        raise TeacherError(msg)

    provenance = ModalityInputProvenance(
        modality=modality,
        encoder_name=encoder_name,
        embedding_dim=norm_audit.embedding_dim,
        norm_audit_config_hash=norm_audit.config_hash,
        encoder_config_hash=norm_audit.encoder_config_hash,
        input_parquet_sha256=input_parquet_sha,
        fold_stats_sha256=fold_stats_sha,
        apply_subject_baseline_centering=norm_audit.apply_subject_baseline_centering,
        apply_fold_local_zscore=norm_audit.apply_fold_local_zscore,
        fold_calibration_subset=norm_audit.fold_calibration_subset,
    )
    return LoadedModalityInput(
        modality=modality,
        encoder_name=encoder_name,
        embedding_dim=norm_audit.embedding_dim,
        norm_audit=norm_audit,
        base_embeddings_table=base_emb_tbl,
        base_matrix=base_mat,
        fold_stats_table=fold_stats_tbl,
        provenance=provenance,
    )


def load_teacher_inputs(
    *,
    dirs: TeacherResolvedDirs,
    dataset: str,
    dataset_cfg: DatasetConfig,
    splits_cfg: SplitsConfig,
    teacher_cfg: TeacherConfig,
    encoders_by_modality: Mapping[Modality, EncoderName],
    synthetic: bool,
    strict_full: bool,
    max_allowed_latents_bytes: int | None = None,
) -> LoadedTeacherInputs:
    """Load and cryptographically verify manifest, splits, and P1-S10 normalized inputs."""
    manifest_data = _load_and_validate_manifest(
        processed_dir=dirs.processed_dir,
        dataset=dataset,
        dataset_cfg=dataset_cfg,
        synthetic=synthetic,
        strict_full=strict_full,
    )
    split_tables, split_shas, fold_indices = _load_and_verify_splits(
        splits_dir=dirs.splits_dir,
        manifest_data=manifest_data,
        splits_cfg=splits_cfg,
    )

    total_folds, total_active_split_rows = _count_split_folds_and_active_rows(split_tables)
    estimated_latents_bytes = estimate_teacher_latents_bytes(
        total_active_split_rows=total_active_split_rows,
        latent_dim=teacher_cfg.latent_dim,
    )
    byte_limit = (
        max_allowed_latents_bytes
        if max_allowed_latents_bytes is not None
        else teacher_cfg.max_parquet_bytes
    )
    check_latents_byte_budget(
        estimated_bytes=estimated_latents_bytes,
        max_allowed_bytes=byte_limit,
        budget_label="max_parquet_bytes",
    )

    modality_inputs: dict[Modality, LoadedModalityInput] = {
        modality: _load_single_modality_input(
            dirs=dirs,
            dataset=dataset,
            modality=modality,
            encoder_name=encoders_by_modality[modality],
            synthetic=synthetic,
            teacher_cfg=teacher_cfg,
            manifest_data=manifest_data,
            split_shas=split_shas,
        )
        for modality in teacher_cfg.modalities
    }

    return LoadedTeacherInputs(
        dirs=dirs,
        manifest_table=manifest_data.table,
        manifest_sha256=manifest_data.manifest_sha256,
        window_ids_sha256=manifest_data.window_ids_sha256,
        window_ids_sorted=manifest_data.window_ids_sorted,
        subject_ids_by_window=manifest_data.subject_ids_by_window,
        valence_by_window=manifest_data.valence_by_window,
        arousal_by_window=manifest_data.arousal_by_window,
        stress_by_window=manifest_data.stress_by_window,
        n_subjects=manifest_data.n_subjects,
        n_windows=manifest_data.n_windows,
        split_tables_by_protocol=split_tables,
        split_sha256_by_protocol=split_shas,
        fold_indices_by_protocol=fold_indices,
        modality_inputs=modality_inputs,
        total_folds=total_folds,
        total_active_split_rows=total_active_split_rows,
        estimated_latents_bytes=estimated_latents_bytes,
    )


def _scale_slice(
    base_mat: NDArray[np.float32],
    row_idx: NDArray[np.int64],
    *,
    mean64: NDArray[np.float64] | None,
    std64: NDArray[np.float64] | None,
    modality: Modality,
    protocol: SplitProtocol,
    fold_id: int,
) -> NDArray[np.float32]:
    sliced = base_mat[row_idx]
    if mean64 is not None and std64 is not None:
        scaled = ((sliced.astype(np.float64, copy=False) - mean64) / std64).astype(np.float32)
        if not bool(np.all(np.isfinite(scaled))):
            msg = (
                f"Non-finite values in fold-scaled matrix for modality={modality!r} "
                f"protocol={protocol!r} fold_id={fold_id}"
            )
            raise TeacherError(msg)
        return np.ascontiguousarray(scaled, dtype=np.float32)
    return np.ascontiguousarray(sliced, dtype=np.float32)


def assemble_fold_matrices(
    inputs: LoadedTeacherInputs,
    *,
    modalities: tuple[Modality, ...],
    protocol: SplitProtocol,
    fold_id: int,
) -> FoldMatrices:
    """Scale only active fold slices using P1-S10 fold_stats and assemble FoldMatrices."""
    fold_idx = inputs.fold_indices_by_protocol[protocol].get(fold_id)
    if fold_idx is None:
        msg = f"Missing split indices for protocol={protocol!r} fold_id={fold_id}"
        raise TeacherError(msg)

    train_x: dict[Modality, NDArray[np.float32]] = {}
    val_x: dict[Modality, NDArray[np.float32]] = {}
    test_x: dict[Modality, NDArray[np.float32]] = {}

    for modality in modalities:
        mod_in = inputs.modality_inputs[modality]
        mean64: NDArray[np.float64] | None = None
        std64: NDArray[np.float64] | None = None
        if mod_in.norm_audit.apply_fold_local_zscore:
            try:
                mean32, std32 = extract_fold_zscore_params(
                    mod_in.fold_stats_table,
                    protocol,
                    fold_id,
                    embedding_dim=mod_in.embedding_dim,
                )
            except NormalizationError as exc:
                msg = (
                    f"extract_fold_zscore_params failed for modality={modality!r} "
                    f"protocol={protocol!r} fold_id={fold_id}: {exc}"
                )
                raise TeacherError(msg) from exc
            mean64 = mean32.astype(np.float64)
            std64 = std32.astype(np.float64)

        train_x[modality] = _scale_slice(
            mod_in.base_matrix,
            fold_idx.train_row_idx,
            mean64=mean64,
            std64=std64,
            modality=modality,
            protocol=protocol,
            fold_id=fold_id,
        )
        val_x[modality] = _scale_slice(
            mod_in.base_matrix,
            fold_idx.val_row_idx,
            mean64=mean64,
            std64=std64,
            modality=modality,
            protocol=protocol,
            fold_id=fold_id,
        )
        test_x[modality] = _scale_slice(
            mod_in.base_matrix,
            fold_idx.test_row_idx,
            mean64=mean64,
            std64=std64,
            modality=modality,
            protocol=protocol,
            fold_id=fold_id,
        )

    train_wids_list = fold_idx.train_window_ids.tolist()
    val_wids_list = fold_idx.val_window_ids.tolist()
    test_wids_list = fold_idx.test_window_ids.tolist()

    return FoldMatrices(
        protocol=protocol,
        fold_id=fold_id,
        train_x=train_x,
        val_x=val_x,
        test_x=test_x,
        y_train_valence=np.asarray(
            [inputs.valence_by_window[w] for w in train_wids_list], dtype=np.int64
        ),
        y_train_arousal=np.asarray(
            [inputs.arousal_by_window[w] for w in train_wids_list], dtype=np.int64
        ),
        y_val_valence=np.asarray(
            [inputs.valence_by_window[w] for w in val_wids_list], dtype=np.int64
        ),
        y_val_arousal=np.asarray(
            [inputs.arousal_by_window[w] for w in val_wids_list], dtype=np.int64
        ),
        y_test_valence=np.asarray(
            [inputs.valence_by_window[w] for w in test_wids_list], dtype=np.int64
        ),
        y_test_arousal=np.asarray(
            [inputs.arousal_by_window[w] for w in test_wids_list], dtype=np.int64
        ),
        y_test_stress=np.asarray(
            [inputs.stress_by_window[w] for w in test_wids_list], dtype=np.int64
        ),
        train_window_ids=fold_idx.train_window_ids,
        val_window_ids=fold_idx.val_window_ids,
        test_window_ids=fold_idx.test_window_ids,
        train_subject_ids=tuple(inputs.subject_ids_by_window[w] for w in train_wids_list),
        val_subject_ids=tuple(inputs.subject_ids_by_window[w] for w in val_wids_list),
        test_subject_ids=tuple(inputs.subject_ids_by_window[w] for w in test_wids_list),
        n_excluded_windows=fold_idx.n_excluded_windows,
    )
