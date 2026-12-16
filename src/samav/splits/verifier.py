"""Automated leakage gate, canonical SHA-256 verification, and pure UI grid helpers."""

import hashlib
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import ValidationError

from samav.config.schema import SplitProtocol, SplitsConfig
from samav.data.schemas import DvcStatus, Quadrant
from samav.data.verifier import check_dvc_status, utc_now_iso
from samav.errors import LeakageError
from samav.splits.schemas import (
    ACTIVE_SPLIT_ROLES,
    QUADRANTS,
    ROLE_HEATMAP_CODES,
    SPLIT_COLUMNS,
    VALID_SPLIT_ROLES,
    FoldAuditSummary,
    FoldHeatmapData,
    ProtocolAuditSummary,
    RoleClassStats,
    SplitAuditReport,
)
from samav.utils.provenance import get_git_sha

MANIFEST_VERIFY_COLUMNS: Final[tuple[str, ...]] = (
    "window_id",
    "subject_id",
    "stimulus_id",
    "trial_idx",
    "valence_bin",
    "arousal_bin",
    "quadrant",
)
_SHA_CHUNK_BYTES: Final[int] = 65_536
_EMPTY_SHA256: Final[str] = "0" * 64


@dataclass(frozen=True, slots=True)
class _ManifestWindowInfo:
    """Projected non-audit window attributes used for leakage and balance verification."""

    window_id: int
    subject_id: str
    stimulus_id: int
    trial_idx: int
    valence_bin: int
    arousal_bin: int
    quadrant: Quadrant


def compute_file_sha256(path: Path) -> str:
    """Compute lowercase SHA-256 hex digest over raw file bytes."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(_SHA_CHUNK_BYTES)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def compute_split_sha256(split_table: pa.Table) -> str:
    """Compute canonical row-sorted SHA-256 over (protocol, fold_id, window_id, role)."""
    sorted_table = split_table.sort_by(
        [
            ("protocol", "ascending"),
            ("fold_id", "ascending"),
            ("window_id", "ascending"),
        ]
    )
    protocols = sorted_table.column("protocol").to_pylist()
    fold_ids = sorted_table.column("fold_id").to_pylist()
    window_ids = sorted_table.column("window_id").to_pylist()
    roles = sorted_table.column("role").to_pylist()

    digest = hashlib.sha256()
    for proto, fold_id, wid, role in zip(protocols, fold_ids, window_ids, roles, strict=True):
        digest.update(f"{proto},{fold_id},{wid},{role}\n".encode())
    return digest.hexdigest()


def _to_arrow_table(obj: object, *, label: str) -> pa.Table:
    """Normalize pyarrow.Table or duck-typed pandas.DataFrame into a pyarrow.Table."""
    if isinstance(obj, pa.Table):
        return obj
    mod = type(obj).__module__
    if (mod == "pandas" or mod.startswith("pandas.")) and hasattr(obj, "columns"):
        try:
            return pa.Table.from_pandas(obj, preserve_index=False)
        except (TypeError, ValueError, pa.ArrowException, AttributeError) as exc:
            msg = f"Failed converting {label} DataFrame to PyArrow Table: {exc}"
            raise LeakageError(msg) from exc
    msg = (
        f"Unsupported tabular type for {label}: {type(obj).__name__} "
        "(expected pyarrow.Table or pandas.DataFrame)"
    )
    raise LeakageError(msg)


def _extract_manifest_map(manifest_obj: object) -> dict[int, _ManifestWindowInfo]:
    """Validate required non-audit manifest columns and return window_id -> info mapping."""
    table = _to_arrow_table(manifest_obj, label="manifest_df")
    missing = [col for col in MANIFEST_VERIFY_COLUMNS if col not in table.column_names]
    if missing:
        msg = f"Manifest table missing required columns: {missing}"
        raise LeakageError(msg)

    projected = table.select(list(MANIFEST_VERIFY_COLUMNS))
    if projected.num_rows == 0:
        msg = "Manifest table is empty"
        raise LeakageError(msg)

    for col_name in MANIFEST_VERIFY_COLUMNS:
        if projected.column(col_name).null_count > 0:
            msg = f"Manifest column {col_name!r} contains null values"
            raise LeakageError(msg)

    wids = projected.column("window_id").to_pylist()
    sids = projected.column("subject_id").to_pylist()
    stims = projected.column("stimulus_id").to_pylist()
    trials = projected.column("trial_idx").to_pylist()
    vals = projected.column("valence_bin").to_pylist()
    aros = projected.column("arousal_bin").to_pylist()
    quads = projected.column("quadrant").to_pylist()

    valid_quads = set(QUADRANTS)
    by_window: dict[int, _ManifestWindowInfo] = {}
    trial_to_stim: dict[tuple[str, int], int] = {}

    for wid, sid, stim_id, trial_idx, val_b, aro_b, quad in zip(
        wids, sids, stims, trials, vals, aros, quads, strict=True
    ):
        if isinstance(wid, bool) or not isinstance(wid, int) or wid < 0:
            msg = f"Invalid manifest window_id {wid!r}"
            raise LeakageError(msg)
        if wid in by_window:
            msg = f"Duplicate manifest window_id {wid}"
            raise LeakageError(msg)
        if not isinstance(sid, str) or not sid:
            msg = f"Invalid manifest subject_id {sid!r}"
            raise LeakageError(msg)
        if isinstance(stim_id, bool) or not isinstance(stim_id, int) or stim_id < 1:
            msg = f"Invalid manifest stimulus_id {stim_id!r}"
            raise LeakageError(msg)
        if isinstance(trial_idx, bool) or not isinstance(trial_idx, int) or trial_idx < 0:
            msg = f"Invalid manifest trial_idx {trial_idx!r}"
            raise LeakageError(msg)
        if isinstance(val_b, bool) or val_b not in (0, 1):
            msg = f"Invalid manifest valence_bin {val_b!r}"
            raise LeakageError(msg)
        if isinstance(aro_b, bool) or aro_b not in (0, 1):
            msg = f"Invalid manifest arousal_bin {aro_b!r}"
            raise LeakageError(msg)
        if quad not in valid_quads:
            msg = f"Invalid manifest quadrant {quad!r}"
            raise LeakageError(msg)

        trial_key = (sid, trial_idx)
        prev_stim = trial_to_stim.get(trial_key)
        if prev_stim is not None and prev_stim != stim_id:
            msg = (
                f"Manifest trial {trial_key} maps to conflicting stimuli {prev_stim} and {stim_id}"
            )
            raise LeakageError(msg)
        trial_to_stim[trial_key] = stim_id

        by_window[wid] = _ManifestWindowInfo(
            window_id=wid,
            subject_id=sid,
            stimulus_id=stim_id,
            trial_idx=trial_idx,
            valence_bin=val_b,
            arousal_bin=aro_b,
            quadrant=quad,
        )
    return by_window


def _extract_split_rows(
    split_obj: object,
    *,
    expected_protocol: SplitProtocol | None,
    manifest_map: dict[int, _ManifestWindowInfo],
) -> tuple[pa.Table, dict[int, list[tuple[int, str]]]]:
    """Validate split schema, roles, contiguous folds, and foreign keys."""
    table = _to_arrow_table(split_obj, label="split_df")
    if set(table.column_names) != set(SPLIT_COLUMNS) or len(table.column_names) != len(
        SPLIT_COLUMNS
    ):
        msg = (
            f"Split table columns {table.column_names} do not match expected {list(SPLIT_COLUMNS)}"
        )
        raise LeakageError(msg)

    if table.num_rows == 0:
        msg = "Split table is empty"
        raise LeakageError(msg)

    for col_name in SPLIT_COLUMNS:
        if table.column(col_name).null_count > 0:
            msg = f"Split column {col_name!r} contains null values"
            raise LeakageError(msg)

    protocols = table.column("protocol").to_pylist()
    fold_ids = table.column("fold_id").to_pylist()
    window_ids = table.column("window_id").to_pylist()
    roles = table.column("role").to_pylist()

    by_fold: dict[int, list[tuple[int, str]]] = defaultdict(list)

    for row_proto, fold_id, wid, role in zip(protocols, fold_ids, window_ids, roles, strict=True):
        if expected_protocol is not None and row_proto != expected_protocol:
            msg = f"Split protocol mismatch: expected {expected_protocol!r}, got {row_proto!r}"
            raise LeakageError(msg)
        if isinstance(fold_id, bool) or not isinstance(fold_id, int) or fold_id < 0:
            msg = f"Invalid split fold_id {fold_id!r}"
            raise LeakageError(msg)
        if isinstance(wid, bool) or not isinstance(wid, int) or wid < 0:
            msg = f"Invalid split window_id {wid!r}"
            raise LeakageError(msg)
        if wid not in manifest_map:
            msg = f"Split references unknown manifest window_id={wid}"
            raise LeakageError(msg)
        if not isinstance(role, str) or role not in VALID_SPLIT_ROLES:
            msg = f"Invalid split role {role!r}"
            raise LeakageError(msg)
        if expected_protocol in ("loso", "lso") and role == "excluded":
            msg = f"Role 'excluded' is forbidden for protocol={expected_protocol}"
            raise LeakageError(msg)
        by_fold[fold_id].append((wid, role))

    num_folds = len(by_fold)
    if num_folds < 3 or set(by_fold.keys()) != set(range(num_folds)):
        msg = (
            f"Split fold_id values must be contiguous 0..k-1 with k >= 3, "
            f"got {sorted(by_fold.keys())}"
        )
        raise LeakageError(msg)

    return table, by_fold


def _compute_role_stats(
    window_ids: Sequence[int],
    manifest_map: dict[int, _ManifestWindowInfo],
) -> RoleClassStats:
    """Compute RoleClassStats for a sequence of window_ids."""
    subjects: set[str] = set()
    stimuli: set[int] = set()
    val_pos = 0
    val_neg = 0
    aro_pos = 0
    aro_neg = 0
    quad_counts: dict[Quadrant, int] = {q: 0 for q in QUADRANTS}

    for wid in window_ids:
        info = manifest_map[wid]
        subjects.add(info.subject_id)
        stimuli.add(info.stimulus_id)
        if info.valence_bin == 1:
            val_pos += 1
        else:
            val_neg += 1
        if info.arousal_bin == 1:
            aro_pos += 1
        else:
            aro_neg += 1
        quad_counts[info.quadrant] += 1

    return RoleClassStats(
        window_count=len(window_ids),
        subject_count=len(subjects),
        stimulus_count=len(stimuli),
        valence_pos_count=val_pos,
        valence_neg_count=val_neg,
        arousal_pos_count=aro_pos,
        arousal_neg_count=aro_neg,
        quadrant_counts=quad_counts,
    )


def _pairwise_entity_leaks(
    entity_sets: dict[str, set[object]],
    *,
    protocol: SplitProtocol,
    fold_id: int,
    entity_label: str,
    errors: list[str],
) -> int:
    """Count pairwise entity overlaps across active roles (train, val, test)."""
    leaks = 0
    for idx_a, role_a in enumerate(ACTIVE_SPLIT_ROLES):
        for role_b in ACTIVE_SPLIT_ROLES[idx_a + 1 :]:
            overlap = entity_sets[role_a] & entity_sets[role_b]
            if overlap:
                leaks += len(overlap)
                sample = sorted(str(item) for item in overlap)[:5]
                errors.append(
                    f"protocol={protocol} fold_id={fold_id} leaked {entity_label} "
                    f"between {role_a} and {role_b}: {sample}"
                )
    return leaks


def _evaluate_protocol_leakage(
    manifest_map: dict[int, _ManifestWindowInfo],
    split_df: object,
    protocol: SplitProtocol,
    *,
    require_both_classes: bool = True,
    file_bytes: int = 0,
) -> ProtocolAuditSummary:
    """Evaluate all leakage and class-balance invariants without raising on fold-level leaks."""
    split_table, by_fold = _extract_split_rows(
        split_df,
        expected_protocol=protocol,
        manifest_map=manifest_map,
    )

    all_manifest_wids = set(manifest_map.keys())
    errors: list[str] = []
    window_leaks = 0
    trial_leaks = 0
    subject_leaks = 0
    stimulus_leaks = 0
    fold_summaries: list[FoldAuditSummary] = []

    for fold_id in sorted(by_fold):
        assignments = by_fold[fold_id]
        seen_fold_windows: set[int] = set()
        duplicate_fold_windows: set[int] = set()
        role_windows: dict[str, list[int]] = {
            "train": [],
            "val": [],
            "test": [],
            "excluded": [],
        }
        trial_roles: dict[tuple[str, int], set[str]] = defaultdict(set)

        for wid, role in assignments:
            if wid in seen_fold_windows:
                duplicate_fold_windows.add(wid)
            else:
                seen_fold_windows.add(wid)
            role_windows[role].append(wid)
            info = manifest_map[wid]
            trial_roles[(info.subject_id, info.trial_idx)].add(role)

        if duplicate_fold_windows:
            window_leaks += len(duplicate_fold_windows)
            sample = sorted(duplicate_fold_windows)[:5]
            errors.append(
                f"protocol={protocol} fold_id={fold_id} duplicate window_id across/within roles: "
                f"{sample}"
            )

        missing_windows = all_manifest_wids - seen_fold_windows
        if missing_windows:
            sample = sorted(missing_windows)[:5]
            errors.append(
                f"protocol={protocol} fold_id={fold_id} missing {len(missing_windows)} "
                f"manifest windows: {sample}"
            )

        split_trials = [t for t, roles_set in trial_roles.items() if len(roles_set) > 1]
        if split_trials:
            trial_leaks += len(split_trials)
            sample_trials = sorted(split_trials)[:5]
            errors.append(
                f"protocol={protocol} fold_id={fold_id} trial integrity violated for "
                f"(subject_id, trial_idx): {sample_trials}"
            )

        role_subjects: dict[str, set[object]] = {
            role: {manifest_map[wid].subject_id for wid in role_windows[role]}
            for role in ACTIVE_SPLIT_ROLES
        }
        role_stimuli: dict[str, set[object]] = {
            role: {manifest_map[wid].stimulus_id for wid in role_windows[role]}
            for role in ACTIVE_SPLIT_ROLES
        }

        if protocol in ("loso", "bi_disjoint"):
            subject_leaks += _pairwise_entity_leaks(
                role_subjects,
                protocol=protocol,
                fold_id=fold_id,
                entity_label="subject_id",
                errors=errors,
            )
        if protocol in ("lso", "bi_disjoint"):
            stimulus_leaks += _pairwise_entity_leaks(
                role_stimuli,
                protocol=protocol,
                fold_id=fold_id,
                entity_label="stimulus_id",
                errors=errors,
            )

        role_stats: dict[str, RoleClassStats] = {}
        for role in ACTIVE_SPLIT_ROLES:
            stats = _compute_role_stats(role_windows[role], manifest_map)
            role_stats[role] = stats
            if stats.window_count == 0:
                errors.append(f"protocol={protocol} fold_id={fold_id} role={role} is empty")
            elif require_both_classes:
                remediation = (
                    "(remediation: change splits.seed, reduce k, "
                    "or set splits.require_both_classes=false)"
                )
                if stats.valence_pos_count == 0:
                    errors.append(
                        f"protocol={protocol} fold_id={fold_id} role={role} "
                        f"missing valence_bin class 1 {remediation}"
                    )
                if stats.valence_neg_count == 0:
                    errors.append(
                        f"protocol={protocol} fold_id={fold_id} role={role} "
                        f"missing valence_bin class 0 {remediation}"
                    )
                if stats.arousal_pos_count == 0:
                    errors.append(
                        f"protocol={protocol} fold_id={fold_id} role={role} "
                        f"missing arousal_bin class 1 {remediation}"
                    )
                if stats.arousal_neg_count == 0:
                    errors.append(
                        f"protocol={protocol} fold_id={fold_id} role={role} "
                        f"missing arousal_bin class 0 {remediation}"
                    )

        fold_summaries.append(
            FoldAuditSummary(
                fold_id=fold_id,
                train=role_stats["train"],
                val=role_stats["val"],
                test=role_stats["test"],
                excluded_window_count=len(role_windows["excluded"]),
            )
        )

    return ProtocolAuditSummary(
        protocol=protocol,
        filename=f"{protocol}.parquet",
        file_bytes=file_bytes,
        num_folds=len(fold_summaries),
        split_sha256=compute_split_sha256(split_table),
        window_leaks=window_leaks,
        trial_leaks=trial_leaks,
        subject_leaks=subject_leaks,
        stimulus_leaks=stimulus_leaks,
        passed=not errors,
        errors=tuple(errors),
        folds=tuple(fold_summaries),
    )


def assert_no_leakage(
    manifest_df: object,
    split_df: object,
    protocol: SplitProtocol,
    *,
    require_both_classes: bool = True,
    file_bytes: int = 0,
) -> ProtocolAuditSummary:
    """Verify window disjointness, trial integrity, protocol disjointness, and class balance."""
    manifest_map = _extract_manifest_map(manifest_df)
    summary = _evaluate_protocol_leakage(
        manifest_map,
        split_df,
        protocol,
        require_both_classes=require_both_classes,
        file_bytes=file_bytes,
    )
    if not summary.passed:
        raise LeakageError("; ".join(summary.errors))
    return summary


def load_manifest_for_splits(
    processed_dir: Path,
    *,
    columns: Sequence[str],
    max_manifest_bytes: int,
) -> tuple[pa.Table, str]:
    """Load non-audit manifest columns safely with symlink and byte-size checks."""
    for col in columns:
        if col.startswith("audit_"):
            msg = f"Split engine is forbidden from reading audit column {col!r}"
            raise LeakageError(msg)

    manifest_path = processed_dir / "manifest.parquet"
    if manifest_path.is_symlink():
        msg = f"Refusing symlink manifest.parquet: {manifest_path}"
        raise LeakageError(msg)
    if not manifest_path.is_file():
        msg = f"Missing manifest.parquet in {processed_dir}"
        raise LeakageError(msg)

    file_bytes = manifest_path.stat().st_size
    if file_bytes > max_manifest_bytes:
        msg = f"manifest.parquet size ({file_bytes} bytes) exceeds cap ({max_manifest_bytes} bytes)"
        raise LeakageError(msg)

    manifest_sha256 = compute_file_sha256(manifest_path)
    try:
        table = pq.read_table(manifest_path, columns=list(columns))
    except (OSError, pa.ArrowException, ValueError) as exc:
        msg = f"Failed reading manifest.parquet at {manifest_path}: {exc}"
        raise LeakageError(msg) from exc

    return table, manifest_sha256


def _failed_protocol_summary(
    protocol: SplitProtocol,
    *,
    file_bytes: int,
    error_msg: str,
) -> ProtocolAuditSummary:
    return ProtocolAuditSummary(
        protocol=protocol,
        filename=f"{protocol}.parquet",
        file_bytes=file_bytes,
        num_folds=0,
        split_sha256=_EMPTY_SHA256,
        window_leaks=0,
        trial_leaks=0,
        subject_leaks=0,
        stimulus_leaks=0,
        passed=False,
        errors=(error_msg,),
        folds=(),
    )


def verify_splits_dir(
    processed_dir: Path,
    splits_dir: Path,
    splits_cfg: SplitsConfig,
    *,
    dataset: str,
    is_synthetic: bool,
    max_manifest_bytes: int | None = None,
    check_dvc: bool = True,
    git_sha: str | None = None,
    config_hash: str | None = None,
    now_utc: str | None = None,
) -> SplitAuditReport:
    """Perform read-only verification of all split Parquet files and split_audit.json."""
    errors: list[str] = []
    warnings: list[str] = []
    resolved_now = now_utc if now_utc is not None else utc_now_iso()
    resolved_git_sha = git_sha if git_sha is not None else get_git_sha()
    resolved_config_hash = config_hash if config_hash is not None else "unknown"
    effective_max_manifest = (
        max_manifest_bytes if max_manifest_bytes is not None else splits_cfg.max_manifest_bytes
    )

    manifest_table: pa.Table | None = None
    manifest_map: dict[int, _ManifestWindowInfo] | None = None
    manifest_sha256 = _EMPTY_SHA256
    manifest_window_count = 0
    manifest_subject_count = 0
    manifest_stimulus_count = 0

    try:
        manifest_table, manifest_sha256 = load_manifest_for_splits(
            processed_dir,
            columns=MANIFEST_VERIFY_COLUMNS,
            max_manifest_bytes=effective_max_manifest,
        )
        manifest_map = _extract_manifest_map(manifest_table)
        manifest_window_count = len(manifest_map)
        manifest_subject_count = len({info.subject_id for info in manifest_map.values()})
        manifest_stimulus_count = len({info.stimulus_id for info in manifest_map.values()})
    except LeakageError as exc:
        errors.append(str(exc))

    expected_filenames = {f"{p}.parquet" for p in splits_cfg.protocols}
    if splits_dir.is_symlink():
        errors.append(f"Refusing symlink splits directory: {splits_dir}")
    elif not splits_dir.is_dir():
        errors.append(f"Splits directory does not exist: {splits_dir}")
    else:
        unexpected = sorted(
            p.name for p in splits_dir.glob("*.parquet") if p.name not in expected_filenames
        )
        if unexpected:
            errors.append(f"Unexpected stale Parquet files in {splits_dir}: {unexpected}")

    protocol_summaries: dict[SplitProtocol, ProtocolAuditSummary] = {}
    for protocol in splits_cfg.protocols:
        split_path = splits_dir / f"{protocol}.parquet"
        if split_path.is_symlink():
            err = f"Refusing symlink split Parquet file: {split_path}"
            errors.append(err)
            protocol_summaries[protocol] = _failed_protocol_summary(
                protocol,
                file_bytes=0,
                error_msg=err,
            )
            continue
        if not split_path.is_file():
            err = f"Missing split Parquet file: {split_path}"
            errors.append(err)
            protocol_summaries[protocol] = _failed_protocol_summary(
                protocol,
                file_bytes=0,
                error_msg=err,
            )
            continue

        file_bytes = split_path.stat().st_size
        if file_bytes > splits_cfg.max_split_parquet_bytes:
            err = (
                f"{split_path.name} size ({file_bytes} bytes) exceeds cap "
                f"({splits_cfg.max_split_parquet_bytes} bytes)"
            )
            errors.append(err)
            protocol_summaries[protocol] = _failed_protocol_summary(
                protocol,
                file_bytes=file_bytes,
                error_msg=err,
            )
            continue

        if manifest_map is None:
            err = f"Cannot verify {split_path.name} without a valid manifest.parquet"
            protocol_summaries[protocol] = _failed_protocol_summary(
                protocol,
                file_bytes=file_bytes,
                error_msg=err,
            )
            continue

        try:
            split_table = pq.read_table(split_path)
            summary = _evaluate_protocol_leakage(
                manifest_map,
                split_table,
                protocol,
                require_both_classes=splits_cfg.require_both_classes,
                file_bytes=file_bytes,
            )
            protocol_summaries[protocol] = summary
            if not summary.passed:
                errors.extend(summary.errors)
        except (OSError, pa.ArrowException, LeakageError) as exc:
            err = str(exc)
            errors.append(err)
            protocol_summaries[protocol] = _failed_protocol_summary(
                protocol,
                file_bytes=file_bytes,
                error_msg=err,
            )

    audit_json_path = splits_dir / "split_audit.json"
    if audit_json_path.is_symlink():
        errors.append(f"Refusing symlink split_audit.json: {audit_json_path}")
    elif audit_json_path.is_file():
        audit_bytes = audit_json_path.stat().st_size
        if audit_bytes > splits_cfg.max_audit_json_bytes:
            errors.append(
                f"split_audit.json size ({audit_bytes} bytes) exceeds cap "
                f"({splits_cfg.max_audit_json_bytes} bytes)"
            )
        else:
            try:
                recorded = SplitAuditReport.model_validate_json(
                    audit_json_path.read_text(encoding="utf-8")
                )
                if manifest_table is not None and recorded.manifest_sha256 != manifest_sha256:
                    warnings.append(
                        "Upstream manifest.parquet SHA-256 differs from split_audit.json; "
                        "regenerate splits to resync."
                    )
                for protocol, live_summary in list(protocol_summaries.items()):
                    if not live_summary.passed:
                        continue
                    rec_summary = recorded.protocols.get(protocol)
                    if rec_summary is None:
                        err = f"split_audit.json missing recorded entry for protocol={protocol}"
                        errors.append(err)
                        protocol_summaries[protocol] = live_summary.model_copy(
                            update={"passed": False, "errors": (*live_summary.errors, err)}
                        )
                    elif rec_summary.split_sha256 != live_summary.split_sha256:
                        err = (
                            f"Hash drift/tampering detected for {protocol}.parquet: "
                            f"live={live_summary.split_sha256[:12]} != "
                            f"recorded={rec_summary.split_sha256[:12]}"
                        )
                        errors.append(err)
                        protocol_summaries[protocol] = live_summary.model_copy(
                            update={"passed": False, "errors": (*live_summary.errors, err)}
                        )
            except (OSError, ValidationError) as exc:
                errors.append(f"Invalid split_audit.json at {audit_json_path}: {exc}")

    dvc_status: DvcStatus
    if check_dvc:
        dvc_status, dvc_warning = check_dvc_status(
            splits_dir,
            timeout_seconds=splits_cfg.dvc_status_timeout_seconds,
        )
        if dvc_warning:
            warnings.append(dvc_warning)
    else:
        dvc_status = "skipped"

    all_passed = not errors and all(item.passed for item in protocol_summaries.values())
    return SplitAuditReport(
        dataset=dataset,
        is_synthetic=is_synthetic,
        generated_at_utc=resolved_now,
        git_sha=resolved_git_sha,
        config_hash=resolved_config_hash,
        seed=splits_cfg.seed,
        bi_disjoint_mode=splits_cfg.bi_disjoint_mode,
        manifest_sha256=manifest_sha256,
        manifest_window_count=manifest_window_count,
        manifest_subject_count=manifest_subject_count,
        manifest_stimulus_count=manifest_stimulus_count,
        protocols=protocol_summaries,
        dvc_status=dvc_status,
        passed=all_passed,
        errors=tuple(errors),
        warnings=tuple(warnings),
    )


def _build_fold_heatmap_from_parsed(
    manifest_map: dict[int, _ManifestWindowInfo],
    by_fold: dict[int, list[tuple[int, str]]],
    fold_id: int,
) -> FoldHeatmapData:
    """Build Subject x Stimulus role-code and window-count matrices from parsed fold rows."""
    if fold_id not in by_fold:
        msg = f"Requested fold_id={fold_id} not present in split table"
        raise LeakageError(msg)

    subject_ids = tuple(sorted({info.subject_id for info in manifest_map.values()}))
    stimulus_ids = tuple(sorted({info.stimulus_id for info in manifest_map.values()}))
    subj_to_idx = {sid: idx for idx, sid in enumerate(subject_ids)}
    stim_to_idx = {mid: idx for idx, mid in enumerate(stimulus_ids)}

    n_subj = len(subject_ids)
    n_stim = len(stimulus_ids)
    codes = [[ROLE_HEATMAP_CODES["absent"]] * n_stim for _ in range(n_subj)]
    counts = [[0] * n_stim for _ in range(n_subj)]

    for wid, role in by_fold[fold_id]:
        info = manifest_map[wid]
        r_idx = subj_to_idx[info.subject_id]
        c_idx = stim_to_idx[info.stimulus_id]
        cell_code = ROLE_HEATMAP_CODES[role]
        existing_code = codes[r_idx][c_idx]
        if existing_code != ROLE_HEATMAP_CODES["absent"] and existing_code != cell_code:
            msg = (
                f"Conflicting roles inside fold_id={fold_id} for "
                f"(subject_id={info.subject_id}, stimulus_id={info.stimulus_id})"
            )
            raise LeakageError(msg)
        codes[r_idx][c_idx] = cell_code
        counts[r_idx][c_idx] += 1

    return FoldHeatmapData(
        fold_id=fold_id,
        subject_ids=subject_ids,
        stimulus_ids=stimulus_ids,
        role_codes=tuple(tuple(row) for row in codes),
        window_counts=tuple(tuple(row) for row in counts),
    )


def _compute_fold_class_balance_from_parsed(
    manifest_map: dict[int, _ManifestWindowInfo],
    by_fold: dict[int, list[tuple[int, str]]],
    fold_id: int,
) -> dict[str, RoleClassStats]:
    """Compute train/val/test RoleClassStats from parsed fold rows."""
    if fold_id not in by_fold:
        msg = f"Requested fold_id={fold_id} not present in split table"
        raise LeakageError(msg)

    role_windows: dict[str, list[int]] = {role: [] for role in ACTIVE_SPLIT_ROLES}
    for wid, role in by_fold[fold_id]:
        if role in role_windows:
            role_windows[role].append(wid)

    return {
        role: _compute_role_stats(role_windows[role], manifest_map) for role in ACTIVE_SPLIT_ROLES
    }


def build_fold_inspection_view(
    manifest_table: pa.Table,
    split_table: pa.Table,
    fold_id: int,
) -> tuple[FoldHeatmapData, dict[str, RoleClassStats]]:
    """Build fold heatmap and role class-balance stats from a single manifest/split parse."""
    manifest_map = _extract_manifest_map(manifest_table)
    _, by_fold = _extract_split_rows(
        split_table,
        expected_protocol=None,
        manifest_map=manifest_map,
    )
    return (
        _build_fold_heatmap_from_parsed(manifest_map, by_fold, fold_id),
        _compute_fold_class_balance_from_parsed(manifest_map, by_fold, fold_id),
    )


def build_fold_heatmap_data(
    manifest_table: pa.Table,
    split_table: pa.Table,
    fold_id: int,
) -> FoldHeatmapData:
    """Build Subject x Stimulus role-code and window-count matrices for a single fold."""
    manifest_map = _extract_manifest_map(manifest_table)
    _, by_fold = _extract_split_rows(
        split_table,
        expected_protocol=None,
        manifest_map=manifest_map,
    )
    return _build_fold_heatmap_from_parsed(manifest_map, by_fold, fold_id)


def compute_fold_class_balance(
    manifest_table: pa.Table,
    split_table: pa.Table,
    fold_id: int,
) -> dict[str, RoleClassStats]:
    """Return train/val/test RoleClassStats for one fold."""
    manifest_map = _extract_manifest_map(manifest_table)
    _, by_fold = _extract_split_rows(
        split_table,
        expected_protocol=None,
        manifest_map=manifest_map,
    )
    return _compute_fold_class_balance_from_parsed(manifest_map, by_fold, fold_id)
