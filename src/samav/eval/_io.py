"""Pure PyArrow/stdlib bounded I/O, canonical schemas, path resolution & upstream checks."""

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from samav.compute.runtime import read_bounded_json
from samav.config.schema import (
    BaselineModelName,
    BaselineTarget,
    DatasetConfig,
    EvalCandidateMode,
    EvalConfig,
    EvalReferenceTeacherMode,
    SamavConfig,
    SplitProtocol,
    SplitsConfig,
)
from samav.errors import ComputeError, EvaluationError, LeakageError
from samav.eval.schemas import (
    BOOTSTRAP_FILENAME,
    CONCORDANCE_FILENAME,
    EVAL_AUDIT_FILENAME,
    EVAL_PROTOCOLS,
    TEACHER_MODE_TO_MODEL_NAME,
    BootstrapComparisonResult,
    ConcordanceAuditResult,
    UpstreamBaselineProvenance,
    UpstreamTeacherProvenance,
)
from samav.splits.verifier import assert_no_leakage, compute_file_sha256, compute_split_sha256

BASELINE_SUMMARY_FILENAME: Final[str] = "baseline_summary.json"
TEACHER_AUDIT_FILENAME: Final[str] = "teacher_audit.json"
OOF_FILENAME: Final[str] = "oof_predictions.parquet"

# Strictly non-audit manifest columns (concordance.py performs the sole audit column read).
EVAL_MANIFEST_COLUMNS: Final[tuple[str, ...]] = (
    "window_id",
    "subject_id",
    "stimulus_id",
    "trial_idx",
    "valence_bin",
    "arousal_bin",
    "quadrant",
)

BOOTSTRAP_ARROW_SCHEMA: Final[pa.Schema] = pa.schema(
    [
        pa.field("protocol", pa.string(), nullable=False),
        pa.field("checkpoint_type", pa.string(), nullable=False),
        pa.field("candidate_model", pa.string(), nullable=False),
        pa.field("reference_model", pa.string(), nullable=False),
        pa.field("target", pa.string(), nullable=False),
        pa.field("metric", pa.string(), nullable=False),
        pa.field("n_subjects", pa.int64(), nullable=False),
        pa.field("n_windows", pa.int64(), nullable=False),
        pa.field("candidate_score", pa.float64(), nullable=False),
        pa.field("reference_score", pa.float64(), nullable=False),
        pa.field("delta_obs", pa.float64(), nullable=False),
        pa.field("ci_low", pa.float64(), nullable=False),
        pa.field("ci_high", pa.float64(), nullable=False),
        pa.field("p_value_one_sided", pa.float64(), nullable=False),
        pa.field("valid_replicates", pa.int64(), nullable=False),
        pa.field("passed", pa.bool_(), nullable=False),
    ]
)

CONCORDANCE_ARROW_SCHEMA: Final[pa.Schema] = pa.schema(
    [
        pa.field("protocol", pa.string(), nullable=False),
        pa.field("model_name", pa.string(), nullable=False),
        pa.field("checkpoint_type", pa.string(), nullable=False),
        pa.field("target", pa.string(), nullable=False),
        pa.field("metric", pa.string(), nullable=False),
        pa.field("n_subjects", pa.int64(), nullable=False),
        pa.field("n_windows", pa.int64(), nullable=False),
        pa.field("n_concordant", pa.int64(), nullable=False),
        pa.field("n_discordant", pa.int64(), nullable=False),
        pa.field("score_concordant", pa.float64(), nullable=False),
        pa.field("score_discordant", pa.float64(), nullable=False),
        pa.field("delta_concordance", pa.float64(), nullable=False),
        pa.field("ci_low", pa.float64(), nullable=False),
        pa.field("ci_high", pa.float64(), nullable=False),
        pa.field("p_value_one_sided", pa.float64(), nullable=False),
        pa.field("valid_replicates", pa.int64(), nullable=False),
        pa.field("passed", pa.bool_(), nullable=False),
    ]
)

BOOTSTRAP_OOF_COLUMNS: Final[tuple[str, ...]] = (
    "protocol",
    "model_name",
    "target",
    "fold_id",
    "window_id",
    "subject_id",
    "y_true",
    "y_prob",
    "y_pred",
)

TEACHER_OOF_COLUMNS: Final[tuple[str, ...]] = (
    "protocol",
    "model_name",
    "checkpoint_type",
    "target",
    "fold_id",
    "window_id",
    "subject_id",
    "y_true",
    "y_prob",
    "y_pred",
)


@dataclass(frozen=True, slots=True)
class EvalContext:
    """Resolved filesystem directories for one evaluation run or verification."""

    dataset: str
    is_synthetic: bool
    processed_dir: Path
    splits_dir: Path
    baselines_dir: Path
    teacher_root: Path
    eval_dir: Path
    manifest_path: Path
    baseline_summary_path: Path
    baseline_oof_path: Path
    candidate_teacher_dir: Path
    reference_teacher_dirs: dict[EvalReferenceTeacherMode, Path]

    @property
    def bootstrap_path(self) -> Path:
        return self.eval_dir / BOOTSTRAP_FILENAME

    @property
    def concordance_path(self) -> Path:
        return self.eval_dir / CONCORDANCE_FILENAME

    @property
    def audit_path(self) -> Path:
        return self.eval_dir / EVAL_AUDIT_FILENAME


@dataclass(frozen=True, slots=True)
class EvalInputs:
    """Validated upstream manifests, split test-pair sets, OOF tables, and provenance digests."""

    n_subjects: int
    n_windows: int
    manifest_sha256: str
    split_sha256_by_protocol: dict[SplitProtocol, str]
    test_pairs_by_protocol: dict[SplitProtocol, frozenset[tuple[int, int]]]
    manifest_subjects: dict[int, str]
    manifest_labels_by_target: dict[BaselineTarget, dict[int, int]]
    candidate_audit: UpstreamTeacherProvenance
    candidate_audit_sha256: str
    candidate_oof_sha256: str
    candidate_oof: pa.Table
    reference_teacher_audits: dict[EvalReferenceTeacherMode, UpstreamTeacherProvenance]
    reference_teacher_audit_sha256: dict[EvalReferenceTeacherMode, str]
    reference_teacher_oof_sha256: dict[EvalReferenceTeacherMode, str]
    reference_teacher_oofs: dict[EvalReferenceTeacherMode, pa.Table]
    baseline_summary: UpstreamBaselineProvenance
    baseline_summary_sha256: str
    baseline_oof_sha256: str
    baseline_oof: pa.Table


def check_regular_bounded_file(path: Path, *, max_bytes: int, label: str) -> int:
    """Reject missing, symlinked, non-regular, or oversized files and return byte size."""
    if path.is_symlink():
        msg = f"Refusing symlink for {label}: {path}"
        raise EvaluationError(msg)
    if not path.is_file():
        msg = f"Missing required {label}: {path}"
        raise EvaluationError(msg)
    size = path.stat().st_size
    if size > max_bytes:
        msg = f"{label} exceeds size bound ({size} > {max_bytes} bytes): {path}"
        raise EvaluationError(msg)
    return size


def read_bounded_eval_parquet_and_sha256(
    path: Path,
    *,
    max_bytes: int,
    label: str,
    columns: Sequence[str] | None = None,
) -> tuple[pa.Table, str]:
    """Read a bounded non-symlink Parquet file once, returning ``(table, sha256_hex)``."""
    check_regular_bounded_file(path, max_bytes=max_bytes, label=label)
    try:
        raw_bytes = path.read_bytes()
    except OSError as exc:
        msg = f"Failed reading bytes for {label} ({path}): {exc}"
        raise EvaluationError(msg) from exc
    if len(raw_bytes) > max_bytes:
        msg = f"{label} exceeds size bound ({len(raw_bytes)} > {max_bytes} bytes): {path}"
        raise EvaluationError(msg)
    digest = hashlib.sha256(raw_bytes).hexdigest()
    try:
        table = pq.read_table(
            pa.BufferReader(raw_bytes),
            columns=list(columns) if columns is not None else None,
        )
    except (OSError, pa.ArrowException, ValueError) as exc:
        msg = f"Failed reading Parquet {label} ({path}): {exc}"
        raise EvaluationError(msg) from exc
    return table, digest


def read_bounded_eval_parquet(
    path: Path,
    *,
    max_bytes: int,
    label: str,
    columns: Sequence[str] | None = None,
) -> pa.Table:
    """Safely read a bounded non-symlink Parquet file with optional column projection."""
    table, _ = read_bounded_eval_parquet_and_sha256(
        path,
        max_bytes=max_bytes,
        label=label,
        columns=columns,
    )
    return table


def assert_arrow_int_column(table: pa.Table, col_name: str, *, label: str) -> None:
    """Require an Arrow integer column (explicitly rejecting bool and float subtypes)."""
    dtype = table.schema.field(col_name).type
    if pa.types.is_boolean(dtype) or not pa.types.is_integer(dtype):
        msg = f"{label}.{col_name} must have integer dtype (not bool), got {dtype}"
        raise EvaluationError(msg)


def assert_arrow_float_column(table: pa.Table, col_name: str, *, label: str) -> None:
    """Require an Arrow floating-point column (rejecting int/bool/string subtypes)."""
    dtype = table.schema.field(col_name).type
    if not pa.types.is_floating(dtype):
        msg = f"{label}.{col_name} must have floating dtype, got {dtype}"
        raise EvaluationError(msg)


def assert_arrow_string_column(table: pa.Table, col_name: str, *, label: str) -> None:
    """Require an Arrow string or large_string column."""
    dtype = table.schema.field(col_name).type
    if not (pa.types.is_string(dtype) or pa.types.is_large_string(dtype)):
        msg = f"{label}.{col_name} must have string dtype, got {dtype}"
        raise EvaluationError(msg)


def assert_arrow_bool_column(table: pa.Table, col_name: str, *, label: str) -> None:
    """Require an Arrow boolean column."""
    dtype = table.schema.field(col_name).type
    if not pa.types.is_boolean(dtype):
        msg = f"{label}.{col_name} must have bool dtype, got {dtype}"
        raise EvaluationError(msg)


def assert_oof_column_types(table: pa.Table, *, label: str, include_prob: bool = True) -> None:
    """Validate Arrow dtypes on OOF columns before casting or converting to NumPy."""
    for col in ("protocol", "model_name", "target", "subject_id"):
        if col in table.column_names:
            assert_arrow_string_column(table, col, label=label)
    if "checkpoint_type" in table.column_names:
        assert_arrow_string_column(table, "checkpoint_type", label=label)
    for col in ("fold_id", "window_id", "y_true", "y_pred"):
        if col in table.column_names:
            assert_arrow_int_column(table, col, label=label)
    if include_prob and "y_prob" in table.column_names:
        assert_arrow_float_column(table, "y_prob", label=label)


def check_not_symlink_dir(path: Path, *, label: str) -> None:
    """Reject symlinked directory targets."""
    if path.is_symlink():
        msg = f"Refusing symlink directory for {label}: {path}"
        raise EvaluationError(msg)


def validate_arrow_schema_strict(table: pa.Table, expected: pa.Schema, *, label: str) -> None:
    """Raise EvaluationError if table schema name/dtype/nullability or null counts mismatch."""
    if len(table.schema) != len(expected):
        msg = f"{label} schema column count mismatch: {len(table.schema)} != {len(expected)}"
        raise EvaluationError(msg)
    for actual_field, exp_field in zip(table.schema, expected, strict=True):
        if (
            actual_field.name != exp_field.name
            or actual_field.type != exp_field.type
            or actual_field.nullable != exp_field.nullable
        ):
            msg = (
                f"{label} schema mismatch for {exp_field.name!r}: "
                f"got ({actual_field.name}, {actual_field.type}, nullable={actual_field.nullable})"
            )
            raise EvaluationError(msg)
        if table.column(actual_field.name).null_count > 0:
            msg = f"{label} contains null values in column {actual_field.name!r}"
            raise EvaluationError(msg)


def check_eval_dir_hierarchy(eval_dir: Path) -> None:
    """Reject symlinks on eval_dir or its immediate parent before locking, staging, or writing."""
    check_not_symlink_dir(eval_dir.parent, label="eval_dir parent")
    check_not_symlink_dir(eval_dir, label="eval_dir")


def build_eval_config_overrides(
    *,
    dataset: str,
    candidate_mode: EvalCandidateMode | None,
    extra_overrides: Sequence[str] = (),
    config_dir: Path | None = None,
) -> tuple[str, ...]:
    """Build consistent Hydra overrides shared by CLI and UI for P1-S12/P1-S15 evaluation.

    - Selects ``splits=<dataset>`` when ``config_dir`` is provided,
      ``configs/splits/<dataset>.yaml`` exists, and no explicit ``splits=`` override was passed.
    - Selects ``eval=full_multimodal`` when ``candidate_mode == "full_multimodal"`` and no
      explicit ``eval=`` preset override was supplied.
    - Rejects contradictory ``candidate_mode="multimodal"`` paired with ``eval=full_multimodal``.
    - Appends ``eval.candidate_mode=<mode>`` *after* ``eval=<preset>`` overrides so
      ``--candidate-mode`` is never silently dropped unless ``eval.candidate_mode=`` is explicit.
    """
    extra = list(extra_overrides)
    keys = {ov.lstrip("+~ ").split("=", 1)[0].strip() for ov in extra}
    eval_presets = [ov.split("=", 1)[1] for ov in extra if ov.startswith("eval=")]
    has_explicit_mode = any(ov.startswith("eval.candidate_mode=") for ov in extra)
    if (
        candidate_mode == "multimodal"
        and "full_multimodal" in eval_presets
        and not has_explicit_mode
    ):
        msg = (
            "Conflicting candidate_mode='multimodal' with override 'eval=full_multimodal'; "
            "pass --candidate-mode full_multimodal or remove -o eval=full_multimodal"
        )
        raise EvaluationError(msg)

    resolved: list[str] = []
    if "dataset" not in keys:
        resolved.append(f"dataset={dataset}")
    if (
        "splits" not in keys
        and config_dir is not None
        and (config_dir / "splits" / f"{dataset}.yaml").is_file()
    ):
        resolved.append(f"splits={dataset}")
    inject_full_preset = candidate_mode == "full_multimodal" and not eval_presets
    if inject_full_preset:
        resolved.append("eval=full_multimodal")
    resolved.extend(extra)
    if candidate_mode is not None and not has_explicit_mode and not inject_full_preset:
        resolved.append(f"eval.candidate_mode={candidate_mode}")
    return tuple(resolved)


def resolve_eval_context(
    *,
    config: SamavConfig,
    dataset: str,
    synthetic: bool,
    data_dir: Path | None = None,
    processed_dir: Path | None = None,
    splits_dir: Path | None = None,
    baselines_dir: Path | None = None,
    teacher_root: Path | None = None,
    eval_dir: Path | None = None,
) -> EvalContext:
    """Resolve all upstream and output paths consistently from config and CLI overrides."""
    if (
        config.dataset is None
        or config.splits is None
        or config.baselines is None
        or config.teacher is None
        or config.eval is None
    ):
        msg = "SamavConfig requires dataset, splits, baselines, teacher, and eval sections"
        raise EvaluationError(msg)

    base_data = data_dir if data_dir is not None else config.paths.data_dir
    ds_cfg = config.dataset
    splits_cfg = config.splits
    base_cfg = config.baselines
    teacher_cfg = config.teacher
    eval_cfg = config.eval

    resolved_processed = processed_dir or (
        base_data / (ds_cfg.synthetic_processed_subdir if synthetic else ds_cfg.processed_subdir)
    )
    resolved_splits = splits_dir or (
        base_data
        / (splits_cfg.synthetic_splits_subdir if synthetic else splits_cfg.splits_subdir)
        / dataset
    )
    resolved_baselines = baselines_dir or (
        base_data
        / (base_cfg.synthetic_baselines_subdir if synthetic else base_cfg.baselines_subdir)
        / dataset
    )
    resolved_teacher_root = teacher_root or (
        base_data
        / (teacher_cfg.synthetic_teacher_subdir if synthetic else teacher_cfg.teacher_subdir)
        / dataset
    )
    resolved_eval_dir = eval_dir or (
        base_data
        / (eval_cfg.synthetic_eval_subdir if synthetic else eval_cfg.eval_subdir)
        / dataset
        / eval_cfg.candidate_mode
    )

    ref_dirs: dict[EvalReferenceTeacherMode, Path] = {
        mode: resolved_teacher_root / mode for mode in eval_cfg.reference_teacher_modes
    }

    return EvalContext(
        dataset=dataset,
        is_synthetic=synthetic,
        processed_dir=resolved_processed,
        splits_dir=resolved_splits,
        baselines_dir=resolved_baselines,
        teacher_root=resolved_teacher_root,
        eval_dir=resolved_eval_dir,
        manifest_path=resolved_processed / "manifest.parquet",
        baseline_summary_path=resolved_baselines / BASELINE_SUMMARY_FILENAME,
        baseline_oof_path=resolved_baselines / OOF_FILENAME,
        candidate_teacher_dir=resolved_teacher_root / eval_cfg.candidate_mode,
        reference_teacher_dirs=ref_dirs,
    )


def _validate_manifest_counts(
    *,
    n_subjects: int,
    n_windows: int,
    dataset_cfg: DatasetConfig,
    is_synthetic: bool,
    strict_full: bool,
) -> None:
    if n_subjects < 2 or n_windows < 2:
        msg = f"Manifest must have >= 2 subjects and windows, got {n_subjects}/{n_windows}"
        raise EvaluationError(msg)
    if strict_full or not is_synthetic:
        windows_per_trial = (
            (dataset_cfg.trial_sec - dataset_cfg.window_sec) // dataset_cfg.step_sec
        ) + 1
        expected_windows = dataset_cfg.resolved_expected_total_trials * windows_per_trial
        if n_subjects != dataset_cfg.expected_subjects:
            msg = f"Expected {dataset_cfg.expected_subjects} subjects in manifest, got {n_subjects}"
            raise EvaluationError(msg)
        if n_windows != expected_windows:
            msg = f"Expected {expected_windows} windows in manifest, got {n_windows}"
            raise EvaluationError(msg)


def _check_oof_columns(
    table: pa.Table,
    *,
    expected_columns: tuple[str, ...],
    label: str,
) -> None:
    if tuple(table.column_names) != expected_columns:
        msg = (
            f"{label} columns mismatch: expected {expected_columns}, "
            f"got {tuple(table.column_names)}"
        )
        raise EvaluationError(msg)
    for field in table.schema:
        if table.column(field.name).null_count > 0:
            msg = f"{label} contains null values in column {field.name!r}"
            raise EvaluationError(msg)
    assert_oof_column_types(table, label=label, include_prob=True)


def _check_teacher_oof_columns(table: pa.Table, *, label: str) -> None:
    _check_oof_columns(table, expected_columns=TEACHER_OOF_COLUMNS, label=label)


def _check_baseline_oof_columns(table: pa.Table, *, label: str) -> None:
    _check_oof_columns(table, expected_columns=BOOTSTRAP_OOF_COLUMNS, label=label)


def _validate_upstream_common(
    *,
    label: str,
    passed: bool,
    dataset: str,
    is_synthetic: bool,
    manifest_sha256: str,
    split_sha256_by_protocol: dict[SplitProtocol, str],
    oof_sha256: str,
    expected_dataset: str,
    expected_synthetic: bool,
    expected_manifest_sha256: str,
    expected_splits: dict[SplitProtocol, str],
    live_oof_sha256: str,
) -> None:
    if not passed:
        msg = f"Upstream {label} has passed=False"
        raise EvaluationError(msg)
    if dataset != expected_dataset:
        msg = f"Upstream {label} dataset mismatch: {dataset!r} != {expected_dataset!r}"
        raise EvaluationError(msg)
    if is_synthetic != expected_synthetic:
        msg = f"Upstream {label} is_synthetic mismatch: {is_synthetic!r} != {expected_synthetic!r}"
        raise EvaluationError(msg)
    if manifest_sha256 != expected_manifest_sha256:
        msg = f"Upstream {label} manifest_sha256 drift detected"
        raise EvaluationError(msg)
    if split_sha256_by_protocol != expected_splits:
        msg = (
            f"Upstream {label} split_sha256_by_protocol drift detected: "
            f"{sorted(split_sha256_by_protocol.keys())} vs {sorted(expected_splits.keys())}"
        )
        raise EvaluationError(msg)
    if oof_sha256 != live_oof_sha256:
        msg = f"Upstream {label} oof_sha256 drift detected against live oof_predictions.parquet"
        raise EvaluationError(msg)


def _validate_controlled_ablation_parity(
    *,
    candidate: UpstreamTeacherProvenance,
    ref_mode: EvalReferenceTeacherMode,
    reference: UpstreamTeacherProvenance,
) -> None:
    if candidate.trainer != reference.trainer:
        msg = (
            f"Controlled ablation mismatch: candidate trainer={candidate.trainer!r} "
            f"!= reference({ref_mode}) trainer={reference.trainer!r}"
        )
        raise EvaluationError(msg)
    shared = sorted(set(candidate.modalities) & set(reference.modalities))
    if not shared:
        msg = (
            f"Controlled ablation mismatch: candidate({candidate.mode}) and "
            f"reference({ref_mode}) share zero modalities"
        )
        raise EvaluationError(msg)
    for mod in shared:
        cand_prov = candidate.modality_provenance.get(mod)
        ref_prov = reference.modality_provenance.get(mod)
        if cand_prov is None or ref_prov is None:
            msg = f"Missing modality_provenance for shared modality {mod!r} in {ref_mode}"
            raise EvaluationError(msg)
        for field_name in (
            "encoder_name",
            "input_parquet_sha256",
            "fold_stats_sha256",
            "norm_audit_config_hash",
        ):
            if getattr(cand_prov, field_name) != getattr(ref_prov, field_name):
                msg = (
                    f"Controlled ablation mismatch on shared modality {mod!r} "
                    f"field {field_name!r} between candidate({candidate.mode}) and "
                    f"reference({ref_mode})"
                )
                raise EvaluationError(msg)


def _extract_test_pairs(
    split_table: pa.Table, *, protocol: SplitProtocol
) -> frozenset[tuple[int, int]]:
    split_label = f"split {protocol}.parquet"
    for col in ("role", "fold_id", "window_id"):
        if col not in split_table.column_names:
            msg = f"{split_label} missing required column {col!r}"
            raise EvaluationError(msg)
        if split_table.column(col).null_count > 0:
            msg = f"{split_label} contains null values in column {col!r}"
            raise EvaluationError(msg)
    assert_arrow_string_column(split_table, "role", label=split_label)
    assert_arrow_int_column(split_table, "fold_id", label=split_label)
    assert_arrow_int_column(split_table, "window_id", label=split_label)

    role_col = split_table.column("role")
    test_mask = pc.equal(role_col, "test")
    test_table = split_table.filter(test_mask)
    fold_ids = test_table.column("fold_id").cast(pa.int64()).to_pylist()
    window_ids = test_table.column("window_id").cast(pa.int64()).to_pylist()
    pairs = list(zip(fold_ids, window_ids, strict=True))
    if not pairs:
        msg = f"Split protocol {protocol!r} contains zero test-role rows"
        raise EvaluationError(msg)
    if len(set(window_ids)) != len(window_ids):
        msg = f"Split protocol {protocol!r} assigns duplicate window_id to role=='test'"
        raise EvaluationError(msg)
    return frozenset(pairs)


def _build_manifest_maps(
    manifest_table: pa.Table,
) -> tuple[int, int, dict[int, str], dict[BaselineTarget, dict[int, int]]]:
    for col in EVAL_MANIFEST_COLUMNS:
        if col not in manifest_table.column_names:
            msg = f"manifest.parquet missing required column {col!r}"
            raise EvaluationError(msg)
        if manifest_table.column(col).null_count > 0:
            msg = f"manifest.parquet contains null values in column {col!r}"
            raise EvaluationError(msg)

    for col in ("window_id", "valence_bin", "arousal_bin"):
        assert_arrow_int_column(manifest_table, col, label="manifest.parquet")
    for col in ("subject_id", "quadrant"):
        assert_arrow_string_column(manifest_table, col, label="manifest.parquet")

    wids = manifest_table.column("window_id").cast(pa.int64()).to_pylist()
    subjs = manifest_table.column("subject_id").to_pylist()
    val_bins = manifest_table.column("valence_bin").cast(pa.int64()).to_pylist()
    aro_bins = manifest_table.column("arousal_bin").cast(pa.int64()).to_pylist()
    quads = manifest_table.column("quadrant").to_pylist()

    if len(set(wids)) != len(wids):
        msg = "manifest.parquet contains duplicate window_id values"
        raise EvaluationError(msg)

    manifest_subjects = dict(zip(wids, subjs, strict=True))
    labels: dict[BaselineTarget, dict[int, int]] = {
        "valence": dict(zip(wids, val_bins, strict=True)),
        "arousal": dict(zip(wids, aro_bins, strict=True)),
        "stress": {wid: 1 if q == "HALV" else 0 for wid, q in zip(wids, quads, strict=True)},
    }
    return len(set(subjs)), len(wids), manifest_subjects, labels


def _load_teacher_pair(
    *,
    teacher_dir: Path,
    expected_mode: str,
    eval_cfg: EvalConfig,
    dataset: str,
    is_synthetic: bool,
    manifest_sha256: str,
    split_sha256_by_protocol: dict[SplitProtocol, str],
) -> tuple[UpstreamTeacherProvenance, str, str, pa.Table]:
    check_not_symlink_dir(teacher_dir, label=f"teacher dir ({expected_mode})")
    audit_path = teacher_dir / TEACHER_AUDIT_FILENAME
    oof_path = teacher_dir / OOF_FILENAME
    check_regular_bounded_file(
        audit_path,
        max_bytes=eval_cfg.max_audit_json_bytes,
        label=f"teacher_audit.json ({expected_mode})",
    )
    try:
        audit = read_bounded_json(
            audit_path,
            UpstreamTeacherProvenance,
            max_bytes=eval_cfg.max_audit_json_bytes,
        )
    except ComputeError as exc:
        msg = f"Invalid teacher_audit.json ({expected_mode}): {exc}"
        raise EvaluationError(msg) from exc

    expected_model = TEACHER_MODE_TO_MODEL_NAME.get(expected_mode)
    if audit.mode != expected_mode or (
        expected_model is not None and audit.model_name != expected_model
    ):
        msg = (
            f"Teacher provenance mode/model mismatch in {teacher_dir}: "
            f"got ({audit.mode!r}, {audit.model_name!r}), "
            f"expected ({expected_mode!r}, {expected_model!r})"
        )
        raise EvaluationError(msg)

    audit_sha = compute_file_sha256(audit_path)
    oof_table, oof_sha = read_bounded_eval_parquet_and_sha256(
        oof_path,
        max_bytes=eval_cfg.max_parquet_bytes,
        label=f"teacher oof_predictions.parquet ({expected_mode})",
    )
    _check_teacher_oof_columns(oof_table, label=f"teacher OOF ({expected_mode})")
    _validate_upstream_common(
        label=f"teacher({expected_mode})",
        passed=audit.passed,
        dataset=audit.dataset,
        is_synthetic=audit.is_synthetic,
        manifest_sha256=audit.manifest_sha256,
        split_sha256_by_protocol=audit.split_sha256_by_protocol,
        oof_sha256=audit.oof_sha256,
        expected_dataset=dataset,
        expected_synthetic=is_synthetic,
        expected_manifest_sha256=manifest_sha256,
        expected_splits=split_sha256_by_protocol,
        live_oof_sha256=oof_sha,
    )
    return audit, audit_sha, oof_sha, oof_table


def _load_and_verify_splits(
    *,
    splits_dir: Path,
    manifest_table: pa.Table,
    splits_cfg: SplitsConfig,
) -> tuple[dict[SplitProtocol, str], dict[SplitProtocol, frozenset[tuple[int, int]]]]:
    split_sha_by_proto: dict[SplitProtocol, str] = {}
    test_pairs_by_proto: dict[SplitProtocol, frozenset[tuple[int, int]]] = {}
    for proto in EVAL_PROTOCOLS:
        split_path = splits_dir / f"{proto}.parquet"
        split_bytes = check_regular_bounded_file(
            split_path,
            max_bytes=splits_cfg.max_split_parquet_bytes,
            label=f"split {proto}.parquet",
        )
        split_table = read_bounded_eval_parquet(
            split_path,
            max_bytes=splits_cfg.max_split_parquet_bytes,
            label=f"split {proto}.parquet",
        )
        try:
            assert_no_leakage(
                manifest_table,
                split_table,
                proto,
                require_both_classes=True,
                file_bytes=split_bytes,
            )
        except LeakageError as exc:
            msg = f"Split leakage check failed for {proto!r}: {exc}"
            raise EvaluationError(msg) from exc
        split_sha_by_proto[proto] = compute_split_sha256(split_table)
        test_pairs_by_proto[proto] = _extract_test_pairs(split_table, protocol=proto)
    return split_sha_by_proto, test_pairs_by_proto


def _load_baseline_pair(
    *,
    ctx: EvalContext,
    eval_cfg: EvalConfig,
    manifest_sha256: str,
    split_sha256_by_protocol: dict[SplitProtocol, str],
) -> tuple[UpstreamBaselineProvenance, str, str, pa.Table]:
    check_regular_bounded_file(
        ctx.baseline_summary_path,
        max_bytes=eval_cfg.max_audit_json_bytes,
        label="baseline_summary.json",
    )
    try:
        baseline_summary = read_bounded_json(
            ctx.baseline_summary_path,
            UpstreamBaselineProvenance,
            max_bytes=eval_cfg.max_audit_json_bytes,
        )
    except ComputeError as exc:
        msg = f"Invalid baseline_summary.json: {exc}"
        raise EvaluationError(msg) from exc
    baseline_summary_sha = compute_file_sha256(ctx.baseline_summary_path)
    baseline_oof, baseline_oof_sha = read_bounded_eval_parquet_and_sha256(
        ctx.baseline_oof_path,
        max_bytes=eval_cfg.max_parquet_bytes,
        label="baseline oof_predictions.parquet",
    )
    _check_baseline_oof_columns(baseline_oof, label="baseline OOF")
    _validate_upstream_common(
        label="baselines",
        passed=baseline_summary.passed,
        dataset=baseline_summary.dataset,
        is_synthetic=baseline_summary.is_synthetic,
        manifest_sha256=baseline_summary.manifest_sha256,
        split_sha256_by_protocol=baseline_summary.split_sha256_by_protocol,
        oof_sha256=baseline_summary.oof_sha256,
        expected_dataset=ctx.dataset,
        expected_synthetic=ctx.is_synthetic,
        expected_manifest_sha256=manifest_sha256,
        expected_splits=split_sha256_by_protocol,
        live_oof_sha256=baseline_oof_sha,
    )
    return baseline_summary, baseline_summary_sha, baseline_oof_sha, baseline_oof


def load_eval_inputs(
    *,
    ctx: EvalContext,
    dataset_cfg: DatasetConfig,
    splits_cfg: SplitsConfig,
    eval_cfg: EvalConfig,
    strict_full: bool = False,
) -> EvalInputs:
    """Pre-flight validate manifest, splits (leakage-free), baselines, and teacher artifacts."""
    for label, directory in (
        ("processed_dir", ctx.processed_dir),
        ("splits_dir", ctx.splits_dir),
        ("baselines_dir", ctx.baselines_dir),
        ("teacher_root", ctx.teacher_root),
    ):
        check_not_symlink_dir(directory, label=label)
    check_eval_dir_hierarchy(ctx.eval_dir)

    manifest_table, manifest_sha = read_bounded_eval_parquet_and_sha256(
        ctx.manifest_path,
        max_bytes=dataset_cfg.max_manifest_bytes,
        label="manifest.parquet",
        columns=EVAL_MANIFEST_COLUMNS,
    )
    n_subjects, n_windows, manifest_subjects, manifest_labels = _build_manifest_maps(manifest_table)
    _validate_manifest_counts(
        n_subjects=n_subjects,
        n_windows=n_windows,
        dataset_cfg=dataset_cfg,
        is_synthetic=ctx.is_synthetic,
        strict_full=strict_full,
    )

    split_sha_by_proto, test_pairs_by_proto = _load_and_verify_splits(
        splits_dir=ctx.splits_dir,
        manifest_table=manifest_table,
        splits_cfg=splits_cfg,
    )
    baseline_summary, baseline_summary_sha, baseline_oof_sha, baseline_oof = _load_baseline_pair(
        ctx=ctx,
        eval_cfg=eval_cfg,
        manifest_sha256=manifest_sha,
        split_sha256_by_protocol=split_sha_by_proto,
    )

    cand_audit, cand_audit_sha, cand_oof_sha, cand_oof = _load_teacher_pair(
        teacher_dir=ctx.candidate_teacher_dir,
        expected_mode=eval_cfg.candidate_mode,
        eval_cfg=eval_cfg,
        dataset=ctx.dataset,
        is_synthetic=ctx.is_synthetic,
        manifest_sha256=manifest_sha,
        split_sha256_by_protocol=split_sha_by_proto,
    )

    ref_audits: dict[EvalReferenceTeacherMode, UpstreamTeacherProvenance] = {}
    ref_audit_shas: dict[EvalReferenceTeacherMode, str] = {}
    ref_oof_shas: dict[EvalReferenceTeacherMode, str] = {}
    ref_oofs: dict[EvalReferenceTeacherMode, pa.Table] = {}
    for ref_mode in eval_cfg.reference_teacher_modes:
        ref_audit, ref_audit_sha, ref_oof_sha, ref_oof = _load_teacher_pair(
            teacher_dir=ctx.reference_teacher_dirs[ref_mode],
            expected_mode=ref_mode,
            eval_cfg=eval_cfg,
            dataset=ctx.dataset,
            is_synthetic=ctx.is_synthetic,
            manifest_sha256=manifest_sha,
            split_sha256_by_protocol=split_sha_by_proto,
        )
        _validate_controlled_ablation_parity(
            candidate=cand_audit,
            ref_mode=ref_mode,
            reference=ref_audit,
        )
        ref_audits[ref_mode] = ref_audit
        ref_audit_shas[ref_mode] = ref_audit_sha
        ref_oof_shas[ref_mode] = ref_oof_sha
        ref_oofs[ref_mode] = ref_oof

    return EvalInputs(
        n_subjects=n_subjects,
        n_windows=n_windows,
        manifest_sha256=manifest_sha,
        split_sha256_by_protocol=split_sha_by_proto,
        test_pairs_by_protocol=test_pairs_by_proto,
        manifest_subjects=manifest_subjects,
        manifest_labels_by_target=manifest_labels,
        candidate_audit=cand_audit,
        candidate_audit_sha256=cand_audit_sha,
        candidate_oof_sha256=cand_oof_sha,
        candidate_oof=cand_oof,
        reference_teacher_audits=ref_audits,
        reference_teacher_audit_sha256=ref_audit_shas,
        reference_teacher_oof_sha256=ref_oof_shas,
        reference_teacher_oofs=ref_oofs,
        baseline_summary=baseline_summary,
        baseline_summary_sha256=baseline_summary_sha,
        baseline_oof_sha256=baseline_oof_sha,
        baseline_oof=baseline_oof,
    )


def filter_oof_slice(
    table: pa.Table,
    *,
    protocol: SplitProtocol,
    model_name: str,
    target: BaselineTarget,
    checkpoint_type: str | None = None,
) -> pa.Table:
    """Filter an OOF Arrow table to one deterministic slice sorted by (fold_id, window_id)."""
    mask = pc.and_(
        pc.and_(
            pc.equal(table.column("protocol"), protocol),
            pc.equal(table.column("model_name"), model_name),
        ),
        pc.equal(table.column("target"), target),
    )
    if checkpoint_type is not None:
        mask = pc.and_(mask, pc.equal(table.column("checkpoint_type"), checkpoint_type))
    filtered = table.filter(mask)
    if filtered.num_rows == 0:
        msg = (
            f"Empty OOF slice for protocol={protocol!r}, model={model_name!r}, "
            f"checkpoint={checkpoint_type!r}, target={target!r}"
        )
        raise EvaluationError(msg)
    return filtered.sort_by([("fold_id", "ascending"), ("window_id", "ascending")])


def write_bootstrap_parquet(
    rows: Sequence[BootstrapComparisonResult],
    output_path: Path,
) -> int:
    """Write canonically sorted BootstrapComparisonResult rows to zstd Parquet."""
    sorted_rows = sorted(
        rows,
        key=lambda r: (r.protocol, r.checkpoint_type, r.reference_model, r.target, r.metric),
    )
    arrays = [
        pa.array([r.protocol for r in sorted_rows], type=pa.string()),
        pa.array([r.checkpoint_type for r in sorted_rows], type=pa.string()),
        pa.array([r.candidate_model for r in sorted_rows], type=pa.string()),
        pa.array([r.reference_model for r in sorted_rows], type=pa.string()),
        pa.array([r.target for r in sorted_rows], type=pa.string()),
        pa.array([r.metric for r in sorted_rows], type=pa.string()),
        pa.array([r.n_subjects for r in sorted_rows], type=pa.int64()),
        pa.array([r.n_windows for r in sorted_rows], type=pa.int64()),
        pa.array([r.candidate_score for r in sorted_rows], type=pa.float64()),
        pa.array([r.reference_score for r in sorted_rows], type=pa.float64()),
        pa.array([r.delta_obs for r in sorted_rows], type=pa.float64()),
        pa.array([r.ci_low for r in sorted_rows], type=pa.float64()),
        pa.array([r.ci_high for r in sorted_rows], type=pa.float64()),
        pa.array([r.p_value_one_sided for r in sorted_rows], type=pa.float64()),
        pa.array([r.valid_replicates for r in sorted_rows], type=pa.int64()),
        pa.array([r.passed for r in sorted_rows], type=pa.bool_()),
    ]
    table = pa.Table.from_arrays(arrays, schema=BOOTSTRAP_ARROW_SCHEMA)
    pq.write_table(table, output_path, compression="zstd")
    return int(table.num_rows)


def write_concordance_parquet(
    rows: Sequence[ConcordanceAuditResult],
    output_path: Path,
) -> int:
    """Write canonically sorted ConcordanceAuditResult rows to zstd Parquet."""
    sorted_rows = sorted(
        rows,
        key=lambda r: (r.protocol, r.model_name, r.checkpoint_type, r.target, r.metric),
    )
    arrays = [
        pa.array([r.protocol for r in sorted_rows], type=pa.string()),
        pa.array([r.model_name for r in sorted_rows], type=pa.string()),
        pa.array([r.checkpoint_type for r in sorted_rows], type=pa.string()),
        pa.array([r.target for r in sorted_rows], type=pa.string()),
        pa.array([r.metric for r in sorted_rows], type=pa.string()),
        pa.array([r.n_subjects for r in sorted_rows], type=pa.int64()),
        pa.array([r.n_windows for r in sorted_rows], type=pa.int64()),
        pa.array([r.n_concordant for r in sorted_rows], type=pa.int64()),
        pa.array([r.n_discordant for r in sorted_rows], type=pa.int64()),
        pa.array([r.score_concordant for r in sorted_rows], type=pa.float64()),
        pa.array([r.score_discordant for r in sorted_rows], type=pa.float64()),
        pa.array([r.delta_concordance for r in sorted_rows], type=pa.float64()),
        pa.array([r.ci_low for r in sorted_rows], type=pa.float64()),
        pa.array([r.ci_high for r in sorted_rows], type=pa.float64()),
        pa.array([r.p_value_one_sided for r in sorted_rows], type=pa.float64()),
        pa.array([r.valid_replicates for r in sorted_rows], type=pa.int64()),
        pa.array([r.passed for r in sorted_rows], type=pa.bool_()),
    ]
    table = pa.Table.from_arrays(arrays, schema=CONCORDANCE_ARROW_SCHEMA)
    pq.write_table(table, output_path, compression="zstd")
    return int(table.num_rows)


def expected_reference_models(eval_cfg: EvalConfig) -> tuple[str, ...]:
    """Return sorted reference model_names paired against the candidate model."""
    refs: list[str] = [eval_cfg.reference_classical_model]
    for mode in eval_cfg.reference_teacher_modes:
        refs.append(TEACHER_MODE_TO_MODEL_NAME[mode])
    return tuple(sorted(set(refs)))


def check_baseline_model_name(name: str) -> BaselineModelName:
    """Narrow a string to BaselineModelName or raise EvaluationError."""
    if name == "eeg_classical":
        return "eeg_classical"
    if name == "peripheral_classical":
        return "peripheral_classical"
    if name == "multimodal_classical":
        return "multimodal_classical"
    msg = f"Unsupported classical baseline model_name: {name!r}"
    raise EvaluationError(msg)
