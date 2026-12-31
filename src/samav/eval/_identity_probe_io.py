"""Pure PyArrow/NumPy I/O, fold planning, provenance loading & writers for P1-S16."""

import hashlib
import json
import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from numpy.typing import NDArray

from samav.compute.runtime import read_bounded_json
from samav.config.schema import (
    SAFE_IDENTIFIER_PATTERN,
    DatasetConfig,
    EncoderName,
    EvalConfig,
    IdentityProbeModesChoice,
    Modality,
    SamavConfig,
    SplitProtocol,
    TeacherMode,
)
from samav.errors import ComputeError, EvaluationError
from samav.eval._io import (
    EVAL_MANIFEST_COLUMNS,
    TEACHER_AUDIT_FILENAME,
    _load_and_verify_splits,
    _validate_manifest_counts,
    assert_arrow_float_column,
    assert_arrow_int_column,
    assert_arrow_string_column,
    check_not_symlink_dir,
    check_regular_bounded_file,
    read_bounded_eval_parquet_and_sha256,
)
from samav.eval.schemas import (
    EVAL_PROTOCOLS,
    PROBE_STAGE_ORDER,
    TEACHER_CHECKPOINTS,
    TEACHER_MODE_TO_MODEL_NAME,
    IdentityProbeMetricRow,
    IdentityProbeModalityProvenance,
    PerSubjectRecallRow,
    UpstreamEmbeddingProvenance,
    UpstreamLatentTeacherProvenance,
    UpstreamProbeNormProvenance,
    UpstreamTransferModalityProvenance,
)
from samav.splits.verifier import compute_file_sha256

_SAFE_ID_RE: Final[re.Pattern[str]] = re.compile(SAFE_IDENTIFIER_PATTERN)
MODALITY_ORDER: Final[tuple[Modality, ...]] = ("eeg", "ppg", "eda")
_MODE_EXPECTED_MODALITIES: Final[dict[TeacherMode, tuple[Modality, ...]]] = {
    "eeg_only": ("eeg",),
    "multimodal": ("eeg", "ppg"),
    "full_multimodal": ("eeg", "ppg", "eda"),
}
_EMBEDDING_AUDIT_FILENAME: Final[str] = "embedding_audit.json"
_NORM_AUDIT_FILENAME: Final[str] = "normalization_audit.json"
_WINDOW_EMBEDDINGS_FILENAME: Final[str] = "window_embeddings.parquet"
_CENTERED_EMBEDDINGS_FILENAME: Final[str] = "window_embeddings_centered.parquet"
_TEACHER_LATENTS_FILENAME: Final[str] = "teacher_latents.parquet"

PROBE_METRICS_ARROW_SCHEMA: Final[pa.Schema] = pa.schema(
    [
        pa.field("protocol", pa.string(), nullable=False),
        pa.field("stage", pa.string(), nullable=False),
        pa.field("representation", pa.string(), nullable=False),
        pa.field("checkpoint_type", pa.string(), nullable=False),
        pa.field("feature_dim", pa.int64(), nullable=False),
        pa.field("n_subjects", pa.int64(), nullable=False),
        pa.field("n_skipped_subjects", pa.int64(), nullable=False),
        pa.field("n_trials", pa.int64(), nullable=False),
        pa.field("n_windows", pa.int64(), nullable=False),
        pa.field("effective_n_folds", pa.int64(), nullable=False),
        pa.field("has_cross_fold_ckpt_confound", pa.bool_(), nullable=False),
        pa.field("top1_acc", pa.float64(), nullable=False),
        pa.field("balanced_acc", pa.float64(), nullable=False),
        pa.field("chance_acc", pa.float64(), nullable=False),
        pa.field("chance_ratio", pa.float64(), nullable=False),
        pa.field("suppression_vs_raw_eeg", pa.float64(), nullable=False),
    ]
)

PER_SUBJECT_RECALL_ARROW_SCHEMA: Final[pa.Schema] = pa.schema(
    [
        pa.field("protocol", pa.string(), nullable=False),
        pa.field("stage", pa.string(), nullable=False),
        pa.field("representation", pa.string(), nullable=False),
        pa.field("checkpoint_type", pa.string(), nullable=False),
        pa.field("subject_id", pa.string(), nullable=False),
        pa.field("n_trials", pa.int64(), nullable=False),
        pa.field("n_windows", pa.int64(), nullable=False),
        pa.field("n_correct", pa.int64(), nullable=False),
        pa.field("recall", pa.float64(), nullable=False),
        pa.field("top_confused_subject_id", pa.string(), nullable=False),
        pa.field("top_confused_count", pa.int64(), nullable=False),
    ]
)


@dataclass(frozen=True, slots=True)
class IdentityProbeRequest:
    """Parameters governing a P1-S16 subject-identity linear probe run or verification."""

    config: SamavConfig
    dataset: str
    modes: IdentityProbeModesChoice = "all"
    expected_trainer: Literal["torch", "mock"] | None = None
    eeg_encoder: EncoderName | None = None
    ppg_encoder: EncoderName | None = None
    eda_encoder: EncoderName | None = None
    synthetic: bool = False
    strict_full: bool = False
    force: bool = False
    skip_cloud: bool = False
    skip_dvc: bool = False
    data_dir: Path | None = None
    probe_dir: Path | None = None


@dataclass(frozen=True, slots=True)
class IdentityProbePaths:
    """Resolved upstream and output directories for one dataset identity-probe audit."""

    processed_dir: Path
    splits_dir: Path
    embeddings_root: Path
    normalized_root: Path
    teacher_root: Path
    probe_dir: Path

    @property
    def manifest_path(self) -> Path:
        return self.processed_dir / "manifest.parquet"


@dataclass(frozen=True, slots=True)
class IdentityProbeArtifactPaths:
    """Explicit file paths allowing evaluate_identity_probe_dir() to check staged outputs."""

    metrics_path: Path
    recall_path: Path
    audit_path: Path | None = None


@dataclass(frozen=True, slots=True)
class TrialDisjointFoldPlan:
    """Deterministic trial-disjoint K_eff-fold assignment for one protocol's test pool."""

    protocol: SplitProtocol
    window_ids: NDArray[np.int64]
    subject_ids: tuple[str, ...]
    trial_idxs: NDArray[np.int64]
    y_true: NDArray[np.int64]
    window_folds: NDArray[np.int64]
    eligible_subjects: tuple[str, ...]
    skipped_low_trial_subjects: tuple[str, ...]
    trials_per_subject: dict[str, int]
    windows_per_subject: dict[str, int]
    n_trials: int
    effective_n_folds: int


@dataclass(frozen=True, slots=True)
class LoadedIdentityProbeInputs:
    """Verified upstream manifests, splits, embeddings, latents, and fold plans."""

    dataset: str
    is_synthetic: bool
    evaluated_modes: tuple[TeacherMode, ...]
    gating_modes: tuple[TeacherMode, ...]
    trainer: Literal["torch", "mock"]
    paths: IdentityProbePaths
    manifest_sha256: str
    split_sha256_by_protocol: dict[SplitProtocol, str]
    teacher_audit_sha256_by_mode: dict[TeacherMode, str]
    teacher_latents_sha256_by_mode: dict[TeacherMode, str]
    modality_provenance: dict[Modality, IdentityProbeModalityProvenance]
    fold_plans_by_protocol: dict[SplitProtocol, TrialDisjointFoldPlan]
    raw_features_by_mod: dict[Modality, dict[int, NDArray[np.float64]]]
    centered_features_by_mod: dict[Modality, dict[int, NDArray[np.float64]]]
    latent_features: dict[tuple[SplitProtocol, TeacherMode, str], dict[int, NDArray[np.float64]]]
    latent_fold_ids: dict[tuple[SplitProtocol, TeacherMode, str], dict[int, int]]
    warnings: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _ManifestProbeData:
    table_for_splits: pa.Table
    manifest_sha256: str
    n_subjects: int
    n_windows: int
    subjects_by_wid: dict[int, str]
    trials_by_wid: dict[int, int]
    wid_set: set[int]


def resolve_identity_probe_modes(
    *,
    dataset_cfg: DatasetConfig,
    modes: IdentityProbeModesChoice,
) -> tuple[TeacherMode, ...]:
    """Resolve requested teacher modes respecting dataset EDA availability."""
    has_eda = any(ch.modality == "eda" for ch in dataset_cfg.channels)
    if modes == "all":
        return (
            ("multimodal", "eeg_only", "full_multimodal")
            if has_eda
            else (
                "multimodal",
                "eeg_only",
            )
        )
    if modes == "full_multimodal" and not has_eda:
        msg = (
            f"Dataset {dataset_cfg.name!r} has no EDA channels; "
            "mode 'full_multimodal' is unsupported"
        )
        raise EvaluationError(msg)
    return (modes,)


def _resolve_gating_modes(evaluated_modes: tuple[TeacherMode, ...]) -> tuple[TeacherMode, ...]:
    mm_modes = tuple(m for m in evaluated_modes if m in ("multimodal", "full_multimodal"))
    if mm_modes:
        return mm_modes
    return ("eeg_only",)


def resolve_identity_probe_paths(
    *,
    config: SamavConfig,
    dataset: str,
    synthetic: bool,
    data_dir: Path | None = None,
    probe_dir: Path | None = None,
) -> IdentityProbePaths:
    """Resolve all upstream and identity-probe output directories from config."""
    if not _SAFE_ID_RE.fullmatch(dataset):
        msg = f"Invalid dataset identifier {dataset!r}: must match {SAFE_IDENTIFIER_PATTERN}"
        raise EvaluationError(msg)
    if (
        config.dataset is None
        or config.splits is None
        or config.embeddings is None
        or config.normalization is None
        or config.teacher is None
        or config.eval is None
    ):
        msg = (
            "SamavConfig requires dataset, splits, embeddings, normalization, "
            "teacher, and eval sections"
        )
        raise EvaluationError(msg)

    base_data = data_dir if data_dir is not None else config.paths.data_dir
    ds_cfg = config.dataset
    splits_cfg = config.splits
    emb_cfg = config.embeddings
    norm_cfg = config.normalization
    teacher_cfg = config.teacher
    eval_cfg = config.eval

    processed_dir = base_data / (
        ds_cfg.synthetic_processed_subdir if synthetic else ds_cfg.processed_subdir
    )
    splits_dir = (
        base_data
        / (splits_cfg.synthetic_splits_subdir if synthetic else splits_cfg.splits_subdir)
        / dataset
    )
    embeddings_root = (
        base_data
        / (emb_cfg.synthetic_embeddings_subdir if synthetic else emb_cfg.embeddings_subdir)
        / dataset
    )
    normalized_root = (
        base_data
        / (norm_cfg.synthetic_normalized_subdir if synthetic else norm_cfg.normalized_subdir)
        / dataset
    )
    teacher_root = (
        base_data
        / (teacher_cfg.synthetic_teacher_subdir if synthetic else teacher_cfg.teacher_subdir)
        / dataset
    )
    resolved_probe_dir = probe_dir or (
        base_data
        / (eval_cfg.synthetic_probe_subdir if synthetic else eval_cfg.probe_subdir)
        / dataset
    )
    return IdentityProbePaths(
        processed_dir=processed_dir,
        splits_dir=splits_dir,
        embeddings_root=embeddings_root,
        normalized_root=normalized_root,
        teacher_root=teacher_root,
        probe_dir=resolved_probe_dir,
    )


def compute_probe_config_hash(
    *,
    eval_cfg: EvalConfig,
    seed: int,
    dataset: str,
    evaluated_modes: tuple[TeacherMode, ...],
    trainer: Literal["torch", "mock"],
) -> str:
    """Return canonical SHA-256 hex digest of identity-probe configuration parameters."""
    payload = {
        "dataset": dataset,
        "evaluated_modes": list(evaluated_modes),
        "gating_checkpoints": list(eval_cfg.gating_checkpoints),
        "metric_verify_atol": eval_cfg.metric_verify_atol,
        "probe_gating_protocols": list(eval_cfg.probe_gating_protocols),
        "probe_max_latent_balanced_acc": eval_cfg.probe_max_latent_balanced_acc,
        "probe_min_suppression_delta": eval_cfg.probe_min_suppression_delta,
        "probe_n_folds": eval_cfg.probe_n_folds,
        "probe_require_below_cap": eval_cfg.probe_require_below_cap,
        "probe_ridge_alpha": eval_cfg.probe_ridge_alpha,
        "probe_zscore_eps": eval_cfg.probe_zscore_eps,
        "seed": seed,
        "trainer": trainer,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def check_probe_dir_hierarchy(probe_dir: Path) -> None:
    """Reject symlinks on probe_dir or its parent directory."""
    check_not_symlink_dir(probe_dir.parent, label="probe_dir parent")
    check_not_symlink_dir(probe_dir, label="probe_dir")


def build_trial_disjoint_folds(
    *,
    window_ids: NDArray[np.int64],
    subject_ids: tuple[str, ...],
    trial_idxs: NDArray[np.int64],
    protocol: SplitProtocol,
    probe_n_folds: int,
    seed: int,
) -> TrialDisjointFoldPlan:
    """Build deterministic seeded trial-disjoint K_eff-fold CV over a protocol's test pool."""
    n_total = len(window_ids)
    if n_total == 0 or len(subject_ids) != n_total or len(trial_idxs) != n_total:
        msg = f"Invalid window/subject/trial arrays for protocol {protocol!r}"
        raise EvaluationError(msg)
    if probe_n_folds < 2:
        msg = f"probe_n_folds must be >= 2, got {probe_n_folds}"
        raise EvaluationError(msg)

    subj_trials: dict[str, set[int]] = defaultdict(set)
    for sid, tidx in zip(subject_ids, trial_idxs.tolist(), strict=True):
        subj_trials[sid].add(int(tidx))

    all_subjects = sorted(subj_trials)
    skipped = tuple(s for s in all_subjects if len(subj_trials[s]) < 2)
    eligible = tuple(s for s in all_subjects if len(subj_trials[s]) >= 2)
    if len(eligible) < 2:
        msg = (
            f"Protocol {protocol!r} has only {len(eligible)} eligible subjects "
            f"with >= 2 test trials (need >= 2; skipped={list(skipped)})"
        )
        raise EvaluationError(msg)

    eligible_set = set(eligible)
    kept_indices = [i for i, sid in enumerate(subject_ids) if sid in eligible_set]
    kept_indices.sort(key=lambda i: int(window_ids[i]))

    elig_wids = np.asarray([int(window_ids[i]) for i in kept_indices], dtype=np.int64)
    elig_subjs = tuple(subject_ids[i] for i in kept_indices)
    elig_trials = np.asarray([int(trial_idxs[i]) for i in kept_indices], dtype=np.int64)
    class_index = {sid: idx for idx, sid in enumerate(eligible)}
    y_true = np.asarray([class_index[sid] for sid in elig_subjs], dtype=np.int64)

    max_trials = max(len(subj_trials[s]) for s in eligible)
    effective_n_folds = min(probe_n_folds, max_trials)

    pair_to_fold: dict[tuple[str, int], int] = {}
    for sid in eligible:
        sorted_t = np.asarray(sorted(subj_trials[sid]), dtype=np.int64)
        seed_material = f"{seed}:{protocol}:{sid}".encode()
        sub_seed = int.from_bytes(hashlib.sha256(seed_material).digest()[:8], "little")
        rng = np.random.default_rng(sub_seed)
        permuted = rng.permutation(sorted_t)
        offset = int(rng.integers(0, effective_n_folds))
        for rank, tidx_val in enumerate(permuted.tolist()):
            pair_to_fold[(sid, int(tidx_val))] = (rank + offset) % effective_n_folds

    window_folds = np.asarray(
        [
            pair_to_fold[(sid, int(tidx))]
            for sid, tidx in zip(elig_subjs, elig_trials.tolist(), strict=True)
        ],
        dtype=np.int64,
    )

    for fold_k in range(effective_n_folds):
        test_mask = window_folds == fold_k
        train_mask = ~test_mask
        if int(test_mask.sum()) < 1:
            msg = f"Protocol {protocol!r} fold {fold_k} has zero probe-test windows"
            raise EvaluationError(msg)
        test_pairs = {
            (elig_subjs[i], int(elig_trials[i])) for i in np.flatnonzero(test_mask).tolist()
        }
        train_pairs = {
            (elig_subjs[i], int(elig_trials[i])) for i in np.flatnonzero(train_mask).tolist()
        }
        if not test_pairs.isdisjoint(train_pairs):
            msg = f"Trial leakage detected in protocol {protocol!r} fold {fold_k}"
            raise EvaluationError(msg)
        missing_train = eligible_set - {sid for sid, _ in train_pairs}
        if missing_train:
            msg = (
                f"Protocol {protocol!r} fold {fold_k} missing training trials for "
                f"subjects {sorted(missing_train)}"
            )
            raise EvaluationError(msg)

    trials_per_subject = {s: len(subj_trials[s]) for s in eligible}
    win_counts = Counter(elig_subjs)
    windows_per_subject = {s: int(win_counts[s]) for s in eligible}

    return TrialDisjointFoldPlan(
        protocol=protocol,
        window_ids=elig_wids,
        subject_ids=elig_subjs,
        trial_idxs=elig_trials,
        y_true=y_true,
        window_folds=window_folds,
        eligible_subjects=eligible,
        skipped_low_trial_subjects=skipped,
        trials_per_subject=trials_per_subject,
        windows_per_subject=windows_per_subject,
        n_trials=sum(trials_per_subject.values()),
        effective_n_folds=effective_n_folds,
    )


def _extract_embedding_matrix(
    table: pa.Table,
    *,
    prefix: str,
    dim: int,
    label: str,
    manifest_subjects: dict[int, str] | None = None,
    manifest_trials: dict[int, int] | None = None,
    manifest_wids: set[int] | None = None,
) -> dict[int, NDArray[np.float64]]:
    feat_cols = [f"{prefix}{i}" for i in range(dim)]
    required = ["window_id", "subject_id", *feat_cols]
    missing = [col for col in required if col not in table.column_names]
    if missing:
        msg = f"{label} missing required columns: {missing[:8]}"
        raise EvaluationError(msg)
    for col in required:
        if table.column(col).null_count > 0:
            msg = f"{label} contains nulls in column {col!r}"
            raise EvaluationError(msg)
    assert_arrow_int_column(table, "window_id", label=label)
    assert_arrow_string_column(table, "subject_id", label=label)
    for col in feat_cols:
        assert_arrow_float_column(table, col, label=label)

    wids = table.column("window_id").cast(pa.int64()).to_numpy(zero_copy_only=False)
    if len(set(wids.tolist())) != len(wids):
        msg = f"{label} contains duplicate window_id values"
        raise EvaluationError(msg)

    if manifest_wids is not None and set(wids.tolist()) != manifest_wids:
        msg = f"{label} window_id coverage mismatch against manifest.parquet"
        raise EvaluationError(msg)

    if manifest_subjects is not None:
        subjs = table.column("subject_id").to_pylist()
        for wid_val, sid_val in zip(wids.tolist(), subjs, strict=True):
            exp_sid = manifest_subjects.get(int(wid_val))
            if exp_sid is None or exp_sid != sid_val:
                msg = (
                    f"{label} subject_id mismatch for window_id={wid_val}: "
                    f"got {sid_val!r}, manifest has {exp_sid!r}"
                )
                raise EvaluationError(msg)

    if manifest_trials is not None and "trial_idx" in table.column_names:
        assert_arrow_int_column(table, "trial_idx", label=label)
        if table.column("trial_idx").null_count > 0:
            msg = f"{label} contains nulls in column 'trial_idx'"
            raise EvaluationError(msg)
        tidxs = table.column("trial_idx").cast(pa.int64()).to_numpy(zero_copy_only=False)
        for wid_val, tidx_val in zip(wids.tolist(), tidxs.tolist(), strict=True):
            exp_tidx = manifest_trials.get(int(wid_val))
            if exp_tidx is None or exp_tidx != int(tidx_val):
                msg = (
                    f"{label} trial_idx mismatch for window_id={wid_val}: "
                    f"got {tidx_val}, manifest has {exp_tidx}"
                )
                raise EvaluationError(msg)

    mat = np.column_stack(
        [table.column(col).to_numpy(zero_copy_only=False).astype(np.float64) for col in feat_cols]
    )
    if not np.all(np.isfinite(mat)):
        msg = f"{label} contains non-finite feature values (NaN/Inf)"
        raise EvaluationError(msg)
    return {int(w): mat[idx] for idx, w in enumerate(wids.tolist())}


def _validate_teacher_latents_table(
    *,
    table: pa.Table,
    mode: TeacherMode,
    latent_dim: int,
    test_pairs_by_protocol: dict[SplitProtocol, frozenset[tuple[int, int]]],
    manifest_subjects: dict[int, str],
) -> tuple[
    dict[tuple[SplitProtocol, TeacherMode, str], dict[int, NDArray[np.float64]]],
    dict[tuple[SplitProtocol, TeacherMode, str], dict[int, int]],
]:
    label = f"teacher_latents.parquet ({mode})"
    lt_cols = [f"lt_{i}" for i in range(latent_dim)]
    required = [
        "protocol",
        "fold_id",
        "checkpoint_type",
        "role",
        "window_id",
        "subject_id",
        *lt_cols,
    ]
    missing = [col for col in required if col not in table.column_names]
    if missing:
        msg = f"{label} missing required columns: {missing[:8]}"
        raise EvaluationError(msg)
    for col in required:
        if table.column(col).null_count > 0:
            msg = f"{label} contains nulls in column {col!r}"
            raise EvaluationError(msg)
    for col in ("protocol", "checkpoint_type", "role", "subject_id"):
        assert_arrow_string_column(table, col, label=label)
    for col in ("fold_id", "window_id"):
        assert_arrow_int_column(table, col, label=label)
    for col in lt_cols:
        assert_arrow_float_column(table, col, label=label)

    test_only = table.filter(pc.equal(table.column("role"), "test"))
    if test_only.num_rows == 0:
        msg = f"{label} contains zero role=='test' rows"
        raise EvaluationError(msg)

    protocols = test_only.column("protocol").to_pylist()
    ckpts = test_only.column("checkpoint_type").to_pylist()
    fold_ids = test_only.column("fold_id").cast(pa.int64()).to_pylist()
    window_ids = test_only.column("window_id").cast(pa.int64()).to_pylist()
    subject_ids = test_only.column("subject_id").to_pylist()
    mat = np.column_stack(
        [test_only.column(col).to_numpy(zero_copy_only=False).astype(np.float64) for col in lt_cols]
    )
    if not np.all(np.isfinite(mat)):
        msg = f"{label} contains non-finite latent values (NaN/Inf)"
        raise EvaluationError(msg)

    features: dict[tuple[SplitProtocol, TeacherMode, str], dict[int, NDArray[np.float64]]] = {}
    folds: dict[tuple[SplitProtocol, TeacherMode, str], dict[int, int]] = {}
    pairs_seen: dict[tuple[str, str], set[tuple[int, int]]] = defaultdict(set)

    for idx, (proto, ckpt, fid, wid, sid) in enumerate(
        zip(protocols, ckpts, fold_ids, window_ids, subject_ids, strict=True)
    ):
        if proto not in EVAL_PROTOCOLS:
            msg = f"{label} contains unexpected protocol {proto!r}"
            raise EvaluationError(msg)
        if ckpt not in TEACHER_CHECKPOINTS:
            msg = f"{label} contains unexpected checkpoint_type {ckpt!r}"
            raise EvaluationError(msg)
        wid_int = int(wid)
        fid_int = int(fid)
        exp_sid = manifest_subjects.get(wid_int)
        if exp_sid is None or exp_sid != sid:
            msg = (
                f"{label} subject_id mismatch for window_id={wid_int}: "
                f"got {sid!r}, manifest has {exp_sid!r}"
            )
            raise EvaluationError(msg)
        key = (proto, mode, ckpt)
        pair_key = (proto, ckpt)
        pair = (fid_int, wid_int)
        if pair in pairs_seen[pair_key]:
            msg = f"{label} contains duplicate test pair {pair} for {proto}/{ckpt}"
            raise EvaluationError(msg)
        pairs_seen[pair_key].add(pair)
        features.setdefault(key, {})[wid_int] = mat[idx]
        folds.setdefault(key, {})[wid_int] = fid_int

    for proto in EVAL_PROTOCOLS:
        expected_pairs = test_pairs_by_protocol[proto]
        for ckpt in TEACHER_CHECKPOINTS:
            actual_pairs = pairs_seen.get((proto, ckpt), set())
            if actual_pairs != expected_pairs:
                msg = (
                    f"{label} test-pair mismatch for {proto}/{ckpt}: "
                    f"got {len(actual_pairs)} rows, expected {len(expected_pairs)}"
                )
                raise EvaluationError(msg)

    return features, folds


def _check_encoder_override(
    *,
    modality: Modality,
    actual_encoder: str,
    request: IdentityProbeRequest,
) -> None:
    expected_map: dict[Modality, EncoderName | None] = {
        "eeg": request.eeg_encoder,
        "ppg": request.ppg_encoder,
        "eda": request.eda_encoder,
    }
    expected = expected_map[modality]
    if expected is not None and actual_encoder != expected:
        msg = (
            f"Encoder assertion failed for modality {modality!r}: "
            f"teacher_audit uses {actual_encoder!r}, expected {expected!r}"
        )
        raise EvaluationError(msg)


def _load_manifest_for_probe(
    *,
    manifest_path: Path,
    dataset_cfg: DatasetConfig,
    is_synthetic: bool,
    strict_full: bool,
) -> _ManifestProbeData:
    manifest_table, manifest_sha = read_bounded_eval_parquet_and_sha256(
        manifest_path,
        max_bytes=dataset_cfg.max_manifest_bytes,
        label="manifest.parquet",
        columns=EVAL_MANIFEST_COLUMNS,
    )
    probe_cols = manifest_table.select(["window_id", "subject_id", "trial_idx"])
    for col in ("window_id", "trial_idx"):
        assert_arrow_int_column(probe_cols, col, label="manifest.parquet")
        if probe_cols.column(col).null_count > 0:
            msg = f"manifest.parquet contains null values in column {col!r}"
            raise EvaluationError(msg)
    assert_arrow_string_column(probe_cols, "subject_id", label="manifest.parquet")
    if probe_cols.column("subject_id").null_count > 0:
        msg = "manifest.parquet contains null values in column 'subject_id'"
        raise EvaluationError(msg)

    wids_list = [int(w) for w in probe_cols.column("window_id").cast(pa.int64()).to_pylist()]
    subjs_list = [str(s) for s in probe_cols.column("subject_id").to_pylist()]
    trials_list = [int(t) for t in probe_cols.column("trial_idx").cast(pa.int64()).to_pylist()]
    if len(set(wids_list)) != len(wids_list):
        msg = "manifest.parquet contains duplicate window_id values"
        raise EvaluationError(msg)
    for sid in set(subjs_list):
        if not _SAFE_ID_RE.fullmatch(sid):
            msg = f"Invalid manifest subject_id {sid!r}: must match {SAFE_IDENTIFIER_PATTERN}"
            raise EvaluationError(msg)

    n_subjects = len(set(subjs_list))
    n_windows = len(wids_list)
    _validate_manifest_counts(
        n_subjects=n_subjects,
        n_windows=n_windows,
        dataset_cfg=dataset_cfg,
        is_synthetic=is_synthetic,
        strict_full=strict_full,
    )
    return _ManifestProbeData(
        table_for_splits=manifest_table,
        manifest_sha256=manifest_sha,
        n_subjects=n_subjects,
        n_windows=n_windows,
        subjects_by_wid=dict(zip(wids_list, subjs_list, strict=True)),
        trials_by_wid=dict(zip(wids_list, trials_list, strict=True)),
        wid_set=set(wids_list),
    )


def _load_teacher_modes(
    *,
    request: IdentityProbeRequest,
    evaluated_modes: tuple[TeacherMode, ...],
    teacher_root: Path,
    eval_cfg: EvalConfig,
    manifest: _ManifestProbeData,
    split_sha_by_proto: dict[SplitProtocol, str],
    test_pairs_by_proto: dict[SplitProtocol, frozenset[tuple[int, int]]],
) -> tuple[
    Literal["torch", "mock"],
    dict[Modality, UpstreamTransferModalityProvenance],
    dict[TeacherMode, str],
    dict[TeacherMode, str],
    dict[tuple[SplitProtocol, TeacherMode, str], dict[int, NDArray[np.float64]]],
    dict[tuple[SplitProtocol, TeacherMode, str], dict[int, int]],
]:
    teacher_audit_shas: dict[TeacherMode, str] = {}
    teacher_latents_shas: dict[TeacherMode, str] = {}
    shared_mod_prov: dict[Modality, UpstreamTransferModalityProvenance] = {}
    latent_features: dict[
        tuple[SplitProtocol, TeacherMode, str], dict[int, NDArray[np.float64]]
    ] = {}
    latent_fold_ids: dict[tuple[SplitProtocol, TeacherMode, str], dict[int, int]] = {}
    trainer_seen: Literal["torch", "mock"] | None = None

    for mode in evaluated_modes:
        t_dir = teacher_root / mode
        check_not_symlink_dir(t_dir, label=f"teacher dir ({mode})")
        audit_path = t_dir / TEACHER_AUDIT_FILENAME
        check_regular_bounded_file(
            audit_path,
            max_bytes=eval_cfg.max_audit_json_bytes,
            label=f"teacher_audit.json ({mode})",
        )
        try:
            t_audit = read_bounded_json(
                audit_path,
                UpstreamLatentTeacherProvenance,
                max_bytes=eval_cfg.max_audit_json_bytes,
            )
        except ComputeError as exc:
            msg = f"Invalid teacher_audit.json ({mode}): {exc}"
            raise EvaluationError(msg) from exc

        exp_model = TEACHER_MODE_TO_MODEL_NAME[mode]
        exp_mods = _MODE_EXPECTED_MODALITIES[mode]
        if not t_audit.passed:
            msg = f"Upstream teacher({mode}) has passed=False"
            raise EvaluationError(msg)
        if (
            t_audit.dataset != request.dataset
            or t_audit.mode != mode
            or t_audit.model_name != exp_model
        ):
            msg = (
                f"Teacher({mode}) identity mismatch: "
                f"({t_audit.dataset!r}, {t_audit.mode!r}, {t_audit.model_name!r})"
            )
            raise EvaluationError(msg)
        if set(t_audit.modalities) != set(exp_mods) or len(t_audit.modalities) != len(exp_mods):
            msg = (
                f"Teacher({mode}) unexpected modalities {t_audit.modalities!r}; "
                f"expected {exp_mods!r}"
            )
            raise EvaluationError(msg)
        if set(t_audit.modality_provenance.keys()) != set(exp_mods):
            msg = (
                f"Teacher({mode}) modality_provenance keys "
                f"{sorted(t_audit.modality_provenance.keys())!r} != {list(exp_mods)!r}"
            )
            raise EvaluationError(msg)
        if t_audit.is_synthetic != request.synthetic:
            msg = (
                f"Teacher({mode}) is_synthetic mismatch: "
                f"{t_audit.is_synthetic!r} != {request.synthetic!r}"
            )
            raise EvaluationError(msg)
        if t_audit.n_subjects != manifest.n_subjects or t_audit.n_windows != manifest.n_windows:
            msg = (
                f"Teacher({mode}) manifest count mismatch: "
                f"({t_audit.n_subjects}, {t_audit.n_windows}) != "
                f"({manifest.n_subjects}, {manifest.n_windows})"
            )
            raise EvaluationError(msg)
        if t_audit.manifest_sha256 != manifest.manifest_sha256:
            msg = f"Teacher({mode}) manifest_sha256 drift detected"
            raise EvaluationError(msg)
        if t_audit.split_sha256_by_protocol != split_sha_by_proto:
            msg = f"Teacher({mode}) split_sha256_by_protocol drift detected"
            raise EvaluationError(msg)
        if request.expected_trainer is not None and t_audit.trainer != request.expected_trainer:
            msg = (
                f"Teacher({mode}) trainer mismatch: "
                f"{t_audit.trainer!r} != expected {request.expected_trainer!r}"
            )
            raise EvaluationError(msg)
        if trainer_seen is None:
            trainer_seen = t_audit.trainer
        elif t_audit.trainer != trainer_seen:
            msg = (
                f"Trainer mismatch across modes: {mode} uses {t_audit.trainer!r}, "
                f"expected {trainer_seen!r}"
            )
            raise EvaluationError(msg)

        for mod in t_audit.modalities:
            prov = t_audit.modality_provenance[mod]
            _check_encoder_override(modality=mod, actual_encoder=prov.encoder_name, request=request)
            prev = shared_mod_prov.get(mod)
            if prev is None:
                shared_mod_prov[mod] = prov
            else:
                for field_name in (
                    "encoder_name",
                    "embedding_dim",
                    "encoder_config_hash",
                    "input_parquet_sha256",
                    "fold_stats_sha256",
                    "norm_audit_config_hash",
                ):
                    if getattr(prev, field_name) != getattr(prov, field_name):
                        msg = (
                            f"Controlled ablation mismatch on modality {mod!r} "
                            f"field {field_name!r} in teacher({mode})"
                        )
                        raise EvaluationError(msg)

        t_audit_sha = compute_file_sha256(audit_path)
        lat_table, lat_sha = read_bounded_eval_parquet_and_sha256(
            t_dir / _TEACHER_LATENTS_FILENAME,
            max_bytes=eval_cfg.max_parquet_bytes,
            label=f"teacher_latents.parquet ({mode})",
        )
        if lat_sha != t_audit.latents_sha256:
            msg = f"Teacher({mode}) latents_sha256 drift against live teacher_latents.parquet"
            raise EvaluationError(msg)

        mode_feats, mode_folds = _validate_teacher_latents_table(
            table=lat_table,
            mode=mode,
            latent_dim=t_audit.latent_dim,
            test_pairs_by_protocol=test_pairs_by_proto,
            manifest_subjects=manifest.subjects_by_wid,
        )
        latent_features.update(mode_feats)
        latent_fold_ids.update(mode_folds)
        teacher_audit_shas[mode] = t_audit_sha
        teacher_latents_shas[mode] = lat_sha

    if trainer_seen is None or not shared_mod_prov:
        msg = "No active Teacher modes or modalities resolved"
        raise EvaluationError(msg)
    return (
        trainer_seen,
        shared_mod_prov,
        teacher_audit_shas,
        teacher_latents_shas,
        latent_features,
        latent_fold_ids,
    )


def _load_modality_embeddings(
    *,
    request: IdentityProbeRequest,
    paths: IdentityProbePaths,
    eval_cfg: EvalConfig,
    manifest: _ManifestProbeData,
    split_sha_by_proto: dict[SplitProtocol, str],
    shared_mod_prov: dict[Modality, UpstreamTransferModalityProvenance],
) -> tuple[
    dict[Modality, IdentityProbeModalityProvenance],
    dict[Modality, dict[int, NDArray[np.float64]]],
    dict[Modality, dict[int, NDArray[np.float64]]],
]:
    active_mods = [m for m in MODALITY_ORDER if m in shared_mod_prov]
    mod_provenance: dict[Modality, IdentityProbeModalityProvenance] = {}
    raw_features_by_mod: dict[Modality, dict[int, NDArray[np.float64]]] = {}
    centered_features_by_mod: dict[Modality, dict[int, NDArray[np.float64]]] = {}

    for mod in active_mods:
        t_prov = shared_mod_prov[mod]
        enc = t_prov.encoder_name
        emb_dir = paths.embeddings_root / mod / enc
        norm_dir = paths.normalized_root / mod / enc
        check_not_symlink_dir(emb_dir, label=f"embeddings dir ({mod}/{enc})")
        check_not_symlink_dir(norm_dir, label=f"normalized dir ({mod}/{enc})")

        emb_audit_path = emb_dir / _EMBEDDING_AUDIT_FILENAME
        norm_audit_path = norm_dir / _NORM_AUDIT_FILENAME
        check_regular_bounded_file(
            emb_audit_path,
            max_bytes=eval_cfg.max_audit_json_bytes,
            label=f"embedding_audit.json ({mod}/{enc})",
        )
        check_regular_bounded_file(
            norm_audit_path,
            max_bytes=eval_cfg.max_audit_json_bytes,
            label=f"normalization_audit.json ({mod}/{enc})",
        )
        try:
            emb_audit = read_bounded_json(
                emb_audit_path,
                UpstreamEmbeddingProvenance,
                max_bytes=eval_cfg.max_audit_json_bytes,
            )
            norm_audit = read_bounded_json(
                norm_audit_path,
                UpstreamProbeNormProvenance,
                max_bytes=eval_cfg.max_audit_json_bytes,
            )
        except ComputeError as exc:
            msg = f"Invalid upstream audit JSON for {mod}/{enc}: {exc}"
            raise EvaluationError(msg) from exc

        for label, audit_obj in (("embedding", emb_audit), ("normalization", norm_audit)):
            if not audit_obj.passed:
                msg = f"Upstream {label} audit ({mod}/{enc}) has passed=False"
                raise EvaluationError(msg)
            if (
                audit_obj.dataset != request.dataset
                or audit_obj.modality != mod
                or audit_obj.encoder_name != enc
                or audit_obj.is_synthetic != request.synthetic
                or audit_obj.manifest_sha256 != manifest.manifest_sha256
                or audit_obj.encoder_config_hash != t_prov.encoder_config_hash
                or audit_obj.embedding_dim != t_prov.embedding_dim
            ):
                msg = f"Upstream {label} provenance mismatch for {mod}/{enc}"
                raise EvaluationError(msg)
        if norm_audit.config_hash != t_prov.norm_audit_config_hash:
            msg = f"normalization_audit config_hash drift for {mod}/{enc}"
            raise EvaluationError(msg)
        if norm_audit.split_sha256_by_protocol != split_sha_by_proto:
            msg = f"normalization_audit split_sha256_by_protocol drift for {mod}/{enc}"
            raise EvaluationError(msg)
        if norm_audit.centered_artifacts_emitted != norm_audit.apply_subject_baseline_centering:
            msg = (
                f"normalization_audit centered_artifacts_emitted "
                f"({norm_audit.centered_artifacts_emitted}) != apply_subject_baseline_centering "
                f"({norm_audit.apply_subject_baseline_centering}) for {mod}/{enc}"
            )
            raise EvaluationError(msg)

        emb_audit_sha = compute_file_sha256(emb_audit_path)
        norm_audit_sha = compute_file_sha256(norm_audit_path)

        raw_table, raw_sha = read_bounded_eval_parquet_and_sha256(
            emb_dir / _WINDOW_EMBEDDINGS_FILENAME,
            max_bytes=eval_cfg.max_parquet_bytes,
            label=f"raw window_embeddings.parquet ({mod}/{enc})",
        )
        if raw_sha != norm_audit.window_embeddings_sha256:
            msg = f"Raw window_embeddings SHA-256 mismatch vs normalization_audit ({mod}/{enc})"
            raise EvaluationError(msg)
        raw_features_by_mod[mod] = _extract_embedding_matrix(
            raw_table,
            prefix="emb_",
            dim=t_prov.embedding_dim,
            label=f"raw window_embeddings.parquet ({mod}/{enc})",
            manifest_subjects=manifest.subjects_by_wid,
            manifest_trials=manifest.trials_by_wid,
            manifest_wids=manifest.wid_set,
        )

        centered_sha: str | None = None
        if norm_audit.centered_artifacts_emitted:
            centered_table, centered_sha_val = read_bounded_eval_parquet_and_sha256(
                norm_dir / _CENTERED_EMBEDDINGS_FILENAME,
                max_bytes=eval_cfg.max_parquet_bytes,
                label=f"window_embeddings_centered.parquet ({mod}/{enc})",
            )
            if centered_sha_val != t_prov.input_parquet_sha256:
                msg = f"Centered window_embeddings SHA-256 drift vs teacher_audit ({mod}/{enc})"
                raise EvaluationError(msg)
            centered_features_by_mod[mod] = _extract_embedding_matrix(
                centered_table,
                prefix="emb_",
                dim=t_prov.embedding_dim,
                label=f"window_embeddings_centered.parquet ({mod}/{enc})",
                manifest_subjects=manifest.subjects_by_wid,
                manifest_trials=manifest.trials_by_wid,
                manifest_wids=manifest.wid_set,
            )
            centered_sha = centered_sha_val
        elif raw_sha != t_prov.input_parquet_sha256:
            msg = f"Raw window_embeddings SHA-256 drift vs teacher_audit ({mod}/{enc})"
            raise EvaluationError(msg)

        mod_provenance[mod] = IdentityProbeModalityProvenance(
            modality=mod,
            encoder_name=enc,
            embedding_dim=t_prov.embedding_dim,
            encoder_config_hash=t_prov.encoder_config_hash,
            raw_window_embeddings_sha256=raw_sha,
            embedding_audit_sha256=emb_audit_sha,
            centered_artifacts_emitted=norm_audit.centered_artifacts_emitted,
            centered_window_embeddings_sha256=centered_sha,
            normalization_audit_sha256=norm_audit_sha,
        )

    if "eeg" not in raw_features_by_mod:
        msg = "Active modalities must include 'eeg' to compute suppression_vs_raw_eeg"
        raise EvaluationError(msg)
    return mod_provenance, raw_features_by_mod, centered_features_by_mod


def load_identity_probe_inputs(request: IdentityProbeRequest) -> LoadedIdentityProbeInputs:
    """Validate and load manifest, splits, teacher latents, and raw/centered embeddings."""
    cfg = request.config
    if (
        cfg.dataset is None
        or cfg.splits is None
        or cfg.embeddings is None
        or cfg.normalization is None
        or cfg.teacher is None
        or cfg.eval is None
    ):
        msg = (
            "SamavConfig requires dataset, splits, embeddings, normalization, "
            "teacher, and eval sections"
        )
        raise EvaluationError(msg)
    ds_cfg = cfg.dataset
    splits_cfg = cfg.splits
    eval_cfg = cfg.eval
    if ds_cfg.name != request.dataset:
        msg = f"Loaded dataset config {ds_cfg.name!r} does not match {request.dataset!r}"
        raise EvaluationError(msg)

    evaluated_modes = resolve_identity_probe_modes(dataset_cfg=ds_cfg, modes=request.modes)
    gating_modes = _resolve_gating_modes(evaluated_modes)
    paths = resolve_identity_probe_paths(
        config=cfg,
        dataset=request.dataset,
        synthetic=request.synthetic,
        data_dir=request.data_dir,
        probe_dir=request.probe_dir,
    )
    for label, directory in (
        ("processed_dir", paths.processed_dir),
        ("splits_dir", paths.splits_dir),
        ("embeddings_root", paths.embeddings_root),
        ("normalized_root", paths.normalized_root),
        ("teacher_root", paths.teacher_root),
    ):
        check_not_symlink_dir(directory, label=label)
    check_probe_dir_hierarchy(paths.probe_dir)

    manifest = _load_manifest_for_probe(
        manifest_path=paths.manifest_path,
        dataset_cfg=ds_cfg,
        is_synthetic=request.synthetic,
        strict_full=request.strict_full,
    )
    split_sha_by_proto, test_pairs_by_proto = _load_and_verify_splits(
        splits_dir=paths.splits_dir,
        manifest_table=manifest.table_for_splits,
        splits_cfg=splits_cfg,
    )

    warnings: list[str] = []
    fold_plans: dict[SplitProtocol, TrialDisjointFoldPlan] = {}
    for proto in EVAL_PROTOCOLS:
        test_wids = sorted({wid for _, wid in test_pairs_by_proto[proto]})
        unknown = [wid for wid in test_wids if wid not in manifest.wid_set]
        if unknown:
            msg = f"Split {proto!r} references unknown manifest window_ids (e.g., {unknown[0]})"
            raise EvaluationError(msg)
        plan = build_trial_disjoint_folds(
            window_ids=np.asarray(test_wids, dtype=np.int64),
            subject_ids=tuple(manifest.subjects_by_wid[wid] for wid in test_wids),
            trial_idxs=np.asarray(
                [manifest.trials_by_wid[wid] for wid in test_wids], dtype=np.int64
            ),
            protocol=proto,
            probe_n_folds=eval_cfg.probe_n_folds,
            seed=cfg.seed,
        )
        if plan.skipped_low_trial_subjects:
            warnings.append(
                f"Protocol {proto}: skipped {len(plan.skipped_low_trial_subjects)} "
                f"subject(s) with < 2 test trials: {', '.join(plan.skipped_low_trial_subjects)}"
            )
        fold_plans[proto] = plan

    (
        trainer_seen,
        shared_mod_prov,
        teacher_audit_shas,
        teacher_latents_shas,
        latent_features,
        latent_fold_ids,
    ) = _load_teacher_modes(
        request=request,
        evaluated_modes=evaluated_modes,
        teacher_root=paths.teacher_root,
        eval_cfg=eval_cfg,
        manifest=manifest,
        split_sha_by_proto=split_sha_by_proto,
        test_pairs_by_proto=test_pairs_by_proto,
    )
    mod_provenance, raw_features_by_mod, centered_features_by_mod = _load_modality_embeddings(
        request=request,
        paths=paths,
        eval_cfg=eval_cfg,
        manifest=manifest,
        split_sha_by_proto=split_sha_by_proto,
        shared_mod_prov=shared_mod_prov,
    )

    return LoadedIdentityProbeInputs(
        dataset=request.dataset,
        is_synthetic=request.synthetic,
        evaluated_modes=evaluated_modes,
        gating_modes=gating_modes,
        trainer=trainer_seen,
        paths=paths,
        manifest_sha256=manifest.manifest_sha256,
        split_sha256_by_protocol=split_sha_by_proto,
        teacher_audit_sha256_by_mode=teacher_audit_shas,
        teacher_latents_sha256_by_mode=teacher_latents_shas,
        modality_provenance=mod_provenance,
        fold_plans_by_protocol=fold_plans,
        raw_features_by_mod=raw_features_by_mod,
        centered_features_by_mod=centered_features_by_mod,
        latent_features=latent_features,
        latent_fold_ids=latent_fold_ids,
        warnings=tuple(warnings),
    )


def write_probe_metrics_parquet(rows: Sequence[IdentityProbeMetricRow], path: Path) -> int:
    """Write canonically sorted probe metrics rows to Zstd-compressed Parquet."""
    ordered = sorted(
        rows,
        key=lambda r: (r.protocol, PROBE_STAGE_ORDER[r.stage], r.representation, r.checkpoint_type),
    )
    records = [r.model_dump(mode="python") for r in ordered]
    table = pa.Table.from_pylist(records, schema=PROBE_METRICS_ARROW_SCHEMA)
    pq.write_table(table, path, compression="zstd")
    return len(ordered)


def write_per_subject_recall_parquet(rows: Sequence[PerSubjectRecallRow], path: Path) -> int:
    """Write canonically sorted per-subject recall rows to Zstd-compressed Parquet."""
    ordered = sorted(
        rows,
        key=lambda r: (
            r.protocol,
            PROBE_STAGE_ORDER[r.stage],
            r.representation,
            r.checkpoint_type,
            r.subject_id,
        ),
    )
    records = [r.model_dump(mode="python") for r in ordered]
    table = pa.Table.from_pylist(records, schema=PER_SUBJECT_RECALL_ARROW_SCHEMA)
    pq.write_table(table, path, compression="zstd")
    return len(ordered)
