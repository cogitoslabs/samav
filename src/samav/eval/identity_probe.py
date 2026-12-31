"""Pure-NumPy trial-disjoint L2-Ridge subject-identity linear probe audit (P1-S16).

Layer isolation: zero imports from torch, safetensors, scipy, sklearn, pandas, or samav.teacher.
"""

import contextlib
import hashlib
import json
import logging
import os
import re
import shutil
import time
import uuid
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
from pydantic import ValidationError

from samav.compute.runtime import atomic_write_json, read_bounded_json, utc_now_iso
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
    TrackingConfig,
)
from samav.data.schemas import DvcStatus
from samav.data.verifier import check_dvc_status
from samav.errors import ComputeError, EvaluationError, SamavError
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
    validate_arrow_schema_strict,
)
from samav.eval.schemas import (
    EVAL_PROTOCOLS,
    IDENTITY_PROBE_AUDIT_FILENAME,
    IDENTITY_PROBE_EXPECTED_FILES,
    PER_SUBJECT_RECALL_FILENAME,
    PROBE_METRICS_FILENAME,
    PROBE_STAGE_ORDER,
    TEACHER_CHECKPOINTS,
    TEACHER_MODE_TO_MODEL_NAME,
    IdentityProbeAuditReport,
    IdentityProbeDryRunPlan,
    IdentityProbeMetricRow,
    IdentityProbeModalityProvenance,
    IdentityProbeSummary,
    IdentityProbeVerificationResult,
    PerSubjectRecallRow,
    UpstreamEmbeddingProvenance,
    UpstreamLatentTeacherProvenance,
    UpstreamProbeNormProvenance,
    UpstreamTransferModalityProvenance,
    identity_probe_lock_path,
)
from samav.splits.verifier import compute_file_sha256
from samav.tracking.mlflow_client import TrackedRunRequest, TrackingBackend, mlflow_run
from samav.utils.locking import pipeline_lock
from samav.utils.provenance import get_git_sha, hash_config

logger = logging.getLogger(__name__)

_SAFE_ID_RE: Final[re.Pattern[str]] = re.compile(SAFE_IDENTIFIER_PATTERN)
_MODALITY_ORDER: Final[tuple[Modality, ...]] = ("eeg", "ppg", "eda")
_EMBEDDING_AUDIT_FILENAME: Final[str] = "embedding_audit.json"
_NORM_AUDIT_FILENAME: Final[str] = "normalization_audit.json"
_WINDOW_EMBEDDINGS_FILENAME: Final[str] = "window_embeddings.parquet"
_CENTERED_EMBEDDINGS_FILENAME: Final[str] = "window_embeddings_centered.parquet"
_TEACHER_LATENTS_FILENAME: Final[str] = "teacher_latents.parquet"

_PROTO_SHORT: Final[dict[str, str]] = {"loso": "loso", "lso": "lso", "bi_disjoint": "bi_disj"}
_MODE_SHORT: Final[dict[str, str]] = {
    "eeg_only": "eeg",
    "multimodal": "mm",
    "full_multimodal": "fmm",
}
_CKPT_SHORT: Final[dict[str, str]] = {"vk": "vk", "final": "fin"}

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

__all__ = [
    "PER_SUBJECT_RECALL_ARROW_SCHEMA",
    "PROBE_METRICS_ARROW_SCHEMA",
    "IdentityProbeArtifactPaths",
    "IdentityProbePaths",
    "IdentityProbeRequest",
    "LoadedIdentityProbeInputs",
    "RidgeProbeOutput",
    "TrialDisjointFoldPlan",
    "build_trial_disjoint_folds",
    "compute_probe_config_hash",
    "evaluate_identity_probe_dir",
    "plan_identity_probe_dry_run",
    "resolve_identity_probe_modes",
    "resolve_identity_probe_paths",
    "run_identity_probe_pipeline",
    "run_ridge_linear_probe",
    "verify_identity_probe",
    "write_per_subject_recall_parquet",
    "write_probe_metrics_parquet",
]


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
class RidgeProbeOutput:
    """Out-of-fold predictions and summary metrics from one L2-Ridge linear probe."""

    y_pred: NDArray[np.int64]
    top1_acc: float
    balanced_acc: float
    chance_acc: float
    chance_ratio: float
    per_subject_n_correct: dict[str, int]
    per_subject_recall: dict[str, float]
    per_subject_top_confused: dict[str, tuple[str, int]]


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
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _check_probe_dir_hierarchy(probe_dir: Path) -> None:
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

    # Zero-leakage & fold-validity assertions (always executed).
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
        train_subjs = {sid for sid, _ in train_pairs}
        missing_train = eligible_set - train_subjs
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


def run_ridge_linear_probe(
    *,
    x: NDArray[np.float64],
    fold_plan: TrialDisjointFoldPlan,
    ridge_alpha: float,
    zscore_eps: float,
) -> RidgeProbeOutput:
    """Fit closed-form float64 L2-Ridge multi-class linear probe across trial-disjoint folds."""
    n_rows = len(fold_plan.window_ids)
    n_classes = len(fold_plan.eligible_subjects)
    if x.ndim != 2 or x.shape[0] != n_rows or x.shape[1] < 1:
        msg = f"Probe feature matrix must have shape ({n_rows}, >=1), got {x.shape}"
        raise EvaluationError(msg)
    if not np.all(np.isfinite(x)):
        msg = "Probe feature matrix contains non-finite values (NaN/Inf)"
        raise EvaluationError(msg)
    if ridge_alpha <= 0.0 or not np.isfinite(ridge_alpha):
        msg = f"ridge_alpha must be positive and finite, got {ridge_alpha}"
        raise EvaluationError(msg)
    if zscore_eps <= 0.0 or not np.isfinite(zscore_eps):
        msg = f"zscore_eps must be positive and finite, got {zscore_eps}"
        raise EvaluationError(msg)

    n_feat = x.shape[1]
    y_true = fold_plan.y_true
    y_pred = np.full(n_rows, -1, dtype=np.int64)
    diag_idx = np.arange(n_feat, dtype=np.int64)

    for fold_k in range(fold_plan.effective_n_folds):
        tr = fold_plan.window_folds != fold_k
        te = ~tr
        x_tr = x[tr]
        x_te = x[te]
        mu = x_tr.mean(axis=0)
        sd = np.maximum(x_tr.std(axis=0, ddof=0), zscore_eps)
        z_tr = (x_tr - mu) / sd
        z_te = (x_te - mu) / sd

        z_tr_aug = np.empty((z_tr.shape[0], n_feat + 1), dtype=np.float64)
        z_tr_aug[:, :n_feat] = z_tr
        z_tr_aug[:, n_feat] = 1.0

        z_te_aug = np.empty((z_te.shape[0], n_feat + 1), dtype=np.float64)
        z_te_aug[:, :n_feat] = z_te
        z_te_aug[:, n_feat] = 1.0

        y_oh = np.zeros((z_tr.shape[0], n_classes), dtype=np.float64)
        y_oh[np.arange(z_tr.shape[0]), y_true[tr]] = 1.0

        gram = z_tr_aug.T @ z_tr_aug
        gram[diag_idx, diag_idx] += ridge_alpha  # Leave intercept gram[n_feat, n_feat] unpenalized.
        rhs = z_tr_aug.T @ y_oh
        try:
            weights = np.linalg.solve(gram, rhs)
        except np.linalg.LinAlgError:
            weights, _, _, _ = np.linalg.lstsq(gram, rhs, rcond=None)

        scores = z_te_aug @ weights
        if not np.all(np.isfinite(scores)):
            msg = f"Non-finite Ridge probe scores in fold {fold_k}"
            raise EvaluationError(msg)
        y_pred[te] = np.argmax(scores, axis=1).astype(np.int64)

    if np.any(y_pred < 0):
        msg = "Ridge probe left unassigned predictions"
        raise EvaluationError(msg)

    top1_acc = float(np.mean(y_pred == y_true))
    per_subj_correct: dict[str, int] = {}
    per_subj_recall: dict[str, float] = {}
    per_subj_confused: dict[str, tuple[str, int]] = {}
    recalls: list[float] = []

    for cls_idx, sid in enumerate(fold_plan.eligible_subjects):
        mask_c = y_true == cls_idx
        n_win_c = int(mask_c.sum())
        n_corr_c = int(np.sum(y_pred[mask_c] == cls_idx))
        rec_c = float(n_corr_c) / float(n_win_c)
        per_subj_correct[sid] = n_corr_c
        per_subj_recall[sid] = rec_c
        recalls.append(rec_c)
        if n_corr_c == n_win_c:
            per_subj_confused[sid] = ("none", 0)
        else:
            wrong_preds = y_pred[mask_c & (y_pred != cls_idx)]
            counts = np.bincount(wrong_preds, minlength=n_classes)
            best_confused_cls = int(
                np.argmax(counts)
            )  # Tie-break: lowest class index (lex sorted).
            per_subj_confused[sid] = (
                fold_plan.eligible_subjects[best_confused_cls],
                int(counts[best_confused_cls]),
            )

    balanced_acc = float(np.mean(recalls))
    chance_acc = 1.0 / float(n_classes)
    chance_ratio = balanced_acc / chance_acc

    return RidgeProbeOutput(
        y_pred=y_pred,
        top1_acc=top1_acc,
        balanced_acc=balanced_acc,
        chance_acc=chance_acc,
        chance_ratio=chance_ratio,
        per_subject_n_correct=per_subj_correct,
        per_subject_recall=per_subj_recall,
        per_subject_top_confused=per_subj_confused,
    )


def _extract_embedding_matrix(
    table: pa.Table,
    *,
    prefix: str,
    dim: int,
    label: str,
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
        if proto not in EVAL_PROTOCOLS or ckpt not in TEACHER_CHECKPOINTS:
            continue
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


def _load_identity_probe_inputs(request: IdentityProbeRequest) -> LoadedIdentityProbeInputs:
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
    _check_probe_dir_hierarchy(paths.probe_dir)

    manifest_table, manifest_sha = read_bounded_eval_parquet_and_sha256(
        paths.manifest_path,
        max_bytes=eval_cfg.max_parquet_bytes,
        label="manifest.parquet",
        columns=EVAL_MANIFEST_COLUMNS,
    )
    for col in ("window_id", "trial_idx"):
        assert_arrow_int_column(manifest_table, col, label="manifest.parquet")
        if manifest_table.column(col).null_count > 0:
            msg = f"manifest.parquet contains null values in column {col!r}"
            raise EvaluationError(msg)
    assert_arrow_string_column(manifest_table, "subject_id", label="manifest.parquet")
    if manifest_table.column("subject_id").null_count > 0:
        msg = "manifest.parquet contains null values in column 'subject_id'"
        raise EvaluationError(msg)

    wids_list = [int(w) for w in manifest_table.column("window_id").cast(pa.int64()).to_pylist()]
    subjs_list = [str(s) for s in manifest_table.column("subject_id").to_pylist()]
    trials_list = [int(t) for t in manifest_table.column("trial_idx").cast(pa.int64()).to_pylist()]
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
        dataset_cfg=ds_cfg,
        is_synthetic=request.synthetic,
        strict_full=request.strict_full,
    )
    manifest_subjects = dict(zip(wids_list, subjs_list, strict=True))
    manifest_trials = dict(zip(wids_list, trials_list, strict=True))
    manifest_wid_set = set(wids_list)

    split_sha_by_proto, test_pairs_by_proto = _load_and_verify_splits(
        splits_dir=paths.splits_dir,
        manifest_table=manifest_table,
        splits_cfg=splits_cfg,
    )

    warnings: list[str] = []
    fold_plans: dict[SplitProtocol, TrialDisjointFoldPlan] = {}
    for proto in EVAL_PROTOCOLS:
        test_wids = sorted({wid for _, wid in test_pairs_by_proto[proto]})
        unknown = [wid for wid in test_wids if wid not in manifest_wid_set]
        if unknown:
            msg = f"Split {proto!r} references unknown manifest window_ids (e.g., {unknown[0]})"
            raise EvaluationError(msg)
        plan = build_trial_disjoint_folds(
            window_ids=np.asarray(test_wids, dtype=np.int64),
            subject_ids=tuple(manifest_subjects[wid] for wid in test_wids),
            trial_idxs=np.asarray([manifest_trials[wid] for wid in test_wids], dtype=np.int64),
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

    # Validate each Teacher mode's audit, latents & controlled-ablation encoder parity.
    teacher_audit_shas: dict[TeacherMode, str] = {}
    teacher_latents_shas: dict[TeacherMode, str] = {}
    shared_mod_prov: dict[Modality, UpstreamTransferModalityProvenance] = {}
    latent_features: dict[
        tuple[SplitProtocol, TeacherMode, str], dict[int, NDArray[np.float64]]
    ] = {}
    latent_fold_ids: dict[tuple[SplitProtocol, TeacherMode, str], dict[int, int]] = {}
    trainer_seen: Literal["torch", "mock"] | None = None

    for mode in evaluated_modes:
        t_dir = paths.teacher_root / mode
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
        if t_audit.is_synthetic != request.synthetic:
            msg = (
                f"Teacher({mode}) is_synthetic mismatch: "
                f"{t_audit.is_synthetic!r} != {request.synthetic!r}"
            )
            raise EvaluationError(msg)
        if t_audit.manifest_sha256 != manifest_sha:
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
            prov = t_audit.modality_provenance.get(mod)
            if prov is None:
                msg = f"Teacher({mode}) missing modality_provenance for {mod!r}"
                raise EvaluationError(msg)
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
            manifest_subjects=manifest_subjects,
        )
        latent_features.update(mode_feats)
        latent_fold_ids.update(mode_folds)
        teacher_audit_shas[mode] = t_audit_sha
        teacher_latents_shas[mode] = lat_sha

    if trainer_seen is None or not shared_mod_prov:
        msg = "No active Teacher modes or modalities resolved"
        raise EvaluationError(msg)

    # Load and cryptographically chain Stage 1 (raw) and Stage 2 (centered, if emitted) embeddings.
    active_mods = [m for m in _MODALITY_ORDER if m in shared_mod_prov]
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
                or audit_obj.manifest_sha256 != manifest_sha
                or audit_obj.encoder_config_hash != t_prov.encoder_config_hash
                or audit_obj.embedding_dim != t_prov.embedding_dim
            ):
                msg = f"Upstream {label} provenance mismatch for {mod}/{enc}"
                raise EvaluationError(msg)
        if norm_audit.config_hash != t_prov.norm_audit_config_hash:
            msg = f"normalization_audit config_hash drift for {mod}/{enc}"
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
            manifest_trials=manifest_trials,
            manifest_wids=manifest_wid_set,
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
                manifest_trials=manifest_trials,
                manifest_wids=manifest_wid_set,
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

    return LoadedIdentityProbeInputs(
        dataset=request.dataset,
        is_synthetic=request.synthetic,
        evaluated_modes=evaluated_modes,
        gating_modes=gating_modes,
        trainer=trainer_seen,
        paths=paths,
        manifest_sha256=manifest_sha,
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


def _assemble_aligned_matrix(
    *,
    feature_map: dict[int, NDArray[np.float64]],
    window_ids: NDArray[np.int64],
    label: str,
) -> NDArray[np.float64]:
    try:
        rows = [feature_map[int(w)] for w in window_ids.tolist()]
    except KeyError as exc:
        msg = f"Missing feature vector for window_id={exc} in {label}"
        raise EvaluationError(msg) from exc
    return np.vstack(rows).astype(np.float64, copy=False)


def _build_recall_rows(
    *,
    protocol: SplitProtocol,
    stage: Literal["raw", "normalized", "teacher_latent"],
    representation: str,
    checkpoint_type: Literal["none", "vk", "final"],
    fold_plan: TrialDisjointFoldPlan,
    probe_out: RidgeProbeOutput,
) -> list[PerSubjectRecallRow]:
    rows: list[PerSubjectRecallRow] = []
    for sid in fold_plan.eligible_subjects:
        confused_sid, confused_cnt = probe_out.per_subject_top_confused[sid]
        rows.append(
            PerSubjectRecallRow(
                protocol=protocol,
                stage=stage,
                representation=representation,
                checkpoint_type=checkpoint_type,
                subject_id=sid,
                n_trials=fold_plan.trials_per_subject[sid],
                n_windows=fold_plan.windows_per_subject[sid],
                n_correct=probe_out.per_subject_n_correct[sid],
                recall=probe_out.per_subject_recall[sid],
                top_confused_subject_id=confused_sid,
                top_confused_count=confused_cnt,
            )
        )
    return rows


def _compute_all_probe_rows(
    *,
    inputs: LoadedIdentityProbeInputs,
    eval_cfg: EvalConfig,
) -> tuple[
    tuple[IdentityProbeMetricRow, ...],
    tuple[PerSubjectRecallRow, ...],
    dict[SplitProtocol, int],
    dict[SplitProtocol, float],
    tuple[str, ...],
]:
    metric_rows: list[IdentityProbeMetricRow] = []
    recall_rows: list[PerSubjectRecallRow] = []
    min_folds_by_proto: dict[SplitProtocol, int] = {}
    median_folds_by_proto: dict[SplitProtocol, float] = {}
    extra_warnings: list[str] = []

    active_mods = [m for m in _MODALITY_ORDER if m in inputs.raw_features_by_mod]
    centered_mods = [m for m in _MODALITY_ORDER if m in inputs.centered_features_by_mod]

    for proto in EVAL_PROTOCOLS:
        fold_plan = inputs.fold_plans_by_protocol[proto]
        n_subj = len(fold_plan.eligible_subjects)
        n_skip = len(fold_plan.skipped_low_trial_subjects)
        n_win = len(fold_plan.window_ids)
        proto_pending: list[
            tuple[
                Literal["raw", "normalized", "teacher_latent"],
                str,
                Literal["none", "vk", "final"],
                int,
                bool,
                RidgeProbeOutput,
            ]
        ] = []

        # Stage 1: Raw foundation embeddings.
        for mod in active_mods:
            x_raw = _assemble_aligned_matrix(
                feature_map=inputs.raw_features_by_mod[mod],
                window_ids=fold_plan.window_ids,
                label=f"{proto}/raw_{mod}",
            )
            out = run_ridge_linear_probe(
                x=x_raw,
                fold_plan=fold_plan,
                ridge_alpha=eval_cfg.probe_ridge_alpha,
                zscore_eps=eval_cfg.probe_zscore_eps,
            )
            rep = f"raw_{mod}"
            proto_pending.append(("raw", rep, "none", int(x_raw.shape[1]), False, out))
            recall_rows.extend(
                _build_recall_rows(
                    protocol=proto,
                    stage="raw",
                    representation=rep,
                    checkpoint_type="none",
                    fold_plan=fold_plan,
                    probe_out=out,
                )
            )

        # Stage 2: Centered embeddings (only where centered artifacts were emitted).
        for mod in centered_mods:
            x_norm = _assemble_aligned_matrix(
                feature_map=inputs.centered_features_by_mod[mod],
                window_ids=fold_plan.window_ids,
                label=f"{proto}/norm_{mod}",
            )
            out = run_ridge_linear_probe(
                x=x_norm,
                fold_plan=fold_plan,
                ridge_alpha=eval_cfg.probe_ridge_alpha,
                zscore_eps=eval_cfg.probe_zscore_eps,
            )
            rep = f"norm_{mod}"
            proto_pending.append(("normalized", rep, "none", int(x_norm.shape[1]), False, out))
            recall_rows.extend(
                _build_recall_rows(
                    protocol=proto,
                    stage="normalized",
                    representation=rep,
                    checkpoint_type="none",
                    fold_plan=fold_plan,
                    probe_out=out,
                )
            )

        # Stage 3: Teacher shared latents (L_T) across evaluated modes & checkpoints.
        proto_min_folds: int | None = None
        proto_median_folds: float | None = None
        for mode in inputs.evaluated_modes:
            for ckpt in TEACHER_CHECKPOINTS:
                key = (proto, mode, ckpt)
                x_lat = _assemble_aligned_matrix(
                    feature_map=inputs.latent_features[key],
                    window_ids=fold_plan.window_ids,
                    label=f"{proto}/{mode}/{ckpt}",
                )
                fid_map = inputs.latent_fold_ids[key]
                subj_fids: dict[str, set[int]] = defaultdict(set)
                for wid_val, sid in zip(
                    fold_plan.window_ids.tolist(), fold_plan.subject_ids, strict=True
                ):
                    subj_fids[sid].add(fid_map[int(wid_val)])
                distinct_counts = [len(subj_fids[s]) for s in fold_plan.eligible_subjects]
                min_distinct = min(distinct_counts)
                med_distinct = float(np.median(distinct_counts))
                if proto_min_folds is None:
                    proto_min_folds = min_distinct
                    proto_median_folds = med_distinct
                has_confound = min_distinct < 2

                out = run_ridge_linear_probe(
                    x=x_lat,
                    fold_plan=fold_plan,
                    ridge_alpha=eval_cfg.probe_ridge_alpha,
                    zscore_eps=eval_cfg.probe_zscore_eps,
                )
                proto_pending.append(
                    ("teacher_latent", mode, ckpt, int(x_lat.shape[1]), has_confound, out)
                )
                recall_rows.extend(
                    _build_recall_rows(
                        protocol=proto,
                        stage="teacher_latent",
                        representation=mode,
                        checkpoint_type=ckpt,
                        fold_plan=fold_plan,
                        probe_out=out,
                    )
                )

        if proto_min_folds is None or proto_median_folds is None:
            msg = f"No Stage 3 Teacher latent rows evaluated for protocol {proto!r}"
            raise EvaluationError(msg)
        min_folds_by_proto[proto] = proto_min_folds
        median_folds_by_proto[proto] = proto_median_folds
        if proto in eval_cfg.probe_gating_protocols and proto_min_folds < 2:
            extra_warnings.append(
                f"Gating protocol {proto!r} has cross-fold checkpoint confound "
                f"(min_distinct_teacher_folds={proto_min_folds} < 2)"
            )

        raw_eeg_bal = next(
            out.balanced_acc
            for stage, rep, ckpt, _, _, out in proto_pending
            if stage == "raw" and rep == "raw_eeg" and ckpt == "none"
        )
        for stage, rep, row_ckpt, fdim, has_confound, out in proto_pending:
            supp = (
                0.0 if (stage == "raw" and rep == "raw_eeg") else (raw_eeg_bal - out.balanced_acc)
            )
            metric_rows.append(
                IdentityProbeMetricRow(
                    protocol=proto,
                    stage=stage,
                    representation=rep,
                    checkpoint_type=row_ckpt,
                    feature_dim=fdim,
                    n_subjects=n_subj,
                    n_skipped_subjects=n_skip,
                    n_trials=fold_plan.n_trials,
                    n_windows=n_win,
                    effective_n_folds=fold_plan.effective_n_folds,
                    has_cross_fold_ckpt_confound=has_confound,
                    top1_acc=out.top1_acc,
                    balanced_acc=out.balanced_acc,
                    chance_acc=out.chance_acc,
                    chance_ratio=out.chance_ratio,
                    suppression_vs_raw_eeg=supp,
                )
            )

    metric_rows.sort(
        key=lambda r: (r.protocol, PROBE_STAGE_ORDER[r.stage], r.representation, r.checkpoint_type)
    )
    recall_rows.sort(
        key=lambda r: (
            r.protocol,
            PROBE_STAGE_ORDER[r.stage],
            r.representation,
            r.checkpoint_type,
            r.subject_id,
        )
    )
    return (
        tuple(metric_rows),
        tuple(recall_rows),
        min_folds_by_proto,
        median_folds_by_proto,
        tuple(extra_warnings),
    )


def _evaluate_gating_rollup(
    *,
    metric_rows: Sequence[IdentityProbeMetricRow],
    gating_modes: tuple[TeacherMode, ...],
    eval_cfg: EvalConfig,
) -> tuple[IdentityProbeSummary, bool, bool, bool]:
    gating_mode_set = set(gating_modes)
    gating_proto_set = set(eval_cfg.probe_gating_protocols)
    gating_ckpt_set = set(eval_cfg.gating_checkpoints)
    gated = sorted(
        [
            r
            for r in metric_rows
            if r.stage == "teacher_latent"
            and r.representation in gating_mode_set
            and r.protocol in gating_proto_set
            and r.checkpoint_type in gating_ckpt_set
        ],
        key=lambda r: (r.protocol, r.representation, r.checkpoint_type),
    )
    if not gated:
        msg = (
            "No Stage 3 identity probe rows matched gating criteria "
            f"(modes={gating_modes}, protocols={eval_cfg.probe_gating_protocols}, "
            f"checkpoints={eval_cfg.gating_checkpoints})"
        )
        raise EvaluationError(msg)

    supp_passed = 0
    cap_passed = 0
    failed_supp: list[str] = []
    failed_cap: list[str] = []
    for row in gated:
        label = f"{row.protocol}/{row.representation}/{row.checkpoint_type}"
        if row.suppression_vs_raw_eeg > eval_cfg.probe_min_suppression_delta:
            supp_passed += 1
        else:
            failed_supp.append(label)
        if row.balanced_acc <= eval_cfg.probe_max_latent_balanced_acc:
            cap_passed += 1
        else:
            failed_cap.append(label)

    total = len(gated)
    bal_vals = [r.balanced_acc for r in gated]
    supp_vals = [r.suppression_vs_raw_eeg for r in gated]
    supp_ok = supp_passed == total
    cap_ok = cap_passed == total
    overall_ok = supp_ok and (not eval_cfg.probe_require_below_cap or cap_ok)

    summary = IdentityProbeSummary(
        suppression_checks_passed=supp_passed,
        suppression_checks_total=total,
        below_cap_checks_passed=cap_passed,
        below_cap_checks_total=total,
        failed_suppression_slices=tuple(failed_supp),
        failed_below_cap_slices=tuple(failed_cap),
        best_gated_balanced_acc=min(bal_vals),
        worst_gated_balanced_acc=max(bal_vals),
        best_gated_suppression_vs_raw_eeg=max(supp_vals),
        worst_gated_suppression_vs_raw_eeg=min(supp_vals),
    )
    return summary, supp_ok, cap_ok, overall_ok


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


def _check_metrics_and_recall_invariants(
    *,
    metric_rows: tuple[IdentityProbeMetricRow, ...],
    recall_rows: tuple[PerSubjectRecallRow, ...],
    report: IdentityProbeAuditReport,
    eval_cfg: EvalConfig,
    errors: list[str],
) -> None:
    expected_m_order = sorted(
        metric_rows,
        key=lambda r: (r.protocol, PROBE_STAGE_ORDER[r.stage], r.representation, r.checkpoint_type),
    )
    if list(metric_rows) != expected_m_order:
        errors.append("probe_metrics.parquet is not canonically sorted")

    expected_r_order = sorted(
        recall_rows,
        key=lambda r: (
            r.protocol,
            PROBE_STAGE_ORDER[r.stage],
            r.representation,
            r.checkpoint_type,
            r.subject_id,
        ),
    )
    if list(recall_rows) != expected_r_order:
        errors.append("per_subject_recall.parquet is not canonically sorted")

    recall_by_slice: dict[tuple[str, str, str, str], list[PerSubjectRecallRow]] = defaultdict(list)
    for r in recall_rows:
        recall_by_slice[(r.protocol, r.stage, r.representation, r.checkpoint_type)].append(r)

    raw_eeg_by_proto: dict[str, float] = {}
    for m in metric_rows:
        if m.stage == "raw" and m.representation == "raw_eeg" and m.checkpoint_type == "none":
            raw_eeg_by_proto[m.protocol] = m.balanced_acc

    atol = eval_cfg.metric_verify_atol
    for m in metric_rows:
        slice_key = (m.protocol, m.stage, m.representation, m.checkpoint_type)
        sub_rows = recall_by_slice.get(slice_key, [])
        if len(sub_rows) != m.n_subjects:
            errors.append(
                f"Per-subject recall row count mismatch for {slice_key}: "
                f"{len(sub_rows)} != {m.n_subjects}"
            )
            continue
        mean_rec = float(np.mean([r.recall for r in sub_rows]))
        if abs(m.balanced_acc - mean_rec) > atol:
            errors.append(
                f"balanced_acc mismatch vs mean recall for {slice_key}: "
                f"{m.balanced_acc} != {mean_rec}"
            )
        exp_chance = 1.0 / float(m.n_subjects)
        if abs(m.chance_acc - exp_chance) > atol:
            errors.append(f"chance_acc mismatch for {slice_key}: {m.chance_acc} != {exp_chance}")
        exp_ratio = m.balanced_acc / exp_chance
        if abs(m.chance_ratio - exp_ratio) > atol:
            errors.append(f"chance_ratio mismatch for {slice_key}: {m.chance_ratio} != {exp_ratio}")
        if m.protocol in raw_eeg_by_proto:
            exp_supp = (
                0.0
                if (m.stage == "raw" and m.representation == "raw_eeg")
                else (raw_eeg_by_proto[m.protocol] - m.balanced_acc)
            )
            if abs(m.suppression_vs_raw_eeg - exp_supp) > atol:
                errors.append(
                    f"suppression_vs_raw_eeg mismatch for {slice_key}: "
                    f"{m.suppression_vs_raw_eeg} != {exp_supp}"
                )

    try:
        summary, supp_ok, cap_ok, overall_ok = _evaluate_gating_rollup(
            metric_rows=metric_rows,
            gating_modes=report.gating_modes,
            eval_cfg=eval_cfg,
        )
    except EvaluationError as exc:
        errors.append(str(exc))
        return
    if summary != report.summary:
        errors.append("IdentityProbeSummary mismatch against recomputed gating rollup")
    if (
        supp_ok != report.suppression_vs_raw_passed
        or cap_ok != report.latent_id_below_cap_passed
        or overall_ok != report.identity_probe_overall_passed
    ):
        errors.append("Identity probe boolean verdict mismatch against recomputed rollup")


def _compare_recomputed_rows(
    *,
    actual_metrics: tuple[IdentityProbeMetricRow, ...],
    expected_metrics: tuple[IdentityProbeMetricRow, ...],
    actual_recall: tuple[PerSubjectRecallRow, ...],
    expected_recall: tuple[PerSubjectRecallRow, ...],
    atol: float,
    errors: list[str],
) -> None:
    if len(actual_metrics) != len(expected_metrics):
        errors.append(
            f"Recomputed probe_metrics row count mismatch: "
            f"{len(actual_metrics)} != {len(expected_metrics)}"
        )
    else:
        for act, exp in zip(actual_metrics, expected_metrics, strict=True):
            if (
                act.protocol != exp.protocol
                or act.stage != exp.stage
                or act.representation != exp.representation
                or act.checkpoint_type != exp.checkpoint_type
                or act.feature_dim != exp.feature_dim
                or act.n_subjects != exp.n_subjects
                or act.n_skipped_subjects != exp.n_skipped_subjects
                or act.n_trials != exp.n_trials
                or act.n_windows != exp.n_windows
                or act.effective_n_folds != exp.effective_n_folds
                or act.has_cross_fold_ckpt_confound != exp.has_cross_fold_ckpt_confound
            ):
                errors.append(
                    f"Recomputed metadata mismatch at {act.protocol}/{act.stage}/"
                    f"{act.representation}/{act.checkpoint_type}"
                )
                break
            for field_name in (
                "top1_acc",
                "balanced_acc",
                "chance_acc",
                "chance_ratio",
                "suppression_vs_raw_eeg",
            ):
                if abs(getattr(act, field_name) - getattr(exp, field_name)) > atol:
                    errors.append(
                        f"Recomputed {field_name} mismatch at {act.protocol}/"
                        f"{act.representation}/{act.checkpoint_type}"
                    )
                    break

    if len(actual_recall) != len(expected_recall):
        errors.append(
            f"Recomputed per_subject_recall row count mismatch: "
            f"{len(actual_recall)} != {len(expected_recall)}"
        )
    else:
        for act_r, exp_r in zip(actual_recall, expected_recall, strict=True):
            if (
                act_r.protocol != exp_r.protocol
                or act_r.stage != exp_r.stage
                or act_r.representation != exp_r.representation
                or act_r.checkpoint_type != exp_r.checkpoint_type
                or act_r.subject_id != exp_r.subject_id
                or act_r.n_trials != exp_r.n_trials
                or act_r.n_windows != exp_r.n_windows
                or act_r.n_correct != exp_r.n_correct
                or act_r.top_confused_subject_id != exp_r.top_confused_subject_id
                or act_r.top_confused_count != exp_r.top_confused_count
                or abs(act_r.recall - exp_r.recall) > atol
            ):
                errors.append(
                    f"Recomputed per_subject_recall mismatch at {act_r.protocol}/"
                    f"{act_r.representation}/{act_r.checkpoint_type}/{act_r.subject_id}"
                )
                break


def evaluate_identity_probe_dir(
    *,
    request: IdentityProbeRequest,
    inputs: LoadedIdentityProbeInputs | None = None,
    candidate_report: IdentityProbeAuditReport | None = None,
    artifact_paths: IdentityProbeArtifactPaths | None = None,
    run_recomputation: bool = True,
    check_dvc: bool = True,
) -> IdentityProbeVerificationResult:
    """Execute read-only 4-gate verification on staged or persisted identity-probe outputs."""
    cfg = request.config
    if cfg.eval is None or cfg.dataset is None or cfg.splits is None:
        msg = "SamavConfig requires dataset, splits, and eval sections"
        raise EvaluationError(msg)
    eval_cfg = cfg.eval
    splits_cfg = cfg.splits
    evaluated_modes = resolve_identity_probe_modes(dataset_cfg=cfg.dataset, modes=request.modes)
    paths = resolve_identity_probe_paths(
        config=cfg,
        dataset=request.dataset,
        synthetic=request.synthetic,
        data_dir=request.data_dir,
        probe_dir=request.probe_dir,
    )
    errors: list[str] = []
    warnings: list[str] = []
    dvc_status: DvcStatus = "skipped"

    is_live = artifact_paths is None
    metrics_path = (
        paths.probe_dir / PROBE_METRICS_FILENAME
        if artifact_paths is None
        else artifact_paths.metrics_path
    )
    recall_path = (
        paths.probe_dir / PER_SUBJECT_RECALL_FILENAME
        if artifact_paths is None
        else artifact_paths.recall_path
    )
    audit_path = (
        paths.probe_dir / IDENTITY_PROBE_AUDIT_FILENAME
        if artifact_paths is None
        else artifact_paths.audit_path
    )

    # Gate 1: Filesystem, symlink, orphan, and schema bounds.
    try:
        _check_probe_dir_hierarchy(paths.probe_dir)
    except EvaluationError as exc:
        return IdentityProbeVerificationResult(
            dataset=request.dataset,
            evaluated_modes=evaluated_modes,
            is_synthetic=request.synthetic,
            probe_dir=paths.probe_dir,
            passed=False,
            probe_metrics_row_count=0,
            per_subject_recall_row_count=0,
            dvc_status=dvc_status,
            errors=(str(exc),),
        )

    if is_live:
        if not paths.probe_dir.is_dir():
            return IdentityProbeVerificationResult(
                dataset=request.dataset,
                evaluated_modes=evaluated_modes,
                is_synthetic=request.synthetic,
                probe_dir=paths.probe_dir,
                passed=False,
                probe_metrics_row_count=0,
                per_subject_recall_row_count=0,
                dvc_status=dvc_status,
                errors=(f"Missing identity probe output directory: {paths.probe_dir}",),
            )
        present = {p.name for p in paths.probe_dir.iterdir()}
        missing_files = sorted(IDENTITY_PROBE_EXPECTED_FILES - present)
        extra_files = sorted(present - IDENTITY_PROBE_EXPECTED_FILES)
        if missing_files:
            errors.append(f"Missing expected artifact(s): {missing_files}")
        if extra_files:
            errors.append(f"Unexpected orphan file(s) in probe_dir: {extra_files}")

    report: IdentityProbeAuditReport | None = candidate_report
    if report is None:
        if audit_path is None:
            errors.append("Missing audit report and audit_path")
        else:
            try:
                check_regular_bounded_file(
                    audit_path,
                    max_bytes=eval_cfg.max_audit_json_bytes,
                    label=IDENTITY_PROBE_AUDIT_FILENAME,
                )
                report = read_bounded_json(
                    audit_path,
                    IdentityProbeAuditReport,
                    max_bytes=eval_cfg.max_audit_json_bytes,
                )
            except (EvaluationError, ComputeError) as exc:
                errors.append(f"Invalid {IDENTITY_PROBE_AUDIT_FILENAME}: {exc}")

    metric_rows: tuple[IdentityProbeMetricRow, ...] = ()
    recall_rows: tuple[PerSubjectRecallRow, ...] = ()
    metrics_sha = ""
    recall_sha = ""
    try:
        m_table, metrics_sha = read_bounded_eval_parquet_and_sha256(
            metrics_path,
            max_bytes=eval_cfg.max_parquet_bytes,
            label=PROBE_METRICS_FILENAME,
        )
        validate_arrow_schema_strict(
            m_table, PROBE_METRICS_ARROW_SCHEMA, label=PROBE_METRICS_FILENAME
        )
        metric_rows = tuple(IdentityProbeMetricRow.model_validate(r) for r in m_table.to_pylist())
    except (EvaluationError, ValidationError, ValueError, pa.ArrowException, OSError) as exc:
        errors.append(f"Invalid {PROBE_METRICS_FILENAME}: {exc}")

    try:
        r_table, recall_sha = read_bounded_eval_parquet_and_sha256(
            recall_path,
            max_bytes=eval_cfg.max_parquet_bytes,
            label=PER_SUBJECT_RECALL_FILENAME,
        )
        validate_arrow_schema_strict(
            r_table, PER_SUBJECT_RECALL_ARROW_SCHEMA, label=PER_SUBJECT_RECALL_FILENAME
        )
        recall_rows = tuple(PerSubjectRecallRow.model_validate(r) for r in r_table.to_pylist())
    except (EvaluationError, ValidationError, ValueError, pa.ArrowException, OSError) as exc:
        errors.append(f"Invalid {PER_SUBJECT_RECALL_FILENAME}: {exc}")

    # Gate 2: Cryptographic provenance parity.
    resolved_inputs = inputs
    if resolved_inputs is None and not errors:
        try:
            resolved_inputs = _load_identity_probe_inputs(request)
        except EvaluationError as exc:
            errors.append(str(exc))

    if report is not None and not errors and resolved_inputs is not None:
        if is_live and not report.passed:
            errors.append(f"{IDENTITY_PROBE_AUDIT_FILENAME} records passed=False")
        if metrics_sha != report.probe_metrics_sha256:
            errors.append("probe_metrics.parquet SHA-256 mismatch against audit report")
        if recall_sha != report.per_subject_recall_sha256:
            errors.append("per_subject_recall.parquet SHA-256 mismatch against audit report")
        if len(metric_rows) != report.probe_metrics_row_count:
            errors.append("probe_metrics_row_count mismatch against audit report")
        if len(recall_rows) != report.per_subject_recall_row_count:
            errors.append("per_subject_recall_row_count mismatch against audit report")

        exp_cfg_hash = compute_probe_config_hash(
            eval_cfg=eval_cfg,
            seed=cfg.seed,
            dataset=resolved_inputs.dataset,
            evaluated_modes=resolved_inputs.evaluated_modes,
        )
        if report.probe_config_hash != exp_cfg_hash:
            errors.append("probe_config_hash mismatch against current config/seed/modes")
        if report.dataset != resolved_inputs.dataset:
            errors.append("Audit dataset mismatch")
        if report.is_synthetic != resolved_inputs.is_synthetic:
            errors.append("Audit is_synthetic mismatch")
        if report.evaluated_modes != resolved_inputs.evaluated_modes:
            errors.append("Audit evaluated_modes mismatch")
        if report.gating_modes != resolved_inputs.gating_modes:
            errors.append("Audit gating_modes mismatch")
        if report.manifest_sha256 != resolved_inputs.manifest_sha256:
            errors.append("Audit manifest_sha256 drift detected")
        if report.split_sha256_by_protocol != resolved_inputs.split_sha256_by_protocol:
            errors.append("Audit split_sha256_by_protocol drift detected")
        if report.teacher_audit_sha256_by_mode != resolved_inputs.teacher_audit_sha256_by_mode:
            errors.append("Audit teacher_audit_sha256_by_mode drift detected")
        if report.teacher_latents_sha256_by_mode != resolved_inputs.teacher_latents_sha256_by_mode:
            errors.append("Audit teacher_latents_sha256_by_mode drift detected")
        if report.modality_provenance != resolved_inputs.modality_provenance:
            errors.append("Audit modality_provenance drift detected")

        # Gate 3: Metric & sorting invariants.
        _check_metrics_and_recall_invariants(
            metric_rows=metric_rows,
            recall_rows=recall_rows,
            report=report,
            eval_cfg=eval_cfg,
            errors=errors,
        )

        # Gate 4: Exact seeded recomputation parity.
        if run_recomputation and not errors:
            try:
                exp_metrics, exp_recall, exp_min_f, exp_med_f, _ = _compute_all_probe_rows(
                    inputs=resolved_inputs,
                    eval_cfg=eval_cfg,
                )
                _compare_recomputed_rows(
                    actual_metrics=metric_rows,
                    expected_metrics=exp_metrics,
                    actual_recall=recall_rows,
                    expected_recall=exp_recall,
                    atol=eval_cfg.metric_verify_atol,
                    errors=errors,
                )
                if exp_min_f != report.min_distinct_teacher_folds_by_protocol:
                    errors.append("min_distinct_teacher_folds_by_protocol mismatch")
                if exp_med_f != report.median_distinct_teacher_folds_by_protocol:
                    errors.append("median_distinct_teacher_folds_by_protocol mismatch")
            except EvaluationError as exc:
                errors.append(f"Recomputation failed: {exc}")

    if check_dvc and not request.synthetic and is_live and paths.probe_dir.is_dir():
        dvc_status, dvc_warn = check_dvc_status(
            paths.probe_dir, timeout_seconds=splits_cfg.dvc_status_timeout_seconds
        )
        if dvc_warn:
            warnings.append(dvc_warn)

    return IdentityProbeVerificationResult(
        dataset=request.dataset,
        evaluated_modes=evaluated_modes,
        is_synthetic=request.synthetic,
        probe_dir=paths.probe_dir,
        passed=(len(errors) == 0),
        probe_metrics_row_count=len(metric_rows),
        per_subject_recall_row_count=len(recall_rows),
        identity_probe_overall_passed=(
            report.identity_probe_overall_passed if report is not None else None
        ),
        dvc_status=dvc_status,
        audit_report=report,
        errors=tuple(errors),
        warnings=tuple(warnings),
    )


def plan_identity_probe_dry_run(request: IdentityProbeRequest) -> IdentityProbeDryRunPlan:
    """Validate upstream artifacts and return a side-effect-free identity-probe dry-run plan."""
    cfg = request.config
    if cfg.eval is None:
        msg = "SamavConfig requires eval section"
        raise EvaluationError(msg)
    eval_cfg = cfg.eval
    inputs = _load_identity_probe_inputs(request)
    n_stage1 = len(inputs.raw_features_by_mod)
    n_stage2 = len(inputs.centered_features_by_mod)
    n_stage3 = len(inputs.evaluated_modes) * len(TEACHER_CHECKPOINTS)
    slices_per_proto = n_stage1 + n_stage2 + n_stage3
    expected_metrics_rows = len(EVAL_PROTOCOLS) * slices_per_proto
    expected_recall_rows = sum(
        slices_per_proto * len(inputs.fold_plans_by_protocol[p].eligible_subjects)
        for p in EVAL_PROTOCOLS
    )
    return IdentityProbeDryRunPlan(
        dataset=inputs.dataset,
        evaluated_modes=inputs.evaluated_modes,
        gating_modes=inputs.gating_modes,
        trainer=inputs.trainer,
        is_synthetic=inputs.is_synthetic,
        modality_provenance=inputs.modality_provenance,
        probe_n_folds=eval_cfg.probe_n_folds,
        probe_ridge_alpha=eval_cfg.probe_ridge_alpha,
        probe_gating_protocols=eval_cfg.probe_gating_protocols,
        eligible_subjects_by_protocol={
            p: len(inputs.fold_plans_by_protocol[p].eligible_subjects) for p in EVAL_PROTOCOLS
        },
        eligible_windows_by_protocol={
            p: len(inputs.fold_plans_by_protocol[p].window_ids) for p in EVAL_PROTOCOLS
        },
        effective_folds_by_protocol={
            p: inputs.fold_plans_by_protocol[p].effective_n_folds for p in EVAL_PROTOCOLS
        },
        skipped_low_trial_subjects_by_protocol={
            p: inputs.fold_plans_by_protocol[p].skipped_low_trial_subjects for p in EVAL_PROTOCOLS
        },
        expected_metrics_rows=expected_metrics_rows,
        expected_recall_rows=expected_recall_rows,
        processed_dir=inputs.paths.processed_dir,
        splits_dir=inputs.paths.splits_dir,
        teacher_root=inputs.paths.teacher_root,
        probe_dir=inputs.paths.probe_dir,
        manifest_sha256=inputs.manifest_sha256,
        warnings=inputs.warnings,
    )


def _promote_identity_probe_with_rollback(
    *,
    probe_dir: Path,
    staged_metrics: Path,
    staged_recall: Path,
    backup_dir: Path,
    report: IdentityProbeAuditReport,
) -> None:
    _check_probe_dir_hierarchy(probe_dir)
    probe_dir.mkdir(parents=True, exist_ok=True)
    live_metrics = probe_dir / PROBE_METRICS_FILENAME
    live_recall = probe_dir / PER_SUBJECT_RECALL_FILENAME
    live_audit = probe_dir / IDENTITY_PROBE_AUDIT_FILENAME
    for target in (live_metrics, live_recall, live_audit):
        if target.is_symlink():
            msg = f"Refusing to overwrite symlink target: {target}"
            raise EvaluationError(msg)

    backup_dir.mkdir(parents=True, exist_ok=True)
    backed_up: list[tuple[Path, Path]] = []
    cleanup_backup = False
    try:
        for live_path in (live_audit, live_metrics, live_recall):
            if live_path.exists():
                bkp_path = backup_dir / live_path.name
                os.replace(live_path, bkp_path)
                backed_up.append((live_path, bkp_path))
        os.replace(staged_metrics, live_metrics)
        os.replace(staged_recall, live_recall)
        atomic_write_json(live_audit, report)
        cleanup_backup = True
    except Exception:
        for target in (live_audit, live_metrics, live_recall):
            if target.exists() and not target.is_symlink():
                with contextlib.suppress(OSError):
                    target.unlink()
        rollback_failures: list[str] = []
        for live_path, bkp_path in backed_up:
            if not bkp_path.exists():
                rollback_failures.append(f"missing backup {bkp_path}")
                continue
            try:
                os.replace(bkp_path, live_path)
            except OSError as exc:
                rollback_failures.append(f"{live_path.name}: {exc}")
        if rollback_failures:
            logger.error(
                "Identity probe rollback incomplete for %s (%s); preserving %s",
                probe_dir,
                "; ".join(rollback_failures),
                backup_dir,
            )
        else:
            cleanup_backup = True
        raise
    finally:
        if cleanup_backup and backup_dir.exists():
            shutil.rmtree(backup_dir, ignore_errors=True)


def _build_identity_probe_mlflow_metrics(
    *,
    report: IdentityProbeAuditReport,
    metric_rows: Sequence[IdentityProbeMetricRow],
) -> dict[str, float]:
    metrics: dict[str, float] = {
        "idp.overall_passed": 1.0 if report.identity_probe_overall_passed else 0.0,
        "idp.suppression_passed": 1.0 if report.suppression_vs_raw_passed else 0.0,
        "idp.below_cap_passed": 1.0 if report.latent_id_below_cap_passed else 0.0,
    }
    for row in metric_rows:
        ps = _PROTO_SHORT[row.protocol]
        if row.stage == "raw" and row.representation == "raw_eeg":
            metrics[f"idp.{ps}.raw_eeg.bal_acc"] = float(row.balanced_acc)
        elif row.stage == "normalized" and row.representation == "norm_eeg":
            metrics[f"idp.{ps}.norm_eeg.bal_acc"] = float(row.balanced_acc)
        elif row.stage == "teacher_latent":
            ms = _MODE_SHORT[row.representation]
            cs = _CKPT_SHORT[row.checkpoint_type]
            metrics[f"idp.{ps}.{ms}.{cs}.bal_acc"] = float(row.balanced_acc)
            metrics[f"idp.{ps}.{ms}.{cs}.supp"] = float(row.suppression_vs_raw_eeg)
    return metrics


def _log_identity_probe_to_mlflow(
    *,
    config: SamavConfig,
    report: IdentityProbeAuditReport,
    metric_rows: Sequence[IdentityProbeMetricRow],
    audit_path: Path,
    tracking_backend: TrackingBackend | None,
) -> str | None:
    if config.eval is None:
        return None
    tracking_override: TrackingConfig | None = None
    if config.tracking is not None:
        tracking_override = config.tracking.model_copy(
            update={"experiment_name": config.eval.mlflow_experiment_name}
        )
    run_name = f"idprobe-{report.dataset}"
    tags = {
        "story": "P1-S16",
        "dataset": report.dataset,
        "synthetic": str(report.is_synthetic).lower(),
        "idprobe_overall": "pass" if report.identity_probe_overall_passed else "fail",
    }
    try:
        with mlflow_run(
            TrackedRunRequest(
                config=config,
                tracking=tracking_override,
                run_name=run_name,
                tags=tags,
                git_sha_override=report.git_sha,
                config_hash_override=report.config_hash,
            ),
            backend=tracking_backend,
        ) as handle:
            handle.log_metrics(
                _build_identity_probe_mlflow_metrics(report=report, metric_rows=metric_rows)
            )
            handle.log_artifact(audit_path, artifact_path="identity_probe")
            return handle.summary.run_id
    except SamavError as exc:
        logger.warning("MLflow tracking skipped/failed for %s: %s", run_name, exc)
        return None


def run_identity_probe_pipeline(
    request: IdentityProbeRequest,
    *,
    tracking_backend: TrackingBackend | None = None,
) -> IdentityProbeAuditReport:
    """Execute trial-disjoint subject-identity probe audit under sibling lock & atomic swap."""
    cfg = request.config
    if cfg.eval is None or cfg.splits is None:
        msg = "SamavConfig requires eval and splits sections"
        raise EvaluationError(msg)
    eval_cfg = cfg.eval
    splits_cfg = cfg.splits
    paths = resolve_identity_probe_paths(
        config=cfg,
        dataset=request.dataset,
        synthetic=request.synthetic,
        data_dir=request.data_dir,
        probe_dir=request.probe_dir,
    )
    _check_probe_dir_hierarchy(paths.probe_dir)
    lock_file = identity_probe_lock_path(paths.probe_dir, request.dataset)
    lock_warnings: list[str] = []
    start_time = time.perf_counter()

    with pipeline_lock(
        lock_file,
        timeout_seconds=splits_cfg.lock_timeout_seconds,
        stale_ttl_seconds=splits_cfg.stale_lock_ttl_seconds,
        warnings=lock_warnings,
        error_cls=EvaluationError,
    ):
        inputs = _load_identity_probe_inputs(request)
        p_cfg_hash = compute_probe_config_hash(
            eval_cfg=eval_cfg,
            seed=cfg.seed,
            dataset=inputs.dataset,
            evaluated_modes=inputs.evaluated_modes,
        )
        live_audit = paths.probe_dir / IDENTITY_PROBE_AUDIT_FILENAME
        if not request.force and live_audit.is_file() and not live_audit.is_symlink():
            cached = evaluate_identity_probe_dir(
                request=request,
                inputs=inputs,
                run_recomputation=False,
                check_dvc=False,
            )
            if (
                cached.passed
                and cached.audit_report is not None
                and cached.audit_report.probe_config_hash == p_cfg_hash
                and cached.audit_report.evaluated_modes == inputs.evaluated_modes
                and cached.audit_report.manifest_sha256 == inputs.manifest_sha256
                and cached.audit_report.split_sha256_by_protocol == inputs.split_sha256_by_protocol
                and cached.audit_report.teacher_audit_sha256_by_mode
                == inputs.teacher_audit_sha256_by_mode
                and cached.audit_report.teacher_latents_sha256_by_mode
                == inputs.teacher_latents_sha256_by_mode
                and cached.audit_report.modality_provenance == inputs.modality_provenance
            ):
                return cached.audit_report.model_copy(
                    update={
                        "cache_hit": True,
                        "warnings": (*cached.audit_report.warnings, *lock_warnings),
                    }
                )

        metric_rows, recall_rows, min_folds, med_folds, probe_warnings = _compute_all_probe_rows(
            inputs=inputs,
            eval_cfg=eval_cfg,
        )
        summary, supp_ok, cap_ok, overall_ok = _evaluate_gating_rollup(
            metric_rows=metric_rows,
            gating_modes=inputs.gating_modes,
            eval_cfg=eval_cfg,
        )
        all_warnings = (*inputs.warnings, *probe_warnings, *lock_warnings)

        run_uuid = uuid.uuid4().hex[:12]
        paths.probe_dir.parent.mkdir(parents=True, exist_ok=True)
        staged_metrics = paths.probe_dir.parent / f".staging_{run_uuid}_{PROBE_METRICS_FILENAME}"
        staged_recall = (
            paths.probe_dir.parent / f".staging_{run_uuid}_{PER_SUBJECT_RECALL_FILENAME}"
        )
        backup_dir = paths.probe_dir.parent / f".backup_{run_uuid}"
        try:
            m_count = write_probe_metrics_parquet(metric_rows, staged_metrics)
            r_count = write_per_subject_recall_parquet(recall_rows, staged_recall)
            m_sha = compute_file_sha256(staged_metrics)
            r_sha = compute_file_sha256(staged_recall)
            elapsed_sec = max(time.perf_counter() - start_time, 1e-6)
            candidate_report = IdentityProbeAuditReport(
                dataset=inputs.dataset,
                evaluated_modes=inputs.evaluated_modes,
                gating_modes=inputs.gating_modes,
                trainer=inputs.trainer,
                is_synthetic=inputs.is_synthetic,
                modality_provenance=inputs.modality_provenance,
                probe_n_folds=eval_cfg.probe_n_folds,
                probe_ridge_alpha=eval_cfg.probe_ridge_alpha,
                probe_zscore_eps=eval_cfg.probe_zscore_eps,
                probe_min_suppression_delta=eval_cfg.probe_min_suppression_delta,
                probe_max_latent_balanced_acc=eval_cfg.probe_max_latent_balanced_acc,
                probe_gating_protocols=eval_cfg.probe_gating_protocols,
                probe_require_below_cap=eval_cfg.probe_require_below_cap,
                gating_checkpoints=eval_cfg.gating_checkpoints,
                seed=cfg.seed,
                eligible_subjects_by_protocol={
                    p: len(inputs.fold_plans_by_protocol[p].eligible_subjects)
                    for p in EVAL_PROTOCOLS
                },
                eligible_windows_by_protocol={
                    p: len(inputs.fold_plans_by_protocol[p].window_ids) for p in EVAL_PROTOCOLS
                },
                effective_folds_by_protocol={
                    p: inputs.fold_plans_by_protocol[p].effective_n_folds for p in EVAL_PROTOCOLS
                },
                skipped_low_trial_subjects_by_protocol={
                    p: inputs.fold_plans_by_protocol[p].skipped_low_trial_subjects
                    for p in EVAL_PROTOCOLS
                },
                min_distinct_teacher_folds_by_protocol=min_folds,
                median_distinct_teacher_folds_by_protocol=med_folds,
                generated_at_utc=utc_now_iso(),
                git_sha=get_git_sha(),
                config_hash=hash_config(cfg),
                probe_config_hash=p_cfg_hash,
                manifest_sha256=inputs.manifest_sha256,
                split_sha256_by_protocol=inputs.split_sha256_by_protocol,
                teacher_audit_sha256_by_mode=inputs.teacher_audit_sha256_by_mode,
                teacher_latents_sha256_by_mode=inputs.teacher_latents_sha256_by_mode,
                probe_metrics_sha256=m_sha,
                per_subject_recall_sha256=r_sha,
                probe_metrics_row_count=m_count,
                per_subject_recall_row_count=r_count,
                summary=summary,
                suppression_vs_raw_passed=supp_ok,
                latent_id_below_cap_passed=cap_ok,
                identity_probe_overall_passed=overall_ok,
                cache_hit=False,
                elapsed_sec=elapsed_sec,
                dvc_status="skipped",
                mlflow_run_id=None,
                passed=False,
                errors=(),
                warnings=all_warnings,
            )
            staged_res = evaluate_identity_probe_dir(
                request=request,
                inputs=inputs,
                candidate_report=candidate_report,
                artifact_paths=IdentityProbeArtifactPaths(
                    metrics_path=staged_metrics,
                    recall_path=staged_recall,
                    audit_path=None,
                ),
                run_recomputation=False,
                check_dvc=False,
            )
            if not staged_res.passed:
                msg = f"Staged identity probe verification failed: {'; '.join(staged_res.errors)}"
                raise EvaluationError(msg)

            final_report = candidate_report.model_copy(update={"passed": True})
            _promote_identity_probe_with_rollback(
                probe_dir=paths.probe_dir,
                staged_metrics=staged_metrics,
                staged_recall=staged_recall,
                backup_dir=backup_dir,
                report=final_report,
            )
        finally:
            for tmp_file in (staged_metrics, staged_recall):
                if tmp_file.exists():
                    with contextlib.suppress(OSError):
                        tmp_file.unlink()

        if not request.skip_dvc and not request.synthetic:
            dvc_status, dvc_warn = check_dvc_status(
                paths.probe_dir, timeout_seconds=splits_cfg.dvc_status_timeout_seconds
            )
            extra_w = (*final_report.warnings, dvc_warn) if dvc_warn else final_report.warnings
            final_report = final_report.model_copy(
                update={"dvc_status": dvc_status, "warnings": extra_w}
            )
            atomic_write_json(live_audit, final_report)

        if not request.skip_cloud and not request.synthetic:
            run_id = _log_identity_probe_to_mlflow(
                config=cfg,
                report=final_report,
                metric_rows=metric_rows,
                audit_path=live_audit,
                tracking_backend=tracking_backend,
            )
            if run_id is not None:
                final_report = final_report.model_copy(update={"mlflow_run_id": run_id})
                atomic_write_json(live_audit, final_report)
        return final_report


def verify_identity_probe(
    request: IdentityProbeRequest,
    *,
    check_dvc: bool = True,
) -> IdentityProbeVerificationResult:
    """Read-only 4-gate verification of persisted identity-probe audit artifacts."""
    return evaluate_identity_probe_dir(
        request=request,
        run_recomputation=True,
        check_dvc=check_dvc,
    )
