"""Shared torch-free numerical, probability, selection, and metric helpers for P1-S11."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score

from samav.config.schema import MAX_SEED, CheckpointType, SplitProtocol
from samav.teacher.schemas import FoldTrainingRecord, TeacherConfusionMatrixCounts


@dataclass(frozen=True)
class FoldEpochMetrics:
    """Single epoch training and validation metrics for training_history.parquet."""

    protocol: SplitProtocol
    fold_id: int
    epoch: int
    train_loss: float
    val_loss: float
    val_auroc_valence: float
    val_auroc_arousal: float
    val_auroc_mean: float


@dataclass(frozen=True)
class CheckpointInferenceOutput:
    """Active-role (train/val/test) latents + logits and test OOF probs for one checkpoint."""

    checkpoint_type: CheckpointType
    train_lt: NDArray[np.float32]
    train_logit_valence: NDArray[np.float32]
    train_logit_arousal: NDArray[np.float32]
    val_lt: NDArray[np.float32]
    val_logit_valence: NDArray[np.float32]
    val_logit_arousal: NDArray[np.float32]
    test_lt: NDArray[np.float32]
    test_logit_valence: NDArray[np.float32]
    test_logit_arousal: NDArray[np.float32]
    test_prob_valence: NDArray[np.float64]
    test_prob_arousal: NDArray[np.float64]
    test_prob_stress: NDArray[np.float64]


@dataclass(frozen=True)
class FoldTrainOutcome:
    """Complete output of training one (protocol, fold_id) across both checkpoints."""

    record: FoldTrainingRecord
    history: tuple[FoldEpochMetrics, ...]
    vk_output: CheckpointInferenceOutput
    final_output: CheckpointInferenceOutput
    warnings: tuple[str, ...]


_PROTOCOL_SEED_OFFSET: Final[dict[SplitProtocol, int]] = {
    "loso": 0,
    "lso": 10_000,
    "bi_disjoint": 20_000,
}
VK_TIE_ATOL: Final[float] = 1e-12


def compute_fold_seed(base_seed: int, protocol: SplitProtocol, fold_id: int) -> int:
    """Compute deterministic per-(protocol, fold_id) seed bounded to [0, MAX_SEED]."""
    return (base_seed + _PROTOCOL_SEED_OFFSET[protocol] + fold_id) % (MAX_SEED + 1)


def sigmoid_f64(logits: NDArray[np.float64] | NDArray[np.float32]) -> NDArray[np.float64]:
    """Compute numerically stable sigmoid in float64."""
    x = np.asarray(logits, dtype=np.float64)
    out = np.empty_like(x, dtype=np.float64)
    pos = x >= 0.0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    exp_neg = np.exp(x[~pos])
    out[~pos] = exp_neg / (1.0 + exp_neg)
    return out


def derive_stress_prob_f64(
    prob_valence: NDArray[np.float64],
    prob_arousal: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Derive P(stress=1) = P(HALV) = clip((1 - P(V=1)) * P(A=1), 0, 1) in float64."""
    return np.clip((1.0 - prob_valence) * prob_arousal, 0.0, 1.0)


def compute_clamped_pos_weight(
    y_train: NDArray[np.int64],
    *,
    pos_weight_max: float,
    label: str,
    warnings: list[str],
) -> float:
    """Compute train-only positive-class weight clamped to [1/max, max], defaulting to 1.0."""
    n_pos = int(np.count_nonzero(y_train == 1))
    n_neg = int(np.count_nonzero(y_train == 0))
    if n_pos == 0 or n_neg == 0:
        warnings.append(
            f"Single-class train target for {label} (pos={n_pos}, neg={n_neg}); "
            "using pos_weight=1.0"
        )
        return 1.0
    raw = float(n_neg) / float(n_pos)
    return float(np.clip(raw, 1.0 / pos_weight_max, pos_weight_max))


def compute_safe_auroc(
    y_true: NDArray[np.int64],
    y_prob: NDArray[np.float64],
    *,
    label: str,
    warnings: list[str] | None = None,
) -> float:
    """Compute binary AUROC, falling back to 0.5 with optional warning if single-class."""
    unique_classes = np.unique(y_true)
    if unique_classes.size < 2:
        if warnings is not None:
            warnings.append(f"Single-class validation target for {label}; recording val_auroc=0.5")
        return 0.5
    return float(roc_auc_score(y_true, y_prob))


def is_better_vk_epoch(
    *,
    epoch: int,
    val_auroc_mean: float,
    val_loss: float,
    best_auroc: float,
    best_loss: float,
) -> bool:
    """Return True if the current epoch strictly beats the best V_K checkpoint."""
    return (
        epoch == 1
        or val_auroc_mean > best_auroc + VK_TIE_ATOL
        or (abs(val_auroc_mean - best_auroc) <= VK_TIE_ATOL and val_loss < best_loss - VK_TIE_ATOL)
    )


def assemble_checkpoint_inference_output(
    *,
    checkpoint_type: CheckpointType,
    train_out: tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.float32]],
    val_out: tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.float32]],
    test_out: tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.float32]],
) -> CheckpointInferenceOutput:
    """Assemble active-role latents/logits and derived test probabilities for one checkpoint."""
    train_lt, train_lv, train_la = train_out
    val_lt, val_lv, val_la = val_out
    test_lt, test_lv, test_la = test_out
    prob_v = sigmoid_f64(test_lv)
    prob_a = sigmoid_f64(test_la)
    prob_s = derive_stress_prob_f64(prob_v, prob_a)
    return CheckpointInferenceOutput(
        checkpoint_type=checkpoint_type,
        train_lt=train_lt,
        train_logit_valence=train_lv,
        train_logit_arousal=train_la,
        val_lt=val_lt,
        val_logit_valence=val_lv,
        val_logit_arousal=val_la,
        test_lt=test_lt,
        test_logit_valence=test_lv,
        test_logit_arousal=test_la,
        test_prob_valence=prob_v,
        test_prob_arousal=prob_a,
        test_prob_stress=prob_s,
    )


def build_fold_training_record(
    *,
    protocol: SplitProtocol,
    fold_id: int,
    fold_seed: int,
    n_train_windows: int,
    n_val_windows: int,
    n_test_windows: int,
    n_excluded_windows: int,
    vk_epoch: int,
    vk_val_auroc_mean: float,
    vk_val_loss: float,
    final_epoch: int,
    final_val_auroc_mean: float,
    final_val_loss: float,
    vk_checkpoint_rel_path: str,
    vk_checkpoint_sha256: str,
    final_checkpoint_rel_path: str,
    final_checkpoint_sha256: str,
    pos_weight_valence: float,
    pos_weight_arousal: float,
) -> FoldTrainingRecord:
    """Build a validated FoldTrainingRecord shared across torch and mock fold trainers."""
    return FoldTrainingRecord(
        protocol=protocol,
        fold_id=fold_id,
        fold_seed=fold_seed,
        n_train_windows=n_train_windows,
        n_val_windows=n_val_windows,
        n_test_windows=n_test_windows,
        n_excluded_windows=n_excluded_windows,
        vk_epoch=vk_epoch,
        vk_val_auroc_mean=vk_val_auroc_mean,
        vk_val_loss=vk_val_loss,
        final_epoch=final_epoch,
        final_val_auroc_mean=final_val_auroc_mean,
        final_val_loss=final_val_loss,
        vk_checkpoint_rel_path=vk_checkpoint_rel_path,
        vk_checkpoint_sha256=vk_checkpoint_sha256,
        final_checkpoint_rel_path=final_checkpoint_rel_path,
        final_checkpoint_sha256=final_checkpoint_sha256,
        pos_weight_valence=pos_weight_valence,
        pos_weight_arousal=pos_weight_arousal,
    )


def select_vk_epoch_sequential(
    epochs: Sequence[int],
    val_auroc_means: Sequence[float],
    val_losses: Sequence[float],
) -> tuple[int, float, float]:
    """Select best validation epoch via deterministic sequential scan with loss tie-breaking."""
    best_epoch = int(epochs[0])
    best_auroc = float(val_auroc_means[0])
    best_loss = float(val_losses[0])
    for epoch, auroc, loss in zip(epochs[1:], val_auroc_means[1:], val_losses[1:], strict=True):
        if auroc > best_auroc + VK_TIE_ATOL or (
            abs(auroc - best_auroc) <= VK_TIE_ATOL and loss < best_loss - VK_TIE_ATOL
        ):
            best_epoch = int(epoch)
            best_auroc = float(auroc)
            best_loss = float(loss)
    return best_epoch, best_auroc, best_loss


def compute_binary_classification_metrics(
    y_true: NDArray[np.int64],
    y_prob: NDArray[np.float64],
    y_pred: NDArray[np.int64],
) -> tuple[float, float, float, TeacherConfusionMatrixCounts]:
    """Compute pooled Balanced Accuracy, Macro-F1, AUROC, and confusion matrix counts."""
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    unique_classes = np.unique(y_true)
    auroc = 0.5 if unique_classes.size < 2 else float(roc_auc_score(y_true, y_prob))
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    counts = TeacherConfusionMatrixCounts(
        tn=int(cm[0, 0]),
        fp=int(cm[0, 1]),
        fn=int(cm[1, 0]),
        tp=int(cm[1, 1]),
    )
    return bal_acc, macro_f1, auroc, counts


def compute_latent_median_dim_std(latents: NDArray[np.float32]) -> float:
    """Compute median per-dimension standard deviation (ddof=0) in float64."""
    if latents.ndim != 2 or latents.shape[0] < 2 or latents.shape[1] < 1:
        return 0.0
    dim_stds = np.std(latents.astype(np.float64, copy=False), axis=0, ddof=0)
    return float(np.median(dim_stds))
