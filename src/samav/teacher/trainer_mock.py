"""Pure-NumPy deterministic mock fold trainer emitting wire-compatible .safetensors."""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from samav.config.schema import CheckpointType, Modality, TeacherConfig
from samav.embeddings.verifier import compute_file_sha256
from samav.errors import TeacherError
from samav.teacher._metrics import (
    CheckpointInferenceOutput,
    FoldEpochMetrics,
    FoldTrainOutcome,
    assemble_checkpoint_inference_output,
    build_fold_training_record,
    compute_clamped_pos_weight,
    compute_fold_seed,
    compute_safe_auroc,
    is_better_vk_epoch,
    sigmoid_f64,
)
from samav.teacher._safetensors_io import (
    expected_checkpoint_tensor_shapes,
    expected_param_count,
    read_f32_safetensors,
    write_f32_safetensors,
)
from samav.teacher.data_loader import FoldMatrices
from samav.teacher.schemas import (
    CHECKPOINTS_DIRNAME,
    FINAL_CHECKPOINT_FILENAME,
    VK_CHECKPOINT_FILENAME,
)
from samav.utils.seed import create_numpy_rng


def _layer_norm_f32(
    x: NDArray[np.float32],
    weight: NDArray[np.float32],
    bias: NDArray[np.float32],
    eps: float = 1e-5,
) -> NDArray[np.float32]:
    x64 = x.astype(np.float64, copy=False)
    mean = np.mean(x64, axis=-1, keepdims=True)
    var = np.var(x64, axis=-1, keepdims=True, ddof=0)
    normed = (x64 - mean) / np.sqrt(var + eps)
    out = normed * weight.astype(np.float64) + bias.astype(np.float64)
    return np.ascontiguousarray(out, dtype=np.float32)


def _gelu_f32(x: NDArray[np.float32]) -> NDArray[np.float32]:
    x64 = x.astype(np.float64, copy=False)
    c = math.sqrt(2.0 / math.pi)
    out = 0.5 * x64 * (1.0 + np.tanh(c * (x64 + 0.044715 * (x64**3))))
    return np.ascontiguousarray(out, dtype=np.float32)


def _init_mock_trunk_weights(
    *,
    modalities: tuple[Modality, ...],
    modality_dims: Mapping[Modality, int],
    proj_dim: int,
    latent_dim: int,
    rng: np.random.Generator,
) -> dict[str, NDArray[np.float32]]:
    weights: dict[str, NDArray[np.float32]] = {}
    for modality in modalities:
        in_dim = modality_dims[modality]
        scale = math.sqrt(2.0 / float(in_dim + proj_dim))
        weights[f"projectors.{modality}.0.weight"] = rng.normal(
            0.0, scale, size=(proj_dim, in_dim)
        ).astype(np.float32)
        weights[f"projectors.{modality}.0.bias"] = np.zeros((proj_dim,), dtype=np.float32)
        weights[f"projectors.{modality}.1.weight"] = np.ones((proj_dim,), dtype=np.float32)
        weights[f"projectors.{modality}.1.bias"] = np.zeros((proj_dim,), dtype=np.float32)

    fused_in = len(modalities) * proj_dim
    s0 = math.sqrt(2.0 / float(fused_in + latent_dim))
    weights["fusion.0.weight"] = rng.normal(0.0, s0, size=(latent_dim, fused_in)).astype(np.float32)
    weights["fusion.0.bias"] = np.zeros((latent_dim,), dtype=np.float32)
    weights["fusion.1.weight"] = np.ones((latent_dim,), dtype=np.float32)
    weights["fusion.1.bias"] = np.zeros((latent_dim,), dtype=np.float32)

    s4 = math.sqrt(2.0 / float(latent_dim + latent_dim))
    weights["fusion.4.weight"] = rng.normal(0.0, s4, size=(latent_dim, latent_dim)).astype(
        np.float32
    )
    weights["fusion.4.bias"] = np.zeros((latent_dim,), dtype=np.float32)
    weights["fusion.5.weight"] = np.ones((latent_dim,), dtype=np.float32)
    weights["fusion.5.bias"] = np.zeros((latent_dim,), dtype=np.float32)
    return weights


def _forward_mock(
    inputs: Mapping[Modality, NDArray[np.float32]],
    state: Mapping[str, NDArray[np.float32]],
    *,
    modalities: tuple[Modality, ...],
) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.float32]]:
    projected: list[NDArray[np.float32]] = []
    for modality in modalities:
        h = inputs[modality] @ state[f"projectors.{modality}.0.weight"].T
        h = h + state[f"projectors.{modality}.0.bias"]
        h = _layer_norm_f32(
            h,
            state[f"projectors.{modality}.1.weight"],
            state[f"projectors.{modality}.1.bias"],
        )
        projected.append(_gelu_f32(h))

    fused = np.concatenate(projected, axis=-1)
    h1 = fused @ state["fusion.0.weight"].T + state["fusion.0.bias"]
    h1 = _layer_norm_f32(h1, state["fusion.1.weight"], state["fusion.1.bias"])
    h1 = _gelu_f32(h1)
    h2 = h1 @ state["fusion.4.weight"].T + state["fusion.4.bias"]
    lt = _layer_norm_f32(h2, state["fusion.5.weight"], state["fusion.5.bias"])

    logit_v = (lt @ state["head_valence.weight"].T + state["head_valence.bias"]).reshape(-1)
    logit_a = (lt @ state["head_arousal.weight"].T + state["head_arousal.bias"]).reshape(-1)
    return (
        np.ascontiguousarray(lt, dtype=np.float32),
        np.ascontiguousarray(logit_v, dtype=np.float32),
        np.ascontiguousarray(logit_a, dtype=np.float32),
    )


def _fit_ridge_head(
    lt_train: NDArray[np.float32],
    y_train: NDArray[np.int64],
    *,
    lam: float,
    label_smoothing: float,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    x64 = lt_train.astype(np.float64, copy=False)
    n_samples, latent_dim = x64.shape
    design = np.concatenate([x64, np.ones((n_samples, 1), dtype=np.float64)], axis=1)
    y_smooth = y_train.astype(np.float64) * (1.0 - label_smoothing) + 0.5 * label_smoothing
    y_target = 2.0 * y_smooth - 1.0

    reg = np.eye(latent_dim + 1, dtype=np.float64) * max(lam, 1e-6)
    reg[-1, -1] = 1e-6
    gram = design.T @ design + reg
    rhs = design.T @ y_target
    sol = np.linalg.solve(gram, rhs)
    w = sol[:latent_dim].reshape(1, latent_dim).astype(np.float32)
    b = sol[latent_dim : latent_dim + 1].astype(np.float32)
    return np.ascontiguousarray(w), np.ascontiguousarray(b)


def _weighted_bce_loss_f64(
    logits: NDArray[np.float32],
    y_true: NDArray[np.int64],
    *,
    pos_weight: float,
    label_smoothing: float,
) -> float:
    x = logits.astype(np.float64, copy=False)
    y = y_true.astype(np.float64) * (1.0 - label_smoothing) + 0.5 * label_smoothing
    max_val = np.maximum(-x, 0.0)
    log_term = np.log(np.exp(-max_val) + np.exp(-x - max_val)) + max_val
    loss_vec = (1.0 - y) * x + (1.0 + (pos_weight - 1.0) * y) * log_term
    return float(np.mean(loss_vec))


def _evaluate_reloaded_checkpoint(
    *,
    ckpt_path: Path,
    checkpoint_type: CheckpointType,
    fold: FoldMatrices,
    modalities: tuple[Modality, ...],
    expected_shapes: Mapping[str, tuple[int, ...]],
    max_checkpoint_bytes: int,
) -> CheckpointInferenceOutput:
    state = read_f32_safetensors(
        ckpt_path,
        max_bytes=max_checkpoint_bytes,
        expected_shapes=expected_shapes,
    )
    return assemble_checkpoint_inference_output(
        checkpoint_type=checkpoint_type,
        train_out=_forward_mock(fold.train_x, state, modalities=modalities),
        val_out=_forward_mock(fold.val_x, state, modalities=modalities),
        test_out=_forward_mock(fold.test_x, state, modalities=modalities),
    )


@dataclass(frozen=True)
class _MockScheduleResult:
    history: tuple[FoldEpochMetrics, ...]
    best_epoch: int
    best_auroc: float
    best_loss: float
    best_state: dict[str, NDArray[np.float32]]
    last_state: dict[str, NDArray[np.float32]]
    final_val_auroc_mean: float
    final_val_loss: float


def _run_mock_epoch_schedule(
    *,
    fold: FoldMatrices,
    teacher_cfg: TeacherConfig,
    trunk_state: Mapping[str, NDArray[np.float32]],
    lt_train: NDArray[np.float32],
    lt_val: NDArray[np.float32],
    pos_w_v: float,
    pos_w_a: float,
    warnings: list[str],
) -> _MockScheduleResult:
    history_rows: list[FoldEpochMetrics] = []
    best_epoch = 1
    best_auroc = -1.0
    best_loss = float("inf")
    best_state: dict[str, NDArray[np.float32]] | None = None
    last_state: dict[str, NDArray[np.float32]] | None = None
    final_val_auroc_mean = 0.5
    final_val_loss = 0.0

    base_reg = max(teacher_cfg.weight_decay, 1e-4) * float(lt_train.shape[0])
    for epoch in range(1, teacher_cfg.max_epochs + 1):
        lam_e = base_reg * (0.85 ** (epoch - 1))
        wv, bv = _fit_ridge_head(
            lt_train,
            fold.y_train_valence,
            lam=lam_e,
            label_smoothing=teacher_cfg.label_smoothing,
        )
        wa, ba = _fit_ridge_head(
            lt_train,
            fold.y_train_arousal,
            lam=lam_e,
            label_smoothing=teacher_cfg.label_smoothing,
        )
        cur_state = {
            **trunk_state,
            "head_valence.weight": wv,
            "head_valence.bias": bv,
            "head_arousal.weight": wa,
            "head_arousal.bias": ba,
        }

        train_lv = (lt_train @ wv.T + bv).reshape(-1).astype(np.float32)
        train_la = (lt_train @ wa.T + ba).reshape(-1).astype(np.float32)
        train_loss = 0.5 * (
            _weighted_bce_loss_f64(
                train_lv,
                fold.y_train_valence,
                pos_weight=pos_w_v,
                label_smoothing=teacher_cfg.label_smoothing,
            )
            + _weighted_bce_loss_f64(
                train_la,
                fold.y_train_arousal,
                pos_weight=pos_w_a,
                label_smoothing=teacher_cfg.label_smoothing,
            )
        )

        val_lv = (lt_val @ wv.T + bv).reshape(-1).astype(np.float32)
        val_la = (lt_val @ wa.T + ba).reshape(-1).astype(np.float32)
        val_loss = 0.5 * (
            _weighted_bce_loss_f64(
                val_lv,
                fold.y_val_valence,
                pos_weight=pos_w_v,
                label_smoothing=teacher_cfg.label_smoothing,
            )
            + _weighted_bce_loss_f64(
                val_la,
                fold.y_val_arousal,
                pos_weight=pos_w_a,
                label_smoothing=teacher_cfg.label_smoothing,
            )
        )
        val_av = compute_safe_auroc(
            fold.y_val_valence,
            sigmoid_f64(val_lv),
            label=f"{fold.protocol}/fold_{fold.fold_id}/epoch_{epoch}/valence",
            warnings=warnings if epoch == 1 else None,
        )
        val_aa = compute_safe_auroc(
            fold.y_val_arousal,
            sigmoid_f64(val_la),
            label=f"{fold.protocol}/fold_{fold.fold_id}/epoch_{epoch}/arousal",
            warnings=warnings if epoch == 1 else None,
        )
        val_am = 0.5 * (val_av + val_aa)

        history_rows.append(
            FoldEpochMetrics(
                protocol=fold.protocol,
                fold_id=fold.fold_id,
                epoch=epoch,
                train_loss=train_loss,
                val_loss=val_loss,
                val_auroc_valence=val_av,
                val_auroc_arousal=val_aa,
                val_auroc_mean=val_am,
            )
        )
        if is_better_vk_epoch(
            epoch=epoch,
            val_auroc_mean=val_am,
            val_loss=val_loss,
            best_auroc=best_auroc,
            best_loss=best_loss,
        ):
            best_epoch, best_auroc, best_loss = epoch, val_am, val_loss
            best_state = {k: v.copy() for k, v in cur_state.items()}
        last_state = cur_state
        final_val_auroc_mean, final_val_loss = val_am, val_loss

    if best_state is None or last_state is None:
        msg = f"No checkpoints produced for protocol={fold.protocol!r} fold_id={fold.fold_id}"
        raise TeacherError(msg)

    return _MockScheduleResult(
        history=tuple(history_rows),
        best_epoch=best_epoch,
        best_auroc=best_auroc,
        best_loss=best_loss,
        best_state=best_state,
        last_state=last_state,
        final_val_auroc_mean=final_val_auroc_mean,
        final_val_loss=final_val_loss,
    )


def train_fold_mock(
    *,
    fold: FoldMatrices,
    teacher_cfg: TeacherConfig,
    modality_dims: Mapping[Modality, int],
    base_seed: int,
    checkpoints_root: Path,
) -> FoldTrainOutcome:
    """Train one fold using pure-NumPy ridge heads and persist dual .safetensors checkpoints."""
    total_params = expected_param_count(
        teacher_cfg.modalities,
        modality_dims,
        proj_dim=teacher_cfg.proj_dim,
        latent_dim=teacher_cfg.latent_dim,
    )
    if total_params > teacher_cfg.max_param_count:
        msg = (
            f"Teacher parameter count ({total_params:,}) exceeds "
            f"max_param_count ({teacher_cfg.max_param_count:,})"
        )
        raise TeacherError(msg)

    expected_shapes = expected_checkpoint_tensor_shapes(
        teacher_cfg.modalities,
        modality_dims,
        proj_dim=teacher_cfg.proj_dim,
        latent_dim=teacher_cfg.latent_dim,
    )
    fold_seed = compute_fold_seed(base_seed, fold.protocol, fold.fold_id)
    rng = create_numpy_rng(fold_seed)
    warnings: list[str] = []

    pos_w_v = compute_clamped_pos_weight(
        fold.y_train_valence,
        pos_weight_max=teacher_cfg.pos_weight_max,
        label=f"{fold.protocol}/fold_{fold.fold_id}/valence",
        warnings=warnings,
    )
    pos_w_a = compute_clamped_pos_weight(
        fold.y_train_arousal,
        pos_weight_max=teacher_cfg.pos_weight_max,
        label=f"{fold.protocol}/fold_{fold.fold_id}/arousal",
        warnings=warnings,
    )

    trunk_state = _init_mock_trunk_weights(
        modalities=teacher_cfg.modalities,
        modality_dims=modality_dims,
        proj_dim=teacher_cfg.proj_dim,
        latent_dim=teacher_cfg.latent_dim,
        rng=rng,
    )
    dummy_heads = {
        "head_valence.weight": np.zeros((1, teacher_cfg.latent_dim), dtype=np.float32),
        "head_valence.bias": np.zeros((1,), dtype=np.float32),
        "head_arousal.weight": np.zeros((1, teacher_cfg.latent_dim), dtype=np.float32),
        "head_arousal.bias": np.zeros((1,), dtype=np.float32),
    }
    base_state = {**trunk_state, **dummy_heads}
    lt_train, _, _ = _forward_mock(fold.train_x, base_state, modalities=teacher_cfg.modalities)
    lt_val, _, _ = _forward_mock(fold.val_x, base_state, modalities=teacher_cfg.modalities)

    sched = _run_mock_epoch_schedule(
        fold=fold,
        teacher_cfg=teacher_cfg,
        trunk_state=trunk_state,
        lt_train=lt_train,
        lt_val=lt_val,
        pos_w_v=pos_w_v,
        pos_w_a=pos_w_a,
        warnings=warnings,
    )

    fold_ckpt_dir = checkpoints_root / fold.protocol / f"fold_{fold.fold_id}"
    vk_path = fold_ckpt_dir / VK_CHECKPOINT_FILENAME
    final_path = fold_ckpt_dir / FINAL_CHECKPOINT_FILENAME
    base_meta = {
        "schema_version": "1.0",
        "mode": teacher_cfg.mode,
        "protocol": fold.protocol,
        "fold_id": str(fold.fold_id),
        "trainer": "mock",
    }
    write_f32_safetensors(
        vk_path,
        sched.best_state,
        metadata={**base_meta, "checkpoint_type": "vk", "epoch": str(sched.best_epoch)},
    )
    write_f32_safetensors(
        final_path,
        sched.last_state,
        metadata={**base_meta, "checkpoint_type": "final", "epoch": str(teacher_cfg.max_epochs)},
    )

    vk_output = _evaluate_reloaded_checkpoint(
        ckpt_path=vk_path,
        checkpoint_type="vk",
        fold=fold,
        modalities=teacher_cfg.modalities,
        expected_shapes=expected_shapes,
        max_checkpoint_bytes=teacher_cfg.max_checkpoint_bytes,
    )
    final_output = _evaluate_reloaded_checkpoint(
        ckpt_path=final_path,
        checkpoint_type="final",
        fold=fold,
        modalities=teacher_cfg.modalities,
        expected_shapes=expected_shapes,
        max_checkpoint_bytes=teacher_cfg.max_checkpoint_bytes,
    )

    rel_prefix = f"{CHECKPOINTS_DIRNAME}/{fold.protocol}/fold_{fold.fold_id}"
    record = build_fold_training_record(
        protocol=fold.protocol,
        fold_id=fold.fold_id,
        fold_seed=fold_seed,
        n_train_windows=int(fold.train_window_ids.size),
        n_val_windows=int(fold.val_window_ids.size),
        n_test_windows=int(fold.test_window_ids.size),
        n_excluded_windows=fold.n_excluded_windows,
        vk_epoch=sched.best_epoch,
        vk_val_auroc_mean=sched.best_auroc,
        vk_val_loss=sched.best_loss,
        final_epoch=teacher_cfg.max_epochs,
        final_val_auroc_mean=sched.final_val_auroc_mean,
        final_val_loss=sched.final_val_loss,
        vk_checkpoint_rel_path=f"{rel_prefix}/{VK_CHECKPOINT_FILENAME}",
        vk_checkpoint_sha256=compute_file_sha256(vk_path),
        final_checkpoint_rel_path=f"{rel_prefix}/{FINAL_CHECKPOINT_FILENAME}",
        final_checkpoint_sha256=compute_file_sha256(final_path),
        pos_weight_valence=pos_w_v,
        pos_weight_arousal=pos_w_a,
    )
    return FoldTrainOutcome(
        record=record,
        history=sched.history,
        vk_output=vk_output,
        final_output=final_output,
        warnings=tuple(warnings),
    )
