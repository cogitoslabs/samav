"""Deterministic pure-PyTorch fold trainer with dual .safetensors checkpoints."""

from collections.abc import Mapping
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor, nn

from samav.compute.runtime import resolve_amp_dtype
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
from samav.teacher.data_loader import FoldMatrices
from samav.teacher.model import (
    TeacherFusionNet,
    load_teacher_checkpoint,
    save_teacher_checkpoint,
)
from samav.teacher.schemas import (
    CHECKPOINTS_DIRNAME,
    FINAL_CHECKPOINT_FILENAME,
    VK_CHECKPOINT_FILENAME,
)
from samav.utils.seed import set_global_seed


def _to_device_dict(
    arrays: Mapping[Modality, NDArray[np.float32]],
    *,
    modalities: tuple[Modality, ...],
    device: torch.device,
) -> dict[Modality, Tensor]:
    return {
        m: torch.from_numpy(np.ascontiguousarray(arrays[m], dtype=np.float32)).to(device)
        for m in modalities
    }


def _smooth_targets(y: Tensor, eps: float) -> Tensor:
    return y * (1.0 - eps) + 0.5 * eps


def _infer_split(
    model: TeacherFusionNet,
    inputs_np: Mapping[Modality, NDArray[np.float32]],
    *,
    modalities: tuple[Modality, ...],
    batch_size: int,
    device: torch.device,
) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.float32]]:
    model.eval()
    n_samples = int(inputs_np[modalities[0]].shape[0])
    lt_chunks: list[NDArray[np.float32]] = []
    lv_chunks: list[NDArray[np.float32]] = []
    la_chunks: list[NDArray[np.float32]] = []
    with torch.inference_mode():
        for start in range(0, n_samples, batch_size):
            end = min(start + batch_size, n_samples)
            batch = {
                m: torch.from_numpy(
                    np.ascontiguousarray(inputs_np[m][start:end], dtype=np.float32)
                ).to(device)
                for m in modalities
            }
            lt, lv, la = model(batch)
            lt_chunks.append(lt.to(device="cpu", dtype=torch.float32).numpy())
            lv_chunks.append(lv.to(device="cpu", dtype=torch.float32).numpy())
            la_chunks.append(la.to(device="cpu", dtype=torch.float32).numpy())
    return (
        np.ascontiguousarray(np.concatenate(lt_chunks, axis=0), dtype=np.float32),
        np.ascontiguousarray(np.concatenate(lv_chunks, axis=0), dtype=np.float32),
        np.ascontiguousarray(np.concatenate(la_chunks, axis=0), dtype=np.float32),
    )


def _evaluate_reloaded_torch_checkpoint(
    *,
    model: TeacherFusionNet,
    ckpt_path: Path,
    checkpoint_type: CheckpointType,
    fold: FoldMatrices,
    teacher_cfg: TeacherConfig,
    device: torch.device,
) -> CheckpointInferenceOutput:
    load_teacher_checkpoint(model, ckpt_path, max_bytes=teacher_cfg.max_checkpoint_bytes)
    model.to(device)
    model.eval()
    return assemble_checkpoint_inference_output(
        checkpoint_type=checkpoint_type,
        train_out=_infer_split(
            model,
            fold.train_x,
            modalities=teacher_cfg.modalities,
            batch_size=teacher_cfg.batch_size,
            device=device,
        ),
        val_out=_infer_split(
            model,
            fold.val_x,
            modalities=teacher_cfg.modalities,
            batch_size=teacher_cfg.batch_size,
            device=device,
        ),
        test_out=_infer_split(
            model,
            fold.test_x,
            modalities=teacher_cfg.modalities,
            batch_size=teacher_cfg.batch_size,
            device=device,
        ),
    )


def _train_one_epoch_torch(
    *,
    model: TeacherFusionNet,
    train_tensors: Mapping[Modality, Tensor],
    y_train_v: Tensor,
    y_train_a: Tensor,
    bce_v: nn.BCEWithLogitsLoss,
    bce_a: nn.BCEWithLogitsLoss,
    optimizer: torch.optim.Optimizer,
    generator: torch.Generator,
    teacher_cfg: TeacherConfig,
    device: torch.device,
    use_cuda_amp: bool,
    amp_torch_dtype: torch.dtype,
    protocol: str,
    fold_id: int,
    epoch: int,
) -> float:
    model.train()
    n_train = int(y_train_v.numel())
    perm = torch.randperm(n_train, generator=generator).to(device)
    epoch_loss_sum = 0.0
    epoch_count = 0

    for start in range(0, n_train, teacher_cfg.batch_size):
        idx = perm[start : start + teacher_cfg.batch_size]
        batch_in = {m: train_tensors[m].index_select(0, idx) for m in teacher_cfg.modalities}
        bv = _smooth_targets(y_train_v.index_select(0, idx), teacher_cfg.label_smoothing)
        ba = _smooth_targets(y_train_a.index_select(0, idx), teacher_cfg.label_smoothing)

        optimizer.zero_grad(set_to_none=True)
        ctx = (
            torch.autocast(device_type="cuda", dtype=amp_torch_dtype)
            if use_cuda_amp
            else nullcontext()
        )
        with ctx:
            _, logit_v, logit_a = model(batch_in)
        loss = 0.5 * (bce_v(logit_v.float(), bv) + bce_a(logit_a.float(), ba))
        if not bool(torch.isfinite(loss)):
            msg = (
                f"Non-finite training loss at protocol={protocol!r} fold_id={fold_id} epoch={epoch}"
            )
            raise TeacherError(msg)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), teacher_cfg.grad_clip_norm)
        optimizer.step()

        batch_n = int(idx.numel())
        epoch_loss_sum += float(loss.detach().cpu().item()) * batch_n
        epoch_count += batch_n

    return epoch_loss_sum / float(max(epoch_count, 1))


def _evaluate_val_torch(
    *,
    model: TeacherFusionNet,
    fold: FoldMatrices,
    y_val_v_cpu: Tensor,
    y_val_a_cpu: Tensor,
    bce_v_cpu: nn.BCEWithLogitsLoss,
    bce_a_cpu: nn.BCEWithLogitsLoss,
    teacher_cfg: TeacherConfig,
    device: torch.device,
    epoch: int,
    warnings: list[str],
) -> tuple[float, float, float, float]:
    """Run batched validation inference to bound GPU memory and return (val_loss, av, aa, mean)."""
    _, val_lv_np, val_la_np = _infer_split(
        model,
        fold.val_x,
        modalities=teacher_cfg.modalities,
        batch_size=teacher_cfg.batch_size,
        device=device,
    )
    with torch.inference_mode():
        val_lv_t = torch.from_numpy(val_lv_np)
        val_la_t = torch.from_numpy(val_la_np)
        val_loss = float(
            (
                0.5
                * (
                    bce_v_cpu(val_lv_t, _smooth_targets(y_val_v_cpu, teacher_cfg.label_smoothing))
                    + bce_a_cpu(val_la_t, _smooth_targets(y_val_a_cpu, teacher_cfg.label_smoothing))
                )
            ).item()
        )

    val_auroc_v = compute_safe_auroc(
        fold.y_val_valence,
        sigmoid_f64(val_lv_np),
        label=f"{fold.protocol}/fold_{fold.fold_id}/epoch_{epoch}/valence",
        warnings=warnings if epoch == 1 else None,
    )
    val_auroc_a = compute_safe_auroc(
        fold.y_val_arousal,
        sigmoid_f64(val_la_np),
        label=f"{fold.protocol}/fold_{fold.fold_id}/epoch_{epoch}/arousal",
        warnings=warnings if epoch == 1 else None,
    )
    return val_loss, val_auroc_v, val_auroc_a, 0.5 * (val_auroc_v + val_auroc_a)


def train_fold_torch(
    *,
    fold: FoldMatrices,
    teacher_cfg: TeacherConfig,
    modality_dims: Mapping[Modality, int],
    base_seed: int,
    checkpoints_root: Path,
) -> FoldTrainOutcome:
    """Train TeacherFusionNet for one fold with strict dual-checkpoint .safetensors persistence."""
    fold_seed = compute_fold_seed(base_seed, fold.protocol, fold.fold_id)
    set_global_seed(fold_seed)
    warnings: list[str] = []

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_name = resolve_amp_dtype()
    use_cuda_amp = device.type == "cuda" and amp_name in {"bfloat16", "float16"}
    amp_torch_dtype = torch.bfloat16 if amp_name == "bfloat16" else torch.float16

    model = TeacherFusionNet(
        modalities=teacher_cfg.modalities,
        modality_dims=modality_dims,
        proj_dim=teacher_cfg.proj_dim,
        latent_dim=teacher_cfg.latent_dim,
        dropout=teacher_cfg.dropout,
        max_param_count=teacher_cfg.max_param_count,
    ).to(device)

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
    bce_v = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([pos_w_v], dtype=torch.float32, device=device)
    )
    bce_a = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([pos_w_a], dtype=torch.float32, device=device)
    )
    bce_v_cpu = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_w_v], dtype=torch.float32))
    bce_a_cpu = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_w_a], dtype=torch.float32))

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=teacher_cfg.lr,
        weight_decay=teacher_cfg.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=teacher_cfg.max_epochs)

    train_tensors = _to_device_dict(fold.train_x, modalities=teacher_cfg.modalities, device=device)
    y_train_v = torch.from_numpy(fold.y_train_valence.astype(np.float32)).to(device)
    y_train_a = torch.from_numpy(fold.y_train_arousal.astype(np.float32)).to(device)
    y_val_v_cpu = torch.from_numpy(fold.y_val_valence.astype(np.float32))
    y_val_a_cpu = torch.from_numpy(fold.y_val_arousal.astype(np.float32))

    generator = torch.Generator(device="cpu")
    generator.manual_seed(fold_seed)

    fold_ckpt_dir = checkpoints_root / fold.protocol / f"fold_{fold.fold_id}"
    vk_path = fold_ckpt_dir / VK_CHECKPOINT_FILENAME
    final_path = fold_ckpt_dir / FINAL_CHECKPOINT_FILENAME
    base_meta = {
        "schema_version": "1.0",
        "mode": teacher_cfg.mode,
        "protocol": fold.protocol,
        "fold_id": str(fold.fold_id),
        "trainer": "torch",
    }

    history_rows: list[FoldEpochMetrics] = []
    best_epoch = 1
    best_auroc = -1.0
    best_loss = float("inf")
    final_val_auroc_mean = 0.5
    final_val_loss = 0.0

    for epoch in range(1, teacher_cfg.max_epochs + 1):
        train_loss = _train_one_epoch_torch(
            model=model,
            train_tensors=train_tensors,
            y_train_v=y_train_v,
            y_train_a=y_train_a,
            bce_v=bce_v,
            bce_a=bce_a,
            optimizer=optimizer,
            generator=generator,
            teacher_cfg=teacher_cfg,
            device=device,
            use_cuda_amp=use_cuda_amp,
            amp_torch_dtype=amp_torch_dtype,
            protocol=fold.protocol,
            fold_id=fold.fold_id,
            epoch=epoch,
        )
        scheduler.step()
        val_loss, val_av, val_aa, val_am = _evaluate_val_torch(
            model=model,
            fold=fold,
            y_val_v_cpu=y_val_v_cpu,
            y_val_a_cpu=y_val_a_cpu,
            bce_v_cpu=bce_v_cpu,
            bce_a_cpu=bce_a_cpu,
            teacher_cfg=teacher_cfg,
            device=device,
            epoch=epoch,
            warnings=warnings,
        )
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
            save_teacher_checkpoint(
                model,
                vk_path,
                metadata={**base_meta, "checkpoint_type": "vk", "epoch": str(best_epoch)},
            )
        final_val_auroc_mean, final_val_loss = val_am, val_loss

    save_teacher_checkpoint(
        model,
        final_path,
        metadata={**base_meta, "checkpoint_type": "final", "epoch": str(teacher_cfg.max_epochs)},
    )

    vk_output = _evaluate_reloaded_torch_checkpoint(
        model=model,
        ckpt_path=vk_path,
        checkpoint_type="vk",
        fold=fold,
        teacher_cfg=teacher_cfg,
        device=device,
    )
    final_output = _evaluate_reloaded_torch_checkpoint(
        model=model,
        ckpt_path=final_path,
        checkpoint_type="final",
        fold=fold,
        teacher_cfg=teacher_cfg,
        device=device,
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
        vk_epoch=best_epoch,
        vk_val_auroc_mean=best_auroc,
        vk_val_loss=best_loss,
        final_epoch=teacher_cfg.max_epochs,
        final_val_auroc_mean=final_val_auroc_mean,
        final_val_loss=final_val_loss,
        vk_checkpoint_rel_path=f"{rel_prefix}/{VK_CHECKPOINT_FILENAME}",
        vk_checkpoint_sha256=compute_file_sha256(vk_path),
        final_checkpoint_rel_path=f"{rel_prefix}/{FINAL_CHECKPOINT_FILENAME}",
        final_checkpoint_sha256=compute_file_sha256(final_path),
        pos_weight_valence=pos_w_v,
        pos_weight_arousal=pos_w_a,
    )
    return FoldTrainOutcome(
        record=record,
        history=tuple(history_rows),
        vk_output=vk_output,
        final_output=final_output,
        warnings=tuple(warnings),
    )
