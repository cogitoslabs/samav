"""Torch-free remote ComputeJobSpec builder for Colab Pro and AWS Spot teacher training."""

import re
from collections.abc import Mapping, Sequence
from typing import Final

from samav.compute.base import ComputeJobSpec
from samav.compute.router import resolve_compute_profile
from samav.config.schema import (
    ComputeBackendName,
    ComputeConfig,
    DatasetConfig,
    EncoderName,
    GpuType,
    Modality,
    SamavConfig,
    TeacherConfig,
    TeacherTrainerName,
)
from samav.errors import TeacherError
from samav.teacher.data_loader import check_latents_byte_budget, resolve_encoders_for_mode
from samav.teacher.schemas import (
    CHECKPOINTS_DIRNAME,
    HISTORY_FILENAME,
    LATENTS_FILENAME,
    OOF_FILENAME,
    TEACHER_AUDIT_FILENAME,
)

DVC_REGISTERED_TEACHER_PAIRS: Final[dict[str, tuple[tuple[str, str], ...]]] = {
    "multimodal": (("eeg", "luna"), ("ppg", "normwear2")),
    "eeg_only": (("eeg", "luna"),),
    "full_multimodal": (("eeg", "luna"), ("ppg", "normwear2"), ("eda", "edamame")),
}
_SAFE_OVERRIDE_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9_.\-/+=:,]+$")


def _validate_remote_overrides(overrides: Sequence[str]) -> tuple[str, ...]:
    """Validate and filter user Hydra overrides to forward to the remote worker command."""
    forwarded: list[str] = []
    for raw in overrides:
        ov = raw.strip()
        if not ov or ov.startswith("-") or "=" not in ov or not _SAFE_OVERRIDE_RE.fullmatch(ov):
            msg = f"Unsafe or malformed Hydra override for remote execution: {raw!r}"
            raise TeacherError(msg)
        key = ov.split("=", 1)[0]
        if key == "compute" or key.startswith("compute."):
            continue
        forwarded.append(ov)
    return tuple(forwarded)


def _validate_remote_request(
    *,
    cfg: SamavConfig,
    teacher_cfg: TeacherConfig,
    eeg_encoder: EncoderName,
    ppg_encoder: EncoderName,
    eda_encoder: EncoderName | None = None,
    trainer: TeacherTrainerName,
    backend: ComputeBackendName,
    gpu_type: GpuType | None,
    synthetic: bool,
    estimated_latents_bytes: int | None,
) -> tuple[dict[Modality, EncoderName], ComputeConfig]:
    if backend not in {"colab", "aws_spot"}:
        msg = f"Remote teacher job spec requires backend 'colab' or 'aws_spot', got {backend!r}"
        raise TeacherError(msg)
    if synthetic:
        msg = (
            f"Synthetic teacher training is not staged on remote '{backend}' workers. "
            "Run with --backend local --synthetic instead to avoid provisioning an idle GPU."
        )
        raise TeacherError(msg)
    if trainer == "mock":
        msg = (
            f"Mock teacher trainer is not allowed on remote '{backend}' GPU workers. "
            "Use --trainer torch on remote GPUs or --backend local --trainer mock."
        )
        raise TeacherError(msg)

    encoders_by_mod = resolve_encoders_for_mode(
        teacher_cfg,
        eeg_encoder=eeg_encoder,
        ppg_encoder=ppg_encoder,
        eda_encoder=eda_encoder,
    )
    profile = resolve_compute_profile(cfg, backend=backend, gpu_type=gpu_type)
    if backend == "colab":
        if profile.gdrive_cache_dir is None:
            msg = (
                "Colab non-synthetic teacher training requires compute.gdrive_cache_dir "
                "(e.g. -o compute.gdrive_cache_dir=/content/drive/MyDrive/samav_cache)"
            )
            raise TeacherError(msg)
        profile = profile.model_copy(update={"mount_gdrive_ro": True})

    if estimated_latents_bytes is not None:
        check_latents_byte_budget(
            estimated_bytes=estimated_latents_bytes,
            max_allowed_bytes=min(teacher_cfg.max_parquet_bytes, profile.max_bundle_bytes),
            budget_label="min(max_parquet_bytes, profile.max_bundle_bytes)",
        )
    return encoders_by_mod, profile


def _build_remote_dvc_paths(
    *,
    cfg: SamavConfig,
    dataset_cfg: DatasetConfig,
    teacher_cfg: TeacherConfig,
    encoders_by_mod: Mapping[Modality, EncoderName],
    backend: ComputeBackendName,
    skip_dvc: bool,
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """Derive output_rel_paths, dvc_targets, dvc_pull_targets, and cache_rel_paths from config."""
    rel_root = f"{teacher_cfg.teacher_subdir}/{dataset_cfg.name}/{teacher_cfg.mode}"
    output_rel_paths = (
        f"{rel_root}/{CHECKPOINTS_DIRNAME}",
        f"{rel_root}/{OOF_FILENAME}",
        f"{rel_root}/{LATENTS_FILENAME}",
        f"{rel_root}/{HISTORY_FILENAME}",
        f"{rel_root}/{TEACHER_AUDIT_FILENAME}",
    )

    active_pairs = tuple((m, encoders_by_mod[m]) for m in teacher_cfg.modalities)
    dvc_targets: tuple[str, ...] = ()
    if (
        not skip_dvc
        and teacher_cfg.mode in DVC_REGISTERED_TEACHER_PAIRS
        and active_pairs == DVC_REGISTERED_TEACHER_PAIRS[teacher_cfg.mode]
    ):
        dvc_targets = (f"data/{rel_root}",)

    splits_sub = cfg.splits.splits_subdir if cfg.splits is not None else "splits"
    norm_sub = (
        cfg.normalization.normalized_subdir if cfg.normalization is not None else "normalized"
    )
    emb_sub = cfg.embeddings.embeddings_subdir if cfg.embeddings is not None else "embeddings"
    input_rel_paths = [
        dataset_cfg.processed_subdir,
        f"{splits_sub}/{dataset_cfg.name}",
        f"{norm_sub}/{dataset_cfg.name}/eeg/{encoders_by_mod['eeg']}",
    ]
    if "ppg" in encoders_by_mod:
        ppg_enc = encoders_by_mod["ppg"]
        input_rel_paths.append(f"{norm_sub}/{dataset_cfg.name}/ppg/{ppg_enc}")
        input_rel_paths.append(f"{emb_sub}/{dataset_cfg.name}/ppg/{ppg_enc}")
    if "eda" in encoders_by_mod:
        eda_enc = encoders_by_mod["eda"]
        input_rel_paths.append(f"{norm_sub}/{dataset_cfg.name}/eda/{eda_enc}")
        input_rel_paths.append(f"{emb_sub}/{dataset_cfg.name}/eda/{eda_enc}")

    dvc_pull_targets: tuple[str, ...] = ()
    cache_rel_paths: tuple[str, ...] = ()
    if backend == "aws_spot":
        dvc_pull_targets = tuple(f"data/{rel}" for rel in input_rel_paths)
    elif backend == "colab":
        cache_rel_paths = tuple(input_rel_paths)

    return output_rel_paths, dvc_targets, dvc_pull_targets, cache_rel_paths


def _build_remote_command(
    *,
    dataset_name: str,
    teacher_cfg: TeacherConfig,
    encoders_by_mod: Mapping[Modality, EncoderName],
    backend: ComputeBackendName,
    profile_name: str,
    dvc_targets: tuple[str, ...],
    strict_full: bool,
    force: bool,
    forwarded_overrides: tuple[str, ...],
) -> str:
    cmd_parts = [
        "uv run --frozen --extra gpu samav teacher train",
        dataset_name,
        "--mode",
        teacher_cfg.mode,
        "--trainer torch",
        "--eeg-encoder",
        encoders_by_mod["eeg"],
    ]
    if "ppg" in encoders_by_mod:
        cmd_parts.extend(["--ppg-encoder", encoders_by_mod["ppg"]])
    if "eda" in encoders_by_mod:
        cmd_parts.extend(["--eda-encoder", encoders_by_mod["eda"]])
    cmd_parts.extend(
        [
            "--backend local --skip-cloud --skip-dvc --emit-bundle",
            "--reported-backend",
            backend,
            "--reported-profile",
            profile_name,
        ]
    )
    if dvc_targets:
        cmd_parts.extend(["--bundle-dvc-target", dvc_targets[0]])
    if strict_full:
        cmd_parts.append("--strict-full")
    if force:
        cmd_parts.append("--force")
    for ov in forwarded_overrides:
        cmd_parts.extend(["-o", ov])
    return " ".join(cmd_parts)


def build_remote_teacher_job_spec(
    *,
    cfg: SamavConfig,
    dataset_cfg: DatasetConfig,
    teacher_cfg: TeacherConfig,
    eeg_encoder: EncoderName,
    ppg_encoder: EncoderName,
    eda_encoder: EncoderName | None = None,
    trainer: TeacherTrainerName,
    backend: ComputeBackendName,
    gpu_type: GpuType | None = None,
    synthetic: bool,
    force: bool,
    strict_full: bool,
    skip_cloud: bool,
    skip_dvc: bool,
    estimated_latents_bytes: int | None = None,
    overrides: Sequence[str] = (),
) -> ComputeJobSpec:
    """Build a bounded single-mode ComputeJobSpec for Colab Pro or AWS Spot execution."""
    encoders_by_mod, profile = _validate_remote_request(
        cfg=cfg,
        teacher_cfg=teacher_cfg,
        eeg_encoder=eeg_encoder,
        ppg_encoder=ppg_encoder,
        eda_encoder=eda_encoder,
        trainer=trainer,
        backend=backend,
        gpu_type=gpu_type,
        synthetic=synthetic,
        estimated_latents_bytes=estimated_latents_bytes,
    )
    forwarded_overrides = _validate_remote_overrides(overrides)
    output_rel_paths, dvc_targets, dvc_pull_targets, cache_rel_paths = _build_remote_dvc_paths(
        cfg=cfg,
        dataset_cfg=dataset_cfg,
        teacher_cfg=teacher_cfg,
        encoders_by_mod=encoders_by_mod,
        backend=backend,
        skip_dvc=skip_dvc,
    )
    command = _build_remote_command(
        dataset_name=dataset_cfg.name,
        teacher_cfg=teacher_cfg,
        encoders_by_mod=encoders_by_mod,
        backend=backend,
        profile_name=profile.profile_name,
        dvc_targets=dvc_targets,
        strict_full=strict_full,
        force=force,
        forwarded_overrides=forwarded_overrides,
    )
    env_name = cfg.tracking.env if cfg.tracking is not None else "dev"
    return ComputeJobSpec(
        job_name=f"teacher-{dataset_cfg.name}-{teacher_cfg.mode}",
        command=command,
        profile=profile,
        env=env_name,
        output_rel_paths=output_rel_paths,
        dvc_targets=dvc_targets,
        dvc_pull_targets=dvc_pull_targets,
        cache_rel_paths=cache_rel_paths,
        passthrough_env_vars=(),
        skip_cloud=skip_cloud,
        skip_dvc=skip_dvc,
    )
