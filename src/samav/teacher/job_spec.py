"""Torch-free remote ComputeJobSpec builder for Colab Pro and AWS Spot teacher training."""

from typing import Final

from samav.compute.base import ComputeJobSpec
from samav.compute.router import resolve_compute_profile
from samav.config.schema import (
    ComputeBackendName,
    DatasetConfig,
    EncoderName,
    GpuType,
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
}


def build_remote_teacher_job_spec(
    *,
    cfg: SamavConfig,
    dataset_cfg: DatasetConfig,
    teacher_cfg: TeacherConfig,
    eeg_encoder: EncoderName,
    ppg_encoder: EncoderName,
    trainer: TeacherTrainerName,
    backend: ComputeBackendName,
    gpu_type: GpuType | None = None,
    synthetic: bool,
    force: bool,
    strict_full: bool,
    skip_cloud: bool,
    skip_dvc: bool,
    estimated_latents_bytes: int | None = None,
) -> ComputeJobSpec:
    """Build a bounded single-mode ComputeJobSpec for Colab Pro or AWS Spot execution."""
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
        dvc_targets = (f"data/teacher/{dataset_cfg.name}/{teacher_cfg.mode}",)

    dvc_pull_targets: tuple[str, ...] = ()
    if backend == "aws_spot":
        pulls = [
            f"data/processed/{dataset_cfg.name}",
            f"data/splits/{dataset_cfg.name}",
            f"data/normalized/{dataset_cfg.name}/eeg/{encoders_by_mod['eeg']}",
        ]
        if "ppg" in encoders_by_mod:
            ppg_enc = encoders_by_mod["ppg"]
            pulls.append(f"data/normalized/{dataset_cfg.name}/ppg/{ppg_enc}")
            pulls.append(f"data/embeddings/{dataset_cfg.name}/ppg/{ppg_enc}")
        dvc_pull_targets = tuple(pulls)

    cmd_parts = [
        "uv run --frozen --extra gpu samav teacher train",
        dataset_cfg.name,
        "--mode",
        teacher_cfg.mode,
        "--trainer torch",
        "--eeg-encoder",
        encoders_by_mod["eeg"],
    ]
    if "ppg" in encoders_by_mod:
        cmd_parts.extend(["--ppg-encoder", encoders_by_mod["ppg"]])
    cmd_parts.extend(
        [
            "--backend local --skip-cloud --skip-dvc --emit-bundle",
            "--reported-backend",
            backend,
            "--reported-profile",
            profile.profile_name,
        ]
    )
    if dvc_targets:
        cmd_parts.extend(["--bundle-dvc-target", dvc_targets[0]])
    if strict_full:
        cmd_parts.append("--strict-full")
    if force:
        cmd_parts.append("--force")

    env_name = cfg.tracking.env if cfg.tracking is not None else "dev"
    return ComputeJobSpec(
        job_name=f"teacher-{dataset_cfg.name}-{teacher_cfg.mode}",
        command=" ".join(cmd_parts),
        profile=profile,
        env=env_name,
        output_rel_paths=output_rel_paths,
        dvc_targets=dvc_targets,
        dvc_pull_targets=dvc_pull_targets,
        passthrough_env_vars=(),
        skip_cloud=skip_cloud,
        skip_dvc=skip_dvc,
    )
