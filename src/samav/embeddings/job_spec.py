"""Shared torch-free remote ComputeJobSpec builder for EEG & PPG embedding extraction."""

from typing import Final

from samav.compute.base import ComputeJobSpec
from samav.compute.router import resolve_compute_profile
from samav.config.schema import (
    MODALITY_ALLOWED_ENCODERS,
    ComputeBackendName,
    DatasetConfig,
    EmbeddingsConfig,
    GpuType,
    SamavConfig,
)
from samav.embeddings.base import (
    BASELINE_EMBEDDINGS_FILENAME,
    EMBEDDING_AUDIT_FILENAME,
    WINDOW_EMBEDDINGS_FILENAME,
)
from samav.errors import EmbeddingError

DVC_REGISTERED_ENCODERS: Final[frozenset[str]] = frozenset({"luna", "reve"})
DVC_REGISTERED_MODALITY_ENCODERS: Final[frozenset[tuple[str, str]]] = frozenset(
    {
        ("eeg", "luna"),
        ("eeg", "reve"),
        ("ppg", "normwear2"),
        ("eda", "edamame"),
    }
)


def build_remote_embedding_job_spec(
    *,
    cfg: SamavConfig,
    dataset_cfg: DatasetConfig,
    emb_cfg: EmbeddingsConfig,
    backend: ComputeBackendName,
    gpu_type: GpuType | None = None,
    synthetic: bool,
    force: bool,
    skip_cloud: bool,
    skip_dvc: bool,
) -> ComputeJobSpec:
    """Build a bounded, shard-free ComputeJobSpec for Colab Pro or AWS Spot execution."""
    modality = emb_cfg.modality
    modality_label = modality.upper()
    if emb_cfg.encoder_name not in MODALITY_ALLOWED_ENCODERS[modality]:
        msg = f"Encoder {emb_cfg.encoder_name!r} is not valid for modality {modality!r}"
        raise EmbeddingError(msg)
    if backend not in {"colab", "aws_spot"}:
        msg = f"Remote job spec requires backend 'colab' or 'aws_spot', got {backend!r}"
        raise EmbeddingError(msg)
    if synthetic:
        msg = (
            f"Synthetic {modality_label} embedding extraction is not staged on remote "
            f"'{backend}' workers. Run with --backend local --synthetic instead to avoid "
            "provisioning an idle GPU."
        )
        raise EmbeddingError(msg)
    if emb_cfg.requires_hf_token and backend == "colab":
        msg = (
            f"Encoder {emb_cfg.encoder_name!r} has requires_hf_token=True, which is not yet "
            "supported via remote env passthrough on Colab Pro. Use --backend aws_spot "
            "(passes --secret HF_TOKEN in-memory) or --backend local."
        )
        raise EmbeddingError(msg)

    profile = resolve_compute_profile(cfg, backend=backend, gpu_type=gpu_type)
    if backend == "colab":
        if profile.gdrive_cache_dir is None:
            msg = (
                f"Colab non-synthetic {modality_label} extraction requires "
                "compute.gdrive_cache_dir "
                "(e.g. -o compute.gdrive_cache_dir=/content/drive/MyDrive/samav_cache)"
            )
            raise EmbeddingError(msg)
        profile = profile.model_copy(update={"mount_gdrive_ro": True})

    rel_root = f"{emb_cfg.embeddings_subdir}/{dataset_cfg.name}/{modality}/{emb_cfg.encoder_name}"
    # Strictly exclude intermediate shards/ from remote download tarballs.
    output_rel_paths = (
        f"{rel_root}/{WINDOW_EMBEDDINGS_FILENAME}",
        f"{rel_root}/{BASELINE_EMBEDDINGS_FILENAME}",
        f"{rel_root}/{EMBEDDING_AUDIT_FILENAME}",
    )

    dvc_targets: tuple[str, ...] = ()
    if not skip_dvc and (modality, emb_cfg.encoder_name) in DVC_REGISTERED_MODALITY_ENCODERS:
        dvc_targets = (f"data/embeddings/{dataset_cfg.name}/{modality}/{emb_cfg.encoder_name}",)

    dvc_pull_targets: tuple[str, ...] = ()
    cache_rel_paths: tuple[str, ...] = ()
    if backend == "aws_spot":
        dvc_pull_targets = (f"data/{dataset_cfg.processed_subdir}",)
    elif backend == "colab":
        cache_rel_paths = (dataset_cfg.processed_subdir,)

    cmd_parts = [
        f"uv run --frozen --extra gpu samav embed {modality}",
        dataset_cfg.name,
        "--encoder",
        emb_cfg.encoder_name,
        "--backend local --skip-cloud --skip-dvc --emit-bundle",
        "--reported-backend",
        backend,
        "--reported-profile",
        profile.profile_name,
    ]
    if dvc_targets:
        cmd_parts.extend(["--bundle-dvc-target", dvc_targets[0]])
    if force:
        cmd_parts.append("--force")

    passthrough_env: tuple[str, ...] = ("HF_TOKEN",) if emb_cfg.requires_hf_token else ()
    env_name = cfg.tracking.env if cfg.tracking is not None else "dev"
    return ComputeJobSpec(
        job_name=f"embed-{modality}-{dataset_cfg.name}-{emb_cfg.encoder_name}",
        command=" ".join(cmd_parts),
        profile=profile,
        env=env_name,
        output_rel_paths=output_rel_paths,
        dvc_targets=dvc_targets,
        dvc_pull_targets=dvc_pull_targets,
        cache_rel_paths=cache_rel_paths,
        passthrough_env_vars=passthrough_env,
        skip_cloud=skip_cloud,
        skip_dvc=skip_dvc,
    )


def build_remote_eeg_job_spec(
    *,
    cfg: SamavConfig,
    dataset_cfg: DatasetConfig,
    emb_cfg: EmbeddingsConfig,
    backend: ComputeBackendName,
    gpu_type: GpuType | None = None,
    synthetic: bool,
    force: bool,
    skip_cloud: bool,
    skip_dvc: bool,
) -> ComputeJobSpec:
    """Backward-compatible EEG alias for build_remote_embedding_job_spec()."""
    if emb_cfg.modality != "eeg":
        msg = f"build_remote_eeg_job_spec requires modality='eeg', got {emb_cfg.modality!r}"
        raise EmbeddingError(msg)
    return build_remote_embedding_job_spec(
        cfg=cfg,
        dataset_cfg=dataset_cfg,
        emb_cfg=emb_cfg,
        backend=backend,
        gpu_type=gpu_type,
        synthetic=synthetic,
        force=force,
        skip_cloud=skip_cloud,
        skip_dvc=skip_dvc,
    )
