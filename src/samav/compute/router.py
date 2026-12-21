"""Profile resolver and ComputeBackend factory keeping callers backend-agnostic."""

from pathlib import Path
from typing import Final

from pydantic import ValidationError

from samav.compute.aws_spot import AwsSpotBackend
from samav.compute.base import ComputeBackend
from samav.compute.colab import ColabBackend
from samav.compute.local import LocalBackend
from samav.compute.runtime import ProcessRunner
from samav.config.schema import (
    ComputeBackendName,
    ComputeConfig,
    ComputeFallbackSpec,
    GpuType,
    SamavConfig,
)
from samav.errors import ComputeError

_CANONICAL_SPOT_INSTANCE: Final[dict[str, tuple[str, str]]] = {
    "L4": ("g6.xlarge", "L4:1"),
    "A10G": ("g5.xlarge", "A10G:1"),
    "L40S": ("g6e.xlarge", "L40S:1"),
}


def resolve_compute_profile(
    config: SamavConfig,
    *,
    backend: ComputeBackendName | None = None,
    gpu_type: GpuType | None = None,
) -> ComputeConfig:
    """Resolve effective ComputeConfig with drift-free backend and --gpu overrides."""
    if config.compute is None:
        msg = "SamavConfig.compute is required"
        raise ComputeError(msg)

    base = config.compute
    target_backend: ComputeBackendName = backend if backend is not None else base.backend
    data = base.model_dump(mode="python")
    data["backend"] = target_backend

    if target_backend == "local":
        data["cloud"] = "local"
        data["skypilot_mode"] = None
        data["aws_region"] = None
        data["use_spot"] = False
        data["any_of"] = ()
        data["mount_gdrive_ro"] = False
        data["gdrive_cache_dir"] = None
        data["max_hourly_cost_usd"] = 0.0
        data["gpu_type"] = gpu_type if gpu_type is not None else "CPU"
        if base.backend != "local":
            data["profile_name"] = "local_cpu" if data["gpu_type"] == "CPU" else "local_gpu"

    elif target_backend == "colab":
        data["cloud"] = "colab"
        data["skypilot_mode"] = None
        data["aws_region"] = None
        data["use_spot"] = False
        data["any_of"] = ()
        data["max_hourly_cost_usd"] = 0.0
        data["max_runtime_minutes"] = min(int(data["max_runtime_minutes"]), 240)
        if gpu_type is not None:
            data["gpu_type"] = gpu_type
        elif base.backend != "colab":
            data["gpu_type"] = "L4"
        if base.backend != "colab":
            data["profile_name"] = "colab_gpu"
            if data["gdrive_cache_dir"] is None:
                data["mount_gdrive_ro"] = False

    else:
        # aws_spot
        data["cloud"] = "aws"
        data["mount_gdrive_ro"] = False
        data["gdrive_cache_dir"] = None
        data["use_spot"] = True
        if data["skypilot_mode"] is None:
            data["skypilot_mode"] = "managed_job"
        if data["aws_region"] is None:
            data["aws_region"] = "us-east-1"
        if float(data["max_hourly_cost_usd"]) <= 0.0:
            data["max_hourly_cost_usd"] = 0.60

        chosen_gpu: GpuType = (
            gpu_type
            if gpu_type is not None
            else (base.gpu_type if base.backend == "aws_spot" else "L4")
        )
        data["gpu_type"] = chosen_gpu
        expected_accel = f"{chosen_gpu}:1"

        existing_any_of = list(base.any_of)
        matching = [item for item in existing_any_of if item.accelerators == expected_accel]
        others = [item for item in existing_any_of if item.accelerators != expected_accel]
        if matching:
            data["any_of"] = tuple(matching + others)
        elif chosen_gpu in _CANONICAL_SPOT_INSTANCE:
            inst_type, accel = _CANONICAL_SPOT_INSTANCE[chosen_gpu]
            primary = ComputeFallbackSpec(
                instance_type=inst_type,
                accelerators=accel,
                use_spot=True,
            )
            data["any_of"] = tuple([primary, *others])
        else:
            msg = f"Unsupported AWS Spot gpu_type: {chosen_gpu!r}"
            raise ComputeError(msg)

        if base.backend != "aws_spot":
            data["profile_name"] = "heavy_gpu" if chosen_gpu == "L40S" else "spot_gpu"

    try:
        return ComputeConfig.model_validate(data)
    except ValidationError as exc:
        msg = f"Invalid resolved ComputeConfig: {exc}"
        raise ComputeError(msg) from exc


def get_compute_backend(
    config: SamavConfig,
    *,
    profile: ComputeConfig,
    repo_root: Path,
    data_dir: Path | None = None,
    env: str = "dev",
    runner: ProcessRunner | None = None,
) -> ComputeBackend:
    """Instantiate the concrete ComputeBackend matching profile.backend."""
    if profile.backend == "local":
        return LocalBackend(
            config=config,
            repo_root=repo_root,
            data_dir=data_dir,
            runner=runner,
        )
    if profile.backend == "colab":
        return ColabBackend(
            config=config,
            profile=profile,
            repo_root=repo_root,
            data_dir=data_dir,
            runner=runner,
        )
    return AwsSpotBackend(
        config=config,
        profile=profile,
        repo_root=repo_root,
        data_dir=data_dir,
        env=env,
        runner=runner,
    )
