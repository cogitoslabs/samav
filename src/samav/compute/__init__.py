"""Hybrid ephemeral GPU compute layer with PEP 562 lazy exports."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from samav.compute.base import (
        BackendCheckReport,
        ComputeBackend,
        ComputeCheckSummary,
        ComputeJobSpec,
        ComputeStatusSummary,
        ComputeSubmitResult,
        GpuSmokeReport,
        GpuSmokeVerificationResult,
        HardwareTelemetry,
        RunBundle,
        RuntimeJobRecord,
        SyncResult,
        TeardownResult,
    )
    from samav.compute.router import get_compute_backend, resolve_compute_profile
    from samav.compute.runtime import probe_hardware_telemetry, resolve_amp_dtype

__all__ = [
    "BackendCheckReport",
    "ComputeBackend",
    "ComputeCheckSummary",
    "ComputeJobSpec",
    "ComputeStatusSummary",
    "ComputeSubmitResult",
    "GpuSmokeReport",
    "GpuSmokeVerificationResult",
    "HardwareTelemetry",
    "RunBundle",
    "RuntimeJobRecord",
    "SyncResult",
    "TeardownResult",
    "get_compute_backend",
    "probe_hardware_telemetry",
    "resolve_amp_dtype",
    "resolve_compute_profile",
]

_BASE_EXPORTS = frozenset(
    {
        "BackendCheckReport",
        "ComputeBackend",
        "ComputeCheckSummary",
        "ComputeJobSpec",
        "ComputeStatusSummary",
        "ComputeSubmitResult",
        "GpuSmokeReport",
        "GpuSmokeVerificationResult",
        "HardwareTelemetry",
        "RunBundle",
        "RuntimeJobRecord",
        "SyncResult",
        "TeardownResult",
    }
)


def __getattr__(name: str) -> object:
    if name in _BASE_EXPORTS:
        from samav.compute import base

        return getattr(base, name)
    if name in {"get_compute_backend", "resolve_compute_profile"}:
        from samav.compute import router

        return getattr(router, name)
    if name in {"probe_hardware_telemetry", "resolve_amp_dtype"}:
        from samav.compute import runtime

        return getattr(runtime, name)
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)
