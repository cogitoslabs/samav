"""Track A vs. Track B leakage verification package (quarantined leaky splitter stays internal)."""

from typing import TYPE_CHECKING

from samav.audit.schemas import (
    AuditVerificationResult,
    TargetTrackComparison,
    TrackABReport,
    TrackMetrics,
)

if TYPE_CHECKING:
    from samav.audit.pipeline import (
        AuditPipelineRequest,
        AuditPipelineResult,
        resolve_audit_roots,
        run_track_ab_audit_pipeline,
        verify_track_ab_report,
    )

_PIPELINE_EXPORTS = frozenset(
    {
        "AuditPipelineRequest",
        "AuditPipelineResult",
        "resolve_audit_roots",
        "run_track_ab_audit_pipeline",
        "verify_track_ab_report",
    }
)


def __getattr__(name: str) -> object:
    if name in _PIPELINE_EXPORTS:
        from samav.audit import pipeline

        return getattr(pipeline, name)
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)


__all__ = [
    "AuditPipelineRequest",
    "AuditPipelineResult",
    "AuditVerificationResult",
    "TargetTrackComparison",
    "TrackABReport",
    "TrackMetrics",
    "resolve_audit_roots",
    "run_track_ab_audit_pipeline",
    "verify_track_ab_report",
]
