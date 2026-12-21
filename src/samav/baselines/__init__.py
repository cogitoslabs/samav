"""Leak-free classical EEG & peripheral baselines package with lazy heavy imports."""

from typing import TYPE_CHECKING

from samav.baselines.schemas import (
    BaselineMetricEntry,
    BaselineSummary,
    BaselineVerificationResult,
    ConfusionMatrixCounts,
    OofPrediction,
    SubjectModelScore,
)

if TYPE_CHECKING:
    from samav.baselines.pipeline import (
        BaselinesPipelineRequest,
        BaselinesPipelineResult,
        resolve_baselines_roots,
        run_baselines_pipeline,
    )
    from samav.baselines.verifier import (
        compute_per_subject_scores,
        verify_baselines_dir,
    )

_PIPELINE_EXPORTS = frozenset(
    {
        "BaselinesPipelineRequest",
        "BaselinesPipelineResult",
        "resolve_baselines_roots",
        "run_baselines_pipeline",
    }
)
_VERIFIER_EXPORTS = frozenset(
    {
        "compute_per_subject_scores",
        "verify_baselines_dir",
    }
)


def __getattr__(name: str) -> object:
    if name in _PIPELINE_EXPORTS:
        from samav.baselines import pipeline

        return getattr(pipeline, name)
    if name in _VERIFIER_EXPORTS:
        from samav.baselines import verifier

        return getattr(verifier, name)
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)


__all__ = [
    "BaselineMetricEntry",
    "BaselineSummary",
    "BaselineVerificationResult",
    "BaselinesPipelineRequest",
    "BaselinesPipelineResult",
    "ConfusionMatrixCounts",
    "OofPrediction",
    "SubjectModelScore",
    "compute_per_subject_scores",
    "resolve_baselines_roots",
    "run_baselines_pipeline",
    "verify_baselines_dir",
]
