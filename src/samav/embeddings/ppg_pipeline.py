"""Typed torch-free PPG embedding pipeline facade delegating to the shared engine."""

from samav.embeddings.base import EmbeddingAuditReport, PPGEncoder
from samav.embeddings.eeg_pipeline import (
    EegEmbeddingRequest,
    _run_embedding_pipeline,
)
from samav.errors import EmbeddingError
from samav.tracking.mlflow_client import TrackingBackend


class PpgEmbeddingRequest(EegEmbeddingRequest):
    """Validated inputs for running frozen PPG embedding extraction."""


def run_ppg_embedding_pipeline(
    request: PpgEmbeddingRequest,
    *,
    encoder: PPGEncoder | None = None,
    tracking_backend: TrackingBackend | None = None,
) -> EmbeddingAuditReport:
    """Extract, checkpoint per subject, stage-verify, merge, and track frozen PPG embeddings."""
    if request.config.embeddings is None:
        msg = "SamavConfig.embeddings is required for PPG embedding extraction"
        raise EmbeddingError(msg)
    if request.config.embeddings.modality != "ppg":
        msg = (
            "run_ppg_embedding_pipeline requires modality='ppg', "
            f"got {request.config.embeddings.modality!r}"
        )
        raise EmbeddingError(msg)
    return _run_embedding_pipeline(
        request,
        encoder=encoder,
        tracking_backend=tracking_backend,
    )
