"""Typed torch-free EDA embedding pipeline facade delegating to the shared engine."""

from samav.embeddings.base import EDAEncoder, EmbeddingAuditReport
from samav.embeddings.eeg_pipeline import (
    EegEmbeddingRequest,
    _run_embedding_pipeline,
)
from samav.errors import EmbeddingError
from samav.tracking.mlflow_client import TrackingBackend


class EdaEmbeddingRequest(EegEmbeddingRequest):
    """Validated inputs for running frozen EDA embedding extraction."""


def run_eda_embedding_pipeline(
    request: EdaEmbeddingRequest,
    *,
    encoder: EDAEncoder | None = None,
    tracking_backend: TrackingBackend | None = None,
) -> EmbeddingAuditReport:
    """Extract, checkpoint per subject, stage-verify, merge, and track frozen EDA embeddings."""
    if request.config.embeddings is None:
        msg = "SamavConfig.embeddings is required for EDA embedding extraction"
        raise EmbeddingError(msg)
    if request.config.embeddings.modality != "eda":
        msg = (
            "run_eda_embedding_pipeline requires modality='eda', "
            f"got {request.config.embeddings.modality!r}"
        )
        raise EmbeddingError(msg)
    return _run_embedding_pipeline(
        request,
        encoder=encoder,
        tracking_backend=tracking_backend,
    )
