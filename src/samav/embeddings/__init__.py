"""Torch-free public exports for SAMAV frozen EEG & PPG foundation embedding caching."""

from samav.embeddings.base import (
    BASELINE_EMBEDDINGS_FILENAME,
    EMBED_LOCK_FILENAME,
    EMBEDDING_AUDIT_FILENAME,
    SHARDS_DIRNAME,
    WINDOW_EMBEDDINGS_FILENAME,
    EEGEncoder,
    EmbeddingAuditReport,
    EmbeddingVerificationResult,
    EncoderMetadata,
    PPGEncoder,
    ShardCheckpointMeta,
    SignalEncoder,
    SubjectNormSummary,
    build_encoder_metadata,
    create_eeg_encoder,
    create_encoder,
    create_ppg_encoder,
)
from samav.embeddings.eeg_mock import MockEEGEncoder
from samav.embeddings.eeg_pipeline import (
    EegEmbeddingRequest,
    compute_encoder_config_hash,
    resolve_embeddings_dir,
    resolve_processed_dir,
    run_eeg_embedding_pipeline,
)
from samav.embeddings.ppg_mock import MockPPGEncoder
from samav.embeddings.ppg_pipeline import (
    PpgEmbeddingRequest,
    run_ppg_embedding_pipeline,
)
from samav.embeddings.verifier import (
    evaluate_embeddings,
    verify_eeg_embeddings,
    verify_embeddings,
)

__all__ = [
    "BASELINE_EMBEDDINGS_FILENAME",
    "EMBEDDING_AUDIT_FILENAME",
    "EMBED_LOCK_FILENAME",
    "SHARDS_DIRNAME",
    "WINDOW_EMBEDDINGS_FILENAME",
    "EEGEncoder",
    "EegEmbeddingRequest",
    "EmbeddingAuditReport",
    "EmbeddingVerificationResult",
    "EncoderMetadata",
    "MockEEGEncoder",
    "MockPPGEncoder",
    "PPGEncoder",
    "PpgEmbeddingRequest",
    "ShardCheckpointMeta",
    "SignalEncoder",
    "SubjectNormSummary",
    "build_encoder_metadata",
    "compute_encoder_config_hash",
    "create_eeg_encoder",
    "create_encoder",
    "create_ppg_encoder",
    "evaluate_embeddings",
    "resolve_embeddings_dir",
    "resolve_processed_dir",
    "run_eeg_embedding_pipeline",
    "run_ppg_embedding_pipeline",
    "verify_eeg_embeddings",
    "verify_embeddings",
]
