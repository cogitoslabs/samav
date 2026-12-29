"""Custom exception hierarchy for SAMAV domain and operational errors."""


class SamavError(Exception):
    """Base exception for all expected SAMAV domain and operational errors."""


class ConfigValidationError(SamavError):
    """Raised when configuration loading, CLI overrides, or Pydantic validation fails."""


class SeedValidationError(SamavError):
    """Raised when a random seed is non-integer, boolean, or outside [0, 2**32 - 1]."""


class ProvenanceError(SamavError):
    """Raised when provenance inputs (explicit git SHA env or config payload) are malformed."""


class TrackingError(SamavError):
    """Raised when MLflow tracking setup, logging, or registry alias validation fails."""


class CloudInfraError(SamavError):
    """Raised when AWS cloud infrastructure, SSM, S3, or EC2 operations fail."""


class DataIngestionError(SamavError):
    """Raised when dataset onboarding, archive extraction, locking, or S3 sync fails."""


class DataVerificationError(SamavError):
    """Raised when dataset canonical schema, label mapping, or signal integrity fails."""


class SplitGenerationError(SamavError):
    """Raised when split generation inputs, fold constraints, or locking fail."""


class LeakageError(SamavError):
    """Raised when split manifest validation or leakage gate assertions fail."""


class AuditError(SamavError):
    """Raised when Track A vs. Track B leakage audit execution or verification fails."""


class FeatureExtractionError(SamavError):
    """Raised when window-local feature extraction, cache validation, or locking fails."""


class BaselineError(SamavError):
    """Raised when classical baseline training, verification, or tracking fails."""


class ComputeError(SamavError):
    """Raised when ephemeral GPU compute orchestration, validation, or sync fails."""


class EmbeddingError(SamavError):
    """Raised when EEG foundation embedding extraction, checkpointing, or verification fails."""


class NormalizationError(SamavError):
    """Raised when per-subject baseline normalization or verification fails."""


class TeacherError(SamavError):
    """Raised when multimodal/EEG-only teacher training, loading, or verification fails."""


class EvaluationError(SamavError):
    """Raised when bootstrap CI, concordance audit, or Gate 1 verification fails."""
