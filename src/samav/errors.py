"""Custom exception hierarchy for SAMAV domain and operational errors."""


class SamavError(Exception):
    """Base exception for all expected SAMAV domain and operational errors."""


class ConfigValidationError(SamavError):
    """Raised when configuration loading, CLI overrides, or Pydantic validation fails."""


class SeedValidationError(SamavError):
    """Raised when a random seed is non-integer, boolean, or outside [0, 2**32 - 1]."""


class ProvenanceError(SamavError):
    """Raised when provenance inputs (explicit git SHA env or config payload) are malformed."""
