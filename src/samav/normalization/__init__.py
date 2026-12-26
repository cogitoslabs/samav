"""Public API for P1-S10 per-subject baseline normalization and fold-local scaling."""

from samav.normalization.centroid import (
    build_subject_centroids_arrow_schema,
    center_window_embeddings,
    compute_subject_centroids,
    validate_subject_centroids_schema,
)
from samav.normalization.fold_scaler import (
    apply_fold_zscore,
    build_fold_stats_arrow_schema,
    compute_fold_stats,
    extract_fold_zscore_params,
    select_fold_calibration_window_ids,
    validate_fold_stats_schema,
)
from samav.normalization.pipeline import (
    NormalizationDryRunPlan,
    NormalizationPipelineRequest,
    plan_normalization_dry_run,
    resolve_normalized_dir,
    run_normalization_pipeline,
)
from samav.normalization.schemas import (
    CENTERED_EMITTED_ARTIFACTS,
    FOLD_STATS_FILENAME,
    NORM_LOCK_FILENAME,
    NORMALIZATION_AUDIT_FILENAME,
    SUBJECT_CENTROIDS_FILENAME,
    UNCENTERED_EMITTED_ARTIFACTS,
    WINDOW_EMBEDDINGS_CENTERED_FILENAME,
    CalibrationFallbackFold,
    FoldScaleSummary,
    MultiModalityNormalizationVerificationResult,
    NormalizationAuditReport,
    NormalizationVerificationResult,
    SubjectSuppressionMetrics,
)
from samav.normalization.verifier import (
    NORM_MANIFEST_COLUMNS,
    compute_subject_suppression_metrics,
    evaluate_normalization,
    verify_normalization,
)

__all__ = [
    "CENTERED_EMITTED_ARTIFACTS",
    "FOLD_STATS_FILENAME",
    "NORMALIZATION_AUDIT_FILENAME",
    "NORM_LOCK_FILENAME",
    "NORM_MANIFEST_COLUMNS",
    "SUBJECT_CENTROIDS_FILENAME",
    "UNCENTERED_EMITTED_ARTIFACTS",
    "WINDOW_EMBEDDINGS_CENTERED_FILENAME",
    "CalibrationFallbackFold",
    "FoldScaleSummary",
    "MultiModalityNormalizationVerificationResult",
    "NormalizationAuditReport",
    "NormalizationDryRunPlan",
    "NormalizationPipelineRequest",
    "NormalizationVerificationResult",
    "SubjectSuppressionMetrics",
    "apply_fold_zscore",
    "build_fold_stats_arrow_schema",
    "build_subject_centroids_arrow_schema",
    "center_window_embeddings",
    "compute_fold_stats",
    "compute_subject_centroids",
    "compute_subject_suppression_metrics",
    "evaluate_normalization",
    "extract_fold_zscore_params",
    "plan_normalization_dry_run",
    "resolve_normalized_dir",
    "run_normalization_pipeline",
    "select_fold_calibration_window_ids",
    "validate_fold_stats_schema",
    "validate_subject_centroids_schema",
    "verify_normalization",
]
