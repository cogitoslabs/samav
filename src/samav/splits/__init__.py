"""Leak-free split engine, automated leakage gate, and split pipeline orchestrator."""

from samav.errors import LeakageError, SplitGenerationError
from samav.splits.generator import generate_protocol_split, partition_groups
from samav.splits.pipeline import (
    SplitsPipelineRequest,
    SplitsPipelineResult,
    resolve_split_roots,
    resolve_splits_config,
    run_splits_pipeline,
)
from samav.splits.schemas import (
    SPLIT_ARROW_SCHEMA,
    SPLIT_COLUMNS,
    FoldAuditSummary,
    FoldHeatmapData,
    ProtocolAuditSummary,
    RoleClassStats,
    SplitAuditReport,
    SplitRole,
    SplitRow,
)
from samav.splits.verifier import (
    assert_no_leakage,
    build_fold_heatmap_data,
    build_fold_inspection_view,
    compute_fold_class_balance,
    compute_split_sha256,
    load_manifest_for_splits,
    verify_splits_dir,
)

__all__ = [
    "SPLIT_ARROW_SCHEMA",
    "SPLIT_COLUMNS",
    "FoldAuditSummary",
    "FoldHeatmapData",
    "LeakageError",
    "ProtocolAuditSummary",
    "RoleClassStats",
    "SplitAuditReport",
    "SplitGenerationError",
    "SplitRole",
    "SplitRow",
    "SplitsPipelineRequest",
    "SplitsPipelineResult",
    "assert_no_leakage",
    "build_fold_heatmap_data",
    "build_fold_inspection_view",
    "compute_fold_class_balance",
    "compute_split_sha256",
    "generate_protocol_split",
    "load_manifest_for_splits",
    "partition_groups",
    "resolve_split_roots",
    "resolve_splits_config",
    "run_splits_pipeline",
    "verify_splits_dir",
]
