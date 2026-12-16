"""Dataset-agnostic canonicalization schemas, contracts, and core logic."""

from samav.data.base import DatasetAdapter
from samav.data.concordance import ConcordanceMetrics, TrialLabelInput, compute_loso_concordance
from samav.data.labels import MappedSamLabels, map_sam_labels
from samav.data.schemas import (
    AUDIT_FIELD_NAMES,
    MANIFEST_COLUMNS,
    ChannelMetadata,
    DatasetAuditReport,
    DvcStatus,
    ManifestRow,
    ProvenanceManifest,
    Quadrant,
    S3SyncStatus,
    SourceType,
    StimulusMappingMode,
    SubjectRecord,
    TrialRating,
)
from samav.data.windowing import WindowSlice, compute_window_slices

__all__ = [
    "AUDIT_FIELD_NAMES",
    "MANIFEST_COLUMNS",
    "ChannelMetadata",
    "ConcordanceMetrics",
    "DatasetAdapter",
    "DatasetAuditReport",
    "DvcStatus",
    "ManifestRow",
    "MappedSamLabels",
    "ProvenanceManifest",
    "Quadrant",
    "S3SyncStatus",
    "SourceType",
    "StimulusMappingMode",
    "SubjectRecord",
    "TrialLabelInput",
    "TrialRating",
    "WindowSlice",
    "compute_loso_concordance",
    "compute_window_slices",
    "map_sam_labels",
]
