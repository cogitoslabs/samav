"""Quarantined in-memory Track A (leaky segment-level) splitter for audit use only."""

from collections import Counter

import numpy as np
import pyarrow as pa
from sklearn.model_selection import StratifiedKFold

from samav.errors import AuditError
from samav.splits.schemas import SPLIT_ARROW_SCHEMA


def generate_leaky_track_a_split(
    manifest_table: pa.Table,
    *,
    num_folds: int = 5,
    seed: int = 42,
) -> pa.Table:
    """Generate an in-memory random window-level stratified k-fold split."""
    if isinstance(num_folds, bool) or num_folds < 3:
        msg = f"Track A num_folds must be an integer >= 3, got {num_folds!r}"
        raise AuditError(msg)

    for col in ("window_id", "valence_bin"):
        if col not in manifest_table.column_names:
            msg = f"Manifest table missing required column {col!r} for Track A split"
            raise AuditError(msg)
        if manifest_table.column(col).null_count > 0:
            msg = f"Manifest column {col!r} contains null values"
            raise AuditError(msg)

    raw_wids = manifest_table.column("window_id").to_pylist()
    raw_labels = manifest_table.column("valence_bin").to_pylist()
    if not raw_wids:
        msg = "Manifest table is empty; cannot generate Track A split"
        raise AuditError(msg)

    pairs = sorted(zip(raw_wids, raw_labels, strict=True), key=lambda item: int(item[0]))
    window_ids = np.array([int(wid) for wid, _ in pairs], dtype=np.int64)
    valence_bins = np.array([int(lbl) for _, lbl in pairs], dtype=np.int64)

    if len(set(window_ids.tolist())) != len(window_ids):
        msg = "Manifest contains duplicate window_id values"
        raise AuditError(msg)

    class_counts = Counter(valence_bins.tolist())
    if set(class_counts.keys()) != {0, 1}:
        msg = f"Track A requires binary valence_bin classes {{0, 1}}, got {sorted(class_counts)}"
        raise AuditError(msg)
    for cls_val, count in class_counts.items():
        if count < num_folds:
            msg = (
                f"valence_bin class {cls_val} has {count} windows, fewer than num_folds={num_folds}"
            )
            raise AuditError(msg)

    skf = StratifiedKFold(n_splits=num_folds, shuffle=True, random_state=seed)
    test_buckets: list[np.ndarray] = [
        test_idx for _, test_idx in skf.split(window_ids, valence_bins)
    ]

    out_protocols: list[str] = []
    out_fold_ids: list[int] = []
    out_window_ids: list[int] = []
    out_roles: list[str] = []

    n_windows = len(window_ids)
    for fold_id in range(num_folds):
        test_set = set(test_buckets[fold_id].tolist())
        val_set = set(test_buckets[(fold_id + 1) % num_folds].tolist())
        for idx in range(n_windows):
            if idx in test_set:
                role = "test"
            elif idx in val_set:
                role = "val"
            else:
                role = "train"
            out_protocols.append("bi_disjoint")
            out_fold_ids.append(fold_id)
            out_window_ids.append(int(window_ids[idx]))
            out_roles.append(role)

    return pa.table(
        {
            "protocol": pa.array(out_protocols, type=pa.string()),
            "fold_id": pa.array(out_fold_ids, type=pa.int32()),
            "window_id": pa.array(out_window_ids, type=pa.int64()),
            "role": pa.array(out_roles, type=pa.string()),
        },
        schema=SPLIT_ARROW_SCHEMA,
    )
