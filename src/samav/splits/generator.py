"""Deterministic, pure NumPy + PyArrow leak-free split generator."""

from collections.abc import Sequence
from typing import Final

import numpy as np
import pyarrow as pa

from samav.config.schema import BiDisjointMode, SplitProtocol
from samav.errors import SplitGenerationError
from samav.splits.schemas import SPLIT_ARROW_SCHEMA

_MANIFEST_GEN_COLUMNS: Final[tuple[str, ...]] = (
    "window_id",
    "subject_id",
    "stimulus_id",
    "trial_idx",
)


def partition_groups[T](
    items: Sequence[T],
    k: int,
    rng: np.random.Generator,
    *,
    entity_name: str = "items",
) -> list[list[T]]:
    """Deterministically permute items and partition into k non-empty contiguous slices."""
    if isinstance(k, bool) or not isinstance(k, int) or k < 3:
        msg = f"num_folds must be an integer >= 3 for {entity_name}, got {k!r}"
        raise SplitGenerationError(msg)
    if len(items) < k:
        msg = (
            f"Cannot partition {len(items)} unique {entity_name} into k={k} folds "
            f"(requires 3 <= k <= {len(items)})."
        )
        raise SplitGenerationError(msg)

    perm = rng.permutation(len(items))
    ordered = [items[int(idx)] for idx in perm]
    chunks = np.array_split(np.arange(len(ordered)), k)
    return [[ordered[int(pos)] for pos in chunk] for chunk in chunks]


def _extract_projected_manifest(
    manifest_table: pa.Table,
) -> tuple[list[int], list[str], list[int]]:
    """Project only non-audit identity columns and validate trial consistency."""
    if not isinstance(manifest_table, pa.Table):
        msg = f"Expected pyarrow.Table for manifest_table, got {type(manifest_table).__name__}"
        raise SplitGenerationError(msg)

    missing = [col for col in _MANIFEST_GEN_COLUMNS if col not in manifest_table.column_names]
    if missing:
        msg = f"Manifest table missing required columns for split generation: {missing}"
        raise SplitGenerationError(msg)

    projected = manifest_table.select(list(_MANIFEST_GEN_COLUMNS))
    if projected.num_rows == 0:
        msg = "Cannot generate splits from an empty manifest table"
        raise SplitGenerationError(msg)

    for col_name in _MANIFEST_GEN_COLUMNS:
        if projected.column(col_name).null_count > 0:
            msg = f"Manifest column {col_name!r} contains null values"
            raise SplitGenerationError(msg)

    raw_window_ids = projected.column("window_id").to_pylist()
    raw_subject_ids = projected.column("subject_id").to_pylist()
    raw_stimulus_ids = projected.column("stimulus_id").to_pylist()
    raw_trial_idxs = projected.column("trial_idx").to_pylist()

    records: list[tuple[int, str, int, int]] = []
    seen_windows: set[int] = set()
    trial_to_stimulus: dict[tuple[str, int], int] = {}

    for wid, sid, stim_id, trial_idx in zip(
        raw_window_ids,
        raw_subject_ids,
        raw_stimulus_ids,
        raw_trial_idxs,
        strict=True,
    ):
        if isinstance(wid, bool) or not isinstance(wid, int) or wid < 0:
            msg = f"Invalid window_id {wid!r}: expected non-negative int"
            raise SplitGenerationError(msg)
        if wid in seen_windows:
            msg = f"Duplicate window_id in manifest: {wid}"
            raise SplitGenerationError(msg)
        seen_windows.add(wid)

        if not isinstance(sid, str) or not sid:
            msg = f"Invalid subject_id {sid!r}: expected non-empty str"
            raise SplitGenerationError(msg)
        if isinstance(stim_id, bool) or not isinstance(stim_id, int) or stim_id < 1:
            msg = f"Invalid stimulus_id {stim_id!r}: expected int >= 1"
            raise SplitGenerationError(msg)
        if isinstance(trial_idx, bool) or not isinstance(trial_idx, int) or trial_idx < 0:
            msg = f"Invalid trial_idx {trial_idx!r}: expected non-negative int"
            raise SplitGenerationError(msg)

        trial_key = (sid, trial_idx)
        prev_stim = trial_to_stimulus.get(trial_key)
        if prev_stim is not None and prev_stim != stim_id:
            msg = (
                f"Inconsistent trial mapping for {trial_key}: stimulus_id {prev_stim} vs {stim_id}"
            )
            raise SplitGenerationError(msg)
        trial_to_stimulus[trial_key] = stim_id
        records.append((wid, sid, stim_id, trial_idx))

    # Sort once by window_id so per-fold rows follow canonical (protocol, fold_id, window_id).
    records.sort(key=lambda item: item[0])
    window_ids = [r[0] for r in records]
    subject_ids = [r[1] for r in records]
    stimulus_ids = [r[2] for r in records]
    return window_ids, subject_ids, stimulus_ids


def _build_split_table(
    *,
    protocol: SplitProtocol,
    window_ids: list[int],
    fold_roles: list[tuple[int, list[str]]],
) -> pa.Table:
    """Assemble an Arrow table matching SPLIT_ARROW_SCHEMA in canonical sort order."""
    n_windows = len(window_ids)
    total_rows = n_windows * len(fold_roles)

    out_protocol = [protocol] * total_rows
    out_fold_id: list[int] = []
    out_window_id: list[int] = []
    out_role: list[str] = []

    for fold_id, roles in fold_roles:
        out_fold_id.extend([fold_id] * n_windows)
        out_window_id.extend(window_ids)
        out_role.extend(roles)

    arrays = [
        pa.array(out_protocol, type=pa.string()),
        pa.array(out_fold_id, type=pa.int32()),
        pa.array(out_window_id, type=pa.int64()),
        pa.array(out_role, type=pa.string()),
    ]
    return pa.Table.from_arrays(arrays, schema=SPLIT_ARROW_SCHEMA)


def generate_protocol_split(
    manifest_table: pa.Table,
    *,
    protocol: SplitProtocol,
    num_folds: int,
    seed: int,
    bi_disjoint_mode: BiDisjointMode = "diagonal",
) -> pa.Table:
    """Generate a deterministic, leak-free split Arrow table for one protocol."""
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        msg = f"seed must be a non-negative integer, got {seed!r}"
        raise SplitGenerationError(msg)

    window_ids, subject_ids, stimulus_ids = _extract_projected_manifest(manifest_table)
    unique_subjects = sorted(set(subject_ids))
    unique_stimuli = sorted(set(stimulus_ids))

    seed_seq = np.random.SeedSequence(seed)
    subj_seed, stim_seed = seed_seq.spawn(2)
    rng_subj = np.random.default_rng(subj_seed)
    rng_stim = np.random.default_rng(stim_seed)

    fold_roles: list[tuple[int, list[str]]] = []

    if protocol == "loso":
        subj_groups = partition_groups(
            unique_subjects,
            num_folds,
            rng_subj,
            entity_name="subjects",
        )
        subj_group_sets = [frozenset(group) for group in subj_groups]
        for fold_id in range(num_folds):
            val_id = (fold_id + 1) % num_folds
            test_subjs = subj_group_sets[fold_id]
            val_subjs = subj_group_sets[val_id]
            roles = [
                "test" if sid in test_subjs else ("val" if sid in val_subjs else "train")
                for sid in subject_ids
            ]
            fold_roles.append((fold_id, roles))
        return _build_split_table(protocol=protocol, window_ids=window_ids, fold_roles=fold_roles)

    if protocol == "lso":
        stim_groups = partition_groups(
            unique_stimuli,
            num_folds,
            rng_stim,
            entity_name="stimuli",
        )
        stim_group_sets = [frozenset(group) for group in stim_groups]
        for fold_id in range(num_folds):
            val_id = (fold_id + 1) % num_folds
            test_stims = stim_group_sets[fold_id]
            val_stims = stim_group_sets[val_id]
            roles = [
                "test" if mid in test_stims else ("val" if mid in val_stims else "train")
                for mid in stimulus_ids
            ]
            fold_roles.append((fold_id, roles))
        return _build_split_table(protocol=protocol, window_ids=window_ids, fold_roles=fold_roles)

    if protocol == "bi_disjoint":
        subj_groups = partition_groups(
            unique_subjects,
            num_folds,
            rng_subj,
            entity_name="subjects",
        )
        stim_groups = partition_groups(
            unique_stimuli,
            num_folds,
            rng_stim,
            entity_name="stimuli",
        )
        subj_group_sets = [frozenset(group) for group in subj_groups]
        stim_group_sets = [frozenset(group) for group in stim_groups]

        if bi_disjoint_mode == "diagonal":
            fold_pairs = [(f, f) for f in range(num_folds)]
        elif bi_disjoint_mode == "full_grid":
            fold_pairs = [(i, j) for i in range(num_folds) for j in range(num_folds)]
        else:
            msg = f"Unsupported bi_disjoint_mode: {bi_disjoint_mode!r}"
            raise SplitGenerationError(msg)

        for fold_id, (i, j) in enumerate(fold_pairs):
            val_i = (i + 1) % num_folds
            val_j = (j + 1) % num_folds
            test_subjs = subj_group_sets[i]
            val_subjs = subj_group_sets[val_i]
            test_stims = stim_group_sets[j]
            val_stims = stim_group_sets[val_j]

            bi_roles: list[str] = []
            for sid, mid in zip(subject_ids, stimulus_ids, strict=True):
                if sid in test_subjs and mid in test_stims:
                    bi_roles.append("test")
                elif sid in val_subjs and mid in val_stims:
                    bi_roles.append("val")
                elif (
                    sid not in test_subjs
                    and sid not in val_subjs
                    and mid not in test_stims
                    and mid not in val_stims
                ):
                    bi_roles.append("train")
                else:
                    bi_roles.append("excluded")
            fold_roles.append((fold_id, bi_roles))

        return _build_split_table(protocol=protocol, window_ids=window_ids, fold_roles=fold_roles)

    msg = f"Unsupported split protocol: {protocol!r}"
    raise SplitGenerationError(msg)
