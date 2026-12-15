"""Evaluation-only leave-one-subject-out (LOSO) median consensus concordance calculator."""

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from samav.data.labels import binarize_sam, map_quadrant
from samav.data.schemas import Quadrant
from samav.errors import DataVerificationError


@dataclass(frozen=True, slots=True)
class TrialLabelInput:
    """Minimal per-(subject_id, stimulus_id) input for LOSO concordance computation."""

    subject_id: str
    stimulus_id: int
    valence_raw: float
    arousal_raw: float
    quadrant: Quadrant


@dataclass(frozen=True, slots=True)
class ConcordanceMetrics:
    """Evaluation-only (subset-dependent) LOSO median consensus metrics."""

    audit_consensus_valence: float
    audit_consensus_arousal: float
    audit_consensus_quadrant: Quadrant
    audit_is_concordant: bool
    audit_consensus_agreement_ratio: float


def compute_loso_concordance(
    trial_rows: Sequence[TrialLabelInput],
    *,
    cutoff: float,
    high_inclusive: bool,
) -> dict[tuple[str, int], ConcordanceMetrics]:
    """Compute tie-free LOSO median consensus valence/arousal/quadrant for each trial."""
    by_stimulus: dict[int, list[TrialLabelInput]] = defaultdict(list)
    seen_pairs: set[tuple[str, int]] = set()
    for row in trial_rows:
        pair = (row.subject_id, row.stimulus_id)
        if pair in seen_pairs:
            msg = f"Duplicate (subject_id, stimulus_id) pair in concordance input: {pair}"
            raise DataVerificationError(msg)
        seen_pairs.add(pair)
        by_stimulus[row.stimulus_id].append(row)

    cutoff_f32 = float(np.float32(cutoff))
    results: dict[tuple[str, int], ConcordanceMetrics] = {}

    for stimulus_id in sorted(by_stimulus):
        group = sorted(by_stimulus[stimulus_id], key=lambda item: item.subject_id)
        if len(group) < 2:
            msg = (
                f"LOSO concordance requires at least 2 subjects for stimulus_id={stimulus_id}, "
                f"got {len(group)}"
            )
            raise DataVerificationError(msg)

        for target in group:
            peers = [item for item in group if item.subject_id != target.subject_id]
            peer_valence = np.array([peer.valence_raw for peer in peers], dtype=np.float32)
            peer_arousal = np.array([peer.arousal_raw for peer in peers], dtype=np.float32)

            consensus_val = float(np.float32(np.median(peer_valence)))
            consensus_aro = float(np.float32(np.median(peer_arousal)))
            val_bin = binarize_sam(consensus_val, cutoff=cutoff_f32, high_inclusive=high_inclusive)
            aro_bin = binarize_sam(consensus_aro, cutoff=cutoff_f32, high_inclusive=high_inclusive)
            consensus_quad = map_quadrant(val_bin, aro_bin)

            agree_count = sum(1 for peer in peers if peer.quadrant == consensus_quad)
            agreement_ratio = float(np.float32(agree_count / len(peers)))

            results[(target.subject_id, stimulus_id)] = ConcordanceMetrics(
                audit_consensus_valence=consensus_val,
                audit_consensus_arousal=consensus_aro,
                audit_consensus_quadrant=consensus_quad,
                audit_is_concordant=target.quadrant == consensus_quad,
                audit_consensus_agreement_ratio=agreement_ratio,
            )

    return results
