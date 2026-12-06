"""Temporal failure localization over multimodal observation sequences."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

from labsentinel.intelligence.detectors import RuleHit


@dataclass
class TemporalLocalization:
    onset_step: Optional[int]
    onset_timestamp: Optional[float]
    peak_step: Optional[int]
    peak_score: float
    anomaly_timeline: List[float]


def localize_failure_onset(
    timestamps: List[float],
    combined_scores: List[float],
    rule_hits_per_step: List[List[RuleHit]],
    threshold: float = 0.45,
) -> TemporalLocalization:
    """Identify the earliest persistent anomaly onset and peak severity step."""
    if not combined_scores:
        return TemporalLocalization(None, None, None, 0.0, [])

    onset_idx: Optional[int] = None
    for idx, (sc, hits) in enumerate(zip(combined_scores, rule_hits_per_step)):
        if sc >= threshold or len(hits) > 0:
            onset_idx = idx
            break

    peak_idx = int(max(range(len(combined_scores)), key=lambda i: combined_scores[i]))
    return TemporalLocalization(
        onset_step=onset_idx,
        onset_timestamp=timestamps[onset_idx] if onset_idx is not None else None,
        peak_step=peak_idx if combined_scores[peak_idx] >= threshold else None,
        peak_score=float(combined_scores[peak_idx]),
        anomaly_timeline=[float(s) for s in combined_scores],
    )
