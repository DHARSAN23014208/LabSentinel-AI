"""Root-cause diagnosis, confidence calibration, and uncertainty-aware abstention."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional

from labsentinel.config import SAFETY_LIMITS
from labsentinel.faults.catalog import FAULT_CATALOG, Severity
from labsentinel.intelligence.causal_graph import CausalEvidenceGraph, build_causal_evidence_graph
from labsentinel.intelligence.detectors import (
    AutoencoderDetector,
    IsolationForestDetector,
    RuleBasedDetector,
    RuleHit,
)
from labsentinel.intelligence.temporal import TemporalLocalization, localize_failure_onset
from labsentinel.perception.observer import MultimodalObservation

ACTION_BY_FAULT = {
    "F01": "SWITCH_TO_TACTILE_LOCALIZATION_OR_ESCALATE",
    "F02": "RE_IDENTIFY_CONTAINER_VIA_WRIST_CAM",
    "F03": "RE_LOCALIZE_CONTAINER",
    "F04": "RETRY_GRASP_AFTER_RELOCALIZATION",
    "F05": "STABILIZE_AND_REGRASP",
    "F06": "STOP_AND_QUARANTINE_SAMPLE",
    "F07": "RETRACT_AND_REPOSITION_ARM",
    "F08": "RECALIBRATE_KINEMATIC_OFFSET",
    "F09": "EMERGENCY_STOP_AND_QUARANTINE",
    "F10": "ISOLATE_SAMPLE_AND_MARK_INVALID",
    "F11": "RECONCILE_SENSOR_DRIFT",
    "F12": "STOP_AND_ESCALATE_INSTRUMENT_OFFLINE",
    "F13": "RETURN_SAMPLE_TO_CORRECT_STATION",
    "F14": "RE_MIX_OR_QUARANTINE",
    "F15": "REJECT_DUPLICATE_ACTION",
    "F16": "RECONCILE_CAMERA_SENSOR_DISAGREEMENT",
    "F17": "EMERGENCY_STOP_AND_ESCALATE_COMPOUND",
    "F18": "ESCALATE_TO_HUMAN",
}


@dataclass
class DiagnosisReport:
    failure_detected: bool
    fault_code: Optional[str]
    failure_category: str
    likely_root_cause: str
    supporting_evidence: List[Dict[str, Any]]  # Observed facts only
    inferred_causes: List[str]
    timestamp: float
    onset_step: Optional[int]
    severity: str
    confidence: float
    abstain: bool
    sample_impact: str
    recommended_next_action: str
    causal_graph: Dict[str, Any]
    temporal_localization: Dict[str, Any]


class FailureDiagnoser:
    """Combines RuleBasedDetector, IsolationForest, Autoencoder, Temporal Localization, and Causal Graph."""

    def __init__(
        self,
        if_detector: Optional[IsolationForestDetector] = None,
        ae_detector: Optional[AutoencoderDetector] = None,
        abstention_threshold: float = SAFETY_LIMITS.abstention_confidence_threshold,
    ) -> None:
        self.rule_detector = RuleBasedDetector()
        self.if_detector = if_detector or IsolationForestDetector()
        self.ae_detector = ae_detector or AutoencoderDetector()
        self.abstention_threshold = abstention_threshold

    def diagnose_sequence(
        self,
        observations: List[MultimodalObservation],
        duplicate_flags: Optional[List[bool]] = None,
        recovery_failed_flags: Optional[List[bool]] = None,
        motion_failed_flags: Optional[List[bool]] = None,
        expected_station_xys: Optional[List[Optional[tuple[float, float]]]] = None,
    ) -> DiagnosisReport:
        if not observations:
            return DiagnosisReport(
                failure_detected=False,
                fault_code=None,
                failure_category="NONE",
                likely_root_cause="No observations recorded",
                supporting_evidence=[],
                inferred_causes=[],
                timestamp=0.0,
                onset_step=None,
                severity="NONE",
                confidence=1.0,
                abstain=False,
                sample_impact="VALID",
                recommended_next_action="CONTINUE",
                causal_graph={"nodes": [], "edges": []},
                temporal_localization={"onset_step": None, "onset_timestamp": None, "peak_step": None, "peak_score": 0.0, "anomaly_timeline": []},
            )

        timestamps: List[float] = []
        combined_scores: List[float] = []
        hits_per_step: List[List[RuleHit]] = []
        if_scores: List[float] = []
        ae_scores: List[float] = []

        for idx, obs in enumerate(observations):
            dup = duplicate_flags[idx] if duplicate_flags and idx < len(duplicate_flags) else False
            rec_fail = recovery_failed_flags[idx] if recovery_failed_flags and idx < len(recovery_failed_flags) else False
            mot_fail = motion_failed_flags[idx] if motion_failed_flags and idx < len(motion_failed_flags) else False
            exp_xy = expected_station_xys[idx] if expected_station_xys and idx < len(expected_station_xys) else None
            hits = self.rule_detector.evaluate(
                obs,
                expected_station_xy=exp_xy,
                duplicate_flag=dup,
                recovery_failed_flag=rec_fail,
                motion_failed_flag=mot_fail,
            )
            vec = obs.to_feature_vector()
            if_sc, _ = self.if_detector.score(vec)
            ae_sc, _ = self.ae_detector.score(vec)
            rule_sc = max((h.severity_score for h in hits), default=0.0)
            comb = max(rule_sc, 0.55 * if_sc + 0.45 * ae_sc)

            timestamps.append(obs.timestamp)
            combined_scores.append(comb)
            hits_per_step.append(hits)
            if_scores.append(if_sc)
            ae_scores.append(ae_sc)

        tloc = localize_failure_onset(timestamps, combined_scores, hits_per_step)
        all_hits = [h for step_hits in hits_per_step for h in step_hits]
        peak_if = max(if_scores)
        peak_ae = max(ae_scores)

        if tloc.onset_step is None and peak_if < 0.65 and peak_ae < 0.65:
            return DiagnosisReport(
                failure_detected=False,
                fault_code=None,
                failure_category="NOMINAL",
                likely_root_cause="No anomaly detected; all physical and process signals nominal.",
                supporting_evidence=[],
                inferred_causes=[],
                timestamp=observations[-1].timestamp,
                onset_step=None,
                severity="NONE",
                confidence=0.95,
                abstain=False,
                sample_impact="VERIFIED",
                recommended_next_action="COMPLETE_EXPERIMENT",
                causal_graph={"nodes": [], "edges": []},
                temporal_localization=asdict(tloc),
            )

        # Vote over candidate faults weighted by severity_score
        votes: Counter[str] = Counter()
        for h in all_hits:
            for c in h.candidate_faults:
                votes[c] += h.severity_score

        if len(votes) == 0:
            # ML-only anomaly without deterministic rule match -> uncertain -> abstain!
            top_code = "UNKNOWN"
            confidence = float(min(0.52, 0.4 * peak_if + 0.4 * peak_ae))
            abstain = True
            cat = "UNKNOWN"
            root_cause = "Statistical/autoencoder anomaly without deterministic rule signature."
            sample_impact = "SUSPECT"
            rec_action = "ESCALATE_TO_HUMAN"
            sev = Severity.MEDIUM.value
        else:
            # Check for compound failure (multiple distinct fault categories)
            distinct_codes = [c for c, _ in votes.most_common()]
            top_code = distinct_codes[0]
            if len(distinct_codes) >= 3 and "F06" in distinct_codes and "F03" in distinct_codes:
                top_code = "F17"
            fdef = FAULT_CATALOG[top_code]
            cat = fdef.category.value
            root_cause = f"{fdef.code} ({fdef.name}): {fdef.description}"
            sample_impact = fdef.default_sample_impact
            rec_action = ACTION_BY_FAULT.get(top_code, "ESCALATE_TO_HUMAN")

            top_vote = votes[top_code]
            total_vote = sum(votes.values())
            margin = top_vote / max(total_vote, 1e-6)
            ml_corrob = 0.15 * float(peak_if > 0.4 or peak_ae > 0.4)
            confidence = float(min(0.98, 0.55 + 0.30 * margin + ml_corrob))
            abstain = confidence < self.abstention_threshold
            if abstain:
                rec_action = "ESCALATE_TO_HUMAN"
            sev = Severity.HIGH.value if tloc.peak_score > 0.88 else (Severity.MEDIUM.value if tloc.peak_score > 0.65 else Severity.LOW.value)

        # Deduplicate supporting observed facts
        seen_rules = set()
        supporting_evidence = []
        dedup_hits: List[RuleHit] = []
        for h in all_hits:
            if h.rule_id not in seen_rules:
                seen_rules.add(h.rule_id)
                dedup_hits.append(h)
                supporting_evidence.append(
                    {
                        "type": "OBSERVED_FACT",
                        "rule_id": h.rule_id,
                        "signal": h.signal,
                        "observed_value": h.observed_value,
                        "threshold": h.threshold,
                    }
                )

        graph = build_causal_evidence_graph(
            rule_hits=dedup_hits,
            if_score=peak_if,
            ae_score=peak_ae,
            inferred_fault_code=top_code,
            sample_impact=sample_impact,
            recommended_action=rec_action,
            confidence=confidence,
        )

        return DiagnosisReport(
            failure_detected=True,
            fault_code=top_code,
            failure_category=cat,
            likely_root_cause=root_cause,
            supporting_evidence=supporting_evidence,
            inferred_causes=[f"{top_code}: {root_cause}"],
            timestamp=tloc.onset_timestamp if tloc.onset_timestamp is not None else observations[-1].timestamp,
            onset_step=tloc.onset_step,
            severity=sev,
            confidence=round(confidence, 4),
            abstain=abstain,
            sample_impact=sample_impact,
            recommended_next_action=rec_action,
            causal_graph=graph.to_dict(),
            temporal_localization=asdict(tloc),
        )
