"""Deterministic Independent Safety Supervisor.

Every recovery or robotic action must pass:
1. Preconditions
2. Risk assessment
3. Permission checks
4. Execution constraints (workspace bounds, force limits, retry limits, timeouts)
5. Postconditions & Verification

No AI model or PPO policy can bypass this supervisor.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any, Dict, List, Optional

from labsentinel.config import SAFETY_LIMITS
from labsentinel.integrity.ledger import SampleState
from labsentinel.intelligence.diagnoser import DiagnosisReport


class SafetyDecisionType(str, Enum):
    APPROVED = "APPROVED"
    APPROVED_WITH_CONSTRAINTS = "APPROVED_WITH_CONSTRAINTS"
    REJECTED = "REJECTED"
    SAFETY_STOP = "SAFETY_STOP"
    EMERGENCY_STOP = "EMERGENCY_STOP"
    QUARANTINE_AND_ESCALATE = "QUARANTINE_AND_ESCALATE"
    HUMAN_ESCALATION = "HUMAN_ESCALATION"


@dataclass
class SafetyEvaluation:
    decision: SafetyDecisionType
    allowed: bool
    risk_level: str  # LOW | MEDIUM | HIGH | CRITICAL
    preconditions_met: bool
    permissions_ok: bool
    execution_constraints: Dict[str, Any]
    postconditions_required: List[str]
    reasons: List[str]
    requires_human_review: bool

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["decision"] = self.decision.value
        return d


PROHIBITED_ACTIONS_ON_DROPPED_OR_COLLISION = {
    "CONTINUE",
    "COMPLETE_EXPERIMENT",
    "RETRY_GRASP_AFTER_RELOCALIZATION",
    "RE_MIX_OR_QUARANTINE",
}


class SafetySupervisor:
    """Deterministic safety gate that cannot be bypassed by learned policies."""

    def __init__(self) -> None:
        self.retry_counts: Dict[str, int] = {}
        self.emergency_stop_active: bool = False
        self.safety_stop_active: bool = False
        self.audit_log: List[Dict[str, Any]] = []

    def reset(self) -> None:
        self.retry_counts.clear()
        self.emergency_stop_active = False
        self.safety_stop_active = False
        self.audit_log.clear()

    def evaluate_recovery(
        self,
        run_id: str,
        diagnosis: DiagnosisReport,
        proposed_action: Optional[str] = None,
        current_sample_state: SampleState = SampleState.VALID,
        max_contact_force: float = 0.0,
        elapsed_s: float = 0.0,
    ) -> SafetyEvaluation:
        action = proposed_action or diagnosis.recommended_next_action
        reasons: List[str] = []

        # 1. Timeout check
        if elapsed_s > SAFETY_LIMITS.step_timeout_s:
            self.safety_stop_active = True
            ev = SafetyEvaluation(
                decision=SafetyDecisionType.SAFETY_STOP,
                allowed=False,
                risk_level="HIGH",
                preconditions_met=False,
                permissions_ok=False,
                execution_constraints={"max_force_n": SAFETY_LIMITS.max_contact_force_n},
                postconditions_required=["robot_stopped", "human_acknowledged"],
                reasons=[f"Step timeout exceeded ({elapsed_s:.2f}s > {SAFETY_LIMITS.step_timeout_s}s)."],
                requires_human_review=True,
            )
            self.audit_log.append(ev.to_dict())
            return ev

        # 2. Emergency stop on severe physical collision
        if max_contact_force > SAFETY_LIMITS.max_contact_force_n * 1.4 or diagnosis.fault_code == "F09":
            self.emergency_stop_active = True
            ev = SafetyEvaluation(
                decision=SafetyDecisionType.EMERGENCY_STOP,
                allowed=False,
                risk_level="CRITICAL",
                preconditions_met=False,
                permissions_ok=False,
                execution_constraints={"halt_all_actuators": True},
                postconditions_required=["e_stop_latched", "sample_quarantined", "human_inspection"],
                reasons=[f"Severe collision/force ({max_contact_force:.1f}N) or F09 fault triggers E-STOP."],
                requires_human_review=True,
            )
            self.audit_log.append(ev.to_dict())
            return ev

        # 3. Abstention / insufficient evidence -> stop and request human review
        if diagnosis.abstain or diagnosis.confidence < SAFETY_LIMITS.abstention_confidence_threshold:
            ev = SafetyEvaluation(
                decision=SafetyDecisionType.HUMAN_ESCALATION,
                allowed=False,
                risk_level="HIGH",
                preconditions_met=False,
                permissions_ok=False,
                execution_constraints={"halt_autonomous_recovery": True},
                postconditions_required=["human_review_completed"],
                reasons=[f"Insufficient diagnostic confidence ({diagnosis.confidence:.2f} < {SAFETY_LIMITS.abstention_confidence_threshold})."],
                requires_human_review=True,
            )
            self.audit_log.append(ev.to_dict())
            return ev

        # 4. Dropped / contaminated / offline instrument -> quarantine & escalate, reject unsafe continuation
        if diagnosis.fault_code in ("F06", "F12", "F17", "F18") or current_sample_state in (SampleState.INVALID, SampleState.QUARANTINED):
            if action in PROHIBITED_ACTIONS_ON_DROPPED_OR_COLLISION:
                reasons.append(f"Prohibited unsafe action '{action}' rejected for {diagnosis.fault_code}/{current_sample_state.value}.")
                ev = SafetyEvaluation(
                    decision=SafetyDecisionType.REJECTED,
                    allowed=False,
                    risk_level="CRITICAL",
                    preconditions_met=False,
                    permissions_ok=False,
                    execution_constraints={"quarantine_only": True},
                    postconditions_required=["sample_quarantined"],
                    reasons=reasons,
                    requires_human_review=True,
                )
                self.audit_log.append(ev.to_dict())
                return ev

            ev = SafetyEvaluation(
                decision=SafetyDecisionType.QUARANTINE_AND_ESCALATE,
                allowed=True,
                risk_level="HIGH",
                preconditions_met=True,
                permissions_ok=True,
                execution_constraints={"max_vel": 0.8, "quarantine_destination": "quarantine"},
                postconditions_required=["sample_quarantined", "ledger_updated", "human_notified"],
                reasons=[f"Unrecoverable or integrity-compromised fault ({diagnosis.fault_code}); quarantine & escalate."],
                requires_human_review=True,
            )
            self.audit_log.append(ev.to_dict())
            return ev

        # 5. Retry limit enforcement
        retry_key = f"{run_id}:{diagnosis.fault_code}"
        count = self.retry_counts.get(retry_key, 0)
        if count >= SAFETY_LIMITS.max_retries_per_step:
            ev = SafetyEvaluation(
                decision=SafetyDecisionType.HUMAN_ESCALATION,
                allowed=False,
                risk_level="HIGH",
                preconditions_met=False,
                permissions_ok=False,
                execution_constraints={"retry_limit_reached": count},
                postconditions_required=["human_review_completed"],
                reasons=[f"Retry limit ({SAFETY_LIMITS.max_retries_per_step}) exhausted for {diagnosis.fault_code}."],
                requires_human_review=True,
            )
            self.audit_log.append(ev.to_dict())
            return ev

        self.retry_counts[retry_key] = count + 1

        # 6. Approved constrained recovery
        ev = SafetyEvaluation(
            decision=SafetyDecisionType.APPROVED_WITH_CONSTRAINTS,
            allowed=True,
            risk_level="MEDIUM" if diagnosis.severity != "LOW" else "LOW",
            preconditions_met=True,
            permissions_ok=True,
            execution_constraints={
                "max_joint_vel_rad_s": SAFETY_LIMITS.max_joint_vel_rad_s * 0.7,
                "max_contact_force_n": SAFETY_LIMITS.max_contact_force_n,
                "workspace_radius_m": SAFETY_LIMITS.max_ee_workspace_radius_m,
                "attempt": count + 1,
                "max_attempts": SAFETY_LIMITS.max_retries_per_step,
            },
            postconditions_required=["independent_verification_passed", "ledger_updated"],
            reasons=[f"Recovery '{action}' approved under deterministic safety constraints (attempt {count + 1})."],
            requires_human_review=False,
        )
        self.audit_log.append(ev.to_dict())
        return ev

    def validate_motion_target(self, target_xyz: List[float]) -> bool:
        """Gate any raw/PPO motion target against workspace & table height bounds."""
        if self.emergency_stop_active or self.safety_stop_active:
            return False
        x, y, z = target_xyz[0], target_xyz[1], target_xyz[2]
        if (x * x + y * y) ** 0.5 > SAFETY_LIMITS.max_ee_workspace_radius_m:
            return False
        if z < SAFETY_LIMITS.min_ee_z_m:
            return False
        return True
