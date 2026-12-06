"""Independent post-recovery verification module.

Verifies recovery outcomes using fresh sensor/process observations independently
of the RecoveryEngine that executed the recovery.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List

from labsentinel.integrity.ledger import IntegrityLedger, SampleState
from labsentinel.intelligence.detectors import RuleBasedDetector
from labsentinel.perception.observer import MultimodalObserver
from labsentinel.recovery.engine import RecoveryOutcome
from labsentinel.sim.process_engine import ProcessStateEngine


@dataclass
class VerificationResult:
    verified: bool
    experiment_valid: bool
    final_sample_state: str
    checks_passed: List[str]
    checks_failed: List[str]
    details: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class IndependentVerifier:
    """Independently verifies robot, equipment, sample, and experiment state post-recovery."""

    def __init__(self) -> None:
        self.rule_detector = RuleBasedDetector()

    def verify(
        self,
        run_id: str,
        observer: MultimodalObserver,
        process_engine: ProcessStateEngine,
        ledger: IntegrityLedger,
        recovery_outcome: Optional[RecoveryOutcome] = None,
        target_sample_id: str = "VIAL_01",
    ) -> VerificationResult:
        # Capture fresh independent observation
        fresh_obs = observer.observe(step_idx=len(observer.history), active_sample_id="TUBE_01", capture_vision=True)
        hits = self.rule_detector.evaluate(fresh_obs)

        passed: List[str] = []
        failed: List[str] = []

        # 1. Perception & Robot check
        if not fresh_obs.vision_occluded and fresh_obs.camera_sensor_disagreement_m <= 0.040:
            passed.append("vision_localization_consistent")
        else:
            failed.append("vision_localization_inconsistent")

        if fresh_obs.max_contact_force <= 45.0:
            passed.append("contact_force_nominal")
        else:
            failed.append("contact_force_elevated")

        # 2. Instrument check
        inst = fresh_obs.instrument_readings
        if inst.get("dispenser_status") == "OK" and inst.get("spectrometer_status") == "OK":
            passed.append("instruments_nominal")
        else:
            failed.append(f"instrument_status_{inst.get('dispenser_status')}_{inst.get('spectrometer_status')}")

        # 3. Sample integrity check
        pstate = process_engine.containers.get(target_sample_id)
        if pstate and not pstate.contaminated and not pstate.dropped:
            passed.append("sample_uncontaminated")
        else:
            failed.append("sample_contaminated_or_dropped")

        # Determine final sample state
        if recovery_outcome and recovery_outcome.quarantined:
            final_state = SampleState.INVALID if (pstate and pstate.dropped) else SampleState.QUARANTINED
            verified = True  # Safe containment verified, though experiment is invalid
            exp_valid = False
        elif len(failed) == 0 and len(hits) == 0 and (recovery_outcome is None or recovery_outcome.execution_ok):
            final_state = SampleState.VERIFIED
            verified = True
            exp_valid = True
        else:
            final_state = SampleState.SUSPECT
            verified = False
            exp_valid = False

        ledger.record_operation(
            run_id,
            target_sample_id,
            "INDEPENDENT_VERIFICATION",
            "IndependentVerifier",
            new_state=final_state,
            process_completed=exp_valid,
            details={"passed": passed, "failed": failed, "experiment_valid": exp_valid},
        )

        return VerificationResult(
            verified=verified,
            experiment_valid=exp_valid,
            final_sample_state=final_state.value,
            checks_passed=passed,
            checks_failed=failed,
            details={"fresh_timestamp": fresh_obs.timestamp},
        )
