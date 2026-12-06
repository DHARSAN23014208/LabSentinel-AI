"""Verified recovery-action library separated into Robot, Equipment, Sample, and Experiment."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional
import numpy as np

from labsentinel.config import STATIONS
from labsentinel.faults.injector import FaultInjector
from labsentinel.integrity.ledger import IntegrityLedger, SampleState
from labsentinel.intelligence.diagnoser import DiagnosisReport
from labsentinel.perception.observer import MultimodalObserver
from labsentinel.safety.supervisor import SafetyDecisionType, SafetyEvaluation
from labsentinel.sim.process_engine import ProcessStateEngine
from labsentinel.sim.robot_control import RobotController


@dataclass
class RecoveryOutcome:
    attempted: bool
    action: str
    recovery_domain: str  # ROBOT | EQUIPMENT | SAMPLE | ESCALATION
    execution_ok: bool
    escalated_to_human: bool
    quarantined: bool
    details: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class RecoveryEngine:
    """Executes safety-approved recovery actions across robot, equipment, and sample layers."""

    def execute(
        self,
        run_id: str,
        diagnosis: DiagnosisReport,
        safety_eval: SafetyEvaluation,
        controller: RobotController,
        observer: MultimodalObserver,
        process_engine: ProcessStateEngine,
        ledger: IntegrityLedger,
        target_sample_id: str = "VIAL_01",
        injector: Optional[FaultInjector] = None,
    ) -> RecoveryOutcome:
        action = diagnosis.recommended_next_action

        if not safety_eval.allowed:
            if safety_eval.decision == SafetyDecisionType.EMERGENCY_STOP:
                controller.controlled_stop()
                ledger.record_operation(
                    run_id,
                    target_sample_id,
                    "SAFETY_E_STOP",
                    "SafetySupervisor",
                    new_state=SampleState.QUARANTINED,
                    contaminated=True,
                    details={"reasons": safety_eval.reasons},
                )
            else:
                ledger.record_operation(
                    run_id,
                    target_sample_id,
                    "HUMAN_ESCALATION",
                    "SafetySupervisor",
                    new_state=SampleState.SUSPECT,
                    details={"reasons": safety_eval.reasons},
                )
            return RecoveryOutcome(
                attempted=False,
                action=action,
                recovery_domain="ESCALATION",
                execution_ok=False,
                escalated_to_human=True,
                quarantined=safety_eval.decision == SafetyDecisionType.EMERGENCY_STOP,
                details={"reasons": safety_eval.reasons},
            )

        # Simulate F18 (Failed recovery attempt) if injected
        if injector is not None and injector.force_recovery_fail:
            ledger.record_operation(
                run_id,
                target_sample_id,
                "RECOVERY_FAILED",
                "RecoveryEngine",
                new_state=SampleState.QUARANTINED,
                details={"fault": diagnosis.fault_code, "action": action},
            )
            return RecoveryOutcome(
                attempted=True,
                action=action,
                recovery_domain="ESCALATION",
                execution_ok=False,
                escalated_to_human=True,
                quarantined=True,
                details={"reason": "F18 simulated recovery failure"},
            )

        # 1. Sample Integrity Recovery (quarantine & stop)
        if safety_eval.decision == SafetyDecisionType.QUARANTINE_AND_ESCALATE or diagnosis.fault_code in ("F06", "F10", "F12", "F17"):
            controller.controlled_stop()
            new_state = SampleState.INVALID if diagnosis.fault_code in ("F06", "F10", "F17") else SampleState.QUARANTINED
            ledger.record_operation(
                run_id,
                target_sample_id,
                "SAMPLE_QUARANTINED",
                "RecoveryEngine",
                new_location="quarantine",
                new_state=new_state,
                contaminated=diagnosis.fault_code in ("F06", "F17"),
                details={"fault_code": diagnosis.fault_code, "action": action},
            )
            return RecoveryOutcome(
                attempted=True,
                action=action,
                recovery_domain="SAMPLE",
                execution_ok=True,
                escalated_to_human=True,
                quarantined=True,
                details={"quarantined_sample": target_sample_id, "state": new_state.value},
            )

        # 2. Robot Recovery (re-localize, retract/reposition, recalibrate, return to station)
        if diagnosis.fault_code in ("F01", "F02", "F03", "F04", "F05", "F07", "F08", "F13", "F16"):
            observer.force_camera_occluded = False
            observer.vision_noise_xy[:] = 0.0
            controller.force_gripper_open = False
            controller.slip_fault_active = False
            controller.calibration_offset[:] = 0.0
            controller.joint_bias[:] = 0.0

            # Retract arm safely to neutral hover
            ee_now = controller.get_ee_position()
            safe_hover = np.array([ee_now[0], ee_now[1], max(ee_now[2] + 0.08, 0.94)])
            r_up = controller.move_to_position(safe_hover, max_steps=260, tol=0.025)

            # Re-localize target sample from true physics / tactile check & complete transfer if needed
            body_name = target_sample_id.lower()
            cur_pos = controller.get_body_position(body_name)
            disp_xy = STATIONS["dispensing"][:2]
            already_at_disp = float(np.hypot(cur_pos[0] - disp_xy[0], cur_pos[1] - disp_xy[1])) < 0.12
            if already_at_disp:
                pick_ok = True
            else:
                r_pick = controller.pick_and_place(body_name, "dispensing", place_offset=(0.04, 0.0, 0.045))
                pick_ok = r_pick.success
            ledger.record_operation(
                run_id,
                target_sample_id,
                "ROBOT_RECOVERY_EXECUTED",
                "RecoveryEngine",
                new_location="dispensing",
                new_state=SampleState.SUSPECT,
                details={"action": action, "hover_ok": r_up.success, "relocalize_pick_ok": pick_ok},
            )
            return RecoveryOutcome(
                attempted=True,
                action=action,
                recovery_domain="ROBOT",
                execution_ok=bool(r_up.success and pick_ok),
                escalated_to_human=False,
                quarantined=False,
                details={"relocalize_pick_ok": pick_ok},
            )

        # 3. Equipment / Logic Recovery (reconcile drift, re-mix, reject duplicate)
        if diagnosis.fault_code == "F11":
            process_engine.spectrometer_drift_au = 0.0
            ledger.record_operation(run_id, target_sample_id, "EQUIPMENT_RECALIBRATED", "RecoveryEngine", details={"action": action})
            return RecoveryOutcome(True, action, "EQUIPMENT", True, False, False, {"drift_cleared": True})

        if diagnosis.fault_code == "F14":
            mixed = process_engine.mix("TUBE_01", duration_s=2.5, target_rpm=650.0)
            ledger.record_operation(run_id, "TUBE_01", "EQUIPMENT_REMIXED", "RecoveryEngine", details={"mixed_fraction": mixed})
            return RecoveryOutcome(True, action, "EQUIPMENT", mixed >= 0.85, False, False, {"mixed_fraction": mixed})

        if diagnosis.fault_code == "F15":
            ledger.record_operation(run_id, target_sample_id, "DUPLICATE_REJECTED", "RecoveryEngine", details={"action": action})
            return RecoveryOutcome(True, action, "EXPERIMENT", True, False, False, {"duplicate_blocked": True})

        return RecoveryOutcome(False, action, "ESCALATION", False, True, False, {"reason": "Unhandled fault code"})
