"""End-to-end closed-loop LabSentinel AI experiment orchestrator."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional
import uuid

from labsentinel.config import DB_PATH, STATIONS
from labsentinel.faults.catalog import Severity
from labsentinel.faults.injector import FaultInjectionConfig, FaultInjector
from labsentinel.integrity.ledger import IntegrityLedger, SampleState
from labsentinel.intelligence.diagnoser import DiagnosisReport, FailureDiagnoser
from labsentinel.perception.observer import MultimodalObservation, MultimodalObserver
from labsentinel.recovery.engine import RecoveryEngine, RecoveryOutcome
from labsentinel.recovery.verifier import IndependentVerifier, VerificationResult
from labsentinel.safety.supervisor import SafetyEvaluation, SafetySupervisor
from labsentinel.sim.lab_scene import compile_lab_model
from labsentinel.sim.process_engine import ProcessStateEngine
from labsentinel.sim.robot_control import RobotController


@dataclass
class EpisodeResult:
    run_id: str
    seed: int
    fault_code: Optional[str]
    severity: Optional[str]
    observations_count: int
    diagnosis: Dict[str, Any]
    safety_evaluation: Optional[Dict[str, Any]]
    recovery_outcome: Optional[Dict[str, Any]]
    verification_result: Dict[str, Any]
    final_samples: List[Dict[str, Any]]
    audit_trail: List[Dict[str, Any]]
    timeline: List[Dict[str, Any]]


class LabSentinelOrchestrator:
    """Runs a complete autonomous laboratory episode with closed-loop self-healing."""

    def __init__(
        self,
        db_path: Path | str = DB_PATH,
        diagnoser: Optional[FailureDiagnoser] = None,
        enable_renderer: bool = True,
    ) -> None:
        self.ledger = IntegrityLedger(db_path=db_path)
        self.diagnoser = diagnoser or FailureDiagnoser()
        self.supervisor = SafetySupervisor()
        self.recovery_engine = RecoveryEngine()
        self.verifier = IndependentVerifier()
        self.enable_renderer = enable_renderer

    def run_episode(
        self,
        fault_code: Optional[str] = None,
        severity: Severity = Severity.MEDIUM,
        trigger_step: int = 2,
        seed: int = 42,
        position_jitter_m: float = 0.005,
        compound_secondary_code: Optional[str] = None,
        run_id: Optional[str] = None,
    ) -> EpisodeResult:
        run_id = run_id or f"run_{uuid.uuid4().hex[:10]}"
        self.supervisor.reset()
        self.ledger.init_run_samples(run_id)

        model, data = compile_lab_model(seed=seed, position_jitter_m=position_jitter_m)
        controller = RobotController(model, data)
        process_engine = ProcessStateEngine(seed=seed)
        observer = MultimodalObserver(model, data, controller, process_engine, enable_renderer=self.enable_renderer)

        injector: Optional[FaultInjector] = None
        if fault_code is not None:
            injector = FaultInjector(
                FaultInjectionConfig(
                    fault_code=fault_code,
                    severity=severity,
                    trigger_step=trigger_step,
                    target_sample_id="VIAL_01",
                    seed=seed,
                    compound_secondary_code=compound_secondary_code,
                )
            )

        timeline: List[Dict[str, Any]] = []
        dup_flags: List[bool] = []
        rec_fail_flags: List[bool] = []
        motion_fail_flags: List[bool] = []
        expected_xys: List[Optional[tuple[float, float]]] = []
        step_idx = 0

        def record_step(
            stage_name: str,
            motion_failed: bool = False,
            expected_xy: Optional[tuple[float, float]] = None,
        ) -> MultimodalObservation:
            nonlocal step_idx
            if injector is not None:
                injected_now = injector.maybe_inject(step_idx, model, data, controller, observer, process_engine)
                if injected_now:
                    timeline.append({"step": step_idx, "time": float(data.time), "event": f"FAULT_INJECTED:{fault_code}"})
            obs = observer.observe(step_idx=step_idx, active_sample_id="TUBE_01", capture_vision=self.enable_renderer)
            dup_flags.append(bool(injector and injector.duplicate_task_triggered))
            rec_fail_flags.append(bool(injector and injector.force_recovery_fail))
            motion_fail_flags.append(motion_failed)
            expected_xys.append(expected_xy)
            timeline.append({"step": step_idx, "time": obs.timestamp, "event": stage_name})
            step_idx += 1
            return obs

        # Stage 0: Initial baseline observation
        record_step("BASELINE_OBSERVATION")

        # Allow trigger_step == 1 faults to take effect prior to Stage 1 pick-and-place
        if injector is not None and trigger_step <= 1:
            if injector.maybe_inject(1, model, data, controller, observer, process_engine):
                timeline.append({"step": step_idx, "time": float(data.time), "event": f"FAULT_INJECTED:{fault_code}"})

        # Stage 1: Pick VIAL_01 from storage and transport to dispensing (or wrong dest if F13)
        dest_station = "dispensing"
        if injector and injector.wrong_destination_override:
            dest_station = injector.wrong_destination_override
        r_pick = controller.pick_and_place("vial_01", dest_station, place_offset=(0.04, -0.02, 0.045))
        self.ledger.record_operation(
            run_id,
            "VIAL_01",
            "PICK_AND_PLACE",
            "RobotController",
            new_location=dest_station,
            details={"success": r_pick.success, "max_contact_force": r_pick.max_contact_force},
        )
        record_step("PICK_AND_PLACE_VIAL_01", motion_failed=not r_pick.success, expected_xy=STATIONS["dispensing"][:2])

        # Stage 2: Dispense reagent from VIAL_01 into TUBE_01
        disp_vol = process_engine.dispense("TUBE_01", target_volume_ul=150.0, source_id="VIAL_01")
        self.ledger.record_operation(
            run_id,
            "TUBE_01",
            "DISPENSE",
            "ProcessEngine",
            new_volume_ul=process_engine.containers["TUBE_01"].current_volume_ul,
            details={"dispensed_ul": disp_vol, "target_ul": 150.0},
        )
        record_step("DISPENSE_REAGENT", expected_xy=STATIONS["dispensing"][:2])

        # Stage 3: Transfer TUBE_01 to mixing and mix (clear of BEAKER_01 at mixing center)
        r_mix_move = controller.pick_and_place("tube_01", "mixing", place_offset=(-0.06, -0.04, 0.055))
        mixed_frac = process_engine.mix("TUBE_01", duration_s=2.0, target_rpm=600.0)
        self.ledger.record_operation(
            run_id,
            "TUBE_01",
            "MIX",
            "ProcessEngine",
            new_location="mixing",
            details={"mixed_fraction": mixed_frac, "move_ok": r_mix_move.success},
        )
        record_step("MIX_SAMPLE", motion_failed=not r_mix_move.success, expected_xy=STATIONS["dispensing"][:2])

        # Stage 4: Diagnose using multimodal evidence
        diagnosis = self.diagnoser.diagnose_sequence(
            observer.history,
            duplicate_flags=dup_flags,
            recovery_failed_flags=rec_fail_flags,
            motion_failed_flags=motion_fail_flags,
            expected_station_xys=expected_xys,
        )

        safety_eval: Optional[SafetyEvaluation] = None
        recovery_outcome: Optional[RecoveryOutcome] = None

        if diagnosis.failure_detected:
            timeline.append({"step": step_idx, "time": float(data.time), "event": f"FAILURE_DIAGNOSED:{diagnosis.fault_code}"})
            peak_force = max(o.max_contact_force for o in observer.history)
            safety_eval = self.supervisor.evaluate_recovery(
                run_id=run_id,
                diagnosis=diagnosis,
                current_sample_state=SampleState.VALID,
                max_contact_force=peak_force,
                elapsed_s=float(data.time),
            )
            timeline.append({"step": step_idx, "time": float(data.time), "event": f"SAFETY_DECISION:{safety_eval.decision.value}"})

            recovery_outcome = self.recovery_engine.execute(
                run_id=run_id,
                diagnosis=diagnosis,
                safety_eval=safety_eval,
                controller=controller,
                observer=observer,
                process_engine=process_engine,
                ledger=self.ledger,
                target_sample_id="VIAL_01",
                injector=injector,
            )
            timeline.append({"step": step_idx, "time": float(data.time), "event": f"RECOVERY_OUTCOME:{recovery_outcome.recovery_domain}"})

        # Stage 5: Independent verification (always runs)
        verification = self.verifier.verify(
            run_id=run_id,
            observer=observer,
            process_engine=process_engine,
            ledger=self.ledger,
            recovery_outcome=recovery_outcome,
            target_sample_id="VIAL_01",
        )
        timeline.append({"step": step_idx, "time": float(data.time), "event": f"VERIFIED:{verification.final_sample_state}"})

        return EpisodeResult(
            run_id=run_id,
            seed=seed,
            fault_code=fault_code,
            severity=severity.value if fault_code else None,
            observations_count=len(observer.history),
            diagnosis=asdict(diagnosis),
            safety_evaluation=safety_eval.to_dict() if safety_eval else None,
            recovery_outcome=recovery_outcome.to_dict() if recovery_outcome else None,
            verification_result=verification.to_dict(),
            final_samples=self.ledger.get_samples(run_id),
            audit_trail=self.ledger.get_audit_trail(run_id),
            timeline=timeline,
        )
