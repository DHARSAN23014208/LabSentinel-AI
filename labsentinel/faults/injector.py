"""Reproducible fault injection engine for MuJoCo physics, perception, and process state."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
import mujoco
import numpy as np

from labsentinel.faults.catalog import FAULT_CATALOG, Severity
from labsentinel.perception.observer import MultimodalObserver
from labsentinel.sim.process_engine import ProcessStateEngine
from labsentinel.sim.robot_control import RobotController


@dataclass
class FaultInjectionConfig:
    fault_code: str
    severity: Severity = Severity.MEDIUM
    trigger_step: int = 2
    target_sample_id: str = "VIAL_01"
    seed: int = 42
    compound_secondary_code: Optional[str] = None


@dataclass
class FaultGroundTruth:
    fault_code: str
    severity: str
    trigger_step: int
    trigger_timestamp: float
    target_sample_id: str
    compound_codes: List[str] = field(default_factory=list)
    injected: bool = False


class FaultInjector:
    """Applies deterministic, seeded faults across MuJoCo, vision, and process state."""

    def __init__(self, config: FaultInjectionConfig) -> None:
        if config.fault_code not in FAULT_CATALOG:
            raise ValueError(f"Unknown fault code: {config.fault_code}")
        self.config = config
        self.rng = np.random.default_rng(config.seed)
        self.ground_truth = FaultGroundTruth(
            fault_code=config.fault_code,
            severity=config.severity.value,
            trigger_step=config.trigger_step,
            trigger_timestamp=-1.0,
            target_sample_id=config.target_sample_id,
            compound_codes=[config.fault_code] + ([config.compound_secondary_code] if config.compound_secondary_code else []),
        )
        self.duplicate_task_triggered = False
        self.wrong_destination_override: Optional[str] = None
        self.force_recovery_fail = False

    def _sev_scale(self) -> float:
        return {Severity.LOW: 0.6, Severity.MEDIUM: 1.0, Severity.HIGH: 1.6}[self.config.severity]

    def maybe_inject(
        self,
        step_idx: int,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        controller: RobotController,
        observer: MultimodalObserver,
        process_engine: ProcessStateEngine,
    ) -> bool:
        """Inject fault if step_idx >= trigger_step and not yet injected."""
        if self.ground_truth.injected or step_idx < self.config.trigger_step:
            return False

        self.ground_truth.injected = True
        self.ground_truth.trigger_timestamp = float(data.time)
        codes = [self.config.fault_code]
        if self.config.fault_code == "F17":
            codes = ["F03", "F06"]
        elif self.config.compound_secondary_code:
            codes.append(self.config.compound_secondary_code)

        for code in codes:
            self._apply_single(code, model, data, controller, observer, process_engine)
        return True

    def _apply_single(
        self,
        code: str,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        controller: RobotController,
        observer: MultimodalObserver,
        process_engine: ProcessStateEngine,
    ) -> None:
        scale = self._sev_scale()
        body_name = self.config.target_sample_id.lower()

        if code == "F01":  # Camera occlusion
            observer.force_camera_occluded = True
        elif code == "F02":  # Wrong container ID
            observer.vision_noise_xy = np.array([0.08 * scale, 0.0], dtype=float)
        elif code == "F03":  # Object position error
            observer.vision_noise_xy = np.array([0.045 * scale, -0.035 * scale], dtype=float)
            self._nudge_body(model, data, body_name, [0.035 * scale, -0.025 * scale, 0.0])
        elif code == "F04":  # Failed grasp
            controller.force_gripper_open = True
            controller.set_gripper(closed=False, steps=15)
        elif code == "F05":  # Gripper slip
            controller.slip_fault_active = True
            controller.set_gripper(closed=False, steps=10)
            self._nudge_body(model, data, body_name, [0.0, 0.03 * scale, -0.02])
        elif code == "F06":  # Dropped sample
            controller.set_gripper(closed=False, steps=10)
            self._nudge_body(model, data, body_name, [0.04, -0.04, 0.02])
            process_engine.mark_dropped(self.config.target_sample_id, "F06_dropped_sample")
        elif code == "F07":  # Joint obstruction
            controller.joint_bias = np.array([0.0, 0.35 * scale, -0.30 * scale, 0.0, 0.0])
        elif code == "F08":  # Calibration offset
            controller.calibration_offset = np.array([0.04 * scale, 0.03 * scale, 0.0])
        elif code == "F09":  # Unexpected collision
            controller.calibration_offset = np.array([0.0, 0.0, -0.09 * scale])
        elif code == "F10":  # Dispensing under-delivery
            process_engine.dispense_scale = max(0.25, 0.72 - 0.22 * scale)
        elif code == "F11":  # Sensor drift
            process_engine.spectrometer_drift_au = 0.22 * scale
        elif code == "F12":  # Instrument comm failure
            process_engine.dispenser_comm_ok = False
        elif code == "F13":  # Wrong destination
            self.wrong_destination_override = "inspection"
        elif code == "F14":  # Incomplete mixing
            process_engine.mixer_rpm = 140.0 / scale
        elif code == "F15":  # Duplicate task execution
            self.duplicate_task_triggered = True
        elif code == "F16":  # Camera & sensor disagreement
            observer.vision_noise_xy = np.array([0.09 * scale, 0.07 * scale], dtype=float)
        elif code == "F18":  # Failed recovery attempt
            observer.vision_noise_xy = np.array([0.05 * scale, 0.0], dtype=float)
            self.force_recovery_fail = True

    @staticmethod
    def _nudge_body(model: mujoco.MjModel, data: mujoco.MjData, body_name: str, delta_xyz: List[float]) -> None:
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        if bid < 0:
            return
        jadr = model.body_jntadr[bid]
        if jadr >= 0 and model.jnt_type[jadr] == mujoco.mjtJoint.mjJNT_FREE:
            qadr = model.jnt_qposadr[jadr]
            data.qpos[qadr : qadr + 3] += np.array(delta_xyz, dtype=float)
            mujoco.mj_forward(model, data)
