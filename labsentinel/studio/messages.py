"""Shared Studio messages for LabSentinel AI 3D Chemical Laboratory."""

import dataclasses
from mujoco.studio import messages


@dataclasses.dataclass(frozen=True)
class LabConfig(messages.Snapshot):
    """UI -> sim: scene & fault parameters."""

    seed: int = 42
    position_jitter_m: float = 0.005
    fault_code: str = "NONE"


@dataclasses.dataclass(frozen=True)
class ResetLabEvent(messages.Event):
    """UI -> sim: reset robot and containers."""


@dataclasses.dataclass(frozen=True)
class StartTransferEvent(messages.Event):
    """UI -> sim: execute scripted autonomous sample-transfer workflow."""

    source_id: str = "VIAL_01"
    dest_station: str = "dispensing"


@dataclasses.dataclass(frozen=True)
class ManualJointCommand(messages.Snapshot):
    """UI -> sim: safety-gated manual joint & gripper targets."""

    manual_enabled: bool = False
    j1_pan: float = 0.0
    j2_lift: float = 0.45
    j3_elbow: float = 0.95
    j4_wrist_pitch: float = 1.74
    j5_wrist_roll: float = 0.0
    j_finger_left: float = 0.0
    j_finger_right: float = 0.0


@dataclasses.dataclass(frozen=True)
class EmergencyStopEvent(messages.Event):
    """UI -> sim: immediate safety stop latching current joint positions."""


@dataclasses.dataclass(frozen=True)
class ResetSafePoseEvent(messages.Event):
    """UI -> sim: clear e-stop and return arm to safe ready pose."""


@dataclasses.dataclass(frozen=True)
class LabTelemetry(messages.Snapshot):
    """sim -> UI: live robot, joint angles, safety, and transfer workflow telemetry."""

    sim_time: float = 0.0
    ee_x: float = 0.0
    ee_y: float = 0.0
    ee_z: float = 0.0
    max_contact_force: float = 0.0
    active_fault: str = "NONE"
    transfer_phase: str = "IDLE"
    last_run_id: str = ""
    last_status: str = "IDLE"
    control_mode: str = "IDLE"  # IDLE | MANUAL | AUTONOMOUS | E_STOP
    safety_message: str = "OK"
    j1_pan: float = 0.0
    j2_lift: float = 0.45
    j3_elbow: float = 0.95
    j4_wrist_pitch: float = 1.74
    j5_wrist_roll: float = 0.0
    j_finger_left: float = 0.0
    j_finger_right: float = 0.0
    gripper_opening: float = 0.056
