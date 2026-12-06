"""Catalog of all 18 LabSentinel AI failure scenarios (F01..F18)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict, List


class Severity(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


class FailureCategory(str, Enum):
    PERCEPTION = "PERCEPTION"
    GRASPING = "GRASPING"
    MOTION = "MOTION"
    INSTRUMENT = "INSTRUMENT"
    LOGIC = "LOGIC"
    COMPOUND = "COMPOUND"


@dataclass(frozen=True)
class FaultDefinition:
    code: str
    name: str
    category: FailureCategory
    description: str
    recoverable: bool
    default_sample_impact: str
    primary_signals: List[str]


FAULT_CATALOG: Dict[str, FaultDefinition] = {
    "F01": FaultDefinition("F01", "Camera occlusion", FailureCategory.PERCEPTION, "Overhead or wrist camera view obscured by debris or lighting loss.", True, "SUSPECT", ["vision_occluded", "vision_occlusion_score"]),
    "F02": FaultDefinition("F02", "Wrong container identification", FailureCategory.PERCEPTION, "Vision/ID pipeline misidentifies target vial color or label.", True, "SUSPECT", ["camera_sensor_disagreement_m", "vision_detections"]),
    "F03": FaultDefinition("F03", "Object position error", FailureCategory.PERCEPTION, "Container localized with spatial offset relative to true pose.", True, "SUSPECT", ["camera_sensor_disagreement_m", "touch_forces"]),
    "F04": FaultDefinition("F04", "Failed grasp", FailureCategory.GRASPING, "Gripper closes without capturing target container.", True, "VALID", ["touch_left", "touch_right", "gripper_opening"]),
    "F05": FaultDefinition("F05", "Gripper slip", FailureCategory.GRASPING, "Container slips inside gripper jaws during transport.", True, "SUSPECT", ["touch_left", "touch_right", "container_z"]),
    "F06": FaultDefinition("F06", "Dropped sample", FailureCategory.GRASPING, "Container falls onto workbench or floor during transport.", False, "INVALID", ["container_z", "max_contact_force", "touch_forces"]),
    "F07": FaultDefinition("F07", "Joint obstruction", FailureCategory.MOTION, "Arm joint encounters physical obstruction or torque stall.", True, "SUSPECT", ["joint_vel", "max_contact_force", "ee_tracking_error"]),
    "F08": FaultDefinition("F08", "Calibration offset", FailureCategory.MOTION, "Kinematic calibration drift shifts end-effector target.", True, "SUSPECT", ["ee_tracking_error", "camera_sensor_disagreement_m"]),
    "F09": FaultDefinition("F09", "Unexpected collision", FailureCategory.MOTION, "High-force impact with workbench or station hardware.", False, "QUARANTINED", ["max_contact_force", "joint_vel"]),
    "F10": FaultDefinition("F10", "Dispensing under-delivery", FailureCategory.INSTRUMENT, "Liquid dispenser delivers less than commanded volume.", True, "INVALID", ["dispenser_flow_ul_s", "balance_mass_g"]),
    "F11": FaultDefinition("F11", "Sensor drift", FailureCategory.INSTRUMENT, "Spectrometer or balance exhibits progressive baseline drift.", True, "SUSPECT", ["spectrometer_au", "spectrometer_status"]),
    "F12": FaultDefinition("F12", "Instrument communication failure", FailureCategory.INSTRUMENT, "Dispenser or spectrometer stops responding (timeout).", False, "QUARANTINED", ["dispenser_status", "spectrometer_status"]),
    "F13": FaultDefinition("F13", "Wrong destination", FailureCategory.LOGIC, "Sample placed at incorrect station relative to protocol.", True, "SUSPECT", ["container_xy", "protocol_target"]),
    "F14": FaultDefinition("F14", "Incomplete mixing", FailureCategory.LOGIC, "Mixer stops early or below required RPM, leaving inhomogeneous sample.", True, "SUSPECT", ["mixer_rpm", "mixed_fraction"]),
    "F15": FaultDefinition("F15", "Duplicate task execution", FailureCategory.LOGIC, "Orchestrator attempts to re-execute an already completed step.", True, "SUSPECT", ["duplicate_op_flag"]),
    "F16": FaultDefinition("F16", "Camera and sensor disagreement", FailureCategory.PERCEPTION, "Overhead vision disagrees with tactile/kinematic localization.", True, "SUSPECT", ["camera_sensor_disagreement_m"]),
    "F17": FaultDefinition("F17", "Cascading failures", FailureCategory.COMPOUND, "Initial perception/motion fault triggers secondary grasp or drop failure.", False, "INVALID", ["multiple_anomalies"]),
    "F18": FaultDefinition("F18", "Failed recovery attempt", FailureCategory.COMPOUND, "Recovery action fails to restore nominal state within retry limit.", False, "QUARANTINED", ["recovery_failed", "retry_exhausted"]),
}
