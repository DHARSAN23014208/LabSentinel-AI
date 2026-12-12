"""Central configuration for LabSentinel AI."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
DB_PATH = Path(os.environ.get("LABSENTINEL_DB_PATH", str(DATA_DIR / "labsentinel_ledger.db")))
DATASET_DIR = DATA_DIR / "tracesafe_lab"
MODELS_DIR = ARTIFACTS_DIR / "models"

WORKBENCH_Z = 0.75
ARM_BASE_POS = (0.0, 0.0, WORKBENCH_Z)

# Station coordinates (x, y, surface_z) in world frame (meters)
STATIONS: Dict[str, Tuple[float, float, float]] = {
    "storage": (-0.36, 0.24, WORKBENCH_Z + 0.025),
    "dispensing": (0.00, 0.38, WORKBENCH_Z + 0.025),
    "mixing": (0.36, 0.24, WORKBENCH_Z + 0.025),
    "inspection": (0.36, -0.20, WORKBENCH_Z + 0.025),
    "quarantine": (-0.36, -0.22, WORKBENCH_Z + 0.025),
    "pipette_dock": (-0.22, 0.38, WORKBENCH_Z + 0.025),
}

# Sample container definitions: id -> (body_name, color_name, rgb, initial_station, slot_offset)
CONTAINER_SPECS = {
    "VIAL_01": {
        "body": "vial_01",
        "kind": "vial",
        "color": "red",
        "rgba": (0.85, 0.18, 0.18, 1.0),
        "station": "storage",
        "offset": (-0.04, 0.03, 0.045),
        "initial_volume_ul": 500.0,
        "reagent": "Reagent_A_HCl_0.1M",
    },
    "VIAL_02": {
        "body": "vial_02",
        "kind": "vial",
        "color": "blue",
        "rgba": (0.16, 0.42, 0.88, 1.0),
        "station": "storage",
        "offset": (0.04, 0.03, 0.045),
        "initial_volume_ul": 500.0,
        "reagent": "Reagent_B_NaOH_0.1M",
    },
    "VIAL_03": {
        "body": "vial_03",
        "kind": "vial",
        "color": "green",
        "rgba": (0.16, 0.74, 0.34, 1.0),
        "station": "storage",
        "offset": (0.0, -0.04, 0.045),
        "initial_volume_ul": 350.0,
        "reagent": "Indicator_Phenolphthalein",
    },
    "TUBE_01": {
        "body": "tube_01",
        "kind": "test_tube",
        "color": "amber",
        "rgba": (0.92, 0.62, 0.12, 1.0),
        "station": "dispensing",
        "offset": (-0.04, 0.0, 0.055),
        "initial_volume_ul": 0.0,
        "reagent": "Target_Mix_1",
    },
    "BEAKER_01": {
        "body": "beaker_01",
        "kind": "beaker",
        "color": "cyan",
        "rgba": (0.18, 0.78, 0.86, 0.85),
        "station": "mixing",
        "offset": (0.0, 0.0, 0.045),
        "initial_volume_ul": 200.0,
        "reagent": "Buffer_PBS",
    },
}


@dataclass(frozen=True)
class SafetyLimits:
    """Deterministic physical & operational safety boundaries."""

    max_joint_vel_rad_s: float = 2.8
    max_contact_force_n: float = 45.0
    max_ee_workspace_radius_m: float = 0.68
    min_ee_z_m: float = WORKBENCH_Z + 0.015
    max_retries_per_step: int = 2
    step_timeout_s: float = 12.0
    abstention_confidence_threshold: float = 0.58
    auto_quarantine_drop_z_m: float = WORKBENCH_Z + 0.08
    # Grasp confirmation, runtime slip monitoring, and placement verification thresholds
    grasp_confirm_min_finger_force_n: float = 0.25
    grasp_min_opening_m: float = 0.022
    grasp_max_opening_m: float = 0.038
    grasp_settle_steps: int = 160
    slip_max_relative_displacement_m: float = 0.015
    slip_min_finger_force_n: float = 0.20
    slip_min_sample_z_m: float = WORKBENCH_Z + 0.025
    slip_debounce_steps: int = 5
    place_max_sample_xy_error_m: float = 0.08
    place_min_detachment_opening_m: float = 0.040
    place_max_detachment_force_n: float = 0.15


SAFETY_LIMITS = SafetyLimits()
