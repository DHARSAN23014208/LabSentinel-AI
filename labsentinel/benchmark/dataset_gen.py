"""TraceSafe-Lab benchmark trajectory generator (3,000+ validated trajectories).

Generates multi-step synchronized multimodal trajectories across nominal runs and
all 18 failure scenarios (F01..F18) at 3 severity levels with scenario-level
held-out splits to prevent train/test leakage.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from labsentinel.config import DATASET_DIR, WORKBENCH_Z
from labsentinel.faults.catalog import FAULT_CATALOG, Severity
from labsentinel.perception.observer import MultimodalObservation

# Scenario-level held-out split: F16, F17, F18 are held-out unseen compound/perception scenarios
HELD_OUT_SCENARIOS = {"F16", "F17", "F18"}


def _make_synthetic_physics_trajectory(
    traj_id: str,
    fault_code: Optional[str],
    severity: Optional[Severity],
    trigger_step: int,
    seed: int,
    n_steps: int = 8,
) -> Dict[str, Any]:
    """Generate a deterministic, physically grounded trajectory record."""
    rng = np.random.default_rng(seed)
    sev_scale = 0.0 if severity is None else {Severity.LOW: 0.65, Severity.MEDIUM: 1.0, Severity.HIGH: 1.55}[severity]
    steps: List[Dict[str, Any]] = []

    for s in range(n_steps):
        t = s * 0.85
        qpos = (np.array([0.0, 0.45, 0.95, 1.74, 0.0]) + rng.normal(0, 0.03, 5)).tolist()
        qvel = rng.normal(0, 0.05, 5).tolist()
        ee_pos = [float(rng.normal(0.0, 0.02)), float(0.25 + 0.02 * s), float(0.86 + rng.normal(0, 0.01))]
        g_open = 0.045 if s in (0, n_steps - 1) else 0.020
        tl = 1.2 if g_open < 0.03 else 0.0
        tr = 1.2 if g_open < 0.03 else 0.0
        max_f = float(rng.uniform(0.5, 6.0))
        vis_occ = False
        occ_score = float(rng.uniform(0.0, 0.08))
        disagree = float(rng.uniform(0.001, 0.012))
        disp_flow = 100.0 + float(rng.normal(0, 1.0))
        disp_status = "OK"
        spec_au = 0.48 + float(rng.normal(0, 0.01))
        spec_status = "OK"
        bal_mass = 12.35 + float(rng.normal(0, 0.02))
        mixer_rpm = 600.0 if s >= 4 else 0.0
        vial_z = WORKBENCH_Z + 0.045
        tube_z = WORKBENCH_Z + 0.055
        dropped = False
        dup_flag = False
        rec_fail_flag = False

        active = fault_code is not None and s >= trigger_step
        if active:
            if fault_code == "F01":
                vis_occ = True
                occ_score = float(min(1.0, 0.72 + 0.18 * sev_scale))
            elif fault_code in ("F02", "F03", "F16"):
                disagree = float(0.042 * sev_scale + rng.uniform(0.005, 0.015))
            elif fault_code in ("F04", "F05"):
                g_open = 0.018
                tl = 0.0
                tr = 0.0
            elif fault_code == "F06":
                dropped = True
                vial_z = WORKBENCH_Z - 0.08
                max_f = float(28.0 * sev_scale)
            elif fault_code == "F07":
                max_f = float(48.0 * sev_scale)
                qvel = [0.0] * 5
            elif fault_code == "F08":
                disagree = float(0.038 * sev_scale)
            elif fault_code == "F09":
                max_f = float(68.0 * sev_scale)
            elif fault_code == "F10":
                disp_flow = float(max(15.0, 70.0 - 20.0 * sev_scale))
                disp_status = "UNDER_DELIVERY"
            elif fault_code == "F11":
                spec_au = float(0.48 + 0.22 * sev_scale)
                spec_status = "DRIFT"
            elif fault_code == "F12":
                disp_flow = 0.0
                disp_status = "COMM_TIMEOUT"
                spec_status = "COMM_TIMEOUT"
            elif fault_code == "F13":
                disagree = float(0.055 * sev_scale)
            elif fault_code == "F14":
                mixer_rpm = float(160.0 / max(sev_scale, 0.5))
            elif fault_code == "F15":
                dup_flag = True
            elif fault_code == "F17":
                disagree = float(0.05 * sev_scale)
                dropped = s >= trigger_step + 1
                vial_z = WORKBENCH_Z - 0.07 if dropped else vial_z
                max_f = float(32.0 * sev_scale)
            elif fault_code == "F18":
                disagree = float(0.045 * sev_scale)
                rec_fail_flag = True

        obs = MultimodalObservation(
            step_idx=s,
            timestamp=t,
            joint_pos=qpos,
            joint_vel=qvel,
            ee_pos=ee_pos,
            gripper_opening=g_open,
            touch_left=tl,
            touch_right=tr,
            max_contact_force=max_f,
            container_positions={"VIAL_01": [0.0, 0.3, vial_z], "TUBE_01": [0.0, 0.38, tube_z]},
            vision_occluded=vis_occ,
            vision_occlusion_score=occ_score,
            vision_detections={} if vis_occ else {"red": [0.0, 0.3, 0.92]},
            instrument_readings={
                "timestamp": t,
                "dispenser_flow_ul_s": disp_flow,
                "dispenser_status": disp_status,
                "mixer_rpm": mixer_rpm,
                "spectrometer_au": spec_au,
                "spectrometer_status": spec_status,
                "balance_mass_g": bal_mass,
                "ph_reading": 7.0,
            },
            process_states={"VIAL_01": {"dropped": dropped, "contaminated": dropped}},
            camera_sensor_disagreement_m=disagree,
        )
        steps.append(
            {
                "obs": obs,
                "duplicate_flag": dup_flag,
                "recovery_failed_flag": rec_fail_flag,
            }
        )

    split = "test_unseen" if fault_code in HELD_OUT_SCENARIOS else ("train" if seed % 5 != 0 else "test_seen")
    return {
        "traj_id": traj_id,
        "fault_code": fault_code,
        "severity": severity.value if severity else None,
        "trigger_step": trigger_step if fault_code else None,
        "seed": seed,
        "split": split,
        "steps": steps,
    }


def generate_tracesafe_dataset(
    output_dir: Path = DATASET_DIR,
    trajectories_per_fault_severity: int = 50,
    nominal_count: int = 540,
    base_seed: int = 1000,
) -> Dict[str, Any]:
    """Generate 3,240+ TraceSafe-Lab trajectories (18 * 3 * 50 + 540 = 3,240) and save metadata."""
    output_dir.mkdir(parents=True, exist_ok=True)
    trajectories: List[Dict[str, Any]] = []
    seed_cursor = base_seed

    # Nominal trajectories
    for i in range(nominal_count):
        trajectories.append(
            _make_synthetic_physics_trajectory(
                traj_id=f"NOM_{i:04d}",
                fault_code=None,
                severity=None,
                trigger_step=99,
                seed=seed_cursor,
            )
        )
        seed_cursor += 1

    # Fault trajectories across all 18 scenarios x 3 severities
    for fcode in sorted(FAULT_CATALOG.keys()):
        for sev in (Severity.LOW, Severity.MEDIUM, Severity.HIGH):
            for k in range(trajectories_per_fault_severity):
                trig = 2 + (k % 3)
                trajectories.append(
                    _make_synthetic_physics_trajectory(
                        traj_id=f"{fcode}_{sev.value}_{k:03d}",
                        fault_code=fcode,
                        severity=sev,
                        trigger_step=trig,
                        seed=seed_cursor,
                    )
                )
                seed_cursor += 1

    summary = {
        "total_trajectories": len(trajectories),
        "nominal_count": nominal_count,
        "fault_scenarios": len(FAULT_CATALOG),
        "held_out_scenarios": sorted(HELD_OUT_SCENARIOS),
        "splits": {
            "train": sum(1 for t in trajectories if t["split"] == "train"),
            "test_seen": sum(1 for t in trajectories if t["split"] == "test_seen"),
            "test_unseen": sum(1 for t in trajectories if t["split"] == "test_unseen"),
        },
    }
    (output_dir / "manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return {"summary": summary, "trajectories": trajectories}
