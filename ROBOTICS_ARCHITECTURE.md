# LabSentinel AI — Robotics & MuJoCo Architecture

LabSentinel AI simulates a 7-DOF laboratory manipulator (`j1_pan`, `j2_lift`, `j3_elbow`, `j4_wrist_pitch`, `j5_wrist_roll`, plus `j_finger_left` and `j_finger_right`) in **MuJoCo 4.0.1** (`MjSpec` + PBR rendering), paired with a deterministic `SafetySupervisor` and software-simulated liquid/analytical instruments (`ProcessStateEngine`).

> **Simulation Boundary:** MuJoCo simulates rigid-body kinematics, collisions, and contact forces. Liquid volume, mixing homogeneity, contamination, and analytical instrument readings are simulated by `ProcessStateEngine` (`labsentinel/sim/process_engine.py`).

---

## 1. Scene & Stations (`labsentinel/sim/lab_scene.py`, `labsentinel/config.py`)

| Station | Center `(x, y, z)` (m) | Purpose |
| --- | --- | --- |
| `storage` | `(0.25, -0.15, 0.045)` | Source sample rack (`VIAL_01`, `TUBE_01`) |
| `dispensing` | `(0.25, 0.15, 0.045)` | Automated liquid dispenser |
| `mixing` | `(0.00, 0.00, 0.045)` | Orbital mixer (`BEAKER_01` at center, `TUBE_01` offset `(-0.06, -0.04, 0.055)`) |
| `spectrometer` | `(-0.20, 0.12, 0.045)` | Analytical absorbance/verification |
| `quarantine` | `(-0.22, -0.15, 0.045)` | Containment pad for compromised samples |

- **7 Camera Presets:** `lab_overview`, `robot_wrist`, `storage_rack`, `dispensing_station`, `mixing_station`, `spectrometer_station`, `quarantine_pad`.
- **Containers (`CONTAINER_SPECS`):** `VIAL_01` (`vial_01`), `TUBE_01` (`tube_01`), `BEAKER_01` (`beaker_01`), `RACK_SLOT_A` (`rack_slot_a`).

---

## 2. Motion Control & Grasp/Slip Retention (`labsentinel/sim/robot_control.py`)

- **Inverse Kinematics & Trajectory Execution:** `RobotController` computes damped-least-squares IK (`dls_ik`) for target end-effector poses and steps MuJoCo forward through approach, descend, grasp, lift, transit, place, and release phases.
- **Grasp & Slip Detection:** Monitors `j_finger_left`/`j_finger_right` closure, contact forces, and object displacement relative to the gripper to detect slip (`grasp_slip_detected`) or excessive contact force (`max_contact_force_n = 100.0 N`).
- **Clearance-Safe Placement:** In `labsentinel/orchestrator.py` Stage 3 (`MIX_SAMPLE`), `tube_01` is placed at `place_offset=(-0.06, -0.04, 0.055)` on the `mixing` pad so it maintains `0.072 m` nominal center-to-center clearance from `beaker_01`.

---

## 3. Deterministic Safety Supervisor (`labsentinel/safety/supervisor.py`)

The `SafetySupervisor` is a non-bypassable gate evaluated before motion execution and after diagnosis:
- `max_joint_vel_rad_s`: `2.5 rad/s`
- `max_contact_force_n`: `100.0 N`
- `max_ee_workspace_radius_m`: `0.55 m`
- `min_ee_z_m`: `0.02 m`
- `max_retries_per_step`: `2`
- `abstention_confidence_threshold`: `0.60`

ML/PPO recovery policies (`labsentinel/sim/ppo_env.py`) cannot override `SafetySupervisor` or `EMERGENCY_STOP`.

---

## 4. Fault Taxonomy (F01–F18) & Integrity Ledger

- **18 Failure Scenarios (`F01`–`F18`):** Cover grasp slip, collision, spill, misplacement, dispenser error, mixer fault, spectrometer drift, thermal/power/network faults, and sensor/E-Stop triggers across 3 severities (`LOW`, `MEDIUM`, `HIGH`).
- **Monotonic Sample Provenance:** `IntegrityLedger` (`labsentinel/integrity/ledger.py`) enforces monotonic state transitions (`VALID -> SUSPECT -> QUARANTINED -> INVALID`, `VERIFIED` only after independent verification). Physical motion success never automatically marks a sample `VERIFIED`.
