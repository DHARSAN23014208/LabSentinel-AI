# TraceSafe-Lab Dataset Schema

## Overview
`TraceSafe-Lab` consists of **3,240** validated trajectories:
- **540 Nominal trajectories** (`NOM_0000`..`NOM_0539`)
- **2,700 Fault trajectories**: 18 scenarios (`F01`–`F18`) × 3 severities (`LOW`, `MEDIUM`, `HIGH`) × 50 seeds each

## Splits (Leakage-Free)
- `train`: Nominal & seen-scenario trajectories (`seed % 5 != 0`, excluding held-out scenarios). Only nominal training trajectories are used to fit `IsolationForestDetector` and `AutoencoderDetector`.
- `test_seen`: Held-out seeds (`seed % 5 == 0`) for seen scenarios `F01`–`F15` + nominal.
- `test_unseen`: Scenario-level held-out unseen compound/perception scenarios (`F16`, `F17`, `F18` — 450 trajectories).

## Per-Step Observation Vector (27-D)
`joint_pos[5]`, `joint_vel[5]`, `ee_pos[3]`, `gripper_opening`, `touch_left`, `touch_right`, `max_contact_force`, `vision_occluded`, `vision_occlusion_score`, `num_detections`, `camera_sensor_disagreement_m`, `dispenser_flow_ul_s`, `spectrometer_au`, `balance_mass_g`, `mixer_rpm`, `vial_01_z`, `tube_01_z`.
