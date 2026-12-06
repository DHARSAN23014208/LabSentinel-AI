# LabSentinel AI — Limitations

1. **Simulation-Only:** All physical interactions run in MuJoCo 4.x rigid-body simulation; no real chemical hardware, wet-lab reagents, or physical actuators are controlled.
2. **Decoupled Chemical Process Model:** MuJoCo does not simulate computational fluid dynamics (CFD) or chemical reaction kinetics. Liquid volumes, mixing homogeneity, contamination, and analytical instrument readings are simulated by `ProcessStateEngine`.
3. **Color-Based OpenCV Localization:** Primary visual container localization uses HSV color segmentation in controlled lighting; while suitable for our synthetic lab, real-world deployments with varying glassware and lighting would require fine-tuned object detectors (e.g., YOLO) and depth sensing.
4. **Synthetic Benchmark Scale:** While `TraceSafe-Lab` generates 3,240 multi-step trajectories deterministically, full MuJoCo physics rendering across all 3,240 trajectories at once is computationally expensive; therefore, the batch benchmark uses the synchronized physics-grounded trajectory generator while full MuJoCo + OpenCV episodes are validated in unit/integration tests and interactive runs.
5. **Single-Arm 5-DoF Kinematics:** The laboratory arm is a 5-DoF articulated manipulator with a parallel-jaw gripper; dexterous bimanual manipulation and pipette tip-ejection mechanics are abstracted.
