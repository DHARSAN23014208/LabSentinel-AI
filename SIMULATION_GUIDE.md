# LabSentinel AI — Simulation Guide

- **Scene & Physics:** [lab_scene.py](labsentinel/sim/lab_scene.py) builds the 22-body, 13-joint MuJoCo 4.0.1 chemical lab (`timestep = 0.002 s`, `noslip_iterations = 4`, `impratio = 10.0`).
- **Process Engine:** [process_engine.py](labsentinel/sim/process_engine.py) simulates liquid volumes, mixing, contamination, and instruments independently of MuJoCo rigid-body physics.
- **Live Studio Sidecar:** Run `studiod.py --workspace_dir=labsentinel\studio` to open `http://localhost:8080/` with live `SimPlugin` and `ViewerPlugin` controls (7-joint manual sliders, E-STOP, safe reset, and `VIAL_01 -> dispensing` autonomous transfer with low-height lift and real-time slip detection).
