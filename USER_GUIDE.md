# LabSentinel AI — User Guide

1. **Sign In:** Open `http://localhost:5173/` and sign in with your account (`operator`, `researcher`, `admin`, or `viewer`).
2. **Overview Dashboard (Page 1):** Check simulation node status (`ONLINE` / `OFFLINE`), active experiments, registered samples, latest fault, and safety status.
3. **Digital Twin Studio (Page 2):** Switch between the 7 camera presets, inspect sample coordinates (`VIAL_01`–`BEAKER_01`), or launch the interactive MuJoCo Studio (`http://localhost:8080/`).
4. **Robot Operations (Page 3):** Toggle **Enable Manual Joint Control**, adjust the 5 arm sliders + gripper open/close, or click **EMERGENCY STOP** / **Reset to Safe Position**. Manual control is disabled during autonomous transfers.
5. **Experiments & Samples (Pages 4–5):** Create named experiments, execute episodes, inspect sample provenance (`VALID`, `SUSPECT`, `QUARANTINED`, `INVALID`, `VERIFIED`), and quarantine compromised samples.
6. **Failure Intelligence, Causal Graph, Safety & Recovery (Pages 6–11):** Inspect observed evidence vs. inferred root causes, causal graphs, safety limits, independent verification, and simulated instrument readings.
7. **Benchmarks & Audit Reports (Pages 12–13):** View/run `TraceSafe-Lab` baselines (`B0–B5`) and search/export append-only audit logs as CSV.
