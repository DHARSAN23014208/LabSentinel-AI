<div align="center">

# LabSentinel AI

### *Evidence-Grounded Self-Healing Autonomous Chemical Laboratory*

[![MuJoCo](https://img.shields.io/badge/MuJoCo-4.0.1-0ea5e9?style=for-the-badge)](https://mujoco.org/)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3b82f6?style=for-the-badge)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CPU%20Ready-ee4c2c?style=for-the-badge)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-WebSocket-009688?style=for-the-badge)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/React%2018-Plotly-61dafb?style=for-the-badge)](https://react.dev/)
[![Faults](https://img.shields.io/badge/Failure%20Scenarios-F01--F18-a855f7?style=for-the-badge)](#-18-failure-scenarios-f01f18)

*A simulation-only autonomous chemical laboratory combining MuJoCo 3D physics, multimodal failure intelligence, causal evidence graphs, deterministic safety supervision, and append-only sample provenance.*

<br/>

<img src="assets/lab_preview.png" alt="LabSentinel AI Photorealistic 3D Digital Twin" width="760"/>

</div>

---

## Navigation

- [Architecture](#-architecture)
- [Core Contributions](#-core-contributions)
- [Photorealistic 3D Digital Twin & Manual Control](#-photorealistic-3d-digital-twin--manual-control)
- [18 Failure Scenarios (F01–F18)](#-18-failure-scenarios-f01f18)
- [Experimental Integrity Ledger](#-experimental-integrity-ledger)
- [Quickstart](#-quickstart)
- [TraceSafe-Lab Benchmark](#-tracesafe-lab-benchmark)
- [Documentation](#-documentation)

---

## Architecture

> [!NOTE]
> **Simulation Boundary:** MuJoCo simulates rigid-body mechanics, collisions, and contact forces. Liquid volume, mixing homogeneity, contamination, and analytical instruments are simulated separately by [`ProcessStateEngine`](labsentinel/sim/process_engine.py).

```mermaid
flowchart TD
    A["MuJoCo 4.0.1 3D Lab (MjSpec + PBR)"] --> C["MultimodalObserver (OpenCV + Sensors)"]
    B["ProcessStateEngine (Liquid / Mix / Instruments)"] --> C
    F["FaultInjector (F01–F18, 3 Severities)"] --> A
    F --> B
    F --> C
    C --> D["FailureDiagnoser (Rules + IsolationForest + PyTorch AE)"]
    D --> E["CausalEvidenceGraph & Temporal Localization"]
    E --> G["Deterministic SafetySupervisor (Non-Bypassable)"]
    G -->|Approved| H["RecoveryEngine (Robot / Equipment / Sample)"]
    G -->|Rejected / E-Stop / Abstain| I["Quarantine & Human Escalation"]
    H --> J["IndependentVerifier"]
    I --> J
    J --> K["IntegrityLedger (Append-Only SQLite)"]
    K --> L["FastAPI + WebSocket + React/Plotly Dashboard"]
```

---

## Core Contributions

Compared with prior frameworks (**LabRobFail 2026**, **ChemOS 2.0**, **SiLA 2**, **OPC UA LADS** — see [RESEARCH_BASELINE.md](RESEARCH_BASELINE.md)), LabSentinel AI integrates five safeguards into one closed loop:

1. **Temporal Causal Evidence Reasoning:** Explicitly separates raw `OBSERVED_FACT` sensor triggers from `INFERRED_CAUSE` root-cause hypotheses.
2. **Sample Provenance Decoupled from Motion:** A successful physical robot grasp/place never automatically marks a chemical sample `VALID` or `VERIFIED`.
3. **Deterministic Safety Supervisor:** Non-bypassable precondition, workspace, contact-force, retry-limit, and E-STOP gate that cannot be overridden by ML or PPO policies.
4. **Independent Post-Recovery Verification:** Separate sensor/process verification executed after recovery or containment.
5. **Uncertainty-Aware Abstention:** Halts autonomous recovery and escalates to human review when diagnostic confidence falls below threshold or ML anomalies lack causal grounding.

---

## Photorealistic 3D Digital Twin & Manual Control

<details>
<summary><b>Click to expand: 7 Camera Presets, PBR Materials & Safety-Gated Manual Joint Control</b></summary>

### 7 Digital Twin Camera Presets
| Preset Key | Studio Camera | Focus Area |
| :--- | :--- | :--- |
| `lab_overview` | `cam_lab_overview` | Full 3/4 laboratory workbench & all 5 stations |
| `robot_closeup` | `cam_robot_closeup` | 5-DoF articulated arm, joint housings & gripper |
| `sample_handling` | `cam_sample_handling` | Sample storage & transport corridor |
| `dispensing` | `cam_dispensing` | Dual-stage dispensing gantry & ceramic pad |
| `mixing` | `cam_mixing` | Orbital shaker ring & rubberized mixing pad |
| `inspection` | `cam_inspection` | Optical spectrometer housing & cuvette slot |
| `quarantine` | `cam_quarantine` | Amber-railed containment & quarantine tray |

### Manual Joint & Gripper Control (MuJoCo Studio Panel)
All 7 joints (`j1_pan`, `j2_lift`, `j3_elbow`, `j4_wrist_pitch`, `j5_wrist_roll`, `j_finger_left`, `j_finger_right`) can be operated via individual Dear ImGui sliders with:
- **Ownership Lock:** Blocks manual commands during autonomous transfers and vice versa.
- **SafetySupervisor FK Gate:** Rejects targets outside workspace radius (`0.68 m`) or below workbench clearance (`0.765 m`).
- **Slew-Rate & Force Protection:** Velocity-capped at `2.8 rad/s` with automatic E-STOP if contact force exceeds `45.0 N`.

</details>

---

## 18 Failure Scenarios (F01–F18)

<details>
<summary><b>Click to expand: Complete Fault Taxonomy across Perception, Grasping, Motion, Instrument, Logic & Compound</b></summary>

| Code | Scenario | Category | Recoverable | Default Sample Impact |
| :--- | :--- | :--- | :---: | :--- |
| `F01` | Camera occlusion | Perception | Yes | `SUSPECT` |
| `F02` | Wrong container identification | Perception | Yes | `SUSPECT` |
| `F03` | Object position error | Perception | Yes | `SUSPECT` |
| `F04` | Failed grasp | Grasping | Yes | `VALID` |
| `F05` | Gripper slip | Grasping | Yes | `SUSPECT` |
| `F06` | Dropped sample | Grasping | No | `INVALID` |
| `F07` | Joint obstruction | Motion | Yes | `SUSPECT` |
| `F08` | Calibration offset | Motion | Yes | `SUSPECT` |
| `F09` | Unexpected collision | Motion | No | `QUARANTINED` |
| `F10` | Dispensing under-delivery | Instrument | Yes | `INVALID` |
| `F11` | Sensor drift | Instrument | Yes | `SUSPECT` |
| `F12` | Instrument communication failure | Instrument | No | `QUARANTINED` |
| `F13` | Wrong destination | Logic | Yes | `SUSPECT` |
| `F14` | Incomplete mixing | Logic | Yes | `SUSPECT` |
| `F15` | Duplicate task execution | Logic | Yes | `SUSPECT` |
| `F16` | Camera and sensor disagreement | Perception | Yes | `SUSPECT` |
| `F17` | Cascading failures | Compound | No | `INVALID` |
| `F18` | Failed recovery attempt | Compound | No | `QUARANTINED` |

</details>

---

## Experimental Integrity Ledger

```mermaid
stateDiagram-v2
    [*] --> VALID: Sample Registered
    VALID --> SUSPECT: Recoverable Fault / Unverified
    VALID --> QUARANTINED: Collision / Offline Instrument
    VALID --> INVALID: Dropped / Dispense Under-Delivery
    SUSPECT --> VERIFIED: Recovery + IndependentVerifier Pass
    SUSPECT --> QUARANTINED: Retry Exhausted / Escalation
    SUSPECT --> INVALID: Integrity Compromised
```

---

## Quickstart

<details open>
<summary><b>1. Python Environment & Verification</b></summary>

```powershell
# Create & activate isolated environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Run test suite (26 tests: vertical slice + F01-F18 + safety + ledger + ML/PPO + FastAPI)
pytest -v
```

</details>

<details>
<summary><b>2. Launch Full Stack (MuJoCo Studio + FastAPI + React Dashboard)</b></summary>

```powershell
# Terminal 1: MuJoCo Studio 3D Viewer (http://localhost:8080/)
.\.venv\Scripts\python.exe <mujoco_studio_sidecar>\scripts\studiod.py --workspace_dir=labsentinel\studio

# Terminal 2: FastAPI + WebSocket Backend (http://127.0.0.1:8000)
.\.venv\Scripts\uvicorn.exe labsentinel.api.server:app --host 127.0.0.1 --port 8000

# Terminal 3: React + Plotly 12-View Dashboard (http://localhost:5173/)
cd dashboard
npm install
npm run dev
```

</details>

<details>
<summary><b>3. Key REST & WebSocket Endpoints</b></summary>

| Method & Path | Purpose |
| :--- | :--- |
| `GET /api/health` | Service health & supported fault count |
| `GET /api/live-twin` | Live MuJoCo Studio joint/object poses & transfer state |
| `GET /api/camera-feed/{preset}` | Authentic MuJoCo PBR render for any camera preset |
| `POST /api/live-twin/transfer` | Trigger live `VIAL_01 -> dispensing` workflow in Studio |
| `POST /api/episode/run` | Run closed-loop episode with configurable `F01`–`F18` fault |
| `POST /api/benchmark/run` | Execute TraceSafe-Lab benchmark (`B0`–`B5`, `E1`–`E8`) |
| `WS /ws/live` | Real-time episode & benchmark updates |

</details>

---

## TraceSafe-Lab Benchmark

- **Scale:** 3,240 trajectories (`540` nominal + `18` faults × `3` severities × `50` seeds) with scenario-level held-out split (`F16`, `F17`, `F18` unseen).
- **Baselines (`B0`–`B5`):** Scripted (`B0`), Rule-only (`B1`), ML-only (`B2`), No Causal/Abstention (`B3`), Unconstrained Recovery (`B4`), Complete LabSentinel (`B5`).
- **Experiments (`E1`–`E8`):** Detection, Temporal Latency, Causal Root-Cause & ECE, Recovery, Safety Enforcement, Sample Provenance, Independent Verification, and Unseen Compound Failures.

---

## Documentation

| Document | Description |
| :--- | :--- |
| [RESEARCH_BASELINE.md](RESEARCH_BASELINE.md) | Review of LabRobFail (2026), ChemOS 2.0, SiLA 2, OPC UA LADS & gaps |
| [RESEARCH_SPECIFICATION.md](RESEARCH_SPECIFICATION.md) | Formal problem formulation & 6-stage self-healing loop |
| [ARCHITECTURE.md](ARCHITECTURE.md) | System architecture & module responsibilities |
| [SAFETY_DESIGN.md](SAFETY_DESIGN.md) | Non-bypassable deterministic `SafetySupervisor` specification |
| [DATASET_SCHEMA.md](DATASET_SCHEMA.md) | TraceSafe-Lab 3,240-trajectory schema & leakage-free splits |
| [BENCHMARK_PROTOCOL.md](BENCHMARK_PROTOCOL.md) | Baselines `B0`–`B5`, experiments `E1`–`E8` & bootstrap CIs |
| [DATABASE_SCHEMA.md](DATABASE_SCHEMA.md) | SQLAlchemy 2.x Neon PostgreSQL + SQLite & offline node journal schema |
| [DEPLOYMENT_GUIDE.md](DEPLOYMENT_GUIDE.md) | Zero-cost Render Docker + Neon PostgreSQL deployment & migration guide |
| [ROBOTICS_ARCHITECTURE.md](ROBOTICS_ARCHITECTURE.md) | 7-DOF MuJoCo robotics, clearance, grasp/slip, and `SafetySupervisor` |
| [HYBRID_DEPLOYMENT.md](HYBRID_DEPLOYMENT.md) | Hybrid Cloud + Private Windows MuJoCo Node setup & offline sync |
| [TROUBLESHOOTING.md](TROUBLESHOOTING.md) | Windows & cloud troubleshooting for auth, CORS, WebSocket, and sync |
| [DIGITAL_TWIN_UPGRADE_PLAN.md](DIGITAL_TWIN_UPGRADE_PLAN.md) | Inspection & upgrade plan for photorealistic 3D Digital Twin |
| [DIGITAL_TWIN_IMPLEMENTATION.md](DIGITAL_TWIN_IMPLEMENTATION.md) | Implemented PBR materials, cameras, synchronization & test results |
| [LIMITATIONS.md](LIMITATIONS.md) | Explicit simulation & perception boundaries |
