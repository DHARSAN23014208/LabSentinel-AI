# LabSentinel AI — System Architecture

```mermaid
flowchart TD
    A["MuJoCo 3D Lab (MjSpec)"] --> C["MultimodalObserver"]
    B["ProcessStateEngine (Volume/Mix/Instruments)"] --> C
    F["FaultInjector (F01-F18)"] --> A
    F --> B
    F --> C
    C --> D["FailureDiagnoser (Rules + IsolationForest + PyTorch AE)"]
    D --> E["CausalEvidenceGraph & Temporal Localization"]
    E --> G["Deterministic SafetySupervisor"]
    G -->|Approved| H["RecoveryEngine (Robot / Equipment / Sample)"]
    G -->|Rejected / E-Stop / Abstain| I["Quarantine & Human Escalation"]
    H --> J["IndependentVerifier"]
    I --> J
    J --> K["IntegrityLedger (Append-Only SQLite)"]
    K --> L["FastAPI + WebSocket + React/Plotly Dashboard"]
```

## Module Responsibilities
- `labsentinel/sim/lab_scene.py`: Procedural `MjSpec` 3D chemical lab.
- `labsentinel/sim/robot_control.py`: FK, damped-least-squares IK, joint PD, pick-and-place.
- `labsentinel/sim/process_engine.py`: Simulated liquid/mixing/instrument state.
- `labsentinel/sim/ppo_env.py`: Safety-gated Gymnasium PPO recovery environment.
- `labsentinel/perception/`: OpenCV container detection & synchronized observation capture.
- `labsentinel/faults/`: 18-scenario catalog & deterministic seeded injector.
- `labsentinel/intelligence/`: Hybrid detectors, temporal localization, causal graph, diagnoser.
- `labsentinel/safety/`: Deterministic, non-bypassable `SafetySupervisor`.
- `labsentinel/recovery/`: `RecoveryEngine` and `IndependentVerifier`.
- `labsentinel/integrity/`: Append-only SQLite `IntegrityLedger`.
- `labsentinel/benchmark/`: TraceSafe-Lab 3,240-trajectory generator & evaluator.
- `labsentinel/api/` & `dashboard/`: FastAPI + WebSocket + React/Plotly 12-view UI.
