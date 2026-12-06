# LabSentinel AI — Research Baseline & Literature Review

## 1. Purpose
This document reviews the state of the art in autonomous self-driving laboratories (SDLs), laboratory robotic failure analysis, and laboratory automation interoperability standards, identifies concrete research gaps, and defines the specific contribution of **LabSentinel AI** (*Evidence-Grounded Self-Healing Autonomous Chemical Laboratory*).

---

## 2. Existing Research & Standards

### 2.1 LabRobFail (2026)
**LabRobFail** (2026) is a benchmark and vision-language framework for analyzing robotic failures in chemical self-driving laboratories:
- **LabRobFail-Sim**: Injects controllable perturbations across three tiers: control-level ($\Phi_{\text{ctrl}}$, keyframe noise/offsets), physics-level ($\Phi_{\text{phy}}$, friction/mass/viscosity scaling), and semantic-level ($\Phi_{\text{sem}}$, sequence permutations or object substitutions).
- **LabRobFail-Data**: Over 20,000 trajectories across 70+ laboratory task scenarios, categorizing failures into 5 major categories and 11 fine-grained types: Perception (PF), Grasping (GF), Motion (MF), Logic (LF), and Safety (SF).
- **LabRobFail-Bench**: Evaluates six capabilities: task understanding, binary failure detection, temporal localization, severity assessment, failure classification, and actionable correction.
- **LabRobFail-VLM**: A domain-specialized vision-language model analyzing spatio-temporal video grids to diagnose issues and output recovery commands.

**Strengths:** Systematic multi-tier fault taxonomy, large-scale trajectory dataset, temporal localization, and closed-loop VLM diagnosis.
**Gaps relative to our target:**
1. *Sole reliance on VLM diagnosis:* Using a VLM as the primary failure detector lacks deterministic calibration, explicit separation of observed facts from inferred causes, and principled uncertainty-aware abstention.
2. *No formal sample provenance / experimental integrity ledger:* A successful physical robot recovery (e.g., picking up a dropped vial) does not automatically guarantee the chemical sample remains uncontaminated or experimentally valid.
3. *No independent deterministic safety supervisor:* Recovery actions proposed by an AI model must be gated by deterministic preconditions, risk assessment, permission checks, retry limits, and human escalation—never allowing a learned policy to bypass safety.
4. *No independent post-recovery verification:* Recovery success must be verified independently of the actor that executed the recovery.

### 2.2 ChemOS 2.0 & Self-Driving Laboratories (SDLs)
**ChemOS 2.0** (Aspuru-Guzik group) is an open-source orchestration architecture for closed-loop chemical and materials discovery (*Design → Make → Test → Analyze*). It integrates Bayesian optimization, SiLA 2 device communication, digital-twin simulation modes, and SQLite/relational data logging.
- **Gap:** ChemOS 2.0 focuses on experimental planning, optimization, and device orchestration rather than fine-grained physical/robotic fault diagnosis, multimodal causal evidence graphs, or safety-constrained physical recovery.

### 2.3 Laboratory Interoperability Standards: SiLA 2 & OPC UA LADS
- **SiLA 2 (Standardization in Laboratory Automation):** Service-oriented gRPC/HTTP2/Protobuf standard with DNS-SD discovery for workcell orchestration and dynamic device commands.
- **OPC UA LADS (Laboratory and Analytical Device Standard):** OPC UA companion specification for enterprise/MES integration, structured device information models, security, and regulated audit trails.
- **Gap:** Neither SiLA 2 nor OPC UA LADS provides embodied multimodal failure intelligence, causal root-cause reasoning, or closed-loop robotic recovery verification. LabSentinel AI's append-only integrity ledger and structured telemetry model are designed to align conceptually with LADS-style auditability and SiLA 2-style modular command semantics.

---

## 3. Summary of Research Gaps

| Dimension | LabRobFail (2026) | ChemOS 2.0 / SDLs | SiLA 2 / OPC UA LADS | **LabSentinel AI (Ours)** |
| :--- | :---: | :---: | :---: | :---: |
| Embodied 3D Physics & Fault Injection | Yes (LabUtopia) | Digital twin orchestration | No | **Yes (MuJoCo 4.x + 18 scenarios)** |
| Multimodal Hybrid Detection (Rules + ML + AE) | VLM-centric | Basic device errors | Device state flags | **Yes (Rules + IsolationForest + PyTorch AE)** |
| Temporal Causal Evidence Graph | No | No | No | **Yes (Observed facts vs. inferred causes)** |
| Experimental Integrity & Sample Provenance | No | Experiment-level DB | Audit trail | **Yes (Append-only SQLite sample state machine)** |
| Deterministic Independent Safety Supervisor | No | Workflow checks | Access control | **Yes (Pre/post-conditions, risk, e-stop, escalation)** |
| Independent Post-Recovery Verification | No | No | No | **Yes (Separate verifier + confidence abstention)** |

---

## 4. Proposed Contribution of LabSentinel AI
LabSentinel AI does **not** claim that anomaly detection, causal graphs, safety supervisors, or provenance ledgers are individually unprecedented. Rather, its primary research contribution is the **integrated, verifiable architecture** combining:
1. **Temporal causal evidence reasoning** that explicitly separates raw observed facts from inferred root causes.
2. **Experimental integrity and sample provenance** (`VALID`, `SUSPECT`, `QUARANTINED`, `INVALID`, `VERIFIED`) decoupled from robotic motion success.
3. **Deterministic safety-constrained recovery planning** that cannot be bypassed by any learned or AI policy.
4. **Independent post-recovery verification** across robot, equipment, sample, and experiment levels.
5. **Uncertainty-aware human escalation** when evidence is ambiguous, contradictory, or below confidence thresholds.
