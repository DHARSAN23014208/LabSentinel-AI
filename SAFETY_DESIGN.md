# LabSentinel AI — Safety Design

## 1. Core Principle: Non-Bypassable Deterministic Gate
No learned model (Isolation Forest, Autoencoder, PPO policy, or external LLM) can directly command actuators or override `SafetySupervisor`. Every motion target and recovery action is gated by deterministic checks in `labsentinel/safety/supervisor.py`.

## 2. Five-Stage Safety Evaluation
1. **Preconditions:** Verify step timeout (`step_timeout_s = 12.0s`), diagnostic confidence (`>= 0.58`), and valid sample state.
2. **Risk Assessment:** Classify risk (`LOW`, `MEDIUM`, `HIGH`, `CRITICAL`) from contact force (`max_contact_force_n = 45.0 N`), fault code (`F06`, `F09`, `F12`, `F17`, `F18`), and sample state.
3. **Permission Checks:** Reject prohibited actions (e.g., `CONTINUE`, `COMPLETE_EXPERIMENT`, `RETRY_GRASP_AFTER_RELOCALIZATION`) when a sample is dropped (`F06`), collided (`F09`), or `INVALID`/`QUARANTINED`.
4. **Execution Constraints:** Enforce reduced joint velocity (`0.7 * max_joint_vel_rad_s`), workspace radius (`0.68 m`), minimum table clearance (`WORKBENCH_Z + 0.015 m`), and retry limit (`max_retries_per_step = 2`).
5. **Postconditions & Verification:** Require `independent_verification_passed` and `ledger_updated` before any sample can transition to `VERIFIED`.

## 3. Fail-Safe Mechanisms
- **Emergency Stop (`EMERGENCY_STOP`):** Latches actuators at current pose on severe collision (`> 63 N` or `F09`), quarantines sample, requires human inspection.
- **Safety Stop (`SAFETY_STOP`):** Halts execution on step timeout.
- **Uncertainty-Aware Abstention (`HUMAN_ESCALATION`):** When diagnostic confidence `< 0.58` or ML-only anomalies lack deterministic causal support, autonomous recovery is halted and human review is requested.
