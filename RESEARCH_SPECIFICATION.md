# LabSentinel AI — Research Specification

## 1. Problem Statement
Autonomous self-driving laboratories (SDLs) execute multi-step physical and chemical workflows where robotic, perceptual, and instrument failures can compromise both physical safety and experimental validity. Existing failure-analysis frameworks (e.g., LabRobFail, 2026) rely heavily on vision-language models (VLMs) and lack:
1. Explicit separation between observed sensor facts and inferred root causes.
2. Sample-level provenance tracking decoupled from physical robot success.
3. A deterministic, non-bypassable safety supervisor gating recovery actions.
4. Independent post-recovery verification and uncertainty-aware human abstention.

## 2. Formal System Loop
For each laboratory episode:
1. **Act & Observe:** Execute robotic/process step and record synchronized multimodal observation $o_t = (q_t, \dot{q}_t, x_{\text{ee}}, g_t, f_t, v_t, I_t, P_t)$.
2. **Detect & Localize:** Compute rule hits $R(o_t)$, Isolation Forest score $s_{\text{IF}}(o_t)$, and Autoencoder reconstruction score $s_{\text{AE}}(o_t)$, identifying earliest onset $t^*$.
3. **Diagnose & Ground:** Construct Causal Evidence Graph $G = (V_{\text{obs}} \cup V_{\text{det}} \cup V_{\text{cause}} \cup V_{\text{impact}} \cup V_{\text{action}}, E)$ and estimate confidence $c \in [0, 1]$. Abstain if $c < \tau_{\text{abstain}}$.
4. **Safety Gate:** `SafetySupervisor` evaluates preconditions, risk, force/workspace bounds, and retry limits.
5. **Recover or Escalate:** Execute domain-specific recovery (`ROBOT`, `EQUIPMENT`, `SAMPLE`, `EXPERIMENT`) or halt/quarantine/escalate.
6. **Independently Verify & Record:** `IndependentVerifier` captures fresh post-recovery observations and updates the append-only `IntegrityLedger`.
