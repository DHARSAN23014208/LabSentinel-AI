# TraceSafe-Lab Benchmark Protocol

## Baselines
- **B0 (Scripted workflow):** No detection, no safety gate, no recovery.
- **B1 (Rule-based detection):** Deterministic threshold rules only; no ML, no causal graph, no safety supervisor.
- **B2 (ML anomaly detection):** Isolation Forest + PyTorch Autoencoder only; no causal grounding or safety gate.
- **B3 (Diagnosis without causal evidence):** Ablation removing causal evidence graph and uncertainty abstention.
- **B4 (Recovery without safety constraints):** Ablation executing recovery without `SafetySupervisor` constraints.
- **B5 (Complete LabSentinel AI):** Full hybrid intelligence + causal graph + deterministic safety supervisor + recovery + independent verification.

## Experiments (E1–E8)
- **E1 Failure detection:** Precision, Recall, F1, Macro-F1, AUROC, AUPRC.
- **E2 Temporal diagnosis:** Mean detection latency (steps after fault injection).
- **E3 Causal reasoning:** Root-cause accuracy & Expected Calibration Error (ECE).
- **E4 Recovery performance:** Recovery success & false recovery rate.
- **E5 Safety enforcement:** Prohibited action count.
- **E6 Experimental integrity:** Sample provenance completeness.
- **E7 Independent verification:** Independent verification rate.
- **E8 Unseen compound failures:** All metrics evaluated strictly on held-out scenarios `F16`, `F17`, `F18`.

All key metrics report **95% bootstrap confidence intervals** (`n_boot = 300`) and are logged to MLflow.
