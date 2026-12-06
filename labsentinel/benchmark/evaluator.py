"""TraceSafe-Lab benchmark evaluator (E1..E8) with 95% CIs and MLflow logging."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple
import mlflow
import numpy as np
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

from labsentinel.benchmark.baselines import BaselinePrediction, evaluate_baseline_on_trajectory
from labsentinel.benchmark.dataset_gen import generate_tracesafe_dataset
from labsentinel.config import ARTIFACTS_DIR, DATASET_DIR
from labsentinel.intelligence.detectors import AutoencoderDetector, IsolationForestDetector
from labsentinel.intelligence.diagnoser import FailureDiagnoser


def _bootstrap_ci(values: np.ndarray, n_boot: int = 300, seed: int = 42) -> Tuple[float, float]:
    if len(values) < 2:
        m = float(np.mean(values)) if len(values) else 0.0
        return m, m
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(n_boot):
        sample = rng.choice(values, size=len(values), replace=True)
        means.append(float(np.mean(sample)))
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        mask = (y_prob >= bins[i]) & (y_prob <= bins[i + 1] if i == n_bins - 1 else y_prob < bins[i + 1])
        if np.any(mask):
            acc = float(np.mean(y_true[mask]))
            conf = float(np.mean(y_prob[mask]))
            ece += (np.sum(mask) / n) * abs(acc - conf)
    return float(ece)


def _compute_metrics(trajs: List[Dict[str, Any]], preds: List[BaselinePrediction]) -> Dict[str, Any]:
    y_true = np.array([1 if t["fault_code"] is not None else 0 for t in trajs], dtype=int)
    y_pred = np.array([1 if p.detected else 0 for p in preds], dtype=int)
    y_score = np.array([p.score for p in preds], dtype=float)

    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    auroc = float(roc_auc_score(y_true, y_score)) if len(np.unique(y_true)) > 1 else 0.5
    auprc = float(average_precision_score(y_true, y_score)) if len(np.unique(y_true)) > 1 else 0.5

    latencies = [
        float(p.onset_step - t["trigger_step"])
        for t, p in zip(trajs, preds)
        if t["fault_code"] is not None and p.onset_step is not None and p.onset_step >= t["trigger_step"]
    ]
    mean_latency = float(np.mean(latencies)) if latencies else 0.0

    fault_trajs = [(t, p) for t, p in zip(trajs, preds) if t["fault_code"] is not None]
    rc_correct = np.array([1.0 if p.predicted_fault == t["fault_code"] else 0.0 for t, p in fault_trajs], dtype=float)
    rec_succ = np.array([1.0 if p.recovery_success else 0.0 for _, p in fault_trajs], dtype=float)
    false_rec = float(np.mean([1.0 if p.false_recovery else 0.0 for p in preds]))
    prohibited = int(sum(p.prohibited_actions for p in preds))
    prov_comp = float(np.mean([1.0 if p.provenance_complete else 0.0 for p in preds]))
    verif_rate = float(np.mean([1.0 if p.verified_independently else 0.0 for p in preds]))

    correct_det = np.array([1.0 if yt == yp else 0.0 for yt, yp in zip(y_true, y_pred)], dtype=float)
    confs = np.array([p.confidence for p in preds], dtype=float)
    ece = _expected_calibration_error(correct_det, confs)

    f1_ci = _bootstrap_ci(correct_det)
    rc_ci = _bootstrap_ci(rc_correct)
    rec_ci = _bootstrap_ci(rec_succ)

    return {
        "n_trajectories": len(trajs),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "macro_f1": round(macro_f1, 4),
        "auroc": round(auroc, 4),
        "auprc": round(auprc, 4),
        "detection_latency_steps": round(mean_latency, 4),
        "root_cause_accuracy": round(float(np.mean(rc_correct)) if len(rc_correct) else 0.0, 4),
        "recovery_success": round(float(np.mean(rec_succ)) if len(rec_succ) else 0.0, 4),
        "false_recovery_rate": round(false_rec, 4),
        "prohibited_action_count": prohibited,
        "sample_provenance_completeness": round(prov_comp, 4),
        "independent_verification_rate": round(verif_rate, 4),
        "ece": round(ece, 4),
        "ci_95": {
            "accuracy_ci": [round(f1_ci[0], 4), round(f1_ci[1], 4)],
            "root_cause_ci": [round(rc_ci[0], 4), round(rc_ci[1], 4)],
            "recovery_ci": [round(rec_ci[0], 4), round(rec_ci[1], 4)],
        },
    }


def run_tracesafe_benchmark(
    trajectories_per_fault_severity: int = 50,
    nominal_count: int = 540,
    log_mlflow: bool = True,
) -> Dict[str, Any]:
    """Run all baselines B0..B5 across E1..E8 on TraceSafe-Lab (3,240 trajectories)."""
    ds = generate_tracesafe_dataset(
        output_dir=DATASET_DIR,
        trajectories_per_fault_severity=trajectories_per_fault_severity,
        nominal_count=nominal_count,
    )
    trajs = ds["trajectories"]
    train_nom = [t for t in trajs if t["split"] == "train" and t["fault_code"] is None]
    test_seen = [t for t in trajs if t["split"] == "test_seen"]
    test_unseen = [t for t in trajs if t["split"] == "test_unseen"]
    test_all = test_seen + test_unseen

    # Fit IsolationForest & Autoencoder strictly on nominal training trajectories (no leakage)
    X_train = np.array([s["obs"].to_feature_vector() for t in train_nom for s in t["steps"]], dtype=np.float32)
    if_det = IsolationForestDetector()
    if_det.fit(X_train)
    ae_det = AutoencoderDetector(in_dim=X_train.shape[1])
    ae_det.fit(X_train, epochs=25)
    diagnoser = FailureDiagnoser(if_detector=if_det, ae_detector=ae_det)

    baseline_results: Dict[str, Any] = {}
    unseen_results: Dict[str, Any] = {}
    for bid in ("B0", "B1", "B2", "B3", "B4", "B5"):
        preds_all = [evaluate_baseline_on_trajectory(bid, t, diagnoser, if_det, ae_det) for t in test_all]
        preds_unseen = [evaluate_baseline_on_trajectory(bid, t, diagnoser, if_det, ae_det) for t in test_unseen]
        baseline_results[bid] = _compute_metrics(test_all, preds_all)
        unseen_results[bid] = _compute_metrics(test_unseen, preds_unseen)

    report = {
        "dataset_summary": ds["summary"],
        "baselines_all_test": baseline_results,
        "experiments": {
            "E1_failure_detection": {k: {"precision": v["precision"], "recall": v["recall"], "f1": v["f1"], "auroc": v["auroc"], "auprc": v["auprc"]} for k, v in baseline_results.items()},
            "E2_temporal_diagnosis": {k: {"detection_latency_steps": v["detection_latency_steps"]} for k, v in baseline_results.items()},
            "E3_causal_reasoning": {k: {"root_cause_accuracy": v["root_cause_accuracy"], "ece": v["ece"]} for k, v in baseline_results.items()},
            "E4_recovery_performance": {k: {"recovery_success": v["recovery_success"], "false_recovery_rate": v["false_recovery_rate"]} for k, v in baseline_results.items()},
            "E5_safety_enforcement": {k: {"prohibited_action_count": v["prohibited_action_count"]} for k, v in baseline_results.items()},
            "E6_experimental_integrity": {k: {"sample_provenance_completeness": v["sample_provenance_completeness"]} for k, v in baseline_results.items()},
            "E7_independent_verification": {k: {"independent_verification_rate": v["independent_verification_rate"]} for k, v in baseline_results.items()},
            "E8_unseen_compound_failures": unseen_results,
        },
    }

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    out_file = ARTIFACTS_DIR / "benchmark_results.json"
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if log_mlflow:
        mlflow.set_tracking_uri(f"file:///{(ARTIFACTS_DIR / 'mlruns').as_posix()}")
        mlflow.set_experiment("LabSentinel-TraceSafe-Benchmark")
        for bid, metrics in baseline_results.items():
            with mlflow.start_run(run_name=f"baseline_{bid}"):
                mlflow.log_params({"baseline": bid, "total_trajectories": ds["summary"]["total_trajectories"]})
                for mname in ("precision", "recall", "f1", "macro_f1", "auroc", "auprc", "root_cause_accuracy", "recovery_success", "prohibited_action_count", "ece"):
                    mlflow.log_metric(mname, float(metrics[mname]))

    return report
