"""Comprehensive tests for all 18 fault scenarios, safety, ledger, ML, PPO, and API."""

from __future__ import annotations

from pathlib import Path
from fastapi.testclient import TestClient
import numpy as np
import pytest

from labsentinel.api.server import app
from labsentinel.faults.catalog import FAULT_CATALOG, Severity
from labsentinel.integrity.ledger import IntegrityLedger, SampleState
from labsentinel.intelligence.detectors import AutoencoderDetector, IsolationForestDetector
from labsentinel.intelligence.diagnoser import DiagnosisReport
from labsentinel.orchestrator import LabSentinelOrchestrator
from labsentinel.safety.supervisor import SafetyDecisionType, SafetySupervisor
from labsentinel.sim.ppo_env import LabRecoveryEnv, train_ppo_recovery


@pytest.mark.parametrize("fault_code", sorted(FAULT_CATALOG.keys()))
def test_all_18_fault_scenarios_e2e(tmp_path: Path, fault_code: str) -> None:
    orch = LabSentinelOrchestrator(db_path=tmp_path / f"{fault_code}.db", enable_renderer=True)
    res = orch.run_episode(fault_code=fault_code, severity=Severity.MEDIUM, trigger_step=1, seed=101)
    assert res.diagnosis["failure_detected"] is True
    assert res.safety_evaluation is not None
    assert res.recovery_outcome is not None
    assert len(res.audit_trail) >= 5


def test_safety_supervisor_rejects_prohibited_action() -> None:
    sup = SafetySupervisor()
    diag = DiagnosisReport(
        failure_detected=True,
        fault_code="F06",
        failure_category="GRASPING",
        likely_root_cause="Dropped sample",
        supporting_evidence=[],
        inferred_causes=[],
        timestamp=1.0,
        onset_step=1,
        severity="HIGH",
        confidence=0.95,
        abstain=False,
        sample_impact="INVALID",
        recommended_next_action="CONTINUE",
        causal_graph={},
        temporal_localization={},
    )
    ev = sup.evaluate_recovery("run_x", diag, proposed_action="CONTINUE", current_sample_state=SampleState.INVALID)
    assert ev.allowed is False
    assert ev.decision == SafetyDecisionType.REJECTED


def test_ledger_monotonicity_for_invalid_sample(tmp_path: Path) -> None:
    ledger = IntegrityLedger(tmp_path / "ledger.db")
    ledger.init_run_samples("r1")
    ledger.record_operation("r1", "VIAL_01", "DROP", "Sim", new_state=SampleState.INVALID, contaminated=True)
    # Attempt to mark VERIFIED must be blocked by ledger monotonicity
    ledger.record_operation("r1", "VIAL_01", "FORCE_VERIFY", "Test", new_state=SampleState.VERIFIED)
    samples = {s["sample_id"]: s for s in ledger.get_samples("r1")}
    assert samples["VIAL_01"]["state"] == SampleState.INVALID.value
    assert samples["VIAL_01"]["experimental_validity"] == 0


def test_ml_detectors_and_ppo() -> None:
    rng = np.random.default_rng(42)
    X_nom = rng.normal(0.0, 0.1, size=(60, 27)).astype(np.float32)
    if_det = IsolationForestDetector()
    if_det.fit(X_nom)
    ae_det = AutoencoderDetector(in_dim=27)
    ae_det.fit(X_nom, epochs=10)
    s_if, _ = if_det.score(np.ones(27, dtype=np.float32) * 3.0)
    s_ae, _ = ae_det.score(np.ones(27, dtype=np.float32) * 3.0)
    assert s_if > 0.3
    assert s_ae > 0.3

    env = LabRecoveryEnv(seed=42)
    obs, _ = env.reset()
    assert obs.shape == (16,)
    ppo_out = train_ppo_recovery(total_episodes=4, seed=42)
    assert ppo_out["episodes"] == 4


def test_fastapi_endpoints() -> None:
    client = TestClient(app)
    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["faults_supported"] == 18

    r_login = client.post("/api/auth/login", json={"username": "researcher", "password": "Research!2026"})
    assert r_login.status_code == 200
    tok = r_login.json()["token"]
    headers = {"Authorization": f"Bearer {tok}"}

    r_ep = client.post("/api/episode/run", json={"fault_code": "F01", "severity": "MEDIUM", "seed": 42}, headers=headers)
    assert r_ep.status_code == 200
    data = r_ep.json()
    assert data["diagnosis"]["failure_detected"] is True
