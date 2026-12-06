"""Vertical slice and core component tests for LabSentinel AI."""

from __future__ import annotations

from pathlib import Path
import pytest

from labsentinel.faults.catalog import FAULT_CATALOG, Severity
from labsentinel.integrity.ledger import SampleState
from labsentinel.orchestrator import LabSentinelOrchestrator


def test_nominal_episode_verified(tmp_path: Path) -> None:
    orch = LabSentinelOrchestrator(db_path=tmp_path / "test.db", enable_renderer=True)
    res = orch.run_episode(fault_code=None, seed=42)
    assert res.diagnosis["failure_detected"] is False
    assert res.verification_result["verified"] is True
    assert res.verification_result["experiment_valid"] is True
    assert res.verification_result["final_sample_state"] == SampleState.VERIFIED.value


def test_recoverable_fault_f03_self_heals(tmp_path: Path) -> None:
    orch = LabSentinelOrchestrator(db_path=tmp_path / "test.db", enable_renderer=True)
    res = orch.run_episode(fault_code="F03", severity=Severity.MEDIUM, trigger_step=1, seed=7)
    assert res.diagnosis["failure_detected"] is True
    assert res.safety_evaluation is not None
    assert res.safety_evaluation["allowed"] is True
    assert res.recovery_outcome is not None
    assert res.recovery_outcome["execution_ok"] is True
    assert res.verification_result["verified"] is True
    assert res.verification_result["final_sample_state"] == SampleState.VERIFIED.value


def test_dropped_sample_f06_quarantined_and_invalid(tmp_path: Path) -> None:
    orch = LabSentinelOrchestrator(db_path=tmp_path / "test.db", enable_renderer=True)
    res = orch.run_episode(fault_code="F06", severity=Severity.HIGH, trigger_step=1, seed=11)
    assert res.diagnosis["failure_detected"] is True
    assert res.diagnosis["fault_code"] == "F06"
    assert res.recovery_outcome is not None
    assert res.recovery_outcome["quarantined"] is True
    assert res.verification_result["experiment_valid"] is False
    assert res.verification_result["final_sample_state"] == SampleState.INVALID.value


def test_all_18_faults_defined() -> None:
    assert len(FAULT_CATALOG) == 18
    for i in range(1, 19):
        assert f"F{i:02d}" in FAULT_CATALOG
