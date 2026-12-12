"""End-to-end tests for Phase 4 (CORS/WebSocket security) & Phase 5 (Hybrid Node Integration)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from fastapi.testclient import TestClient
import pytest
from starlette.websockets import WebSocketDisconnect

from labsentinel.api.server import _CORS_ORIGINS, app
from labsentinel.node.bridge import (
    SYNC_ACKED,
    SYNC_PENDING,
    LocalNodeJournal,
    NodeConfig,
    enqueue_experiment_event,
    enqueue_fault_event,
    enqueue_safety_event,
    push_heartbeat_once,
    register_node,
    run_sync_with_retry,
)


def _login(client: TestClient, username: str, password: str) -> dict:
    r = client.post("/api/auth/login", json={"username": username, "password": password})
    assert r.status_code == 200
    return {"Authorization": f"Bearer {r.json()['token']}"}


def test_cors_no_wildcard_and_ws_origin_validation() -> None:
    assert "*" not in _CORS_ORIGINS
    client = TestClient(app)
    h = _login(client, "viewer", "Viewer!2026")
    tok = h["Authorization"].split(" ", 1)[1]

    # Disallowed Origin on WebSocket must be rejected
    with pytest.raises((WebSocketDisconnect, Exception)):
        with client.websocket_connect(f"/ws/live?token={tok}", headers={"Origin": "https://evil.example"}):
            pass

    # Allowed Origin on WebSocket succeeds
    allowed_origin = _CORS_ORIGINS[0] if _CORS_ORIGINS else "http://localhost:5173"
    with client.websocket_connect(f"/ws/live?token={tok}", headers={"Origin": allowed_origin}) as ws:
        assert ws is not None


def test_hybrid_node_registration_telemetry_offline_journal_and_idempotent_sync(tmp_path: Path) -> None:
    client = TestClient(app)
    h_op = _login(client, "operator", "Operator!2026")
    journal = LocalNodeJournal(tmp_path / "hybrid_journal.db")
    cfg = NodeConfig(
        node_id="hybrid-win-node-01",
        node_name="Windows MuJoCo Hybrid Node",
        backend_url="http://testserver",
        journal_db_path=tmp_path / "hybrid_journal.db",
    )

    def _post_via_testclient(url: str, body: Dict[str, Any], headers: Dict[str, str]) -> Dict[str, Any]:
        path = "/" + url.split("://", 1)[1].split("/", 1)[1]
        r = client.post(path, json=body, headers=headers)
        assert r.status_code == 200, r.text
        return r.json()

    # 1. Invalid node token rejected on register
    r_bad = client.post(
        "/api/nodes/register",
        json={"node_id": cfg.node_id, "name": cfg.node_name, "status": "ONLINE"},
        headers={"X-Node-Token": "invalid-token"},
    )
    assert r_bad.status_code == 401

    # 2. Node registration succeeds
    reg_res = register_node(cfg=cfg, sender=_post_via_testclient)
    assert reg_res["ok"] is True
    assert reg_res["node_id"] == cfg.node_id

    # 3. Heartbeat with full robot pos, joints, gripper & sample location telemetry
    fake_snap = {
        "sim_time": 12.5,
        "ncon": 1,
        "ee_pos": [0.22, -0.10, 0.34],
        "qpos": {
            "j1_pan": [0.15],
            "j2_lift": [0.42],
            "j3_elbow": [0.88],
            "j4_wrist_pitch": [1.55],
            "j5_wrist_roll": [-0.05],
            "j_finger_left": [0.014],
            "j_finger_right": [0.014],
            "vial_01_freejoint": [0.25, -0.15, 0.055, 1.0, 0.0, 0.0, 0.0],
        },
    }
    hb_res = push_heartbeat_once(cfg=cfg, snap=fake_snap, sender=_post_via_testclient, status_override="ONLINE")
    assert hb_res["ok"] is True

    # Cloud /api/live-twin reflects hybrid node telemetry (joints, gripper, robot_pos, sample_locations)
    twin_res = client.get("/api/live-twin", headers=h_op)
    assert twin_res.status_code == 200
    twin = twin_res.json()
    assert twin["remote_node_connected"] is True
    assert twin["node_id"] == cfg.node_id
    assert twin["sim_time"] == 12.5
    assert twin["robot_pos"] == [0.22, -0.10, 0.34]
    assert twin["joints"]["j1_pan"] == pytest.approx(0.15)
    assert twin["gripper"]["aperture_m"] == pytest.approx(0.028)
    assert "VIAL_01" in twin["objects"]

    # 4. Record experiment, fault, and safety events offline
    e_exp = enqueue_experiment_event(journal, cfg.node_id, "run_hybrid_01", "COMPLETED", {"valid": True})
    e_flt = enqueue_fault_event(journal, cfg.node_id, "F03", "MEDIUM", {"recovered": True})
    e_saf = enqueue_safety_event(journal, cfg.node_id, "EMERGENCY_STOP", True, {"reason": "test_estop"})
    assert len(journal.pending_events()) == 3

    # 5. Simulate offline failure followed by reconnection & retry
    attempts = {"n": 0}

    def _flaky_sender(url: str, body: Dict[str, Any], headers: Dict[str, str]) -> Dict[str, Any]:
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise ConnectionError("cloud temporarily unreachable")
        return _post_via_testclient(url, body, headers)

    sync_res = run_sync_with_retry(cfg=cfg, journal=journal, sender=_flaky_sender, max_attempts=3, backoff_s=0.0)
    assert sync_res["attempts"] == 2
    assert sync_res["acked"] == 3
    assert sync_res["pending"] == 0
    assert all(ev["sync_status"] == SYNC_ACKED for ev in journal.all_events())

    # 6. Verify events persisted in cloud DB via GET /api/nodes/{node_id}/events
    ev_res = client.get(f"/api/nodes/{cfg.node_id}/events", headers=h_op)
    assert ev_res.status_code == 200
    fetched_ids = {row["event_id"] for row in ev_res.json()}
    assert {e_exp, e_flt, e_saf}.issubset(fetched_ids)

    # 7. Idempotent re-delivery produces zero duplicates
    dup_res = client.post(
        "/api/nodes/events",
        json={
            "node_id": cfg.node_id,
            "events": [
                {"event_id": e_exp, "event_type": "EXPERIMENT_EVENT", "timestamp": 1.0, "payload": {"run_id": "run_hybrid_01"}}
            ],
        },
        headers={"X-Node-Token": cfg.node_token},
    )
    assert dup_res.status_code == 200
    assert dup_res.json()["inserted_count"] == 0
    assert dup_res.json()["duplicate_count"] == 1
