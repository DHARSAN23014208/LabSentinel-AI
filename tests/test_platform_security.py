"""Security, RBAC, CORS, WebSocket, experiment lifecycle, and hybrid node tests."""

from __future__ import annotations

from fastapi.testclient import TestClient
import pytest
from starlette.websockets import WebSocketDisconnect

from labsentinel.api.server import app


def _login(client: TestClient, username: str, password: str) -> dict:
    r = client.post("/api/auth/login", json={"username": username, "password": password})
    assert r.status_code == 200
    return {"Authorization": f"Bearer {r.json()['token']}"}


def test_unauthenticated_access_blocked() -> None:
    client = TestClient(app)
    assert client.get("/api/health").status_code == 200
    for ep in ("/api/state", "/api/live-twin", "/api/experiments", "/api/admin/users"):
        assert client.get(ep).status_code == 401
    assert client.post("/api/episode/run", json={"seed": 42}).status_code == 401


def test_rbac_enforcement() -> None:
    client = TestClient(app)
    h_viewer = _login(client, "viewer", "Viewer!2026")
    h_op = _login(client, "operator", "Operator!2026")
    h_admin = _login(client, "admin", "AdminLab!2026")

    # Viewer is read-only
    assert client.get("/api/state", headers=h_viewer).status_code == 200
    assert client.post("/api/episode/run", json={"seed": 42}, headers=h_viewer).status_code == 403

    # Operator cannot run benchmarks, inject faults, or access admin
    assert client.post("/api/episode/run", json={"fault_code": "F01", "seed": 42}, headers=h_op).status_code == 403
    assert client.get("/api/admin/users", headers=h_op).status_code == 403

    # Admin can access admin endpoints
    r_users = client.get("/api/admin/users", headers=h_admin)
    assert r_users.status_code == 200
    assert len(r_users.json()) >= 4


def test_cors_blocks_arbitrary_origin() -> None:
    client = TestClient(app)
    r = client.options("/api/health", headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "GET"})
    assert r.headers.get("access-control-allow-origin") != "https://evil.example"
    assert r.headers.get("access-control-allow-origin") != "*"


def test_websocket_requires_valid_token() -> None:
    client = TestClient(app)
    with pytest.raises((WebSocketDisconnect, Exception)):
        with client.websocket_connect("/ws/live?token=invalid.token"):
            pass

    h = _login(client, "viewer", "Viewer!2026")
    tok = h["Authorization"].split(" ", 1)[1]
    with client.websocket_connect(f"/ws/live?token={tok}") as ws:
        assert ws is not None


def test_node_heartbeat_auth_and_experiment_lifecycle() -> None:
    client = TestClient(app)
    h_res = _login(client, "researcher", "Research!2026")

    # Invalid node token rejected
    r_bad = client.post("/api/nodes/heartbeat", json={"node_id": "n1", "name": "TestNode", "status": "ONLINE"}, headers={"X-Node-Token": "wrong"})
    assert r_bad.status_code == 401

    # Valid node token accepted
    r_ok = client.post("/api/nodes/heartbeat", json={"node_id": "n1", "name": "TestNode", "status": "ONLINE"}, headers={"X-Node-Token": "labsentinel-local-node-dev-token"})
    assert r_ok.status_code == 200

    # Create and execute experiment + export audit CSV
    r_exp = client.post("/api/experiments", json={"name": "Security Test Exp", "seed": 42}, headers=h_res)
    assert r_exp.status_code == 200
    exp_id = r_exp.json()["exp_id"]

    r_run = client.post(f"/api/experiments/{exp_id}/run", headers=h_res)
    assert r_run.status_code == 200

    r_csv = client.get("/api/audit/export", headers=h_res)
    assert r_csv.status_code == 200
    assert "audit_id,timestamp,actor" in r_csv.text
