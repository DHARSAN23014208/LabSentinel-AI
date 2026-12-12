"""FastAPI + WebSocket server for LabSentinel AI Laboratory Operations Platform."""

from __future__ import annotations

import base64
from dataclasses import asdict
import json
import os
from pathlib import Path
import tempfile
import threading
import time
from typing import Any, Dict, List, Optional, Set, Tuple
from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response, WebSocket, WebSocketDisconnect, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from labsentinel.config import ARTIFACTS_DIR, CONTAINER_SPECS, DB_PATH, PROJECT_ROOT, SAFETY_LIMITS, STATIONS
from labsentinel.faults.catalog import FAULT_CATALOG, Severity
from labsentinel.integrity.database import node_events_table
from labsentinel.integrity.ledger import SampleState
from sqlalchemy import select
from labsentinel.node.bridge import read_local_studio_state
from labsentinel.security.auth import (
    RateLimiter,
    SESSION_TTL_SECONDS,
    create_signed_token,
    extract_bearer_token,
    has_permission,
    verify_node_token,
    verify_password,
    verify_signed_token,
)

_CORS_ORIGINS = [
    o.strip()
    for o in os.environ.get("LABSENTINEL_CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",")
    if o.strip() and o.strip() != "*"
]

app = FastAPI(title="LabSentinel AI Platform API", version="0.3.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=_CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", "X-Node-Token"],
)

_init_lock = threading.Lock()
_store: Optional[Any] = None
_orchestrator: Optional[Any] = None
_rate_limiter = RateLimiter(max_requests=240, window_seconds=60.0)
_backend_supervisor: Optional[Any] = None
_camera_presets_cache: Optional[Dict[str, str]] = None
_latest_episode: Optional[Dict[str, Any]] = None
_episode_history: List[Dict[str, Any]] = []
_ws_clients: Set[WebSocket] = set()

_twin_model: Optional[Any] = None
_twin_data: Optional[Any] = None
_twin_controller: Optional[Any] = None
_twin_renderer: Optional[Any] = None
_twin_initialized = False


def _get_supervisor() -> Any:
    global _backend_supervisor
    if _backend_supervisor is None:
        with _init_lock:
            if _backend_supervisor is None:
                from labsentinel.safety.supervisor import SafetySupervisor

                _backend_supervisor = SafetySupervisor()
    return _backend_supervisor


def _get_camera_presets() -> Dict[str, str]:
    global _camera_presets_cache
    if _camera_presets_cache is None:
        with _init_lock:
            if _camera_presets_cache is None:
                from labsentinel.sim.lab_scene import CAMERA_PRESETS

                _camera_presets_cache = CAMERA_PRESETS
    return _camera_presets_cache


def _get_store() -> Any:
    global _store
    if _store is None:
        with _init_lock:
            if _store is None:
                from labsentinel.integrity.platform_store import PlatformStore

                _store = PlatformStore(db_path=DB_PATH)
    return _store


def _get_orchestrator() -> Any:
    global _orchestrator
    if _orchestrator is None:
        with _init_lock:
            if _orchestrator is None:
                from labsentinel.orchestrator import LabSentinelOrchestrator

                _orchestrator = LabSentinelOrchestrator(db_path=DB_PATH, enable_renderer=True)
    return _orchestrator


def _get_twin() -> Tuple[Any, Any, Any, Optional[Any]]:
    global _twin_model, _twin_data, _twin_controller, _twin_renderer, _twin_initialized
    if not _twin_initialized:
        with _init_lock:
            if not _twin_initialized:
                import mujoco
                from labsentinel.sim.lab_scene import compile_lab_model
                from labsentinel.sim.robot_control import RobotController

                _twin_model, _twin_data = compile_lab_model(seed=42, position_jitter_m=0.005)
                _twin_controller = RobotController(_twin_model, _twin_data)
                try:
                    _twin_renderer = mujoco.Renderer(_twin_model, height=420, width=640)
                except Exception:
                    _twin_renderer = None
                _twin_initialized = True
    return _twin_model, _twin_data, _twin_controller, _twin_renderer


# ── Request Schemas ──────────────────────────────────────────────────────────
class LoginRequest(BaseModel):
    username: str = Field(min_length=2, max_length=64)
    password: str = Field(min_length=4, max_length=128)


class RunEpisodeRequest(BaseModel):
    fault_code: Optional[str] = None
    severity: str = "MEDIUM"
    trigger_step: int = Field(default=2, ge=0, le=20)
    seed: int = 42
    position_jitter_m: float = Field(default=0.005, ge=0.0, le=0.03)
    compound_secondary_code: Optional[str] = None


class CreateExperimentRequest(BaseModel):
    name: str = Field(min_length=2, max_length=120)
    description: str = Field(default="", max_length=500)
    workflow: str = Field(default="VIAL_TRANSFER_DISPENSE_MIX")
    sample_ids: List[str] = Field(default_factory=lambda: ["VIAL_01", "TUBE_01"])
    fault_code: Optional[str] = None
    severity: Optional[str] = "MEDIUM"
    seed: int = 42


class RegisterSampleRequest(BaseModel):
    run_id: str = Field(min_length=2, max_length=64)
    sample_id: str = Field(min_length=2, max_length=64)
    station: str = "storage"
    reagent: str = "Custom_Reagent"
    volume_ul: float = Field(default=250.0, ge=0.0, le=5000.0)


class QuarantineRequest(BaseModel):
    reason: str = Field(default="Operator quarantine", min_length=2, max_length=240)


class BenchmarkRequest(BaseModel):
    trajectories_per_fault_severity: int = Field(default=50, ge=2, le=100)
    nominal_count: int = Field(default=540, ge=10, le=1000)
    log_mlflow: bool = True


class LiveTransferRequest(BaseModel):
    source_id: str = "VIAL_01"
    dest_station: str = "dispensing"


class ManualJointRequest(BaseModel):
    manual_enabled: bool = True
    arm: List[float] = Field(min_length=5, max_length=5)
    gripper: List[float] = Field(min_length=2, max_length=2)


class NodeHeartbeatRequest(BaseModel):
    node_id: str = Field(min_length=2, max_length=80)
    name: str = Field(min_length=2, max_length=120)
    status: str = "ONLINE"
    capabilities: Dict[str, Any] = Field(default_factory=dict)
    telemetry: Optional[Dict[str, Any]] = None


class NodeEventItem(BaseModel):
    event_id: str = Field(min_length=4, max_length=128)
    event_type: str = Field(min_length=2, max_length=64)
    timestamp: float
    payload: Dict[str, Any] = Field(default_factory=dict)


class NodeEventsBatchRequest(BaseModel):
    node_id: str = Field(min_length=2, max_length=80)
    events: List[NodeEventItem] = Field(default_factory=list, max_length=500)


class CreateUserRequest(BaseModel):
    username: str = Field(min_length=2, max_length=64)
    full_name: str = Field(min_length=2, max_length=120)
    role: str
    password: str = Field(min_length=6, max_length=128)


class UpdateUserRequest(BaseModel):
    role: str
    active: Optional[bool] = None


# ── Auth & RBAC Dependencies ─────────────────────────────────────────────────
def _get_current_user(request: Request) -> Dict[str, Any]:
    client_ip = request.client.host if request.client else "unknown"
    _rate_limiter.check(client_ip)
    token = extract_bearer_token(request)
    if not token:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Missing bearer token")
    payload = verify_signed_token(token)
    store = _get_store()
    if not payload or not store.is_session_valid(str(payload.get("sid", ""))):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or expired session")
    user = store.get_user_by_id(str(payload.get("sub", "")))
    if not user or not user.get("active"):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="User inactive")
    user["sid"] = payload.get("sid")
    return user


def require_perm(permission: str):
    def _dep(user: Dict[str, Any] = Depends(_get_current_user)) -> Dict[str, Any]:
        if not has_permission(user["role"], permission):
            _get_store().log_audit(user["username"], user["role"], "SECURITY", f"DENIED_{permission}", outcome="DENIED")
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=f"Role '{user['role']}' lacks '{permission}' permission")
        return user
    return _dep


def _sync_twin_data_from_snapshot(snap: Optional[Dict[str, Any]]) -> None:
    if not snap or "qpos" not in snap:
        return
    import mujoco

    twin_model, twin_data, _, _ = _get_twin()
    for jname, vals in snap["qpos"].items():
        jid = mujoco.mj_name2id(twin_model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        if jid >= 0:
            adr = int(twin_model.jnt_qposadr[jid])
            twin_data.qpos[adr : adr + len(vals)] = vals
    mujoco.mj_forward(twin_model, twin_data)


async def _broadcast(payload: Dict[str, Any]) -> None:
    dead = []
    msg = json.dumps(payload)
    for ws in list(_ws_clients):
        try:
            await ws.send_text(msg)
        except Exception:
            dead.append(ws)
    for ws in dead:
        _ws_clients.discard(ws)


# ── Public & Auth Endpoints ──────────────────────────────────────────────────
@app.get("/health")
@app.get("/api/health")
def health() -> Dict[str, Any]:
    return {"status": "ok", "service": "LabSentinel AI", "version": "0.3.0", "faults_supported": len(FAULT_CATALOG)}


@app.post("/api/auth/login")
def login(req: LoginRequest, request: Request) -> Dict[str, Any]:
    client_ip = request.client.host if request.client else "unknown"
    _rate_limiter.check(f"login:{client_ip}")
    u = _get_store().get_user_by_username(req.username)
    if not u or not u["active"] or not verify_password(req.password, u["password_hash"]):
        _get_store().log_audit(req.username, "UNKNOWN", "AUTH", "LOGIN_FAILED", outcome="DENIED")
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid credentials")
    sess = _get_store().create_session(u["user_id"], SESSION_TTL_SECONDS)
    token = create_signed_token({"sub": u["user_id"], "username": u["username"], "role": u["role"], "sid": sess["session_id"], "exp": sess["expires_at"]})
    _get_store().log_audit(u["username"], u["role"], "AUTH", "LOGIN_SUCCESS", target=sess["session_id"])
    return {
        "token": token,
        "expires_at": sess["expires_at"],
        "user": {"user_id": u["user_id"], "username": u["username"], "full_name": u["full_name"], "role": u["role"]},
    }


@app.post("/api/auth/logout")
def logout(user: Dict[str, Any] = Depends(_get_current_user)) -> Dict[str, Any]:
    _get_store().revoke_session(str(user["sid"]))
    _get_store().log_audit(user["username"], user["role"], "AUTH", "LOGOUT", target=str(user["sid"]))
    return {"ok": True}


@app.get("/api/auth/me")
def auth_me(user: Dict[str, Any] = Depends(_get_current_user)) -> Dict[str, Any]:
    return user


# ── Core Operations & Digital Twin Endpoints ─────────────────────────────────
@app.get("/api/fault-catalog")
def get_fault_catalog(_: Dict[str, Any] = Depends(require_perm("read"))) -> List[Dict[str, Any]]:
    return [
        {
            "code": f.code,
            "name": f.name,
            "category": f.category.value,
            "description": f.description,
            "recoverable": f.recoverable,
            "default_sample_impact": f.default_sample_impact,
            "primary_signals": f.primary_signals,
        }
        for f in FAULT_CATALOG.values()
    ]


@app.get("/api/state")
def get_state(_: Dict[str, Any] = Depends(require_perm("read"))) -> Dict[str, Any]:
    bench_file = ARTIFACTS_DIR / "benchmark_results.json"
    bench = json.loads(bench_file.read_text(encoding="utf-8")) if bench_file.exists() else None
    exps = _get_store().list_experiments()
    nodes = _get_store().list_nodes()
    return {
        "stations": STATIONS,
        "safety_limits": {
            "max_joint_vel_rad_s": SAFETY_LIMITS.max_joint_vel_rad_s,
            "max_contact_force_n": SAFETY_LIMITS.max_contact_force_n,
            "max_ee_workspace_radius_m": SAFETY_LIMITS.max_ee_workspace_radius_m,
            "min_ee_z_m": SAFETY_LIMITS.min_ee_z_m,
            "max_retries_per_step": SAFETY_LIMITS.max_retries_per_step,
            "abstention_confidence_threshold": SAFETY_LIMITS.abstention_confidence_threshold,
        },
        "latest_episode": _latest_episode,
        "episode_history_count": len(_episode_history),
        "recent_episodes": [
            {
                "run_id": e["run_id"],
                "fault_code": e["fault_code"],
                "severity": e["severity"],
                "verified": e["verification_result"]["verified"],
                "experiment_valid": e["verification_result"]["experiment_valid"],
                "final_sample_state": e["verification_result"]["final_sample_state"],
            }
            for e in _episode_history[-15:]
        ],
        "experiments_count": len(exps),
        "nodes": nodes,
        "emergency_stop_active": _get_supervisor().emergency_stop_active,
        "benchmark": bench,
    }


@app.get("/api/live-twin")
def get_live_twin(_: Dict[str, Any] = Depends(require_perm("read"))) -> Dict[str, Any]:
    snap = read_local_studio_state()
    if snap is not None:
        _get_store().upsert_node("local-mujoco-workstation", "Local MuJoCo Studio Node", "ONLINE", {"mujoco": True, "joints": 7}, {"sim_time": snap.get("sim_time", 0.0), "ncon": snap.get("ncon", 0)})
    live_res_path = ARTIFACTS_DIR / "live_transfer_result.json"
    live_res = json.loads(live_res_path.read_text(encoding="utf-8")) if live_res_path.exists() else None
    objects: Dict[str, Any] = {}
    if snap and "qpos" in snap:
        for sid, spec in CONTAINER_SPECS.items():
            fj = f"{spec['body']}_freejoint"
            if fj in snap["qpos"]:
                objects[sid] = {
                    "body": spec["body"],
                    "kind": spec["kind"],
                    "reagent": spec["reagent"],
                    "color": spec["color"],
                    "pos": snap["qpos"][fj][:3],
                    "quat": snap["qpos"][fj][3:7],
                }
    nodes = _get_store().list_nodes()
    remote_node = next((n for n in nodes if n.get("status") == "ONLINE" and n.get("latest_telemetry")), None)
    remote_tel = remote_node.get("latest_telemetry") if remote_node else None
    if not objects and remote_tel and isinstance(remote_tel.get("sample_locations"), dict):
        objects = remote_tel["sample_locations"]
    joints = (
        {
            k: snap["qpos"][k][0]
            for k in ("j1_pan", "j2_lift", "j3_elbow", "j4_wrist_pitch", "j5_wrist_roll", "j_finger_left", "j_finger_right")
            if k in snap.get("qpos", {})
        }
        if snap
        else {**(remote_tel.get("joints", {}) if remote_tel else {}), **(remote_tel.get("gripper", {}) if remote_tel else {})}
    )
    node_status = "ONLINE" if snap is not None else (nodes[0]["status"] if nodes else "OFFLINE")
    return {
        "studio_connected": snap is not None,
        "remote_node_connected": remote_node is not None,
        "node_id": remote_node["node_id"] if remote_node else ("local-mujoco-workstation" if snap is not None else None),
        "node_name": remote_node["name"] if remote_node else ("Local MuJoCo Studio Node" if snap is not None else None),
        "last_heartbeat": remote_node["last_heartbeat"] if remote_node else None,
        "node_status": node_status,
        "studio_viewer_url": "http://localhost:8080/",
        "sim_time": snap.get("sim_time", 0.0) if snap else (remote_tel.get("sim_time") if remote_tel else None),
        "joints": joints,
        "gripper": remote_tel.get("gripper") if remote_tel else None,
        "robot_pos": remote_tel.get("robot_pos") if remote_tel else None,
        "ncon": snap.get("ncon", 0) if snap else (remote_tel.get("ncon") if remote_tel else None),
        "emergency_stop_active": _get_supervisor().emergency_stop_active,
        "objects": objects,
        "stations": STATIONS,
        "camera_presets": _get_camera_presets(),
        "safety_limits": {
            "max_contact_force_n": SAFETY_LIMITS.max_contact_force_n,
            "max_ee_workspace_radius_m": SAFETY_LIMITS.max_ee_workspace_radius_m,
            "abstention_confidence_threshold": SAFETY_LIMITS.abstention_confidence_threshold,
            "max_retries_per_step": SAFETY_LIMITS.max_retries_per_step,
        },
        "last_transfer": live_res,
    }


@app.get("/api/camera-feed/{preset_key}")
def get_camera_feed(preset_key: str, _: Dict[str, Any] = Depends(require_perm("read"))) -> Dict[str, Any]:
    cam_name = _get_camera_presets().get(preset_key, preset_key)
    snap = read_local_studio_state()
    _sync_twin_data_from_snapshot(snap)
    _, twin_data, _, twin_renderer = _get_twin()
    if twin_renderer is None:
        return {"ok": False, "camera": cam_name, "image_b64": None}
    import cv2

    try:
        twin_renderer.update_scene(twin_data, camera=cam_name)
    except Exception:
        twin_renderer.update_scene(twin_data, camera="cam_lab_overview")
    rgb = twin_renderer.render()
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    b64 = base64.b64encode(buf.tobytes()).decode("ascii") if ok else None
    return {"ok": bool(ok), "camera": cam_name, "sim_time": snap.get("sim_time", 0.0) if snap else None, "image_b64": b64}


@app.post("/api/live-twin/transfer")
def trigger_live_transfer(req: LiveTransferRequest, user: Dict[str, Any] = Depends(require_perm("robot_control"))) -> Dict[str, Any]:
    if req.dest_station not in STATIONS:
        raise HTTPException(status_code=400, detail=f"Unknown destination station: {req.dest_station}")
    if read_local_studio_state() is None:
        raise HTTPException(status_code=503, detail="Simulation node OFFLINE")
    cmd_file = Path(tempfile.gettempdir()) / "labsentinel_studio_cmd.json"
    cmd_file.write_text(json.dumps({"action": "start_transfer", "source_id": req.source_id, "dest_station": req.dest_station}), encoding="utf-8")
    _get_store().log_audit(user["username"], user["role"], "ROBOT", "LIVE_TRANSFER_QUEUED", target=req.source_id, details={"dest_station": req.dest_station})
    return {"ok": True, "queued": "start_transfer", "source_id": req.source_id, "dest_station": req.dest_station}


@app.post("/api/live-twin/reset")
def trigger_live_reset(user: Dict[str, Any] = Depends(require_perm("robot_control"))) -> Dict[str, Any]:
    if read_local_studio_state() is None:
        raise HTTPException(status_code=503, detail="Simulation node OFFLINE")
    cmd_file = Path(tempfile.gettempdir()) / "labsentinel_studio_cmd.json"
    cmd_file.write_text(json.dumps({"action": "reset"}), encoding="utf-8")
    _get_store().log_audit(user["username"], user["role"], "ROBOT", "LIVE_LAB_RESET")
    return {"ok": True, "queued": "reset"}


@app.post("/api/robot/manual")
def send_manual_joint(req: ManualJointRequest, user: Dict[str, Any] = Depends(require_perm("robot_control"))) -> Dict[str, Any]:
    if read_local_studio_state() is None:
        raise HTTPException(status_code=503, detail="Simulation node OFFLINE")
    if req.manual_enabled:
        _, _, twin_controller, _ = _get_twin()
        cand_ee = twin_controller.forward_kinematics(req.arm)  # type: ignore[arg-type]
        if not _get_supervisor().validate_motion_target(cand_ee.tolist()):
            _get_store().log_audit(user["username"], user["role"], "SAFETY", "MANUAL_TARGET_REJECTED", outcome="REJECTED", details={"ee": cand_ee.tolist()})
            raise HTTPException(status_code=400, detail=f"Rejected by SafetySupervisor: EE {cand_ee.round(3).tolist()} violates bounds")
    cmd_file = Path(tempfile.gettempdir()) / "labsentinel_studio_cmd.json"
    cmd_file.write_text(json.dumps({"action": "manual_joint", "manual_enabled": req.manual_enabled, "arm": req.arm, "gripper": req.gripper}), encoding="utf-8")
    _get_store().log_audit(user["username"], user["role"], "ROBOT", "MANUAL_JOINT_CMD", details={"manual_enabled": req.manual_enabled})
    return {"ok": True, "manual_enabled": req.manual_enabled}


@app.post("/api/robot/estop")
def trigger_estop(user: Dict[str, Any] = Depends(require_perm("robot_control"))) -> Dict[str, Any]:
    _get_supervisor().emergency_stop_active = True
    cmd_file = Path(tempfile.gettempdir()) / "labsentinel_studio_cmd.json"
    cmd_file.write_text(json.dumps({"action": "e_stop"}), encoding="utf-8")
    _get_store().log_audit(user["username"], user["role"], "SAFETY", "EMERGENCY_STOP", outcome="TRIGGERED")
    return {"ok": True, "emergency_stop_active": True}


@app.post("/api/robot/reset-safe")
def trigger_reset_safe(user: Dict[str, Any] = Depends(require_perm("robot_control"))) -> Dict[str, Any]:
    _get_supervisor().reset()
    cmd_file = Path(tempfile.gettempdir()) / "labsentinel_studio_cmd.json"
    cmd_file.write_text(json.dumps({"action": "reset_safe"}), encoding="utf-8")
    _get_store().log_audit(user["username"], user["role"], "SAFETY", "RESET_SAFE_POSE")
    return {"ok": True, "emergency_stop_active": False}


# ── Experiments, Episodes & Samples ──────────────────────────────────────────
@app.post("/api/episode/run")
async def run_episode(req: RunEpisodeRequest, user: Dict[str, Any] = Depends(require_perm("experiment_run"))) -> Dict[str, Any]:
    global _latest_episode
    if req.fault_code and not has_permission(user["role"], "fault_inject"):
        raise HTTPException(status_code=403, detail="Role lacks fault_inject permission")
    if req.fault_code and req.fault_code not in FAULT_CATALOG:
        raise HTTPException(status_code=400, detail=f"Unknown fault code: {req.fault_code}")
    sev = Severity(req.severity)
    res = _get_orchestrator().run_episode(
        fault_code=req.fault_code,
        severity=sev,
        trigger_step=req.trigger_step,
        seed=req.seed,
        position_jitter_m=req.position_jitter_m,
        compound_secondary_code=req.compound_secondary_code,
    )
    payload = asdict(res)
    _latest_episode = payload
    _episode_history.append(payload)
    _get_store().log_audit(user["username"], user["role"], "EXPERIMENT", "EPISODE_RUN", target=payload["run_id"], details={"fault_code": req.fault_code, "verified": payload["verification_result"]["verified"]})
    await _broadcast({"type": "episode_completed", "episode": payload})
    return payload


@app.get("/api/experiments")
def list_experiments(_: Dict[str, Any] = Depends(require_perm("read"))) -> List[Dict[str, Any]]:
    return _get_store().list_experiments()


@app.post("/api/experiments")
def create_experiment(req: CreateExperimentRequest, user: Dict[str, Any] = Depends(require_perm("experiment_run"))) -> Dict[str, Any]:
    exp = _get_store().create_experiment(req.name, req.description, req.workflow, req.sample_ids, req.fault_code, req.severity, req.seed, user["username"])
    _get_store().log_audit(user["username"], user["role"], "EXPERIMENT", "EXPERIMENT_CREATED", target=exp["exp_id"], details={"name": req.name})
    return exp


@app.post("/api/experiments/{exp_id}/run")
async def run_saved_experiment(exp_id: str, user: Dict[str, Any] = Depends(require_perm("experiment_run"))) -> Dict[str, Any]:
    exp = _get_store().get_experiment(exp_id)
    if not exp:
        raise HTTPException(status_code=404, detail="Experiment not found")
    if exp["fault_code"] and not has_permission(user["role"], "fault_inject"):
        raise HTTPException(status_code=403, detail="Role lacks fault_inject permission")
    sev = Severity(exp["severity"] or "MEDIUM")
    res = _get_orchestrator().run_episode(fault_code=exp["fault_code"], severity=sev, seed=exp["seed"])
    payload = asdict(res)
    _get_store().update_experiment_run(exp_id, "COMPLETED" if payload["verification_result"]["experiment_valid"] else "FAULT_FLAGGED", payload["run_id"], payload["verification_result"])
    _get_store().log_audit(user["username"], user["role"], "EXPERIMENT", "EXPERIMENT_EXECUTED", target=exp_id, details={"run_id": payload["run_id"]})
    await _broadcast({"type": "experiment_completed", "exp_id": exp_id, "episode": payload})
    return payload


@app.get("/api/samples")
def list_recent_samples(_: Dict[str, Any] = Depends(require_perm("read"))) -> List[Dict[str, Any]]:
    return _get_orchestrator().ledger.list_recent_samples(limit=100)


@app.post("/api/samples/{run_id}/{sample_id}/quarantine")
def quarantine_sample(run_id: str, sample_id: str, req: QuarantineRequest, user: Dict[str, Any] = Depends(require_perm("sample_write"))) -> Dict[str, Any]:
    try:
        eid = _get_orchestrator().ledger.record_operation(run_id, sample_id, "MANUAL_QUARANTINE", user["username"], new_location="quarantine", new_state=SampleState.QUARANTINED, contaminated=True, details={"reason": req.reason})
    except KeyError:
        raise HTTPException(status_code=404, detail="Sample/run not found")
    _get_store().log_audit(user["username"], user["role"], "SAMPLE", "SAMPLE_QUARANTINED", target=f"{run_id}:{sample_id}", details={"reason": req.reason})
    return {"ok": True, "event_id": eid}


@app.get("/api/samples/{run_id}")
def get_samples(run_id: str, _: Dict[str, Any] = Depends(require_perm("read"))) -> List[Dict[str, Any]]:
    return _get_orchestrator().ledger.get_samples(run_id)


# ── Benchmark, PPO, Audit, Nodes, Admin ──────────────────────────────────────
@app.post("/api/benchmark/run")
async def run_benchmark(req: BenchmarkRequest, user: Dict[str, Any] = Depends(require_perm("benchmark_run"))) -> Dict[str, Any]:
    from labsentinel.benchmark.evaluator import run_tracesafe_benchmark

    report = run_tracesafe_benchmark(
        trajectories_per_fault_severity=req.trajectories_per_fault_severity,
        nominal_count=req.nominal_count,
        log_mlflow=req.log_mlflow,
    )
    _get_store().log_audit(user["username"], user["role"], "BENCHMARK", "BENCHMARK_RUN", details={"trajectories": report["dataset_summary"]["total_trajectories"]})
    await _broadcast({"type": "benchmark_completed", "benchmark": report})
    return report


@app.post("/api/ppo/train")
def run_ppo(episodes: int = 20, seed: int = 42, user: Dict[str, Any] = Depends(require_perm("benchmark_run"))) -> Dict[str, Any]:
    from labsentinel.sim.ppo_env import train_ppo_recovery

    out = train_ppo_recovery(total_episodes=episodes, seed=seed)
    _get_store().log_audit(user["username"], user["role"], "ML", "PPO_TRAIN", details={"episodes": episodes, "mean_reward": out["mean_reward"]})
    return {"episodes": out["episodes"], "mean_reward": out["mean_reward"], "final_reward": out["final_reward"]}


@app.get("/api/audit")
def query_system_audit(category: Optional[str] = None, search: Optional[str] = None, limit: int = 200, _: Dict[str, Any] = Depends(require_perm("read"))) -> List[Dict[str, Any]]:
    return _get_store().query_audit(category=category, search=search, limit=limit)


@app.get("/api/audit/export")
def export_system_audit(category: Optional[str] = None, search: Optional[str] = None, user: Dict[str, Any] = Depends(require_perm("export"))) -> Response:
    csv_text = _get_store().export_audit_csv(category=category, search=search)
    _get_store().log_audit(user["username"], user["role"], "AUDIT", "EXPORT_CSV")
    return Response(content=csv_text, media_type="text/csv", headers={"Content-Disposition": "attachment; filename=labsentinel_audit.csv"})


@app.get("/api/audit/{run_id}")
def get_audit(run_id: str, sample_id: Optional[str] = None, _: Dict[str, Any] = Depends(require_perm("read"))) -> List[Dict[str, Any]]:
    return _get_orchestrator().ledger.get_audit_trail(run_id, sample_id=sample_id)


@app.post("/api/nodes/register")
def register_node_endpoint(req: NodeHeartbeatRequest, request: Request) -> Dict[str, Any]:
    ntoken = request.headers.get("X-Node-Token")
    if not verify_node_token(ntoken):
        _get_store().log_audit(req.node_id, "NODE", "SECURITY", "NODE_AUTH_FAILED", outcome="DENIED")
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid node token")
    _get_store().upsert_node(req.node_id, req.name, req.status, req.capabilities, req.telemetry)
    _get_store().log_audit(req.node_id, "NODE", "NODE", "NODE_REGISTERED", target=req.node_id, details={"status": req.status})
    return {"ok": True, "node_id": req.node_id, "status": req.status}


@app.post("/api/nodes/heartbeat")
def node_heartbeat(req: NodeHeartbeatRequest, request: Request) -> Dict[str, Any]:
    ntoken = request.headers.get("X-Node-Token")
    if not verify_node_token(ntoken):
        _get_store().log_audit(req.node_id, "NODE", "SECURITY", "NODE_AUTH_FAILED", outcome="DENIED")
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid node token")
    _get_store().upsert_node(req.node_id, req.name, req.status, req.capabilities, req.telemetry)
    return {"ok": True, "node_id": req.node_id, "status": req.status}


@app.post("/api/nodes/events")
def ingest_node_events(req: NodeEventsBatchRequest, request: Request) -> Dict[str, Any]:
    ntoken = request.headers.get("X-Node-Token")
    if not verify_node_token(ntoken):
        _get_store().log_audit(req.node_id, "NODE", "SECURITY", "NODE_AUTH_FAILED", outcome="DENIED")
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid node token")
    res = _get_store().ingest_node_events(req.node_id, [e.model_dump() for e in req.events])
    return {"ok": True, "node_id": req.node_id, **res}


@app.get("/api/nodes")
def list_nodes(_: Dict[str, Any] = Depends(require_perm("read"))) -> List[Dict[str, Any]]:
    return _get_store().list_nodes()


@app.get("/api/nodes/{node_id}/events")
def list_node_events(node_id: str, limit: int = 100, _: Dict[str, Any] = Depends(require_perm("read"))) -> List[Dict[str, Any]]:
    with _get_store().engine.connect() as conn:
        rows = (
            conn.execute(
                select(node_events_table)
                .where(node_events_table.c.node_id == node_id)
                .order_by(node_events_table.c.timestamp.desc())
                .limit(min(limit, 500))
            )
            .mappings()
            .all()
        )
        out: List[Dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            d["payload"] = json.loads(d.pop("payload_json"))
            out.append(d)
        return out


@app.get("/api/admin/users")
def admin_list_users(_: Dict[str, Any] = Depends(require_perm("admin"))) -> List[Dict[str, Any]]:
    return _get_store().list_users()


@app.post("/api/admin/users")
def admin_create_user(req: CreateUserRequest, user: Dict[str, Any] = Depends(require_perm("admin"))) -> Dict[str, Any]:
    created = _get_store().create_user(req.username, req.full_name, req.role, req.password)
    _get_store().log_audit(user["username"], user["role"], "ADMIN", "USER_CREATED", target=req.username, details={"role": req.role})
    return created


@app.patch("/api/admin/users/{user_id}")
def admin_update_user(user_id: str, req: UpdateUserRequest, user: Dict[str, Any] = Depends(require_perm("admin"))) -> Dict[str, Any]:
    ok = _get_store().update_user_role(user_id, req.role, req.active)
    if not ok:
        raise HTTPException(status_code=404, detail="User not found")
    _get_store().log_audit(user["username"], user["role"], "ADMIN", "USER_UPDATED", target=user_id, details={"role": req.role, "active": req.active})
    return {"ok": True}


@app.get("/api/admin/sessions")
def admin_list_sessions(_: Dict[str, Any] = Depends(require_perm("admin"))) -> List[Dict[str, Any]]:
    return _get_store().list_sessions()


@app.post("/api/admin/sessions/{session_id}/revoke")
def admin_revoke_session(session_id: str, user: Dict[str, Any] = Depends(require_perm("admin"))) -> Dict[str, Any]:
    _get_store().revoke_session(session_id)
    _get_store().log_audit(user["username"], user["role"], "ADMIN", "SESSION_REVOKED", target=session_id)
    return {"ok": True}


@app.get("/api/admin/config")
def admin_config(_: Dict[str, Any] = Depends(require_perm("admin"))) -> Dict[str, Any]:
    return {
        "cors_origins": _CORS_ORIGINS,
        "session_ttl_seconds": SESSION_TTL_SECONDS,
        "safety_limits": {
            "max_joint_vel_rad_s": SAFETY_LIMITS.max_joint_vel_rad_s,
            "max_contact_force_n": SAFETY_LIMITS.max_contact_force_n,
            "max_ee_workspace_radius_m": SAFETY_LIMITS.max_ee_workspace_radius_m,
            "min_ee_z_m": SAFETY_LIMITS.min_ee_z_m,
            "max_retries_per_step": SAFETY_LIMITS.max_retries_per_step,
            "abstention_confidence_threshold": SAFETY_LIMITS.abstention_confidence_threshold,
        },
        "faults_catalog_count": len(FAULT_CATALOG),
    }


def _is_ws_origin_allowed(ws: WebSocket) -> bool:
    origin = ws.headers.get("origin")
    if not origin:
        return True
    if origin in _CORS_ORIGINS:
        return True
    host = ws.headers.get("host", "")
    if host and origin in (f"https://{host}", f"http://{host}"):
        return True
    return False


@app.websocket("/ws/live")
async def websocket_live(ws: WebSocket, token: Optional[str] = Query(default=None)) -> None:
    if not _is_ws_origin_allowed(ws):
        await ws.close(code=1008)
        return
    store = _get_store()
    payload = verify_signed_token(token) if token else None
    if not payload or not store.is_session_valid(str(payload.get("sid", ""))):
        await ws.close(code=1008)
        return
    await ws.accept()
    _ws_clients.add(ws)
    try:
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        _ws_clients.discard(ws)


# ── Unified Frontend Serving (Single-URL Render Deployment) ──────────────────
_DASHBOARD_DIST = PROJECT_ROOT / "dashboard" / "dist"
if (_DASHBOARD_DIST / "assets").exists():
    app.mount("/assets", StaticFiles(directory=str(_DASHBOARD_DIST / "assets")), name="dashboard-assets")


@app.get("/{full_path:path}", include_in_schema=False)
def serve_spa(full_path: str) -> Response:
    if full_path == "api" or full_path.startswith("api/") or full_path == "ws" or full_path.startswith("ws/"):
        raise HTTPException(status_code=404, detail="Not Found")
    if full_path:
        dist_root = _DASHBOARD_DIST.resolve()
        candidate = (dist_root / full_path).resolve()
        if dist_root in candidate.parents and candidate.is_file():
            return FileResponse(str(candidate))
    index_file = _DASHBOARD_DIST / "index.html"
    if index_file.exists():
        return FileResponse(str(index_file))
    raise HTTPException(status_code=404, detail="Dashboard dist not built")
