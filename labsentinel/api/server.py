"""FastAPI + WebSocket server for LabSentinel AI dashboard, live digital twin, and experiments."""

from __future__ import annotations

import base64
from dataclasses import asdict
import json
from pathlib import Path
import tempfile
from typing import Any, Dict, List, Optional, Set
import cv2
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
import mujoco
from pydantic import BaseModel

from labsentinel.benchmark.evaluator import run_tracesafe_benchmark
from labsentinel.config import ARTIFACTS_DIR, CONTAINER_SPECS, DB_PATH, STATIONS
from labsentinel.faults.catalog import FAULT_CATALOG, Severity
from labsentinel.orchestrator import LabSentinelOrchestrator
from labsentinel.sim.lab_scene import CAMERA_PRESETS, compile_lab_model
from labsentinel.sim.ppo_env import train_ppo_recovery

app = FastAPI(title="LabSentinel AI API", version="0.2.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_orchestrator = LabSentinelOrchestrator(db_path=DB_PATH, enable_renderer=True)
_latest_episode: Optional[Dict[str, Any]] = None
_episode_history: List[Dict[str, Any]] = []
_ws_clients: Set[WebSocket] = set()

# Reusable offscreen renderer for live digital-twin camera feeds
_twin_model, _twin_data = compile_lab_model(seed=42, position_jitter_m=0.005)
_twin_renderer: Optional[mujoco.Renderer] = None
try:
    _twin_renderer = mujoco.Renderer(_twin_model, height=420, width=640)
except Exception:
    _twin_renderer = None


class RunEpisodeRequest(BaseModel):
    fault_code: Optional[str] = None
    severity: str = "MEDIUM"
    trigger_step: int = 2
    seed: int = 42
    position_jitter_m: float = 0.005
    compound_secondary_code: Optional[str] = None


class BenchmarkRequest(BaseModel):
    trajectories_per_fault_severity: int = 50
    nominal_count: int = 540
    log_mlflow: bool = True


class LiveTransferRequest(BaseModel):
    source_id: str = "VIAL_01"
    dest_station: str = "dispensing"


def _read_studio_snapshot() -> Optional[Dict[str, Any]]:
    td = Path(tempfile.gettempdir())
    for session_name in ("mujoco_studio_session_admin.json", "mujoco_studio_session_default.json"):
        sp = td / session_name
        if sp.exists():
            try:
                sess = json.loads(sp.read_text(encoding="utf-8"))
                snap_path = Path(sess.get("snapshot_file", ""))
                if snap_path.exists():
                    return json.loads(snap_path.read_text(encoding="utf-8"))
            except Exception:
                pass
    return None


def _sync_twin_data_from_snapshot(snap: Optional[Dict[str, Any]]) -> None:
    if not snap or "qpos" not in snap:
        return
    for jname, vals in snap["qpos"].items():
        jid = mujoco.mj_name2id(_twin_model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        if jid >= 0:
            adr = int(_twin_model.jnt_qposadr[jid])
            _twin_data.qpos[adr : adr + len(vals)] = vals
    mujoco.mj_forward(_twin_model, _twin_data)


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


@app.get("/api/health")
def health() -> Dict[str, Any]:
    return {"status": "ok", "service": "LabSentinel AI", "faults_supported": len(FAULT_CATALOG)}


@app.get("/api/fault-catalog")
def get_fault_catalog() -> List[Dict[str, Any]]:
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
def get_state() -> Dict[str, Any]:
    bench_file = ARTIFACTS_DIR / "benchmark_results.json"
    bench = json.loads(bench_file.read_text(encoding="utf-8")) if bench_file.exists() else None
    return {
        "stations": STATIONS,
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
        "benchmark": bench,
    }


@app.get("/api/live-twin")
def get_live_twin() -> Dict[str, Any]:
    """Return real-time synchronized MuJoCo Studio state, object poses, and transfer status."""
    snap = _read_studio_snapshot()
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
    return {
        "studio_connected": snap is not None,
        "studio_viewer_url": "http://localhost:8080/",
        "sim_time": snap.get("sim_time", 0.0) if snap else 0.0,
        "joints": {k: snap["qpos"][k][0] for k in ("j1_pan", "j2_lift", "j3_elbow", "j4_wrist_pitch", "j5_wrist_roll", "j_finger_left", "j_finger_right") if snap and k in snap.get("qpos", {})},
        "ncon": snap.get("ncon", 0) if snap else 0,
        "objects": objects,
        "stations": STATIONS,
        "camera_presets": CAMERA_PRESETS,
        "last_transfer": live_res,
    }


@app.get("/api/camera-feed/{preset_key}")
def get_camera_feed(preset_key: str) -> Dict[str, Any]:
    """Render an authentic MuJoCo PBR camera frame synced to the live Studio qpos."""
    cam_name = CAMERA_PRESETS.get(preset_key, preset_key)
    snap = _read_studio_snapshot()
    _sync_twin_data_from_snapshot(snap)
    if _twin_renderer is None:
        return {"ok": False, "camera": cam_name, "image_b64": None}
    try:
        _twin_renderer.update_scene(_twin_data, camera=cam_name)
    except Exception:
        _twin_renderer.update_scene(_twin_data, camera="cam_lab_overview")
    rgb = _twin_renderer.render()
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    b64 = base64.b64encode(buf.tobytes()).decode("ascii") if ok else None
    return {"ok": bool(ok), "camera": cam_name, "sim_time": snap.get("sim_time", 0.0) if snap else 0.0, "image_b64": b64}


@app.post("/api/live-twin/transfer")
def trigger_live_transfer(req: LiveTransferRequest) -> Dict[str, Any]:
    cmd_file = Path(tempfile.gettempdir()) / "labsentinel_studio_cmd.json"
    cmd_file.write_text(json.dumps({"action": "start_transfer", "source_id": req.source_id, "dest_station": req.dest_station}), encoding="utf-8")
    return {"ok": True, "queued": "start_transfer", "source_id": req.source_id, "dest_station": req.dest_station}


@app.post("/api/live-twin/reset")
def trigger_live_reset() -> Dict[str, Any]:
    cmd_file = Path(tempfile.gettempdir()) / "labsentinel_studio_cmd.json"
    cmd_file.write_text(json.dumps({"action": "reset"}), encoding="utf-8")
    return {"ok": True, "queued": "reset"}


@app.post("/api/episode/run")
async def run_episode(req: RunEpisodeRequest) -> Dict[str, Any]:
    global _latest_episode
    sev = Severity(req.severity)
    res = _orchestrator.run_episode(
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
    await _broadcast({"type": "episode_completed", "episode": payload})
    return payload


@app.post("/api/benchmark/run")
async def run_benchmark(req: BenchmarkRequest) -> Dict[str, Any]:
    report = run_tracesafe_benchmark(
        trajectories_per_fault_severity=req.trajectories_per_fault_severity,
        nominal_count=req.nominal_count,
        log_mlflow=req.log_mlflow,
    )
    await _broadcast({"type": "benchmark_completed", "benchmark": report})
    return report


@app.post("/api/ppo/train")
def run_ppo(episodes: int = 20, seed: int = 42) -> Dict[str, Any]:
    out = train_ppo_recovery(total_episodes=episodes, seed=seed)
    return {"episodes": out["episodes"], "mean_reward": out["mean_reward"], "final_reward": out["final_reward"]}


@app.get("/api/samples/{run_id}")
def get_samples(run_id: str) -> List[Dict[str, Any]]:
    return _orchestrator.ledger.get_samples(run_id)


@app.get("/api/audit/{run_id}")
def get_audit(run_id: str, sample_id: Optional[str] = None) -> List[Dict[str, Any]]:
    return _orchestrator.ledger.get_audit_trail(run_id, sample_id=sample_id)


@app.websocket("/ws/live")
async def websocket_live(ws: WebSocket) -> None:
    await ws.accept()
    _ws_clients.add(ws)
    try:
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        _ws_clients.discard(ws)
