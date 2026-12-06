"""Private Simulation Node Bridge for hybrid LabSentinel deployment.

Allows a private MuJoCo simulation node on the user's workstation or private
server to push authenticated outbound heartbeats & state to the backend without
exposing local MuJoCo Studio ports to the public internet.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import tempfile
import time
from typing import Any, Dict, List, Optional
import urllib.request


@dataclass
class NodeConfig:
    node_id: str = os.environ.get("LABSENTINEL_NODE_ID", "local-mujoco-workstation")
    node_name: str = os.environ.get("LABSENTINEL_NODE_NAME", "Private MuJoCo Studio Node")
    backend_url: str = os.environ.get("LABSENTINEL_BACKEND_URL", "http://127.0.0.1:8000")
    node_token: str = os.environ.get("LABSENTINEL_NODE_TOKEN", "labsentinel-local-node-dev-token")


def read_local_studio_state() -> Optional[Dict[str, Any]]:
    """Read local MuJoCo Studio session & snapshot without touching workspace files."""
    td = Path(tempfile.gettempdir())
    for session_name in ("mujoco_studio_session_admin.json", "mujoco_studio_session_default.json"):
        sp = td / session_name
        if sp.exists():
            try:
                sess = json.loads(sp.read_text(encoding="utf-8"))
                snap_path = Path(sess.get("snapshot_file", ""))
                ctrl_port = sess.get("control_port")
                # Check if Studio control port actually responds
                if ctrl_port:
                    urllib.request.urlopen(f"http://127.0.0.1:{ctrl_port}/_studio/status", timeout=1.2).read()
                if snap_path.exists():
                    return json.loads(snap_path.read_text(encoding="utf-8"))
            except Exception:
                pass
    return None


def push_heartbeat_once(cfg: Optional[NodeConfig] = None) -> Dict[str, Any]:
    """Send one authenticated outbound heartbeat from private node to backend."""
    cfg = cfg or NodeConfig()
    snap = read_local_studio_state()
    status = "ONLINE" if snap is not None else "OFFLINE"
    payload = {
        "node_id": cfg.node_id,
        "name": cfg.node_name,
        "status": status,
        "capabilities": {"mujoco": True, "studio_sidecar": snap is not None, "joints": 7},
        "telemetry": {"sim_time": snap.get("sim_time", 0.0), "ncon": snap.get("ncon", 0)} if snap else None,
    }
    req = urllib.request.Request(
        f"{cfg.backend_url}/api/nodes/heartbeat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "X-Node-Token": cfg.node_token},
        method="POST",
    )
    resp = json.loads(urllib.request.urlopen(req, timeout=4).read().decode("utf-8"))
    return resp
