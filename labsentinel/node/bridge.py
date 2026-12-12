"""Private Simulation Node Bridge for hybrid LabSentinel deployment.

Allows a private MuJoCo simulation node on the user's workstation or private
server to push authenticated outbound heartbeats & state to the backend without
exposing local MuJoCo Studio ports to the public internet.

Includes a durable local SQLite event journal (PENDING -> ACKED) so the
private simulation node continues recording events offline and syncs idempotently
when the cloud backend is reachable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import time
from typing import Any, Callable, Dict, List, Optional
import urllib.request
import uuid

from labsentinel.config import DATA_DIR

SYNC_PENDING = "PENDING"
SYNC_ACKED = "ACKED"


@dataclass
class NodeConfig:
    node_id: str = os.environ.get("LABSENTINEL_NODE_ID", "local-mujoco-workstation")
    node_name: str = os.environ.get("LABSENTINEL_NODE_NAME", "Private MuJoCo Studio Node")
    backend_url: str = os.environ.get("LABSENTINEL_BACKEND_URL", "http://127.0.0.1:8000")
    node_token: str = os.environ.get("LABSENTINEL_NODE_TOKEN", "labsentinel-local-node-dev-token")
    journal_db_path: Path = field(
        default_factory=lambda: Path(
            os.environ.get("LABSENTINEL_NODE_JOURNAL_PATH", str(DATA_DIR / "node_journal.db"))
        )
    )


class LocalNodeJournal:
    """Durable local SQLite event journal for offline-capable simulation nodes."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS node_event_journal (
                    event_id TEXT PRIMARY KEY,
                    node_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    timestamp REAL NOT NULL,
                    payload_json TEXT NOT NULL,
                    sync_status TEXT NOT NULL DEFAULT 'PENDING',
                    retry_count INTEGER NOT NULL DEFAULT 0,
                    last_error TEXT,
                    created_at REAL NOT NULL,
                    acked_at REAL
                );

                CREATE INDEX IF NOT EXISTS idx_node_journal_status
                    ON node_event_journal(sync_status, created_at ASC);
                """
            )

    def enqueue(
        self,
        node_id: str,
        event_type: str,
        payload: Dict[str, Any],
        event_id: Optional[str] = None,
        timestamp: Optional[float] = None,
    ) -> str:
        """Append a new event with unique event_id and PENDING status."""
        eid = event_id or f"nev_{uuid.uuid4().hex}"
        now = time.time()
        ts = float(timestamp) if timestamp is not None else now
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO node_event_journal
                (event_id, node_id, event_type, timestamp, payload_json, sync_status, retry_count, created_at)
                VALUES (?, ?, ?, ?, ?, ?, 0, ?)
                ON CONFLICT(event_id) DO NOTHING
                """,
                (eid, node_id, event_type, ts, json.dumps(payload), SYNC_PENDING, now),
            )
        return eid

    def pending_events(self, limit: int = 50) -> List[Dict[str, Any]]:
        """Return oldest PENDING events awaiting cloud acknowledgement."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM node_event_journal
                WHERE sync_status = ?
                ORDER BY created_at ASC
                LIMIT ?
                """,
                (SYNC_PENDING, limit),
            ).fetchall()
            return [self._row_to_dict(r) for r in rows]

    def all_events(self, limit: int = 200) -> List[Dict[str, Any]]:
        """Return journaled events (both PENDING and ACKED) without deleting any."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM node_event_journal ORDER BY created_at ASC LIMIT ?",
                (limit,),
            ).fetchall()
            return [self._row_to_dict(r) for r in rows]

    def mark_acked(self, event_ids: List[str]) -> int:
        """Transition acknowledged events from PENDING to ACKED (never deleted)."""
        if not event_ids:
            return 0
        now = time.time()
        placeholders = ",".join("?" for _ in event_ids)
        with self._connect() as conn:
            cur = conn.execute(
                f"""
                UPDATE node_event_journal
                SET sync_status = ?, acked_at = ?, last_error = NULL
                WHERE event_id IN ({placeholders})
                """,
                [SYNC_ACKED, now, *event_ids],
            )
            return cur.rowcount

    def mark_retry_failed(self, event_ids: List[str], error: str) -> None:
        """Record a failed sync attempt while preserving PENDING status for retry."""
        if not event_ids:
            return
        placeholders = ",".join("?" for _ in event_ids)
        with self._connect() as conn:
            conn.execute(
                f"""
                UPDATE node_event_journal
                SET retry_count = retry_count + 1, last_error = ?
                WHERE event_id IN ({placeholders}) AND sync_status = ?
                """,
                [error[:500], *event_ids, SYNC_PENDING],
            )

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
        d = dict(row)
        d["payload"] = json.loads(d.pop("payload_json"))
        return d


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


def _default_http_post(url: str, body: Dict[str, Any], headers: Dict[str, str]) -> Dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    return json.loads(urllib.request.urlopen(req, timeout=4).read().decode("utf-8"))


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
    return _default_http_post(
        f"{cfg.backend_url}/api/nodes/heartbeat",
        payload,
        {"Content-Type": "application/json", "X-Node-Token": cfg.node_token},
    )


def sync_pending_events(
    cfg: Optional[NodeConfig] = None,
    journal: Optional[LocalNodeJournal] = None,
    sender: Optional[Callable[[str, Dict[str, Any], Dict[str, str]], Dict[str, Any]]] = None,
    batch_size: int = 50,
) -> Dict[str, Any]:
    """Flush PENDING journal events to cloud backend and mark acknowledged ones ACKED."""
    cfg = cfg or NodeConfig()
    journal = journal or LocalNodeJournal(cfg.journal_db_path)
    batch = journal.pending_events(limit=batch_size)
    if not batch:
        return {"sent": 0, "acked": 0, "pending": 0}

    url = f"{cfg.backend_url.rstrip('/')}/api/nodes/events"
    body = {
        "node_id": cfg.node_id,
        "events": [
            {
                "event_id": ev["event_id"],
                "event_type": ev["event_type"],
                "timestamp": ev["timestamp"],
                "payload": ev["payload"],
            }
            for ev in batch
        ],
    }
    headers = {"Content-Type": "application/json", "X-Node-Token": cfg.node_token}
    post_fn = sender or _default_http_post
    try:
        resp = post_fn(url, body, headers)
        acked_ids = [str(eid) for eid in resp.get("acked_event_ids", [])]
        acked_count = journal.mark_acked(acked_ids)
        remaining = len(journal.pending_events(limit=1000))
        return {"sent": len(batch), "acked": acked_count, "pending": remaining}
    except Exception as exc:
        journal.mark_retry_failed([ev["event_id"] for ev in batch], str(exc))
        remaining = len(journal.pending_events(limit=1000))
        return {"sent": len(batch), "acked": 0, "pending": remaining, "error": str(exc)}
