"""Non-destructive SQLite platform store for users, sessions, experiments, nodes, and system audit."""

from __future__ import annotations

import csv
import io
import json
import os
from pathlib import Path
import sqlite3
import time
from typing import Any, Dict, List, Optional
import uuid

from labsentinel.config import DB_PATH
from labsentinel.security.auth import Role, hash_password


class PlatformStore:
    """Extends the LabSentinel SQLite database without altering existing samples/audit_events."""

    def __init__(self, db_path: Path | str = DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()
        self._bootstrap_default_users()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    user_id TEXT PRIMARY KEY,
                    username TEXT UNIQUE NOT NULL,
                    full_name TEXT NOT NULL,
                    role TEXT NOT NULL,
                    password_hash TEXT NOT NULL,
                    active INTEGER NOT NULL DEFAULT 1,
                    created_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    issued_at REAL NOT NULL,
                    expires_at REAL NOT NULL,
                    revoked INTEGER NOT NULL DEFAULT 0,
                    FOREIGN KEY (user_id) REFERENCES users(user_id)
                );

                CREATE TABLE IF NOT EXISTS experiments (
                    exp_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    description TEXT NOT NULL,
                    workflow TEXT NOT NULL,
                    sample_ids_json TEXT NOT NULL,
                    fault_code TEXT,
                    severity TEXT,
                    seed INTEGER NOT NULL DEFAULT 42,
                    status TEXT NOT NULL DEFAULT 'CREATED',
                    run_id TEXT,
                    result_summary_json TEXT,
                    created_by TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS simulation_nodes (
                    node_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    status TEXT NOT NULL,
                    last_heartbeat REAL NOT NULL,
                    capabilities_json TEXT NOT NULL,
                    latest_telemetry_json TEXT
                );

                CREATE TABLE IF NOT EXISTS system_audit (
                    audit_id TEXT PRIMARY KEY,
                    timestamp REAL NOT NULL,
                    actor TEXT NOT NULL,
                    role TEXT NOT NULL,
                    category TEXT NOT NULL,
                    action TEXT NOT NULL,
                    target TEXT,
                    outcome TEXT NOT NULL,
                    details_json TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_sys_audit_ts ON system_audit(timestamp DESC);
                CREATE INDEX IF NOT EXISTS idx_exp_created ON experiments(created_at DESC);
                """
            )

    def _bootstrap_default_users(self) -> None:
        with self._connect() as conn:
            cnt = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
            if cnt > 0:
                return
            now = time.time()
            defaults = [
                ("admin", "Lab Administrator", Role.ADMINISTRATOR.value, os.environ.get("LABSENTINEL_ADMIN_PASS", "AdminLab!2026")),
                ("researcher", "Lead Researcher", Role.RESEARCHER.value, os.environ.get("LABSENTINEL_RESEARCHER_PASS", "Research!2026")),
                ("operator", "Robot Operator", Role.OPERATOR.value, os.environ.get("LABSENTINEL_OPERATOR_PASS", "Operator!2026")),
                ("viewer", "Lab Observer", Role.VIEWER.value, os.environ.get("LABSENTINEL_VIEWER_PASS", "Viewer!2026")),
            ]
            for uname, fname, role, pw in defaults:
                conn.execute(
                    "INSERT INTO users (user_id, username, full_name, role, password_hash, active, created_at) VALUES (?, ?, ?, ?, ?, 1, ?)",
                    (f"usr_{uuid.uuid4().hex[:8]}", uname, fname, role, hash_password(pw), now),
                )

    def get_user_by_username(self, username: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()
            return dict(row) if row else None

    def get_user_by_id(self, user_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute("SELECT user_id, username, full_name, role, active, created_at FROM users WHERE user_id = ?", (user_id,)).fetchone()
            return dict(row) if row else None

    def list_users(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT user_id, username, full_name, role, active, created_at FROM users ORDER BY created_at ASC").fetchall()
            return [dict(r) for r in rows]

    def create_user(self, username: str, full_name: str, role: str, password: str) -> Dict[str, Any]:
        uid = f"usr_{uuid.uuid4().hex[:8]}"
        now = time.time()
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO users (user_id, username, full_name, role, password_hash, active, created_at) VALUES (?, ?, ?, ?, ?, 1, ?)",
                (uid, username, full_name, Role(role).value, hash_password(password), now),
            )
        return {"user_id": uid, "username": username, "full_name": full_name, "role": Role(role).value, "active": 1, "created_at": now}

    def update_user_role(self, user_id: str, role: str, active: Optional[bool] = None) -> bool:
        with self._connect() as conn:
            if active is None:
                cur = conn.execute("UPDATE users SET role = ? WHERE user_id = ?", (Role(role).value, user_id))
            else:
                cur = conn.execute("UPDATE users SET role = ?, active = ? WHERE user_id = ?", (Role(role).value, int(active), user_id))
            return cur.rowcount > 0

    def create_session(self, user_id: str, ttl_seconds: int) -> Dict[str, Any]:
        sid = f"sess_{uuid.uuid4().hex[:12]}"
        now = time.time()
        exp = now + ttl_seconds
        with self._connect() as conn:
            conn.execute("INSERT INTO sessions (session_id, user_id, issued_at, expires_at, revoked) VALUES (?, ?, ?, ?, 0)", (sid, user_id, now, exp))
        return {"session_id": sid, "issued_at": now, "expires_at": exp}

    def is_session_valid(self, session_id: str) -> bool:
        with self._connect() as conn:
            row = conn.execute("SELECT expires_at, revoked FROM sessions WHERE session_id = ?", (session_id,)).fetchone()
            if not row:
                return False
            return int(row["revoked"]) == 0 and float(row["expires_at"]) > time.time()

    def revoke_session(self, session_id: str) -> None:
        with self._connect() as conn:
            conn.execute("UPDATE sessions SET revoked = 1 WHERE session_id = ?", (session_id,))

    def list_sessions(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT s.session_id, s.user_id, u.username, u.role, s.issued_at, s.expires_at, s.revoked "
                "FROM sessions s JOIN users u ON s.user_id = u.user_id ORDER BY s.issued_at DESC LIMIT 50"
            ).fetchall()
            return [dict(r) for r in rows]

    def create_experiment(
        self,
        name: str,
        description: str,
        workflow: str,
        sample_ids: List[str],
        fault_code: Optional[str],
        severity: Optional[str],
        seed: int,
        created_by: str,
    ) -> Dict[str, Any]:
        eid = f"exp_{uuid.uuid4().hex[:8]}"
        now = time.time()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO experiments
                (exp_id, name, description, workflow, sample_ids_json, fault_code, severity, seed, status, created_by, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'CREATED', ?, ?, ?)
                """,
                (eid, name, description, workflow, json.dumps(sample_ids), fault_code, severity, seed, created_by, now, now),
            )
        return self.get_experiment(eid)  # type: ignore[return-value]

    def update_experiment_run(self, exp_id: str, status: str, run_id: Optional[str], result_summary: Optional[Dict[str, Any]]) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE experiments SET status = ?, run_id = ?, result_summary_json = ?, updated_at = ? WHERE exp_id = ?",
                (status, run_id, json.dumps(result_summary) if result_summary is not None else None, time.time(), exp_id),
            )

    def get_experiment(self, exp_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM experiments WHERE exp_id = ?", (exp_id,)).fetchone()
            if not row:
                return None
            d = dict(row)
            d["sample_ids"] = json.loads(d.pop("sample_ids_json"))
            raw_sum = d.pop("result_summary_json")
            d["result_summary"] = json.loads(raw_sum) if raw_sum else None
            return d

    def list_experiments(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM experiments ORDER BY created_at DESC LIMIT 100").fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["sample_ids"] = json.loads(d.pop("sample_ids_json"))
                raw_sum = d.pop("result_summary_json")
                d["result_summary"] = json.loads(raw_sum) if raw_sum else None
                out.append(d)
            return out

    def upsert_node(self, node_id: str, name: str, status: str, capabilities: Dict[str, Any], telemetry: Optional[Dict[str, Any]] = None) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO simulation_nodes (node_id, name, status, last_heartbeat, capabilities_json, latest_telemetry_json)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(node_id) DO UPDATE SET
                    name=excluded.name, status=excluded.status, last_heartbeat=excluded.last_heartbeat,
                    capabilities_json=excluded.capabilities_json, latest_telemetry_json=excluded.latest_telemetry_json
                """,
                (node_id, name, status, time.time(), json.dumps(capabilities), json.dumps(telemetry) if telemetry else None),
            )

    def list_nodes(self, stale_after_s: float = 15.0) -> List[Dict[str, Any]]:
        now = time.time()
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM simulation_nodes ORDER BY last_heartbeat DESC").fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["capabilities"] = json.loads(d.pop("capabilities_json"))
                raw_t = d.pop("latest_telemetry_json")
                d["latest_telemetry"] = json.loads(raw_t) if raw_t else None
                if d["status"] == "ONLINE" and (now - float(d["last_heartbeat"])) > stale_after_s:
                    d["status"] = "OFFLINE"
                out.append(d)
            return out

    def log_audit(
        self,
        actor: str,
        role: str,
        category: str,
        action: str,
        target: Optional[str] = None,
        outcome: str = "SUCCESS",
        details: Optional[Dict[str, Any]] = None,
    ) -> str:
        aid = f"aud_{uuid.uuid4().hex[:10]}"
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO system_audit (audit_id, timestamp, actor, role, category, action, target, outcome, details_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (aid, time.time(), actor, role, category, action, target, outcome, json.dumps(details or {})),
            )
        return aid

    def query_audit(self, category: Optional[str] = None, search: Optional[str] = None, limit: int = 200) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            sql = "SELECT * FROM system_audit WHERE 1=1"
            params: List[Any] = []
            if category:
                sql += " AND category = ?"
                params.append(category)
            if search:
                sql += " AND (actor LIKE ? OR action LIKE ? OR target LIKE ? OR details_json LIKE ?)"
                like = f"%{search}%"
                params.extend([like, like, like, like])
            sql += " ORDER BY timestamp DESC LIMIT ?"
            params.append(limit)
            rows = conn.execute(sql, params).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["details"] = json.loads(d.pop("details_json"))
                out.append(d)
            return out

    def export_audit_csv(self, category: Optional[str] = None, search: Optional[str] = None) -> str:
        rows = self.query_audit(category=category, search=search, limit=1000)
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(["audit_id", "timestamp", "actor", "role", "category", "action", "target", "outcome", "details"])
        for r in rows:
            writer.writerow([r["audit_id"], r["timestamp"], r["actor"], r["role"], r["category"], r["action"], r["target"], r["outcome"], json.dumps(r["details"])])
        return buf.getvalue()
