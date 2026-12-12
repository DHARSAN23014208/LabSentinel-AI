"""Non-destructive SQLAlchemy 2.x platform store for users, sessions, experiments, nodes, and system audit."""

from __future__ import annotations

import csv
import io
import json
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Optional
import uuid

from sqlalchemy import func, or_, select, update
from sqlalchemy.dialects import postgresql, sqlite
from sqlalchemy.engine import Engine

from labsentinel.config import DB_PATH
from labsentinel.integrity.database import (
    create_db_engine,
    ensure_schema,
    experiments_table,
    node_events_table,
    resolve_database_url,
    sessions_table,
    simulation_nodes_table,
    system_audit_table,
    users_table,
)
from labsentinel.security.auth import Role, hash_password


class PlatformStore:
    """Extends the LabSentinel database without altering existing samples/audit_events."""

    def __init__(
        self,
        db_path: Path | str = DB_PATH,
        database_url: Optional[str] = None,
        engine: Optional[Engine] = None,
    ) -> None:
        self.db_path = Path(db_path)
        if engine is not None:
            self.engine = engine
            self.database_url = str(engine.url)
        else:
            self.database_url = resolve_database_url(database_url=database_url, db_path=db_path)
            self.engine = create_db_engine(self.database_url)
        ensure_schema(self.engine)
        self._bootstrap_default_users()

    def _bootstrap_default_users(self) -> None:
        with self.engine.begin() as conn:
            cnt = conn.execute(select(func.count()).select_from(users_table)).scalar_one()
            if cnt > 0:
                return
            now = time.time()
            defaults = [
                ("admin", "Lab Administrator", Role.ADMINISTRATOR.value, os.environ.get("LABSENTINEL_ADMIN_PASS", "AdminLab!2026")),
                ("researcher", "Lead Researcher", Role.RESEARCHER.value, os.environ.get("LABSENTINEL_RESEARCHER_PASS", "Research!2026")),
                ("operator", "Robot Operator", Role.OPERATOR.value, os.environ.get("LABSENTINEL_OPERATOR_PASS", "Operator!2026")),
                ("viewer", "Lab Observer", Role.VIEWER.value, os.environ.get("LABSENTINEL_VIEWER_PASS", "Viewer!2026")),
            ]
            ins_cls = postgresql.insert if conn.dialect.name == "postgresql" else sqlite.insert
            for uname, fname, role, pw in defaults:
                stmt = (
                    ins_cls(users_table)
                    .values(
                        user_id=f"usr_{uuid.uuid4().hex[:8]}",
                        username=uname,
                        full_name=fname,
                        role=role,
                        password_hash=hash_password(pw),
                        active=1,
                        created_at=now,
                    )
                    .on_conflict_do_nothing(index_elements=["username"])
                )
                conn.execute(stmt)

    def get_user_by_username(self, username: str) -> Optional[Dict[str, Any]]:
        with self.engine.connect() as conn:
            row = conn.execute(select(users_table).where(users_table.c.username == username)).mappings().first()
            return dict(row) if row else None

    def get_user_by_id(self, user_id: str) -> Optional[Dict[str, Any]]:
        with self.engine.connect() as conn:
            row = (
                conn.execute(
                    select(
                        users_table.c.user_id,
                        users_table.c.username,
                        users_table.c.full_name,
                        users_table.c.role,
                        users_table.c.active,
                        users_table.c.created_at,
                    ).where(users_table.c.user_id == user_id)
                )
                .mappings()
                .first()
            )
            return dict(row) if row else None

    def list_users(self) -> List[Dict[str, Any]]:
        with self.engine.connect() as conn:
            rows = (
                conn.execute(
                    select(
                        users_table.c.user_id,
                        users_table.c.username,
                        users_table.c.full_name,
                        users_table.c.role,
                        users_table.c.active,
                        users_table.c.created_at,
                    ).order_by(users_table.c.created_at.asc())
                )
                .mappings()
                .all()
            )
            return [dict(r) for r in rows]

    def create_user(self, username: str, full_name: str, role: str, password: str) -> Dict[str, Any]:
        uid = f"usr_{uuid.uuid4().hex[:8]}"
        now = time.time()
        role_val = Role(role).value
        with self.engine.begin() as conn:
            conn.execute(
                users_table.insert().values(
                    user_id=uid,
                    username=username,
                    full_name=full_name,
                    role=role_val,
                    password_hash=hash_password(password),
                    active=1,
                    created_at=now,
                )
            )
        return {"user_id": uid, "username": username, "full_name": full_name, "role": role_val, "active": 1, "created_at": now}

    def update_user_role(self, user_id: str, role: str, active: Optional[bool] = None) -> bool:
        vals: Dict[str, Any] = {"role": Role(role).value}
        if active is not None:
            vals["active"] = int(active)
        with self.engine.begin() as conn:
            res = conn.execute(update(users_table).where(users_table.c.user_id == user_id).values(**vals))
            return res.rowcount > 0

    def create_session(self, user_id: str, ttl_seconds: int) -> Dict[str, Any]:
        sid = f"sess_{uuid.uuid4().hex[:12]}"
        now = time.time()
        exp = now + ttl_seconds
        with self.engine.begin() as conn:
            conn.execute(
                sessions_table.insert().values(
                    session_id=sid,
                    user_id=user_id,
                    issued_at=now,
                    expires_at=exp,
                    revoked=0,
                )
            )
        return {"session_id": sid, "issued_at": now, "expires_at": exp}

    def is_session_valid(self, session_id: str) -> bool:
        with self.engine.connect() as conn:
            row = (
                conn.execute(
                    select(sessions_table.c.expires_at, sessions_table.c.revoked).where(
                        sessions_table.c.session_id == session_id
                    )
                )
                .mappings()
                .first()
            )
            if not row:
                return False
            return int(row["revoked"]) == 0 and float(row["expires_at"]) > time.time()

    def revoke_session(self, session_id: str) -> None:
        with self.engine.begin() as conn:
            conn.execute(update(sessions_table).where(sessions_table.c.session_id == session_id).values(revoked=1))

    def list_sessions(self) -> List[Dict[str, Any]]:
        with self.engine.connect() as conn:
            rows = (
                conn.execute(
                    select(
                        sessions_table.c.session_id,
                        sessions_table.c.user_id,
                        users_table.c.username,
                        users_table.c.role,
                        sessions_table.c.issued_at,
                        sessions_table.c.expires_at,
                        sessions_table.c.revoked,
                    )
                    .select_from(sessions_table.join(users_table, sessions_table.c.user_id == users_table.c.user_id))
                    .order_by(sessions_table.c.issued_at.desc())
                    .limit(50)
                )
                .mappings()
                .all()
            )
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
        with self.engine.begin() as conn:
            conn.execute(
                experiments_table.insert().values(
                    exp_id=eid,
                    name=name,
                    description=description,
                    workflow=workflow,
                    sample_ids_json=json.dumps(sample_ids),
                    fault_code=fault_code,
                    severity=severity,
                    seed=seed,
                    status="CREATED",
                    created_by=created_by,
                    created_at=now,
                    updated_at=now,
                )
            )
        return self.get_experiment(eid)  # type: ignore[return-value]

    def update_experiment_run(self, exp_id: str, status: str, run_id: Optional[str], result_summary: Optional[Dict[str, Any]]) -> None:
        with self.engine.begin() as conn:
            conn.execute(
                update(experiments_table)
                .where(experiments_table.c.exp_id == exp_id)
                .values(
                    status=status,
                    run_id=run_id,
                    result_summary_json=json.dumps(result_summary) if result_summary is not None else None,
                    updated_at=time.time(),
                )
            )

    def get_experiment(self, exp_id: str) -> Optional[Dict[str, Any]]:
        with self.engine.connect() as conn:
            row = conn.execute(select(experiments_table).where(experiments_table.c.exp_id == exp_id)).mappings().first()
            if not row:
                return None
            d = dict(row)
            d["sample_ids"] = json.loads(d.pop("sample_ids_json"))
            raw_sum = d.pop("result_summary_json")
            d["result_summary"] = json.loads(raw_sum) if raw_sum else None
            return d

    def list_experiments(self) -> List[Dict[str, Any]]:
        with self.engine.connect() as conn:
            rows = (
                conn.execute(select(experiments_table).order_by(experiments_table.c.created_at.desc()).limit(100))
                .mappings()
                .all()
            )
            out = []
            for r in rows:
                d = dict(r)
                d["sample_ids"] = json.loads(d.pop("sample_ids_json"))
                raw_sum = d.pop("result_summary_json")
                d["result_summary"] = json.loads(raw_sum) if raw_sum else None
                out.append(d)
            return out

    def upsert_node(self, node_id: str, name: str, status: str, capabilities: Dict[str, Any], telemetry: Optional[Dict[str, Any]] = None) -> None:
        with self.engine.begin() as conn:
            ins_cls = postgresql.insert if conn.dialect.name == "postgresql" else sqlite.insert
            stmt = ins_cls(simulation_nodes_table).values(
                node_id=node_id,
                name=name,
                status=status,
                last_heartbeat=time.time(),
                capabilities_json=json.dumps(capabilities),
                latest_telemetry_json=json.dumps(telemetry) if telemetry else None,
            )
            stmt = stmt.on_conflict_do_update(
                index_elements=["node_id"],
                set_={
                    "name": stmt.excluded.name,
                    "status": stmt.excluded.status,
                    "last_heartbeat": stmt.excluded.last_heartbeat,
                    "capabilities_json": stmt.excluded.capabilities_json,
                    "latest_telemetry_json": stmt.excluded.latest_telemetry_json,
                },
            )
            conn.execute(stmt)

    def list_nodes(self, stale_after_s: float = 15.0) -> List[Dict[str, Any]]:
        now = time.time()
        with self.engine.connect() as conn:
            rows = (
                conn.execute(select(simulation_nodes_table).order_by(simulation_nodes_table.c.last_heartbeat.desc()))
                .mappings()
                .all()
            )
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

    def ingest_node_events(self, node_id: str, events: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Idempotently ingest offline node events keyed by unique event_id."""
        now = time.time()
        acked_ids: List[str] = []
        inserted_count = 0
        duplicate_count = 0
        with self.engine.begin() as conn:
            ins_cls = postgresql.insert if conn.dialect.name == "postgresql" else sqlite.insert
            for ev in events:
                eid = str(ev["event_id"])
                stmt = (
                    ins_cls(node_events_table)
                    .values(
                        event_id=eid,
                        node_id=node_id,
                        event_type=str(ev["event_type"]),
                        timestamp=float(ev.get("timestamp", now)),
                        payload_json=json.dumps(ev.get("payload", {})),
                        received_at=now,
                    )
                    .on_conflict_do_nothing(index_elements=["event_id"])
                )
                res = conn.execute(stmt)
                if res.rowcount and res.rowcount > 0:
                    inserted_count += 1
                else:
                    duplicate_count += 1
                acked_ids.append(eid)
        return {
            "acked_event_ids": acked_ids,
            "inserted_count": inserted_count,
            "duplicate_count": duplicate_count,
        }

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
        with self.engine.begin() as conn:
            conn.execute(
                system_audit_table.insert().values(
                    audit_id=aid,
                    timestamp=time.time(),
                    actor=actor,
                    role=role,
                    category=category,
                    action=action,
                    target=target,
                    outcome=outcome,
                    details_json=json.dumps(details or {}),
                )
            )
        return aid

    def query_audit(self, category: Optional[str] = None, search: Optional[str] = None, limit: int = 200) -> List[Dict[str, Any]]:
        with self.engine.connect() as conn:
            stmt = select(system_audit_table)
            if category:
                stmt = stmt.where(system_audit_table.c.category == category)
            if search:
                like = f"%{search}%"
                stmt = stmt.where(
                    or_(
                        system_audit_table.c.actor.ilike(like),
                        system_audit_table.c.action.ilike(like),
                        system_audit_table.c.target.ilike(like),
                        system_audit_table.c.details_json.ilike(like),
                    )
                )
            stmt = stmt.order_by(system_audit_table.c.timestamp.desc()).limit(limit)
            rows = conn.execute(stmt).mappings().all()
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
