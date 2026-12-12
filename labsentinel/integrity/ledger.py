"""Append-only Experimental Integrity Ledger (SQLAlchemy 2.x: PostgreSQL + SQLite).

Tracks sample identity, volume, location, handling/operation history,
contamination, process completion, and experimental validity.
A successful physical robot movement never automatically marks a sample VALID/VERIFIED.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional
import uuid

from sqlalchemy import and_, select, update
from sqlalchemy.dialects import postgresql, sqlite
from sqlalchemy.engine import Connection, Engine

from labsentinel.config import CONTAINER_SPECS, DB_PATH
from labsentinel.integrity.database import (
    audit_events_table,
    create_db_engine,
    ensure_schema,
    resolve_database_url,
    samples_table,
)


class SampleState(str, Enum):
    VALID = "VALID"
    SUSPECT = "SUSPECT"
    QUARANTINED = "QUARANTINED"
    INVALID = "INVALID"
    VERIFIED = "VERIFIED"


@dataclass
class SampleRecord:
    sample_id: str
    run_id: str
    container_type: str
    reagent: str
    initial_volume_ul: float
    current_volume_ul: float
    location: str
    state: SampleState
    contaminated: bool
    process_completed: bool
    experimental_validity: bool


class IntegrityLedger:
    """Append-only audit log and sample provenance state machine."""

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

    def _upsert_sample(self, conn: Connection, values: Dict[str, Any]) -> None:
        ins_cls = postgresql.insert if conn.dialect.name == "postgresql" else sqlite.insert
        stmt = ins_cls(samples_table).values(**values)
        update_cols = {k: stmt.excluded[k] for k in values if k not in ("run_id", "sample_id")}
        stmt = stmt.on_conflict_do_update(
            index_elements=["run_id", "sample_id"],
            set_=update_cols,
        )
        conn.execute(stmt)

    def init_run_samples(self, run_id: str) -> None:
        now = time.time()
        with self.engine.begin() as conn:
            for sid, spec in CONTAINER_SPECS.items():
                self._upsert_sample(
                    conn,
                    {
                        "sample_id": sid,
                        "run_id": run_id,
                        "container_type": spec["kind"],
                        "reagent": spec["reagent"],
                        "initial_volume_ul": float(spec["initial_volume_ul"]),
                        "current_volume_ul": float(spec["initial_volume_ul"]),
                        "location": spec["station"],
                        "state": SampleState.VALID.value,
                        "contaminated": 0,
                        "process_completed": 0,
                        "experimental_validity": 1,
                        "updated_at": now,
                    },
                )
                self._append_event_conn(
                    conn,
                    run_id=run_id,
                    sample_id=sid,
                    event_type="SAMPLE_REGISTERED",
                    actor="IntegrityLedger",
                    previous_state=None,
                    new_state=SampleState.VALID.value,
                    details={"station": spec["station"], "initial_volume_ul": spec["initial_volume_ul"]},
                )

    def _append_event_conn(
        self,
        conn: Connection,
        run_id: str,
        sample_id: str,
        event_type: str,
        actor: str,
        previous_state: Optional[str],
        new_state: Optional[str],
        details: Dict[str, Any],
    ) -> str:
        eid = str(uuid.uuid4())
        conn.execute(
            audit_events_table.insert().values(
                event_id=eid,
                run_id=run_id,
                sample_id=sample_id,
                timestamp=time.time(),
                event_type=event_type,
                actor=actor,
                previous_state=previous_state,
                new_state=new_state,
                details_json=json.dumps(details),
            )
        )
        return eid

    def record_operation(
        self,
        run_id: str,
        sample_id: str,
        event_type: str,
        actor: str,
        new_location: Optional[str] = None,
        new_volume_ul: Optional[float] = None,
        new_state: Optional[SampleState] = None,
        contaminated: Optional[bool] = None,
        process_completed: Optional[bool] = None,
        details: Optional[Dict[str, Any]] = None,
    ) -> str:
        with self.engine.begin() as conn:
            row = (
                conn.execute(
                    select(samples_table).where(
                        and_(
                            samples_table.c.run_id == run_id,
                            samples_table.c.sample_id == sample_id,
                        )
                    )
                )
                .mappings()
                .first()
            )
            if row is None:
                raise KeyError(f"Sample {sample_id} not found for run {run_id}")

            prev_state = SampleState(row["state"])
            target_state = new_state or prev_state
            # Enforce monotonicity: INVALID and QUARANTINED cannot silently become VERIFIED
            if prev_state == SampleState.INVALID and target_state == SampleState.VERIFIED:
                target_state = SampleState.INVALID
            if prev_state == SampleState.QUARANTINED and target_state == SampleState.VERIFIED:
                target_state = SampleState.QUARANTINED

            contam = int(contaminated) if contaminated is not None else int(row["contaminated"])
            comp = int(process_completed) if process_completed is not None else int(row["process_completed"])
            loc = new_location if new_location is not None else row["location"]
            vol = float(new_volume_ul) if new_volume_ul is not None else float(row["current_volume_ul"])
            exp_valid = 1 if target_state in (SampleState.VALID, SampleState.VERIFIED) and not contam else 0

            conn.execute(
                update(samples_table)
                .where(
                    and_(
                        samples_table.c.run_id == run_id,
                        samples_table.c.sample_id == sample_id,
                    )
                )
                .values(
                    location=loc,
                    current_volume_ul=vol,
                    state=target_state.value,
                    contaminated=contam,
                    process_completed=comp,
                    experimental_validity=exp_valid,
                    updated_at=time.time(),
                )
            )
            return self._append_event_conn(
                conn,
                run_id=run_id,
                sample_id=sample_id,
                event_type=event_type,
                actor=actor,
                previous_state=prev_state.value,
                new_state=target_state.value,
                details=details or {},
            )

    def get_samples(self, run_id: str) -> List[Dict[str, Any]]:
        with self.engine.connect() as conn:
            rows = (
                conn.execute(
                    select(samples_table)
                    .where(samples_table.c.run_id == run_id)
                    .order_by(samples_table.c.sample_id.asc())
                )
                .mappings()
                .all()
            )
            return [dict(r) for r in rows]

    def list_recent_samples(self, limit: int = 100) -> List[Dict[str, Any]]:
        with self.engine.connect() as conn:
            rows = (
                conn.execute(
                    select(samples_table)
                    .order_by(samples_table.c.updated_at.desc())
                    .limit(limit)
                )
                .mappings()
                .all()
            )
            return [dict(r) for r in rows]

    def get_audit_trail(self, run_id: str, sample_id: Optional[str] = None) -> List[Dict[str, Any]]:
        with self.engine.connect() as conn:
            stmt = select(audit_events_table).where(audit_events_table.c.run_id == run_id)
            if sample_id:
                stmt = stmt.where(audit_events_table.c.sample_id == sample_id)
            stmt = stmt.order_by(audit_events_table.c.timestamp.asc())
            rows = conn.execute(stmt).mappings().all()
            out = []
            for r in rows:
                d = dict(r)
                d["details"] = json.loads(d.pop("details_json"))
                out.append(d)
            return out
