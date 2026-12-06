"""Append-only SQLite Experimental Integrity Ledger.

Tracks sample identity, volume, location, handling/operation history,
contamination, process completion, and experimental validity.
A successful physical robot movement never automatically marks a sample VALID/VERIFIED.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import json
from pathlib import Path
import sqlite3
import time
from typing import Any, Dict, List, Optional
import uuid

from labsentinel.config import CONTAINER_SPECS, DB_PATH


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
    """Append-only SQLite audit log and sample provenance state machine."""

    def __init__(self, db_path: Path | str = DB_PATH) -> None:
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
                CREATE TABLE IF NOT EXISTS samples (
                    sample_id TEXT NOT NULL,
                    run_id TEXT NOT NULL,
                    container_type TEXT NOT NULL,
                    reagent TEXT NOT NULL,
                    initial_volume_ul REAL NOT NULL,
                    current_volume_ul REAL NOT NULL,
                    location TEXT NOT NULL,
                    state TEXT NOT NULL,
                    contaminated INTEGER NOT NULL DEFAULT 0,
                    process_completed INTEGER NOT NULL DEFAULT 0,
                    experimental_validity INTEGER NOT NULL DEFAULT 1,
                    updated_at REAL NOT NULL,
                    PRIMARY KEY (run_id, sample_id)
                );

                CREATE TABLE IF NOT EXISTS audit_events (
                    event_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    sample_id TEXT NOT NULL,
                    timestamp REAL NOT NULL,
                    event_type TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    previous_state TEXT,
                    new_state TEXT,
                    details_json TEXT NOT NULL
                );
                """
            )

    def init_run_samples(self, run_id: str) -> None:
        now = time.time()
        with self._connect() as conn:
            for sid, spec in CONTAINER_SPECS.items():
                conn.execute(
                    """
                    INSERT OR REPLACE INTO samples
                    (sample_id, run_id, container_type, reagent, initial_volume_ul, current_volume_ul,
                     location, state, contaminated, process_completed, experimental_validity, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, 0, 1, ?)
                    """,
                    (
                        sid,
                        run_id,
                        spec["kind"],
                        spec["reagent"],
                        float(spec["initial_volume_ul"]),
                        float(spec["initial_volume_ul"]),
                        spec["station"],
                        SampleState.VALID.value,
                        now,
                    ),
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
        conn: sqlite3.Connection,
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
            """
            INSERT INTO audit_events
            (event_id, run_id, sample_id, timestamp, event_type, actor, previous_state, new_state, details_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (eid, run_id, sample_id, time.time(), event_type, actor, previous_state, new_state, json.dumps(details)),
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
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM samples WHERE run_id = ? AND sample_id = ?",
                (run_id, sample_id),
            ).fetchone()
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
                """
                UPDATE samples
                SET location = ?, current_volume_ul = ?, state = ?, contaminated = ?,
                    process_completed = ?, experimental_validity = ?, updated_at = ?
                WHERE run_id = ? AND sample_id = ?
                """,
                (loc, vol, target_state.value, contam, comp, exp_valid, time.time(), run_id, sample_id),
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
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM samples WHERE run_id = ? ORDER BY sample_id", (run_id,)).fetchall()
            return [dict(r) for r in rows]

    def get_audit_trail(self, run_id: str, sample_id: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            if sample_id:
                rows = conn.execute(
                    "SELECT * FROM audit_events WHERE run_id = ? AND sample_id = ? ORDER BY timestamp ASC",
                    (run_id, sample_id),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM audit_events WHERE run_id = ? ORDER BY timestamp ASC",
                    (run_id,),
                ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["details"] = json.loads(d.pop("details_json"))
                out.append(d)
            return out
