"""Idempotent, read-only-source migration utility from SQLite to Neon PostgreSQL (or target DB)."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sqlite3
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

from sqlalchemy import func, select
from sqlalchemy.dialects import postgresql, sqlite

from labsentinel.config import DB_PATH
from labsentinel.integrity.database import (
    ALL_TABLES,
    DatabaseConfigError,
    create_db_engine,
    ensure_schema,
    normalize_database_url,
)

# Order respects foreign keys (users before sessions).
MIGRATION_ORDER: Tuple[str, ...] = (
    "users",
    "sessions",
    "samples",
    "audit_events",
    "experiments",
    "simulation_nodes",
    "system_audit",
)

TABLE_PRIMARY_KEYS: Dict[str, List[str]] = {
    "users": ["user_id"],
    "sessions": ["session_id"],
    "samples": ["run_id", "sample_id"],
    "audit_events": ["event_id"],
    "experiments": ["exp_id"],
    "simulation_nodes": ["node_id"],
    "system_audit": ["audit_id"],
}


def _open_sqlite_readonly(source_path: Path) -> sqlite3.Connection:
    resolved = source_path.resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"Source SQLite database not found: {resolved}")
    conn = sqlite3.connect(f"file:{resolved.as_posix()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def _read_source_tables(source_path: Path) -> Dict[str, List[Dict[str, Any]]]:
    conn = _open_sqlite_readonly(source_path)
    try:
        existing = {
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        data: Dict[str, List[Dict[str, Any]]] = {}
        for tbl in MIGRATION_ORDER:
            if tbl not in existing:
                data[tbl] = []
                continue
            rows = conn.execute(f"SELECT * FROM {tbl}").fetchall()
            data[tbl] = [dict(r) for r in rows]
        return data
    finally:
        conn.close()


def _verify_source_integrity(data: Dict[str, List[Dict[str, Any]]]) -> None:
    for tbl, rows in data.items():
        pk_cols = TABLE_PRIMARY_KEYS[tbl]
        seen = set()
        for row in rows:
            pk = tuple(row[c] for c in pk_cols)
            if pk in seen:
                raise ValueError(f"Duplicate primary key {pk} found in source table {tbl}")
            seen.add(pk)

    user_ids = {r["user_id"] for r in data.get("users", [])}
    for sess in data.get("sessions", []):
        if sess["user_id"] not in user_ids:
            raise ValueError(
                f"Foreign key violation in source sessions: session_id={sess['session_id']} "
                f"references missing user_id={sess['user_id']}"
            )


def migrate_sqlite_to_target(
    source_path: Path | str = DB_PATH,
    target_url: Optional[str] = None,
    dry_run: bool = False,
    batch_size: int = 200,
) -> Dict[str, Any]:
    """Migrate all LabSentinel tables from read-only SQLite to target PostgreSQL/SQLite."""
    src = Path(source_path)
    data = _read_source_tables(src)
    _verify_source_integrity(data)

    source_counts = {tbl: len(rows) for tbl, rows in data.items()}
    report: Dict[str, Any] = {
        "source": str(src.resolve()),
        "dry_run": dry_run,
        "source_counts": source_counts,
        "inserted_counts": {tbl: 0 for tbl in MIGRATION_ORDER},
        "target_counts": {},
        "verified": False,
    }

    raw_target = (target_url or os.environ.get("DATABASE_URL", "")).strip()
    if dry_run and not raw_target:
        report["target"] = "(dry-run: no target DATABASE_URL provided)"
        report["verified"] = True
        return report

    if not raw_target:
        raise DatabaseConfigError(
            "Target database URL is required. Pass --target or set DATABASE_URL."
        )

    normalized_target = normalize_database_url(raw_target)
    report["target"] = normalized_target.split("@")[-1] if "@" in normalized_target else normalized_target

    engine = create_db_engine(normalized_target)
    try:
        if dry_run:
            with engine.connect() as conn:
                conn.execute(select(1))
            report["verified"] = True
            return report

        ensure_schema(engine)

        with engine.begin() as conn:
            ins_cls = postgresql.insert if conn.dialect.name == "postgresql" else sqlite.insert
            for tbl_name in MIGRATION_ORDER:
                rows = data[tbl_name]
                if not rows:
                    continue
                table = ALL_TABLES[tbl_name]
                pk_cols = TABLE_PRIMARY_KEYS[tbl_name]
                inserted = 0
                for i in range(0, len(rows), batch_size):
                    chunk = rows[i : i + batch_size]
                    stmt = ins_cls(table).values(chunk).on_conflict_do_nothing(
                        index_elements=pk_cols
                    )
                    res = conn.execute(stmt)
                    if res.rowcount and res.rowcount > 0:
                        inserted += int(res.rowcount)
                report["inserted_counts"][tbl_name] = inserted

        # Post-migration verification: row counts, primary keys, and foreign keys.
        with engine.connect() as conn:
            for tbl_name in MIGRATION_ORDER:
                table = ALL_TABLES[tbl_name]
                target_cnt = int(
                    conn.execute(select(func.count()).select_from(table)).scalar_one()
                )
                report["target_counts"][tbl_name] = target_cnt
                if target_cnt < source_counts[tbl_name]:
                    raise RuntimeError(
                        f"Row count mismatch for {tbl_name}: target={target_cnt} < source={source_counts[tbl_name]}"
                    )

                pk_cols = TABLE_PRIMARY_KEYS[tbl_name]
                pk_exprs = [table.c[c] for c in pk_cols]
                target_pks = {
                    tuple(r) for r in conn.execute(select(*pk_exprs)).all()
                }
                for row in data[tbl_name]:
                    expected_pk = tuple(row[c] for c in pk_cols)
                    if expected_pk not in target_pks:
                        raise RuntimeError(
                            f"Missing primary key {expected_pk} in target table {tbl_name}"
                        )

            # Verify sessions -> users foreign key in target.
            target_user_ids = {
                r[0] for r in conn.execute(select(ALL_TABLES["users"].c.user_id)).all()
            }
            for (sid, uid) in conn.execute(
                select(ALL_TABLES["sessions"].c.session_id, ALL_TABLES["sessions"].c.user_id)
            ).all():
                if uid not in target_user_ids:
                    raise RuntimeError(
                        f"Target FK violation: session {sid} references missing user {uid}"
                    )

        report["verified"] = True
        return report
    finally:
        engine.dispose()


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Idempotently migrate LabSentinel SQLite data to Neon PostgreSQL."
    )
    parser.add_argument(
        "--source",
        default=str(DB_PATH),
        help="Path to source SQLite DB (opened strictly read-only).",
    )
    parser.add_argument(
        "--target",
        default=None,
        help="Target SQLAlchemy/PostgreSQL URL (defaults to DATABASE_URL env var).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Inspect source DB and verify integrity/connectivity without writing to target.",
    )
    args = parser.parse_args(argv)

    report = migrate_sqlite_to_target(
        source_path=args.source,
        target_url=args.target,
        dry_run=args.dry_run,
    )
    mode = "DRY-RUN" if report["dry_run"] else "LIVE"
    print(f"[LabSentinel Migration - {mode}] Source: {report['source']}")
    for tbl in MIGRATION_ORDER:
        src_n = report["source_counts"][tbl]
        ins_n = report["inserted_counts"][tbl]
        tgt_n = report["target_counts"].get(tbl, "-")
        print(f"  - {tbl:18s} source={src_n:4d}  inserted={ins_n:4d}  target={tgt_n}")
    print(f"Verified: {report['verified']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
