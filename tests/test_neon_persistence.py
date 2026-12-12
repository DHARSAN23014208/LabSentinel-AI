"""Deterministic tests for Neon PostgreSQL + SQLite persistence, migration, and offline node journal."""

from __future__ import annotations

import hashlib
from pathlib import Path
import shutil
import sqlite3
from typing import Any, Dict

from fastapi.testclient import TestClient
import pytest
from sqlalchemy import inspect

from labsentinel.api.server import app
from labsentinel.config import DB_PATH
from labsentinel.integrity.database import (
    ALL_TABLES,
    DatabaseConfigError,
    create_db_engine,
    ensure_schema,
    normalize_database_url,
    resolve_database_url,
    sqlite_url_from_path,
)
from labsentinel.integrity.ledger import IntegrityLedger, SampleState
from labsentinel.integrity.migrate_sqlite_to_neon import (
    MIGRATION_ORDER,
    main as migrate_cli_main,
    migrate_sqlite_to_target,
)
from labsentinel.integrity.platform_store import PlatformStore
from labsentinel.node.bridge import (
    SYNC_ACKED,
    SYNC_PENDING,
    LocalNodeJournal,
    NodeConfig,
    sync_pending_events,
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def test_sqlite_compatibility_and_production_db_untouched(tmp_path: Path) -> None:
    prod_hash_before = _sha256(DB_PATH) if DB_PATH.exists() else None

    ledger_db = tmp_path / "ledger.db"
    ledger = IntegrityLedger(db_path=ledger_db)
    ledger.init_run_samples("run_test_01")
    samples = ledger.get_samples("run_test_01")
    assert len(samples) >= 1
    first_sid = samples[0]["sample_id"]

    ledger.record_operation(
        run_id="run_test_01",
        sample_id=first_sid,
        event_type="PICK",
        actor="robot",
        new_location="gripper",
    )
    ledger.record_operation(
        run_id="run_test_01",
        sample_id=first_sid,
        event_type="CONTAMINATED",
        actor="safety",
        new_state=SampleState.INVALID,
        contaminated=True,
        details={"reason": "B2_SPILL"},
    )
    # Monotonicity: INVALID cannot silently become VERIFIED
    ledger.record_operation(
        run_id="run_test_01",
        sample_id=first_sid,
        event_type="ATTEMPT_VERIFY",
        actor="robot",
        new_state=SampleState.VERIFIED,
    )

    recent = ledger.list_recent_samples(limit=10)
    target = next(r for r in recent if r["sample_id"] == first_sid)
    assert target["state"] == SampleState.INVALID.value
    assert target["contaminated"] == 1
    assert target["experimental_validity"] == 0

    events = ledger.get_audit_trail("run_test_01", sample_id=first_sid)
    assert [e["event_type"] for e in events] == [
        "SAMPLE_REGISTERED",
        "PICK",
        "CONTAMINATED",
        "ATTEMPT_VERIFY",
    ]

    store_db = tmp_path / "platform.db"
    store = PlatformStore(db_path=store_db)
    user = store.get_user_by_username("admin")
    assert user is not None and user["role"] == "Administrator"

    sess = store.create_session(user["user_id"], ttl_seconds=3600)
    assert store.is_session_valid(sess["session_id"]) is True

    exp = store.create_experiment(
        name="Neon Compat Test",
        description="Verify SQLite compatibility",
        workflow="plate_transfer",
        sample_ids=["S01"],
        fault_code=None,
        severity=None,
        seed=42,
        created_by=user["username"],
    )
    assert store.get_experiment(exp["exp_id"]) is not None

    store.upsert_node("node-1", "Local Node", "ONLINE", {"mujoco": True}, {"ncon": 0})
    assert len(store.list_nodes()) == 1

    if prod_hash_before is not None:
        assert _sha256(DB_PATH) == prod_hash_before


def test_postgres_url_normalization_and_require_database_url(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    neon_raw = "postgres://user:pass@ep-cool-123.us-east-2.aws.neon.tech/neondb"
    assert normalize_database_url(neon_raw) == (
        "postgresql+psycopg://user:pass@ep-cool-123.us-east-2.aws.neon.tech/neondb?sslmode=require"
    )

    neon_pg = "postgresql://user:pass@ep-cool-123.us-east-2.aws.neon.tech/neondb?channel_binding=require"
    normalized_pg = normalize_database_url(neon_pg)
    assert normalized_pg.startswith("postgresql+psycopg://")
    assert "channel_binding=require" in normalized_pg
    assert "sslmode=require" in normalized_pg

    local_pg = "postgresql://user:pass@localhost:5432/labsentinel"
    assert normalize_database_url(local_pg) == "postgresql+psycopg://user:pass@localhost:5432/labsentinel"

    explicit_ssl = "postgresql://user:pass@ep-cool-123.aws.neon.tech/neondb?sslmode=verify-full"
    assert normalize_database_url(explicit_ssl) == (
        "postgresql+psycopg://user:pass@ep-cool-123.aws.neon.tech/neondb?sslmode=verify-full"
    )

    with pytest.raises(DatabaseConfigError):
        normalize_database_url("   ")

    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setenv("LABSENTINEL_REQUIRE_DATABASE_URL", "true")
    with pytest.raises(DatabaseConfigError, match="DATABASE_URL"):
        resolve_database_url()

    monkeypatch.setenv("LABSENTINEL_REQUIRE_DATABASE_URL", "false")
    fallback_url = resolve_database_url(db_path=tmp_path / "fallback.db")
    assert fallback_url.startswith("sqlite:///")

    eng = create_db_engine(fallback_url)
    try:
        ensure_schema(eng)
        ensure_schema(eng)  # Idempotent re-execution
        tables = set(inspect(eng).get_table_names())
        assert set(ALL_TABLES.keys()).issubset(tables)
    finally:
        eng.dispose()


def test_migration_dry_run_live_and_idempotent_reexecution(tmp_path: Path) -> None:
    prod_hash_before = _sha256(DB_PATH) if DB_PATH.exists() else None

    src_copy = tmp_path / "source_copy.db"
    if DB_PATH.exists():
        shutil.copy2(DB_PATH, src_copy)
    else:
        store = PlatformStore(db_path=src_copy)
        store.create_experiment("Seed Exp", "desc", "wf", ["S01"], None, None, 42, "admin")

    src_hash_before = _sha256(src_copy)
    target_db = tmp_path / "target_neon_sim.db"
    target_url = sqlite_url_from_path(target_db)

    # Dry run must not create or write to target DB
    dry_report = migrate_sqlite_to_target(source_path=src_copy, dry_run=True)
    assert dry_report["verified"] is True
    assert dry_report["dry_run"] is True
    assert not target_db.exists()
    assert migrate_cli_main(["--source", str(src_copy), "--dry-run"]) == 0

    # First live migration
    live_report = migrate_sqlite_to_target(source_path=src_copy, target_url=target_url, dry_run=False)
    assert live_report["verified"] is True
    assert live_report["dry_run"] is False
    for tbl in MIGRATION_ORDER:
        assert live_report["target_counts"][tbl] == live_report["source_counts"][tbl]
        assert live_report["inserted_counts"][tbl] == live_report["source_counts"][tbl]

    # Second live migration (safe re-execution with zero duplicates)
    rerun_report = migrate_sqlite_to_target(source_path=src_copy, target_url=target_url, dry_run=False)
    assert rerun_report["verified"] is True
    for tbl in MIGRATION_ORDER:
        assert rerun_report["inserted_counts"][tbl] == 0
        assert rerun_report["target_counts"][tbl] == live_report["source_counts"][tbl]

    # Source SQLite copy and production DB remain completely unmodified
    assert _sha256(src_copy) == src_hash_before
    if prod_hash_before is not None:
        assert _sha256(DB_PATH) == prod_hash_before


def test_migration_rejects_fk_violation(tmp_path: Path) -> None:
    bad_src = tmp_path / "bad_source.db"
    PlatformStore(db_path=bad_src)
    with sqlite3.connect(str(bad_src)) as conn:
        conn.execute("PRAGMA foreign_keys = OFF")
        conn.execute(
            "INSERT INTO sessions (session_id, user_id, issued_at, expires_at, revoked) "
            "VALUES ('bad_sess', 'missing_user', 1.0, 2.0, 0)"
        )

    with pytest.raises(ValueError, match="Foreign key violation"):
        migrate_sqlite_to_target(source_path=bad_src, dry_run=True)


def test_offline_node_journal_retry_and_idempotent_cloud_sync(tmp_path: Path) -> None:
    journal = LocalNodeJournal(tmp_path / "node_journal.db")
    cfg = NodeConfig(
        node_id="qa-mujoco-node",
        node_name="QA MuJoCo Node",
        backend_url="http://testserver",
        journal_db_path=tmp_path / "node_journal.db",
    )

    eid1 = journal.enqueue(cfg.node_id, "EPISODE_STEP", {"step": 1, "ncon": 2})
    eid2 = journal.enqueue(cfg.node_id, "SAFETY_ALERT", {"fault": "F01", "severity": "HIGH"})
    assert eid1 != eid2
    assert len(journal.pending_events()) == 2
    assert all(ev["sync_status"] == SYNC_PENDING for ev in journal.all_events())

    # Simulate offline / unreachable backend: events stay PENDING with retry_count incremented
    def _failing_sender(_url: str, _body: Dict[str, Any], _headers: Dict[str, str]) -> Dict[str, Any]:
        raise ConnectionError("network unreachable")

    fail_res = sync_pending_events(cfg=cfg, journal=journal, sender=_failing_sender)
    assert fail_res["acked"] == 0
    assert fail_res["pending"] == 2
    assert all(ev["retry_count"] == 1 and ev["sync_status"] == SYNC_PENDING for ev in journal.pending_events())

    # FastAPI TestClient check: invalid token rejected with 401
    client = TestClient(app)
    bad_resp = client.post(
        "/api/nodes/events",
        json={"node_id": cfg.node_id, "events": []},
        headers={"X-Node-Token": "wrong-token"},
    )
    assert bad_resp.status_code == 401

    # Sync via real FastAPI /api/nodes/events endpoint
    captured_bodies: list[Dict[str, Any]] = []

    def _testclient_sender(url: str, body: Dict[str, Any], headers: Dict[str, str]) -> Dict[str, Any]:
        assert url.endswith("/api/nodes/events")
        captured_bodies.append(body)
        r = client.post("/api/nodes/events", json=body, headers=headers)
        assert r.status_code == 200
        return r.json()

    ok_res = sync_pending_events(cfg=cfg, journal=journal, sender=_testclient_sender)
    assert ok_res["sent"] == 2
    assert ok_res["acked"] == 2
    assert ok_res["pending"] == 0

    # Events are ACKED and preserved in local journal (never silently deleted)
    assert journal.pending_events() == []
    all_ev = journal.all_events()
    assert len(all_ev) == 2
    assert all(ev["sync_status"] == SYNC_ACKED and ev["acked_at"] is not None for ev in all_ev)

    # Re-sending the exact same event_ids to /api/nodes/events is idempotent (zero duplicates)
    dup_resp = client.post(
        "/api/nodes/events",
        json=captured_bodies[0],
        headers={"X-Node-Token": cfg.node_token},
    )
    assert dup_resp.status_code == 200
    dup_data = dup_resp.json()
    assert dup_data["inserted_count"] == 0
    assert dup_data["duplicate_count"] == 2
    assert set(dup_data["acked_event_ids"]) == {eid1, eid2}
