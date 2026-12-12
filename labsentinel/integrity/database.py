"""SQLAlchemy 2.x database layer supporting Neon PostgreSQL and local SQLite."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Optional
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from sqlalchemy import (
    Column,
    Double,
    ForeignKey,
    Index,
    Integer,
    MetaData,
    Table,
    Text,
    create_engine,
    event,
    text,
)
from sqlalchemy.engine import Engine

from labsentinel.config import DB_PATH

_TRUTHY = {"1", "true", "yes", "on"}
_LOCAL_PG_HOSTS = {"localhost", "127.0.0.1", "::1", ""}


class DatabaseConfigError(RuntimeError):
    """Raised when required database configuration is missing or invalid."""


metadata = MetaData()

samples_table = Table(
    "samples",
    metadata,
    Column("sample_id", Text, primary_key=True, nullable=False),
    Column("run_id", Text, primary_key=True, nullable=False),
    Column("container_type", Text, nullable=False),
    Column("reagent", Text, nullable=False),
    Column("initial_volume_ul", Double, nullable=False),
    Column("current_volume_ul", Double, nullable=False),
    Column("location", Text, nullable=False),
    Column("state", Text, nullable=False),
    Column("contaminated", Integer, nullable=False, server_default=text("0")),
    Column("process_completed", Integer, nullable=False, server_default=text("0")),
    Column("experimental_validity", Integer, nullable=False, server_default=text("1")),
    Column("updated_at", Double, nullable=False),
)

audit_events_table = Table(
    "audit_events",
    metadata,
    Column("event_id", Text, primary_key=True, nullable=False),
    Column("run_id", Text, nullable=False),
    Column("sample_id", Text, nullable=False),
    Column("timestamp", Double, nullable=False),
    Column("event_type", Text, nullable=False),
    Column("actor", Text, nullable=False),
    Column("previous_state", Text, nullable=True),
    Column("new_state", Text, nullable=True),
    Column("details_json", Text, nullable=False),
)

users_table = Table(
    "users",
    metadata,
    Column("user_id", Text, primary_key=True, nullable=False),
    Column("username", Text, unique=True, nullable=False),
    Column("full_name", Text, nullable=False),
    Column("role", Text, nullable=False),
    Column("password_hash", Text, nullable=False),
    Column("active", Integer, nullable=False, server_default=text("1")),
    Column("created_at", Double, nullable=False),
)

sessions_table = Table(
    "sessions",
    metadata,
    Column("session_id", Text, primary_key=True, nullable=False),
    Column("user_id", Text, ForeignKey("users.user_id"), nullable=False),
    Column("issued_at", Double, nullable=False),
    Column("expires_at", Double, nullable=False),
    Column("revoked", Integer, nullable=False, server_default=text("0")),
)

experiments_table = Table(
    "experiments",
    metadata,
    Column("exp_id", Text, primary_key=True, nullable=False),
    Column("name", Text, nullable=False),
    Column("description", Text, nullable=False),
    Column("workflow", Text, nullable=False),
    Column("sample_ids_json", Text, nullable=False),
    Column("fault_code", Text, nullable=True),
    Column("severity", Text, nullable=True),
    Column("seed", Integer, nullable=False, server_default=text("42")),
    Column("status", Text, nullable=False, server_default=text("'CREATED'")),
    Column("run_id", Text, nullable=True),
    Column("result_summary_json", Text, nullable=True),
    Column("created_by", Text, nullable=False),
    Column("created_at", Double, nullable=False),
    Column("updated_at", Double, nullable=False),
)

simulation_nodes_table = Table(
    "simulation_nodes",
    metadata,
    Column("node_id", Text, primary_key=True, nullable=False),
    Column("name", Text, nullable=False),
    Column("status", Text, nullable=False),
    Column("last_heartbeat", Double, nullable=False),
    Column("capabilities_json", Text, nullable=False),
    Column("latest_telemetry_json", Text, nullable=True),
)

system_audit_table = Table(
    "system_audit",
    metadata,
    Column("audit_id", Text, primary_key=True, nullable=False),
    Column("timestamp", Double, nullable=False),
    Column("actor", Text, nullable=False),
    Column("role", Text, nullable=False),
    Column("category", Text, nullable=False),
    Column("action", Text, nullable=False),
    Column("target", Text, nullable=True),
    Column("outcome", Text, nullable=False),
    Column("details_json", Text, nullable=False),
)

node_events_table = Table(
    "node_events",
    metadata,
    Column("event_id", Text, primary_key=True, nullable=False),
    Column("node_id", Text, nullable=False),
    Column("event_type", Text, nullable=False),
    Column("timestamp", Double, nullable=False),
    Column("payload_json", Text, nullable=False),
    Column("received_at", Double, nullable=False),
)

Index("idx_sys_audit_ts", system_audit_table.c.timestamp.desc())
Index("idx_exp_created", experiments_table.c.created_at.desc())
Index("idx_node_events_node_ts", node_events_table.c.node_id, node_events_table.c.timestamp.desc())

ALL_TABLES: Dict[str, Table] = {
    "samples": samples_table,
    "audit_events": audit_events_table,
    "users": users_table,
    "sessions": sessions_table,
    "experiments": experiments_table,
    "simulation_nodes": simulation_nodes_table,
    "system_audit": system_audit_table,
    "node_events": node_events_table,
}

CORE_MIGRATION_TABLES = (
    "samples",
    "audit_events",
    "users",
    "sessions",
    "experiments",
    "simulation_nodes",
    "system_audit",
)


def is_require_database_url() -> bool:
    """Return True when LABSENTINEL_REQUIRE_DATABASE_URL is enabled."""
    return os.environ.get("LABSENTINEL_REQUIRE_DATABASE_URL", "").strip().lower() in _TRUTHY


def normalize_database_url(raw_url: str) -> str:
    """Normalize PostgreSQL URLs to SQLAlchemy psycopg3 and enforce TLS for remote hosts."""
    url = raw_url.strip()
    if not url:
        raise DatabaseConfigError("DATABASE_URL cannot be empty.")

    if url.startswith("postgres://"):
        url = "postgresql+psycopg://" + url[len("postgres://") :]
    elif url.startswith("postgresql://"):
        url = "postgresql+psycopg://" + url[len("postgresql://") :]
    elif url.startswith("postgresql+psycopg2://"):
        url = "postgresql+psycopg://" + url[len("postgresql+psycopg2://") :]

    if url.startswith("postgresql+psycopg://"):
        parts = urlsplit(url)
        host = (parts.hostname or "").strip().lower()
        query_items = parse_qsl(parts.query, keep_blank_values=True)
        query_keys = {k.lower() for k, _ in query_items}
        if host not in _LOCAL_PG_HOSTS and "sslmode" not in query_keys:
            query_items.append(("sslmode", "require"))
            url = urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(query_items), parts.fragment))

    return url


def sqlite_url_from_path(db_path: Path | str) -> str:
    """Build a SQLAlchemy SQLite URL and ensure the parent directory exists."""
    p = Path(db_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{p.resolve().as_posix()}"


def resolve_database_url(
    database_url: Optional[str] = None,
    db_path: Optional[Path | str] = None,
) -> str:
    """Resolve the effective SQLAlchemy URL from explicit args or environment."""
    if database_url is not None and database_url.strip():
        return normalize_database_url(database_url)

    if db_path is not None and Path(db_path).resolve() != DB_PATH.resolve():
        return sqlite_url_from_path(db_path)

    env_url = os.environ.get("DATABASE_URL", "").strip()
    if env_url:
        return normalize_database_url(env_url)

    if is_require_database_url():
        raise DatabaseConfigError(
            "LABSENTINEL_REQUIRE_DATABASE_URL is enabled, but DATABASE_URL is not set. "
            "Set DATABASE_URL to your Neon PostgreSQL connection string."
        )

    return sqlite_url_from_path(db_path if db_path is not None else DB_PATH)


def create_db_engine(url: str) -> Engine:
    """Create a configured SQLAlchemy 2.x Engine for PostgreSQL or SQLite."""
    if url.startswith("sqlite"):
        eng = create_engine(
            url,
            connect_args={"check_same_thread": False},
            future=True,
        )

        @event.listens_for(eng, "connect")
        def _set_sqlite_pragma(dbapi_conn, _connection_record) -> None:
            cur = dbapi_conn.cursor()
            cur.execute("PRAGMA foreign_keys = ON")
            cur.close()

        return eng

    return create_engine(
        url,
        pool_pre_ping=True,
        pool_recycle=300,
        pool_size=5,
        max_overflow=5,
        future=True,
    )


def ensure_schema(engine: Engine) -> None:
    """Create all LabSentinel tables and indexes idempotently."""
    metadata.create_all(engine, checkfirst=True)
