# LabSentinel AI — Database Schema

LabSentinel AI uses **SQLAlchemy 2.x** (`labsentinel/integrity/database.py`) to support **Neon PostgreSQL** (`DATABASE_URL` with `postgresql+psycopg://` + `sslmode=require`) in cloud deployments and **SQLite** (`data/labsentinel_ledger.db`) for local development.

## Cloud / Ledger Tables (`IntegrityLedger` & `PlatformStore`)

1. **`samples`** (composite PK `(run_id, sample_id)`):
   `sample_id`, `run_id`, `container_type`, `reagent`, `initial_volume_ul`, `current_volume_ul`, `location`, `state` (`VALID|SUSPECT|QUARANTINED|INVALID|VERIFIED`), `contaminated`, `process_completed`, `experimental_validity`, `updated_at`.
2. **`audit_events`** (append-only, PK `event_id`):
   `event_id`, `run_id`, `sample_id`, `timestamp`, `event_type`, `actor`, `previous_state`, `new_state`, `details_json`.
3. **`users`** (PK `user_id`, UNIQUE `username`):
   `user_id`, `username`, `full_name`, `role`, `password_hash`, `active`, `created_at`.
4. **`sessions`** (PK `session_id`, FK `user_id -> users.user_id`):
   `session_id`, `user_id`, `issued_at`, `expires_at`, `revoked`.
5. **`experiments`** (PK `exp_id`, indexed on `created_at DESC`):
   `exp_id`, `name`, `description`, `workflow`, `sample_ids_json`, `fault_code`, `severity`, `seed`, `status`, `run_id`, `result_summary_json`, `created_by`, `created_at`, `updated_at`.
6. **`simulation_nodes`** (PK `node_id`):
   `node_id`, `name`, `status`, `last_heartbeat`, `capabilities_json`, `latest_telemetry_json`.
7. **`system_audit`** (append-only, PK `audit_id`, indexed on `timestamp DESC`):
   `audit_id`, `timestamp`, `actor`, `role`, `category`, `action`, `target`, `outcome`, `details_json`.
8. **`node_events`** (idempotent cloud ingestion of offline node events, PK `event_id`, indexed on `(node_id, timestamp DESC)`):
   `event_id`, `node_id`, `event_type`, `timestamp`, `payload_json`, `received_at`.

## Private Simulation Node Local Journal (`LocalNodeJournal`)

Stored locally in SQLite (`data/node_journal.db` by default, configurable via `LABSENTINEL_NODE_JOURNAL_PATH`) so the private MuJoCo node operates offline without losing events:

- **`node_event_journal`** (PK `event_id`, indexed on `(sync_status, created_at ASC)`):
  `event_id`, `node_id`, `event_type`, `timestamp`, `payload_json`, `sync_status` (`PENDING|ACKED`), `retry_count`, `last_error`, `created_at`, `acked_at`.

## Windows Local Paths
- Local ledger & platform DB (when `DATABASE_URL` is unset): `data\labsentinel_ledger.db` (override via `LABSENTINEL_DB_PATH`).
- Local private node offline journal: `data\node_journal.db` (override via `LABSENTINEL_NODE_JOURNAL_PATH`).
