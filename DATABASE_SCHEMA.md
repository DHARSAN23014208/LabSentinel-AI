# LabSentinel AI — Database Schema

Stored in SQLite (`data/labsentinel_ledger.db`) with foreign keys enabled:

1. **`samples`** (existing, preserved): `(run_id, sample_id)` PK, `container_type`, `reagent`, `initial_volume_ul`, `current_volume_ul`, `location`, `state` (`VALID|SUSPECT|QUARANTINED|INVALID|VERIFIED`), `contaminated`, `process_completed`, `experimental_validity`, `updated_at`.
2. **`audit_events`** (existing, append-only): `event_id` PK, `run_id`, `sample_id`, `timestamp`, `event_type`, `actor`, `previous_state`, `new_state`, `details_json`.
3. **`users`**: `user_id` PK, `username` UNIQUE, `full_name`, `role`, `password_hash`, `active`, `created_at`.
4. **`sessions`**: `session_id` PK, `user_id` FK, `issued_at`, `expires_at`, `revoked`.
5. **`experiments`**: `exp_id` PK, `name`, `description`, `workflow`, `sample_ids_json`, `fault_code`, `severity`, `seed`, `status`, `run_id`, `result_summary_json`, `created_by`, `created_at`, `updated_at`.
6. **`simulation_nodes`**: `node_id` PK, `name`, `status`, `last_heartbeat`, `capabilities_json`, `latest_telemetry_json`.
7. **`system_audit`** (append-only, indexed on `timestamp DESC`): `audit_id` PK, `timestamp`, `actor`, `role`, `category`, `action`, `target`, `outcome`, `details_json`.
