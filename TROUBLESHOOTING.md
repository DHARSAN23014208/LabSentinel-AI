# LabSentinel AI — Troubleshooting Guide (Windows & Cloud)

## 1. `401 Invalid node token` on `/api/nodes/heartbeat` or `/api/nodes/events`
- **Cause:** `LABSENTINEL_NODE_TOKEN` on your Windows workstation does not match `LABSENTINEL_NODE_TOKEN` on the Render service.
- **Fix:** Copy the exact value from Render **Dashboard -> Environment -> `LABSENTINEL_NODE_TOKEN`** and set it in PowerShell:
  ```powershell
  $env:LABSENTINEL_NODE_TOKEN = "<exact-token-from-render>"
  ```

## 2. Dashboard Shows `Sim Node: Disconnected`
- **Cause:** Neither a local MuJoCo Studio sidecar (`read_local_studio_state()`) nor a recent hybrid node heartbeat (within 15 seconds) is active.
- **Fix:**
  - For hybrid mode: run `push_heartbeat_once()` periodically from your Windows node.
  - For local mode: start the MuJoCo Studio sidecar (`python -m labsentinel.sim.studiod`) and refresh the dashboard.

## 3. CORS Error or WebSocket `1008` Policy Violation
- **Cause:** `LABSENTINEL_CORS_ORIGINS` does not include your frontend URL, or an untrusted `Origin` header is sent.
- **Fix:** Set `LABSENTINEL_CORS_ORIGINS` to your exact origin(s), comma-separated (no `*` wildcard), e.g.:
  `https://labsentinel-bhhe.onrender.com,http://localhost:5173`

## 4. `DatabaseConfigError` on Startup
- **Cause:** `LABSENTINEL_REQUIRE_DATABASE_URL="true"` is set, but `DATABASE_URL` is missing.
- **Fix:** Set `DATABASE_URL` to your Neon PostgreSQL connection string (`postgresql://...?sslmode=require`), or unset `LABSENTINEL_REQUIRE_DATABASE_URL` for local SQLite development.

## 5. Offline Events Stuck in `PENDING`
- **Cause:** Cloud backend was unreachable during `sync_pending_events()`.
- **Fix:** Events remain safely in `data/node_journal.db` with `retry_count` incremented. Re-run:
  ```powershell
  python -c "from labsentinel.node.bridge import run_sync_with_retry; print(run_sync_with_retry())"
  ```

## 6. `npm run build` Fails on Windows
- **Fix:** Ensure Node.js 20+ is installed, then run:
  ```powershell
  cd dashboard
  npm ci
  npm run build
  ```
