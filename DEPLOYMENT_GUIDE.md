# LabSentinel AI — Zero-Cost Render + Neon PostgreSQL Deployment Guide

## Architecture
1. **Unified Web Service (`labsentinel` via `Dockerfile` + `render.yaml`):**
   - Single Docker Web Service on Render **`plan: free`** (`healthCheckPath: /health`), with **no paid Render disk**.
   - Multi-stage Docker image builds the React/Vite frontend (`dashboard/dist`) and serves it from the same FastAPI origin (`labsentinel/api/server.py`) alongside `/health`, `/api/*`, `/ws/live`, `/docs`, and `/openapi.json`.
   - Connects to **Neon Free PostgreSQL** via `DATABASE_URL` (normalized to `postgresql+psycopg://` with `sslmode=require`, `pool_pre_ping=True`, `pool_recycle=300`).
   - `LABSENTINEL_REQUIRE_DATABASE_URL: "true"` in `render.yaml` prevents accidental fallback to ephemeral container SQLite in production.
2. **Private Simulation Node (`labsentinel/node/bridge.py` + `studiod.py`):**
   - Runs on your private Windows workstation with MuJoCo and a durable local SQLite journal (`data/node_journal.db`).
   - Initiates **outbound-only** HTTPS calls (`POST /api/nodes/heartbeat` and `POST /api/nodes/events` with `X-Node-Token`) to `LABSENTINEL_BACKEND_URL`.
   - Offline events remain `PENDING` in local SQLite and are marked `ACKED` only after idempotent cloud acknowledgement (`ON CONFLICT DO NOTHING`).

---

## Step 1: Create a Free Neon PostgreSQL Database
1. Sign in to [Neon](https://neon.tech) and create a new **Free** project (e.g. `labsentinel-prod`, PostgreSQL 16).
2. In the Neon Console, open **Connection Details** and copy the pooled or direct **Connection string**:
   ```text
   postgresql://<user>:<password>@<ep-host>.neon.tech/<dbname>?sslmode=require
   ```
   *(Never commit `DATABASE_URL` to Git or expose it in `VITE_*` frontend variables.)*

---

## Step 2: Migrate Existing SQLite Data to Neon (Windows PowerShell)
Run the idempotent migration utility from `LabSentinel-AI` (opens `data/labsentinel_ledger.db` strictly read-only):

```powershell
# 1. Activate environment
.\.venv\Scripts\Activate.ps1

# 2. Set target Neon connection string in current PowerShell session only
$env:DATABASE_URL = "postgresql://<user>:<password>@<ep-host>.neon.tech/<dbname>?sslmode=require"

# 3. Dry-run first (verifies source row counts, PKs, FKs, and Neon connectivity without writing)
python -m labsentinel.integrity.migrate_sqlite_to_neon --dry-run

# 4. Run live idempotent migration (safe to re-run; uses ON CONFLICT DO NOTHING)
python -m labsentinel.integrity.migrate_sqlite_to_neon
```

---

## Step 3: Deploy Single-Service Docker App on Render (Free Tier)
1. Push your branch to GitHub and in **Render Dashboard** choose **New -> Blueprint** (or **Web Service -> Docker**) pointing to `render.yaml`.
2. In the Render service **Environment** tab, set the secret variables (`sync: false` in `render.yaml`):
   - `DATABASE_URL` = your Neon PostgreSQL connection string (`?sslmode=require`)
   - `LABSENTINEL_ADMIN_PASS`, `LABSENTINEL_RESEARCHER_PASS`, `LABSENTINEL_OPERATOR_PASS`, `LABSENTINEL_VIEWER_PASS`
3. Deploy and verify health:
```powershell
Invoke-RestMethod -Uri "https://labsentinel.onrender.com/health"
```
Expected response: `status: ok`, `service: LabSentinel AI`.

### Environment Variables Reference
| Variable | Purpose |
| --- | --- |
| `DATABASE_URL` | Neon PostgreSQL connection string (`sync: false` in `render.yaml`). |
| `LABSENTINEL_REQUIRE_DATABASE_URL` | `"true"` on Render to fail fast if `DATABASE_URL` is missing. |
| `LABSENTINEL_SECRET_KEY` | 32+ byte random secret for signing session tokens (`generateValue: true`). |
| `LABSENTINEL_NODE_TOKEN` | Shared secret for private simulation node heartbeats & event sync (`generateValue: true`). |
| `LABSENTINEL_CORS_ORIGINS` | Comma-separated allowed origins, no `*` wildcard (e.g. `https://labsentinel-bhhe.onrender.com,http://localhost:5173`). |
| `LABSENTINEL_ADMIN_PASS` / `RESEARCHER` / `OPERATOR` / `VIEWER` | Initial passwords on fresh DB bootstrap. |

---

## Step 4: Verify Cloud Persistence
1. Sign in at `https://labsentinel.onrender.com`, run an experiment or quarantine a sample, then trigger a **Manual Deploy** in Render (or restart the free-tier instance after sleep).
2. Confirm the migrated/new records remain intact after container restart:
```powershell
$login = Invoke-RestMethod -Method Post -Uri "https://labsentinel.onrender.com/api/auth/login" `
  -ContentType "application/json" `
  -Body '{"username":"admin","password":"<YOUR_ADMIN_PASS>"}'
Invoke-RestMethod -Uri "https://labsentinel.onrender.com/api/samples" `
  -Headers @{ Authorization = "Bearer $($login.access_token)" }
```

---

## Step 5: Connect the Private Simulation Node (Windows PowerShell)
Run your local MuJoCo Studio sidecar and push authenticated outbound heartbeats + buffered journal events to Render:

```powershell
$env:LABSENTINEL_BACKEND_URL = "https://labsentinel.onrender.com"
$env:LABSENTINEL_NODE_TOKEN = "<YOUR_RENDER_LABSENTINEL_NODE_TOKEN>"
$env:LABSENTINEL_NODE_ID = "local-mujoco-workstation"

.\.venv\Scripts\python.exe -c "from labsentinel.node.bridge import push_heartbeat_once, sync_pending_events; print(push_heartbeat_once()); print(sync_pending_events())"
```

---

## Backup & Restore (Neon + Local SQLite)
- **Neon Point-in-Time / Branching:** Use Neon Console **Branches** to snapshot production before schema or data changes.
- **Logical Backup (`pg_dump` in PowerShell):**
```powershell
pg_dump "$env:DATABASE_URL" --format=custom --no-owner --file="labsentinel_neon_backup.dump"
```
- **Restore (`pg_restore` in PowerShell):**
```powershell
pg_restore --dbname="$env:DATABASE_URL" --clean --if-exists --no-owner "labsentinel_neon_backup.dump"
```

## Local Docker Build & Run
```powershell
docker build -t labsentinel:local .
docker run --rm -p 8000:8000 `
  -e PORT=8000 `
  -e LABSENTINEL_SECRET_KEY="local-dev-secret-change-me" `
  -e LABSENTINEL_NODE_TOKEN="local-dev-node-token" `
  labsentinel:local
```
Then open `http://localhost:8000` (UI), `http://localhost:8000/health`, and `http://localhost:8000/docs`.
