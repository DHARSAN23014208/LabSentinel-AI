# LabSentinel AI — Unified Render & Hybrid Deployment Guide

## Architecture
1. **Unified Web Service (`labsentinel` via `Dockerfile` + `render.yaml`):**
   - Multi-stage Docker image builds the React/Vite frontend (`dashboard/dist`) and serves it from the same FastAPI origin (`labsentinel/api/server.py`) alongside `/health`, `/api/*`, `/ws/live`, `/docs`, and `/openapi.json`.
   - Same-origin requests use relative `/api/...` paths and `ws(s)://<host>/ws/live` without exposing backend secrets in Vite build variables.
   - Remains fully operational for historical experiments, samples, benchmarks, and audit reports even when the private simulation node is `OFFLINE`.
2. **Private Simulation Node (`labsentinel/node/bridge.py` + `studiod.py`):**
   - Runs on your private workstation/server with MuJoCo.
   - Initiates **outbound-only** HTTPS calls (`POST /api/nodes/heartbeat` with `X-Node-Token`) to `LABSENTINEL_BACKEND_URL`.
   - Never expose MuJoCo Studio (`:8080`) or its control port directly to the public internet.

## Render Deployment Setup
Deploy directly from `render.yaml` (Render Blueprint) or as a Docker Web Service:
- **Service Name:** `labsentinel`
- **Runtime:** `docker` (uses root `Dockerfile`)
- **Health Check Path:** `/health` (returns `200 OK` JSON; `/api/health` is also available)
- **Persistent Disk (SQLite):** Mounted at `/var/data` (`1 GB`) with `LABSENTINEL_DB_PATH=/var/data/labsentinel_ledger.db` so SQLite ledger/auth state persists across deploys without shadowing `/app/data/tracesafe_lab`.
  - *Note:* Render persistent disks require a paid plan (`starter` or higher). For an ephemeral `free` tier deploy, remove the `disk` block and `LABSENTINEL_DB_PATH` from `render.yaml`.

### Environment Variables
| Variable | Purpose |
| --- | --- |
| `LABSENTINEL_SECRET_KEY` | 32+ byte random secret for signing session tokens (`generateValue: true`). |
| `LABSENTINEL_NODE_TOKEN` | Shared secret for private simulation node heartbeats (`generateValue: true`). |
| `LABSENTINEL_DB_PATH` | SQLite path (set to `/var/data/labsentinel_ledger.db` on Render persistent disk). |
| `LABSENTINEL_CORS_ORIGINS` | Comma-separated allowed origins (e.g. `https://labsentinel.onrender.com`). |
| `LABSENTINEL_ADMIN_PASS` | Initial `admin` password on fresh DB bootstrap (set in Render Dashboard). |
| `LABSENTINEL_RESEARCHER_PASS` | Initial `researcher` password on fresh DB bootstrap (set in Render Dashboard). |
| `LABSENTINEL_OPERATOR_PASS` | Initial `operator` password on fresh DB bootstrap (set in Render Dashboard). |
| `LABSENTINEL_VIEWER_PASS` | Initial `viewer` password on fresh DB bootstrap (set in Render Dashboard). |

## Local Docker Build & Run
```bash
docker build -t labsentinel:local .
docker run --rm -p 8000:8000 \
  -e PORT=8000 \
  -e LABSENTINEL_SECRET_KEY="local-dev-secret-change-me" \
  -e LABSENTINEL_NODE_TOKEN="local-dev-node-token" \
  labsentinel:local
```
Then open `http://localhost:8000` (UI), `http://localhost:8000/health`, and `http://localhost:8000/docs`.
