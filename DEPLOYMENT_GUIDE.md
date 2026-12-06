# LabSentinel AI — Hybrid Deployment Guide

## Architecture
1. **Public Web Application (`dashboard/`):** Static React/Vite bundle served over HTTPS. Remains functional for historical experiments, samples, benchmarks, and audit reports even when the simulation node is `OFFLINE`.
2. **Secured Application Backend (`labsentinel/api/server.py`):** Persistent FastAPI server behind TLS reverse proxy. Set environment variables:
   - `LABSENTINEL_SECRET_KEY`: 32+ byte random secret for signing session tokens.
   - `LABSENTINEL_NODE_TOKEN`: shared secret for private simulation node heartbeats.
   - `LABSENTINEL_CORS_ORIGINS`: comma-separated public frontend origins.
   - `LABSENTINEL_ADMIN_PASS`, `LABSENTINEL_RESEARCHER_PASS`, `LABSENTINEL_OPERATOR_PASS`, `LABSENTINEL_VIEWER_PASS`: initial passwords on fresh DB bootstrap.
3. **Private Simulation Node (`labsentinel/node/bridge.py` + `studiod.py`):** Runs on your private workstation/server. Initiates **outbound-only** HTTPS calls (`POST /api/nodes/heartbeat` with `X-Node-Token`) to the backend. Never expose MuJoCo Studio (`:8080`) or its control port directly to the public internet.
