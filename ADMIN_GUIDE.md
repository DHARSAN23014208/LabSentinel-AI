# LabSentinel AI — Administrator Guide

- **Role Management:** Only `Administrator` users can access **Page 14 (System Administration)** and `/api/admin/*` endpoints.
- **User Accounts:** Create users (`POST /api/admin/users`) and update roles or deactivate accounts (`PATCH /api/admin/users/{user_id}`).
- **Session Control:** View active sessions (`GET /api/admin/sessions`) and revoke compromised sessions (`POST /api/admin/sessions/{session_id}/revoke`).
- **Node Monitoring:** Verify private simulation node heartbeats (`GET /api/nodes`). Stale nodes (> 15s without heartbeat) automatically transition to `OFFLINE`.
- **Secrets:** Set `LABSENTINEL_SECRET_KEY`, `LABSENTINEL_NODE_TOKEN`, and `LABSENTINEL_CORS_ORIGINS` via environment variables; never commit secrets to Git.
