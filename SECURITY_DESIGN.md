# LabSentinel AI — Security Design

## Protections Implemented
1. **Authentication & Session Management (`labsentinel/security/auth.py`):**
   - Passwords hashed with `PBKDF2-HMAC-SHA256` (120,000 iterations, 16-byte random salt).
   - Signed HMAC-SHA256 bearer tokens (`LABSENTINEL_SECRET_KEY`, ephemeral CSPRNG fallback when unset).
   - Server-side session table (`sessions`) supporting expiration (`LABSENTINEL_SESSION_TTL_S`) and immediate revocation.
2. **Role-Based Access Control (RBAC):**
   - `Viewer`: read-only.
   - `Operator`: read + robot control + sample quarantine + nominal experiment execution.
   - `Researcher`: Operator + fault injection + benchmarks + PPO + CSV export.
   - `Administrator`: full access + user/role/session management.
3. **Restricted CORS & Rate Limiting:**
   - Wildcard `*` CORS removed; origins restricted via `LABSENTINEL_CORS_ORIGINS` (default `http://localhost:5173,http://127.0.0.1:5173`).
   - Sliding-window `RateLimiter` (`240 req/min` per IP).
4. **WebSocket & Node Authentication:**
   - `WS /ws/live` validates signed token & active session before accepting (closes with `1008` otherwise).
   - Private simulation node heartbeats require `X-Node-Token` (`LABSENTINEL_NODE_TOKEN`).
5. **Non-Bypassable Safety:**
   - All robot commands pass backend Pydantic validation and deterministic `SafetySupervisor` checks before reaching MuJoCo.
