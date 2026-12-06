# LabSentinel AI — API Documentation

All endpoints except `GET /api/health`, `POST /api/auth/login`, and `POST /api/nodes/heartbeat` (which uses `X-Node-Token`) require `Authorization: Bearer <token>`.

## Authentication
- `POST /api/auth/login` — `{username, password}` -> `{token, expires_at, user}`
- `POST /api/auth/logout` — Revokes active session
- `GET /api/auth/me` — Returns authenticated user profile & role

## Digital Twin & Robot Operations
- `GET /api/live-twin` (`read`) — Live Studio connection status, `node_status` (`ONLINE`/`OFFLINE`), `sim_time`, `joints`, `objects`, `camera_presets`, `safety_limits`, `last_transfer`
- `GET /api/camera-feed/{preset_key}` (`read`) — Authentic MuJoCo PBR JPEG render (base64)
- `POST /api/live-twin/transfer` (`robot_control`) — `{source_id, dest_station}`
- `POST /api/live-twin/reset` (`robot_control`) — Resets live MuJoCo Studio lab
- `POST /api/robot/manual` (`robot_control`) — `{manual_enabled, arm[5], gripper[2]}` (validated by `SafetySupervisor` FK bounds)
- `POST /api/robot/estop` (`robot_control`) — Latches E-STOP
- `POST /api/robot/reset-safe` (`robot_control`) — Clears E-STOP and moves to safe ready pose

## Experiments, Samples, Benchmarks & Audit
- `GET /api/experiments` (`read`), `POST /api/experiments` (`experiment_run`), `POST /api/experiments/{exp_id}/run` (`experiment_run`)
- `POST /api/episode/run` (`experiment_run`, plus `fault_inject` if `fault_code` is set)
- `GET /api/samples` (`read`), `GET /api/samples/{run_id}` (`read`), `POST /api/samples/{run_id}/{sample_id}/quarantine` (`sample_write`)
- `POST /api/benchmark/run` (`benchmark_run`), `POST /api/ppo/train` (`benchmark_run`)
- `GET /api/audit` (`read`), `GET /api/audit/export` (`export`, CSV), `GET /api/audit/{run_id}` (`read`)
- `POST /api/nodes/heartbeat` (`X-Node-Token`), `GET /api/nodes` (`read`)
- `GET/POST /api/admin/users`, `PATCH /api/admin/users/{user_id}`, `GET /api/admin/sessions`, `POST /api/admin/sessions/{id}/revoke`, `GET /api/admin/config` (`admin`)
- `WS /ws/live?token=<bearer_token>` — Authenticated live updates
