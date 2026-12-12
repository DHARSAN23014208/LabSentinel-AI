# LabSentinel AI — Hybrid Cloud + Private Windows Node Guide

LabSentinel AI uses a **hybrid architecture**:
- **Cloud Control Plane (Render + Neon PostgreSQL):** Hosts the FastAPI backend, React/Plotly dashboard, RBAC auth, audit log, and persistent PostgreSQL database.
- **Private Simulation Node (Your Windows PC):** Runs MuJoCo 4.0.1 locally behind your firewall and sends **outbound-only** HTTPS heartbeats and event batches to the cloud backend—no port forwarding or public exposure of local MuJoCo Studio required.

---

## 1. How Hybrid Sync Works

1. **Authentication:** The private node sends `X-Node-Token: <LABSENTINEL_NODE_TOKEN>` on `POST /api/nodes/register`, `POST /api/nodes/heartbeat`, and `POST /api/nodes/events`.
2. **Telemetry:** Heartbeats include `sim_time`, `ncon`, `robot_pos`, `joints` (`j1_pan`–`j5_wrist_roll`), `gripper` (`j_finger_left`, `j_finger_right`, `aperture_m`), and `sample_locations` (`VIAL_01`, `TUBE_01`, `BEAKER_01`, `RACK_SLOT_A`).
3. **Offline SQLite Journal (`LocalNodeJournal`):** Events (`EXPERIMENT_EVENT`, `FAULT_EVENT`, `SAFETY_EVENT`) are written first to `data/node_journal.db` with `sync_status = 'PENDING'`.
4. **Idempotent Cloud Ack:** When the cloud backend is reachable, `sync_pending_events` / `run_sync_with_retry` sends batches to `/api/nodes/events`. The cloud inserts rows with `ON CONFLICT(event_id) DO NOTHING` and returns `acked_event_ids`, transitioning local rows from `PENDING` to `ACKED` (never deleted).

---

## 2. Beginner-Friendly Windows Setup (PowerShell)

Open **PowerShell** in `c:\Users\admin\Downloads\mujoco\LabSentinel-AI`:

```powershell
# 1. Activate the virtual environment
.\.venv\Scripts\Activate.ps1

# 2. Configure your cloud backend URL and node token (from Render Environment)
$env:LABSENTINEL_BACKEND_URL = "https://labsentinel-bhhe.onrender.com"
$env:LABSENTINEL_NODE_TOKEN  = "<YOUR_LABSENTINEL_NODE_TOKEN>"
$env:LABSENTINEL_NODE_ID     = "win-workstation-01"
$env:LABSENTINEL_NODE_NAME   = "Private Windows MuJoCo Node"
```

### Register & Push a Heartbeat
```powershell
python -c "from labsentinel.node.bridge import register_node, push_heartbeat_once; print(register_node()); print(push_heartbeat_once())"
```

### Flush Any Offline Journal Events
```powershell
python -c "from labsentinel.node.bridge import run_sync_with_retry; print(run_sync_with_retry())"
```

---

## 3. Running Locally (All-in-One on Windows)

If you want to run the backend + dashboard locally without Render:

```powershell
# Terminal 1: Start FastAPI backend (uses local SQLite unless DATABASE_URL is set)
.\.venv\Scripts\Activate.ps1
uvicorn labsentinel.api.server:app --host 127.0.0.1 --port 8000

# Terminal 2 (optional, for frontend dev hot-reload):
cd dashboard
npm run dev
```

Open `http://127.0.0.1:8000` (built SPA) or `http://localhost:5173` (Vite dev server).
