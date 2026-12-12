# LabSentinel AI — Testing Guide

Activate the isolated environment (`.venv\Scripts\Activate.ps1`) and run:

```powershell
# 1. Vertical slice (nominal, F03 recovery, F06 quarantine, 18-fault catalog)
pytest tests/test_vertical_slice.py -v

# 2. Grasp confirmation, relative displacement, slip detection, and F05 slip tests
.venv\Scripts\python.exe -m pytest tests/test_grasp_and_slip.py -v

# 3. Security, RBAC, CORS, WebSocket auth, node heartbeat, & experiment lifecycle
pytest tests/test_platform_security.py -v

# 4. Full suite (including all 18 fault scenarios F01-F18, ML detectors, PPO env)
pytest -v

# 5. Frontend production build check
cd dashboard; npm run build
```
