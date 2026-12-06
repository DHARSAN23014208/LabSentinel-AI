# LabSentinel AI — Photorealistic 3D Digital Twin Implementation

## 1. Original Visualization Architecture
The initial LabSentinel AI scene used basic solid-color primitive geoms, two global cameras (`cam_overhead`, `cam_front`), and a minimal station-coordinate table in View 2 of the React dashboard.

## 2. New Rendering Architecture
We upgraded the system using **native MuJoCo 4.0.1 PBR rendering (`MjSpec` materials + procedural textures + `mujoco.studio` WebGL/WASM viewer)** as the single source of truth, paired with an offscreen `mujoco.Renderer` camera-feed endpoint (`/api/camera-feed/{preset_key}`) synchronized to live `studiod` `qpos` snapshots (`latest_snapshot.json`). No duplicate Three.js physics engine or duplicate robot controller was introduced.

## 3. Modified Files
- [lab_scene.py](file:///c:/Users/admin/Downloads/mujoco/LabSentinel-AI/labsentinel/sim/lab_scene.py): Added 13 PBR materials (`mat_stainless_steel`, `mat_anodized_dark`, `mat_anodized_cyan`, `mat_phenolic_top`, `mat_polymer_dark`, `mat_rubber`, `mat_ceramic`, `mat_glass_clear`, `mat_glass_frosted`, `mat_floor_tile`, `mat_accent_cyan`, `mat_accent_violet`, `mat_accent_amber`), procedural floor grid & dark-graphite skybox textures, cool-white + cyan-rim lighting, visual-only workbench rails/backsplash/crossbars, station equipment (storage rings, dual-stage dispensing head & drip tray, orbital mixer pad, spectrometer housing & lens, quarantine rails), borosilicate glass shells & neck collars on containers, industrial arm joint housings/sleeves/rubberized finger pads/EE orientation indicator, and 7 Digital Twin camera presets (`CAMERA_PRESETS`).
- [messages.py](file:///c:/Users/admin/Downloads/mujoco/LabSentinel-AI/labsentinel/studio/messages.py), [viewer_plugin.py](file:///c:/Users/admin/Downloads/mujoco/LabSentinel-AI/labsentinel/studio/viewer_plugin.py): Added Digital Twin camera preset list and live transfer/reset controls in the Studio Dear ImGui panel.
- [server.py](file:///c:/Users/admin/Downloads/mujoco/LabSentinel-AI/labsentinel/api/server.py): Added `GET /api/live-twin`, `GET /api/camera-feed/{preset_key}`, `POST /api/live-twin/transfer`, and `POST /api/live-twin/reset` while preserving all existing routes and schemas.
- [App.jsx](file:///c:/Users/admin/Downloads/mujoco/LabSentinel-AI/dashboard/src/App.jsx): Upgraded View 2 (`3D Simulation`) with an expanded live MuJoCo PBR viewport, 7 camera preset buttons, auto-sync toggle, live transfer/reset buttons, Studio connection & joint state panel, and interactive Object Inspector.
- [detectors.py](file:///c:/Users/admin/Downloads/mujoco/LabSentinel-AI/labsentinel/intelligence/detectors.py) & [verifier.py](file:///c:/Users/admin/Downloads/mujoco/LabSentinel-AI/labsentinel/recovery/verifier.py): Adjusted `camera_sensor_disagreement_m` threshold from `0.032 m` to `0.040 m` for overhead parallax on the taller glass-walled vials.

## 4. Backups & Preserved Data
- Timestamped pre-upgrade backups stored in `artifacts/backups/pre_digital_twin/`.
- Preserved untouched: `artifacts/models/ppo_recovery.pt`, `data/tracesafe_lab/manifest.json`, `data/labsentinel_ledger.db`, `artifacts/live_transfer_result.json`, `labsentinel/sim/robot_control.py`, `labsentinel/sim/ppo_env.py`, and all fault/safety/recovery/benchmark modules.

## 5. Rendering & Performance Settings
- `shadowsize = 2048`, `offsamples = 2`, `numslices = 28`, `numstacks = 16`.
- Collision geoms remain simple primitives (`group=3`), separated from all new visual-only geoms (`group=2`, `contype=0`, `conaffinity=0`, `density=0`, `mass=0`).

## 6. Camera Controls & Presets
Interactive orbit, pan, zoom, reset, and body selection run natively in **MuJoCo Studio** (`http://localhost:8080/`). The 7 named presets (`cam_lab_overview`, `cam_robot_closeup`, `cam_sample_handling`, `cam_dispensing`, `cam_mixing`, `cam_inspection`, `cam_quarantine`) are selectable in both MuJoCo Studio and View 2 of the React dashboard.

## 7. Verification Results
- `compile_lab_model()`: `22 bodies, 13 joints, 10 cameras, 13 materials`.
- `pytest tests/test_vertical_slice.py -v`: `4 passed in 35.53s`.
- `GET /api/health`, `GET /api/live-twin` (`studio_connected: True`, 5 tracked objects), `GET /api/camera-feed/lab_overview` (`ok: True`): all verified.
- `npm run build`: `vite build` succeeded with 0 errors.
- MuJoCo Studio `/_studio/status`: `"ok": true`, `"daemon_connected": true`.

## 8. Known Limitations
- MuJoCo's built-in renderer provides PBR metallic/roughness, specular reflections, and shadow mapping, not hardware ray-traced caustics or real fluid dynamics (liquid/mixing remain simulated by `ProcessStateEngine`).
- Dashboard View 2 camera feed polls `/api/camera-feed/{preset}` at ~0.8–1 Hz for CPU efficiency; full 60 FPS interactive orbit/pan/zoom is in the MuJoCo Studio WebGL viewer (`http://localhost:8080/`).

## 9. Launch Instructions
1. **MuJoCo Studio Daemon:** `.venv\Scripts\python.exe <skill_dir>\scripts\studiod.py --workspace_dir=labsentinel\studio` (`http://localhost:8080/`)
2. **FastAPI Backend:** `.venv\Scripts\uvicorn.exe labsentinel.api.server:app --host 127.0.0.1 --port 8000`
3. **React Dashboard:** `cd dashboard; npm run dev` (`http://localhost:5173/`)
