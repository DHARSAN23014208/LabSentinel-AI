# LabSentinel AI — Photorealistic 3D Digital Twin Upgrade Plan

## 1. Current Visualization Architecture
- **Physics & Scene:** [lab_scene.py](file:///c:/Users/admin/Downloads/mujoco/LabSentinel-AI/labsentinel/sim/lab_scene.py) builds a procedural `mujoco.MjSpec` with 22 bodies, 13 joints, 5 functional stations, 5 sample containers, a pipette, and a 5-DoF robotic arm + parallel-jaw gripper. Visual geoms are strictly separated from collision geoms (`class="visual"`, `group=2`, `contype=0`, `conaffinity=0`, `density=0`, `mass=0`).
- **3D Viewer:** `studiod.py` (`mujoco.studio` 4.0.1 + `mujoco_studio_wasm`) streams the live `MjModel`/`MjData` to `http://localhost:8080/` and the Antigravity MuJoCo Studio sidecar pane, with built-in orbit/pan/zoom, body selection, and Dear ImGui `ViewerPlugin` controls.
- **Backend & Dashboard:** [server.py](file:///c:/Users/admin/Downloads/mujoco/LabSentinel-AI/labsentinel/api/server.py) (FastAPI + WebSocket on `:8000`) and [App.jsx](file:///c:/Users/admin/Downloads/mujoco/LabSentinel-AI/dashboard/src/App.jsx) (React + Vite + Plotly on `:5173`).

## 2. Existing Rendering Capabilities (Inspected on MuJoCo 4.0.1)
- `MjSpec.add_material` natively supports PBR properties: `metallic`, `roughness`, `reflectance`, `specular`, `shininess`, `emission`, `rgba`, and `textures` (`mjTEXROLE_RGB` with procedural checker/gradient/flat textures).
- `spec.visual.quality` supports `shadowsize` (up to `4096`), `offsamples` (MSAA `4`), `numslices`, `numstacks`, and `numquads`.
- `spec.worldbody.add_camera` supports multiple named cameras that users can cycle/select directly in MuJoCo Studio, plus `mujoco.Renderer` offscreen rendering for live camera feeds in the FastAPI/React dashboard.

## 3. Required Visual Improvements
1. **Laboratory Architecture & Equipment:** Dark graphite lab surround & tiled floor, brushed stainless-steel workbench frame & backsplash, phenolic dark-polymer worktop, container racks, reagent bottles, dispensing gantry with dual-stage manifold & drip tray, orbital shaker mixing ring, optical spectrometer housing with cyan status accent, and hazard-striped quarantine containment tray.
2. **PBR Materials:** Distinct MuJoCo PBR materials for brushed stainless steel, anodized aluminum, dark graphite polymer, rubber grip pads, ceramic station plates, transparent glass (vials/beakers/tubes), frosted glass, and subtle cyan/violet instrument accents.
3. **Robotic Arm Visual Upgrade:** Detailed metallic arm link sleeves, anodized joint housings, wrist collar, end-effector orientation axes indicator (visual-only), and sculpted rubberized gripper finger pads — all attached to the existing MuJoCo bodies without altering joint axes, ranges, masses, or collision geoms.
4. **7 Camera Presets:** `cam_overview`, `cam_robot_closeup`, `cam_sample_handling`, `cam_dispensing`, `cam_mixing`, `cam_inspection`, `cam_quarantine`.
5. **Live Digital Twin Synchronization:** Expose `/api/live-twin` + `/api/camera-feed/{cam_name}` from FastAPI reading real `studiod` snapshot state (`latest_snapshot.json`) + `live_transfer_result.json`, and upgrade View 2 (`3D Simulation`) in the React dashboard with live camera preset switching, interactive camera preview / MuJoCo Studio launch, station selection, object inspection, robot joint/EE/gripper state, sample integrity, and safety status.

## 4. Proposed Implementation
Use **native MuJoCo 4.0.1 PBR rendering + MuJoCo Studio WebGL/WASM viewer** as the primary 3D engine (no duplicate Three.js physics or duplicate robot controller), paired with live offscreen `mujoco.Renderer` camera feeds & synchronized telemetry in View 2 of the React dashboard.

## 5. Files That Will Be Modified
- `labsentinel/sim/lab_scene.py` (visual-only geoms, PBR materials, lighting, quality settings, 7 camera presets; collision/joint/actuator definitions preserved)
- `labsentinel/studio/messages.py`, `labsentinel/studio/sim_plugin.py`, `labsentinel/studio/viewer_plugin.py` (camera preset selection, object inspection, live process/safety telemetry in Studio panel)
- `labsentinel/api/server.py` (add `/api/live-twin` and `/api/camera-feed/{camera_name}` endpoints; preserve all existing routes/schemas)
- `dashboard/src/App.jsx` (upgrade View 2 `3D Simulation` with expanded viewport, 7 camera presets, station/object inspector, live robot/sample/safety/process status)

## 6. Files and Data That Must Remain Untouched
- `labsentinel/sim/robot_control.py`, `labsentinel/sim/ppo_env.py`, `labsentinel/faults/*`, `labsentinel/intelligence/*`, `labsentinel/safety/*`, `labsentinel/recovery/*`, `labsentinel/benchmark/*`
- `artifacts/models/ppo_recovery.pt`, `data/tracesafe_lab/*`, `data/labsentinel_ledger.db`, `artifacts/live_transfer_result.json`

## 7. Performance Considerations
- Keep collision geoms simple primitives (zero new collision meshes).
- Use `numslices=28`, `shadowsize=2048`, `offsamples=4` for crisp shadows/anti-aliasing with smooth 60 FPS WebGL interaction.
- Throttle `/api/camera-feed` offscreen renders to on-demand / 2 Hz in the dashboard.

## 8. Testing Strategy
1. Compile `build_lab_spec()` and verify all 22+ bodies, 13 joints, 7 cameras, and PBR materials.
2. Run `pytest tests/test_vertical_slice.py -v` (nominal, F03 recovery, F06 quarantine) + API regression tests without rerunning the 3,240-trajectory benchmark or PPO training.
3. Verify `studiod.py` hot-reloads cleanly (`/_studio/status` `"ok": true`) and execute a live `VIAL_01 -> dispensing` transfer in MuJoCo Studio.
4. Build React dashboard (`npm run build`) and verify `/api/live-twin` & `/api/health`.
