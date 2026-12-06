"""Six-stage MuJoCo grasp, lift, transfer, jitter, and F05 slip recovery tests."""

from __future__ import annotations

from pathlib import Path
import mujoco
import numpy as np

from labsentinel.config import STATIONS, WORKBENCH_Z
from labsentinel.faults.catalog import Severity
from labsentinel.orchestrator import LabSentinelOrchestrator
from labsentinel.sim.lab_scene import compile_lab_model
from labsentinel.sim.robot_control import RobotController


def _run_full_transfer_sim(seed: int = 42, jitter_m: float = 0.0) -> dict:
    m, d = compile_lab_model(seed=seed, position_jitter_m=jitter_m)
    rc = RobotController(m, d)
    p = rc.get_body_position("vial_01")
    rc.set_gripper(False, 60)
    rc.move_to_position(np.array([p[0], p[1], 0.97]), max_steps=450)
    rc.move_to_position(np.array([p[0], p[1], p[2] + 0.002]), max_steps=320)

    # 1. Static grasp
    d.ctrl[5] = 0.018
    d.ctrl[6] = 0.018
    for _ in range(160):
        mujoco.mj_step(m, d)
    tl_g, tr_g = rc.get_touch_forces()
    g_open = rc.get_gripper_opening()
    ee_rot = d.site_xmat[rc.ee_site_id].reshape(3, 3)
    rel_0 = ee_rot.T @ (rc.get_body_position("vial_01") - rc.get_ee_position())
    static_ok = bool(tl_g > 0.25 and tr_g > 0.25 and 0.022 <= g_open <= 0.038)

    # 2. Low-height lift (+0.045 m)
    rc.move_to_position(np.array([p[0], p[1], p[2] + 0.045]), max_steps=200)
    tl_l, tr_l = rc.get_touch_forces()
    ee_rot = d.site_xmat[rc.ee_site_id].reshape(3, 3)
    rel_low = ee_rot.T @ (rc.get_body_position("vial_01") - rc.get_ee_position())
    low_slip = float(np.linalg.norm(rel_low - rel_0))
    low_ok = bool(tl_l > 0.20 and tr_l > 0.20 and low_slip < 0.015 and rc.get_body_position("vial_01")[2] > WORKBENCH_Z + 0.06)

    # 3. Controlled vertical lift (0.97 m)
    rc.move_to_position(np.array([p[0], p[1], 0.97]), max_steps=320)
    tl_v, tr_v = rc.get_touch_forces()
    ee_rot = d.site_xmat[rc.ee_site_id].reshape(3, 3)
    rel_vert = ee_rot.T @ (rc.get_body_position("vial_01") - rc.get_ee_position())
    vert_slip = float(np.linalg.norm(rel_vert - rel_0))
    vert_ok = bool(tl_v > 0.20 and tr_v > 0.20 and vert_slip < 0.015 and rc.get_body_position("vial_01")[2] > WORKBENCH_Z + 0.12)

    # 4. Full transport & release
    sx, sy, sz = STATIONS["dispensing"]
    place_xyz = np.array([sx + 0.04, sy - 0.02, sz + 0.045])
    q_goal, _ = rc.solve_ik(np.array([place_xyz[0], place_xyz[1], 0.97]))
    q_start = rc.get_joint_positions()
    max_f = 0.0
    max_slip = max(low_slip, vert_slip)
    for s in range(750):
        alpha = min(1.0, (s + 1) / int(750 * 0.82))
        q_ref = (1.0 - alpha) * q_start + alpha * q_goal
        q_ref[3] = np.pi - (q_ref[1] + q_ref[2])
        for i in range(5):
            d.ctrl[i] = q_ref[i]
        mujoco.mj_step(m, d)
        max_f = max(max_f, rc.get_max_contact_force())
        ee_rot = d.site_xmat[rc.ee_site_id].reshape(3, 3)
        rel_cur = ee_rot.T @ (rc.get_body_position("vial_01") - rc.get_ee_position())
        max_slip = max(max_slip, float(np.linalg.norm(rel_cur - rel_0)))

    rc.move_to_position(place_xyz, max_steps=360)
    rc.set_gripper(False, 90)
    rc.move_to_position(np.array([place_xyz[0], place_xyz[1], 0.97]), max_steps=280)
    v_end = rc.get_body_position("vial_01")
    dist_xy = float(np.hypot(v_end[0] - sx, v_end[1] - sy))
    transfer_ok = bool(dist_xy < 0.12 and v_end[2] > WORKBENCH_Z)

    return {
        "static_ok": static_ok,
        "low_ok": low_ok,
        "vert_ok": vert_ok,
        "transfer_ok": transfer_ok,
        "max_slip_m": max_slip,
        "max_force_n": max_f,
        "dist_xy_m": dist_xy,
    }


def test_1_static_grasp() -> None:
    res = _run_full_transfer_sim(seed=42, jitter_m=0.0)
    assert res["static_ok"] is True


def test_2_low_height_lift() -> None:
    res = _run_full_transfer_sim(seed=42, jitter_m=0.0)
    assert res["low_ok"] is True


def test_3_controlled_vertical_lift() -> None:
    res = _run_full_transfer_sim(seed=42, jitter_m=0.0)
    assert res["vert_ok"] is True


def test_4_full_sample_transfer() -> None:
    res = _run_full_transfer_sim(seed=42, jitter_m=0.0)
    assert res["transfer_ok"] is True
    assert res["max_slip_m"] < 0.015


def test_5_repeated_grasps_with_jitter() -> None:
    results = [_run_full_transfer_sim(seed=100 + k, jitter_m=0.012) for k in range(5)]
    success_count = sum(1 for r in results if r["static_ok"] and r["transfer_ok"])
    assert success_count == 5


def test_6_f05_gripper_slip_fault_injection(tmp_path: Path) -> None:
    orch = LabSentinelOrchestrator(db_path=tmp_path / "f05.db", enable_renderer=False)
    res = orch.run_episode(fault_code="F05", severity=Severity.MEDIUM, trigger_step=1, seed=55)
    assert res.diagnosis["failure_detected"] is True
    assert res.diagnosis["onset_step"] is not None
    assert res.safety_evaluation is not None
    assert res.recovery_outcome is not None
