"""Six-stage MuJoCo grasp, lift, transfer, jitter, and F05 slip recovery tests."""

from __future__ import annotations

from pathlib import Path
import mujoco
import numpy as np
import torch

from labsentinel.config import SAFETY_LIMITS, STATIONS, WORKBENCH_Z
from labsentinel.faults.catalog import Severity
from labsentinel.orchestrator import LabSentinelOrchestrator
from labsentinel.sim.lab_scene import compile_lab_model
from labsentinel.sim.ppo_env import ActorCriticPPO, LabRecoveryEnv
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


def _grasp_vial_for_test(seed: int = 42):
    """Helper: compile deterministic scene, approach vial_01, close gripper, and settle."""
    m, d = compile_lab_model(seed=seed, position_jitter_m=0.0)
    rc = RobotController(m, d)
    p = rc.get_body_position("vial_01")
    rc.set_gripper(closed=False, steps=50)
    r_hover = rc.move_to_position(np.array([p[0], p[1], max(p[2] + 0.12, 0.92)]), max_steps=420, tol=0.022)
    assert r_hover.success is True
    r_desc = rc.move_to_position(np.array([p[0], p[1], p[2] + 0.002]), max_steps=240, tol=0.018)
    assert r_desc.success is True
    rc.set_gripper(closed=True, steps=SAFETY_LIMITS.grasp_settle_steps)
    return m, d, rc, p


def test_a_successful_grasp_confirmation_and_lift() -> None:
    _, _, rc, p = _grasp_vial_for_test(seed=42)
    monitor = rc.confirm_grasp("vial_01")

    assert monitor.grasp_confirmed is True
    assert monitor.failure_reason is None
    assert monitor.left_finger_force_n >= SAFETY_LIMITS.grasp_confirm_min_finger_force_n
    assert monitor.right_finger_force_n >= SAFETY_LIMITS.grasp_confirm_min_finger_force_n
    assert SAFETY_LIMITS.grasp_min_opening_m <= monitor.gripper_opening_m <= SAFETY_LIMITS.grasp_max_opening_m

    lift_res = rc.move_to_position(
        np.array([p[0], p[1], 0.92]),
        max_steps=320,
        tol=0.022,
        grasp_monitor=monitor,
        ramp_steps=200,
    )
    assert lift_res.success is True
    assert lift_res.aborted_reason is None
    assert monitor.slip_detected is False
    assert monitor.max_relative_displacement_m <= SAFETY_LIMITS.slip_max_relative_displacement_m
    assert rc.get_body_position("vial_01")[2] > WORKBENCH_Z + 0.10


def test_b_failed_grasp_does_not_lift() -> None:
    m, d = compile_lab_model(seed=42, position_jitter_m=0.0)
    rc = RobotController(m, d)
    initial_z = float(rc.get_body_position("vial_01")[2])

    # Simulate gripper closing failure (no valid bilateral contact / opening out of range)
    rc.slip_fault_active = True
    res = rc.pick_and_place("vial_01", "dispensing")

    assert res.success is False
    assert res.aborted_reason == "grasp_not_confirmed"
    assert res.grasp_state is not None
    assert res.grasp_state.grasp_confirmed is False
    # Must not lift or auto-open gripper on failed grasp
    assert float(rc.get_body_position("vial_01")[2]) < initial_z + 0.03
    assert rc.get_ee_position()[2] < 0.86
    assert np.isclose(d.ctrl[5], 0.004)
    assert np.isclose(d.ctrl[6], 0.004)
    assert rc.get_gripper_opening() < 0.045

    # Direct move_to_position with unconfirmed monitor must also refuse immediately
    direct_res = rc.move_to_position(
        np.array([0.0, 0.38, 0.92]),
        max_steps=100,
        grasp_monitor=res.grasp_state,
    )
    assert direct_res.success is False
    assert direct_res.aborted_reason == "grasp_not_confirmed"
    assert direct_res.steps_taken == 0


def test_c_horizontal_slip_detection_stops_safely() -> None:
    m, d, rc, p = _grasp_vial_for_test(seed=42)
    monitor = rc.confirm_grasp("vial_01")
    assert monitor.grasp_confirmed is True

    hover_z = max(p[2] + 0.12, 0.92)
    lift_res = rc.move_to_position(
        np.array([p[0], p[1], hover_z]),
        max_steps=320,
        tol=0.022,
        grasp_monitor=monitor,
        ramp_steps=200,
    )
    assert lift_res.success is True

    sx, sy, _ = STATIONS["dispensing"]
    dest_hover = np.array([sx + 0.04, sy - 0.02, hover_z])
    vial_jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "vial_01_joint")
    vial_qadr = int(m.jnt_qposadr[vial_jid])
    slip_injected = False

    def inject_controlled_slip(step_idx: int) -> None:
        nonlocal slip_injected
        if step_idx == 80 and not slip_injected:
            slip_injected = True
            # Weakening grip + lateral displacement simulates horizontal slip
            d.ctrl[5] = 0.004
            d.ctrl[6] = 0.004
            d.qpos[vial_qadr] += 0.025
            mujoco.mj_forward(m, d)

    trans_res = rc.move_to_position(
        dest_hover,
        max_steps=750,
        tol=0.022,
        on_step=inject_controlled_slip,
        grasp_monitor=monitor,
        ramp_steps=615,
    )

    assert slip_injected is True
    assert trans_res.success is False
    assert trans_res.aborted_reason == "grasp_slip_detected"
    assert trans_res.steps_taken < 150
    assert rc.emergency_stopped is True
    assert monitor.slip_detected is True
    assert monitor.failure_reason is not None
    # Did not continue to destination or auto-open gripper to release sample
    assert float(np.linalg.norm(rc.get_ee_position()[:2] - dest_hover[:2])) > 0.10
    assert rc.get_gripper_opening() < SAFETY_LIMITS.place_min_detachment_opening_m


def test_d_stable_horizontal_transport_within_threshold() -> None:
    m, d = compile_lab_model(seed=42, position_jitter_m=0.0)
    rc = RobotController(m, d)
    sx, sy, _ = STATIONS["dispensing"]
    place_offset = (0.04, -0.02, 0.045)

    res = rc.pick_and_place("vial_01", "dispensing", place_offset=place_offset)

    assert res.success is True
    assert res.aborted_reason is None
    assert res.grasp_state is not None
    assert res.grasp_state.grasp_confirmed is True
    assert res.grasp_state.slip_detected is False
    assert res.grasp_state.max_relative_displacement_m <= SAFETY_LIMITS.slip_max_relative_displacement_m

    v_end = rc.get_body_position("vial_01")
    assert float(np.hypot(v_end[0] - (sx + place_offset[0]), v_end[1] - (sy + place_offset[1]))) <= SAFETY_LIMITS.place_max_sample_xy_error_m
    assert rc.get_gripper_opening() >= SAFETY_LIMITS.place_min_detachment_opening_m


def test_e_vertical_movement_regression_with_monitoring() -> None:
    _, _, rc, p = _grasp_vial_for_test(seed=42)
    monitor = rc.confirm_grasp("vial_01")
    assert monitor.grasp_confirmed is True

    lift_res = rc.move_to_position(
        np.array([p[0], p[1], 0.97]),
        max_steps=320,
        tol=0.022,
        grasp_monitor=monitor,
        ramp_steps=200,
    )
    assert lift_res.success is True
    assert lift_res.aborted_reason is None
    assert monitor.slip_detected is False
    assert monitor.max_relative_displacement_m <= SAFETY_LIMITS.slip_max_relative_displacement_m
    assert rc.get_body_position("vial_01")[2] > WORKBENCH_Z + 0.12


def test_f_f05_fault_diagnosis_compatibility(tmp_path: Path) -> None:
    orch = LabSentinelOrchestrator(db_path=tmp_path / "f05_compat.db", enable_renderer=False)
    res = orch.run_episode(fault_code="F05", severity=Severity.MEDIUM, trigger_step=1, seed=55)
    assert res.diagnosis["failure_detected"] is True
    assert isinstance(res.diagnosis["fault_code"], str) and len(res.diagnosis["fault_code"]) > 0
    assert res.diagnosis["onset_step"] is not None
    assert res.safety_evaluation is not None
    assert res.recovery_outcome is not None


def test_g_api_and_ppo_compatibility() -> None:
    m, d = compile_lab_model(seed=42, position_jitter_m=0.0)
    rc = RobotController(m, d)
    # Existing move_to_position signature without monitoring still works
    res = rc.move_to_position(np.array([0.0, 0.30, 0.92]), max_steps=350)
    assert res.success is True
    assert res.grasp_state is None

    # LabRecoveryEnv init and obs/action dims unchanged (no PPO training invoked)
    env = LabRecoveryEnv(seed=42)
    assert env.observation_space.shape == (16,)
    assert env.action_space.shape == (5,)
    obs, _ = env.reset(seed=42)
    assert obs.shape == (16,)
    obs_next, _, _, _, _ = env.step(np.zeros(5, dtype=np.float32))
    assert obs_next.shape == (16,)

    policy = ActorCriticPPO()
    action, log_prob, value = policy.act(torch.zeros((1, 16), dtype=torch.float32))
    assert action.shape == (1, 5)
    assert log_prob.shape == (1,)
    assert value.shape == (1,)
