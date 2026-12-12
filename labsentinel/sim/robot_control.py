"""Robotic arm kinematics, damped-least-squares IK, and pick-and-place control."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple
import mujoco
import numpy as np

from labsentinel.config import SAFETY_LIMITS, STATIONS, WORKBENCH_Z

ARM_JOINTS = ["j1_pan", "j2_lift", "j3_elbow", "j4_wrist_pitch", "j5_wrist_roll"]
GRIPPER_JOINTS = ["j_finger_left", "j_finger_right"]


@dataclass
class GraspMonitorState:
    """Lightweight runtime state for pre-lift grasp confirmation and slip detection."""

    target_body_name: str
    initial_rel_pos: np.ndarray
    current_rel_pos: np.ndarray
    max_relative_displacement_m: float = 0.0
    current_relative_displacement_m: float = 0.0
    left_finger_force_n: float = 0.0
    right_finger_force_n: float = 0.0
    gripper_opening_m: float = 0.0
    sample_height_m: float = 0.0
    grasp_confirmed: bool = False
    slip_detected: bool = False
    failure_reason: Optional[str] = None
    consecutive_slip_steps: int = 0


@dataclass
class ControlStepResult:
    success: bool
    steps_taken: int
    final_ee_pos: np.ndarray
    max_contact_force: float
    aborted_reason: Optional[str] = None
    grasp_state: Optional[GraspMonitorState] = None


class RobotController:
    """FK, damped-least-squares IK, joint PD control, and collision-aware pick-and-place."""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        self.model = model
        self.data = data
        self.arm_jids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in ARM_JOINTS]
        self.arm_qadr = [int(model.jnt_qposadr[j]) for j in self.arm_jids]
        self.arm_vadr = [int(model.jnt_dofadr[j]) for j in self.arm_jids]
        self.ee_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "ee_site")
        self.emergency_stopped = False
        self.force_gripper_open = False
        self.slip_fault_active = False
        self.calibration_offset = np.zeros(3, dtype=float)
        self.joint_bias = np.zeros(len(ARM_JOINTS), dtype=float)

    def get_joint_positions(self) -> np.ndarray:
        return np.array([self.data.qpos[a] for a in self.arm_qadr], dtype=float)

    def get_joint_velocities(self) -> np.ndarray:
        return np.array([self.data.qvel[a] for a in self.arm_vadr], dtype=float)

    def get_ee_position(self) -> np.ndarray:
        return self.data.site_xpos[self.ee_site_id].copy()

    def get_ee_rotation(self) -> np.ndarray:
        return self.data.site_xmat[self.ee_site_id].reshape(3, 3).copy()

    def compute_sample_rel_pos(self, body_name: str) -> np.ndarray:
        """Sample position in the end-effector frame: R_ee.T @ (sample_pos - ee_pos)."""
        r_ee = self.get_ee_rotation()
        sample_pos = self.get_body_position(body_name)
        ee_pos = self.get_ee_position()
        return r_ee.T @ (sample_pos - ee_pos)

    def confirm_grasp(self, body_name: str) -> GraspMonitorState:
        """Verify bilateral finger contact and valid gripper opening before lifting."""
        left_f, right_f = self.get_touch_forces()
        opening = self.get_gripper_opening()
        sample_pos = self.get_body_position(body_name)
        rel_0 = self.compute_sample_rel_pos(body_name)

        bilateral_ok = (
            left_f >= SAFETY_LIMITS.grasp_confirm_min_finger_force_n
            and right_f >= SAFETY_LIMITS.grasp_confirm_min_finger_force_n
        )
        opening_ok = SAFETY_LIMITS.grasp_min_opening_m <= opening <= SAFETY_LIMITS.grasp_max_opening_m
        confirmed = bool(bilateral_ok and opening_ok)

        return GraspMonitorState(
            target_body_name=body_name,
            initial_rel_pos=rel_0.copy(),
            current_rel_pos=rel_0.copy(),
            left_finger_force_n=left_f,
            right_finger_force_n=right_f,
            gripper_opening_m=opening,
            sample_height_m=float(sample_pos[2]),
            grasp_confirmed=confirmed,
            slip_detected=False,
            failure_reason=None if confirmed else "grasp_not_confirmed",
        )

    def _update_grasp_monitor(self, monitor: GraspMonitorState) -> Optional[str]:
        """Update grasp telemetry and return failure reason if debounced slip is detected."""
        rel_cur = self.compute_sample_rel_pos(monitor.target_body_name)
        disp = float(np.linalg.norm(rel_cur - monitor.initial_rel_pos))
        left_f, right_f = self.get_touch_forces()
        opening = self.get_gripper_opening()
        sample_z = float(self.get_body_position(monitor.target_body_name)[2])

        monitor.current_rel_pos = rel_cur
        monitor.current_relative_displacement_m = disp
        if disp > monitor.max_relative_displacement_m:
            monitor.max_relative_displacement_m = disp
        monitor.left_finger_force_n = left_f
        monitor.right_finger_force_n = right_f
        monitor.gripper_opening_m = opening
        monitor.sample_height_m = sample_z

        reasons: List[str] = []
        if disp > SAFETY_LIMITS.slip_max_relative_displacement_m:
            reasons.append("relative_displacement_exceeded")
        if left_f < SAFETY_LIMITS.slip_min_finger_force_n or right_f < SAFETY_LIMITS.slip_min_finger_force_n:
            reasons.append("finger_contact_lost")
        if sample_z < SAFETY_LIMITS.slip_min_sample_z_m:
            reasons.append("sample_dropped")

        if reasons:
            monitor.consecutive_slip_steps += 1
            if monitor.consecutive_slip_steps >= SAFETY_LIMITS.slip_debounce_steps:
                monitor.slip_detected = True
                monitor.failure_reason = "+".join(reasons)
                return monitor.failure_reason
        else:
            monitor.consecutive_slip_steps = 0
        return None

    def get_gripper_opening(self) -> float:
        l_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "j_finger_left")
        r_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "j_finger_right")
        # 0.0 -> open (24mm each side = 48mm inner gap), 0.025 -> closed
        l_pos = self.data.qpos[self.model.jnt_qposadr[l_id]]
        r_pos = self.data.qpos[self.model.jnt_qposadr[r_id]]
        return float(0.048 - (l_pos + r_pos))

    def get_touch_forces(self) -> Tuple[float, float]:
        lf_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "left_finger_col")
        rf_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "right_finger_col")
        lf_force, rf_force = 0.0, 0.0
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            if c.geom1 == lf_gid or c.geom2 == lf_gid or c.geom1 == rf_gid or c.geom2 == rf_gid:
                cf = np.zeros(6, dtype=float)
                mujoco.mj_contactForce(self.model, self.data, i, cf)
                fn = float(np.linalg.norm(cf[:3]))
                if c.geom1 == lf_gid or c.geom2 == lf_gid:
                    lf_force += fn
                if c.geom1 == rf_gid or c.geom2 == rf_gid:
                    rf_force += fn
        return lf_force, rf_force

    def get_max_contact_force(self) -> float:
        max_f = 0.0
        for i in range(self.data.ncon):
            c_force = np.zeros(6, dtype=float)
            mujoco.mj_contactForce(self.model, self.data, i, c_force)
            f_norm = float(np.linalg.norm(c_force[:3]))
            if f_norm > max_f:
                max_f = f_norm
        return max_f

    def forward_kinematics(self, q: np.ndarray) -> np.ndarray:
        """Compute EE world position for a given 5-DoF joint vector without mutating live data."""
        d_tmp = mujoco.MjData(self.model)
        d_tmp.qpos[:] = self.data.qpos[:]
        for idx, adr in enumerate(self.arm_qadr):
            d_tmp.qpos[adr] = q[idx]
        mujoco.mj_kinematics(self.model, d_tmp)
        return d_tmp.site_xpos[self.ee_site_id].copy()

    def solve_ik(
        self,
        target_pos: np.ndarray,
        max_iters: int = 160,
        tol: float = 0.005,
        damping: float = 0.02,
    ) -> Tuple[np.ndarray, bool]:
        """Damped-least-squares inverse kinematics for ee_site position + downward wrist."""
        target = np.asarray(target_pos, dtype=float) + self.calibration_offset
        d_tmp = mujoco.MjData(self.model)
        d_tmp.qpos[:] = self.data.qpos[:]
        q = np.array([d_tmp.qpos[a] for a in self.arm_qadr], dtype=float)
        # Seed shoulder pan toward target azimuth and elbow-up posture
        if np.hypot(target[0], target[1]) > 0.05:
            q[0] = float(np.arctan2(target[1], target[0]))
        q[1] = 0.75
        q[2] = 1.15
        q[3] = np.pi - (q[1] + q[2])

        jacp = np.zeros((3, self.model.nv), dtype=float)
        jacr = np.zeros((3, self.model.nv), dtype=float)

        for _ in range(max_iters):
            for idx, adr in enumerate(self.arm_qadr):
                d_tmp.qpos[adr] = q[idx]
            mujoco.mj_kinematics(self.model, d_tmp)
            mujoco.mj_comPos(self.model, d_tmp)
            cur = d_tmp.site_xpos[self.ee_site_id]
            err = target - cur
            if np.linalg.norm(err) < tol:
                return q, True

            mujoco.mj_jacSite(self.model, d_tmp, jacp, jacr, self.ee_site_id)
            J = jacp[:, self.arm_vadr[:3]]  # 3x3 for (j1_pan, j2_lift, j3_elbow)
            jjt = J @ J.T + (0.01 ** 2) * np.eye(3)
            dq3 = J.T @ np.linalg.solve(jjt, err)
            norm_dq = float(np.linalg.norm(dq3))
            if norm_dq > 0.15:
                dq3 = dq3 * (0.15 / norm_dq)
            q[:3] = q[:3] + dq3
            # Keep wrist strictly vertical downward: j2 + j3 + j4 = pi
            q[3] = np.pi - (q[1] + q[2])
            for idx, jid in enumerate(self.arm_jids):
                lo, hi = self.model.jnt_range[jid]
                q[idx] = float(np.clip(q[idx], lo, hi))

        return q, bool(np.linalg.norm(target - self.forward_kinematics(q)) < tol * 3.0)

    def set_gripper(self, closed: bool, steps: int = 120, on_step: Optional[Callable[[int], None]] = None) -> None:
        if not closed or self.force_gripper_open:
            target = 0.0
        elif self.slip_fault_active:
            target = 0.004
        else:
            target = 0.018
        self.data.ctrl[5] = target
        self.data.ctrl[6] = target
        for s in range(steps):
            if self.emergency_stopped:
                break
            mujoco.mj_step(self.model, self.data)
            if on_step:
                on_step(s)

    def controlled_stop(self) -> None:
        """Freeze actuators at current joint positions."""
        self.emergency_stopped = True
        q_now = self.get_joint_positions()
        for idx in range(5):
            self.data.ctrl[idx] = q_now[idx]
        self.data.qvel[self.arm_vadr] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def move_to_position(
        self,
        target_pos: np.ndarray,
        max_steps: int = 350,
        tol: float = 0.012,
        on_step: Optional[Callable[[int], None]] = None,
        grasp_monitor: Optional[GraspMonitorState] = None,
        ramp_steps: Optional[int] = None,
    ) -> ControlStepResult:
        """Move ee_site smoothly to target_pos using IK + PD joint control."""
        if self.emergency_stopped:
            return ControlStepResult(
                False, 0, self.get_ee_position(), 0.0, "emergency_stopped", grasp_state=grasp_monitor
            )

        if grasp_monitor is not None and not grasp_monitor.grasp_confirmed:
            return ControlStepResult(
                False, 0, self.get_ee_position(), 0.0, "grasp_not_confirmed", grasp_state=grasp_monitor
            )

        # Workspace safety clamp (unless fault injected)
        xy_dist = float(np.linalg.norm(target_pos[:2]))
        if xy_dist > SAFETY_LIMITS.max_ee_workspace_radius_m:
            return ControlStepResult(
                False, 0, self.get_ee_position(), 0.0, "outside_workspace_radius", grasp_state=grasp_monitor
            )

        q_goal, ik_ok = self.solve_ik(target_pos)
        q_start = self.get_joint_positions()
        max_f = 0.0
        effective_ramp = (
            min(max_steps, max(1, ramp_steps)) if ramp_steps is not None else min(140, max_steps // 2)
        )

        for s in range(max_steps):
            if self.emergency_stopped:
                return ControlStepResult(
                    False, s, self.get_ee_position(), max_f, "emergency_stopped", grasp_state=grasp_monitor
                )
            alpha = min(1.0, (s + 1) / max(1, effective_ramp))
            q_ref = (1.0 - alpha) * q_start + alpha * q_goal + self.joint_bias
            if grasp_monitor is not None:
                # Keep wrist vertical downward during carried-sample transport
                q_ref[3] = np.pi - (q_ref[1] + q_ref[2]) + self.joint_bias[3]
            for idx in range(5):
                self.data.ctrl[idx] = q_ref[idx]
            mujoco.mj_step(self.model, self.data)
            if on_step:
                on_step(s)

            f = self.get_max_contact_force()
            if f > max_f:
                max_f = f

            if grasp_monitor is not None:
                slip_reason = self._update_grasp_monitor(grasp_monitor)
                if slip_reason is not None:
                    self.controlled_stop()
                    return ControlStepResult(
                        False,
                        s + 1,
                        self.get_ee_position(),
                        max_f,
                        aborted_reason="grasp_slip_detected",
                        grasp_state=grasp_monitor,
                    )

            if s > effective_ramp and np.linalg.norm(self.get_ee_position() - target_pos) < tol:
                return ControlStepResult(True, s + 1, self.get_ee_position(), max_f, grasp_state=grasp_monitor)

        dist = float(np.linalg.norm(self.get_ee_position() - target_pos))
        return ControlStepResult(
            dist < tol * 2.5 and ik_ok, max_steps, self.get_ee_position(), max_f, grasp_state=grasp_monitor
        )

    def get_body_position(self, body_name: str) -> np.ndarray:
        bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        return self.data.xpos[bid].copy()

    def pick_and_place(
        self,
        body_name: str,
        target_station: str,
        place_offset: Tuple[float, float, float] = (0.0, 0.0, 0.045),
        on_step: Optional[Callable[[int], None]] = None,
    ) -> ControlStepResult:
        """Collision-aware hover -> descend -> grasp confirm -> lift -> transport -> verified place."""
        obj_pos = self.get_body_position(body_name)
        hover_z = max(obj_pos[2] + 0.12, 0.92)
        total_steps = 0
        max_f = 0.0

        # 1. Open gripper & hover above object
        self.set_gripper(closed=False, steps=50, on_step=on_step)
        r1 = self.move_to_position(
            np.array([obj_pos[0], obj_pos[1], hover_z]), max_steps=420, tol=0.022, on_step=on_step
        )
        total_steps += r1.steps_taken
        max_f = max(max_f, r1.max_contact_force)
        if not r1.success:
            return ControlStepResult(False, total_steps, r1.final_ee_pos, max_f, r1.aborted_reason)

        # 2. Descend to grasp height
        grasp_pos = np.array([obj_pos[0], obj_pos[1], obj_pos[2] + 0.002])
        r2 = self.move_to_position(grasp_pos, max_steps=240, tol=0.018, on_step=on_step)
        total_steps += r2.steps_taken
        max_f = max(max_f, r2.max_contact_force)
        if not r2.success:
            return ControlStepResult(False, total_steps, r2.final_ee_pos, max_f, r2.aborted_reason)

        # 3. Close gripper, settle, and confirm bilateral grasp before lifting
        settle_steps = SAFETY_LIMITS.grasp_settle_steps
        self.set_gripper(closed=True, steps=settle_steps, on_step=on_step)
        total_steps += settle_steps
        max_f = max(max_f, self.get_max_contact_force())
        if self.emergency_stopped:
            return ControlStepResult(False, total_steps, self.get_ee_position(), max_f, "emergency_stopped")

        monitor = self.confirm_grasp(body_name)
        if not monitor.grasp_confirmed:
            # Do NOT lift, transport, or auto-open gripper on unconfirmed grasp
            return ControlStepResult(
                False,
                total_steps,
                self.get_ee_position(),
                max_f,
                aborted_reason="grasp_not_confirmed",
                grasp_state=monitor,
            )

        # 4. Lift with runtime slip monitoring
        r3 = self.move_to_position(
            np.array([obj_pos[0], obj_pos[1], hover_z]),
            max_steps=320,
            tol=0.022,
            on_step=on_step,
            grasp_monitor=monitor,
            ramp_steps=200,
        )
        total_steps += r3.steps_taken
        max_f = max(max_f, r3.max_contact_force)
        if not r3.success:
            return ControlStepResult(
                False, total_steps, r3.final_ee_pos, max_f, r3.aborted_reason, grasp_state=monitor
            )

        # 5. Transport above destination station with smooth ramp & slip monitoring
        sx, sy, sz = STATIONS[target_station]
        dest_hover = np.array([sx + place_offset[0], sy + place_offset[1], hover_z])
        r4 = self.move_to_position(
            dest_hover,
            max_steps=750,
            tol=0.022,
            on_step=on_step,
            grasp_monitor=monitor,
            ramp_steps=615,
        )
        total_steps += r4.steps_taken
        max_f = max(max_f, r4.max_contact_force)
        if not r4.success:
            return ControlStepResult(
                False, total_steps, r4.final_ee_pos, max_f, r4.aborted_reason, grasp_state=monitor
            )

        # 6. Lower to placement pose; release ONLY if placement motion succeeded
        dest_place = np.array([sx + place_offset[0], sy + place_offset[1], sz + place_offset[2]])
        r5 = self.move_to_position(
            dest_place,
            max_steps=340,
            tol=0.018,
            on_step=on_step,
            grasp_monitor=monitor,
            ramp_steps=240,
        )
        total_steps += r5.steps_taken
        max_f = max(max_f, r5.max_contact_force)
        if not r5.success or self.emergency_stopped:
            return ControlStepResult(
                False,
                total_steps,
                r5.final_ee_pos,
                max_f,
                r5.aborted_reason or "placement_motion_failed",
                grasp_state=monitor,
            )

        self.set_gripper(closed=False, steps=80, on_step=on_step)
        total_steps += 80

        # 7. Retreat upward and verify sample arrival + detachment
        r6 = self.move_to_position(dest_hover, max_steps=240, tol=0.022, on_step=on_step)
        total_steps += r6.steps_taken
        max_f = max(max_f, r6.max_contact_force)
        if not r6.success:
            return ControlStepResult(
                False,
                total_steps,
                r6.final_ee_pos,
                max_f,
                r6.aborted_reason or "placement_retreat_failed",
                grasp_state=monitor,
            )

        sample_end = self.get_body_position(body_name)
        xy_err = float(np.hypot(sample_end[0] - dest_place[0], sample_end[1] - dest_place[1]))
        opening_end = self.get_gripper_opening()
        lf_end, rf_end = self.get_touch_forces()
        detached = (
            opening_end >= SAFETY_LIMITS.place_min_detachment_opening_m
            and lf_end <= SAFETY_LIMITS.place_max_detachment_force_n
            and rf_end <= SAFETY_LIMITS.place_max_detachment_force_n
        )
        arrived = xy_err <= SAFETY_LIMITS.place_max_sample_xy_error_m and sample_end[2] > WORKBENCH_Z
        if not (detached and arrived):
            return ControlStepResult(
                False,
                total_steps,
                self.get_ee_position(),
                max_f,
                aborted_reason="placement_verification_failed",
                grasp_state=monitor,
            )

        return ControlStepResult(True, total_steps, self.get_ee_position(), max_f, grasp_state=monitor)
