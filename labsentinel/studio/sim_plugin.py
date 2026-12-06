"""Simulation-side Studio plugin for LabSentinel AI 3D Chemical Laboratory."""

from __future__ import annotations

import importlib
import json
import pathlib
import sys
import tempfile
import uuid

# Ensure LabSentinel-AI root is importable when studiod loads this folder
_PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import labsentinel.sim.lab_scene as _ls_mod
importlib.reload(_ls_mod)
import labsentinel.sim.robot_control as _rc_mod
importlib.reload(_rc_mod)

import messages as user_messages
import mujoco
from mujoco.studio import messages
from mujoco.studio import plugin
import numpy as np

from labsentinel.config import ARTIFACTS_DIR, DB_PATH, SAFETY_LIMITS, STATIONS, WORKBENCH_Z
from labsentinel.integrity.ledger import IntegrityLedger, SampleState
from labsentinel.safety.supervisor import SafetySupervisor
from labsentinel.sim.lab_scene import build_lab_spec
from labsentinel.sim.process_engine import ProcessStateEngine
from labsentinel.sim.robot_control import ARM_JOINTS, GRIPPER_JOINTS, RobotController

CMD_FILE = pathlib.Path(tempfile.gettempdir()) / "labsentinel_studio_cmd.json"
RESULT_FILE = ARTIFACTS_DIR / "live_transfer_result.json"
SAFE_READY_ARM = np.array([0.0, 0.45, 0.95, 1.74, 0.0], dtype=float)


class SimPlugin(plugin.SimPlugin):
    """Builds the LabSentinel 3D chemical lab and executes safe autonomous & manual control."""

    seed: int = 42
    position_jitter_m: float = 0.005
    fault_code: str = "NONE"
    spec: mujoco.MjSpec | None = None
    reset_requested: bool = False

    # Ownership & safety state
    control_mode: str = "IDLE"  # IDLE | MANUAL | AUTONOMOUS | E_STOP
    safety_message: str = "OK"
    manual_enabled: bool = False
    manual_arm_target: np.ndarray = SAFE_READY_ARM.copy()
    manual_gripper_target: np.ndarray = np.array([0.0, 0.0], dtype=float)

    # Live autonomous workflow state
    transfer_active: bool = False
    transfer_phase: str = "IDLE"
    last_run_id: str = ""
    last_status: str = "IDLE"
    phase_step: int = 0
    phases: list = []
    q_start: np.ndarray | None = None
    q_goal: np.ndarray | None = None
    source_id: str = "VIAL_01"
    dest_station: str = "dispensing"
    grasp_verified: bool = False
    transfer_verified: bool = False
    release_verified: bool = False
    peak_force: float = 0.0
    grasp_rel_local: np.ndarray | None = None
    slip_detected: bool = False
    slip_detected_step: int | None = None
    slip_retry_count: int = 0
    total_steps_in_transfer: int = 0

    controller: RobotController | None = None
    supervisor: SafetySupervisor | None = None
    ledger: IntegrityLedger | None = None
    process_engine: ProcessStateEngine | None = None

    def build_spec(self) -> mujoco.MjSpec:
        return build_lab_spec(seed=self.seed, position_jitter_m=self.position_jitter_m)

    def _ensure_helpers(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        self.controller = RobotController(model, data)
        if self.supervisor is None:
            self.supervisor = SafetySupervisor()
        if self.ledger is None:
            self.ledger = IntegrityLedger(DB_PATH)
        if self.process_engine is None:
            self.process_engine = ProcessStateEngine(seed=self.seed)

    @messages.handler
    def on_load_model(self, event: messages.LoadModelEvent) -> bool:
        if event.path:
            return False
        self.spec = self.build_spec()
        self.handle.set_model(self.spec)
        return True

    @messages.handler
    def on_post_model(self, event: messages.PostModelEvent) -> None:
        if self.reset_requested:
            self.reset_requested = False
            mujoco.mj_resetData(event.model, event.data)
            self.transfer_active = False
            self.transfer_phase = "IDLE"
            self.manual_enabled = False
            self.control_mode = "IDLE"
            self.safety_message = "OK"
            self.manual_arm_target = SAFE_READY_ARM.copy()
            self.manual_gripper_target = np.array([0.0, 0.0], dtype=float)
        for idx, jname in enumerate(ARM_JOINTS):
            jid = mujoco.mj_name2id(event.model, mujoco.mjtObj.mjOBJ_JOINT, jname)
            if jid >= 0:
                qadr = event.model.jnt_qposadr[jid]
                event.data.qpos[qadr] = SAFE_READY_ARM[idx]
                event.data.ctrl[idx] = SAFE_READY_ARM[idx]
        mujoco.mj_forward(event.model, event.data)
        self._ensure_helpers(event.model, event.data)

    @messages.handler
    def on_hot_reload(self, event: messages.HotReloadEvent) -> None:
        if self in event.plugins:
            self.handle.reload()

    @messages.handler
    def on_lab_config(self, snapshot: user_messages.LabConfig) -> None:
        self.seed = snapshot.seed
        self.position_jitter_m = snapshot.position_jitter_m
        self.fault_code = snapshot.fault_code
        self.reset_requested = True
        self.handle.reload()

    @messages.handler
    def on_reset(self, event: user_messages.ResetLabEvent) -> None:
        del event
        self.reset_requested = True
        self.handle.reload()

    @messages.handler
    def on_emergency_stop(self, event: user_messages.EmergencyStopEvent) -> None:
        del event
        self._trigger_e_stop("Manual Emergency Stop activated")

    def _trigger_e_stop(self, reason: str) -> None:
        self.transfer_active = False
        self.manual_enabled = False
        self.control_mode = "E_STOP"
        self.safety_message = f"E-STOP: {reason}"
        if self.supervisor is not None:
            self.supervisor.emergency_stop_active = True
        if self.controller is not None:
            self.controller.controlled_stop()
            self.manual_arm_target = self.controller.get_joint_positions()

    @messages.handler
    def on_reset_safe_pose(self, event: user_messages.ResetSafePoseEvent) -> None:
        del event
        self._reset_to_safe_pose()

    def _reset_to_safe_pose(self) -> None:
        if self.transfer_active:
            self.safety_message = "Blocked: Autonomous transfer active"
            return
        if self.supervisor is not None:
            self.supervisor.reset()
        if self.controller is not None:
            self.controller.emergency_stopped = False
        self.manual_arm_target = SAFE_READY_ARM.copy()
        self.manual_gripper_target = np.array([0.0, 0.0], dtype=float)
        self.manual_enabled = True
        self.control_mode = "MANUAL"
        self.safety_message = "Reset to safe ready pose"

    @messages.handler
    def on_manual_joint_command(self, snapshot: user_messages.ManualJointCommand) -> None:
        self._apply_manual_command(
            manual_enabled=snapshot.manual_enabled,
            arm_vals=[snapshot.j1_pan, snapshot.j2_lift, snapshot.j3_elbow, snapshot.j4_wrist_pitch, snapshot.j5_wrist_roll],
            grip_vals=[snapshot.j_finger_left, snapshot.j_finger_right],
        )

    def _apply_manual_command(self, manual_enabled: bool, arm_vals: list[float], grip_vals: list[float]) -> None:
        if self.transfer_active or self.control_mode == "AUTONOMOUS":
            self.safety_message = "Blocked: Autonomous transfer owns robot"
            return
        if self.control_mode == "E_STOP" or (self.supervisor and self.supervisor.emergency_stop_active):
            self.safety_message = "Blocked: E-STOP latched (click Reset to Safe Position)"
            return
        if not manual_enabled:
            self.manual_enabled = False
            self.control_mode = "IDLE"
            self.safety_message = "OK"
            return
        if self.controller is None or self.supervisor is None:
            return

        # Clamp to MJCF joint limits
        q_cand = np.array(arm_vals, dtype=float)
        for idx, jid in enumerate(self.controller.arm_jids):
            lo, hi = self.controller.model.jnt_range[jid]
            q_cand[idx] = float(np.clip(q_cand[idx], lo, hi))
        g_cand = np.clip(np.array(grip_vals, dtype=float), 0.0, 0.025)

        # Deterministic SafetySupervisor workspace & table-clearance check via FK
        cand_ee = self.controller.forward_kinematics(q_cand)
        if not self.supervisor.validate_motion_target(cand_ee.tolist()):
            self.safety_message = f"Rejected by SafetySupervisor: EE {np.round(cand_ee, 3).tolist()} violates bounds"
            return

        self.manual_enabled = True
        self.control_mode = "MANUAL"
        self.manual_arm_target = q_cand
        self.manual_gripper_target = g_cand
        self.safety_message = "Manual target approved by SafetySupervisor"

    @messages.handler
    def on_start_transfer(self, event: user_messages.StartTransferEvent) -> None:
        self._begin_transfer(event.source_id, event.dest_station)

    def _begin_transfer(self, source_id: str, dest_station: str) -> None:
        if self.transfer_active or self.controller is None or self.supervisor is None or self.ledger is None:
            return
        if self.control_mode == "MANUAL":
            self.safety_message = "Blocked: Disable Manual Control before autonomous transfer"
            return
        if self.control_mode == "E_STOP" or self.supervisor.emergency_stop_active:
            self.safety_message = "Blocked: Clear E-STOP before autonomous transfer"
            return
        self.supervisor.reset()
        self.source_id = source_id
        self.dest_station = dest_station
        self.last_run_id = f"live_{uuid.uuid4().hex[:8]}"
        self.ledger.init_run_samples(self.last_run_id)

        body_name = source_id.lower()
        obj_pos = self.controller.get_body_position(body_name)
        sx, sy, sz = STATIONS[dest_station]
        place_xyz = np.array([sx + 0.04, sy - 0.02, sz + 0.045])
        hover_z = max(float(obj_pos[2]) + 0.16, 0.97)

        low_lift_z = float(obj_pos[2]) + 0.045
        waypoints = [
            np.array([obj_pos[0], obj_pos[1], hover_z]),
            np.array([obj_pos[0], obj_pos[1], obj_pos[2] + 0.002]),
            np.array([obj_pos[0], obj_pos[1], low_lift_z]),
            np.array([obj_pos[0], obj_pos[1], hover_z]),
            np.array([place_xyz[0], place_xyz[1], hover_z]),
            place_xyz,
            np.array([place_xyz[0], place_xyz[1], hover_z]),
        ]
        for wp in waypoints:
            if not self.supervisor.validate_motion_target(wp.tolist()):
                self.last_status = "SAFETY_REJECTED"
                self.transfer_phase = "REJECTED"
                return

        self.phases = [
            ("OPEN_GRIPPER", "grip", False, 60),
            ("HOVER_SOURCE", "move", waypoints[0], 450),
            ("DESCEND_SOURCE", "move", waypoints[1], 320),
            ("GRASP_SOURCE", "grip", True, 160),
            ("LOW_LIFT_TEST", "move", waypoints[2], 200),
            ("LIFT_SOURCE", "move", waypoints[3], 320),
            ("TRANSPORT_DEST", "move", waypoints[4], 750),
            ("LOWER_DEST", "move", waypoints[5], 360),
            ("RELEASE_DEST", "grip", False, 90),
            ("RETREAT_DEST", "move", waypoints[6], 280),
        ]
        self.transfer_active = True
        self.control_mode = "AUTONOMOUS"
        self.safety_message = "Autonomous transfer running"
        self.phase_step = 0
        self.q_start = None
        self.q_goal = None
        self.grasp_verified = False
        self.transfer_verified = False
        self.release_verified = False
        self.peak_force = 0.0
        self.grasp_rel_local = None
        self.slip_detected = False
        self.slip_detected_step = None
        self.slip_retry_count = 0
        self.total_steps_in_transfer = 0
        self.last_status = "RUNNING"
        self.transfer_phase = self.phases[0][0]
        self.ledger.record_operation(
            self.last_run_id,
            self.source_id,
            "TRANSFER_STARTED",
            "SimPlugin",
            details={"dest_station": dest_station, "fault_injection": "DISABLED"},
        )

    @messages.handler
    def on_pre_step(self, event: messages.PreStepEvent) -> None:
        model, data = event.model, event.data
        if self.controller is None:
            self._ensure_helpers(model, data)

        # Check external trigger file (outside workspace)
        if CMD_FILE.exists():
            try:
                cmd = json.loads(CMD_FILE.read_text(encoding="utf-8"))
                CMD_FILE.unlink(missing_ok=True)
                act = cmd.get("action")
                if act == "e_stop":
                    self._trigger_e_stop("External E-STOP command")
                    return
                if act == "reset_safe":
                    self._reset_to_safe_pose()
                elif act == "manual_joint":
                    self._apply_manual_command(
                        manual_enabled=bool(cmd.get("manual_enabled", True)),
                        arm_vals=cmd.get("arm", SAFE_READY_ARM.tolist()),
                        grip_vals=cmd.get("gripper", [0.0, 0.0]),
                    )
                elif not self.transfer_active:
                    if act == "reset":
                        self.reset_requested = True
                        self.handle.reload()
                        return
                    if act == "start_transfer":
                        self._begin_transfer(cmd.get("source_id", "VIAL_01"), cmd.get("dest_station", "dispensing"))
            except Exception:
                CMD_FILE.unlink(missing_ok=True)

        # Manual control slew-rate limited execution
        if self.control_mode == "MANUAL" and self.manual_enabled and not self.transfer_active:
            max_f = self.controller.get_max_contact_force()
            if max_f > SAFETY_LIMITS.max_contact_force_n:
                self._trigger_e_stop(f"Contact force {max_f:.1f}N > {SAFETY_LIMITS.max_contact_force_n}N")
                return
            max_delta = SAFETY_LIMITS.max_joint_vel_rad_s * model.opt.timestep
            for idx in range(5):
                diff = float(self.manual_arm_target[idx] - data.ctrl[idx])
                data.ctrl[idx] = float(data.ctrl[idx] + np.clip(diff, -max_delta, max_delta))
            data.ctrl[5] = float(self.manual_gripper_target[0])
            data.ctrl[6] = float(self.manual_gripper_target[1])
            return

        if not self.transfer_active or not self.phases:
            return

        pname, ptype, pval, pdur = self.phases[0]
        self.transfer_phase = pname

        if ptype == "grip":
            target = 0.018 if pval else 0.0
            data.ctrl[5] = target
            data.ctrl[6] = target
        elif ptype == "move":
            if self.q_start is None:
                self.q_start = self.controller.get_joint_positions()
                self.q_goal, _ = self.controller.solve_ik(pval)
            alpha = min(1.0, (self.phase_step + 1) / max(1, int(pdur * 0.82)))
            q_ref = (1.0 - alpha) * self.q_start + alpha * self.q_goal
            q_ref[3] = np.pi - (q_ref[1] + q_ref[2])
            for idx in range(5):
                data.ctrl[idx] = q_ref[idx]

        self.phase_step += 1
        self.total_steps_in_transfer += 1

        # Continuous real-time slip & contact monitoring during holding phases
        if pname in ("LOW_LIFT_TEST", "LIFT_SOURCE", "TRANSPORT_DEST") and self.grasp_rel_local is not None:
            tl, tr = self.controller.get_touch_forces()
            v_pos = self.controller.get_body_position(self.source_id.lower())
            ee_pos = self.controller.get_ee_position()
            ee_rot = data.site_xmat[self.controller.ee_site_id].reshape(3, 3)
            cur_rel_local = ee_rot.T @ (v_pos - ee_pos)
            slip_dist = float(np.linalg.norm(cur_rel_local - self.grasp_rel_local))
            if slip_dist > 0.015 or tl < 0.15 or tr < 0.15:
                self.slip_detected = True
                self.slip_detected_step = self.total_steps_in_transfer
                self.grasp_verified = False
                self.ledger.record_operation(
                    self.last_run_id,
                    self.source_id,
                    "GRIPPER_SLIP_DETECTED",
                    "SimPlugin",
                    new_state=SampleState.SUSPECT,
                    details={"phase": pname, "slip_dist_m": round(slip_dist, 4), "tl": round(tl, 3), "tr": round(tr, 3)},
                )
                if v_pos[2] >= WORKBENCH_Z - 0.02 and self.slip_retry_count < 1:
                    self.slip_retry_count += 1
                    self.safety_message = f"Slip detected in {pname}; controlled regrasp attempt {self.slip_retry_count}"
                    sx, sy, sz = STATIONS[self.dest_station]
                    place_xyz = np.array([sx + 0.04, sy - 0.02, sz + 0.045])
                    hover_z = max(float(v_pos[2]) + 0.16, 0.97)
                    self.phases = [
                        ("OPEN_GRIPPER", "grip", False, 60),
                        ("HOVER_SOURCE", "move", np.array([v_pos[0], v_pos[1], hover_z]), 320),
                        ("DESCEND_SOURCE", "move", np.array([v_pos[0], v_pos[1], v_pos[2] + 0.002]), 260),
                        ("GRASP_SOURCE", "grip", True, 160),
                        ("LOW_LIFT_TEST", "move", np.array([v_pos[0], v_pos[1], float(v_pos[2]) + 0.045]), 200),
                        ("LIFT_SOURCE", "move", np.array([v_pos[0], v_pos[1], hover_z]), 320),
                        ("TRANSPORT_DEST", "move", np.array([place_xyz[0], place_xyz[1], hover_z]), 750),
                        ("LOWER_DEST", "move", place_xyz, 360),
                        ("RELEASE_DEST", "grip", False, 90),
                        ("RETREAT_DEST", "move", np.array([place_xyz[0], place_xyz[1], hover_z]), 280),
                    ]
                    self.phase_step = 0
                    self.q_start = None
                    self.q_goal = None
                    self.grasp_rel_local = None
                    return
                else:
                    self.transfer_active = False
                    self.control_mode = "IDLE"
                    self.transfer_phase = "QUARANTINED"
                    self.last_status = "QUARANTINED"
                    self.safety_message = "Slip recovery exhausted/unsafe; sample quarantined"
                    self.ledger.record_operation(
                        self.last_run_id,
                        self.source_id,
                        "SAMPLE_QUARANTINED",
                        "SafetySupervisor",
                        new_location="quarantine",
                        new_state=SampleState.INVALID,
                        contaminated=True,
                        details={"reason": "slip_unrecoverable"},
                    )
                    return

        if self.phase_step >= pdur:
            tl, tr = self.controller.get_touch_forces()
            v_pos = self.controller.get_body_position(self.source_id.lower())
            ee_pos = self.controller.get_ee_position()
            ee_rot = data.site_xmat[self.controller.ee_site_id].reshape(3, 3)
            g_open = self.controller.get_gripper_opening()
            if pname == "GRASP_SOURCE":
                if tl > 0.25 and tr > 0.25 and 0.022 <= g_open <= 0.038:
                    self.grasp_rel_local = ee_rot.T @ (v_pos - ee_pos)
                    self.grasp_verified = True
                else:
                    self.grasp_verified = False
            elif pname == "LOW_LIFT_TEST":
                self.grasp_verified = bool(self.grasp_verified and tl > 0.20 and tr > 0.20 and v_pos[2] > WORKBENCH_Z + 0.06)
            elif pname == "LIFT_SOURCE":
                self.grasp_verified = bool(self.grasp_verified and tl > 0.20 and tr > 0.20 and v_pos[2] > WORKBENCH_Z + 0.12)
            elif pname == "LOWER_DEST":
                sx, sy, _ = STATIONS[self.dest_station]
                dist_xy = float(np.hypot(v_pos[0] - sx, v_pos[1] - sy))
                self.transfer_verified = dist_xy < 0.12
            elif pname == "RETREAT_DEST":
                self.release_verified = bool(g_open > 0.04 and v_pos[2] > WORKBENCH_Z)

            self.phases.pop(0)
            self.phase_step = 0
            self.q_start = None
            self.q_goal = None

            if not self.phases:
                self.transfer_active = False
                self.control_mode = "IDLE"
                self.transfer_phase = "COMPLETED"
                self.safety_message = "OK"
                all_ok = self.grasp_verified and self.transfer_verified and self.release_verified
                self.last_status = "VERIFIED" if all_ok else "FAILED"
                final_state = SampleState.VERIFIED if all_ok else SampleState.SUSPECT
                self.ledger.record_operation(
                    self.last_run_id,
                    self.source_id,
                    "PICK_AND_PLACE",
                    "RobotController",
                    new_location=self.dest_station,
                    details={
                        "grasp_verified": self.grasp_verified,
                        "transfer_verified": self.transfer_verified,
                        "release_verified": self.release_verified,
                        "peak_force_n": round(self.peak_force, 3),
                    },
                )
                self.ledger.record_operation(
                    self.last_run_id,
                    self.source_id,
                    "INDEPENDENT_VERIFICATION",
                    "IndependentVerifier",
                    new_state=final_state,
                    process_completed=all_ok,
                    details={"experiment_valid": all_ok, "final_pos": v_pos.tolist()},
                )
                ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
                RESULT_FILE.write_text(
                    json.dumps(
                        {
                            "run_id": self.last_run_id,
                            "source_id": self.source_id,
                            "dest_station": self.dest_station,
                            "sim_time": float(data.time),
                            "grasp_verified": self.grasp_verified,
                            "transfer_verified": self.transfer_verified,
                            "release_verified": self.release_verified,
                            "peak_contact_force_n": round(self.peak_force, 3),
                            "final_vial_pos": v_pos.tolist(),
                            "final_sample_state": final_state.value,
                            "samples": self.ledger.get_samples(self.last_run_id),
                            "audit_trail": self.ledger.get_audit_trail(self.last_run_id, self.source_id),
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )

    @messages.handler
    def on_post_step(self, event: messages.PostStepEvent) -> None:
        model, data = event.model, event.data
        if self.controller is None:
            self._ensure_helpers(model, data)
        ee = self.controller.get_ee_position()
        q = self.controller.get_joint_positions()
        fl_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, GRIPPER_JOINTS[0])
        fr_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, GRIPPER_JOINTS[1])
        fl = float(data.qpos[model.jnt_qposadr[fl_id]])
        fr = float(data.qpos[model.jnt_qposadr[fr_id]])
        max_f = self.controller.get_max_contact_force()
        if self.transfer_active and max_f > self.peak_force:
            self.peak_force = max_f
        self.handle.send_to_viewer(
            user_messages.LabTelemetry(
                sim_time=float(data.time),
                ee_x=float(ee[0]),
                ee_y=float(ee[1]),
                ee_z=float(ee[2]),
                max_contact_force=max_f,
                active_fault=self.fault_code,
                transfer_phase=self.transfer_phase,
                last_run_id=self.last_run_id,
                last_status=self.last_status,
                control_mode=self.control_mode,
                safety_message=self.safety_message,
                j1_pan=float(q[0]),
                j2_lift=float(q[1]),
                j3_elbow=float(q[2]),
                j4_wrist_pitch=float(q[3]),
                j5_wrist_roll=float(q[4]),
                j_finger_left=fl,
                j_finger_right=fr,
                gripper_opening=self.controller.get_gripper_opening(),
            )
        )
