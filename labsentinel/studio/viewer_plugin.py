"""Viewer-side Dear ImGui Studio plugin for LabSentinel AI Digital Twin & Manual Control."""

from __future__ import annotations

import messages as user_messages
from mujoco.studio import messages
from mujoco.studio import plugin
from mujoco.studio.app import plugins as app_plugins

imgui = app_plugins.imgui


class ViewerPlugin(plugin.ViewerPlugin):
    """LabSentinel AI 3D Digital Twin & Safety-Gated Manual Robot Control Panel."""

    seed: int = 42
    position_jitter_m: float = 0.005
    fault_code: str = "NONE"

    # Manual joint & gripper slider state
    manual_enabled: bool = False
    j1_pan: float = 0.0
    j2_lift: float = 0.45
    j3_elbow: float = 0.95
    j4_wrist_pitch: float = 1.74
    j5_wrist_roll: float = 0.0
    j_finger_left: float = 0.0
    j_finger_right: float = 0.0

    telemetry: user_messages.LabTelemetry = user_messages.LabTelemetry()
    window_open: bool = True

    @messages.handler
    def on_telemetry(self, snapshot: user_messages.LabTelemetry) -> None:
        self.telemetry = snapshot

    def _send_config(self) -> None:
        self.viewer.send_to_sim(
            user_messages.LabConfig(
                seed=self.seed,
                position_jitter_m=self.position_jitter_m,
                fault_code=self.fault_code,
            )
        )

    def _send_manual(self) -> None:
        self.viewer.send_to_sim(
            user_messages.ManualJointCommand(
                manual_enabled=self.manual_enabled,
                j1_pan=self.j1_pan,
                j2_lift=self.j2_lift,
                j3_elbow=self.j3_elbow,
                j4_wrist_pitch=self.j4_wrist_pitch,
                j5_wrist_roll=self.j5_wrist_roll,
                j_finger_left=self.j_finger_left,
                j_finger_right=self.j_finger_right,
            )
        )

    @messages.handler
    def on_build_gui(self, event: messages.BuildGuiEvent) -> None:
        del event
        if not self.window_open:
            return
        expanded, self.window_open = imgui.Begin(
            "LabSentinel Digital Twin & Manual Control###LabSentinelWindow", self.window_open
        )
        try:
            if not expanded:
                return
            t = self.telemetry
            imgui.TextUnformatted("Evidence-Grounded Autonomous Chemical Lab")
            imgui.TextUnformatted(f"Mode: {t.control_mode} | Safety: {t.safety_message}")
            imgui.Separator()

            # Safety & Emergency Controls
            if imgui.Button("EMERGENCY STOP"):
                self.manual_enabled = False
                self.viewer.send_to_sim(user_messages.EmergencyStopEvent())
            imgui.SameLine()
            if imgui.Button("Reset to Safe Position"):
                self.manual_enabled = True
                self.j1_pan, self.j2_lift, self.j3_elbow, self.j4_wrist_pitch, self.j5_wrist_roll = 0.0, 0.45, 0.95, 1.74, 0.0
                self.j_finger_left, self.j_finger_right = 0.0, 0.0
                self.viewer.send_to_sim(user_messages.ResetSafePoseEvent())

            imgui.Separator()
            # Manual Joint Control
            m_changed, self.manual_enabled = imgui.Checkbox("Enable Manual Joint Control", self.manual_enabled)
            if m_changed:
                if self.manual_enabled:
                    self.j1_pan, self.j2_lift, self.j3_elbow, self.j4_wrist_pitch, self.j5_wrist_roll = (
                        t.j1_pan, t.j2_lift, t.j3_elbow, t.j4_wrist_pitch, t.j5_wrist_roll
                    )
                    self.j_finger_left, self.j_finger_right = t.j_finger_left, t.j_finger_right
                self._send_manual()

            c1, self.j1_pan = imgui.SliderFloat(f"j1_pan (actual {t.j1_pan:.2f})", self.j1_pan, -3.14159, 3.14159)
            c2, self.j2_lift = imgui.SliderFloat(f"j2_lift (actual {t.j2_lift:.2f})", self.j2_lift, -2.2, 2.2)
            c3, self.j3_elbow = imgui.SliderFloat(f"j3_elbow (actual {t.j3_elbow:.2f})", self.j3_elbow, -2.5, 2.5)
            c4, self.j4_wrist_pitch = imgui.SliderFloat(f"j4_wrist_pitch (actual {t.j4_wrist_pitch:.2f})", self.j4_wrist_pitch, -2.6, 2.6)
            c5, self.j5_wrist_roll = imgui.SliderFloat(f"j5_wrist_roll (actual {t.j5_wrist_roll:.2f})", self.j5_wrist_roll, -3.14159, 3.14159)
            c6, self.j_finger_left = imgui.SliderFloat(f"j_finger_left (actual {t.j_finger_left:.3f})", self.j_finger_left, 0.0, 0.025)
            c7, self.j_finger_right = imgui.SliderFloat(f"j_finger_right (actual {t.j_finger_right:.3f})", self.j_finger_right, 0.0, 0.025)

            if imgui.Button("Open Gripper"):
                self.manual_enabled = True
                self.j_finger_left = 0.0
                self.j_finger_right = 0.0
                self._send_manual()
            imgui.SameLine()
            if imgui.Button("Close Gripper"):
                self.manual_enabled = True
                self.j_finger_left = 0.018
                self.j_finger_right = 0.018
                self._send_manual()

            if self.manual_enabled and (c1 or c2 or c3 or c4 or c5 or c6 or c7):
                self._send_manual()

            imgui.Separator()
            # Autonomous Workflow & Scene Controls
            if imgui.Button("Run Sample Transfer (VIAL_01 -> dispensing)"):
                self.viewer.send_to_sim(user_messages.StartTransferEvent())
            imgui.SameLine()
            if imgui.Button("Reset Lab"):
                self.manual_enabled = False
                self.viewer.send_to_sim(user_messages.ResetLabEvent())

            s_changed, seed = imgui.InputInt("Seed", self.seed)
            if s_changed:
                self.seed = max(0, seed)
                self._send_config()

            imgui.Separator()
            imgui.TextUnformatted(f"Sim Time: {t.sim_time:.2f} s")
            imgui.TextUnformatted(f"EE Pos: ({t.ee_x:.3f}, {t.ee_y:.3f}, {t.ee_z:.3f}) m")
            imgui.TextUnformatted(f"Gripper Opening: {t.gripper_opening * 1000:.1f} mm")
            imgui.TextUnformatted(f"Max Contact Force: {t.max_contact_force:.2f} N")
            imgui.TextUnformatted(f"Transfer Phase: {t.transfer_phase} | Last: {t.last_run_id or 'None'} ({t.last_status})")
        finally:
            imgui.End()
