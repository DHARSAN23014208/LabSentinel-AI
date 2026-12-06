"""Synchronized multimodal observation recorder."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional
import mujoco
import numpy as np

from labsentinel.config import CONTAINER_SPECS
from labsentinel.perception.vision import VisionAnalysis, analyze_overhead_frame
from labsentinel.sim.process_engine import InstrumentReadings, ProcessStateEngine
from labsentinel.sim.robot_control import RobotController


@dataclass
class MultimodalObservation:
    step_idx: int
    timestamp: float
    joint_pos: List[float]
    joint_vel: List[float]
    ee_pos: List[float]
    gripper_opening: float
    touch_left: float
    touch_right: float
    max_contact_force: float
    container_positions: Dict[str, List[float]]
    vision_occluded: bool
    vision_occlusion_score: float
    vision_detections: Dict[str, List[float]]  # color -> [wx, wy, conf]
    instrument_readings: Dict[str, Any]
    process_states: Dict[str, Dict[str, Any]]
    camera_sensor_disagreement_m: float = 0.0

    def to_feature_vector(self) -> np.ndarray:
        """Fixed-length numeric feature vector for ML anomaly detectors."""
        vial1_pos = self.container_positions.get("VIAL_01", [0.0, 0.0, 0.0])
        tube1_pos = self.container_positions.get("TUBE_01", [0.0, 0.0, 0.0])
        inst = self.instrument_readings
        return np.array(
            self.joint_pos
            + self.joint_vel
            + self.ee_pos
            + [
                self.gripper_opening,
                self.touch_left,
                self.touch_right,
                self.max_contact_force,
                float(self.vision_occluded),
                self.vision_occlusion_score,
                float(len(self.vision_detections)),
                self.camera_sensor_disagreement_m,
                float(inst.get("dispenser_flow_ul_s", 0.0)),
                float(inst.get("spectrometer_au", 0.0)),
                float(inst.get("balance_mass_g", 0.0)),
                float(inst.get("mixer_rpm", 0.0)),
                vial1_pos[2],
                tube1_pos[2],
            ],
            dtype=np.float32,
        )


class MultimodalObserver:
    """Captures synchronized physics, vision, and process observations."""

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        controller: RobotController,
        process_engine: ProcessStateEngine,
        enable_renderer: bool = True,
        render_size: tuple[int, int] = (240, 320),
    ) -> None:
        self.model = model
        self.data = data
        self.controller = controller
        self.process_engine = process_engine
        self.enable_renderer = enable_renderer
        self.render_h, self.render_w = render_size
        self.renderer: Optional[mujoco.Renderer] = None
        if enable_renderer:
            try:
                self.renderer = mujoco.Renderer(model, height=self.render_h, width=self.render_w)
            except Exception:
                self.renderer = None
        self.force_camera_occluded = False
        self.vision_noise_xy = np.zeros(2, dtype=float)
        self.last_rgb_overhead: Optional[np.ndarray] = None
        self.history: List[MultimodalObservation] = []

    def render_camera(self, camera_name: str = "cam_overhead") -> Optional[np.ndarray]:
        if self.renderer is None:
            return None
        self.renderer.update_scene(self.data, camera=camera_name)
        rgb = self.renderer.render()
        if camera_name == "cam_overhead" and self.force_camera_occluded:
            rgb = (rgb * 0.03).astype(np.uint8)
        return rgb

    def observe(self, step_idx: int, active_sample_id: str = "TUBE_01", capture_vision: bool = True) -> MultimodalObservation:
        t = float(self.data.time)
        qpos = self.controller.get_joint_positions().tolist()
        qvel = self.controller.get_joint_velocities().tolist()
        ee = self.controller.get_ee_position().tolist()
        g_open = self.controller.get_gripper_opening()
        tl, tr = self.controller.get_touch_forces()
        max_f = self.controller.get_max_contact_force()

        cpos: Dict[str, List[float]] = {}
        for cid, cspec in CONTAINER_SPECS.items():
            cpos[cid] = self.controller.get_body_position(cspec["body"]).tolist()

        vision_occluded = self.force_camera_occluded
        occlusion_score = 1.0 if self.force_camera_occluded else 0.0
        v_dets: Dict[str, List[float]] = {}
        if capture_vision and self.renderer is not None:
            rgb = self.render_camera("cam_overhead")
            self.last_rgb_overhead = rgb
            if rgb is not None:
                va = analyze_overhead_frame(rgb)
                vision_occluded = va.occluded
                occlusion_score = va.occlusion_score
                for d in va.detections:
                    v_dets[d.color] = [
                        d.estimated_world_xy[0] + float(self.vision_noise_xy[0]),
                        d.estimated_world_xy[1] + float(self.vision_noise_xy[1]),
                        d.confidence,
                    ]

        # Compare VIAL_01 visual localization vs physics/sensor position if detected
        disagreement = 0.0
        if "red" in v_dets and "VIAL_01" in cpos:
            vx, vy, _ = v_dets["red"]
            px, py, _ = cpos["VIAL_01"]
            disagreement = float(np.hypot(vx - px, vy - py))

        inst = self.process_engine.read_instruments(t, active_sample_id=active_sample_id)
        pstates = {
            sid: {
                "current_volume_ul": c.current_volume_ul,
                "mixed_fraction": c.mixed_fraction,
                "contaminated": c.contaminated,
                "dropped": c.dropped,
                "station": c.station,
            }
            for sid, c in self.process_engine.containers.items()
        }

        obs = MultimodalObservation(
            step_idx=step_idx,
            timestamp=t,
            joint_pos=qpos,
            joint_vel=qvel,
            ee_pos=ee,
            gripper_opening=g_open,
            touch_left=tl,
            touch_right=tr,
            max_contact_force=max_f,
            container_positions=cpos,
            vision_occluded=vision_occluded,
            vision_occlusion_score=occlusion_score,
            vision_detections=v_dets,
            instrument_readings=asdict(inst),
            process_states=pstates,
            camera_sensor_disagreement_m=disagreement,
        )
        self.history.append(obs)
        return obs
