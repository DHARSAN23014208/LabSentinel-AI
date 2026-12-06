"""Hybrid anomaly detectors: Rule-based, Isolation Forest, and PyTorch Autoencoder."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn

from labsentinel.config import SAFETY_LIMITS, WORKBENCH_Z
from labsentinel.perception.observer import MultimodalObservation


@dataclass
class RuleHit:
    rule_id: str
    signal: str
    observed_value: float | str
    threshold: float | str
    severity_score: float  # 0..1
    candidate_faults: List[str]


class RuleBasedDetector:
    """Deterministic physical, perceptual, and instrument rule checks."""

    def evaluate(
        self,
        obs: MultimodalObservation,
        expected_station_xy: Optional[Tuple[float, float]] = None,
        duplicate_flag: bool = False,
        recovery_failed_flag: bool = False,
        motion_failed_flag: bool = False,
    ) -> List[RuleHit]:
        hits: List[RuleHit] = []
        inst = obs.instrument_readings

        if obs.vision_occluded or obs.vision_occlusion_score > 0.65:
            hits.append(RuleHit("R_CAM_OCCLUSION", "vision_occlusion_score", round(obs.vision_occlusion_score, 3), 0.65, 0.92, ["F01"]))

        if obs.camera_sensor_disagreement_m > 0.040:
            hits.append(RuleHit("R_CAM_SENSOR_DISAGREE", "camera_sensor_disagreement_m", round(obs.camera_sensor_disagreement_m, 4), 0.040, min(1.0, obs.camera_sensor_disagreement_m / 0.08), ["F16", "F03", "F02", "F08"]))

        if obs.max_contact_force > 22.0:
            hits.append(RuleHit("R_HIGH_CONTACT_FORCE", "max_contact_force", round(obs.max_contact_force, 2), 22.0, min(1.0, obs.max_contact_force / 55.0), ["F09", "F07"]))

        if expected_station_xy is not None and "VIAL_01" in obs.container_positions:
            vx, vy, _ = obs.container_positions["VIAL_01"]
            dist_dest = float(np.hypot(vx - expected_station_xy[0], vy - expected_station_xy[1]))
            if dist_dest > 0.14:
                hits.append(RuleHit("R_WRONG_DESTINATION", "vial_01_dest_error_m", round(dist_dest, 3), 0.14, 0.90, ["F13"]))

        if motion_failed_flag:
            hits.append(RuleHit("R_MOTION_CONTROL_FAIL", "motion_failed_flag", 1.0, 0.0, 0.86, ["F07", "F08", "F09"]))

        # Grasp check: gripper closed (< 0.035m) but no touch force
        if obs.gripper_opening < 0.035 and (obs.touch_left + obs.touch_right) < 0.05:
            hits.append(RuleHit("R_EMPTY_GRASP", "touch_force_sum", round(obs.touch_left + obs.touch_right, 3), 0.05, 0.80, ["F04", "F05"]))

        # Drop check: container below workbench or marked dropped in process
        for sid, pstate in obs.process_states.items():
            if pstate.get("dropped"):
                hits.append(RuleHit("R_SAMPLE_DROPPED", f"{sid}.dropped", 1.0, 0.0, 0.98, ["F06", "F17"]))
                break

        for sid, xyz in obs.container_positions.items():
            if xyz[2] < WORKBENCH_Z - 0.05:
                hits.append(RuleHit("R_CONTAINER_FALL", f"{sid}.z", round(xyz[2], 3), WORKBENCH_Z - 0.05, 0.98, ["F06"]))
                break

        if inst.get("dispenser_status") == "COMM_TIMEOUT" or inst.get("spectrometer_status") == "COMM_TIMEOUT":
            hits.append(RuleHit("R_INST_COMM_FAIL", "instrument_status", "COMM_TIMEOUT", "OK", 0.95, ["F12"]))
        elif inst.get("dispenser_status") == "UNDER_DELIVERY":
            hits.append(RuleHit("R_DISP_UNDER", "dispenser_flow_ul_s", round(float(inst.get("dispenser_flow_ul_s", 0.0)), 2), 85.0, 0.85, ["F10"]))

        if inst.get("spectrometer_status") == "DRIFT":
            hits.append(RuleHit("R_SPEC_DRIFT", "spectrometer_au", round(float(inst.get("spectrometer_au", 0.0)), 3), 0.12, 0.80, ["F11"]))

        if 0.0 < float(inst.get("mixer_rpm", 0.0)) < 350.0:
            hits.append(RuleHit("R_MIX_INCOMPLETE", "mixer_rpm", round(float(inst.get("mixer_rpm", 0.0)), 1), 350.0, 0.78, ["F14"]))

        if duplicate_flag:
            hits.append(RuleHit("R_DUPLICATE_TASK", "duplicate_op_flag", 1.0, 0.0, 0.88, ["F15"]))

        if recovery_failed_flag:
            hits.append(RuleHit("R_RECOVERY_FAILED", "recovery_failed", 1.0, 0.0, 0.96, ["F18"]))

        return hits


class IsolationForestDetector:
    """Unsupervised Isolation Forest trained on nominal observation vectors."""

    def __init__(self, contamination: float = 0.03, random_state: int = 42) -> None:
        self.scaler = StandardScaler()
        self.model = IsolationForest(contamination=contamination, random_state=random_state, n_estimators=120)
        self.fitted = False

    def fit(self, X_nominal: np.ndarray) -> None:
        Xs = self.scaler.fit_transform(X_nominal)
        self.model.fit(Xs)
        self.fitted = True

    def score(self, x: np.ndarray) -> Tuple[float, bool]:
        """Return (anomaly_score in [0, 1], is_anomaly)."""
        if not self.fitted:
            return 0.0, False
        Xs = self.scaler.transform(x.reshape(1, -1))
        raw = float(-self.model.score_samples(Xs)[0])  # higher = more anomalous
        norm_score = float(np.clip((raw - 0.42) / 0.35, 0.0, 1.0))
        is_anom = bool(self.model.predict(Xs)[0] == -1)
        return norm_score, is_anom


class _MLPAutoencoder(nn.Module):
    def __init__(self, in_dim: int) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, 24),
            nn.ReLU(),
            nn.Linear(24, 10),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(10, 24),
            nn.ReLU(),
            nn.Linear(24, in_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


class AutoencoderDetector:
    """CPU-compatible PyTorch Autoencoder for multimodal reconstruction anomaly scoring."""

    def __init__(self, in_dim: int = 27, lr: float = 2e-3, seed: int = 42) -> None:
        torch.manual_seed(seed)
        self.in_dim = in_dim
        self.net = _MLPAutoencoder(in_dim)
        self.lr = lr
        self.mean = np.zeros(in_dim, dtype=np.float32)
        self.std = np.ones(in_dim, dtype=np.float32)
        self.threshold = 0.35
        self.fitted = False

    def fit(self, X_nominal: np.ndarray, epochs: int = 25) -> None:
        self.mean = X_nominal.mean(axis=0).astype(np.float32)
        self.std = np.maximum(X_nominal.std(axis=0), 1e-3).astype(np.float32)
        Xn = ((X_nominal - self.mean) / self.std).astype(np.float32)
        tensor_x = torch.from_numpy(Xn)

        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        loss_fn = nn.MSELoss()
        self.net.train()
        for _ in range(epochs):
            opt.zero_grad()
            recon = self.net(tensor_x)
            loss = loss_fn(recon, tensor_x)
            loss.backward()
            opt.step()

        self.net.eval()
        with torch.no_grad():
            errs = torch.mean((self.net(tensor_x) - tensor_x) ** 2, dim=1).numpy()
        self.threshold = float(np.percentile(errs, 97) * 1.4 + 0.05)
        self.fitted = True

    def score(self, x: np.ndarray) -> Tuple[float, bool]:
        if not self.fitted:
            return 0.0, False
        xn = ((x.astype(np.float32) - self.mean) / self.std).reshape(1, -1)
        self.net.eval()
        with torch.no_grad():
            tx = torch.from_numpy(xn)
            err = float(torch.mean((self.net(tx) - tx) ** 2).item())
        norm_score = float(np.clip(err / max(self.threshold * 2.0, 1e-4), 0.0, 1.0))
        return norm_score, err > self.threshold
