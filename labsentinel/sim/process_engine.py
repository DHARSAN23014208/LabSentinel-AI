"""Simulated chemical process-state & analytical instrument engine.

Explicitly decoupled from MuJoCo rigid-body physics: MuJoCo simulates rigid-body
kinematics, gravity, collisions, and contact forces, while this module simulates
liquid volumes, mixing homogeneity, cross-contamination, and instrument telemetry
(balance, pH meter, spectrometer, dispenser pump).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional
import numpy as np

from labsentinel.config import CONTAINER_SPECS


@dataclass
class ContainerProcessState:
    sample_id: str
    body_name: str
    reagent: str
    initial_volume_ul: float
    current_volume_ul: float
    station: str
    mixed_fraction: float = 0.0  # 0.0 (unmixed) to 1.0 (homogeneous)
    contaminated: bool = False
    contamination_reason: Optional[str] = None
    ph: float = 7.0
    absorbance_au: float = 0.05
    dropped: bool = False
    operation_log: List[str] = field(default_factory=list)


@dataclass
class InstrumentReadings:
    timestamp: float
    dispenser_flow_ul_s: float
    dispenser_status: str  # "OK", "UNDER_DELIVERY", "COMM_TIMEOUT"
    mixer_rpm: float
    spectrometer_au: float
    spectrometer_status: str  # "OK", "DRIFT", "COMM_TIMEOUT"
    balance_mass_g: float
    ph_reading: float


class ProcessStateEngine:
    """Manages simulated chemical volumes, mixing, contamination, and instruments."""

    def __init__(self, seed: int = 42) -> None:
        self.rng = np.random.default_rng(seed)
        self.containers: Dict[str, ContainerProcessState] = {}
        self.reset(seed=seed)

    def reset(self, seed: Optional[int] = None) -> None:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.containers.clear()
        for sid, spec in CONTAINER_SPECS.items():
            ph = 1.5 if "HCl" in spec["reagent"] else (12.5 if "NaOH" in spec["reagent"] else 7.0)
            self.containers[sid] = ContainerProcessState(
                sample_id=sid,
                body_name=spec["body"],
                reagent=spec["reagent"],
                initial_volume_ul=float(spec["initial_volume_ul"]),
                current_volume_ul=float(spec["initial_volume_ul"]),
                station=spec["station"],
                mixed_fraction=1.0 if spec["initial_volume_ul"] > 0 else 0.0,
                ph=ph,
                absorbance_au=0.12 if spec["initial_volume_ul"] > 0 else 0.01,
            )
        self.dispenser_comm_ok = True
        self.spectrometer_drift_au = 0.0
        self.dispense_scale = 1.0
        self.mixer_rpm = 0.0
        self.last_dispense_target: Optional[str] = None

    def dispense(self, target_id: str, target_volume_ul: float, source_id: Optional[str] = None) -> float:
        """Simulate dispensing liquid into target_id; returns actual dispensed uL."""
        if not self.dispenser_comm_ok:
            return 0.0
        actual = float(target_volume_ul * self.dispense_scale + self.rng.normal(0.0, 0.8))
        actual = max(0.0, actual)
        if source_id and source_id in self.containers:
            src = self.containers[source_id]
            actual = min(actual, src.current_volume_ul)
            src.current_volume_ul -= actual
            src.operation_log.append(f"aspirated_{actual:.1f}uL")
        if target_id in self.containers:
            tgt = self.containers[target_id]
            tgt.current_volume_ul += actual
            tgt.mixed_fraction = max(0.0, tgt.mixed_fraction * 0.4)
            tgt.operation_log.append(f"dispensed_{actual:.1f}uL")
            self.last_dispense_target = target_id
        return actual

    def mix(self, target_id: str, duration_s: float = 2.0, target_rpm: float = 600.0) -> float:
        """Simulate orbital mixing; returns resulting mixed_fraction."""
        if target_id not in self.containers:
            return 0.0
        self.mixer_rpm = target_rpm
        tgt = self.containers[target_id]
        gain = min(1.0, (duration_s / 2.0) * (target_rpm / 600.0))
        tgt.mixed_fraction = min(1.0, tgt.mixed_fraction + gain * (1.0 - tgt.mixed_fraction + 0.35))
        tgt.operation_log.append(f"mixed_{duration_s:.1f}s@{target_rpm:.0f}rpm")
        if tgt.mixed_fraction > 0.85:
            tgt.absorbance_au = 0.48 + float(self.rng.normal(0.0, 0.01))
        return tgt.mixed_fraction

    def mark_dropped(self, sample_id: str, reason: str = "physical_drop") -> None:
        if sample_id in self.containers:
            c = self.containers[sample_id]
            c.dropped = True
            c.contaminated = True
            c.contamination_reason = reason
            c.current_volume_ul = max(0.0, c.current_volume_ul * 0.35)
            c.operation_log.append(f"dropped:{reason}")

    def mark_contaminated(self, sample_id: str, reason: str) -> None:
        if sample_id in self.containers:
            c = self.containers[sample_id]
            c.contaminated = True
            c.contamination_reason = reason
            c.operation_log.append(f"contaminated:{reason}")

    def read_instruments(self, timestamp: float, active_sample_id: str = "TUBE_01") -> InstrumentReadings:
        c = self.containers.get(active_sample_id)
        mass_g = 12.0 + (c.current_volume_ul * 0.001 if c else 0.0) + float(self.rng.normal(0.0, 0.02))
        spec_au = (c.absorbance_au if c else 0.05) + self.spectrometer_drift_au + float(self.rng.normal(0.0, 0.005))
        spec_status = "OK"
        if not self.dispenser_comm_ok:
            disp_status = "COMM_TIMEOUT"
            spec_status = "COMM_TIMEOUT"
        elif self.dispense_scale < 0.85:
            disp_status = "UNDER_DELIVERY"
        else:
            disp_status = "OK"
        if abs(self.spectrometer_drift_au) > 0.12 and spec_status == "OK":
            spec_status = "DRIFT"
        return InstrumentReadings(
            timestamp=timestamp,
            dispenser_flow_ul_s=100.0 * self.dispense_scale if self.dispenser_comm_ok else 0.0,
            dispenser_status=disp_status,
            mixer_rpm=self.mixer_rpm,
            spectrometer_au=float(spec_au),
            spectrometer_status=spec_status,
            balance_mass_g=float(mass_g),
            ph_reading=float(c.ph if c else 7.0),
        )
