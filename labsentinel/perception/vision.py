"""OpenCV-based container detection, localization, and camera occlusion checking."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np

# HSV bounds for container colors in RGB-converted-to-HSV (0..179, 0..255, 0..255)
COLOR_HSV_RANGES: Dict[str, List[Tuple[Tuple[int, int, int], Tuple[int, int, int]]]] = {
    "red": [((0, 90, 60), (10, 255, 255)), ((165, 90, 60), (179, 255, 255))],
    "blue": [((100, 90, 60), (130, 255, 255))],
    "green": [((45, 70, 50), (85, 255, 255))],
    "amber": [((12, 100, 80), (30, 255, 255))],
    "cyan": [((86, 80, 70), (102, 255, 255))],
}


@dataclass
class DetectedContainer:
    color: str
    pixel_xy: Tuple[float, float]
    area_px: float
    estimated_world_xy: Tuple[float, float]
    confidence: float


@dataclass
class VisionAnalysis:
    occluded: bool
    occlusion_score: float  # 0.0 (clear) to 1.0 (fully occluded)
    mean_brightness: float
    edge_density: float
    detections: List[DetectedContainer]


def analyze_overhead_frame(rgb_image: np.ndarray, cam_pos_z: float = 1.85, workbench_z: float = 0.78) -> VisionAnalysis:
    """Detect camera occlusion and localize colored containers on the workbench."""
    if rgb_image is None or rgb_image.size == 0:
        return VisionAnalysis(True, 1.0, 0.0, 0.0, [])

    gray = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)
    mean_b = float(np.mean(gray) / 255.0)
    edges = cv2.Canny(gray, 40, 120)
    edge_density = float(np.mean(edges > 0))

    # Occlusion: very dark or near-zero edge density
    occluded = mean_b < 0.08 or edge_density < 0.002
    occlusion_score = float(np.clip(1.0 - min(mean_b / 0.15, 1.0) * 0.6 - min(edge_density / 0.01, 1.0) * 0.4, 0.0, 1.0))

    hsv = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2HSV)
    h, w = rgb_image.shape[:2]
    # Approximate pinhole projection for cam_overhead at (0, 0.05, 1.85), fovy=52 deg
    dz = cam_pos_z - workbench_z
    fov_y_rad = np.deg2rad(52.0)
    world_h = 2.0 * dz * np.tan(fov_y_rad / 2.0)
    world_w = world_h * (w / h)

    detections: List[DetectedContainer] = []
    if not occluded:
        for cname, ranges in COLOR_HSV_RANGES.items():
            mask = np.zeros((h, w), dtype=np.uint8)
            for lo, hi in ranges:
                mask = cv2.bitwise_or(mask, cv2.inRange(hsv, np.array(lo), np.array(hi)))
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                continue
            largest = max(contours, key=cv2.contourArea)
            area = float(cv2.contourArea(largest))
            if area < 18.0:
                continue
            m = cv2.moments(largest)
            if m["m00"] <= 0:
                continue
            cx = float(m["m10"] / m["m00"])
            cy = float(m["m01"] / m["m00"])
            # Map image (cx, cy) to world (x, y) around (0, 0.05)
            wx = ((cx - w / 2.0) / w) * world_w
            wy = 0.05 - ((cy - h / 2.0) / h) * world_h
            conf = float(np.clip(area / 350.0, 0.45, 0.99))
            detections.append(
                DetectedContainer(
                    color=cname,
                    pixel_xy=(cx, cy),
                    area_px=area,
                    estimated_world_xy=(float(wx), float(wy)),
                    confidence=conf,
                )
            )

    return VisionAnalysis(
        occluded=occluded,
        occlusion_score=occlusion_score,
        mean_brightness=mean_b,
        edge_density=edge_density,
        detections=detections,
    )
