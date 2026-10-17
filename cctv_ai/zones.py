"""Zone polygons drawn on a camera view: the areas the zone-based features watch.

A zone has a kind, and the kind decides which feature looks at it:

    restricted  -> features/f03_restricted_area.py
    danger      -> features/f11_industrial_safety.py
    loiter      -> features/f04_loitering.py
    crowd       -> features/f10_crowd_detection.py
    material    -> features/f14_material_movement.py

Polygons are stored in normalised 0..1 coordinates, so the same cameras.json works whether
frames arrive at 1920 px or are shrunk to 640 px. Draw them with `py draw_zones.py`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

import cv2
import numpy as np

ZONE_KINDS = ("restricted", "danger", "loiter", "crowd", "material")

# BGR colours used when drawing zones
ZONE_COLORS = {
    "restricted": (0, 0, 255),
    "danger": (0, 128, 255),
    "loiter": (0, 220, 220),
    "crowd": (255, 200, 0),
    "material": (180, 255, 120),
}


@dataclass
class Zone:
    name: str
    kind: str
    polygon: List[List[float]]  # normalised [[x, y], ...], 0..1

    def __post_init__(self):
        if self.kind not in ZONE_KINDS:
            raise ValueError(f"zone '{self.name}': kind must be one of {ZONE_KINDS}, got '{self.kind}'")
        if len(self.polygon) < 3:
            raise ValueError(f"zone '{self.name}': a polygon needs at least 3 points")
        for x, y in self.polygon:
            if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
                raise ValueError(f"zone '{self.name}': polygon points must be normalised 0..1, got ({x}, {y})")

    def pixels(self, frame_w: int, frame_h: int) -> np.ndarray:
        pts = [[int(round(x * frame_w)), int(round(y * frame_h))] for x, y in self.polygon]
        return np.array(pts, dtype=np.int32).reshape(-1, 1, 2)

    def contains(self, x: float, y: float, frame_w: int, frame_h: int) -> bool:
        pts = np.array([[px * frame_w, py * frame_h] for px, py in self.polygon], dtype=np.float32)
        return cv2.pointPolygonTest(pts, (float(x), float(y)), False) >= 0

    @classmethod
    def from_dict(cls, d: dict) -> "Zone":
        return cls(
            name=str(d["name"]),
            kind=str(d.get("kind", "restricted")),
            polygon=[[float(x), float(y)] for x, y in d["polygon"]],
        )

    def as_dict(self) -> dict:
        return {"name": self.name, "kind": self.kind, "polygon": self.polygon}
