"""One detected region, and the box maths both detectors need."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Sequence


@dataclass
class Detection:
    """A fire or smoke region on one frame, in original-image pixels."""

    label: str                       # "fire" or "smoke"
    confidence: float
    bbox: List[int]                  # x1, y1, x2, y2
    meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def area(self) -> int:
        x1, y1, x2, y2 = self.bbox
        return max(0, x2 - x1) * max(0, y2 - y1)

    @property
    def centre(self):
        x1, y1, x2, y2 = self.bbox
        return (x1 + x2) / 2.0, (y1 + y2) / 2.0

    def as_dict(self) -> Dict[str, Any]:
        return {"label": self.label, "confidence": round(float(self.confidence), 3),
                "bbox": [int(v) for v in self.bbox], "meta": self.meta}


def iou(a: Sequence[int], b: Sequence[int]) -> float:
    """Overlap of two boxes, 0 when they do not touch and 1 when identical."""
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    overlap = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    union = area_a + area_b - overlap
    return overlap / union if union > 0 else 0.0


def non_max_suppression(detections: List[Detection], threshold: float = 0.45) -> List[Detection]:
    """Keep the strongest box of each cluster of overlapping boxes."""
    ordered = sorted(detections, key=lambda d: d.confidence, reverse=True)
    kept: List[Detection] = []
    while ordered:
        best = ordered.pop(0)
        kept.append(best)
        ordered = [d for d in ordered
                   if d.label != best.label or iou(best.bbox, d.bbox) < threshold]
    return kept
