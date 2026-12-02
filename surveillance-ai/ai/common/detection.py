"""One detected thing, and the box maths every module shares.

Every module in ai/ returns a list of these, whatever model produced them. The tracker, the
search index and the dashboard only ever see this type, so a module can be retrained, swapped
for a different architecture or removed entirely without anything downstream noticing.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence


@dataclass
class Detection:
    """One object on one frame, in original-frame pixels."""

    label: str                              # "person", "helmet", "fire", ...
    confidence: float
    bbox: List[int]                         # x1, y1, x2, y2
    module: str = ""                        # which ai/ module produced it
    model_version: str = ""                 # which weights, for the audit trail
    track_id: Optional[int] = None          # filled in by the tracker
    attrs: Dict[str, Any] = field(default_factory=dict)   # colour, state, anything extra
    meta: Dict[str, Any] = field(default_factory=dict)    # debug numbers

    @property
    def area(self) -> int:
        x1, y1, x2, y2 = self.bbox
        return max(0, x2 - x1) * max(0, y2 - y1)

    @property
    def centre(self):
        x1, y1, x2, y2 = self.bbox
        return (x1 + x2) / 2.0, (y1 + y2) / 2.0

    @property
    def foot(self):
        """Bottom centre: where a person actually stands. Zone checks use this, not the centre,
        because somebody leaning over a fence still stands outside it."""
        x1, _, x2, y2 = self.bbox
        return (x1 + x2) / 2.0, float(y2)

    def contains(self, point) -> bool:
        x, y = point
        return self.bbox[0] <= x <= self.bbox[2] and self.bbox[1] <= y <= self.bbox[3]

    def as_dict(self) -> Dict[str, Any]:
        return {"label": self.label, "confidence": round(float(self.confidence), 3),
                "bbox": [int(v) for v in self.bbox], "module": self.module,
                "model_version": self.model_version, "track_id": self.track_id,
                "attrs": self.attrs, "meta": self.meta}


def iou(a: Sequence[int], b: Sequence[int]) -> float:
    """Overlap of two boxes: 0 when they do not touch, 1 when identical."""
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    overlap = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    union = area_a + area_b - overlap
    return overlap / union if union > 0 else 0.0


def contained_fraction(inner: Sequence[int], outer: Sequence[int]) -> float:
    """How much of `inner` sits inside `outer`, 0..1.

    This is what PPE uses: a helmet box is tiny next to a person box, so their IoU is near zero
    even when the helmet is clearly on that person's head. "Is the helmet inside the person?"
    is the question that actually matters, and IoU answers a different one.
    """
    x1, y1 = max(inner[0], outer[0]), max(inner[1], outer[1])
    x2, y2 = min(inner[2], outer[2]), min(inner[3], outer[3])
    overlap = max(0, x2 - x1) * max(0, y2 - y1)
    area = max(0, inner[2] - inner[0]) * max(0, inner[3] - inner[1])
    return overlap / area if area > 0 else 0.0


def non_max_suppression(detections: List[Detection], threshold: float = 0.45) -> List[Detection]:
    """Keep the strongest box of each cluster of overlapping boxes of the same label."""
    ordered = sorted(detections, key=lambda d: d.confidence, reverse=True)
    kept: List[Detection] = []
    while ordered:
        best = ordered.pop(0)
        kept.append(best)
        ordered = [d for d in ordered if d.label != best.label or iou(best.bbox, d.bbox) < threshold]
    return kept


def region(bbox: Sequence[int], x1f: float, y1f: float, x2f: float, y2f: float) -> List[int]:
    """A sub-box given as fractions of a box: `region(person, 0, 0, 1, 0.25)` is the head."""
    x1, y1, x2, y2 = bbox
    w, h = x2 - x1, y2 - y1
    return [int(x1 + x1f * w), int(y1 + y1f * h), int(x1 + x2f * w), int(y1 + y2f * h)]
