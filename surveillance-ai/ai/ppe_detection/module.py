"""Feature 7 — PPE Detection: helmet, safety vest, gloves, and who is missing them.

**The design decision that matters here.** Your alert fires on *absence* — "this worker has no
helmet" — but almost every public PPE dataset labels only *presence*. Two ways to bridge that:

  A. Train the model on explicit `no-helmet` / `no-vest` classes. Needs a dataset that has
     them (few do, and they are small), and asking a detector to learn "the absence of a thing
     at a place" is a genuinely harder problem than learning the thing.

  B. **What this module does.** Detect people (person module) and PPE items separately, then
     ask a geometric question: is there a helmet box sitting inside the top third of this
     person's box? No helmet there → violation.

B wins on three counts: it works with positive-only datasets, so every PPE dataset ever
published is usable; it gives you the person's track id for free, so "worker #7 has been
without a helmet for 40 seconds" is expressible; and when it is wrong you can see why, because
the reasoning is a box overlap rather than a weight somewhere in a network.

It needs person boxes, which arrive through `context` — the orchestrator runs person_detection
first. No second person model.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

from ..common.detection import Detection, contained_fraction, region
from ..common.module import DetectionModule
from ..common.yolo_runner import YoloOnnxRunner


class PpeDetection(DetectionModule):
    key = "ppe"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        rules = self.config.extra.get("violation", {}) or {}
        self.required: List[str] = list(rules.get("require", ["helmet"]))
        self.head_region = float(rules.get("head_region", 0.30))
        self.min_overlap = float(rules.get("overlap", 0.45))
        self.confirm_frames = int(rules.get("confirm_frames", 3))
        self._streak: Dict[int, Dict[str, int]] = {}   # track id -> item -> consecutive misses

    def load(self) -> "PpeDetection":
        self._backend = YoloOnnxRunner(
            self.weights_path(), self.config.classes,
            conf=self.config.conf, nms=self.config.nms,
            input_size=self.config.input_size,
            module=self.key, model_version=self.config.model_version,
        )
        self.loaded = True
        return self

    # -- the geometric question ---------------------------------------------

    def worn_by(self, person: Detection, items: List[Detection]) -> Dict[str, Detection]:
        """Which PPE items belong to this person.

        A helmet box is tiny beside a person box, so their IoU is near zero even when the
        helmet is plainly on that person's head — IoU answers the wrong question. What matters
        is how much of the *item* sits inside the person, and for a helmet, whether it sits in
        the part of the person where a head is.
        """
        head = region(person.bbox, 0.0, 0.0, 1.0, self.head_region)
        worn: Dict[str, Detection] = {}
        for item in items:
            if item.label in ("head", "person"):
                continue
            inside_person = contained_fraction(item.bbox, person.bbox)
            if inside_person < self.min_overlap:
                continue
            if item.label in ("helmet", "goggles", "mask"):
                # head-worn items must actually be at the head, not held in a hand
                if contained_fraction(item.bbox, head) < self.min_overlap:
                    continue
            best = worn.get(item.label)
            if best is None or item.confidence > best.confidence:
                worn[item.label] = item
        return worn

    def detect(self, frame: np.ndarray, context: Optional[Dict[str, Any]] = None) -> List[Detection]:
        if not self.loaded:
            self.load()
        items = self._backend.detect(frame)
        people: List[Detection] = list((context or {}).get("person", []))
        if not people:
            return items          # no person boxes this frame: report the PPE items only

        alive = set()
        for person in people:
            worn = self.worn_by(person, items)
            missing = [item for item in self.required if item not in worn]
            key = person.track_id if person.track_id is not None else id(person)
            alive.add(key)
            streak = self._streak.setdefault(key, {})

            for item in self.required:
                streak[item] = streak.get(item, 0) + 1 if item in missing else 0

            # only a miss that has held for several frames counts: one bad frame, where the
            # worker simply turned away from the camera, is not a violation
            confirmed = [item for item in missing if streak.get(item, 0) >= self.confirm_frames]
            person.attrs["ppe_worn"] = sorted(worn)
            person.attrs["ppe_missing"] = confirmed
            person.attrs["ppe_ok"] = not confirmed
            if confirmed:
                person.attrs["ppe"] = [f"no-{item}" for item in confirmed]

            for item, box in worn.items():
                box.attrs["worn_by"] = person.track_id
        self._streak = {k: v for k, v in self._streak.items() if k in alive}
        return items

    def violations(self, people: List[Detection]) -> List[Dict[str, Any]]:
        """The alert-worthy findings, after `detect` has annotated the person boxes."""
        out = []
        for person in people:
            missing = person.attrs.get("ppe_missing") or []
            if not missing:
                continue
            out.append({
                "track_id": person.track_id,
                "missing": missing,
                "worn": person.attrs.get("ppe_worn", []),
                "bbox": person.bbox,
                "severity": "high" if "helmet" in missing else "warning",
                "message": (f"Worker #{person.track_id} without "
                            + " and ".join(m.replace("-", " ") for m in missing)),
            })
        return out


MODULE = PpeDetection
