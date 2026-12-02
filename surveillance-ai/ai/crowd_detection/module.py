"""Feature 10 — Crowd Detection / Counting.

**Why this is not just `len(person_boxes)`.** In a dense crowd the person boxes overlap so
heavily that non-max suppression merges neighbours, and the count silently saturates: forty
people read as twelve, and nothing in the logs looks wrong. That is the single most common bug
in crowd features, and it gets worse exactly when the number matters most.

So the module uses whichever method is honest at the current density:

  under ~15 people   count the person boxes. Accurate, free, already computed.
  above that         a density model, which counts heads without needing a separable box for
                     each one. NWPU-Crowd and JHU-CROWD++ are the datasets for it.

Either way the reading is smoothed over several frames, because the alert should describe the
scene, not one unlucky frame.
"""
from __future__ import annotations

import statistics
from collections import deque
from typing import Any, Deque, Dict, List, Optional

import numpy as np

from ..common.detection import Detection
from ..common.module import DetectionModule


class CrowdDetection(DetectionModule):
    key = "crowd"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        rules = self.config.extra.get("crowd", {}) or {}
        self.box_count_limit = int(rules.get("box_count_limit", 15))
        self.levels: Dict[str, int] = rules.get(
            "levels", {"low": 5, "medium": 15, "high": 30, "critical": 60})
        self._readings: Deque[int] = deque(maxlen=int(rules.get("smoothing", 5)))
        self.method = "boxes"

    def available(self) -> bool:
        # it works from person boxes alone; the density model is an upgrade, not a requirement
        return True

    def load(self) -> "CrowdDetection":
        path = self.weights_path()
        if path is not None and path.exists():
            try:
                import cv2
                self._backend = cv2.dnn.readNetFromONNX(str(path))
            except Exception:
                self._backend = None
        self.loaded = True
        return self

    def _density_count(self, frame: np.ndarray) -> Optional[int]:
        """Sum of the predicted density map. A density model outputs a per-pixel head density;
        its integral is the count. Returns None when no density model is installed."""
        if self._backend is None:
            return None
        import cv2
        size = self.config.input_size
        blob = cv2.dnn.blobFromImage(frame, 1 / 255.0, (size, size), swapRB=True, crop=False)
        self._backend.setInput(blob)
        density = np.asarray(self._backend.forward(), dtype=np.float32)
        return int(round(float(density.sum())))

    def level(self, count: int) -> str:
        name = "none"
        for label, threshold in sorted(self.levels.items(), key=lambda kv: kv[1]):
            if count >= threshold:
                name = label
        return name

    def count(self) -> int:
        """The smoothed count: the median of recent readings, so one bad frame cannot alarm."""
        return int(statistics.median(self._readings)) if self._readings else 0

    def detect(self, frame: np.ndarray, context: Optional[Dict[str, Any]] = None) -> List[Detection]:
        if not self.loaded:
            self.load()
        people = list((context or {}).get("person", []))
        raw = len(people)
        self.method = "boxes"

        if raw >= self.box_count_limit:
            dense = self._density_count(frame)
            if dense is not None:
                raw = max(raw, dense)      # density only ever corrects upward, never down
                self.method = "density"

        self._readings.append(raw)
        smoothed = self.count()
        level = self.level(smoothed)
        for person in people:
            person.attrs["crowd_level"] = level
        return []                           # it produces a reading, not boxes

    def reading(self) -> Dict[str, Any]:
        count = self.count()
        return {"count": count, "level": self.level(count), "method": self.method,
                "samples": list(self._readings), "module": self.key,
                "model_version": self.config.model_version}


MODULE = CrowdDetection
