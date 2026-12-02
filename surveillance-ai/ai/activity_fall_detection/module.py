"""Feature 13 — Human Activity & Fall Detection, from pose.

Every tracked person gets one of five labels, and the label is written onto the track so it
shows up next to the id everywhere: standing, walking, running, sitting, fallen.

**Pose, not boxes.** A bounding box can tell you "wide and low", which catches somebody lying
on the floor — and equally catches somebody crouching to tie a shoelace, or a camera looking
steeply down. Keypoints tell you where the shoulders and the hips actually are, and the angle
of the line between them separates lying down from crouching. That one measurement is most of
the accuracy.

Datasets: CAUCAFall rather than UP-Fall. UP-Fall is 17 volunteers acting falls in a lab with
wearable sensors on; CAUCAFall is an uncontrolled room with changing light, occlusion and odd
angles, which is what a real corridor looks like. The box heuristic still runs when no pose
model is installed, so the feature works from day one — marked as such.

Running is a medium alert; a fall is critical, because it is the one activity somebody has to
walk over and look at.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

import numpy as np

from ..common.detection import Detection
from ..common.module import DetectionModule

# COCO keypoint order, which every YOLO-pose export uses
SHOULDERS = (5, 6)
HIPS = (11, 12)
FALLEN_BOX_RATIO = 1.15     # box width / height above which the box alone suggests lying down


class ActivityFallDetection(DetectionModule):
    key = "activity_fall"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        rules = self.config.extra.get("activity", {}) or {}
        self.stand_speed = float(rules.get("stand_speed", 0.08))
        self.run_speed = float(rules.get("run_speed", 0.55))
        self.fall_seconds = float(rules.get("fall_seconds", 1.2))
        self.torso_angle = float(rules.get("torso_angle", 55.0))
        self._down_since: Dict[int, float] = {}

    def available(self) -> bool:
        return True          # the box heuristic needs no weights

    def load(self) -> "ActivityFallDetection":
        path = self.weights_path()
        if path is not None and path.exists():
            import cv2
            self._backend = cv2.dnn.readNetFromONNX(str(path))
        self.loaded = True
        return self

    @property
    def mode(self) -> str:
        return "pose" if self._backend is not None else "box heuristic"

    # -- the measurement that matters ---------------------------------------

    @staticmethod
    def torso_tilt(keypoints: np.ndarray) -> Optional[float]:
        """Degrees the shoulders-to-hips line is away from vertical.

        Standing is near 0. Lying down is near 90. Crouching stays near 0, because the torso
        is still upright even though the box got short — which is exactly the case a box-only
        rule gets wrong.
        """
        try:
            shoulder = (keypoints[SHOULDERS[0]][:2] + keypoints[SHOULDERS[1]][:2]) / 2
            hip = (keypoints[HIPS[0]][:2] + keypoints[HIPS[1]][:2]) / 2
        except (IndexError, TypeError):
            return None
        dx, dy = float(hip[0] - shoulder[0]), float(hip[1] - shoulder[1])
        if abs(dx) < 1e-6 and abs(dy) < 1e-6:
            return None
        return abs(math.degrees(math.atan2(abs(dx), abs(dy))))

    def classify(self, track, keypoints: Optional[np.ndarray], now: float) -> str:
        x1, y1, x2, y2 = track.bbox
        width, height = max(1, x2 - x1), max(1, y2 - y1)
        speed = track.speed(1.0)

        tilt = self.torso_tilt(keypoints) if keypoints is not None else None
        down = (tilt is not None and tilt >= self.torso_angle) if tilt is not None \
            else (width / height >= FALLEN_BOX_RATIO)

        if down:
            since = self._down_since.setdefault(track.track_id, now)
            if now - since >= self.fall_seconds:
                return "fallen"
        else:
            self._down_since.pop(track.track_id, None)

        if speed >= self.run_speed:
            return "running"
        if speed >= self.stand_speed:
            return "walking"
        return "sitting" if (down and width / height >= 1.0) else "standing"

    def _keypoints(self, frame: np.ndarray, boxes: List[Detection]) -> Dict[int, np.ndarray]:
        """Keypoints per person box. Empty without a pose model, and the box rule takes over."""
        if self._backend is None:
            return {}
        import cv2
        out: Dict[int, np.ndarray] = {}
        size = self.config.input_size
        for box in boxes:
            x1, y1, x2, y2 = box.bbox
            crop = frame[max(0, y1):y2, max(0, x1):x2]
            if crop.size == 0:
                continue
            blob = cv2.dnn.blobFromImage(crop, 1 / 255.0, (size, size), swapRB=True, crop=False)
            self._backend.setInput(blob)
            raw = np.asarray(self._backend.forward(), dtype=np.float32)
            points = raw.reshape(-1)[-51:]            # 17 keypoints x (x, y, confidence)
            if points.size == 51 and box.track_id is not None:
                out[box.track_id] = points.reshape(17, 3)
        return out

    def detect(self, frame: np.ndarray, context: Optional[Dict[str, Any]] = None) -> List[Detection]:
        if not self.loaded:
            self.load()
        context = context or {}
        people_boxes = [d for d in context.get("person", []) if d.label == "person"]
        tracks = [t for t in context.get("tracks", []) if t.label == "person"]
        if not tracks:
            return []

        now = context.get("now") or 0.0
        keypoints = self._keypoints(frame, people_boxes)

        alive = set()
        events: List[Detection] = []
        for track in tracks:
            alive.add(track.track_id)
            state = self.classify(track, keypoints.get(track.track_id), now)
            track.attrs["activity"] = state
            track.attrs["activity_mode"] = self.mode
            for box in people_boxes:
                if box.track_id == track.track_id:
                    box.attrs["activity"] = state
            if state in ("fallen", "running"):
                events.append(Detection(
                    state, 0.8 if state == "fallen" else 0.6, list(track.bbox),
                    module=self.key, model_version=self.config.model_version,
                    track_id=track.track_id,
                    attrs={"severity": "critical" if state == "fallen" else "medium",
                           "mode": self.mode}))
        self._down_since = {k: v for k, v in self._down_since.items() if k in alive}
        return events


MODULE = ActivityFallDetection
