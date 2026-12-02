"""Feature 5 - Violence / Fight Detection, over a clip rather than a frame.

A fight is a pattern in time. Ask an object detector to classify "fight" from one frame and it
learns "two people close together" - which fires on a handshake, a hug and a photo pose. So
this module buffers frames and runs a 3D model (X3D) over a short clip.

Trained on RWF-2000: 2,000 clips, all of them real surveillance footage. That matters more than
the size - the movie-scene violence datasets are lit, framed and edited, and a model trained on
them does not transfer to a ceiling camera in a corridor.

Falls back to a geometric heuristic when no clip model is installed, so the feature does
*something* from day one: two tracked people close together, both moving a lot while getting
nowhere. It is marked `heuristic` in the output so nobody mistakes it for the trained model.
"""
from __future__ import annotations

from collections import deque
from typing import Any, Deque, Dict, List, Optional

import numpy as np

from ..common.confirm import Confirmer
from ..common.detection import Detection, iou
from ..common.module import DetectionModule

BASE_AGITATION = 0.55       # diagonals per second of "going nowhere fast"


class FightDetection(DetectionModule):
    key = "fight"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        clip = self.config.extra.get("clip", {}) or {}
        self.clip_frames = int(clip.get("frames", 16))
        self.clip_stride = int(clip.get("stride", 2))
        self.clip_size = int(clip.get("size", 224))
        rules = self.config.extra.get("confirm", {}) or {}
        self.confirmer = Confirmer(confirm_hits=int(rules.get("hits", 3)),
                                   window=int(rules.get("window", 5)),
                                   cooldown=float(rules.get("cooldown", 30.0)))
        self._buffer: Deque[np.ndarray] = deque(maxlen=self.clip_frames * self.clip_stride)
        self._seen = 0

    def available(self) -> bool:
        return True          # the heuristic needs no weights

    def load(self) -> "FightDetection":
        path = self.weights_path()
        if path is not None and path.exists():
            import cv2
            self._backend = cv2.dnn.readNetFromONNX(str(path))
        self.loaded = True
        return self

    @property
    def mode(self) -> str:
        return "clip model" if self._backend is not None else "heuristic"

    def _clip_probability(self) -> Optional[float]:
        """Probability of violence over the buffered clip, or None without a model."""
        if self._backend is None or len(self._buffer) < self.clip_frames * self.clip_stride:
            return None
        import cv2
        frames = list(self._buffer)[::self.clip_stride][-self.clip_frames:]
        clip = np.stack([cv2.resize(f, (self.clip_size, self.clip_size)) for f in frames])
        # (T, H, W, C) -> (1, C, T, H, W), which is what a 3D CNN expects
        blob = clip.astype(np.float32).transpose(3, 0, 1, 2)[None] / 255.0
        self._backend.setInput(blob)
        logits = np.asarray(self._backend.forward(), dtype=np.float32).reshape(-1)
        exp = np.exp(logits - logits.max())
        return float((exp / exp.sum())[-1])          # last class is "violent"

    def _heuristic(self, context: Dict[str, Any]) -> List[Detection]:
        """Two tracked people, close together, both thrashing about without going anywhere.
        Walking past each other scores near zero; a scuffle scores high."""
        tracks = list(context.get("tracks", []))
        people = [t for t in tracks if t.label == "person"]
        found: List[Detection] = []
        for i, first in enumerate(people):
            for second in people[i + 1:]:
                close = (iou(first.bbox, second.bbox) > 0.05 or
                         abs(first.centre[0] - second.centre[0]) < 0.6 * max(first.diagonal, second.diagonal))
                if not close:
                    continue
                score = min(first.agitation(1.5), second.agitation(1.5))   # both, not either
                if score < BASE_AGITATION:
                    continue
                box = [min(first.bbox[0], second.bbox[0]), min(first.bbox[1], second.bbox[1]),
                       max(first.bbox[2], second.bbox[2]), max(first.bbox[3], second.bbox[3])]
                found.append(Detection("violent", min(0.95, score / 1.2), box, module=self.key,
                                       model_version="heuristic",
                                       attrs={"pair": [first.track_id, second.track_id],
                                              "mode": "heuristic"}))
        return found

    def detect(self, frame: np.ndarray, context: Optional[Dict[str, Any]] = None) -> List[Detection]:
        if not self.loaded:
            self.load()
        context = context or {}
        self._buffer.append(frame)
        self._seen += 1

        probability = self._clip_probability()
        if probability is not None:
            if probability < self.config.conf:
                self.confirmer.update([], context.get("now"))
                return []
            height, width = frame.shape[:2]
            found = [Detection("violent", probability, [0, 0, width, height], module=self.key,
                               model_version=self.config.model_version, attrs={"mode": "clip model"})]
        else:
            found = self._heuristic(context)

        for alert in self.confirmer.update(found, context.get("now")):
            alert.severity = "critical"
        return found

    def alerts(self) -> List[dict]:
        out = [a.as_dict() for a in self.confirmer.alerts]
        self.confirmer.alerts.clear()
        return out


MODULE = FightDetection
