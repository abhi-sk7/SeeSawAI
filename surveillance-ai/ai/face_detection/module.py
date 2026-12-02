"""Feature 12 - Face Detection.

Uses YuNet from the OpenCV Zoo: 222 KB, roughly 5 ms on a CPU, already trained and genuinely
hard to beat at this size. Training a face detector from WIDER FACE would take weeks and lose.
WIDER FACE is here for validating it on your cameras, not for training.

**Detection only.** There is no identity matching, and that is a decision rather than an
omission: recognising who someone is raises a different legal question from noticing that
somebody is there, in most places it needs consent and notice, and it is not something to ship
by accident. The privacy block in config.yaml can blur every face before a frame is stored.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from ..common.detection import Detection
from ..common.module import DetectionModule


class FaceDetection(DetectionModule):
    key = "face"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        privacy = self.config.extra.get("privacy", {}) or {}
        self.blur = bool(privacy.get("blur", False))
        self.blur_strength = int(privacy.get("blur_strength", 25))

    def load(self) -> "FaceDetection":
        size = self.config.input_size
        self._backend = cv2.FaceDetectorYN.create(
            str(self.weights_path()), "", (size, size),
            score_threshold=self.config.conf, nms_threshold=self.config.nms)
        self.loaded = True
        return self

    def detect(self, frame: np.ndarray, context: Optional[Dict[str, Any]] = None) -> List[Detection]:
        if frame is None or frame.size == 0:
            return []
        if not self.loaded:
            self.load()
        height, width = frame.shape[:2]
        self._backend.setInputSize((width, height))
        _, faces = self._backend.detect(frame)
        if faces is None:
            return []

        found = []
        for face in faces:
            x, y, w, h = (int(v) for v in face[:4])
            found.append(Detection(
                "face", float(face[-1]),
                [max(0, x), max(0, y), min(width, x + w), min(height, y + h)],
                module=self.key, model_version=self.config.model_version))
        return found

    def anonymise(self, frame: np.ndarray, faces: List[Detection]) -> np.ndarray:
        """Blur every face in place. Call it before a frame is written to disk or streamed."""
        if not self.blur:
            return frame
        out = frame.copy()
        strength = max(3, self.blur_strength | 1)
        for face in faces:
            x1, y1, x2, y2 = face.bbox
            patch = out[y1:y2, x1:x2]
            if patch.size:
                out[y1:y2, x1:x2] = cv2.GaussianBlur(patch, (strength, strength), 0)
        return out


MODULE = FaceDetection
