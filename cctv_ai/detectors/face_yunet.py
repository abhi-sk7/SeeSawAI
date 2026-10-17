"""Face detection with YuNet, OpenCV's own face model.

This used to be the ResNet-SSD Caffe model, and it broke silently: **OpenCV 5.0 removed
`cv2.dnn.readNetFromCaffe`**, so the network never loaded, the exception was swallowed, and
the detector quietly reported zero faces for every frame. Nothing crashed, nothing logged -
the face count was simply always 0. That is why `last_error` is now set when the model cannot
load: a detector that silently finds nothing is worse than one that complains.

YuNet replaces it and is better on every axis: 227 KB instead of 10 MB, faster, more accurate
on small and side-on faces, and it returns five landmarks per face (both eyes, nose, both mouth
corners) which a recognition model needs for alignment later - see feature 12.

The model is `models/face_detection_yunet_2023mar.onnx` and downloads itself once on first use.

On the count it produces: faces and people are deliberately different numbers. A camera over a
queue sees twelve people and maybe four faces, because the rest are turned away. The gap is
information, not an error.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional
from urllib.request import urlretrieve

import cv2
import numpy as np

from cctv_ai.config import MODEL_DIR

from .base import BaseDetector, Detection

MODEL_PATH = MODEL_DIR / "face_detection_yunet_2023mar.onnx"
MODEL_URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
             "face_detection_yunet_2023mar.onnx")
# YuNet's input size is set per frame; it is happiest between 320 and 640 px wide
MAX_WIDTH = 640
LANDMARKS = ("right_eye", "left_eye", "nose", "right_mouth", "left_mouth")


def download_model(dest: Path = MODEL_PATH) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        urlretrieve(MODEL_URL, str(dest))
    return dest


def model_available(dest: Path = MODEL_PATH) -> bool:
    return dest.exists()


class FaceDetector(BaseDetector):
    """Finds faces and their five landmarks. One instance per camera."""

    category = "face"

    def __init__(self, conf: float = 0.6, nms: float = 0.3, top_k: int = 500,
                 model_path: Optional[str | Path] = None, max_width: int = MAX_WIDTH):
        super().__init__("face")
        self.conf = float(conf)
        self.nms = float(nms)
        self.top_k = int(top_k)
        self.max_width = int(max_width)
        self.model_path = Path(model_path) if model_path else MODEL_PATH
        self.net = None
        self.last_error: Optional[str] = None
        self._size = (0, 0)
        self._load()

    def _load(self) -> None:
        try:
            download_model(self.model_path)
            self.net = cv2.FaceDetectorYN.create(
                str(self.model_path), "", (320, 320), self.conf, self.nms, self.top_k)
        except Exception as exc:
            # loud, not silent: this is exactly the failure that hid the broken Caffe model
            self.net = None
            self.last_error = f"face model not loaded ({type(exc).__name__}: {exc})"

    @staticmethod
    def available() -> bool:
        return hasattr(cv2, "FaceDetectorYN")

    @property
    def ready(self) -> bool:
        return self.net is not None

    def detect(self, frame: np.ndarray) -> List[Detection]:
        if frame is None or frame.size == 0 or self.net is None:
            return []
        height, width = frame.shape[:2]
        scale = min(1.0, self.max_width / max(1, width))
        work = frame if scale == 1.0 else cv2.resize(
            frame, (max(1, int(round(width * scale))), max(1, int(round(height * scale)))))

        size = (work.shape[1], work.shape[0])
        if size != self._size:
            self.net.setInputSize(size)
            self._size = size

        try:
            _, faces = self.net.detect(work)
        except cv2.error:
            return []
        if faces is None:
            return []

        results: List[Detection] = []
        for face in faces:
            x, y, w, h = face[:4]
            confidence = float(face[-1])
            if confidence < self.conf:
                continue
            x1 = max(0, int(round(x / scale)))
            y1 = max(0, int(round(y / scale)))
            x2 = min(width, int(round((x + w) / scale)))
            y2 = min(height, int(round((y + h) / scale)))
            if x2 <= x1 or y2 <= y1:
                continue
            points = {
                name: [int(round(face[4 + i * 2] / scale)), int(round(face[5 + i * 2] / scale))]
                for i, name in enumerate(LANDMARKS)
            }
            results.append(Detection(
                category="face",
                class_name="face",
                confidence=confidence,
                bbox=[x1, y1, x2, y2],
                metadata={"source": "yunet", "landmarks": points},
            ))
        return results
