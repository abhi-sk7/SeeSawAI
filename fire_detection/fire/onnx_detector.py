"""The trained model, run with OpenCV DNN. No PyTorch, no GPU, no ultralytics at runtime.

Put `models/fire.onnx` in place and this takes over from the colour detector automatically.
Export it from Colab (see train_colab.ipynb):

    yolo export model=runs/detect/train/weights/best.pt format=onnx opset=12 imgsz=416

The output of a YOLOv8 export is one array shaped (1, 4 + classes, N): for each of N candidate
boxes, the centre x, centre y, width and height in *input* pixels, then one score per class.
The image is letterboxed into a square before inference, so the boxes come back in letterbox
coordinates and have to be mapped home - that is what `scale` and the padding do below, and
getting it wrong is the usual reason boxes land in the wrong place after a first export.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence

import cv2
import numpy as np

from . import config
from .detection import Detection, non_max_suppression


class OnnxFireDetector:
    """YOLOv8-style ONNX fire/smoke model, stateless: any frame, any order."""

    def __init__(
        self,
        model_path: Optional[str | Path] = None,
        conf: float = config.MODEL_CONF,
        nms: float = config.MODEL_NMS,
        input_size: int = config.MODEL_INPUT,
        class_names: Sequence[str] = config.CLASS_NAMES,
    ):
        path = Path(model_path) if model_path else config.ONNX_MODEL
        if not path.exists():
            raise FileNotFoundError(
                f"no model at {path}. Train one with train_colab.ipynb, or run with "
                "--detector cv to use the colour detector in the meantime."
            )
        self.model_path = path
        self.net = cv2.dnn.readNetFromONNX(str(path))
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        self.conf = float(conf)
        self.nms = float(nms)
        self.input_size = int(input_size)
        self.class_names = tuple(class_names)
        self.name = f"{path.name} ({len(self.class_names)} classes @ {self.input_size}px)"

    @staticmethod
    def available(model_path: Optional[str | Path] = None) -> bool:
        return (Path(model_path) if model_path else config.ONNX_MODEL).exists()

    def _letterbox(self, frame: np.ndarray):
        """Fit the frame into a square canvas without squashing it. Returns the canvas and
        the scale factor needed to map boxes back."""
        height, width = frame.shape[:2]
        size = self.input_size
        scale = min(size / width, size / height)
        new_w, new_h = max(1, round(width * scale)), max(1, round(height * scale))
        canvas = np.full((size, size, 3), 114, np.uint8)
        canvas[:new_h, :new_w] = cv2.resize(frame, (new_w, new_h))
        return canvas, scale

    def detect(self, frame: np.ndarray) -> List[Detection]:
        if frame is None or frame.size == 0:
            return []
        height, width = frame.shape[:2]
        canvas, scale = self._letterbox(frame)

        blob = cv2.dnn.blobFromImage(canvas, 1 / 255.0, (self.input_size, self.input_size),
                                     swapRB=True, crop=False)
        self.net.setInput(blob)
        output = np.asarray(self.net.forward(), dtype=np.float32)

        while output.ndim > 2:
            output = output[0]
        classes = len(self.class_names)
        if output.shape[0] == 4 + classes and output.shape[1] != 4 + classes:
            output = output.T                        # -> (N, 4 + classes)

        boxes, scores = output[:, :4], output[:, 4:4 + classes]
        class_ids = scores.argmax(axis=1)
        confidences = scores[np.arange(len(scores)), class_ids]
        keep = confidences >= self.conf
        boxes, confidences, class_ids = boxes[keep], confidences[keep], class_ids[keep]
        if not len(boxes):
            return []

        cx, cy, bw, bh = boxes.T
        x1 = np.clip((cx - bw / 2) / scale, 0, width)
        y1 = np.clip((cy - bh / 2) / scale, 0, height)
        x2 = np.clip((cx + bw / 2) / scale, 0, width)
        y2 = np.clip((cy + bh / 2) / scale, 0, height)

        found = [
            Detection(self.class_names[int(cid)], float(conf),
                      [int(round(a)), int(round(b)), int(round(c)), int(round(d))],
                      {"source": "onnx"})
            for a, b, c, d, conf, cid in zip(x1, y1, x2, y2, confidences, class_ids)
        ]
        return non_max_suppression(found, self.nms)


def build_detector(prefer: str = "auto", model_path: Optional[str | Path] = None,
                   detect_smoke: Optional[bool] = None):
    """The detector to use.

    "auto"  the trained model when models/fire.onnx exists, otherwise the colour detector
    "onnx"  the trained model, and an error if it is missing
    "cv"    always the colour detector, even when a model exists (useful for comparing them)
    """
    from .cv_detector import CvFireDetector

    if prefer not in ("auto", "onnx", "cv"):
        raise ValueError(f"detector must be auto, onnx or cv, got '{prefer}'")
    if prefer == "cv":
        return CvFireDetector(detect_smoke=config.DETECT_SMOKE if detect_smoke is None else detect_smoke)
    if prefer == "onnx" or OnnxFireDetector.available(model_path):
        return OnnxFireDetector(model_path)
    return CvFireDetector(detect_smoke=config.DETECT_SMOKE if detect_smoke is None else detect_smoke)
