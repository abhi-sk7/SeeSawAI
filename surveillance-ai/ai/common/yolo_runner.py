"""The ONNX inference every detection module shares. Written once, used by six modules.

Person, vehicle, PPE, fire/smoke, helmet and face all run the same kind of model on the same
kind of input. Giving each of them its own copy of letterboxing and NMS would mean six places
to fix the next time a box lands two pixels off. They each own their *weights*, their classes
and their thresholds; they share this runner.

OpenCV DNN, so no PyTorch at runtime: the machine watching the camera needs opencv and numpy
and nothing else. Export from training with:

    yolo export model=best.pt format=onnx opset=12 imgsz=640 simplify=True

Two output layouts are understood, picked from the file name:

  **yolov8** (also v9, v11, and anything ultralytics exports) - one array of
  (1, 4 + classes, N): centre x, centre y, width, height, then a score per class.

  **yolox** (OpenCV's model zoo) - (1, N, 5 + classes) of raw grid offsets that have to be
  decoded against the anchor grid, with a separate objectness score. Supported because that is
  the ready-made 80-class model you can download today, which means the platform runs before
  you have trained anything.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .detection import Detection, non_max_suppression

# One loaded network per (weights, input size). Two modules pointing at the same 80-class
# model - person and vehicle, say - must not load 36 MB of weights twice.
_NETS: Dict[Tuple[str, int], "cv2.dnn.Net"] = {}


class YoloOnnxRunner:
    """A YOLOv8/v9/v11-style ONNX model. Stateless: any frame, any order, any thread."""

    def __init__(
        self,
        weights: str | Path,
        classes: Sequence[str],
        conf: float = 0.35,
        nms: float = 0.45,
        input_size: int = 640,
        module: str = "",
        model_version: str = "",
        keep: Optional[Sequence[str]] = None,
    ):
        path = Path(weights)
        if not path.exists():
            raise FileNotFoundError(f"model not found: {path}")
        self.path = path
        self.family = "yolox" if "yolox" in path.name.lower() else "yolov8"
        self.classes = tuple(classes)
        self.conf = float(conf)
        self.nms = float(nms)
        self.input_size = int(input_size)
        self.module = module
        self.model_version = model_version or path.stem
        # only report these classes. A 17-class PPE model can be used as a helmet-only
        # detector without retraining it.
        self.keep = set(keep) if keep else None

        net_key = (str(path.resolve()), self.input_size)
        if net_key not in _NETS:
            net = cv2.dnn.readNetFromONNX(str(path))
            net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
            _NETS[net_key] = net
        self.net = _NETS[net_key]
        self._net_key = net_key
        self._grids = None

    def use_gpu(self) -> bool:
        """Switch to CUDA when this OpenCV build has it. Returns whether it worked."""
        try:
            if cv2.cuda.getCudaEnabledDeviceCount() <= 0:
                return False
            self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
            self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)
            return True
        except Exception:
            return False

    def _letterbox(self, frame: np.ndarray):
        """Fit the frame into a square without squashing it, and return the scale needed to
        map boxes back. Squashing instead of letterboxing is the usual reason a freshly
        exported model puts boxes in almost-but-not-quite the right place."""
        height, width = frame.shape[:2]
        size = self.input_size
        scale = min(size / width, size / height)
        new_w, new_h = max(1, round(width * scale)), max(1, round(height * scale))
        canvas = np.full((size, size, 3), 114, np.uint8)
        canvas[:new_h, :new_w] = cv2.resize(frame, (new_w, new_h))
        return canvas, scale

    def _yolox_grid(self, strides=(8, 16, 32)):
        """YOLOX predicts an offset from each anchor point rather than an absolute box, so the
        grid of points and their strides has to be rebuilt to decode it. Cached: it only
        depends on the input size."""
        if self._grids is not None:
            return self._grids
        points, stride_column = [], []
        for stride in strides:
            cells = self.input_size // stride
            yv, xv = np.meshgrid(np.arange(cells), np.arange(cells), indexing="ij")
            grid = np.stack((xv, yv), axis=2).reshape(-1, 2).astype(np.float32)
            points.append(grid)
            stride_column.append(np.full((grid.shape[0], 1), stride, dtype=np.float32))
        self._grids = (np.concatenate(points), np.concatenate(stride_column))
        return self._grids

    def detect(self, frame: np.ndarray, cache: Optional[dict] = None) -> List[Detection]:
        """Boxes for one frame.

        `cache` is a per-frame dict the orchestrator passes to every module. Two modules using
        the same weights share one forward pass through it: person_detection runs the 80-class
        model and vehicle_detection reads the same raw output and filters it differently.
        Without this, pointing both at one model costs two full inferences per frame - which on
        a CPU is the difference between 0.4 fps and 0.8.
        """
        if frame is None or frame.size == 0:
            return []
        height, width = frame.shape[:2]

        cache_key = ("yolo_raw", self._net_key)
        if cache is not None and cache_key in cache:
            decoded, scale = cache[cache_key]
            return self._filter(decoded, scale, width, height)

        canvas, scale = self._letterbox(frame)

        if self.family == "yolox":
            blob = cv2.dnn.blobFromImage(canvas, 1.0, (self.input_size, self.input_size),
                                         swapRB=False, crop=False)     # raw BGR, 0..255
        else:
            blob = cv2.dnn.blobFromImage(canvas, 1 / 255.0, (self.input_size, self.input_size),
                                         swapRB=True, crop=False)
        self.net.setInput(blob)
        output = np.asarray(self.net.forward(), dtype=np.float32)

        while output.ndim > 2:
            output = output[0]
        n_classes = len(self.classes)

        if self.family == "yolox":
            points, strides = self._yolox_grid()
            if output.shape[0] != points.shape[0]:
                raise ValueError(f"unexpected YOLOX rows {output.shape[0]} for input "
                                 f"{self.input_size}; set input_size to match the export")
            xy = (output[:, :2] + points) * strides
            wh = np.exp(output[:, 2:4]) * strides
            scores = output[:, 4:5] * output[:, 5:5 + n_classes]   # objectness x class score
            boxes = np.concatenate([xy, wh], axis=1)
        else:
            if output.shape[0] == 4 + n_classes and output.shape[1] != 4 + n_classes:
                output = output.T                      # -> (N, 4 + classes)
            boxes, scores = output[:, :4], output[:, 4:4 + n_classes]

        class_ids = scores.argmax(axis=1)
        confidences = scores[np.arange(len(scores)), class_ids]
        decoded = (boxes, confidences, class_ids)
        if cache is not None:
            cache[cache_key] = (decoded, scale)
        return self._filter(decoded, scale, width, height)

    def _filter(self, decoded, scale: float, width: int, height: int) -> List[Detection]:
        """Turn one decoded forward pass into this module's detections.

        Separate from `detect` so a shared forward pass can be filtered differently per
        module: the same raw output becomes person boxes for one and vehicle boxes for another.
        """
        boxes, confidences, class_ids = decoded
        keep_mask = confidences >= self.conf
        if self.keep is not None:
            allowed = np.array([name in self.keep for name in self.classes])
            keep_mask &= allowed[class_ids]
        boxes, confidences, class_ids = boxes[keep_mask], confidences[keep_mask], class_ids[keep_mask]
        if not len(boxes):
            return []

        cx, cy, bw, bh = boxes.T
        x1 = np.clip((cx - bw / 2) / scale, 0, width)
        y1 = np.clip((cy - bh / 2) / scale, 0, height)
        x2 = np.clip((cx + bw / 2) / scale, 0, width)
        y2 = np.clip((cy + bh / 2) / scale, 0, height)

        found = [
            Detection(self.classes[int(cid)], float(conf),
                      [int(round(a)), int(round(b)), int(round(c)), int(round(d))],
                      module=self.module, model_version=self.model_version)
            for a, b, c, d, conf, cid in zip(x1, y1, x2, y2, confidences, class_ids)
        ]
        return non_max_suppression(found, self.nms)
