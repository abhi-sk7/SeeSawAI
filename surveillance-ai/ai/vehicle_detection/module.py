"""Feature 2 - Vehicle Detection: car, truck, bus, motorcycle, bicycle.

Independent of the person model on purpose: a site that only watches a car park should not pay
for person inference, and a vehicle model can be retrained for a new camera angle without
touching the thing six other features depend on.

Datasets: COCO for variety, UA-DETRAC for the pole-mounted traffic-camera viewpoint COCO
lacks, plus your own footage.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

from ..common.detection import Detection
from ..common.module import DetectionModule
from ..common.yolo_runner import YoloOnnxRunner


class VehicleDetection(DetectionModule):
    key = "vehicle"

    def load(self) -> "VehicleDetection":
        self._backend = YoloOnnxRunner(
            self.weights_path(), self.config.classes,
            conf=self.config.conf, nms=self.config.nms,
            input_size=self.config.input_size,
            module=self.key, model_version=self.config.model_version,
            keep=self.config.report_classes or None,
        )
        self.loaded = True
        return self

    def detect(self, frame: np.ndarray, context: Optional[Dict[str, Any]] = None) -> List[Detection]:
        if not self.loaded:
            self.load()
        return self._backend.detect(frame, cache=(context or {}).get("frame_cache"))


MODULE = VehicleDetection
