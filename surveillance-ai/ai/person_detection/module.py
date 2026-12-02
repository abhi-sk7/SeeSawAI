"""Feature 1 — Person Detection.

The foundation. Restricted area, loitering, wrong direction, crowd, PPE, fight and activity all
read these boxes, so this module runs first and everything else receives its output through the
orchestrator's `context` rather than running a second person model of its own. That is the
single biggest saving in the whole platform: one person model, seven features.

Datasets (see config.yaml): COCO for everyday variety, CrowdHuman for the occluded, crowded
people COCO is weak on, plus your own site footage once you have it.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

from ..common.detection import Detection
from ..common.module import DetectionModule
from ..common.yolo_runner import YoloOnnxRunner


class PersonDetection(DetectionModule):
    key = "person"

    def load(self) -> "PersonDetection":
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


MODULE = PersonDetection
