"""Feature 6 — Fire / Smoke Detection.

Trained on FASDD (100,000 images, CC BY 4.0 — the one dataset in this platform whose weights
you can sell outright), plus FIgLib for distant wildfire smoke and your own negatives.

The negatives matter more than the positives. Any model trained only on fire photos will find
fire in a sunset, a hi-vis jacket, a heater and a television. `data/raw/fire_negatives/` exists
for exactly this: images with no fire and empty label files.

On top of the model sits a `Confirmer` (ai/common/confirm.py): a region has to be detected in
4 of the last 8 frames before anybody is told. That is what makes the difference between a
system people keep switched on and one they mute in a week.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

from ..common.confirm import Confirmer
from ..common.detection import Detection
from ..common.module import DetectionModule
from ..common.yolo_runner import YoloOnnxRunner

SEVERITY = {"fire": "critical", "smoke": "high"}


class FireSmokeDetection(DetectionModule):
    key = "fire_smoke"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        rules = self.config.extra.get("confirm", {}) or {}
        self.confirmer = Confirmer(
            confirm_hits=int(rules.get("hits", 4)),
            window=int(rules.get("window", 8)),
            cooldown=float(rules.get("cooldown", 15.0)),
        )

    def load(self) -> "FireSmokeDetection":
        self._backend = YoloOnnxRunner(
            self.weights_path(), self.config.classes,
            conf=self.config.conf, nms=self.config.nms,
            input_size=self.config.input_size,
            module=self.key, model_version=self.config.model_version,
        )
        self.loaded = True
        return self

    def detect(self, frame: np.ndarray, context: Optional[Dict[str, Any]] = None) -> List[Detection]:
        if not self.loaded:
            self.load()
        found = self._backend.detect(frame, cache=(context or {}).get('frame_cache'))
        now = (context or {}).get("now")
        for alert in self.confirmer.update(found, now):
            alert.severity = SEVERITY.get(alert.label, "high")
        for det in found:
            det.attrs["confirmed"] = any(t.label == det.label and t.confirmed()
                                         for t in self.confirmer.tracks.values())
        return found

    def alerts(self) -> List[dict]:
        """Confirmed fire/smoke events since the last call. The orchestrator drains this."""
        out = [a.as_dict() for a in self.confirmer.alerts]
        self.confirmer.alerts.clear()
        return out


MODULE = FireSmokeDetection
