"""Feature 1 - Person Detection: a person appears in the camera view.

The base feature everything else stands on. It has no rule of its own: switching it on
lets person boxes through, and the tracker turns them into ids so the counter can say
"3 people now, 17 seen so far".

Who does the looking:
  cctv_ai/detectors/person_hog.py   HOG + SVM, no model file, works on any CPU
  cctv_ai/detectors/yolo_onnx.py    the 80-class model, far more accurate (preferred)

The counter overlay itself lives in cctv_ai/pipeline.py (`_draw_counter`).
"""
from __future__ import annotations

from .base import Feature


class PersonDetection(Feature):
    key = "person"
    number = 1
    name = "Person Detection"
    description = "A person appears in the camera view; each one is counted and given an id"
    kind = "detector"
    needs = ()
    scope = ("image", "live")
    status = "available"
    categories = ("person",)
    detector_hint = "detectors/person_hog.py or detectors/yolo_onnx.py"
