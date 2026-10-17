"""Feature 2 - Vehicle Detection: car, truck, bus, motorcycle, bicycle.

No rule of its own; it switches the vehicle boxes on and they are counted next to the
people. The classes come from the COCO model, so it needs models/*.onnx to be installed
(`py download_models.py`). The HOG detector cannot see vehicles at all.

Who does the looking: cctv_ai/detectors/yolo_onnx.py (VEHICLE_CLASSES).
"""
from __future__ import annotations

from .base import Feature


class VehicleDetection(Feature):
    key = "vehicle"
    number = 2
    name = "Vehicle Detection"
    description = "Car, truck, bus, motorcycle, bicycle, counted separately from people"
    kind = "detector"
    needs = ("object model (models/*.onnx)",)
    scope = ("image", "live")
    status = "needs_model"
    model = "coco"
    categories = ("vehicle",)
    detector_hint = "detectors/yolo_onnx.py"
