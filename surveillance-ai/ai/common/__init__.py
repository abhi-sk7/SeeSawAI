"""Shared infrastructure every feature module in ai/ uses.

    detection.py    Detection, IoU, NMS, box regions — the one type crossing module boundaries
    module.py       DetectionModule + ModuleConfig: what a feature looks like
    registry.py     which modules a client bought, loaded in dependency order
    datasets.py     merging several datasets into one, safely
    yolo_runner.py  ONNX inference, written once and shared by every detection module
    tracking.py     stable ids for any object, from any module
    search.py       plain-English questions over tracks and rows, counted not generated
"""
from .detection import Detection, contained_fraction, iou, non_max_suppression, region
from .module import DetectionModule, ModuleConfig
from .tracking import Track, Tracker

__all__ = ["Detection", "iou", "contained_fraction", "non_max_suppression", "region",
           "DetectionModule", "ModuleConfig", "Track", "Tracker"]
