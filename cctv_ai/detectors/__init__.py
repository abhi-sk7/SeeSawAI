"""Detectors: the code that looks at one frame and says what is in it.

One file per way of looking, named after the technique so it is obvious what runs:

    base.py            Detection (one box), IoU and non-max suppression, BaseDetector
    person_hog.py      HOG + SVM people detector. No model file, works on any CPU, people only
    face_yunet.py      YuNet face detector (227 KB, five landmarks). Downloads itself once
    yolo_onnx.py       80-class COCO object model from an ONNX file (people, vehicles, bags,
                       knives...), and any model you train yourself: models/<name>.onnx +
                       models/<name>.names -> detections with category <name>
    fire_smoke_cv.py   fire and smoke from colour, movement and flicker. No model file

Detectors answer "what is in this frame". They never decide whether it matters - that is the
job of the feature rules in cctv_ai/features/, which read the boxes and the tracks.
"""
from cctv_ai.config import MODEL_DIR

from .base import BaseDetector, Detection, box_iou, non_max_suppression
from .face_yunet import FaceDetector
from .fire_smoke_cv import FireSmokeCvDetector
from .person_hog import PersonDetector
from .text_ocr import TextOcrDetector
from .yolo_onnx import (COCO_CLASSES, LIVE_CLASSES, YoloOnnxDetector, custom_category,
                         custom_model_available, discover_custom_models, model_options, onnx_imgsz)

# Detection.category values a detector can produce. The feature that owns each one is
# declared in the feature's own file (Feature.categories) and collected in features/__init__.py.
DETECTION_CATEGORIES = [
    "person",
    "face",
    "vehicle",
    "bag",
    "object",
    "weapon",
    "fire_smoke",
    "ppe",
    "text",
]

DETECTOR_CHOICES = ("auto", "yolo", "hog", "custom")


def build_detectors(faces: bool = False, live: bool = True, prefer: str = "auto", features=None):
    """The detectors to run for one camera or one image.

    prefer="auto":   the 80-class YOLO model when its file exists, otherwise the HOG person
                     detector.
    prefer="hog":    always the fast HOG person detector (weak CPUs, many cameras).
    prefer="yolo":   the YOLO model; raises if it is missing.
    prefer="custom": *only* the models you trained, and nothing general-purpose.

    "custom" is the setting that makes a safety camera run in real time on a weak CPU, and
    it exists because of an arithmetic problem. Every model in the list is a full network
    pass over the frame: on a 2-core CPU one 640px pass is about two seconds, so running the
    80-class COCO model *and* a PPE model means four seconds a frame and no real time at any
    resolution. A PPE dataset labels the workers as well as the hard hats, so one model
    already knows `person` (see custom_category in yolo_onnx.py) - which makes the COCO pass
    pure waste on a site camera. Set it in cameras.json with "detector": "custom".

    `live` limits the COCO model to the classes worth tracking on CCTV (LIVE_CLASSES).
    `features` is the set of switched-on feature keys; it decides whether the extra
    detectors are worth their CPU time. Passing None means "run everything that is
    installed". Every custom model found in models/ (weapon, fire_smoke, ppe...) is added
    automatically, and the built-in fire/smoke detector fills in for a missing
    models/fire_smoke.onnx.
    """
    if prefer not in DETECTOR_CHOICES:
        raise ValueError(f"detector must be one of {DETECTOR_CHOICES}, got '{prefer}'")

    def wanted(key: str) -> bool:
        return features is None or key in features

    if prefer == "hog":
        detectors = [PersonDetector()]
    elif prefer == "custom":
        detectors = []                    # the custom models below are the whole list
    elif prefer == "yolo" or YoloOnnxDetector.available():
        detectors = [YoloOnnxDetector(classes=LIVE_CLASSES if live else None)]
    else:
        detectors = [PersonDetector()]

    custom = discover_custom_models()
    for name, (path, names) in custom.items():
        if wanted(name):
            detectors.append(YoloOnnxDetector(model_path=path, names=names, category=name))

    if prefer == "custom" and not detectors:
        # Silently detecting nothing is the worst outcome here: the camera would stream a
        # clean picture, raise no alerts, and look like it was working.
        raise FileNotFoundError(
            "detector='custom' runs only the models you trained, and none were found. Expected "
            f"a models/<name>.onnx with a models/<name>.names beside it in {MODEL_DIR} - see "
            "PPE_SETUP.md - or use detector='auto'."
        )

    # no trained fire/smoke model: fall back to colour + flicker so feature 6 still works
    if wanted("fire_smoke") and "fire_smoke" not in custom and live:
        detectors.append(FireSmokeCvDetector())

    # reading text costs a network pass per word, so only when the feature is switched on
    if features is not None and "text_ocr" in features and TextOcrDetector.available():
        detectors.append(TextOcrDetector())
    if faces or (features is not None and "face_access" in features):
        detectors.append(FaceDetector())
    return detectors


__all__ = [
    "BaseDetector",
    "Detection",
    "box_iou",
    "non_max_suppression",
    "PersonDetector",
    "FaceDetector",
    "FireSmokeCvDetector",
    "TextOcrDetector",
    "YoloOnnxDetector",
    "COCO_CLASSES",
    "LIVE_CLASSES",
    "custom_category",
    "model_options",
    "onnx_imgsz",
    "DETECTION_CATEGORIES",
    "DETECTOR_CHOICES",
    "build_detectors",
    "custom_model_available",
    "discover_custom_models",
]
