"""The 15 features of the platform, one file each. This file is the index.

    f01_person.py             1  Person Detection
    f02_vehicle.py            2  Vehicle Detection
    f03_restricted_area.py    3  Restricted Area Entry
    f04_loitering.py          4  Loitering Detection
    f05_fight.py              5  Fight / Aggression Detection
    f06_fire_smoke.py         6  Fire / Smoke Detection
    f07_ppe.py                7  PPE Detection
    f08_wrong_direction.py    8  Wrong Direction
    f09_object_left_taken.py  9  Object Detection (left behind / taken)
    f10_crowd.py             10  Crowd Detection
    f11_industrial_safety.py 11  Industrial Safety
    f12_face_access.py       12  Face / Identity Access
    f13_human_activity.py    13  Human Activity Detection
    f14_material_movement.py 14  Material Movement Detection
    f15_weapon.py            15  Gun / Knife Detection
    f16_text_ocr.py          16  Text / OCR

Feature keys are used in cameras.json ("features": [...]), in POST /cameras, in
PATCH /cameras/{id}/features, in /detect-image?features=... and in the web page toggles.
Only switched-on features produce detections and alerts; a camera with no explicit list runs
every feature whose `default_on` is true.

To add a feature: write f16_<key>.py with one Feature subclass and add it to REGISTRY below.
Nothing else needs to change - the catalogue, the API, the web page toggles and the rule
engine all read this list.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Set

from ..detectors.base import Detection
from ..detectors.text_ocr import models_available as ocr_models_available
from ..detectors.yolo_onnx import YoloOnnxDetector, custom_model_available
from .base import Feature, Finding, KINDS, RuleContext, STATUSES, ZoneDwell
from .f01_person import PersonDetection
from .f02_vehicle import VehicleDetection
from .f03_restricted_area import RestrictedAreaEntry
from .f04_loitering import LoiteringDetection
from .f05_fight import FightAggression
from .f06_fire_smoke import FireSmokeDetection
from .f07_ppe import PpeDetection, ppe_missing
from .f08_wrong_direction import WrongDirection
from .f09_object_left_taken import ObjectLeftOrTaken
from .f10_crowd import CrowdDetection
from .f11_industrial_safety import IndustrialSafety
from .f12_face_access import FaceAccess
from .f13_human_activity import HumanActivity
from .f14_material_movement import MaterialMovement
from .f15_weapon import WeaponDetection, is_weapon_class
from .f16_text_ocr import TextOcr, watch_hit

# in feature-number order; the web page shows them in this order too
REGISTRY: List[type] = [
    PersonDetection,
    VehicleDetection,
    RestrictedAreaEntry,
    LoiteringDetection,
    FightAggression,
    FireSmokeDetection,
    PpeDetection,
    WrongDirection,
    ObjectLeftOrTaken,
    CrowdDetection,
    IndustrialSafety,
    FaceAccess,
    HumanActivity,
    MaterialMovement,
    WeaponDetection,
    TextOcr,
]

_SINGLETONS: List[Feature] = [cls() for cls in REGISTRY]
_BY_KEY: Dict[str, Feature] = {f.key: f for f in _SINGLETONS}

FEATURES: List[Dict] = [f.as_dict() for f in _SINGLETONS]
FEATURE_KEYS: List[str] = [f.key for f in _SINGLETONS]

# which feature switch owns each Detection.category, built from the feature files themselves
CATEGORY_FEATURE: Dict[str, str] = {
    category: feature.key for feature in _SINGLETONS for category in feature.categories
}


def feature(key: str) -> Optional[Feature]:
    return _BY_KEY.get(key)


def rule_features() -> List[Feature]:
    """A fresh instance of every feature, for one camera's rule engine. Instances are not
    shared because each one keeps its own timers."""
    return [cls() for cls in REGISTRY]


# -- what is installed ----------------------------------------------------

def model_available(model: str) -> bool:
    """Is the model file a feature needs present? "coco" is the general 80-class object
    model, "ocr" is the pair of text models, anything else is models/<model>.onnx plus
    models/<model>.names."""
    if model == "coco":
        return YoloOnnxDetector.available()
    if model == "ocr":
        return ocr_models_available()
    return custom_model_available(model)


def feature_status(entry) -> str:
    """Live status of a feature, given what is in models/. Takes a Feature or its key."""
    item = _BY_KEY[entry] if isinstance(entry, str) else entry
    return item.status_now(model_available)


def feature_note(entry, status: str) -> str:
    """Short badge text for the web page."""
    item = _BY_KEY[entry] if isinstance(entry, str) else entry
    if item.key == "weapon" and status == "partial":
        return "knife only, gun model needed"
    return {
        "partial": "detection only",
        "beta": "beta, rough accuracy",
        "needs_model": "needs model file",
        "planned": "coming soon",
    }.get(status, "")


def feature_catalog(enabled: Optional[Set[str]] = None) -> List[Dict]:
    """Every feature with its live status, for GET /features and the web page.

    Pass the set of features switched on for a camera and each entry also carries
    `missing_deps`: the detectors this rule needs that are switched off. A restricted-area
    rule with person detection off is the single most common "why is nothing happening?",
    so the answer is in the catalogue rather than in a support call."""
    catalog = []
    for item in _SINGLETONS:
        status = feature_status(item)
        catalog.append({**item.as_dict(), "status": status, "note": feature_note(item, status),
                        "default_on": item.default_on,
                        "missing_deps": missing_dependencies(item.key, enabled)})
    return catalog


def missing_dependencies(key: str, enabled: Optional[Set[str]]) -> List[str]:
    """Which of this feature's `depends_on` detectors are switched off.

    A rule reads boxes it does not produce: f03 restricted area needs person boxes, f14
    material movement needs object boxes. Switching the rule on without its detector is
    legal and silent, which looks exactly like a broken rule - so name it instead."""
    item = _BY_KEY.get(key)
    if item is None or enabled is None:
        return []
    return [dep for dep in item.depends_on if dep not in enabled]


def detector_features() -> List[str]:
    """Features that make something look at the pixels, i.e. the ones that cost CPU."""
    return [f.key for f in _SINGLETONS if f.kind in ("detector", "both")]


def rule_only_features() -> List[str]:
    """Features that are pure logic over boxes somebody else produced: nearly free."""
    return [f.key for f in _SINGLETONS if f.kind == "rule"]


_DEFAULT_FEATURES: Set[str] = {f.key for f in _SINGLETONS if f.default_on}


def default_features() -> Set[str]:
    """What a camera runs when it does not list its features: everything that works well
    enough to leave on unattended. Beta heuristics and face access are opt-in."""
    return set(_DEFAULT_FEATURES)


# -- validating what the caller asked for ---------------------------------

def validate_features(keys: Iterable[str]) -> Set[str]:
    """Normalise a list of feature keys. Raises ValueError for unknown or unbuilt ones."""
    result: Set[str] = set()
    for raw in keys:
        key = str(raw).strip()
        if not key:
            continue
        item = _BY_KEY.get(key)
        if item is None:
            raise ValueError(f"unknown feature '{key}'. Valid keys: {', '.join(FEATURE_KEYS)}")
        if item.status == "planned":
            raise ValueError(f"feature '{key}' ({item.name}) is not built yet")
        result.add(key)
    return result


def parse_feature_list(text: Optional[str]) -> Optional[Set[str]]:
    """'person,vehicle' -> {'person', 'vehicle'}; None or '' -> None (meaning all)."""
    if text is None or not text.strip():
        return None
    return validate_features(text.split(","))


# -- switching detections on and off --------------------------------------

def feature_for_category(category: str) -> str:
    return CATEGORY_FEATURE.get(category, "object_left_taken")


def filter_detections(detections: List[Detection], features: Optional[Set[str]]) -> List[Detection]:
    """Keep only detections whose feature switch is on. None means everything is on.
    A knife from the general object model passes when either Object Detection or
    Gun / Knife Detection is on."""
    if features is None:
        return list(detections)
    kept = []
    for det in detections:
        if feature_for_category(det.category) in features:
            kept.append(det)
        elif "weapon" in features and is_weapon_class(det.class_name):
            kept.append(det)
    return kept


__all__ = [
    "Feature", "Finding", "RuleContext", "ZoneDwell", "STATUSES", "KINDS",
    "missing_dependencies", "detector_features", "rule_only_features",
    "REGISTRY", "FEATURES", "FEATURE_KEYS", "CATEGORY_FEATURE",
    "feature", "rule_features", "feature_catalog", "feature_status", "feature_note",
    "model_available", "custom_model_available", "default_features",
    "validate_features", "parse_feature_list", "feature_for_category", "filter_detections",
    "is_weapon_class", "ppe_missing", "watch_hit", "ocr_models_available",
]
