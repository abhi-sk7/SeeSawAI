"""Per-camera settings: which features are on, the zones, the thresholds — and cameras.json.

CameraRules is one camera's configuration. It comes from cameras.json, from POST /cameras
or from the web page toggles, and it is the only thing a feature rule is allowed to read
its thresholds from.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from .zones import Zone


@dataclass
class CameraRules:
    camera_id: str = "cam"
    zones: List[Zone] = field(default_factory=list)
    # f04 loitering
    loiter_seconds: float = 30.0
    loiter_radius: float = 0.15       # fraction of frame width, only used without a loiter zone
    # f10 crowd
    crowd_limit: int = 5
    crowd_min_hits: int = 3
    # f08 wrong direction: {"allowed": [dx, dy], "min_travel": 0.15, "window_seconds": 3}
    direction: Optional[Dict[str, Any]] = None
    # f09 object left behind / taken
    object_left_seconds: float = 25.0
    object_near_person: float = 0.12  # fraction of frame width that counts as "someone is with it"
    # f05 fight / aggression
    fight_seconds: float = 1.5
    fight_sensitivity: float = 1.0    # >1 = fires more easily, <1 = stricter
    # f07 PPE. `ppe_required` is the camera's decision and not the model's: a PPE model
    # trained on a public dataset knows masks and gloves, and a construction site mandates
    # neither - alerting on every bare hand would bury the helmet alerts that matter. Items
    # the model knows but the site does not require are still drawn, never alerted on.
    ppe_required: List[str] = field(default_factory=lambda: ["helmet", "vest"])
    # Rounds a violation must survive before it alerts. None means "let the rule decide",
    # which is 1 for a model that labels a bare head itself and 3 for anything inferred.
    ppe_confirm_rounds: Optional[int] = None
    ppe_repeat_limit: int = 3         # violations by one worker before it becomes critical
    # f13 human activity
    run_speed: float = 0.55           # box diagonals per second that counts as running
    fall_seconds: float = 1.2         # a wide, low box held this long counts as a fall
    # f16 text / OCR: words that raise an alert when the camera reads them
    watch_text: List[str] = field(default_factory=list)
    # every alert type
    cooldown_seconds: float = 30.0
    features: Optional[Set[str]] = None  # enabled feature keys, None = every built feature

    def enabled(self, feature: str) -> bool:
        """Is this feature key switched on? No list at all means the default set, which
        leaves the beta heuristics and face access off until they are asked for."""
        if self.features is not None:
            return feature in self.features
        from .features import default_features   # imported here: features/ imports this file
        return feature in default_features()

    def zones_of(self, kind: str) -> List[Zone]:
        return [z for z in self.zones if z.kind == kind]

    @classmethod
    def from_dict(cls, d: Optional[dict], camera_id: Optional[str] = None) -> "CameraRules":
        d = dict(d or {})
        features = d.get("features")
        return cls(
            camera_id=camera_id or str(d.get("camera_id", "cam")),
            zones=[Zone.from_dict(z) for z in d.get("zones", [])],
            loiter_seconds=float(d.get("loiter_seconds", 30.0)),
            loiter_radius=float(d.get("loiter_radius", 0.15)),
            crowd_limit=int(d.get("crowd_limit", 5)),
            crowd_min_hits=int(d.get("crowd_min_hits", 3)),
            direction=d.get("direction") or None,
            object_left_seconds=float(d.get("object_left_seconds", 25.0)),
            object_near_person=float(d.get("object_near_person", 0.12)),
            fight_seconds=float(d.get("fight_seconds", 1.5)),
            fight_sensitivity=float(d.get("fight_sensitivity", 1.0)),
            ppe_required=[str(i) for i in (d.get("ppe_required") or ["helmet", "vest"])],
            ppe_confirm_rounds=(int(d["ppe_confirm_rounds"])
                                if d.get("ppe_confirm_rounds") is not None else None),
            ppe_repeat_limit=int(d.get("ppe_repeat_limit", 3)),
            run_speed=float(d.get("run_speed", 0.55)),
            fall_seconds=float(d.get("fall_seconds", 1.2)),
            watch_text=[str(w) for w in (d.get("watch_text") or [])],
            cooldown_seconds=float(d.get("cooldown_seconds", 30.0)),
            features=set(str(f) for f in features) if features is not None else None,
        )

    def as_dict(self) -> dict:
        return {
            "camera_id": self.camera_id,
            "zones": [z.as_dict() for z in self.zones],
            "loiter_seconds": self.loiter_seconds,
            "loiter_radius": self.loiter_radius,
            "crowd_limit": self.crowd_limit,
            "crowd_min_hits": self.crowd_min_hits,
            "direction": self.direction,
            "object_left_seconds": self.object_left_seconds,
            "object_near_person": self.object_near_person,
            "fight_seconds": self.fight_seconds,
            "fight_sensitivity": self.fight_sensitivity,
            "ppe_required": list(self.ppe_required),
            "ppe_confirm_rounds": self.ppe_confirm_rounds,
            "ppe_repeat_limit": self.ppe_repeat_limit,
            "run_speed": self.run_speed,
            "fall_seconds": self.fall_seconds,
            "watch_text": list(self.watch_text),
            "cooldown_seconds": self.cooldown_seconds,
            "features": sorted(self.features) if self.features is not None else None,
        }


def load_cameras_config(path: str | Path) -> List[dict]:
    """Read cameras.json and validate every entry. Returns the list of camera dicts."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    cameras = data if isinstance(data, list) else data.get("cameras", [])
    for cam in cameras:
        if "camera_id" not in cam or "source" not in cam:
            raise ValueError("each camera entry needs 'camera_id' and 'source'")
        CameraRules.from_dict(cam.get("rules"), str(cam["camera_id"]))
    return cameras


def save_cameras_config(path: str | Path, cameras: List[dict]) -> None:
    Path(path).write_text(json.dumps({"cameras": cameras}, indent=2), encoding="utf-8")
