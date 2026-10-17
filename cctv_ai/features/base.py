"""What every feature file in this folder looks like.

One file per product feature, named f<number>_<key>.py. Each file defines a single
`Feature` subclass and holds *everything* about that feature:

  * the catalogue entry the web page and GET /features show (name, description, needs)
  * which detector output it owns (`categories`), so switching the feature off also
    switches those boxes off
  * which model file it needs, if any (`model`)
  * its rule: `check(ctx)` looks at the tracked objects and returns Findings

A Finding becomes an Alert (see cctv_ai/alerts.py). The rule engine
(cctv_ai/rule_engine.py) creates one instance of each Feature per camera, so a feature may
keep per-camera state (timers, counters) on `self`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

from ..camera_config import CameraRules
from ..tracking import Track
from ..zones import Zone

# available   works right now, nothing to install
# beta        works, but it is a heuristic: expect some false alarms, so it is off by default
# partial     part of the feature works (for example faces are found but not recognised)
# needs_model works as soon as the model file named in `needs` is in models/
# planned     not written yet
STATUSES = ("available", "beta", "partial", "needs_model", "planned")

# What kind of thing a feature is. This is the distinction that confuses everybody the first
# time they read the list, so it is a field rather than a paragraph in the README:
#
#   detector  it adds a kind of box to the picture, so something has to look at the pixels and
#             it costs real CPU. It raises no alert on its own - a person merely being in view
#             is not an incident. f01 person, f02 vehicle, f12 face.
#   rule      it adds no boxes and costs almost nothing. It reads the boxes a detector already
#             produced, plus their history and the camera's zones, and decides when something
#             is worth telling somebody about. f03 restricted area is person boxes + a polygon;
#             f04 loitering is person boxes + a clock. Switch off the detector it depends on
#             and the rule goes silent.
#   both      it brings its own detector *and* a rule on top. f06 fire/smoke finds flames and
#             then insists they persist; f15 weapon finds a knife and alerts on every one.
KINDS = ("detector", "rule", "both")


@dataclass
class RuleContext:
    """Everything a feature rule may look at for one round of detection."""

    camera_id: str
    rules: CameraRules
    tracks: List[Track]
    frame_shape: Tuple[int, int]          # (height, width) of the frame the boxes came from
    now: float                            # pipeline clock, seconds
    frame: Optional[np.ndarray] = None    # the current frame, for rules that need pixels

    @property
    def height(self) -> int:
        return int(self.frame_shape[0])

    @property
    def width(self) -> int:
        return int(self.frame_shape[1])

    def of_category(self, *categories: str) -> List[Track]:
        wanted = set(categories)
        return [t for t in self.tracks if t.category in wanted]

    @property
    def people(self) -> List[Track]:
        # the class name counts too, so a person found by a custom model that files its
        # detections under its own category is still a person to every rule here
        return [t for t in self.tracks if t.category == "person" or t.class_name == "person"]

    def zones(self, kind: str) -> List[Zone]:
        return self.rules.zones_of(kind)

    def inside(self, zone: Zone, track: Track) -> bool:
        """True when the track's feet are inside the zone."""
        fx, fy = track.foot
        return zone.contains(fx, fy, self.width, self.height)

    def fraction_of_width(self, fraction: float) -> float:
        return float(fraction) * self.width


@dataclass
class Finding:
    """A rule fired. The engine turns this into an Alert and applies the cooldown."""

    type: str
    severity: str                         # low, medium, high, critical
    message: str
    track: Optional[Track] = None
    zone: Optional[str] = None
    bbox: Optional[List[int]] = None
    cooldown: Optional[float] = None      # seconds; None = the camera's cooldown_seconds
    extra: Dict[str, Any] = field(default_factory=dict)


class ZoneDwell:
    """Remembers when each track entered each zone, so a rule can ask "for how long?".

    Used by f03 (restricted area), f04 (loitering) and f11 (industrial safety).
    """

    def __init__(self):
        self._since: Dict[Tuple[int, str], float] = {}

    def update(self, track: Track, zone: Zone, inside: bool, now: float) -> Optional[float]:
        """Returns the seconds spent inside, or None when the track is outside the zone."""
        key = (track.track_id, zone.name)
        if not inside:
            self._since.pop(key, None)
            return None
        since = self._since.setdefault(key, now)
        return now - since

    def prune(self, alive: Set[int]) -> None:
        self._since = {k: v for k, v in self._since.items() if k[0] in alive}

    def clear(self) -> None:
        self._since = {}


class Feature:
    """One of the platform's features. Subclass it in an f<number>_<key>.py file."""

    key: str = ""
    number: int = 0
    name: str = ""
    description: str = ""
    kind: str = "rule"                    # "detector", "rule" or "both" - see KINDS above
    depends_on: Sequence[str] = ()        # feature keys whose boxes this rule reads
    needs: Sequence[str] = ()             # human-readable prerequisites, shown in the UI
    scope: Sequence[str] = ("live",)      # "image" (single photo) and/or "live" (video/camera)
    status: str = "available"
    model: Optional[str] = None           # "coco" or a models/<name>.onnx + <name>.names pair
    categories: Sequence[str] = ()        # Detection.category values this feature switches on
    alert_types: Sequence[str] = ()       # Alert.type values it can raise ((),  = no alerts)
    default_on: bool = True               # on for a camera that does not list its features
    detector_hint: str = ""               # which file does the actual looking, for the README

    # -- catalogue ---------------------------------------------------------

    def status_now(self, model_available: Callable[[str], bool]) -> str:
        """Status given what is installed. `model_available("coco")` and
        `model_available("ppe")` answer whether that model file is present."""
        if self.model:
            return "available" if model_available(self.model) else "needs_model"
        return self.status

    def as_dict(self) -> Dict[str, Any]:
        return {
            "key": self.key,
            "number": self.number,
            "name": self.name,
            "description": self.description,
            "kind": self.kind,
            "depends_on": list(self.depends_on),
            "needs": list(self.needs),
            "scope": list(self.scope),
            "status": self.status,
            "model": self.model,
            "categories": list(self.categories),
            "alert_types": list(self.alert_types),
            "file": f"cctv_ai/features/f{self.number:02d}_{self.key}.py",
            "detector": self.detector_hint,
        }

    # -- the rule ----------------------------------------------------------

    def check(self, ctx: RuleContext) -> List[Finding]:
        """Look at the tracked objects and report what happened. Features that only need a
        detector (person, vehicle, face) have no rule and return nothing."""
        return []

    def prune(self, alive: Set[int]) -> None:
        """Drop state for track ids that no longer exist."""

    def reset(self) -> None:
        """Forget all state (used when a camera restarts)."""


def near(a: Track, b: Track) -> float:
    """Centre-to-centre distance between two tracks, in pixels."""
    ax, ay = a.centroid
    bx, by = b.centroid
    return float(np.hypot(ax - bx, ay - by))


def touching(a: Track, b: Track, slack: float = 0.6) -> bool:
    """True when two boxes overlap or sit within `slack` of a box diagonal of each other."""
    from ..detectors.base import box_iou
    if box_iou(a.bbox, b.bbox) > 0.05:
        return True
    reach = slack * max(a.diagonal, b.diagonal)
    return near(a, b) <= reach
