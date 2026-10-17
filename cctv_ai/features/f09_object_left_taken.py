"""Feature 9 - Object Detection (left behind / taken away): a bag or package appears,
is abandoned, or disappears while somebody is standing next to it.

Boxes come from the COCO model (backpack, handbag, suitcase, bottle, laptop, ...), so this
needs models/*.onnx installed. On top of the boxes two rules run:

  object_left   a bag has not moved for `object_left_seconds` and no person is within
                `object_near_person` of it -> somebody walked off and left it.
  object_taken  a bag that had been sitting still disappears from view while a person was
                next to it a moment ago -> somebody picked it up and carried it off.

Both thresholds are per camera in cameras.json. `object_near_person` is a fraction of the
frame width, so it does not have to be retuned when the resolution changes.
"""
from __future__ import annotations

from typing import Dict, List, Set

from .base import Feature, Finding, RuleContext, near
from ..tracking import Track

STILL_SPEED = 0.06       # box diagonals per second below which an object counts as parked
SETTLE_SECONDS = 3.0     # it has to sit still this long before "taken" can apply to it


class ObjectLeftOrTaken(Feature):
    key = "object_left_taken"
    number = 9
    name = "Object Detection (left behind / taken)"
    description = "Bags and packages; alerts when one is abandoned or carried away"
    kind = "both"
    depends_on = ('person',)
    needs = ("object model (models/*.onnx)",)
    scope = ("image", "live")
    status = "needs_model"
    model = "coco"
    categories = ("bag", "object")
    alert_types = ("object_left", "object_taken")
    detector_hint = "detectors/yolo_onnx.py (BAG_CLASSES and LIVE_CLASSES)"

    def __init__(self):
        self._still_since: Dict[int, float] = {}   # track id -> when it stopped moving
        self._last_seen: Dict[int, Track] = {}     # parked objects, for the "taken" check
        self._person_near: Dict[int, float] = {}   # track id -> when a person was last beside it

    def check(self, ctx: RuleContext) -> List[Finding]:
        objects = ctx.of_category("bag", "object")
        people = ctx.people
        reach = ctx.fraction_of_width(ctx.rules.object_near_person)
        alive = {t.track_id for t in objects}
        found: List[Finding] = []

        for obj in objects:
            companion = min((near(obj, p) for p in people), default=None)
            if companion is not None and companion <= reach:
                self._person_near[obj.track_id] = ctx.now

            if obj.speed(2.0) > STILL_SPEED:
                self._still_since.pop(obj.track_id, None)
                self._last_seen.pop(obj.track_id, None)
                continue

            parked_for = ctx.now - self._still_since.setdefault(obj.track_id, ctx.now)
            if parked_for >= SETTLE_SECONDS:
                self._last_seen[obj.track_id] = obj
            if parked_for >= ctx.rules.object_left_seconds and (companion is None or companion > reach):
                found.append(Finding(
                    type="object_left",
                    severity="high",
                    message=f"{obj.class_name.title()} #{obj.track_id} left unattended "
                            f"for {parked_for:.0f}s",
                    track=obj,
                ))

        found += self._taken(ctx, alive)
        return found

    def _taken(self, ctx: RuleContext, alive: Set[int]) -> List[Finding]:
        """A parked object that vanished while somebody was beside it was carried off."""
        found: List[Finding] = []
        for track_id, obj in list(self._last_seen.items()):
            if track_id in alive:
                continue
            self._last_seen.pop(track_id, None)
            self._still_since.pop(track_id, None)
            beside = self._person_near.pop(track_id, None)
            if beside is not None and ctx.now - beside <= 3.0:
                found.append(Finding(
                    type="object_taken",
                    severity="medium",
                    message=f"{obj.class_name.title()} #{track_id} was picked up and taken away",
                    track=obj,
                ))
        return found

    def prune(self, alive: Set[int]) -> None:
        self._person_near = {k: v for k, v in self._person_near.items() if k in alive or k in self._last_seen}

    def reset(self) -> None:
        self._still_since.clear()
        self._last_seen.clear()
        self._person_near.clear()
