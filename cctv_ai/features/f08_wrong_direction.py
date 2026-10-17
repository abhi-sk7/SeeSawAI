"""Feature 8 - Wrong Direction: a person or vehicle going against the allowed flow.

Set the allowed direction once with `py draw_zones.py <source> --camera cam1 --kind direction`:
click where people come from, then where they go. It is stored in cameras.json as

    "direction": {"allowed": [dx, dy], "min_travel": 0.15, "window_seconds": 3,
                  "classes": ["person"]}

These are image coordinates, so x grows to the right and y grows *downwards*. The rule waits
for real travel (`min_travel` as a fraction of the frame width) before judging anything,
otherwise someone shuffling on the spot would trip it. It fires when the movement is more
than 120 degrees away from the allowed direction. `classes` is optional and narrows it to,
say, vehicles only.
"""
from __future__ import annotations

import math
from typing import List

from .base import Feature, Finding, RuleContext

AGAINST_COS = -0.5   # cos(120 degrees): anything further round than this is the wrong way


class WrongDirection(Feature):
    key = "wrong_direction"
    number = 8
    name = "Wrong Direction"
    description = "Person or vehicle moving against the allowed direction"
    kind = "rule"
    depends_on = ('person', 'vehicle',)
    needs = ("person or vehicle detection", "a 'direction' entry for the camera")
    scope = ("live",)
    status = "available"
    alert_types = ("wrong_direction",)
    detector_hint = "rule only, uses Track.displacement()"

    def check(self, ctx: RuleContext) -> List[Finding]:
        cfg = ctx.rules.direction
        if not cfg or not cfg.get("allowed"):
            return []
        ax, ay = float(cfg["allowed"][0]), float(cfg["allowed"][1])
        norm = math.hypot(ax, ay)
        if norm == 0:
            return []
        ax, ay = ax / norm, ay / norm
        min_travel = ctx.fraction_of_width(float(cfg.get("min_travel", 0.15)))
        window = float(cfg.get("window_seconds", 3.0))
        only = set(cfg.get("classes") or ())

        found: List[Finding] = []
        for track in ctx.tracks:
            if only and track.class_name not in only:
                continue
            dx, dy, dt = track.displacement(window)
            distance = math.hypot(dx, dy)
            if dt <= 0 or distance < min_travel:
                continue
            if (dx * ax + dy * ay) / distance < AGAINST_COS:
                found.append(Finding(
                    type="wrong_direction",
                    severity="medium",
                    message=f"{track.class_name.title()} #{track.track_id} moving against the allowed direction",
                    track=track,
                ))
        return found
