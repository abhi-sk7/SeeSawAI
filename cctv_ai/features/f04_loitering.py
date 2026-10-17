"""Feature 4 - Loitering Detection: somebody has been standing in one place too long.

Two ways to measure it, and the first one that applies wins:

  1. Zones of kind 'loiter'  - the timer starts when they step in, and the alert fires
     after `loiter_seconds` inside it. Use this at an entrance or an ATM.
  2. No loiter zone at all   - anywhere in the frame counts: the alert fires when a person
     stays within `loiter_radius` (a fraction of the frame width) of one spot for
     `loiter_seconds`. Use this for an empty yard at night.

Both thresholds are per camera, in cameras.json.
"""
from __future__ import annotations

from typing import List, Set

from .base import Feature, Finding, RuleContext, ZoneDwell


class LoiteringDetection(Feature):
    key = "loitering"
    number = 4
    name = "Loitering Detection"
    description = "A person stays unusually long in one place"
    kind = "rule"
    depends_on = ('person',)
    needs = ("person detection",)
    scope = ("live",)
    status = "available"
    alert_types = ("loitering",)
    detector_hint = "rule only, uses each track's position history"

    def __init__(self):
        self.dwell = ZoneDwell()

    def check(self, ctx: RuleContext) -> List[Finding]:
        limit = ctx.rules.loiter_seconds
        if limit <= 0:
            return []
        zones = ctx.zones("loiter")
        return self._in_zones(ctx, zones, limit) if zones else self._anywhere(ctx, limit)

    def _in_zones(self, ctx: RuleContext, zones, limit: float) -> List[Finding]:
        found: List[Finding] = []
        for zone in zones:
            for person in ctx.people:
                waited = self.dwell.update(person, zone, ctx.inside(zone, person), ctx.now)
                if waited is not None and waited >= limit:
                    found.append(Finding(
                        type="loitering",
                        severity="medium",
                        message=f"Person #{person.track_id} loitering in '{zone.name}' for {waited:.0f}s",
                        track=person,
                        zone=zone.name,
                    ))
        return found

    def _anywhere(self, ctx: RuleContext, limit: float) -> List[Finding]:
        radius_px = ctx.fraction_of_width(ctx.rules.loiter_radius)
        found: List[Finding] = []
        for person in ctx.people:
            covered, radius = person.travel_span(limit)
            if covered >= limit and radius <= radius_px:
                found.append(Finding(
                    type="loitering",
                    severity="medium",
                    message=f"Person #{person.track_id} standing in the same spot for {covered:.0f}s",
                    track=person,
                ))
        return found

    def prune(self, alive: Set[int]) -> None:
        self.dwell.prune(alive)

    def reset(self) -> None:
        self.dwell.clear()
