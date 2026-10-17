"""Feature 3 - Restricted Area Entry: somebody walked into a prohibited zone.

Draw the area once with `py draw_zones.py <source> --camera cam1 --name gate --kind restricted`
and it lands in cameras.json. The rule fires the moment a person's feet are inside the
polygon; the cooldown stops it repeating while they stand there.

Feet, not the box centre, because a person leaning over a fence still stands outside it.
"""
from __future__ import annotations

from typing import List, Set

from .base import Feature, Finding, RuleContext, ZoneDwell


class RestrictedAreaEntry(Feature):
    key = "restricted_area"
    number = 3
    name = "Restricted Area Entry"
    description = "Someone walks into a zone marked restricted"
    kind = "rule"
    depends_on = ('person',)
    needs = ("person detection", "a zone of kind 'restricted'")
    scope = ("live",)
    status = "available"
    alert_types = ("restricted_area",)
    detector_hint = "rule only, on top of person boxes"

    def __init__(self):
        self.dwell = ZoneDwell()

    def check(self, ctx: RuleContext) -> List[Finding]:
        found: List[Finding] = []
        for zone in ctx.zones("restricted"):
            for person in ctx.people:
                inside = ctx.inside(zone, person)
                self.dwell.update(person, zone, inside, ctx.now)
                if inside:
                    found.append(Finding(
                        type="restricted_area",
                        severity="high",
                        message=f"Person #{person.track_id} entered restricted zone '{zone.name}'",
                        track=person,
                        zone=zone.name,
                    ))
        return found

    def prune(self, alive: Set[int]) -> None:
        self.dwell.prune(alive)

    def reset(self) -> None:
        self.dwell.clear()
