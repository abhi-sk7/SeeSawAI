"""Feature 11 - Industrial Safety: a person inside a machine's danger zone.

Same mechanism as Restricted Area Entry (f03) but for zones of kind 'danger', and at
critical severity, because a press or a conveyor does not wait. Draw the zone with

    py draw_zones.py <source> --camera cam1 --name press_2 --kind danger

It reports how long they have been in there, which is what an incident report wants.
"""
from __future__ import annotations

from typing import List, Set

from .base import Feature, Finding, RuleContext, ZoneDwell


class IndustrialSafety(Feature):
    key = "industrial_safety"
    number = 11
    name = "Industrial Safety"
    description = "A person steps inside a machine danger zone"
    kind = "rule"
    depends_on = ('person',)
    needs = ("person detection", "a zone of kind 'danger'")
    scope = ("live",)
    status = "available"
    alert_types = ("industrial_safety",)
    detector_hint = "rule only, on top of person boxes"

    def __init__(self):
        self.dwell = ZoneDwell()

    def check(self, ctx: RuleContext) -> List[Finding]:
        found: List[Finding] = []
        for zone in ctx.zones("danger"):
            for person in ctx.people:
                inside = ctx.inside(zone, person)
                waited = self.dwell.update(person, zone, inside, ctx.now)
                if not inside:
                    continue
                held = f" for {waited:.0f}s" if waited and waited >= 1 else ""
                found.append(Finding(
                    type="industrial_safety",
                    severity="critical",
                    message=f"Person #{person.track_id} inside danger zone '{zone.name}'{held}",
                    track=person,
                    zone=zone.name,
                ))
        return found

    def prune(self, alive: Set[int]) -> None:
        self.dwell.prune(alive)

    def reset(self) -> None:
        self.dwell.clear()
