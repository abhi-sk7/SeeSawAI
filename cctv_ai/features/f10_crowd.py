"""Feature 10 - Crowd Detection: too many people in one area.

Counts the people whose feet are inside any zone of kind 'crowd'. With no crowd zone drawn
it counts everybody in the frame instead, which is the sensible default for a small room or
a single doorway.

`crowd_min_hits` is what keeps it honest: the count has to stay over `crowd_limit` for that
many detection rounds in a row before it alerts, so one bad frame where the detector doubled
somebody up does not set the alarm off.
"""
from __future__ import annotations

from typing import List

from .base import Feature, Finding, RuleContext


class CrowdDetection(Feature):
    key = "crowd"
    number = 10
    name = "Crowd Detection"
    description = "More people than the limit in one area, held for several detection rounds"
    kind = "rule"
    depends_on = ('person',)
    needs = ("person detection",)
    scope = ("live",)
    status = "available"
    alert_types = ("crowd",)
    detector_hint = "rule only, counts person tracks"

    def __init__(self):
        self._hits = 0

    def check(self, ctx: RuleContext) -> List[Finding]:
        limit = ctx.rules.crowd_limit
        if limit <= 0:
            self._hits = 0
            return []

        zones = ctx.zones("crowd")
        if zones:
            count = sum(1 for p in ctx.people if any(ctx.inside(z, p) for z in zones))
            where = ",".join(z.name for z in zones)
        else:
            count = len(ctx.people)
            where = None

        if count < limit:
            self._hits = 0
            return []
        self._hits += 1
        if self._hits < ctx.rules.crowd_min_hits:
            return []
        return [Finding(
            type="crowd",
            severity="high",
            message=f"Crowd of {count} people (limit {limit})",
            zone=where,
        )]

    def reset(self) -> None:
        self._hits = 0
