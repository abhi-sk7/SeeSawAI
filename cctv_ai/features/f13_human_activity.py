"""Feature 13 - Human Activity Detection: what each person is doing.

Every tracked person gets one of four labels, worked out from the box alone, and the label is
written onto the track so it shows up next to the id in the video and in the API:

  standing   barely moving
  walking    moving at a normal pace
  running    net movement above `run_speed` box diagonals per second
  fallen     the box is wider than it is tall, held for `fall_seconds`
             (a standing person's box is tall and narrow; a person on the ground is not)

Alerts: running is medium, a fall is critical, since a fall in a factory or a corridor is
the one activity somebody has to react to. Standing and walking are labels only.

This is geometry, not a trained action model, so it is beta and off by default. It cannot
tell running from a fast bicycle, and a person crouching to pick something up can read as a
fall. A proper version uses pose estimation (for example OpenCV's MoveNet) or an action model
over a clip of frames.
"""
from __future__ import annotations

from typing import Dict, List, Set

from .base import Feature, Finding, RuleContext

STAND_SPEED = 0.08       # below this, in diagonals per second, they are standing still
FALLEN_RATIO = 1.15      # box width / height above which the person is probably on the ground


class HumanActivity(Feature):
    key = "human_activity"
    number = 13
    name = "Human Activity Detection"
    description = "Labels each person standing, walking, running or fallen; alerts on running and falls"
    kind = "rule"
    depends_on = ('person',)
    needs = ("person detection", "switch it on per camera: it is geometry, not a trained model")
    scope = ("live",)
    status = "beta"
    default_on = False
    alert_types = ("running", "fall")
    detector_hint = "rule only, uses Track.speed() and the box shape"

    def __init__(self):
        self._wide_since: Dict[int, float] = {}

    def check(self, ctx: RuleContext) -> List[Finding]:
        found: List[Finding] = []
        for person in ctx.people:
            x1, y1, x2, y2 = person.bbox
            width, height = max(1, x2 - x1), max(1, y2 - y1)
            speed = person.speed(1.0)

            if width / height >= FALLEN_RATIO:
                since = self._wide_since.setdefault(person.track_id, ctx.now)
                down_for = ctx.now - since
            else:
                self._wide_since.pop(person.track_id, None)
                down_for = 0.0

            if down_for >= ctx.rules.fall_seconds:
                person.activity = "fallen"
                found.append(Finding(
                    type="fall",
                    severity="critical",
                    message=f"Person #{person.track_id} appears to be on the ground ({down_for:.0f}s)",
                    track=person,
                ))
            elif speed >= ctx.rules.run_speed:
                person.activity = "running"
                found.append(Finding(
                    type="running",
                    severity="medium",
                    message=f"Person #{person.track_id} is running ({speed:.1f} body lengths/s)",
                    track=person,
                ))
            elif speed >= STAND_SPEED:
                person.activity = "walking"
            else:
                person.activity = "standing"
        return found

    def prune(self, alive: Set[int]) -> None:
        self._wide_since = {k: v for k, v in self._wide_since.items() if k in alive}

    def reset(self) -> None:
        self._wide_since.clear()
