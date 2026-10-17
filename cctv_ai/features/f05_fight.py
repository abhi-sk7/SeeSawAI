"""Feature 5 - Fight / Aggression Detection: unusual physical activity between people.

This is a heuristic, not a trained action model, so it is marked beta and stays off unless
you switch it on. What it looks for:

  * two person tracks close enough to touch, and
  * both of them *agitated* - the box travels a long path without getting anywhere
    (see Track.agitation in cctv_ai/tracking.py), which is what a scuffle looks like and
    what two people walking past each other does not, and
  * that state held for `fight_seconds` (default 1.5 s), so a stumble is not an alert.

Tune it per camera with `fight_sensitivity` (higher = fires more easily) and `fight_seconds`.
A real product replaces this with an action-recognition model over a clip of frames; the
upgrade path is in the README.
"""
from __future__ import annotations

from typing import Dict, List, Set, Tuple

from .base import Feature, Finding, RuleContext, touching

BASE_AGITATION = 0.55   # diagonals per second of "going nowhere fast", at sensitivity 1.0


class FightAggression(Feature):
    key = "fight"
    number = 5
    name = "Fight / Aggression Detection"
    description = "Two people close together, both thrashing about, for more than a second"
    kind = "rule"
    depends_on = ('person',)
    needs = ("person detection", "switch it on per camera: it is a heuristic")
    scope = ("live",)
    status = "beta"
    default_on = False
    alert_types = ("fight",)
    detector_hint = "rule only, uses Track.agitation()"

    def __init__(self):
        self._since: Dict[Tuple[int, int], float] = {}

    def check(self, ctx: RuleContext) -> List[Finding]:
        people = ctx.people
        if len(people) < 2:
            self._since.clear()
            return []

        window = max(0.5, ctx.rules.fight_seconds)
        threshold = BASE_AGITATION / max(0.2, ctx.rules.fight_sensitivity)
        found: List[Finding] = []
        seen_pairs: Set[Tuple[int, int]] = set()

        for i, first in enumerate(people):
            for second in people[i + 1:]:
                if not touching(first, second):
                    continue
                pair = (min(first.track_id, second.track_id), max(first.track_id, second.track_id))
                seen_pairs.add(pair)
                # both have to be agitated: one person waving at a calm one is not a fight
                score = min(first.agitation(window), second.agitation(window))
                if score < threshold:
                    self._since.pop(pair, None)
                    continue
                since = self._since.setdefault(pair, ctx.now)
                held = ctx.now - since
                if held < ctx.rules.fight_seconds:
                    continue
                box = [
                    min(first.bbox[0], second.bbox[0]), min(first.bbox[1], second.bbox[1]),
                    max(first.bbox[2], second.bbox[2]), max(first.bbox[3], second.bbox[3]),
                ]
                found.append(Finding(
                    type="fight",
                    severity="critical",
                    message=f"Possible fight between #{pair[0]} and #{pair[1]} "
                            f"({held:.1f}s of struggling, score {score:.2f})",
                    track=first,
                    bbox=box,
                    extra={"pair": list(pair), "score": round(score, 3)},
                ))
        for pair in list(self._since):
            if pair not in seen_pairs:
                del self._since[pair]
        return found

    def prune(self, alive: Set[int]) -> None:
        self._since = {p: t for p, t in self._since.items() if p[0] in alive and p[1] in alive}

    def reset(self) -> None:
        self._since.clear()
