"""Feature 6 - Fire / Smoke Detection.

Two detectors can feed this feature, and the better one wins when it is installed:

  1. models/fire_smoke.onnx + models/fire_smoke.names - a model you trained (see README).
     Best accuracy; the feature then reports status "available".
  2. cctv_ai/detectors/fire_smoke_cv.py - the built-in colour-and-flicker detector. No
     model file, no download, cheap enough for a weak CPU. Status stays "beta" because it
     is classical computer vision: a bright orange light that also flickers can fool it.

The rule below is the same either way: a fire or smoke region has to survive CONFIRM_HITS
rounds of detection before it alerts, so one odd frame stays quiet. Fire is critical, smoke
is high, and both use a short cooldown because a real fire is worth repeating.
"""
from __future__ import annotations

from typing import Callable, List

from .base import Feature, Finding, RuleContext

CONFIRM_HITS = 3          # detection rounds the region must persist before alerting
FIRE_COOLDOWN = 15.0      # seconds; shorter than the default, a fire is worth repeating
SMOKE_WORDS = ("smoke", "haze", "fog")


def is_smoke(class_name: str) -> bool:
    label = class_name.lower()
    return any(word in label for word in SMOKE_WORDS)


class FireSmokeDetection(Feature):
    key = "fire_smoke"
    number = 6
    name = "Fire / Smoke Detection"
    description = "Flames or smoke anywhere in view; alerts as soon as the region is confirmed"
    kind = "both"
    needs = ("built in: colour + flicker", "models/fire_smoke.onnx + fire_smoke.names for best accuracy")
    scope = ("image", "live")
    status = "beta"
    model = "fire_smoke"
    categories = ("fire_smoke",)
    alert_types = ("fire_smoke",)
    detector_hint = "detectors/fire_smoke_cv.py, or a trained models/fire_smoke.onnx"

    def status_now(self, model_available: Callable[[str], bool]) -> str:
        # the built-in colour detector always works; the trained model is the upgrade
        return "available" if model_available("fire_smoke") else "beta"

    def check(self, ctx: RuleContext) -> List[Finding]:
        found: List[Finding] = []
        for track in ctx.of_category("fire_smoke"):
            if track.hits < CONFIRM_HITS:
                continue
            smoke = is_smoke(track.class_name)
            found.append(Finding(
                type="fire_smoke",
                severity="high" if smoke else "critical",
                message=f"{track.class_name.replace('_', ' ').title()} detected "
                        f"(#{track.track_id}, {track.confidence:.0%} sure)",
                track=track,
                cooldown=FIRE_COOLDOWN,
            ))
        return found
