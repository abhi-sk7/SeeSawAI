"""Feature 15 - Gun / Knife Detection (the one added on top of the original fourteen).

Where the boxes come from:

  * knives    the COCO object model already has a 'knife' class, so models/*.onnx is enough
  * guns      no public general-purpose model has them; train one and drop it in as
              models/weapon.onnx + models/weapon.names (see README, "Train your own detector")

That is why the status can be "partial": knives only, gun model still missing.

`is_weapon_class` is the single place that decides whether a label counts as a weapon, and it
ignores spelling and separators so 'Hand-Gun', 'hand_gun' and 'handgun' all match. It is used
here and by filter_detections, so a knife spotted by the general object model still passes the
switch when only this feature is on.

There is no confirmation delay and no waiting: a weapon alerts on the first sighting, at
critical severity, with a short cooldown.
"""
from __future__ import annotations

from typing import Callable, List

from .base import Feature, Finding, RuleContext

WEAPON_CLASSES = {"knife", "gun", "pistol", "handgun", "rifle", "shotgun", "revolver", "firearm",
                  "weapon", "machete", "sword"}
WEAPON_COOLDOWN = 10.0


def is_weapon_class(class_name: str) -> bool:
    """'Knife', 'hand_gun', 'Hand-Gun' and 'handgun' all count."""
    compact = "".join(ch for ch in class_name.lower() if ch.isalnum())
    return compact in WEAPON_CLASSES


class WeaponDetection(Feature):
    key = "weapon"
    number = 15
    name = "Gun / Knife Detection"
    description = "Knives come from the object model; guns need a trained weapon model. Alerts immediately"
    kind = "both"
    needs = ("object model (knife)", "models/weapon.onnx + models/weapon.names (guns)")
    scope = ("image", "live")
    status = "needs_model"
    model = "weapon"
    categories = ("weapon",)
    alert_types = ("weapon",)
    detector_hint = "detectors/yolo_onnx.py: COCO knife, plus a trained models/weapon.onnx"

    def status_now(self, model_available: Callable[[str], bool]) -> str:
        if model_available("weapon"):
            return "available"
        return "partial" if model_available("coco") else "needs_model"   # knives only

    def check(self, ctx: RuleContext) -> List[Finding]:
        found: List[Finding] = []
        for track in ctx.tracks:
            if track.category != "weapon" and not is_weapon_class(track.class_name):
                continue
            found.append(Finding(
                type="weapon",
                severity="critical",
                message=f"Weapon detected: {track.class_name} (#{track.track_id}, "
                        f"{track.confidence:.0%} sure)",
                track=track,
                cooldown=WEAPON_COOLDOWN,
            ))
        return found
