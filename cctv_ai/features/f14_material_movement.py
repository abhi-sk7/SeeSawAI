"""Feature 14 - Material Movement Detection: goods entering or leaving a marked area.

Draw the store, the loading bay or the gate as a zone of kind 'material':

    py draw_zones.py <source> --camera cam1 --name loading_bay --kind material

Then every tracked object that is not a person or a vehicle (bags, boxes, packages, whatever
the object model recognises) is watched as it crosses the boundary. Crossing in raises
material_in, crossing out raises material_out, and the running totals per zone are kept in
`self.totals` so a shift report can read "14 in, 9 out".

Out is the interesting direction: goods leaving a store without a person signing for them.
Needs the object model (models/*.onnx) - the HOG detector only sees people.
"""
from __future__ import annotations

from typing import Dict, List, Set, Tuple

from .base import Feature, Finding, RuleContext


class MaterialMovement(Feature):
    key = "material_movement"
    number = 14
    name = "Material Movement Detection"
    description = "Goods crossing into or out of a zone marked material, with running totals"
    kind = "rule"
    depends_on = ('object_left_taken',)
    needs = ("object model (models/*.onnx)", "a zone of kind 'material'")
    scope = ("live",)
    status = "beta"
    default_on = False
    model = "coco"
    alert_types = ("material_in", "material_out")
    detector_hint = "rule only, on top of the object boxes from detectors/yolo_onnx.py"

    def __init__(self):
        self._was_inside: Dict[Tuple[int, str], bool] = {}
        self.totals: Dict[str, Dict[str, int]] = {}   # zone name -> {"in": n, "out": n}

    def status_now(self, model_available):
        # it needs both the object model and a zone; without the model it cannot see goods
        return "beta" if model_available("coco") else "needs_model"

    def check(self, ctx: RuleContext) -> List[Finding]:
        zones = ctx.zones("material")
        if not zones:
            return []
        goods = ctx.of_category("bag", "object")
        found: List[Finding] = []

        for zone in zones:
            counter = self.totals.setdefault(zone.name, {"in": 0, "out": 0})
            for item in goods:
                key = (item.track_id, zone.name)
                inside = ctx.inside(zone, item)
                before = self._was_inside.get(key)
                self._was_inside[key] = inside
                if before is None or before == inside:
                    continue
                if inside:
                    counter["in"] += 1
                    found.append(Finding(
                        type="material_in",
                        severity="low",
                        message=f"{item.class_name.title()} #{item.track_id} moved into '{zone.name}' "
                                f"(in {counter['in']}, out {counter['out']})",
                        track=item,
                        zone=zone.name,
                        cooldown=0.0,
                    ))
                else:
                    counter["out"] += 1
                    found.append(Finding(
                        type="material_out",
                        severity="medium",
                        message=f"{item.class_name.title()} #{item.track_id} moved out of '{zone.name}' "
                                f"(in {counter['in']}, out {counter['out']})",
                        track=item,
                        zone=zone.name,
                        cooldown=0.0,
                    ))
        return found

    def prune(self, alive: Set[int]) -> None:
        self._was_inside = {k: v for k, v in self._was_inside.items() if k[0] in alive}

    def reset(self) -> None:
        self._was_inside.clear()
        self.totals.clear()
