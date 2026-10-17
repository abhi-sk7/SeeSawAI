"""The feature rules that have no test in test_rules.py: the ones added with the split into
one file per feature - fight (f05), object left / taken (f09), human activity (f13) and
material movement (f14) - plus the catalogue wiring that ties a feature file to its switch.
"""
import unittest

from cctv_ai.alerts import AlertManager
from cctv_ai.camera_config import CameraRules
from cctv_ai.features import FEATURES, feature, feature_for_category, rule_features
from cctv_ai.features.f07_ppe import ppe_missing
from cctv_ai.rule_engine import RuleEngine
from cctv_ai.tracking import Track
from cctv_ai.zones import Zone

W, H = 640, 480
LEFT_HALF = [[0.0, 0.0], [0.5, 0.0], [0.5, 1.0], [0.0, 1.0]]


def track(track_id, bbox, now, category="person", cls=None, samples=()):
    item = Track(track_id=track_id, bbox=list(bbox), class_name=cls or category, confidence=1.0,
                 first_seen=now - 10, last_seen=now, hits=8, category=category)
    for sample in samples:
        item.history.append(tuple(sample))
    if not samples:
        cx, cy = item.centroid
        item.history.append((now, cx, cy))
    return item


def engine(features, **kwargs):
    rules = CameraRules(camera_id="c", features=set(features), loiter_seconds=0, crowd_limit=0, **kwargs)
    return RuleEngine(rules, AlertManager(cooldown_seconds=rules.cooldown_seconds))


def wobble(track_id, x, now, span=2.0, steps=20, amplitude=30):
    """History of a body staying put while moving about a lot: a scuffle, not a walk."""
    samples = []
    for i in range(steps):
        offset = amplitude if i % 2 else -amplitude
        samples.append((now - span + i * span / steps, x + offset, 200.0))
    return track(track_id, (x - 20, 100, x + 20, 300), now, samples=samples)


def stroll(track_id, x, now, span=2.0, steps=20, distance=200):
    """History of somebody walking steadily across the view."""
    samples = [(now - span + i * span / steps, x + i * distance / steps, 200.0) for i in range(steps)]
    return track(track_id, (x - 20, 100, x + 20, 300), now, samples=samples)


class CatalogWiringTest(unittest.TestCase):
    def test_every_feature_names_its_own_file(self):
        for entry in FEATURES:
            self.assertEqual(entry["file"], f"cctv_ai/features/f{entry['number']:02d}_{entry['key']}.py")

    def test_detection_categories_map_back_to_a_feature(self):
        self.assertEqual(feature_for_category("person"), "person")
        self.assertEqual(feature_for_category("vehicle"), "vehicle")
        self.assertEqual(feature_for_category("fire_smoke"), "fire_smoke")
        self.assertEqual(feature_for_category("bag"), "object_left_taken")
        self.assertEqual(feature_for_category("face"), "face_access")

    def test_rule_features_are_fresh_instances(self):
        first, second = rule_features(), rule_features()
        self.assertEqual([f.key for f in first], [f.key for f in second])
        self.assertIsNot(first[0], second[0])   # per-camera state must not be shared

    def test_ppe_missing_spellings(self):
        for name in ("NO-Hardhat", "no_vest", "without-mask", "missing_gloves", "NOHelmet"):
            self.assertTrue(ppe_missing(name), name)
        for name in ("Hardhat", "Safety Vest", "person", "gloves"):
            self.assertFalse(ppe_missing(name), name)


class FightRuleTest(unittest.TestCase):
    def test_two_agitated_people_close_together_alert(self):
        eng = engine(["fight"], fight_seconds=0.5)
        now = 10.0
        pair = [wobble(1, 300, now), wobble(2, 330, now)]
        self.assertEqual(eng.evaluate(pair, (H, W), now), [])            # timer starts here
        pair = [wobble(1, 300, now + 1), wobble(2, 330, now + 1)]
        alerts = eng.evaluate(pair, (H, W), now + 1)
        self.assertEqual([a.type for a in alerts], ["fight"])
        self.assertEqual(alerts[0].severity, "critical")

    def test_two_people_walking_past_each_other_do_not(self):
        eng = engine(["fight"], fight_seconds=0.5)
        for step in range(4):
            now = 10.0 + step
            walkers = [stroll(1, 300, now), stroll(2, 330, now)]
            self.assertEqual(eng.evaluate(walkers, (H, W), now), [], f"step {step}")

    def test_one_agitated_person_alone_does_not(self):
        eng = engine(["fight"], fight_seconds=0.5)
        for step in range(4):
            now = 10.0 + step
            people = [wobble(1, 300, now), stroll(2, 330, now)]
            self.assertEqual(eng.evaluate(people, (H, W), now), [], f"step {step}")


class HumanActivityTest(unittest.TestCase):
    def test_running_is_labelled_and_alerts(self):
        eng = engine(["human_activity"])
        runner = stroll(1, 100, 10.0, span=1.0, steps=10, distance=300)
        alerts = eng.evaluate([runner], (H, W), 10.0)
        self.assertEqual([a.type for a in alerts], ["running"])
        self.assertEqual(runner.activity, "running")

    def test_standing_and_walking_are_labels_without_alerts(self):
        eng = engine(["human_activity"])
        still = track(1, (300, 100, 340, 300), 10.0)
        self.assertEqual(eng.evaluate([still], (H, W), 10.0), [])
        self.assertEqual(still.activity, "standing")

        walker = stroll(2, 100, 10.0, span=2.0, steps=20, distance=90)
        self.assertEqual(eng.evaluate([walker], (H, W), 10.0), [])
        self.assertEqual(walker.activity, "walking")

    def test_a_wide_box_held_long_enough_is_a_fall(self):
        eng = engine(["human_activity"], fall_seconds=1.0)
        down = track(1, (200, 260, 400, 320), 10.0)          # wider than tall
        self.assertEqual(eng.evaluate([down], (H, W), 10.0), [])   # the clock starts
        down = track(1, (200, 260, 400, 320), 11.5)
        alerts = eng.evaluate([down], (H, W), 11.5)
        self.assertEqual([a.type for a in alerts], ["fall"])
        self.assertEqual(alerts[0].severity, "critical")
        self.assertEqual(down.activity, "fallen")


class ObjectLeftOrTakenTest(unittest.TestCase):
    def test_a_bag_alone_for_long_enough_is_reported(self):
        eng = engine(["object_left_taken"], object_left_seconds=5)
        bag = track(9, (300, 200, 340, 240), 0.0, category="bag", cls="backpack")
        self.assertEqual(eng.evaluate([bag], (H, W), 0.0), [])
        bag = track(9, (300, 200, 340, 240), 6.0, category="bag", cls="backpack")
        alerts = eng.evaluate([bag], (H, W), 6.0)
        self.assertEqual([a.type for a in alerts], ["object_left"])
        self.assertIn("unattended", alerts[0].message)

    def test_a_bag_with_its_owner_beside_it_is_not(self):
        eng = engine(["object_left_taken", "person"], object_left_seconds=5)
        for now in (0.0, 6.0):
            bag = track(9, (300, 200, 340, 240), now, category="bag", cls="backpack")
            owner = track(1, (300, 100, 340, 300), now)
            self.assertEqual(eng.evaluate([bag, owner], (H, W), now), [], f"t={now}")

    def test_a_parked_bag_that_vanishes_next_to_someone_was_taken(self):
        eng = engine(["object_left_taken", "person"], object_left_seconds=60)
        for now in (0.0, 4.0):
            bag = track(9, (300, 200, 340, 240), now, category="bag", cls="backpack")
            owner = track(1, (300, 100, 340, 300), now)
            eng.evaluate([bag, owner], (H, W), now)
        alerts = eng.evaluate([track(1, (300, 100, 340, 300), 5.0)], (H, W), 5.0)
        self.assertEqual([a.type for a in alerts], ["object_taken"])


class MaterialMovementTest(unittest.TestCase):
    def test_crossing_the_zone_boundary_counts_in_and_out(self):
        eng = engine(["material_movement"], zones=[Zone("bay", "material", LEFT_HALF)])
        inside = (100, 200, 140, 240)     # feet at x=120: left half
        outside = (500, 200, 540, 240)
        eng.evaluate([track(5, outside, 0.0, category="object", cls="box")], (H, W), 0.0)
        moved_in = eng.evaluate([track(5, inside, 1.0, category="object", cls="box")], (H, W), 1.0)
        self.assertEqual([a.type for a in moved_in], ["material_in"])
        moved_out = eng.evaluate([track(5, outside, 2.0, category="object", cls="box")], (H, W), 2.0)
        self.assertEqual([a.type for a in moved_out], ["material_out"])
        self.assertEqual(alert_zone(moved_out), "bay")
        totals = next(f for f in eng.features if f.key == "material_movement").totals
        self.assertEqual(totals["bay"], {"in": 1, "out": 1})

    def test_nothing_happens_without_a_material_zone(self):
        eng = engine(["material_movement"])
        eng.evaluate([track(5, (500, 200, 540, 240), 0.0, category="object", cls="box")], (H, W), 0.0)
        self.assertEqual(eng.evaluate([track(5, (100, 200, 140, 240), 1.0, category="object", cls="box")],
                                      (H, W), 1.0), [])

    def test_people_are_not_material(self):
        eng = engine(["material_movement"], zones=[Zone("bay", "material", LEFT_HALF)])
        eng.evaluate([track(1, (500, 100, 540, 300), 0.0)], (H, W), 0.0)
        self.assertEqual(eng.evaluate([track(1, (100, 100, 140, 300), 1.0)], (H, W), 1.0), [])


class SwitchesTest(unittest.TestCase):
    def test_a_feature_that_is_off_never_runs(self):
        eng = engine(["person"])            # human_activity is not in the list
        runner = stroll(1, 100, 10.0, span=1.0, steps=10, distance=300)
        self.assertEqual(eng.evaluate([runner], (H, W), 10.0), [])
        self.assertEqual(runner.activity, "")

    def test_beta_features_are_off_by_default(self):
        for key in ("fight", "human_activity", "material_movement"):
            self.assertFalse(feature(key).default_on, key)
            self.assertEqual(feature(key).status, "beta", key)


def alert_zone(alerts):
    return alerts[0].zone if alerts else None


if __name__ == "__main__":
    unittest.main()
