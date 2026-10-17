"""Feature 7 with a trained models/ppe.onnx: tying hard hats to the workers wearing them.

tests/test_ppe.py covers the colour heuristic that runs when there is no model. This file
covers the model path, where the interesting questions are not about pixels at all:

  * a helmet box is a fortieth of the area of the worker under it, so "is this box inside
    that person, in the part where a helmet goes" has to replace box matching;
  * a dataset that labels `NO-Hardhat` and one that labels only `Hardhat` need opposite
    readings of the same silence, and getting that backwards either floods the log or
    detects nothing;
  * what the site requires is not what the model knows.
"""
import unittest

from cctv_ai.alerts import AlertManager
from cctv_ai.camera_config import CameraRules
from cctv_ai.detectors.yolo_onnx import anchor_count, custom_category, model_options, size_from_anchors
from cctv_ai.features.f07_ppe import (CONFIRM_ROUNDS, MIN_JUDGE_HEIGHT, assign, in_region,
                                      ordinal, overlap_fraction, ppe_item)
from cctv_ai.rule_engine import RuleEngine
from cctv_ai.tracking import Track

W, H = 640, 480
PERSON = [250, 80, 390, 440]          # 140 x 360, well inside the frame
HELMET_ON_HEAD = [270, 85, 360, 150]  # in the top 35% of PERSON
VEST_ON_CHEST = [265, 180, 375, 300]


def track(track_id, bbox, category="person", cls=None):
    return Track(track_id=track_id, bbox=list(bbox), class_name=cls or category, confidence=0.9,
                 first_seen=0.0, last_seen=1.0, hits=5, category=category)


def ppe(track_id, bbox, cls):
    return track(track_id, bbox, category="ppe", cls=cls)


class VocabularyTest(unittest.TestCase):
    """Every dataset spells these differently; a rule that knows one spelling does nothing."""

    def test_positive_classes(self):
        for name in ("Hardhat", "helmet", "hard_hat", "HELMET"):
            self.assertEqual(ppe_item(name), ("helmet", True), name)
        for name in ("Safety Vest", "safety-vest", "vest", "hi-vis", "reflective_jacket"):
            self.assertEqual(ppe_item(name), ("vest", True), name)
        self.assertEqual(ppe_item("gloves"), ("gloves", True))
        self.assertEqual(ppe_item("Mask"), ("mask", True))
        self.assertEqual(ppe_item("boots"), ("boots", True))

    def test_negative_classes(self):
        for name in ("NO-Hardhat", "no_helmet", "without-helmet", "NOHelmet"):
            self.assertEqual(ppe_item(name), ("helmet", False), name)
        self.assertEqual(ppe_item("NO-Safety Vest"), ("vest", False))
        self.assertEqual(ppe_item("without-mask"), ("mask", False))

    def test_a_bare_head_is_the_violation_itself(self):
        # SH17 and several construction sets label an uncovered head rather than a negative
        # class, because a thing is easier to learn than the absence of a thing
        for name in ("head", "bare-head", "uncovered_head"):
            self.assertEqual(ppe_item(name), ("helmet", False), name)

    def test_classes_that_are_not_about_ppe_are_ignored(self):
        for name in ("person", "machinery", "Safety Cone", "vehicle", "tools"):
            self.assertIsNone(ppe_item(name), name)


class ContainmentTest(unittest.TestCase):
    def test_a_helmet_inside_a_person_scores_one_not_an_iou(self):
        self.assertEqual(overlap_fraction(HELMET_ON_HEAD, PERSON), 1.0)

    def test_a_box_outside_scores_zero(self):
        self.assertEqual(overlap_fraction([10, 10, 60, 60], PERSON), 0.0)

    def test_half_in_scores_half(self):
        half = [PERSON[0] - 50, 100, PERSON[0] + 50, 200]
        self.assertAlmostEqual(overlap_fraction(half, PERSON), 0.5, places=2)

    def test_a_degenerate_box_does_not_divide_by_zero(self):
        self.assertEqual(overlap_fraction([300, 300, 300, 300], PERSON), 0.0)


class RegionTest(unittest.TestCase):
    def test_a_helmet_belongs_at_the_top_and_boots_at_the_bottom(self):
        self.assertTrue(in_region(PERSON, HELMET_ON_HEAD, "helmet"))
        self.assertTrue(in_region(PERSON, VEST_ON_CHEST, "vest"))
        self.assertTrue(in_region(PERSON, [260, 400, 380, 438], "boots"))

    def test_a_helmet_at_knee_height_is_not_on_this_head(self):
        # carried, on the ground, or on somebody standing behind them
        self.assertFalse(in_region(PERSON, [260, 350, 380, 420], "helmet"))

    def test_boots_up_at_the_chest_are_not_boots_on_these_feet(self):
        self.assertFalse(in_region(PERSON, VEST_ON_CHEST, "boots"))


class AssignTest(unittest.TestCase):
    def test_a_helmet_goes_to_the_person_wearing_it(self):
        person = track(1, PERSON)
        verdicts, orphans = assign([person], [ppe(9, HELMET_ON_HEAD, "Hardhat")])
        self.assertEqual(verdicts[1], {"helmet": (True, "Hardhat")})
        self.assertEqual(orphans, [])

    def test_where_two_workers_overlap_the_box_goes_to_the_one_it_is_furthest_inside(self):
        near = track(1, PERSON)
        behind = track(2, [200, 60, 300, 430])              # overlaps, helmet only partly in
        verdicts, _ = assign([behind, near], [ppe(9, HELMET_ON_HEAD, "NO-Hardhat")])
        self.assertEqual(verdicts[1], {"helmet": (False, "NO-Hardhat")})
        self.assertEqual(verdicts[2], {}, "the worker behind did not lose their helmet")

    def test_a_box_belonging_to_nobody_is_an_orphan(self):
        verdicts, orphans = assign([], [ppe(9, HELMET_ON_HEAD, "NO-Hardhat")])
        self.assertEqual(verdicts, {})
        self.assertEqual([(item, worn) for _, item, worn in orphans], [("helmet", False)])

    def test_non_ppe_classes_never_reach_a_verdict(self):
        verdicts, orphans = assign([track(1, PERSON)], [ppe(9, HELMET_ON_HEAD, "machinery")])
        self.assertEqual(verdicts[1], {})
        self.assertEqual(orphans, [])

    def test_worn_beats_missing_for_the_same_item(self):
        # a model that puts both boxes over one head has seen a helmet; accusing the worker
        # is the worse of the two mistakes
        person = track(1, PERSON)
        verdicts, _ = assign([person], [ppe(9, HELMET_ON_HEAD, "NO-Hardhat"),
                                        ppe(10, HELMET_ON_HEAD, "Hardhat")])
        self.assertIs(verdicts[1]["helmet"][0], True)


class ModelRuleTest(unittest.TestCase):
    """End to end through the rule engine, with the PPE model's class list stubbed in."""

    def engine(self, classes=None, **kw):
        rules = CameraRules(camera_id="c", features={"person", "ppe"},
                            loiter_seconds=0, crowd_limit=0, **kw)
        engine = RuleEngine(rules, AlertManager(cooldown_seconds=rules.cooldown_seconds))
        feature = next(f for f in engine.features if f.key == "ppe")
        feature._classes = list(classes) if classes is not None else None
        return engine

    def rounds(self, engine, tracks, count, start=100.0, step=1.0):
        raised = []
        for i in range(count):
            raised += engine.evaluate(list(tracks), (H, W), start + i * step)
        return raised

    # -- a model that labels absence ------------------------------------

    def test_a_labelled_bare_head_alerts_at_once_and_names_the_worker(self):
        engine = self.engine(["Hardhat", "NO-Hardhat", "Safety Vest", "Person"])
        alerts = self.rounds(engine, [track(1, PERSON), ppe(9, HELMET_ON_HEAD, "NO-Hardhat")], 1)
        self.assertEqual(len(alerts), 1)
        self.assertEqual(alerts[0].severity, "high")
        self.assertEqual(alerts[0].track_id, 1, "the alert hangs on the worker, not the box")
        self.assertIn("Person #1 has no helmet", alerts[0].message)
        self.assertIn("NO-Hardhat", alerts[0].message, "say what the model actually saw")

    def test_a_fully_kitted_worker_is_silent(self):
        engine = self.engine(["Hardhat", "NO-Hardhat", "Safety Vest", "NO-Safety Vest"])
        kitted = [track(1, PERSON), ppe(9, HELMET_ON_HEAD, "Hardhat"),
                  ppe(10, VEST_ON_CHEST, "Safety Vest")]
        self.assertEqual(self.rounds(engine, kitted, 5), [])

    def test_silence_from_a_model_that_labels_absence_is_not_a_violation(self):
        # no helmet box over this worker means the model could not see the head, and this
        # model would have said so if it had
        engine = self.engine(["Hardhat", "NO-Hardhat", "Safety Vest", "NO-Safety Vest"])
        self.assertEqual(self.rounds(engine, [track(1, PERSON)], CONFIRM_ROUNDS + 3), [])

    # -- a model trained on positives only -------------------------------

    def test_a_positive_only_model_infers_absence_but_holds_it_first(self):
        engine = self.engine(["helmet", "safety-vest"], ppe_required=["helmet"])
        worker = [track(1, PERSON)]
        self.assertEqual(self.rounds(engine, worker, CONFIRM_ROUNDS - 1), [],
                         "an inferred violation is weaker evidence and must persist")
        alerts = self.rounds(engine, worker, 2, start=200.0)
        self.assertEqual(len(alerts), 1)
        self.assertIn("has no helmet", alerts[0].message)

    def test_a_worker_too_small_to_judge_is_never_accused(self):
        engine = self.engine(["helmet"], ppe_required=["helmet"])
        tiny = [track(1, [300, 200, 322, 200 + MIN_JUDGE_HEIGHT - 10])]
        self.assertEqual(self.rounds(engine, tiny, CONFIRM_ROUNDS + 4), [])

    def test_a_worker_whose_head_is_out_of_frame_is_never_accused_of_a_helmet(self):
        engine = self.engine(["helmet"], ppe_required=["helmet"])
        clipped = [track(1, [250, 0, 390, 440])]
        self.assertEqual(self.rounds(engine, clipped, CONFIRM_ROUNDS + 4), [])

    # -- what the site requires ------------------------------------------

    def test_items_the_model_knows_but_the_site_does_not_require_raise_nothing(self):
        engine = self.engine(["Hardhat", "NO-Hardhat", "Mask", "NO-Mask"],
                             ppe_required=["helmet"])
        bare_faced = [track(1, PERSON), ppe(9, HELMET_ON_HEAD, "Hardhat"),
                      ppe(10, [280, 110, 340, 160], "NO-Mask")]
        self.assertEqual(self.rounds(engine, bare_faced, 4), [],
                         "a site that does not mandate masks must not be told about them")

    def test_the_site_may_name_items_in_the_dataset_s_own_words(self):
        engine = self.engine(["Hardhat", "NO-Hardhat"], ppe_required=["Hardhat"])
        alerts = self.rounds(engine, [track(1, PERSON), ppe(9, HELMET_ON_HEAD, "NO-Hardhat")], 1)
        self.assertEqual(len(alerts), 1)

    # -- repeats ----------------------------------------------------------

    def test_a_repeat_offender_is_escalated_to_critical(self):
        engine = self.engine(["Hardhat", "NO-Hardhat"], ppe_required=["helmet"])
        caught = [track(1, PERSON), ppe(9, HELMET_ON_HEAD, "NO-Hardhat")]
        # one alert a minute per worker, so three rounds a few minutes apart
        alerts = self.rounds(engine, caught, 3, start=100.0, step=120.0)
        self.assertEqual([a.severity for a in alerts], ["high", "high", "critical"])
        self.assertIn("3rd violation", alerts[-1].message)

    def test_the_same_violation_does_not_alert_every_round(self):
        engine = self.engine(["Hardhat", "NO-Hardhat"], ppe_required=["helmet"])
        caught = [track(1, PERSON), ppe(9, HELMET_ON_HEAD, "NO-Hardhat")]
        self.assertEqual(len(self.rounds(engine, caught, 20)), 1)

    def test_a_momentary_track_dropout_does_not_restart_the_cooldown(self):
        """A worker behind a pillar for one round is the same worker, with the same history.

        This is what a real camera does: one detection round misses somebody, the rule's
        state for them is pruned, and they come back looking like a brand new violation. The
        cooldown then means nothing and "third violation" starts meaning "occluded twice".
        Found by running the pipeline on a clip, where one pedestrian collected three alerts
        inside forty seconds.
        """
        engine = self.engine(["Hardhat", "NO-Hardhat"], ppe_required=["helmet"])
        caught = [track(1, PERSON), ppe(9, HELMET_ON_HEAD, "NO-Hardhat")]
        self.assertEqual(len(self.rounds(engine, caught, 2, start=100.0)), 1)
        engine.evaluate([], (H, W), 103.0)             # a round where nobody is detected
        self.assertEqual(self.rounds(engine, caught, 3, start=104.0), [],
                         "same worker, same minute: the cooldown must still hold")

    def test_the_violation_count_survives_a_dropout(self):
        engine = self.engine(["Hardhat", "NO-Hardhat"], ppe_required=["helmet"])
        caught = [track(1, PERSON), ppe(9, HELMET_ON_HEAD, "NO-Hardhat")]
        alerts = []
        for minute in range(3):
            at = 100.0 + minute * 120.0
            alerts += self.rounds(engine, caught, 1, start=at)
            engine.evaluate([], (H, W), at + 1.0)      # lost between each sighting
        self.assertEqual([a.severity for a in alerts], ["high", "high", "critical"])
        self.assertIn("3rd violation", alerts[-1].message)

    def test_history_is_eventually_forgotten(self):
        from cctv_ai.features.f07_ppe import MEMORY_SECONDS
        engine = self.engine(["Hardhat", "NO-Hardhat"], ppe_required=["helmet"])
        caught = [track(1, PERSON), ppe(9, HELMET_ON_HEAD, "NO-Hardhat")]
        self.assertEqual(len(self.rounds(engine, caught, 1, start=100.0)), 1)
        later = self.rounds(engine, caught, 1, start=100.0 + MEMORY_SECONDS + 60.0)
        self.assertEqual([a.severity for a in later], ["high"],
                         "an hour later this is a fresh violation, not an escalation")

    # -- the overlay ------------------------------------------------------

    def test_the_verdict_is_written_onto_the_track_for_the_video(self):
        engine = self.engine(["Hardhat", "NO-Hardhat", "Safety Vest", "NO-Safety Vest"])
        person = track(1, PERSON)
        engine.evaluate([person, ppe(9, HELMET_ON_HEAD, "Hardhat"),
                         ppe(10, VEST_ON_CHEST, "Safety Vest")], (H, W), 100.0)
        self.assertEqual(person.ppe, "helmet+vest")
        bare = track(2, PERSON)
        engine.evaluate([bare, ppe(11, HELMET_ON_HEAD, "NO-Hardhat")], (H, W), 101.0)
        self.assertEqual(bare.ppe, "no helmet")

    # -- with person detection switched off -------------------------------

    def test_a_bare_head_with_no_person_boxes_still_alerts(self):
        engine = self.engine(["Hardhat", "NO-Hardhat"])
        alerts = self.rounds(engine, [ppe(9, HELMET_ON_HEAD, "NO-Hardhat")], 1)
        self.assertEqual(len(alerts), 1)
        self.assertIn("NO-Hardhat", alerts[0].message)
        self.assertEqual(alerts[0].track_id, 9)


class OneModelForPersonAndPpeTest(unittest.TestCase):
    """A PPE dataset labels the workers too, and one network pass is the whole point."""

    def test_people_and_vehicles_keep_their_real_category(self):
        self.assertEqual(custom_category("Person", "ppe"), "person")
        self.assertEqual(custom_category("worker", "ppe"), "person")
        self.assertEqual(custom_category("machinery", "ppe"), "vehicle")
        self.assertEqual(custom_category("truck", "ppe"), "vehicle")

    def test_everything_else_files_under_the_model_s_own_name(self):
        for name in ("Hardhat", "NO-Hardhat", "Safety Cone", "Mask"):
            self.assertEqual(custom_category(name, "ppe"), "ppe", name)


class InputSizeTest(unittest.TestCase):
    """Exporting at 320px is what makes this real time on a weak CPU, so the size the model
    was built at must never have to be guessed by hand."""

    def test_anchor_counts_are_the_known_yolo_numbers(self):
        self.assertEqual(anchor_count(640), 8400)
        self.assertEqual(anchor_count(416), 3549)
        self.assertEqual(anchor_count(320), 2100)

    def test_the_size_is_recoverable_from_the_output_row_count(self):
        for size in (320, 416, 640):
            self.assertEqual(size_from_anchors(anchor_count(size)), size)
        self.assertIsNone(size_from_anchors(1234))

    def test_a_sidecar_json_overrides_conf_and_size(self):
        import json
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "ppe.onnx"
            model.write_bytes(b"not a real model")
            model.with_suffix(".json").write_text(
                json.dumps({"imgsz": 320, "conf": 0.4, "nms": 0.5}), encoding="utf-8")
            self.assertEqual(model_options(model), {"imgsz": 320, "conf": 0.4, "nms": 0.5})

    def test_a_missing_or_broken_sidecar_is_simply_no_opinion(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "ppe.onnx"
            self.assertEqual(model_options(model), {})
            model.with_suffix(".json").write_text("{not json", encoding="utf-8")
            self.assertEqual(model_options(model), {})


class OrdinalTest(unittest.TestCase):
    def test_the_ones_that_catch_people_out(self):
        self.assertEqual([ordinal(n) for n in (1, 2, 3, 4, 11, 12, 13, 21, 22, 101)],
                         ["1st", "2nd", "3rd", "4th", "11th", "12th", "13th", "21st", "22nd",
                          "101st"])


class CustomDetectorModeTest(unittest.TestCase):
    def test_custom_without_any_trained_model_fails_loudly(self):
        from cctv_ai.detectors import build_detectors
        # silently detecting nothing would be the worst outcome: a clean picture, no alerts,
        # and a camera that looks like it is working
        with self.assertRaises(FileNotFoundError) as caught:
            build_detectors(prefer="custom", features={"person", "ppe"})
        self.assertIn("PPE_SETUP.md", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
