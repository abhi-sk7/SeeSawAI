"""Feature 7 - PPE by colour, until a trained model exists.

The thing worth testing hardest is the restraint: a person the checker cannot judge must come
back as "don't know", never as a violation, and one bad frame must not raise an alert. A PPE
system that cries wolf gets switched off, which is worse than not having it.
"""
import unittest
from typing import Optional

import cv2
import numpy as np

from cctv_ai.alerts import AlertManager
from cctv_ai.camera_config import CameraRules
from cctv_ai.detectors.ppe_cv import (HELMET_FRACTION, VEST_FRACTION, PpeVerdict, check_person,
                                      head_box, hi_vis_fraction, torso_box)
from cctv_ai.features.f07_ppe import CONFIRM_ROUNDS, face_for, ppe_missing
from cctv_ai.rule_engine import RuleEngine
from cctv_ai.tracking import Track

W, H = 640, 480
PERSON = [250, 80, 390, 440]          # a person-shaped box, 140 x 360

HI_VIS_YELLOW = (60, 240, 200)        # BGR, fluorescent yellow-green
HI_VIS_ORANGE = (30, 120, 250)
PLAIN_BLUE_SHIRT = (120, 70, 40)
YELLOW_HAT = (40, 220, 235)
WHITE_HAT = (238, 238, 238)
DARK_HAIR = (35, 32, 30)


def worker_frame(torso=None, head=None, background=(70, 70, 70)) -> np.ndarray:
    """A grey frame with a person-sized block, optionally wearing things."""
    frame = np.full((H, W, 3), background, np.uint8)
    x1, y1, x2, y2 = PERSON
    cv2.rectangle(frame, (x1, y1), (x2, y2), (90, 85, 80), -1)        # body
    if torso is not None:
        tx1, ty1, tx2, ty2 = torso_box(PERSON)
        cv2.rectangle(frame, (tx1, ty1), (tx2, ty2), torso, -1)
    if head is not None:
        hx1, hy1, hx2, hy2 = head_box(PERSON)
        cv2.rectangle(frame, (hx1, hy1), (hx2, hy2), head, -1)
    return frame


def track(track_id, bbox, category="person", cls=None):
    return Track(track_id=track_id, bbox=list(bbox), class_name=cls or category, confidence=0.9,
                 first_seen=0.0, last_seen=1.0, hits=5, category=category)


class RegionTest(unittest.TestCase):
    def test_the_torso_is_below_the_chin_and_inside_the_body(self):
        x1, y1, x2, y2 = torso_box(PERSON)
        self.assertGreater(y1, PERSON[1], "the chest must start below the head")
        self.assertLess(y2, PERSON[3], "and end above the legs")
        self.assertGreater(x1, PERSON[0])
        self.assertLess(x2, PERSON[2])

    def test_the_head_strip_sits_above_a_known_face(self):
        face = [290, 110, 350, 180]
        hx1, hy1, hx2, hy2 = head_box(PERSON, face)
        self.assertLess(hy1, face[1], "a helmet is above the face, not on it")
        self.assertLessEqual(hy2, face[1] + (face[3] - face[1]))
        self.assertLess(hx1, face[0])
        self.assertGreater(hx2, face[2])

    def test_without_a_face_it_falls_back_to_the_top_of_the_person(self):
        hx1, hy1, hx2, hy2 = head_box(PERSON, None)
        self.assertEqual(hy1, PERSON[1])
        self.assertLess(hy2, PERSON[1] + (PERSON[3] - PERSON[1]) * 0.2)


class VestTest(unittest.TestCase):
    def test_a_fluorescent_vest_is_found(self):
        for colour in (HI_VIS_YELLOW, HI_VIS_ORANGE):
            verdict = check_person(worker_frame(torso=colour), PERSON)
            self.assertIs(verdict.vest, True, f"{colour} should read as a vest")
            self.assertGreater(verdict.vest_score, VEST_FRACTION)
            self.assertIn(verdict.vest_colour, ("yellow-green", "orange"))

    def test_an_ordinary_shirt_is_not_a_vest(self):
        verdict = check_person(worker_frame(torso=PLAIN_BLUE_SHIRT), PERSON)
        self.assertIs(verdict.vest, False)
        self.assertEqual(verdict.vest_colour, "")

    def test_a_dull_yellow_is_not_fluorescent_enough(self):
        verdict = check_person(worker_frame(torso=(70, 140, 150)), PERSON)   # mustard, not hi-vis
        self.assertIs(verdict.vest, False)

    def test_the_fraction_is_measured_not_guessed(self):
        patch = np.full((60, 60, 3), HI_VIS_YELLOW, np.uint8)
        fraction, name = hi_vis_fraction(patch)
        self.assertAlmostEqual(fraction, 1.0, places=2)
        self.assertEqual(name, "yellow-green")
        self.assertEqual(hi_vis_fraction(np.full((60, 60, 3), PLAIN_BLUE_SHIRT, np.uint8))[0], 0.0)


class HelmetTest(unittest.TestCase):
    def test_a_bright_hard_hat_is_found(self):
        for colour in (YELLOW_HAT, WHITE_HAT):
            verdict = check_person(worker_frame(head=colour), PERSON)
            self.assertIs(verdict.helmet, True, f"{colour} should read as a helmet")
            self.assertGreater(verdict.helmet_score, HELMET_FRACTION)

    def test_bare_dark_hair_is_not_a_helmet(self):
        verdict = check_person(worker_frame(head=DARK_HAIR), PERSON)
        self.assertIs(verdict.helmet, False)
        self.assertEqual(verdict.helmet_colour, "")


class CannotTellTest(unittest.TestCase):
    """The important half: unknown must never be reported as a violation."""

    def test_a_tiny_person_gives_no_verdict_at_all(self):
        frame = worker_frame()
        verdict = check_person(frame, [10, 10, 16, 24])     # a few pixels tall
        self.assertIsNone(verdict.vest)
        self.assertIsNone(verdict.helmet)
        self.assertEqual(verdict.missing, [], "unknown is not a violation")

    def test_a_box_entirely_outside_the_frame_is_safe(self):
        verdict = check_person(worker_frame(), [W + 50, H + 50, W + 200, H + 400])
        self.assertEqual(verdict.missing, [])

    def test_no_frame_at_all_is_safe(self):
        self.assertEqual(check_person(None, PERSON).missing, [])
        self.assertEqual(check_person(np.zeros((0, 0, 3), np.uint8), PERSON).missing, [])

    def test_missing_only_lists_what_was_actually_judged(self):
        self.assertEqual(PpeVerdict(vest=False, helmet=None).missing, ["hi-vis vest"])
        self.assertEqual(PpeVerdict(vest=True, helmet=False).missing, ["helmet"])
        self.assertEqual(PpeVerdict(vest=True, helmet=True).missing, [])
        self.assertEqual(PpeVerdict().missing, [])


class LabelTest(unittest.TestCase):
    def test_the_box_label_reads_naturally(self):
        self.assertEqual(PpeVerdict(vest=True, helmet=True).label(), "vest+helmet")
        self.assertEqual(PpeVerdict(vest=False, helmet=True).label(), "no vest")
        self.assertEqual(PpeVerdict(vest=False, helmet=False).label(), "no vest+helmet")
        self.assertEqual(PpeVerdict().label(), "")


class FacePairingTest(unittest.TestCase):
    def test_the_face_inside_the_head_area_is_chosen(self):
        person = track(1, PERSON)
        right = track(2, [290, 110, 350, 180], category="face")
        elsewhere = track(3, [20, 300, 60, 340], category="face")
        self.assertEqual(face_for(person, [elsewhere, right]), [290, 110, 350, 180])

    def test_a_face_low_on_the_body_is_not_this_person_s_head(self):
        person = track(1, PERSON)
        belly = track(2, [290, 380, 340, 430], category="face")
        self.assertIsNone(face_for(person, [belly]))

    def test_no_faces_at_all(self):
        self.assertIsNone(face_for(track(1, PERSON), []))


class AlertRuleTest(unittest.TestCase):
    def engine(self):
        rules = CameraRules(camera_id="c", features={"person", "ppe"}, loiter_seconds=0, crowd_limit=0)
        return RuleEngine(rules, AlertManager(cooldown_seconds=rules.cooldown_seconds))

    def run_rounds(self, engine, frame, rounds, start=1.0):
        raised = []
        for i in range(rounds):
            raised += engine.evaluate([track(1, PERSON)], (H, W), start + i, frame)
        return raised

    def test_one_bad_frame_does_not_alert(self):
        bare = worker_frame(torso=PLAIN_BLUE_SHIRT, head=DARK_HAIR)
        self.assertEqual(self.run_rounds(self.engine(), bare, CONFIRM_ROUNDS - 1), [])

    def test_a_sustained_violation_alerts_once(self):
        bare = worker_frame(torso=PLAIN_BLUE_SHIRT, head=DARK_HAIR)
        alerts = self.run_rounds(self.engine(), bare, CONFIRM_ROUNDS + 3)
        self.assertEqual([a.type for a in alerts], ["ppe"], "one alert, then the cooldown holds")
        self.assertEqual(alerts[0].severity, "high")
        self.assertIn("no hi-vis vest", alerts[0].message)

    def test_a_properly_dressed_worker_is_silent(self):
        kitted = worker_frame(torso=HI_VIS_YELLOW, head=YELLOW_HAT)
        self.assertEqual(self.run_rounds(self.engine(), kitted, CONFIRM_ROUNDS + 3), [])

    def test_the_verdict_is_written_onto_the_track_for_the_overlay(self):
        engine = self.engine()
        person = track(1, PERSON)
        engine.evaluate([person], (H, W), 1.0, worker_frame(torso=HI_VIS_YELLOW, head=YELLOW_HAT))
        self.assertEqual(person.ppe, "vest+helmet")
        self.assertEqual(person.as_dict()["ppe"], "vest+helmet")

    def test_a_trained_model_takes_over_from_the_colour_check(self):
        engine = self.engine()
        kitted = worker_frame(torso=HI_VIS_YELLOW, head=YELLOW_HAT)   # colour check says fine
        from_model = track(9, [260, 90, 380, 200], category="ppe", cls="NO-Hardhat")
        alerts = engine.evaluate([track(1, PERSON), from_model], (H, W), 1.0, kitted)
        self.assertEqual([a.type for a in alerts], ["ppe"])
        self.assertIn("NO-Hardhat", alerts[0].message)

    def test_the_rule_is_silent_when_the_feature_is_off(self):
        rules = CameraRules(camera_id="c", features={"person"}, loiter_seconds=0, crowd_limit=0)
        engine = RuleEngine(rules, AlertManager())
        bare = worker_frame(torso=PLAIN_BLUE_SHIRT, head=DARK_HAIR)
        for i in range(CONFIRM_ROUNDS + 2):
            self.assertEqual(engine.evaluate([track(1, PERSON)], (H, W), 1.0 + i, bare), [])


class ModelClassNamesTest(unittest.TestCase):
    def test_the_negative_spellings_datasets_use(self):
        for name in ("NO-Hardhat", "no_vest", "without-mask", "missing_gloves", "NOHelmet"):
            self.assertTrue(ppe_missing(name), name)
        for name in ("Hardhat", "Safety Vest", "person", "gloves"):
            self.assertFalse(ppe_missing(name), name)


if __name__ == "__main__":
    unittest.main()
