"""The built-in fire and smoke detector, and the alert it produces end to end.

The point of these tests is the *discrimination*: a flickering flame must alert, and the
two things that look like fire to a naive colour detector - a parked orange object and an
orange object walking past - must not.
"""
import random
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from cctv_ai.alerts import AlertManager
from cctv_ai.camera_config import CameraRules
from cctv_ai.detectors.fire_smoke_cv import FireSmokeCvDetector
from cctv_ai.pipeline import CameraWorker

W, H, FPS = 320, 240, 10


def flame_frame(index: int, rng: random.Random) -> np.ndarray:
    """A cluster of orange blobs that pulse and jitter, the way flames do."""
    frame = np.full((H, W, 3), 45, np.uint8)
    for k in range(6):
        height = 55 + int(30 * abs(np.sin(index * 0.9 + k)))
        width = 18 + int(9 * abs(np.cos(index * 1.3 + k)))
        x = 120 + k * 14 + rng.randint(-3, 3)
        colour = (rng.randint(0, 40), rng.randint(120, 210), rng.randint(230, 255))  # BGR
        cv2.ellipse(frame, (x, 170 - height // 2), (width // 2, height // 2), 0, 0, 360, colour, -1)
    return cv2.GaussianBlur(frame, (5, 5), 0)


def parked_orange(_index: int, _rng) -> np.ndarray:
    """A hi-vis jacket on a hook: the right colour, going nowhere."""
    frame = np.full((H, W, 3), 45, np.uint8)
    cv2.rectangle(frame, (120, 90), (210, 200), (20, 150, 245), -1)
    return frame


def orange_walking_past(index: int, _rng) -> np.ndarray:
    """Somebody in an orange jacket crossing the view: right colour, moving, but no flicker."""
    frame = np.full((H, W, 3), 45, np.uint8)
    x = 20 + (index * 6) % 240
    cv2.rectangle(frame, (x, 90), (x + 70, 200), (20, 150, 245), -1)
    return frame


def run_detector(maker, frames: int = 40):
    detector = FireSmokeCvDetector()
    rng = random.Random(7)
    hits, best = 0, 0.0
    for index in range(frames):
        fires = [d for d in detector.detect(maker(index, rng)) if d.class_name == "fire"]
        if fires:
            hits += 1
            best = max(best, max(d.confidence for d in fires))
    return hits, best


class FireColourAndFlickerTest(unittest.TestCase):
    def test_flames_are_detected(self):
        hits, best = run_detector(flame_frame)
        self.assertGreater(hits, 10, "flames should be reported in most frames")
        self.assertGreater(best, 0.45)

    def test_a_parked_orange_object_is_not_fire(self):
        hits, _ = run_detector(parked_orange)
        self.assertEqual(hits, 0, "an orange object that never moves must not alert")

    def test_an_orange_object_moving_past_is_not_fire(self):
        hits, _ = run_detector(orange_walking_past)
        self.assertEqual(hits, 0, "moving is not enough: flames also flicker")

    def test_nothing_is_reported_before_the_scene_is_learnt(self):
        detector = FireSmokeCvDetector()
        rng = random.Random(7)
        self.assertEqual(detector.detect(flame_frame(0, rng)), [])   # no background yet
        self.assertEqual(detector.detect(flame_frame(1, rng)), [])   # no flicker history yet

    def test_empty_frame_is_handled(self):
        self.assertEqual(FireSmokeCvDetector().detect(np.zeros((0, 0, 3), np.uint8)), [])
        self.assertEqual(FireSmokeCvDetector().detect(None), [])

    def test_boxes_come_back_in_original_resolution(self):
        detector = FireSmokeCvDetector(work_width=160)
        rng = random.Random(7)
        found = []
        for index in range(30):
            found += detector.detect(cv2.resize(flame_frame(index, rng), (W * 2, H * 2)))
        self.assertTrue(found)
        for detection in found:
            x1, y1, x2, y2 = detection.bbox
            self.assertTrue(0 <= x1 < x2 <= W * 2 and 0 <= y1 < y2 <= H * 2, detection.bbox)


class FireAlertEndToEndTest(unittest.TestCase):
    def test_a_burning_clip_raises_one_critical_alert(self):
        rng = random.Random(7)
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "fire.avi")
            writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), FPS, (W, H))
            for index in range(80):
                writer.write(flame_frame(index, rng))
            writer.release()

            alerts = AlertManager(cooldown_seconds=5)
            rules = CameraRules.from_dict({"features": ["fire_smoke"], "cooldown_seconds": 5}, "fire")
            worker = CameraWorker("fire", path, [FireSmokeCvDetector()], rules=rules, alert_manager=alerts,
                                  every_n=1, width=0, detect_async=False)
            worker.run()

        self.assertEqual(worker.state, "finished", worker.last_error)
        self.assertEqual({a.type for a in alerts.alerts}, {"fire_smoke"})
        self.assertEqual(alerts.alerts[0].severity, "critical")
        self.assertIn("Fire detected", alerts.alerts[0].message)
        self.assertGreaterEqual(worker.tracker.confirmed_by_category.get("fire_smoke", 0), 1)


class RealFootageIsNotOnFireTest(unittest.TestCase):
    """The colour-only version of this detector called a red car and wet tarmac a fire.
    These clips are the regression guard: ordinary street footage must stay silent."""

    CLIPS = ("vtest_pedestrians.avi", "demo_street_pan.avi", "demo_two_people.avi")

    def test_ordinary_street_clips_raise_nothing(self):
        folder = Path(__file__).resolve().parent.parent / "samples" / "videos"
        checked = 0
        for name in self.CLIPS:
            clip = folder / name
            if not clip.exists():
                continue
            checked += 1
            detector = FireSmokeCvDetector(detect_smoke=True)
            cap = cv2.VideoCapture(str(clip))
            found, frames = [], 0
            while frames < 150:
                ok, frame = cap.read()
                if not ok:
                    break
                frames += 1
                found += detector.detect(cv2.resize(frame, (640, 480)))
            cap.release()
            self.assertEqual(found, [], f"{name}: {[d.as_dict() for d in found[:3]]}")
        if not checked:
            self.skipTest("sample clips not available")


if __name__ == "__main__":
    unittest.main()
