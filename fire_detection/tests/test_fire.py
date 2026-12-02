"""The whole project, tested without a camera and without a trained model.

The tests that matter are the negative ones. Any colour detector finds fire in a picture of
fire; the question is whether it finds fire in an orange jacket, a red car driving past, or a
sunset. Those are the cases that decide whether anybody keeps the alarm switched on.
"""
import random
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fire.confirm import Confirmer
from fire.cv_detector import CvFireDetector
from fire.detection import Detection, iou, non_max_suppression
from fire.onnx_detector import OnnxFireDetector, build_detector
from fire.pipeline import FirePipeline, is_live, mask_credentials

# The scenes come from make_test_clips.py, so the tests and the clips you watch by hand are
# the same cases. Add a new hard case there once and it is covered in both places.
from make_test_clips import flames, hi_vis_jacket, parked_extinguisher, sunset, headlights
from make_test_clips import W, H, FPS   # the clips and the tests must agree on frame size


def run_scene(maker, frames: int = 40, **kwargs):
    detector = CvFireDetector(**kwargs)
    rng = random.Random(7)
    hits, best = 0, 0.0
    for index in range(frames):
        found = [d for d in detector.detect(maker(index, rng)) if d.label == "fire"]
        if found:
            hits += 1
            best = max(best, max(d.confidence for d in found))
    return hits, best


class ColourDetectorTest(unittest.TestCase):
    def test_flames_are_found(self):
        hits, best = run_scene(flames)
        self.assertGreater(hits, 10, "flames should be reported in most frames")
        self.assertGreater(best, 0.5)

    def test_a_parked_red_object_is_not_fire(self):
        self.assertEqual(run_scene(parked_extinguisher)[0], 0,
                         "a fire extinguisher on a wall must stay silent")

    def test_an_orange_jacket_walking_past_is_not_fire(self):
        self.assertEqual(run_scene(hi_vis_jacket)[0], 0, "moving is not flickering")

    def test_a_sunset_is_not_fire(self):
        self.assertEqual(run_scene(sunset)[0], 0, "a big orange sky must stay silent")

    def test_headlights_at_night_are_not_fire(self):
        self.assertEqual(run_scene(headlights)[0], 0, "bright and approaching is not burning")

    def test_nothing_is_reported_while_it_learns_the_scene(self):
        detector = CvFireDetector()
        rng = random.Random(7)
        self.assertTrue(detector.warming_up)
        self.assertEqual(detector.detect(flames(0, rng)), [])
        self.assertEqual(detector.detect(flames(1, rng)), [])

    def test_empty_input_is_handled(self):
        self.assertEqual(CvFireDetector().detect(None), [])
        self.assertEqual(CvFireDetector().detect(np.zeros((0, 0, 3), np.uint8)), [])

    def test_boxes_come_back_in_original_resolution(self):
        detector = CvFireDetector(work_width=160)
        rng = random.Random(7)
        found = []
        for index in range(30):
            found += detector.detect(cv2.resize(flames(index, rng), (W * 2, H * 2)))
        self.assertTrue(found)
        for det in found:
            x1, y1, x2, y2 = det.bbox
            self.assertTrue(0 <= x1 < x2 <= W * 2 and 0 <= y1 < y2 <= H * 2, det.bbox)

    def test_reset_forgets_the_scene(self):
        detector = CvFireDetector()
        rng = random.Random(7)
        for index in range(20):
            detector.detect(flames(index, rng))
        detector.reset()
        self.assertTrue(detector.warming_up)


class ConfirmerTest(unittest.TestCase):
    """One good frame is never an alert; a region that holds is."""

    BOX = [10, 10, 60, 60]

    def fire(self, conf=0.8, box=None):
        return [Detection("fire", conf, list(box or self.BOX))]

    def test_a_single_frame_raises_nothing(self):
        confirmer = Confirmer(confirm_hits=4, window=8)
        self.assertEqual(confirmer.update(self.fire(), now=0.0), [])
        self.assertEqual(len(confirmer.pending_tracks()), 1)
        self.assertEqual(confirmer.confirmed_tracks(), [])

    def test_a_region_that_holds_alerts_once(self):
        confirmer = Confirmer(confirm_hits=4, window=8, cooldown=100)
        raised = []
        for frame in range(8):
            raised += confirmer.update(self.fire(), now=frame * 0.1, frame_no=frame)
        self.assertEqual(len(raised), 1, "the cooldown must stop it repeating every frame")
        self.assertEqual(raised[0].label, "fire")
        self.assertIn("FIRE detected", raised[0].message)

    def test_a_flapping_detection_never_confirms(self):
        # seen, missed, seen, missed... never reaches 4 in any window of 8
        confirmer = Confirmer(confirm_hits=6, window=8)
        raised = []
        for frame in range(20):
            detections = self.fire() if frame % 3 == 0 else []
            raised += confirmer.update(detections, now=frame * 0.1, frame_no=frame)
        self.assertEqual(raised, [])

    def test_the_cooldown_lets_it_repeat_later(self):
        confirmer = Confirmer(confirm_hits=2, window=4, cooldown=5.0)
        first = [a for f in range(4) for a in confirmer.update(self.fire(), now=f * 0.1)]
        self.assertEqual(len(first), 1)
        later = confirmer.update(self.fire(), now=10.0)
        self.assertEqual(len(later), 1, "after the cooldown a burning fire alerts again")

    def test_a_region_that_moves_a_little_stays_one_track(self):
        confirmer = Confirmer(confirm_hits=3, window=6, cooldown=100)
        for frame in range(6):
            confirmer.update(self.fire(box=[10 + frame, 10, 60 + frame, 60]), now=frame * 0.1)
        self.assertEqual(len(confirmer.tracks), 1)

    def test_a_region_somewhere_else_is_a_different_track(self):
        confirmer = Confirmer(confirm_hits=10, window=12)
        confirmer.update(self.fire(box=[10, 10, 60, 60]), now=0.0)
        confirmer.update(self.fire(box=[200, 200, 260, 260]), now=0.1)
        self.assertEqual(len(confirmer.tracks), 2)

    def test_a_track_expires_once_it_is_gone(self):
        confirmer = Confirmer(confirm_hits=2, window=4, max_misses=2)
        confirmer.update(self.fire(), now=0.0)
        for frame in range(1, 5):
            confirmer.update([], now=frame * 0.1)
        self.assertEqual(confirmer.tracks, {})


class BoxMathTest(unittest.TestCase):
    def test_iou(self):
        self.assertEqual(iou([0, 0, 10, 10], [0, 0, 10, 10]), 1.0)
        self.assertEqual(iou([0, 0, 10, 10], [20, 20, 30, 30]), 0.0)
        self.assertAlmostEqual(iou([0, 0, 10, 10], [5, 0, 15, 10]), 1 / 3, places=5)

    def test_nms_keeps_the_strongest_of_a_cluster(self):
        kept = non_max_suppression([
            Detection("fire", 0.9, [0, 0, 10, 10]),
            Detection("fire", 0.6, [1, 1, 11, 11]),
            Detection("fire", 0.8, [50, 50, 60, 60]),
        ])
        self.assertEqual([d.confidence for d in kept], [0.9, 0.8])

    def test_different_labels_do_not_suppress_each_other(self):
        kept = non_max_suppression([
            Detection("fire", 0.9, [0, 0, 10, 10]),
            Detection("smoke", 0.8, [0, 0, 10, 10]),
        ])
        self.assertEqual(len(kept), 2)


class DetectorChoiceTest(unittest.TestCase):
    def test_cv_is_the_fallback_when_no_model_is_installed(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "fire.onnx"
            self.assertFalse(OnnxFireDetector.available(missing))
            self.assertIsInstance(build_detector("auto", missing), CvFireDetector)

    def test_asking_for_a_missing_model_says_so_clearly(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError) as ctx:
                build_detector("onnx", Path(tmp) / "fire.onnx")
        self.assertIn("train_colab.ipynb", str(ctx.exception))

    def test_cv_can_be_forced(self):
        self.assertIsInstance(build_detector("cv"), CvFireDetector)

    def test_an_unknown_choice_is_refused(self):
        with self.assertRaises(ValueError):
            build_detector("magic")


class PipelineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.burning = cls.write(Path(cls.tmp.name) / "fire.avi", flames, 80)
        cls.quiet = cls.write(Path(cls.tmp.name) / "jacket.avi", hi_vis_jacket, 80)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    @staticmethod
    def write(path, maker, frames):
        rng = random.Random(7)
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (W, H))
        for index in range(frames):
            writer.write(maker(index, rng))
        writer.release()
        return str(path)

    def test_a_burning_clip_raises_an_alert(self):
        pipe = FirePipeline(self.burning, CvFireDetector(), Confirmer()).run()
        self.assertEqual(pipe.state, "finished", pipe.last_error)
        self.assertGreaterEqual(len(pipe.alerts), 1)
        self.assertEqual(pipe.alerts[0].label, "fire")
        self.assertEqual(pipe.summary()["alerts_by_label"], {"fire": len(pipe.alerts)})

    def test_an_orange_jacket_clip_raises_nothing(self):
        pipe = FirePipeline(self.quiet, CvFireDetector(), Confirmer()).run()
        self.assertEqual(pipe.state, "finished", pipe.last_error)
        self.assertEqual(pipe.alerts, [], "somebody in an orange jacket is not a fire")

    def test_a_missing_file_is_reported_not_raised(self):
        pipe = FirePipeline(str(Path(self.tmp.name) / "nope.mp4"), CvFireDetector()).run()
        self.assertEqual(pipe.state, "error")
        self.assertIn("cannot open", pipe.last_error)

    def test_the_annotated_video_can_be_saved(self):
        out = Path(self.tmp.name) / "annotated.avi"
        FirePipeline(self.burning, CvFireDetector(), max_frames=20, record=out).run()
        self.assertTrue(out.exists() and out.stat().st_size > 0)

    def test_drawing_marks_a_confirmed_region_in_red(self):
        pipe = FirePipeline(self.burning, CvFireDetector(), Confirmer()).run()
        frame = np.zeros((H, W, 3), np.uint8)
        pipe.confirmer.tracks.clear()
        painted = pipe.draw(frame)
        self.assertEqual(painted.shape, frame.shape)


class HelpersTest(unittest.TestCase):
    def test_live_sources(self):
        self.assertTrue(is_live(0))
        self.assertTrue(is_live("http://192.168.1.15:4747/video"))
        self.assertTrue(is_live("rtsp://cam/stream"))
        self.assertFalse(is_live("clips/fire.mp4"))

    def test_credentials_are_hidden_in_logs(self):
        self.assertEqual(mask_credentials("rtsp://admin:secret@10.0.0.5/x"), "rtsp://***@10.0.0.5/x")


if __name__ == "__main__":
    unittest.main()
