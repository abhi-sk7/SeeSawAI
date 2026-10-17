"""Feature 16 - reading text out of a picture.

The model files are 36 MB and are not in the repo, so every test that needs them skips when
they are missing. The parts that are pure logic - straightening a tilted word, grouping words
into lines, the watch-list match - are always tested, because those are where the bugs live.
"""
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
from fastapi.testclient import TestClient

from cctv_ai import api, auth
from cctv_ai.camera_config import CameraRules
from cctv_ai.detectors.base import Detection
from cctv_ai.detectors.text_ocr import (CHARSET_36_EN, TextOcrDetector, models_available, order_quad,
                                        quad_bbox, straighten)
from cctv_ai.features import feature, feature_catalog
from cctv_ai.features.f16_text_ocr import normalise, watch_hit
from cctv_ai.rule_engine import RuleEngine
from cctv_ai.alerts import AlertManager
from cctv_ai.tracking import Track

HAVE_MODELS = models_available()
SKIP = "OCR models not installed - run 'py download_ocr_models.py'"


def sign(lines, width=640, height=360, angle=0.0):
    """A white board with black words on it, optionally rotated."""
    img = np.full((height, width, 3), 240, np.uint8)
    y = 90
    for text, scale in lines:
        cv2.putText(img, text, (40, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (20, 20, 20), 3, cv2.LINE_AA)
        y += int(70 * scale)
    if angle:
        matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)
        img = cv2.warpAffine(img, matrix, (width, height), borderValue=(240, 240, 240))
    return img


def word(text, x1, y1, x2, y2, conf=0.9):
    return Detection("text", text, conf, [x1, y1, x2, y2], {"text": text})


class GeometryTest(unittest.TestCase):
    """The warp is what makes angled text readable, so its corner ordering has to be right."""

    def test_corners_are_reordered_whatever_order_they_arrive_in(self):
        wanted = np.array([[10, 10], [90, 10], [90, 50], [10, 50]], dtype=np.float32)
        for roll in range(4):
            scrambled = np.roll(wanted, roll, axis=0)
            np.testing.assert_allclose(order_quad(scrambled), wanted)

    def test_a_tilted_quad_still_orders_sensibly(self):
        tilted = np.array([[12, 8], [92, 18], [88, 56], [8, 46]], dtype=np.float32)
        ordered = order_quad(tilted)
        self.assertLess(ordered[0][0], ordered[1][0])   # top-left is left of top-right
        self.assertLess(ordered[0][1], ordered[3][1])   # top-left is above bottom-left

    def test_straighten_produces_the_recogniser_input_size(self):
        frame = np.zeros((200, 200, 3), np.uint8)
        crop = straighten(frame, np.array([[10, 10], [90, 20], [88, 60], [8, 50]], dtype=np.float32))
        self.assertEqual(crop.shape[:2], (32, 100))

    def test_bbox_is_clipped_to_the_frame(self):
        quad = np.array([[-30, -10], [700, -10], [700, 500], [-30, 500]], dtype=np.float32)
        self.assertEqual(quad_bbox(quad, 640, 360), [0, 0, 640, 360])

    def test_bbox_is_never_zero_sized(self):
        quad = np.array([[5, 5], [5, 5], [5, 5], [5, 5]], dtype=np.float32)
        x1, y1, x2, y2 = quad_bbox(quad, 640, 360)
        self.assertGreater(x2, x1)
        self.assertGreater(y2, y1)


class LineGroupingTest(unittest.TestCase):
    """The detector returns words in no order at all; this is what makes them readable."""

    def test_words_on_one_line_are_joined_left_to_right(self):
        lines = TextOcrDetector.to_lines([
            word("zone", 200, 100, 280, 130),
            word("danger", 100, 102, 190, 132),
        ])
        self.assertEqual([l["text"] for l in lines], ["danger zone"])
        self.assertEqual(lines[0]["words"], 2)
        self.assertEqual(lines[0]["bbox"], [100, 100, 280, 132])

    def test_separate_lines_come_back_top_to_bottom(self):
        lines = TextOcrDetector.to_lines([
            word("second", 100, 200, 200, 230),
            word("first", 100, 100, 200, 130),
        ])
        self.assertEqual([l["text"] for l in lines], ["first", "second"])

    def test_a_small_vertical_wobble_stays_on_one_line(self):
        lines = TextOcrDetector.to_lines([
            word("gate", 100, 100, 180, 130),
            word("four", 200, 108, 280, 138),   # 8 px lower, well inside the tolerance
        ])
        self.assertEqual([l["text"] for l in lines], ["gate four"])

    def test_nothing_in_nothing_out(self):
        self.assertEqual(TextOcrDetector.to_lines([]), [])
        self.assertEqual(TextOcrDetector.to_lines([Detection("person", "person", 0.9, [0, 0, 9, 9])]), [])

    def test_confidence_is_averaged_over_the_line(self):
        lines = TextOcrDetector.to_lines([word("a", 10, 10, 40, 40, 0.6), word("b", 50, 10, 80, 40, 0.8)])
        self.assertAlmostEqual(lines[0]["confidence"], 0.7, places=3)


class WatchListTest(unittest.TestCase):
    """OCR is never exact, so the watch list has to forgive case, spaces and punctuation."""

    def test_spelling_and_punctuation_are_ignored(self):
        self.assertEqual(normalise("MH-12 AB 1234"), "mh12ab1234")
        self.assertEqual(watch_hit("mh12ab1234", ["MH-12 AB 1234"]), "MH-12 AB 1234")
        self.assertEqual(watch_hit("gate4danger", ["danger"]), "danger")
        self.assertEqual(watch_hit("Entry NO ENTRY", ["no entry"]), "no entry")

    def test_a_word_that_is_not_there_does_not_match(self):
        self.assertIsNone(watch_hit("gate4", ["danger", "exit"]))
        self.assertIsNone(watch_hit("", ["danger"]))
        self.assertIsNone(watch_hit("danger", []))
        self.assertIsNone(watch_hit("danger", None))


class WatchRuleTest(unittest.TestCase):
    def engine(self, watch):
        rules = CameraRules(camera_id="c", features={"text_ocr"}, watch_text=watch,
                            loiter_seconds=0, crowd_limit=0)
        return RuleEngine(rules, AlertManager(cooldown_seconds=rules.cooldown_seconds))

    def track(self, text, hits=3):
        return Track(track_id=1, bbox=[10, 10, 100, 40], class_name=text, confidence=0.9,
                     first_seen=0.0, last_seen=1.0, hits=hits, category="text")

    def test_a_watched_word_raises_one_alert(self):
        alerts = self.engine(["MH12AB1234"]).evaluate([self.track("mh12ab1234")], (360, 640), 1.0)
        self.assertEqual([a.type for a in alerts], ["text_seen"])
        self.assertIn("MH12AB1234", alerts[0].message)

    def test_an_unwatched_word_is_silent(self):
        self.assertEqual(self.engine(["danger"]).evaluate([self.track("gate4")], (360, 640), 1.0), [])

    def test_no_watch_list_means_no_alerts_at_all(self):
        self.assertEqual(self.engine([]).evaluate([self.track("danger")], (360, 640), 1.0), [])

    def test_a_single_misread_round_does_not_fire(self):
        self.assertEqual(self.engine(["danger"]).evaluate([self.track("danger", hits=1)], (360, 640), 1.0), [])


class CatalogTest(unittest.TestCase):
    def test_feature_sixteen_is_registered_and_opt_in(self):
        ocr = feature("text_ocr")
        self.assertEqual(ocr.number, 16)
        self.assertEqual(ocr.categories, ("text",))
        self.assertFalse(ocr.default_on, "OCR costs a network pass per word; it must be opt-in")
        entry = next(f for f in feature_catalog() if f["key"] == "text_ocr")
        self.assertEqual(entry["file"], "cctv_ai/features/f16_text_ocr.py")
        self.assertIn(entry["status"], ("available", "needs_model"))

    def test_status_follows_the_model_files(self):
        import cctv_ai.features as features_module
        with mock.patch.object(features_module, "ocr_models_available", return_value=False):
            self.assertEqual(
                next(f for f in feature_catalog() if f["key"] == "text_ocr")["status"], "needs_model")
        with mock.patch.object(features_module, "ocr_models_available", return_value=True):
            self.assertEqual(
                next(f for f in feature_catalog() if f["key"] == "text_ocr")["status"], "available")

    def test_the_alphabet_is_the_36_the_model_was_trained_on(self):
        self.assertEqual(len(CHARSET_36_EN), 36)
        self.assertEqual(CHARSET_36_EN, "0123456789abcdefghijklmnopqrstuvwxyz")


class MissingModelTest(unittest.TestCase):
    def test_a_clear_message_names_the_script_to_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            nowhere = [Path(tmp) / "nope.onnx"]
            with mock.patch("cctv_ai.detectors.text_ocr.DETECT_CANDIDATES", nowhere), \
                 mock.patch("cctv_ai.detectors.text_ocr.RECOGNISE_CANDIDATES", nowhere):
                self.assertFalse(TextOcrDetector.available())
                with self.assertRaises(FileNotFoundError) as ctx:
                    TextOcrDetector()
        self.assertIn("download_ocr_models.py", str(ctx.exception))


@unittest.skipUnless(HAVE_MODELS, SKIP)
class ReadingRealTextTest(unittest.TestCase):
    """The models are installed, so actually read something."""

    @classmethod
    def setUpClass(cls):
        cls.ocr = TextOcrDetector()

    def test_one_word_is_read_back(self):
        self.assertEqual(self.ocr.read_text(sign([("gate", 2.0)]))["text"], "gate")

    def test_two_lines_come_back_in_order(self):
        lines = self.ocr.read_text(sign([("exit", 1.8), ("danger", 1.4)]))["lines"]
        self.assertEqual([l["text"] for l in lines], ["exit", "danger"])

    def test_tilted_text_is_straightened_before_reading(self):
        self.assertEqual(self.ocr.read_text(sign([("exit", 2.0)], angle=12))["text"], "exit")

    def test_a_blank_frame_reads_nothing(self):
        blank = np.full((360, 640, 3), 240, np.uint8)
        self.assertEqual(self.ocr.read_text(blank), {"text": "", "lines": [], "words": [], "word_count": 0})

    def test_an_empty_frame_is_handled(self):
        self.assertEqual(self.ocr.detect(None), [])
        self.assertEqual(self.ocr.detect(np.zeros((0, 0, 3), np.uint8)), [])

    def test_words_shorter_than_min_height_are_dropped(self):
        tiny = TextOcrDetector(min_height=200)
        self.assertEqual(tiny.detect(sign([("gate", 2.0)])), [])


class OcrEndpointTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.patches = [
            mock.patch.object(auth, "KEY_FILE", Path(cls.tmp.name) / "no_keys.txt"),
            mock.patch.dict(os.environ, {"CCTV_API_KEYS": ""}),
        ]
        for patch in cls.patches:
            patch.start()
        auth._file_cache.update(token=None, keys={})
        cls.client = TestClient(api.app)

    @classmethod
    def tearDownClass(cls):
        for patch in cls.patches:
            patch.stop()
        cls.tmp.cleanup()

    def png(self, text="gate"):
        return cv2.imencode(".png", sign([(text, 2.0)]))[1].tobytes()

    def test_status_says_what_is_installed(self):
        body = self.client.get("/ocr/status").json()
        self.assertEqual(body["ready"], HAVE_MODELS)
        self.assertIn("download_ocr_models.py", body["install"])
        self.assertEqual(len(body["alphabet"]), 36)

    def test_an_image_without_a_file_or_camera_is_refused(self):
        self.assertEqual(self.client.post("/ocr").status_code, 422)

    def test_an_unknown_camera_is_a_404(self):
        self.assertEqual(self.client.post("/ocr", params={"camera_id": "ghost"}).status_code, 404)

    def test_rubbish_bytes_are_a_clear_400(self):
        response = self.client.post("/ocr", files={"file": ("x.png", b"not an image", "image/png")})
        self.assertIn(response.status_code, (400, 422))   # 422 when the models are missing

    @unittest.skipUnless(HAVE_MODELS, SKIP)
    def test_reading_an_uploaded_sign(self):
        response = self.client.post("/ocr", files={"file": ("sign.png", self.png(), "image/png")})
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertEqual(body["text"], "gate")
        self.assertEqual(body["word_count"], 1)
        self.assertEqual(body["source"], "sign.png")
        self.assertEqual(body["width"], 640)
        self.assertEqual(len(body["words"][0]["bbox"]), 4)

    @unittest.skipUnless(HAVE_MODELS, SKIP)
    def test_boxes_are_in_original_pixels_after_a_shrink(self):
        big = cv2.resize(sign([("exit", 2.0)]), (1920, 1080))
        data = cv2.imencode(".png", big)[1].tobytes()
        body = self.client.post("/ocr", params={"max_width": 800},
                                files={"file": ("big.png", data, "image/png")}).json()
        self.assertEqual(body["width"], 1920)
        for found in body["words"]:
            x1, y1, x2, y2 = found["bbox"]
            self.assertTrue(0 <= x1 < x2 <= 1920 and 0 <= y1 < y2 <= 1080, found["bbox"])


if __name__ == "__main__":
    unittest.main()
