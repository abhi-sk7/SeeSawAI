"""POST /ask - the question box wired up to the server.

The providers are replaced with fakes, so no key is needed and nothing leaves the machine.
What is tested here is the endpoint's own job: taking an upload or a camera frame, running the
local detector for grounding, passing the question through, and failing clearly.
"""
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
from fastapi.testclient import TestClient

from cctv_ai import api, auth, vision_qa
from cctv_ai.detectors import YoloOnnxDetector
from cctv_ai.vision_qa import VlmAnswer


def jpeg(width=160, height=120) -> bytes:
    frame = np.full((height, width, 3), 90, np.uint8)
    cv2.rectangle(frame, (40, 20), (90, 110), (255, 255, 255), -1)
    return cv2.imencode(".jpg", frame)[1].tobytes()


async def fake_gemini(client, image, mime, prompt):
    return VlmAnswer("gemini", model="fake-gemini", answer="Two in red.", count=2,
                     evidence=["left man", "right woman"], confidence=0.9, ms=12.0)


async def fake_grok(client, image, mime, prompt):
    return VlmAnswer("grok", model="fake-grok", answer="I count two red shirts.", count=2,
                     confidence=0.8, ms=15.0)


class AskEndpointTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.patches = [
            mock.patch.object(auth, "KEY_FILE", Path(cls.tmp.name) / "no_keys.txt"),
            mock.patch.dict(os.environ, {"CCTV_API_KEYS": ""}),
            mock.patch.object(YoloOnnxDetector, "available", return_value=False),
        ]
        for patch in cls.patches:
            patch.start()
        auth._file_cache.update(token=None, keys={})
        api._image_detectors.clear()
        cls.client = TestClient(api.app)

    @classmethod
    def tearDownClass(cls):
        for patch in cls.patches:
            patch.stop()
        api._image_detectors.clear()
        cls.tmp.cleanup()

    def ask(self, **params):
        params.setdefault("question", "how many people are wearing a red shirt?")
        return self.client.post("/ask", params=params,
                                files={"file": ("photo.jpg", jpeg(), "image/jpeg")})

    def test_an_upload_is_answered_by_both_providers(self):
        with mock.patch.dict(vision_qa.ASKERS, {"gemini": fake_gemini, "grok": fake_grok}):
            response = self.ask()
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertEqual([p["provider"] for p in body["providers"]], ["gemini", "grok"])
        self.assertEqual(body["consensus"], {"status": "agreed", "count": 2, "note": "both models say 2"})
        self.assertEqual(body["question"], "how many people are wearing a red shirt?")
        self.assertEqual(body["source"], "photo.jpg")
        self.assertIn("detections", body)

    def test_one_provider_can_be_picked(self):
        with mock.patch.dict(vision_qa.ASKERS, {"gemini": fake_gemini, "grok": fake_grok}):
            body = self.ask(providers="grok").json()
        self.assertEqual([p["provider"] for p in body["providers"]], ["grok"])
        self.assertEqual(body["consensus"]["status"], "single")

    def test_grounding_can_be_switched_off(self):
        with mock.patch.dict(vision_qa.ASKERS, {"gemini": fake_gemini}):
            body = self.ask(providers="gemini", ground=False).json()
        self.assertEqual(body["grounded_on"], 0)
        self.assertEqual(body["detections"], [])

    def test_the_question_reaches_the_provider_with_the_boxes(self):
        seen = {}

        async def capture(client, image, mime, prompt):
            seen["prompt"] = prompt
            seen["bytes"] = len(image)
            return VlmAnswer("gemini", answer="ok")

        with mock.patch.dict(vision_qa.ASKERS, {"gemini": capture}):
            self.ask(providers="gemini", question="is anyone sitting on the red car?").json()
        self.assertIn("is anyone sitting on the red car?", seen["prompt"])
        self.assertIn('"count"', seen["prompt"])
        self.assertGreater(seen["bytes"], 100)

    def test_a_missing_image_and_a_missing_question_are_refused(self):
        self.assertEqual(self.client.post("/ask", params={"question": "how many?"}).status_code, 422)
        no_question = self.client.post("/ask", files={"file": ("p.jpg", jpeg(), "image/jpeg")})
        self.assertEqual(no_question.status_code, 422)
        too_short = self.client.post("/ask", params={"question": "hi"},
                                     files={"file": ("p.jpg", jpeg(), "image/jpeg")})
        self.assertEqual(too_short.status_code, 422)

    def test_rubbish_bytes_are_a_clear_400(self):
        response = self.client.post("/ask", params={"question": "how many people?"},
                                    files={"file": ("x.jpg", b"not an image", "image/jpeg")})
        self.assertEqual(response.status_code, 400)

    def test_asking_about_a_camera_that_does_not_exist(self):
        response = self.client.post("/ask", params={"question": "how many people?", "camera_id": "ghost"})
        self.assertEqual(response.status_code, 404)

    def test_provider_readiness_is_reported(self):
        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "abc", "XAI_API_KEY": ""}):
            body = self.client.get("/ask/providers").json()
        ready = {p["name"]: p["ready"] for p in body["providers"]}
        self.assertEqual(ready, {"gemini": True, "grok": False})
        self.assertTrue(body["any_ready"])
        self.assertIn("XAI_API_KEY", [p["needs"] for p in body["providers"] if not p["ready"]][0])


class ConfidenceFloorTest(unittest.TestCase):
    """The slider on the page can only filter what the detector already reported, so the
    detector's own floor has to be low. A motorbike at 25% used to be invisible at any
    slider position."""

    @classmethod
    def setUpClass(cls):
        api._image_detectors.clear()

    def test_detect_image_reports_the_floor_it_used(self):
        with mock.patch.object(YoloOnnxDetector, "available", return_value=False):
            client = TestClient(api.app)
            body = client.post("/detect-image", params={"conf": 0.1, "detector": "hog"},
                               files={"file": ("p.jpg", jpeg(), "image/jpeg")}).json()
        self.assertEqual(body["conf"], 0.1)

    def test_the_floor_defaults_low_and_is_range_checked(self):
        self.assertLessEqual(api.IMAGE_CONF_FLOOR, 0.15)
        client = TestClient(api.app)
        for bad in (0.0, 1.5):
            response = client.post("/detect-image", params={"conf": bad},
                                   files={"file": ("p.jpg", jpeg(), "image/jpeg")})
            self.assertEqual(response.status_code, 422, bad)

    def test_each_floor_gets_its_own_cached_detector(self):
        with mock.patch.object(YoloOnnxDetector, "available", return_value=False):
            api._image_detectors.clear()
            api.image_detectors(False, "hog", 0.1)
            api.image_detectors(False, "hog", 0.4)
            api.image_detectors(False, "hog", 0.1)
        self.assertEqual(len(api._image_detectors), 2)


if __name__ == "__main__":
    unittest.main()
