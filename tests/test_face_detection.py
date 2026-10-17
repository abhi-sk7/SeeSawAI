"""Face detection and the face count.

This exists because of a bug that produced no error at all. The old detector loaded a Caffe
model with `cv2.dnn.readNetFromCaffe`, OpenCV 5 removed that function, the exception was
caught and discarded, and the detector then reported zero faces for every frame forever. The
face count simply sat at 0 and nothing anywhere said why.

So these tests check the two things that would have caught it: the model actually loads, and a
picture with faces in it returns more than zero.
"""
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from cctv_ai.camera_config import CameraRules
from cctv_ai.detectors.base import Detection
from cctv_ai.detectors.face_yunet import LANDMARKS, FaceDetector, model_available
from cctv_ai.pipeline import CameraWorker
from cctv_ai.tracking import Track

PHOTOS = Path(__file__).resolve().parent.parent / "datasets" / "coco128" / "images" / "train2017"


def photos_with_people(limit=12):
    return sorted(PHOTOS.glob("*.jpg"))[:limit] if PHOTOS.is_dir() else []


class ModelLoadsTest(unittest.TestCase):
    def test_the_detector_loads_and_says_so(self):
        detector = FaceDetector()
        self.assertTrue(detector.ready, f"face model did not load: {detector.last_error}")
        self.assertIsNone(detector.last_error)
        self.assertTrue(model_available())

    def test_opencv_still_has_the_api_this_depends_on(self):
        # the previous detector broke because an OpenCV release dropped the function it used
        self.assertTrue(hasattr(cv2, "FaceDetectorYN"), "OpenCV no longer has FaceDetectorYN")
        self.assertTrue(FaceDetector.available())

    def test_a_broken_model_is_reported_not_swallowed(self):
        with mock.patch("cctv_ai.detectors.face_yunet.download_model", side_effect=OSError("no network")):
            detector = FaceDetector()
        self.assertFalse(detector.ready)
        self.assertIn("face model not loaded", detector.last_error)
        self.assertEqual(detector.detect(np.zeros((100, 100, 3), np.uint8)), [])


class FindsFacesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.detector = FaceDetector()
        if not cls.detector.ready:
            raise unittest.SkipTest("face model unavailable")

    def test_real_photos_of_people_produce_faces(self):
        photos = photos_with_people()
        if not photos:
            self.skipTest("coco128 is not downloaded")
        total = 0
        for path in photos:
            image = cv2.imread(str(path))
            if image is not None:
                total += len(self.detector.detect(image))
        self.assertGreater(total, 0, "no faces at all across a dozen photos of people - "
                                     "the model is loaded but finding nothing")

    def test_a_blank_frame_has_no_faces(self):
        self.assertEqual(self.detector.detect(np.full((360, 640, 3), 200, np.uint8)), [])

    def test_empty_input_is_handled(self):
        self.assertEqual(self.detector.detect(None), [])
        self.assertEqual(self.detector.detect(np.zeros((0, 0, 3), np.uint8)), [])

    def test_a_found_face_has_a_sane_box_and_five_landmarks(self):
        photos = photos_with_people(40)
        if not photos:
            self.skipTest("coco128 is not downloaded")
        for path in photos:
            image = cv2.imread(str(path))
            if image is None:
                continue
            found = self.detector.detect(image)
            if not found:
                continue
            height, width = image.shape[:2]
            for face in found:
                x1, y1, x2, y2 = face.bbox
                self.assertTrue(0 <= x1 < x2 <= width, face.bbox)
                self.assertTrue(0 <= y1 < y2 <= height, face.bbox)
                self.assertEqual(face.category, "face")
                self.assertGreaterEqual(face.confidence, self.detector.conf)
                self.assertEqual(set(face.metadata["landmarks"]), set(LANDMARKS))
            return
        self.skipTest("none of these photos has a face")

    def test_boxes_come_back_in_original_pixels_after_the_internal_shrink(self):
        photos = photos_with_people(40)
        if not photos:
            self.skipTest("coco128 is not downloaded")
        for path in photos:
            image = cv2.imread(str(path))
            if image is None:
                continue
            big = cv2.resize(image, (image.shape[1] * 2, image.shape[0] * 2))
            found = FaceDetector(max_width=320).detect(big)
            if not found:
                continue
            for face in found:
                x1, y1, x2, y2 = face.bbox
                self.assertTrue(0 <= x1 < x2 <= big.shape[1], face.bbox)
                self.assertTrue(0 <= y1 < y2 <= big.shape[0], face.bbox)
            return
        self.skipTest("none of these photos has a face")


class FaceCountTest(unittest.TestCase):
    """Faces and people are separate numbers: a crowd with its back turned is many people
    and few faces, and that gap is the point."""

    def worker(self, tracks):
        job = CameraWorker("c", "clip.mp4", [], rules=CameraRules(camera_id="c", features={"person", "face_access"}),
                           width=0, detect_async=False)
        job.latest_tracks = tracks
        return job

    def track(self, track_id, category):
        return Track(track_id=track_id, bbox=[10 * track_id, 10, 10 * track_id + 30, 60],
                     class_name=category, confidence=0.9, first_seen=0.0, last_seen=1.0,
                     hits=5, category=category)

    def test_faces_are_counted_apart_from_people(self):
        job = self.worker([self.track(1, "person"), self.track(2, "person"), self.track(3, "face")])
        self.assertEqual(job.faces_now(), 1)
        self.assertEqual(job.counts(), {"person": 2, "face": 1})

    def test_faces_do_not_leak_into_the_other_objects_line(self):
        job = self.worker([self.track(1, "face"), self.track(2, "bag")])
        self.assertEqual(job.object_counts(), {"bag": 1})

    def test_the_overlay_shows_a_face_count_when_the_feature_is_on(self):
        job = self.worker([self.track(1, "person"), self.track(2, "face")])
        job._record_people(1)
        frame = np.zeros((360, 640, 3), np.uint8)
        annotated = job._annotate(frame, 0.0)
        self.assertEqual(annotated.shape, frame.shape)
        self.assertGreater(int(annotated.sum()), 0, "nothing was drawn")

    def test_status_reports_both_numbers(self):
        job = self.worker([self.track(1, "person"), self.track(2, "face")])
        status = job.status()
        self.assertIn("faces", status)
        self.assertIn("faces_seen", status)
        self.assertEqual(status["faces"], 1)


class BuildDetectorsTest(unittest.TestCase):
    def test_the_face_detector_is_only_built_when_asked_for(self):
        from cctv_ai.detectors import FaceDetector as Face, build_detectors
        from cctv_ai.detectors.yolo_onnx import YoloOnnxDetector
        with mock.patch.object(YoloOnnxDetector, "available", return_value=False), \
             mock.patch("cctv_ai.detectors.discover_custom_models", return_value={}):
            without = build_detectors(features={"person"})
            with_faces = build_detectors(features={"person", "face_access"})
        self.assertNotIn(Face, [type(d) for d in without])
        self.assertIn(Face, [type(d) for d in with_faces])


if __name__ == "__main__":
    unittest.main()
