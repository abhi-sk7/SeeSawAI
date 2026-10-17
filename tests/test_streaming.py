"""The MJPEG stream generator.

The regression this guards against wedged the whole API: the generator runs on a worker
thread, and the server only learns that the browser has gone when the generator yields. A
camera stuck reconnecting yields nothing, so the generator looped forever holding its thread.
The page's auto-reconnect then opened a new one every couple of seconds until the thread pool
was empty and every other endpoint hung, `/health` included.
"""
import time
import unittest
from unittest import mock

import numpy as np

from cctv_ai import api
from cctv_ai.camera_config import CameraRules
from cctv_ai.pipeline import CameraWorker


class FakeWorker(CameraWorker):
    """A worker that is 'alive' but may never produce a frame, like one that cannot connect."""

    def __init__(self, frames: int = 0):
        super().__init__("fake", "rtsp://nowhere", [], rules=CameraRules(camera_id="fake"),
                         width=0, detect_async=False)
        self._left = frames
        self._alive = True

    def is_alive(self) -> bool:
        return self._alive

    def wait_for_frame(self, after: int, timeout: float = 1.0) -> int:
        time.sleep(0.01)
        return after + 1

    def snapshot_jpeg(self, scale: float = 1.0, quality=None):
        if self._left <= 0:
            return None
        self._left -= 1
        return b"\xff\xd8fake-jpeg\xff\xd9"


class MjpegIdleTimeoutTest(unittest.TestCase):
    def test_a_camera_that_never_sends_a_frame_ends_the_stream(self):
        worker = FakeWorker(frames=0)
        with mock.patch.object(api, "STREAM_IDLE_TIMEOUT", 0.2):
            started = time.monotonic()
            chunks = list(api._mjpeg(worker, fps=30, scale=1.0, quality=80))
            elapsed = time.monotonic() - started
        self.assertEqual(chunks, [])
        self.assertLess(elapsed, 3.0, "the generator must give up, not hold its thread forever")

    def test_frames_keep_the_stream_open_and_are_framed_correctly(self):
        worker = FakeWorker(frames=3)
        with mock.patch.object(api, "STREAM_IDLE_TIMEOUT", 0.2):
            chunks = list(api._mjpeg(worker, fps=60, scale=1.0, quality=80))
        self.assertEqual(len(chunks), 3)
        for chunk in chunks:
            self.assertTrue(chunk.startswith(b"--frame\r\nContent-Type: image/jpeg"))
            self.assertIn(b"Content-Length: 13", chunk)
            self.assertTrue(chunk.endswith(b"\r\n"))

    def test_a_finished_job_ends_the_stream_after_its_last_frame(self):
        worker = FakeWorker(frames=1)
        worker._alive = False
        with mock.patch.object(api, "STREAM_IDLE_TIMEOUT", 5.0):
            chunks = list(api._mjpeg(worker, fps=60, scale=1.0, quality=80))
        self.assertEqual(len(chunks), 1)


class SnapshotScalingTest(unittest.TestCase):
    def test_scale_shrinks_the_jpeg_and_leaves_the_cache_alone(self):
        worker = CameraWorker("s", "clip.mp4", [], width=0, detect_async=False)
        worker._frame = np.full((240, 320, 3), 128, np.uint8)
        worker._frame_id = 1

        full = worker.snapshot_jpeg()
        small = worker.snapshot_jpeg(scale=0.25)
        self.assertTrue(full.startswith(b"\xff\xd8") and small.startswith(b"\xff\xd8"))
        self.assertLess(len(small), len(full))
        self.assertIs(worker.snapshot_jpeg(), full)   # the cache still holds the full frame

    def test_no_frame_yet_is_none(self):
        self.assertIsNone(CameraWorker("s", "clip.mp4", [], detect_async=False).snapshot_jpeg())


if __name__ == "__main__":
    unittest.main()
