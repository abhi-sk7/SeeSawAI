"""Where frames come from: a webcam index, a video file, a phone stream or an RTSP camera.

One class, FrameSource, hides the differences between them:

  * a file is read frame by frame, in order, with media timestamps, so a test or an analysis
    run is deterministic and nothing is skipped;
  * a live stream (webcam index, http://phone-ip:8080/video, rtsp://...) is read by a
    background thread that keeps only the newest frame and throws the rest away. This is
    what stops a slow CPU from falling further and further behind the camera: you always
    look at now, never at a queue of stale frames.

RTSP is forced onto TCP, which is the usual cure for grey or torn frames over Wi-Fi.
"""
from __future__ import annotations

import os
import re
import sys
import threading
import time
from typing import Optional

import cv2
import numpy as np

_CRED_RE = re.compile(r"://[^/@]+@")


def mask_credentials(source) -> str:
    """rtsp://user:pass@host -> rtsp://***@host, for logs and API output."""
    return _CRED_RE.sub("://***@", str(source))


SCHEMES = ("rtsp://", "rtmp://", "http://", "https://", "udp://", "tcp://", "file://")
# host:port/path, the shape people paste from a phone app's screen
_HOST_PORT = re.compile(r"^[\w.-]+:\d{1,5}(/.*)?$")


def normalise_source(source):
    """What the user typed, turned into something OpenCV will actually open.

    Phone camera apps print their address as `192.168.1.15:4747/video`, with no scheme, and
    that is exactly what people paste in. OpenCV will not open it - it is not a file and not a
    URL - and the only symptom is "cannot open source", which sends you hunting for a network
    problem that is not there. So a bare host:port gets http:// put on the front.
    """
    if isinstance(source, int):
        return source
    text = str(source).strip()
    if not text or text.isdigit():
        return int(text) if text.isdigit() else text
    if text.lower().startswith(SCHEMES):
        return text
    if _HOST_PORT.match(text):
        return "http://" + text
    return text                      # a file path, left alone


def is_live_source(source) -> bool:
    """True for anything that never ends by itself: a camera index or a network stream."""
    if isinstance(source, int):
        return True
    text = str(normalise_source(source)).strip().lower()
    return text.isdigit() or text.startswith(SCHEMES[:-1])


class FrameSource:
    """Opens any source OpenCV understands and hands out frames.

    realtime=True (the default for live sources) reads in a background thread and returns
    only the newest frame. realtime=False (the default for files) returns every frame in order.
    """

    def __init__(self, source, realtime: Optional[bool] = None, reconnect_delay: float = 3.0, read_timeout: float = 5.0):
        normalised = normalise_source(source)
        text = str(normalised).strip()
        self.source = int(text) if text.isdigit() else normalised
        self.is_live = is_live_source(self.source)
        self.realtime = self.is_live if realtime is None else bool(realtime)
        self.reconnect_delay = float(reconnect_delay)
        self.read_timeout = float(read_timeout)
        self.cap: Optional[cv2.VideoCapture] = None
        self.fps = 0.0
        self.width = 0
        self.height = 0
        self.frame_count = 0  # files only
        self.dropped = 0      # frames the reader threw away because detection was slower
        self._generation = 0
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._new = threading.Event()
        self._latest: Optional[np.ndarray] = None
        self._failed = False

    @property
    def is_open(self) -> bool:
        # Only "released or never opened" counts as closed. End of stream is reported by
        # read() returning None, so the caller decides whether to reconnect or stop.
        return self.cap is not None

    def open(self) -> bool:
        self.release()
        self._generation += 1
        self._failed = False
        self._latest = None
        self._stop = threading.Event()
        self._new = threading.Event()

        cap = None
        if isinstance(self.source, int):
            # Windows has two capture backends and virtual cameras are picky about which one
            # they appear under: the DroidCam virtual camera is visible to MSMF and invisible
            # to DirectShow. Try both before giving up on an index.
            if sys.platform.startswith("win"):
                for backend in (cv2.CAP_MSMF, cv2.CAP_DSHOW):
                    attempt = cv2.VideoCapture(self.source, backend)
                    if attempt.isOpened():
                        cap = attempt
                        break
                    attempt.release()
            if cap is None:
                cap = cv2.VideoCapture(self.source)
        else:
            if str(self.source).lower().startswith("rtsp://"):
                # TCP transport avoids the grey/corrupted frames UDP gives on Wi-Fi
                os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")
            cap = cv2.VideoCapture(str(self.source))

        if not cap.isOpened():
            cap.release()
            return False
        if self.is_live:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self.cap = cap
        self.fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        self.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        self.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        self.frame_count = 0 if self.is_live else max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0))

        if self.realtime:
            self._thread = threading.Thread(
                target=self._reader,
                args=(cap, self._stop, self._new, self._generation),
                name="frame-reader",
                daemon=True,
            )
            self._thread.start()
        return True

    def _reader(self, cap, stop: threading.Event, new: threading.Event, generation: int) -> None:
        try:
            while not stop.is_set():
                ok, frame = cap.read()
                if not ok:
                    if generation == self._generation:
                        self._failed = True
                    break
                if generation != self._generation:
                    break
                with self._lock:
                    if self._latest is not None:
                        self.dropped += 1   # nobody collected the previous one: we are behind
                    self._latest = frame
                new.set()
        finally:
            cap.release()
            new.set()

    def read(self) -> Optional[np.ndarray]:
        if self.cap is None:
            return None
        if not self.realtime:
            ok, frame = self.cap.read()
            if not ok:
                self._failed = True
                return None
            return frame

        deadline = time.monotonic() + self.read_timeout
        while True:
            with self._lock:
                frame = self._latest
                self._latest = None
                self._new.clear()
            if frame is not None:
                return frame
            if self._failed:
                return None
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            self._new.wait(remaining)

    def frame_time(self, frame_no: int) -> float:
        """Pipeline clock: media time for files, wall time for live streams."""
        if self.is_live or self.fps <= 0:
            return time.time()
        return frame_no / self.fps

    def release(self) -> None:
        self._stop.set()
        thread, self._thread = self._thread, None
        if thread is not None:
            if thread is not threading.current_thread():
                thread.join(timeout=3.0)
            self.cap = None  # the reader thread releases the capture itself
            return
        if self.cap is not None:
            self.cap.release()
        self.cap = None
