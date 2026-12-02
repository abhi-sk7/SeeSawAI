"""Frames in, annotated frames and alerts out.

    video source -> detector (model or colour) -> Confirmer -> alert + drawing

Live sources (webcam index, phone URL, rtsp://) are read on a background thread that keeps
only the newest frame. On a slow CPU that is the difference between watching now and watching
a growing queue of stale frames - and for a fire alarm, lag is the whole problem.
"""
from __future__ import annotations

import os
import re
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Callable, Deque, List, Optional

import cv2
import numpy as np

from . import config
from .confirm import Alert, Confirmer
from .detection import Detection

FONT = cv2.FONT_HERSHEY_SIMPLEX
RED, AMBER, GREY, WHITE = (0, 0, 255), (0, 170, 255), (160, 160, 160), (255, 255, 255)
_CRED = re.compile(r"://[^/@]+@")


def mask_credentials(source) -> str:
    return _CRED.sub("://***@", str(source))


def is_live(source) -> bool:
    if isinstance(source, int):
        return True
    text = str(source).strip().lower()
    return text.isdigit() or text.startswith(("rtsp://", "rtmp://", "http://", "https://"))


class FrameSource:
    """A file, a webcam index, a phone stream or an RTSP camera, behind one interface."""

    def __init__(self, source, realtime: Optional[bool] = None):
        text = str(source).strip()
        self.source = int(text) if text.isdigit() else source
        self.live = is_live(self.source)
        self.realtime = self.live if realtime is None else bool(realtime)
        self.cap: Optional[cv2.VideoCapture] = None
        self.fps = 0.0
        self.frame_count = 0
        self.dropped = 0
        self._latest: Optional[np.ndarray] = None
        self._lock = threading.Lock()
        self._new = threading.Event()
        self._stop = threading.Event()
        self._failed = False
        self._thread: Optional[threading.Thread] = None

    def open(self) -> bool:
        if isinstance(self.source, int) and sys.platform.startswith("win"):
            cap = cv2.VideoCapture(self.source, cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap.release()
                cap = cv2.VideoCapture(self.source)
        else:
            if str(self.source).lower().startswith("rtsp://"):
                # TCP, because UDP over Wi-Fi gives grey and torn frames
                os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")
            cap = cv2.VideoCapture(str(self.source))
        if not cap.isOpened():
            cap.release()
            return False
        if self.live:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.cap = cap
        self.fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        self.frame_count = 0 if self.live else max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0))
        if self.realtime:
            self._thread = threading.Thread(target=self._reader, args=(cap,), daemon=True)
            self._thread.start()
        return True

    def _reader(self, cap) -> None:
        try:
            while not self._stop.is_set():
                ok, frame = cap.read()
                if not ok:
                    self._failed = True
                    break
                with self._lock:
                    if self._latest is not None:
                        self.dropped += 1      # nobody collected the last one: we are behind
                    self._latest = frame
                self._new.set()
        finally:
            cap.release()
            self._new.set()

    def read(self) -> Optional[np.ndarray]:
        if self.cap is None:
            return None
        if not self.realtime:
            ok, frame = self.cap.read()
            return frame if ok else None
        deadline = time.monotonic() + 5.0
        while True:
            with self._lock:
                frame, self._latest = self._latest, None
                self._new.clear()
            if frame is not None:
                return frame
            if self._failed or time.monotonic() >= deadline:
                return None
            self._new.wait(deadline - time.monotonic())

    def timestamp(self, frame_no: int) -> float:
        """Media time for a file so a run is reproducible; wall time for a live camera."""
        if self.live or self.fps <= 0:
            return time.time()
        return frame_no / self.fps

    def release(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self.cap = None
            return
        if self.cap is not None:
            self.cap.release()
        self.cap = None


class FirePipeline:
    """Runs one source to the end, calling `on_frame` with each annotated frame."""

    def __init__(
        self,
        source,
        detector,
        confirmer: Optional[Confirmer] = None,
        every_n: int = 1,
        on_frame: Optional[Callable[[np.ndarray, "FirePipeline"], None]] = None,
        on_alert: Optional[Callable[[Alert], None]] = None,
        max_frames: Optional[int] = None,
        record: Optional[str | Path] = None,
    ):
        self.source = source
        self.detector = detector
        self.confirmer = confirmer if confirmer is not None else Confirmer()
        self.every_n = max(1, int(every_n))
        self.on_frame = on_frame
        self.on_alert = on_alert
        self.max_frames = max_frames
        self.record = Path(record) if record else None

        self.frame_no = 0
        self.fps = 0.0
        self.detect_ms = 0.0
        self.detections: List[Detection] = []
        self.alerts: List[Alert] = []
        self.state = "created"
        self.last_error: Optional[str] = None
        self._writer = None
        self._ticks: Deque[float] = deque(maxlen=30)
        self._stop = threading.Event()

    def stop(self) -> None:
        self._stop.set()

    def run(self) -> "FirePipeline":
        src = FrameSource(self.source)
        if not src.open():
            self.state = "error"
            self.last_error = f"cannot open {mask_credentials(self.source)}"
            return self
        self.state = "running"
        try:
            while not self._stop.is_set():
                frame = src.read()
                if frame is None:
                    break
                self.frame_no += 1
                now = src.timestamp(self.frame_no)

                if (self.frame_no - 1) % self.every_n == 0:
                    started = time.perf_counter()
                    self.detections = self.detector.detect(frame)
                    self.detect_ms = (time.perf_counter() - started) * 1000
                    for alert in self.confirmer.update(self.detections, now, self.frame_no):
                        self.alerts.append(alert)
                        if self.on_alert:
                            self.on_alert(alert)

                annotated = self.draw(frame)
                self._write(annotated, src.fps)
                self._tick()
                if self.on_frame:
                    self.on_frame(annotated, self)
                if self.max_frames and self.frame_no >= self.max_frames:
                    break
        except Exception as exc:
            self.state = "error"
            self.last_error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            src.release()
            if self._writer is not None:
                self._writer.release()
            if self.state != "error":
                self.state = "stopped" if self._stop.is_set() else "finished"
        return self

    def _tick(self) -> None:
        self._ticks.append(time.perf_counter())
        if len(self._ticks) >= 2:
            span = self._ticks[-1] - self._ticks[0]
            self.fps = (len(self._ticks) - 1) / span if span > 0 else 0.0

    def _write(self, frame: np.ndarray, fps: float) -> None:
        if self.record is None:
            return
        if self._writer is None:
            self.record.parent.mkdir(parents=True, exist_ok=True)
            rate = fps if 1 <= fps <= 60 else 10.0
            self._writer = cv2.VideoWriter(str(self.record), cv2.VideoWriter_fourcc(*"MJPG"),
                                           rate, (frame.shape[1], frame.shape[0]))
        self._writer.write(frame)

    @staticmethod
    def _label(img, text, origin, colour, scale=0.5):
        cv2.putText(img, text, origin, FONT, scale, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, text, origin, FONT, scale, colour, 1, cv2.LINE_AA)

    def draw(self, frame: np.ndarray) -> np.ndarray:
        """Red box = confirmed alert. Amber = seen, still being watched. That amber stage is
        worth showing: it is how you tell "the detector saw nothing" from "the detector saw
        something and decided against it"."""
        out = frame.copy()
        height = out.shape[0]

        for track in self.confirmer.pending_tracks():
            x1, y1, x2, y2 = track.bbox
            cv2.rectangle(out, (x1, y1), (x2, y2), AMBER, 1)
            self._label(out, f"watching {track.hits}/{self.confirmer.confirm_hits}",
                        (x1, max(12, y1 - 6)), AMBER, 0.45)

        for track in self.confirmer.confirmed_tracks():
            x1, y1, x2, y2 = track.bbox
            cv2.rectangle(out, (x1, y1), (x2, y2), RED, 3)
            self._label(out, f"{track.label.upper()} {track.confidence:.0%}",
                        (x1, max(14, y1 - 8)), RED, 0.6)

        detector = getattr(self.detector, "name", type(self.detector).__name__)
        self._label(out, f"{self.fps:.1f} fps | detect {self.detect_ms:.0f} ms | {detector}",
                    (8, 20), WHITE, 0.5)

        confirmed = len(self.confirmer.confirmed_tracks())
        if confirmed:
            cv2.rectangle(out, (0, 0), (out.shape[1] - 1, height - 1), RED, 6)
            self._label(out, f"FIRE ALARM - {confirmed} region(s)", (8, height - 14), RED, 0.7)
        elif getattr(self.detector, "warming_up", False):
            self._label(out, "learning the scene...", (8, height - 14), GREY, 0.5)
        return out

    def summary(self) -> dict:
        by_label: dict = {}
        for alert in self.alerts:
            by_label[alert.label] = by_label.get(alert.label, 0) + 1
        return {
            "source": mask_credentials(self.source),
            "state": self.state,
            "frames": self.frame_no,
            "fps": round(self.fps, 1),
            "detect_ms": round(self.detect_ms, 1),
            "alerts": len(self.alerts),
            "alerts_by_label": by_label,
            "first_alert_frame": self.alerts[0].frame_no if self.alerts else None,
            "last_error": self.last_error,
        }
