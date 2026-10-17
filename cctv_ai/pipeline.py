"""One camera, end to end: frames -> detectors -> tracker -> feature rules -> alerts -> picture.

    frame_source.py   gets the frames
    detectors/        find the objects in a frame
    tracking.py       gives each object a stable id across frames
    features/         the 15 feature rules decide what matters
    rule_engine.py    runs them and raises the alerts
    this file         glues it together and draws the result

Two ways of running, and the difference matters on a slow machine:

  files (an uploaded video)   detection runs inline, every `every_n`-th frame. Deterministic:
                              the same clip always gives the same alerts at the same times.
  live cameras and phones     detection runs in its own thread on whatever the newest frame
                              is, while the main loop keeps grabbing and drawing frames at
                              full speed. The picture stays smooth and current even when one
                              round of detection takes half a second, which is what makes
                              the phone stream watchable on a weak CPU. Boxes are drawn from
                              the most recent finished detection, so they lag by that much -
                              the header shows exactly how long detection is taking.
"""
from __future__ import annotations

import statistics
import threading
import time
import traceback
from collections import deque
from pathlib import Path
from typing import Callable, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .alerts import Alert, AlertManager
from .camera_config import CameraRules
from .detectors.base import BaseDetector, Detection
from .features import default_features, filter_detections
from .frame_source import FrameSource, is_live_source, mask_credentials
from .rule_engine import RuleEngine
from .tracking import IouTracker, Track
from .zones import ZONE_COLORS

FONT = cv2.FONT_HERSHEY_SIMPLEX
PEOPLE_SMOOTHING = 5      # detection rounds the people counter is smoothed over
FLAG_SECONDS = 4.0        # how long a box stays red after its alert


class CameraWorker:
    """Runs the full pipeline for one camera, in the calling thread (run) or its own (start)."""

    def __init__(
        self,
        camera_id: str,
        source,
        detectors: List[BaseDetector],
        rules: Optional[CameraRules] = None,
        alert_manager: Optional[AlertManager] = None,
        every_n: int = 2,
        width: int = 640,
        realtime: Optional[bool] = None,
        tracker: Optional[IouTracker] = None,
        on_frame: Optional[Callable[[np.ndarray, "CameraWorker"], None]] = None,
        max_frames: Optional[int] = None,
        reconnect: bool = True,
        reconnect_delay: float = 3.0,
        jpeg_quality: int = 80,
        pace: bool = False,
        record_path: Optional[str | Path] = None,
        detect_async: Optional[bool] = None,
    ):
        self.camera_id = str(camera_id)
        self.source = source
        self.detectors = list(detectors)
        self.rules = rules if rules is not None else CameraRules(camera_id=self.camera_id)
        # explicit None checks: an empty AlertManager has len() == 0 and must still be reused
        self.alerts = alert_manager if alert_manager is not None else AlertManager(cooldown_seconds=self.rules.cooldown_seconds)
        self.engine = RuleEngine(self.rules, self.alerts)
        # one missed detection round should not make a person vanish from the count
        self.tracker = tracker if tracker is not None else IouTracker(report_misses=1)
        self.every_n = max(1, int(every_n))
        self.width = int(width) if width else 0
        self.realtime = realtime
        # live sources detect on a second thread so a slow CPU never stalls the picture
        self.detect_async = is_live_source(source) if detect_async is None else bool(detect_async)
        self.on_frame = on_frame
        self.max_frames = int(max_frames) if max_frames else None
        self.reconnect = bool(reconnect)
        self.reconnect_delay = float(reconnect_delay)
        self.jpeg_quality = int(jpeg_quality)
        self.pace = bool(pace)  # play files no faster than their own frame rate
        self.record_path = Path(record_path) if record_path else None
        self._writer: Optional[cv2.VideoWriter] = None
        self._pace_start: Optional[float] = None

        self.state = "created"
        self.frame_no = 0
        self.total_frames = 0
        self.detections_run = 0
        self.fps = 0.0
        self.detect_ms = 0.0
        self.detect_fps = 0.0
        self.dropped_frames = 0
        self.last_error: Optional[str] = None
        self.started_at: Optional[float] = None
        self.source_fps = 0.0
        self.latest_tracks: List[Track] = []
        self.latest_detections: List[Detection] = []
        self.alert_count = 0
        self.people_max = 0  # most people seen at the same time

        self._flagged: Dict[int, float] = {}
        self._last_alert: Optional[Alert] = None
        self._last_alert_at = 0.0
        self._frame: Optional[np.ndarray] = None
        self._frame_id = 0
        self._jpeg: Optional[bytes] = None
        self._jpeg_id = -1
        self._tick_times: Deque[float] = deque(maxlen=40)
        # a tuple, replaced whole, so the API thread can read it while detection writes it
        self._people_samples: Tuple[int, ...] = ()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        # async detection: the newest frame waiting to be looked at
        self._pending: Optional[tuple] = None
        self._pending_lock = threading.Lock()
        self._pending_new = threading.Event()
        self._detect_thread: Optional[threading.Thread] = None
        self._min_detect_interval = 0.0

    # -- lifecycle ----------------------------------------------------------

    def start(self) -> "CameraWorker":
        if self._thread is not None and self._thread.is_alive():
            return self
        self._stop.clear()
        self._thread = threading.Thread(target=self.run, name=f"camera-{self.camera_id}", daemon=True)
        self._thread.start()
        return self

    def stop(self, join: bool = True, timeout: float = 5.0) -> None:
        self._stop.set()
        self._pending_new.set()
        if join and self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout)

    def is_alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def run(self) -> None:
        self.state = "starting"
        self.started_at = time.time()
        source = FrameSource(self.source, realtime=self.realtime, reconnect_delay=self.reconnect_delay)
        try:
            while not self._stop.is_set():
                if not source.is_open:
                    if not source.open():
                        self.last_error = f"cannot open source {mask_credentials(self.source)}"
                        if not (source.is_live and self.reconnect):
                            self.state = "error"
                            break
                        self.state = "reconnecting"
                        self._stop.wait(source.reconnect_delay)
                        continue
                    self.source_fps = source.fps
                    self.total_frames = source.frame_count
                    self.state = "running"
                    self.last_error = None
                    self._start_detect_thread(source.fps)

                frame = source.read()
                if frame is None:
                    if source.is_live and self.reconnect:
                        self.last_error = "stream dropped, reconnecting"
                        self.state = "reconnecting"
                        source.release()
                        self._stop.wait(source.reconnect_delay)
                        continue
                    break

                self.frame_no += 1
                self.dropped_frames = source.dropped
                if self.pace and not source.is_live and source.fps > 0:
                    if self._pace_start is None:
                        self._pace_start = time.perf_counter()
                    due = self._pace_start + (self.frame_no - 1) / source.fps
                    wait = due - time.perf_counter()
                    if wait > 0:
                        self._stop.wait(wait)
                now = source.frame_time(self.frame_no)
                frame = self._resize(frame)
                self._offer(frame, now)
                annotated = self._annotate(frame, now)
                self._record(annotated, source.fps)
                with self._lock:
                    self._frame = annotated
                    self._frame_id += 1
                self._tick()
                if self.on_frame is not None:
                    self.on_frame(annotated, self)
                if self.max_frames and self.frame_no >= self.max_frames:
                    break
        except Exception as exc:  # keep the thread alive long enough to report
            self.last_error = f"{type(exc).__name__}: {exc}"
            self.state = "error"
            traceback.print_exc()
        finally:
            self._stop_detect_thread()
            source.release()
            if self._writer is not None:
                self._writer.release()
                self._writer = None
            if self.state != "error":
                self.state = "stopped" if self._stop.is_set() else "finished"

    def _record(self, frame: np.ndarray, source_fps: float) -> None:
        if self.record_path is None:
            return
        if self._writer is None:
            self.record_path.parent.mkdir(parents=True, exist_ok=True)
            fps = source_fps if 1.0 <= source_fps <= 60.0 else 10.0
            self._writer = cv2.VideoWriter(str(self.record_path), cv2.VideoWriter_fourcc(*"MJPG"), fps,
                                           (frame.shape[1], frame.shape[0]))
            if not self._writer.isOpened():
                self.last_error = f"cannot write {self.record_path}"
                self._writer = None
                self.record_path = None
                return
        self._writer.write(frame)

    # -- detection scheduling ----------------------------------------------

    def _start_detect_thread(self, source_fps: float) -> None:
        """Live sources detect on their own thread. `every_n` becomes a rate limit rather
        than a frame count: with every_n=2 on a 15 fps camera, at most ~7 rounds a second,
        and fewer if the CPU cannot keep up. Nothing ever waits for detection to finish."""
        if not self.detect_async or self._detect_thread is not None:
            return
        fps = source_fps if source_fps and source_fps > 0 else 15.0
        self._min_detect_interval = self.every_n / fps
        self._detect_thread = threading.Thread(target=self._detect_loop, name=f"detect-{self.camera_id}", daemon=True)
        self._detect_thread.start()

    def _stop_detect_thread(self) -> None:
        thread, self._detect_thread = self._detect_thread, None
        if thread is not None and thread is not threading.current_thread():
            self._pending_new.set()
            thread.join(timeout=3.0)

    def _detect_loop(self) -> None:
        while not self._stop.is_set():
            started = time.perf_counter()
            with self._pending_lock:
                pending, self._pending = self._pending, None
                self._pending_new.clear()
            if pending is None:
                self._pending_new.wait(0.5)
                continue
            try:
                self._detect(*pending)
            except Exception as exc:
                self.last_error = f"detection failed: {type(exc).__name__}: {exc}"
                traceback.print_exc()
            wait = self._min_detect_interval - (time.perf_counter() - started)
            if wait > 0:
                self._stop.wait(wait)

    def _offer(self, frame: np.ndarray, now: float) -> None:
        """Hand this frame to the detector. Async: leave it for the detection thread,
        replacing whatever it had not got to yet. Sync: run it here, every Nth frame."""
        if self.detect_async:
            with self._pending_lock:
                self._pending = (frame, now)
            self._pending_new.set()
        elif (self.frame_no - 1) % self.every_n == 0:
            self._detect(frame, now)

    # -- per-frame steps ----------------------------------------------------

    def _resize(self, frame: np.ndarray) -> np.ndarray:
        if self.width <= 0 or frame.shape[1] == self.width:
            return frame
        scale = self.width / frame.shape[1]
        return cv2.resize(frame, (self.width, max(1, int(round(frame.shape[0] * scale)))))

    def _detect(self, frame: np.ndarray, now: float) -> None:
        t0 = time.perf_counter()
        detections: List[Detection] = []
        for detector in self.detectors:
            detections.extend(detector.detect(frame))
        detections = filter_detections(detections, self.rules.features)  # only switched-on features
        self.detect_ms = (time.perf_counter() - t0) * 1000.0
        self.detect_fps = 1000.0 / self.detect_ms if self.detect_ms > 0 else 0.0
        self.detections_run += 1

        tracks = self.tracker.update(detections, now)
        new_alerts = self.engine.evaluate(tracks, frame.shape, now, frame)
        self.latest_detections = detections
        self.latest_tracks = tracks
        self._record_people(sum(1 for t in tracks if t.category == "person"))
        self.people_max = max(self.people_max, self.people_now())

        flagged = dict(self._flagged)
        for alert in new_alerts:
            self.alert_count += 1
            self._last_alert = alert
            self._last_alert_at = now
            if alert.track_id is not None:
                flagged[alert.track_id] = now
        self._flagged = {tid: t for tid, t in flagged.items() if now - t <= FLAG_SECONDS}

    def _tick(self) -> None:
        # frames per second over the last few seconds, so bursts do not distort it
        self._tick_times.append(time.perf_counter())
        if len(self._tick_times) >= 2:
            span = self._tick_times[-1] - self._tick_times[0]
            self.fps = (len(self._tick_times) - 1) / span if span > 0 else 0.0

    @staticmethod
    def _text(img, text, org, scale=0.5, color=(255, 255, 255), thickness=1):
        cv2.putText(img, text, org, FONT, scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
        cv2.putText(img, text, org, FONT, scale, color, thickness, cv2.LINE_AA)

    # -- counting -----------------------------------------------------------

    def _record_people(self, count: int) -> None:
        self._people_samples = (self._people_samples + (int(count),))[-PEOPLE_SMOOTHING:]

    def people_now(self) -> int:
        """How many people are in view, smoothed over the last few detection rounds.

        The raw per-round number jitters: one round misses somebody behind a pillar, the next
        splits one person into two boxes. Taking the median of the recent rounds removes both
        without adding any real delay - a person who genuinely walks in is counted within two
        rounds, which is a fraction of a second.
        """
        if not self._people_samples:
            return 0
        return int(statistics.median(self._people_samples))

    def counts(self) -> Dict[str, int]:
        """How many tracked objects of each category are in view right now."""
        counts: Dict[str, int] = {}
        for track in self.latest_tracks:
            counts[track.category] = counts.get(track.category, 0) + 1
        return counts

    def faces_now(self) -> int:
        """Faces in view right now. Counted separately from people: not everyone is facing
        the camera, so this is always the smaller number."""
        return sum(1 for t in self.latest_tracks if t.category == "face")

    def object_counts(self) -> Dict[str, int]:
        """Everything in view that is not a person, a vehicle or a face, by class name."""
        counts: Dict[str, int] = {}
        for track in self.latest_tracks:
            if track.category not in ("person", "vehicle", "face"):
                counts[track.class_name] = counts.get(track.class_name, 0) + 1
        return counts

    def _draw_counter(self, out: np.ndarray) -> None:
        """Top-right counter: people and vehicles in view now, and the running totals.

        Sized off the frame width so it is still readable when the stream is squeezed onto
        a phone screen.
        """
        counts = self.counts()
        seen = self.tracker.confirmed_by_category
        people = self.people_now()
        height, width = out.shape[:2]
        scale = max(0.75, width / 720)
        pad = int(8 * scale)

        label = f"PEOPLE {people}"
        vehicles = counts.get("vehicle", 0)
        if self.rules.enabled("vehicle") or vehicles or seen.get("vehicle"):
            label += f"   VEHICLES {vehicles}"
        # faces are counted separately from people on purpose: a camera at a door sees one
        # person and one face, a camera over a crowd sees twelve people and three faces, and
        # the gap between the two numbers is what tells you how many are turned away
        faces = counts.get("face", 0)
        if self.rules.enabled("face_access") or faces or seen.get("face"):
            label += f"   FACES {faces}"
        (text_w, text_h), _ = cv2.getTextSize(label, FONT, scale, 2)

        totals = [f"{name}s {n}" for name, n in sorted(seen.items())
                  if name in ("person", "vehicle", "face")]
        line2 = ("total seen: " + ", ".join(totals)) if totals else ""
        others = [f"{name} {n}" for name, n in sorted(self.object_counts().items())
                  if name != "face"]   # already in the headline
        if others:
            line2 = (line2 + "   " if line2 else "") + "objects: " + ", ".join(others)
        (line2_w, line2_h), _ = cv2.getTextSize(line2, FONT, 0.5 * scale, 1) if line2 else ((0, 0), 0)

        box_w = max(text_w, line2_w) + 2 * pad
        box_h = text_h + (line2_h + pad if line2 else 0) + 2 * pad
        x0 = max(0, width - box_w - pad)
        panel = out[0:min(height, box_h + pad), x0:width]
        cv2.addWeighted(panel, 0.35, np.zeros_like(panel), 0.0, 0.0, panel)   # dim, not solid black

        active = people or vehicles or faces
        cv2.putText(out, label, (x0 + pad, pad + text_h), FONT, scale,
                    (255, 255, 255) if active else (170, 170, 170), 2, cv2.LINE_AA)
        if line2:
            self._text(out, line2, (x0 + pad, pad + text_h + line2_h + pad), 0.5 * scale, (230, 230, 230), 1)

    def _annotate(self, frame: np.ndarray, now: float) -> np.ndarray:
        out = frame.copy()
        height, width = out.shape[:2]
        flagged = self._flagged
        for zone in self.rules.zones:
            color = ZONE_COLORS.get(zone.kind, (255, 255, 255))
            pts = zone.pixels(width, height)
            cv2.polylines(out, [pts], True, color, 2)
            x, y = int(pts[0][0][0]), int(pts[0][0][1])
            self._text(out, f"{zone.kind}: {zone.name}", (x + 4, min(height - 4, y + 16)), 0.45, color)
        self._draw_counter(out)   # before the boxes: a detection box is never dimmed by it
        for track in self.latest_tracks:
            x1, y1, x2, y2 = track.bbox
            color = (0, 0, 255) if track.track_id in flagged else (200, 200, 200)
            cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
            label = f"{track.class_name} #{track.track_id}"
            if track.activity:
                label += f" [{track.activity}]"
            if track.ppe:
                label += f" {{{track.ppe}}}"
            self._text(out, label, (x1, max(12, y1 - 6)), 0.5, color)
        header = (f"{self.camera_id}  {self.fps:.1f} fps  detect {self.detect_ms:.0f} ms  "
                  f"tracks {len(self.latest_tracks)}")
        self._text(out, header, (8, 20), 0.55, (255, 255, 255), 1)
        if self._last_alert is not None and now - self._last_alert_at <= FLAG_SECONDS:
            self._text(out, f"ALERT {self._last_alert.type}: {self._last_alert.message}",
                       (8, height - 12), 0.55, (0, 0, 255), 1)
        return out

    # -- read side ----------------------------------------------------------

    def latest_frame(self) -> Optional[np.ndarray]:
        with self._lock:
            return None if self._frame is None else self._frame.copy()

    def frame_id(self) -> int:
        with self._lock:
            return self._frame_id

    def wait_for_frame(self, after: int, timeout: float = 1.0) -> int:
        """Block until a frame newer than `after` is ready, and return its id. The MJPEG
        stream uses this instead of polling, so the browser gets each frame as soon as it
        exists and the server does not burn CPU checking."""
        deadline = time.monotonic() + timeout
        while True:
            with self._lock:
                current = self._frame_id
            if current != after or time.monotonic() >= deadline:
                return current
            time.sleep(0.005)

    def snapshot_jpeg(self, scale: float = 1.0, quality: Optional[int] = None) -> Optional[bytes]:
        """The newest annotated frame as JPEG. `scale` below 1 shrinks it, which is how a
        phone on mobile data gets a stream it can actually keep up with."""
        resize = scale and scale != 1.0
        with self._lock:
            frame, fid = self._frame, self._frame_id
            if frame is None:
                return None
            if self._jpeg_id == fid and not resize and quality is None:
                return self._jpeg
        if resize:
            frame = cv2.resize(frame, (max(1, int(frame.shape[1] * scale)), max(1, int(frame.shape[0] * scale))))
        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality or self.jpeg_quality)])
        if not ok:
            return None
        data = buf.tobytes()
        if not resize and quality is None:
            with self._lock:
                self._jpeg, self._jpeg_id = data, fid
        return data

    def summary(self) -> dict:
        """Totals for a finished (or running) job: alerts by type, people seen, duration."""
        by_type: Dict[str, int] = {}
        for alert in self.alerts.recent(limit=100000, camera_id=self.camera_id):
            by_type[alert["type"]] = by_type.get(alert["type"], 0) + 1
        return {
            "camera_id": self.camera_id,
            "state": self.state,
            "frames": self.frame_no,
            "total_frames": self.total_frames,
            "duration_seconds": round(self.frame_no / self.source_fps, 1) if self.source_fps > 0 else None,
            "objects_tracked": self.tracker.total_created,
            "seen_by_category": dict(self.tracker.confirmed_by_category),
            "people_max": self.people_max,
            "alerts": self.alert_count,
            "alerts_by_type": by_type,
            "record_path": str(self.record_path) if self.record_path else None,
        }

    def status(self) -> dict:
        return {
            "camera_id": self.camera_id,
            "source": mask_credentials(self.source),
            "kind": "camera" if is_live_source(self.source) else "video",
            "state": self.state,
            "alive": self.is_alive(),
            "frames": self.frame_no,
            "total_frames": self.total_frames,
            "progress": round(min(1.0, self.frame_no / self.total_frames), 3) if self.total_frames else None,
            "detections_run": self.detections_run,
            "fps": round(self.fps, 1),
            "detect_ms": round(self.detect_ms, 1),
            "detect_async": self.detect_async,
            "dropped_frames": self.dropped_frames,
            "every_n": self.every_n,
            "width": self.width,
            "features": sorted(self.rules.features if self.rules.features is not None else default_features()),
            "counts": self.counts(),
            "objects": self.object_counts(),
            "seen": dict(self.tracker.confirmed_by_category),
            "people": self.people_now(),
            "people_max": self.people_max,
            "faces": self.faces_now(),
            "faces_seen": self.tracker.confirmed_by_category.get("face", 0),
            "tracks": [t.as_dict() for t in self.latest_tracks],
            "alerts": self.alert_count,
            "last_alert": self._last_alert.as_dict() if self._last_alert else None,
            "last_error": self.last_error,
            "uptime_seconds": round(time.time() - self.started_at, 1) if self.started_at else 0.0,
        }
