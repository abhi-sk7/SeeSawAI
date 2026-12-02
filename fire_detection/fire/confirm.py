"""Turning detections into alerts: the layer that decides what is worth waking somebody for.

A detection on a single frame is never an alert, whichever detector produced it. Both of them
make the same kind of mistake - one frame where a reflection, a headlight or a blurry orange
thing scores high. What a real fire does, and a mistake does not, is *stay*: the same region
keeps being detected, frame after frame, in roughly the same place.

So every region is tracked by overlap, and an alert needs CONFIRM_HITS detections inside the
last CONFIRM_WINDOW frames. With the defaults (4 of 8) a single bad frame changes nothing, two
bad frames in a row change nothing, and a real fire is confirmed in well under a second at
10 fps.

This is also where the cooldown lives, so a fire that burns for ten minutes raises an alert
every ALERT_COOLDOWN seconds rather than ten thousand of them.
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional

from . import config
from .detection import Detection, iou


@dataclass
class Track:
    """One region being watched across frames."""

    track_id: int
    label: str
    bbox: List[int]
    confidence: float
    first_seen: float
    last_seen: float
    misses: int = 0
    alerted_at: Optional[float] = None
    # True for a frame the region was detected in, False for one it was missed in
    seen: Deque[bool] = field(default_factory=lambda: deque(maxlen=config.CONFIRM_WINDOW))

    @property
    def hits(self) -> int:
        return sum(self.seen)

    @property
    def age(self) -> float:
        return self.last_seen - self.first_seen

    def confirmed(self, needed: int = config.CONFIRM_HITS) -> bool:
        return self.hits >= needed

    def as_dict(self) -> dict:
        return {"id": self.track_id, "label": self.label, "bbox": [int(v) for v in self.bbox],
                "confidence": round(self.confidence, 3), "hits": self.hits,
                "window": len(self.seen), "age_seconds": round(self.age, 2),
                "confirmed": self.confirmed()}


@dataclass
class Alert:
    label: str
    confidence: float
    bbox: List[int]
    track_id: int
    frame_no: int
    at: float = field(default_factory=time.time)
    held_for: float = 0.0

    @property
    def message(self) -> str:
        return (f"{self.label.upper()} detected (#{self.track_id}, {self.confidence:.0%} sure, "
                f"held {self.held_for:.1f}s)")

    def as_dict(self) -> dict:
        return {"label": self.label, "confidence": round(self.confidence, 3),
                "bbox": [int(v) for v in self.bbox], "track_id": self.track_id,
                "frame": self.frame_no, "message": self.message,
                "time": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(self.at))}


class Confirmer:
    """Tracks regions across frames and emits an alert only once one has held."""

    def __init__(
        self,
        confirm_hits: int = config.CONFIRM_HITS,
        window: int = config.CONFIRM_WINDOW,
        track_iou: float = config.TRACK_IOU,
        max_misses: int = config.TRACK_MISSES,
        cooldown: float = config.ALERT_COOLDOWN,
    ):
        self.confirm_hits = int(confirm_hits)
        self.window = int(window)
        self.track_iou = float(track_iou)
        self.max_misses = int(max_misses)
        self.cooldown = float(cooldown)
        self.tracks: Dict[int, Track] = {}
        self.alerts: List[Alert] = []
        self._next_id = 1

    def reset(self) -> None:
        self.tracks.clear()
        self.alerts.clear()
        self._next_id = 1

    def update(self, detections: List[Detection], now: float, frame_no: int = 0) -> List[Alert]:
        """Feed one frame's detections. Returns the alerts raised by this frame (usually none)."""
        matched_tracks, matched_dets = set(), set()

        pairs = sorted(
            ((iou(t.bbox, d.bbox), tid, j)
             for tid, t in self.tracks.items()
             for j, d in enumerate(detections) if d.label == t.label),
            reverse=True,
        )
        for score, tid, j in pairs:
            if score < self.track_iou or tid in matched_tracks or j in matched_dets:
                continue
            matched_tracks.add(tid)
            matched_dets.add(j)
            track = self.tracks[tid]
            track.bbox = list(detections[j].bbox)
            track.confidence = float(detections[j].confidence)
            track.last_seen = now
            track.misses = 0
            track.seen.append(True)

        for j, detection in enumerate(detections):
            if j in matched_dets:
                continue
            track = Track(self._next_id, detection.label, list(detection.bbox),
                          float(detection.confidence), now, now)
            track.seen.append(True)
            self.tracks[self._next_id] = track
            self._next_id += 1

        for tid, track in list(self.tracks.items()):
            if tid in matched_tracks:
                continue
            track.misses += 1
            track.seen.append(False)
            if track.misses > self.max_misses:
                del self.tracks[tid]

        return self._raise(now, frame_no)

    def _raise(self, now: float, frame_no: int) -> List[Alert]:
        raised: List[Alert] = []
        for track in self.tracks.values():
            if not track.confirmed(self.confirm_hits):
                continue
            if track.alerted_at is not None and now - track.alerted_at < self.cooldown:
                continue
            track.alerted_at = now
            alert = Alert(track.label, track.confidence, list(track.bbox), track.track_id,
                          frame_no, held_for=track.age)
            self.alerts.append(alert)
            raised.append(alert)
        return raised

    def confirmed_tracks(self) -> List[Track]:
        return [t for t in self.tracks.values() if t.confirmed(self.confirm_hits)]

    def pending_tracks(self) -> List[Track]:
        """Regions being watched that have not earned an alert yet - worth drawing in a
        different colour so you can see the detector thinking."""
        return [t for t in self.tracks.values() if not t.confirmed(self.confirm_hits)]
