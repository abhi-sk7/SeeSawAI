"""Lightweight multi-object tracker: greedy IoU matching with a centroid-distance fallback.

This is what gives each person or vehicle a stable id (#1, #2, ...) across frames, so the
counter can say "3 people now, 17 seen in total" and the timing features (loitering, object
left behind, wrong direction) have a history to measure.

Good enough for people and vehicles on CCTV at a few detections per second, and it needs
nothing beyond numpy. A track that vanishes for a moment (someone walks behind a pillar) is
revived with its original id by `_revive`, so the running total does not count them twice.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple

from .detectors.base import Detection, box_iou

# How many recent detection rounds Track.seen remembers. A feature that asks "has this held?"
# asks for N hits inside this window, which tolerates the odd missed round - the thing that
# separates a real event from one lucky frame, and a real event from one unlucky frame.
CONFIRM_WINDOW = 8


def centroid_of(bbox) -> Tuple[float, float]:
    x1, y1, x2, y2 = bbox
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0


@dataclass
class Track:
    track_id: int
    bbox: List[int]
    class_name: str
    confidence: float
    first_seen: float
    last_seen: float
    hits: int = 1
    misses: int = 0
    category: str = "object"  # person, vehicle, bag, face, weapon, fire_smoke, ppe, object
    activity: str = ""        # set by features/f13_human_activity.py: standing, walking, running, fallen
    ppe: str = ""             # set by features/f07_ppe.py: "vest+helmet", "no helmet", ""
    # (time, cx, cy) samples, oldest first
    history: Deque[Tuple[float, float, float]] = field(default_factory=lambda: deque(maxlen=3000))
    # One entry per detection round since this track appeared: True when it was matched that
    # round, False when it was missed. `hits` counts matches for all time, which is the wrong
    # question for "is this real *right now*" - a region detected 30 times an hour ago and not
    # since has a high `hits` and is gone. See recent_hits().
    seen: Deque[bool] = field(default_factory=lambda: deque(maxlen=CONFIRM_WINDOW))

    @property
    def centroid(self) -> Tuple[float, float]:
        return centroid_of(self.bbox)

    @property
    def foot(self) -> Tuple[float, float]:
        """Bottom-centre of the box, i.e. where a person stands. Zone checks use this."""
        x1, _, x2, y2 = self.bbox
        return (x1 + x2) / 2.0, float(y2)

    @property
    def age(self) -> float:
        return self.last_seen - self.first_seen

    @property
    def diagonal(self) -> float:
        x1, y1, x2, y2 = self.bbox
        return math.hypot(x2 - x1, y2 - y1)

    def samples_since(self, seconds: float) -> List[Tuple[float, float, float]]:
        """History covering the last `seconds`, plus the one sample just before the window."""
        cutoff = self.last_seen - seconds
        samples = list(self.history)
        start = max(0, len(samples) - 1)
        for i, sample in enumerate(samples):
            if sample[0] >= cutoff:
                start = max(0, i - 1)
                break
        return samples[start:]

    def displacement(self, window_seconds: float) -> Tuple[float, float, float]:
        """(dx, dy, dt) from the oldest sample in the window to the newest."""
        samples = self.samples_since(window_seconds)
        if len(samples) < 2:
            return 0.0, 0.0, 0.0
        t0, x0, y0 = samples[0]
        t1, x1, y1 = samples[-1]
        return x1 - x0, y1 - y0, t1 - t0

    def path_length(self, window_seconds: float) -> float:
        """Total distance walked inside the window, in pixels. Compare it with
        `displacement` to tell "crossed the frame" from "thrashed about in one spot"."""
        samples = self.samples_since(window_seconds)
        total = 0.0
        for (_, x0, y0), (_, x1, y1) in zip(samples, samples[1:]):
            total += math.hypot(x1 - x0, y1 - y0)
        return total

    def speed(self, window_seconds: float = 1.0) -> float:
        """Net movement in box diagonals per second: standing still ~0, walking ~0.3,
        running above ~0.6. Diagonals rather than pixels, so distance from the camera
        does not change the number."""
        dx, dy, dt = self.displacement(window_seconds)
        if dt <= 0 or self.diagonal <= 0:
            return 0.0
        return math.hypot(dx, dy) / dt / self.diagonal

    def agitation(self, window_seconds: float = 1.5) -> float:
        """How much the box moves about without getting anywhere, in diagonals per second.
        Walking past scores near zero (the path *is* the displacement); a scuffle scores high."""
        samples = self.samples_since(window_seconds)
        if len(samples) < 3 or self.diagonal <= 0:
            return 0.0
        span = samples[-1][0] - samples[0][0]
        if span <= 0:
            return 0.0
        dx, dy, _ = self.displacement(window_seconds)
        wandered = max(0.0, self.path_length(window_seconds) - math.hypot(dx, dy))
        return wandered / span / self.diagonal

    def travel_span(self, window_seconds: float) -> Tuple[float, float]:
        """(seconds covered by history, farthest distance from the current position) in the window."""
        samples = self.samples_since(window_seconds)
        if not samples:
            return 0.0, 0.0
        cx, cy = self.centroid
        radius = max(math.hypot(x - cx, y - cy) for _, x, y in samples)
        return self.last_seen - samples[0][0], radius

    def recent_hits(self, window: Optional[int] = None) -> int:
        """How many of the last `window` detection rounds this track was actually matched in.

        This is what a confirmation rule should ask, not `hits`. A fire that is detected in 5
        of the last 8 rounds is a fire; one that scored 3 hits in a row forty rounds ago and
        has been missed ever since is a reflection that has moved on.
        """
        recent = list(self.seen)
        if window is not None:
            recent = recent[-int(window):]
        return sum(1 for ok in recent if ok)

    def hit_ratio(self, window: Optional[int] = None) -> float:
        """recent_hits as a fraction of the rounds actually observed, 0.0 when there are none."""
        recent = list(self.seen)
        if window is not None:
            recent = recent[-int(window):]
        return (sum(1 for ok in recent if ok) / len(recent)) if recent else 0.0

    def confirmed(self, hits: int = 4, window: int = CONFIRM_WINDOW) -> bool:
        """`hits` of the last `window` detection rounds. The anti-false-alarm test."""
        return self.recent_hits(window) >= int(hits)

    def as_dict(self) -> dict:
        return {
            "track_id": self.track_id,
            "class_name": self.class_name,
            "category": self.category,
            "confidence": round(float(self.confidence), 3),
            "bbox": [int(v) for v in self.bbox],
            "age_seconds": round(self.age, 2),
            "hits": self.hits,
            "recent_hits": self.recent_hits(),
            "window": len(self.seen),
            "activity": self.activity,
            "ppe": self.ppe,
        }


class IouTracker:
    """Assigns stable ids to detections across frames.

    Matching is greedy on IoU first; leftovers are matched by centroid distance within
    one box diagonal, which catches fast movers when detection runs at a low rate.
    A track is reported once it has `min_hits` matches, and dropped after `max_misses`
    consecutive detection rounds without a match.

    A dropped track is remembered for `reid_seconds`. If an object of the same class turns up
    near where it was lost, it gets its old id back instead of a fresh one. Without this the
    running total climbs every time someone is briefly hidden, which is the main reason a
    people counter drifts upwards over an afternoon.
    """

    def __init__(
        self,
        iou_threshold: float = 0.3,
        max_misses: int = 10,
        min_hits: int = 2,
        distance_ratio: float = 1.0,
        reid_seconds: float = 2.5,
        reid_distance_ratio: float = 1.0,
        report_misses: int = 0,
    ):
        self.iou_threshold = float(iou_threshold)
        self.max_misses = int(max_misses)
        self.min_hits = int(min_hits)
        self.distance_ratio = float(distance_ratio)
        self.reid_seconds = float(reid_seconds)
        self.reid_distance_ratio = float(reid_distance_ratio)
        # keep reporting a track that missed this many detection rounds. 1 stops the boxes
        # and the people counter from blinking when one round of detection misses somebody.
        self.report_misses = int(report_misses)
        self.tracks: Dict[int, Track] = {}
        self._lost: Dict[int, Track] = {}   # recently dropped, still eligible for their id back
        self._next_id = 1
        self.confirmed_by_category: Dict[str, int] = {}  # distinct objects that reached min_hits
        self.revived = 0                                 # how often an id was handed back

    def reset(self) -> None:
        self.tracks = {}
        self._lost = {}
        self._next_id = 1
        self.confirmed_by_category = {}
        self.revived = 0

    def _confirm(self, track: Track) -> None:
        if track.hits == self.min_hits:
            # a new dict rather than a mutation: the API thread reads this while the
            # detection thread writes it, and swapping the reference cannot be caught halfway
            counts = dict(self.confirmed_by_category)
            counts[track.category] = counts.get(track.category, 0) + 1
            self.confirmed_by_category = counts

    @property
    def total_created(self) -> int:
        """How many distinct tracks have existed so far."""
        return self._next_id - 1

    def update(self, detections: List[Detection], now: float) -> List[Track]:
        tracks = list(self.tracks.values())
        matched_tracks: set = set()
        matched_dets: set = set()

        if tracks and detections:
            pairs = []
            for i, track in enumerate(tracks):
                for j, det in enumerate(detections):
                    if det.class_name != track.class_name:
                        continue
                    score = box_iou(track.bbox, det.bbox)
                    if score >= self.iou_threshold:
                        pairs.append((score, i, j))
            pairs.sort(reverse=True)
            for _, i, j in pairs:
                if i in matched_tracks or j in matched_dets:
                    continue
                matched_tracks.add(i)
                matched_dets.add(j)
                self._absorb(tracks[i], detections[j], now)

            for i, track in enumerate(tracks):
                if i in matched_tracks:
                    continue
                tcx, tcy = track.centroid
                limit = self.distance_ratio * track.diagonal
                best_j, best_dist = None, None
                for j, det in enumerate(detections):
                    if j in matched_dets or det.class_name != track.class_name:
                        continue
                    dcx, dcy = centroid_of(det.bbox)
                    dist = math.hypot(dcx - tcx, dcy - tcy)
                    if dist <= limit and (best_dist is None or dist < best_dist):
                        best_j, best_dist = j, dist
                if best_j is not None:
                    matched_tracks.add(i)
                    matched_dets.add(best_j)
                    self._absorb(track, detections[best_j], now)

        for j, det in enumerate(detections):
            if j not in matched_dets:
                self._create(det, now)

        for i, track in enumerate(tracks):
            if i not in matched_tracks:
                track.misses += 1
                track.seen.append(False)   # a missed round counts against the confirmation window

        for tid, track in list(self.tracks.items()):
            if track.misses > self.max_misses:
                del self.tracks[tid]
                self._lost[tid] = track
        self._lost = {tid: t for tid, t in self._lost.items() if now - t.last_seen <= self.reid_seconds}
        return self.active_tracks()

    def active_tracks(self) -> List[Track]:
        return [t for t in self.tracks.values()
                if t.hits >= self.min_hits and t.misses <= self.report_misses]

    def _absorb(self, track: Track, det: Detection, now: float) -> None:
        track.bbox = [int(v) for v in det.bbox]
        track.confidence = float(det.confidence)
        track.hits += 1
        track.misses = 0
        track.seen.append(True)
        track.last_seen = now
        cx, cy = track.centroid
        track.history.append((now, cx, cy))
        self._confirm(track)

    def _revive(self, det: Detection, now: float) -> Optional[Track]:
        """Give a detection the id of a track that was lost nearby moments ago."""
        dcx, dcy = centroid_of(det.bbox)
        best, best_dist = None, None
        for track in self._lost.values():
            if track.class_name != det.class_name or now - track.last_seen > self.reid_seconds:
                continue
            tcx, tcy = track.centroid
            dist = math.hypot(dcx - tcx, dcy - tcy)
            if dist <= self.reid_distance_ratio * max(track.diagonal, 1.0) and (best_dist is None or dist < best_dist):
                best, best_dist = track, dist
        if best is None:
            return None
        self._lost.pop(best.track_id, None)
        best.misses = 0
        self.tracks[best.track_id] = best
        self._absorb(best, det, now)   # already confirmed, so the total is not counted again
        self.revived += 1
        return best

    def _create(self, det: Detection, now: float) -> Track:
        revived = self._revive(det, now)
        if revived is not None:
            return revived
        track = Track(
            track_id=self._next_id,
            bbox=[int(v) for v in det.bbox],
            class_name=det.class_name,
            confidence=float(det.confidence),
            first_seen=now,
            last_seen=now,
            category=str(det.category or "object"),
        )
        track.seen.append(True)
        cx, cy = track.centroid
        track.history.append((now, cx, cy))
        self.tracks[track.track_id] = track
        self._next_id += 1
        self._confirm(track)
        return track
