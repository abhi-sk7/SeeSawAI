"""Stable ids for anything, from any module.

The tracker does not know or care what it is tracking. Give it person boxes and it tracks
people; give it forklifts, bags, or the output of a model you trained last night, and it tracks
those. That is what makes "track this object" a configuration choice rather than a code change:

    tracker.track(detections, now)                 # everything
    tracker.track(detections, now, labels={"bag"}) # only bags

Why it matters beyond pretty numbers: an id is what turns a detection into an *event*. Without
one you can say "a person is in frame"; with one you can say "person #7 has been in the
restricted zone for 40 seconds", which is the thing an operator acts on. Every timing rule in
the platform needs it.

Matching is greedy on IoU, then centroid distance for fast movers that IoU misses, then a
short memory of recently lost tracks so somebody who walks behind a pillar gets their old id
back. That last part is what stops the running total climbing all afternoon.
"""
from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional, Sequence, Set, Tuple

from .detection import Detection, iou


@dataclass
class Track:
    """One object followed across frames."""

    track_id: int
    label: str
    bbox: List[int]
    confidence: float
    first_seen: float
    last_seen: float
    module: str = ""
    hits: int = 1
    misses: int = 0
    attrs: Dict[str, Any] = field(default_factory=dict)
    # (time, cx, cy), oldest first. Every timing rule reads this.
    history: Deque[Tuple[float, float, float]] = field(default_factory=lambda: deque(maxlen=3000))

    @property
    def centre(self) -> Tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return (x1 + x2) / 2.0, (y1 + y2) / 2.0

    @property
    def foot(self) -> Tuple[float, float]:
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
        cutoff = self.last_seen - seconds
        samples = list(self.history)
        start = max(0, len(samples) - 1)
        for i, sample in enumerate(samples):
            if sample[0] >= cutoff:
                start = max(0, i - 1)
                break
        return samples[start:]

    def displacement(self, window: float) -> Tuple[float, float, float]:
        """(dx, dy, dt) from the oldest sample in the window to the newest."""
        samples = self.samples_since(window)
        if len(samples) < 2:
            return 0.0, 0.0, 0.0
        t0, x0, y0 = samples[0]
        t1, x1, y1 = samples[-1]
        return x1 - x0, y1 - y0, t1 - t0

    def path_length(self, window: float) -> float:
        samples = self.samples_since(window)
        return sum(math.hypot(b[1] - a[1], b[2] - a[2]) for a, b in zip(samples, samples[1:]))

    def speed(self, window: float = 1.0) -> float:
        """Net movement in box diagonals per second: standing ~0, walking ~0.3, running >0.6.
        Diagonals rather than pixels, so distance from the camera does not change the number."""
        dx, dy, dt = self.displacement(window)
        if dt <= 0 or self.diagonal <= 0:
            return 0.0
        return math.hypot(dx, dy) / dt / self.diagonal

    def agitation(self, window: float = 1.5) -> float:
        """Movement that gets nowhere, in diagonals per second. Walking past scores near zero;
        a scuffle scores high."""
        samples = self.samples_since(window)
        if len(samples) < 3 or self.diagonal <= 0:
            return 0.0
        span = samples[-1][0] - samples[0][0]
        if span <= 0:
            return 0.0
        dx, dy, _ = self.displacement(window)
        return max(0.0, self.path_length(window) - math.hypot(dx, dy)) / span / self.diagonal

    def dwell_radius(self, window: float) -> Tuple[float, float]:
        """(seconds covered, how far it strayed from where it is now). Loitering reads this."""
        samples = self.samples_since(window)
        if not samples:
            return 0.0, 0.0
        cx, cy = self.centre
        return self.last_seen - samples[0][0], max(math.hypot(x - cx, y - cy) for _, x, y in samples)

    def as_dict(self) -> dict:
        return {"track_id": self.track_id, "label": self.label, "module": self.module,
                "bbox": [int(v) for v in self.bbox], "confidence": round(self.confidence, 3),
                "hits": self.hits, "age_seconds": round(self.age, 2), "attrs": self.attrs}


class Tracker:
    """Greedy IoU matching with a distance fallback and a short memory of lost tracks."""

    def __init__(
        self,
        iou_threshold: float = 0.3,
        max_misses: int = 10,
        min_hits: int = 2,
        distance_ratio: float = 1.0,
        reid_seconds: float = 2.5,
        report_misses: int = 1,
    ):
        self.iou_threshold = float(iou_threshold)
        self.max_misses = int(max_misses)
        self.min_hits = int(min_hits)
        self.distance_ratio = float(distance_ratio)
        self.reid_seconds = float(reid_seconds)
        # keep reporting a track that missed this many rounds, so boxes and counts do not blink
        self.report_misses = int(report_misses)
        self.tracks: Dict[int, Track] = {}
        self._lost: Dict[int, Track] = {}
        self._next_id = 1
        self.totals: Dict[str, int] = {}     # distinct objects seen, per label
        self.revived = 0

    def reset(self) -> None:
        self.tracks, self._lost, self._next_id = {}, {}, 1
        self.totals, self.revived = {}, 0

    def track(self, detections: Sequence[Detection], now: Optional[float] = None,
              labels: Optional[Set[str]] = None) -> List[Track]:
        """Update with one frame's detections. `labels` limits tracking to those classes -
        that is the "track only this object" switch."""
        now = time.time() if now is None else float(now)
        wanted = [d for d in detections if labels is None or d.label in labels]

        tracks = list(self.tracks.values())
        matched_t, matched_d = set(), set()

        pairs = sorted(
            ((iou(t.bbox, d.bbox), i, j)
             for i, t in enumerate(tracks) for j, d in enumerate(wanted) if d.label == t.label),
            reverse=True,
        )
        for score, i, j in pairs:
            if score < self.iou_threshold or i in matched_t or j in matched_d:
                continue
            matched_t.add(i); matched_d.add(j)
            self._absorb(tracks[i], wanted[j], now)

        # whatever IoU missed, try centroid distance: catches fast movers when detection is slow
        for i, track in enumerate(tracks):
            if i in matched_t:
                continue
            tcx, tcy = track.centre
            limit = self.distance_ratio * max(track.diagonal, 1.0)
            best, best_dist = None, None
            for j, det in enumerate(wanted):
                if j in matched_d or det.label != track.label:
                    continue
                dcx, dcy = det.centre
                dist = math.hypot(dcx - tcx, dcy - tcy)
                if dist <= limit and (best_dist is None or dist < best_dist):
                    best, best_dist = j, dist
            if best is not None:
                matched_t.add(i); matched_d.add(best)
                self._absorb(track, wanted[best], now)

        for j, det in enumerate(wanted):
            if j not in matched_d:
                self._create(det, now)

        for i, track in enumerate(tracks):
            if i not in matched_t:
                track.misses += 1

        for tid, track in list(self.tracks.items()):
            if track.misses > self.max_misses:
                del self.tracks[tid]
                self._lost[tid] = track
        self._lost = {tid: t for tid, t in self._lost.items() if now - t.last_seen <= self.reid_seconds}

        active = self.active()
        for det in wanted:                       # hand the ids back on the detections
            for track in active:
                if det.label == track.label and iou(det.bbox, track.bbox) > 0.5:
                    det.track_id = track.track_id
                    break
        return active

    def active(self) -> List[Track]:
        return [t for t in self.tracks.values()
                if t.hits >= self.min_hits and t.misses <= self.report_misses]

    def of_label(self, *labels: str) -> List[Track]:
        wanted = set(labels)
        return [t for t in self.active() if t.label in wanted]

    def by_id(self, track_id: int) -> Optional[Track]:
        return self.tracks.get(track_id) or self._lost.get(track_id)

    def counts(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for track in self.active():
            counts[track.label] = counts.get(track.label, 0) + 1
        return counts

    def _confirm(self, track: Track) -> None:
        if track.hits == self.min_hits:
            totals = dict(self.totals)       # replace, do not mutate: other threads read this
            totals[track.label] = totals.get(track.label, 0) + 1
            self.totals = totals

    def _absorb(self, track: Track, det: Detection, now: float) -> None:
        track.bbox = [int(v) for v in det.bbox]
        track.confidence = float(det.confidence)
        track.hits += 1
        track.misses = 0
        track.last_seen = now
        if det.attrs:
            track.attrs.update(det.attrs)
        cx, cy = track.centre
        track.history.append((now, cx, cy))
        self._confirm(track)

    def _revive(self, det: Detection, now: float) -> Optional[Track]:
        """Give a detection the id of a track lost nearby moments ago, so somebody who stepped
        behind a pillar is not counted twice."""
        dcx, dcy = det.centre
        best, best_dist = None, None
        for track in self._lost.values():
            if track.label != det.label or now - track.last_seen > self.reid_seconds:
                continue
            tcx, tcy = track.centre
            dist = math.hypot(dcx - tcx, dcy - tcy)
            if dist <= max(track.diagonal, 1.0) and (best_dist is None or dist < best_dist):
                best, best_dist = track, dist
        if best is None:
            return None
        self._lost.pop(best.track_id, None)
        best.misses = 0
        self.tracks[best.track_id] = best
        self._absorb(best, det, now)        # already counted, so the total does not move
        self.revived += 1
        return best

    def _create(self, det: Detection, now: float) -> Track:
        revived = self._revive(det, now)
        if revived is not None:
            return revived
        track = Track(self._next_id, det.label, [int(v) for v in det.bbox], float(det.confidence),
                      now, now, module=det.module, attrs=dict(det.attrs))
        cx, cy = track.centre
        track.history.append((now, cx, cy))
        self.tracks[track.track_id] = track
        self._next_id += 1
        self._confirm(track)
        return track
