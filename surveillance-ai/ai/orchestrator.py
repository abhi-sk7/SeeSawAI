"""Running the modules a client bought, in the right order, without wasting CPU.

Two ideas do most of the work here.

**Dependency order.** `ppe` declares `depends_on: [person]`, so person runs first and its boxes
are handed to ppe through `context`. Seven features need person boxes; exactly one person model
runs. The registry works the order out from the configs, so a module added tomorrow slots in
by declaring what it needs.

**Frequency.** Nothing useful happens by running a PPE model 30 times a second — a worker's
helmet does not appear and vanish between frames. Each module declares `every_n_frames`, and
the orchestrator skips it on the frames in between while still giving the dashboard its last
result. Person and fire run every frame; PPE every third; crowd every fifth.

Everything is tracked after detection, so every box carries a stable id, and `search` can
answer "how many people in red shirts right now" from the tracks.
"""
from __future__ import annotations

import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from .common.detection import Detection
from .common.registry import Registry
from .common.tracking import Track, Tracker


@dataclass
class FrameResult:
    """Everything the platform knows about one frame."""

    frame_no: int
    timestamp: float
    camera_id: str = ""
    detections: List[Detection] = field(default_factory=list)
    tracks: List[Track] = field(default_factory=list)
    by_module: Dict[str, List[Detection]] = field(default_factory=dict)
    readings: Dict[str, Any] = field(default_factory=dict)      # crowd count, etc.
    alerts: List[dict] = field(default_factory=list)
    timings_ms: Dict[str, float] = field(default_factory=dict)
    errors: Dict[str, str] = field(default_factory=dict)

    def counts(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for track in self.tracks:
            counts[track.label] = counts.get(track.label, 0) + 1
        return counts

    def searchable(self) -> List[Dict[str, Any]]:
        """Tracks in the shape ai/common/search.py expects."""
        rows = []
        for track in self.tracks:
            row = track.as_dict()
            row["camera"] = self.camera_id
            row["timestamp"] = self.timestamp
            rows.append(row)
        return rows


class Orchestrator:
    """Runs one camera's modules. One instance per camera: the trackers are per-camera state."""

    def __init__(
        self,
        registry: Registry,
        camera_id: str = "cam",
        tracker: Optional[Tracker] = None,
        track_labels: Optional[Sequence[str]] = None,
        skip_missing: bool = True,
    ):
        self.registry = registry
        self.camera_id = camera_id
        self.tracker = tracker if tracker is not None else Tracker()
        # None = track everything. Set it to track only what you care about, which is the
        # "track this object" switch: track_labels={"bag"} follows bags and nothing else.
        self.track_labels = set(track_labels) if track_labels else None
        self.modules = registry.active(skip_missing=skip_missing)
        self.frame_no = 0
        self._last: Dict[str, List[Detection]] = {}
        self.failures: Dict[str, int] = {}

    def module_keys(self) -> List[str]:
        return [m.key for m in self.modules]

    def should_run(self, module, frame_no: int) -> bool:
        every = max(1, int(module.config.every_n_frames))
        return (frame_no - 1) % every == 0

    def process(self, frame: np.ndarray, timestamp: Optional[float] = None) -> FrameResult:
        """One frame through every enabled module, then the tracker."""
        self.frame_no += 1
        now = time.time() if timestamp is None else float(timestamp)
        result = FrameResult(self.frame_no, now, self.camera_id)

        # one cache per frame: two modules using the same weights share a forward pass
        context: Dict[str, Any] = {"now": now, "camera_id": self.camera_id,
                                   "frame_no": self.frame_no, "tracks": self.tracker.active(),
                                   "frame_cache": {}}

        for module in self.modules:
            key = module.key
            if not self.should_run(module, self.frame_no):
                # not this frame: reuse the last answer so the dashboard does not flicker
                result.by_module[key] = self._last.get(key, [])
                continue
            started = time.perf_counter()
            try:
                found = module.detect(frame, context)
            except Exception as exc:
                # one broken module must not take the camera down
                self.failures[key] = self.failures.get(key, 0) + 1
                result.errors[key] = f"{type(exc).__name__}: {exc}"
                traceback.print_exc()
                result.by_module[key] = self._last.get(key, [])
                continue
            result.timings_ms[key] = (time.perf_counter() - started) * 1000
            result.by_module[key] = found
            self._last[key] = found
            context[key] = found
            if hasattr(module, "reading"):
                result.readings[key] = module.reading()
            if hasattr(module, "alerts"):
                result.alerts.extend(module.alerts())

        for found in result.by_module.values():
            result.detections.extend(found)

        result.tracks = self.tracker.track(result.detections, now, self.track_labels)
        context["tracks"] = result.tracks
        return result

    def track_only(self, *labels: str) -> None:
        """Follow only these labels from now on. Pass nothing to go back to tracking all."""
        self.track_labels = set(labels) if labels else None
        self.tracker.reset()

    def status(self) -> Dict[str, Any]:
        return {
            "camera_id": self.camera_id,
            "frame_no": self.frame_no,
            "modules": [m.status() for m in self.modules],
            "missing": self.registry.missing(),
            "tracking": sorted(self.track_labels) if self.track_labels else "all",
            "counts": self.tracker.counts(),
            "totals": dict(self.tracker.totals),
            "failures": dict(self.failures),
        }
