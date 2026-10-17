"""Alert objects and the store that keeps them: one place for "something happened".

Every feature rule in cctv_ai/features/ produces a Finding; the rule engine turns it into
an Alert and hands it to the AlertManager, which de-duplicates it with a per-key cooldown,
keeps the recent history for the API and notifies subscribers (the console, alerts.jsonl).
"""
from __future__ import annotations

import json
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Deque, Dict, List, Optional

SEVERITIES = ("low", "medium", "high", "critical")


@dataclass
class Alert:
    type: str                     # feature key: restricted_area, loitering, fire_smoke...
    severity: str                 # low, medium, high, critical
    camera_id: str
    message: str
    timestamp: float              # pipeline clock: seconds into a file, or wall time for live streams
    track_id: Optional[int] = None
    zone: Optional[str] = None
    bbox: Optional[List[int]] = None
    wall_time: float = field(default_factory=time.time)

    def as_dict(self) -> dict:
        d = asdict(self)
        d["time"] = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(self.wall_time))
        return d


class AlertManager:
    """Stores alerts, enforces a per-key cooldown, optionally logs JSON lines and notifies subscribers."""

    def __init__(self, cooldown_seconds: float = 30.0, max_alerts: int = 1000, log_path: Optional[str | Path] = None):
        self.cooldown_seconds = float(cooldown_seconds)
        self.alerts: Deque[Alert] = deque(maxlen=max_alerts)
        self.log_path = Path(log_path) if log_path else None
        self._last: Dict[tuple, float] = {}
        self._callbacks: List[Callable[[Alert], None]] = []
        self._lock = threading.Lock()

    def subscribe(self, callback: Callable[[Alert], None]) -> None:
        self._callbacks.append(callback)

    def raise_alert(self, alert: Alert, cooldown: Optional[float] = None, key: Optional[tuple] = None) -> Optional[Alert]:
        """Record the alert unless the same key fired within the cooldown. Returns it when recorded."""
        key = key or (alert.camera_id, alert.type, alert.zone, alert.track_id)
        wait = self.cooldown_seconds if cooldown is None else float(cooldown)
        with self._lock:
            last = self._last.get(key)
            if last is not None and alert.timestamp - last < wait:
                return None
            self._last[key] = alert.timestamp
            self.alerts.append(alert)
        if self.log_path is not None:
            try:
                with self.log_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(alert.as_dict()) + "\n")
            except OSError:
                pass
        for callback in list(self._callbacks):
            try:
                callback(alert)
            except Exception:
                pass
        return alert

    def recent(self, limit: int = 50, camera_id: Optional[str] = None) -> List[dict]:
        with self._lock:
            items = list(self.alerts)
        if camera_id:
            items = [a for a in items if a.camera_id == camera_id]
        return [a.as_dict() for a in reversed(items[-limit:])]

    def clear(self) -> None:
        with self._lock:
            self.alerts.clear()
            self._last.clear()

    def __len__(self) -> int:
        return len(self.alerts)

    def __bool__(self) -> bool:
        # never falsy, even when empty, so `manager or AlertManager()` cannot drop it
        return True
