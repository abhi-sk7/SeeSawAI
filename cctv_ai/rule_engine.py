"""Runs every switched-on feature rule against the current tracks and turns Findings into Alerts.

This file deliberately contains no rule logic of its own. Each rule lives in its own file
under cctv_ai/features/ (f03_restricted_area.py, f04_loitering.py, ...); the engine just:

  1. builds a RuleContext for this round of detection,
  2. asks every feature that is switched on for this camera what it found,
  3. turns each Finding into an Alert and lets the AlertManager apply the cooldown,
  4. drops per-feature state for tracks that no longer exist.

One engine, and therefore one set of feature instances, per camera: the timers inside
f04_loitering and friends belong to that camera alone.
"""
from __future__ import annotations

from typing import List, Optional

import numpy as np

from .alerts import Alert, AlertManager
from .camera_config import CameraRules
from .features import Finding, RuleContext, rule_features
from .tracking import Track


class RuleEngine:
    """Evaluates one camera's features against the current tracks."""

    def __init__(self, rules: CameraRules, alerts: Optional[AlertManager] = None):
        self.rules = rules
        self.alerts = alerts if alerts is not None else AlertManager(cooldown_seconds=rules.cooldown_seconds)
        self.features = rule_features()

    def reset(self) -> None:
        for feature in self.features:
            feature.reset()

    def evaluate(self, tracks: List[Track], frame_shape, now: float,
                 frame: Optional[np.ndarray] = None) -> List[Alert]:
        ctx = RuleContext(
            camera_id=self.rules.camera_id,
            rules=self.rules,
            tracks=list(tracks),
            frame_shape=(int(frame_shape[0]), int(frame_shape[1])),
            now=float(now),
            frame=frame,
        )
        raised: List[Alert] = []
        for feature in self.features:
            if not self.rules.enabled(feature.key):
                continue
            for finding in feature.check(ctx):
                alert = self._record(finding, ctx)
                if alert is not None:
                    raised.append(alert)

        alive = {t.track_id for t in tracks}
        for feature in self.features:
            feature.prune(alive)
        return raised

    def _record(self, finding: Finding, ctx: RuleContext) -> Optional[Alert]:
        track = finding.track
        bbox = finding.bbox if finding.bbox is not None else (list(track.bbox) if track else None)
        alert = Alert(
            type=finding.type,
            severity=finding.severity,
            camera_id=ctx.camera_id,
            message=finding.message,
            timestamp=ctx.now,
            track_id=track.track_id if track else None,
            zone=finding.zone,
            bbox=[int(v) for v in bbox] if bbox else None,
        )
        cooldown = self.rules.cooldown_seconds if finding.cooldown is None else finding.cooldown
        return self.alerts.raise_alert(alert, cooldown=cooldown)
