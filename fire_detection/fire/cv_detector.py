"""Fire detection from colour, motion and flicker. No model file, no download, no GPU.

This is what lets you test on a real camera today, before the trained model exists. It is also
the thing that tells you what your camera's hard cases are, which is exactly what you want to
know before you pick training data.

Four signals must agree, and each one rejects a specific thing that fools a naive detector:

  1. Colour      red clearly over green, green over blue, bright. Checked in RGB and in YCrCb
                 against the frame's own averages, because YCrCb survives a camera that
                 auto-adjusts its white balance.
                 Rejects on its own: nothing. Every brick wall and orange jacket passes.

  2. Motion      measured against a running average of the scene.
                 Rejects: brick walls, parked vans, fire extinguishers, sunsets, a red door.

  3. Flicker     the colour mask at a pixel must switch on and off several times a second.
                 Rejects: a person in a hi-vis jacket walking past - moving, but not pulsing.

  4. Persistence flicker is accumulated per pixel into a map that decays every frame. A fire
                 keeps exciting the same pixels so its score climbs; a red car driving through
                 gives each pixel one push that fades.
                 Rejects: red and orange things travelling across the view, which is what a
                 street camera sees all day.

Honest limits: a flickering orange light, a welding arc, or a TV showing a fire will trigger
it. Smoke is off by default - "grey, low-texture and moving" also describes wet tarmac, a grey
van and the shadow of a crowd. Train the model for dependable smoke.
"""
from __future__ import annotations

from collections import deque
from typing import Deque, List, Optional, Tuple

import cv2
import numpy as np

from . import config
from .detection import Detection

# OpenCV hue is 0..179. Flame colour lives at both ends of the circle.
_OPEN_KERNEL = np.ones((3, 3), np.uint8)
_CLOSE_KERNEL = np.ones((7, 7), np.uint8)


class CvFireDetector:
    """Stateful: feed it consecutive frames from one camera, one instance per camera.

    It reports nothing for the first few frames while it learns the scene, which is correct -
    it has no idea yet what "not moving" looks like.
    """

    name = "colour+flicker (no model)"

    def __init__(
        self,
        conf: float = config.CV_CONF,
        min_area: float = config.MIN_AREA,
        work_width: int = config.WORK_WIDTH,
        detect_smoke: bool = config.DETECT_SMOKE,
        min_flicker: float = config.MIN_FLICKER,
        min_motion: float = config.MIN_MOTION,
    ):
        self.conf = float(conf)
        self.min_area = float(min_area)
        self.work_width = int(work_width)
        self.detect_smoke = bool(detect_smoke)
        self.min_flicker = float(min_flicker)
        self.min_motion = float(min_motion)
        self._history: Deque[np.ndarray] = deque(maxlen=config.FLICKER_FRAMES)
        self._background: Optional[np.ndarray] = None
        self._accumulator: Optional[np.ndarray] = None

    def reset(self) -> None:
        self._history.clear()
        self._background = None
        self._accumulator = None

    @property
    def warming_up(self) -> bool:
        return len(self._history) < config.FLICKER_FRAMES // 2

    # -- the four signals ---------------------------------------------------

    @staticmethod
    def colour_mask(bgr: np.ndarray) -> np.ndarray:
        """Pixels whose colour could be flame, judged in two colour spaces at once."""
        blue, green, red = cv2.split(bgr.astype(np.int16))
        rgb_rule = (red > 170) & (red > green + 30) & (green >= blue) & ((red + green + blue) > 300)

        ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb).astype(np.int16)
        luma, cr, cb = cv2.split(ycrcb)
        ycrcb_rule = (luma > cb) & (cr > cb) & (luma > int(luma.mean())) & (cr > int(cr.mean()))

        mask = ((rgb_rule & ycrcb_rule).astype(np.uint8)) * 255
        return cv2.morphologyEx(mask, cv2.MORPH_OPEN, _OPEN_KERNEL)

    @staticmethod
    def local_variance(grey: np.ndarray) -> np.ndarray:
        """How much detail there is around each pixel. Smoke drives this down."""
        blurred = cv2.blur(grey.astype(np.float32), (7, 7))
        return cv2.blur((grey.astype(np.float32) - blurred) ** 2, (7, 7))

    def smoke_mask(self, bgr: np.ndarray, grey: np.ndarray) -> np.ndarray:
        """Grey, washed-out pixels whose texture has dropped against the background.

        The texture half is what matters: a grey van is grey, but it is just as detailed as the
        road it covers. Smoke blurs whatever is behind it.
        """
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        saturation, value = hsv[:, :, 1], hsv[:, :, 2]
        now = self.local_variance(grey)
        before = self.local_variance(self._background.astype(np.uint8))
        texture_dropped = now < 0.45 * np.maximum(before, 8.0)

        mask = ((saturation < 42) & (value > 70) & (value < 235) & texture_dropped).astype(np.uint8) * 255
        return cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))

    def _motion(self, grey: np.ndarray) -> np.ndarray:
        current = grey.astype(np.float32)
        if self._background is None:
            self._background = current.copy()
            return np.zeros_like(grey)
        difference = cv2.absdiff(current, self._background)
        cv2.accumulateWeighted(current, self._background, config.BACKGROUND_ALPHA)
        return difference.astype(np.uint8)

    def _flicker(self, mask: np.ndarray) -> np.ndarray:
        """Per pixel, the fraction of recent frames in which the colour mask flipped."""
        self._history.append(mask > 0)
        if len(self._history) < 3:
            return np.zeros(mask.shape, np.float32)
        frames = list(self._history)
        changes = np.zeros(mask.shape, np.float32)
        for older, newer in zip(frames, frames[1:]):
            changes += (older != newer)
        return changes / max(1, len(frames) - 1)

    def _accumulate(self, mask: np.ndarray, flicker: np.ndarray) -> np.ndarray:
        """Remember where flicker keeps happening; it decays, so a passing object fades out."""
        excite = flicker * (mask > 0)
        if self._accumulator is None or self._accumulator.shape != excite.shape:
            self._accumulator = np.zeros_like(excite, dtype=np.float32)
        self._accumulator = self._accumulator * config.ACC_DECAY + excite
        return self._accumulator

    # -- regions ------------------------------------------------------------

    @staticmethod
    def _regions(mask: np.ndarray, min_pixels: int):
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _CLOSE_KERNEL)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        out = []
        for index in range(1, count):
            x, y, w, h, area = stats[index]
            if area < min_pixels or area < 0.25 * w * h:   # thin and scattered is not a flame
                continue
            out.append((x, y, w, h, labels[y:y + h, x:x + w] == index))
        return out

    def detect(self, frame: np.ndarray) -> List[Detection]:
        if frame is None or frame.size == 0:
            return []

        height, width = frame.shape[:2]
        scale = min(1.0, self.work_width / max(1, width))
        work = frame if scale == 1.0 else cv2.resize(
            frame, (max(1, round(width * scale)), max(1, round(height * scale))))
        work = cv2.GaussianBlur(work, (3, 3), 0)
        grey = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)

        motion = self._motion(grey)
        colour = self.colour_mask(work)
        flicker = self._flicker(colour)
        accumulated = self._accumulate(colour, flicker)
        if self.warming_up:
            return []

        pixels = work.shape[0] * work.shape[1]
        settled = (accumulated >= config.ACC_THRESHOLD).astype(np.uint8) * 255
        found = self._score_fire(self._regions(settled, max(24, int(self.min_area * pixels))),
                                 work, motion, flicker, accumulated, scale)
        if self.detect_smoke:
            found += self._score_smoke(work, grey, motion, pixels, scale)
        found.sort(key=lambda d: d.confidence, reverse=True)
        return found

    def _score_fire(self, regions, work, motion, flicker, accumulated, scale) -> List[Detection]:
        _, green, red = cv2.split(work.astype(np.int16))
        out: List[Detection] = []
        for x, y, w, h, blob in regions:
            moved = float(motion[y:y + h, x:x + w][blob].mean())
            if moved < self.min_motion:
                continue                                   # right colour, nothing happening
            pulse = float(flicker[y:y + h, x:x + w][blob].mean())
            if pulse < self.min_flicker:
                continue                                   # moving orange object, not a flame
            dominance = float(red[y:y + h, x:x + w][blob].mean() - green[y:y + h, x:x + w][blob].mean())
            if dominance < config.RED_DOMINANCE:
                continue                                   # pale orange: sunlight, sand, skin
            staying = float(accumulated[y:y + h, x:x + w][blob].mean())
            confidence = min(0.99, 0.30 * min(1.0, staying / 4.0) + 0.25 * min(1.0, moved / 40.0)
                             + 0.25 * min(1.0, pulse / 0.45) + 0.20 * min(1.0, dominance / 90.0))
            if confidence < self.conf:
                continue
            out.append(Detection("fire", confidence, _box(x, y, w, h, scale),
                                 {"motion": round(moved, 1), "flicker": round(pulse, 3),
                                  "persistence": round(staying, 2), "source": "cv"}))
        return out

    def _score_smoke(self, work, grey, motion, pixels, scale) -> List[Detection]:
        mask = cv2.bitwise_and(self.smoke_mask(work, grey),
                               (motion > self.min_motion).astype(np.uint8) * 255)
        out: List[Detection] = []
        for x, y, w, h, blob in self._regions(mask, int(config.SMOKE_MIN_AREA * pixels)):
            moved = float(motion[y:y + h, x:x + w][blob].mean())
            share = float(blob.sum()) / pixels
            confidence = min(0.95, 0.5 * min(1.0, share / 0.15) + 0.5 * min(1.0, moved / 30.0))
            if confidence < self.conf:
                continue
            out.append(Detection("smoke", confidence, _box(x, y, w, h, scale),
                                 {"motion": round(moved, 1), "area": round(share, 3), "source": "cv"}))
        return out


def _box(x: int, y: int, w: int, h: int, scale: float) -> List[int]:
    """Back from the shrunken working frame to original-image pixels."""
    return [round(x / scale), round(y / scale), round((x + w) / scale), round((y + h) / scale)]
