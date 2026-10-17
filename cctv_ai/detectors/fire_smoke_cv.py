"""Fire and smoke detection with plain computer vision - no model file, no download.

Feature 6 (cctv_ai/features/f06_fire_smoke.py) uses a trained models/fire_smoke.onnx when you
have one. This is the fallback that works out of the box on any CPU, and it is the reason fire
detection does something useful today instead of printing "needs model file".

Fire detection's real problem is not sensitivity, it is **false alarms**. A system that cries
wolf twice a day gets switched off, and then it catches nothing. So every signal here exists to
reject one specific thing that looks like fire or smoke to a naive detector.

FIRE - four signals have to agree:

  1. Colour. Flames sit in a narrow band: red clearly stronger than green, green at least as
     strong as blue, and bright. Checked in two colour spaces at once - RGB ordering and YCrCb
     against the frame's own averages - because YCrCb copes far better with a camera that
     auto-adjusts its white balance.
     Rejects: nothing on its own. Every brick wall, red car and orange jacket passes this.

  2. Movement, against a running average of the scene.
     Rejects: the brick wall, the parked van, a sunset through a window, a fire extinguisher.

  3. Flicker. Flames do not merely move, they pulse: the colour mask at a pixel switches on and
     off several times a second.
     Rejects: a person in a hi-vis jacket walking past - moving, but not pulsing.

  4. Persistence in one place. Flicker is accumulated per pixel into a map that decays every
     frame, so a fire keeps exciting the same pixels while a red car driving through fades.
     Rejects: red and orange things travelling across the view, which is what a street camera
     sees all day.

SMOKE - "grey, low-texture and moving" also describes wet tarmac, a grey van, an overcast sky
and the shadow of a crowd, so colour alone is hopeless here. What smoke actually *is*, optically,
is a veil: it scatters light, so every pixel behind it becomes

    seen = gain * background + airlight,      0 < gain < 1,  airlight > 0

with `gain` the fraction of the background's contrast that survives and `airlight` the light the
veil itself adds. That one equation is the whole discriminator, and the detector fits it by least
squares over each candidate region (see fit_veil below). It separates smoke from everything that
has ever been mistaken for it:

  * a person, a van, a crowd - any solid object - *replaces* the background instead of veiling
    it, so the model does not fit at all: the correlation collapses towards zero.
  * a shadow is multiplicative. It darkens, so the gain is below 1, but its airlight is around
    zero and the veil it implies is *darker* than the surface it falls on. Smoke's airlight is
    strongly positive, because smoke is lit.
  * sensor noise and slow exposure drift in a flat bright area give a gain of about 1.0 and an
    airlight of a few grey levels - the region simply *is* the background, a shade brighter.
    This is the case a texture-drop test cannot reject, because the local variance of a running
    *average* in a flat region is noise, and any single frame looks smoother than it.
  * a surface with no detail cannot show a veil at all, so a region whose background is
    featureless is reported as "cannot tell" rather than as smoke.

Three further signals narrow it down once the veil model fits:

  * Texture collapse, used as the cheap per-pixel pre-mask that proposes candidate regions.
    It is measured against a *slow* background reference, for the reason given at
    SMOKE_BACKGROUND_ALPHA: a background that follows the scene quickly enough for flicker
    learns the plume within a second and the detector then goes quiet exactly as the fire
    takes hold.
  * Persistence in one place, as for fire but with a slower decay, because smoke drifts rather
    than flickers. Rejects a grey lorry crossing the view.
  * Growth. Smoke expands: the region is bigger than it was ten frames ago. Nothing else in a
    fixed view does that - a van has a constant area, fog arrives already everywhere. Rejects
    static haze, a dirty lens, and a parked grey object that drifts slightly.

and two gates that throw the frame away rather than score it:

  * a candidate covering more than SMOKE_MAX_AREA of the view is not smoke, it is the lights
    going on or the sky changing;
  * a jump in the frame's mean brightness means the camera re-exposed, which makes every
    comparison against the background meaningless for a moment, so smoke is suspended for a few
    frames while the background model catches up.

Misses, honestly: smoke against a flat featureless wall (no structure to veil), black smoke
against a dark background (its airlight is negative), and anything at night. A model trained on
the D-Fire dataset is the real upgrade - see docs/FIRE_SMOKE.md.

Everything runs on a frame shrunk to `work_width` (320 px by default), which is what makes it
affordable on a weak CPU and on many cameras at once: about 3 ms a frame.

STILL IMAGES. A photo has no movement, no flicker, no background and no growth, so six of the
eight signals above do not exist. `still=True` (used by the Image tab) therefore scores on
colour, shape and the bright core a flame has and a jacket does not, caps the confidence at
STILL_CEILING and tags every detection `mode: "still"`. Treat it as "worth a look", not as a
detection - the video path is the real one.

Limits, honestly: a flickering orange light, a welding arc, or a television showing fire will
still trigger the fire path. This is a smoke-alarm-grade first warning, not a certified fire
detector, and a trained model (see docs/FIRE_SMOKE.md) is a real upgrade. Feature 6 adds one
more safety net on top: a region must hold across several rounds of detection before it alerts.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, List, Optional, Tuple

import cv2
import numpy as np

from .base import BaseDetector, Detection, box_iou

# -- fire ------------------------------------------------------------------
FLICKER_FRAMES = 12          # how many recent masks the flicker measure looks at
BACKGROUND_ALPHA = 0.12      # how fast the reference background follows the scene
ACC_DECAY = 0.88             # per-frame decay of the "fire has been here" map
ACC_THRESHOLD = 1.6          # a passing red object peaks near 1.0; a steady flame climbs past 3
RED_DOMINANCE = 35           # how much stronger red must be than green inside a fire region

# -- smoke -----------------------------------------------------------------
# Smoke needs its OWN, far slower background, and this is the difference between a smoke
# detector that works and one that cannot possibly work. The fire path's background follows the
# scene in about 8 frames, which is right for flicker. Smoke develops over seconds to minutes,
# so a background that fast simply *learns the plume* - within a second the reference frame
# contains the smoke, nothing differs from it any more, and the detector goes quiet exactly as
# the fire takes hold. The slow reference below adapts over a few hundred frames instead, and
# pixels that are currently smoke candidates are not updated into it at all (a selective
# update), so a plume can never be absorbed however long it hangs around.
SMOKE_BACKGROUND_ALPHA = 0.004   # ~250 frames: about half a minute at 8 fps
SMOKE_BACKGROUND_WARMUP = 25     # frames before the slow reference is trusted at all
SMOKE_ACC_DECAY = 0.93       # slower than fire: smoke drifts rather than pulses
SMOKE_ACC_THRESHOLD = 2.2    # frames' worth of agreement a smoke pixel needs
SMOKE_SAT_MAX = 52           # smoke is washed out; anything more colourful is an object
SMOKE_VALUE_RANGE = (62, 238)   # not black shadow, not blown-out white sky
SMOKE_TEXTURE_RATIO = 0.55   # a pixel is a candidate when its local detail falls to this much
# the veil model: seen = gain * background + airlight. See VeilFit and fit_veil().
SMOKE_MIN_CORRELATION = 0.45    # how well the veil model must fit; a solid object scores ~0
SMOKE_MAX_GAIN = 0.88           # contrast must genuinely be reduced; noise and drift give ~1.0
SMOKE_MIN_GAIN = 0.08           # below this nothing of the background survives: an object
SMOKE_MIN_AIRLIGHT = 6.0        # grey levels the veil adds; a shadow adds none
SMOKE_VEIL_MARGIN = 10.0        # the veil must be this much brighter than what it covers
SMOKE_MIN_BACKGROUND_STD = 5.0  # below this the background has no structure to veil
SMOKE_MIN_BACKGROUND_TEXTURE = 45.0  # ...nor enough local detail for a drop to mean anything
# a still photo has no background model, so flatness is judged against the photo's own detail
STILL_MIN_FLATNESS = 0.45       # the region must be this much flatter than the rest of the picture
SMOKE_GROWTH_FRAMES = 8      # frames of area history before growth can be judged at all
SMOKE_GROWTH_RATIO = 1.25    # and the area must have grown by this much across that history
SMOKE_AREA_HISTORY = 24      # how long a smoke region's area is remembered
SMOKE_REGION_MISSES = 5      # frames a smoke region may vanish for before it is forgotten
SMOKE_MAX_AREA = 0.55        # a bigger candidate is the lights or the sky, not smoke
EXPOSURE_JUMP = 6.0          # mean-brightness change that means the camera re-exposed
EXPOSURE_BLACKOUT = 12       # frames smoke is suspended for after such a jump

# -- still images ----------------------------------------------------------
STILL_CEILING = 0.80         # the most a single photo may ever claim
STILL_CORE_RED = 225         # a flame has a near-white-hot core; a hi-vis jacket does not
STILL_CORE_GREEN = 140


@dataclass
class VeilFit:
    """The result of fitting `seen = gain * background + airlight` over one region.

    What each case looks like, which is the whole point of measuring it:

        smoke      gain 0.3 to 0.85, airlight strongly positive, correlation high
        a shadow   gain 0.5 to 0.9,  airlight around zero or negative, correlation high
        an object  gain near 0,      correlation near 0 - it replaced the background
        noise      gain near 1.0,    airlight a few grey levels, correlation very high
    """

    gain: float
    airlight: float
    correlation: float
    background_mean: float

    @property
    def opacity(self) -> float:
        """How much of the background the veil has swallowed: 0 = clear, 1 = opaque."""
        return max(0.0, 1.0 - self.gain)

    @property
    def veil_brightness(self) -> float:
        """How bright the veil itself is, in grey levels.

        Smoke in daylight is lit, so this comes out well above the surface it covers. A
        shadow's implied veil is darker than that surface, which is how the two are told
        apart even though both of them reduce contrast.
        """
        return self.airlight / max(1e-6, 1.0 - self.gain)

    def looks_like_smoke(self) -> bool:
        return (self.correlation >= SMOKE_MIN_CORRELATION
                and SMOKE_MIN_GAIN <= self.gain <= SMOKE_MAX_GAIN
                and self.airlight >= SMOKE_MIN_AIRLIGHT
                and self.veil_brightness >= self.background_mean + SMOKE_VEIL_MARGIN)

    def as_dict(self) -> dict:
        return {"gain": round(self.gain, 3), "airlight": round(self.airlight, 1),
                "correlation": round(self.correlation, 3), "opacity": round(self.opacity, 3),
                "veil_brightness": round(self.veil_brightness, 1)}


@dataclass
class _SmokeRegion:
    """One candidate smoke blob, tracked across frames so its growth can be measured."""

    bbox: Tuple[int, int, int, int]
    areas: Deque[float] = field(default_factory=lambda: deque(maxlen=SMOKE_AREA_HISTORY))
    misses: int = 0

    def growth(self) -> float:
        """area now / smallest area seen. 1.0 = not growing, 1.5 = half again as big."""
        if len(self.areas) < 2:
            return 1.0
        smallest = max(1e-9, min(self.areas))
        return float(self.areas[-1] / smallest)

    @property
    def observed(self) -> int:
        return len(self.areas)


class FireSmokeCvDetector(BaseDetector):
    """Colour + motion + flicker + persistence fire detector, plus a growth-based smoke detector.

    Stateful: feed it consecutive frames from one camera, and give each camera its own
    instance. It reports nothing for the first few frames while it learns the scene. For a
    single photo construct it with `still=True`, or call `detect_still(image)`.
    """

    category = "fire_smoke"

    def __init__(
        self,
        conf: float = 0.55,
        min_area: float = 0.0015,       # fraction of the frame a fire region must cover
        work_width: int = 320,
        detect_smoke: bool = True,
        min_flicker: float = 0.15,      # fraction of recent frames in which the mask changed
        min_motion: float = 6.0,        # mean absolute difference from the background
        smoke_min_area: float = 0.015,  # smoke is caught early, but it has to be growing
        smoke_conf: Optional[float] = None,   # defaults to `conf`; smoke is the noisier half
        smoke_min_motion: float = 2.5,  # smoke drifts: it moves far less than a flame flickers
        still: bool = False,            # single photo: no motion, flicker, background or growth
    ):
        super().__init__("fire_smoke")
        self.conf = float(conf)
        self.min_area = float(min_area)
        self.work_width = int(work_width)
        self.detect_smoke = bool(detect_smoke)
        self.min_flicker = float(min_flicker)
        self.min_motion = float(min_motion)
        self.smoke_min_area = float(smoke_min_area)
        self.smoke_conf = float(conf if smoke_conf is None else smoke_conf)
        self.smoke_min_motion = float(smoke_min_motion)
        self.still = bool(still)
        self._history: Deque[np.ndarray] = deque(maxlen=FLICKER_FRAMES)
        self._background: Optional[np.ndarray] = None
        self._fire_acc: Optional[np.ndarray] = None
        self._smoke_acc: Optional[np.ndarray] = None
        self._smoke_regions: List[_SmokeRegion] = []
        self._smoke_background: Optional[np.ndarray] = None   # the slow reference, see above
        self._smoke_background_frames = 0
        self._smoke_candidates: Optional[np.ndarray] = None   # last frame's mask, held out of it
        self._brightness: Optional[float] = None
        self._exposure_block = 0

    def reset(self) -> None:
        self._history.clear()
        self._background = None
        self._fire_acc = None
        self._smoke_acc = None
        self._smoke_regions = []
        self._smoke_background = None
        self._smoke_background_frames = 0
        self._smoke_candidates = None
        self._brightness = None
        self._exposure_block = 0

    @property
    def warming_up(self) -> bool:
        """True while there is not enough history to judge flicker. Nothing is reported yet."""
        return len(self._history) < FLICKER_FRAMES // 2

    # -- shared signals ----------------------------------------------------

    @staticmethod
    def fire_colour_mask(bgr: np.ndarray) -> np.ndarray:
        """Pixels whose colour could be flame, judged in two colour spaces at once."""
        blue, green, red = cv2.split(bgr.astype(np.int16))
        # rule 1: red dominates, green sits between, and the pixel is bright
        rgb_rule = (red > 170) & (red > green + 30) & (green >= blue) & ((red + green + blue) > 300)

        ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb).astype(np.int16)
        luma, cr, cb = cv2.split(ycrcb)
        # rule 2: flame pixels are brighter and redder than this frame's own averages
        ycrcb_rule = (luma > cb) & (cr > cb) & (luma > int(luma.mean())) & (cr > int(cr.mean()))

        mask = ((rgb_rule & ycrcb_rule).astype(np.uint8)) * 255
        return cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    @staticmethod
    def local_variance(grey: np.ndarray) -> np.ndarray:
        """How much detail there is around each pixel. Smoke drives this down."""
        blurred = cv2.blur(grey.astype(np.float32), (7, 7))
        return cv2.blur((grey.astype(np.float32) - blurred) ** 2, (7, 7))

    @staticmethod
    def washed_out(bgr: np.ndarray) -> np.ndarray:
        """Grey, mid-bright pixels: necessary for smoke, nowhere near sufficient."""
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        saturation, value = hsv[:, :, 1], hsv[:, :, 2]
        low, high = SMOKE_VALUE_RANGE
        return (saturation < SMOKE_SAT_MAX) & (value > low) & (value < high)

    def smoke_colour_mask(self, bgr: np.ndarray, grey: np.ndarray) -> np.ndarray:
        """Cheap per-pixel proposal: washed-out pixels that have lost detail they used to have.

        This only *proposes* regions. It is deliberately loose, because the decision is made by
        the veil fit in _score_smoke, and a loose proposal with a strict test beats the other way
        round. The one thing insisted on here is that the background at that pixel had detail to
        begin with (SMOKE_MIN_BACKGROUND_TEXTURE): a flat bright wall or an empty sky produces a
        running-average background whose local variance is pure sensor noise, and any single
        frame looks smoother than noise, so without this every bright flat area is a candidate.
        """
        now = self.local_variance(grey)
        before = self.local_variance(self._smoke_background.astype(np.uint8))
        had_detail = before >= SMOKE_MIN_BACKGROUND_TEXTURE
        texture_dropped = now < SMOKE_TEXTURE_RATIO * before
        mask = (self.washed_out(bgr) & had_detail & texture_dropped).astype(np.uint8) * 255
        return cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))

    @staticmethod
    def fit_veil(now: np.ndarray, before: np.ndarray) -> Optional["VeilFit"]:
        """Fit `now = gain * before + airlight` over a region by least squares.

        This is the physical model of anything translucent in front of the camera: smoke, steam,
        haze, dust. `gain` is how much of the background's contrast survives, `airlight` is the
        light the veil itself adds, and `correlation` says how well the model actually fits.

        Returns None when the background there has no structure to veil, which is an honest
        "cannot tell" rather than a pass. That is also this detector's main blind spot: smoke
        drifting across a featureless wall cannot be seen this way at all.
        """
        seen = np.asarray(now, dtype=np.float64).ravel()
        base = np.asarray(before, dtype=np.float64).ravel()
        if seen.size < 64 or base.size != seen.size:
            return None
        if float(base.std()) < SMOKE_MIN_BACKGROUND_STD or float(seen.std()) < 1e-6:
            return None
        base_mean, seen_mean = float(base.mean()), float(seen.mean())
        centred_base, centred_seen = base - base_mean, seen - seen_mean
        spread = float((centred_base ** 2).sum())
        covariance = float((centred_base * centred_seen).sum())
        gain = covariance / spread
        denominator = float(np.sqrt(spread * float((centred_seen ** 2).sum())))
        return VeilFit(
            gain=gain,
            airlight=seen_mean - gain * base_mean,
            correlation=(covariance / denominator) if denominator > 0 else 0.0,
            background_mean=base_mean,
        )

    def _update_smoke_background(self, grey: np.ndarray) -> bool:
        """Keep the slow reference up to date, and say whether it can be trusted yet.

        Two things make it different from the fire path's background:

          * the learning rate is thirty times slower, so a plume that takes half a minute to
            spread is still a difference against it rather than part of it;
          * the update is *selective*. Pixels that were smoke candidates on the previous frame
            are masked out, so a plume hanging in one place for ten minutes never gets averaged
            in. Without this the slow rate only delays the problem.
        """
        current = grey.astype(np.float32)
        if self._smoke_background is None or self._smoke_background.shape != current.shape:
            self._smoke_background = current.copy()
            self._smoke_background_frames = 1
            self._smoke_candidates = None
            return False
        hold_out = self._smoke_candidates
        if hold_out is not None and hold_out.shape == current.shape:
            update_where = cv2.bitwise_not(hold_out)
            cv2.accumulateWeighted(current, self._smoke_background, SMOKE_BACKGROUND_ALPHA,
                                   mask=update_where)
        else:
            cv2.accumulateWeighted(current, self._smoke_background, SMOKE_BACKGROUND_ALPHA)
        self._smoke_background_frames += 1
        return self._smoke_background_frames >= SMOKE_BACKGROUND_WARMUP

    def _motion_mask(self, grey: np.ndarray) -> np.ndarray:
        """How far each pixel is from the running background average."""
        current = grey.astype(np.float32)
        if self._background is None:
            self._background = current.copy()
            return np.zeros_like(grey)
        difference = cv2.absdiff(current, self._background)
        cv2.accumulateWeighted(current, self._background, BACKGROUND_ALPHA)
        return difference.astype(np.uint8)

    def _flicker_map(self, mask: np.ndarray) -> np.ndarray:
        """Per pixel, the fraction of recent frames in which the colour mask flipped.
        Steady colour scores 0; a pulsing flame edge scores high."""
        self._history.append(mask > 0)
        if len(self._history) < 3:
            return np.zeros(mask.shape, np.float32)
        frames = list(self._history)
        changes = np.zeros(mask.shape, np.float32)
        for older, newer in zip(frames, frames[1:]):
            changes += (older != newer)
        return changes / max(1, len(frames) - 1)

    @staticmethod
    def _accumulate(previous: Optional[np.ndarray], excite: np.ndarray, decay: float) -> np.ndarray:
        """Remember where something keeps happening. Decays, so a passing object fades out."""
        if previous is None or previous.shape != excite.shape:
            previous = np.zeros_like(excite, dtype=np.float32)
        return previous * decay + excite

    @staticmethod
    def _regions(mask: np.ndarray, min_pixels: int, close: int = 7,
                 min_fill: float = 0.25) -> List[Tuple[int, int, int, int, np.ndarray]]:
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((close, close), np.uint8))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        regions = []
        for index in range(1, count):
            x, y, w, h, area = stats[index]
            if area < min_pixels:
                continue
            if area < min_fill * w * h:      # a thin scattered shape is not a body of anything
                continue
            regions.append((x, y, w, h, labels[y:y + h, x:x + w] == index))
        return regions

    def _work_frame(self, frame: np.ndarray) -> Tuple[np.ndarray, float]:
        height, width = frame.shape[:2]
        scale = min(1.0, self.work_width / max(1, width))
        work = frame if scale == 1.0 else cv2.resize(
            frame, (max(1, int(round(width * scale))), max(1, int(round(height * scale)))))
        return cv2.GaussianBlur(work, (3, 3), 0), scale

    @staticmethod
    def _box(x: int, y: int, w: int, h: int, scale: float) -> List[int]:
        return [int(round(x / scale)), int(round(y / scale)),
                int(round((x + w) / scale)), int(round((y + h) / scale))]

    # -- the video path ----------------------------------------------------

    def detect(self, frame: np.ndarray) -> List[Detection]:
        if frame is None or getattr(frame, "size", 0) == 0:
            return []
        if self.still:
            return self.detect_still(frame)

        work, scale = self._work_frame(frame)
        grey = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)

        motion = self._motion_mask(grey)
        colour = self.fire_colour_mask(work)
        flicker = self._flicker_map(colour)
        self._fire_acc = self._accumulate(self._fire_acc, flicker * (colour > 0), ACC_DECAY)
        if self.warming_up:
            return []                                   # still learning the scene

        pixels = work.shape[0] * work.shape[1]
        settled = (self._fire_acc >= ACC_THRESHOLD).astype(np.uint8) * 255
        results = self._score_fire(self._regions(settled, max(24, int(self.min_area * pixels))),
                                   work, motion, flicker, self._fire_acc, scale)
        if self.detect_smoke:
            results += self._score_smoke(work, grey, motion, pixels, scale)

        results.sort(key=lambda d: d.confidence, reverse=True)
        return results

    def _score_fire(self, regions, work, motion, flicker, accumulated, scale) -> List[Detection]:
        blue, green, red = cv2.split(work.astype(np.int16))
        found: List[Detection] = []
        for x, y, w, h, blob in regions:
            moved = float(motion[y:y + h, x:x + w][blob].mean())
            if moved < self.min_motion:
                continue                                 # right colour, but nothing is happening
            pulse = float(flicker[y:y + h, x:x + w][blob].mean())
            if pulse < self.min_flicker:
                continue                                 # a moving orange object, not a flame
            dominance = float(red[y:y + h, x:x + w][blob].mean() - green[y:y + h, x:x + w][blob].mean())
            if dominance < RED_DOMINANCE:
                continue                                 # pale orange: sunlight, sand, skin
            staying = float(accumulated[y:y + h, x:x + w][blob].mean())
            confidence = min(0.99, 0.30 * min(1.0, staying / 4.0) + 0.25 * min(1.0, moved / 40.0)
                             + 0.25 * min(1.0, pulse / 0.45) + 0.20 * min(1.0, dominance / 90.0))
            if confidence < self.conf:
                continue
            found.append(Detection(
                category="fire_smoke",
                class_name="fire",
                confidence=confidence,
                bbox=self._box(x, y, w, h, scale),
                metadata={"source": "colour+flicker", "mode": "video", "motion": round(moved, 1),
                          "flicker": round(pulse, 3), "persistence": round(staying, 2),
                          "red_over_green": round(dominance, 1)},
            ))
        return found

    # -- smoke -------------------------------------------------------------

    def _exposure_changed(self, grey: np.ndarray) -> bool:
        """Did the camera just re-expose or did the lights change?

        Every smoke signal is a comparison with the background model, and a global brightness
        step invalidates all of them at once: the whole frame goes "washed out and changed".
        So the frame is thrown away rather than scored, and the next few with it, which is how
        long the running background takes to catch up.
        """
        brightness = float(grey.mean())
        previous, self._brightness = self._brightness, brightness
        if previous is not None and abs(brightness - previous) > EXPOSURE_JUMP:
            self._exposure_block = EXPOSURE_BLACKOUT
            # the slow reference is now a picture of a differently lit scene, and every veil fit
            # against it would report a uniform bright veil. Start it again from this frame.
            self._smoke_background = None
            self._smoke_background_frames = 0
            self._smoke_candidates = None
            self._smoke_acc = None
            return True
        if self._exposure_block > 0:
            self._exposure_block -= 1
            return True
        return False

    def _track_smoke_region(self, bbox: Tuple[int, int, int, int], area: float) -> _SmokeRegion:
        """Match this blob to the one in the same place last frame, so growth can be measured."""
        best, best_overlap = None, 0.0
        for region in self._smoke_regions:
            overlap = box_iou(region.bbox, bbox)
            if overlap > max(0.2, best_overlap):
                best, best_overlap = region, overlap
        if best is None:
            best = _SmokeRegion(bbox=bbox)
            self._smoke_regions.append(best)
        best.bbox = bbox
        best.misses = 0
        best.areas.append(area)
        return best

    def _age_smoke_regions(self, matched: List[_SmokeRegion]) -> None:
        keep = []
        for region in self._smoke_regions:
            if region not in matched:
                region.misses += 1
                if region.misses > SMOKE_REGION_MISSES:
                    continue
            keep.append(region)
        self._smoke_regions = keep

    def _score_smoke(self, work, grey, _motion, pixels, scale) -> List[Detection]:
        if self._exposure_changed(grey):
            return []
        if not self._update_smoke_background(grey):
            return []                                    # slow reference not settled yet

        # measured against the SLOW reference, not the fire path's: a plume that spreads over
        # half a minute barely moves between two frames, but it differs plainly from the scene
        # as it was before the fire started
        drift = cv2.absdiff(grey.astype(np.float32), self._smoke_background).astype(np.uint8)
        mask = cv2.bitwise_and(self.smoke_colour_mask(work, grey),
                               (drift > self.smoke_min_motion).astype(np.uint8) * 255)
        self._smoke_candidates = mask                    # held out of the next slow update
        if float((mask > 0).sum()) / pixels > SMOKE_MAX_AREA:
            # the whole view went washed out at once: lights, sky, or a camera adjusting itself
            self._exposure_block = EXPOSURE_BLACKOUT
            self._smoke_acc = None
            return []

        self._smoke_acc = self._accumulate(self._smoke_acc, (mask > 0).astype(np.float32),
                                          SMOKE_ACC_DECAY)
        settled = (self._smoke_acc >= SMOKE_ACC_THRESHOLD).astype(np.uint8) * 255

        found: List[Detection] = []
        matched: List[_SmokeRegion] = []
        min_pixels = max(64, int(self.smoke_min_area * pixels))
        for x, y, w, h, blob in self._regions(settled, min_pixels, close=11, min_fill=0.2):
            area_fraction = float(blob.sum()) / pixels
            if area_fraction > SMOKE_MAX_AREA:
                continue
            region = self._track_smoke_region((x, y, x + w, y + h), area_fraction)
            matched.append(region)
            if region.observed < SMOKE_GROWTH_FRAMES:
                continue                                 # too early to say whether it is growing
            growth = region.growth()
            if growth < SMOKE_GROWTH_RATIO:
                continue                                 # a grey thing of constant size: an object

            # The decision. Does this region behave like a lit veil in front of the background,
            # rather than a solid object, a shadow, or noise? See VeilFit for what each looks
            # like. Everything above this line only narrows down where to ask the question.
            veil = self.fit_veil(grey[y:y + h, x:x + w][blob],
                                 self._smoke_background[y:y + h, x:x + w][blob])
            if veil is None or not veil.looks_like_smoke():
                continue

            staying = float(self._smoke_acc[y:y + h, x:x + w][blob].mean())
            moved = float(drift[y:y + h, x:x + w][blob].mean())
            confidence = min(0.95,
                             0.30 * min(1.0, (veil.opacity - (1.0 - SMOKE_MAX_GAIN)) / 0.45)
                             + 0.20 * min(1.0, (veil.correlation - SMOKE_MIN_CORRELATION) / 0.45)
                             + 0.20 * min(1.0, (growth - 1.0) / 0.6)
                             + 0.20 * min(1.0, staying / 5.0)
                             + 0.10 * min(1.0, area_fraction / 0.12))
            if confidence < self.smoke_conf:
                continue
            found.append(Detection(
                category="fire_smoke",
                class_name="smoke",
                confidence=confidence,
                bbox=self._box(x, y, w, h, scale),
                metadata={"source": "veil-fit", "mode": "video", "growth": round(growth, 2),
                          "persistence": round(staying, 2), "motion": round(moved, 1),
                          "area": round(area_fraction, 4), **veil.as_dict()},
            ))
        self._age_smoke_regions(matched)
        return found

    # -- the single-photo path ---------------------------------------------

    def detect_still(self, image: np.ndarray) -> List[Detection]:
        """Score one photo on the signals a photo actually has.

        Movement, flicker, persistence and growth all need a second frame, so a still image is
        judged on colour, compactness and the near-white-hot core that a flame has and a hi-vis
        jacket does not. Confidence is capped at STILL_CEILING and tagged `mode: "still"`,
        because this is "worth a look", not a detection. It exists so that dropping a photo on
        the Image tab does something honest instead of nothing at all.
        """
        if image is None or getattr(image, "size", 0) == 0:
            return []
        work, scale = self._work_frame(image)
        grey = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
        pixels = work.shape[0] * work.shape[1]
        blue, green, red = cv2.split(work.astype(np.int16))
        found: List[Detection] = []

        colour = self.fire_colour_mask(work)
        for x, y, w, h, blob in self._regions(colour, max(40, int(self.min_area * pixels))):
            patch = (slice(y, y + h), slice(x, x + w))
            dominance = float(red[patch][blob].mean() - green[patch][blob].mean())
            if dominance < RED_DOMINANCE:
                continue
            # a flame's hottest pixels go yellow-white; a safety jacket stays flat orange
            core = float(((red[patch] > STILL_CORE_RED) & (green[patch] > STILL_CORE_GREEN))[blob].mean())
            fill = float(blob.sum()) / max(1, w * h)
            brightness = float(grey[patch][blob].mean())
            confidence = min(STILL_CEILING,
                             0.35 * min(1.0, dominance / 90.0) + 0.30 * min(1.0, core / 0.25)
                             + 0.20 * fill + 0.15 * min(1.0, brightness / 200.0))
            if confidence < self.conf:
                continue
            found.append(Detection(
                category="fire_smoke", class_name="fire", confidence=confidence,
                bbox=self._box(x, y, w, h, scale),
                metadata={"source": "colour+shape", "mode": "still",
                          "red_over_green": round(dominance, 1), "hot_core": round(core, 3),
                          "fill": round(fill, 2),
                          "note": "no movement or flicker in a still image: treat as a hint"},
            ))

        if self.detect_smoke:
            found += self._still_smoke(work, grey, pixels, scale)
        found.sort(key=lambda d: d.confidence, reverse=True)
        return found

    def _still_smoke(self, work, grey, pixels, scale) -> List[Detection]:
        """Smoke in a photo: a large washed-out region markedly blurrier than the rest of it.

        With no background model, the comparison is against the picture's own median detail -
        smoke in a photo is the part that is flatter than everything else in the same photo.
        """
        texture = self.local_variance(grey)
        reference = float(np.median(texture)) or 1.0
        mask = ((self.washed_out(work)) & (texture < SMOKE_TEXTURE_RATIO * reference)) \
            .astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
        found: List[Detection] = []
        # twice the live threshold: without growth to lean on, only an obvious plume qualifies
        min_pixels = max(200, int(2.0 * self.smoke_min_area * pixels))
        for x, y, w, h, blob in self._regions(mask, min_pixels, close=11, min_fill=0.2):
            area_fraction = float(blob.sum()) / pixels
            if area_fraction > SMOKE_MAX_AREA:
                continue                                 # that is the sky, or an overcast day
            flatness = 1.0 - float(texture[y:y + h, x:x + w][blob].mean()) / reference
            if flatness < STILL_MIN_FLATNESS:
                continue                                 # no flatter than the rest of the photo
            confidence = min(STILL_CEILING * 0.75,
                             0.5 * min(1.0, (flatness - STILL_MIN_FLATNESS) / 0.4)
                             + 0.5 * min(1.0, area_fraction / 0.15))
            if confidence < self.smoke_conf:
                continue
            found.append(Detection(
                category="fire_smoke", class_name="smoke", confidence=confidence,
                bbox=self._box(x, y, w, h, scale),
                metadata={"source": "grey+flatness", "mode": "still",
                          "flatness": round(max(0.0, flatness), 3), "area": round(area_fraction, 4),
                          "note": "a still image cannot show smoke growing: treat as a hint"},
            ))
        return found
