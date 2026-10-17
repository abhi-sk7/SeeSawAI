"""The smoke half of cctv_ai/detectors/fire_smoke_cv.py.

Smoke detection is not hard because smoke is hard to see. It is hard because four ordinary
things look exactly like it to anything that scores "grey, low-texture and moving":

    a solid grey object crossing the view   (a van, a crowd in plain clothes)
    a soft shadow sweeping over texture     (a cloud, a lorry passing a light)
    sensor noise on a flat bright surface   (a wall, an empty sky, exposure drift)
    the lights coming on                    (a global brightness step)

So each test here is one of those, and the detector has to stay silent for all of them while
still firing on an actual plume. The synthetic plume is built from the physical model the
detector fits - seen = gain * background + airlight - over a textured background, which is
what real smoke does to a camera.
"""
from __future__ import annotations

import unittest

import cv2
import numpy as np

from cctv_ai.detectors.fire_smoke_cv import (SMOKE_GROWTH_FRAMES, FireSmokeCvDetector, VeilFit)

W, H = 320, 240
FRAMES = 60
AIRLIGHT = 215.0      # grey levels of a lit plume in daylight


def textured_background(seed: int = 3) -> np.ndarray:
    """A static scene with real detail in it: tarmac-like noise, kerb lines, two dark shapes.

    Detail matters: every smoke signal is a comparison against the background, and a
    featureless background genuinely cannot show a veil. The detector says so rather than
    guessing, and test_a_plume_over_a_blank_wall_is_not_claimed covers that case.
    """
    rng = np.random.default_rng(seed)
    # coarse grain, upscaled: fine per-pixel noise is smoothed away by the detector's own blur
    # and by the resize to work_width, exactly as a real camera's sensor noise is. Real tarmac,
    # gravel and brickwork survive that, so the test background has to as well.
    grain = rng.integers(55, 165, (H // 4, W // 4, 3), dtype=np.uint8)
    base = cv2.resize(grain, (W, H), interpolation=cv2.INTER_NEAREST)
    cv2.rectangle(base, (0, 150), (W, 162), (190, 190, 190), -1)      # a kerb
    cv2.rectangle(base, (40, 60), (95, 140), (35, 40, 45), -1)        # a dark doorway
    cv2.circle(base, (250, 95), 28, (210, 205, 200), -1)              # a pale sign
    return base


def veil(scene: np.ndarray, centre, radius: float, strength: float,
         airlight: float = AIRLIGHT) -> np.ndarray:
    """Lay a soft, translucent, lit veil over part of the scene.

    This is the one equation the detector is built around: inside the veil each pixel becomes
    `(1 - a) * background + a * airlight`, with `a` fading out towards the edge. The background
    stays visible through it, just with its contrast scaled down - which is exactly how a
    camera sees smoke, and exactly what a solid object does not do.
    """
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    distance = np.sqrt((x - centre[0]) ** 2 + (y - centre[1]) ** 2)
    alpha = np.clip(strength * (1.0 - distance / max(radius, 1e-6)), 0.0, 1.0)
    alpha = cv2.GaussianBlur(alpha, (31, 31), 0)[:, :, None]
    return (scene.astype(np.float32) * (1 - alpha) + airlight * alpha).clip(0, 255).astype(np.uint8)


def run(frames, detect_smoke: bool = True, **kwargs):
    """Feed a sequence of frames and return (how many frames reported smoke, best confidence)."""
    detector = FireSmokeCvDetector(detect_smoke=detect_smoke, **kwargs)
    hits, best = 0, 0.0
    for frame in frames:
        smoke = [d for d in detector.detect(frame) if d.class_name == "smoke"]
        if smoke:
            hits += 1
            best = max(best, max(d.confidence for d in smoke))
    return hits, best


# -- the thing itself ------------------------------------------------------

class GrowingPlumeTest(unittest.TestCase):
    def plume_clip(self, scene=None, airlight: float = AIRLIGHT):
        """A plume that starts small and spreads, the way smoke does."""
        scene = textured_background() if scene is None else scene
        frames = []
        for index in range(FRAMES):
            if index < 12:
                frames.append(scene.copy())              # let the background model settle
                continue
            grown = (index - 12) / float(FRAMES - 12)
            frames.append(veil(scene, (170, 150), 26 + 62 * grown, 0.42 + 0.30 * grown, airlight))
        return frames

    def test_a_growing_plume_is_detected(self):
        hits, best = run(self.plume_clip())
        self.assertGreater(hits, 8, "a spreading lit plume over texture should be reported")
        self.assertGreater(best, 0.6)

    def test_the_plume_is_reported_as_smoke_not_fire(self):
        detector = FireSmokeCvDetector(detect_smoke=True)
        labels = {d.class_name for frame in self.plume_clip() for d in detector.detect(frame)}
        self.assertEqual(labels, {"smoke"}, "a grey plume is not flames")

    def test_the_box_lands_on_the_plume(self):
        detector = FireSmokeCvDetector(detect_smoke=True)
        boxes = [d.bbox for frame in self.plume_clip() for d in detector.detect(frame)]
        self.assertTrue(boxes)
        x1, y1, x2, y2 = boxes[-1]
        self.assertTrue(x1 <= 170 <= x2 and y1 <= 150 <= y2, f"plume centre not in {boxes[-1]}")

    def test_smoke_switched_off_reports_nothing(self):
        hits, _ = run(self.plume_clip(), detect_smoke=False)
        self.assertEqual(hits, 0, "detect_smoke=False must silence the smoke path entirely")

    def test_a_plume_over_a_blank_wall_is_not_claimed(self):
        """No detail behind it means no veil can be measured. Silence is the honest answer."""
        blank = np.full((H, W, 3), 128, np.uint8)
        hits, _ = run(self.plume_clip(scene=blank))
        self.assertEqual(hits, 0, "a featureless background cannot show a veil, so say nothing")


# -- the four things that are not smoke ------------------------------------

class NotSmokeTest(unittest.TestCase):
    def test_a_solid_grey_object_crossing_is_not_smoke(self):
        """A van *replaces* the background instead of veiling it, so the veil model cannot fit."""
        scene = textured_background()
        frames = []
        for index in range(FRAMES):
            frame = scene.copy()
            if index >= 12:
                x = 10 + (index - 12) * 4
                # it grows as well as moves, so growth alone cannot save us here
                cv2.rectangle(frame, (x, 120), (x + 60 + index, 210), (142, 145, 148), -1)
            frames.append(frame)
        hits, _ = run(frames)
        self.assertEqual(hits, 0, "an opaque grey object is not smoke")

    def test_a_spreading_shadow_is_not_smoke(self):
        """A shadow reduces contrast too, but it *darkens*: its airlight is negative."""
        scene = textured_background()
        frames = []
        for index in range(FRAMES):
            if index < 12:
                frames.append(scene.copy())
                continue
            grown = (index - 12) / float(FRAMES - 12)
            # the same soft spreading veil, lit at 25 instead of 215: a shadow, not a plume
            frames.append(veil(scene, (170, 150), 26 + 62 * grown, 0.45 + 0.3 * grown, airlight=25.0))
        hits, _ = run(frames)
        self.assertEqual(hits, 0, "a spreading shadow must not be called smoke")

    def test_noise_on_a_flat_bright_surface_is_not_smoke(self):
        """The case that defeats a texture-drop test: a running average of a flat bright area
        has noise-level local variance, so every single frame looks smoother than it."""
        rng = np.random.default_rng(11)
        frames = [np.clip(np.full((H, W, 3), 186, np.int16)
                          + rng.integers(-7, 8, (H, W, 3)) + index // 8, 0, 255).astype(np.uint8)
                  for index in range(FRAMES)]
        hits, _ = run(frames)
        self.assertEqual(hits, 0, "sensor noise and exposure drift are not smoke")

    def test_the_lights_coming_on_is_not_smoke(self):
        """A global brightness step suspends smoke until the background model catches up."""
        scene = textured_background()
        frames = [scene.copy() for _ in range(16)]
        brighter = np.clip(scene.astype(np.int16) + 55, 0, 255).astype(np.uint8)
        frames += [brighter.copy() for _ in range(FRAMES - 16)]
        hits, _ = run(frames)
        self.assertEqual(hits, 0, "the lights going on is not a fire")


# -- the model the whole thing rests on ------------------------------------

class VeilFitTest(unittest.TestCase):
    """fit_veil() is the decision, so its four cases are tested directly rather than only
    through clips. The numbers in VeilFit's docstring are these."""

    def setUp(self):
        rng = np.random.default_rng(5)
        self.background = rng.integers(60, 200, 4096).astype(np.float32)

    def fit(self, seen):
        return FireSmokeCvDetector.fit_veil(seen, self.background)

    def test_smoke_fits_the_model(self):
        alpha = 0.4
        fit = self.fit(self.background * (1 - alpha) + AIRLIGHT * alpha)
        self.assertAlmostEqual(fit.gain, 1 - alpha, places=2)
        self.assertGreater(fit.airlight, 50)
        self.assertGreater(fit.correlation, 0.99)
        self.assertTrue(fit.looks_like_smoke())

    def test_a_shadow_does_not(self):
        fit = self.fit(self.background * 0.6)            # multiplicative: no airlight
        self.assertAlmostEqual(fit.gain, 0.6, places=2)
        self.assertLess(abs(fit.airlight), 1.0)
        self.assertFalse(fit.looks_like_smoke(), "a shadow has no airlight")

    def test_an_opaque_object_does_not(self):
        rng = np.random.default_rng(9)
        fit = self.fit(rng.integers(130, 150, self.background.size).astype(np.float32))
        self.assertLess(abs(fit.correlation), 0.2, "an object has nothing to do with the background")
        self.assertFalse(fit.looks_like_smoke())

    def test_noise_and_drift_do_not(self):
        rng = np.random.default_rng(13)
        fit = self.fit(self.background + 4 + rng.normal(0, 1.5, self.background.size))
        self.assertGreater(fit.gain, 0.95, "the region simply is the background")
        self.assertFalse(fit.looks_like_smoke(), "a gain of 1 means nothing is being veiled")

    def test_a_featureless_background_cannot_be_judged(self):
        flat = np.full(4096, 180.0, np.float32)
        self.assertIsNone(FireSmokeCvDetector.fit_veil(flat * 0.6 + 80, flat))

    def test_veil_brightness_recovers_the_airlight(self):
        for alpha in (0.2, 0.5, 0.8):
            fit = self.fit(self.background * (1 - alpha) + AIRLIGHT * alpha)
            self.assertAlmostEqual(fit.veil_brightness, AIRLIGHT, delta=2.0)

    def test_opacity_is_one_minus_gain(self):
        fit = VeilFit(gain=0.3, airlight=140.0, correlation=0.9, background_mean=100.0)
        self.assertAlmostEqual(fit.opacity, 0.7)
        self.assertAlmostEqual(fit.veil_brightness, 200.0)


if __name__ == "__main__":
    unittest.main()
