"""Build test clips so you can check the detector before there is a real fire to point it at.

  py make_test_clips.py

Writes into clips/: one clip that must alert, and four that must not. The four negatives are
the cases that break colour-based fire detection, so they are the useful half - run those
first, and only trust a positive result once the negatives are all silent.

These are synthetic, so they are a smoke test, not proof. Replace them with clips from your own
camera as soon as you can: a sunset through *that* window beats any synthetic sunset.
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import cv2
import numpy as np

W, H, FPS = 480, 360, 10


def flames(index: int, rng: random.Random) -> np.ndarray:
    """Orange blobs that pulse and jitter in one place. Should alert."""
    frame = np.full((H, W, 3), 45, np.uint8)
    cv2.rectangle(frame, (0, H - 70), (W, H), (35, 40, 45), -1)      # a floor
    for k in range(7):
        height = 70 + int(45 * abs(np.sin(index * 0.9 + k)))
        width = 24 + int(14 * abs(np.cos(index * 1.3 + k)))
        x = 170 + k * 18 + rng.randint(-4, 4)
        colour = (rng.randint(0, 40), rng.randint(120, 210), rng.randint(230, 255))
        cv2.ellipse(frame, (x, H - 70 - height // 2), (width // 2, height // 2), 0, 0, 360, colour, -1)
    return cv2.GaussianBlur(frame, (7, 7), 0)


def hi_vis_jacket(index: int, _rng) -> np.ndarray:
    """Somebody in an orange jacket walking across. Moving, right colour, no flicker."""
    frame = np.full((H, W, 3), 55, np.uint8)
    x = 30 + (index * 7) % 380
    cv2.rectangle(frame, (x, 150), (x + 60, 270), (20, 150, 245), -1)   # jacket
    cv2.circle(frame, (x + 30, 135), 18, (120, 150, 180), -1)           # head
    return frame


def parked_extinguisher(_index: int, _rng) -> np.ndarray:
    """A red fire extinguisher on a wall. Right colour, never moves."""
    frame = np.full((H, W, 3), 70, np.uint8)
    cv2.rectangle(frame, (210, 140), (265, 265), (30, 30, 215), -1)
    cv2.rectangle(frame, (228, 120), (247, 142), (90, 90, 90), -1)
    return frame


def sunset(index: int, _rng) -> np.ndarray:
    """A bright orange sky slowly brightening. Big, orange, changing."""
    frame = np.full((H, W, 3), 40, np.uint8)
    glow = 175 + int(45 * np.sin(index * 0.05))
    cv2.rectangle(frame, (0, 0), (W, 180), (30, int(glow * 0.6), glow), -1)
    cv2.circle(frame, (W // 2, 170), 55, (60, int(glow * 0.85), 255), -1)
    return cv2.GaussianBlur(frame, (31, 31), 0)


def headlights(index: int, _rng) -> np.ndarray:
    """Night, a car approaching with its headlights on. Bright, moving, warm-ish."""
    frame = np.full((H, W, 3), 18, np.uint8)
    size = 14 + index // 3
    x = 150 + index
    for offset in (0, 110):
        cv2.circle(frame, (x + offset, 200), size, (190, 215, 240), -1)
    return cv2.GaussianBlur(frame, (25, 25), 0)


CLIPS = {
    "positive_fire": (flames, "must ALERT"),
    "negative_jacket": (hi_vis_jacket, "must stay silent"),
    "negative_extinguisher": (parked_extinguisher, "must stay silent"),
    "negative_sunset": (sunset, "must stay silent"),
    "negative_headlights": (headlights, "must stay silent"),
}


def write(path: Path, maker, frames: int) -> Path:
    rng = random.Random(7)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (W, H))
    if not writer.isOpened():
        raise SystemExit(f"cannot write {path}")
    for index in range(frames):
        writer.write(maker(index, rng))
    writer.release()
    return path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--frames", type=int, default=100, help="frames per clip (10 fps)")
    parser.add_argument("--out", default="clips", help="where to write them")
    args = parser.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, (maker, expectation) in CLIPS.items():
        path = write(out / f"{name}.avi", maker, args.frames)
        print(f"  {path}   {expectation}")
    print("\nNow run the negatives first:")
    print("  py run.py clips/negative_sunset.avi --headless")
    print("Then the positive:")
    print("  py run.py clips/positive_fire.avi --headless")
    return 0


if __name__ == "__main__":
    sys.exit(main())
