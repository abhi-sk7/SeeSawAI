"""PPE checking by colour, for when there is no trained PPE model yet.

Feature 7 wants `models/ppe.onnx`, and a trained model is the right answer. This is what runs
until you have one, and for one of the two items it is genuinely good: **a hi-vis vest exists
to be unmistakable**. Its colour is a legal standard - fluorescent yellow-green or fluorescent
orange, at a saturation almost nothing else in a workplace reaches - so finding it by colour is
not a hack, it is using the thing the garment was designed for.

Helmets are weaker and are reported with less confidence. A hard hat is a solid, bright,
saturated cap, so the test is "the strip directly above the face is one uniform bright colour".
That works for yellow, white, blue, orange and green hats, and it can be fooled by blonde hair,
a light-coloured cap or a bright headscarf. It is a prompt to go and look, not a citation.

How a person is cut up (fractions of the person's box):

    head    the strip above the detected face, or the top 15% when no face was found
    torso   25% to 62% down, middle 70% across - chest and belly, where a vest sits

Both tests need the person box, so this runs as a rule inside
cctv_ai/features/f07_ppe.py (which has the frame and the tracks), not as a standalone detector.

It cannot see gloves, masks or boots at all. Those need the trained model.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

# OpenCV HSV: H is 0-179, S and V are 0-255.
# Fluorescent vest colours, from the two families EN ISO 20471 allows.
# The thresholds are high on purpose. Fluorescent means *more saturated and brighter than
# ordinary dye can be*, and that is the only thing separating a safety vest from a mustard
# jumper: measured here, hi-vis yellow is S=191 V=240 and hi-vis orange S=224 V=250, while
# mustard is S=136 V=150 and grass is S=128 V=120. Dropping S below ~150 lets all of those in.
HI_VIS_BANDS: Sequence[Tuple[str, int, int, int, int]] = (
    # name,            H low, H high, S min, V min
    ("yellow-green",      22,     45,   150,   160),
    ("orange",             5,     21,   150,   160),
)
VEST_FRACTION = 0.22      # this much of the chest being fluorescent means a vest

# Hard hat colours. White is the awkward one: it has almost no saturation, so it is matched on
# brightness instead, which is also why a white hat is the easiest to confuse with pale hair.
HELMET_BANDS: Sequence[Tuple[str, Optional[int], Optional[int], int, int]] = (
    ("white",   None, None,   0, 190),     # S below the cap, V above it
    ("yellow",    20,   38, 110, 130),
    ("orange",     5,   19, 120, 130),
    ("red",      170,  179, 110, 100),
    ("red2",       0,    4, 110, 100),
    ("blue",      95,  130,  80,  70),
    ("green",     45,   85,  70,  70),
)
HELMET_FRACTION = 0.42    # the strip above the face has to be mostly one hat colour
WHITE_S_MAX = 55
MIN_REGION = 80           # pixels; below this the crop is too small to judge


@dataclass
class PpeVerdict:
    """What could be seen on one person. None means "could not tell", not "missing"."""

    vest: Optional[bool] = None
    vest_score: float = 0.0
    vest_colour: str = ""
    helmet: Optional[bool] = None
    helmet_score: float = 0.0
    helmet_colour: str = ""

    @property
    def missing(self) -> List[str]:
        gone = []
        if self.vest is False:
            gone.append("hi-vis vest")
        if self.helmet is False:
            gone.append("helmet")
        return gone

    def label(self) -> str:
        """Short text for the box on the video: 'vest+helmet', 'no vest', ''."""
        worn = [name for name, on in (("vest", self.vest), ("helmet", self.helmet)) if on]
        gone = [name for name, on in (("vest", self.vest), ("helmet", self.helmet)) if on is False]
        if gone:
            return "no " + "+".join(gone)
        return "+".join(worn)

    def as_dict(self) -> Dict:
        return {
            "vest": self.vest, "vest_score": round(self.vest_score, 3), "vest_colour": self.vest_colour,
            "helmet": self.helmet, "helmet_score": round(self.helmet_score, 3),
            "helmet_colour": self.helmet_colour,
        }


def crop(frame: np.ndarray, box: Sequence[int]) -> Optional[np.ndarray]:
    height, width = frame.shape[:2]
    x1 = max(0, min(width - 1, int(box[0])))
    y1 = max(0, min(height - 1, int(box[1])))
    x2 = max(x1 + 1, min(width, int(box[2])))
    y2 = max(y1 + 1, min(height, int(box[3])))
    piece = frame[y1:y2, x1:x2]
    return piece if piece.size >= MIN_REGION * 3 else None


def torso_box(person: Sequence[int]) -> List[int]:
    """Chest and belly: where a vest is, and below the chin so skin does not interfere."""
    x1, y1, x2, y2 = (int(v) for v in person)
    height, width = y2 - y1, x2 - x1
    margin = int(width * 0.15)
    return [x1 + margin, y1 + int(height * 0.25), x2 - margin, y1 + int(height * 0.62)]


def head_box(person: Sequence[int], face: Optional[Sequence[int]] = None) -> List[int]:
    """The strip a helmet would occupy: directly above the face when we know where it is."""
    if face is not None:
        fx1, fy1, fx2, fy2 = (int(v) for v in face)
        face_height = max(4, fy2 - fy1)
        pad = int((fx2 - fx1) * 0.12)
        return [fx1 - pad, fy1 - int(face_height * 0.85), fx2 + pad, fy1 + int(face_height * 0.18)]
    x1, y1, x2, y2 = (int(v) for v in person)
    height, width = y2 - y1, x2 - x1
    margin = int(width * 0.22)
    return [x1 + margin, y1, x2 - margin, y1 + int(height * 0.15)]


def hi_vis_fraction(bgr: np.ndarray) -> Tuple[float, str]:
    """How much of this crop is fluorescent vest colour, and which of the two it is."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    total = hue.size
    best, best_name = 0.0, ""
    for name, h_low, h_high, s_min, v_min in HI_VIS_BANDS:
        mask = (hue >= h_low) & (hue <= h_high) & (sat >= s_min) & (val >= v_min)
        fraction = float(mask.sum()) / total
        if fraction > best:
            best, best_name = fraction, name
    return best, best_name


def helmet_fraction(bgr: np.ndarray) -> Tuple[float, str]:
    """How much of this crop is one solid hard-hat colour, and which."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    total = hue.size
    best, best_name = 0.0, ""
    for name, h_low, h_high, s_min, v_min in HELMET_BANDS:
        if h_low is None:                                    # white: judged on brightness
            mask = (sat <= WHITE_S_MAX) & (val >= v_min)
        else:
            mask = (hue >= h_low) & (hue <= h_high) & (sat >= s_min) & (val >= v_min)
        fraction = float(mask.sum()) / total
        if fraction > best:
            best, best_name = fraction, name.rstrip("2")
    return best, best_name


def check_person(frame: np.ndarray, person: Sequence[int],
                 face: Optional[Sequence[int]] = None) -> PpeVerdict:
    """Look at one person and say what safety kit is visible.

    A verdict of None for an item means the crop was unusable (too small, off the edge), and
    the caller must treat that as "do not know" - never as a violation. Somebody standing at
    the far end of a yard is a handful of pixels, and accusing them of having no helmet because
    of that would make the whole feature untrustworthy.
    """
    verdict = PpeVerdict()
    if frame is None or frame.size == 0:
        return verdict

    chest = crop(frame, torso_box(person))
    if chest is not None:
        verdict.vest_score, verdict.vest_colour = hi_vis_fraction(chest)
        verdict.vest = verdict.vest_score >= VEST_FRACTION

    head = crop(frame, head_box(person, face))
    if head is not None:
        verdict.helmet_score, verdict.helmet_colour = helmet_fraction(head)
        verdict.helmet = verdict.helmet_score >= HELMET_FRACTION
    if verdict.helmet is not True:
        verdict.helmet_colour = ""
    if verdict.vest is not True:
        verdict.vest_colour = ""
    return verdict
