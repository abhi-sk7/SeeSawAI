"""Feature 16 - Text / OCR: read whatever text the camera can see.

Point it at a gate sign, a number plate, a crate label, a notice board or a machine's display
and it writes out what it says. Two uses:

  * on the Text tab of the web page and POST /ocr, read one photo;
  * on a live camera, every word in view becomes a detection with the word as its label, so it
    is drawn on the stream and tracked like anything else.

The alert rule is the useful part on a camera: give the camera a `watch_text` list and it
raises an alert when any of those words appears. That is how you get "a truck with plate
MH12 arrived at the gate" out of a camera, without training anything.

    "rules": {"watch_text": ["mh12ab1234", "no entry", "danger"]}

Matching is deliberately forgiving, because OCR is never perfect: the comparison ignores case,
spaces and punctuation, and a watch word matches if it appears anywhere in the line.

Who does the reading: cctv_ai/detectors/text_ocr.py (two models from OpenCV's zoo, fetched by
`py download_ocr_models.py`).

Read the detector's docstring before trusting the output. The short version: lower case and
digits only, no capitals, no punctuation, and spaces inside one detected line are lost, so a
sign reading "Gate 4" comes back as "gate4".
"""
from __future__ import annotations

import re
from typing import Callable, List

from .base import Feature, Finding, RuleContext

OCR_COOLDOWN = 30.0      # the same sign stays in view for minutes; do not alert every round
CONFIRM_HITS = 2         # a word must survive two rounds, so one misread does not fire


def normalise(text: str) -> str:
    """'MH-12 AB 1234' and 'mh12ab1234' are the same thing to a watch list."""
    return re.sub(r"[^a-z0-9]", "", str(text).lower())


def watch_hit(text: str, watch_list) -> str | None:
    """The first watched word that appears in this text, or None."""
    haystack = normalise(text)
    if not haystack:
        return None
    for wanted in watch_list or ():
        needle = normalise(wanted)
        if needle and needle in haystack:
            return str(wanted)
    return None


class TextOcr(Feature):
    key = "text_ocr"
    number = 16
    name = "Text / OCR"
    description = "Reads signs, number plates and labels; can alert on words you are watching for"
    kind = "both"
    needs = ("models/text_detection_*.onnx + text_recognition_*.onnx (py download_ocr_models.py)",)
    scope = ("image", "live")
    status = "needs_model"
    model = "ocr"
    categories = ("text",)
    alert_types = ("text_seen",)
    default_on = False       # a network pass per word; switch it on for the cameras that need it
    detector_hint = "detectors/text_ocr.py"

    def status_now(self, model_available: Callable[[str], bool]) -> str:
        return "available" if model_available("ocr") else "needs_model"

    def check(self, ctx: RuleContext) -> List[Finding]:
        watch = getattr(ctx.rules, "watch_text", None)
        if not watch:
            return []        # reading text is useful on its own; alerting is opt-in
        found: List[Finding] = []
        for track in ctx.of_category("text"):
            if track.hits < CONFIRM_HITS:
                continue
            matched = watch_hit(track.class_name, watch)
            if matched is None:
                continue
            found.append(Finding(
                type="text_seen",
                severity="medium",
                message=f"Text '{matched}' seen on camera (read as '{track.class_name}')",
                track=track,
                cooldown=OCR_COOLDOWN,
                extra={"matched": matched, "read": track.class_name},
            ))
        return found
