"""Feature 12 - Face / Identity based access: authorised vs unauthorised person.

What works today: face *detection*. cctv_ai/detectors/face_yunet.py finds every face and
gives it a box and a track id, so you can see and count who came to the door, and the
snapshot in the alert shows the face.

What is missing: face *recognition* - matching a face against a list of authorised people.
That needs an embedding model; the drop-in option is OpenCV's SFace
(face_recognition_sface_2021dec.onnx from the opencv_zoo repo) plus a folder of enrolment
photos. Until that file is added the feature reports status "partial" and raises no alerts,
because an "unauthorised person" alert that cannot actually tell people apart would be worse
than none.

Note before you deploy it: storing and matching faces is regulated in most places. Post a
notice, keep the enrolment photos on the local machine, and keep a retention limit.
"""
from __future__ import annotations

from typing import List

from .base import Feature, Finding, RuleContext


class FaceAccess(Feature):
    key = "face_access"
    number = 12
    name = "Face / Identity Access"
    description = "Faces are found and counted; matching them to authorised people needs a recognition model"
    kind = "detector"
    needs = ("face model (downloads itself once)", "face_recognition_sface_2021dec.onnx for identity matching")
    scope = ("image", "live")
    status = "partial"
    default_on = False          # it downloads a model on first use, so ask before running it
    categories = ("face",)
    detector_hint = "detectors/face_yunet.py"

    def check(self, ctx: RuleContext) -> List[Finding]:
        return []
