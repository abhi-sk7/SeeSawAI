"""Paths and defaults that more than one module needs.

Per-camera settings (zones, limits, which features are on) do not live here - they belong to
one camera and live in cameras.json, loaded by cctv_ai/camera_config.py.
"""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)

# the face detector downloads these two files once, on first use
FACE_PROTO = MODEL_DIR / "deploy.prototxt"
FACE_MODEL = MODEL_DIR / "res10_300x300_ssd_iter_140000.caffemodel"

# confidence a detection must reach before it is reported at all
DEFAULT_CONF = 0.35
