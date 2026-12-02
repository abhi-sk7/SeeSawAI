"""Every threshold in the project, in one file.

Nothing else hard-codes a number. When a camera gives false alarms or misses a real fire,
this is the only file you touch - and the README says which knob does what.
"""
from __future__ import annotations

from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_DIR / "models"
CLIP_DIR = PROJECT_DIR / "clips"

# The trained model, once Colab has produced it. Until then the colour detector runs instead.
ONNX_MODEL = MODEL_DIR / "fire.onnx"
CLASS_NAMES = ("fire", "smoke")

# -- model inference -------------------------------------------------------
MODEL_INPUT = 416          # 640 is more accurate, 416 is about twice as fast, 320 faster again
MODEL_CONF = 0.35          # a box below this is not reported at all
MODEL_NMS = 0.45           # overlap above which two boxes are treated as the same thing

# -- colour detector (used when there is no model file) --------------------
WORK_WIDTH = 320           # everything is measured on a frame this wide: cheap on an old CPU
CV_CONF = 0.55             # final score a region must reach
MIN_AREA = 0.0015          # fraction of the frame a fire region must cover
SMOKE_MIN_AREA = 0.04      # smoke worth alerting on is large
MIN_FLICKER = 0.15         # fraction of recent frames in which the colour mask flipped
MIN_MOTION = 6.0           # mean difference from the running background
RED_DOMINANCE = 35         # how much stronger red must be than green inside a fire region
FLICKER_FRAMES = 12        # how many recent masks the flicker measure looks at
BACKGROUND_ALPHA = 0.12    # how fast the background reference follows the scene
ACC_DECAY = 0.88           # per-frame decay of the "fire has been here" map
ACC_THRESHOLD = 1.6        # a passing red object peaks near 1.0; a steady flame climbs past 3
DETECT_SMOKE = False       # see README: grey-and-moving also describes wet tarmac

# -- temporal confirmation (the anti-false-alarm layer) --------------------
# A detection on one frame is never an alert. It has to hold still, in the same place,
# across several frames before anybody is told about it.
CONFIRM_HITS = 4           # frames a region must be seen in...
CONFIRM_WINDOW = 8         # ...out of this many most recent frames
TRACK_IOU = 0.2            # overlap for "this is the same region as last frame"
TRACK_MISSES = 6           # frames a region may vanish for before it is forgotten
ALERT_COOLDOWN = 15.0      # seconds between repeats of the same alert
