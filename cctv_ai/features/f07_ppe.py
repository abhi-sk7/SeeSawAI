"""Feature 7 - PPE Detection: who is working without their helmet, vest, mask or gloves.

Four decisions make or break this feature, and they are all in this file.

**1. Which model it reads.** `models/ppe.onnx` + `models/ppe.names` (PPE_SETUP.md) is the one
to deploy. Without it the colour check in `cctv_ai/detectors/ppe_cv.py` runs instead, which is
genuinely good for a hi-vis vest - the garment exists to be a fluorescent colour nothing else
in a workplace reaches - weak for a helmet, and blind to gloves, masks and boots.

**2. How a hard hat is tied to a worker.** Not by matching boxes: a helmet box is tiny beside
a person box, so their IoU is near zero even when the helmet is plainly on that person's head.
The question is "which person is this box *inside*", and on top of that "is it in the part of
that person where the item belongs" - a helmet on the ground beside a worker is not a helmet on
their head. That association is what gives every alert a person track id, which is what makes
"worker #7, third violation" expressible at all.

**3. What a dataset's silence means.** This is the subtle one, and it changes with the model:

  * a model trained with `NO-Hardhat` classes (or SH17's bare `head`) *says* when a head is
    uncovered. There, no helmet box over a person means the model could not see the head, and
    the rule must stay quiet;
  * a model trained on helmets alone can never say "no helmet" - absence is the only signal
    there is - so there the rule has to infer it. It may only do that for a worker big enough
    in frame to judge and not clipped by the frame edge, and it holds the verdict for three
    rounds before alerting, because an inferred violation is weaker evidence than a labelled
    one.

**4. What the site requires, not what the model knows.** `ppe_required` in cameras.json. A
public PPE model knows masks and gloves; a construction site mandates neither. Everything the
model finds is drawn, only the required items raise alerts.

A violation that persists is one alert a minute per worker, and a worker who keeps collecting
them is escalated to critical - the "repeated safety violations" half of the feature.
"""
from __future__ import annotations

import re
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

from ..detectors.ppe_cv import PpeVerdict, check_person
from ..detectors.yolo_onnx import discover_custom_models
from .base import Feature, Finding, RuleContext

# -- the vocabulary problem -----------------------------------------------
# Every PPE dataset spells its classes differently - Hardhat, helmet, hard_hat, NO-Hardhat,
# no_helmet, without-helmet - and a rule that understands only one spelling silently does
# nothing on somebody else's model. So classes are matched on the *words* in them.

_MISSING_PREFIXES = ("no-", "without", "missing", "not-")
_MISSING_WORDS = {"nohelmet", "novest", "nomask", "noglove", "nogloves", "nohardhat"}

PPE_ITEMS: Sequence[Tuple[str, Tuple[str, ...]]] = (
    ("helmet",  ("helmet", "hardhat", "hard-hat")),
    ("vest",    ("vest", "hi-vis", "hivis", "high-vis", "reflective")),
    ("mask",    ("mask",)),
    ("gloves",  ("glove",)),
    ("goggles", ("goggle", "eyewear", "safety-glass", "glasses")),
    ("boots",   ("boot", "shoe")),
)
ITEM_NAMES: Tuple[str, ...] = tuple(name for name, _ in PPE_ITEMS)
ITEM_LABELS = {"helmet": "helmet", "vest": "hi-vis vest", "mask": "mask",
               "gloves": "gloves", "goggles": "goggles", "boots": "safety boots"}
DEFAULT_REQUIRED: Tuple[str, ...] = ("helmet", "vest")

# Classes that *are* the violation. SH17 and several construction sets label a bare head so
# the rule has something positive to look for, which is easier to learn than an absence.
BARE_HEAD = {"head", "bare-head", "head-no-helmet", "nohelmet-head", "uncovered-head"}

# Where on a person each item belongs, as fractions of the person box height. A helmet box
# whose centre is two thirds of the way down a worker is not that worker's helmet - it is
# being carried, or it belongs to somebody standing behind them.
ITEM_REGION: Dict[str, Tuple[float, float]] = {
    "helmet":  (0.00, 0.35),
    "goggles": (0.00, 0.35),
    "mask":    (0.00, 0.40),
    "vest":    (0.15, 0.75),
    "gloves":  (0.20, 0.90),
    "boots":   (0.70, 1.00),
}

MIN_OVERLAP = 0.5         # this much of a PPE box must sit inside the person box
MIN_JUDGE_HEIGHT = 80     # px; below this a worker is too small to accuse of anything
EDGE_SLACK = 2            # px; a box this close to the frame edge is clipped
CONFIRM_ROUNDS = 3        # rounds an *inferred* violation must survive before it alerts
PPE_COOLDOWN = 60.0       # the same worker without a helmet is one alert a minute, not a flood
REPEAT_LIMIT = 3          # violations by one worker before the alert turns critical
# How long a worker's violation history outlives their track. It has to outlive it, because a
# detection round that misses somebody standing behind a pillar must not turn them back into a
# first-time offender: prune their cooldown and they alert again the moment they reappear, and
# the count that prints "3rd violation" starts counting occlusions instead of violations. Track
# ids are never reused (tracking.py counts up), so stale entries are harmless, and ten minutes
# is long enough to span an occlusion and short enough that a different shift is a clean slate.
MEMORY_SECONDS = 600.0

_UNREAD = object()        # "the models/ folder has not been looked at yet"


def ppe_missing(class_name: str) -> bool:
    """True for PPE class names that mean the equipment is absent: NO-Hardhat, no_vest,
    without-mask, missing_gloves."""
    label = re.sub(r"[\s_]+", "-", class_name.strip().lower())
    return label.startswith(_MISSING_PREFIXES) or label.replace("-", "") in _MISSING_WORDS


def ppe_item(class_name: str) -> Optional[Tuple[str, bool]]:
    """Which safety item a model class is about, and whether it says the item is being worn.

    ("helmet", True) for Hardhat, ("helmet", False) for NO-Hardhat or SH17's bare `head`, and
    None for a class that is not about PPE at all - person, machinery, safety cone - which the
    rule then ignores rather than guessing about.
    """
    label = re.sub(r"[\s_]+", "-", class_name.strip().lower())
    if label in BARE_HEAD:
        return ("helmet", False)
    worn = not ppe_missing(label)
    stripped = re.sub(r"^(no|non|without|missing|not)-?", "", label)
    for item, words in PPE_ITEMS:
        if any(word in stripped for word in words):
            return (item, worn)
    return None


def face_for(person, faces: Sequence) -> Optional[List[int]]:
    """The face track sitting in this person's head area, so the colour check's helmet strip
    can be anchored to it rather than guessed from the top of the box."""
    x1, y1, x2, y2 = person.bbox
    upper = y1 + (y2 - y1) * 0.4
    best, best_area = None, 0
    for face in faces:
        fx1, fy1, fx2, fy2 = face.bbox
        cx, cy = (fx1 + fx2) / 2, (fy1 + fy2) / 2
        if x1 <= cx <= x2 and y1 <= cy <= upper:
            area = (fx2 - fx1) * (fy2 - fy1)
            if area > best_area:
                best, best_area = face.bbox, area
    return list(best) if best else None


# -- tying PPE boxes to the people wearing them ---------------------------

def overlap_fraction(inner: Sequence[int], outer: Sequence[int]) -> float:
    """How much of `inner` sits inside `outer`, 0 to 1.

    Deliberately not IoU. A hard hat is perhaps a fortieth of the area of the worker under
    it, so their IoU is near zero and no threshold on it can separate "wearing" from "not
    wearing". Containment can.
    """
    ix1, iy1 = max(inner[0], outer[0]), max(inner[1], outer[1])
    ix2, iy2 = min(inner[2], outer[2]), min(inner[3], outer[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    area = (inner[2] - inner[0]) * (inner[3] - inner[1])
    return float((ix2 - ix1) * (iy2 - iy1)) / area if area > 0 else 0.0


def in_region(person: Sequence[int], item_box: Sequence[int], item: str) -> bool:
    """Is this box in the part of the person where that item is worn?"""
    low, high = ITEM_REGION.get(item, (0.0, 1.0))
    top, bottom = person[1], person[3]
    height = max(1, bottom - top)
    centre = (item_box[1] + item_box[3]) / 2.0
    return top + low * height <= centre <= top + high * height


def assign(people: Sequence, boxes: Sequence, min_overlap: float = MIN_OVERLAP):
    """Tie each PPE box to the worker wearing it.

    Returns `{person track id: {item: (worn, class name)}}` plus the boxes nobody claimed.
    Where two workers overlap - which on a site is most of the time - a box goes to the one
    it sits furthest inside, so a helmet is not credited to the person behind its wearer.
    """
    verdicts: Dict[int, Dict[str, Tuple[bool, str]]] = {p.track_id: {} for p in people}
    orphans: List[Tuple[object, str, bool]] = []
    for box in boxes:
        found = ppe_item(box.class_name)
        if found is None:
            continue
        item, worn = found
        best, best_share = None, min_overlap
        for person in people:
            share = overlap_fraction(box.bbox, person.bbox)
            if share >= best_share and in_region(person.bbox, box.bbox, item):
                best, best_share = person, share
        if best is None:
            orphans.append((box, item, worn))
            continue
        seen = verdicts[best.track_id]
        was_worn, source = seen.get(item, (False, ""))
        # "worn" beats "missing" for the same item: a model that puts both a Hardhat and a
        # NO-Hardhat box over one head has seen a helmet, and accusing the worker is the
        # worse of the two mistakes.
        seen[item] = (was_worn or worn, source or box.class_name)
    return verdicts, orphans


def ordinal(n: int) -> str:
    if n % 100 in (11, 12, 13):
        return f"{n}th"
    return f"{n}{ {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th') }"


class PpeDetection(Feature):
    key = "ppe"
    number = 7
    name = "PPE Detection"
    description = "Helmet, hi-vis vest, mask, gloves; alerts when somebody works without them"
    kind = "both"
    depends_on = ('person',)
    needs = ("models/ppe.onnx + models/ppe.names - see PPE_SETUP.md",
             "built in without it: hi-vis colour check (vest and helmet only)")
    scope = ("image", "live")
    status = "beta"
    # Off until a camera names it. "Nobody is wearing a hi-vis vest" is a violation on a
    # building site and the normal state of affairs in an office, and the feature cannot tell
    # which one it is looking at - so the person installing it has to say.
    default_on = False
    model = "ppe"
    categories = ("ppe",)
    alert_types = ("ppe",)
    detector_hint = "a trained models/ppe.onnx via yolo_onnx.py, or detectors/ppe_cv.py"

    def __init__(self):
        self._strikes: Dict[int, int] = {}        # track id -> consecutive rounds in violation
        self._alerted: Dict[int, float] = {}      # track id -> when it last raised an alert
        self._violations: Dict[int, int] = {}     # track id -> alerts raised about them
        self._classes = _UNREAD                   # the installed model's class list, or None

    def status_now(self, model_available: Callable[[str], bool]) -> str:
        # the colour check always works; the trained model is the upgrade
        return "available" if model_available("ppe") else "beta"

    # -- what is installed -------------------------------------------------

    def installed_classes(self) -> Optional[List[str]]:
        """The PPE model's class list, or None when there is no models/ppe.onnx.

        Read once and remembered, because which path this feature takes must not depend on
        what happened to be in the last frame. Dropping a model into models/ takes effect on
        restart, as the README says.
        """
        if self._classes is _UNREAD:
            found = discover_custom_models().get("ppe")
            self._classes = list(found[1]) if found else None
        return self._classes

    def labels_absence(self) -> bool:
        """Does the installed model label the absence of PPE itself (NO-Hardhat, bare head)?

        This is the question that decides what silence means - see the module docstring.
        """
        for name in self.installed_classes() or ():
            found = ppe_item(name)
            if found is not None and not found[1]:
                return True
        return False

    @staticmethod
    def required(rules) -> List[str]:
        """What a worker on this camera must be wearing, normalised to this file's item names,
        so a site may write "Hardhat", "hard hat" or "helmet" and mean the same thing."""
        items: List[str] = []
        for raw in (getattr(rules, "ppe_required", None) or DEFAULT_REQUIRED):
            found = ppe_item(str(raw))
            item = found[0] if found else str(raw).strip().lower()
            if item in ITEM_NAMES and item not in items:
                items.append(item)
        return items

    # -- the rule ----------------------------------------------------------

    def check(self, ctx: RuleContext) -> List[Finding]:
        self._forget_old(ctx.now)
        boxes = ctx.of_category("ppe")
        if boxes or self.installed_classes():
            return self._from_model(ctx, boxes)
        if ctx.frame is None:
            return []
        return self._from_colour(ctx)

    def _from_model(self, ctx: RuleContext, boxes: Sequence) -> List[Finding]:
        required = self.required(ctx.rules)
        explicit = self.labels_absence() or any(
            (ppe_item(b.class_name) or (None, True))[1] is False for b in boxes)
        verdicts, orphans = assign(ctx.people, boxes)
        asked = getattr(ctx.rules, "ppe_confirm_rounds", None)
        found: List[Finding] = []

        for person in ctx.people:
            seen = verdicts.get(person.track_id, {})
            labelled, inferred = [], []
            for item in required:
                state = seen.get(item)
                if state is not None and state[0]:
                    continue                       # the model saw it being worn
                if state is not None:
                    labelled.append(item)          # the model said it is missing
                elif not explicit and self._judgeable(person, item, ctx):
                    inferred.append(item)          # positive-only model: absence is the signal
            missing = [i for i in required if i in labelled or i in inferred]
            person.ppe = self._label(seen, missing, required)
            if not missing:
                self._clear(person.track_id)
                continue
            # A labelled absence is the model's own verdict and is trusted at once; an
            # inferred one is weaker evidence and has to persist first.
            confirm = int(asked or 1) if labelled else max(int(asked or 1), CONFIRM_ROUNDS)
            evidence = {i: seen[i][1] for i in labelled if seen.get(i) and seen[i][1]}
            found += self._score(person, missing, ctx, confirm,
                                 f"Person #{person.track_id} has no ", evidence)

        if not ctx.people:
            # Person detection can be switched off on a camera that only cares about PPE, and
            # then a bare head is all there is to go on. It still deserves an alert.
            for box, item, worn in orphans:
                if worn or item not in required:
                    continue
                found += self._score(box, [item], ctx, int(asked or 1), "PPE missing: ",
                                     {item: box.class_name}, bare=True)
        return found

    def _from_colour(self, ctx: RuleContext) -> List[Finding]:
        faces = ctx.of_category("face")
        required = self.required(ctx.rules)
        asked = getattr(ctx.rules, "ppe_confirm_rounds", None)
        confirm = max(1, int(asked or CONFIRM_ROUNDS))
        found: List[Finding] = []
        for person in ctx.people:
            verdict = check_person(ctx.frame, person.bbox, face_for(person, faces))
            person.ppe = verdict.label()
            missing = [item for item in required
                       if item in ("vest", "helmet") and getattr(verdict, item) is False]
            if not missing:
                self._clear(person.track_id)
                continue
            found += self._score(person, missing, ctx, confirm,
                                 f"Person #{person.track_id} has no ", {},
                                 extra=verdict.as_dict())
        return found

    # -- shared bookkeeping ------------------------------------------------

    def _judgeable(self, person, item: str, ctx: RuleContext) -> bool:
        """May the rule infer "not wearing it" from the absence of a box?

        Only for a worker it can actually see: tall enough in frame for a hard hat to be more
        than a few pixels, and not clipped by the edge where the item would be. Accusing a
        figure forty pixels tall of having no helmet, or somebody whose head is above the top
        of the frame, would make every alert in the log worth ignoring.
        """
        x1, y1, x2, y2 = person.bbox
        if (y2 - y1) < MIN_JUDGE_HEIGHT:
            return False
        low, high = ITEM_REGION.get(item, (0.0, 1.0))
        if low <= 0.01 and y1 <= EDGE_SLACK:
            return False                                  # the head is out of frame
        if high >= 0.99 and y2 >= ctx.height - EDGE_SLACK:
            return False                                  # the feet are out of frame
        return x1 > EDGE_SLACK and x2 < ctx.width - EDGE_SLACK

    def _score(self, track, missing: List[str], ctx: RuleContext, confirm: int, lead: str,
               evidence: Dict[str, str], extra: Optional[Dict] = None,
               bare: bool = False) -> List[Finding]:
        """Hold a violation for `confirm` rounds, raise it once a minute, escalate a repeat.

        The cooldown is applied here rather than left to the AlertManager because the count of
        how many times this worker has been caught has to be the count of alerts that were
        actually raised - otherwise "third violation" means "third frame", which is not worth
        printing.
        """
        tid = track.track_id
        strikes = self._strikes.get(tid, 0) + 1
        self._strikes[tid] = strikes
        if strikes < max(1, confirm):
            return []
        gap = PPE_COOLDOWN
        last = self._alerted.get(tid)
        if last is not None and ctx.now - last < gap:
            return []
        self._alerted[tid] = ctx.now
        count = self._violations.get(tid, 0) + 1
        self._violations[tid] = count
        limit = max(1, int(getattr(ctx.rules, "ppe_repeat_limit", REPEAT_LIMIT) or REPEAT_LIMIT))
        repeat = count >= limit

        if bare:
            # no person box to hang it on: name the class the model emitted, which is all we
            # honestly know - "PPE missing: NO-Hardhat (#9)"
            seen_as = evidence.get(missing[0]) or ITEM_LABELS.get(missing[0], missing[0])
            message = f"{lead}{seen_as} (#{tid})"
        else:
            parts = []
            for item in missing:
                label = ITEM_LABELS.get(item, item)
                source = evidence.get(item)
                parts.append(f"{label} ({source})" if source else label)
            message = lead + " and no ".join(parts)
        if repeat:
            message += f" - {ordinal(count)} violation"
        return [Finding(
            type="ppe",
            severity="critical" if repeat else "high",
            message=message,
            track=track,
            cooldown=0.0,              # already applied above, so the engine must not re-apply
            extra={"missing": list(missing), "violations": count, "repeat": repeat,
                   **(extra or {})},
        )]

    def _label(self, seen: Dict[str, Tuple[bool, str]], missing: List[str],
               required: List[str]) -> str:
        """Short text for the box on the video: 'helmet+vest', 'no helmet', ''."""
        if missing:
            return "no " + "+".join(missing)
        worn = [i for i in required if seen.get(i) and seen[i][0]]
        if worn:
            return "+".join(worn)
        other = [i for i, (on, _) in seen.items() if on]
        return "+".join(other)

    def _clear(self, track_id: int) -> None:
        self._strikes.pop(track_id, None)

    def _forget_old(self, now: float) -> None:
        """Drop violation history by age, not by whether the track is still alive."""
        stale = [tid for tid, when in self._alerted.items() if now - when > MEMORY_SECONDS]
        for tid in stale:
            self._alerted.pop(tid, None)
            self._violations.pop(tid, None)

    def prune(self, alive: Set[int]) -> None:
        # Only the consecutive-rounds counter follows the track: a run of bad rounds is over
        # once the worker is out of view. The cooldown and the violation count deliberately
        # survive - see MEMORY_SECONDS.
        self._strikes = {k: v for k, v in self._strikes.items() if k in alive}

    def reset(self) -> None:
        self._strikes.clear()
        self._alerted.clear()
        self._violations.clear()
