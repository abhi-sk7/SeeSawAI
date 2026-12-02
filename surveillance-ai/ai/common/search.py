"""Searching what the cameras saw, in plain English — without letting a model invent the answer.

    "how many people are wearing a red shirt?"
    "how many cars right now?"
    "show bags left on camera 3"
    "red shirt wale kitne log hain?"

The rule that makes this trustworthy: **the number is always counted, never generated.** A
language model (or the parser below) may decide *what* to count; it never decides *how many*.
The count comes from the tracks and the database, so every answer can be pointed at on screen.

    query text
      -> parse()            -> StructuredQuery   (entity, filters, time range, operation)
      -> validate against the known schema       (unknown field = refused, not guessed)
      -> run over tracks / rows                  (real data)
      -> Answer with count + the exact items that produced it

`parse()` here is a deterministic parser: no API key, no network, instant. It handles the
counting questions, which are most of them. A hosted model can be slotted in for the rest by
implementing the same `Parser` interface — it still only produces a StructuredQuery, which is
still validated before anything runs.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Callable, Dict, List, Optional, Sequence

# ---------------------------------------------------------------- vocabulary

COUNT_WORDS = ("how many", "how much", "count", "number of", "kitne", "kitna", "kitni", "kitney")
LIST_WORDS = ("show", "list", "find", "which", "dikhao", "batao")

ENTITY_WORDS: Dict[str, str] = {
    "person": "person", "people": "person", "persons": "person", "man": "person", "men": "person",
    "woman": "person", "women": "person", "worker": "person", "workers": "person",
    "human": "person", "humans": "person", "pedestrian": "person", "guy": "person",
    "log": "person", "aadmi": "person", "banda": "person",
    "car": "car", "cars": "car", "gaadi": "car", "gadi": "car",
    "truck": "truck", "trucks": "truck", "lorry": "truck",
    "bus": "bus", "buses": "bus",
    "bike": "motorcycle", "bikes": "motorcycle", "motorcycle": "motorcycle",
    "motorbike": "motorcycle", "scooter": "motorcycle",
    "bicycle": "bicycle", "cycle": "bicycle",
    "vehicle": "vehicle", "vehicles": "vehicle",
    "bag": "bag", "bags": "bag", "backpack": "bag", "suitcase": "bag", "luggage": "bag",
    "face": "face", "faces": "face",
    "fire": "fire", "aag": "fire",
    "smoke": "smoke", "dhuan": "smoke",
    "helmet": "helmet", "helmets": "helmet",
    "vest": "safety-vest", "jacket": "safety-vest",
}

COLOUR_WORDS = ("red", "orange", "yellow", "green", "blue", "purple", "pink",
                "white", "grey", "gray", "black", "brown")
COLOUR_ALIASES = {"gray": "grey", "laal": "red", "lal": "red", "neela": "blue",
                  "hara": "green", "kala": "black", "safed": "white", "peela": "yellow"}

CLOTHING_WORDS = ("shirt", "t-shirt", "tshirt", "top", "jacket", "kurta", "clothes", "kapde")
STATE_WORDS = {"running": "running", "walking": "walking", "standing": "standing",
               "fallen": "fallen", "fell": "fallen", "sitting": "sitting",
               "loitering": "loitering", "bhaag": "running"}

# every field a query may filter on. Anything outside this is refused rather than guessed,
# which is what stops a parsed query reaching data it was never meant to touch.
SCHEMA = {
    "entity": str, "colour": str, "state": str, "camera": str, "zone": str,
    "min_confidence": float, "ppe": str, "track_id": int,
}


@dataclass
class TimeRange:
    kind: str = "now"                       # now, today, yesterday, range, last_days
    start: Optional[datetime] = None
    end: Optional[datetime] = None
    label: str = "right now"

    def contains(self, moment: datetime) -> bool:
        if self.kind == "now":
            return True
        if self.start and moment < self.start:
            return False
        if self.end and moment > self.end:
            return False
        return True


@dataclass
class StructuredQuery:
    """What the user asked, as something a database can run."""

    operation: str = "count"                # count or list
    entity: str = "person"
    filters: Dict[str, Any] = field(default_factory=dict)
    time_range: TimeRange = field(default_factory=TimeRange)
    text: str = ""

    def as_dict(self) -> Dict[str, Any]:
        return {"operation": self.operation, "entity": self.entity, "filters": self.filters,
                "time_range": {"kind": self.time_range.kind, "label": self.time_range.label},
                "text": self.text}

    def describe(self) -> str:
        bits = [f"{self.operation} {self.entity}"]
        for key, value in self.filters.items():
            bits.append(f"{key}={value}")
        bits.append(self.time_range.label)
        return " · ".join(bits)


class QueryError(ValueError):
    """The question could not be turned into something safe to run."""


def validate(query: StructuredQuery) -> StructuredQuery:
    """Refuse anything that is not in the schema, rather than letting it through.

    This is the gate: whether the StructuredQuery came from this file's parser or from a
    language model, it passes through here before it touches any data.
    """
    for key, value in query.filters.items():
        if key not in SCHEMA:
            raise QueryError(f"unknown filter '{key}'. Allowed: {', '.join(sorted(SCHEMA))}")
        expected = SCHEMA[key]
        if not isinstance(value, expected):
            try:
                query.filters[key] = expected(value)
            except (TypeError, ValueError):
                raise QueryError(f"filter '{key}' must be a {expected.__name__}")
    if query.operation not in ("count", "list"):
        raise QueryError(f"unknown operation '{query.operation}'")
    return query


# ---------------------------------------------------------------- parsing

def _normalise_colour(word: str) -> Optional[str]:
    word = COLOUR_ALIASES.get(word.lower(), word.lower())
    return word if word in COLOUR_WORDS else None


def parse_time(text: str, now: Optional[datetime] = None) -> TimeRange:
    """Understands now / today / yesterday / at 5 pm / between 2 and 4 / last 7 days.

    Everything is computed from `now`, which the caller passes in the *camera's* timezone.
    Doing this on the server's clock is the classic way to make "today" mean the wrong day for
    half your sites.
    """
    now = now or datetime.now()
    low = text.lower()
    midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)

    between = re.search(r"between\s+(\d{1,2})\s*(am|pm)?\s*(?:and|to|-)\s*(\d{1,2})\s*(am|pm)?", low)
    if between:
        start_h = _hour24(int(between.group(1)), between.group(2) or between.group(4))
        end_h = _hour24(int(between.group(3)), between.group(4) or between.group(2))
        return TimeRange("range", midnight.replace(hour=start_h), midnight.replace(hour=end_h),
                         f"between {start_h}:00 and {end_h}:00")

    at = re.search(r"\bat\s+(\d{1,2})\s*(am|pm)\b", low)
    if at:
        hour = _hour24(int(at.group(1)), at.group(2))
        return TimeRange("range", midnight.replace(hour=hour),
                         midnight.replace(hour=hour) + timedelta(hours=1), f"at {hour}:00")

    days = re.search(r"last\s+(\d+)\s+day", low)
    if days:
        n = int(days.group(1))
        return TimeRange("last_days", now - timedelta(days=n), now, f"last {n} days")

    if "yesterday" in low or "kal" in low:
        start = midnight - timedelta(days=1)
        return TimeRange("yesterday", start, midnight, "yesterday")
    if "today" in low or "aaj" in low:
        return TimeRange("today", midnight, now, "today")
    if "this week" in low:
        return TimeRange("range", midnight - timedelta(days=now.weekday()), now, "this week")
    return TimeRange("now", None, None, "right now")


def _hour24(hour: int, suffix: Optional[str]) -> int:
    if suffix == "pm" and hour < 12:
        return hour + 12
    if suffix == "am" and hour == 12:
        return 0
    return hour


def parse(text: str, now: Optional[datetime] = None) -> StructuredQuery:
    """Plain English (or Hinglish) to a StructuredQuery. Raises QueryError when it cannot."""
    raw = text.strip()
    low = " " + re.sub(r"[^a-z0-9\s:-]", " ", raw.lower()) + " "
    words = low.split()

    if any(w in low for w in COUNT_WORDS):
        operation = "count"
    elif any(w in low for w in LIST_WORDS):
        operation = "list"
    else:
        operation = "count"

    entity = next((ENTITY_WORDS[w] for w in words if w in ENTITY_WORDS), None)
    filters: Dict[str, Any] = {}

    colour = next((c for c in (_normalise_colour(w) for w in words) if c), None)
    wearing = any(w in low for w in CLOTHING_WORDS) or " wearing " in low or " pehn" in low
    if colour:
        filters["colour"] = colour
        if entity is None and wearing:
            entity = "person"

    state = next((STATE_WORDS[w] for w in words if w in STATE_WORDS), None)
    if state:
        filters["state"] = state
        entity = entity or "person"

    if "helmet" in low and ("no" in words or "without" in low or "bina" in low):
        filters["ppe"] = "no-helmet"
        entity = entity or "person"

    camera = re.search(r"\b(?:camera|cam)\s*[-_]?\s*(\w+)", low)
    if camera:
        filters["camera"] = camera.group(1)

    track = re.search(r"\b(?:id|track)\s*#?\s*(\d+)", low)
    if track:
        filters["track_id"] = int(track.group(1))

    if entity is None:
        raise QueryError(
            "could not tell what to look for. Name a thing, for example: "
            "'how many people in red shirts', 'how many cars today', 'show bags on camera 3'")

    return validate(StructuredQuery(operation, entity, filters, parse_time(raw, now), raw))


# ---------------------------------------------------------------- running it

@dataclass
class Answer:
    """The result, with the evidence that produced it."""

    question: str
    query: StructuredQuery
    count: int
    items: List[Dict[str, Any]] = field(default_factory=list)
    by_camera: Dict[str, int] = field(default_factory=dict)
    answer: str = ""
    note: str = ""

    def as_dict(self) -> Dict[str, Any]:
        return {"question": self.question, "query": self.query.as_dict(), "count": self.count,
                "answer": self.answer, "by_camera": self.by_camera, "items": self.items,
                "note": self.note}


VEHICLE_LABELS = {"car", "truck", "bus", "motorcycle", "bicycle"}
BAG_LABELS = {"bag", "backpack", "handbag", "suitcase"}


def _matches_entity(label: str, entity: str) -> bool:
    if entity == "vehicle":
        return label in VEHICLE_LABELS
    if entity == "bag":
        return label in BAG_LABELS
    return label == entity


def _same_camera(got, want) -> bool:
    """'camera 1', 'cam-001' and 'CAM-001' are the same camera.

    People type the short form; the system stores the padded one. Comparing the digits
    numerically is the only thing that makes both work.
    """
    got, want = str(got or "").strip().lower(), str(want or "").strip().lower()
    if got == want:
        return True
    got_digits = "".join(c for c in got if c.isdigit())
    want_digits = "".join(c for c in want if c.isdigit())
    if got_digits and want_digits:
        return int(got_digits) == int(want_digits)
    return got.replace("-", "").replace("_", "") == want.replace("-", "").replace("_", "")


def _matches_filters(item: Dict[str, Any], filters: Dict[str, Any]) -> bool:
    attrs = item.get("attrs") or {}
    for key, want in filters.items():
        if key == "colour":
            got = attrs.get("colour")
            got = got.get("name") if isinstance(got, dict) else got
            if got != want:
                return False
        elif key == "state":
            if attrs.get("state") != want and attrs.get("activity") != want:
                return False
        elif key == "ppe":
            if want not in (attrs.get("ppe") or []):
                return False
        elif key == "camera":
            if not _same_camera(item.get("camera"), want):
                return False
        elif key == "track_id":
            if item.get("track_id") != want:
                return False
        elif key == "min_confidence":
            if float(item.get("confidence", 0)) < float(want):
                return False
    return True


def run(query: StructuredQuery, items: Sequence[Dict[str, Any]]) -> Answer:
    """Count the matching items. `items` are track dicts (live) or database rows (historical).

    Both look the same here on purpose: "right now" reads the trackers, "today" reads the
    database, and the counting logic does not change between them.
    """
    matched = [item for item in items
               if _matches_entity(str(item.get("label", "")), query.entity)
               and _matches_filters(item, query.filters)]

    by_camera: Dict[str, int] = {}
    for item in matched:
        camera = str(item.get("camera", "unknown"))
        by_camera[camera] = by_camera.get(camera, 0) + 1

    pool = sum(1 for item in items if _matches_entity(str(item.get("label", "")), query.entity))
    bits = [f"{len(matched)}"]
    if query.filters.get("colour"):
        bits.append(query.filters["colour"])
    bits.append(query.entity + ("s" if len(matched) != 1 and not query.entity.endswith("s") else ""))
    if query.filters.get("state"):
        bits.append(query.filters["state"])
    sentence = " ".join(bits) + f" {query.time_range.label}."
    if pool and len(matched) < pool:
        sentence += f" ({pool} {query.entity}s seen in total.)"
    elif not pool:
        sentence = f"No {query.entity}s were detected {query.time_range.label}."

    return Answer(
        question=query.text,
        query=query,
        count=len(matched),
        items=[dict(item) for item in matched[:100]],
        by_camera=by_camera,
        answer=sentence,
        note=("counted from what the detectors actually found; "
              "it cannot see anything the models missed"),
    )


def ask(text: str, items: Sequence[Dict[str, Any]], now: Optional[datetime] = None) -> Answer:
    """Parse and run in one call. Raises QueryError for a question it cannot handle safely."""
    return run(parse(text, now), items)
