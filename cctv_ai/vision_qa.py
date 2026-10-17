"""Ask a question about a picture in plain English, using Gemini and Grok.

Why this exists: the YOLO model knows 80 nouns and nothing else. It can tell you there are
four people and one car; it cannot tell you *which* person is wearing a red shirt, who is
sitting on the car, or whether anybody is holding a phone. Those are attribute questions, and
a vision-language model answers them.

    "how many people are wearing a red shirt?"
    "is anyone sitting on the red car?"
    "is the man near the gate carrying a bag?"

Both providers are asked the same question at the same time and their answers are shown side
by side. When they agree the answer is worth trusting; when they disagree that is the useful
signal, and you look at the picture yourself. The local detector's boxes are sent along as
context, so the model has a counted list of objects to reconcile its answer with instead of
guessing from scratch.

**The image leaves this machine.** It is uploaded to Google and to xAI. Do not point this at a
camera whose footage may not be sent to a third party.

Setup - put the keys in a .env file next to run_api.py (it is already gitignored):

    GEMINI_API_KEY=...
    XAI_API_KEY=...
    # optional, if a model name changes or you want a bigger one
    GEMINI_MODEL=gemini-2.5-flash
    GROK_MODEL=grok-4

Nothing else in the project imports this file, so with no keys the rest works exactly as before.
"""
from __future__ import annotations

import asyncio
import base64
import json
import os
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import httpx

ENV_FILE = Path(__file__).resolve().parent.parent / ".env"
TIMEOUT = 45.0
PROVIDERS = ("gemini", "grok")

ANSWER_FORMAT = (
    'Reply with JSON only, no markdown fence:\n'
    '{"answer": "one or two sentences in plain English",'
    ' "count": <a whole number when the question asks how many, otherwise null>,'
    ' "evidence": ["short note per matching thing, e.g. \'man on the left, red t-shirt, seated on the bonnet\'"],'
    ' "confidence": <0.0 to 1.0>}'
)
SYSTEM_PROMPT = (
    "You are looking at a still frame from a security camera. Answer the question about what is "
    "actually visible. Count carefully and do not guess: if the picture is too blurry or the "
    "thing asked about is not there, say so and give a low confidence. Colours must be the "
    "colour of the clothing itself, not of the light on it."
)


def load_env(path: Path = ENV_FILE) -> None:
    """Read .env into os.environ without overwriting anything already set."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


load_env()


@dataclass
class VlmAnswer:
    provider: str
    model: str = ""
    answer: str = ""
    count: Optional[int] = None
    evidence: List[str] = field(default_factory=list)
    confidence: Optional[float] = None
    ms: float = 0.0
    error: Optional[str] = None

    @property
    def ok(self) -> bool:
        return self.error is None

    def as_dict(self) -> Dict[str, Any]:
        return {**asdict(self), "ok": self.ok}


def _parse_reply(text: str) -> Dict[str, Any]:
    """Pull the JSON object out of a model's reply, fenced or not."""
    cleaned = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.MULTILINE).strip()
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if not match:
            return {"answer": text.strip()[:500], "count": None, "evidence": [], "confidence": None}
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            return {"answer": text.strip()[:500], "count": None, "evidence": [], "confidence": None}
    if not isinstance(data, dict):
        return {"answer": str(data)[:500], "count": None, "evidence": [], "confidence": None}

    count = data.get("count")
    if isinstance(count, str):
        digits = re.search(r"-?\d+", count)
        count = int(digits.group(0)) if digits else None
    elif isinstance(count, float):
        count = int(count)
    elif not isinstance(count, int):
        count = None

    evidence = data.get("evidence") or []
    if isinstance(evidence, str):
        evidence = [evidence]

    confidence = data.get("confidence")
    try:
        confidence = max(0.0, min(1.0, float(confidence)))
    except (TypeError, ValueError):
        confidence = None

    return {
        "answer": str(data.get("answer", "")).strip(),
        "count": count,
        "evidence": [str(e) for e in evidence][:20],
        "confidence": confidence,
    }


def detection_context(detections: Optional[Sequence[dict]], limit: int = 40) -> str:
    """What the local object detector found, as a hint for the model.

    It is given as a hint, not as truth: the local model has no idea about colour or posture,
    and it misses things. But a counted list of boxes stops the language model inventing a
    fifth person, which is the usual failure mode when it is asked to count.
    """
    if not detections:
        return ""
    totals: Dict[str, int] = {}
    for det in detections:
        name = str(det.get("class_name", "?"))
        totals[name] = totals.get(name, 0) + 1
    summary = ", ".join(f"{n} x {name}" for name, n in sorted(totals.items(), key=lambda kv: -kv[1]))
    boxes = "; ".join(
        f"{d.get('class_name')} at {list(d.get('bbox', []))}"
        for d in list(detections)[:limit]
    )
    return (
        "\n\nA local object detector already ran on this image and found: " + summary +
        ".\nIts boxes (x1, y1, x2, y2 in pixels): " + boxes +
        "\nUse this as a hint for how many objects there are. It knows nothing about colour, "
        "clothing or posture, and it does miss things, so trust the picture over the list."
    )


def build_prompt(question: str, detections: Optional[Sequence[dict]] = None) -> str:
    return f"{SYSTEM_PROMPT}\n\nQuestion: {question.strip()}{detection_context(detections)}\n\n{ANSWER_FORMAT}"


# -- providers -------------------------------------------------------------

async def ask_gemini(client: httpx.AsyncClient, image: bytes, mime: str, prompt: str) -> VlmAnswer:
    model = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
    result = VlmAnswer(provider="gemini", model=model)
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        result.error = "GEMINI_API_KEY is not set (put it in .env next to run_api.py)"
        return result

    started = time.perf_counter()
    try:
        response = await client.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
            headers={"x-goog-api-key": key, "Content-Type": "application/json"},
            json={
                "contents": [{"parts": [
                    {"text": prompt},
                    {"inline_data": {"mime_type": mime, "data": base64.b64encode(image).decode()}},
                ]}],
                "generationConfig": {"temperature": 0.0, "response_mime_type": "application/json"},
            },
        )
        result.ms = (time.perf_counter() - started) * 1000
        if response.status_code != 200:
            result.error = f"HTTP {response.status_code}: {_short(response.text)}"
            return result
        body = response.json()
        parts = body.get("candidates", [{}])[0].get("content", {}).get("parts", [])
        text = "".join(p.get("text", "") for p in parts)
        if not text:
            result.error = f"empty reply: {_short(json.dumps(body))}"
            return result
        for field_name, value in _parse_reply(text).items():
            setattr(result, field_name, value)
    except Exception as exc:
        result.ms = (time.perf_counter() - started) * 1000
        result.error = f"{type(exc).__name__}: {exc}"
    return result


async def ask_grok(client: httpx.AsyncClient, image: bytes, mime: str, prompt: str) -> VlmAnswer:
    model = os.environ.get("GROK_MODEL", "grok-4")
    result = VlmAnswer(provider="grok", model=model)
    key = os.environ.get("XAI_API_KEY", "").strip()
    if not key:
        result.error = "XAI_API_KEY is not set (put it in .env next to run_api.py)"
        return result

    data_url = f"data:{mime};base64,{base64.b64encode(image).decode()}"
    started = time.perf_counter()
    try:
        response = await client.post(
            os.environ.get("XAI_BASE_URL", "https://api.x.ai/v1") + "/chat/completions",
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            json={
                "model": model,
                "temperature": 0.0,
                "response_format": {"type": "json_object"},
                "messages": [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": data_url, "detail": "high"}},
                    {"type": "text", "text": prompt},
                ]}],
            },
        )
        result.ms = (time.perf_counter() - started) * 1000
        if response.status_code != 200:
            result.error = f"HTTP {response.status_code}: {_short(response.text)}"
            return result
        body = response.json()
        text = body.get("choices", [{}])[0].get("message", {}).get("content", "")
        if not text:
            result.error = f"empty reply: {_short(json.dumps(body))}"
            return result
        for field_name, value in _parse_reply(text).items():
            setattr(result, field_name, value)
    except Exception as exc:
        result.ms = (time.perf_counter() - started) * 1000
        result.error = f"{type(exc).__name__}: {exc}"
    return result


ASKERS = {"gemini": ask_gemini, "grok": ask_grok}


def _short(text: str, limit: int = 220) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[:limit] + "..."


def available_providers() -> Dict[str, bool]:
    """Which providers have a key configured, for the web page to grey out the rest."""
    return {
        "gemini": bool(os.environ.get("GEMINI_API_KEY", "").strip()),
        "grok": bool(os.environ.get("XAI_API_KEY", "").strip()),
    }


# -- asking both at once ---------------------------------------------------

def agree(answers: Sequence[VlmAnswer]) -> Dict[str, Any]:
    """Do the providers tell the same story?

    Only counts are compared, because that is the part of an answer that is objectively right
    or wrong. Two models arriving at the same count independently is a real signal; matching
    prose is not.
    """
    good = [a for a in answers if a.ok]
    counts = [a.count for a in good if a.count is not None]
    if not good:
        return {"status": "failed", "count": None,
                "note": "no provider answered; check the keys and the model names"}
    if len(good) < 2:
        only = good[0]
        return {"status": "single", "count": only.count,
                "note": f"only {only.provider} answered, so there is nothing to cross-check"}
    if not counts:
        return {"status": "no_count", "count": None,
                "note": "not a counting question; compare the two answers yourself"}
    if len(set(counts)) == 1:
        return {"status": "agreed", "count": counts[0],
                "note": f"both models say {counts[0]}"}
    return {"status": "disagreed", "count": None,
            "note": "the models disagree (" +
                    ", ".join(f"{a.provider} {a.count}" for a in good if a.count is not None) +
                    ") - look at the picture yourself"}


async def ask_image(
    image: bytes,
    question: str,
    detections: Optional[Sequence[dict]] = None,
    providers: Sequence[str] = PROVIDERS,
    mime: str = "image/jpeg",
    timeout: float = TIMEOUT,
) -> Dict[str, Any]:
    """Ask every requested provider the same question at the same time."""
    wanted = [p for p in providers if p in ASKERS] or list(PROVIDERS)
    prompt = build_prompt(question, detections)
    started = time.perf_counter()
    async with httpx.AsyncClient(timeout=timeout) as client:
        answers = await asyncio.gather(*(ASKERS[p](client, image, mime, prompt) for p in wanted))
    return {
        "question": question,
        "providers": [a.as_dict() for a in answers],
        "consensus": agree(answers),
        "grounded_on": len(detections or []),
        "ms": round((time.perf_counter() - started) * 1000, 1),
    }
