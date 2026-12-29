"""The agentmon event schema (v1).

One JSON object per line. Every event carries ``v``, ``ts``, ``run`` and ``type``;
the remaining fields depend on the type. See docs/EVENTS.md for the full spec.
"""

from __future__ import annotations

import datetime as _dt
import json
import math
import sys
import time
from typing import Any

SCHEMA_VERSION = 1

TYPES = frozenset(
    {
        "run_start",
        "run_end",
        "agent_start",
        "agent_end",
        "step_start",
        "step_end",
        "message",
        "thinking",
        "usage",
        "note",
    }
)

REQUIRED: dict[str, tuple[str, ...]] = {
    "agent_start": ("agent",),
    "agent_end": ("agent",),
    "step_start": ("step", "agent"),
    "step_end": ("step",),
    "message": ("agent", "text"),
    "thinking": ("agent", "text"),
    "usage": ("agent",),
    "note": ("text",),
}

STEP_STATUSES = frozenset({"queued", "running", "done", "error"})

TEXT_FIELDS = frozenset(
    "run agent step parent spawned_by to title name model effort kind tool summary text source cwd level key "
    "response provider".split()
)
CHOICES = {
    "outcome": frozenset({"success", "failed", "unknown"}),
    "origin": frozenset({"transcript", "hook", "launcher"}),
}
FLAGS = frozenset({"resume", "incomplete"})
MAX_COUNT = 2**53  # above this, JavaScript no longer keeps whole numbers exact
MAX_TS = 253402300799  # the last second of the year 9999


class EventError(ValueError):
    """Raised when an event does not match the schema. ``code`` is a short stable reason (see REASONS)."""

    def __init__(self, message: str, code: str = "invalid") -> None:
        super().__init__(message)
        self.code = code


# Fixed texts for API clients: the exception message can echo the sender's own input, so it is not sent back.
REASONS = {
    "not_object": "an event must be a JSON object",
    "unknown_type": "unknown event type",
    "bad_run": "run must be a non-empty string",
    "missing_field": "a required field for this event type is missing",
    "bad_ts": "ts must be epoch seconds or an ISO-8601 string",
    "bad_status": "status is not valid for this event type",
    "bad_deps": "deps must be a list of step ids",
    "bad_field": "a known field has the wrong type or is out of range",
    "non_finite": "NaN and Infinity are not valid JSON numbers",
    "too_large": "an event may be at most 1 MB",
}


def _reject_constant(name: str) -> None:
    raise EventError(f"{name} is not a valid JSON number", "non_finite")


def loads(text: str | bytes) -> Any:
    """``json.loads`` that refuses the non-standard NaN / Infinity / -Infinity constants Python accepts."""
    return json.loads(text, parse_constant=_reject_constant)


def now_iso(t: float | None = None) -> str:
    when = _dt.datetime.fromtimestamp(time.time() if t is None else t, _dt.timezone.utc)
    return when.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def parse_ts(value: Any) -> float:
    """Accept epoch seconds (int/float) or an ISO-8601 string; return epoch seconds."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        try:
            seconds = float(value)
        except OverflowError as exc:
            raise EventError("bad ts: too large", "bad_ts") from exc
        if math.isnan(seconds):
            raise EventError("bad ts: nan", "non_finite")
        if math.isinf(seconds):  # also what a number such as 1e999 is read as
            raise EventError("bad ts: too large", "bad_ts")
        return seconds
    if isinstance(value, str):
        text = value.strip()
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        try:
            parsed = _dt.datetime.fromisoformat(text)
        except ValueError as exc:
            raise EventError(f"bad ts: {value!r}", "bad_ts") from exc
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=_dt.timezone.utc)
        return parsed.timestamp()
    raise EventError(f"bad ts: {value!r}", "bad_ts")


def _check(event: Any) -> None:
    if not isinstance(event, dict):
        raise EventError("event must be a JSON object", "not_object")
    etype = event.get("type")
    if not isinstance(etype, str) or etype not in TYPES:
        raise EventError(f"unknown event type: {etype!r}", "unknown_type")
    run = event.get("run")
    if not isinstance(run, str) or not run.strip():
        raise EventError("event.run must be a non-empty string", "bad_run")
    for name in REQUIRED.get(etype, ()):
        if event.get(name) in (None, ""):
            raise EventError(f"{etype} requires {name!r}", "missing_field")
    if "ts" in event:
        parse_ts(event["ts"])
    status = event.get("status")
    if etype in ("step_start", "step_end") and status is not None and (
            not isinstance(status, str) or status not in STEP_STATUSES):
        raise EventError(f"bad step status: {status!r}", "bad_status")
    deps = event.get("deps")
    if deps is not None and not (isinstance(deps, list) and all(isinstance(d, str) for d in deps)):
        raise EventError("deps must be a list of step ids", "bad_deps")


def _bad_field(name: str) -> EventError:
    return EventError(f"{name} has the wrong type or is out of range", "bad_field")


def _is_number(name: str, value: Any) -> bool:
    if isinstance(value, float) and math.isnan(value):
        raise EventError(f"{name} is NaN", "non_finite")
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _count(name: str, value: Any) -> int | None:
    if value is None:
        return None
    if not _is_number(name, value) or not 0 <= value <= MAX_COUNT or value != int(value):
        raise _bad_field(name)
    return int(value)


def _field(name: str, value: Any) -> Any:
    """The value to use for a field that is not None. The same object if nothing had to be corrected."""
    if name in TEXT_FIELDS:
        if isinstance(value, str):
            return value
        if _is_number(name, value):
            try:
                return json.dumps(value, allow_nan=False)
            except ValueError as exc:  # infinite, or more digits than Python converts
                raise _bad_field(name) from exc
    elif name in CHOICES:
        if isinstance(value, str) and value in CHOICES[name]:
            return value
    elif name in FLAGS:
        if isinstance(value, bool):
            return value
    elif name == "cost":
        if _is_number(name, value) and 0 <= value <= sys.float_info.max:
            return value
    elif name == "tokens" or name == "context":
        if isinstance(value, dict):
            counts = {k: _count(name, v) for k, v in value.items() if name == "tokens" or k in ("used", "max")}
            corrected = any(isinstance(value[k], float) for k in counts)
            return {**value, **counts} if corrected else value
    elif name == "status":
        if isinstance(value, str):
            return value
        raise EventError("status must be a string", "bad_status")
    else:
        return value
    raise _bad_field(name)


def validate(event: Any) -> dict:
    """Check an event and every known field. Returns the event itself, or a corrected copy."""
    _check(event)
    if "ts" in event and not 0 <= parse_ts(event["ts"]) <= MAX_TS:
        raise EventError("ts is outside the years 1970 to 9999", "bad_ts")
    corrected = {}
    for name, value in event.items():
        if value is not None:
            new = _field(name, value)
            if new is not value:
                corrected[name] = new
    return {**event, **corrected} if corrected else event


def make(etype: str, run: str, ts: float | None = None, **fields: Any) -> dict:
    """Build an event. ``None`` fields are dropped. Only ``validate`` checks the type of every field."""
    event = {"v": SCHEMA_VERSION, "ts": now_iso(ts), "run": run, "type": etype}
    event.update({k: v for k, v in fields.items() if v is not None})
    _check(event)
    return event


def parse_line(line: str) -> dict | None:
    """Parse one JSONL line; return None for blank or invalid lines."""
    line = line.strip()
    if not line:
        return None
    try:
        event = loads(line)
        if "\\u" in line or not line.isascii():  # only such a line can hold half a character, which no screen can send
            text = json.dumps(event, ensure_ascii=False)
            try:
                text.encode("utf-8")
            except UnicodeEncodeError:
                event = json.loads(text.encode("utf-8", errors="replace"))
        return validate(event)
    except (ValueError, RecursionError):  # EventError is a ValueError
        return None
