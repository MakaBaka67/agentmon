"""Compare what a run came to, without anything that depends on the clock, the drawing or the order of the file."""

from __future__ import annotations

RUN = ("status", "started", "ended", "segments")
STEP = ("agent", "status", "outcome", "uncertain", "started", "ended")
AGENT = ("status", "parent", "spawned_by", "tokens", "usage_state", "models")
CLOCK = ("elapsed", "cache_hit")  # not counts


def _keep(item: dict, keys: tuple[str, ...]) -> dict:
    return {key: item[key] for key in keys if key in item}  # later milestones add some of the keys


def state_of(snap: dict) -> dict:
    return {
        "run": _keep(snap["run"], RUN),
        "steps": {s["id"]: {**_keep(s, STEP), "duration": s["duration"] if s["ended"] is not None else None}
                  for s in snap["steps"]},
        "agents": {a["id"]: _keep(a, AGENT) for a in snap["agents"]},
        "metrics": {key: value for key, value in snap["metrics"].items() if key not in CLOCK},
        "capture": snap.get("capture"),
    }
