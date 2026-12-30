"""Reduce an event stream into the state of one run.

``Run.apply(event)`` is the only way state changes. Both UIs read ``Run.snapshot()``
(plain JSON-able dicts) so the web and terminal front ends always agree.

The reducer is deliberately forgiving: hooks can fire asynchronously, so a
``step_end`` may arrive before its ``step_start``, and producers may omit
optional fields. Nothing here raises on odd-but-valid input.

Steps are not changed event by event. Every start and end is kept, and the steps,
their messages and the errors are worked out from all of them when they are read.
So is who started an agent. The states of runs and agents rely on events that come by
their time, as ``RunWatcher`` applies them.
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from typing import Any

from .events import parse_ts

PALETTE = ["#B49CFF", "#6EA8FE", "#F08BCB", "#5FD4C4", "#C9D36A", "#F5A86E", "#8FD3FF", "#E58B8B"]
USER = "user"
TOOLS = "tools"
NOT_ACTIVITY = frozenset({"run_end", "response", "usage", "note"})  # session-end hooks write these after the end
NO_END = "no end recorded"
STALE_AFTER = 600.0  # seconds without events before an open run is treated as stale
LOG_LIMIT = 500
TEXT_LIMIT = 4000


def _clip(value: Any, limit: int = TEXT_LIMIT) -> str | None:
    if value is None:
        return None
    try:
        text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, indent=2, default=str)
    except RecursionError:  # reading a line allows deeper nesting than writing it with indentation
        return "(nested too deeply to show)"
    return text if len(text) <= limit else text[: limit - 1] + "…"


@dataclass
class Agent:
    id: str
    name: str
    color: str
    model: str | None = None
    parent: str | None = None
    spawned_by: str | None = None
    kind: str | None = None
    status: str = "running"
    started: float | None = None
    ended: float | None = None
    tokens: dict = field(default_factory=dict)
    has_usage: bool = False
    context: dict | None = None
    cost: float | None = None
    last_thought: str | None = None
    note: str | None = None
    parents: set[str] = field(default_factory=set)  # as stated. ``parent`` and ``spawned_by`` are worked out from
    calls: set[str] = field(default_factory=set)    # these two and the known calls
    last_start: float | None = None  # of its own start events
    returned: Message | None = None  # what its end said
    said: set[tuple[str, str | None]] = field(default_factory=set)  # status and summary of each end at that time
    seen: tuple[float, bool] = (0.0, False)  # when it last did something, and whether that was a resume


@dataclass
class Step:
    id: str
    agent: str
    title: str
    seq: int
    tool: str | None = None
    input: Any = None
    deps: list[str] = field(default_factory=list)
    status: str = "running"
    started: float | None = None
    ended: float | None = None
    summary: str | None = None
    output: Any = None
    tokens: dict = field(default_factory=dict)
    explicit_deps: bool = False
    outcome: str | None = None
    key: str | None = None  # the same on both ends of a call whose end cannot name its start
    opened: float = 0.0  # its latest real start, or when it was first queued
    uncertain: bool = False  # several identical calls were open, so the end can belong to another one


@dataclass
class Message:
    ts: float
    src: str
    dst: str
    label: str
    kind: str  # call | return | spawn | message | error
    step: str | None = None


def is_resume(ev: dict) -> bool:
    """Whether a start of a run or agent continues it. Older hooks say so only in ``source``."""
    said = ev.get("resume")
    return ev["type"] in ("run_start", "agent_start") and (
        said is True or said is None and str(ev.get("source")).endswith(":resume"))


def match_calls(calls: list[tuple[float, int, str]],
                resumes: Iterable[tuple[float, bool]] = ()) -> tuple[dict[str, str | None], set[str]]:
    """Pair the calls of one agent and key. A call is (time, kind, step id), kind 0 start, 1 end with the same id
    as its start, 2 end with an id of its own. ``resumes``: when a new segment began, which ends no earlier
    start, and whether it comes after everything else of that time.
    Returns {end id: start id or None} and the uncertain step ids."""
    closed = {sid for _, kind, sid in calls if kind == 1}  # a call with an end of its own needs no other
    open_: dict[str, None] = {}  # in the order of their starts
    pairs: dict[str, str | None] = {}
    uncertain: set[str] = set()
    for _, kind, sid in sorted({*calls, *((ts, 3 if last else -1, "") for ts, last in resumes)}):
        if kind == 0 and sid not in closed:  # a repeat is not another call
            open_.setdefault(sid)
        elif kind == 2 and sid not in pairs:
            if len(open_) > 1:
                uncertain.update(open_, [sid])
            pairs[sid] = start = next(iter(open_), None)
            if start is not None:
                del open_[start]
                closed.add(start)
        elif kind in (-1, 3):
            open_.clear()
    return pairs, uncertain


Fact = tuple[float, int, dict]  # time, number of the event, event


def _by_time(facts: list[Fact]) -> list[Fact]:
    """At equal times by what they say, not by their place in the file."""
    if len({ts for ts, _, _ in facts}) == len(facts):  # what they say can be long
        return sorted(facts, key=lambda f: f[0])
    return sorted(facts, key=lambda f: (f[0], _words(f[2])))


def _words(ev: dict) -> list[str]:
    """Everything that an event says. Without recursion, because a value can be nested more deeply than ``repr`` allows."""
    words, todo = [], [dict(sorted(ev.items()))]
    while todo:
        value = todo.pop()
        if isinstance(value, (dict, list)):
            words.append(f"{type(value).__name__} {len(value)}")
            todo += [part for item in value.items() for part in item] if isinstance(value, dict) else value
        else:
            words.append(repr(value))
    return words


def _is_real(start: dict) -> bool:
    """Not a placeholder."""
    return (start.get("status") or "running") == "running"


def _result(ev: dict) -> tuple[str, str | None]:
    """Status and outcome that an end states. A failure is an error, unless its status says how it ended."""
    status, outcome = ev.get("status") or "done", ev.get("outcome")
    return "error" if outcome == "failed" and status in ("done", "running", "queued") else status, outcome


def _summary(ev: dict) -> str | None:
    """Hooks also write "ok" for a result that says nothing. That is no news of a call that did not succeed."""
    status, outcome = _result(ev)
    said = ev.get("summary") or None
    return None if said == "ok" and (status == "error" or outcome == "unknown") else said


def _describe(sid: str, starts: list[Fact], ends: list[Fact]) -> Step:
    """The step before its end is known. ``starts`` and ``ends`` are in the order of ``_by_time``."""
    step = Step(id=sid, agent="main", title="", seq=0)
    # What a later start says replaces what an earlier one said, but no placeholder replaces what a real start said.
    for ts, _, ev in sorted(starts, key=lambda f: f[2].get("status") != "queued"):
        step.agent = ev["agent"]
        step.title = ev.get("title") or step.title
        step.tool = ev.get("tool") or step.tool
        step.key = ev.get("key") or step.key
        if "input" in ev:
            step.input = ev["input"]
        if ev.get("deps") is not None:  # an empty list says that there are none
            step.deps = [d for d in ev["deps"] if d != sid]
            step.explicit_deps = True
        if step.started is None and _is_real(ev):
            step.started = ts
    if step.started is None and any(ev.get("status") == "queued" for _, _, ev in starts):
        step.status = "queued"
    real = [ts for ts, _, ev in starts if _is_real(ev)]
    step.opened = max(real) if real else min((ts for ts, _, _ in starts), default=0.0)
    if ends:
        end = ends[0][2]
        if not starts:
            step.agent, step.key = end.get("agent") or step.agent, end.get("key")
        step.title = step.title or end.get("title") or ""
        step.tool = step.tool or end.get("tool")
    step.title = step.title or step.tool or sid
    return step


def _finish(step: Step, ends: list[Fact]) -> None:
    """The first end counts, and a later one changes nothing."""
    step.ended, _, ev = ends[0]
    said = {_result(e) for ts, _, e in ends if ts == step.ended}
    if isinstance(ev.get("tokens"), dict):
        step.tokens = ev["tokens"]
    if len(said) > 1:
        step.status, step.outcome = "done", "unknown"
    else:
        (step.status, step.outcome), = said
        step.summary, step.output = _summary(ev), ev.get("output")


class Run:
    def __init__(self, run_id: str):
        self.id = run_id
        self.title: str | None = None
        self.cwd: str | None = None
        self.source: str | None = None
        self.status = "running"
        self.started: float | None = None
        self.ended: float | None = None
        self.last_ts: float = 0.0
        self.segments: list[dict] = [{"n": 1, "start": None, "end": None}]  # each resume starts a new one
        self._run_end: tuple | None = None  # what the end said
        self._resumed: float | None = None  # time of the last resume
        self._plain = False  # something other than a resume was seen
        self._after: set[float] = set()  # times of activity after an end
        self._agents: dict[str, Agent] = {}  # without those that only an end names
        self._orphans: dict[str, Agent] = {}  # those that only an ``agent_end`` names
        self._moves: list[tuple[int, str, Message]] = []  # spawns and returns, with number and agent. The parent is not known yet
        self._facts: dict[str, tuple[list[Fact], list[Fact]]] = {}  # starts and ends of each step id
        self._titles: dict[str, str] = {}  # by step id and by key, for the log
        self._said: list[tuple[int, Message]] = []  # messages that are not calls, with the number of their event
        self._note_errors = 0
        self._dirty = True  # what ``_settle`` works out is out of date
        self.log: list[dict] = []
        self.event_count = 0
        self.key: str | None = None  # which file it is. This and the next two are set by the watcher
        self.damaged = 0
        self.unconfirmed: int | None = 0  # None: cannot be known

    # ------------------------------------------------------------------ helpers
    def clock(self) -> float:
        """'Now' for this run: the end time if finished, else wall time (frozen once stale)."""
        if self.ended is not None and self.status != "running":
            return self.ended
        now = time.time()
        if self.started is not None and now - self.last_ts > STALE_AFTER:
            return self.last_ts
        return max(now, self.last_ts)

    @property
    def stale(self) -> bool:
        return self.status == "running" and self.started is not None and time.time() - self.last_ts > STALE_AFTER

    def agent(self, agent_id: str, ts: float | None = None) -> Agent:
        found = self._agents.get(agent_id)
        if found is None:
            found = self._agents[agent_id] = self._appear(agent_id, ts, len(self._agents))
        return found

    def _appear(self, agent_id: str, ts: float | None, number: int) -> Agent:
        """A new agent, joined with an end that was seen before it."""
        new = self._new_agent(agent_id, ts, number)
        orphan = self._orphans.get(agent_id)
        return replace(orphan, color=new.color, started=ts) if orphan else new

    @staticmethod
    def _new_agent(agent_id: str, ts: float | None, number: int) -> Agent:
        return Agent(id=agent_id, name=agent_id, color=PALETTE[number % len(PALETTE)], started=ts)

    def _say(self, message: Message) -> None:
        self._said.append((self.event_count, message))

    def _log(self, ts: float, etype: str, agent: str | None, text: str, level: str = "info") -> None:
        self.log.append({"ts": ts, "type": etype, "agent": agent, "text": text, "level": level})
        if len(self.log) > LOG_LIMIT:
            del self.log[: len(self.log) - LOG_LIMIT]

    # ------------------------------------------------------------------ reducer
    def apply(self, ev: dict) -> None:
        ts = parse_ts(ev["ts"]) if "ts" in ev else self.last_ts
        self.event_count += 1
        self.last_ts = max(self.last_ts, ts)
        if self.started is None or ts < self.started:
            self.started = ts
        self.segments[0]["start"] = self.started
        if ev["type"] != "agent_start" and not is_resume(ev):
            self._plain = True
        if self.ended is not None and ts > self.ended and ev["type"] not in NOT_ACTIVITY:
            self._after.add(ts)
        handler = getattr(self, "_on_" + ev["type"], None)
        if handler:
            handler(ev, ts)
        actor = self._agents.get(ev.get("agent"))
        if actor is not None and ev["type"] in ("agent_start", "message", "thinking"):  # ``_settle`` adds its steps
            actor.seen = max(actor.seen, (ts, is_resume(ev)))
        self._dirty = True  # afterwards, because a handler can read the steps

    def _on_run_start(self, ev: dict, ts: float) -> None:
        resume = is_resume(ev)
        self.title = ev.get("title") or self.title
        self.cwd = ev.get("cwd") or self.cwd
        self.source = (ev.get("source") or self.source) if resume else (self.source or ev.get("source"))
        if resume and ts != self._resumed:
            if self._plain or self.started < ts or self._resumed is not None:  # else the file begins with this resume
                self.segments.append({"n": len(self.segments) + 1, "start": ts, "end": None})
            self._resumed = ts
            self._after.discard(ts)
            self.status, self.ended = "running", None
        self._log(ts, "run_start", None, f"run started{': ' + self.title if self.title else ''}")

    def _on_run_end(self, ev: dict, ts: float) -> None:
        said, summary = _result(ev), ev.get("summary")
        status = "unknown" if said[1] == "unknown" else said[0]
        if self.ended is None:  # the first end counts
            self.status, self.ended, self._run_end = status, ts, said
            self.segments[-1]["end"] = ts
        elif ts == self.ended and said != self._run_end:
            self.status = "unknown"
        self._log(ts, "run_end", None, f"run {status}" + (f": {summary}" if summary else ""), "error" if status == "error" else "info")

    def _on_agent_start(self, ev: dict, ts: float) -> None:
        a = self.agent(ev["agent"], ts)
        a.name = ev.get("name") or a.name
        a.model = ev.get("model") or a.model
        a.kind = ev.get("kind") or a.kind
        a.started = a.started if a.started is not None else ts
        if is_resume(ev):
            if a.ended is None or ts >= a.ended:
                a.status, a.ended = "running", None
        elif a.ended is not None and a.last_start is not None and ts > max(a.ended, a.last_start):
            a.status, a.ended = "unknown", None  # it goes on, or it is a new one with the same name
        self._origin_of(a, ev, ts)
        if ts != a.last_start:
            self._moves.append((self.event_count, a.id, Message(ts, a.id, a.id, f"spawn {a.name}", "spawn")))
        a.last_start = ts
        self._log(ts, "agent_start", a.id, f"{a.name} started" + (f" ({a.model})" if a.model else ""))

    def _on_agent_end(self, ev: dict, ts: float) -> None:
        aid = ev["agent"]
        a = self._agents.get(aid) or self._orphans.get(aid)
        if a is None:
            a = self._orphans[aid] = self._new_agent(aid, None, 0)
        status, summary = ev.get("status") or "done", ev.get("summary")
        if a.ended is None:
            a.ended, a.said, a.returned = ts, set(), Message(ts, aid, aid, "", "return")
            self._moves.append((self.event_count, aid, a.returned))
        if ts == a.ended:  # the first end counts, with those of the same moment
            self._origin_of(a, ev, ts)
            a.said.add((status, summary or None))
            states, texts = {s for s, _ in a.said}, {t for _, t in a.said if t}
            a.status = status if len(states) == 1 else "unknown"
            a.returned.label = _clip(next(iter(texts)), 60) if len(states) == len(texts) == 1 else a.status
            a.returned.kind = "error" if a.status == "error" else "return"
        self._log(ts, "agent_end", aid, f"{a.name} {status}" + (f": {summary}" if summary else ""),
                  "error" if status == "error" else "info")

    def _origin_of(self, a: Agent, ev: dict, ts: float) -> None:
        """Keep what an event states about who started the agent."""
        if ev.get("parent") and ev["parent"] != a.id:
            a.parents.add(ev["parent"])
            self.agent(ev["parent"], ts)
        if ev.get("spawned_by"):
            a.calls.add(ev["spawned_by"])

    def _on_step_start(self, ev: dict, ts: float) -> None:
        sid, agent_id, tool, key = ev["step"], ev["agent"], ev.get("tool"), ev.get("key")
        self.agent(agent_id, ts)
        self._facts.setdefault(sid, ([], []))[0].append((ts, self.event_count, ev))
        title = self._titles[sid] = ev.get("title") or self._titles.get(sid) or tool or sid
        if key:
            self._titles[key] = title
        verb = "queued" if ev.get("status") == "queued" else "start"
        self._log(ts, "step_start", agent_id, f"{verb} {title}" + (f" [{tool}]" if tool else ""))

    def _on_step_end(self, ev: dict, ts: float) -> None:
        sid, summary, (status, outcome) = ev["step"], _summary(ev), _result(ev)
        failed = status == "error" and outcome != "unknown"
        starts, ends = self._facts.setdefault(sid, ([], []))
        ends.append((ts, self.event_count, ev))
        agent_id = starts[-1][2]["agent"] if starts else ev.get("agent") or "main"
        title = self._titles.get(sid) or self._titles.get(ev.get("key")) or ev.get("title") or ev.get("tool") or sid
        verb = "failed" if failed else "ended" if outcome == "unknown" else "done"
        self._log(ts, "step_end", agent_id, f"{verb} {title}" + (f": {summary}" if summary else ""),
                  "error" if failed else "info")

    def _on_message(self, ev: dict, ts: float) -> None:
        src = ev["agent"]
        dst = ev.get("to") or USER
        for who in (src, dst):
            if who not in (USER, TOOLS):
                self.agent(who, ts)
        kind = ev.get("kind") if ev.get("kind") in ("message", "error") else "message"
        self._say(Message(ts, src, dst, _clip(ev["text"], 60) or "", kind))
        self._log(ts, "message", src, f"→ {dst}: {ev['text']}", "error" if kind == "error" else "info")

    def _on_thinking(self, ev: dict, ts: float) -> None:
        a = self.agent(ev["agent"], ts)
        a.last_thought = _clip(ev["text"], 1200)
        self._log(ts, "thinking", a.id, ev["text"])

    def _on_usage(self, ev: dict, ts: float) -> None:
        a = self.agent(ev["agent"], ts)
        if isinstance(ev.get("tokens"), dict):
            a.tokens = {k: int(v) for k, v in ev["tokens"].items() if isinstance(v, (int, float))}
            a.has_usage = True
        if isinstance(ev.get("context"), dict) and ev["context"].get("used") is not None:
            a.context = {k: ev["context"][k] for k in ("used", "max") if k in ev["context"]}  # the rest is not checked
        if isinstance(ev.get("cost"), (int, float)):
            a.cost = float(ev["cost"])
        a.model = ev.get("model") or a.model

    def _on_note(self, ev: dict, ts: float) -> None:
        level = ev.get("level") or "info"
        if level == "error":
            self._note_errors += 1
        self._log(ts, "note", ev.get("agent"), ev["text"], level)

    # ------------------------------------------------------------------ derived
    def _settle(self) -> None:
        """Work out the steps, and everything that follows from them, from all starts and ends."""
        if not self._dirty:
            return
        steps: dict[str, Step] = {}
        ends: dict[str, list[Fact]] = {}
        calls: dict[tuple[str, str], list[tuple[float, int, str]]] = {}
        for sid, (starts, own) in self._facts.items():
            ends[sid] = _by_time(own)
            step = steps[sid] = _describe(sid, _by_time(starts), ends[sid])
            if step.key:
                group = calls.setdefault((step.agent, step.key), [])
                group += [(ts, 0, sid) for ts, _, ev in starts if _is_real(ev)]
                if own:
                    group.append((ends[sid][0][0], 1 if starts else 2, sid))
        resumes = self._resumes()
        for group in calls.values():
            pairs, uncertain = match_calls(group, resumes)
            for end, start in pairs.items():
                if start is not None:  # the end is no step of its own
                    ends[start] = ends[end]
                    steps[start] = _describe(start, _by_time(self._facts[start][0]), ends[start])  # it can name the tool
                    del steps[end]
            for sid in uncertain & steps.keys():
                steps[sid].uncertain = True

        agents = {aid: replace(a) for aid, a in self._agents.items()}
        for seq, (sid, step) in enumerate(steps.items()):
            step.seq = seq
            if ends[sid]:
                _finish(step, ends[sid])
            if step.agent not in agents:
                agents[step.agent] = self._appear(step.agent, step.ended, len(agents))
            active = step.opened if step.ended is None else max(step.started or 0.0, step.ended)  # not a repeated start
            agents[step.agent].seen = max(agents[step.agent].seen, (active, False))
        self._conflicts = 0
        for a in agents.values():
            parents = set(a.parents)
            a.spawned_by = next(iter(a.calls)) if len(a.calls) == 1 else None
            call = steps.get(a.spawned_by)
            if call is not None and (self._facts[call.id][0] or ends[call.id][0][2].get("agent")):  # it says who made it
                parents.add(call.agent)
            if len(parents) > 1 or len(a.calls) > 1 or a.id in parents:
                self._conflicts += 1
            elif parents:
                a.parent, = parents
            if self._open_at_end(a):
                a.status, a.note = "unknown", NO_END

        messages = list(self._said)
        for number, aid, m in self._moves:
            a = agents.get(aid)
            if a is not None and a.parent:
                messages.append((number, replace(m, src=a.parent, step=a.spawned_by) if m.kind == "spawn"
                                 else replace(m, dst=a.parent)))
        last: dict[str, str] = {}  # agent -> its step before this one
        for sid, step in steps.items():
            if not step.explicit_deps:
                before = last.get(step.agent) or agents[step.agent].spawned_by
                step.deps = [before] if before in steps and before != sid else []
            last[step.agent] = sid
            if step.tool and step.started is not None:
                number = min(n for ts, n, _ in self._facts[sid][0] if ts == step.started)
                messages.append((number, Message(step.started, step.agent, TOOLS, step.title, "call", sid)))
            if step.tool and step.ended is not None:
                status = self.step_status(step)
                label = step.summary or {"error": "error", "unknown": "unknown"}.get(status, "ok")
                messages.append((ends[sid][0][1], Message(step.ended, TOOLS, step.agent, _clip(label, 60) or "",
                                                          "error" if status == "error" else "return", sid)))
        messages.sort(key=lambda m: m[0])

        self._steps, self._order, self._all_agents = steps, list(steps), agents
        self._messages = [m for _, m in messages]
        self._errors = self._note_errors + sum(self.step_status(s) == "error" for s in steps.values())
        self._dirty = False

    @property
    def steps(self) -> dict[str, Step]:
        self._settle()
        return self._steps

    @property
    def order(self) -> list[str]:
        self._settle()
        return self._order

    @property
    def agents(self) -> dict[str, Agent]:
        self._settle()
        return self._all_agents

    @property
    def messages(self) -> list[Message]:
        self._settle()
        return self._messages

    @property
    def errors(self) -> int:
        self._settle()
        return self._errors

    # ------------------------------------------------------------------ queries
    def _open_at_end(self, item: Step | Agent) -> bool:
        """Whether its run, or the segment that it belongs to, is over and no end was recorded for it."""
        return item.ended is None and (self.ended is not None or self._segment(item) is not self.segments[-1])

    def _resumes(self) -> list[tuple[float, bool]]:
        """Time of each resume, and whether other events of that time come before it: not if the run had ended earlier."""
        return [(s["start"], old["end"] is None or old["end"] == s["start"]) for old, s in zip(self.segments, self.segments[1:])]

    def _segment(self, item: Step | Agent) -> dict:
        """The one that it was last active in."""
        last = (item.opened, False) if isinstance(item, Step) else max(item.seen, (item.started or 0.0, False))
        return self.segments[sum(resume <= last for resume in self._resumes())]

    def shown_end(self, step: Step, clock: float) -> float:
        """Where to stop drawing it: a step left open before a resume does not go on."""
        if step.ended is not None:
            return step.ended
        segment = self._segment(step)
        return clock if segment is self.segments[-1] else max(segment["end"] or 0.0, step.opened)

    def step_status(self, step: Step) -> str:
        """The status to show. Every view uses this one."""
        return "unknown" if step.outcome == "unknown" or self._open_at_end(step) else step.status

    def step_duration(self, step: Step, clock: float) -> float | None:
        """Up to now for a step that is still open. None if it is not known."""
        if step.started is None or step.uncertain or self._open_at_end(step) or (
                step.ended is not None and step.ended <= step.started):
            return None
        return (step.ended if step.ended is not None else clock) - step.started

    def agent_tokens(self, agent_id: str) -> dict:
        a = self.agents[agent_id]
        if a.has_usage:
            return dict(a.tokens)
        total: dict[str, int] = {}
        for step in self.steps.values():
            if step.agent == agent_id:
                for k, v in step.tokens.items():
                    if isinstance(v, (int, float)):
                        total[k] = total.get(k, 0) + int(v)
        return total

    def metrics(self) -> dict:
        counts = {"queued": 0, "running": 0, "done": 0, "error": 0}
        tools: dict[str, int] = {}
        for step in self.steps.values():
            status = self.step_status(step)
            counts[status] = counts.get(status, 0) + 1
            if step.tool and (step.started is not None or step.ended is not None):
                tools[step.tool] = tools.get(step.tool, 0) + 1
        tokens = {"in": 0, "out": 0, "cache_read": 0, "cache_write": 0}
        for aid in self.agents:
            for k, v in self.agent_tokens(aid).items():
                tokens[k] = tokens.get(k, 0) + v
        costs = [a.cost for a in self.agents.values() if a.cost is not None]
        total_in = tokens["in"] + tokens["cache_read"] + tokens.get("cache_write", 0)
        clock = self.clock()
        return {
            "steps_total": len(self.steps),
            "steps": counts,
            "tool_calls": sum(tools.values()),
            "tools": dict(sorted(tools.items(), key=lambda kv: -kv[1])),
            "tokens": tokens,
            "cache_hit": (tokens["cache_read"] / total_in) if total_in else None,
            "cost": sum(costs) if costs else None,
            "errors": self.errors,
            "elapsed": (clock - self.started) if self.started is not None else 0.0,
            "agents_total": len(self.agents),
            "agents_running": sum(1 for a in self.agents.values() if a.status == "running"),
        }

    def focus_step(self) -> str | None:
        running = [s for s in self.order if self.step_status(self.steps[s]) == "running"]
        if running:
            return max(running, key=lambda s: self.steps[s].started or 0)
        return self.order[-1] if self.order else None

    def snapshot(self) -> dict:
        from . import layout  # local import keeps the hook path light

        clock = self.clock()
        status = "stale" if self.stale else self.status
        return {
            "run": {"id": self.id, "key": self.key, "title": self.title, "cwd": self.cwd, "source": self.source,
                    "status": status, "started": self.started, "ended": self.ended, "now": clock, "events": self.event_count,
                    "segments": [dict(s) for s in self.segments]},
            "agents": [
                {"id": a.id, "name": a.name, "model": a.model, "kind": a.kind, "parent": a.parent,
                 "spawned_by": a.spawned_by, "status": a.status, "color": a.color, "started": a.started,
                 "ended": a.ended, "tokens": self.agent_tokens(a.id), "context": a.context, "cost": a.cost,
                 "last_thought": a.last_thought, "note": a.note}
                for a in self.agents.values()
            ],
            "steps": [self.step_dict(self.steps[sid], clock) for sid in self.order],
            "metrics": self.metrics(),
            "capture": capture(self),
            "log": self.log[-200:],
            "focus": self.focus_step(),
            "layouts": {
                "swim": layout.swimlanes(self),
                "dag": layout.dag(self),
                "seq": layout.sequence(self),
                "timeline": layout.timeline(self),
            },
        }

    def step_dict(self, s: Step, clock: float | None = None) -> dict:
        clock = clock if clock is not None else self.clock()
        return {"id": s.id, "agent": s.agent, "title": s.title, "tool": s.tool, "input": _clip(s.input),
                "deps": list(s.deps), "status": self.step_status(s), "outcome": s.outcome, "uncertain": s.uncertain,
                "started": s.started, "ended": s.ended, "duration": self.step_duration(s, clock),
                "summary": s.summary, "output": _clip(s.output), "tokens": s.tokens, "seq": s.seq,
                "note": NO_END if self._open_at_end(s) else None}


def capture(run: Run) -> dict:
    """How complete the record is. The numbers of damaged lines and unconfirmed writes are lower limits."""
    items = [*run.steps.values(), *run.agents.values()]
    found = {
        "damaged": run.damaged,
        "unconfirmed": run.unconfirmed,
        "missing": (sum(not run._facts[sid][0] for sid in run.steps) + sum(aid not in run.agents for aid in run._orphans)
                    + sum(a.returned is not None and a.last_start is None for a in run.agents.values())),
        "open_at_end": sum(run._open_at_end(item) for item in items),
        "uncertain": sum(s.uncertain for s in run.steps.values()),
        "after_end": bool(run._after),
        "parent_conflicts": run._conflicts,
    }
    texts = {
        "damaged": "at least {} damaged lines",
        "unconfirmed": "at least {} unconfirmed writes",
        "missing": "{} ends without a start",
        "open_at_end": "{} without a recorded end",
        "uncertain": "{} uncertain matches",
        "after_end": "activity after end",
        "parent_conflicts": "{} conflicting parents",
    }
    labels = ["completeness unknown" if found[key] is None else text.format(found[key])
              for key, text in texts.items() if found[key] or found[key] is None]
    return {**found, "labels": labels}


def timed(event: dict, before: float) -> dict:
    """The event, or a copy with the time of the event before it if it has none."""
    return event if "ts" in event else {**event, "ts": before}


def load(events) -> Run:
    """Build a Run from an iterable of events (first event's run id names it)."""
    run: Run | None = None
    before = 0.0
    for ev in events:
        if run is None:
            run = Run(ev["run"])
        ev = timed(ev, before)
        before = parse_ts(ev["ts"])
        run.apply(ev)
    return run or Run("empty")
