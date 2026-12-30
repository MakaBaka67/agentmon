"""Reading events: checks of every known field, and hostile lines in a run file."""

from __future__ import annotations

import asyncio
import json
import math
import os
import random
import time

import pytest
from states import state_of

from agentmon import demo, events, paths, sink, store, tail
from agentmon.store import Run
from agentmon.tail import RunWatcher

EVENT = {"type": "step_end", "run": "r", "step": "s", "agent": "a", "text": "t"}
GOOD = '{"type":"note","run":"r","text":"still here"}'
TEXT = ("agent step parent spawned_by to title name model effort kind tool summary text source cwd level key "
        "response provider").split()
COUNTS = ("tokens.in", "tokens.anything", "context.used", "context.max")
HUGE = 10**400


def _with(field: str, value) -> dict:
    name, _, inner = field.partition(".")
    return {**EVENT, name: {inner: value} if inner else value}


def _read(path, *lines: str) -> RunWatcher:
    path.write_bytes("".join(line + "\n" for line in lines).encode("utf-8"))
    watcher = RunWatcher(path)
    watcher.poll()
    return watcher


# --------------------------------------------------------------------------- field checks
@pytest.mark.parametrize("field,value", [
    *[(f, v) for f in TEXT for v in ([], {}, True, math.inf)],
    *[(f, v) for f in ("outcome", "origin") for v in ([], {}, True, 1, "other")],
    *[(f, v) for f in ("resume", "incomplete") for v in ([], {}, 0, 1, "true")],
    *[(f, v) for f in COUNTS for v in ([], {}, True, "1", -1, 1.5, 2**53 + 1, HUGE, math.inf)],
    *[(f, v) for f in ("tokens", "context") for v in ([], "x", True, 1)],
    *[("cost", v) for v in ([], {}, True, "1", -1, -0.5, HUGE, math.inf)],
    *[("ts", v) for v in ([], {}, True, -1, 253402300800, 2**53 + 1, HUGE, math.inf, "1969-12-31T23:59:59Z")],
], ids=lambda v: "huge" if v == HUGE else None)
def test_wrong_values_are_refused(field, value):
    with pytest.raises(events.EventError) as err:
        events.validate(_with(field, value))
    assert err.value.code == ("bad_ts" if field == "ts" else "bad_field")


@pytest.mark.parametrize("field,value", [
    *[(f, "x") for f in TEXT],
    *[("outcome", v) for v in ("success", "failed", "unknown")],
    *[("origin", v) for v in ("transcript", "hook", "launcher")],
    *[(f, v) for f in ("resume", "incomplete") for v in (True, False)],
    *[(f, v) for f in COUNTS for v in (0, 2**53, None)],
    *[("cost", v) for v in (0, 0.19, 3)],
    *[("ts", v) for v in (0, 253402300799, "1970-01-01T00:00:00Z")],
    *[(f, None) for f in ("title", "outcome", "resume", "tokens", "cost", "status")],
    *[(f, v) for f in ("input", "output", "my_own", "context.my_own") for v in ([], {"a": [1.5]}, True, -1)],
])
def test_allowed_values_are_returned_unchanged(field, value):
    event = _with(field, value)
    assert events.validate(event) is event


def test_numbers_in_text_fields_become_text():
    event = {**EVENT, "step": 1, "title": 1.5}
    assert events.validate(event) == {**EVENT, "step": "1", "title": "1.5"}
    assert event["step"] == 1  # the caller's event is not changed
    assert json.loads(sink.encode(event))["step"] == "1"  # the corrected event is the one that is stored


def test_whole_floats_become_counts():
    event = {**EVENT, "tokens": {"in": 10.0, "out": None}, "context": {"used": 2.0, "max": 8, "own": 1.5}}
    fixed = events.validate(event)
    assert json.dumps([fixed["tokens"], fixed["context"]]) == '[{"in": 10, "out": null}, {"used": 2, "max": 8, "own": 1.5}]'
    assert isinstance(event["tokens"]["in"], float)  # the caller's event is not changed


@pytest.mark.parametrize("event,code", [
    ({"type": [], "run": "r"}, "unknown_type"),
    ({**EVENT, "status": []}, "bad_status"),
    ({"type": "run_end", "run": "r", "status": {}}, "bad_status"),
    ({**EVENT, "run": 5}, "bad_run"),
])
def test_todays_codes_stay(event, code):
    with pytest.raises(events.EventError) as err:
        events.validate(event)
    assert err.value.code == code


def test_valid_events_are_returned_unchanged():
    for event in demo.build():
        assert events.validate(event) is event


# --------------------------------------------------------------------------- hostile lines
@pytest.mark.parametrize("line", [
    '{"type":[],"run":"r"}',
    '{"type":"step_end","run":"r","step":"s","status":[]}',
    "[" * 100_000,
    '{"type":"usage","run":"r","agent":"a","tokens":{"in":1e999}}',
], ids=["type", "status", "nested", "tokens"])
def test_hostile_lines_are_skipped(tmp_path, line):
    watcher = _read(tmp_path / "r.jsonl", line, GOOD)
    assert watcher.skipped == 1
    assert [entry["text"] for entry in watcher.run.log] == ["still here"]


@pytest.mark.parametrize("ts", [str(HUGE), json.dumps("1" * 400)], ids=["number", "text"])
def test_oversized_time_is_refused(tmp_path, ts):
    line = '{"type":"note","run":"r","text":"x","ts":%s}' % ts
    with pytest.raises(events.EventError) as err:
        events.validate(events.loads(line))
    assert err.value.code == "bad_ts"
    watcher = _read(tmp_path / "r.jsonl", line, GOOD)
    assert watcher.skipped == 1 and [entry["text"] for entry in watcher.run.log] == ["still here"]


@pytest.fixture
def client():
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    import webclients

    return webclients.viewer()


@pytest.fixture
def broken_run():
    from agentmon import paths

    paths.runs_dir().mkdir(parents=True)
    lines = [r'{"type":"run_start","run":"broken","title":"a\ud800b"}',
             r'{"type":"step_start","run":"broken","step":"s","agent":"a","input":{"k\udfff":["x\ud800"]}}',
             r'{"type":"usage","run":"broken","agent":"a","tokens":{"in\ud800":1}}',
             r'{"type":"note","run":"broken","text":"\ud83d\ude00"}']
    _read(paths.run_file("broken"), *lines)
    return "broken"


def test_broken_unicode_in_a_file_breaks_no_screen(client, broken_run):
    from agentmon.web import server

    snap = json.loads(client.get(f"/api/runs/{broken_run}/snapshot").content.decode("utf-8"))

    async def first_frame() -> str:
        async def connected() -> bool:
            return False

        stream = server.stream_snapshots(broken_run, connected)
        try:
            return await asyncio.wait_for(anext(stream), 5)
        finally:
            await stream.aclose()

    frame = asyncio.run(first_frame()).encode("utf-8").decode("utf-8")
    streamed = json.loads(frame.split("data: ", 1)[1])
    for shown in (snap, streamed):
        assert shown["run"]["title"] == "a?b"
        assert json.loads(shown["steps"][0]["input"]) == {"k?": ["x?"]}
        assert shown["agents"][0]["tokens"] == {"in?": 1}
        assert shown["log"][-1]["text"] == "\U0001f600"  # a complete pair is an ordinary character


def test_broken_unicode_in_a_file_breaks_no_run_list(client, broken_run):
    runs = json.loads(client.get("/api/runs").content.decode("utf-8"))
    assert [(run["id"], run["title"]) for run in runs] == [("broken", "a?b")]


# --------------------------------------------------------------------------- reducer
@pytest.mark.parametrize("context", [{"max": 100}, {"used": None, "max": 100}, {}])
def test_context_without_used_is_ignored(context):
    run = Run("r")
    usage = {"type": "usage", "run": "r", "agent": "a", "ts": 1}
    run.apply({**usage, "context": context})
    assert run.agents["a"].context is None
    run.apply({**usage, "context": {"used": 5, "max": 100}})
    run.apply({**usage, "context": context})
    assert run.agents["a"].context == {"used": 5, "max": 100}


# --------------------------------------------------------------------------- order and rebuilding
NOTE = {"type": "note", "run": "r"}


def _lines(*evs: dict) -> bytes:
    return b"".join(json.dumps(event).encode() + b"\n" for event in evs)


def _texts(watcher: RunWatcher) -> list[str]:
    return [entry["text"] for entry in watcher.run.log]


def _count_runs(monkeypatch) -> list:
    made = []
    monkeypatch.setattr(tail, "Run", lambda run_id: made.append(run_id) or Run(run_id))
    return made


def test_late_events_give_the_same_state_as_early_ones(tmp_path):
    evs = demo.build("r")
    want = state_of(_read(tmp_path / "r.jsonl", *map(json.dumps, evs)).run.snapshot())
    assert want["run"]["status"] == "done" and len(want["steps"]) == 15
    for seed in range(30):
        mixed = random.Random(seed).sample(evs, len(evs))
        assert state_of(_read(tmp_path / f"{seed}.jsonl", *map(json.dumps, mixed)).run.snapshot()) == want, seed


def test_restarted_reader_reaches_the_same_state(tmp_path):
    path = tmp_path / "r.jsonl"
    watcher = RunWatcher(path)
    for event in random.Random(1).sample(demo.build("r"), len(demo.SCRIPT)):
        with open(path, "ab") as fh:
            fh.write(_lines(event))
        assert watcher.poll() is True
    fresh = RunWatcher(path)
    fresh.poll()
    assert state_of(watcher.run.snapshot()) == state_of(fresh.run.snapshot())
    assert watcher.run.event_count == len(demo.SCRIPT)


def test_events_without_a_time_are_stable(tmp_path, monkeypatch):
    evs = [{"type": "step_start", "run": "r", "agent": "a", "step": "first"}, {**NOTE, "text": "x", "ts": 50},
           {"type": "step_start", "run": "r", "agent": "a", "step": "s"}, {**NOTE, "text": "y", "ts": 40},
           {"type": "step_end", "run": "r", "step": "s"}]
    kept = json.dumps(evs)
    seen = []
    for now in (1_000.0, 900_000.0):
        monkeypatch.setattr(time, "time", lambda now=now: now)
        runs = _read(tmp_path / "r.jsonl", *map(json.dumps, evs)).run, store.load(evs)
        for run in runs:
            assert (run.steps["first"].started, run.steps["s"].ended) == (0, 40)  # the time of the event before it
        assert runs[0].last_ts == 50
        plain = Run("r")
        plain.apply(evs[0])
        assert plain.last_ts == 0
        seen.append([{**state_of(run.snapshot()), "run": run.started} for run in runs])  # "stale" depends on the clock
    assert seen[0] == seen[1]
    assert json.dumps(evs) == kept  # the caller's events are not changed


def test_end_and_resume_at_the_same_time(tmp_path):
    now = time.time()
    start, end = {"type": "run_start", "run": "r", "ts": now - 5}, {"type": "run_end", "run": "r", "ts": now}
    resume = {"type": "run_start", "run": "r", "ts": now, "resume": True}
    for order in ([start, end, resume], [start, resume, end]):
        assert _read(tmp_path / "r.jsonl", *map(json.dumps, order)).run.snapshot()["run"]["status"] == "running"


def test_order_within_one_moment():
    order = [{"type": "run_start"}, {"type": "note"}, {"type": "agent_end"}, {"type": "run_end"},
             {"type": "agent_start", "resume": True}]
    keys = [tail.sort_key({**event, "ts": 5}, 9 - i) for i, event in enumerate(order)]
    assert keys == sorted(keys)
    assert tail.sort_key({"type": "note"}, 3) == (0.0, 1, 3)


def test_a_subagent_started_in_the_same_moment_as_its_call_is_linked(tmp_path):
    call = {"type": "step_start", "run": "r", "agent": "main", "step": "t", "tool": "Task", "ts": 5}
    start = {"type": "agent_start", "run": "r", "agent": "sub", "spawned_by": "t", "ts": 5}
    for order in ([call, start], [start, call]):
        sub = _read(tmp_path / "r.jsonl", *map(json.dumps, order)).run.agents["sub"]
        assert (sub.spawned_by, sub.parent) == ("t", "main")


def test_one_poll_rebuilds_at_most_once(tmp_path, monkeypatch):
    path = tmp_path / "r.jsonl"
    watcher = _read(path, json.dumps({**NOTE, "text": "last", "ts": 100}))
    made = _count_runs(monkeypatch)
    with open(path, "ab") as fh:
        fh.write(_lines(*({**NOTE, "run": "other", "text": str(i), "ts": i} for i in reversed(range(50)))))
    assert watcher.poll() is True
    assert _texts(watcher) == [*map(str, range(50)), "last"]
    assert made == ["r"]  # and the run keeps the id of the first line in the file
    with open(path, "ab") as fh:
        fh.write(_lines({**NOTE, "text": "newest", "ts": 101}))
    assert watcher.poll() is True and _texts(watcher)[-1] == "newest"
    assert made == ["r"]


def test_a_failing_event_leaves_no_trace(tmp_path, monkeypatch):
    real = Run._on_note

    def failing(run, event, ts):
        bad = event["text"] == "bad"
        real(run, {**event, "level": "error"} if bad else event, ts)
        if bad:
            raise RuntimeError("invented")

    monkeypatch.setattr(Run, "_on_note", failing)
    path, good = tmp_path / "r.jsonl", [{**NOTE, "text": "a", "ts": 1}, {**NOTE, "text": "b", "ts": 3}]
    want = _read(tmp_path / "good.jsonl", *map(json.dumps, good)).run.snapshot()
    watcher = _read(path, json.dumps(good[0]), json.dumps({**NOTE, "text": "bad", "ts": 2}), json.dumps(good[1]))
    got = watcher.run.snapshot()
    assert got["capture"].pop("damaged") == 1 and want["capture"].pop("damaged") == 0
    assert got["capture"].pop("labels")[0] == "at least 1 damaged lines"
    want["capture"].pop("labels")
    assert state_of(got) == state_of(want)
    assert got["log"] == want["log"] and got["run"]["events"] == 2
    with open(path, "ab") as fh:  # a later rebuild does not try it again
        fh.write(_lines({**NOTE, "text": "late", "ts": 0}))
    assert watcher.poll() is True
    assert _texts(watcher) == ["late", "a", "b"] and watcher.run.damaged == 1


def test_a_damaged_line_alone_is_a_change(tmp_path):
    path = tmp_path / "r.jsonl"
    watcher = _read(path, GOOD)
    with open(path, "ab") as fh:
        fh.write(b"{broken\n")
    assert watcher.poll() is True and watcher.poll() is False
    assert watcher.run.damaged == watcher.skipped == 1


def test_a_new_unconfirmed_write_alone_is_a_change(tmp_path, monkeypatch):
    path = sink.append({**NOTE, "text": "x"})
    watcher = RunWatcher(path)
    assert watcher.poll() is True and watcher.poll() is False
    capture = {k: watcher.run.snapshot()["capture"][k] for k in ("damaged", "unconfirmed", "labels")}
    assert capture == {"damaged": 0, "unconfirmed": 0, "labels": []}
    reads, real = [], sink.failures
    monkeypatch.setattr(sink, "failures", lambda p: reads.append(p) or real(p))
    sink.record_failure(path, "r", "note", OSError(28, "invented"))
    assert watcher.poll() is True
    assert watcher.poll() is False
    assert reads == [path]  # not read again while the log is unchanged
    capture = {k: watcher.run.snapshot()["capture"][k] for k in ("damaged", "unconfirmed", "labels")}
    assert capture == {
        "damaged": 0, "unconfirmed": 1, "labels": ["at least 1 unconfirmed writes"]}


def test_unreadable_log_says_completeness_unknown(tmp_path):
    path = sink.append({**NOTE, "text": "x"})
    (paths.home() / "hook-errors.log").mkdir()
    foreign = sink.append({**NOTE, "text": "x"}, tmp_path / "r.jsonl")  # nothing records failed writes to such a file
    for file in (path, foreign):
        watcher = RunWatcher(file)
        watcher.poll()
        capture = {k: watcher.run.snapshot()["capture"][k] for k in ("damaged", "unconfirmed", "labels")}
        assert capture == {
            "damaged": 0, "unconfirmed": None, "labels": ["completeness unknown"]}


def test_a_foreign_file_is_unknown_although_the_log_is_readable(tmp_path):
    paths.home().mkdir()
    watcher = _read(tmp_path / "r.jsonl", GOOD)
    assert sink.failures(watcher.path) == 0
    assert watcher.run.unconfirmed is None


# --------------------------------------------------------------------------- files that change while they are read
def _rewritten(path) -> list[str]:
    path.write_bytes(_lines(*({**NOTE, "text": f"new {i}", "ts": 10 + i} for i in range(20))))
    return [f"new {i}" for i in range(20)]


def test_a_file_rewritten_between_stat_and_read_is_not_mixed(tmp_path, monkeypatch):
    path, real = tmp_path / "r.jsonl", os.stat
    watcher = _read(path, *(json.dumps({**NOTE, "text": f"old {i}", "ts": i}) for i in range(5)))
    with open(path, "ab") as fh:
        fh.write(_lines({**NOTE, "text": "old 5", "ts": 5}))

    def stat_then_rewrite(*args, **kw):
        st = real(*args, **kw)
        monkeypatch.setattr(tail.os, "stat", real)
        _rewritten(path)
        return st

    monkeypatch.setattr(tail.os, "stat", stat_then_rewrite)
    watcher.poll()
    watcher.poll()
    assert _texts(watcher) == [f"new {i}" for i in range(20)]


def test_a_file_rewritten_during_the_read_is_not_mixed(tmp_path, monkeypatch):
    path = tmp_path / "r.jsonl"
    path.write_bytes(_lines(*({**NOTE, "text": f"old {i}", "ts": i} for i in range(5))))

    class RewrittenAfterRead:
        def __init__(self, *args, **kw):
            self.fh = open(*args, **kw)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.fh.close()

        def seek(self, pos):
            return self.fh.seek(pos)

        def read(self, size):
            data = self.fh.read(size)
            monkeypatch.setattr(tail, "open", open, raising=False)
            if not self.rewritten:
                self.rewritten = _rewritten(path)
            return data

        rewritten = None

    monkeypatch.setattr(tail, "open", RewrittenAfterRead, raising=False)
    watcher = RunWatcher(path)
    watcher.poll()
    assert _texts(watcher) == [f"new {i}" for i in range(20)]


def test_only_a_changed_content_counts_as_rewritten(tmp_path, monkeypatch):
    path = tmp_path / "r.jsonl"
    watcher = _read(path, json.dumps({**NOTE, "text": "first"}), json.dumps({**NOTE, "text": "x" * 9_000}))
    made = _count_runs(monkeypatch)

    os.utime(path, (1, 1))  # Linux sets the time of an append before its size, so a poll can see the new time with the old size
    assert watcher.poll() is False and made == []
    path.write_bytes(path.read_bytes().replace(b"first", b"other"))  # same size, far from the end
    os.utime(path, (2, 2))
    assert watcher.poll() is True
    assert _texts(watcher)[0] == "other"


def test_a_longer_rewrite_with_the_same_bytes_before_the_end_is_not_mixed(tmp_path):
    path, same = tmp_path / "r.jsonl", {**NOTE, "text": "x" * 9_000, "ts": 2}
    watcher = _read(path, *(json.dumps(event) for event in ({**NOTE, "text": "old", "ts": 1}, same)))
    path.write_bytes(_lines({**NOTE, "text": "new", "ts": 1}, same, {**NOTE, "text": "more", "ts": 3}))
    assert watcher.poll() is True
    assert _texts(watcher) == ["new", "x" * 9_000, "more"]


def test_an_unchanged_file_is_not_read_again(tmp_path, monkeypatch):
    watcher = _read(tmp_path / "r.jsonl", GOOD)
    opened = []
    monkeypatch.setattr(tail, "open", lambda *args, **kw: opened.append(args) or open(*args, **kw), raising=False)
    assert watcher.poll() is False and opened == []


@pytest.mark.parametrize("gone", [False, True])
def test_a_reset_that_removes_the_run_is_a_change(tmp_path, monkeypatch, gone):
    path = tmp_path / "r.jsonl"
    watcher = _read(path, GOOD, '{"type":"run_end","run":"r"}')
    assert watcher.run.status == "done"
    path.write_bytes(b"")
    if gone:  # the file is deleted while the reader starts over
        path.write_bytes(b"x" * 500)
        real = RunWatcher.__init__
        monkeypatch.setattr(RunWatcher, "__init__", lambda self, p: (real(self, p), path.unlink(missing_ok=True))[0])
    assert watcher.poll() is True
    assert watcher.run.event_count == 0 and watcher.run.status == "running"
    assert watcher.poll() is False


def test_a_discarded_event_gives_its_time_to_no_other(tmp_path, monkeypatch):
    real = Run._on_note

    def failing(run, event, ts):
        if event["text"] == "bad":
            raise RuntimeError("invented")
        real(run, event, ts)

    monkeypatch.setattr(Run, "_on_note", failing)
    path = tmp_path / "r.jsonl"
    watcher = _read(path, *map(json.dumps, [{**NOTE, "text": "a", "ts": 5}, {**NOTE, "text": "bad", "ts": 90},
                                            {**NOTE, "text": "b"}, {**NOTE, "text": "c", "ts": 7},
                                            {**NOTE, "text": "bad", "ts": 80}]))
    with open(path, "ab") as fh:  # also what a later poll reads
        fh.write(_lines({**NOTE, "text": "d"}))
    assert watcher.poll() is True
    assert [(e["text"], e["ts"]) for e in watcher.run.log] == [("a", 5), ("b", 5), ("c", 7), ("d", 7)]
    assert watcher.run.last_ts == 7 and watcher.run.damaged == 2


def test_deps_that_are_null_count_as_absent(tmp_path):
    step = {"type": "step_start", "run": "r", "agent": "a"}
    watcher = _read(tmp_path / "r.jsonl", *map(json.dumps, [
        {**step, "step": "1"}, {**step, "step": "2", "deps": None}, {**step, "step": "3", "deps": []},
        {**step, "step": "4", "deps": ["1"]}, {**step, "step": "4", "deps": None}]))
    assert watcher.run.damaged == 0
    assert {sid: s.deps for sid, s in watcher.run.steps.items()} == {"1": [], "2": ["1"], "3": [], "4": ["1"]}
    assert [s.explicit_deps for s in watcher.run.steps.values()] == [False, False, True, True]


def _nested(depth: int) -> list:
    value: list = []
    for _ in range(depth):
        value = [value]
    return value


def test_deeply_nested_input_and_output_do_not_break_the_snapshot():
    run = Run("r")
    run.apply({"type": "step_start", "run": "r", "agent": "a", "step": "s", "input": _nested(100_000), "ts": 1})
    run.apply({"type": "step_end", "run": "r", "step": "s", "output": _nested(100_000), "ts": 2})
    step = run.snapshot()["steps"][0]
    assert step["input"] == step["output"] == "(nested too deeply to show)"


def test_only_the_known_context_fields_reach_the_snapshot(client):
    context = {"used": 1, "max": 2, "own": _nested(500)}
    sink.append({"type": "usage", "run": "r", "agent": "a", "context": context})
    reply = client.get("/api/runs/r/snapshot")
    assert reply.status_code == 200 and reply.json()["agents"][0]["context"] == {"used": 1, "max": 2}
