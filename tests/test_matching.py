"""Matching the starts and ends of calls: the result comes from the events alone, not from their place in the file."""

from __future__ import annotations

import json
from itertools import permutations

import pytest
from states import state_of

from agentmon import store
from agentmon.store import match_calls
from agentmon.tail import RunWatcher


def _start(step: str, ts: float, agent: str = "main", **fields) -> dict:
    return {"type": "step_start", "run": "r", "ts": ts, "agent": agent, "step": step, "tool": "Shell", "key": "k", **fields}


def _end(step: str, ts: float, **fields) -> dict:
    return {"type": "step_end", "run": "r", "ts": ts, "step": step, **fields}


def _keyed(step: str, ts: float, agent: str = "main", **fields) -> dict:
    """An end that cannot name its start."""
    return _end(step, ts, agent=agent, tool="Shell", key="k", **fields)


def _read(path, evs) -> store.Run:
    path.write_bytes("".join(json.dumps(ev) + "\n" for ev in evs).encode("utf-8"))
    watcher = RunWatcher(path)
    watcher.poll()
    return watcher.run


ONE_MOMENT = {
    "keyed start and end": [_start("a", 1.0), _keyed("x", 1.0, outcome="success")],
    "two starts and one end": [_start("a", 1.0), _start("b", 1.0), _keyed("x", 1.0)],
    "two ends that disagree": [_start("a", 1.0), _end("a", 1.0, status="done", tokens={"in": 1}),
                               _end("a", 1.0, status="error", tokens={"in": 2})],
}


def test_every_order_gives_the_same_result(tmp_path):
    evs = [_start("a", 1.0), _end("a", 3.0, summary="first"), _start("a", 4.0),
           _end("a", 5.0, status="error", summary="second"), {"type": "run_end", "run": "r", "ts": 6.0}]
    seen = []
    for order in permutations(evs):
        run = _read(tmp_path / "r.jsonl", order)
        seen.append((state_of(run.snapshot()), run.messages))
    assert len(seen) == 120 and all(one == seen[0] for one in seen)
    state, messages = seen[0]
    step = state["steps"]["a"]
    assert (step["status"], step["started"], step["ended"], step["duration"]) == ("done", 1.0, 3.0, 2.0)
    assert state["metrics"]["errors"] == 0
    assert [(m.ts, m.kind, m.label) for m in messages] == [(1.0, "call", "Shell"), (3.0, "return", "first")]


@pytest.mark.parametrize("evs", ONE_MOMENT.values(), ids=ONE_MOMENT)
def test_every_order_at_one_moment_gives_the_same_state(evs, tmp_path):
    seen = [state_of(_read(tmp_path / "r.jsonl", order).snapshot()) for order in permutations(evs)]
    assert all(one == seen[0] for one in seen)
    assert "x" not in seen[0]["steps"] and seen[0]["steps"]["a"]["ended"] == 1.0  # joined in every order
    assert seen[0]["steps"]["a"]["duration"] is None


@pytest.mark.parametrize("later", [0.0, 1.0])
@pytest.mark.parametrize("evs", ONE_MOMENT.values(), ids=ONE_MOMENT)
def test_repeats_change_no_pairing(evs, later):
    want = state_of(store.load(evs).snapshot())
    kinds = {"a": 1, "x": 2}
    calls = [(ev["ts"], 0 if ev["type"] == "step_start" else kinds[ev["step"]], ev["step"]) for ev in evs]
    pairs = match_calls(calls)
    for order in permutations(range(2 * len(evs))):
        twice = [*evs, *({**ev, "ts": ev["ts"] + later} for ev in evs)]
        assert state_of(store.load(twice[i] for i in order).snapshot()) == want
        assert match_calls([(twice[i]["ts"], *calls[i % len(evs)][1:]) for i in order]) == pairs


@pytest.mark.parametrize("status", ["done", "error"])
def test_no_view_shows_an_unknown_step_as_done(status):
    run = store.load([_start("before", 1.0, key="other"), _end("before", 2.0, outcome="success"),
                      _start("a", 3.0), _end("a", 4.0, status=status, outcome="unknown"),
                      _start("after", 5.0, key="other"), _end("after", 6.0, outcome="success")])
    snap = run.snapshot()
    assert run.steps["a"].status == status and run.errors == 0  # the value itself stays
    assert {s["id"]: s["status"] for s in snap["steps"]} == {"before": "done", "a": "unknown", "after": "done"}
    assert snap["metrics"]["steps"]["done"] == 2 and snap["metrics"]["steps"]["unknown"] == 1
    for view in ("swim", "dag"):
        assert [e["kind"] for e in snap["layouts"][view]["edges"]] == ["unknown", "unknown"]
    assert [r["label"] for r in snap["layouts"]["seq"]["rows"] if r["kind"] == "return"] == ["ok", "unknown", "ok"]
    assert [b["status"] for b in snap["layouts"]["timeline"]["lanes"][0]["bars"]] == ["done", "unknown", "done"]


def test_one_open_call_is_matched():
    run = store.load([_start("a", 1.0, title="Shell · ls"), _keyed("x", 3.0, status="error", summary="exit 1")])
    step = run.snapshot()["steps"][0]
    assert list(run.steps) == run.order == ["a"]
    assert (step["title"], step["status"], step["summary"], step["duration"]) == ("Shell · ls", "error", "exit 1", 2.0)
    assert not step["uncertain"] and run.errors == 1
    assert [(m.kind, m.step) for m in run.messages] == [("call", "a"), ("error", "a")]


def test_identical_open_calls_are_uncertain():
    run = store.load([_start("a", 1.0), _start("b", 2.0), _keyed("x", 3.0), _keyed("y", 5.0)])
    steps = run.snapshot()["steps"]
    assert [(s["id"], s["ended"], s["uncertain"], s["duration"]) for s in steps] == [
        ("a", 3.0, True, None), ("b", 5.0, True, None)]


def test_calls_of_different_agents_never_match():
    run = store.load([_start("a", 1.0, agent="one"), _keyed("x", 2.0, agent="two")])
    assert run.steps["a"].ended is None and run.steps["a"].status == "running"
    assert run.steps["x"].started is None and run.steps["x"].agent == "two"


def test_end_alone_is_shown_without_duration():
    run = store.load([{"type": "run_start", "run": "r", "ts": 1.0}, _keyed("x", 3.0),
                      {"type": "run_end", "run": "r", "ts": 9.0}])
    snap = run.snapshot()
    step = snap["steps"][0]
    assert (step["status"], step["started"], step["ended"], step["duration"]) == ("done", None, 3.0, None)
    assert snap["metrics"]["tool_calls"] == 1
    bar = snap["layouts"]["timeline"]["lanes"][0]["bars"][0]
    assert (bar["start"], bar["end"]) == (3.0, 3.0)


def test_two_ends_at_the_same_time_that_disagree():
    run = store.load([_start("a", 1.0), _end("a", 2.0, status="done", summary="fine", output="x"),
                      _end("a", 2.0, status="error", summary="broken", output="y")])
    step = run.steps["a"]
    assert (step.outcome, step.summary, step.output) == ("unknown", None, None)
    assert run.snapshot()["steps"][0]["status"] == "unknown" and run.errors == 0


def _result(run: store.Run) -> list[tuple[str, str, str]]:
    return [(r["kind"], r["label"], run.log[-1]["text"]) for r in run.snapshot()["layouts"]["seq"]["rows"] if r["dst"] != "tools"]


@pytest.mark.parametrize("said", [{}, {"status": "done"}, {"status": "running"}, {"status": "queued"}])
def test_a_failed_outcome_is_an_error(said):
    run = store.load([_start("a", 1.0, title="ls"), _end("a", 2.0, outcome="failed", **said)])
    assert run.snapshot()["steps"][0]["status"] == "error" and run.errors == 1
    assert _result(run) == [("error", "error", "failed ls")] and run.log[-1]["level"] == "error"


@pytest.mark.parametrize("said,kind,label,text", [
    ({"outcome": "unknown"}, "return", "unknown", "ended ls"),
    ({"outcome": "failed"}, "error", "error", "failed ls"),
    ({"status": "error"}, "error", "error", "failed ls"),
    ({"status": "error", "outcome": "unknown"}, "return", "unknown", "ended ls"),
    ({"outcome": "success"}, "return", "ok", "done ls: ok"),
])
def test_only_a_success_says_ok(said, kind, label, text):
    run = store.load([_start("a", 1.0, title="ls"), _end("a", 2.0, summary="ok", **said)])
    assert _result(run) == [(kind, label, text)]
    assert run.steps["a"].summary == ("ok" if label == "ok" else None)


def test_an_end_without_an_id_leaves_a_call_that_has_its_own_end():
    evs = [_start("a", 1.0), _start("b", 2.0), _keyed("x", 3.0, outcome="success"), _end("a", 4.0, outcome="failed")]
    for order in permutations(evs):
        run = store.load(order)
        steps = {s["id"]: (s["status"], s["ended"], s["uncertain"]) for s in run.snapshot()["steps"]}
        assert steps == {"a": ("error", 4.0, False), "b": ("done", 3.0, False)} and run.errors == 1


def test_one_start_with_its_own_end_and_an_end_without_an_id():
    for own in (3.0, 5.0):
        evs = [_start("a", 1.0), _end("a", own), _keyed("x", 4.0)]
        for order in permutations(evs):
            steps = store.load(order).steps
            assert (steps["a"].ended, steps["x"].started, steps["x"].ended) == (own, None, 4.0)


def test_an_end_before_its_own_start_leaves_nothing_open():
    assert match_calls([(1.0, 1, "a"), (2.0, 0, "a"), (3.0, 2, "x")]) == ({"x": None}, set())


def test_a_repeated_placeholder_changes_no_finished_call(tmp_path):
    evs = [_start("a", 0.0, key="q", status="queued", agent="planner"), _start("a", 1.0), _keyed("x", 2.0),
           _start("a", 3.0, key="q", status="queued", agent="planner")]
    for order in permutations(evs):
        run = _read(tmp_path / "r.jsonl", order)
        assert [(s["id"], s["agent"], s["status"], s["duration"]) for s in run.snapshot()["steps"]] == [
            ("a", "main", "done", 1.0)]


def test_an_end_that_alone_names_the_tool():
    start = {k: v for k, v in _start("a", 1.0).items() if k != "tool"}
    run = store.load([start, _keyed("x", 2.0)])
    assert (run.steps["a"].tool, run.steps["a"].title) == ("Shell", "Shell") and run.metrics()["tools"] == {"Shell": 1}
    assert [(m.kind, m.label) for m in run.messages] == [("call", "Shell"), ("return", "ok")]


def test_equal_times_never_decide_by_the_place_in_the_file():
    starts = [_start("a", 1.0, input=i, deps=d) for i, d in (("one", ["p"]), ("two", ["q"]))]
    ends = [_end("a", 2.0, output=o) for o in ("one", "two")]
    seen = [store.load(order).snapshot()["steps"][0] for order in permutations([*starts, *ends])]
    keys = ("input", "deps", "output")
    assert all([one[k] for k in keys] == [seen[0][k] for k in keys] for one in seen)
    assert seen[0]["input"] in ("one", "two") and seen[0]["output"] in ("one", "two")


def test_equal_times_with_values_nested_deeply():
    def deep(value: object) -> object:
        for _ in range(3000):
            value = [value]
        return value

    def inner(value: object) -> object:
        while isinstance(value, list):
            value, = value
        return value

    def chosen(*ends: dict) -> set:
        steps = [store.load([_start("a", 1.0), *order]).steps["a"] for order in permutations(ends)]
        return {(step.tokens.get("in"), inner(step.output)) for step in steps}

    assert len(chosen(*(_end("a", 2.0, output=deep(0), tokens={"in": n}) for n in (1, 2)))) == 1
    assert len(chosen(*(_end("a", 2.0, output=deep(n)) for n in (1, 2)))) == 1


def test_a_late_start_has_the_earliest_time_and_the_end_stays():
    run = store.load([_end("a", 1.0), _start("a", 3.0)])
    snap = run.snapshot()
    assert (snap["steps"][0]["duration"], snap["metrics"]["steps"]["running"]) == (None, 0)
    bar = snap["layouts"]["timeline"]["lanes"][0]["bars"][0]
    assert (bar["start"], bar["end"]) == (1.0, 1.0)  # the end is earlier than the start


def test_a_step_open_at_the_end_runs_in_no_view():
    run = store.load([_start("a", 1.0), _start("b", 2.0), _end("b", 3.0), {"type": "run_end", "run": "r", "ts": 4.0}])
    snap = run.snapshot()
    assert run.steps["a"].status == "running" and snap["focus"] == "b"
    assert [r["kind"] for r in snap["layouts"]["seq"]["rows"]] == ["call", "call", "return"]


def test_the_critical_path_uses_known_durations_only():
    other = [_start("c", 1.0, key="other", deps=[]), _end("c", 2.0)]
    uncertain = [_start("a", 1.0, deps=[]), _start("b", 1.0, deps=[]), _keyed("x", 50.0), _keyed("y", 50.0)]
    assert store.load([*uncertain, *other]).snapshot()["layouts"]["dag"]["critical"] == ["c"]
    unended = [_start("a", 1.0, deps=[]), *other, {"type": "run_end", "run": "r", "ts": 50.0}]
    assert store.load(unended).snapshot()["layouts"]["dag"]["critical"] == ["c"]


def test_a_repeated_start_of_a_matched_call_takes_no_second_end():
    assert match_calls([(1.0, 0, "a"), (2.0, 2, "x"), (3.0, 0, "a"), (4.0, 2, "y")]) == ({"x": "a", "y": None}, set())


def test_equal_times_with_outputs_that_differ_only_in_nesting():
    ends = [_end("a", 2.0, output=output) for output in (["a", ["b"]], [["a"], "b"])]
    one, two = (store.load([_start("a", 1.0), *order]).steps["a"].output for order in permutations(ends))
    assert one == two
