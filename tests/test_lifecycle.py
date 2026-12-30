"""Runs, agents and who started them: ends are final, resumes are numbered, parents need proof."""

from __future__ import annotations

import json
from itertools import permutations

import pytest
from states import state_of

from agentmon import cli, store, tail
from agentmon.tail import RunWatcher


def _ev(etype: str, ts: float, **fields) -> dict:
    return {"type": etype, "run": "r", "ts": ts, **fields}


def _call(step: str, ts: float, agent: str = "main") -> dict:
    return _ev("step_start", ts, step=step, agent=agent, tool="Task")


def _sub(ts: float, agent: str = "sub", **fields) -> dict:
    return _ev("agent_start", ts, agent=agent, **fields)


def _snap(*evs: dict) -> dict:
    return store.load(evs).snapshot()


def _agents(snap: dict) -> dict:
    return {a["id"]: a for a in snap["agents"]}


def _read(path, evs) -> dict:
    path.write_bytes("".join(json.dumps(ev) + "\n" for ev in evs).encode("utf-8"))
    watcher = RunWatcher(path)
    watcher.poll()
    return watcher.run.snapshot()


# ---------------------------------------------------------------------- parents
FIVE_ROWS = [
    pytest.param("lead", None, "lead", None, id="parent only"),
    pytest.param(None, "t", "lead", "t", id="call only"),
    pytest.param("lead", "t", "lead", "t", id="both agree"),
    pytest.param("other", "t", None, "t", id="both conflict"),
    pytest.param(None, None, None, None, id="neither"),
]


@pytest.mark.parametrize("stated,call,parent,spawned", FIVE_ROWS)
def test_parent_table(stated, call, parent, spawned):
    said = {k: v for k, v in {"parent": stated, "spawned_by": call}.items() if v}
    snap = _snap(_call("t", 1.0, "lead"), _sub(2.0, **said), _ev("step_start", 3.0, step="first", agent="sub", title="x"))
    sub = _agents(snap)["sub"]
    assert (sub["parent"], sub["spawned_by"]) == (parent, spawned)
    conflict = stated == "other"
    assert snap["capture"]["parent_conflicts"] == conflict
    assert ("1 conflicting parents" in snap["capture"]["labels"]) == conflict
    spawns = [(r["src"], r["dst"], r["step"]) for r in snap["layouts"]["seq"]["rows"] if r["kind"] == "spawn"]
    assert spawns == ([(parent, "sub", spawned)] if parent else [])
    assert snap["steps"][1]["deps"] == ([spawned] if spawned else [])


def test_call_arriving_after_the_subagent_settles_the_parent():
    run = store.load([_sub(1.0, spawned_by="t"), _ev("step_start", 2.0, step="first", agent="sub", title="x")])
    assert _agents(run.snapshot())["sub"]["parent"] is None and run.steps["first"].deps == [] and not run.messages
    run.apply(_call("t", 3.0, "lead"))
    assert _agents(run.snapshot())["sub"]["parent"] == "lead" and run.steps["first"].deps == ["t"]
    assert [(m.src, m.dst, m.kind, m.step) for m in run.messages][0] == ("lead", "sub", "spawn", "t")


def test_a_stated_parent_is_used_until_the_call_is_known():
    run = store.load([_sub(1.0, parent="other", spawned_by="t")])
    assert run.agents["sub"].parent == "other" and store.capture(run)["parent_conflicts"] == 0
    run.apply(_call("t", 2.0, "lead"))
    assert run.agents["sub"].parent is None and store.capture(run)["parent_conflicts"] == 1


def test_nested_parents_follow_the_calls():
    agents = _agents(_snap(_call("t1", 1.0), _sub(2.0, "a", spawned_by="t1"), _call("t2", 3.0, "a"),
                           _sub(4.0, "b", spawned_by="t2")))
    assert [agents[a]["parent"] for a in ("main", "a", "b")] == [None, "main", "a"]


@pytest.mark.parametrize("start,end,spawned", [
    ({"spawned_by": "t"}, {"spawned_by": "u"}, None),
    ({"parent": "main"}, {"parent": "lead"}, None),
    ({"parent": "main", "spawned_by": "t"}, {"parent": "lead"}, "t"),
], ids=["calls", "parents", "parents beside one call"])
def test_start_and_end_that_name_different_origins(start, end, spawned):
    snap = _snap(_call("t", 1.0), _call("u", 1.0), _sub(2.0, **start), _ev("agent_end", 3.0, agent="sub", **end))
    sub = _agents(snap)["sub"]
    assert (sub["parent"], sub["spawned_by"], snap["capture"]["parent_conflicts"]) == (None, spawned, 1)


def test_a_call_that_does_not_say_who_made_it_proves_no_parent():
    end = _ev("step_end", 1.0, step="t", tool="Task")
    assert _agents(_snap(end, _sub(2.0, spawned_by="t")))["sub"]["parent"] is None
    assert _agents(_snap({**end, "agent": "lead"}, _sub(2.0, spawned_by="t")))["sub"]["parent"] == "lead"


def test_an_agent_never_started_itself():
    snap = _snap(_sub(1.0, spawned_by="t"), _call("t", 2.0, "sub"))
    assert _agents(snap)["sub"]["parent"] is None and snap["capture"]["parent_conflicts"] == 1


# ---------------------------------------------------------------------- runs
def test_resume_opens_a_numbered_segment():
    resume = _ev("run_start", 5.0, resume=True)
    snap = _snap(_ev("run_start", 1.0), _ev("run_end", 3.0), resume, resume, _ev("run_start", 7.0, resume=True),
                 _ev("run_end", 9.0, status="error"))
    assert snap["run"]["segments"] == [{"n": 1, "start": 1.0, "end": 3.0}, {"n": 2, "start": 5.0, "end": None},
                                       {"n": 3, "start": 7.0, "end": 9.0}]
    assert snap["run"]["status"] == "error" and not snap["capture"]["after_end"]
    assert _snap(_ev("run_end", 3.0), resume)["run"]["ended"] is None


def test_a_file_that_begins_with_a_resume_has_one_segment(tmp_path):
    evs = [_ev("run_start", 5.0, resume=True), _sub(5.0, "main", resume=True)]
    for order in permutations(evs):
        assert _read(tmp_path / "r.jsonl", order)["run"]["segments"] == [{"n": 1, "start": 5.0, "end": None}]


def test_restart_without_resume_reopens_nothing():
    evs = [_ev("run_start", 1.0, title="old"), _sub(1.0), _ev("agent_end", 2.0, agent="sub"), _ev("run_end", 3.0),
           _ev("run_start", 5.0, title="new"), _sub(6.0)]
    snap = _snap(*evs)
    assert (snap["run"]["status"], snap["run"]["ended"], snap["run"]["title"]) == ("done", 3.0, "new")
    assert snap["capture"]["after_end"] is True and "activity after end" in snap["capture"]["labels"]
    assert len(snap["run"]["segments"]) == 1
    open_run = [ev for ev in evs if ev["type"] != "run_end"]
    assert _agents(_snap(*open_run))["sub"]["status"] == "unknown"
    ended = _agents(_snap(*open_run, _ev("agent_end", 7.0, agent="sub", status="error")))["sub"]
    assert (ended["status"], ended["ended"]) == ("error", 7.0)
    assert _agents(_snap(*open_run, _sub(7.0, resume=True)))["sub"]["status"] == "running"


def test_the_first_end_counts():
    snap = _snap(_sub(1.0, parent="main"), _ev("agent_end", 2.0, agent="sub", summary="first"),
                 _ev("agent_end", 3.0, agent="sub", status="error"), _ev("run_end", 4.0), _ev("run_end", 5.0, status="error"))
    sub = _agents(snap)["sub"]
    assert (sub["status"], sub["ended"], snap["run"]["status"], snap["run"]["ended"]) == ("done", 2.0, "done", 4.0)
    assert [r["label"] for r in snap["layouts"]["seq"]["rows"]] == ["spawn sub", "first"]


@pytest.mark.parametrize("outcome,status", [("unknown", "unknown"), ("success", "done")])
def test_a_run_shows_an_unknown_outcome(outcome, status):
    assert _snap(_ev("run_end", 1.0, outcome=outcome))["run"]["status"] == status


def test_a_launcher_run_through_emit(monkeypatch):
    def emit(etype: str, run: str, *sets: str) -> None:
        sets = ("provider=aider", *sets)
        assert cli.main(["emit", etype, "--run", run, *(arg for item in sets for arg in ("--set", item))]) == 0

    for run in ("one", "two"):
        emit("run_start", run)
        emit("agent_start", run, "agent=main", "model=invented-model")
    emit("run_end", "one", "outcome=unknown", "summary=invented summary")

    def snaps() -> list[dict]:
        found = []
        for run in ("one", "two"):
            watcher = RunWatcher(tail.resolve(run))
            watcher.poll()
            found.append(watcher.run.snapshot())
        return found

    assert len({info.path for info in tail.list_runs()}) == 2
    ended, unended = snaps()
    assert ended["run"]["ended"] and ended["run"]["status"] == "unknown" and ended["steps"] == []
    assert unended["run"]["status"] == "running"
    later = store.time.time() + store.STALE_AFTER + 1
    monkeypatch.setattr(store.time, "time", lambda: later)
    ended, unended = snaps()
    assert (ended["run"]["status"], unended["run"]["status"]) == ("unknown", "stale")


OLD = [_sub(1.0), _ev("step_start", 1.0, step="q", agent="sub", status="queued")]
RESUME = [_ev("run_end", 2.0), _ev("run_start", 3.0, resume=True)]


def test_at_the_time_of_a_resume_only_a_resume_belongs_to_the_new_segment(tmp_path):
    def keyed(etype: str, step: str, ts: float) -> dict:
        return _ev(etype, ts, step=step, agent="main", tool="Task", key="k")

    evs = [keyed("step_start", "old", 3.0), _ev("run_end", 3.0), _ev("run_start", 3.0, resume=True),
           keyed("step_start", "new", 4.0), keyed("step_end", "x", 5.0)]
    for order in permutations(evs):
        steps = {s["id"]: (s["status"], s["uncertain"]) for s in _read(tmp_path / "r.jsonl", order)["steps"]}
        assert steps == {"old": ("unknown", False), "new": ("done", False)}
    for order in permutations([_sub(1.0), _sub(1.0, "other"), _ev("run_start", 3.0, resume=True), _sub(3.0), _sub(3.0, "other", resume=True)]):
        agents = _agents(_read(tmp_path / "r.jsonl", order))
        assert (agents["sub"]["status"], agents["other"]["status"]) == ("unknown", "running")


def test_work_at_the_time_of_a_resume_is_new_if_the_run_had_ended_before(tmp_path):
    start = {**_call("s1", 3.0), "key": "k"}
    evs = [_ev("run_start", 1.0), _ev("run_end", 2.0), _ev("run_start", 3.0, resume=True), _sub(3.0, "main", resume=True), start]
    for order in permutations(evs):
        snap = _read(tmp_path / "r.jsonl", order)
        assert snap["steps"][0]["note"] is None and snap["steps"][0]["status"] == "running"
    for order in permutations([*evs, _ev("step_end", 4.0, step="x", agent="main", key="k")]):
        steps = _read(tmp_path / "r.jsonl", order)["steps"]
        assert [(s["id"], s["status"], s["duration"], s["uncertain"]) for s in steps] == [("s1", "done", 1.0, False)]
    old = {**start, "step": "old", "ts": 1.5}  # still takes no end from the new segment
    steps = _snap(evs[0], old, *evs[1:], _ev("step_end", 4.0, step="x", agent="main", key="k"))["steps"]
    assert [(s["id"], s["ended"], s["uncertain"]) for s in steps] == [("old", None, False), ("s1", 4.0, False)]


@pytest.mark.parametrize("ev", [
    _ev("note", 4.0, agent="sub", text="x"), _ev("usage", 4.0, agent="sub", tokens={"in": 1}),
    _ev("step_end", 4.0, step="done", agent="sub"), _ev("step_start", 4.0, step="done", agent="sub"),
    {**OLD[1], "ts": 4.0},
], ids=["note", "usage", "repeated end", "repeated start of a finished call", "repeated placeholder"])
def test_what_is_no_activity_revives_no_agent(ev):
    done = [_ev("step_start", 1.0, step="done", agent="sub"), _ev("step_end", 1.5, step="done")]
    snap = _snap(*OLD, *done, *RESUME, ev)
    assert (_agents(snap)["sub"]["status"], _agents(snap)["sub"]["note"]) == ("unknown", "no end recorded")
    assert snap["capture"]["open_at_end"] == 2 and snap["steps"][0]["status"] == "unknown"


def test_an_end_that_does_not_name_its_agent_is_activity():
    call = _ev("step_start", 1.0, step="s", agent="sub")
    agent = _agents(_snap(_sub(1.0), call, *RESUME, _ev("step_end", 4.0, step="s")))["sub"]
    assert (agent["status"], agent["note"]) == ("running", None)


def test_a_call_started_again_after_a_resume(tmp_path):
    start = {**_call("a", 1.0), "key": "k"}
    evs = [start, *RESUME, {**start, "ts": 4.0}, _ev("step_end", 5.0, step="x", agent="main", key="k")]
    for order in permutations(evs):
        snap = _read(tmp_path / "r.jsonl", order)
        assert [(s["id"], s["status"], s["started"], s["duration"]) for s in snap["steps"]] == [("a", "done", 1.0, 4.0)]
    assert _snap(*evs[:-1])["steps"][0]["status"] == "running"
    early = _ev("step_end", 1.5, step="x", agent="main", key="k")  # then the second start is a repeat
    assert [(s["id"], s["ended"]) for s in _snap(start, early, *RESUME, *evs[3:4])["steps"]] == [("a", 1.5)]


@pytest.mark.parametrize("ends,bar", [([_ev("run_end", 2.0)], (1.0, 2.0)), ([], (1.0, 1.0)), ([_ev("run_end", 0.5)], (1.0, 1.0))])
def test_the_bar_of_a_call_left_open_before_a_resume_does_not_grow(ends, bar):
    snap = _snap(_ev("run_start", 0.0), *ends, _call("a", 1.0), _ev("run_start", 3.0, resume=True), _call("b", 4.0))
    bars = {b["step"]: b for b in snap["layouts"]["timeline"]["lanes"][0]["bars"]}
    assert (bars["a"]["start"], bars["a"]["end"]) == bar
    assert bars["b"]["end"] == snap["run"]["now"]


def test_a_failed_launcher_run_through_emit():
    sets = ("provider=aider", "outcome=failed", "summary=invented reason")
    assert cli.main(["emit", "run_end", "--run", "one", *(arg for item in sets for arg in ("--set", item))]) == 0
    watcher = RunWatcher(tail.resolve("one"))
    watcher.poll()
    snap = watcher.run.snapshot()
    assert snap["run"]["status"] == "error"
    assert (snap["log"][-1]["level"], snap["log"][-1]["text"]) == ("error", "run error: invented reason")


@pytest.mark.parametrize("said,status", [
    ({"status": "done", "outcome": "failed"}, "error"), ({"status": "stopped", "outcome": "failed"}, "stopped"),
    ({"status": "stopped"}, "stopped"),
])
def test_the_status_of_an_ended_run(said, status):
    assert _snap(_ev("run_end", 1.0, **said))["run"]["status"] == status


def test_a_resume_that_only_the_source_names(tmp_path):
    """Older hooks wrote no ``resume``, and nothing at all on the start of the main agent."""
    begin = [_ev("run_start", 1.0, source="claude-code:startup"), _sub(1.0, "main")]
    resume = [_ev("run_start", 5.0, source="claude-code:resume"), _sub(5.0, "main")]
    for order in permutations([*begin, _ev("run_end", 3.0), *resume, _ev("thinking", 6.0, agent="main", text="x")]):
        snap = _read(tmp_path / "r.jsonl", order)
        assert [(s["start"], s["end"]) for s in snap["run"]["segments"]] == [(1.0, 3.0), (5.0, None)]
        assert snap["run"]["ended"] is None and not snap["capture"]["after_end"] and snap["capture"]["open_at_end"] == 0
        assert _agents(snap)["main"]["status"] == "running"
    for order in permutations([_ev("run_end", 5.0), *resume]):  # the resume comes last here too
        assert _read(tmp_path / "r.jsonl", order)["run"]["ended"] is None
    for order in permutations(resume):
        assert len(_read(tmp_path / "r.jsonl", order)["run"]["segments"]) == 1
    ended = [_sub(1.0), _ev("agent_end", 2.0, agent="sub")]
    assert _agents(_snap(*ended, _sub(3.0, source="x:resume", resume=False)))["sub"]["status"] == "unknown"  # it says no
    assert _agents(_snap(*ended, _sub(3.0, source="x:resume")))["sub"]["status"] == "running"


def test_a_start_and_a_resume_say_where_the_run_came_from():
    evs = [_ev("run_start", 1.0, source="x:startup"), _ev("run_start", 2.0, source="x:compact")]
    assert _snap(*evs)["run"]["source"] == "x:startup"
    assert _snap(*evs, _ev("run_start", 3.0, source="y", resume=True))["run"]["source"] == "y"


def test_an_ignored_agent_end_says_nothing_about_the_parent():
    snap = _snap(_sub(1.0, parent="main"), _ev("agent_end", 2.0, agent="sub"),
                 _ev("agent_end", 3.0, agent="sub", parent="ghost", spawned_by="t"))
    sub = _agents(snap)["sub"]
    assert (sub["parent"], sub["spawned_by"], snap["capture"]["parent_conflicts"]) == ("main", None, 0)
    assert set(_agents(snap)) == {"main", "sub"}


# ---------------------------------------------------------------------- incomplete capture
def test_every_end_without_a_start_is_missing():
    usage = _ev("usage", 1.0, agent="sub", tokens={"in": 1})
    end = _ev("agent_end", 2.0, agent="sub")
    capture = _snap(usage, end)["capture"]
    assert capture["missing"] == 1 and "1 ends without a start" in capture["labels"]
    assert _snap(usage)["capture"]["missing"] == _snap(usage, _sub(1.0), end)["capture"]["missing"] == 0
    step_end = _ev("step_end", 2.0, step="s", agent="main")
    assert _snap(step_end)["capture"]["missing"] == 1
    assert _snap(_call("s", 1.0), step_end)["capture"]["missing"] == 0


def test_orphan_end_is_counted_and_joined_later():
    run = store.load([_ev("run_start", 1.0), _ev("agent_end", 2.0, agent="sub", status="error", summary="broke")])
    snap = run.snapshot()
    assert snap["agents"] == [] and snap["capture"]["missing"] == 1
    assert "1 ends without a start" in snap["capture"]["labels"]
    run.apply(_sub(3.0, parent="main"))
    snap = run.snapshot()
    assert (_agents(snap)["sub"]["status"], _agents(snap)["sub"]["ended"], snap["capture"]["missing"]) == ("error", 2.0, 0)
    assert ("sub", "main", "broke") in [(m.src, m.dst, m.label) for m in run.messages]


def test_orphan_end_is_joined_with_an_agent_that_only_a_step_end_names():
    snap = _snap(_ev("agent_end", 1.0, agent="sub"), _ev("step_end", 2.0, step="s", agent="sub"))
    assert _agents(snap)["sub"]["status"] == "done" and snap["capture"]["missing"] == 2  # neither has a start


def test_open_work_at_the_end_is_marked():
    evs = [_sub(1.0, "main"), _sub(1.0), _call("a", 2.0), _call("b", 2.0),
           _ev("step_start", 2.0, step="c", agent="main", status="queued"),
           _ev("step_end", 3.0, step="a"), _ev("agent_end", 3.0, agent="main")]
    assert _snap(*evs)["capture"]["open_at_end"] == 0
    snap = _snap(*evs, _ev("run_end", 4.0))
    steps = {s["id"]: (s["status"], s["note"], s["duration"]) for s in snap["steps"]}
    assert steps == {"a": ("done", None, 1.0), "b": ("unknown", "no end recorded", None),
                     "c": ("unknown", "no end recorded", None)}
    agents = {a["id"]: (a["status"], a["note"]) for a in snap["agents"]}
    assert agents == {"main": ("done", None), "sub": ("unknown", "no end recorded")}
    assert snap["capture"]["open_at_end"] == 3 and "3 without a recorded end" in snap["capture"]["labels"]
    assert snap["metrics"]["agents_running"] == 0
    assert snap["metrics"]["steps"] == {"queued": 0, "running": 0, "done": 1, "error": 0, "unknown": 2}
    for end in ([_ev("run_end", 4.0)], []):  # a resume does not reopen them
        again = _snap(*evs, *end, _ev("run_start", 5.0, resume=True))
        assert again["capture"]["open_at_end"] == 3 and _agents(again)["sub"]["status"] == "unknown"
        assert {s["id"]: (s["status"], s["note"], s["duration"]) for s in again["steps"]} == steps


def test_work_of_a_resumed_segment_is_open():
    resume = [_ev("run_start", 5.0, resume=True), _sub(5.0, "main", resume=True)]
    evs = [_sub(1.0, "main"), _sub(1.0), _call("old", 2.0), *resume, _call("new", 6.0), _ev("thinking", 7.0, agent="sub", text="x")]
    snap = _snap(*evs)
    assert {s["id"]: s["status"] for s in snap["steps"]} == {"old": "unknown", "new": "running"}
    assert {a["id"]: a["status"] for a in snap["agents"]} == {"main": "running", "sub": "running"}  # both are active again
    assert snap["capture"]["open_at_end"] == 1 and snap["focus"] == "new"
    named = _snap(*evs, _ev("message", 8.0, agent="main", to="other", text="x"))  # has done nothing itself
    assert _agents(named)["other"]["status"] == "running"
    assert _snap(*evs, _ev("step_end", 8.0, step="old"))["steps"][0]["status"] == "done"  # its own end is a recorded one


def test_a_start_takes_no_end_from_a_later_segment(tmp_path):
    def keyed(etype: str, step: str, ts: float) -> dict:
        return _ev(etype, ts, step=step, agent="main", tool="Task", key="k")

    evs = [keyed("step_start", "old", 1.0), _ev("run_start", 3.0, resume=True), keyed("step_start", "new", 4.0),
           keyed("step_end", "x", 5.0), keyed("step_end", "y", 6.0)]
    for order in permutations(evs):
        steps = {s["id"]: (s["status"], s["started"], s["ended"], s["uncertain"]) for s in _read(tmp_path / "r.jsonl", order)["steps"]}
        assert steps == {"old": ("unknown", 1.0, None, False), "new": ("done", 4.0, 5.0, False), "y": ("done", None, 6.0, False)}
    same = [keyed("step_start", "old", 1.0), keyed("step_end", "x", 3.0), _ev("run_start", 3.0, resume=True)]
    assert [s["ended"] for s in _snap(*same)["steps"]] == [3.0]  # an end comes before a resume of the same moment


def test_uncertain_matches_are_counted():
    evs = [{**_call(s, 1.0), "key": "k"} for s in "ab"] + [_ev("step_end", 2.0, step="x", agent="main", key="k")]
    capture = _snap(*evs)["capture"]
    assert capture["uncertain"] == 2 and "2 uncertain matches" in capture["labels"]


def test_usage_after_the_end_is_not_activity():
    ended = [_ev("run_start", 1.0), _ev("run_end", 2.0)]
    quiet = [_ev("usage", 3.0, agent="main", tokens={"in": 1}), _ev("note", 3.0, text="x"), _ev("run_end", 3.0)]
    assert _snap(*ended, *quiet)["capture"]["after_end"] is False
    assert _snap(*ended, _ev("message", 2.0, agent="main", text="x"))["capture"]["after_end"] is False  # the same moment
    assert _snap(*ended, _ev("message", 3.0, agent="main", text="x"))["capture"]["after_end"] is True


# ---------------------------------------------------------------------- order
AGENT_ENDS = [_sub(1.0, parent="main"), _ev("agent_end", 1.0, agent="sub", summary="fine"),
              _ev("agent_end", 1.0, agent="sub", status="error", summary="broken")]
RUN_ENDS = [_ev("run_start", 1.0), _ev("run_end", 1.0), _ev("run_end", 1.0, status="error")]
RESUMED = [_ev("run_end", 1.0), _ev("run_start", 1.0, resume=True), _ev("agent_end", 1.0, agent="main"),
           _sub(1.0, "main", resume=True)]
SUBAGENT = [_ev("agent_end", 1.0, agent="sub", spawned_by="t"), _sub(1.0, spawned_by="t"), _call("t", 1.0, "lead"),
            _ev("step_start", 1.0, step="first", agent="sub", title="x")]


def test_agent_ends_of_one_moment_with_different_summaries(tmp_path):
    ends = [_ev("agent_end", 1.0, agent="sub", **said) for said in ({"summary": "a"}, {"summary": "b"}, {})]
    for chosen, label in ((ends[:2], "done"), ([ends[0], ends[2]], "a"), (ends, "done")):
        for order in permutations([_sub(1.0, parent="main"), *chosen]):
            snap = _read(tmp_path / "r.jsonl", order)
            assert [r["label"] for r in snap["layouts"]["seq"]["rows"]] == ["spawn sub", label]
            assert _agents(snap)["sub"]["status"] == "done"


@pytest.mark.parametrize("evs", [AGENT_ENDS, RUN_ENDS, RESUMED, SUBAGENT],
                         ids=["agent ends", "run ends", "end and resume", "subagent"])
def test_runs_and_agents_at_one_moment_in_every_order(evs, tmp_path):
    for repeated in ([], *([ev] for ev in evs)):  # a repeat changes nothing
        seen = [_read(tmp_path / "r.jsonl", order) for order in permutations([*evs, *repeated])]
        states = [state_of(snap) for snap in seen]
        assert all(one == states[0] for one in states)
        run, agents = states[0]["run"], states[0]["agents"]
        if evs is AGENT_ENDS:
            assert agents["sub"]["status"] == "unknown"
            for snap in seen:
                assert [(r["kind"], r["label"]) for r in snap["layouts"]["seq"]["rows"]] == [
                    ("spawn", "spawn sub"), ("return", "unknown")]
        elif evs is RUN_ENDS:
            assert run["status"] == "unknown" and run["ended"] == 1.0
        elif evs is RESUMED:
            assert run["segments"] == [{"n": 1, "start": 1.0, "end": 1.0}, {"n": 2, "start": 1.0, "end": None}]
            assert (run["status"], run["ended"]) == ("stale", None)  # open, and long ago
            assert agents["main"]["status"] == "running"
        else:
            assert (agents["sub"]["parent"], agents["sub"]["status"]) == ("lead", "done")
            assert all(s["deps"] == ["t"] for snap in seen for s in snap["steps"] if s["id"] == "first")


def test_a_resume_in_any_order_leaves_no_activity_after_the_end(tmp_path):
    evs = [_ev("run_end", 1.0), _ev("run_start", 5.0, resume=True), _sub(5.0, "main", resume=True)]
    for order in permutations(evs):
        assert _read(tmp_path / "r.jsonl", order)["capture"]["after_end"] is False
