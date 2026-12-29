"""Writing events: one append per event, nothing lost or damaged beyond the event that was being written."""

from __future__ import annotations

import asyncio
import errno
import inspect
import io
import json
import math
import os
import random
import re
import stat
import subprocess
import sys
import threading
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

from agentmon import cli, events, llm, paths, sink, tail
from agentmon.hooks import agents
from agentmon.hooks import claude_code as cc
from agentmon.store import Run
from agentmon.tail import RunWatcher

EVENT = {"v": 1, "type": "note", "run": "r", "ts": 1.0, "text": "first"}
FRAME = b'\n{"v": 1, "type": "note", "run": "r", "ts": 1.0, "text": "first"}\n'  # written by hand, not by the code under test


def event_of(writer, i):
    """The whole event number ``i`` of a writer. Its name is repeated to the end, so no two events share any padding."""
    size, name = {10: 300_000, 50: 900_000, 80: 300_000}.get(i % 100) or (50, 4_000, 9_000)[i % 3], f"{writer}-{i}-"
    return {"v": 1, "ts": i, "run": "r", "type": "note", "text": (name * (size // len(name) + 1))[:size]}


# argv: run file, writer number, number of events, go file, ack file
WRITER = inspect.getsource(event_of) + """
import os, sys, time
from pathlib import Path
from agentmon import sink
path, me, count, go = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), Path(sys.argv[4])
ack = os.open(sys.argv[5], os.O_WRONLY | os.O_CREAT | os.O_APPEND)
while not go.exists():
    time.sleep(0.001)
for i in range(count):
    sink.append(event_of(me, i), path)
    os.write(ack, b"%d\\n" % i)
"""


def start_writers(tmp_path, counts):
    return [subprocess.Popen([sys.executable, "-c", WRITER, str(tmp_path / "r.jsonl"), str(n), str(count),
                              str(tmp_path / "go"), str(tmp_path / f"{n}.ack")], stderr=subprocess.PIPE)
            for n, count in enumerate(counts)]


def stop(procs):
    for p in procs:
        p.kill()
        p.communicate()


def name_of(event):
    """``<writer>-<event>-``, after comparing the whole event with what that writer sent."""
    found = re.match(r"(\d+)-(\d+)-", str(event.get("text")))
    same = found is not None and event == event_of(int(found[1]), int(found[2]))
    assert same, f"not the event that was written: {str(event)[:200]}"
    return found[0]


def names_in(path):
    """Names of the events in the file, read without agentmon, and the number of damaged lines."""
    names, damaged = Counter(), 0
    for line in path.read_bytes().split(b"\n"):
        if line.strip():
            try:
                event = json.loads(line)
            except ValueError:
                damaged += 1
            else:
                names[name_of(event)] += 1
    return names, damaged


@pytest.fixture
def client():
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from agentmon import auth
    from agentmon.web import server

    return TestClient(server.create_app(), headers={"Authorization": f"Bearer {auth.load_or_create()}"})


def test_encode_gives_one_framed_line():
    data = sink.encode(EVENT)
    assert data[:1] == data[-1:] == b"\n" and b"\n" not in data[1:-1] and json.loads(data) == json.loads(FRAME) == EVENT


@pytest.mark.parametrize("cut", range(len(FRAME) + 1))
def test_a_write_cut_at_any_byte_costs_at_most_its_own_event(tmp_path, cut):
    path, data = tmp_path / "r.jsonl", FRAME
    path.write_bytes(data[:cut])
    sink.append(events.make("note", "r", text="second"), path)
    w = RunWatcher(path)
    w.poll()
    complete = cut >= len(data) - 1  # only the final line break may be missing
    assert [e["text"] for e in w.run.log] == (["first", "second"] if complete else ["second"])
    assert w.skipped == (0 if complete or cut <= 1 else 1)


def test_parallel_writers_lose_nothing_and_a_live_reader_sees_each_event_once(tmp_path, monkeypatch):
    path, apply, seen = tmp_path / "r.jsonl", Run.apply, Counter()

    def counting(run, event):
        seen[name_of(event)] += 1
        return apply(run, event)

    monkeypatch.setattr(Run, "apply", counting)
    monkeypatch.setattr("agentmon.store.LOG_LIMIT", 10_000)  # so the log of a run holds every event
    procs, live = start_writers(tmp_path, [100] * 12), RunWatcher(path)
    try:
        (tmp_path / "go").touch()
        deadline = time.monotonic() + 120
        while any(p.poll() is None for p in procs):
            assert time.monotonic() < deadline, "the writers did not finish"
            live.poll()
            time.sleep(0.002)
        assert [p.returncode for p in procs] == [0] * 12, [p.stderr.read()[-300:] for p in procs]
    finally:
        stop(procs)
    live.poll()
    # The final run, not the calls of apply: late events are applied again when the run is rebuilt.
    seen_live = Counter(name_of({"v": 1, "run": "r", **{key: entry[key] for key in ("ts", "type", "text")}})
                        for entry in live.run.log)
    seen.clear()
    fresh = RunWatcher(path)
    fresh.poll()
    want = Counter(f"{n}-{i}-" for n in range(12) for i in range(100))
    assert names_in(path) == (want, 0)
    assert seen == want and fresh.skipped == 0
    assert seen_live == want and live.skipped == 0


def test_an_event_added_during_a_poll_is_read_once(tmp_path, monkeypatch):
    path, real, applied, apply = tmp_path / "r.jsonl", os.stat, [], Run.apply
    sink.append(EVENT, path)
    w = RunWatcher(path)

    def stat_then_append(*args, **kw):
        st = real(*args, **kw)
        monkeypatch.setattr(tail.os, "stat", real)
        sink.append({**EVENT, "text": "second"}, path)
        os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))  # clocks can be too coarse to differ
        return st

    monkeypatch.setattr(Run, "apply", lambda run, event: (applied.append(event["text"]), apply(run, event)))
    monkeypatch.setattr(tail.os, "stat", stat_then_append)
    w.poll()
    w.poll()
    assert applied == ["first", "second"]


def test_blank_lines_do_not_count_toward_the_lines_searched_for_a_title():
    path = paths.run_file("t")
    path.parent.mkdir(parents=True)
    start = json.dumps({"type": "run_start", "run": "t", "title": "Found"}).encode()
    path.write_bytes(b"\n \n{\n" * 19 + start + b"\n")
    assert tail.list_runs()[0].title == "Found"
    path.write_bytes(b"\n \n{\n" * 20 + start + b"\n")
    assert tail.list_runs()[0].title is None


def test_killed_writers_damage_at_most_their_own_event(tmp_path):
    procs = start_writers(tmp_path, [100_000] * 6 + [100] * 6)  # the first six only end by being killed
    try:
        (tmp_path / "go").touch()
        deadline = time.monotonic() + 60
        while not all((tmp_path / f"{n}.ack").exists() and (tmp_path / f"{n}.ack").stat().st_size for n in range(6)):
            assert time.monotonic() < deadline, "the writers did not start"
            time.sleep(0.005)
        for p in procs[:6]:
            time.sleep(random.uniform(0, 0.1))
            assert p.poll() is None
            p.kill()
        for p in procs[6:]:
            assert p.wait(timeout=60) == 0
    finally:
        stop(procs)
    names, damaged = names_in(tmp_path / "r.jsonl")
    acked = [f"{n}-{i}-" for n in range(12) for i in (tmp_path / f"{n}.ack").read_text().split("\n")[:-1]]
    assert len(acked) >= 606 and [a for a in acked if names[a] != 1] == []
    assert max(names.values()) == 1 and damaged <= 6


def test_a_batch_whose_last_event_is_too_large_writes_nothing(client):
    # The body stays below its own limit: each 1e15 is stored as 1000000000000000.0.
    body = (b'[{"type": "note", "run": "b", "text": "small"}, {"type": "note", "run": "b", "text": "large", "n": ['
            + b",".join([b"1e15"] * 100_000) + b"]}]")
    res = client.post("/api/events", content=body, headers={"content-type": "application/json"})
    assert res.status_code == 400 and res.json()["code"] == "too_large" and res.json()["error"].startswith("event 1:")
    assert not paths.run_file("b").exists()


def test_append_many_writes_nothing_if_one_is_refused():
    with pytest.raises(events.EventError):
        sink.append_many([EVENT, {**EVENT, "text": "x" * sink.MAX_EVENT}])
    assert not paths.run_file("r").exists()
    sink.append_many([EVENT, {**EVENT, "text": "second"}])
    assert [json.loads(x)["text"] for x in paths.run_file("r").read_bytes().split(b"\n") if x] == ["first", "second"]


def test_each_event_goes_to_the_file_of_the_run_in_its_bytes():
    first = {**EVENT, "run": "a"}

    class Renames:
        def __str__(self):  # runs while the bytes of an event are made
            first["run"] = "b"
            return "x"

    sink.append_many([first, {**EVENT, "run": "c", "extra": Renames()}])
    assert [e["run"] for e in stored("a")] == ["a"] and stored("b") == []
    first.update(run="a", extra=Renames())
    sink.append(first)
    assert [e["run"] for e in stored("a")] == ["a", "a"] and stored("b") == []


def test_short_write_is_not_confirmed(tmp_path, monkeypatch):
    real, calls = os.write, []

    def half(fd, data):
        calls.append(len(data))
        return real(fd, data[: len(data) // 2])

    monkeypatch.setattr(sink.os, "write", half)
    with pytest.raises(sink.NotConfirmed):
        sink.append(EVENT, tmp_path / "r.jsonl")
    monkeypatch.undo()
    assert len(calls) == 1


def test_invalid_unicode_is_kept(tmp_path):
    path = sink.append({**EVENT, "text": "a\ud800b"}, tmp_path / "r.jsonl")
    w = RunWatcher(path)
    w.poll()
    assert [e["text"] for e in w.run.log] == ["a?b"]


def test_refused_event_creates_no_file(tmp_path):
    path = tmp_path / "new" / "r.jsonl"
    with pytest.raises(events.EventError) as err:
        sink.append({**EVENT, "cost": float("nan")}, path)
    assert err.value.code == "non_finite"
    room = 1_000_000 - len(sink.encode({**EVENT, "text": "x"})) + 1
    assert len(sink.encode({**EVENT, "text": "x" * room})) == 1_000_000  # the largest event that is accepted
    with pytest.raises(events.EventError) as err:
        sink.append({**EVENT, "text": "x" * (room + 1)}, path)
    assert err.value.code == "too_large"
    assert not path.parent.exists()


@pytest.mark.skipif(not Path("/dev/full").exists(), reason="Linux only")
def test_full_disk_raises():
    with pytest.raises(OSError) as err:
        sink.append(EVENT, Path("/dev/full"))
    assert err.value.errno == errno.ENOSPC


def act_like_python_3_10(monkeypatch):
    """There, _winapi.CreateFile hands UTF-8 bytes to a function that expects the system's code page."""
    import _winapi

    real = _winapi.CreateFile

    def ansi(path, *args):
        if not path.isascii():
            raise FileNotFoundError(errno.ENOENT, "path not found", path, 3)
        return real(path, *args)

    monkeypatch.setattr(_winapi, "CreateFile", ansi)
    monkeypatch.setattr(sink, "sys", SimpleNamespace(version_info=(3, 10)), raising=False)


@pytest.mark.parametrize("old_python", [False, pytest.param(True, marks=pytest.mark.skipif(
    sys.platform != "win32", reason="Windows only"))])
def test_the_home_folder_can_have_any_name(tmp_path, monkeypatch, old_python):
    if old_python:
        act_like_python_3_10(monkeypatch)
    monkeypatch.setenv("AGENTMON_HOME", str(tmp_path / "J\u00fcrgen \u65e5\u672c"))
    sink.append(EVENT)
    sink.append({**EVENT, "text": "second"})
    sink.record_failure(paths.run_file("r"), "r", "note", ValueError())
    assert [e["text"] for e in stored("r")] == ["first", "second"]
    assert recorded() == [(named("r"), "r", "note", "ValueError")] and sink.failures(paths.run_file("r")) == 1


@pytest.mark.parametrize("old_python", [False, pytest.param(True, marks=pytest.mark.skipif(
    sys.platform != "win32", reason="Windows only"))])
def test_a_path_with_a_nul_is_refused(tmp_path, monkeypatch, old_python):
    if old_python:
        act_like_python_3_10(monkeypatch)
    with pytest.raises(ValueError, match="embedded null"):
        sink.append(EVENT, tmp_path / "new" / "\u65e5\u672c.jsonl\0.jsonl")
    assert list((tmp_path / "new").iterdir()) == []  # not the file named by the part before the NUL


@pytest.mark.skipif(sys.platform != "win32", reason="Windows only")
@pytest.mark.parametrize("old_python", [False, True])
def test_blocked_file_is_retried_briefly(tmp_path, monkeypatch, old_python):
    import _winapi

    path = tmp_path / "r.jsonl"
    if old_python:
        act_like_python_3_10(monkeypatch)
        path = tmp_path / "\u65e5\u672c.jsonl"

    def hold():  # read access, shared with nobody, OPEN_ALWAYS
        return sink._create_file(str(path), _winapi.GENERIC_READ, 0, 0, 4, 0x80, 0)

    handle, start = hold(), time.perf_counter()
    try:
        with pytest.raises(OSError) as err:
            sink.append(EVENT, path)
        took = time.perf_counter() - start
    finally:
        _winapi.CloseHandle(handle)
    assert err.value.winerror == 32 and took < 0.2 and path.read_bytes() == b""

    # The first wait releases the file. No real timer: on a busy machine it can fire after the 50 ms limit.
    handle = hold()
    released = []
    monkeypatch.setattr(sink.time, "sleep", lambda _: released.append(_winapi.CloseHandle(handle)))
    sink.append(EVENT, path)
    assert len(released) == 1 and json.loads(path.read_bytes()) == EVENT


def test_writers_cannot_read_the_file_they_append_to(tmp_path):
    fd = sink._open_append(tmp_path / "r.jsonl")
    try:
        os.write(fd, b"x")
        os.lseek(fd, 0, os.SEEK_SET)
        with pytest.raises(OSError):
            os.read(fd, 1)
    finally:
        os.close(fd)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows only")
def test_no_handle_stays_open_without_a_descriptor(tmp_path, monkeypatch):
    import _winapi
    import msvcrt

    def refuse(handle, flags):
        raise OSError(errno.EMFILE, "too many open files")

    monkeypatch.setattr(msvcrt, "open_osfhandle", refuse)
    with pytest.raises(OSError) as err:
        sink.append(EVENT, tmp_path / "r.jsonl")
    assert err.value.errno == errno.EMFILE
    # Sharing with nobody only works if no other handle is open.
    _winapi.CloseHandle(_winapi.CreateFile(str(tmp_path / "r.jsonl"), _winapi.GENERIC_READ, 0, 0, 3, 0x80, 0))


def blocked(monkeypatch, code):
    """Every open fails with this Windows error. Returns the list of waits, which take no time."""
    waits = []

    def refuse(*args):
        exc = OSError(errno.EACCES, "blocked")
        exc.winerror = code
        raise exc

    monkeypatch.setattr(sink, "_open_append", refuse)
    monkeypatch.setattr(sink.time, "sleep", waits.append)
    return waits


@pytest.mark.parametrize("code, tries_again", [(32, True), (33, True), (5, False), (None, False)])
def test_only_a_sharing_or_lock_violation_is_retried(tmp_path, monkeypatch, code, tries_again):
    waits = blocked(monkeypatch, code)
    for _ in range(3):  # a long-lived caller: every append may wait again
        waits.clear()
        with pytest.raises(OSError):
            sink.append(EVENT, tmp_path / "r.jsonl")
        assert waits == ([0.005, 0.015, 0.025] if tries_again else [])


def test_all_events_of_a_hook_and_its_failure_log_share_one_wait(monkeypatch):
    waits = blocked(monkeypatch, 32)
    for _ in range(2):  # the next hook may wait again
        waits.clear()
        assert hook(PROMPT) == 0  # three events
        assert waits and sum(waits) <= 0.05
    waits.clear()
    assert cc.run_hook(lambda payload: 1 / 0, io.StringIO(json.dumps(PROMPT))) == 0  # only the log is written
    assert waits and sum(waits) <= 0.05


def test_waits_end_in_time_when_the_system_sleeps_in_coarse_steps(tmp_path, monkeypatch):
    blocked(monkeypatch, 32)
    tick, clock = 1 / 64, [100.0]  # Windows with Python 3.10: the clock and every sleep move in whole ticks

    def sleep(seconds):
        clock[0] = math.ceil((clock[0] + seconds) / tick) * tick

    monkeypatch.setattr(sink.time, "sleep", sleep)
    monkeypatch.setattr(sink.time, "monotonic", lambda: clock[0])
    for _ in range(3):  # each hook, and each append of a long-lived caller, may wait again
        start = clock[0]
        assert hook(PROMPT) == 0
        assert 0 < clock[0] - start <= 0.05
        start = clock[0]
        with pytest.raises(OSError):
            sink.append(EVENT, tmp_path / "r.jsonl")
        assert 0 < clock[0] - start <= 0.05
        clock[0] += 10


def test_no_retry_after_a_wait_that_ended_too_late(tmp_path, monkeypatch):
    real, clock, late, opened = sink._open_append, [100.0], [0.05], []
    blocked(monkeypatch, 32)
    refuse = sink._open_append

    def free_after_the_first_try(*args):
        opened.append(clock[0])
        return (refuse if len(opened) == 1 else real)(*args)

    def sleep(seconds):
        clock[0] += seconds + late[0]

    monkeypatch.setattr(sink, "_open_append", free_after_the_first_try)
    monkeypatch.setattr(sink.time, "sleep", sleep)
    monkeypatch.setattr(sink.time, "monotonic", lambda: clock[0])
    path = tmp_path / "r.jsonl"
    with pytest.raises(OSError) as err:
        sink.append(EVENT, path)  # awake after 55 ms
    assert err.value.winerror == 32 and len(opened) == 1 and not path.exists()
    late[0] = 0.04
    opened.clear()
    sink.append(EVENT, path)  # awake after 45 ms, and an earlier append does not count
    assert len(opened) == 2 and json.loads(path.read_bytes()) == EVENT


PROMPT = {"hook_event_name": "UserPromptSubmit", "session_id": "s", "prompt": "SECRET-PROMPT"}
TOOL = {"hook_event_name": "PreToolUse", "session_id": "s", "tool_name": "Bash", "tool_use_id": "t",
        "tool_input": {"command": "ls"}}
UTF8_TEXT = "Gr\u00f6\u00dfe \u2013 \u65e5\u672c"  # umlauts, a dash and Japanese: wrong in a single-byte code page


def hook(payload, agent="claude"):
    return agents.handle(agent, io.StringIO(json.dumps(payload)))


def named(run, provider=None):
    return f"sessions/{paths.run_file(run, provider).name}"


def stored(run, provider=None):
    path = paths.run_file(run, provider)
    return [json.loads(x) for x in path.read_bytes().split(b"\n") if x] if path.exists() else []


def full_disk_for(monkeypatch, refused):
    real = os.write

    def write(fd, data):
        if refused(data):
            raise OSError(errno.ENOSPC, "SECRET-MESSAGE")
        return real(fd, data)

    monkeypatch.setattr(sink.os, "write", write)


def test_one_failing_event_does_not_cost_the_others(monkeypatch):
    full_disk_for(monkeypatch, lambda data: b'"type":"step_start"' in data)
    assert hook(PROMPT) == 0
    assert [e["type"] for e in stored("s", "claude-code")] == ["message", "step_end"]
    assert sink.failures(paths.run_file("s", "claude-code")) == 1
    assert sink.failures(paths.home() / "sessions" / "s.jsonl") == 0  # the same run id in another folder


def test_failure_line_has_no_content(monkeypatch):
    log = paths.home() / "hook-errors.log"
    log.parent.mkdir(parents=True)
    log.write_bytes(b"--- old time\nTraceback (most recent call last):\n" + b'{"a":' * 100_000 + b"\n")  # ignored

    def broken(payload):
        raise ValueError("SECRET-MESSAGE " + payload["prompt"])

    full_disk_for(monkeypatch, lambda data: b'"type":"message"' in data)
    assert hook(PROMPT) == 0
    assert cc.run_hook(broken, io.StringIO(json.dumps(PROMPT))) == 0
    assert cc.run_hook(broken, io.StringIO("{SECRET-PROMPT")) == 0  # no known run
    text = log.read_bytes()
    assert b"SECRET" not in text
    lines = [json.loads(x) for x in text.split(b"\n") if x.startswith(b'{"ts"')]
    assert [{k: v for k, v in x.items() if k != "ts"} for x in lines] == [
        {"file": named("s", "claude-code"), "run": "s", "type": "message", "error": "OSError 28"},
        {"file": named("s"), "run": "s", "type": None, "error": "ValueError"},
        {"file": None, "run": None, "type": None, "error": "JSONDecodeError"},
    ]
    assert all(x["ts"] for x in lines) and sink.failures(paths.run_file("s")) == sink.failures(paths.run_file("s", "claude-code")) == 1
    sink.record_failure(paths.run_file("s"), "s", "note", events.EventError("SECRET-MESSAGE", "too_large"))
    assert b"EventError too_large" in log.read_bytes() and b"SECRET" not in log.read_bytes()


def recorded():
    lines = (paths.home() / "hook-errors.log").read_bytes().split(b"\n")
    return [(x["file"], x["run"], x["type"], x["error"]) for x in map(json.loads, filter(None, lines))]


def test_failure_line_takes_only_known_codes_and_types():
    path = paths.run_file("s")
    odd = OSError("SECRET", "SECRET")
    odd.winerror = "SECRET"
    both = OSError(errno.ENOSPC, "SECRET")
    both.winerror = "SECRET"
    for etype, exc in [("SECRET", odd), (["SECRET"], both), ("note", events.EventError("x", "SECRET")),
                       ("note", events.EventError("x", ["SECRET"])), ("note", events.EventError("x", "bad_ts"))]:
        sink.record_failure(path, "s", etype, exc)
    assert recorded() == [(named("s"), "s", etype, error) for etype, error in [
        (None, "OSError"), (None, "OSError 28"), ("note", "EventError"), ("note", "EventError"),
        ("note", "EventError bad_ts")]]
    assert sink.failures(path) == 5


@pytest.mark.parametrize("bad", [{"type": "note", "text": "x"}, {"type": "note", "run": ["x"], "text": "x"}, "text", None])
def test_a_malformed_event_does_not_cost_the_following_ones(bad):
    good = {**EVENT, "run": "s"}
    assert cc.run_hook(lambda payload: [good, bad, good], io.StringIO(json.dumps(PROMPT))) == 0
    assert stored("s") == [good, good]
    assert len(recorded()) == 1 and recorded()[0][3].startswith("EventError ")


@pytest.mark.parametrize("bad, run", [(["x"], "s"), (7, "s"), ("", "s"), (" ", "s"), ("a", "a")])
def test_a_failure_is_noted_for_the_session_if_the_event_names_no_run(monkeypatch, bad, run):
    full_disk_for(monkeypatch, lambda data: b'"error"' not in data)
    assert cc.run_hook(lambda payload: [{**EVENT, "run": bad}], io.StringIO(json.dumps(PROMPT))) == 0
    assert [x[:3] for x in recorded()] == [(named(run), run, "note")]
    assert sink.failures(paths.run_file(run)) == 1


def test_failures_counts_complete_records_only():
    path = paths.run_file("s")
    sink.record_failure(path, "s", "note", OSError(errno.ENOSPC, "full"))
    log = paths.home() / "hook-errors.log"
    whole = json.loads(log.read_bytes())
    wrong = [{"file": whole["file"]}, *({k: v for k, v in whole.items() if k != key} for key in whole),
             *({**whole, key: 1} for key in whole)]
    log.write_bytes(b"\n".join(json.dumps(x).encode() for x in [*wrong, whole]))
    assert sink.failures(path) == 1


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX modes")
def test_the_failure_log_is_private_in_a_new_home_folder():
    sink.record_failure(None, None, None, ValueError())
    log = paths.home() / "hook-errors.log"
    assert [stat.S_IMODE(p.stat().st_mode) for p in (paths.home(), log)] == [0o700, 0o600]


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX modes")
def test_an_older_failure_log_becomes_private(tmp_path):
    log, other = paths.home() / "hook-errors.log", tmp_path / "other"
    log.parent.mkdir(parents=True)
    for file in (log, other):
        file.write_bytes(b"")
        os.chmod(file, 0o644)
    sink.record_failure(None, None, None, ValueError())
    assert stat.S_IMODE(log.stat().st_mode) == 0o600 and len(recorded()) == 1
    log.unlink()
    log.symlink_to(other)
    sink.record_failure(None, None, None, ValueError())
    assert stat.S_IMODE(other.stat().st_mode) == 0o644  # not agentmon's own file


@pytest.mark.parametrize("kind", ["symlink", "symlink to nothing", "hard link"])
def test_a_linked_failure_log_is_never_written(tmp_path, kind):
    log, other = paths.home() / "hook-errors.log", tmp_path / "other"
    log.parent.mkdir(parents=True)
    if kind != "symlink to nothing":
        other.write_bytes(b"mine\n")
        os.chmod(other, 0o644)
    try:
        os.link(other, log) if kind == "hard link" else log.symlink_to(other)
    except OSError:
        pytest.skip("this account may not create symlinks")
    before = other.stat().st_mode if other.exists() else None
    sink.record_failure(paths.run_file("r"), "r", "note", ValueError())
    assert sink.failures(paths.run_file("r")) is None
    if before is None:
        assert not other.exists()
    else:
        assert other.read_bytes() == b"mine\n" and other.stat().st_mode == before


def test_failures_reads_the_log_that_was_checked(tmp_path, monkeypatch):
    path, log, other, real = paths.run_file("r"), paths.home() / "hook-errors.log", tmp_path / "other", os.fstat
    sink.record_failure(path, "r", "note", ValueError())
    other.write_bytes(log.read_bytes() * 3)

    def check_then_replace(fd):
        info = real(fd)
        monkeypatch.setattr(sink.os, "fstat", real)
        os.replace(log, tmp_path / "checked")
        os.link(other, log)
        return info

    monkeypatch.setattr(sink.os, "fstat", check_then_replace)
    assert sink.failures(path) == 1
    assert os.path.samefile(other, log)  # the log was replaced


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX modes")
def test_a_failure_log_that_cannot_be_made_private_is_not_used(monkeypatch):
    log = paths.home() / "hook-errors.log"
    log.parent.mkdir(parents=True)
    log.write_bytes(b"")
    os.chmod(log, 0o644)

    def refuse(*args):
        raise PermissionError(errno.EPERM, "not the owner")

    monkeypatch.setattr(sink.os, "fchmod", refuse)
    sink.record_failure(paths.run_file("r"), "r", "note", ValueError())
    assert log.read_bytes() == b"" and sink.failures(paths.run_file("r")) is None


def test_failures_is_unknown_when_the_log_is_a_folder():
    (paths.home() / "hook-errors.log").mkdir(parents=True)
    assert sink.failures(paths.run_file("r")) is None


@pytest.mark.skipif(sys.platform == "win32" or os.geteuid() == 0, reason="needs POSIX rights and no root")  # CI runs it
def test_failures_is_unknown_when_the_folder_cannot_be_written():
    paths.home().mkdir(parents=True)
    os.chmod(paths.home(), 0o500)
    try:
        assert sink.failures(paths.run_file("r")) is None
    finally:
        os.chmod(paths.home(), 0o700)


@pytest.mark.skipif(getattr(os, "geteuid", lambda: 1)() == 0, reason="root may write a read-only file")
def test_failures_is_unknown_when_the_log_is_read_only():  # it can be read, but new failures would be missed
    log = paths.home() / "hook-errors.log"
    log.parent.mkdir(parents=True)
    log.write_bytes(b"")
    os.chmod(log, 0o400)
    try:
        assert sink.failures(paths.run_file("r")) is None
    finally:
        os.chmod(log, 0o600)


def test_a_full_disk_is_counted_if_the_log_can_be_written(monkeypatch):
    full_disk_for(monkeypatch, lambda data: b'"error"' not in data)  # the run file only
    assert hook(TOOL) == 0
    assert sink.failures(paths.run_file("s", "claude-code")) == 1 and stored("s", "claude-code") == []
    full_disk_for(monkeypatch, lambda data: True)  # the log as well
    assert hook(TOOL) == 0
    sink.record_failure(paths.run_file("s", "claude-code"), "s", "note", OSError(errno.ENOSPC, "full"))  # never raises
    assert sink.failures(paths.run_file("s", "claude-code")) == 1


@pytest.mark.parametrize("agent, answer", [("claude", ""), ("codex", "{}")])
def test_hook_exits_0_when_the_home_folder_cannot_be_written(tmp_path, monkeypatch, capsys, agent, answer):
    (tmp_path / "plain").write_bytes(b"")
    monkeypatch.setenv("AGENTMON_HOME", str(tmp_path / "plain" / "home"))
    assert hook(TOOL, agent) == 0
    assert capsys.readouterr().out == answer
    assert sink.failures(paths.run_file("s")) is None


def agentmon(args, data, encoding="cp1252"):
    """Run agentmon in a process whose standard input and output are not UTF-8 by default."""
    env = {**os.environ, "PYTHONUTF8": "0", "PYTHONIOENCODING": encoding}
    env.pop("AGENTMON_DISABLE", None)
    done = subprocess.run([sys.executable, *args], input=data, env=env, capture_output=True, check=False)
    assert done.returncode == 0, done.stderr[-500:]
    return done.stdout


def test_hook_input_is_utf8_in_any_locale():
    agentmon(["-m", "agentmon", "hook"], json.dumps({**PROMPT, "prompt": UTF8_TEXT}, ensure_ascii=False).encode("utf-8"))
    assert stored("s", "claude-code")[0]["text"] == UTF8_TEXT


@pytest.mark.parametrize("encoding", ["cp1252", "utf-8-sig", "utf-16"])
@pytest.mark.parametrize("agent, answer", [("claude", b""), ("codex", b"{}"), ("gemini", b"{}")])
def test_hook_answer_is_the_same_bytes_in_any_encoding(agent, answer, encoding):
    assert agentmon(["-m", "agentmon", "hook", "--agent", agent], json.dumps(TOOL).encode(), encoding) == answer


def test_hook_answers_on_a_text_only_stdout(monkeypatch):
    out = io.StringIO()
    monkeypatch.setattr(sys, "stdout", out)
    assert hook(TOOL, "codex") == 0
    assert sys.stdout is out and out.getvalue() == "{}"


def test_emit_reads_utf8_from_stdin():
    line = json.dumps({"type": "note", "text": UTF8_TEXT}, ensure_ascii=False).encode("utf-8")
    agentmon(["-m", "agentmon", "emit", "-", "--run", "s"], line + b"\r\n\r\n")
    assert [e["text"] for e in stored("s")] == [UTF8_TEXT]


def test_hook_does_not_load_modules_it_does_not_need():
    code = ("import sys; from agentmon import cli; cli.main(['hook']); "
            "print([m for m in ('traceback', 'shlex', 'ctypes') if m in sys.modules])")
    assert agentmon(["-c", code], json.dumps(TOOL).encode()).strip() == b"[]"
    assert [e["type"] for e in stored("s", "claude-code")] == ["step_start"]


ANSWER = {"choices": [{"message": {"content": "SECRET-ANSWER"}}], "usage": {"prompt_tokens": 1, "completion_tokens": 1}}


def watched(create, **kw):
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    return llm.watch(client, **kw).chat.completions.create


def test_llm_notes_a_failed_write_and_still_returns_the_answer(monkeypatch):
    full_disk_for(monkeypatch, lambda data: b'"type":"step_start"' in data)
    ask = {"model": "m", "messages": [{"role": "user", "content": "SECRET-PROMPT"}]}
    assert watched(lambda **kw: ANSWER, run="s")(**ask) is ANSWER
    assert [e["type"] for e in stored("s")] == ["run_start", "agent_start", "step_end", "usage"]
    assert recorded() == [(named("s"), "s", "step_start", "OSError 28")]
    assert sink.failures(paths.run_file("s")) == 1 and sink.failures(paths.run_file("other")) == 0

    def fail(**kw):
        raise ConnectionError("from the provider")

    full_disk_for(monkeypatch, lambda data: True)  # the log as well
    with pytest.raises(ConnectionError, match="from the provider"):
        watched(fail, run="s")(**ask)


def test_llm_notes_a_refused_event_because_nobody_else_hears_of_it():
    assert watched(lambda **kw: ANSWER, run="s", agent="")(messages=[]) is ANSWER
    assert recorded() == [(named("s"), "s", etype, "EventError missing_field")
                          for etype in ("agent_start", "step_start", "usage")]
    assert [e["type"] for e in stored("s")] == ["run_start", "step_end"]


class NoText:
    def __str__(self):
        raise RuntimeError("SECRET-MESSAGE")


def nested():
    value = []
    for _ in range(200_000):
        value = [value]
    return value


@pytest.mark.parametrize("content, error", [([NoText()], "RuntimeError"), (nested(), "RecursionError")],
                         ids=["no text", "nested"])
def test_llm_notes_a_step_start_that_cannot_be_built(content, error):
    assert watched(lambda **kw: ANSWER, run="s")(messages=[{"content": content}]) is ANSWER
    assert recorded() == [(named("s"), "s", "step_start", error)]
    assert [e["type"] for e in stored("s")] == ["run_start", "agent_start", "step_end", "usage"]


@pytest.mark.parametrize("kind", ["plain", "awaited"])
@pytest.mark.parametrize("answer, error", [
    ({"choices": [{"message": {"content": [{"type": "text", "text": "SECRET-ANSWER"}]}}]}, "AttributeError"),
    ({"choices": [], "usage": {"prompt_tokens": "SECRET-ANSWER"}}, "ValueError"),
    ({"choices": {"SECRET-ANSWER": 1}}, "KeyError"),
], ids=["parts", "usage", "choices"])
def test_llm_notes_a_step_end_that_cannot_be_built(answer, error, kind):
    async def later():
        return answer

    result = watched(lambda **kw: later() if kind == "awaited" else answer, run="s")(messages=[])
    assert (asyncio.run(result) if kind == "awaited" else result) is answer
    assert recorded() == [(named("s"), "s", "step_end", error)]
    assert [e["type"] for e in stored("s")] == ["run_start", "agent_start", "step_start"]


def test_llm_notes_a_streamed_step_end_that_cannot_be_built():
    chunks = [{"choices": [], "usage": {"prompt_tokens": "SECRET-ANSWER"}}]
    assert list(watched(lambda **kw: iter(chunks), run="s")(messages=[], stream=True)) == chunks
    assert recorded() == [(named("s"), "s", "step_end", "ValueError")]


class OddError(Exception):
    @property
    def status_code(self):
        raise RuntimeError("SECRET-MESSAGE")


@pytest.mark.parametrize("kind", ["plain", "awaited", "streamed"])
def test_llm_raises_the_providers_error_even_if_it_cannot_be_summed_up(kind):
    error = OddError("from the provider")

    def fail(**kw):
        raise error

    async def fail_later():
        raise error

    def chunks():
        yield {"choices": []}
        raise error

    create = {"plain": fail, "awaited": lambda **kw: fail_later(), "streamed": lambda **kw: chunks()}[kind]
    with pytest.raises(OddError) as caught:
        result = watched(create, run="s")(messages=[], stream=kind == "streamed")
        asyncio.run(result) if kind == "awaited" else list(result)
    assert caught.value is error
    assert recorded() == [(named("s"), "s", "step_end", "RuntimeError")]
    assert [e["type"] for e in stored("s")] == ["run_start", "agent_start", "step_start"]


def test_an_llm_event_and_its_failure_line_share_one_wait(monkeypatch):
    waits = blocked(monkeypatch, 32)
    llm._Watch("s", "a", None).emit("note", text="x")
    assert waits and sum(waits) <= 0.05


def test_web_notes_a_failed_write_for_its_own_file_only(client, monkeypatch):
    full_disk_for(monkeypatch, lambda data: b'"run":"b"' in data)
    batch = [{"type": "note", "run": run, "text": "SECRET-TEXT"} for run in ("a", "b")]
    res = client.post("/api/events", json=batch)  # raises whatever leaves the app: uvicorn would print its message
    assert res.status_code == 500 and res.json() == {"error": "the events could not be confirmed as stored"}
    assert len(stored("a")) == 1 and recorded() == [(named("b"), "b", "note", "OSError 28")]
    assert sink.failures(paths.run_file("a")) == 0 and sink.failures(paths.run_file("b")) == 1
    assert client.post("/api/events", json=[batch[0], {"type": "nope", "run": "a"}]).status_code == 400
    assert sink.failures(paths.run_file("a")) == 0  # refused and answered: no write was tried


@pytest.mark.parametrize("short", [False, True])
def test_emit_notes_a_failed_write_and_says_so(monkeypatch, capsys, short):
    if short:
        real = os.write
        monkeypatch.setattr(sink.os, "write", lambda fd, data: real(fd, data if b'"error"' in data else data[:9]))
    else:
        full_disk_for(monkeypatch, lambda data: b'"error"' not in data)
    # A field can replace the type: the event's own type is noted.
    assert cli.main(["emit", "run_start", "--run", "s", "--set", "type=note", "--set", "text=SECRET-TEXT", "-v"]) == 1
    out, err = capsys.readouterr()
    assert out == "" and err.startswith("not confirmed: ") and err.count("\n") == 1 and "SECRET" not in err
    assert recorded() == [(named("s"), "s", "note", "NotConfirmed" if short else "OSError 28")]
    assert sink.failures(paths.run_file("s")) == 1


def test_a_refused_single_emit_is_reported_but_not_noted():
    assert cli.main(["emit", "step_start", "--run", "s"]) == 2
    assert not (paths.home() / "hook-errors.log").exists()


def test_emit_from_stdin_notes_a_failed_write_and_goes_on(monkeypatch, capsys):
    full_disk_for(monkeypatch, lambda data: b'"run":"b"' in data)
    lines = [{"type": "note", "run": run, "text": f"SECRET-{i}"} for i, run in enumerate("aba")]
    monkeypatch.setattr(sys, "stdin", io.StringIO("\n".join(map(json.dumps, lines))))
    assert cli.main(["emit", "-"]) == 1
    assert [e["text"] for e in stored("a")] == ["SECRET-0", "SECRET-2"] and stored("b") == []
    assert recorded() == [(named("b"), "b", "note", "OSError 28")]
    assert sink.failures(paths.run_file("a")) == 0 and sink.failures(paths.run_file("b")) == 1
    err = capsys.readouterr().err
    assert err.startswith("not confirmed: ") and err.count("\n") == 1 and "SECRET" not in err
    monkeypatch.setattr(sys, "stdin", io.StringIO('{"type": "nope", "run": "a"}\n'))
    assert cli.main(["emit", "-"]) == 1
    assert sink.failures(paths.run_file("a")) == 0  # refused and reported: no write was tried


@pytest.mark.parametrize("ts", ["1766966400000", "549755813888", "1e300", "1" + "0" * 400, "[1]",
                                '"9999-12-31T23:59:59-05:00"', '"0001-01-01T00:30:00Z"'])
def test_emit_refuses_a_ts_that_is_no_date(monkeypatch, capsys, ts):
    assert cli.main(["emit", "note", "--run", "s", "--set", "text=x", "--set", f"ts={ts}"]) == 2
    lines = [f'{{"type": "note", "text": "bad", "ts": {ts}}}', '{"type": "note", "text": "good", "ts": 1766966400}']
    monkeypatch.setattr(sys, "stdin", io.StringIO("\n".join(lines)))
    assert cli.main(["emit", "-", "--run", "s"]) == 1
    assert [e["text"] for e in stored("s")] == ["good"]
    first, second = capsys.readouterr().err.splitlines()
    assert first.startswith("invalid event: ") and second.startswith("skipped: ")
    assert not (paths.home() / "hook-errors.log").exists()  # no write was tried


def test_emit_takes_the_same_ts_as_emit_from_stdin(monkeypatch):
    ts = "2026-01-02T03:04:05.000Z"
    assert cli.main(["emit", "note", "--run", "s", "--set", "text=x", "--set", f"ts={ts}"]) == 0
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps({"type": "note", "text": "x", "ts": ts})))
    assert cli.main(["emit", "-", "--run", "s"]) == 0
    assert [e["ts"] for e in stored("s")] == [ts, ts]


def test_emit_from_stdin_keeps_an_iso_ts_as_it_was_sent():
    ts = "2026-01-02T03:04:05+05:00"
    agentmon(["-m", "agentmon", "emit", "-", "--run", "s"], json.dumps({"type": "note", "text": "x", "ts": ts}).encode())
    assert [e["ts"] for e in stored("s")] == [ts]


def test_emit_from_stdin_exits_1_when_nobody_reads_stderr():
    unread, stderr = os.pipe()
    os.close(unread)
    try:
        done = subprocess.run([sys.executable, "-m", "agentmon", "emit", "-", "--run", "s"], stderr=stderr, check=False,
                              input=b'{"type": "nope"}\n{"type": "nope"}\n{"type": "note", "text": "good"}\n')
    finally:
        os.close(stderr)
    assert done.returncode == 1 and [e["text"] for e in stored("s")] == ["good"]


class Unwritable(io.StringIO):
    def write(self, text):
        raise OSError(errno.EPIPE, "nobody reads this")


@pytest.mark.parametrize("number", [errno.ENOSPC, "SECRET", 10**30])
@pytest.mark.parametrize("stderr", [io.StringIO, Unwritable])
def test_emit_from_stdin_goes_on_whatever_the_error_or_stderr(monkeypatch, number, stderr):
    real, err = sink.append, stderr()

    def append(event):
        if event["text"] == "lost":
            raise OSError(number, "SECRET-MESSAGE")
        return real(event)

    monkeypatch.setattr(sink, "append", append)
    monkeypatch.setattr(sys, "stderr", err)
    lines = ['{"type": "note", "text": "lost"}', '{"type": "nope"}', '{"type": "note", "text": "good"}']
    monkeypatch.setattr(sys, "stdin", io.StringIO("\n".join(lines)))
    assert cli.main(["emit", "-", "--run", "s"]) == 1
    assert [e["text"] for e in stored("s")] == ["good"]
    assert len(recorded()) == 1 and "SECRET" not in err.getvalue()
    if stderr is io.StringIO:
        assert [line.split(":")[0] for line in err.getvalue().splitlines()] == ["not confirmed", "skipped"]
