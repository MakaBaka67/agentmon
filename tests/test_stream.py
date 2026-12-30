"""When the live stream sends a snapshot, and how many streams there can be."""

from __future__ import annotations

import asyncio
import json
import os
from types import SimpleNamespace

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

import webclients  # noqa: E402

from agentmon import events, paths, sink, store  # noqa: E402
from agentmon.web import server  # noqa: E402
from agentmon.web.auth import COOKIE, VIEW_HOST  # noqa: E402

START = 1_800_000_000.0  # time of day when a stream opens


@pytest.fixture
def play(monkeypatch):
    """Runs a stream on an invented clock and returns its frames as (seconds since the start, name, data).

    ``todo`` maps a time to what happens then. Every poll takes place at a multiple of ``POLL_INTERVAL``.
    """
    clock = SimpleNamespace(now=0.0)

    async def sleep(seconds: float) -> None:
        clock.now += seconds

    monkeypatch.setattr(server, "time", SimpleNamespace(monotonic=lambda: 1000 + clock.now))
    monkeypatch.setattr(server, "asyncio", SimpleNamespace(sleep=sleep))
    monkeypatch.setattr(store, "time", SimpleNamespace(time=lambda: START + clock.now))

    def go(run: str, until: float, todo: dict | None = None, **kw) -> list[tuple[float, str, dict]]:
        left = dict(todo or {})

        async def disconnected() -> bool:
            for at in [t for t in left if t <= clock.now]:
                left.pop(at)()
            return clock.now > until

        async def collect() -> list:
            out = []
            async for frame in server.stream_snapshots(run, disconnected, **kw):
                if not frame.startswith(":"):
                    name, data = frame.strip().split("\n", 1)
                    out.append((clock.now, name.removeprefix("event: "), json.loads(data.removeprefix("data: "))))
            return out
        return asyncio.run(collect())
    return go


def _start(run: str = "r", age: float = 0.0):
    """An open run whose only event is ``age`` seconds old when the stream opens."""
    return sink.append(events.make("run_start", run, ts=START - age))


def _note(text: str, run: str = "r"):
    return lambda: sink.append(events.make("note", run, ts=START, text=text))


def _damage(path):
    def write():
        with open(path, "ab") as fh:
            fh.write(b"{broken\n")
    return write


def _times(frames) -> list[float]:
    return [at for at, _, _ in frames]


def _texts(frame) -> list[str]:
    return [e["text"] for e in frame[2]["log"] if e["type"] == "note"]


# ------------------------------------------------------------------ when to send
def test_a_silent_open_run_sends_nothing_more(play):
    _start()
    frames = play("r", 3 * server.MIN_INTERVAL)
    assert _times(frames) == [0] and frames[0][2]["run"]["status"] == "running"


def test_two_quick_changes_send_one_frame_now_and_one_after_the_interval(play):
    _start()
    frames = play("r", 10, {5: _note("first"), 5.25: _note("second")})
    assert _times(frames) == [0, 5, 6]
    assert _texts(frames[1]) == ["first"] and _texts(frames[2]) == ["first", "second"]


def test_the_interval_can_be_chosen(play):
    _start()
    assert _times(play("r", 10, {5: _note("first"), 5.25: _note("second")}, min_interval=3)) == [0, 5, 8]


def test_a_run_that_becomes_stale_sends_one_frame(play):
    _start(age=store.STALE_AFTER - 5)
    frames = play("r", 10)
    assert [(at, f["run"]["status"]) for at, _, f in frames] == [(0, "running"), (5.25, "stale")]


def test_becoming_stale_right_after_a_frame_waits_for_the_interval(play):
    path = _start(age=store.STALE_AFTER - 5)
    frames = play("r", 10, {5: _damage(path)})  # a damaged line is a change, but no sign of life
    assert [(at, f["run"]["status"]) for at, _, f in frames] == [(0, "running"), (5, "running"), (6, "stale")]


def test_switching_to_a_newer_run_right_after_a_frame_waits_for_the_interval(play):
    os.utime(_start(), (START, START))

    def newer():
        os.utime(_start("newer"), (START * 2, START * 2))  # the note below gives the first file the real time

    frames = play("latest", 10, {1.5: _note("first"), 1.75: newer})
    assert [(at, f["run"]["id"]) for at, _, f in frames] == [(0, "r"), (1.5, "r"), (2.5, "newer")]


def _newest(run: str) -> None:
    os.utime(_start(run), (START * 2, START * 2))  # a note gives its file the real time, which is earlier


def test_a_held_back_change_is_sent_before_switching_to_a_newer_run(play):
    os.utime(_start(), (START, START))
    frames = play("latest", 10, {4.5: _note("first"), 4.75: _note("last"), 5: lambda: _newest("newer")})
    assert [(at, f["run"]["id"]) for at, _, f in frames] == [(0, "r"), (4.5, "r"), (5.5, "r"), (6.5, "newer")]
    assert _texts(frames[2]) == ["first", "last"]


def test_a_change_just_before_the_switch_is_sent_too(play):
    old, seen = _start(), []

    def resolve(_run):
        seen.append(1)
        if len(seen) == 4:  # after the old file was read, before the newer one is found
            _note("last")()
            _start("newer")
        return old if len(seen) < 4 else paths.run_file("newer")

    frames = play("latest", 10, resolve=resolve)
    assert [f["run"]["id"] for _, _, f in frames] == ["r", "r", "newer"] and _texts(frames[1]) == ["last"]
    assert frames[2][0] - frames[1][0] >= server.MIN_INTERVAL


def test_a_run_right_after_the_empty_frame_waits_for_the_interval(play):
    frames = play("latest", 5, {0.25: _start})
    assert [(at, name) for at, name, _ in frames] == [(0, "empty"), (1, "snapshot")]


def test_an_empty_frame_right_after_a_snapshot_waits_for_the_interval(play):
    path = _start()
    frames = play("latest", 10, {4.75: _note("last"), 5: path.unlink})
    assert [(at, name) for at, name, _ in frames] == [(0, "snapshot"), (4.75, "snapshot"), (5.75, "empty")]


def test_an_unconfirmed_write_alone_sends_a_frame(play):
    path = _start()
    frames = play("r", 10, {5: lambda: sink.record_failure(path, "r", "note", OSError(28, "invented"))})
    assert [(at, f["capture"]["unconfirmed"]) for at, _, f in frames] == [(0, 0), (5, 1)]


def test_a_bad_line_does_not_end_the_stream(play):
    path = _start()
    frames = play("r", 10, {3: _damage(path), 6: _note("after")})
    assert [(at, f["capture"]["damaged"]) for at, _, f in frames] == [(0, 0), (3, 1), (6, 1)]
    assert _texts(frames[-1]) == ["after"]


# ------------------------------------------------------------------ how many
class Connection:
    """One GET of /api/stream, straight to the app: the test client only returns when a stream is over."""

    def __init__(self, client, spec: str = "2.3", gone: bool = False):  # uvicorn announces 2.3
        self.status, self.body, self.answered, self.closed = None, b"", asyncio.Event(), asyncio.Event()
        self.gone = gone  # left before the first byte
        if gone:
            self.closed.set()
        scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": spec}, "http_version": "1.1",
                 "method": "GET", "scheme": "http", "path": "/api/stream", "raw_path": b"/api/stream",
                 "root_path": "", "query_string": b"", "client": None, "server": None,
                 "headers": [(b"host", VIEW_HOST.encode()), (b"cookie", f"{COOKIE}={client.cookies[COOKIE]}".encode())]}
        self.task = asyncio.ensure_future(client.app(scope, self._receive, self._send))

    async def _receive(self) -> dict:
        await self.closed.wait()
        return {"type": "http.disconnect"}

    async def _send(self, message: dict) -> None:
        if self.gone:
            raise OSError("the client is gone")
        self.status = message.get("status", self.status)
        self.body += message.get("body", b"")
        if self.body:
            self.answered.set()

    async def open(self) -> int:
        await asyncio.wait_for(self.answered.wait(), 5)
        return self.status

    async def close(self) -> None:
        self.closed.set()
        await asyncio.wait_for(asyncio.wait([self.task]), 5)


@pytest.mark.parametrize("spec", ["2.3", "2.4"])  # Starlette notices in two ways that a client is gone
def test_the_21st_connection_is_refused_until_one_closes(spec):
    client = webclients.viewer()

    async def go():
        for _ in range(server.MAX_STREAMS + 1):  # they never got a byte, and keep nothing
            await Connection(client, spec, gone=True).close()
        live = [Connection(client, spec) for _ in range(20)]
        assert [await c.open() for c in live] == [200] * 20
        refused = Connection(client, spec)
        assert await refused.open() == 503
        assert json.loads(refused.body) == {"error": "too many live connections"}
        await refused.close()
        await live.pop().close()
        live.append(Connection(client, spec))
        assert await live[-1].open() == 200
        again = Connection(client, spec)
        assert await again.open() == 503  # the refused one gave back nothing that it did not have
        for c in [*live, again]:
            await c.close()
    asyncio.run(go())
