"""FastAPI server for the agentmon web UI.

The server is a thin read-mostly layer over the same JSONL run files the terminal UI
reads: ``RunWatcher`` reduces them into ``Run`` objects and ``Run.snapshot()`` is sent
to the browser as-is (REST for one-off reads, Server-Sent Events for live updates).
"""

from __future__ import annotations

import asyncio
import errno
import json
import os
import signal
import socket
import sys
import threading
import time
import webbrowser
from collections.abc import AsyncIterator, Awaitable, Callable
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.types import Receive, Scope, Send

from .. import auth, events, paths, sink, tail
from .auth import PRIVATE, VIEW_HOST, Access, ViewSessions

STATIC_DIR = Path(__file__).parent / "static"
POLL_INTERVAL = 0.25  # seconds between file polls
MIN_INTERVAL = 1.0  # seconds between two frames on one stream
MAX_STREAMS = 20  # live connections at a time
SWITCH_CHECK = 1.0  # how often "follow latest" looks for a newer run file
HEARTBEAT = 15.0  # SSE comment keep-alive interval
MAX_BODY = 1_000_000  # bytes accepted by POST /api/events
MAX_BATCH = 1000  # events accepted per POST


# ---------------------------------------------------------------------- helpers
def _find_run_file(run_id: str) -> Path | None:
    """Look a run up by its *exact key or id only* (never by filesystem path: this is reachable over HTTP)."""
    by_key = run_id.startswith(("sessions:", "runs:", "file:"))  # never an id: the file of the key can be gone
    return next((r.path for r in tail.find(run_id) if (r.key if by_key else r.id) == run_id), None)


def _snapshot_of(path: Path) -> dict:
    watcher = tail.RunWatcher(path)
    watcher.poll()
    return watcher.run.snapshot()


def _sse(event: str, data: Any) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False, default=str)}\n\n"


async def stream_snapshots(
    run: str | None,
    is_disconnected: Callable[[], Awaitable[bool]],
    *,
    resolve: Callable[[str | None], Path | None] | None = None,
    poll_interval: float = POLL_INTERVAL,
    min_interval: float = MIN_INTERVAL,
) -> AsyncIterator[str]:
    """Yield SSE frames for a run until the client disconnects.

    ``run`` is a key or run id, or ``None``/``"latest"`` to follow the newest run file (switching
    when a newer one appears). ``resolve`` maps ``run`` to a file (defaults to ``_find_run_file``).
    A frame is sent when something changed, but ``min_interval`` seconds after the last one at the earliest.
    """
    follow_latest = run in (None, "latest")
    lookup = resolve or (lambda r: tail.resolve(None) if follow_latest else _find_run_file(r or ""))

    watcher: tail.RunWatcher | None = None
    dirty = False  # something changed that was not sent yet: the run, or that there is none
    last_status: str | None = None
    announced_empty = False
    last_sent = float("-inf")  # only the first frame does not wait
    last_beat = time.monotonic()
    last_switch_check = 0.0

    while not await is_disconnected():
        if watcher is not None:
            changed = watcher.poll()
            status = "stale" if watcher.run.stale else watcher.run.status  # silence alone makes a run stale
            dirty = dirty or changed or status != last_status
        if dirty and time.monotonic() - last_sent >= min_interval:
            if watcher is None:
                frame = _sse("empty", {"run": run})
            else:
                frame = _sse("snapshot", watcher.run.snapshot())
                last_status = status
            dirty = False
            last_sent = last_beat = time.monotonic()
            yield frame
        now = time.monotonic()
        # A run with a change that was not sent yet is not left before that is sent.
        if watcher is None or (follow_latest and not dirty and now - last_switch_check >= SWITCH_CHECK):
            last_switch_check = now
            path = lookup(run)
            if watcher is not None and path != watcher.path and watcher.poll():
                dirty = True  # it changed just before the switch
            elif path is None:
                watcher = None
                if not announced_empty:
                    announced_empty = dirty = True
                    continue
            elif watcher is None or path != watcher.path:
                watcher = tail.RunWatcher(path)
                dirty = True
                announced_empty = False
                continue
        if time.monotonic() - last_beat >= HEARTBEAT:
            last_beat = time.monotonic()
            yield ": keep-alive\n\n"
        await asyncio.sleep(poll_interval)


class _LiveResponse(StreamingResponse):
    """Calls ``release`` when the connection is over, also if the client left before the first byte."""

    def __init__(self, content: AsyncIterator[str], release: Callable[[], None], **kw: Any) -> None:
        super().__init__(content, **kw)
        self._release = release

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            self._release()


# ------------------------------------------------------------------------- app
def create_app(run: str | None = None, token: str | None = None, sessions: ViewSessions | None = None) -> FastAPI:
    """Build the app. ``run`` pins the live stream to one run (id or path); default follows latest.

    ``token`` (default: the one in ``~/.agentmon/web-token``) may send, ``sessions`` may view, see ``web/auth.py``.
    """
    app = FastAPI(title="agentmon", docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(Access, send_token=token or auth.load_or_create(), sessions=sessions or ViewSessions())
    streams = 0  # open now. Only the event loop changes it

    def release() -> None:
        nonlocal streams
        streams -= 1

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.exception_handler(Exception)
    def failed(_request: Request, _exc: Exception) -> PlainTextResponse:  # the one answer that does not pass Access
        return PlainTextResponse("Internal Server Error", status_code=500, headers=PRIVATE)

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/config")
    def config() -> dict:
        """Tells the UI whether the server was started pinned to one run."""
        return {"pinned": run is not None}

    @app.get("/api/runs")
    def list_runs() -> list[dict]:
        return [{"key": r.key, "id": r.id, "title": r.title, "mtime": r.mtime, "size": r.size}
                for r in tail.list_runs()]

    @app.get("/api/runs/{run_id}/snapshot")
    def snapshot(run_id: str) -> dict:
        path = _find_run_file(run_id)
        if path is None:
            raise HTTPException(404, f"unknown run: {run_id}")
        return _snapshot_of(path)

    @app.get("/api/runs/{run_id}/events.jsonl")
    def export(run_id: str) -> FileResponse:
        path = _find_run_file(run_id)
        if path is None:
            raise HTTPException(404, f"unknown run: {run_id}")
        return FileResponse(path, media_type="application/x-ndjson", filename=f"{paths.safe_id(run_id)}.jsonl")

    @app.get("/api/stream")
    async def stream(request: Request) -> Response:
        nonlocal streams
        if streams >= MAX_STREAMS:
            return JSONResponse({"error": "too many live connections"}, status_code=503)
        # `run` (the query param) is read by hand: it would otherwise shadow create_app's `run`.
        wanted = request.query_params.get("run")
        if wanted is None and run is not None:  # server was started pinned to a run
            pinned = tail.resolve(run)
            gen = stream_snapshots(run, request.is_disconnected, resolve=lambda _r: pinned or tail.resolve(run))
        else:
            gen = stream_snapshots(wanted or "latest", request.is_disconnected)
        response = _LiveResponse(gen, release, media_type="text/event-stream", headers={"X-Accel-Buffering": "no"})
        streams += 1  # last, so that nothing can fail between here and the release
        return response

    @app.post("/api/events")
    async def ingest(request: Request) -> JSONResponse:
        """Generic HTTP ingest: one event object or a list of them."""
        # Requiring a JSON content type forces browsers to preflight cross-site POSTs, which
        # we never approve, so web pages can't write events to a local server.
        if not request.headers.get("content-type", "").lower().startswith("application/json"):
            return JSONResponse({"error": "Content-Type must be application/json"}, status_code=415)
        body = await request.body()
        if len(body) > MAX_BODY:
            return JSONResponse({"error": "body too large"}, status_code=413)
        try:
            payload = events.loads(body)
        except ValueError:  # includes EventError for NaN / Infinity
            return JSONResponse({"error": "body is not valid JSON"}, status_code=400)
        items = payload if isinstance(payload, list) else [payload]
        if not items or len(items) > MAX_BATCH:
            return JSONResponse({"error": f"send between 1 and {MAX_BATCH} events"}, status_code=400)
        prepared: list[dict] = []
        for i, item in enumerate(items):
            if isinstance(item, dict):
                item = {**item}
                item.setdefault("v", events.SCHEMA_VERSION)
                item.setdefault("ts", events.now_iso())
            try:
                sink.encode(item)
            except events.EventError as exc:
                reason = events.REASONS.get(exc.code, "invalid event")
                return JSONResponse({"error": f"event {i}: {reason}", "code": exc.code}, status_code=400)
            prepared.append(item)
        for item in prepared:  # check everything first so a bad batch writes nothing
            try:
                sink.append(item)
            except OSError as exc:
                target = sink.target_file(item["run"], provider=item.get("provider"))
                sink.record_failure(target, item["run"], item["type"], exc)
                # Not raised again: uvicorn would print the message, which can name the run or the path.
                return JSONResponse({"error": "the events could not be confirmed as stored"}, status_code=500)
        return JSONResponse({"accepted": len(prepared)})

    return app


def _on_enter(action: Callable[[], None]) -> None:
    if hasattr(signal, "SIGTTIN"):  # a read in the background then fails instead of stopping the whole server
        signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTTIN})
    try:
        while os.read(sys.stdin.fileno(), 1024):  # not sys.stdin itself: a thread waiting in it breaks Python's exit
            action()
    except OSError:
        pass  # the terminal is gone


def _listen(family: int, address: str, port: int) -> socket.socket:
    sock = socket.socket(family, socket.SOCK_STREAM)
    try:
        # Windows lets another program share a port unless this is set. Elsewhere REUSEADDR only allows a quick restart.
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE if os.name == "nt" else socket.SO_REUSEADDR, 1)
        if family == socket.AF_INET6:
            sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
        sock.bind((address, port))
        sock.listen()
        return sock
    except BaseException:
        sock.close()
        raise


def _loopback(port: int) -> list[socket.socket]:
    """Both loopback addresses: browsers try ::1 first, and another program there would get the code of the link."""
    tries = 1 if port else 20  # the free port the system chose for IPv4 can be taken on IPv6
    while True:
        tries -= 1
        first = _listen(socket.AF_INET, "127.0.0.1", port)
        try:
            return [first, _listen(socket.AF_INET6, "::1", first.getsockname()[1])]
        except OSError as exc:
            if exc.errno in (errno.EAFNOSUPPORT, errno.EADDRNOTAVAIL):  # no IPv6 on this machine
                return [first]
            first.close()
            if not tries:
                raise


def serve(run: str | None = None, port: int = 8765, open_browser: bool = False) -> int:
    """Run the web UI on this machine only, until interrupted. Returns a process exit code."""
    try:
        socks = _loopback(port)
    except (OSError, OverflowError) as exc:
        print(f"agentmon: cannot listen on port {port}: {exc}", file=sys.stderr)
        return 1
    with socks[0], socks[-1]:  # the same one twice without IPv6
        try:
            token = auth.load_or_create()
        except auth.InsecureSecret as exc:
            print(f"agentmon: {exc}", file=sys.stderr)
            return 2
        if os.name == "nt" and not paths.home().resolve().is_relative_to(Path.home().resolve()):
            print(f"agentmon: warning: {paths.home()} is outside your user profile, so other users of this computer "
                  "may be able to read your runs", file=sys.stderr)
        sessions = ViewSessions()

        def link() -> str:
            return f"http://{VIEW_HOST}:{socks[0].getsockname()[1]}/?code={sessions.issue()}"

        def show(url: str) -> None:
            print(f"agentmon web UI (works once, within 60 seconds): {url}", flush=True)

        def open_link() -> None:
            url = link()
            if not webbrowser.open(url):
                show(url)

        print(f"Token for sending events (Authorization: Bearer ...): {auth.token_path()}")
        if open_browser and sys.platform != "win32":
            print("agentmon: --open works only on Windows: elsewhere other users could read the link on a command line",
                  file=sys.stderr)
            open_browser = False
        if open_browser:
            threading.Thread(target=open_link, daemon=True).start()  # the sockets listen already, so it can connect
        else:
            show(link())
        if sys.stdin is not None and sys.stdin.isatty():
            print("Press Enter for another link.", flush=True)
            threading.Thread(target=_on_enter, args=(lambda: show(link()),), daemon=True).start()
        try:
            config = uvicorn.Config(create_app(run, token, sessions), log_level="warning", access_log=False)
            uvicorn.Server(config).run(sockets=socks)
        except KeyboardInterrupt:
            pass
    return 0
