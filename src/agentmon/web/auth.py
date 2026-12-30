"""Who may do what on the web server.

The stored token may only send events: ``POST /api/events`` with ``Authorization: Bearer <token>``. Reading needs a
session: opening a link with a code that works once sets the session cookie and redirects to the same address without
the code. Codes and sessions exist only in memory. Plain ASGI rather than ``BaseHTTPMiddleware`` so the SSE stream is
not buffered.
"""

from __future__ import annotations

import hmac
import re
import secrets
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from urllib.parse import quote, urlencode

from starlette.datastructures import MutableHeaders
from starlette.requests import Request
from starlette.responses import JSONResponse, PlainTextResponse, RedirectResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

VIEW_HOST = "agentmon.localhost"  # its own name: browsers send a cookie to every port of a host name
VIEW_HOST_HEADER = re.compile(re.escape(VIEW_HOST) + "(:[0-9]+)?", re.IGNORECASE | re.ASCII)
COOKIE = "agentmon_view"
CODE_TTL = 60.0  # seconds in which a link can be opened
IDLE_TTL = 43200.0  # seconds without a request until a session ends
CHALLENGE = {"WWW-Authenticate": "Bearer"}
PRIVATE = {"Cache-Control": "no-store", "Referrer-Policy": "no-referrer"}


class ViewSessions:
    def __init__(self, now: Callable[[], float] = time.monotonic) -> None:
        self._now, self._lock = now, threading.Lock()
        self._codes: dict[str, float] = {}  # code -> when it was issued
        self._sessions: dict[str, list] = {}  # session -> [open requests, when it was last used]

    def issue(self) -> str:
        """A new code for a link."""
        code = secrets.token_urlsafe(32)
        with self._lock:
            now = self._now()
            self._codes = {c: at for c, at in self._codes.items() if now - at <= CODE_TTL}
            self._codes[code] = now
        return code

    def redeem(self, code: str) -> str | None:
        """A new session for a code that was not used before and is not too old."""
        with self._lock:
            issued, now = self._codes.pop(code, None), self._now()
            if issued is None or now - issued > CODE_TTL:
                return None
            self._sessions = {s: use for s, use in self._sessions.items() if self._alive(use, now)}
            session = secrets.token_urlsafe(32)
            self._sessions[session] = [0, now]
            return session

    def valid(self, session: str | None) -> bool:
        with self._lock:
            use = self._sessions.get(session)
            return use is not None and self._alive(use, self._now())

    @contextmanager
    def using(self, session: str) -> Iterator[None]:
        """Surrounds a request, so that an open stream keeps its session alive."""
        with self._lock:
            use = self._sessions[session]
            use[0] += 1
        try:
            yield
        finally:
            with self._lock:
                use[:] = use[0] - 1, self._now()

    @staticmethod
    def _alive(use: list, now: float) -> bool:
        return use[0] > 0 or now - use[1] <= IDLE_TTL


class Access:
    def __init__(self, app: ASGIApp, send_token: str, sessions: ViewSessions) -> None:
        self.app, self.send_token, self.sessions = app, send_token, sessions

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def private_send(message: Message) -> None:
            if message["type"] == "http.response.start":
                MutableHeaders(scope=message).update(PRIVATE)
            await send(message)

        request = Request(scope)
        if request.method == "POST" and scope["path"] == "/api/events" and self._is_sender(request):
            await self.app(scope, receive, private_send)
            return
        if request.method == "GET" and VIEW_HOST_HEADER.fullmatch(request.headers.get("host", "")):
            code, session = request.query_params.get("code"), request.cookies.get(COOKIE)
            if code is not None:
                if session := self.sessions.redeem(code):
                    await self._signed_in(request, session)(scope, receive, private_send)
                    return
            elif self.sessions.valid(session):
                with self.sessions.using(session):
                    await self.app(scope, receive, private_send)
                return
        await self._refusal(scope["path"])(scope, receive, private_send)

    def _is_sender(self, request: Request) -> bool:
        scheme, _, token = request.headers.get("authorization", "").partition(" ")
        return scheme.lower() == "bearer" and hmac.compare_digest(token.strip().encode("utf-8"), self.send_token.encode("utf-8"))

    @staticmethod
    def _signed_in(request: Request, session: str) -> RedirectResponse:
        rest = urlencode([(k, v) for k, v in request.query_params.multi_items() if k != "code"])
        target = "/" + quote(request.scope["path"].lstrip("/"))  # one leading slash: never a protocol-relative URL
        response = RedirectResponse(target + ("?" + rest if rest else ""), status_code=303)
        response.set_cookie(COOKIE, session, httponly=True, samesite="strict", path="/")
        return response

    @staticmethod
    def _refusal(path: str) -> JSONResponse | PlainTextResponse:
        if path.startswith("/api/"):
            return JSONResponse({"error": "authentication required"}, status_code=401, headers=CHALLENGE)
        return PlainTextResponse("agentmon: this needs a new link. Each link works once, within 60 seconds.\n"
                                 "Press Enter in the window of `agentmon web`, or start it again.\n",
                                 status_code=401, headers=CHALLENGE)
