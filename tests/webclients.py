"""The three clients of the web server. Import it only where fastapi and httpx are known to be installed."""

from __future__ import annotations

from fastapi.testclient import TestClient

from agentmon import auth
from agentmon.web import server
from agentmon.web.auth import VIEW_HOST, ViewSessions


def anonymous(sessions: ViewSessions | None = None) -> TestClient:
    return TestClient(server.create_app(sessions=sessions), base_url=f"http://{VIEW_HOST}", follow_redirects=False)


def sender() -> TestClient:
    client = anonymous()
    client.headers["Authorization"] = f"Bearer {auth.load_or_create()}"
    return client


def viewer(sessions: ViewSessions | None = None) -> TestClient:
    """Signed in with a link, as a browser is."""
    sessions = sessions or ViewSessions()
    client = anonymous(sessions)
    assert client.get("/", params={"code": sessions.issue()}).status_code == 303
    return client
