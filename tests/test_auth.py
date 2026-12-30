"""Access to the web server: the token may only send, a browser signed in with a one-time link may only read."""

from __future__ import annotations

import errno
import http.client
import io
import os
import re
import socket
import sys
import threading
import time

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

import webclients  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from agentmon import auth, cli  # noqa: E402
from agentmon.web import server  # noqa: E402
from agentmon.web.auth import CODE_TTL, COOKIE, IDLE_TTL, VIEW_HOST, ViewSessions  # noqa: E402

EVENT = {"type": "note", "run": "auth-run", "text": "hi"}


@pytest.fixture
def token() -> str:
    return auth.load_or_create()


@pytest.fixture
def anon() -> TestClient:
    return TestClient(server.create_app(), follow_redirects=False)


class Clock:
    now = 1000.0

    def __call__(self) -> float:
        return self.now


ENDPOINTS = [("GET", "/"), ("GET", "/static/app.js"), ("GET", "/api/config"), ("GET", "/api/runs"),
             ("GET", "/api/runs/x/snapshot"), ("GET", "/api/runs/x/events.jsonl"), ("GET", "/api/stream"),
             ("POST", "/api/events")]
FOUND = {"/api/runs/x/snapshot": 404, "/api/runs/x/events.jsonl": 404}  # let in: there is no such run
MATRIX = [(who, method, path, FOUND.get(path, 200) if (who, method) in (("viewer", "GET"), ("sender", "POST")) else 401)
          for who in ("anonymous", "sender", "viewer") for method, path in ENDPOINTS]


async def _one_frame(*_args, **_kwargs):  # the real stream never ends, and the test client on Python 3.10 waits for it
    yield ": ok\n\n"


@pytest.mark.parametrize("who,method,path,expected", MATRIX)
def test_each_client_may_do_only_its_own_part(who, method, path, expected, monkeypatch):
    monkeypatch.setattr(server, "stream_snapshots", _one_frame)
    client = getattr(webclients, who)()
    res = client.request(method, path, json=EVENT if method == "POST" else None)
    assert res.status_code == expected
    assert res.headers.get("www-authenticate") == ("Bearer" if expected == 401 else None)
    assert res.headers["cache-control"] == "no-store" and res.headers["referrer-policy"] == "no-referrer"
    assert auth.paths.run_file("auth-run").exists() == (who == "sender" and method == "POST")


@pytest.mark.parametrize("method,path", ENDPOINTS)
def test_nothing_is_reachable_without_the_token(anon, method, path):
    res = anon.request(method, path, json=EVENT) if method == "POST" else anon.request(method, path)
    assert res.status_code == 401 and res.headers["www-authenticate"] == "Bearer"


def test_a_rejected_post_writes_nothing(anon):
    anon.post("/api/events", json=EVENT)
    assert not (auth.paths.run_file("auth-run")).exists()


@pytest.mark.parametrize("bad", ["", "wrong", "x" * 43, "Bearer", "Basic abc"])
def test_wrong_credentials_are_rejected(anon, token, bad):
    assert anon.get("/api/runs", headers={"Authorization": bad}).status_code == 401
    assert anon.get("/api/runs", cookies={"agentmon_token": bad}).status_code == 401
    assert anon.get(f"/api/runs?token={bad}").status_code == 401  # the query token only works on a GET that redirects


def test_a_link_signs_in_with_a_strict_httponly_cookie_and_hides_the_code():
    sessions = ViewSessions()
    client, code = webclients.anonymous(sessions), sessions.issue()
    res = client.get(f"/?code={code}&run=r1")
    assert res.status_code == 303 and res.headers["location"] == "/?run=r1"
    value, *rest = res.headers["set-cookie"].split("; ")
    assert value.startswith(f"{COOKIE}=") and len(value) > 40 and code not in value
    assert sorted(part.lower() for part in rest) == ["httponly", "path=/", "samesite=strict"]
    page = client.get("/")  # the cookie alone
    assert page.status_code == 200 and "<html" in page.text.lower()
    assert client.get(f"/?code={code}").status_code == 401  # a used link, even where it once worked


def test_code_works_once_even_for_two_requests_at_once():
    def slow() -> float:  # gives the other threads time to get between looking a code up and removing it
        time.sleep(0.02)
        return 1000.0

    sessions = ViewSessions(slow)
    code, start, got = sessions.issue(), threading.Barrier(8), []

    def use(client: TestClient) -> None:
        start.wait(10)
        got.append(client.get("/", params={"code": code}).status_code)

    threads = [threading.Thread(target=use, args=(webclients.anonymous(sessions),)) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(30)
    assert sorted(got) == [303] + [401] * 7


@pytest.mark.parametrize("age,expected", [(59.9, 303), (60.1, 401)])
def test_code_expires_after_60_seconds(age, expected):
    clock = Clock()
    sessions = ViewSessions(clock)
    code = sessions.issue()
    clock.now += age
    assert CODE_TTL == 60 and webclients.anonymous(sessions).get("/", params={"code": code}).status_code == expected


@pytest.mark.parametrize("host", ["localhost", "127.0.0.1", "evil.example", f"{VIEW_HOST}.evil.example", f"x.{VIEW_HOST}"])
def test_code_and_cookie_are_refused_on_other_host_names(host):
    sessions = ViewSessions()
    code, other = sessions.issue(), {"Host": f"{host}:8765"}
    client = webclients.anonymous(sessions)
    assert client.get("/", params={"code": code}, headers=other).status_code == 401
    assert client.get("/", params={"code": code}, headers={"Host": f"{VIEW_HOST}:8765"}).status_code == 303  # not used up
    cookie = {"Cookie": f"{COOKIE}={client.cookies[COOKIE]}"}
    assert client.get("/api/runs", headers={**other, **cookie}).status_code == 401
    assert client.get("/api/runs", headers={"Host": VIEW_HOST.upper(), **cookie}).status_code == 200
    assert webclients.sender().post("/api/events", json=EVENT, headers=other).status_code == 200


@pytest.mark.parametrize("rest,expected", [("", 303), (":1", 303), (":8765", 303), (":", 401), (":x", 401), (":-1", 401),
                                           (":80:80", 401), (":80x", 401), (":80@example.com", 401), (":80/evil", 401), (".", 401)])
def test_the_whole_host_header_is_checked(rest, expected):
    sessions = ViewSessions()
    client, host = webclients.anonymous(sessions), {"Host": VIEW_HOST.title() + rest}
    assert client.get("/", params={"code": sessions.issue()}, headers=host).status_code == expected
    cookie = {"Cookie": f"{COOKIE}={webclients.viewer(sessions).cookies[COOKIE]}"}
    assert client.get("/api/runs", headers={**host, **cookie}).status_code == (200 if expected == 303 else 401)


@pytest.mark.parametrize("path,target", [("//evil.example/path", "/evil.example/path"), ("/%5Cevil.example", "/%5Cevil.example"),
                                         ("/a%3Fcode=1", "/a%3Fcode%3D1")])
def test_redirect_never_leaves_the_site(path, target):
    sessions = ViewSessions()  # a bare "//host/..." would be read as another host
    res = webclients.anonymous(sessions).get(f"http://{VIEW_HOST}{path}?code={sessions.issue()}")
    assert res.status_code == 303 and res.headers["location"] == target


def test_session_ends_after_12_idle_hours_but_not_while_connected(monkeypatch):
    clock = Clock()
    sessions = ViewSessions(clock)
    client = webclients.viewer(sessions)

    async def long_stream(*_args, **_kwargs):
        clock.now += 2 * IDLE_TTL
        yield f": {sessions.valid(client.cookies[COOKIE])}\n\n"

    monkeypatch.setattr(server, "stream_snapshots", long_stream)
    assert IDLE_TTL == 12 * 3600 and client.get("/api/stream").text == ": True\n\n"
    clock.now += IDLE_TTL - 1  # counted from the end of the connection
    assert client.get("/api/runs").status_code == 200
    clock.now += IDLE_TTL + 1
    assert client.get("/api/runs").status_code == 401


def test_an_unexpected_error_is_not_cached_either(monkeypatch):
    def broken():
        raise RuntimeError("invented")

    client = webclients.viewer()
    monkeypatch.setattr(server.tail, "list_runs", broken)
    res = TestClient(client.app, base_url=client.base_url, cookies=client.cookies, raise_server_exceptions=False).get("/api/runs")
    assert res.status_code == 500 and "invented" not in res.text
    assert res.headers["cache-control"] == "no-store" and res.headers["referrer-policy"] == "no-referrer"


# --------------------------------------------------------------------------- serve
LINK = re.compile(rf"http://{re.escape(VIEW_HOST)}:(\d+)/\?code=([\w-]+)")


@pytest.fixture
def no_terminal(monkeypatch):
    monkeypatch.setattr(sys, "stdin", io.StringIO())


def _has_ipv6() -> bool:
    try:
        with socket.socket(socket.AF_INET6) as sock:
            sock.bind(("::1", 0))
    except OSError:
        return False
    return True


LOOPBACK = ["127.0.0.1", "::1"] if _has_ipv6() else ["127.0.0.1"]
needs_ipv6 = pytest.mark.skipif(len(LOOPBACK) == 1, reason="no IPv6 on this machine")


def _until(found, seconds: float = 20):
    end = time.monotonic() + seconds
    while not (value := found()):
        assert time.monotonic() < end, "waited too long"
        time.sleep(0.01)
    return value


def test_nothing_secret_is_logged_or_cached(monkeypatch, capsys, no_terminal):
    """With the real server, since it is uvicorn that writes logs."""
    servers, output = [], ["", ""]

    class Server(server.uvicorn.Server):
        def __init__(self, config) -> None:
            super().__init__(config)
            servers.append(self)

    def read():
        for i, text in enumerate(capsys.readouterr()):
            output[i] += text
        return LINK.search(output[0])

    def get(path: str, address: str = "127.0.0.1", **headers: str):
        con = http.client.HTTPConnection(address, port, timeout=10)
        con.request("GET", path, headers={"Host": f"{VIEW_HOST}:{port}", **headers})
        res = con.getresponse()
        res.read()
        con.close()
        assert res.headers["Cache-Control"] == "no-store" and res.headers["Referrer-Policy"] == "no-referrer"
        return res

    monkeypatch.setattr(server.uvicorn, "Server", Server)
    thread = threading.Thread(target=server.serve, kwargs={"port": 0}, daemon=True)
    thread.start()
    try:
        link = _until(read)
        port, code = int(link[1]), link[2]
        signed_in = get(f"/?code={code}", LOOPBACK[-1])  # where a browser looks first
        cookie = signed_in.headers["Set-Cookie"].split(";")[0]
        assert signed_in.status == 303 and get("/api/runs", Cookie=cookie).status == 200
        assert get(f"/?code={code}").status == 401
        assert get("/api/runs", Authorization=f"Bearer {auth.load_or_create()}").status == 401
    finally:
        _until(lambda: servers or not thread.is_alive())
        for running in servers:
            running.should_exit = True
        thread.join(20)
    read()
    assert not thread.is_alive() and "".join(output).count(code) == 1  # the link itself
    assert cookie.split("=")[1] not in "".join(output) and auth.load_or_create() not in "".join(output)
    assert "GET" not in "".join(output)


def test_serve_uses_loopback_and_reports_a_busy_port(monkeypatch, capsys, no_terminal):
    bound = []
    monkeypatch.setattr(server.uvicorn.Server, "run", lambda self, sockets: bound.extend(s.getsockname() for s in sockets))
    assert server.serve(port=0) == 0
    assert [host for host, *_ in bound] == LOOPBACK and len({port for _, port, *_ in bound}) == 1
    assert int(LINK.search(capsys.readouterr().out)[1]) == bound[0][1]
    with socket.create_server(("127.0.0.1", 0)) as other:
        assert server.serve(port=other.getsockname()[1]) == 1
    out, err = capsys.readouterr()
    assert out == "" and err.count("\n") == 1
    assert len(bound) == len(LOOPBACK)


@needs_ipv6
def test_a_port_taken_on_ipv6_alone_is_busy(monkeypatch, capsys, no_terminal):
    monkeypatch.setattr(server.uvicorn.Server, "run", lambda *_a, **_k: pytest.fail("started"))
    with socket.create_server(("::1", 0), family=socket.AF_INET6) as other:
        port = other.getsockname()[1]
        assert server.serve(port=port) == 1
    out, err = capsys.readouterr()
    assert out == "" and err.count("\n") == 1 and str(port) in err
    socket.create_server(("127.0.0.1", port)).close()  # given back


def _refuse_ipv6(monkeypatch, codes: list) -> list:
    """Opening on ::1 fails with these codes, one after the other. Returns what is bound when the server starts."""
    real, bound = server._listen, []

    def listen(family, address, port):
        if family == socket.AF_INET6 and codes:
            raise OSError(codes.pop(0), "invented")
        return real(family, address, port)

    monkeypatch.setattr(server, "_listen", listen)
    monkeypatch.setattr(server.uvicorn.Server, "run", lambda self, sockets: bound.extend(s.getsockname() for s in sockets))
    return bound


@pytest.mark.parametrize("code", [errno.EAFNOSUPPORT, errno.EADDRNOTAVAIL])
def test_without_ipv6_the_server_uses_ipv4_alone(code, monkeypatch, capsys, no_terminal):
    bound = _refuse_ipv6(monkeypatch, [code])
    assert server.serve(port=0) == 0
    assert [host for host, *_ in bound] == ["127.0.0.1"] and LINK.search(capsys.readouterr().out)


@needs_ipv6
def test_a_port_the_system_chose_is_free_on_both(monkeypatch, capsys, no_terminal):
    bound = _refuse_ipv6(monkeypatch, [errno.EADDRINUSE] * 2)
    assert server.serve(port=0) == 0
    assert [host for host, *_ in bound] == LOOPBACK and bound[0][1] == bound[1][1]
    assert int(LINK.search(capsys.readouterr().out)[1]) == bound[0][1]


@pytest.mark.skipif(sys.platform != "win32", reason="elsewhere a port in use is never shared")
def test_no_other_program_can_share_the_port(monkeypatch, no_terminal):
    shared = []

    def run(self, sockets) -> None:
        for mine in sockets:
            with socket.socket(mine.family) as other:
                other.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                shared.append(other.connect_ex(mine.getsockname()) == 0)  # it does listen
                with socket.socket(mine.family) as thief:
                    thief.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                    with pytest.raises(OSError):
                        thief.bind(mine.getsockname()[:2])

    monkeypatch.setattr(server.uvicorn.Server, "run", run)
    assert server.serve(port=0) == 0 and shared == [True] * len(LOOPBACK)


def test_each_enter_gives_another_link(monkeypatch, capsys):
    read_end, write_end = os.pipe()
    terminal = type("Terminal", (), {"isatty": lambda self: True, "fileno": lambda self: read_end})()
    output = []

    def links() -> list:
        output.append(capsys.readouterr().out)
        return LINK.findall("".join(output))

    def run(self, sockets) -> None:
        for count in (2, 3):
            os.write(write_end, b"\n")
            _until(lambda: len(links()) == count)
        os.close(write_end)

    monkeypatch.setattr(sys, "stdin", terminal)
    monkeypatch.setattr(server.uvicorn.Server, "run", run)
    assert server.serve(port=0) == 0
    assert len({code for _, code in links()}) == 3 and "".join(output).count("Press Enter") == 1


@pytest.mark.parametrize("platform", ["linux", "darwin"])
def test_open_never_puts_the_code_on_a_command_line(platform, monkeypatch, capsys, no_terminal):
    opened = []
    monkeypatch.setattr(server.webbrowser, "open", lambda url: opened.append(url) or True)
    monkeypatch.setattr(server.uvicorn.Server, "run", lambda *_a, **_k: time.sleep(0.1))
    monkeypatch.setattr(sys, "platform", platform)
    assert server.serve(port=0, open_browser=True) == 0
    out, err = capsys.readouterr()
    reasons = [line for line in err.splitlines() if "--open" in line]  # there can be a warning about the folder too
    assert opened == [] and len(LINK.findall(out)) == 1 and len(reasons) == 1


@pytest.mark.parametrize("opens", [True, False])
def test_open_shows_the_link_only_if_no_browser_opens(opens, monkeypatch, capsys, no_terminal):
    opened = []
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(server.webbrowser, "open", lambda url: opened.append(url) or opens)
    monkeypatch.setattr(server.uvicorn.Server, "run", lambda self, sockets: _until(lambda: opened) and time.sleep(0.1))
    assert server.serve(port=0, open_browser=True) == 0
    assert len(opened) == 1 and LINK.fullmatch(opened[0])
    assert (opened[0] in capsys.readouterr().out) == (not opens)


def test_an_unsafe_token_file_stops_the_start(monkeypatch, capsys, no_terminal):
    def refuse() -> str:
        raise auth.InsecureSecret("the reason")

    monkeypatch.setattr(auth, "load_or_create", refuse)
    monkeypatch.setattr(server.uvicorn.Server, "run", lambda *_a, **_k: pytest.fail("started"))
    monkeypatch.setattr(server.paths, "home", server.Path.home)  # no warning about the folder
    assert server.serve(port=0) == 2
    out, err = capsys.readouterr()
    assert out == "" and err.count("\n") == 1 and "the reason" in err


@pytest.mark.skipif(sys.platform != "win32", reason="elsewhere the folder's own mode protects it")
@pytest.mark.parametrize("inside", [True, False])
def test_a_home_folder_outside_the_profile_gives_a_warning(inside, tmp_path, monkeypatch, capsys, no_terminal):
    monkeypatch.setenv("AGENTMON_HOME", str(tmp_path / ("home/agentmon" if inside else "agentmon")))
    monkeypatch.setattr(server.uvicorn.Server, "run", lambda *_a, **_k: None)
    assert server.serve(port=0) == 0
    assert ("warning" in capsys.readouterr().err) == (not inside)


def test_host_option_is_gone(monkeypatch, capsys):
    monkeypatch.setattr(server, "serve", lambda **_kw: 0)
    with pytest.raises(SystemExit) as stopped:
        cli.main(["web", "--host", "0.0.0.0"])
    assert stopped.value.code == 2 and "--host" in capsys.readouterr().err
    assert cli.main(["web"]) == 0


def test_token_is_stable_regenerated_when_damaged_and_never_empty():
    first = auth.load_or_create()
    assert len(first) >= auth.MIN_LENGTH and auth.load_or_create() == first
    auth.token_path().write_text("short")
    second = auth.load_or_create()
    assert second != "short" and len(second) >= auth.MIN_LENGTH and auth.token_path().read_text().strip() == second
    auth.token_path().unlink()
    assert len(auth.load_or_create()) >= auth.MIN_LENGTH


def test_each_install_gets_its_own_token(tmp_path, monkeypatch):
    first = auth.load_or_create()
    monkeypatch.setenv("AGENTMON_HOME", str(tmp_path / "other"))
    assert auth.load_or_create() != first


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX permission bits")
def test_token_file_is_owner_only():
    import stat

    auth.load_or_create()
    assert stat.S_IMODE(auth.token_path().stat().st_mode) == 0o600


def test_explicit_token_overrides_the_stored_one():
    app = TestClient(server.create_app(token="t" * 40))
    for token, expected in (("t" * 40, 200), (auth.load_or_create(), 401)):
        assert app.post("/api/events", json=EVENT, headers={"Authorization": f"bearer {token}"}).status_code == expected


def test_query_token_never_authorises_a_write(anon, token):
    assert anon.post(f"/api/events?token={token}", json=EVENT).status_code == 401
    assert not auth.paths.run_file("auth-run").exists()
