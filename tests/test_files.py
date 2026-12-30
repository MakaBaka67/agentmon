"""Run files: one for each session, in a folder of agentmon's own, and how a run is selected."""

from __future__ import annotations

import asyncio
import io
import json
import os
from itertools import combinations
from pathlib import Path

import pytest

from agentmon import cli, demo, events, paths, sink, tail
from agentmon.hooks import agents
from agentmon.tail import RunWatcher

LABELS = {"claude": "claude-code", "codex": "codex", "qwen": "qwen-code", "gemini": "gemini-cli", "kimi": "kimi-cli"}


def _note(run: str = "r", text: str = "x", **fields) -> dict:
    return events.make("note", run, text=text, **fields)


def _legacy(name: str, *evs: dict, mtime: float | None = None) -> Path:
    """A file as an older version or another program left it."""
    path = paths.legacy_dir() / f"{name}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"".join(json.dumps(ev).encode() + b"\n" for ev in evs))
    if mtime is not None:
        os.utime(path, (mtime, mtime))
    return path


def _both() -> tuple[Path, Path]:
    """Two files of the run "same". The new one is the newest."""
    old = _legacy("same", _note("same", "old"), mtime=1_000_000_000)
    return sink.append(_note("same", "new")), old


@pytest.fixture
def client():
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    import webclients

    return webclients.viewer()


@pytest.fixture
def sender():
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    import webclients

    return webclients.sender()


# --------------------------------------------------------------------------- names
def test_ids_that_used_to_clash_stay_apart():
    pairs = [(run, None) for run in ("a/b", "a b", "a-b", "Abc", "abc", "con", "x")]
    pairs += [("x", "codex"), ("x", "claude-code"), ("c", "a\0b"), ("b\0c", "a"), ("a\ud800", None), ("a\ud801", None)]
    for one, two in combinations(pairs, 2):
        names = [paths.run_file(*pair).stem.lower() for pair in (one, two)]
        assert names[0].split("~")[1] != names[1].split("~")[1], (one, two)  # the readable part alone proves nothing
    assert paths.run_file("x", "") == paths.run_file("x", None) == paths.run_file("x")


def test_the_name_is_safe_and_short():
    path = paths.run_file("../My.Run " + "z" * 200, "codex")
    part, digest = path.stem.split("~")
    assert path.parent == paths.home() / "sessions" and path.suffix == ".jsonl"
    assert part == ("my-run-" + "z" * 200)[:40] and len(digest) == 32


def test_the_provider_names_the_file_as_it_is_stored():
    number, text = sink.append(_note(provider=5)), sink.append(_note(provider="5"))
    assert number == text == paths.run_file("r", "5")  # 5 is stored as "5"
    assert sink.append(_note()) == paths.run_file("r") != number


# --------------------------------------------------------------------------- the old folder
def test_old_folder_is_never_written():
    for provider in (None, "codex"):
        old = _legacy(paths.run_file("r", provider).stem, _note(), mtime=1_000_000_000)
        before = old.read_bytes(), old.stat().st_mtime_ns
        for i in range(3):
            assert sink.append(_note(text=str(i), provider=provider)).parent == paths.home() / "sessions"
        assert (old.read_bytes(), old.stat().st_mtime_ns) == before
    assert len(list(paths.legacy_dir().iterdir())) == 2


def test_a_file_in_the_old_folder_says_completeness_unknown():
    new, old = _both()
    captures = []
    for path in (new, old):
        watcher = RunWatcher(path)
        watcher.poll()
        capture = watcher.run.snapshot()["capture"]
        captures.append({key: capture[key] for key in ("damaged", "unconfirmed", "labels")})
    assert captures == [{"damaged": 0, "unconfirmed": 0, "labels": []},
                        {"damaged": 0, "unconfirmed": None, "labels": ["completeness unknown"]}]


# --------------------------------------------------------------------------- selection
def test_both_files_can_be_listed_and_opened():
    new, old = _both()
    keys = [f"sessions:{new.stem}", "runs:same"]
    assert [(r.key, r.id, r.path) for r in tail.list_runs()] == [(keys[0], "same", new), (keys[1], "same", old)]
    assert [tail.resolve(key) for key in keys] == [new, old]
    for run in ("same", "sam"):
        assert [r.path for r in tail.find(run)] == [new, old] and tail.resolve(run) == new
    os.utime(old, (4_000_000_000, 4_000_000_000))
    assert tail.resolve("same") == tail.resolve(None) == old


def test_files_with_the_same_time_are_listed_by_name():
    for name in "cafhbgde":
        _legacy(name, _note(name), mtime=1_000_000_000)
    assert "".join(r.id for r in tail.list_runs()) == "hgfedcba"


def test_a_key_goes_before_an_id_and_an_id_before_a_prefix():
    first, exact = _legacy("a", _note("run")), _legacy("b", _note("runs:a"))
    longer = _legacy("c", _note("run-2"), mtime=4_000_000_000)
    assert [r.path for r in tail.find("runs:a")] == [first]
    assert [r.path for r in tail.find("run")] == [first]
    assert [r.path for r in tail.find("run-")] == [longer]
    exact.unlink()
    assert tail.find("") == tail.find("missing") == []


def test_a_file_elsewhere_has_a_key_that_find_does_not_know(tmp_path, monkeypatch):
    path = sink.append(_note(), tmp_path / "copy.jsonl")
    assert tail.key_of(path) == "file:copy" and tail.find("file:copy") == []
    assert tail.resolve(str(path)) == path
    own = sink.append(_note())
    monkeypatch.chdir(own.parent)
    assert tail.key_of(tail.resolve(own.name)) == f"sessions:{own.stem}"  # named without its folder


def test_a_file_name_that_is_not_utf8_still_gives_a_key():
    assert tail.key_of(paths.legacy_dir() / "a\udcff.jsonl") == "runs:a\\udcff"


def test_the_snapshot_names_its_file(tmp_path):
    new, old = _both()
    for path, key in ((new, f"sessions:{new.stem}"), (old, "runs:same")):
        watcher = RunWatcher(path)
        assert watcher.run.snapshot()["run"]["key"] == key  # also before the first event
        watcher.poll()
        assert watcher.run.snapshot()["run"]["key"] == key
    with open(old, "ab") as fh:  # a late event builds the run again
        fh.write(json.dumps({**_note("same"), "ts": 1}).encode() + b"\n")
    assert watcher.poll() and watcher.run.snapshot()["run"]["key"] == "runs:same"


def test_a_file_that_starts_with_a_list_does_not_break_the_run_list():
    path = _legacy("odd", _note("odd"))
    path.write_bytes(b"[1]\n" + path.read_bytes())
    assert [(r.key, r.id) for r in tail.list_runs()] == [("runs:odd", "odd")]


# --------------------------------------------------------------------------- web
def test_web_opens_each_file_by_its_key(client):
    from agentmon.web import server

    new, old = _both()
    listed = client.get("/api/runs").json()
    assert [(r["key"], r["id"]) for r in listed] == [(f"sessions:{new.stem}", "same"), ("runs:same", "same")]

    async def first_frame(run: str) -> dict:
        async def connected() -> bool:
            return False

        stream = server.stream_snapshots(run, connected)
        try:
            return json.loads((await asyncio.wait_for(anext(stream), 5)).split("data: ", 1)[1])
        finally:
            await stream.aclose()

    for run, text in ((listed[0]["key"], "new"), (listed[1]["key"], "old"), ("same", "new")):
        key = listed[text == "old"]["key"]
        for snap in (client.get(f"/api/runs/{run}/snapshot").json(), asyncio.run(first_frame(run))):
            assert snap["run"]["key"] == key and snap["log"][-1]["text"] == text
        assert client.get(f"/api/runs/{run}/events.jsonl").content == (new if text == "new" else old).read_bytes()


def test_a_key_is_never_used_as_a_path(client, tmp_path):
    outside = sink.append(_note("secret"), tmp_path / "x.jsonl")
    sink.append(_note())
    _legacy("r", _note())
    for run in ("sessions:../../x", "runs:../../x", "runs:C:/x", "file:x", str(outside), f"runs:{outside.with_suffix('')}"):
        for what in ("snapshot", "events.jsonl"):
            quoted = "".join(f"%{byte:02x}" for byte in run.encode())
            assert client.get(f"/api/runs/{quoted}/{what}").status_code == 404, run
        assert tail.find(run) == []


# --------------------------------------------------------------------------- hooks
@pytest.mark.parametrize("agent", LABELS)
def test_hook_events_name_their_provider(agent):
    names = ["SessionStart", "UserPromptSubmit", "BeforeAgent", "PreToolUse", "BeforeTool", "PostToolUse", "AfterTool",
             "PostToolUseFailure", "SubagentStart", "SubagentStop", "PostModelRequest", "Notification", "Stop",
             "AfterAgent", "SessionEnd"]
    for name in names:
        payload = {"hook_event_name": name, "session_id": "s", "cwd": "/home/dev/webapp", "prompt": "p",
                   "tool_name": "t", "tool_use_id": "1", "agent_id": "a", "agent_name": "a", "message": "m",
                   "token_usage": {"input_tokens": 1}, "last_assistant_message": "m", "prompt_response": "m"}
        assert agents.handle(agent, io.StringIO(json.dumps(payload))) == 0
    path = paths.run_file("s", LABELS[agent])
    assert [r.path for r in tail.list_runs()] == [path]
    stored = [json.loads(line) for line in path.read_bytes().split(b"\n") if line]
    assert len(stored) >= 10 and {ev.get("provider") for ev in stored} == {LABELS[agent]}
    assert agent != "codex" or "usage" in {ev["type"] for ev in stored}


@pytest.mark.parametrize("agent", LABELS)
def test_a_failed_hook_is_counted_for_the_file_of_its_provider(agent, monkeypatch):
    payload = json.dumps({"hook_event_name": "Notification", "session_id": "s"})
    path = paths.run_file("s", LABELS[agent])

    def full(*_args, **_kw):
        raise OSError(28, "invented")

    with monkeypatch.context() as m:
        m.setattr(sink, "append", full)  # the event is known
        agents.handle(agent, io.StringIO(payload))
    assert sink.failures(path) == 1
    with monkeypatch.context() as m:
        m.setattr(agents, "translate", full)  # only the payload is known
        agents.handle(agent, io.StringIO(payload))
    assert sink.failures(path) == 2 and sink.failures(paths.run_file("s")) == 0


def test_a_failed_emit_or_post_is_counted_for_the_file_of_its_provider(sender, monkeypatch, capsys):
    def full(*_args, **_kw):
        raise OSError(28, "invented")

    monkeypatch.setattr(sink, "append", full)
    assert cli.main(["emit", "note", "--run", "r", "--set", "text=x", "--set", "provider=5"]) == 1
    assert sender.post("/api/events", json={**_note(), "provider": "5"}).status_code == 500
    assert sink.failures(paths.run_file("r", "5")) == 2 and sink.failures(paths.run_file("r")) == 0


# --------------------------------------------------------------------------- terminal
async def test_terminal_screen_follows_new_and_old_folders():
    pytest.importorskip("textual")
    from agentmon.tui.app import AgentmonApp

    sink.append(_note("first"))
    app = AgentmonApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        for write, key in ((lambda: _legacy("second", _note("second")), "runs:second"),
                           (lambda: sink.append(_note("third")), f"sessions:{paths.run_file('third').stem}")):
            write()
            for _ in range(50):
                await pilot.pause(0.1)
                if app.snap and app.snap["run"]["key"] == key:
                    break
            assert app.snap["run"]["key"] == key


def test_runs_prints_the_key_after_the_title(capsys):
    _legacy("same", events.make("run_start", "same", title="Invented title"))
    assert cli.main(["runs"]) == 0
    out = capsys.readouterr().out
    assert out.count("\n") == 1 and out.index("Invented title") < out.index("runs:same")


@pytest.mark.parametrize("command", ["web", "tui"])
def test_the_command_line_names_the_other_files_of_a_run(command, monkeypatch, capsys):
    module = pytest.importorskip({"web": "agentmon.web.server", "tui": "agentmon.tui.app"}[command])
    opened = []
    monkeypatch.setattr(module, {"web": "serve", "tui": "launch"}[command], lambda **kw: opened.append(kw["run"]) or 0)
    new, _old = _both()
    assert cli.main([command, "--run", "same"]) == 0
    out, err = capsys.readouterr()
    assert out == "" and "runs:same" in err and new.stem not in err
    for args in (["--run", "runs:same"], ["--run", "latest"], []):
        assert cli.main([command, *args]) == 0
        assert capsys.readouterr() == ("", "")
    assert opened == ["same", "runs:same", "latest", None]


# --------------------------------------------------------------------------- links and paths into the old folder
def _link(kind: str, target: Path, name: Path) -> None:
    name.parent.mkdir(parents=True, exist_ok=True)
    if os.name == "nt" and target.is_dir():
        import _winapi

        return _winapi.CreateJunction(str(target), str(name))  # needs no privilege
    try:
        os.link(target, name) if kind == "hard link" else name.symlink_to(target)
    except OSError:
        pytest.skip("this account may not create such links")


@pytest.mark.parametrize("kind", ["existing", "new", "dots", "relative", "other case", "linked folder", "dangling link"])
def test_a_path_into_the_old_folder_is_refused(tmp_path, monkeypatch, kind):
    old = _legacy("old", _note())
    before, new = old.read_bytes(), old.with_name("new.jsonl")
    path = {"existing": old, "new": new, "dots": old.parent / "x" / ".." / "new.jsonl", "relative": Path("new.jsonl"),
            "other case": old.parent.with_name("RUNS") / "new.jsonl"}.get(kind, tmp_path / "link")
    if kind == "relative":
        monkeypatch.chdir(old.parent)
    elif kind == "other case" and not path.parent.exists():
        pytest.skip("this file system tells upper from lower case")
    elif kind == "linked folder":
        _link("symlink", old.parent, path)
        path /= "new.jsonl"
    elif kind == "dangling link":
        _link("symlink", new, path)
    with pytest.raises(OSError):
        sink.append(_note(), path)
    assert old.read_bytes() == before and list(old.parent.iterdir()) == [old]


def test_a_sessions_folder_that_is_the_old_folder_is_not_written():
    old = _legacy("old", _note())
    _link("symlink", old.parent, paths.runs_dir())
    with pytest.raises(OSError):
        sink.append(_note())
    assert list(old.parent.iterdir()) == [old]


@pytest.mark.parametrize("kind", ["hard link", "symlink"])
def test_a_post_never_writes_through_a_linked_session_file(sender, tmp_path, kind):
    old, elsewhere = _legacy("old", _note()), tmp_path / "elsewhere"
    elsewhere.write_bytes(b"mine\n")
    before = old.read_bytes()
    for run, target in (("r", old), ("s", elsewhere)):
        _link(kind, target, paths.run_file(run))
        assert sender.post("/api/events", json=_note(run)).status_code == 500
        assert sink.failures(paths.run_file(run)) == 1
    assert old.read_bytes() == before and elsewhere.read_bytes() == b"mine\n"


def test_a_chosen_path_that_is_a_hard_link_to_an_old_file_is_refused(tmp_path):
    old = _legacy("old", _note())
    before = old.read_bytes()
    _link("hard link", old, tmp_path / "x.jsonl")
    with pytest.raises(OSError):
        sink.append(_note(), tmp_path / "x.jsonl")
    assert old.read_bytes() == before


def test_a_chosen_path_with_several_names_is_refused(tmp_path):
    deep = _legacy("sub/old", _note())
    before = deep.read_bytes()
    _link("hard link", deep, tmp_path / "x.jsonl")
    with pytest.raises(OSError):
        sink.append(_note(), tmp_path / "x.jsonl")
    assert deep.read_bytes() == before


@pytest.mark.parametrize("spelling", ["name", "folder and name", "dots", "linked folder"])
def test_a_linked_session_file_is_refused_however_it_is_named(tmp_path, monkeypatch, spelling):
    elsewhere, session = tmp_path / "elsewhere", paths.run_file("r")
    elsewhere.write_bytes(b"mine\n")
    _link("symlink" if os.name != "nt" else "hard link", elsewhere, session)
    monkeypatch.chdir(session.parent if spelling == "name" else paths.home())
    path = {"name": Path(session.name), "folder and name": Path("sessions") / session.name,
            "dots": paths.home() / "sessions" / ".." / "sessions" / session.name}.get(spelling)
    if path is None:
        _link("symlink", session.parent, tmp_path / "link")
        path = tmp_path / "link" / session.name
    with pytest.raises(OSError):
        sink.append(_note(), path)
    assert elsewhere.read_bytes() == b"mine\n"


def test_a_folder_swapped_for_the_old_one_before_opening_is_noticed(tmp_path, monkeypatch):
    old, real = _legacy("old", _note()), sink._open_retrying
    before, folder = old.read_bytes(), tmp_path / "chosen"

    def swap_then_open(*args, **kw):
        folder.rmdir()
        _link("symlink", old.parent, folder)
        return real(*args, **kw)

    monkeypatch.setattr(sink, "_open_retrying", swap_then_open)
    with pytest.raises(OSError):
        sink.append(_note(), folder / "old.jsonl")
    assert old.read_bytes() == before


@pytest.mark.parametrize("kind", ["file", "link in the old folder"])
def test_the_demo_deletes_nothing_in_the_old_folder(tmp_path, kind):
    old = _legacy(paths.run_file("demo").stem, _note())
    if kind != "file":
        old.replace(tmp_path / "moved")
        _link("symlink", tmp_path / "moved", old)
    _link("symlink", old.parent, paths.runs_dir())
    for path in (None, old):
        with pytest.raises(OSError):
            demo.run(instant=True, path=path, echo=lambda _: None)
        assert old.exists()


# --------------------------------------------------------------------------- odd entries in a folder
def test_only_the_last_ending_is_left_out_of_a_key():
    made = [_legacy(name, _note("r")) for name in ("", ".jsonl", "a", "a.jsonl", "a.b")]
    assert len({tail.key_of(path) for path in made}) == len(made)
    for path in made:
        assert [r.path for r in tail.find(tail.key_of(path))] == [path]
    assert tail.key_of(made[-1]) == "runs:a.b"


def test_an_unfinished_line_gives_no_run_id():
    whole, cut = _legacy("whole", _note("r"), mtime=1_000_000_000), _legacy("cut", _note("r"))
    cut.write_bytes(b"{\n" * 3 + cut.read_bytes().rstrip(b"\n"))
    assert [r.path for r in tail.find("r")] == [whole]
    assert tail.list_runs()[0].id == "cut"
    cut.write_bytes(cut.read_bytes() + b"\n")
    assert tail.list_runs()[0].id == "r"


def test_an_id_from_an_event_goes_before_one_from_a_file_name(client):
    def unfinished(name: str, mtime: float) -> Path:
        path = _legacy(name)
        path.write_bytes(json.dumps(_note("cut")).encode())
        os.utime(path, (mtime, mtime))
        return path

    new, old = sink.append(_note("run")), _legacy("old", _note("run"), mtime=1_000_000_000)
    names = [unfinished("run", 4_000_000_001), unfinished("run-2", 4_000_000_000)]
    assert [r.path for r in tail.find("run")] == [new, old, names[0]]
    assert [r.path for r in tail.find("ru")] == [new, old, *names]
    assert tail.resolve("run") == new and tail.find("runs:run")[0].path == names[0]
    assert client.get("/api/runs/run/snapshot").json()["run"]["key"] == tail.key_of(new)
    assert client.get("/api/runs/run/events.jsonl").content == new.read_bytes()
    assert [r.path for r in tail.find("run-")] == [r.path for r in tail.find("run-2")] == [names[1]]
    assert client.get("/api/runs/run-2/snapshot").status_code == 200


@pytest.mark.parametrize("damaged", [b"{\n" * 999, b"{\n" * 1000, b"x" * 1_900_000 + b"\n", b"x" * 2_000_000 + b"\n",
                                     (b"x" * 700_000 + b"\n") * 3, b"x" * 9_000_000],
                         ids=["999", "1000", "under 2 MB", "2 MB", "2 MB in 3 lines", "one line"])
def test_the_search_for_a_run_id_is_bounded(monkeypatch, damaged):
    path, read = _legacy("name", _note("real")), []
    path.write_bytes(damaged + path.read_bytes())

    class Counting:
        def __init__(self, *args, **kw):
            self.fh = open(*args, **kw)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            read.append(self.fh.tell())
            self.fh.close()

        def __iter__(self):
            return iter(self.fh)

        def readline(self, size=-1):
            return self.fh.readline(size)

    monkeypatch.setattr(tail, "open", Counting, raising=False)
    found = damaged in (b"{\n" * 999, b"x" * 1_900_000 + b"\n")
    assert [r.id for r in tail.list_runs()] == ["real" if found else "name"]
    assert read[0] <= 2_000_000


def _first_frame(run: str | None) -> dict:
    from agentmon.web import server

    async def connected() -> bool:
        return False

    async def first() -> str:
        stream = server.stream_snapshots(run, connected)
        try:
            return await asyncio.wait_for(anext(stream), 5)
        finally:
            await stream.aclose()

    return json.loads(asyncio.run(first()).encode("utf-8").split(b"data: ", 1)[1])


def test_a_missing_key_opens_no_other_file(client):
    _legacy("one", _note("runs:gone-and-more"))
    _legacy("two", _note("runs:gone"))
    _legacy("three", _note("file:gone"))
    _legacy("four", _note("plain-run"))
    for run in ("runs:gone", "file:gone", "sessions:gone", "plain"):
        for what in ("snapshot", "events.jsonl"):
            assert client.get(f"/api/runs/{run}/{what}").status_code == 404, run
        assert _first_frame(run) == {"run": run}
    assert client.get("/api/runs/plain-run/snapshot").json()["run"]["key"] == "runs:four"


def test_many_damaged_lines_do_not_hide_the_run_id():
    path = _legacy("name", events.make("run_start", "real", title="Far down"))
    path.write_bytes(b"{\n" * 50 + path.read_bytes())
    other = _legacy("other", _note("real-2"), mtime=4_000_000_000)
    assert [r.path for r in tail.find("real")] == [path] and tail.resolve(None) == other
    assert {r.id: r.title for r in tail.list_runs()} == {"real": None, "real-2": None}


@pytest.mark.parametrize("kind", ["folder", "dangling link", "gone"])
def test_an_entry_that_is_no_file_is_not_a_run(client, monkeypatch, kind):
    good, odd = _legacy("good", _note("good"), mtime=1_000_000_000), paths.legacy_dir() / "odd.jsonl"
    if kind == "folder":
        odd.mkdir()
    elif kind == "dangling link":
        _link("symlink", odd.with_name("nothing"), odd)
    else:
        real = Path.glob
        monkeypatch.setattr(Path, "glob", lambda self, pattern: [*real(self, pattern), self / odd.name])
    assert tail.run_files() == [good] and [r.path for r in tail.list_runs(good.parent)] == [good]
    assert [r["id"] for r in client.get("/api/runs").json()] == ["good"]
    assert _first_frame(None)["run"]["id"] == "good"


def test_names_that_are_not_unicode_can_be_listed_and_told_apart(client):
    names = ["a\udcff", "a\udcfe"] + (["a\\udcff"] if os.name != "nt" else [])
    try:
        made = [_legacy(name) for name in names]  # empty: only the name can give an id
    except OSError:
        pytest.skip("this file system refuses such names")
    listed = client.get("/api/runs").json()
    assert len({r["key"] for r in listed}) == len(made) == len(listed)
    assert {r["key"] for r in listed} == {f"runs:{r['id']}" for r in listed}
    for path in made:
        key = tail.key_of(path)
        assert [r.path for r in tail.find(key)] == [path]
        os.utime(path, (4_000_000_000, 4_000_000_000))
        run = _first_frame(None)["run"]
        assert (run["key"], run["id"]) == (key, key.removeprefix("runs:"))
        os.utime(path, (1, 1))
