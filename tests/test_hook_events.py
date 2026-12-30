"""What the hooks write for calls, subagents and session ends (one event per system call, no shared state)."""

import io
import json
import os
import re
import subprocess
import sys
from itertools import count
from pathlib import Path

import pytest

from agentmon import demo, paths
from agentmon.hooks import agents, generic
from agentmon.hooks import claude_code as cc

ADAPTERS = ("claude", "codex", "qwen", "gemini", "kimi")
REPORTED = {"claude": True, "codex": False, "qwen": True, "gemini": False, "kimi": True}
NAMES = {a: ("PreToolUse", "PostToolUse", "tool_response") for a in ("claude", "codex", "qwen")}
NAMES["gemini"] = ("BeforeTool", "AfterTool", "tool_response")
NAMES["kimi"] = ("PreToolUse", "PostToolUse", "tool_output")


def tr(agent, name, **fields):
    return agents.translate(agent, {"session_id": "s", "hook_event_name": name, "tool_name": "Shell", **fields}, 1e9)


def one(events, etype):
    found = [e for e in events if e["type"] == etype]
    assert len(found) == 1, events
    return found[0]


def test_call_key_covers_the_tool_and_the_complete_input():
    long = "x" * 5000
    key = cc.call_key("Shell", {"command": long + "a", "n": 1})
    assert re.fullmatch("[0-9a-f]{32}", key)
    assert key == cc.call_key("Shell", {"n": 1, "command": long + "a"})
    assert key != cc.call_key("Shell", {"command": long + "b", "n": 1})
    assert key != cc.call_key("Read", {"command": long + "a", "n": 1})


@pytest.mark.parametrize("response,expected", [
    ({"exit_code": 0, "error": "x"}, "failed"), ({"exit_code": 2}, "failed"), ({"exitCode": 0}, "success"),
    ({"returncode": 1}, "failed"), ({"is_error": True}, "failed"), ({"isError": True, "exit_code": 0}, "failed"),
    ({"interrupted": True}, "failed"), ({"error": {"message": "no"}}, "failed"),
    ({"error": "", "exit_code": 0}, "success"), ({"error": False, "interrupted": False}, None), ({"error": None}, None),
    ({}, None), ("plain text", None), (None, None),
    ({"exit_code": 2.0}, "failed"), ({"exit_code": 0.0}, "success"), ({"exit_code": True}, None), ({"exit_code": 1.5}, None),
    ({"exit_code": float("inf")}, None),
])
@pytest.mark.parametrize("agent", ADAPTERS)
def test_outcome_of_a_finished_call(agent, response, expected):
    expected = expected or ("success" if REPORTED[agent] else "unknown")
    assert cc.outcome_of(response, REPORTED[agent]) == expected
    _, post, field = NAMES[agent]
    end = one(tr(agent, post, tool_use_id="t", **{field: response}), "step_end")
    assert end["outcome"] == expected
    assert end["status"] == ("error" if expected == "failed" else "done")


@pytest.mark.parametrize("agent", ["claude", "qwen", "kimi"])
def test_a_failure_event_is_always_failed(agent):
    end = one(tr(agent, "PostToolUseFailure", tool_use_id="t"), "step_end")
    assert (end["outcome"], end["status"]) == ("failed", "error")


@pytest.mark.parametrize("agent", ADAPTERS)
def test_keys_and_ids(agent):
    pre, post, _ = NAMES[agent]
    given = {"command": "ls"}
    key = cc.call_key("Shell", given)
    for name in ("tool_call_id", "tool_use_id", "call_id"):
        start = one(tr(agent, pre, tool_input=given, **{name: "id-1"}), "step_start")
        end = one(tr(agent, post, tool_input=given, **{name: "id-1"}), "step_end")
        assert (start["step"], start["key"], end["step"]) == ("id-1", key, "id-1") and "key" not in end
    start = one(tr(agent, pre, tool_input=given), "step_start")
    end = one(tr(agent, post, tool_input=given), "step_end")
    own = f"{key[:12]}-[0-9a-f]+-{os.getpid()}"
    assert re.fullmatch(own, start["step"]) and re.fullmatch(own, end["step"]) and start["key"] == key
    assert end.get("key") == (key if agent in generic.FLAVORS else None)


@pytest.mark.parametrize("ids,want", [
    ({"tool_use_id": 0}, "0"), ({"call_id": 7}, "7"), ({"tool_call_id": [], "tool_use_id": "b"}, "b"),
    ({"tool_call_id": "", "tool_use_id": True, "call_id": "c"}, "c"),
    ({"tool_call_id": "a", "tool_use_id": "b"}, "a"), ({"tool_call_id": False, "call_id": float("nan")}, None),
    ({"tool_call_id": "  ", "call_id": "c"}, "c"), ({"tool_use_id": "  "}, None),
])
@pytest.mark.parametrize("agent", ADAPTERS)
def test_the_first_valid_provider_id_counts(agent, ids, want, monkeypatch):
    monkeypatch.setattr(cc.time, "time_ns", count(1).__next__)  # two real calls can fall into one tick
    pre, post, _ = NAMES[agent]
    start, end = one(tr(agent, pre, **ids), "step_start"), one(tr(agent, post, **ids), "step_end")
    assert (start["step"] == end["step"] == want) if want else (start["step"] != end["step"])


def test_the_summary_names_an_exit_code():
    assert [cc._summary("Bash", {"exit_code": c}) for c in (2, 2.0, True)] == ["exit 2", "exit 2", "ok"]


@pytest.mark.parametrize("response,want", [
    ({"exitCode": 0, "returncode": 2.0}, "exit 2"), ({"exitCode": 0, "error": "denied"}, "denied"),
    ({"exitCode": 0, "error": {"message": "denied"}}, "denied"), ({"exitCode": 0, "interrupted": True}, "interrupted"),
    ({"exitCode": 0, "is_error": True, "stdout": "text"}, "text"), ({"exitCode": 0, "error": ""}, "exit 0"),
    ({"exitCode": 0, "error": {"code": 5}}, "ok"),
])
def test_a_failed_result_never_says_exit_0(response, want):  # the reader drops an "ok" that is none
    assert cc._summary("Bash", response) == want


@pytest.mark.parametrize("agent", ADAPTERS)
def test_a_prompt_start_has_a_key(agent):
    name = "BeforeAgent" if agent == "gemini" else "UserPromptSubmit"
    assert one(tr(agent, name, prompt="hello"), "step_start")["key"]


@pytest.mark.parametrize("agent", ADAPTERS)
def test_resume_is_flagged_only_when_the_provider_says_so(agent):
    for source in ("startup", "clear", None):
        out = tr(agent, "SessionStart", **({"source": source} if source else {}))
        assert not any("resume" in e for e in out)
    out = tr(agent, "SessionStart", source="resume")
    assert [(e["type"], e.get("resume")) for e in out] == [("run_start", True), ("agent_start", True)]


@pytest.mark.parametrize("agent", ADAPTERS)
def test_session_end_ends_the_main_agent_first(agent):
    out = tr(agent, "SessionEnd")
    assert [(e["type"], e.get("agent")) for e in out] == [("agent_end", "main"), ("run_end", None)]


def test_the_demo_ends_its_lead_agent_just_before_the_run():
    offset, fields = next((o, f) for o, t, f in demo.SCRIPT if t == "agent_end" and f["agent"] == "orch")
    assert offset == pytest.approx(demo.SCRIPT[-1][0] - 0.05) and demo.SCRIPT[-1][1] == "run_end" and fields


def _meta(path, call="toolu_1"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"toolUseId": call}), encoding="utf-8")


def test_spawn_call_reads_the_metadata_file(tmp_path):
    stop = {"agent_id": "a1", "agent_transcript_path": str(tmp_path / "x" / "agent-a1.jsonl")}
    start = {"agent_id": "a1", "transcript_path": str(tmp_path / "sess.jsonl")}
    assert cc.spawn_call(stop) is None and cc.spawn_call(start) is None and cc.spawn_call({}) is None
    _meta(tmp_path / "x" / "agent-a1.meta.json", "toolu_stop")
    _meta(tmp_path / "sess" / "subagents" / "agent-a1.meta.json", "toolu_start")
    assert cc.spawn_call(stop) == "toolu_stop" and cc.spawn_call(start) == "toolu_start"


@pytest.mark.parametrize("content", [
    b"not json", b"[1]", b"{}", b'{"toolUseId": 5}', b'{"toolUseId": ""}', b"\xff\xfe", b"[" * 60_000,
    b'{"toolUseId": "t"}' + b" " * 65_536,
])
def test_spawn_call_gives_up_on_a_bad_file(tmp_path, content):
    (tmp_path / "agent.meta.json").write_bytes(content)
    assert cc.spawn_call({"agent_transcript_path": str(tmp_path / "agent.jsonl")}) is None


@pytest.mark.parametrize("agent_id", ["x/../../../other/agent-b", "x\\..\\..\\..\\other\\agent-b", "x/b", "a\0b", ""])
def test_spawn_call_stays_in_its_folder(tmp_path, agent_id):
    folder = tmp_path / "sess" / "subagents"
    _meta(tmp_path / "other" / "agent-b.meta.json")
    _meta(folder / "agent-x" / "b.meta.json")
    _meta(folder / "agent-.meta.json")
    assert cc.spawn_call({"agent_id": agent_id, "transcript_path": str(tmp_path / "sess.jsonl")}) is None


@pytest.mark.skipif(not hasattr(os, "O_NOFOLLOW"), reason="links are followed here")
def test_spawn_call_follows_no_link(tmp_path):
    _meta(tmp_path / "real.json")
    (tmp_path / "agent.meta.json").symlink_to(tmp_path / "real.json")
    assert cc.spawn_call({"agent_transcript_path": str(tmp_path / "agent.jsonl")}) is None


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="no named pipes")
def test_spawn_call_does_not_wait_for_a_pipe(tmp_path):
    os.mkfifo(tmp_path / "agent.meta.json")
    code = "import sys; from agentmon.hooks import claude_code as cc; print(cc.spawn_call({'agent_transcript_path': sys.argv[1]}))"
    done = subprocess.run([sys.executable, "-c", code, str(tmp_path / "agent.jsonl")], capture_output=True, text=True, timeout=30)
    assert done.stdout.strip() == "None", done.stderr
    fd = os.open(tmp_path / "agent.meta.json", os.O_RDWR | os.O_NONBLOCK)
    try:
        os.write(fd, b'{"toolUseId": "t"}')  # nor does it read one
        assert cc.spawn_call({"agent_transcript_path": str(tmp_path / "agent.jsonl")}) is None
    finally:
        os.close(fd)


@pytest.mark.parametrize("agent", ["claude", "qwen"])
def test_subagents_state_the_call_and_no_parent(tmp_path, agent):
    log = tmp_path / "agent-a1.jsonl"
    _meta(tmp_path / "agent-a1.meta.json")
    for name, etype in (("SubagentStart", "agent_start"), ("SubagentStop", "agent_end")):
        ev = one(tr(agent, name, agent_id="a1", agent_transcript_path=str(log)), etype)
        assert ev["spawned_by"] == "toolu_1" and "parent" not in ev
    ev = one(tr(agent, "SubagentStart", agent_id="a2"), "agent_start")
    assert "spawned_by" not in ev and "parent" not in ev


def test_codex_does_not_read_the_metadata_of_claude(tmp_path, monkeypatch):
    monkeypatch.setattr(cc, "spawn_call", lambda payload: pytest.fail("read"))
    _meta(tmp_path / "agent-a1.meta.json")
    for name, etype in (("SubagentStart", "agent_start"), ("SubagentStop", "agent_end")):
        ev = one(tr("codex", name, agent_id="a1", agent_transcript_path=str(tmp_path / "agent-a1.jsonl")), etype)
        assert "spawned_by" not in ev and "parent" not in ev


def test_kimi_subagents_have_no_parent():
    assert "parent" not in one(tr("kimi", "SubagentStart", agent_name="explorer"), "agent_start")


@pytest.mark.parametrize("agent", ["gemini", "kimi"])
def test_tool_calls_create_no_state_file(agent):
    pre, post, _ = NAMES[agent]
    for name in (pre, post, "SessionEnd"):
        raw = json.dumps({"session_id": "s", "hook_event_name": name, "tool_name": "glob"})
        assert agents.handle(agent, io.StringIO(raw)) == 0
    assert not (paths.home() / "state").exists()


@pytest.mark.parametrize("agent", ["gemini", "kimi"])
def test_a_session_end_keeps_the_totals_of_codex(agent):
    def request() -> dict:
        usage = {"input_tokens": 10, "output_tokens": 1}
        return one(tr("codex", "PostModelRequest", token_usage=usage), "usage")["tokens"]

    request()
    tr(agent, "SessionEnd")
    assert request() == {"in": 20, "out": 2, "cache_read": 0}


def test_parallel_hook_processes_lose_nothing():
    """5 processes x 12 calls: every start and end is written, under an id of its own."""
    code = ("import io, json, time\n"
            "from agentmon.hooks import agents\n"
            "for _ in range(12):\n"
            "    for name in ('BeforeTool', 'AfterTool'):\n"
            "        raw = {'session_id': 'race', 'hook_event_name': name, 'tool_name': 'T', 'tool_input': {'x': 1}}\n"
            "        agents.handle('gemini', io.StringIO(json.dumps(raw)))\n"
            "        time.sleep(0.02)\n")  # a real hook is one process per event: let a coarse clock move on
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}
    procs = [subprocess.Popen([sys.executable, "-c", code], env=env, stdout=subprocess.DEVNULL,
                              stderr=subprocess.PIPE) for _ in range(5)]
    assert [p.wait(timeout=60) for p in procs] == [0] * 5, [p.stderr.read() for p in procs]
    lines = paths.run_file("race", "gemini-cli").read_text(encoding="utf-8").splitlines()
    events = [json.loads(line) for line in lines if line]
    for etype in ("step_start", "step_end"):
        ids = [e["step"] for e in events if e["type"] == etype]
        assert len(ids) == 60 and len(set(ids)) == 60
    assert not (paths.home() / "state").exists()
