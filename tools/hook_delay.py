"""Measure how long an agent waits for one agentmon hook, using the command that `install-hooks` writes.

    python tools/hook_delay.py --runs 1000 --shell bash [--writers 16] [--transcript-mb 40] [--python PATH]

PATH is an interpreter that has agentmon installed (default: this one). Everything is written to a temporary folder.
Exit code 1 if any hook failed, printed something else than it may, or was not recorded.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

LABEL = {"claude": "claude-code", "codex": "codex", "qwen": "qwen-code", "gemini": "gemini-cli", "kimi": "kimi-cli"}
ANSWER = {"codex": b"{}", "gemini": b"{}"}
CASES = [("claude", "SessionStart", True), ("claude", "SessionEnd", True), ("claude", "PreToolUse", False),
         ("codex", "SessionStart", True), ("codex", "SessionEnd", True), ("codex", "PostModelRequest", True),
         ("codex", "PreToolUse", False), ("qwen", "SessionStart", True), ("qwen", "SessionEnd", True),
         ("qwen", "PreToolUse", False), ("gemini", "BeforeTool", True), ("kimi", "PreToolUse", True)]
NOISE = """import sys, time
from agentmon import events, sink
while True:
    sink.append(events.make('note', sys.argv[1], provider=sys.argv[2], text='noise' + 'x' * 500)); time.sleep(0.005)
"""


def installed_command(python: str, agent: str, shell: str) -> str:
    code = "import sys; from agentmon.hooks.claude_code import hook_command; print(hook_command(sys.argv[1]))"
    text = subprocess.run([python, "-c", code, agent], capture_output=True, text=True, check=True).stdout.strip()
    if shell in ("powershell", "cmd"):  # these cannot start a quoted path: use the plain form with forward slashes
        text = re.sub(r"^(['\"])(.+?)\1", lambda m: m.group(2).replace("\\", "/"), text)
    return text


def through(shell: str, line: str) -> list[str]:
    if shell == "bash":  # on Windows a plain "bash" can be WSL, but the agents use Git Bash
        git_bash = Path("C:/Program Files/Git/bin/bash.exe")
        return [str(git_bash) if git_bash.exists() else shutil.which("bash") or "bash", "-c", line]
    if shell == "powershell":
        return ["powershell", "-NoProfile", "-Command", line]
    return ["cmd", "/c", line]


def timed(cmd: list[str], data: bytes, env: dict[str, str]) -> tuple[float, subprocess.CompletedProcess]:
    start = time.perf_counter()
    done = subprocess.run(cmd, input=data, env=env, capture_output=True, check=False)
    return (time.perf_counter() - start) * 1000, done


def p95(values: list[float]) -> float:
    return sorted(values)[max(0, -(-len(values) * 95 // 100) - 1)]


def recorded(home: Path, run: str) -> int:
    count = 0
    for path in home.rglob("*.jsonl"):
        for raw in path.read_bytes().split(b"\n"):
            try:
                event = json.loads(raw)
            except ValueError:
                continue
            count += event.get("run") == run and not str(event.get("text", "")).startswith("noise")
    return count


def transcript(path: Path, agent: str, megabytes: int) -> None:
    """Invented entries in the shape each agent uses."""
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        size = n = 0
        while size < megabytes * 1_000_000:
            n += 1
            use = {"input_tokens": 10, "output_tokens": 5, "cached_input_tokens": 0, "total_tokens": 15}
            row = ({"type": "assistant", "timestamp": "2026-01-01T00:00:00.000Z", "effort": "medium", "pad": "x" * 6000,
                    "message": {"id": f"m{n}", "model": "example", "usage": use}} if agent == "claude" else
                   {"type": "event_msg", "timestamp": "2026-01-01T00:00:00.000Z", "pad": "x" * 6000, "payload":
                    {"type": "token_count", "info": {"last_token_usage": use,
                                                     "total_token_usage": {k: v * n for k, v in use.items()}}}})
            size += fh.write(json.dumps(row) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=int, default=1000)
    parser.add_argument("--writers", type=int, default=0, help="background writers to the same run")
    parser.add_argument("--transcript-mb", type=int, default=0, help="size of the transcript read at session end")
    parser.add_argument("--shell", choices=["bash", "powershell", "cmd"], default="bash")
    parser.add_argument("--python", default=sys.executable)
    args = parser.parse_args()
    bad = 0
    print(f"{sys.platform}, shell {args.shell}, {args.runs} runs, {args.writers} writers, "
          f"transcript {args.transcript_mb} MB\n")
    print("| Adapter | Event | Agent waits | p95 ms | p95 added ms | slowest ms | failed | recorded |\n"
          "|---|---|---|---|---|---|---|---|")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        for agent, event, waits in CASES:
            run, home = f"delay-{agent}-{event.lower()}", Path(folder) / f"{agent}-{event}"
            env = {**os.environ, "AGENTMON_HOME": str(home)}
            env.pop("AGENTMON_DISABLE", None)
            body = {"session_id": run, "cwd": folder, "hook_event_name": event, "tool_name": "Bash",
                    "tool_use_id": "t", "tool_input": {"command": "x" * 8192}, "turn_id": "u", "status": "completed",
                    "token_usage": {"input_tokens": 1, "output_tokens": 1}}
            if args.transcript_mb and event == "SessionEnd" and agent in ("claude", "codex"):
                path = Path(folder) / f"{agent}.transcript"
                transcript(path, agent, args.transcript_mb)
                body["transcript_path"] = str(path)
            data = json.dumps(body).encode("utf-8")
            line = installed_command(args.python, agent, args.shell)
            hook = through(args.shell, line)
            bare = through(args.shell, line.split(" -m agentmon")[0].rsplit(" -", 1)[0] + " -c 0")
            total, added, failed = [], [], 0
            writers = [subprocess.Popen([args.python, "-c", NOISE, run, LABEL[agent]], env=env)
                       for _ in range(args.writers)]
            try:
                for _ in range(args.runs):
                    shutil.rmtree(home / "state", ignore_errors=True)  # every session end reads the whole transcript
                    base, _done = timed(bare, b"", env)
                    took, done = timed(hook, data, env)
                    total.append(took)
                    added.append(took - base)
                    failed += done.returncode != 0 or done.stdout.strip() != ANSWER.get(agent, b"")
            finally:
                for w in writers:
                    w.kill()
                    w.wait()
            kept = recorded(home, run)
            bad += failed + (kept < args.runs)
            print(f"| {agent} | {event} | {'yes' if waits else 'no'} | {p95(total):.0f} | {p95(added):.0f} "
                  f"| {max(total):.0f} | {failed} | {kept} of at least {args.runs} |", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
