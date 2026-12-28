# Contributing

## Setup
```bash
git clone https://github.com/FugginOld-Homelab/agentmon && cd agentmon
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/pytest -q
```

## Working on the UIs
```bash
# a frozen mid-run snapshot (matches the design mockups)
.venv/bin/agentmon demo --instant --until 55
# or a live replay at 4× speed in one terminal…
.venv/bin/agentmon demo --speed 4
# …and a UI in another
.venv/bin/agentmon web --open
.venv/bin/agentmon tui
```
Set `AGENTMON_HOME=/tmp/am` to keep test runs out of `~/.agentmon`.

## Rules of the road
- The core (`events`, `store`, `layout`, `tail`, `sink`, `paths`, `hooks`, `cli`) must stay
  **stdlib-only**, because the Claude Code hook imports it on every tool call.
- UI code renders only from `Run.snapshot()`. If a UI needs new data, add it to the
  snapshot (and a test) rather than reaching into `Run` directly.
- New event fields must be optional and documented in `docs/EVENTS.md`.
- The hook must never exit non-zero, and writes nothing to stdout, except exactly `{}` for CLIs that parse
  hook output as JSON (`agents.JSON_STDOUT`: Codex, Gemini). Kimi injects non-empty stdout into the model's context.
- Tests must not touch the real home directory: `tests/conftest.py` redirects `HOME` and `USERPROFILE`
  (`Path.home()` reads the latter on Windows). A new installer needs a test that proves it writes under the fake home.

## No personal data
Nothing personal or about a real environment goes into the repository: no private addresses, home folders,
e-mail addresses, hardware IDs, keys, private names, local files or unapproved images and binary files.
Tests and examples use invented data. Exceptions are lines in `tools/repo-data-allow.txt`, which count once staged.
Local files and commit messages have no exceptions.

```bash
git config core.hooksPath tools/githooks                  # once per clone: check commits, merges, `git am` and messages
python tools/check_repo_data.py --all --patterns-only     # check all tracked files by hand
```
Your own private names go into `.git/info/agentmon-denylist`, UTF-8, one per line, `#` for comments. It is
never committed. The hooks refuse every commit until it holds at least one name.
The hooks do not cover everything:
- `git cherry-pick`, `git revert` and `git rebase` run no check.
- A checkout without `tools/githooks` runs none either, without a warning (`core.hooksPath` is relative).
- `git commit --no-verify` and `git am --no-verify` skip the hooks.
- The check in CI does not exist until task 1.1, and it will check neither private names nor commit messages.

## Layout
```
src/agentmon/          core + CLI
src/agentmon/web/      FastAPI server + static frontend (no build step)
src/agentmon/tui/      Textual app + text renderers
tests/                 pytest (core, hook adapter, CLI, web, tui)
docs/                  EVENTS (schema), ARCHITECTURE, this file
examples/              emitting events from Python, shell and HTTP
```
