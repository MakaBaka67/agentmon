"""Follow run files on disk and keep a reduced ``Run`` up to date."""

from __future__ import annotations

import hashlib
import os
import stat
from dataclasses import dataclass
from operator import itemgetter
from pathlib import Path

from . import paths, sink
from .events import parse_line, parse_ts
from .store import Run, timed

TITLE_LINES = 20  # a title is only looked for in so many lines that are not blank
# shortcut: a run whose first valid event comes later than this is listed by its file name. Keep the ids that were
# found between two scans if that is ever too little: every scan of the run list reads up to this much of each file.
ID_LINES, ID_BYTES = 1000, 2_000_000
BLOCK = 1 << 20


def sort_key(event: dict, pos: int) -> tuple[float, int, int]:
    """Order of events: by time, then run starts, everything else, ends, and starts with ``resume``, then by position."""
    kind, resumed = event["type"], event.get("resume") is True
    if kind in ("run_start", "agent_start") and resumed:
        rank = 4
    elif kind == "run_start":
        rank = 0
    else:  # also agent_start, until 1.6.3: a parent is still found through the call that stands before it in the file
        rank = {"agent_end": 2, "run_end": 3}.get(kind, 1)
    return parse_ts(event["ts"]) if "ts" in event else 0.0, rank, pos


class RunWatcher:
    """Applies the events of one run file by their time. Call ``poll()`` periodically."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.run = Run(clean_stem(self.path))
        self.run.key = key_of(self.path)
        self._offset = 0
        self._partial = b""
        self._inode: int | None = None
        self._mtime: int | None = None
        self._hash = hashlib.sha256()  # of everything before the offset
        self._events: list[tuple[tuple, dict]] = []  # sorted, with their keys
        self._read = 0  # valid events in the file so far
        self._time = 0.0  # of the last event in the file
        self._untimed: set[int] = set()  # positions of the events that take the time of the event before them
        self._bad = 0  # events that could not be applied
        self._log_state: object = self  # size and times of the failure log. None if there is none
        self.skipped = 0

    def poll(self) -> bool:
        """Read any new complete lines. Returns True if the run changed."""
        old, before = self.run, (self.run.damaged, self.run.unconfirmed)
        try:
            chunk = self._next_chunk()
        except FileNotFoundError:
            chunk = None
        emptied = self.run is not old and old.event_count > 0  # started over: what was shown is gone
        if chunk is None:
            return emptied
        lines = (self._partial + chunk).split(b"\n")
        self._partial = lines.pop()  # last piece has no newline yet
        new = []
        for raw in lines:
            ev = parse_line(raw.decode("utf-8", errors="replace"))
            if ev is None:
                if raw.strip():
                    self.skipped += 1
                continue
            if self._read == 0:
                self.run.id = ev["run"]
            if "ts" not in ev:
                self._untimed.add(self._read)
            ev = timed(ev, self._time)
            self._time = parse_ts(ev["ts"])
            new.append((sort_key(ev, self._read), ev))
            self._read += 1
        unconfirmed = self._unconfirmed()
        if new:
            self._apply(sorted(new, key=itemgetter(0)))
        self.run.key = key_of(self.path)  # it can be a new run
        self.run.damaged = self.skipped + self._bad
        self.run.unconfirmed = unconfirmed
        return bool(new) or emptied or before != (self.run.damaged, self.run.unconfirmed)

    def _apply(self, todo: list[tuple[tuple, dict]]) -> None:
        late = bool(self._events) and todo[0][0] < self._events[-1][0]
        self._events += todo
        if late:
            self._events.sort(key=itemgetter(0))
            self.run, todo = Run(self.run.id), self._events
        while (failed := self._first_failure(todo)) is not None:
            self._events.remove(failed)
            self._bad += 1
            self._retime()
            self.run, todo = Run(self.run.id), self._events  # it may have changed something before it failed

    def _retime(self) -> None:
        """Inherited times again, from the events that are left: a discarded one has no time to give."""
        before, items = 0.0, []
        for (_, _, pos), ev in sorted(self._events, key=lambda item: item[0][2]):
            if pos in self._untimed:
                ev = {**ev, "ts": before}
            before = parse_ts(ev["ts"])
            items.append((sort_key(ev, pos), ev))
        self._events, self._time = sorted(items, key=itemgetter(0)), before

    def _first_failure(self, todo: list[tuple[tuple, dict]]) -> tuple[tuple, dict] | None:
        for item in todo:
            try:
                self.run.apply(item[1])
            except Exception:  # noqa: BLE001 - one event must not hide the others
                return item
        return None

    def _unconfirmed(self) -> int | None:
        if self.path.parent != paths.runs_dir():  # nobody records failed writes to a file that is not agentmon's own
            return None
        try:
            st = os.stat(sink._failure_log())
            state = st.st_size, st.st_mtime_ns, st.st_ctime_ns
        except OSError:
            state = None
        if state == self._log_state:
            return self.run.unconfirmed
        self._log_state = state
        return sink.failures(self.path)

    def _next_chunk(self) -> bytes:
        """The new bytes. Starts over if the file was replaced, truncated or rewritten, also during the call."""
        for _ in range(3):  # a file that keeps being rewritten is left for the next poll
            st = os.stat(self.path)
            rewritten = st.st_size == self._offset and st.st_mtime_ns != self._mtime and not self._same_content()
            if self._inode is not None and (st.st_ino != self._inode or st.st_size < self._offset or rewritten):
                self.__init__(self.path)
            self._inode = st.st_ino
            self._mtime = st.st_mtime_ns
            if st.st_size == self._offset:
                return b""
            with open(self.path, "rb", buffering=0) as fh:  # a buffer can answer the second read from memory
                fh.seek(self._offset)
                chunk = fh.read(st.st_size - self._offset)
                # Everything before the chunk, after reading it: only this tells an append from a longer rewrite.
                if self._same_start(fh) and fh.read(len(chunk)) == chunk:
                    self._offset += len(chunk)
                    self._hash.update(chunk)
                    return chunk
            self.__init__(self.path)
        return b""

    def _same_content(self) -> bool:
        """A new time alone proves nothing: Linux sets the time of an append before its size."""
        with open(self.path, "rb") as fh:
            return self._same_start(fh)

    def _same_start(self, fh) -> bool:
        """Whether the file still starts with what was read before. Leaves the file at the offset."""
        fh.seek(0)
        found, left = hashlib.sha256(), self._offset
        while left and (block := fh.read(min(left, BLOCK))):
            found.update(block)
            left -= len(block)
        return found.digest() == self._hash.digest()


@dataclass
class RunInfo:
    id: str
    path: Path
    title: str | None
    mtime: float
    size: int
    confirmed: bool  # the id is from an event, not from the file name

    @property
    def key(self) -> str:
        return key_of(self.path)


def clean_stem(path: Path) -> str:
    """The name without its ending, as text that can be sent. A name on Linux can be any bytes; no two become equal."""
    head, dot, _ = path.name.rpartition(".")  # not ``stem``, which keeps the ending of a file named ".jsonl"
    return (head if dot else path.name).replace("\\", "\\\\").encode("utf-8", errors="backslashreplace").decode()


def key_of(path: Path) -> str:
    """Folder and name of a run file. Selects one of several files with the same run id."""
    folder = {paths.runs_dir(): "sessions", paths.legacy_dir(): "runs"}.get(path.parent, "file")
    return f"{folder}:{clean_stem(path)}"


def _scan(*folders: Path) -> list[tuple[Path, os.stat_result]]:
    """The run files in these folders. A folder, a link to nothing or a file that is gone by now is not one."""
    out = []
    for p in (p for d in folders if d.is_dir() for p in d.glob("*.jsonl")):
        try:
            st = os.stat(p)
        except OSError:
            continue
        if stat.S_ISREG(st.st_mode):
            out.append((p, st))
    return out


def run_files() -> list[Path]:
    return [p for p, _ in _scan(paths.runs_dir(), paths.legacy_dir())]


def _peek_title(path: Path) -> tuple[str | None, str | None]:
    """Run id of the first valid event within the limits, and its title."""
    seen, left = 0, ID_BYTES
    try:
        with open(path, "rb") as fh:
            while seen < ID_LINES and (line := fh.readline(left)).endswith(b"\n"):  # else unfinished, or at the limit
                left -= len(line)
                if not line.strip():
                    continue
                ev = parse_line(line.decode("utf-8", errors="replace"))
                if ev is not None:
                    return ev["run"], ev.get("title") if ev["type"] == "run_start" and seen < TITLE_LINES else None
                seen += 1
    except OSError:
        pass
    return None, None


def list_runs(directory: Path | None = None) -> list[RunInfo]:
    out = []
    for p, st in _scan(*([directory] if directory else [paths.runs_dir(), paths.legacy_dir()])):
        run_id, title = _peek_title(p)
        out.append(RunInfo(run_id or clean_stem(p), p, title, st.st_mtime, st.st_size, run_id is not None))
    # By name if the times are equal: Linux gives files written within a few milliseconds the same time.
    return sorted(out, key=lambda r: (r.mtime, r.path.name), reverse=True)


def find(run: str) -> list[RunInfo]:
    """The files with this key, else with this run id, else with a run id that starts so.

    Ids from an event go before ids from a file name, then newest first."""
    runs = sorted(list_runs(), key=lambda r: not r.confirmed)  # stable, so the newest stay first
    return ([r for r in runs if r.key == run] or [r for r in runs if r.id == run]
            or [r for r in runs if run and r.id.startswith(run)])


def resolve(run: str | None) -> Path | None:
    """Map a key, run id, file path, or 'latest'/None to a run file."""
    if run and run not in ("latest",):
        candidate = Path(run).expanduser()
        if candidate.suffix == ".jsonl" and candidate.exists():
            return candidate.absolute()  # its key depends on the folder
        runs = find(run)
    else:
        runs = list_runs()
    return runs[0].path if runs else None
