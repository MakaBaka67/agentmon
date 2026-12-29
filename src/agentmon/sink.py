"""Append events to a run's JSONL file: one system call per event, so concurrent writers need no lock."""

from __future__ import annotations

import copy
import errno
import json
import os
import stat
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from . import paths
from .events import REASONS, TYPES, EventError, now_iso, validate

MAX_EVENT = 1_000_000  # bytes of one stored event, including its two line breaks
RETRY_DELAYS = (0.005, 0.015, 0.025)  # seconds to wait for a blocked file
RETRY_SECONDS = 0.05  # planned at most, for a whole hook: only the system can make the last wait longer


class NotConfirmed(OSError):
    """The system took only part of an event. It may or may not be readable, so it is never written again."""


def encode(event: dict) -> bytes:
    """Validate an event and return the exact bytes to store."""
    event = validate(event)
    try:
        line = json.dumps(event, ensure_ascii=False, separators=(",", ":"), default=str, allow_nan=False)
    except ValueError as exc:
        raise EventError("event contains NaN or Infinity", "non_finite") from exc
    # The leading line break keeps a damaged earlier line from swallowing this event. Readers skip the blank lines.
    data = b"\n" + line.encode("utf-8", errors="replace") + b"\n"
    if len(data) > MAX_EVENT:
        raise EventError(f"event has {len(data)} bytes, the limit is {MAX_EVENT}", "too_large")
    return data


def retry_delays() -> Iterator[float]:
    """Wait for one hook or one append, once per item. Ends if a wait would pass, or passed, 50 ms from the first."""
    deadline = time.monotonic() + RETRY_SECONDS  # a sleep can take much longer than asked
    for delay in RETRY_DELAYS:
        if time.monotonic() + delay > deadline:
            return
        time.sleep(delay)
        if time.monotonic() > deadline:  # woken too late: no further try
            return
        yield delay


def _create_file(path: str, *args: int) -> int:
    import _winapi

    if sys.version_info >= (3, 11) or path.isascii():
        return _winapi.CreateFile(path, *args)
    # Python 3.10 passes UTF-8 to the ANSI function, which finds no path with other characters.
    if "\0" in path:  # ctypes would open the file named by the part before it
        raise ValueError("embedded null character")
    import ctypes
    from ctypes import wintypes

    create = ctypes.WinDLL("kernel32", use_last_error=True).CreateFileW
    create.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID, wintypes.DWORD,
                       wintypes.DWORD, wintypes.HANDLE]
    create.restype = wintypes.HANDLE
    handle = create(path, *args)
    if handle == wintypes.HANDLE(-1).value:  # INVALID_HANDLE_VALUE
        raise ctypes.WinError(ctypes.get_last_error())
    return handle


def _open_append(path: Path, follow: bool = True, read: bool = False) -> int:
    if os.name != "nt":
        access = os.O_RDWR if read else os.O_WRONLY
        return os.open(path, access | os.O_APPEND | os.O_CREAT | (0 if follow else os.O_NOFOLLOW), 0o600)
    import _winapi
    import msvcrt

    # FILE_APPEND_DATA without FILE_WRITE_DATA: Windows itself places every write at the end.
    # FILE_READ_DATA only on request.
    # Share all, OPEN_ALWAYS, normal file, and FILE_FLAG_OPEN_REPARSE_POINT to open a link itself.
    access = 0x0004 | (0x0001 if read else 0)
    handle = _create_file(str(path), access, 0x7, 0, 4, 0x80 | (0 if follow else 0x00200000), 0)
    try:
        return msvcrt.open_osfhandle(handle, 0)
    except OSError:  # no descriptor left, and nobody else knows the handle
        _winapi.CloseHandle(handle)
        raise


def _open_retrying(path: Path, delays: Iterator[float] | None = None, follow: bool = True,
                   read: bool = False) -> int:
    delays = retry_delays() if delays is None else delays
    while True:
        try:
            return _open_append(path, follow, read)
        except OSError as exc:
            blocked = getattr(exc, "winerror", None) in (32, 33)  # sharing or lock violation: brief
            if not blocked or next(delays, None) is None:
                raise


def _write_and_close(fd: int, data: bytes) -> None:
    """Append ``data`` with a single system call. A failed or short write is reported, never repeated."""
    try:
        written = os.write(fd, data)
    finally:
        os.close(fd)
    if written != len(data):
        raise NotConfirmed(f"only {written} of {len(data)} bytes were written")


def _prepare(event: dict, path: Path | None) -> tuple[Path, bytes]:
    event = copy.copy(event)  # the file and the bytes must name the same run, even if the caller changes the event
    data = encode(event)
    return target_file(event["run"], path, event.get("provider")), data


def append(event: dict, path: Path | None = None, delays: Iterator[float] | None = None) -> Path:
    """Calls that pass the same ``delays`` share its waits for a blocked file. Otherwise each call has its own."""
    return _store(*_prepare(event, path), delays)


def append_many(events: list[dict], path: Path | None = None) -> None:
    for target, data in [_prepare(event, path) for event in events]:  # all are checked before the first is written
        _store(target, data)


def target_file(run: str, path: Path | None = None, provider: Any = None) -> Path:
    if provider is not None and not isinstance(provider, str):
        provider = json.dumps(provider)  # a number is stored as this text
    return path or paths.run_file(run, provider)


def _failure_log() -> Path:
    return paths.home() / "hook-errors.log"


def _file_key(path: Path) -> str:
    return f"{path.parent.name}/{path.name}"  # two providers can use the same run id


def _refuse_link(info: os.stat_result) -> None:
    if (not stat.S_ISREG(info.st_mode) or info.st_nlink > 1
            or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
        raise OSError(errno.EPERM, "the file is a link or not a regular file")


def _open_log(log: Path, delays: Iterator[float] | None = None, read: bool = False) -> int:
    """Open the failure log for appending, and reading if asked. Refuses a link or a log others could read or change."""
    fd = _open_retrying(log, delays, follow=False, read=read)
    try:
        info = os.fstat(fd)  # the open file itself, whatever happens to its name meanwhile
        _refuse_link(info)
        if os.name != "nt" and info.st_mode & 0o077:  # an older version left it open to others
            os.fchmod(fd, info.st_mode & 0o700)
    except OSError:
        os.close(fd)
        raise
    return fd


def record_failure(path: Path | None, run: str | None, etype: str | None, exc: BaseException,
                   delays: Iterator[float] | None = None) -> None:
    """Note a write that was not confirmed. Never the message, which can quote the event. Never raises."""
    try:
        code = None  # known codes and numbers only: anything else could be content
        if isinstance(exc, EventError):
            code = exc.code if isinstance(exc.code, str) and exc.code in REASONS else None
        elif isinstance(exc, OSError):
            code = next((c for c in (getattr(exc, "winerror", None), exc.errno) if type(c) is int and c), None)
        etype = etype if isinstance(etype, str) and etype in TYPES else None
        entry = {"ts": now_iso(), "file": _file_key(path) if path else None, "run": run, "type": etype,
                 "error": type(exc).__name__ + (f" {code}" if code else "")}
        log = _failure_log()
        log.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        _write_and_close(_open_log(log, delays), b"\n" + json.dumps(entry).encode("ascii") + b"\n")
    except Exception:  # noqa: BLE001 - there is nowhere left to report it
        pass


def _is_record(entry: dict) -> bool:
    return (entry.keys() >= {"ts", "file", "run", "type", "error"}
            and isinstance(entry["ts"], str) and isinstance(entry["error"], str)
            and all(entry[key] is None or isinstance(entry[key], str) for key in ("file", "run", "type")))


def failures(path: Path) -> int | None:
    """Number of writes to this file that were not confirmed; ``None`` if that cannot be known."""
    try:
        # Also for appending: a log that cannot be appended to would miss new failures.
        with os.fdopen(_open_log(_failure_log(), read=True), "rb") as log:  # not by name: it can change after the check
            lines = log.read().split(b"\n")
    except OSError:
        return None
    want, count = _file_key(path), 0
    for line in lines:
        if line.startswith(b"{"):  # anything else is a traceback that an older version wrote
            try:
                entry = json.loads(line)
                count += _is_record(entry) and entry["file"] == want
            except (ValueError, RecursionError):
                pass
    return count


def _same_folder(one: str | Path, two: str | Path) -> bool:
    try:
        return os.path.samefile(one, two)
    except OSError:  # one does not exist yet
        return os.path.realpath(one) == os.path.realpath(two)


def refuse_old_folder(target: Path) -> None:
    """Before opening, which would already create a file there. By identity: a folder can have several names."""
    target = str(target).split("\0")[0]  # opening refuses a NUL, but the folder would be created before
    # Of the name and of what it stands for: a link in the old folder, and a link into it.
    names = [Path(os.path.realpath(name)) for name in (os.path.dirname(target), target)]
    folders = {folder for name in names for folder in (name, *name.parents)}
    old = os.path.realpath(paths.legacy_dir())
    if Path(old) in folders or (os.path.exists(old) and any(_same_folder(folder, old) for folder in folders)):
        raise OSError(errno.EPERM, "agentmon never writes to the old runs folder")


def _open_run(target: Path, own: bool, delays: Iterator[float] | None) -> int:
    """Open a run file for appending and check the open file itself, whatever its name meant before."""
    fd = _open_retrying(target, delays, follow=not own)
    try:
        info = os.fstat(fd)
        if own:
            _refuse_link(info)
        else:
            if stat.S_ISREG(info.st_mode) and info.st_nlink > 1:  # one of its other names can be in the old folder
                raise OSError(errno.EPERM, "the file has more than one name")
            refuse_old_folder(target)  # again: a folder can have been replaced since
    except OSError:
        os.close(fd)
        raise
    return fd


def _store(target: Path, data: bytes, delays: Iterator[float] | None = None) -> Path:
    # Run logs hold prompts, commands and tool output: agentmon's own folders are owner-only, including ones an
    # older version left at the default mode. A folder the caller chose (AGENTMON_HOME, a custom ``path``) keeps its mode.
    own = _same_folder(target.parent, paths.runs_dir())
    refuse_old_folder(target)
    if own:
        paths.home().mkdir(mode=0o700, parents=True, exist_ok=True)
    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if own:
        for folder in ([paths.runs_dir()] if "AGENTMON_HOME" in os.environ else [paths.home(), paths.runs_dir()]):
            try:
                os.chmod(folder, 0o700)
            except OSError:  # not ours / read-only: appending still works under its existing mode
                pass
    _write_and_close(_open_run(target, own, delays), data)
    return target
