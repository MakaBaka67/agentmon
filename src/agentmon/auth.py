"""The web server's access token: one random secret in ``~/.agentmon/web-token`` (owner-only).

Stdlib only, so scripts and emitters can read the same file the server uses.
"""

from __future__ import annotations

import os
import secrets
import stat
import time
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path

from . import paths, sink

MIN_LENGTH = 32
LOCK_SECONDS = 30.0  # Windows: how long to wait for other starts


class InsecureSecret(Exception):
    """The token file cannot be trusted: its token may already be known to others."""


def token_path() -> Path:
    return paths.home() / "web-token"


def _check_lock(fd: int, path: Path) -> None:
    """Before the lock file is used or deleted: it could be another name of the token file."""
    try:
        sink._refuse_link(os.fstat(fd))
    except OSError as exc:
        raise InsecureSecret(f"{path}.lock: It is a link or not a regular file. Delete it and {path.name}; "
                             "the next start makes a new token.") from exc


if os.name == "nt":
    import ctypes
    import msvcrt
    import subprocess
    from ctypes import wintypes as w

    _A, _K = ctypes.WinDLL("advapi32", use_last_error=True), ctypes.WinDLL("kernel32", use_last_error=True)
    _P, _PP = ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)
    _A.GetSecurityInfo.argtypes = [w.HANDLE, ctypes.c_int, w.DWORD, _P, _P, _P, _P, _PP]
    _A.SetSecurityInfo.argtypes = [w.HANDLE, ctypes.c_int, w.DWORD, _P, _P, _P, _P]
    _A.GetSecurityInfo.restype = _A.SetSecurityInfo.restype = w.DWORD  # 0 is success
    _A.GetSecurityDescriptorOwner.argtypes = [_P, _PP, ctypes.POINTER(w.BOOL)]
    _A.GetSecurityDescriptorDacl.argtypes = [_P, ctypes.POINTER(w.BOOL), _PP, ctypes.POINTER(w.BOOL)]
    _A.ConvertSecurityDescriptorToStringSecurityDescriptorW.argtypes = [_P, w.DWORD, w.DWORD, ctypes.POINTER(w.LPWSTR), _P]
    _A.ConvertStringSecurityDescriptorToSecurityDescriptorW.argtypes = [w.LPCWSTR, w.DWORD, _PP, _P]
    _K.LocalFree.argtypes = [_P]
    _K.SetFileInformationByHandle.argtypes = [w.HANDLE, ctypes.c_int, _P, w.DWORD]

    def _only_me() -> str:
        tool = Path(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "whoami.exe")  # not the one of Git Bash
        row = subprocess.run([str(tool), "/user", "/fo", "csv", "/nh"], capture_output=True, text=True,
                             errors="replace", check=True).stdout  # the account name can be in another code page
        sid = row.strip().rsplit(",", 1)[1].strip('" \r\n')
        return f"O:{sid}D:P(A;;FA;;;{sid})"

    def _parse(text: str):
        """The caller frees the result with LocalFree."""
        sd = _P()
        if not _A.ConvertStringSecurityDescriptorToSecurityDescriptorW(text, 1, ctypes.byref(sd), None):
            raise ctypes.WinError(ctypes.get_last_error())
        return sd

    def _text(sd) -> str:
        text = w.LPWSTR()
        if not _A.ConvertSecurityDescriptorToStringSecurityDescriptorW(sd, 1, 5, ctypes.byref(text), None):
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            return text.value.replace("D:PAI(", "D:P(")  # AI: SetSecurityInfo adds this note, no rights
        finally:
            _K.LocalFree(text)

    def _open(path: Path) -> int:
        # 5: others may read it, and rename it as _remove_short does. 0x00200000: the link itself, not its target
        return msvcrt.open_osfhandle(sink._create_file(str(path), 0x80000000 | 0x20000, 5, 0, 3, 0x00200000, 0), os.O_RDONLY)

    def _is_safe(fd: int) -> bool:
        info, sd = os.fstat(fd), _P()
        if info.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT or not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            return False
        if _A.GetSecurityInfo(msvcrt.get_osfhandle(fd), 1, 5, None, None, None, None, ctypes.byref(sd)):
            return False
        wanted = None
        try:
            wanted = _parse(_only_me())
            return _text(sd) == _text(wanted)  # Windows writes some accounts as a short name, such as LA, on both sides
        finally:
            _K.LocalFree(wanted)
            _K.LocalFree(sd)

    def _create(path: Path) -> int:
        """A new, empty file that already belongs to this user only. Share mode 0: nobody else can hold it open meanwhile."""
        handle = sink._create_file(str(path), 0x40000000 | 0xE0080, 0, 0, 1, 0x80, 0)
        fd, sd, owner, dacl, flag = msvcrt.open_osfhandle(handle, 0), None, _P(), _P(), w.BOOL()
        try:
            sd = _parse(_only_me())
            ok = (_A.GetSecurityDescriptorOwner(sd, ctypes.byref(owner), ctypes.byref(flag))
                  and _A.GetSecurityDescriptorDacl(sd, ctypes.byref(flag), ctypes.byref(dacl), ctypes.byref(flag)) and dacl.value
                  and _A.SetSecurityInfo(handle, 1, 5 | 0x80000000, owner, None, dacl, None) == 0)
            if not ok or not _is_safe(fd):  # read back before anything secret is written
                raise OSError("cannot restrict access to the token file")
            return fd
        except BaseException:
            os.close(fd)
            raise
        finally:
            _K.LocalFree(sd)

    _publish = os.rename  # fails if the new name exists

    @contextmanager
    def _locked(path: Path) -> Iterator[None]:
        """One start at a time. Nobody else can open the lock file, and Windows deletes it when it is closed."""
        deadline = time.monotonic() + LOCK_SECONDS
        while True:
            try:
                handle = sink._create_file(f"{path}.lock", 0x10080, 0, 0, 4, 0x00200000, 0)
                break
            except OSError as exc:  # 32: in use, 5: just being deleted
                if exc.winerror not in (5, 32) or time.monotonic() > deadline:
                    raise
                time.sleep(0.01)
        fd = msvcrt.open_osfhandle(handle, 0)
        try:
            _check_lock(fd, path)
            if not _K.SetFileInformationByHandle(handle, 4, ctypes.byref(w.BOOLEAN(1)), 1):  # delete when closed
                raise ctypes.WinError(ctypes.get_last_error())
            yield
        finally:
            os.close(fd)
else:
    import fcntl

    def _open(path: Path) -> int:
        return os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)  # NONBLOCK: a pipe must not hang the start

    def _is_safe(fd: int) -> bool:
        info = os.fstat(fd)
        return (stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and info.st_uid == os.geteuid()
                and info.st_mode & 0o077 == 0)

    def _create(path: Path) -> int:
        """A new, empty file that already belongs to this user only."""
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            if not _is_safe(fd):  # some file systems ignore the mode
                raise OSError("cannot restrict access to the token file")
            return fd
        except BaseException:
            os.close(fd)
            raise

    def _publish(tmp: Path, path: Path) -> None:
        """Fails if the new name exists, unlike a rename."""
        os.link(tmp, path, follow_symlinks=False)
        os.unlink(tmp)

    @contextmanager
    def _locked(path: Path) -> Iterator[None]:
        """One start at a time."""
        lock = f"{path}.lock"
        while True:
            fd = os.open(lock, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)  # a pipe must not hang the start
            try:
                _check_lock(fd, path)
                fcntl.flock(fd, fcntl.LOCK_EX)
                try:
                    current = os.path.samestat(os.fstat(fd), os.stat(lock))
                except FileNotFoundError:
                    current = False
                if current:  # otherwise the start before this one deleted it while this one waited
                    try:
                        yield
                    finally:
                        os.unlink(lock)
                    return
            finally:
                os.close(fd)


def _stored(path: Path) -> str:
    """Checked and read through one handle, so the content is that of the file that was checked."""
    refused = InsecureSecret(f"{path}: Others can access it, or it is a link. Delete it; the next start makes a new token.")
    try:
        fd = _open(path)
    except FileNotFoundError:
        raise
    except OSError as exc:  # a link, a folder, or a file this user may not read
        raise refused from exc
    try:
        if not _is_safe(fd):
            raise refused
        with open(fd, encoding="utf-8", closefd=False) as fh:
            return fh.read().strip()
    finally:
        os.close(fd)


def _remove_short(path: Path, spare: Path) -> None:
    """Moved aside and checked again before it is deleted: another file can have taken its place."""
    os.rename(path, spare)
    short = False
    try:
        short = len(_stored(spare)) < MIN_LENGTH
    except InsecureSecret:
        pass  # raised again when it is checked under its own name
    finally:
        if short:
            spare.unlink()
        else:
            with suppress(FileExistsError):  # a newer file is never replaced
                _publish(spare, path)


def load_or_create() -> str:
    """The stored token, created on first use. A missing or short one is replaced, an unsafe file raises InsecureSecret."""
    path = token_path()
    try:  # without the lock, which needs a folder that can be written
        token = _stored(path)
        if len(token) >= MIN_LENGTH:
            return token
    except (FileNotFoundError, InsecureSecret):
        pass  # another start can be creating it: it is checked again below
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with _locked(path):
        for _ in range(10):  # until the file with the final name is good, whoever wrote it
            tmp = path.with_name(f"{path.name}.{secrets.token_hex(8)}.tmp")
            try:
                token = _stored(path)
                if len(token) >= MIN_LENGTH:
                    return token
                _remove_short(path, tmp)
            except FileNotFoundError:
                pass
            try:
                with os.fdopen(_create(tmp), "w", encoding="utf-8") as fh:
                    fh.write(secrets.token_urlsafe(32) + "\n")
                _publish(tmp, path)
            except FileExistsError:  # a file appeared that is not from agentmon: it is checked, never replaced
                tmp.unlink(missing_ok=True)
            except BaseException:
                tmp.unlink(missing_ok=True)
                raise
    raise OSError(f"cannot create {path}: something else keeps changing it")
