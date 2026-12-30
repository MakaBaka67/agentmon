"""The token file: only its owner can use it, and one that others could reach is refused."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from agentmon import auth, sink

WINDOWS = os.name == "nt"
CHANGES = ["read only", "inherited", "everyone", "system", "owner"] if WINDOWS else ["0640", "0604", "owner"]


def _icacls(path: Path, *args: str) -> subprocess.CompletedProcess:
    tool = Path(os.environ["SystemRoot"], "System32", "icacls.exe")
    return subprocess.run([str(tool), str(path), *args], capture_output=True, text=True, errors="replace")


def _rights(path: Path):
    if WINDOWS:
        return _icacls(path).stdout
    info = path.stat()
    return info.st_mode, info.st_uid


def _change(path: Path, change: str) -> None:
    if WINDOWS:
        me = auth._only_me().split("D:")[0][2:]
        args = {"read only": ["/grant:r", f"*{me}:(R)"], "inherited": ["/reset"], "everyone": ["/grant", "*S-1-1-0:(R)"],
                "system": ["/grant", "*S-1-5-18:(F)"], "owner": ["/setowner", "*S-1-5-32-544"]}[change]
        done = _icacls(path, *args).returncode == 0
        if change == "owner" and not done:
            pytest.skip("this account may not give files away")
        assert done
    elif change == "owner":
        if os.geteuid() != 0:
            pytest.skip("only root may give files away")
        os.chown(path, 12345, -1)
    else:
        path.chmod(int(change, 8))


def _files() -> list[str]:
    folder = auth.token_path().parent
    return sorted(p.name for p in folder.iterdir()) if folder.exists() else []


def test_new_file_is_accepted_and_kept():
    first = auth.load_or_create()
    assert len(first) >= auth.MIN_LENGTH and auth.load_or_create() == first
    assert _files() == ["web-token"]


@pytest.mark.parametrize("change", CHANGES)
def test_an_unsafe_file_is_refused_and_not_touched(change):
    auth.load_or_create()
    path = auth.token_path()
    content, before = path.read_bytes(), _rights(path)
    _change(path, change)
    rights = _rights(path)
    assert change == "owner" or rights != before
    with pytest.raises(auth.InsecureSecret) as refused:
        auth.load_or_create()
    assert str(path) in str(refused.value) and "Delete it; the next start makes a new token." in str(refused.value)
    assert path.read_bytes() == content and _rights(path) == rights and _files() == ["web-token"]


def test_a_link_is_refused_and_its_target_untouched(tmp_path):
    auth.load_or_create()
    path, target = auth.token_path(), tmp_path / "target"
    path.rename(target)  # a file that would be accepted in its place
    try:
        path.symlink_to(target)
    except OSError:
        pytest.skip("this account may not create symlinks")
    content, rights = target.read_bytes(), _rights(target)
    with pytest.raises(auth.InsecureSecret):
        auth.load_or_create()
    assert path.is_symlink() and target.read_bytes() == content and _rights(target) == rights


def test_a_folder_in_its_place_is_refused():
    auth.token_path().mkdir(mode=0o700, parents=True)  # only its type is wrong
    with pytest.raises(auth.InsecureSecret):
        auth.load_or_create()
    assert auth.token_path().is_dir() and _files() == ["web-token"]


def test_nothing_is_left_if_setting_the_rights_fails(monkeypatch):
    if WINDOWS:
        monkeypatch.setattr(auth._A, "SetSecurityInfo", lambda *args: 5)  # access denied
    else:
        real = os.open

        def ignores_the_mode(path, flags, mode=0o777):
            fd = real(path, flags, mode)
            if flags & os.O_CREAT:
                os.fchmod(fd, 0o644)
            return fd

        monkeypatch.setattr(auth.os, "open", ignores_the_mode)
    with pytest.raises(OSError):
        auth.load_or_create()
    assert _files() == []


def test_no_token_is_written_if_reading_back_differs(monkeypatch):
    sizes = []
    monkeypatch.setattr(auth, "_is_safe", lambda fd: sizes.append(os.fstat(fd).st_size))
    with pytest.raises(OSError):
        auth.load_or_create()
    assert sizes == [0] and _files() == []


def test_check_and_read_use_the_same_file(monkeypatch, tmp_path):
    first = auth.load_or_create()
    other = tmp_path / "other"
    other.write_text("x" * 43)
    real = auth._is_safe

    def swapped_after_the_check(fd):
        safe = real(fd)
        try:
            os.replace(other, auth.token_path())
        except PermissionError:
            assert WINDOWS  # there the open handle already prevents the swap
        return safe

    monkeypatch.setattr(auth, "_is_safe", swapped_after_the_check)
    assert auth.load_or_create() == first
    assert WINDOWS or auth.token_path().read_text() == "x" * 43


@pytest.mark.skipif(not WINDOWS, reason="Windows rights")
def test_another_spelling_of_the_same_rights_is_accepted(monkeypatch):
    real = auth._only_me  # Windows gives the built-in administrator back as LA, not as the number that was set
    monkeypatch.setattr(auth, "_only_me", lambda: real().replace(";FA;", ";0x1f01ff;"))
    assert auth.load_or_create() == auth.load_or_create()


def test_a_file_with_a_second_name_is_refused(tmp_path):
    auth.load_or_create()
    path, other = auth.token_path(), tmp_path / "other"
    os.link(path, other)
    content = path.read_bytes()
    with pytest.raises(auth.InsecureSecret):
        auth.load_or_create()
    assert path.read_bytes() == other.read_bytes() == content and _files() == ["web-token"]
    other.unlink()
    assert auth.load_or_create() == content.decode().strip()


# ------------------------------------------------------------------ several starts at once
def _foreign(folder: Path, kind: str) -> Path:
    """A file that something else puts in the place of the token file: ``unsafe``, or ``safe`` with a good token."""
    file = folder / "foreign"
    if kind == "safe":
        with os.fdopen(auth._create(file), "w") as fh:
            fh.write("f" * 43)
    else:
        file.write_text("f" * 43)
        if not WINDOWS:  # there it has inherited rights
            file.chmod(0o644)
    return file


def _expect(kind: str) -> None:
    if kind == "safe":
        assert auth.load_or_create() == "f" * 43
    else:
        with pytest.raises(auth.InsecureSecret) as refused:
            auth.load_or_create()
        assert f"{auth.token_path()}: " in str(refused.value)
    assert auth.token_path().read_text() == "f" * 43 and _files() == ["web-token"]


@pytest.mark.parametrize("kind", ["safe", "unsafe"])
def test_a_file_that_appears_during_the_creation_is_never_replaced(kind, tmp_path, monkeypatch):
    foreign, real = _foreign(tmp_path, kind), auth._create

    def create(path):
        fd = real(path)
        if foreign.exists():
            os.rename(foreign, auth.token_path())
        return fd

    monkeypatch.setattr(auth, "_create", create)
    _expect(kind)


@pytest.mark.parametrize("kind", ["safe", "unsafe"])
def test_a_file_that_appears_in_place_of_a_short_one_is_never_replaced(kind, tmp_path, monkeypatch):
    auth.load_or_create()
    auth.token_path().write_text("short")
    foreign, real = _foreign(tmp_path, kind), auth._stored

    def stored(path):
        token = real(path)
        if foreign.exists():
            os.replace(foreign, auth.token_path())
        return token

    monkeypatch.setattr(auth, "_stored", stored)
    _expect(kind)


@pytest.mark.parametrize("newer", [False, True])
def test_a_file_that_cannot_be_checked_is_put_back(newer, monkeypatch):
    auth.load_or_create()
    path, real, calls = auth.token_path(), auth._stored, []
    path.write_text("short")

    def stored(file):
        calls.append(file)
        if len(calls) < 3:  # without the lock, then with it
            return real(file)
        file.write_bytes(b"\xff")  # the file that was moved aside is not the one that was read
        if newer:
            path.write_text("newer")
        return real(file)

    monkeypatch.setattr(auth, "_stored", stored)
    with pytest.raises(UnicodeDecodeError):
        auth.load_or_create()
    assert calls[2] != path and path.read_bytes() == (b"newer" if newer else b"\xff")
    assert _files() == sorted({"web-token", calls[2].name if newer else "web-token"})
    assert not newer or calls[2].read_bytes() == b"\xff"


def test_a_good_token_is_read_without_the_lock(monkeypatch):
    first = auth.load_or_create()

    def read_only(_path):
        raise PermissionError(13, "invented")

    monkeypatch.setattr(auth, "_locked", read_only)
    assert auth.load_or_create() == first


def test_a_short_token_is_replaced_while_another_start_reads_it():
    auth.load_or_create()
    auth.token_path().write_text("short")
    fd = auth._open(auth.token_path())
    try:
        assert len(auth.load_or_create()) == 43
    finally:
        os.close(fd)
    assert _files() == ["web-token"]


def test_a_token_that_is_also_the_lock_stays_refused():
    auth.load_or_create()
    path = auth.token_path()
    lock, content = path.with_name("web-token.lock"), path.read_bytes()
    os.link(path, lock)
    for _ in range(2):
        with pytest.raises(auth.InsecureSecret) as refused:
            auth.load_or_create()
        assert str(lock) in str(refused.value)
        assert _files() == ["web-token", "web-token.lock"] and lock.read_bytes() == path.read_bytes() == content


WORKER = """
import os, sys
from agentmon import auth
print("ready", flush=True)
for home in sys.stdin:
    os.environ["AGENTMON_HOME"] = home.strip()
    try:
        print(auth.load_or_create(), flush=True)
    except Exception as exc:
        print(repr(exc), flush=True)
"""


@pytest.mark.parametrize("before", ["missing", "short"])
def test_processes_that_start_together_get_the_same_token(before, tmp_path, monkeypatch):
    workers = [subprocess.Popen([sys.executable, "-c", WORKER], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
               for _ in range(10)]
    try:
        assert {w.stdout.readline() for w in workers} == {"ready\n"}
        for i in range(5):
            monkeypatch.setenv("AGENTMON_HOME", str(tmp_path / f"home{i}"))
            if before == "short":
                auth.load_or_create()
                auth.token_path().write_text("short")
            for w in workers:
                w.stdin.write(str(tmp_path / f"home{i}") + "\n")
                w.stdin.flush()
            got = {w.stdout.readline().strip() for w in workers}
            assert got == {auth.token_path().read_text().strip()} and len(got.pop()) == 43
            assert _files() == ["web-token"]
    finally:
        for w in workers:
            w.communicate(timeout=30)


@pytest.mark.skipif(WINDOWS, reason="POSIX pipes")
def test_a_pipe_as_the_lock_does_not_hang_the_start():
    home = auth.token_path().parent
    home.mkdir()
    os.mkfifo(home / "web-token.lock")
    out = subprocess.run([sys.executable, "-c", WORKER], input=f"{home}\n", capture_output=True, text=True, timeout=20).stdout
    assert "InsecureSecret" in out and _files() == ["web-token.lock"]


@pytest.mark.skipif(not WINDOWS, reason="Windows file names")
def test_python_310_opens_a_path_with_other_characters(tmp_path, monkeypatch):
    import _winapi

    real = _winapi.CreateFile

    def ansi(path, *args):  # what Python 3.10 does with such a path
        if not path.isascii():
            raise FileNotFoundError(2, "invented", path)
        return real(path, *args)

    monkeypatch.setattr(_winapi, "CreateFile", ansi)
    monkeypatch.setattr(sink, "sys", SimpleNamespace(version_info=(3, 10)))
    monkeypatch.setenv("AGENTMON_HOME", str(tmp_path / "J\u00f6rg \u65e5\u672c"))
    assert auth.load_or_create() == auth.load_or_create()
    assert _files() == ["web-token"]
