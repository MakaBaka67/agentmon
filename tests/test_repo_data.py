"""tools/check_repo_data.py. Planted values are joined at run time."""

import hashlib
import importlib.util
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git is missing")

SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "check_repo_data.py"
_spec = importlib.util.spec_from_file_location("check_repo_data", SCRIPT)
crd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(crd)

TERM = "zebrahost"
BAD = "at " + "192.168." + "7.9"
ALLOW = "tools/repo-data-allow.txt"


class Repo:
    def __init__(self, root, capsys):
        self.root = root
        self.capsys = capsys
        self.denylist = root / ".git" / "info" / "agentmon-denylist"

    def git(self, *args, data=None):
        run = subprocess.run(["git", *args], cwd=self.root, input=data, capture_output=True, check=True)
        return run.stdout.decode().strip()

    def write(self, name, data):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data.encode() if isinstance(data, str) else data)

    def stage(self, name, data):
        self.write(name, data)
        self.git("add", "-f", "--", name)

    def commit(self):
        self.git("commit", "-q", "--allow-empty", "-m", "c")

    def cacheinfo(self, mode, obj, name):
        self.git("update-index", "--add", "--cacheinfo", f"{mode},{obj},{name}")

    def blob(self, data):
        return self.git("hash-object", "-w", "--stdin", data=data.encode())

    def check(self, *args):
        self.capsys.readouterr()
        code = crd.main(list(args or ["--staged"]))
        out = self.capsys.readouterr()
        return code, out.out + out.err


@pytest.fixture
def repo(tmp_path, monkeypatch, capsys):
    for var in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "no-config"))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    for who in ("AUTHOR", "COMMITTER"):
        monkeypatch.setenv(f"GIT_{who}_NAME", "dev")
        monkeypatch.setenv(f"GIT_{who}_EMAIL", "dev@example.com")
    root = tmp_path / "repo"
    root.mkdir()
    monkeypatch.chdir(root)
    r = Repo(root, capsys)
    r.git("init", "-q")
    r.denylist.parent.mkdir(exist_ok=True)
    r.denylist.write_text("# invented\n" + TERM + "\n", encoding="utf-8")
    return r


def allow_line(rule, path, matched):
    data = matched.encode() if isinstance(matched, str) else matched
    return f"{rule} | {path} | {hashlib.sha256(data).hexdigest()[:16]} | invented for the test\n"


@pytest.mark.parametrize("rule,text", [
    ("private-address", BAD), ("private-address", "100." + "101.2.3"),
    ("private-address", "10." + "1.2.3."), ("private-address", "172." + "31.0.1"),
    ("home-folder", "/home/" + "zed/x"), ("home-folder", "C:\\" + "Users\\" + "zed\\x"),
    ("home-folder", "/Users/" + "zed"), ("home-folder", "d:/users/" + "zed"),
    ("email", "zed" + "@" + "mail.test"),
    ("key", "ghp" + "_" + "a" * 36), ("key", "sk" + "-" + "a" * 20), ("key", "github" + "_pat_x"),
    ("key", "AKIA" + "A" * 16), ("key", "xox" + "b-1"), ("key", "ts" + "key-x"),
    ("key", "BEGIN RSA " + "PRIVATE KEY"),
    ("hardware-id", "GPU-" + "0" * 8 + "-0000-0000-0000-" + "0" * 12),
    ("hardware-id", ":".join(["0a"] * 6)),
    ("local-term", "on ZebraHost now"),
    # right after an escape in source or JSON
    ("key", "a\\n" + "sk" + "-" + "a" * 20), ("home-folder", "a\\n" + "C:\\" + "Users\\" + "zed"),
    ("local-term", "a\\tzebrahost"),
    # hardware addresses next to labels and suffixes
    *[("hardware-id", t.format(":".join(["0a"] * 6))) for t in (
        "mac:{}", "MAC-{}", "interface:{}", "{}-eth0")],
    ("hardware-id", "mac-" + "-".join(["0a"] * 6)),
    ("hardware-id", "aabb" + ".ccdd.eeff"),
    # next to numeric parts of a file name
    ("private-address", "192.168." + "7.9.1"), ("private-address", "v1." + "192.168." + "7.9.log"),
    # the whole user name decides, not its first word
    *[("home-folder", "C:\\" + "Users\\" + n) for n in ("dev smith", "me (old)\\x", "dev'x", "bob!")],
    ("home-folder", "/c/" + "Users/bob smith/x"), ("home-folder", "/home/" + "dev'x")])
def test_each_rule_finds_its_planted_value_and_never_prints_it(repo, rule, text):
    repo.stage("f.txt", text + "\n")
    code, out = repo.check()
    assert code == 1
    assert f"{rule} f.txt:1" in out
    assert text not in out


def test_clean_values_pass(repo):
    repo.stage("f.txt", "\n".join([
        "192.0.2.10", "300.168.1.1", "/home/dev/x", "a@example.com", "zebrahosting",
        "noreply" + "@" + "mail.test", "1+x@users.noreply.github.com", "task-" + "a" * 30,
        "azebrahost", "https://users/zed", "Fingerprint=" + ":".join(["0a"] * 20),
        '"/home/dev" "C:\\Users\\dev" "/Users/alice"']))
    assert repo.check() == (0, "")


def test_staged_content_is_checked_not_the_file_on_disk(repo):
    repo.stage("f.txt", BAD)
    repo.write("f.txt", "clean")
    assert repo.check()[0] == 1


@pytest.mark.parametrize("where", ["subject", "body", "comment", "scissors"])
def test_whole_commit_message_is_checked(repo, where):
    message = {
        "subject": "{}\n", "body": "subject\n\n{}\n", "comment": "subject\n# {}\n",
        "scissors": "subject\n# ------------------------ >8 ------------------------\n{}\n",
    }[where]
    repo.write("msg", message.format(BAD))
    code, out = repo.check("--message", "msg")
    assert code == 1
    assert "private-address commit-message:" in out and BAD not in out
    repo.write("msg", message.format("clean"))
    assert repo.check("--message", "msg")[0] == 0
    repo.write("msg", message.format(BAD))
    code, out = repo.check("--message", str(repo.root / "msg"))
    assert "private-address commit-message:" in out and repo.root.name + os.sep not in out


@pytest.mark.parametrize("change", ["new", "modified", "renamed", "copied", "link", "deleted"])
def test_every_kind_of_staged_change_is_checked(repo, change):
    clean = "line\n" * 20
    repo.stage("f.txt", BAD if change in ("copied", "deleted") else clean)
    repo.commit()
    if change == "new":
        repo.stage("g.txt", BAD)
    elif change == "modified":
        repo.stage("f.txt", clean + BAD)
    elif change == "renamed":
        repo.git("mv", "f.txt", "g.txt")
        repo.stage("g.txt", clean + BAD)
    elif change == "copied":
        repo.stage("g.txt", BAD)
    elif change == "link":
        repo.cacheinfo("120000", repo.blob(BAD), "f.txt")
    else:
        repo.git("rm", "-q", "f.txt")
    assert repo.check()[0] == (0 if change == "deleted" else 1)


@pytest.mark.parametrize("mode", ["--staged", "--all"])
def test_allow_file_counts_only_when_staged(repo, mode):
    matched = "192.168." + "7.9"
    repo.stage("f.txt", BAD)
    repo.stage(ALLOW, "# nothing\n")
    repo.write(ALLOW, allow_line("private-address", "f.txt", matched))
    assert repo.check(mode)[0] == 1
    repo.git("add", ALLOW)
    assert repo.check(mode) == (0, "")
    repo.stage(ALLOW, allow_line("private-address", "f.txt", matched).rsplit("|", 1)[0] + "|\n")
    assert repo.check(mode)[0] == 2


def test_a_path_match_prints_only_its_position(repo):
    repo.stage(f"d/{TERM}.txt", BAD)
    code, out = repo.check()
    assert code == 1
    assert "local-term path #1 in the file list" in out
    assert "private-address path #1 in the file list:1" in out
    assert TERM not in out


@pytest.mark.parametrize("name", ["x.local.md", "docs/mockups/a.txt"])
def test_local_files_are_refused_even_when_forced(repo, name):
    repo.write(".gitignore", "*.local.*\ndocs/mockups/\n")
    repo.stage(name, "clean")
    code, out = repo.check()
    assert code == 1 and "local-file" in out


@pytest.mark.parametrize("data", [
    b"a" * 20000 + b"\0", b"\xff\xfe\xfa", "text".encode("utf-16")])
def test_binary_content_needs_an_allow_line_with_its_hash(repo, data):
    repo.stage("f.bin", data)
    code, out = repo.check()
    assert code == 1 and "binary f.bin:1" in out
    repo.stage(ALLOW, allow_line("binary", "f.bin", data))
    assert repo.check() == (0, "")


SVG = '<?xml version="1.0"?>\n<!DOCTYPE svg>\n<!-- a -->\n<!-- b -->\n<svg width="1"/>\n'


@pytest.mark.parametrize("name,data", [
    ("a.png", b"\x89PNG\0"), ("a.svg", "<svg/>"), ("a.EPS", "%!PS\n"), ("x.txt", SVG),
    ("y.txt", '<my-s.v:svg xmlns:my-s.v="x"/>')])
def test_images_need_approval_even_if_they_are_text(repo, name, data):
    repo.stage(name, data)
    code, out = repo.check()
    assert code == 1
    assert out.split() == ["image", f"{name}:1"]
    repo.stage(ALLOW, allow_line("image", name, data))
    assert repo.check() == (0, "")


def test_an_allowed_text_image_still_goes_through_the_text_rules(repo):
    data = "<svg>" + BAD + "</svg>"
    repo.stage("a.svg", data)
    repo.stage(ALLOW, allow_line("image", "a.svg", data))
    code, out = repo.check()
    assert code == 1 and out.split() == ["private-address", "a.svg:1"]


def test_an_html_page_with_a_small_svg_inside_passes(repo):
    repo.stage("page.html", "<!DOCTYPE html>\n" + "<!-- c -->\n" * 40 + "<html><svg/></html>\n")
    assert repo.check() == (0, "")


@pytest.mark.parametrize("mode", ["100644", "120000", "160000"])
def test_the_path_of_every_kind_of_entry_is_checked(repo, mode):
    obj = "1" * 40 if mode == "160000" else repo.blob("clean")
    repo.cacheinfo(mode, obj, TERM)
    repo.git("config", "diff.ignoreSubmodules", "all")
    for args in ("--staged", "--all"):
        code, out = repo.check(args)
        assert code == 1 and "local-term path #1" in out and TERM not in out


@pytest.mark.parametrize("content", [None, "", "# only a comment\n"])
def test_missing_or_empty_list_fails_with_2_but_not_with_patterns_only(repo, content):
    repo.stage("f.txt", "on " + TERM)
    if content is None:
        repo.denylist.unlink()
    else:
        repo.denylist.write_text(content, encoding="utf-8")
    code, out = repo.check()
    assert code == 2 and "agentmon-denylist" in out
    assert repo.check("--staged", "--patterns-only")[0] == 0


def test_a_list_saved_with_a_byte_order_mark_still_counts(repo):
    repo.denylist.write_text(TERM + "\n", encoding="utf-8-sig")
    repo.stage("f.txt", TERM)
    assert repo.check()[0] == 1


def test_outside_a_repository_cannot_check(tmp_path, monkeypatch):
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    monkeypatch.chdir(tmp_path)
    assert crd.main(["--all"]) == 2


def test_names_with_spaces_and_accents(repo):
    name = "d é/a file ñ.txt"
    repo.stage(name, BAD)
    code, out = repo.check()
    assert code == 1 and f"private-address {name}:1" in out
    assert repo.check("--all")[0] == 1


HOOKS = SCRIPT.parent / "githooks"
HOOK_NAMES = ("pre-commit", "commit-msg", "pre-merge-commit", "pre-applypatch", "applypatch-msg")


def install_hooks(repo, monkeypatch):
    monkeypatch.setenv("PATH", str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"])
    repo.write("tools/check_repo_data.py", SCRIPT.read_bytes())
    for name in HOOK_NAMES:
        repo.write(f"tools/githooks/{name}", (HOOKS / name).read_bytes())
        (repo.root / "tools/githooks" / name).chmod(0o755)
    repo.git("config", "core.hooksPath", "tools/githooks")


def test_hooks_block_a_real_commit(repo, monkeypatch):
    install_hooks(repo, monkeypatch)

    def commit(message):
        run = subprocess.run(["git", "commit", "-m", message], cwd=repo.root, capture_output=True)
        return run.returncode, (run.stdout + run.stderr).decode()

    repo.stage("f.txt", BAD)
    code, out = commit("clean")
    assert code != 0 and "private-address f.txt:1" in out
    repo.stage("f.txt", "clean")
    code, out = commit(BAD)
    assert code != 0 and "private-address commit-message:1" in out
    code, out = commit("clean")
    assert code == 0, out


def test_hooks_are_executable_and_use_lf():
    for name in HOOK_NAMES:
        assert b"\r" not in (HOOKS / name).read_bytes()
        if os.name == "posix":
            assert os.access(HOOKS / name, os.X_OK)


def test_hooks_block_a_merge_commit(repo, monkeypatch):
    repo.commit()
    main = repo.git("symbolic-ref", "--short", "HEAD")
    repo.git("checkout", "-q", "-b", "side")
    repo.stage("f.txt", BAD)
    repo.commit()
    repo.git("checkout", "-q", main)
    install_hooks(repo, monkeypatch)
    run = subprocess.run(["git", "merge", "--no-ff", "-m", "clean", "side"], cwd=repo.root,
                         capture_output=True)
    assert run.returncode != 0
    assert "private-address f.txt:1" in (run.stdout + run.stderr).decode()


def test_a_missing_blob_cannot_be_checked(repo):
    repo.cacheinfo("100644", "1" * 40, "f.txt")
    assert repo.check()[0] == 2


@pytest.mark.parametrize("encoding", ["utf-16", "utf-16-le"])
def test_a_list_that_is_not_utf8_cannot_check(repo, encoding):
    repo.denylist.write_bytes((TERM + "\n").encode(encoding))
    repo.stage("f.txt", "on " + TERM)
    code, out = repo.check()
    assert code == 2 and "Traceback" not in out and TERM not in out


def test_an_allow_line_for_another_path_does_not_count(repo):
    repo.stage("f.txt", BAD)
    repo.stage(ALLOW, allow_line("private-address", "g.txt", "192.168." + "7.9"))
    assert repo.check()[0] == 1


def test_the_missing_list_message_has_no_absolute_path(repo):
    repo.denylist.unlink()
    code, out = repo.check()
    assert code == 2 and ".git/info/agentmon-denylist" in out
    assert str(repo.root.parent.name) not in out


def test_an_empty_message_path_does_not_check_everything_instead(repo):
    assert repo.check("--message", "")[0] == 2


@pytest.mark.parametrize("name,text", [
    ("f.txt", "a" * 100_000), ("x.txt", "<!DOCTYPE " + "[]" * 28)])
def test_hostile_text_does_not_stall(name, text):
    started = time.perf_counter()
    crd._check_content(name, name, text.encode(), [], set())
    assert time.perf_counter() - started < 2


def test_an_address_in_a_file_name_is_not_printed(repo):
    address = "192.168." + "7.9"
    repo.stage(address + ".1", "on " + TERM)
    code, out = repo.check()
    assert code == 1 and "local-term path #1 in the file list:1" in out and address not in out


@pytest.mark.parametrize("entry", ["descendant", "symlink", "stages"])
def test_only_one_regular_file_can_be_the_allow_file(repo, entry):
    repo.stage("f.txt", BAD)
    obj = repo.blob(allow_line("private-address", "f.txt", "192.168." + "7.9"))
    if entry == "descendant":
        repo.cacheinfo("100644", obj, ALLOW + "/x")
    elif entry == "symlink":
        repo.cacheinfo("120000", obj, ALLOW)
    else:
        rows = "".join(f"100644 {obj} {stage}\t{ALLOW}\n" for stage in (2, 3))
        repo.git("update-index", "--index-info", data=rows.encode())
    assert repo.check()[0] == 2


def test_no_allow_line_applies_to_a_message_and_its_file_name_is_not_printed(repo):
    repo.stage(ALLOW, allow_line("private-address", TERM, "192.168." + "7.9"))
    repo.write(TERM, BAD)
    code, out = repo.check("--message", TERM)
    assert code == 1 and out.split() == ["private-address", "commit-message:1"]


def test_no_allow_line_applies_to_a_local_file(repo):
    repo.stage("x.local.md", "clean")
    repo.stage(ALLOW, allow_line("local-file", "x.local.md", "x.local.md"))
    code, out = repo.check()
    assert code == 1 and "local-file" in out


@pytest.mark.parametrize("command,cut", [
    ("diff", lambda out: out[:-1]), ("diff", lambda out: out[:out.rindex(b"\0", 0, -1) + 1]),
    ("ls-files", lambda out: out[:-1])])
def test_incomplete_output_of_git_cannot_be_checked(repo, monkeypatch, command, cut):
    repo.stage("f.txt", "clean")
    real = crd._git

    def git(top, *args):
        out = real(top, *args)
        return cut(out) if args[0] == command and "--" not in args else out

    monkeypatch.setattr(crd, "_git", git)
    assert repo.check("--all" if command == "ls-files" else "--staged")[0] == 2


@pytest.mark.parametrize("content,message,found", [
    (BAD, "clean", "private-address f.txt:1"), ("clean", BAD, "private-address commit-message:1")])
def test_hooks_check_an_applied_patch(repo, monkeypatch, content, message, found):
    repo.commit()
    main = repo.git("symbolic-ref", "--short", "HEAD")
    repo.git("checkout", "-q", "-b", "side")
    repo.stage("f.txt", content)
    repo.git("commit", "-q", "-m", message)
    repo.git("format-patch", "-1", "-o", "patches")
    repo.git("checkout", "-q", main)
    install_hooks(repo, monkeypatch)
    patch = next((repo.root / "patches").iterdir())
    run = subprocess.run(["git", "am", str(patch)], cwd=repo.root, capture_output=True)
    assert run.returncode != 0
    assert found in (run.stdout + run.stderr).decode()
    assert repo.git("rev-list", "--count", "HEAD") == "1"


def assert_hooks_indexed_executable(root):
    """On Windows only the index knows whether a hook will run on Linux."""
    if not (Path(root) / ".git").exists():
        pytest.skip("not a git checkout")
    run = subprocess.run(["git", "-C", str(root), "ls-files", "-s", "--", "tools/githooks"],
                         capture_output=True)
    assert run.returncode == 0, "git could not list the hooks"
    modes = {row.split("/")[-1]: row.split()[0] for row in run.stdout.decode().splitlines()}
    if not modes:
        pytest.skip("the hooks are not in an index yet")
    assert modes == {name: "100755" for name in HOOK_NAMES}


def test_every_shipped_hook_is_indexed_executable():
    assert sorted(path.name for path in HOOKS.iterdir()) == sorted(HOOK_NAMES)
    assert_hooks_indexed_executable(SCRIPT.parents[1])


@pytest.mark.parametrize("wrong", [None, "mode", "missing"])
def test_a_hook_that_is_not_indexed_executable_is_noticed(repo, wrong):
    obj = repo.blob("#!/bin/sh\n")
    for number, name in enumerate(HOOK_NAMES):
        if wrong != "missing" or number:
            mode = "100644" if wrong == "mode" and not number else "100755"
            repo.cacheinfo(mode, obj, f"tools/githooks/{name}")
    if wrong:
        with pytest.raises(AssertionError):
            assert_hooks_indexed_executable(repo.root)
    else:
        assert_hooks_indexed_executable(repo.root)


ODD_NAMES = [
    "$zed", "(zed)", "!zed", " zed", "@zed", "'zed", "`zed", "{zed}", "[zed]", ",zed", "%zed%",
    "<zed>", "dev, zed", "dev) zed", "dev. zed", "dev' zed", "dev; zed", "dev] zed", "dev} zed",
    "dev` zed", "dev zed", "dev.", "dev ", "dev'", "dev)", "dev:zed"]


@pytest.mark.parametrize("prefix", ["C:\\" + "Users\\", "/Users/", "/home/", "/home//"])
@pytest.mark.parametrize("name", ODD_NAMES)
def test_an_odd_user_name_is_refused_and_never_printed(repo, prefix, name):
    repo.stage("f.txt", prefix + name)
    assert repo.check() == (1, "home-folder f.txt:1\n")


@pytest.mark.parametrize("name", [n for n in ODD_NAMES 
                                  if not set(n) & set('<>:') and not n.endswith((".", " "))])  # Git refuses these
def test_an_odd_user_name_in_a_path_is_not_printed(repo, name):
    repo.cacheinfo("100644", repo.blob("clean"), "a/" + "Users/" + name + "/f")
    assert repo.check() == (1, "home-folder path #1 in the file list\n")


H = b"1" * 40
Z = b"0" * 40


def raw(old, new, status, path=b"f.txt", obj=H):
    return b":%s %s %s %s %s\0%s\0" % (old, new, H, obj, status, path)


@pytest.mark.parametrize("command,output", [
    ("diff", raw(b"000000", b"100644", b"A", path=b"")),
    ("diff", raw(b"100644", b"000000", b"D", path=b"")),
    ("diff", raw(b"000000", b"100999", b"A")),
    ("diff", raw(b"000000", b"100644", b"A", obj=b"xyz")),
    ("diff", raw(b"000000", b"100644", b"Z")),
    ("diff", raw(b"000000", b"000000", b"A")),
    ("diff", raw(b"100644", b"000000", b"M")),
    ("diff", raw(b"100644", b"100644", b"D")),
    ("diff", raw(b"000000", b"000000", b"D")),
    ("diff", raw(b"000000", b"100644", b"M")),
    ("diff", raw(b"100644", b"100644", b"A")),
    ("diff", raw(b"000000", b"100644", b"A")[1:]),
    ("diff", b"\0"),
    ("ls-files", b"100644 " + H + b" 0\t\0"),
    ("ls-files", b"000000 " + H + b" 0\tf\0"),
    ("ls-files", b"100644 xyz 0\tf\0"),
    ("ls-files", b"100644 " + H + b" 9\tf\0"),
    ("ls-files", b"160000 " + H + b" 0 extra\tf\0"),
    ("ls-files", b"160000\0")])
def test_a_malformed_record_of_git_cannot_be_checked(repo, monkeypatch, command, output):
    real = crd._git

    def git(top, *args):
        return output if args[0] == command and "--" not in args else real(top, *args)

    monkeypatch.setattr(crd, "_git", git)
    assert repo.check("--all" if command == "ls-files" else "--staged")[0] == 2


def test_a_failing_git_does_not_skip_the_mode_check(repo):
    (repo.root / ".git" / "index").write_bytes(b"not an index")
    try:
        with pytest.raises(AssertionError, match="could not list"):
            assert_hooks_indexed_executable(repo.root)
    except pytest.skip.Exception:
        pytest.fail("a failing git was taken for no hooks")
