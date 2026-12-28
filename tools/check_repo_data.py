"""Refuse personal and environment data in the repository.

    python tools/check_repo_data.py --staged | --message FILE | --all [--patterns-only]

Exit 0 clean, 1 findings, 2 cannot check. Matched text is never printed.
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import re
import subprocess
import sys
from pathlib import Path
from typing import NamedTuple

ALLOW_FILE = "tools/repo-data-allow.txt"
DENYLIST = "info/agentmon-denylist"


class Finding(NamedTuple):
    rule: str
    where: str


class CannotCheck(Exception):
    pass


def _private(match):
    a, b, *rest = (int(part) for part in match["hit"].split("."))
    if max(a, b, *rest) > 255:
        return False
    return (a == 10 or (a == 172 and 16 <= b <= 31) or (a == 192 and b == 168)
            or (a == 100 and 64 <= b <= 127))


def _personal_folder(match):
    return match.group(1) not in {"dev", "user", "example", "alice", "bob", "me"}


def _personal_email(match):
    local, domain = match.group().lower().split("@")
    exempt = {"example.com", "example.org", "example.net", "users.noreply.github.com"}
    return domain not in exempt and not local.startswith("noreply")


_UUID = r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
# Right after "\n" or "\t" in source or JSON, the escape letter is not part of the next word.
_ESCAPE = r"(?<=\\[abfnrtv])"
# Some literals are split so that this file does not match its own rules.
RULES = [
    ("private-address", re.compile(# A look-ahead tries every part of a longer dotted name, such as a numbered file.
        r"(?<!\d)(?=(?P<hit>\d{1,3}(?:\.\d{1,3}){3})(?!\d))"), _private),
    # The name is everything up to a separator, a double quote or the line end.
    ("home-folder", re.compile(
        rf"(?:(?:\b|{_ESCAPE})[A-Za-z]:[\\/]+(?i:users)[\\/]+|/Us" r"ers/+|/ho" r"me/+)"
        r"""([^\\/"\r\n]+)"""), _personal_folder),
    ("email", re.compile(r"[\w.%+-]{1,64}@(?:[\w-]+\.)+[^\W\d_]{2,}"), _personal_email),
    ("hardware-id", re.compile(r"(?i)GPU-" + _UUID), None),
    ("hardware-id", re.compile(
        r"(?i)(?<![0-9a-f])(?<!(?<![0-9a-z])[0-9a-f]{2}[:-])"
        r"[0-9a-f]{2}([:-])(?:[0-9a-f]{2}\1){4}[0-9a-f]{2}"
        r"(?![0-9a-f]|[:-][0-9a-f]{2}(?![0-9a-z]))"), None),
    ("hardware-id", re.compile(r"(?i)(?<![0-9a-f])(?:[0-9a-f]{4}\.){2}[0-9a-f]{4}(?![0-9a-f])"), None),
    ("key", re.compile(
        r"(?:(?<![A-Za-z0-9])|" + _ESCAPE + r")sk-[A-Za-z0-9_-]{20,}|gh[pousr]_[A-Za-z0-9]{30,}|github" r"_pat_\w*"
        r"|AKIA[0-9A-Z]{16}|xox[abp]-[\w-]*|ts" r"key-[\w-]*|BEGIN [A-Z0-9 ]*PRIVATE KEY"), None),
]

IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico", ".bmp", ".pdf", ".svg",
                  ".svgz", ".eps", ".ps", ".xbm", ".xpm", ".pbm", ".pgm", ".ppm")
# Consumed one item at a time: a single repeated pattern would backtrack without end.
_PROLOGUE = re.compile(r"\s+|<\?.*?\?>|<!--.*?-->|<!DOCTYPE(?:[^>\[\]]|\[[^\]]*\])*>", re.S | re.I)


def _is_svg(text):
    at = 1 if text.startswith("\ufeff") else 0
    while match := _PROLOGUE.match(text, at):
        at = match.end()
    return re.compile(r"<(?:[^\s<>/:]+:)?svg[\s/>]", re.I).match(text, at) is not None


def _matches(line, terms):
    """Yield (rule, matched text) for one line."""
    for rule, pattern, keep in RULES:
        for match in pattern.finditer(line):
            if keep is None or keep(match):
                yield rule, match.groupdict().get("hit") or match.group()
    for term in terms:
        for match in re.finditer(rf"(?:(?<!\w)|{_ESCAPE}){re.escape(term)}(?!\w)", line, re.I):
            yield "local-term", match.group()


def _digest(data):
    if isinstance(data, str):
        data = data.encode("utf-8", "surrogateescape")
    return hashlib.sha256(data).hexdigest()[:16]


def _text_hits(name, text, terms):
    return [(Finding(rule, f"{name}:{number}"), _digest(matched))
            for number, line in enumerate(text.split("\n"), 1)
            for rule, matched in _matches(line, terms)]


def _path_hits(index, path, terms):
    where = f"path #{index} in the file list"
    hits = [(Finding(rule, where), _digest(matched)) for rule, matched in _matches(path, terms)]
    lower = path.lower()
    if fnmatch.fnmatchcase(lower, "*.local.*") or lower.startswith("docs/mockups/"):
        hits.append((Finding("local-file", where), _digest(path)))
    return hits


def check_text(name: str, text: str, terms: list[str]) -> list[Finding]:
    return [finding for finding, _ in _text_hits(name, text, terms)]


def check_path(index: int, path: str, terms: list[str]) -> list[Finding]:
    return [finding for finding, _ in _path_hits(index, path, terms)]


def _check_content(path, shown, data, terms, allowed):
    """Findings for one file; `shown` replaces a path that must not be printed."""
    try:
        text = None if b"\0" in data else data.decode("utf-8")
    except UnicodeDecodeError:
        text = None
    findings = []
    image = path.lower().endswith(IMAGE_SUFFIXES) or (text is not None and _is_svg(text))
    whole = "image" if image else "binary" if text is None else None
    if whole and (whole, path, _digest(data)) not in allowed:
        findings.append(Finding(whole, f"{shown}:1"))
    if text is not None:
        findings += [f for f, digest in _text_hits(shown, text, terms)
                     if (f.rule, path, digest) not in allowed]
    return findings


def _git(top, *args):
    run = subprocess.run(["git", "--no-replace-objects", "-C", top, *args], capture_output=True)
    if run.returncode:
        raise CannotCheck(f"git {args[0]} failed")
    return run.stdout


def _decode(raw):
    return raw.decode("utf-8", "surrogateescape")


def _records(output):
    """Split NUL-terminated output; a cut-off record must not be dropped."""
    if output and not output.endswith(b"\0"):
        raise CannotCheck("incomplete output from git")
    return output.split(b"\0")[:-1]


_MODE = r"(100[0-7]{3}|120000|160000)"
_OBJECT = r"([0-9a-f]{40,64})"
_INDEX_ROW = re.compile(rf"{_MODE} {_OBJECT} [0-3]\t(.+)".encode(), re.S)
_DIFF_META = re.compile(
    rf":(000000|{_MODE[1:-1]}) (000000|{_MODE[1:-1]}) {_OBJECT} {_OBJECT} ([ADMT])".encode())


def _record(pattern, raw):
    match = pattern.fullmatch(raw)
    if not match:
        raise CannotCheck("unexpected output from git")
    return match.groups()


def _entries(top, staged):
    """(mode, object, path) of what is staged, or of the whole index."""
    if not staged:
        for row in _records(_git(top, "ls-files", "-s", "-z")):
            mode, obj, path = _record(_INDEX_ROW, row)
            yield mode.decode(), obj.decode(), _decode(path)
        return
    # A setting that ignores submodules must not hide their paths.
    fields = _records(_git(top, "diff", "--cached", "--raw", "-z", "--no-renames", "--abbrev=40",
                           "--ignore-submodules=none"))
    if len(fields) % 2:
        raise CannotCheck("incomplete output from git")
    for meta, path in zip(fields[::2], fields[1::2]):
        old, mode, _, obj, status = _record(_DIFF_META, meta)
        added, deleted = old == b"000000", mode == b"000000"
        if not path or added != (status == b"A") or deleted != (status == b"D"):
            raise CannotCheck("unexpected output from git")
        if not deleted:
            yield mode.decode(), obj.decode(), _decode(path)


def _allowed(top):
    """(rule, path, hash) from the allow file in the index, never from disk."""
    allowed = set()
    rows = _records(_git(top, "ls-files", "-s", "-z", "--", ALLOW_FILE))
    if rows:
        meta, path = rows[0].split(b"\t", 1)
        mode, obj, stage = meta.decode().split()
        if len(rows) > 1 or _decode(path) != ALLOW_FILE or mode[:3] != "100" or stage != "0":
            raise CannotCheck(f"{ALLOW_FILE} must be one regular file without conflicts")
        text = _git(top, "cat-file", "blob", obj).decode("utf-8-sig")
        for number, line in enumerate(text.split("\n"), 1):
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            fields = [field.strip() for field in line.split("|", 3)]
            if len(fields) != 4 or not all(fields):
                raise CannotCheck(f"{ALLOW_FILE}:{number}: need 'rule | path | hash | reason'")
            allowed.add(tuple(fields[:3]))
    return allowed


def _terms(top):
    path = Path(top, _decode(_git(top, "rev-parse", "--git-path", DENYLIST)).rstrip("\n"))
    try:
        lines = path.read_text(encoding="utf-8-sig").split("\n")
    except FileNotFoundError:
        lines = []
    if any("\0" in line for line in lines):
        raise CannotCheck(f".git/{DENYLIST} is not UTF-8 text")
    terms = [line.strip() for line in lines if line.strip() and not line.lstrip().startswith("#")]
    if not terms:
        raise CannotCheck(f"no terms in .git/{DENYLIST}\ncreate it as UTF-8 with one private name per line "
                          "(# starts a comment), or use --patterns-only")
    return terms


def _run(args):
    top = _decode(_git(".", "rev-parse", "--show-toplevel")).rstrip("\n")
    terms = [] if args.patterns_only else _terms(top)
    if args.message is not None:
        # No exceptions for a message, and a fixed label: its file name can be private.
        data = Path(args.message).read_bytes()
        return _check_content("commit-message", "commit-message", data, terms, set())
    allowed = _allowed(top)
    findings = []
    for index, (mode, obj, path) in enumerate(_entries(top, args.staged), 1):
        hits = _path_hits(index, path, terms)
        findings += [f for f, digest in hits  # a local file has no exception, whatever it holds
                     if f.rule == "local-file" or (f.rule, path, digest) not in allowed]
        if mode != "160000":  # a submodule has no content here
            shown = f"path #{index} in the file list" if hits else path
            data = _git(top, "cat-file", "blob", obj)
            findings += _check_content(path, shown, data, terms, allowed)
    return findings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--staged", action="store_true")
    mode.add_argument("--message", metavar="FILE")
    mode.add_argument("--all", action="store_true")
    parser.add_argument("--patterns-only", action="store_true")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="backslashreplace")
    try:
        findings = _run(args)
    except CannotCheck as error:
        print(f"cannot check: {error}", file=sys.stderr)
        return 2
    except Exception as error:  # a crash must not look like "findings" or "clean"
        print(f"cannot check: {type(error).__name__}", file=sys.stderr)
        return 2
    for finding in dict.fromkeys(findings):
        print(finding.rule, finding.where)
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())
