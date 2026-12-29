"""Where agentmon keeps run logs.

Every run is one append-only JSONL file in ``$AGENTMON_HOME/sessions``, see ``run_file``. Files of older versions and
of other programs are in ``$AGENTMON_HOME/runs``, which agentmon only reads.
``AGENTMON_HOME`` defaults to ``~/.agentmon``.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

_SAFE = re.compile(r"[^A-Za-z0-9._-]+")


def home() -> Path:
    override = os.environ.get("AGENTMON_HOME")
    return Path(override).expanduser() if override else Path.home() / ".agentmon"


def runs_dir() -> Path:
    return home() / "sessions"


def legacy_dir() -> Path:
    """Never written to: a file there can belong to an older version or another program."""
    return home() / "runs"


def safe_id(run_id: str) -> str:
    cleaned = _SAFE.sub("-", run_id.strip()).strip("-.")
    return cleaned[:120] or "run"


def run_file(run_id: str, provider: str | None = None) -> Path:
    """The hash is of provider and run id, so no two sessions share a file on any file system."""
    part = safe_id(run_id).replace(".", "-").lower()[:40]
    digest = hashlib.sha256(json.dumps([provider or None, run_id]).encode("ascii")).hexdigest()[:32]
    return runs_dir() / f"{part}~{digest}.jsonl"
