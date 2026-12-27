"""Which chats are open in another program on this computer (a terminal, VS Code, the desktop app), and whether Claude is
at work in them.

Claude Code keeps a record for as long as it runs: `<its configuration folder>/sessions/<pid>.json`. The transcript is no
help here: a terminal that is closed in the middle of a turn writes nothing about it there. A crash in turn leaves the
record behind, so one counts only while the process it names lives.

The folder also holds `*.key` files. They are never opened.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Optional

_RECORD = re.compile(r"([1-9][0-9]{0,8})\.json")
# Many times what one holds.
_MAX_RECORD_BYTES = 256 * 1024
_BUSY = "busy"
_WAITING = "waiting"
# How `ps -o lstart=` writes a time in the C locale.
_STARTED = "%a %b %d %H:%M:%S %Y"
# On Linux `ps` works the time out anew on each call and can be a second off.
_SAME_START_SECONDS = 2
_PS_SECONDS = 5.0


@dataclass(frozen=True)
class OpenChat:
    pid: int
    at_work: bool


def find(session_id: str, folders: Iterable[str]) -> list[OpenChat]:
    """Every program that has this chat open, by the records in these configuration folders. Reads files and can start
    `ps`: call it from a thread."""
    return [
        OpenChat(pid, record.get("status") == _BUSY)
        for folder in dict.fromkeys(os.path.realpath(folder) for folder in folders)
        for pid, record in _records(os.path.join(folder, "sessions"))
        if record.get("sessionId") == session_id and _lives(pid, record.get("procStart"))
    ]


def wait_of(session_id: str, pid: int, folder: str) -> Optional[tuple[bool, Any]]:
    """Whether the program with this number waits for the person in this chat, and since when, by its record in this
    configuration folder. Each wait has a time of its own. None when it keeps no record, has another chat open by now, or
    is of a version that does not say what it does. Reads one file."""
    record = _read(os.path.join(folder, "sessions", f"{pid}.json"))
    if record is None or record.get("sessionId") != session_id or record.get("status") is None:
        return None
    return record.get("status") == _WAITING, record.get("statusUpdatedAt")


def has_records(folder: str) -> bool:
    """Whether the Claude Code of this configuration folder keeps them at all."""
    return os.path.isdir(os.path.join(folder, "sessions"))


def _records(folder: str) -> Iterator[tuple[int, dict[str, Any]]]:
    """What cannot be read is passed over: these files belong to Claude Code, which may change them at any time."""
    try:
        names = os.listdir(folder)
    except OSError:
        return
    for name in names:
        named = _RECORD.fullmatch(name)
        path = os.path.join(folder, name)
        record = _read(path) if named is not None else None
        if record is not None:
            yield int(named[1]), record


def _read(path: str) -> Optional[dict[str, Any]]:
    if not os.path.isfile(path):
        return None
    try:
        with open(path, "rb") as f:
            record = json.loads(f.read(_MAX_RECORD_BYTES))
    except (OSError, ValueError, RecursionError):
        return None
    return record if isinstance(record, dict) else None


def _lives(pid: int, started: Any) -> bool:
    """Whether the process that wrote the record still runs. After a crash its number can belong to another one, which
    the time of its start gives away. When there is no such time to compare, the number has to do."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        pass  # it is there and belongs to somebody else
    written = _time(started)
    runs_since = _time(_started_at(pid)) if written is not None else None
    if written is None or runs_since is None:
        return True
    return abs((written - runs_since).total_seconds()) <= _SAME_START_SECONDS


def _started_at(pid: int) -> Optional[str]:
    try:
        return subprocess.run(
            ["ps", "-o", "lstart=", "-p", str(pid)],
            env={**os.environ, "TZ": "UTC", "LC_ALL": "C"},
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=_PS_SECONDS,
        ).stdout
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def _time(text: Any) -> Optional[datetime]:
    try:
        return datetime.strptime(text.strip(), _STARTED)
    except (AttributeError, ValueError):
        return None
