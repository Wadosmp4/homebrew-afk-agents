"""Which chats are open in another program on this computer (a terminal, VS Code, the desktop app), and whether Claude is
at work in them.

Claude Code keeps a record for as long as it runs: `<its configuration folder>/sessions/<pid>.json`. The transcript is no
help here: a terminal that is closed in the middle of a turn writes nothing about it there. A crash in turn leaves the
record behind, so one counts only while the process it names lives.

The folder also holds `*.key` files. They are never opened.
"""
from __future__ import annotations

import contextlib
import json
import os
import re
import subprocess
import sys
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from datetime import datetime, timezone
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
_HAS_ENDED = ""
_LSOF = "/usr/sbin/lsof"
_LSOF_SECONDS = 15.0


@dataclass(frozen=True)
class OpenChat:
    pid: int
    at_work: bool
    # When the program started, as it says itself. None for one that does not.
    started: Optional[str] = None
    entrypoint: Optional[str] = None
    folder: Optional[str] = None


def find(session_id: str, folders: Iterable[str]) -> list[OpenChat]:
    """Every program that has this chat open, by the records in these configuration folders. Reads files and can start
    `ps`: call it from a thread."""
    return list(_open(folders, lambda record: record.get("sessionId") == session_id))


def others_in(folder: str, entrypoint: str, session_id: str, folders: Iterable[str]) -> bool:
    """Whether the same kind of program has another chat open in this folder of the computer. Reads files and can start `ps`."""
    def is_other(record: dict[str, Any]) -> bool:
        cwd = _text(record.get("cwd"))
        return (
            record.get("sessionId") != session_id and record.get("entrypoint") == entrypoint
            and cwd is not None and os.path.realpath(cwd) == os.path.realpath(folder)
        )

    return next(_open(folders, is_other), None) is not None


def shown_by(pid: int, started: Optional[str], folders: Iterable[str]) -> Optional[str]:
    """The chat that this program has open now, by its record. None when it keeps none (any more). Can start `ps`."""
    for folder in dict.fromkeys(os.path.realpath(folder) for folder in folders):
        record = _read(os.path.join(folder, "sessions", f"{pid}.json"))
        if record is not None and record.get("procStart") == started and is_running(pid, started):
            return _text(record.get("sessionId"))
    return None


def _open(folders: Iterable[str], is_meant: Callable[[dict[str, Any]], bool]) -> Iterator[OpenChat]:
    """Only of those that are meant it is asked whether they live: that starts a program for each."""
    for folder in dict.fromkeys(os.path.realpath(folder) for folder in folders):
        for pid, record in _records(os.path.join(folder, "sessions")):
            if is_meant(record) and _lives(pid, record.get("procStart")):
                started, entrypoint, cwd = (_text(record.get(name)) for name in ("procStart", "entrypoint", "cwd"))
                yield OpenChat(pid, record.get("status") == _BUSY, started, entrypoint, cwd)


def _text(value: Any) -> Optional[str]:
    return value if isinstance(value, str) and value else None


def is_running(pid: int, started: Optional[str]) -> bool:
    """Whether the program that started then under this number still runs. False without a time: another program can have
    the number by now. Can start `ps`."""
    return _time(started) is not None and _lives(pid, started)


def has_started_since(started: Optional[str], moment: float) -> bool:
    """Whether a program began after this moment, by its record. False when it does not say when it began."""
    began = _time(started)
    return began is not None and began.replace(tzinfo=timezone.utc).timestamp() > moment


def started_at(pid: int) -> Optional[str]:
    """In the words of a record. None when it is gone. Starts `ps`."""
    said = _started_at(pid)
    return said if _time(said) is not None else None


def left_behind(session_id: str, folders: Iterable[str]) -> bool:
    """Whether a program that had this chat open has ended without removing its record, which only a crash or a kill leaves.
    Its next start removes it. Reads files and can start `ps`."""
    return any(
        record.get("sessionId") == session_id and not _lives(pid, record.get("procStart"))
        for folder in dict.fromkeys(os.path.realpath(folder) for folder in folders)
        for pid, record in _records(os.path.join(folder, "sessions"))
    )


def holders(path: str) -> Optional[list[int]]:
    """The programs that have this file open. Codex holds a chat's transcript for as long as it shows it, and keeps no
    record. None when it cannot be told. Goes through all processes: call it from a thread, and seldom."""
    if sys.platform.startswith("linux"):
        return _holders_on_linux(path)
    try:
        found = subprocess.run(
            [_LSOF, "-t", "--", path], stdin=subprocess.DEVNULL, capture_output=True, timeout=_LSOF_SECONDS
        )
    except (OSError, subprocess.SubprocessError):
        return None
    pids = [int(line) for line in found.stdout.split() if line.isdigit()]
    # It fails in the same way when nobody has the file and when it could not look, but then it says why.
    return pids if pids or not found.stderr.strip() else None


def _holders_on_linux(path: str) -> Optional[list[int]]:
    try:
        wanted = os.stat(path)
        processes = [int(name) for name in os.listdir("/proc") if name.isdigit()]
    except OSError:
        return None
    found = []
    for pid in processes:
        with contextlib.suppress(OSError):  # it has ended, or belongs to somebody else, who has no business with this file
            for fd in os.listdir(f"/proc/{pid}/fd"):
                with contextlib.suppress(OSError):
                    if os.path.samestat(os.stat(f"/proc/{pid}/fd/{fd}"), wanted):
                        found.append(pid)
                        break
    return found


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
    if written is None:
        return True
    said = _started_at(pid)
    if said == _HAS_ENDED:
        return False
    runs_since = _time(said)
    if runs_since is None:
        return True
    return abs((written - runs_since).total_seconds()) <= _SAME_START_SECONDS


def _started_at(pid: int) -> Optional[str]:
    """_HAS_ENDED for one that is only still in the list because the program that started it has not taken note of its end.
    None when it cannot be told."""
    try:
        said = subprocess.run(
            ["ps", "-o", "state=,lstart=", "-p", str(pid)],
            env={**os.environ, "TZ": "UTC", "LC_ALL": "C"},
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=_PS_SECONDS,
        ).stdout.strip()
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    state, _, started = said.partition(" ")
    return _HAS_ENDED if not said or state.startswith("Z") else started.strip()


def _time(text: Any) -> Optional[datetime]:
    try:
        return datetime.strptime(text.strip(), _STARTED)
    except (AttributeError, ValueError):
        return None
