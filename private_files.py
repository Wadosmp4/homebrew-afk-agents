"""Files and folders that only this user may read.

The mode is given where each one is made. A umask would do it in one line, but it belongs to the whole process and to
every program it starts: the files an agent writes, and those a branch switch touches, would then be private too, and a
web server or a container running as another user could not read them.
"""
from __future__ import annotations

import contextlib
import os
import pwd
import sqlite3
from typing import Optional

_OWNER_ONLY = 0o600


def make_folder(path: str) -> None:
    keep_tests_out(path)
    os.makedirs(path or ".", mode=0o700, exist_ok=True)


# In the home folder: the companion's own files, the accounts it keeps, and what it puts into Claude Code's.
_THE_PERSONS_OWN = (".config/afk-agents", ".afk-agents", ".claude/afk-agents", ".claude/settings.json")


def keep_tests_out(path: str) -> None:
    """A companion that starts takes over the sockets in its folder, and reads and writes the login there. One that a test
    starts without saying where its files go would do that to the companion this person really uses. pytest sets the
    variable for as long as a test runs, also for what the test starts. By the user's own home, as a test can set HOME."""
    if "PYTEST_CURRENT_TEST" not in os.environ:
        return
    home, wanted = pwd.getpwuid(os.getuid()).pw_dir, os.path.realpath(path or ".")
    for real in (os.path.realpath(os.path.join(home, name)) for name in _THE_PERSONS_OWN):
        if os.path.commonpath([wanted, real]) == real:
            raise RuntimeError(f"a test wants to use {real}, which belongs to the companion of this computer")


def opener(path: str, flags: int) -> int:
    """For `open(..., opener=opener)`."""
    return os.open(path, flags, _OWNER_ONLY)


def connect(path: str) -> sqlite3.Connection:
    """Opens the database, making it first when it is not there. SQLite gives the journal beside it the same mode, so
    nothing is readable by others even if the process dies in the middle of a transaction."""
    make_folder(os.path.dirname(path))
    with contextlib.suppress(FileExistsError):
        os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, _OWNER_ONLY))
    return sqlite3.connect(path)


def mark_of(path: str) -> Optional[tuple[int, int]]:
    """Which file it is that has this name now."""
    try:
        there = os.lstat(path)
    except OSError:
        return None
    return there.st_dev, there.st_ino


def remove_own(path: str, mark: Optional[tuple[int, int]]) -> None:
    """Removes the file only while it is still the one with this mark: another companion can have put its own there."""
    if mark is not None and mark_of(path) == mark:
        os.remove(path)
