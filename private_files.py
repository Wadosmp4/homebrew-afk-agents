"""Files and folders that only this user may read.

The mode is given where each one is made. A umask would do it in one line, but it belongs to the whole process and to
every program it starts: the files an agent writes, and those a branch switch touches, would then be private too, and a
web server or a container running as another user could not read them.
"""
from __future__ import annotations

import contextlib
import os
import sqlite3

_OWNER_ONLY = 0o600


def make_folder(path: str) -> None:
    os.makedirs(path or ".", mode=0o700, exist_ok=True)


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
