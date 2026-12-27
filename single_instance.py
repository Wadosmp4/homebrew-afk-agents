"""One companion per config on this computer.

Two copies on one config share one relay login: the relay closes the older connection for the newer one, the older
connects again, and the computer goes on and off line for as long as both run. Each also removes the other's sockets.

The lock is the system's own, on a file beside the config. It ends with the process that holds it, however that one
ends, so nothing is left behind to clean up after a crash.
"""
from __future__ import annotations

import errno
import fcntl
import logging
import os
from typing import IO, Optional

from . import private_files

logger = logging.getLogger(__name__)

_HELD_BY_ANOTHER = (errno.EWOULDBLOCK, errno.EACCES, errno.EAGAIN)


class AlreadyRunning(Exception):
    """Another copy of the companion holds the lock for this config."""


def _lock_path(config_path: str) -> str:
    path = os.path.abspath(config_path) + ".lock"
    private_files.keep_tests_out(path)
    return path


def hold(config_path: str, *, wait: bool) -> Optional[IO[str]]:
    """Takes the lock and returns what keeps it: the caller holds on to that for as long as it runs. When another copy
    has the lock, waits until that one stops, or raises AlreadyRunning. None where the disk has no such locks (some
    network folders), which must not keep the companion from running."""
    path = _lock_path(config_path)
    os.makedirs(os.path.dirname(path), mode=0o700, exist_ok=True)
    # Python closes this file in the programs it starts, so an agent process that outlives the companion does not keep
    # the lock.
    handle = open(path, "a", encoding="utf-8")
    try:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno not in _HELD_BY_ANOTHER:
                raise
            if not wait:
                raise AlreadyRunning from None
            logger.warning("another copy of the companion is running on this computer - waiting for it to stop")
            fcntl.flock(handle, fcntl.LOCK_EX)
    except AlreadyRunning:
        handle.close()
        raise
    except OSError as exc:
        handle.close()
        logger.warning("cannot tell whether another copy of the companion is running: %s", exc)
        return None
    return handle


def is_running(config_path: str) -> bool:
    """Whether a companion holds the lock for this config right now."""
    try:
        with open(_lock_path(config_path), encoding="utf-8") as handle:
            fcntl.flock(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except OSError as exc:
        return exc.errno in _HELD_BY_ANOTHER
    return False
