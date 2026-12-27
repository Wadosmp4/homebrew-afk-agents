"""Ends a Codex together with what runs under it: its commands and what those started, the MCP servers, the helper that runs
scripts.

With the newer models Codex lets a running command go on when it is told to stop, and leaves it running when it ends
itself. Nothing but what descends from this one Codex is ever touched. What a command left in the background has no Codex
above it any more: it is not found here, and lives on."""
from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import signal
import subprocess
import time
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

# From being asked to end until being made to.
_GRACE_SECONDS = 0.5


@dataclass(frozen=True)
class Program:
    pid: int
    parent: int
    group: int
    # With the number it tells one program from a later one that got the same number.
    began: str
    # The file it was started from, empty when that is not known.
    path: str = ""


def _all() -> list[Program]:
    """Without those that have ended and that nobody has collected yet, which is for good where there is no init."""
    if Path("/proc/self/stat").exists():
        found = []
        for folder in Path("/proc").iterdir():
            if folder.name.isdigit():
                try:
                    # The name of the program is in brackets and can hold anything.
                    fields = (folder / "stat").read_text().rpartition(")")[2].split()
                except OSError:
                    continue
                if fields[0] == "Z":
                    continue
                path = ""
                with contextlib.suppress(OSError):
                    path = os.readlink(folder / "exe")
                found.append(Program(int(folder.name), int(fields[1]), int(fields[2]), fields[19], path))
        return found
    said = subprocess.run(
        ["/bin/ps", "-axo", "pid=,ppid=,pgid=,stat=,lstart=,comm="],
        capture_output=True, text=True, timeout=5, check=True, env={**os.environ, "LC_ALL": "C"},
    )
    # The moment is five words long.
    rows = [line.split(None, 9) for line in said.stdout.splitlines()]
    return [
        Program(*map(int, row[:3]), " ".join(row[4:9]), row[9] if len(row) > 9 else "") for row in rows if row[3][0] != "Z"
    ]


def under(pid: int) -> list[Program]:
    """Everything that descends from this process, without the process itself."""
    everything = _all()
    found: list[Program] = []
    parents = {pid}
    while parents:
        children = [one for one in everything if one.parent in parents and one not in found]
        found += children
        parents = {one.pid for one in children}
    return found


def standing(programs: Iterable[Program], pid: int) -> frozenset[tuple[int, str]]:
    """Those directly under Codex: its MCP servers, before it was given anything to do, and after that its commands as well.
    Without the helper for scripts, which stays once there was one."""
    return frozenset(
        (one.pid, one.began) for one in programs if one.parent == pid and not one.path.endswith("/codex-code-mode-host")
    )


def end_codex(pid: int) -> list[Program]:
    """Ends this Codex, which has to be a child of ours that nobody has waited for yet, so that the number is still its own.
    Returns what ran under it, for `end`. It is held still while that is looked up, or it could start one more."""
    try:
        os.kill(pid, signal.SIGSTOP)
    except (ProcessLookupError, PermissionError):
        return []
    try:
        return under(pid)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        logger.warning("could not see what runs under Codex: %s", type(exc).__name__)
        return []
    finally:
        for how in (signal.SIGTERM, signal.SIGCONT):
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, how)


async def end(programs: Iterable[Program]) -> bool:
    """Asks each to end and makes it when it does not. False when one is still there. The programs can be from an earlier
    look: each is looked for again by its number and the moment it began."""
    left = list(programs)
    ours = {one.pid for one in left}
    for how, seconds in ((signal.SIGTERM, _GRACE_SECONDS), (signal.SIGKILL, _GRACE_SECONDS)):
        left = await asyncio.to_thread(_still_there, left)
        for one in left:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                # One without a group of its own can be in Codex's, which is the companion's too.
                if one.group in ours:
                    os.killpg(one.group, how)
                else:
                    os.kill(one.pid, how)
        until = time.monotonic() + seconds
        while left and time.monotonic() < until:
            await asyncio.sleep(0.02)
            left = [one for one in left if _alive(one.pid)]
        if not left:
            return True
    logger.warning("%d program(s) of a Codex that was stopped did not end", len(left))
    return False


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    return True


def _still_there(programs: list[Program]) -> list[Program]:
    """The parent of each is gone by now, so the number and the moment have to do."""
    if not programs:
        return []
    try:
        now = _all()
    except (OSError, ValueError, subprocess.SubprocessError):
        return []
    known = {(one.pid, one.began) for one in programs}
    return [one for one in now if (one.pid, one.began) in known]
