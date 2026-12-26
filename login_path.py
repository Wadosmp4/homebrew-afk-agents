"""The folders a terminal on this computer looks for programs in, for a companion that no terminal started.

launchd and systemd start a service with the system's own folders only. A `claude` installed with Homebrew or npm is not
in them, nor are `node`, `npx`, `uvx`, `docker` and `gh`, which the MCP servers and hooks of a session are started with.
Where they are is written in the shell's own startup files, so the shell is asked, once.

The answer becomes this process's PATH, which every program it starts takes over: Claude, Codex and git."""
from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import pwd
import signal
import tempfile
from collections.abc import Iterable
from pathlib import Path
from typing import Optional

from .adapters.base import cancel_and_wait

logger = logging.getLogger(__name__)

# A startup file can wait for something that never comes. Sessions wait for the answer at most this long.
TIME_LIMIT_SECONDS = 10.0
# Startup files print greetings, so the answer stands between two marks. `printenv`, because shells differ in how they
# write out a list.
_BEGIN, _END = "afk-path-begin", "afk-path-end"
_ASK = f"echo {_BEGIN}; /usr/bin/printenv PATH; echo {_END}"


def _usual_folders() -> list[str]:
    folders = [
        "/opt/homebrew/bin", "/opt/homebrew/sbin", "/usr/local/bin", "/home/linuxbrew/.linuxbrew/bin",
        str(Path.home() / ".local/bin"),
    ]
    return [folder for folder in folders if os.path.isdir(folder)]


def _join(*parts: Iterable[str]) -> str:
    """Each folder once, where it comes first. An empty or relative one would mean whatever folder a program runs in."""
    return os.pathsep.join(dict.fromkeys(folder for part in parts for folder in part if os.path.isabs(folder)))


def _login_shell() -> str:
    return os.environ.get("SHELL") or pwd.getpwuid(os.getuid()).pw_shell


async def ask_login_shell(shell: str, given: str, time_limit: float) -> Optional[str]:
    """PATH as `shell` has it in a new terminal, starting from `given`, or None. It is asked as an interactive login
    shell, because people set PATH in the startup files of either kind."""
    # A file and not a pipe: a program that a startup file leaves running would keep a pipe open.
    with tempfile.TemporaryFile() as out:
        process = await asyncio.create_subprocess_exec(
            shell, "-l", "-i", "-c", _ASK,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=out,
            stderr=asyncio.subprocess.DEVNULL,
            env={**os.environ, "PATH": given, "TERM": "dumb"},
            # A group of its own, so that all of it can be stopped.
            start_new_session=True,
        )
        try:
            await asyncio.wait_for(process.wait(), time_limit)
        except asyncio.TimeoutError:
            pass  # it may have answered all the same
        finally:
            if process.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                await process.wait()
        out.seek(0)
        said = out.read().decode("utf-8", "replace")
    answer, end, _rest = said.partition(f"{_BEGIN}\n")[2].partition(f"\n{_END}")
    return answer if end else None


class LoginPath:
    """Sets this process's PATH, in two steps: with the usual folders at once, and as the login shell has it when that
    has answered."""

    def __init__(self, shell: Optional[str] = None, time_limit: float = TIME_LIMIT_SECONDS) -> None:
        self._shell = shell
        self._time_limit = time_limit
        self._task: Optional[asyncio.Task] = None

    def begin(self) -> None:
        given = os.environ.get("PATH", "")
        os.environ["PATH"] = _join(given.split(os.pathsep), _usual_folders())
        self._task = asyncio.create_task(self._adopt(given))

    async def ready(self) -> None:
        """Waits until PATH is what it will stay. A session keeps for good the one it is started with."""
        if self._task is not None:
            await asyncio.shield(self._task)

    async def stop(self) -> None:
        await cancel_and_wait(self._task)

    async def _adopt(self, given: str) -> None:
        try:
            answer = await ask_login_shell(self._shell or _login_shell(), given, self._time_limit)
        except (OSError, KeyError, ValueError) as exc:
            logger.warning("could not ask the login shell for its PATH: %s", type(exc).__name__)
            return
        if not answer:
            logger.warning("the login shell did not say its PATH; looking for programs in the usual folders")
            return
        theirs = answer.split(os.pathsep)
        # A folder that only the service was given comes first: someone put it there on purpose.
        only_ours = [folder for folder in given.split(os.pathsep) if folder not in theirs]
        os.environ["PATH"] = _join(only_ours, theirs, _usual_folders())
