"""What the `claude` a session is about to run can do, read from its version number.

Version is the only thing to go by: an option hidden from `--help` cannot be looked up, `claude --unknown --version`
still exits 0, and a real start with an option the CLI does not know ends the process.
"""
from __future__ import annotations

import functools
import logging
import os
import re
import shutil
import subprocess
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Optional

import claude_agent_sdk
from anyio.streams.text import TextReceiveStream
from claude_agent_sdk import CLIConnectionError, ProcessError
from claude_agent_sdk._internal.transport import subprocess_cli

logger = logging.getLogger(__name__)

# The SDK stops reading what the CLI writes beside its answers at the first byte that is not UTF-8, as a wrapper script can
# print one. The pipe then fills up and the CLI hangs in the middle of its work.
subprocess_cli.TextReceiveStream = functools.partial(TextReceiveStream, errors="replace")

# The CLI bundled with claude-agent-sdk 0.2.134, the release the Homebrew formula pins. Older ones may not know the
# option.
MIN_THOUGHT_SUMMARY_VERSION = (2, 1, 226)

# The first Claude Code with the rule that a chat of another account can only be taken over as a copy. Older ones could
# also keep the logins of two folders in one Keychain entry.
MIN_ACCOUNTS_VERSION = (2, 1, 341)

# Current models return empty thinking unless the CLI is asked for summaries. Passed as a plain option because the
# SDK's own `thinking` setting would also pick the model's thinking mode.
THOUGHT_SUMMARY_ARGS: Mapping[str, Optional[str]] = {"thinking-display": "summarized"}

# A session's start waits for this. `claude --version` answers in well under a second; one that takes longer than
# this is treated as unreadable.
VERSION_TIMEOUT_SECONDS = 3.0

# How the SDK words a write to a process that is already gone. It raises the same CLIConnectionError for a CLI or
# working directory that is missing, where nothing ran at all, so the type alone does not tell them apart.
_WRITE_TO_EXITED_PROCESS = ("Cannot write to ", "Failed to write to process stdin")


def _bundled_cli() -> Path:
    return Path(claude_agent_sdk.__file__).parent / "_bundled" / "claude"


def _fallback_locations() -> list[Path]:
    home = Path.home()
    return [
        home / ".npm-global/bin/claude",
        Path("/usr/local/bin/claude"),
        home / ".local/bin/claude",
        home / "node_modules/.bin/claude",
        home / ".yarn/bin/claude",
        home / ".claude/local/claude",
    ]


def _find_installed_cli() -> Optional[str]:
    """The `claude` the SDK starts when it bundles none and none is configured, in its own order (`_find_cli` in its
    subprocess transport). The fixed folders are for a `claude` that is not on PATH."""
    return shutil.which("claude") or next((str(p) for p in _fallback_locations() if p.is_file()), None)


def _resolve_configured_cli(cli_path: str, env: Mapping[str, str], cwd: Optional[str]) -> Optional[str]:
    """The file a configured `cli_path` starts: a bare name is looked up on the session's PATH, and a relative path
    is taken from the session's folder, because that is where the process is started."""
    if os.path.dirname(cli_path):
        return os.path.join(cwd or os.getcwd(), cli_path)
    return shutil.which(cli_path, path=env.get("PATH"))


def _read_version(cli: str, env: Mapping[str, str], cwd: Optional[str]) -> Optional[tuple[int, ...]]:
    result = subprocess.run(
        [cli, "--version"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        env=env,
        # Where the session itself starts it: a version manager's `claude` picks the version by folder.
        cwd=cwd,
        timeout=VERSION_TIMEOUT_SECONDS,
    )
    match = re.match(r"\s*(\d+)\.(\d+)\.(\d+)", result.stdout.decode("utf-8", "replace"))
    if result.returncode != 0 or match is None:
        return None
    return tuple(int(part) for part in match.groups())


class NewestClaude:
    """Finds the newest `claude` on this computer for the sessions of an added account, which need a recent one. Those of
    the computer's own login go on using the one they always did. Blocking: call it from a thread."""

    def __init__(self) -> None:
        # By the real file and its modification time, as for ThoughtSummarySupport.
        self._versions: dict[tuple[str, int], tuple[int, ...]] = {}

    def __call__(self, configured: Optional[str], env: Mapping[str, str]) -> Optional[tuple[str, tuple[int, ...]]]:
        """(path, version), or None when there is none whose version can be read. A configured one is the person's
        choice and the only one looked at."""
        full_env = {**{k: v for k, v in os.environ.items() if k != "CLAUDECODE"}, **env}
        if configured is not None:
            paths = [_resolve_configured_cli(configured, full_env, None)]
        else:
            paths = [shutil.which("claude"), *(str(p) for p in _fallback_locations()), str(_bundled_cli())]
        found = [(version, path) for path in dict.fromkeys(paths) if path and (version := self._version(path, full_env))]
        if not found:
            return None
        # The first of equal ones: it is the one a person's own commands start.
        version, path = max(found, key=lambda entry: entry[0])
        return path, version

    def _version(self, path: str, env: Mapping[str, str]) -> Optional[tuple[int, ...]]:
        try:
            real_path = os.path.realpath(path)
            key = (real_path, os.stat(real_path).st_mtime_ns)
            if key not in self._versions:
                version = _read_version(path, env, None)
                if version is None or version < MIN_ACCOUNTS_VERSION:
                    # Not remembered, for the reasons ThoughtSummarySupport gives.
                    return version
                self._versions[key] = version
            return self._versions[key]
        except (OSError, subprocess.SubprocessError):
            return None


class ThoughtSummarySupport:
    """Answers whether the `claude` a session will run can be asked for thought summaries. Blocking: call it from a
    thread. Never raises; anything that keeps the version from being read counts as "no"."""

    def __init__(self) -> None:
        # Keyed by the real file and its modification time. `claude` is usually a link that `claude update` moves to
        # a new file, so the link's own path would keep answering for the old version.
        self._versions: dict[tuple[str, int], tuple[int, ...]] = {}

    def __call__(self, cli_path: Optional[str], session_env: Mapping[str, str], cwd: Optional[str]) -> bool:
        try:
            version = self._version(cli_path, session_env, cwd)
        except Exception as exc:
            logger.info("could not read the version of claude (%s)", type(exc).__name__)
            return False
        return version is not None and version >= MIN_THOUGHT_SUMMARY_VERSION

    def _version(
        self, cli_path: Optional[str], session_env: Mapping[str, str], cwd: Optional[str]
    ) -> Optional[tuple[int, ...]]:
        # The SDK drops CLAUDECODE as well, so the CLI does not take itself for one nested in another session.
        env = {**{k: v for k, v in os.environ.items() if k != "CLAUDECODE"}, **session_env}
        if cli_path is not None:
            cli = _resolve_configured_cli(cli_path, env, cwd)
        elif _bundled_cli().is_file():
            return MIN_THOUGHT_SUMMARY_VERSION
        else:
            cli = _find_installed_cli()
        if cli is None:
            return None
        real_path = os.path.realpath(cli)
        key = (real_path, os.stat(real_path).st_mtime_ns)
        if key not in self._versions:
            version = _read_version(cli, env, cwd)
            if version is None or version < MIN_THOUGHT_SUMMARY_VERSION:
                # Not remembered. A machine too busy to answer once, or a wrapper script that stays the same file while
                # the `claude` behind it is updated, would go without summaries until a restart.
                return version
            self._versions[key] = version
        return self._versions[key]


# Enough for the sentence that matters, which comes last. A CLI can write pages of warnings before it.
MAX_SAID_CHARS = 600


class SessionStartError(Exception):
    """The CLI ended instead of starting a session, and wrote why. The SDK reports only that it ended.

    `said` is for the person's phone and not part of the exception's text: that ends up in the log, and the reason can
    name an address."""

    def __init__(self, said: str) -> None:
        super().__init__("claude ended instead of starting the session, and said why")
        self.said = said


def reason_of(lines: Iterable[str]) -> str:
    """What the CLI wrote before it ended, as one text."""
    text = " ".join(" ".join(lines).split())
    return text if len(text) <= MAX_SAID_CHARS else "…" + text[-(MAX_SAID_CHARS - 1):]


def exited_before_answering(exc: BaseException) -> bool:
    """Whether a failed connect means the CLI process ran and exited, as it does on an option it does not know. Which
    error comes depends on whether the SDK was reading from the process or still writing to it when it went."""
    if isinstance(exc, ProcessError):
        return True
    return isinstance(exc, CLIConnectionError) and str(exc).startswith(_WRITE_TO_EXITED_PROCESS)
