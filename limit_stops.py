"""What the transcript of a chat from another program on this computer says about a usage limit that has stopped it: when
the limit resets, how the chat asked before it acted, and whether that program goes on with it by itself.

Neither Claude Code nor Codex documents any of this. It was checked against files of Claude Code 2.1.234 to 2.1.358 and of
Codex 0.147. A transcript that says it in another way counts as not stopped, and a statement about going on that is not
known counts as one that does: nothing may start on a guess.
"""
from __future__ import annotations

import json
import mmap
import os
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from .adapters.codex_approvals import READ_ONLY, WORKSPACE_WRITE
from .history import latest_entries, parse_time
from .stops import StopLimit

CLAUDE_TERMINAL = "cli"
CLAUDE_VSCODE = "claude-vscode"
CLAUDE_DESKTOP = "claude-desktop"
CODEX_TERMINAL = "codex"

# What the program has said since about going on by itself.
SILENT = "silent"
# It will, or this version says something that is not known here.
GOES_ON = "goes_on"
# It was going to and has given that up.
GAVE_UP = "gave_up"
# The person has cancelled it, or has left the program while it waited.
CANCELLED = "cancelled"

# The names a Codex in a terminal gives itself.
_CODEX_TERMINALS = frozenset({"codex-tui", "codex_cli_rs"})

# The refusal is among the last lines. What the turn began with can be megabytes before it.
_LAST_BYTES = 256 * 1024
_TURN_BYTES = 8 * 1024 * 1024
_FIRST_LINE_BYTES = 1024 * 1024
# A first message can hold pictures.
_FIRST_LINES = 200
_MESSAGE_BYTES = 64 * 1024 * 1024

_LOCAL_COMMAND = ("<local-command", "<command-", "<bash-")

# What says where a turn of Codex stands.
_CODEX_TURN_EVENTS = frozenset({"task_started", "task_complete", "turn_aborted", "user_message", "turn_context"})
_CODEX_WINDOWS = {300: "five_hour", 10080: "seven_day"}


@dataclass(frozen=True)
class LimitStop:
    # Names this refusal and no other one of the chat.
    mark: str
    # Seconds since 1970.
    at: float
    limits: tuple[StopLimit, ...]
    program: str
    said: str
    # When it said so. One that has opened the chat since then is not meant by it.
    said_at: Optional[float] = None
    # How many lines the program has written since that it writes when it ends.
    closing_lines: int = 0
    # What a copy begins with. A stricter choice made after the last turn is written down only when the program is left with
    # /exit, so the mode the turn ran in is not passed on: a copy asks, and stays in plan mode when the chat was in it.
    permission_mode: str = "default"
    model: Optional[str] = None
    # What Codex calls the conversation.
    thread_id: Optional[str] = None

    @property
    def resets_at(self) -> float:
        return max(limit.resets_at for limit in self.limits if limit.resets_at is not None)


def read(path: Path, agent: str) -> Optional[LimitStop]:
    """The limit this chat stands still at. None when it does not: it was not stopped by one, or somebody has gone on with
    it since. Raises OSError when the file cannot be read, which says neither. Blocking."""
    with open(path, "rb"):
        pass  # `latest_entries` takes one that cannot be read for an empty one
    try:
        return _codex(path) if agent == "codex" else _claude(path)
    except (AttributeError, KeyError, TypeError, ValueError):
        return None  # in a shape that is not known here


# -- Claude Code -----------------------------------------------------------------------------------------------------------


def _claude(path: Path) -> Optional[LimitStop]:
    said, said_at, closing_lines = SILENT, None, 0
    for entry in latest_entries(path, _LAST_BYTES):
        kind = entry.get("type")
        if entry.get("isSidechain"):
            continue
        if kind == "cost-state":
            closing_lines += 1
        elif kind == "system" and entry.get("subtype") == "informational":
            if said == SILENT:
                said, said_at = _said(entry.get("content")), _time_of(entry)
        elif kind == "user":
            output = _of_a_command(entry)
            if output is None:
                return None
            # Its menu for this can set the program to go on as well.
            if said == SILENT and "continue automatically" in output:
                said, said_at = GOES_ON, _time_of(entry)
        elif kind == "assistant":
            return _refusal(path, entry, said, said_at, closing_lines)
    return None


def _time_of(entry: Mapping[str, Any]) -> Optional[float]:
    written = entry.get("timestamp")
    return parse_time(written).timestamp() if isinstance(written, str) else None


def _refusal(
    path: Path, entry: Mapping[str, Any], said: str, said_at: Optional[float], closing_lines: int
) -> Optional[LimitStop]:
    quota = entry.get("quotaLimits")
    if entry.get("isApiErrorMessage") is not True or entry.get("error") != "rate_limit" or not isinstance(quota, Mapping):
        return None
    # A script that was started from a chat goes by the name of that chat's program.
    if entry.get("entrypoint") not in (CLAUDE_TERMINAL, CLAUDE_VSCODE) or entry.get("entrypointInherited") is True:
        return None
    resets_at = _moment(quota.get("resetsAt"))
    if quota.get("status") != "rejected" or resets_at is None:
        return None
    mode, model = _mode_and_model(path)
    return LimitStop(
        mark=str(entry["uuid"]),
        at=parse_time(entry["timestamp"]).timestamp(),
        limits=(StopLimit(str(quota.get("rateLimitType") or "usage"), resets_at),),
        program=entry["entrypoint"],
        said=said,
        said_at=said_at,
        closing_lines=closing_lines,
        permission_mode="plan" if mode == "plan" else "default",
        model=model,
    )


def _said(text: Any) -> str:
    if not isinstance(text, str):
        return SILENT
    if text.startswith("Automatic continue cancelled"):
        return CANCELLED
    if text.startswith(("Automatic continue stopped", "Usage limit has reset")):
        return GAVE_UP
    lowered = text.lower()
    return GOES_ON if "usage limit" in lowered or "automatic" in lowered else SILENT


def _of_a_command(entry: Mapping[str, Any]) -> Optional[str]:
    """What stands in a line that a command of the program itself has left, like /model. None for any other: somebody has
    written to Claude, or the program has done so to go on."""
    content = (entry.get("message") or {}).get("content")
    return content if isinstance(content, str) and content.lstrip().startswith(_LOCAL_COMMAND) else None


def _mode_and_model(path: Path) -> tuple[Optional[str], Optional[str]]:
    """The last of each that the transcript names."""
    mode = model = None
    for entry in latest_entries(path, _TURN_BYTES):
        if entry.get("isSidechain"):
            continue
        if mode is None and isinstance(entry.get("permissionMode"), str):
            mode = entry["permissionMode"]
        named = (entry.get("message") or {}).get("model") if entry.get("type") == "assistant" else None
        if model is None and isinstance(named, str) and not named.startswith("<"):
            model = named
        if mode is not None and model is not None:
            break
    return mode, model


def first_message_of(path: Path) -> Optional[str]:
    """The id of the first message that stands in this transcript. A fork takes the messages over with their ids. None when
    there is none near its beginning. Raises OSError. Blocking."""
    with open(path, "rb") as f:
        for _ in range(_FIRST_LINES):
            line = f.readline(_MESSAGE_BYTES)
            if not line:
                return None
            try:
                entry = json.loads(line)
            except ValueError:
                continue
            if isinstance(entry, dict) and entry.get("type") == "user" and isinstance(entry.get("uuid"), str):
                return entry["uuid"]
    return None


def says(path: Path, words: str) -> bool:
    """Whether this stands anywhere in the file, which can run to hundreds of MB. Raises OSError. Blocking."""
    with open(path, "rb") as f:
        if os.fstat(f.fileno()).st_size == 0:
            return False
        with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as held:
            return held.find(words.encode()) >= 0


# -- Codex -----------------------------------------------------------------------------------------------------------------


def codex_thread(path: Path) -> Optional[tuple[str, Optional[str]]]:
    """(what Codex calls the conversation, its folder) for a chat of a terminal. None for one of another program.
    Blocking."""
    with open(path, "rb") as f:
        line = f.readline(_FIRST_LINE_BYTES)
    try:
        about = json.loads(line)["payload"]
        if about.get("originator") not in _CODEX_TERMINALS or about.get("source") != "cli":
            return None
        cwd = about.get("cwd")
        return str(about["id"]), cwd if isinstance(cwd, str) and cwd else None
    except (ValueError, KeyError, TypeError, AttributeError):
        return None


def codex_sandbox(path: Path) -> str:
    """What a copy of this chat may do unasked at most when the person starts it, by its last turn. Raises OSError. Blocking."""
    with open(path, "rb"):
        pass
    for kind, entry in _codex_events(path, _TURN_BYTES):
        if kind == "turn_context":
            return _sandbox(entry["payload"])
    return READ_ONLY


def codex_forked_from(path: Path) -> Optional[tuple[str, str, Optional[float]]]:
    """(the conversation this one was forked from, its own id, when). None for one that begins by itself. Raises OSError."""
    with open(path, "rb") as f:
        line = f.readline(_FIRST_LINE_BYTES)
    try:
        about = json.loads(line)["payload"]
        return (str(about["forked_from_id"]), str(about["id"]), _time_of(about)) if about.get("forked_from_id") else None
    except (ValueError, KeyError, TypeError, AttributeError):
        return None


def codex_is_in_a_turn(path: Path) -> bool:
    """Whether the last turn in this transcript has begun and not ended. A terminal that was closed in the middle of one
    leaves it like that. Blocking."""
    for kind, _ in _codex_events(path, _LAST_BYTES):
        if kind in ("task_complete", "turn_aborted"):
            return False
        if kind == "task_started":
            return True
    return False


def _codex(path: Path) -> Optional[LimitStop]:
    # Most chats do not stand still, and then the last lines are enough to know it.
    last = next((kind for kind, _ in _codex_events(path, _LAST_BYTES) if kind in _CODEX_TURN_EVENTS), None)
    if last != "task_complete":
        return None
    end: Optional[Mapping[str, Any]] = None
    limits: tuple[StopLimit, ...] = ()
    for kind, entry in _codex_events(path, _TURN_BYTES):
        payload = entry["payload"]
        if end is None:
            if kind == "task_complete":
                if (payload.get("error") or {}).get("codex_error_info") != "usage_limit_exceeded":
                    return None
                end = entry
            elif kind in _CODEX_TURN_EVENTS:
                return None
        elif kind == "token_count" and not limits:
            limits = _reached(payload.get("rate_limits") or {})
        elif kind == "turn_context":
            thread = codex_thread(path)
            if not limits or thread is None:
                return None
            return LimitStop(
                mark=f"{payload.get('turn_id')} {end['timestamp']}",
                at=parse_time(end["timestamp"]).timestamp(),
                limits=limits,
                program=CODEX_TERMINAL,
                said=SILENT,
                model=payload.get("model") if isinstance(payload.get("model"), str) else None,
                thread_id=thread[0],
            )
    return None


def _codex_events(path: Path, last_bytes: int) -> Iterator[tuple[Optional[str], Mapping[str, Any]]]:
    """(what it is, the line), newest first."""
    for entry in latest_entries(path, last_bytes):
        payload = entry.get("payload")
        if isinstance(payload, Mapping):
            yield ("turn_context" if entry.get("type") == "turn_context" else payload.get("type")), entry


def _reached(rate_limits: Mapping[str, Any]) -> tuple[StopLimit, ...]:
    """The windows that are used up, none when one of them does not say until when."""
    found = []
    for name in ("primary", "secondary"):
        window = rate_limits.get(name)
        if isinstance(window, Mapping) and window.get("used_percent", 0) >= 100:
            resets_at = _moment(window.get("resets_at"))
            if resets_at is None:
                return ()
            found.append(StopLimit(_CODEX_WINDOWS.get(window.get("window_minutes") or 0, "usage"), resets_at))
    return tuple(found)


def _sandbox(turn: Mapping[str, Any]) -> str:
    """The copy asks the person for everything that its sandbox does not allow. A chat that asked before every command may
    therefore change nothing unasked, and one without a sandbox gets one."""
    if turn.get("approval_policy") not in ("on-request", "on-failure", "never"):
        return READ_ONLY
    policy = turn.get("sandbox_policy")
    allowed = policy.get("type") if isinstance(policy, Mapping) else None
    return WORKSPACE_WRITE if allowed in ("workspace-write", "danger-full-access") else READ_ONLY


def _moment(value: Any) -> Optional[float]:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0 else None
