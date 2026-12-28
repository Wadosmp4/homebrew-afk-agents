"""What a running Claude Code or Codex was started with that a copy of its chat would not have: options and variables that
forbid or allow something, load settings or tools, or lead to another account, and a sandbox around it.

No transcript says so, and nobody can tell once the program is gone. A copy that did not know could do unasked what the old
chat was not allowed to do. So only what is named here counts as harmless, and any other option is one that a copy would lack.
"""
from __future__ import annotations

import ctypes
import json
import logging
import os
import re
import sys
from collections.abc import Collection, Mapping, Sequence
from typing import Optional

from .agent_accounts import CODEX

logger = logging.getLogger(__name__)

# Nothing that a copy would lack.
PLAIN = "plain"
OWN = "own"
# It could not be read.
UNKNOWN = "unknown"

_ANY = None
# Each with the values it is harmless with.
_CLAUDE_OPTIONS: Mapping[str, Optional[Collection[str]]] = {
    # Which chat, on which model. The mode is read from the transcript, and a copy asks in any case.
    "--resume": _ANY, "-r": _ANY, "--continue": _ANY, "-c": _ANY, "--fork-session": _ANY, "--session-id": _ANY,
    "--model": _ANY, "--fallback-model": _ANY, "--effort": _ANY, "--max-thinking-tokens": _ANY, "--thinking": _ANY,
    "--thinking-display": _ANY, "--permission-mode": _ANY, "--dangerously-skip-permissions": _ANY,
    "--allow-dangerously-skip-permissions": _ANY,
    # How it talks to the person, or to the program it runs in.
    "--verbose": _ANY, "--debug": _ANY, "-d": _ANY, "--debug-file": _ANY, "--debug-to-stderr": _ANY, "--name": _ANY, "-n": _ANY,
    "--ide": _ANY, "--no-chrome": _ANY, "--input-format": _ANY, "--output-format": _ANY, "--include-partial-messages": _ANY,
    "--include-hook-events": _ANY, "--replay-user-messages": _ANY, "--enable-auth-status": _ANY,
    # What VS Code passes to every chat: it shows the questions itself, and leaves no settings out.
    "--permission-prompt-tool": {"stdio"}, "--tools": {"default"},
    # The options themselves are read from this variable.
    "--args-from-env": _ANY,
}
_ALL_SETTINGS = frozenset({"user", "project", "local"})
_ARGS_VARIABLE = "CLAUDE_CODE_ARGS_FROM_ENV"

_CODEX_OPTIONS: Mapping[str, Optional[Collection[str]]] = {
    "--model": _ANY, "-m": _ANY, "--cd": _ANY, "-C": _ANY, "--last": _ANY, "--all": _ANY, "--no-alt-screen": _ANY,
    # What they choose stands in the transcript.
    "--sandbox": _ANY, "-s": _ANY, "--ask-for-approval": _ANY, "-a": _ANY, "--full-auto": _ANY,
    "--dangerously-bypass-approvals-and-sandbox": _ANY, "--yolo": _ANY,
}

# Of the variables only those that are the program's own say anything about it.
_ITS_VARIABLES = {False: re.compile(r"CLAUDE|ANTHROPIC_"), True: re.compile(r"CODEX_|OPENAI_")}
_HARMLESS_VARIABLES = frozenset(
    {
        _ARGS_VARIABLE,
        # Who started it, and what that program wants to be told.
        "CLAUDECODE", "CLAUDE_CODE_ENTRYPOINT", "CLAUDE_AGENT_SDK_VERSION", "CLAUDE_CODE_SSE_PORT", "CLAUDE_CODE_SESSION_ID",
        "CLAUDE_PID", "CLAUDE_CODE_EMIT_STARTUP_TIMING", "CLAUDE_CODE_EMIT_USER_PROMPT_SUBMIT_HOOK_EVENTS",
        "CLAUDE_CODE_ENABLE_SDK_FILE_CHECKPOINTING", "CLAUDE_CODE_ENABLE_TASKS", "CLAUDE_CODE_DESKTOP_RESULT_FIRST",
        "CLAUDE_CODE_HOST_GUARDS_SETUP_TERMINAL", "CLAUDE_CODE_HOST_HONORS_DEFAULT_TO_NO_IN_CHROME",
        "CLAUDE_CODE_HOST_HONORS_DEFAULT_TO_NO_IN_DIFF", "CLAUDE_CODE_HOST_READS_NO_BASH_EDIT_DIFF",
        "CLAUDE_CODE_HOST_SHOWS_CONNECTION_NOTICE", "CLAUDE_CODE_HOST_STARTED_AHEAD", "CLAUDE_CODE_QUESTION_PREVIEW_FORMAT",
        "CLAUDE_CODE_SDK_READS_SESSION_STATE", "CLAUDE_CODE_SDK_READS_STARTUP_MARKS", "CLAUDE_CODE_STARTUP_FAILURE_RESULTS",
        "ANTHROPIC_MODEL", "CODEX_MANAGED_BY_NPM", "CODEX_MANAGED_BY_BUN",
    }
)
# These name a folder that is harmless when it is one the program uses anyway.
_FOLDERS = frozenset({"CLAUDE_CONFIG_DIR", "CODEX_HOME"})


def of_program(pid: int, agent: str, folders: Collection[str]) -> str:
    """PLAIN, OWN or UNKNOWN for the program with this number, which has to be the one that is meant. `folders` are the
    configuration folders that are known here. Of the variables only the names are looked at, but for a folder, and nothing
    is kept: their values can be keys. Blocking."""
    try:
        started = _started_with(pid)
        if started is None:
            return UNKNOWN
        args, env = started
        if _is_apart(pid) or _own_variables(env, agent, folders):
            return OWN
        return OWN if _own_options(args[1:], env, agent) else PLAIN
    except (OSError, ValueError, TypeError):
        return UNKNOWN


def _own_options(args: Sequence[str], env: Mapping[str, str], agent: str) -> bool:
    if agent != CODEX and "--args-from-env" in args:
        more = json.loads(env[_ARGS_VARIABLE]) if _ARGS_VARIABLE in env else None
        if not isinstance(more, list):
            return True
        args = [*args, *map(str, more)]
    known = _CODEX_OPTIONS if agent == CODEX else _CLAUDE_OPTIONS
    for place, arg in enumerate(args):
        if not arg.startswith("-") or arg == "-":
            continue
        name, equals, value = arg.partition("=")
        if not equals:
            value = args[place + 1] if place + 1 < len(args) else ""
        if name == "--setting-sources" and agent != CODEX:
            if {source.strip() for source in value.split(",")} != _ALL_SETTINGS:
                return True
        elif name not in known or (known[name] is not None and value not in known[name]):
            return True
    return False


def _own_variables(env: Mapping[str, str], agent: str, folders: Collection[str]) -> bool:
    its = _ITS_VARIABLES[agent == CODEX]
    for name, value in env.items():
        # What this companion has as well, a copy gets too.
        if not its.match(name) or name in _HARMLESS_VARIABLES or os.environ.get(name) == value:
            continue
        if name in _FOLDERS and os.path.realpath(value) in {os.path.realpath(folder) for folder in folders}:
            continue
        return True
    return False


# -- reading it --------------------------------------------------------------------------------------------------------------------


def _started_with(pid: int) -> Optional[tuple[list[str], dict[str, str]]]:
    """(arguments, variables) as they were at the start. None when they cannot be read, as for a program of somebody else."""
    if sys.platform == "darwin":
        return _started_with_on_a_mac(pid)
    with open(f"/proc/{pid}/cmdline", "rb") as f:
        args = f.read().split(b"\0")[:-1]
    with open(f"/proc/{pid}/environ", "rb") as f:
        env = f.read().split(b"\0")
    return (_texts(args), _variables(env)) if args else None


_CTL_KERN, _KERN_PROCARGS2 = 1, 49


def _started_with_on_a_mac(pid: int) -> Optional[tuple[list[str], dict[str, str]]]:
    """`ps` would run the arguments together, and an option can hold spaces."""
    libc = ctypes.CDLL(None, use_errno=True)
    what, size = (ctypes.c_int * 3)(_CTL_KERN, _KERN_PROCARGS2, pid), ctypes.c_size_t(0)
    if libc.sysctl(what, 3, None, ctypes.byref(size), None, 0) != 0 or size.value <= 4:
        return None
    buffer = ctypes.create_string_buffer(size.value)
    if libc.sysctl(what, 3, buffer, ctypes.byref(size), None, 0) != 0:
        return None
    raw = buffer.raw[: size.value]
    count = int.from_bytes(raw[:4], sys.byteorder)
    # The program's path comes first, filled up with zeros.
    _path, _, rest = raw[4:].partition(b"\0")
    parts = rest.lstrip(b"\0").split(b"\0")
    return (_texts(parts[:count]), _variables(parts[count:])) if 0 < count <= len(parts) else None


def _texts(parts: Sequence[bytes]) -> list[str]:
    return [part.decode("utf-8", "replace") for part in parts]


def _variables(parts: Sequence[bytes]) -> dict[str, str]:
    return dict(part.split("=", 1) for part in _texts(parts) if "=" in part)


def _is_apart(pid: int) -> bool:
    """Whether the program runs in a sandbox or a container, as far as that shows. Its children are in there with it."""
    if sys.platform == "darwin":
        check = getattr(ctypes.CDLL(None), "sandbox_check", None)
        return check is not None and check(pid, None, 0) != 0
    return any(
        os.readlink(f"/proc/{pid}/ns/{kind}") != os.readlink(f"/proc/self/ns/{kind}") for kind in ("mnt", "pid", "user", "net")
    )
