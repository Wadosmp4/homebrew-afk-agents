"""Keeps an agent away from the companion's own credentials, as far as its tools allow.

Best effort: an agent with unrestricted shell access runs as the same user and can work around any of this."""
from __future__ import annotations

import os
import re
from typing import Any, Optional

from .session_registry import DEFAULT_SESSION_REGISTRY_PATH

# The files in the config folder that hold credentials, with their journals and recovery copies. The attachments
# folder beside them stays readable: it is how files sent from the phone reach a session.
_SECRET_FILE_PREFIXES = ("session_registry.db", "config.json")
_KEYCHAIN_SUBCOMMANDS = (
    "find-generic-password", "find-internet-password", "delete-generic-password", "dump-keychain", "export"
)

_COMMAND_PATTERNS = [
    re.compile(r"\bsecurity\s+(" + "|".join(_KEYCHAIN_SUBCOMMANDS) + r")\b"),
    # Interactive mode takes the subcommand on standard input, where the pattern above cannot see it.
    re.compile(r"\bsecurity\s+-i\b"),
    re.compile(r"\bprintenv\b"),
    # `env` on its own lists the environment; `env NAME=value command` only runs a command.
    re.compile(r"(^|[;&|(]\s*)env\s*($|[;&|>)])"),
    re.compile(r"\.config/afk-agents/(" + "|".join(re.escape(p) for p in _SECRET_FILE_PREFIXES) + ")"),
    # Entering the folder, or naming its files by wildcard, reaches them without spelling a name.
    re.compile(r"\bcd\s+\S*\.config/afk-agents/?[\"']?\s*($|[;&|)])"),
    re.compile(r"\.config/afk-agents/[^\s/]*[*?\[{]"),
]


def deny_rules(config_path: str = DEFAULT_SESSION_REGISTRY_PATH) -> list[str]:
    """Claude permission rules for a session the companion starts. They are passed to that session only, so the
    user's own Claude settings are not touched."""
    config_dir = os.path.dirname(os.path.abspath(config_path))
    names = sorted({os.path.basename(config_path), *_SECRET_FILE_PREFIXES})
    # An absolute path takes a second leading slash in a rule.
    files = [f"/{config_dir}/{name}*" for name in names]
    rules = [f"{tool}({path})" for tool in ("Read", "Edit") for path in files]
    rules += [f"Bash(security {sub}:*)" for sub in _KEYCHAIN_SUBCOMMANDS]
    rules += ["Bash(security -i:*)", "Bash(printenv:*)", "Bash(env)"]
    rules += [f"Bash(*{os.path.basename(config_dir)}/{name}*)" for name in names]
    # The folder with its parent, so that a checkout that happens to share the folder's name is left alone.
    folder = "/".join(config_dir.split(os.sep)[-2:])
    rules += [f"Bash(cd *{folder})", f"Bash(cd *{folder}/)"]
    rules += [f"Bash(*{folder}/{first}*)" for first in sorted({name[0] for name in names})]
    return rules


def touches_secrets(tool_name: str, tool_input: Optional[dict[str, Any]], cwd: Optional[str] = None) -> bool:
    """True for a call that must never be approved without the user seeing it."""
    if not isinstance(tool_input, dict):
        return False
    if tool_name == "Bash":
        command = tool_input.get("command")
        return isinstance(command, str) and any(p.search(command) for p in _COMMAND_PATTERNS)
    if tool_name not in ("Read", "Grep", "Glob"):
        return False
    path = tool_input.get("file_path") if tool_name == "Read" else tool_input.get("path")
    if not isinstance(path, str) or not path:
        return False
    path = os.path.expanduser(path)
    config_dir = os.path.realpath(os.path.dirname(DEFAULT_SESSION_REGISTRY_PATH))
    resolved = os.path.realpath(path if os.path.isabs(path) else os.path.join(cwd or os.getcwd(), path))
    if resolved == config_dir:
        # A search of the folder reads every file in it.
        return tool_name != "Read"
    return os.path.dirname(resolved) == config_dir and os.path.basename(resolved).startswith(_SECRET_FILE_PREFIXES)
