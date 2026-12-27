"""Keeps an agent away from the companion's own credentials, as far as its tools allow.

Best effort: an agent with unrestricted shell access runs as the same user and can work around any of this."""
from __future__ import annotations

import fnmatch
import os
import re
from typing import Any, Optional

from . import agent_accounts
from .session_registry import DEFAULT_SESSION_REGISTRY_PATH

# The files in the config folder that hold credentials, with their journals and recovery copies. The attachments
# folder beside them stays readable: it is how files sent from the phone reach a session.
_SECRET_FILE_PREFIXES = ("session_registry.db", "config.json")
# In the folder of an added account: the logins of both programs, and the files that hold them beside other things or
# hold the keys of the person's tools. Any session could otherwise read the login of an account it does not run on.
_ACCOUNT_SECRETS = (".credentials.json", "auth.json", ".claude.json", "afk-tools-*.json")
# The logins the two programs keep in their usual folders, for a session on another account.
_USUAL_SECRETS = ("~/.claude/.credentials.json", "~/.codex/auth.json")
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
    # The same for the accounts: by name, by wildcard, and by naming the folder itself, as `cd` or a search does. A skill
    # deeper in the folder can be run as anywhere else.
    re.compile(r"afk-agents/accounts/[^\s/]*/[^\s/]*(\.credentials|auth\.json|\.claude\.json|afk-tools-|[*?\[{])"),
    re.compile(r"afk-agents/accounts/[^\s/]*[*?\[{]"),
    re.compile(r"afk-agents/accounts(/[^\s/]*)?/?[\"']?\s*($|[;&|)])"),
    re.compile(r"\.afk-agents/?[\"']?\s*($|[;&|)])"),
    # By the variable that each session of an added account has set.
    re.compile(r"(CLAUDE_CONFIG_DIR|CODEX_HOME)\S*/\S*(\.credentials|auth\.json|\.claude\.json|afk-tools-|[*?\[{])"),
    re.compile(r"\.claude/[^\s/]*\.credentials|\.codex/auth\.json"),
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
    # By pattern, so that an account added while this session runs is covered as well.
    accounts = agent_accounts.DEFAULT_ACCOUNTS_DIR
    rules += [f"{tool}(/{accounts}/*/{name})" for tool in ("Read", "Edit") for name in _ACCOUNT_SECRETS]
    rules += [f"Bash(*afk-agents/accounts/*{name.partition('*')[0]}*)" for name in _ACCOUNT_SECRETS]
    for path in _USUAL_SECRETS:
        rules += [f"{tool}(/{os.path.expanduser(path)})" for tool in ("Read", "Edit")]
        rules += [f"Bash(*{path.removeprefix('~/')}*)"]
    rules += [f"Bash(*CLAUDE_CONFIG_DIR*{name.partition('*')[0]}*)" for name in _ACCOUNT_SECRETS]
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
    if _holds_an_accounts_secret(resolved, tool_name):
        return True
    if resolved in {os.path.realpath(os.path.expanduser(secret)) for secret in _USUAL_SECRETS}:
        return True
    if resolved == config_dir:
        # A search of the folder reads every file in it.
        return tool_name != "Read"
    return os.path.dirname(resolved) == config_dir and os.path.basename(resolved).startswith(_SECRET_FILE_PREFIXES)


def _holds_an_accounts_secret(path: str, tool_name: str) -> bool:
    accounts = os.path.realpath(agent_accounts.DEFAULT_ACCOUNTS_DIR)
    if tool_name != "Read" and (path in (accounts, os.path.dirname(accounts)) or os.path.dirname(path) == accounts):
        return True  # a search of an account's folder, or of all of them, reads these too
    folder, name = os.path.split(path)
    return os.path.dirname(folder) == accounts and any(fnmatch.fnmatch(name, secret) for secret in _ACCOUNT_SECRETS)
