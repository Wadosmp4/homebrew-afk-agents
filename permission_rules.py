"""The "Always allow in this project" rules for the agents' permission requests, kept on this computer.

A rule names a project and either an exact `Bash` command or a whole edit tool (`Edit`, `Write`, `MultiEdit`, and
`ApplyPatch`, by which Codex changes files). It is
built only from the companion's own record of a pending request and the session's own folder, never from command or
path text the phone sends, so the phone can say "remember this" but can't name what gets remembered.

A command is allowed in the folder it was allowed in, not in the rest of the project: `./deploy.sh` or `make` is another
program in another folder. Rules from before that was kept go on applying in the whole project, for Claude only: Codex
says where each command runs, and there it can be anywhere.

The never-allow list always wins: a call that `auto_approve.is_denylisted` flags is not eligible, so no rule can
approve it, even one stored before the list grew. Edits stay limited to files inside the project for the same
reason. Rules live in their own table in the companion's existing SQLite file (session_registry.py's path).
"""
from __future__ import annotations

import contextlib
import logging
import os
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Optional

from . import private_files
from .auto_approve import is_denylisted
from .session_registry import DEFAULT_SESSION_REGISTRY_PATH, ensure_table_columns

logger = logging.getLogger(__name__)

EXACT_COMMAND_TOOLS = frozenset({"Bash"})
WHOLE_TOOL_TOOLS = frozenset({"Edit", "Write", "MultiEdit", "ApplyPatch"})
MAX_COMMAND_CHARS = 4000
# What Codex may ask for beside a command. A rule names only the command, so it would allow this unseen.
_MORE_THAN_THE_COMMAND = frozenset({"shell", "network", "extra_permissions"})


@dataclass(frozen=True)
class Rule:
    project: str
    tool: str
    command: str  # "" for a whole-tool rule
    created_at: str
    # Where a command may run. Empty for a whole-tool rule, and for a command that may run in the whole project.
    folders: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        fields = {"project": self.project, "tool": self.tool, "command": self.command, "created_at": self.created_at}
        return {**fields, "folders": list(self.folders)} if self.folders else fields


def project_for(cwd: Optional[str]) -> Optional[str]:
    """The project a session works in: its folder's git root when there is one, else the folder itself."""
    if not cwd:
        return None
    try:
        folder = os.path.realpath(cwd)
    except OSError:
        return None
    current = folder
    while True:
        if os.path.exists(os.path.join(current, ".git")):
            return current
        parent = os.path.dirname(current)
        if parent == current:
            return folder
        current = parent


def rule_key(tool: Optional[str], tool_input: Any) -> Optional[tuple[str, str]]:
    """(tool, command) for a call a rule could cover, ignoring the never-allow list."""
    if tool in WHOLE_TOOL_TOOLS:
        return (tool, "")
    if tool in EXACT_COMMAND_TOOLS and isinstance(tool_input, dict):
        command = tool_input.get("command")
        if not _MORE_THAN_THE_COMMAND.isdisjoint(tool_input):
            return None
        if isinstance(command, str) and command.strip() and len(command) <= MAX_COMMAND_CHARS:
            return (tool, command)
    return None


def is_rule_eligible(tool: Optional[str], tool_input: Any, cwd: Optional[str]) -> bool:
    """Whether the phone may offer "Always allow" for this call, and whether a stored rule may approve it."""
    if not tool or project_for(cwd) is None:
        return False
    if rule_key(tool, tool_input) is None:
        return False
    # Codex says where a command runs. The same one in another place does something else.
    folder = tool_input.get("folder") if isinstance(tool_input, dict) else None
    if folder is not None:
        if not isinstance(folder, str) or not os.path.isabs(folder) or project_for(folder) != project_for(cwd):
            return False
    return not is_denylisted(tool, tool_input if isinstance(tool_input, dict) else None, cwd)


def _connect(path: str) -> sqlite3.Connection:
    conn = private_files.connect(path)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS permission_rules (
            project TEXT NOT NULL,
            tool TEXT NOT NULL,
            command TEXT NOT NULL,
            created_at TEXT NOT NULL,
            PRIMARY KEY (project, tool, command)
        )
        """
    )
    # 0 for a rule that has its folders in the other table. Empty in one from before there was that table.
    ensure_table_columns(conn, "permission_rules", {"anywhere": "INTEGER"})
    conn.execute(
        "CREATE TABLE IF NOT EXISTS permission_rule_folders "
        "(project TEXT NOT NULL, tool TEXT NOT NULL, command TEXT NOT NULL, folder TEXT NOT NULL, "
        "PRIMARY KEY (project, tool, command, folder))"
    )
    return conn


def _folder_of(tool_input: Any, cwd: Optional[str]) -> str:
    """Where a command runs: Codex says so, and Claude's runs where the session does."""
    said = tool_input.get("folder") if isinstance(tool_input, dict) else None
    return os.path.realpath(said or cwd or "/")


def _path(path: Optional[str]) -> str:
    return path if path is not None else DEFAULT_SESSION_REGISTRY_PATH


def matches(tool: Optional[str], tool_input: Any, cwd: Optional[str], path: Optional[str] = None) -> bool:
    """True when a stored rule approves this call in this session's project."""
    if not is_rule_eligible(tool, tool_input, cwd):
        return False
    path = _path(path)
    if not os.path.exists(path):
        return False
    tool_name, command = rule_key(tool, tool_input)  # type: ignore[misc]
    try:
        with contextlib.closing(_connect(path)) as conn:
            rule = (project_for(cwd), tool_name, command)
            row = conn.execute(
                "SELECT anywhere FROM permission_rules WHERE project = ? AND tool = ? AND command = ?", rule
            ).fetchone()
            if row is None or tool_name in WHOLE_TOOL_TOOLS:
                return row is not None
            if row[0] is None and "folder" not in tool_input:
                return True
            row = conn.execute(
                "SELECT 1 FROM permission_rule_folders WHERE project = ? AND tool = ? AND command = ? AND folder = ?",
                (*rule, _folder_of(tool_input, cwd)),
            ).fetchone()
    except (sqlite3.Error, OSError):
        # An unreadable rules file must not fail the tool call: the request falls back to asking the phone.
        logger.warning("could not read permission rules; asking instead", exc_info=True)
        return False
    return row is not None


def remember(tool: Optional[str], tool_input: Any, cwd: Optional[str], path: Optional[str] = None) -> Optional[Rule]:
    """Stores the rule that would approve this call from now on. None when the call isn't eligible."""
    if not is_rule_eligible(tool, tool_input, cwd):
        return None
    tool_name, command = rule_key(tool, tool_input)  # type: ignore[misc]
    folders = () if tool_name in WHOLE_TOOL_TOOLS else (_folder_of(tool_input, cwd),)
    rule = Rule(project_for(cwd), tool_name, command, datetime.now(timezone.utc).isoformat(), folders)  # type: ignore[arg-type]
    with contextlib.closing(_connect(_path(path))) as conn, conn:
        conn.execute(
            "INSERT OR IGNORE INTO permission_rules (project, tool, command, created_at, anywhere) VALUES (?, ?, ?, ?, 0)",
            (rule.project, rule.tool, rule.command, rule.created_at),
        )
        conn.executemany(
            "INSERT OR IGNORE INTO permission_rule_folders VALUES (?, ?, ?, ?)",
            [(rule.project, rule.tool, rule.command, folder) for folder in folders],
        )
    return rule


def list_rules(path: Optional[str] = None) -> list[Rule]:
    path = _path(path)
    if not os.path.exists(path):
        return []
    with contextlib.closing(_connect(path)) as conn:
        rows = conn.execute(
            "SELECT project, tool, command, created_at, anywhere FROM permission_rules ORDER BY project, tool, command"
        ).fetchall()
        folders: dict[tuple[str, str, str], list[str]] = {}
        for *rule, folder in conn.execute("SELECT * FROM permission_rule_folders ORDER BY folder"):
            folders.setdefault(tuple(rule), []).append(folder)  # type: ignore[arg-type]
    return [
        Rule(*row, () if anywhere is None else tuple(folders.get(tuple(row[:3]), ())))  # type: ignore[arg-type]
        for *row, anywhere in rows
    ]


def remove_rule(project: str, tool: str, command: str, path: Optional[str] = None) -> bool:
    path = _path(path)
    if not os.path.exists(path):
        return False
    with contextlib.closing(_connect(path)) as conn, conn:
        for table in ("permission_rule_folders", "permission_rules"):
            cur = conn.execute(
                f"DELETE FROM {table} WHERE project = ? AND tool = ? AND command = ?", (project, tool, command)
            )
    return cur.rowcount > 0
