"""The "Always allow in this project" rules for Claude permission requests, kept on this computer.

A rule names a project and either an exact `Bash` command or a whole edit tool (`Edit`, `Write`, `MultiEdit`). It is
built only from the companion's own record of a pending request and the session's own folder, never from command or
path text the phone sends, so the phone can say "remember this" but can't name what gets remembered.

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

from .auto_approve import is_denylisted, is_structured_question
from .session_registry import DEFAULT_SESSION_REGISTRY_PATH

logger = logging.getLogger(__name__)

EXACT_COMMAND_TOOLS = frozenset({"Bash"})
WHOLE_TOOL_TOOLS = frozenset({"Edit", "Write", "MultiEdit"})
MAX_COMMAND_CHARS = 4000


@dataclass(frozen=True)
class Rule:
    project: str
    tool: str
    command: str  # "" for a whole-tool rule
    created_at: str

    def to_dict(self) -> dict[str, str]:
        return {"project": self.project, "tool": self.tool, "command": self.command, "created_at": self.created_at}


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
        if isinstance(command, str) and command.strip() and len(command) <= MAX_COMMAND_CHARS:
            return (tool, command)
    return None


def is_rule_eligible(tool: Optional[str], tool_input: Any, cwd: Optional[str]) -> bool:
    """Whether the phone may offer "Always allow" for this call, and whether a stored rule may approve it."""
    if not tool or project_for(cwd) is None:
        return False
    if is_structured_question(tool_input if isinstance(tool_input, dict) else None):
        return False
    if rule_key(tool, tool_input) is None:
        return False
    return not is_denylisted(tool, tool_input if isinstance(tool_input, dict) else None, cwd)


def _connect(path: str) -> sqlite3.Connection:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    conn = sqlite3.connect(path)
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
    return conn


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
            row = conn.execute(
                "SELECT 1 FROM permission_rules WHERE project = ? AND tool = ? AND command = ?",
                (project_for(cwd), tool_name, command),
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
    rule = Rule(project_for(cwd), tool_name, command, datetime.now(timezone.utc).isoformat())  # type: ignore[arg-type]
    with contextlib.closing(_connect(_path(path))) as conn, conn:
        conn.execute(
            "INSERT OR IGNORE INTO permission_rules (project, tool, command, created_at) VALUES (?, ?, ?, ?)",
            (rule.project, rule.tool, rule.command, rule.created_at),
        )
    return rule


def list_rules(path: Optional[str] = None) -> list[Rule]:
    path = _path(path)
    if not os.path.exists(path):
        return []
    with contextlib.closing(_connect(path)) as conn:
        rows = conn.execute(
            "SELECT project, tool, command, created_at FROM permission_rules ORDER BY project, tool, command"
        ).fetchall()
    return [Rule(*row) for row in rows]


def remove_rule(project: str, tool: str, command: str, path: Optional[str] = None) -> bool:
    path = _path(path)
    if not os.path.exists(path):
        return False
    with contextlib.closing(_connect(path)) as conn, conn:
        cur = conn.execute(
            "DELETE FROM permission_rules WHERE project = ? AND tool = ? AND command = ?", (project, tool, command)
        )
    return cur.rowcount > 0
