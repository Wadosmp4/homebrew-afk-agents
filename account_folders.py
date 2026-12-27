"""The folder of an added account: what it shares with the computer's own set-up, and what it keeps to itself.

An account is its own configuration folder (CLAUDE_CONFIG_DIR, CODEX_HOME), because that is where both programs keep a
login. Settings, skills and conversations are the person's and not the account's, so the folder holds links to the
usual ones. Only what is listed here is linked. Anything else stays with its folder, so that a file one of the programs
adds later, and that belongs to a login, is not shared by accident.
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from claude_agent_sdk import project_key_for_directory

from . import git_status, login_identity, private_files
from .agent_accounts import CODEX, AgentAccount

logger = logging.getLogger(__name__)

USUAL_CLAUDE_DIR = os.path.expanduser("~/.claude")
USUAL_CODEX_DIR = os.path.expanduser("~/.codex")

# Conversations are shared, so a session can be listed, read and handed over wherever it ran.
_CONVERSATIONS = {"claude_code": ("projects",), CODEX: ("sessions", "archived_sessions")}
_SET_UP = {
    "claude_code": ("settings.json", "CLAUDE.md", "commands", "agents", "rules", "output-styles", "workflows"),
    CODEX: ("config.toml", "AGENTS.md", "AGENTS.override.md", "skills", "prompts", "rules"),
}
# Shared one by one: beside the person's own skills, Claude Code keeps those that belong to the account in `synced`.
_SKILLS = "skills"
_SKILLS_OF_THE_ACCOUNT = frozenset({"synced"})

# What Claude Code deletes conversations after when nothing else is set.
DEFAULT_KEPT_DAYS = 30
# A company's settings, as Claude Code keeps them beside the login they came with.
COMPANY_SETTINGS = "remote-settings.json"

TOOLS_PREFIX = "afk-tools-"


def usual_dir(agent: str) -> str:
    """The folder of the computer's own login, which a person can have moved."""
    if agent == CODEX:
        return os.environ.get("CODEX_HOME") or USUAL_CODEX_DIR
    return os.environ.get("CLAUDE_CONFIG_DIR") or USUAL_CLAUDE_DIR


def usual_memory_dir(cwd: str) -> Optional[str]:
    """Where a session in `cwd` keeps its memory on the computer's own login: with the main repository, whichever
    worktree or subfolder it runs in. None when that is not certain, or when the person's settings name another place."""
    if "autoMemoryDirectory" in _read_json(os.path.join(usual_dir("claude_code"), "settings.json")):
        return None
    project = git_status.main_checkout(cwd)
    if project is None:
        return None
    return os.path.join(os.path.realpath(usual_dir("claude_code")), "projects", project_key_for_directory(project), "memory")


def plugins_dir() -> str:
    """Plugins are shared by naming their folder. Claude Code replaces links inside it by files, and the set-ups would
    then drift apart."""
    return os.path.join(usual_dir("claude_code"), "plugins")


@dataclass(frozen=True)
class FolderProblem:
    """Why sessions cannot run in this folder: `own_settings` or `own_conversations` (something real lies where a link
    has to be), `is_link` (the folder itself), `deletes_sooner` (its conversations would go after `days`), or
    `settings_unreadable` (so nobody knows after how many the others may)."""

    kind: str
    path: Optional[str] = None
    days: Optional[int] = None


def prepare(account: AgentAccount) -> None:
    """Makes the folder and brings its links up to date. Called before every start, as skills and settings come and go."""
    folder = _folder(account)
    if os.path.islink(folder):
        return  # `problem` says so. What it leads to can be the usual folder, whose links would then be replaced.
    private_files.make_folder(folder)
    os.chmod(folder, 0o700)
    usual = usual_dir(account.agent)
    for name in _SET_UP[account.agent]:
        _link(os.path.join(usual, name), os.path.join(folder, name))
    if account.agent != CODEX:
        _link_skills(os.path.join(usual, _SKILLS), os.path.join(folder, _SKILLS))


def share_conversations(account: AgentAccount) -> None:
    """Links the conversations. Apart from `prepare`, because Claude Code deletes old ones wherever it starts: it must
    be known first how long this account keeps them (`problem`)."""
    folder = _folder(account)
    usual = usual_dir(account.agent)
    for name in _CONVERSATIONS[account.agent]:
        private_files.make_folder(os.path.join(usual, name))
        _link(os.path.join(usual, name), os.path.join(folder, name))


def problem(account: AgentAccount) -> Optional[FolderProblem]:
    """What stands against running sessions here, as it is now. None when nothing does."""
    folder = _folder(account)
    if os.path.islink(folder):
        return FolderProblem("is_link", folder)
    settings = os.path.join(folder, _SET_UP[account.agent][0])
    if os.path.lexists(settings) and not os.path.islink(settings):
        return FolderProblem("own_settings", settings)
    for name in _CONVERSATIONS[account.agent]:
        path = os.path.join(folder, name)
        if os.path.isdir(path) and not os.path.islink(path) and _has_files(path):
            return FolderProblem("own_conversations", path)
    if account.agent != CODEX:
        days, usual = _kept_days(folder), usual_kept_days()
        if days is None or usual is None:
            return FolderProblem("settings_unreadable")
        if days < usual:
            return FolderProblem("deletes_sooner", days=days)
    return None


def usual_kept_days() -> Optional[int]:
    """After how many days Claude Code deletes conversations in its usual folder. None when its settings are there and
    cannot be read: what is taken for the answer is passed on at each start, and conversations are deleted by it."""
    return _kept_days(usual_dir("claude_code"))


def _kept_days(folder: str) -> Optional[int]:
    """A company's setting wins over the person's. One that is not a number is ignored by Claude Code as well."""
    for name in (COMPANY_SETTINGS, "settings.json"):
        settings = _settings_of(os.path.join(folder, name))
        if settings is None:
            return None
        days = settings.get("cleanupPeriodDays")
        if isinstance(days, int) and not isinstance(days, bool) and days >= 0:
            return days
    return DEFAULT_KEPT_DAYS


def _settings_of(path: str) -> Optional[dict[str, Any]]:
    """None when they are there and cannot be read. Looked at twice: an editor can be in the middle of saving them."""
    for wait in (0.2, None):
        try:
            with open(path, encoding="utf-8-sig") as f:
                return _dict(json.load(f))
        except FileNotFoundError:
            return {}
        except (OSError, ValueError) as exc:
            if wait is None:
                logger.warning("could not read %s (%s)", os.path.basename(path), type(exc).__name__)
                return None
            time.sleep(wait)
    return None


# -- the person's own tools ------------------------------------------------------------------------------------------


def write_tools(account: AgentAccount, session_id: str, cwd: Optional[str]) -> Optional[str]:
    """The person's MCP servers for a session of this account, as a file to pass to Claude Code. They are in the usual
    `.claude.json`, which also holds the login and so cannot be shared. It can hold keys: the file is readable by this
    user only, and `remove_tools` deletes it when the session's process ends. None when there are none."""
    servers = _own_servers(cwd)
    if not servers or account.agent == CODEX:
        return None
    path = _tools_file(account, session_id)
    with open(path, "w", encoding="utf-8", opener=private_files.opener) as f:
        json.dump({"mcpServers": servers}, f)
    return path


def remove_tools(account: AgentAccount, session_id: Optional[str] = None) -> None:
    """Those of one session, or of all: when the account is removed, and when the companion starts."""
    folder = Path(_folder(account))
    files = [Path(_tools_file(account, session_id))] if session_id else list(folder.glob(f"{TOOLS_PREFIX}*.json"))
    for file in files:
        file.unlink(missing_ok=True)


def forget_person(account: AgentAccount) -> None:
    """After an account was removed: what in its folder still says whose it was, or can open something. The folder itself
    stays, with links and what Claude Code keeps for itself."""
    folder = _folder(account)
    if os.path.islink(folder) or not os.path.isdir(folder):
        return
    remove_tools(account)
    for file in Path(folder).glob(".claude.json*"):
        file.unlink(missing_ok=True)
    backups = os.path.join(folder, "backups")
    if os.path.isdir(backups) and not os.path.islink(backups):
        shutil.rmtree(backups, ignore_errors=True)


def _own_servers(cwd: Optional[str]) -> dict[str, Any]:
    """The ones set up for every project and those of this one, without the ones switched off here."""
    folder = os.environ.get("CLAUDE_CONFIG_DIR")
    usual = _read_json(os.path.join(folder, ".claude.json") if folder else login_identity.DEFAULT_LOGIN_FILE)
    servers = dict(_dict(usual.get("mcpServers")))
    project = _project_entry(_dict(usual.get("projects")), cwd)
    servers.update(_dict(project.get("mcpServers")))
    off = project.get("disabledMcpServers")
    for name in off if isinstance(off, list) else []:
        servers.pop(name, None) if isinstance(name, str) else None
    return servers


def _project_entry(projects: Mapping[str, Any], cwd: Optional[str]) -> dict[str, Any]:
    """Claude Code files a project under its top folder, and a session can run further down."""
    if not cwd:
        return {}
    here = Path(os.path.realpath(cwd))
    for folder in (here, *here.parents):
        if str(folder) in projects:
            return _dict(projects[str(folder)])
        if (folder / ".git").exists():
            break
    return {}


def _tools_file(account: AgentAccount, session_id: str) -> str:
    return os.path.join(_folder(account), f"{TOOLS_PREFIX}{session_id}.json")


# -- links -----------------------------------------------------------------------------------------------------------


def _link(usual: str, place: str) -> None:
    """Makes `place` a link to the usual file or folder, whether or not there is one yet. Something real there is left
    alone, unless it is only empty folders, which both programs make at a start."""
    # The last file of a chain of links. Claude Code follows one link when it saves its settings; of two it would
    # replace the first, and a person's own link into their dotfiles would be gone.
    target = os.path.realpath(usual) if os.path.exists(usual) else usual
    if os.path.islink(place):
        if os.readlink(place) == target:
            return
    elif os.path.lexists(place):
        if not os.path.isdir(place) or _has_files(place):
            return
        shutil.rmtree(place)
    # In one step: another session of the account can be reading it.
    fresh = f"{place}.new-{os.getpid()}"
    if os.path.lexists(fresh):
        os.unlink(fresh)
    os.symlink(target, fresh)
    os.replace(fresh, place)


def _link_skills(usual: str, place: str) -> None:
    if os.path.islink(place):
        os.unlink(place)
    private_files.make_folder(place)
    try:
        names = {entry.name for entry in os.scandir(usual)} - _SKILLS_OF_THE_ACCOUNT
    except OSError:
        names = set()
    for entry in list(os.scandir(place)):
        if entry.is_symlink() and entry.name not in names:
            os.unlink(entry.path)
    for name in names:
        _link(os.path.join(usual, name), os.path.join(place, name))


def _has_files(folder: str) -> bool:
    return any(files for _, _, files in os.walk(folder))


def _folder(account: AgentAccount) -> str:
    if account.folder is None:
        raise ValueError(f"{account.id} has no folder of its own")
    private_files.keep_tests_out(account.folder)
    return account.folder


def _read_json(path: str) -> dict[str, Any]:
    try:
        with open(path, encoding="utf-8") as f:
            return _dict(json.load(f))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:
        # Not the error's text, which can quote the file.
        logger.warning("could not read %s (%s)", os.path.basename(path), type(exc).__name__)
        return {}


def _dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}
