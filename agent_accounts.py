"""The accounts of Claude and Codex on this computer, and which one each project was last started with.

Three kinds. The computer's own login is the one `claude` and `codex` use in a terminal; it has no folder and no row
here. An added account is a configuration folder that is signed in on its own (account_folders.py) and one row. A saved
secret is the token or key put on file with `afk-agents token set`, kept in the companion's config.

The rows live in the session registry's file, because `setup` and `pair` rewrite the config. Every call opens the file
and closes it again, like the session registry.
"""
from __future__ import annotations

import contextlib
import os
import sqlite3
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Optional

from . import private_files
from .login_identity import OTHER_LOGIN_KEYS, OTHER_SERVICE_KEYS, Login
from .session_registry import DEFAULT_SESSION_REGISTRY_PATH

CLAUDE = "claude_code"
CODEX = "codex"
AGENTS = (CLAUDE, CODEX)

OWN = "own"
FOLDER = "folder"
SECRET = "secret"

# The ids of the accounts that have no row. Folders are numbered from 2, the computer's own login being the first.
OWN_IDS = {CLAUDE: "claude", CODEX: "codex"}
SECRET_IDS = {CLAUDE: "claude-token", CODEX: "codex-key"}
SECRET_NAMES = {CLAUDE: "My token", CODEX: "My key"}
OWN_NAME = "Computer's login"

MAX_NAME_CHARS = 24


def accounts_dir(platform: str = sys.platform) -> str:
    """Where the folders lie. Not under ~/.config/afk-agents, which agents may not read and which removing the companion
    deletes, and on Linux not under ~/.afk-agents either: that is the installed program itself."""
    if platform == "darwin":
        return os.path.expanduser("~/.afk-agents/accounts")
    data = os.environ.get("XDG_DATA_HOME") or os.path.expanduser("~/.local/share")
    return os.path.join(data, "afk-agents", "accounts")


DEFAULT_ACCOUNTS_DIR = accounts_dir()


@dataclass(frozen=True)
class AgentAccount:
    id: str
    agent: str
    kind: str
    name: str
    # Only for a folder. Its path never changes: on a Mac the login is stored under a name made from it.
    folder: Optional[str] = None
    # Whose account a folder is. None until it was signed in for the first time.
    login: Optional[Login] = None
    # A session has run on it, which ties it to `login`.
    used: bool = False
    # The end date of a sign-in that the service refused although it has not passed. It counts as signed out until a new
    # sign-in brings another date.
    refused_sign_in: Optional[str] = None
    # Claude Code has started in the folder at least once, so a company's settings for it are known.
    looked_at: bool = False

    def env(self, usual_plugins: Optional[str] = None) -> dict[str, str]:
        """What a process of this account has set beside everything else. An added account must not use a key that
        happens to be set for the computer: an empty variable is ignored by both programs."""
        if self.kind != FOLDER or self.folder is None:
            return {}
        if self.agent == CODEX:
            return {"CODEX_HOME": self.folder, "OPENAI_API_KEY": "", "CODEX_API_KEY": ""}
        env = {"CLAUDE_CONFIG_DIR": self.folder, **{key: "" for key in (*OTHER_LOGIN_KEYS, *OTHER_SERVICE_KEYS)}}
        if usual_plugins is not None:
            env["CLAUDE_CODE_PLUGIN_CACHE_DIR"] = usual_plugins
        return env


class AccountError(ValueError):
    """Something the person asked for that cannot be done. Its text is for them."""


def clean_name(name: object) -> str:
    """The name as it is kept: one line, no control characters. Raises AccountError for one that cannot be used."""
    text = " ".join("".join(c if c.isprintable() else " " for c in name).split()) if isinstance(name, str) else ""
    if not text:
        raise AccountError("Give the account a name.")
    if len(text) > MAX_NAME_CHARS:
        raise AccountError(f"The name can have at most {MAX_NAME_CHARS} characters.")
    return text


class AccountStore:
    def __init__(self, path: Optional[str] = None, folders_dir: Optional[str] = None) -> None:
        self.path = path if path is not None else DEFAULT_SESSION_REGISTRY_PATH
        self.folders_dir = folders_dir if folders_dir is not None else DEFAULT_ACCOUNTS_DIR

    # -- the added accounts ------------------------------------------------------------------------------------

    def added(self, agent: Optional[str] = None) -> list[AgentAccount]:
        """In the order they were added."""
        if not os.path.exists(self.path):
            return []
        with self._db() as conn:
            rows = conn.execute(f"SELECT {_COLUMNS} FROM agent_accounts WHERE removed = 0 ORDER BY number").fetchall()
        return [account for row in rows if (account := self._account(row)) and agent in (None, account.agent)]

    def get(self, account_id: str) -> Optional[AgentAccount]:
        return next((account for account in self.added() if account.id == account_id), None)

    def add(self, agent: str, name: object) -> AgentAccount:
        if agent not in AGENTS:
            raise AccountError("This computer does not know that agent.")
        text = clean_name(name)
        with self._db() as conn:
            conn.execute("BEGIN IMMEDIATE")
            self._refuse_a_taken_name(conn, agent, text, None)
            # Never one that had a row before: a removed account's folder may still hold what could not be deleted.
            taken = {n for (n,) in conn.execute("SELECT number FROM agent_accounts WHERE agent = ?", (agent,))}
            number = next(n for n in range(2, len(taken) + 3) if n not in taken)
            conn.execute("INSERT INTO agent_accounts (agent, number, name) VALUES (?, ?, ?)", (agent, number, text))
        account = self.get(_folder_id(agent, number))
        assert account is not None
        return account

    def unknown_folders(self) -> list[AgentAccount]:
        """The account folders that have no row and never had one, as accounts without a name. A removed account keeps its
        row, so its folder is not among them."""
        try:
            found = sorted(entry.name for entry in os.scandir(self.folders_dir) if entry.is_dir(follow_symlinks=False))
        except OSError:
            return []
        keys = [key for name in found if (key := _key_of_folder(name)) is not None]
        if not keys:
            return []
        with self._db() as conn:
            known = set(conn.execute("SELECT agent, number FROM agent_accounts").fetchall())
        return [account for key in keys if key not in known and (account := self._account((*key, "", None, 0, None, 0)))]

    def adopt(self, account_id: str, names: Iterable[Optional[str]]) -> Optional[AgentAccount]:
        """Adds the account of a folder that is there already, under the first of these names that can be used. None when it
        has been added meanwhile."""
        agent, number = self._key(account_id)
        with self._db() as conn:
            conn.execute("BEGIN IMMEDIATE")
            if conn.execute("SELECT 1 FROM agent_accounts WHERE agent = ? AND number = ?", (agent, number)).fetchone():
                return None
            for name in (*names, f"Account {number}", account_id):
                try:
                    text = clean_name((name or "")[:MAX_NAME_CHARS])
                    self._refuse_a_taken_name(conn, agent, text, None)
                except AccountError:
                    continue
                conn.execute("INSERT INTO agent_accounts (agent, number, name) VALUES (?, ?, ?)", (agent, number, text))
                break
        return self.get(account_id)

    def rename(self, account_id: str, name: object) -> None:
        text = clean_name(name)
        agent, number = self._key(account_id)
        with self._db() as conn:
            conn.execute("BEGIN IMMEDIATE")
            self._refuse_a_taken_name(conn, agent, text, number)
            conn.execute("UPDATE agent_accounts SET name = ? WHERE agent = ? AND number = ?", (text, agent, number))

    def remove(self, account_id: str) -> None:
        """Forgets the account but not whose it was: added again, its old sessions go on. Twice is once."""
        agent, number = self._key(account_id)
        with self._db() as conn:
            row = conn.execute("SELECT login FROM agent_accounts WHERE agent = ? AND number = ?", (agent, number)).fetchone()
            login = Login.from_json(row[0]) if row is not None else None
            # Enough to know it again, and nothing that says who it is.
            kept = Login(login.account_id, login.organization_id).to_json() if login is not None else None
            conn.execute(
                "UPDATE agent_accounts SET removed = 1, name = '', login = ? WHERE agent = ? AND number = ?",
                (kept, agent, number),
            )
            conn.execute("DELETE FROM agent_account_choices WHERE account_id = ?", (account_id,))

    def note_login(self, account_id: str, login: Login) -> list[str]:
        """Records whose account this is now. Returns the ids of removed accounts that were the same one, whose sessions
        now belong here."""
        agent, number = self._key(account_id)
        with self._db() as conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                "UPDATE agent_accounts SET login = ? WHERE agent = ? AND number = ?", (login.to_json(), agent, number)
            )
            gone = conn.execute(
                "SELECT number, login FROM agent_accounts WHERE agent = ? AND removed = 1", (agent,)
            ).fetchall()
            same = [n for n, text in gone if (old := Login.from_json(text)) is not None and old.same_as(login)]
            conn.executemany("UPDATE agent_accounts SET login = NULL WHERE agent = ? AND number = ?", [(agent, n) for n in same])
        return [_folder_id(agent, n) for n in same]

    def note_used(self, account_id: str) -> None:
        self._set(account_id, "used", 1)

    def note_looked_at(self, account_id: str) -> None:
        self._set(account_id, "looked_at", 1)

    def note_refused(self, account_id: str, sign_in_ends_at: Optional[str]) -> None:
        self._set(account_id, "refused_sign_in", sign_in_ends_at or "")

    # -- the account a project was last started with ---------------------------------------------------------------

    def choice(self, project: str, agent: str) -> Optional[str]:
        return self.choices().get((project, agent))

    def choices(self) -> dict[tuple[str, str], str]:
        if not os.path.exists(self.path):
            return {}
        with self._db() as conn:
            rows = conn.execute("SELECT project, agent, account_id FROM agent_account_choices").fetchall()
        return {(project, agent): account_id for project, agent, account_id in rows}

    def choose(self, project: str, agent: str, account_id: str) -> None:
        with self._db() as conn:
            conn.execute(
                "INSERT INTO agent_account_choices VALUES (?, ?, ?) "
                "ON CONFLICT(project, agent) DO UPDATE SET account_id = excluded.account_id",
                (project, agent, account_id),
            )

    # -- what else has to outlive a restart, and a new pairing of this computer -----------------------------------

    def setting(self, name: str) -> Optional[str]:
        if not os.path.exists(self.path):
            return None
        with self._db() as conn:
            row = conn.execute("SELECT value FROM agent_account_settings WHERE name = ?", (name,)).fetchone()
        return row[0] if row is not None else None

    def set_setting(self, name: str, value: str) -> None:
        with self._db() as conn:
            conn.execute(
                "INSERT INTO agent_account_settings VALUES (?, ?) "
                "ON CONFLICT(name) DO UPDATE SET value = excluded.value",
                (name, value),
            )

    # ----------------------------------------------------------------------------------------------------------------

    def _account(self, row: tuple) -> Optional[AgentAccount]:
        agent, number, name, login, used, refused, looked_at = row
        if agent not in AGENTS:
            return None
        account_id = _folder_id(agent, number)
        return AgentAccount(
            id=account_id,
            agent=agent,
            kind=FOLDER,
            name=name,
            folder=os.path.join(self.folders_dir, account_id),
            login=Login.from_json(login),
            used=bool(used),
            refused_sign_in=refused,
            looked_at=bool(looked_at),
        )

    @staticmethod
    def _refuse_a_taken_name(conn: sqlite3.Connection, agent: str, name: str, but: Optional[int]) -> None:
        others = conn.execute(
            "SELECT name FROM agent_accounts WHERE agent = ? AND removed = 0 AND number IS NOT ?", (agent, but)
        )
        taken = {other.casefold() for (other,) in others} | {OWN_NAME.casefold(), SECRET_NAMES[agent].casefold()}
        if name.casefold() in taken:
            raise AccountError("Another account has this name already.")

    def _key(self, account_id: str) -> tuple[str, int]:
        for agent, prefix in OWN_IDS.items():
            head, _, number = account_id.rpartition("-")
            if head == prefix and number.isdigit():
                return agent, int(number)
        raise AccountError("This account cannot be changed here.")

    def _set(self, account_id: str, column: str, value: object) -> None:
        agent, number = self._key(account_id)
        with self._db() as conn:
            conn.execute(f"UPDATE agent_accounts SET {column} = ? WHERE agent = ? AND number = ?", (value, agent, number))

    @contextlib.contextmanager
    def _db(self):
        with contextlib.closing(private_files.connect(self.path)) as conn, conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS agent_accounts (agent TEXT NOT NULL, number INTEGER NOT NULL, "
                "name TEXT NOT NULL, login TEXT, used INTEGER NOT NULL DEFAULT 0, refused_sign_in TEXT, "
                "looked_at INTEGER NOT NULL DEFAULT 0, removed INTEGER NOT NULL DEFAULT 0, "
                "PRIMARY KEY (agent, number))"
            )
            conn.execute(
                "CREATE TABLE IF NOT EXISTS agent_account_choices (project TEXT NOT NULL, agent TEXT NOT NULL, "
                "account_id TEXT NOT NULL, PRIMARY KEY (project, agent))"
            )
            conn.execute(
                "CREATE TABLE IF NOT EXISTS agent_account_settings (name TEXT PRIMARY KEY, value TEXT NOT NULL)"
            )
            # The statements above have begun a transaction of their own in older Pythons.
            conn.commit()
            yield conn


_COLUMNS = "agent, number, name, login, used, refused_sign_in, looked_at"


def _folder_id(agent: str, number: int) -> str:
    return f"{OWN_IDS[agent]}-{number}"


def _key_of_folder(name: str) -> Optional[tuple[str, int]]:
    """Whose folder it is, by the exact name that `_folder_id` gives one."""
    head, _, number = name.rpartition("-")
    agent = next((agent for agent, prefix in OWN_IDS.items() if prefix == head), None)
    if agent is None or not number.isdecimal() or int(number) < 2 or _folder_id(agent, int(number)) != name:
        return None
    return agent, int(number)


def agent_of(account_id: str) -> Optional[str]:
    """Which agent an id belongs to, whether or not there is such an account."""
    head = account_id.partition("-")[0]
    return next((agent for agent, prefix in OWN_IDS.items() if prefix == head), None)
