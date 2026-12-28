"""The Claude sessions this companion has started, in a small SQLite file. A restart empties the adapter's memory; from
here the phone's list still shows a session, and its next message resumes it with the settings it had.

Each call opens a connection and closes it again: there are few of them (a start, a changed setting, an end). Rows of
ended sessions are kept, as that is what refuses to resume one.
"""
from __future__ import annotations

import contextlib
import os
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional

from . import private_files

DEFAULT_SESSION_REGISTRY_PATH = os.path.expanduser("~/.config/afk-agents/session_registry.db")

# Shared by the INSERT and every SELECT so a column can't drift between them and _row_to_record's positional
# unpacking.
_COLUMNS = (
    "session_id, cwd, model, permission_mode, status, created_at, updated_at, has_messages, login, account, agent, "
    "sandbox, thread_id, origin, unused"
)


@dataclass
class SessionRecord:
    session_id: str
    cwd: str
    model: Optional[str]
    permission_mode: Optional[str]
    status: str  # "active" | "ended"
    created_at: str
    updated_at: str
    # Whether the user has sent the session anything. None for a row written before this was tracked. The CLI
    # writes a session's transcript only with its first message, so this is what tells a session that never got
    # one (safe to start afresh under its id) from one whose transcript the CLI has since cleaned up.
    has_messages: Optional[bool] = None
    # The account it last went out on (login_identity.Login as JSON). None when that is not known.
    login: Optional[str] = None
    # The id of the account it runs on (agent_accounts.py). None in a row from before there were several.
    account: Optional[str] = None
    agent: str = "claude_code"
    # Codex only: what the session may do, and the thread it goes on with.
    sandbox: Optional[str] = None
    thread_id: Optional[str] = None
    # The session it was handed over from.
    origin: Optional[str] = None


def ensure_table_columns(conn: sqlite3.Connection, table: str, column_ddl_by_name: dict[str, str]) -> None:
    """Adds the columns an older table does not have yet. Shared with config.py.

    Two processes can both find a column missing and both add it. The second then gets "duplicate column name", which is
    the only error that is ignored."""
    existing_columns = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
    for name, ddl in column_ddl_by_name.items():
        if name not in existing_columns:
            try:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {ddl}")
            except sqlite3.OperationalError as exc:
                if "duplicate column name" not in str(exc):
                    raise


def _connect(path: str) -> sqlite3.Connection:
    conn = private_files.connect(path)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS sessions (
            session_id TEXT PRIMARY KEY,
            cwd TEXT NOT NULL,
            model TEXT,
            permission_mode TEXT,
            status TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )
    # CREATE TABLE IF NOT EXISTS does nothing to a table an older companion created, so columns added since are
    # added here. An old table's auto_approve/llm_judge columns stay, unused: SQLite's DROP COLUMN support varies
    # by version, and an old row's settings are not translated into a permission_mode.
    ensure_table_columns(
        conn,
        "sessions",
        {
            "permission_mode": "TEXT",
            "has_messages": "INTEGER",
            "login": "TEXT",
            "account": "TEXT",
            "agent": "TEXT",
            "sandbox": "TEXT",
            "thread_id": "TEXT",
            "origin": "TEXT",
            # A Codex session nobody has written to. An older companion takes one with `has_messages` 0 for a Claude session
            # to start anew, without its sandbox, so for Codex that column stays empty.
            "unused": "INTEGER",
        },
    )
    return conn


def _row_to_record(row: tuple) -> SessionRecord:
    (
        session_id, cwd, model, permission_mode, status, created_at, updated_at, has_messages, login, account, agent,
        sandbox, thread_id, origin, unused,
    ) = row
    return SessionRecord(
        session_id=session_id,
        cwd=cwd,
        model=model,
        permission_mode=permission_mode,
        status=status,
        created_at=created_at,
        updated_at=updated_at,
        has_messages=False if unused else None if has_messages is None else bool(has_messages),
        login=login,
        account=account,
        agent=agent or "claude_code",
        sandbox=sandbox,
        thread_id=thread_id,
        origin=origin,
    )


def upsert_session(
    session_id: str,
    *,
    cwd: str,
    model: Optional[str],
    permission_mode: Optional[str],
    has_messages: Optional[bool] = None,
    login: Optional[str] = None,
    account: Optional[str] = None,
    agent: Optional[str] = None,
    sandbox: Optional[str] = None,
    thread_id: Optional[str] = None,
    origin: Optional[str] = None,
    path: Optional[str] = None,
) -> None:
    """Insert or update this session's row, always setting status='active', even over an 'ended' row: the daemon's
    resume path is what refuses to bring an ended session back; this only records settings. `created_at` is kept
    across an update, `updated_at` bumps to now, and what is not given of the rest, from
    `has_messages` on, is kept."""
    path = path if path is not None else DEFAULT_SESSION_REGISTRY_PATH
    now = datetime.now(timezone.utc).isoformat()
    unused = agent == "codex" and has_messages is False
    # `with conn:` only commits or rolls back; contextlib.closing is what releases the connection.
    with contextlib.closing(_connect(path)) as conn, conn:
        existing = conn.execute("SELECT created_at FROM sessions WHERE session_id = ?", (session_id,)).fetchone()
        created_at = existing[0] if existing is not None else now
        # A table migrated from the oldest schema still has auto_approve/llm_judge, NOT NULL with no default.
        # SQLite checks NOT NULL while building the candidate row even when ON CONFLICT turns it into an update, so
        # they need values here; a fresh table doesn't have them, so they can't always be named. Checked per call,
        # as the connection itself is per call.
        table_columns = {row[1] for row in conn.execute("PRAGMA table_info(sessions)")}
        legacy_columns = [name for name in ("auto_approve", "llm_judge") if name in table_columns]
        extra_columns = "".join(f", {name}" for name in legacy_columns)
        extra_values = ", 0" * len(legacy_columns)  # dummy - never read back, see SessionRecord/_COLUMNS
        conn.execute(
            f"""
            INSERT INTO sessions ({_COLUMNS}{extra_columns})
            VALUES (?, ?, ?, ?, 'active', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?{extra_values})
            ON CONFLICT(session_id) DO UPDATE SET
                cwd = excluded.cwd,
                model = excluded.model,
                permission_mode = excluded.permission_mode,
                status = 'active',
                updated_at = excluded.updated_at,
                has_messages = COALESCE(excluded.has_messages, sessions.has_messages),
                login = COALESCE(excluded.login, sessions.login),
                account = COALESCE(excluded.account, sessions.account),
                agent = COALESCE(excluded.agent, sessions.agent),
                sandbox = COALESCE(excluded.sandbox, sessions.sandbox),
                thread_id = COALESCE(excluded.thread_id, sessions.thread_id),
                origin = COALESCE(excluded.origin, sessions.origin),
                unused = COALESCE(excluded.unused, sessions.unused)
            """,
            (
                session_id,
                cwd,
                model,
                permission_mode,
                created_at,
                now,
                None if has_messages is None or unused else int(has_messages),
                login,
                account,
                agent,
                sandbox,
                thread_id,
                origin,
                1 if unused else None,
            ),
        )


def get_session(session_id: str, path: Optional[str] = None) -> Optional[SessionRecord]:
    path = path if path is not None else DEFAULT_SESSION_REGISTRY_PATH
    if not os.path.exists(path):
        return None
    with contextlib.closing(_connect(path)) as conn, conn:
        row = conn.execute(
            f"SELECT {_COLUMNS} FROM sessions WHERE session_id = ?",
            (session_id,),
        ).fetchone()
    return _row_to_record(row) if row is not None else None


def has_codex_thread(thread_id: str, path: Optional[str] = None) -> bool:
    """Whether one of these sessions is this conversation of Codex's."""
    path = path if path is not None else DEFAULT_SESSION_REGISTRY_PATH
    if not os.path.exists(path):
        return False
    with contextlib.closing(_connect(path)) as conn:
        return conn.execute("SELECT 1 FROM sessions WHERE thread_id = ?", (thread_id,)).fetchone() is not None


def mark_session_ended(session_id: str, path: Optional[str] = None) -> None:
    """No-op for an unknown session_id."""
    path = path if path is not None else DEFAULT_SESSION_REGISTRY_PATH
    now = datetime.now(timezone.utc).isoformat()
    with contextlib.closing(_connect(path)) as conn, conn:
        conn.execute(
            "UPDATE sessions SET status = 'ended', updated_at = ? WHERE session_id = ?",
            (now, session_id),
        )


def mark_session_has_messages(session_id: str, path: Optional[str] = None) -> None:
    """Records that the user has sent this session something. No-op for an unknown session_id."""
    path = path if path is not None else DEFAULT_SESSION_REGISTRY_PATH
    with contextlib.closing(_connect(path)) as conn, conn:
        conn.execute("UPDATE sessions SET has_messages = 1, unused = NULL WHERE session_id = ?", (session_id,))


def set_login(session_id: str, login: str, path: Optional[str] = None) -> None:
    """Records the account this session last went out on. No-op for an unknown session_id."""
    path = path if path is not None else DEFAULT_SESSION_REGISTRY_PATH
    with contextlib.closing(_connect(path)) as conn, conn:
        conn.execute("UPDATE sessions SET login = ? WHERE session_id = ?", (login, session_id))


def move_to_account(old_accounts: list[str], account: str, path: Optional[str] = None) -> None:
    """The sessions of accounts that turned out to be this one, removed and added again."""
    path = path if path is not None else DEFAULT_SESSION_REGISTRY_PATH
    with contextlib.closing(_connect(path)) as conn, conn:
        conn.executemany("UPDATE sessions SET account = ? WHERE account = ?", [(account, old) for old in old_accounts])


def set_codex_settings(session_id: str, changed: dict[str, Optional[str]], path: Optional[str] = None) -> None:
    """`model` (None is Codex's default), `sandbox`, `permission_mode` or `thread_id`. No-op for an unknown or ended session."""
    path = path if path is not None else DEFAULT_SESSION_REGISTRY_PATH
    with contextlib.closing(_connect(path)) as conn, conn:
        for column in ("model", "sandbox", "permission_mode", "thread_id"):
            if column in changed:
                conn.execute(
                    f"UPDATE sessions SET {column} = ? WHERE session_id = ? AND status = 'active'",
                    (changed[column], session_id),
                )


def clear_model(session_id: str, path: Optional[str] = None) -> None:
    """The session goes on with the CLI's own default. No-op for an unknown session_id."""
    path = path if path is not None else DEFAULT_SESSION_REGISTRY_PATH
    with contextlib.closing(_connect(path)) as conn, conn:
        conn.execute("UPDATE sessions SET model = NULL WHERE session_id = ?", (session_id,))


def set_account(session_id: str, account: str, path: Optional[str] = None) -> None:
    """No-op for an unknown session_id."""
    path = path if path is not None else DEFAULT_SESSION_REGISTRY_PATH
    with contextlib.closing(_connect(path)) as conn, conn:
        conn.execute("UPDATE sessions SET account = ? WHERE session_id = ?", (account, session_id))


def list_known_sessions(*, status: Optional[str] = None, path: Optional[str] = None) -> list[SessionRecord]:
    """Every known session, newest-first by creation. `status=None` returns
    both 'active' and 'ended' rows."""
    path = path if path is not None else DEFAULT_SESSION_REGISTRY_PATH
    if not os.path.exists(path):
        return []
    with contextlib.closing(_connect(path)) as conn, conn:
        if status is None:
            rows = conn.execute(f"SELECT {_COLUMNS} FROM sessions ORDER BY created_at DESC").fetchall()
        else:
            rows = conn.execute(
                f"SELECT {_COLUMNS} FROM sessions WHERE status = ? ORDER BY created_at DESC",
                (status,),
            ).fetchall()
    return [_row_to_record(row) for row in rows]
