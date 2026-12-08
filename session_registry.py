"""Durable, enumerable registry of known SDK-owned sessions - replaces
session_settings.py's flat JSON file, which could only answer "what were
this known session's settings" (a point lookup by session_id), not "what
sessions does this companion know about at all" (enumeration). A restart
wipes SDKAdapter._sessions (plain in-memory dict); this is what lets a
previously-known session still show up in the phone's session list (see
daemon.py's _handle_list_active_sessions) before the phone has touched it
again, not just be resumable on demand.

A small local SQLite file, not the relay's Postgres - the companion runs on
the user's own machine while the relay runs on a separate server (see
relay/db.py's DATABASE_URL), so companion-side state can't live there
anyway. Same `~/.config/remote-claude-companion/` directory convention as
config.py/projects.py/session_settings.py. Python's stdlib `sqlite3` avoids
adding a new dependency; each call opens a short-lived connection and closes
it, matching the low-frequency access pattern (session start/settings-
change/end) - no long-lived connection held across the daemon's own
restarts or test runs, no WAL mode needed (single-process access, same as
the JSON file this replaces).

Unlike the JSON file, queries here read by session_id/status without
loading the whole table into memory, so there's no equivalent performance
reason to cap row count the way session_settings.py's MAX_SESSION_SETTINGS
did - retention/pruning of old 'ended' rows is a deliberately deferred
follow-up, not added here.
"""
from __future__ import annotations

import contextlib
import os
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional

DEFAULT_SESSION_REGISTRY_PATH = os.path.expanduser("~/.config/remote-claude-companion/session_registry.db")

# Shared by the INSERT and every SELECT so a column can't drift between them and _row_to_record's positional
# unpacking.
_COLUMNS = "session_id, cwd, model, permission_mode, status, created_at, updated_at, has_messages"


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


def ensure_table_columns(conn: sqlite3.Connection, table: str, column_ddl_by_name: dict[str, str]) -> None:
    """code-review finding (P2): config.py's own _connect() had hand-copied
    this exact PRAGMA table_info + per-missing-column ALTER TABLE shape
    rather than sharing it with this module's original - any future change
    to "how this companion migrates a SQLite table it owns" (a smarter
    migration, a bug fix, a switch to WAL mode) had to be applied by hand
    in two places to stay in sync. Both modules' own CREATE TABLE IF NOT
    EXISTS statements already establish the table itself; this only adds
    whichever of `column_ddl_by_name`'s columns don't exist on it yet.

    Tolerates a concurrent duplicate-column race the same way config.py's
    own fix already did: two processes racing this same forward-migration
    check can both see a column as missing (the PRAGMA table_info snapshot
    isn't itself locked against a concurrent ALTER) and both attempt to
    add it - the loser's ALTER TABLE hits SQLite's "duplicate column name"
    OperationalError, which is a harmless no-op from its own point of view
    (someone else already added the column it wanted), not a real failure.
    Only that specific error is swallowed - anything else still surfaces
    loudly instead of being masked here."""
    existing_columns = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
    for name, ddl in column_ddl_by_name.items():
        if name not in existing_columns:
            try:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {ddl}")
            except sqlite3.OperationalError as exc:
                if "duplicate column name" not in str(exc):
                    raise


def _connect(path: str) -> sqlite3.Connection:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    conn = sqlite3.connect(path)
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
    ensure_table_columns(conn, "sessions", {"permission_mode": "TEXT", "has_messages": "INTEGER"})
    return conn


def _row_to_record(row: tuple) -> SessionRecord:
    session_id, cwd, model, permission_mode, status, created_at, updated_at, has_messages = row
    return SessionRecord(
        session_id=session_id,
        cwd=cwd,
        model=model,
        permission_mode=permission_mode,
        status=status,
        created_at=created_at,
        updated_at=updated_at,
        has_messages=None if has_messages is None else bool(has_messages),
    )


def upsert_session(
    session_id: str,
    *,
    cwd: str,
    model: Optional[str],
    permission_mode: Optional[str],
    has_messages: Optional[bool] = None,
    path: Optional[str] = None,
) -> None:
    """Insert or update this session's row, always setting status='active', even over an 'ended' row: the daemon's
    resume path is what refuses to bring an ended session back; this only records settings. `created_at` is kept
    across an update, `updated_at` bumps to now, and `has_messages` is kept unless given."""
    path = path if path is not None else DEFAULT_SESSION_REGISTRY_PATH
    now = datetime.now(timezone.utc).isoformat()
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
            VALUES (?, ?, ?, ?, 'active', ?, ?, ?{extra_values})
            ON CONFLICT(session_id) DO UPDATE SET
                cwd = excluded.cwd,
                model = excluded.model,
                permission_mode = excluded.permission_mode,
                status = 'active',
                updated_at = excluded.updated_at,
                has_messages = COALESCE(excluded.has_messages, sessions.has_messages)
            """,
            (session_id, cwd, model, permission_mode, created_at, now, None if has_messages is None else int(has_messages)),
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


def mark_session_ended(session_id: str, path: Optional[str] = None) -> None:
    """No-op (not an error) for an unknown session_id, matching
    SDKAdapter.set_session_auto_approve's own "unknown id is a silent
    no-op" convention elsewhere in this codebase."""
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
        conn.execute("UPDATE sessions SET has_messages = 1 WHERE session_id = ?", (session_id,))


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
