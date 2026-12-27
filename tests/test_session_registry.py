"""Tests for companion/session_registry.py, with a real SQLite file."""
from __future__ import annotations

import sqlite3

from companion import session_registry as registry
from companion.session_registry import (
    ensure_table_columns,
    get_session,
    list_known_sessions,
    mark_session_ended,
    mark_session_has_messages,
    upsert_session,
)


def test_upsert_then_get_round_trips(tmp_path):
    path = str(tmp_path / "session_registry.db")
    upsert_session("s1", cwd="/tmp/app", model="claude-opus-5", permission_mode="bypassPermissions", path=path)

    record = get_session("s1", path)

    assert record.session_id == "s1"
    assert record.cwd == "/tmp/app"
    assert record.model == "claude-opus-5"
    assert record.permission_mode == "bypassPermissions"
    assert record.status == "active"


def test_get_for_unknown_session_id_returns_none(tmp_path):
    path = str(tmp_path / "session_registry.db")
    upsert_session("s1", cwd="/tmp/app", model=None, permission_mode=None, path=path)

    assert get_session("no-such-session", path) is None


def test_get_from_a_missing_database_returns_none(tmp_path):
    path = str(tmp_path / "does-not-exist.db")

    assert get_session("s1", path) is None


def test_upserting_again_updates_in_place_not_a_duplicate_row(tmp_path):
    path = str(tmp_path / "session_registry.db")
    upsert_session("s1", cwd="/tmp/app", model=None, permission_mode=None, path=path)
    upsert_session("s1", cwd="/tmp/app", model=None, permission_mode="acceptEdits", path=path)

    record = get_session("s1", path)
    assert record.permission_mode == "acceptEdits"
    assert len(list_known_sessions(path=path)) == 1


def test_upserting_again_preserves_created_at_but_bumps_updated_at(tmp_path):
    path = str(tmp_path / "session_registry.db")
    upsert_session("s1", cwd="/tmp/app", model=None, permission_mode=None, path=path)
    first = get_session("s1", path)

    upsert_session("s1", cwd="/tmp/app", model=None, permission_mode="acceptEdits", path=path)
    second = get_session("s1", path)

    assert second.created_at == first.created_at
    assert second.updated_at >= first.updated_at


def test_upsert_always_sets_status_active_even_over_an_ended_row(tmp_path):
    """So whoever resumes a session has to look at its status before saving it."""
    path = str(tmp_path / "session_registry.db")
    upsert_session("s1", cwd="/tmp/app", model=None, permission_mode=None, path=path)
    mark_session_ended("s1", path)

    upsert_session("s1", cwd="/tmp/app", model=None, permission_mode=None, path=path)

    assert get_session("s1", path).status == "active"


def test_mark_session_ended_flips_status_without_touching_other_fields(tmp_path):
    path = str(tmp_path / "session_registry.db")
    upsert_session("s1", cwd="/tmp/app", model="claude-opus-5", permission_mode="bypassPermissions", path=path)

    mark_session_ended("s1", path)

    record = get_session("s1", path)
    assert record.status == "ended"
    assert record.cwd == "/tmp/app"
    assert record.model == "claude-opus-5"
    assert record.permission_mode == "bypassPermissions"


def test_mark_session_ended_for_unknown_session_id_is_a_no_op(tmp_path):
    path = str(tmp_path / "session_registry.db")

    mark_session_ended("no-such-session", path)  # must not raise

    assert get_session("no-such-session", path) is None


def test_list_known_sessions_filtered_by_status_excludes_the_other_status(tmp_path):
    path = str(tmp_path / "session_registry.db")
    upsert_session("s1", cwd="/tmp/a", model=None, permission_mode=None, path=path)
    upsert_session("s2", cwd="/tmp/b", model=None, permission_mode=None, path=path)
    mark_session_ended("s2", path)

    active = list_known_sessions(status="active", path=path)
    assert [r.session_id for r in active] == ["s1"]

    ended = list_known_sessions(status="ended", path=path)
    assert [r.session_id for r in ended] == ["s2"]


def test_list_known_sessions_with_no_filter_returns_both_statuses(tmp_path):
    path = str(tmp_path / "session_registry.db")
    upsert_session("s1", cwd="/tmp/a", model=None, permission_mode=None, path=path)
    upsert_session("s2", cwd="/tmp/b", model=None, permission_mode=None, path=path)
    mark_session_ended("s2", path)

    assert {r.session_id for r in list_known_sessions(path=path)} == {"s1", "s2"}


def test_list_known_sessions_from_a_missing_database_returns_empty_list(tmp_path):
    path = str(tmp_path / "does-not-exist.db")

    assert list_known_sessions(path=path) == []


def test_list_known_sessions_returns_newest_first(tmp_path):
    path = str(tmp_path / "session_registry.db")
    upsert_session("s1", cwd="/tmp/a", model=None, permission_mode=None, path=path)
    upsert_session("s2", cwd="/tmp/b", model=None, permission_mode=None, path=path)

    assert [r.session_id for r in list_known_sessions(path=path)] == ["s2", "s1"]


def test_defaults_to_the_process_wide_config_dir_when_no_path_given(tmp_path, monkeypatch):
    import companion.session_registry as module

    monkeypatch.setattr(module, "DEFAULT_SESSION_REGISTRY_PATH", str(tmp_path / "session_registry.db"))

    upsert_session("s1", cwd="/tmp/app", model=None, permission_mode=None)

    assert get_session("s1").cwd == "/tmp/app"


def test_an_existing_database_with_the_old_schema_gains_permission_mode_without_losing_data(tmp_path):
    """CREATE TABLE IF NOT EXISTS does nothing for a table that is there already, so a new column has to be added to it.
    The old table is made here with plain sqlite3, because session_registry.py would make the current one."""
    path = str(tmp_path / "session_registry.db")
    conn = sqlite3.connect(path)
    try:
        conn.execute(
            """
            CREATE TABLE sessions (
                session_id TEXT PRIMARY KEY,
                cwd TEXT NOT NULL,
                model TEXT,
                auto_approve INTEGER NOT NULL,
                llm_judge INTEGER NOT NULL,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            "INSERT INTO sessions VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "old-session",
                "/tmp/pre-existing",
                "claude-opus-5",
                1,
                0,
                "active",
                "2026-01-01T00:00:00+00:00",
                "2026-01-01T00:00:00+00:00",
            ),
        )
        conn.commit()
    finally:
        conn.close()

    # The row keeps its data. The switches it had before are not turned into a permission mode, so the SDK's default
    # applies.
    record = get_session("old-session", path)
    assert record is not None
    assert record.session_id == "old-session"
    assert record.cwd == "/tmp/pre-existing"
    assert record.model == "claude-opus-5"
    assert record.status == "active"
    assert record.permission_mode is None

    # The old table still has columns that must not be empty (auto_approve, llm_judge), and a save has to work all the
    # same.
    upsert_session(
        "old-session", cwd="/tmp/pre-existing", model="claude-opus-5", permission_mode="acceptEdits", path=path
    )
    updated = get_session("old-session", path)
    assert updated.permission_mode == "acceptEdits"

    # Read with plain sqlite3: the old row itself is still there.
    conn = sqlite3.connect(path)
    try:
        rows = conn.execute("SELECT session_id, cwd FROM sessions").fetchall()
    finally:
        conn.close()
    assert ("old-session", "/tmp/pre-existing") in rows


# --- ensure_table_columns ----------------------------------------------------


def test_ensure_table_columns_adds_only_missing_columns(tmp_path):
    path = str(tmp_path / "t.db")
    conn = sqlite3.connect(path)
    try:
        conn.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, existing TEXT)")
        ensure_table_columns(conn, "t", {"existing": "TEXT", "new_col": "TEXT"})
        columns = {row[1] for row in conn.execute("PRAGMA table_info(t)")}
        assert columns == {"id", "existing", "new_col"}
    finally:
        conn.close()


def test_ensure_table_columns_tolerates_a_concurrent_duplicate_column_race(tmp_path):
    """Another process can add the column first, which is as good."""
    path = str(tmp_path / "t.db")
    conn = sqlite3.connect(path)
    try:
        conn.execute("CREATE TABLE t (id INTEGER PRIMARY KEY)")

        class OvertakenAfterLooking:
            def execute(self, statement):
                result = conn.execute(statement)
                if not statement.startswith("PRAGMA"):
                    return result
                found = result.fetchall()
                conn.execute("ALTER TABLE t ADD COLUMN new_col TEXT")  # the other process
                return found

        ensure_table_columns(OvertakenAfterLooking(), "t", {"new_col": "TEXT"})  # must not raise

        columns = {row[1] for row in conn.execute("PRAGMA table_info(t)")}
        assert columns == {"id", "new_col"}
    finally:
        conn.close()


def test_ensure_table_columns_reraises_a_genuine_non_duplicate_error(tmp_path):
    path = str(tmp_path / "t.db")
    conn = sqlite3.connect(path)
    try:
        conn.execute("CREATE TABLE t (id INTEGER PRIMARY KEY)")
        import pytest

        with pytest.raises(sqlite3.OperationalError, match="near"):
            ensure_table_columns(conn, "t", {"bad col name": "not a real type ("})
    finally:
        conn.close()


def test_whether_a_session_has_messages_is_unknown_until_recorded(tmp_path):
    path = str(tmp_path / "session_registry.db")
    upsert_session("s1", cwd="/tmp/app", model=None, permission_mode=None, path=path)

    assert get_session("s1", path).has_messages is None


def test_a_new_session_starts_without_messages_and_keeps_that_across_a_settings_update(tmp_path):
    path = str(tmp_path / "session_registry.db")
    upsert_session("s1", cwd="/tmp/app", model=None, permission_mode=None, has_messages=False, path=path)
    upsert_session("s1", cwd="/tmp/app", model="claude-opus-5", permission_mode="plan", path=path)

    assert get_session("s1", path).has_messages is False


def test_a_first_message_is_recorded_and_survives_later_updates(tmp_path):
    path = str(tmp_path / "session_registry.db")
    upsert_session("s1", cwd="/tmp/app", model=None, permission_mode=None, has_messages=False, path=path)

    mark_session_has_messages("s1", path)
    upsert_session("s1", cwd="/tmp/app", model=None, permission_mode="plan", path=path)

    assert get_session("s1", path).has_messages is True
    assert [r.has_messages for r in list_known_sessions(path=path)] == [True]


def test_recording_a_message_for_an_unknown_session_is_a_no_op(tmp_path):
    path = str(tmp_path / "session_registry.db")
    upsert_session("s1", cwd="/tmp/app", model=None, permission_mode=None, has_messages=False, path=path)

    mark_session_has_messages("nope", path)

    assert get_session("nope", path) is None
    assert get_session("s1", path).has_messages is False


def test_an_older_companion_does_not_take_an_unused_codex_session_for_a_claude_one(tmp_path):
    """It starts one with `has_messages` 0 anew, as Claude and without the sandbox."""
    path = str(tmp_path / "r.db")
    registry.upsert_session(
        "s1", cwd="/x", model=None, permission_mode=None, agent="codex", sandbox="read_only", has_messages=False, path=path
    )
    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT has_messages FROM sessions").fetchall() == [(None,)]
    assert registry.get_session("s1", path).has_messages is False
    registry.upsert_session("s1", cwd="/x", model="m", permission_mode=None, path=path)
    assert registry.get_session("s1", path).has_messages is False
    registry.mark_session_has_messages("s1", path)
    assert registry.get_session("s1", path).has_messages is True
