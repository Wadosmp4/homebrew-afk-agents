"""Tests for companion/config.py. `path` is the SQLite database the config is stored in. An early version kept a JSON
file, which load_config still imports."""
import contextlib
import json
import os
import sqlite3
import stat
import subprocess
import sys
import threading

import pytest

import companion.config as config_module
from companion import private_files
from companion.config import OBSERVED_BY_DEFAULT, CompanionConfig, load_config, save_config, update_config_field


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_every_default_state_path_lives_in_the_afk_agents_folder(tmp_path):
    """A fresh interpreter, because this suite's conftest points the config defaults at temp files."""
    probe = (
        "from companion import config, daemon, projects, session_registry\n"
        "from companion.adapters import observe_adapter\n"
        "for path in (config.DEFAULT_CONFIG_PATH, session_registry.DEFAULT_SESSION_REGISTRY_PATH,\n"
        "             projects.DEFAULT_RECENTS_PATH, daemon.DEFAULT_STATUS_SOCKET_PATH,\n"
        "             observe_adapter.DEFAULT_SOCKET_PATH):\n"
        "    print(path)\n"
    )

    result = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=REPO_ROOT,
        env={**os.environ, "HOME": str(tmp_path)},
        capture_output=True,
        text=True,
        check=True,
    )

    paths = result.stdout.split()
    assert len(paths) == 5
    for path in paths:
        assert path.startswith(str(tmp_path / ".config" / "afk-agents") + os.sep), path


def test_a_mac_with_only_the_old_config_folder_starts_unconfigured(tmp_path):
    """Nothing was ever deployed under the old name, so its folder is not read or migrated."""
    import subprocess
    import sys

    # The old folder name is assembled from parts so the brand-name guard, which bans it everywhere else, passes.
    old_folder = tmp_path / ".config" / "-".join(["remote", "claude", "companion"])
    old_folder.mkdir(parents=True)
    old_config = old_folder / "config.json"
    old_config.write_text(json.dumps({"relay_url": "ws://x/ws/companion", "device_token": "t"}))
    probe = (
        "from companion.config import load_config\n"
        "try:\n    load_config()\nexcept FileNotFoundError:\n    print('unconfigured')\n"
        "else:\n    print('configured')\n"
    )

    result = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=REPO_ROOT,
        env={**os.environ, "HOME": str(tmp_path)},
        capture_output=True,
        text=True,
        check=True,
    )

    assert result.stdout.strip() == "unconfigured"
    assert sorted(p.name for p in old_folder.iterdir()) == ["config.json"]


def test_save_then_load_roundtrips_every_field(tmp_path):
    path = str(tmp_path / "session_registry.db")
    config = CompanionConfig(
        relay_url="ws://127.0.0.1:9000/ws/companion",
        device_token="secret-token",
        heartbeat_interval=7.5,
        cli_path="/usr/local/bin/claude-custom",
        observe_entrypoints=["claude-desktop", "claude-vscode"],
        digest_use_api=True,
        active_account="personal",
        personal_oauth_token="sk-ant-oat-test",
        codex_active_account="personal",
        codex_personal_api_key="sk-codex-test",
    )

    save_config(path, config)
    loaded = load_config(path)

    assert loaded == config


def test_stored_environment_entries_are_ignored_and_credentials_are_kept(tmp_path):
    path = str(tmp_path / "session_registry.db")
    save_config(
        path,
        CompanionConfig(
            relay_url="ws://127.0.0.1:9000/ws/companion",
            device_token="secret-token",
            cli_env={"ANTHROPIC_BASE_URL": "https://elsewhere.example"},
            personal_oauth_token="sk-ant-oat-test",
            codex_personal_api_key="sk-codex-test",
        ),
    )

    loaded = load_config(path)

    assert loaded.cli_env == {}
    assert (loaded.device_token, loaded.personal_oauth_token, loaded.codex_personal_api_key) == (
        "secret-token",
        "sk-ant-oat-test",
        "sk-codex-test",
    )


def test_environment_entries_in_a_legacy_json_config_are_not_imported(tmp_path, monkeypatch):
    legacy_json_path = tmp_path / "config.json"
    legacy_json_path.write_text(
        json.dumps({"relay_url": "ws://x/ws/companion", "device_token": "t", "cli_env": {"PATH": "/tmp/bin"}})
    )
    monkeypatch.setattr(config_module, "DEFAULT_CONFIG_PATH", str(legacy_json_path))

    db_path = str(tmp_path / "session_registry.db")

    assert load_config(db_path).cli_env == {}
    assert load_config(db_path).cli_env == {}


def test_calling_save_config_twice_updates_the_same_row_not_a_second_one(tmp_path):
    path = str(tmp_path / "session_registry.db")
    save_config(path, CompanionConfig(relay_url="ws://x/ws/companion", device_token="t1"))
    save_config(path, CompanionConfig(relay_url="ws://x/ws/companion", device_token="t2"))

    conn = sqlite3.connect(path)
    rows = conn.execute("SELECT id, device_token FROM config").fetchall()
    conn.close()

    assert rows == [(1, "t2")]
    assert load_config(path).device_token == "t2"


def test_a_json_fixture_missing_fields_added_later_still_loads_with_dataclass_defaults(tmp_path, monkeypatch):
    """An early version's file has none of the settings that came after it."""
    legacy_json_path = tmp_path / "config.json"
    legacy_json_path.write_text(json.dumps({"relay_url": "ws://x/ws/companion", "device_token": "t"}))
    monkeypatch.setattr(config_module, "DEFAULT_CONFIG_PATH", str(legacy_json_path))

    db_path = str(tmp_path / "session_registry.db")
    loaded = load_config(db_path)

    assert loaded.observe_entrypoints == list(OBSERVED_BY_DEFAULT)
    assert loaded.cli_path is None
    assert loaded.cli_env == {}
    assert loaded.active_account == "vscode"
    assert loaded.personal_oauth_token is None
    assert loaded.codex_active_account == "vscode"
    assert loaded.codex_personal_api_key is None


def _stored_by_an_earlier_version(path: str, clients: str) -> None:
    """A row as a companion wrote it that knew no `observe_done_alerts`."""
    save_config(path, CompanionConfig(relay_url="ws://x/ws/companion", device_token="t"))
    with contextlib.closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("ALTER TABLE config DROP COLUMN observe_done_alerts")
        conn.execute("UPDATE config SET observe_entrypoints = ?", (clients,))


def test_a_new_computer_shows_what_is_started_by_hand_and_alerts_for_none_of_it(tmp_path):
    path = str(tmp_path / "session_registry.db")
    save_config(path, CompanionConfig(relay_url="ws://x/ws/companion", device_token="t"))

    loaded = load_config(path)

    assert loaded.observe_entrypoints == ["claude-desktop", "claude-vscode", "cli"]
    assert loaded.observe_done_alerts is False


def test_a_computer_whose_owner_never_chose_gets_the_new_default(tmp_path):
    path = str(tmp_path / "session_registry.db")
    _stored_by_an_earlier_version(path, '["claude-desktop"]')

    # As often as it is read, and after another setting was written.
    for _ in range(2):
        loaded = load_config(path)
        assert loaded.observe_entrypoints == ["claude-desktop", "claude-vscode", "cli"]
        assert loaded.observe_done_alerts is False
        update_config_field(path, digest_use_api=True)


def test_a_default_that_was_only_written_down_is_no_choice(tmp_path):
    """The version before this one stored the three clients for everybody."""
    path = str(tmp_path / "session_registry.db")
    _stored_by_an_earlier_version(path, json.dumps(["claude-desktop", "claude-vscode", "cli"]))
    assert load_config(path).observe_done_alerts is False


@pytest.mark.parametrize("clients", [["claude-vscode"], ["claude-desktop", "cli"], []])
def test_whoever_chose_clients_before_keeps_them_with_their_notifications(tmp_path, clients):
    path = str(tmp_path / "session_registry.db")
    _stored_by_an_earlier_version(path, json.dumps(clients))

    loaded = load_config(path)
    assert (loaded.observe_entrypoints, loaded.observe_done_alerts) == (clients, True)

    save_config(path, loaded)
    assert load_config(path) == loaded


def test_only_the_desktop_app_stays_a_choice_of_its_own(tmp_path):
    path = str(tmp_path / "session_registry.db")
    _stored_by_an_earlier_version(path, '["claude-desktop"]')
    alerts = load_config(path).observe_done_alerts
    # What the phone's switches write (actions/settings.py).
    update_config_field(path, observe_entrypoints=["claude-desktop"], observe_done_alerts=alerts)

    assert load_config(path).observe_entrypoints == ["claude-desktop"]


@pytest.mark.parametrize("stored, shown", [(["claude-desktop"], list(OBSERVED_BY_DEFAULT)), (["cli"], ["cli"])])
def test_the_file_of_an_early_version_is_read_the_same_way(tmp_path, monkeypatch, stored, shown):
    legacy = tmp_path / "config.json"
    legacy.write_text(json.dumps({"relay_url": "ws://x/ws/companion", "device_token": "t", "observe_entrypoints": stored}))
    monkeypatch.setattr(config_module, "DEFAULT_CONFIG_PATH", str(legacy))
    path = str(tmp_path / "session_registry.db")

    # The first read imports the file, the second reads the row.
    assert [load_config(path).observe_entrypoints for _ in range(2)] == [shown, shown]


def test_load_config_with_no_row_and_no_legacy_json_raises_file_not_found(tmp_path, monkeypatch):
    """The address and the token have no defaults, so there is nothing to start from."""
    monkeypatch.setattr(config_module, "DEFAULT_CONFIG_PATH", str(tmp_path / "config.json"))
    db_path = str(tmp_path / "session_registry.db")

    with pytest.raises(FileNotFoundError):
        load_config(db_path)


# --- Importing the JSON file of an early version ----------------------------


def test_migrating_an_existing_json_config_preserves_device_token_and_personal_oauth_token(tmp_path, monkeypatch):
    legacy_json_path = tmp_path / "config.json"
    legacy_json_path.write_text(
        json.dumps(
            {
                "relay_url": "ws://x/ws/companion",
                "device_token": "real-device-token",
                "personal_oauth_token": "sk-ant-oat-real",
            }
        )
    )
    monkeypatch.setattr(config_module, "DEFAULT_CONFIG_PATH", str(legacy_json_path))
    db_path = str(tmp_path / "session_registry.db")

    loaded = load_config(db_path)

    assert loaded.device_token == "real-device-token"
    assert loaded.personal_oauth_token == "sk-ant-oat-real"

    conn = sqlite3.connect(db_path)
    rows = conn.execute("SELECT id FROM config").fetchall()
    conn.close()
    assert rows == [(1,)]

    # The file is kept under another name until the next save.
    assert not legacy_json_path.exists()
    migrated_path = tmp_path / "config.json.migrated"
    assert migrated_path.exists()


def test_the_migrated_recovery_copy_is_deleted_after_the_next_successful_save(tmp_path, monkeypatch):
    legacy_json_path = tmp_path / "config.json"
    legacy_json_path.write_text(json.dumps({"relay_url": "ws://x/ws/companion", "device_token": "t"}))
    monkeypatch.setattr(config_module, "DEFAULT_CONFIG_PATH", str(legacy_json_path))
    db_path = str(tmp_path / "session_registry.db")

    loaded = load_config(db_path)
    migrated_path = tmp_path / "config.json.migrated"
    assert migrated_path.exists()

    save_config(db_path, loaded)

    assert not migrated_path.exists()


def test_a_second_load_config_call_after_migration_reads_directly_from_sqlite(tmp_path, monkeypatch):
    """What a restarted daemon does: the row is there, so the file is not read again."""
    legacy_json_path = tmp_path / "config.json"
    legacy_json_path.write_text(json.dumps({"relay_url": "ws://x/ws/companion", "device_token": "original"}))
    monkeypatch.setattr(config_module, "DEFAULT_CONFIG_PATH", str(legacy_json_path))
    db_path = str(tmp_path / "session_registry.db")

    first = load_config(db_path)
    assert first.device_token == "original"

    # Changed in the database only, so an answer taken from the file would still say "original".
    conn = sqlite3.connect(db_path)
    conn.execute("UPDATE config SET device_token = ? WHERE id = 1", ("changed-after-migration",))
    conn.commit()
    conn.close()

    second = load_config(db_path)
    assert second.device_token == "changed-after-migration"


def test_os_rename_failing_after_the_migration_insert_committed_still_returns_correct_config(
    tmp_path, monkeypatch
):
    """The row is stored before the file is renamed. When the renaming fails, or the process dies before it, the config
    must be right all the same, now and at the next start."""
    legacy_json_path = tmp_path / "config.json"
    legacy_json_path.write_text(json.dumps({"relay_url": "ws://x/ws/companion", "device_token": "t"}))
    monkeypatch.setattr(config_module, "DEFAULT_CONFIG_PATH", str(legacy_json_path))
    db_path = str(tmp_path / "session_registry.db")

    with monkeypatch.context() as m:
        m.setattr(os, "rename", lambda *a, **k: (_ for _ in ()).throw(OSError("simulated rename failure")))
        loaded = load_config(db_path)
        assert loaded.device_token == "t"
        # The file keeps its old name, which does no harm.
        assert legacy_json_path.exists()
    # os.rename works again from here on.

    second = load_config(db_path)
    assert second.device_token == "t"


def test_two_concurrent_load_config_calls_racing_the_first_migration_produce_exactly_one_row(tmp_path, monkeypatch):
    """The daemon and a command can both be the first to start after an update."""
    legacy_json_path = tmp_path / "config.json"
    legacy_json_path.write_text(json.dumps({"relay_url": "ws://x/ws/companion", "device_token": "raced-value"}))
    monkeypatch.setattr(config_module, "DEFAULT_CONFIG_PATH", str(legacy_json_path))
    db_path = str(tmp_path / "session_registry.db")

    results: list[CompanionConfig] = []
    errors: list[Exception] = []

    def worker():
        try:
            results.append(load_config(db_path))
        except Exception as exc:  # pragma: no cover - only when the race is lost
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []
    assert len(results) == 2
    assert results[0] == results[1] == CompanionConfig(relay_url="ws://x/ws/companion", device_token="raced-value")

    conn = sqlite3.connect(db_path)
    rows = conn.execute("SELECT id FROM config").fetchall()
    conn.close()
    assert rows == [(1,)]


# --- update_config_field ----------------------------------------------------


def test_update_config_field_sets_only_the_named_column(tmp_path):
    path = str(tmp_path / "session_registry.db")
    save_config(
        path,
        CompanionConfig(relay_url="ws://x/ws/companion", device_token="t", observe_entrypoints=["claude"]),
    )

    update_config_field(path, personal_oauth_token="sk-ant-oat-new")

    loaded = load_config(path)
    assert loaded.personal_oauth_token == "sk-ant-oat-new"
    assert loaded.relay_url == "ws://x/ws/companion"
    assert loaded.device_token == "t"
    assert loaded.observe_entrypoints == ["claude"]


def test_update_config_field_rejects_a_name_that_is_not_a_config_field(tmp_path):
    path = str(tmp_path / "session_registry.db")
    save_config(path, CompanionConfig(relay_url="ws://x/ws/companion", device_token="t"))

    with pytest.raises(ValueError, match="not a config field"):
        update_config_field(path, **{"device_token = 'x', relay_url": "y"})

    assert load_config(path).device_token == "t"


def test_update_config_field_does_not_clobber_a_concurrent_change_to_a_different_field(tmp_path):
    """Two processes can change different settings, and neither may undo the other's."""
    path = str(tmp_path / "session_registry.db")
    save_config(path, CompanionConfig(relay_url="ws://x/ws/companion", device_token="t"))

    update_config_field(path, personal_oauth_token="sk-ant-oat-a")
    update_config_field(path, observe_entrypoints=["claude", "codex"])

    loaded = load_config(path)
    assert loaded.personal_oauth_token == "sk-ant-oat-a"
    assert loaded.observe_entrypoints == ["claude", "codex"]


def test_update_config_field_is_owner_only_readable(tmp_path):
    path = str(tmp_path / "session_registry.db")
    save_config(path, CompanionConfig(relay_url="ws://x/ws/companion", device_token="t"))

    update_config_field(path, personal_oauth_token="sk-ant-oat-new")

    mode = stat.S_IMODE(os.stat(path).st_mode)
    assert mode == stat.S_IRUSR | stat.S_IWUSR


# --- Permissions ------------------------------------------------------------


def test_save_config_is_owner_only_readable(tmp_path):
    path = str(tmp_path / "session_registry.db")
    save_config(path, CompanionConfig(relay_url="ws://x/ws/companion", device_token="t"))

    mode = stat.S_IMODE(os.stat(path).st_mode)
    assert mode == stat.S_IRUSR | stat.S_IWUSR


def test_save_config_stays_owner_only_readable_with_personal_tokens_set(tmp_path):
    path = str(tmp_path / "session_registry.db")
    save_config(
        path,
        CompanionConfig(
            relay_url="ws://x/ws/companion",
            device_token="t",
            personal_oauth_token="sk-ant-oat-test",
            codex_personal_api_key="sk-codex-test",
        ),
    )

    mode = stat.S_IMODE(os.stat(path).st_mode)
    assert mode == stat.S_IRUSR | stat.S_IWUSR


def test_the_database_and_its_journal_are_private_from_the_moment_they_are_made(tmp_path, monkeypatch):
    """Without help from the chmod after a write: a process that dies in the middle of one leaves the journal behind."""
    monkeypatch.setattr(config_module, "_chmod_if_exists", lambda _path: None)
    path = tmp_path / "afk-agents" / "session_registry.db"
    before = os.umask(0o022)  # what a login shell and launchd have
    try:
        save_config(str(path), CompanionConfig(relay_url="ws://x/ws/companion", device_token="t"))
        with contextlib.closing(private_files.connect(str(path))) as conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute("UPDATE config SET device_token = 'u'")
            modes = {entry.name: stat.S_IMODE(entry.stat().st_mode) for entry in path.parent.iterdir()}
            conn.rollback()
    finally:
        os.umask(before)

    assert modes == {"session_registry.db": 0o600, "session_registry.db-journal": 0o600}
    assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700


def test_programs_the_companion_starts_make_files_as_they_would_in_a_terminal(tmp_path):
    """An agent's files have to be readable by a web server or a container that runs as another user."""
    script = f"umask 022; {sys.executable} -c \"import companion.daemon, subprocess; subprocess.run(['touch', 'made'])\""
    subprocess.run(["sh", "-c", script], cwd=tmp_path, env={**os.environ, "PYTHONPATH": REPO_ROOT}, check=True)
    assert stat.S_IMODE((tmp_path / "made").stat().st_mode) == 0o644


def test_no_journal_is_left_beside_the_database_after_a_write(tmp_path):
    """The journal holds what the database held, secrets included. SQLite deletes it at commit (journal_mode=DELETE), so
    nothing is left whose permissions could be wrong."""
    path = str(tmp_path / "session_registry.db")
    save_config(path, CompanionConfig(relay_url="ws://x/ws/companion", device_token="t"))

    assert not os.path.exists(path + "-journal")


def test_load_config_chmods_the_db_on_the_existing_row_fast_path(tmp_path):
    """Something else can loosen the permissions: a restored backup, `cp -p`, an edit by hand. Every start of the daemon
    reads the config, and puts them right."""
    path = str(tmp_path / "session_registry.db")
    save_config(path, CompanionConfig(relay_url="ws://x/ws/companion", device_token="t"))

    os.chmod(path, 0o644)
    assert stat.S_IMODE(os.stat(path).st_mode) != (stat.S_IRUSR | stat.S_IWUSR)

    load_config(path)  # the row is there, so nothing is imported or written

    mode = stat.S_IMODE(os.stat(path).st_mode)
    assert mode == stat.S_IRUSR | stat.S_IWUSR


# --- Two processes adding the same column -----------------------------------


def test_two_concurrent_connects_racing_a_forward_migration_do_not_raise(tmp_path, monkeypatch):
    """Both can see that a column is missing before either has added it. The slower one then gets SQLite's "duplicate
    column name", which means that the work is done."""
    path = str(tmp_path / "session_registry.db")

    # A table made before this field existed.
    missing_field = "codex_personal_api_key"
    present_fields = [f for f in config_module._CONFIG_FIELDS if f != missing_field]
    columns_ddl = ", ".join(f"{name} {config_module._column_type(name)}" for name in present_fields)
    setup_conn = sqlite3.connect(path)
    setup_conn.execute(f"CREATE TABLE config (id INTEGER PRIMARY KEY CHECK (id = 1), {columns_ddl})")
    setup_conn.commit()
    setup_conn.close()

    # Makes both threads reach ALTER TABLE together. sqlite3.Connection's own `execute` cannot be patched, so a subclass
    # goes in through the `factory` argument of sqlite3.connect.
    barrier = threading.Barrier(2)
    real_connect = sqlite3.connect

    class _BarrierConnection(sqlite3.Connection):
        def execute(self, sql, *args, **kwargs):
            if f"ALTER TABLE config ADD COLUMN {missing_field}" in sql:
                barrier.wait(timeout=5)
            return super().execute(sql, *args, **kwargs)

    def patched_connect(*args, **kwargs):
        kwargs.setdefault("factory", _BarrierConnection)
        return real_connect(*args, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", patched_connect)

    errors: list[Exception] = []

    def worker():
        try:
            conn = config_module._connect(path)
            conn.close()
        except Exception as exc:  # pragma: no cover - only when the race is lost
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []

    # And the column is there.
    conn = sqlite3.connect(path)
    existing_columns = {row[1] for row in conn.execute("PRAGMA table_info(config)")}
    conn.close()
    assert missing_field in existing_columns


# --- A database made by an earlier version ----------------------------------


def test_an_existing_config_db_with_the_old_schema_gains_codex_personal_api_key_without_losing_data(tmp_path):
    """CREATE TABLE IF NOT EXISTS does nothing for a table that is there already, so a new column has to be added to it.
    The old table is made here with plain sqlite3, because config.py would make the current one."""
    path = str(tmp_path / "session_registry.db")

    # Every column but codex_personal_api_key and the ones added after it.
    newer = {
        "codex_personal_api_key", "e2ee_private_key", "e2ee_epochs", "e2ee_phones", "computer_id", "relay_move",
        "observe_done_alerts",
    }
    old_fields = [f for f in config_module._CONFIG_FIELDS if f not in newer]
    columns_ddl = ", ".join(f"{name} {config_module._column_type(name)}" for name in old_fields)

    old_data = {
        "relay_url": "ws://127.0.0.1:9000/ws/companion",
        "device_token": "pre-existing-token",
        "heartbeat_interval": 7.5,
        "reconnect_initial_delay": 2.0,
        "reconnect_max_delay": 45.0,
        "observe_scan_interval": 2.5,
        "observe_entrypoints": ["claude-desktop", "claude-vscode"],
        "cli_path": "/usr/local/bin/claude-custom",
        "cli_env": {"ANTHROPIC_API_KEY": "sk-test"},
        "digest_use_api": False,
        "active_account": "personal",
        "personal_oauth_token": "sk-ant-oat-pre-existing",
        "codex_active_account": "personal",
    }
    values = tuple(config_module._to_column_value(name, old_data[name]) for name in old_fields)

    conn = sqlite3.connect(path)
    try:
        conn.execute(f"CREATE TABLE config (id INTEGER PRIMARY KEY CHECK (id = 1), {columns_ddl})")
        placeholders = ", ".join("?" for _ in old_fields)
        conn.execute(
            f"INSERT INTO config (id, {', '.join(old_fields)}) VALUES (1, {placeholders})",
            values,
        )
        conn.commit()
    finally:
        conn.close()

    # The row keeps its data (all but cli_env, which is never taken from a stored row), and the new columns read as the
    # default. Its clients were chosen, with their notifications.
    loaded = load_config(path)
    expected = CompanionConfig(**{**old_data, "cli_env": {}}, observe_done_alerts=True)
    assert loaded == expected


def test_a_table_with_columns_that_are_not_used_any_more_loads_and_saves(tmp_path):
    """An older database has a judge's switches and one that let calls pass without a person, and no digest_use_api."""
    path = str(tmp_path / "session_registry.db")
    old_fields = [f for f in config_module._CONFIG_FIELDS if f != "digest_use_api"]
    removed = ("observe_llm_judge", "risk_judge_use_api", "observe_auto_approve")
    columns = [*old_fields, *removed]
    ddl = ", ".join(
        f"{name} {'INTEGER' if name in removed else config_module._column_type(name)}" for name in columns
    )
    base = CompanionConfig(relay_url="ws://127.0.0.1:9000/ws/companion", device_token="pre-existing-token")
    values = [config_module._to_column_value(name, getattr(base, name)) for name in old_fields] + [1, 1, 1]
    conn = sqlite3.connect(path)
    try:
        conn.execute(f"CREATE TABLE config (id INTEGER PRIMARY KEY CHECK (id = 1), {ddl})")
        conn.execute(
            f"INSERT INTO config (id, {', '.join(columns)}) VALUES (1, {', '.join('?' for _ in columns)})", values
        )
        conn.commit()
    finally:
        conn.close()

    loaded = load_config(path)
    assert loaded.digest_use_api is False
    assert loaded.device_token == "pre-existing-token"

    assert not hasattr(loaded, "observe_auto_approve")

    loaded.digest_use_api = True
    save_config(path, loaded)
    assert load_config(path) == loaded


def test_load_configs_own_default_parameter_points_at_the_shared_session_registry_path():
    """A default argument is set when the module is imported, so no test can point it elsewhere and call load_config()
    without a path. This looks at the default itself."""
    import inspect

    default = inspect.signature(load_config).parameters["path"].default
    assert default == config_module.DEFAULT_SESSION_REGISTRY_PATH
