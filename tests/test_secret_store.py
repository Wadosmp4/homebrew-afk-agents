"""Secrets live in the Keychain on macOS. A fake stands in for it, so no test reads or writes a real item."""
from __future__ import annotations

import sqlite3

import pytest

from companion import config as config_module
from companion import secret_store
from companion.config import CompanionConfig, load_config, save_config, update_config_field


class FakeKeychain:
    def __init__(self):
        self.items: dict[str, str] = {}
        self.writes: list[str] = []
        self.broken_reads = False
        self.broken_writes = False

    def get(self, name):
        if self.broken_reads:
            raise secret_store.SecretStoreError("locked")
        return self.items.get(name)

    def set(self, name, value):
        if self.broken_writes:
            raise secret_store.SecretStoreError("refused")
        self.writes.append(name)
        self.items[name] = value

    def delete(self, name):
        if self.broken_writes:
            raise secret_store.SecretStoreError("refused")
        self.items.pop(name, None)


@pytest.fixture
def keychain(monkeypatch):
    fake = FakeKeychain()
    monkeypatch.setattr(secret_store, "default_store", lambda path: fake)
    return fake


@pytest.fixture
def path(tmp_path):
    return str(tmp_path / "session_registry.db")


def _new_process(monkeypatch, marker):
    """What a later start looks like to the config module."""
    monkeypatch.setattr(config_module, "PROCESS_MARKER", marker)
    config_module._loaded_secrets.clear()


def _stored_columns(path):
    with sqlite3.connect(path) as conn:
        return conn.execute(
            "SELECT device_token, personal_oauth_token, codex_personal_api_key FROM config"
        ).fetchone()


def _config(**fields):
    return CompanionConfig(relay_url="wss://relay.example/ws/companion", device_token="relay-token", **fields)


def test_a_new_config_keeps_the_file_copy_until_a_later_start_reads_the_keychain(keychain, path, monkeypatch):
    save_config(path, _config(personal_oauth_token="claude-token"))

    assert keychain.items == {"device_token": "relay-token", "personal_oauth_token": "claude-token"}
    assert _stored_columns(path)[0] == "relay-token"

    _new_process(monkeypatch, "second-start")
    loaded = load_config(path, confirm_secrets=True)

    assert (loaded.device_token, loaded.personal_oauth_token) == ("relay-token", "claude-token")
    assert _stored_columns(path) == ("", None, None)
    with open(path, "rb") as f:
        raw = f.read()
    assert b"relay-token" not in raw and b"claude-token" not in raw

    _new_process(monkeypatch, "third-start")
    assert load_config(path).device_token == "relay-token"


def test_a_command_that_only_reads_does_not_remove_the_file_copy(keychain, path, monkeypatch):
    save_config(path, _config())
    _new_process(monkeypatch, "a-cli-command")

    load_config(path)

    assert _stored_columns(path)[0] == "relay-token"


def test_a_failed_keychain_write_keeps_the_file_copy(keychain, path, monkeypatch):
    keychain.broken_writes = True
    save_config(path, _config())
    _new_process(monkeypatch, "second-start")

    assert load_config(path, confirm_secrets=True).device_token == "relay-token"
    assert _stored_columns(path)[0] == "relay-token"


def test_an_unreadable_keychain_is_an_error_once_the_file_copy_is_gone(keychain, path, monkeypatch):
    save_config(path, _config())
    _new_process(monkeypatch, "second-start")
    load_config(path, confirm_secrets=True)
    keychain.broken_reads = True
    _new_process(monkeypatch, "third-start")

    with pytest.raises(secret_store.SecretStoreError):
        load_config(path, confirm_secrets=True)


def test_legacy_and_backup_copies_are_deleted_once_the_keychain_is_confirmed(keychain, tmp_path, path, monkeypatch):
    legacy = tmp_path / "config.json"
    monkeypatch.setattr(config_module, "DEFAULT_CONFIG_PATH", str(legacy))
    copies = [tmp_path / "config.json.migrated", tmp_path / "config.json.bak-old", tmp_path / "session_registry.db.bak-1"]
    save_config(path, _config())
    for copy in copies:
        copy.write_text("relay-token")
    _new_process(monkeypatch, "second-start")

    load_config(path, confirm_secrets=True)

    assert not [copy.name for copy in copies if copy.exists()]


def test_saving_an_unchanged_snapshot_does_not_overwrite_a_token_set_since(keychain, path, monkeypatch):
    save_config(path, _config(personal_oauth_token="first"))
    _new_process(monkeypatch, "daemon")
    daemon_snapshot = load_config(path, confirm_secrets=True)

    keychain.items["personal_oauth_token"] = "set-from-the-terminal"
    daemon_snapshot.observe_auto_approve = True
    save_config(path, daemon_snapshot)

    assert keychain.items["personal_oauth_token"] == "set-from-the-terminal"


def test_setting_one_token_after_the_move_writes_only_the_keychain(keychain, path, monkeypatch):
    save_config(path, _config())
    _new_process(monkeypatch, "second-start")
    load_config(path, confirm_secrets=True)

    update_config_field(path, personal_oauth_token="new-claude-token", active_account="personal")

    assert keychain.items["personal_oauth_token"] == "new-claude-token"
    assert _stored_columns(path)[1] is None
    assert load_config(path).active_account == "personal"


def test_without_a_keychain_the_config_stays_in_the_file(path, monkeypatch):
    monkeypatch.setattr(secret_store, "default_store", lambda p: None)
    save_config(path, _config())

    assert load_config(path, confirm_secrets=True).device_token == "relay-token"
    assert _stored_columns(path)[0] == "relay-token"


def test_only_the_default_config_on_a_mac_uses_the_keychain(tmp_path, monkeypatch):
    monkeypatch.undo()
    monkeypatch.setattr(secret_store.sys, "platform", "darwin")
    monkeypatch.setattr(secret_store.os.path, "exists", lambda p: True)
    default = str(tmp_path / "session_registry.db")
    monkeypatch.setattr(secret_store, "DEFAULT_SESSION_REGISTRY_PATH", default)

    assert isinstance(secret_store.default_store(default), secret_store.KeychainStore)
    assert secret_store.default_store(str(tmp_path / "another.db")) is None
    monkeypatch.setattr(secret_store.sys, "platform", "linux")
    assert secret_store.default_store(default) is None


class _Run:
    """Records each `security` call and answers like the tool does."""

    def __init__(self, answers):
        self.answers = answers
        self.calls = []

    def __call__(self, args, **kwargs):
        self.calls.append((args, kwargs.get("input")))
        returncode, stdout = self.answers.pop(0)
        return secret_store.subprocess.CompletedProcess(args, returncode, stdout=stdout, stderr="")


def test_a_secret_is_never_on_the_command_line():
    run = _Run([(0, ""), (0, "very-secret\n")])
    secret_store.KeychainStore("scope", run=run).set("device_token", "very-secret")

    assert all("very-secret" not in " ".join(args) for args, _ in run.calls)
    assert all(b"very-secret".hex() not in " ".join(args) for args, _ in run.calls)


def test_a_write_that_does_not_read_back_is_an_error():
    run = _Run([(0, ""), (0, "something-else\n")])
    with pytest.raises(secret_store.SecretStoreError):
        secret_store.KeychainStore("scope", run=run).set("device_token", "very-secret")


def test_a_missing_item_is_none_and_a_refused_read_is_an_error():
    store = secret_store.KeychainStore("scope", run=_Run([(44, ""), (51, "")]))
    assert store.get("device_token") is None
    with pytest.raises(secret_store.SecretStoreError):
        store.get("device_token")


def test_a_keychain_without_the_login_is_told_from_one_that_refuses(keychain, path, monkeypatch):
    """Pairing again cures the first, and only the first."""
    save_config(path, _config())
    _new_process(monkeypatch, "second-start")
    load_config(path, confirm_secrets=True)
    _new_process(monkeypatch, "after a keychain reset")

    keychain.items.clear()
    with pytest.raises(secret_store.SecretMissing):
        load_config(path)

    keychain.broken_reads = True
    with pytest.raises(secret_store.SecretStoreError) as refused:
        load_config(path)
    assert not isinstance(refused.value, secret_store.SecretMissing)
