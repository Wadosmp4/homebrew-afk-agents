"""The daemon starts using a new relay token only once it is saved, so a restart can never lock the computer out."""
from __future__ import annotations

import asyncio
import http.client

import pytest

from companion import daemon as daemon_module
from companion import secret_store
from companion.config import CompanionConfig, load_config, save_config
from companion.daemon import CompanionDaemon
from companion.token_rotation import request_next_token

RELAY = "wss://relay.example/ws/companion"


@pytest.fixture
def daemon(tmp_path):
    path = str(tmp_path / "session_registry.db")
    config = CompanionConfig(relay_url=RELAY, device_token="old-token")
    save_config(path, config)
    return CompanionDaemon(config, config_path=path, status_socket_path=str(tmp_path / "s"))


def _offer(monkeypatch, answer):
    def fake(url, token):
        assert (url, token) == (RELAY, "old-token")
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(daemon_module, "request_next_token", fake)


def test_a_new_token_is_saved_then_used(daemon, monkeypatch):
    _offer(monkeypatch, "new-token")
    asyncio.run(daemon._rotate_token_once())

    assert daemon.config.device_token == "new-token"
    assert load_config(daemon.config_path).device_token == "new-token"


@pytest.mark.parametrize("answer", [None, OSError("offline"), ValueError("bad reply"), http.client.IncompleteRead(b"{")])
def test_no_offer_or_no_relay_changes_nothing(daemon, monkeypatch, answer):
    _offer(monkeypatch, answer)
    asyncio.run(daemon._rotate_token_once())

    assert daemon.config.device_token == "old-token"


def test_a_token_that_cannot_be_saved_is_not_used(daemon, monkeypatch):
    _offer(monkeypatch, "new-token")

    def refuse(*args, **kwargs):
        raise secret_store.SecretStoreError("locked")

    monkeypatch.setattr(daemon_module, "update_config_field", refuse)
    asyncio.run(daemon._rotate_token_once())

    assert daemon.config.device_token == "old-token"


def test_a_token_that_does_not_read_back_is_not_used(daemon, monkeypatch):
    _offer(monkeypatch, "new-token")
    monkeypatch.setattr(daemon_module, "update_config_field", lambda *a, **k: None)
    asyncio.run(daemon._rotate_token_once())

    assert daemon.config.device_token == "old-token"


def test_the_token_is_never_sent_to_an_unencrypted_remote_address():
    with pytest.raises(ValueError):
        request_next_token("ws://relay.example/ws/companion", "old-token")
