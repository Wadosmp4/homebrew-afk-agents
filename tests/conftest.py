"""Shared fixtures for companion/tests/.

load_config() imports ~/.config/afk-agents/config.json when the database it is given has no config, whatever `path` was
asked for. So a test of a computer that is not set up yet would read the real login of this machine, and could use it on
the network. The first fixture points that name elsewhere; a test of the import sets its own."""
from __future__ import annotations

import os
import shutil
import tempfile

import pytest

import companion.cli as cli_module
import companion.config as config_module
import companion.daemon as daemon_module
from companion import (
    account_folders,
    account_state,
    agent_accounts,
    digest,
    login_identity,
    projects,
    secret_store,
    session_accounts,
    waiting_sessions,
)
from companion.adapters import codex_adapter, observe_adapter
from relay.settings import RelaySettings


@pytest.fixture(autouse=True)
def _isolate_default_config_path(tmp_path, monkeypatch):
    monkeypatch.setattr(config_module, "DEFAULT_CONFIG_PATH", str(tmp_path / "unused-legacy-config.json"))


@pytest.fixture(autouse=True)
def _no_real_relay_address(monkeypatch):
    """AFK_RELAY_URL may be set on this machine, and then a test that gives no address would make an account there."""
    monkeypatch.setattr(cli_module, "DEFAULT_RELAY_URL", None)


REAL_FOLDER = os.path.expanduser("~/.config/afk-agents")


@pytest.fixture(autouse=True)
def _nothing_in_the_real_folder(monkeypatch):
    """A daemon that is not told where its files go uses the folder of the companion installed on this machine. Its
    status and hook sockets are removed and made anew by whoever starts, so a test daemon would silently cut off the
    real one. The defaults a daemon falls back to are moved for the test, to a short path because a socket's may only
    be about 100 characters."""
    folder = tempfile.mkdtemp(prefix="afk-", dir="/tmp")
    for module, name in (
        (daemon_module, "DEFAULT_STATUS_SOCKET_PATH"),
        (daemon_module, "DEFAULT_SESSION_REGISTRY_PATH"),
        (observe_adapter, "DEFAULT_SOCKET_PATH"),
        (projects, "DEFAULT_RECENTS_PATH"),
    ):
        monkeypatch.setattr(module, name, os.path.join(folder, os.path.basename(getattr(module, name))))
    yield
    shutil.rmtree(folder, ignore_errors=True)


@pytest.fixture(autouse=True)
def _questions_reach_the_phone_at_once(monkeypatch):
    """In use the person at the computer gets a few seconds first."""
    monkeypatch.setattr(observe_adapter, "DEFAULT_TELL_AFTER_SECONDS", 0.0)


@pytest.fixture(autouse=True)
def _no_real_login(tmp_path, monkeypatch):
    """No test reads which account this machine is signed in to, nor asks because it changed."""
    monkeypatch.setattr(login_identity, "DEFAULT_LOGIN_FILE", str(tmp_path / "no-login.json"))
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)


@pytest.fixture(autouse=True)
def _no_real_accounts(request, tmp_path, monkeypatch):
    """No test links into the user's own set-up, makes an account's folder in their home, or asks the real programs who
    is signed in."""
    monkeypatch.setattr(agent_accounts, "DEFAULT_ACCOUNTS_DIR", str(tmp_path / "agent-accounts"))
    monkeypatch.setattr(account_folders, "USUAL_CLAUDE_DIR", str(tmp_path / "usual-claude"))
    monkeypatch.setattr(account_folders, "USUAL_CODEX_DIR", str(tmp_path / "usual-codex"))
    monkeypatch.setattr(account_state.Programs, "claude", lambda self, configured, env: None)
    monkeypatch.setattr(account_state.Programs, "codex", lambda self: None)

    def _no_claude(options):
        raise RuntimeError("a test started the real claude")

    monkeypatch.setattr(session_accounts.SessionAccounts, "_new_client", staticmethod(_no_claude))

    def _no_codex(env=None, *, key_in_memory=False):
        raise RuntimeError("a test started the real codex")

    if "test_codex_login" not in request.node.nodeid:
        # That one runs the real engine on purpose, in a folder of its own.
        monkeypatch.setattr(codex_adapter, "new_client", _no_codex)

    def _no_summary(*, prompt, options):
        raise RuntimeError("a test had the real claude write a summary")

    monkeypatch.setattr(digest, "query", _no_summary)
    # Nor does one keep this Mac from going to sleep.
    monkeypatch.setattr(waiting_sessions, "CAFFEINATE", "/usr/bin/true")


@pytest.fixture(autouse=True)
def _no_real_keychain(monkeypatch):
    """No test reads or writes the user's Keychain. Tests of the Keychain path install a fake over this."""
    monkeypatch.setattr(secret_store, "default_store", lambda path: None)


class _ReadableLink:
    """Stands in for SealedLink: the daemon tests exercise what is sent and handled, not how it is sealed.
    test_sealed_daemon.py runs the real one against a relay that accepts nothing else."""

    def __init__(self, ws):
        self.ws = ws

    def __aiter__(self):
        return self.ws.__aiter__()

    async def send(self, text):
        await self.ws.send(text)

    async def receive(self, message):
        return message

    async def send_grants(self):
        pass


@pytest.fixture(autouse=True)
def _readable_link(request, monkeypatch):
    if "sealed" in request.node.nodeid:
        return
    monkeypatch.setattr(daemon_module.CompanionDaemon, "_make_link", lambda self, ws, ack: _ReadableLink(ws))
    original = RelaySettings.__init__

    def init(self, *args, **kwargs):
        kwargs.setdefault("require_sealed", False)
        original(self, *args, **kwargs)

    monkeypatch.setattr(RelaySettings, "__init__", init)

