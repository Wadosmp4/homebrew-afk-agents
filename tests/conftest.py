"""Shared fixtures for companion/tests/.

Companion-Local Token Entry & SQLite Config plan: config.py's load_config()
falls back to reading DEFAULT_CONFIG_PATH (the legacy config.json location)
for one-time migration whenever the requested db has no config row yet -
regardless of what `path` argument was actually passed in. Without this
autouse fixture, any test that exercises that fallback (e.g. a "is this Mac
already configured yet" check, or a "no config" error-guidance path) would
silently read - and in the worst case, act on - this machine's own real
companion config at ~/.config/afk-agents/config.json, which can
mean a live network call using a real device token. Tests that want to
exercise migration explicitly monkeypatch DEFAULT_CONFIG_PATH themselves
afterward (see test_config.py), which safely overrides this default.
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile

import pytest

import companion.config as config_module
import companion.daemon as daemon_module
from companion import secret_store
from relay.settings import RelaySettings


@pytest.fixture(autouse=True)
def _isolate_default_config_path(tmp_path, monkeypatch):
    monkeypatch.setattr(config_module, "DEFAULT_CONFIG_PATH", str(tmp_path / "unused-legacy-config.json"))


REAL_FOLDER = os.path.expanduser("~/.config/afk-agents")


@pytest.fixture(autouse=True)
def _nothing_in_the_real_folder(monkeypatch):
    """A daemon that is not told where its files go uses the folder of the companion installed on this machine. Its
    status and hook sockets are removed and made anew by whoever starts, so a test daemon would silently cut off the
    real one. Every such default is moved for the test, to a short path because a socket's may only be about 100
    characters."""
    folder = tempfile.mkdtemp(prefix="afk-", dir="/tmp")
    for name, module in list(sys.modules.items()):
        if name != "companion" and not name.startswith("companion.") or name.startswith("companion.tests"):
            continue
        for attribute, value in list(vars(module).items()):
            if isinstance(value, str) and value.startswith(REAL_FOLDER + os.sep) and attribute != "DEFAULT_CONFIG_PATH":
                monkeypatch.setattr(module, attribute, folder + value[len(REAL_FOLDER):])
    yield
    shutil.rmtree(folder, ignore_errors=True)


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

