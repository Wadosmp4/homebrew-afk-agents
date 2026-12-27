from __future__ import annotations

import os
import pwd
import shutil
import socket
import tempfile
from pathlib import Path

import pytest

from companion import private_files


@pytest.mark.parametrize("place", [".config/afk-agents", ".config/afk-agents/x/y", ".claude/afk-agents"])
def test_no_test_gets_at_the_files_of_the_companion_this_person_uses(place, monkeypatch, tmp_path):
    """A daemon started outside of the fixtures would take over its sockets, and then it is cut off without a word. HOME is
    no way around it, and neither is a link."""
    real = os.path.join(pwd.getpwuid(os.getuid()).pw_dir, place)
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / "link").symlink_to(real)
    for path in (real, str(tmp_path / "link")):
        with pytest.raises(RuntimeError, match="a test wants to use"):
            private_files.make_folder(path)
        with pytest.raises(RuntimeError, match="a test wants to use"):
            private_files.connect(os.path.join(path, "session_registry.db"))
    private_files.make_folder(str(tmp_path / place))


def test_nor_at_the_lock_the_accounts_and_the_settings(monkeypatch, tmp_path):
    from companion import account_folders, single_instance
    from companion.agent_accounts import CLAUDE, FOLDER, AgentAccount
    from companion.question_hook import QuestionSwitch

    home = pwd.getpwuid(os.getuid()).pw_dir
    config, settings = os.path.join(home, ".config/afk-agents/session_registry.db"), os.path.join(home, ".claude/settings.json")
    account = AgentAccount("claude-9", CLAUDE, FOLDER, "x", os.path.join(home, ".afk-agents/accounts/claude-9"))
    switch = QuestionSwitch(settings, str(tmp_path / "hooks.sock"))
    for reach in (
        lambda: single_instance.hold(config, wait=False),
        lambda: single_instance.is_running(config),
        lambda: account_folders.prepare(account),
        lambda: account_folders.forget_person(account),
        lambda: account_folders.remove_tools(account),
        lambda: switch.turn(True),
        lambda: switch.turn(False),
        switch.is_on,
    ):
        with pytest.raises(RuntimeError, match="a test wants to use"):
            reach()


def _a_socket_at(path) -> socket.socket:
    """As another companion has it open."""
    other = socket.socket(socket.AF_UNIX)
    other.bind(str(path))
    other.listen()
    return other


@pytest.fixture
def short():
    """A socket's path may only be about 100 characters long."""
    folder = tempfile.mkdtemp(prefix="afk-", dir="/tmp")
    yield Path(folder)
    shutil.rmtree(folder, ignore_errors=True)


@pytest.fixture(params=["status", "hooks"])
def server(request, short, tmp_path):
    from companion.adapters.observe_adapter import ObserveAdapter
    from companion.status_socket import StatusSocketServer

    path = str(short / "x.sock")
    if request.param == "status":
        return StatusSocketServer(path, lambda: None)
    return ObserveAdapter(projects_dir=str(tmp_path / "p"), codex_sessions_dir=str(tmp_path / "c"), socket_path=path)


async def test_one_that_never_started_leaves_the_socket_of_another(server, short, monkeypatch):
    """The start was refused, and what follows is the same clean-up as at any end."""
    other = _a_socket_at(short / "x.sock")
    monkeypatch.setattr(private_files, "make_folder", lambda path: (_ for _ in ()).throw(RuntimeError("refused")))
    with pytest.raises(RuntimeError, match="refused"):
        await server.start()
    await server.stop()
    assert (short / "x.sock").is_socket()
    other.close()


async def test_nor_does_one_whose_place_another_has_taken_since(server, short):
    """Two companions on one computer: the later one makes the socket anew, and the first one ends."""
    await server.start()
    (short / "x.sock").unlink()
    other = _a_socket_at(short / "x.sock")
    await server.stop()
    assert (short / "x.sock").is_socket()
    other.close()


async def test_one_that_ends_takes_its_own_along(server, short):
    await server.start()
    assert (short / "x.sock").is_socket()
    await server.stop()
    assert not (short / "x.sock").exists()
    await server.stop()  # twice is no fault


async def test_a_daemon_that_is_told_nothing_does_not_start_in_a_test(monkeypatch):
    from companion import daemon as daemon_module
    from companion.config import CompanionConfig
    from companion.status_socket import StatusSocketServer

    real = os.path.join(pwd.getpwuid(os.getuid()).pw_dir, ".config", "afk-agents", "status.sock")
    before = os.path.lexists(real) and os.lstat(real).st_ino
    monkeypatch.setattr(daemon_module, "DEFAULT_STATUS_SOCKET_PATH", real)
    daemon = daemon_module.CompanionDaemon(CompanionConfig(relay_url="ws://127.0.0.1:1/ws/companion", device_token="t"))
    server = StatusSocketServer(daemon.status_socket_path, lambda: None)
    with pytest.raises(RuntimeError, match="a test wants to use"):
        await server.start()
    await server.stop()
    # And the whole of it, up to its last clean-up.
    with pytest.raises(RuntimeError, match="a test wants to use"):
        await daemon.run()
    assert (os.path.lexists(real) and os.lstat(real).st_ino) == before
