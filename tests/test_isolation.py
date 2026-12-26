"""Running these tests on a computer that uses the companion must leave that companion alone."""
from __future__ import annotations

import asyncio
import os

from companion import daemon as daemon_module
from companion import account_folders, agent_accounts, login_identity, projects
from companion.adapters import observe_adapter
from companion.config import CompanionConfig
from companion.daemon import CompanionDaemon
from companion.tests.conftest import REAL_FOLDER


def test_no_default_path_is_the_installed_companions():
    for path in (
        daemon_module.DEFAULT_STATUS_SOCKET_PATH,
        daemon_module.DEFAULT_SESSION_REGISTRY_PATH,
        projects.DEFAULT_RECENTS_PATH,
        observe_adapter.DEFAULT_SOCKET_PATH,
    ):
        assert not path.startswith(REAL_FOLDER), path


def test_no_account_of_this_computer_is_in_reach():
    home = os.path.expanduser("~")
    for path in (
        agent_accounts.DEFAULT_ACCOUNTS_DIR,
        account_folders.USUAL_CLAUDE_DIR,
        account_folders.USUAL_CODEX_DIR,
        login_identity.DEFAULT_LOGIN_FILE,
    ):
        assert not path.startswith(home + os.sep + "."), path


async def test_a_daemon_given_no_paths_starts_away_from_the_installed_one():
    before = set(os.listdir(REAL_FOLDER)) if os.path.isdir(REAL_FOLDER) else set()
    daemon = CompanionDaemon(CompanionConfig(relay_url="ws://127.0.0.1:9/ws/companion", device_token="t"))
    assert not daemon.status_socket_path.startswith(REAL_FOLDER)
    assert not daemon.observe_adapter.socket_path.startswith(REAL_FOLDER)
    assert not daemon.config_path.startswith(REAL_FOLDER)
    await daemon.status_server.start()
    await asyncio.sleep(0)
    await daemon.status_server.stop()
    after = set(os.listdir(REAL_FOLDER)) if os.path.isdir(REAL_FOLDER) else set()
    assert after == before
