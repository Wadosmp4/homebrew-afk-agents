"""Where the background service looks for programs (companion/login_path.py), and that a session gets the same.

The shells here are small scripts in the test's own folder. No test asks the shell of whoever runs it."""
from __future__ import annotations

import asyncio
import os
import shutil
import time

import pytest

from companion import login_path
from companion.adapters.observe_adapter import ObserveAdapter
from companion.config import CompanionConfig
from companion.daemon import CompanionDaemon
from companion.login_path import LoginPath
from companion.tests.test_sdk_adapter import _StubCli

SERVICE_PATH = "/usr/bin:/bin:/usr/sbin:/sbin"


@pytest.fixture(autouse=True)
def service_path(monkeypatch, tmp_path):
    """As launchd starts a service, on a computer whose only usual folder is one of the test's."""
    monkeypatch.setenv("PATH", SERVICE_PATH)
    usual = tmp_path / "homebrew"
    usual.mkdir()
    monkeypatch.setattr(login_path, "_usual_folders", lambda: [str(usual)])
    return str(usual)


def _program(folder, name: str, script: str) -> str:
    folder.mkdir(exist_ok=True)
    path = folder / name
    path.write_text(f"#!/bin/sh\n{script}\n")
    path.chmod(0o755)
    return str(path)


def _shell(tmp_path, startup_file: str) -> str:
    """A shell called as `shell -l -i -c <command>`, that first runs `startup_file`."""
    return _program(tmp_path, "shell", f'{startup_file}\neval "$4"')


async def _adopted(shell: str, time_limit: float = 5.0) -> list[str]:
    path = LoginPath(shell, time_limit)
    path.begin()
    await path.ready()
    return os.environ["PATH"].split(":")


@pytest.mark.asyncio
async def test_programs_are_found_where_a_terminal_finds_them(tmp_path, service_path):
    nvm = tmp_path / "nvm"
    claude = _program(nvm, "claude", "true")
    assert shutil.which("claude") is None or not shutil.which("claude").startswith(str(tmp_path))

    folders = await _adopted(_shell(tmp_path, f'echo "Welcome back"\nexport PATH="{nvm}:$PATH"\necho no newline'))

    assert folders == [str(nvm), *SERVICE_PATH.split(":"), service_path]
    assert shutil.which("claude") == claude


@pytest.mark.asyncio
async def test_a_folder_only_the_service_was_given_stays_in_front(tmp_path, monkeypatch, service_path):
    monkeypatch.setenv("PATH", f"/chosen:{SERVICE_PATH}")

    folders = await _adopted(_shell(tmp_path, 'PATH="/from/profile:/usr/bin:relative::/bin"'))

    assert folders == ["/chosen", "/usr/sbin", "/sbin", "/from/profile", "/usr/bin", "/bin", service_path]


@pytest.mark.asyncio
@pytest.mark.parametrize("startup_file", ["sleep 60", "exit 1", "unset PATH", "exec /usr/bin/true"])
async def test_a_shell_that_does_not_answer_leaves_the_usual_folders(tmp_path, service_path, startup_file):
    started = time.monotonic()

    folders = await _adopted(_shell(tmp_path, startup_file), time_limit=0.5)

    assert folders == [*SERVICE_PATH.split(":"), service_path]
    assert time.monotonic() - started < 5


@pytest.mark.asyncio
async def test_a_shell_that_is_not_there_leaves_the_usual_folders(tmp_path, service_path):
    assert await _adopted(str(tmp_path / "no-such-shell")) == [*SERVICE_PATH.split(":"), service_path]


@pytest.mark.asyncio
async def test_a_program_the_startup_files_leave_running_is_not_waited_for(tmp_path):
    started = time.monotonic()

    folders = await _adopted(_shell(tmp_path, 'sleep 3 &\nPATH="/from/profile:$PATH"'), time_limit=10)

    assert folders[0] == "/from/profile"
    assert time.monotonic() - started < 2


@pytest.mark.asyncio
async def test_stopping_does_not_wait_for_the_shell(tmp_path):
    path = LoginPath(_shell(tmp_path, "sleep 60"), 60)
    path.begin()
    await asyncio.sleep(0.05)

    await asyncio.wait_for(path.stop(), timeout=5)


async def _path_of_a_new_session(tmp_path, *, cli_env: dict[str, str]) -> str:
    """PATH as the Claude process of a session gets it, for one started while the shell is still being asked."""
    seen = tmp_path / "seen"
    stub = _StubCli(tmp_path)
    cli = _program(tmp_path / "cli", "claude", f'echo "$PATH" > "{seen}"\nexec "{stub.path}" "$@"')
    path = LoginPath(_shell(tmp_path, 'sleep 1\nPATH="/from/profile:$PATH"'))
    daemon = CompanionDaemon(
        CompanionConfig(relay_url="ws://127.0.0.1:1/ws/companion", device_token="t", cli_path=cli, cli_env=cli_env),
        observe_adapter=ObserveAdapter(projects_dir=str(tmp_path / "projects"), socket_path=str(tmp_path / "s")),
        recents_path=str(tmp_path / "recent_projects.json"),
        config_path=str(tmp_path / "companion.db"),
        login_path=path,
    )
    path.begin()
    try:
        await daemon._start_session_for_agent(None, "claude_code", cwd=str(tmp_path))
        return seen.read_text().strip()
    finally:
        await daemon.sdk_adapter.disconnect_all()


@pytest.mark.asyncio
async def test_a_session_started_right_after_the_service_has_the_whole_path(tmp_path):
    assert (await _path_of_a_new_session(tmp_path, cli_env={})).split(":")[0] == "/from/profile"


@pytest.mark.asyncio
async def test_a_path_set_for_sessions_wins(tmp_path):
    assert await _path_of_a_new_session(tmp_path, cli_env={"PATH": "/usr/bin:/bin"}) == "/usr/bin:/bin"
