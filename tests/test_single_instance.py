"""One companion per config: a second copy says so at a terminal, and waits when it is the background service."""
from __future__ import annotations

import errno
import fcntl
import os
import signal
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from companion import daemon as daemon_module
from companion import single_instance
from companion.config import CompanionConfig, save_config

HOLD = (
    "import sys, time; from companion import single_instance; "
    "lock = single_instance.hold(sys.argv[1], wait=False); print('held', flush=True); time.sleep(60)"
)


@pytest.fixture
def config_path(tmp_path):
    path = str(tmp_path / "session_registry.db")
    save_config(path, CompanionConfig(relay_url="ws://127.0.0.1:1/ws/companion", device_token="t"))
    return path


@pytest.fixture
def other_copy(config_path):
    """Another process that holds the lock, as a running companion does."""
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    process = subprocess.Popen(
        [sys.executable, "-c", HOLD, config_path], stdout=subprocess.PIPE, text=True, env={**os.environ, "PYTHONPATH": root}
    )
    assert process.stdout.readline() == "held\n"
    yield process
    process.kill()
    process.wait()
    process.stdout.close()


class _Daemon:
    """Stands in for CompanionDaemon, so that `main` runs without a relay or a session."""

    started: list[bool] = []
    asks_the_shell: list[bool] = []

    def __init__(self, config, *, config_path, status_socket_path, login_path):
        self.config_path = config_path
        _Daemon.asks_the_shell.append(login_path is not None)

    async def run(self):
        _Daemon.started.append(single_instance.is_running(self.config_path))

    def stop(self):
        pass


@pytest.fixture
def run_main(monkeypatch, config_path):
    _Daemon.started, _Daemon.asks_the_shell = [], []
    monkeypatch.setattr(daemon_module, "CompanionDaemon", _Daemon)

    def run(*, terminal: bool):
        monkeypatch.setattr(daemon_module.sys, "stdin", SimpleNamespace(isatty=lambda: terminal))
        daemon_module.main(config_path)

    return run


@pytest.mark.parametrize("terminal", [True, False])
def test_the_only_copy_starts_and_holds_the_lock_while_it_runs(run_main, terminal):
    run_main(terminal=terminal)

    assert _Daemon.started == [True]


@pytest.mark.parametrize("terminal", [True, False])
def test_only_the_service_asks_the_shell_where_programs_are(run_main, terminal):
    """At a terminal PATH is the user's already, with whatever they changed in that window."""
    run_main(terminal=terminal)

    assert _Daemon.asks_the_shell == [not terminal]


def test_a_second_copy_at_a_terminal_says_so_and_fails(run_main, other_copy, capsys):
    with pytest.raises(SystemExit) as stopped:
        run_main(terminal=True)

    assert "already running" in str(stopped.value.code) and "brew services stop afk-agents" in str(stopped.value.code)
    assert _Daemon.started == []


def test_the_service_waits_for_the_other_copy_even_one_that_was_killed(run_main, other_copy, monkeypatch, caplog):
    real_flock = fcntl.flock

    def flock(handle, operation):
        if operation == fcntl.LOCK_EX:  # about to wait
            other_copy.send_signal(signal.SIGKILL)
        return real_flock(handle, operation)

    monkeypatch.setattr(single_instance.fcntl, "flock", flock)
    with caplog.at_level("WARNING"):
        run_main(terminal=False)

    assert _Daemon.started == [True]
    assert "waiting for it to stop" in caplog.text


def test_an_agent_that_outlives_the_companion_does_not_keep_the_lock(config_path):
    lock = single_instance.hold(config_path, wait=False)
    agent = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], close_fds=False)
    try:
        time.sleep(0.2)
        lock.close()
        assert single_instance.is_running(config_path) is False
    finally:
        agent.kill()
        agent.wait()


def test_two_configs_on_one_computer_are_two_companions(config_path, other_copy, tmp_path):
    lock = single_instance.hold(str(tmp_path / "dev" / "session_registry.db"), wait=False)

    assert lock is not None
    lock.close()


def test_a_disk_without_locks_does_not_keep_the_companion_from_running(config_path, monkeypatch):
    def unsupported(handle, operation):
        raise OSError(errno.EOPNOTSUPP, "not supported")

    monkeypatch.setattr(single_instance.fcntl, "flock", unsupported)

    assert single_instance.hold(config_path, wait=False) is None
    assert single_instance.is_running(config_path) is False


def test_asking_whether_it_runs_leaves_no_file_behind(tmp_path):
    assert single_instance.is_running(str(tmp_path / "session_registry.db")) is False
    assert list(tmp_path.iterdir()) == []
