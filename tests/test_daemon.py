"""Tests for companion/daemon.py.

Most run the real relay app as a live uvicorn server on localhost and connect the real CompanionDaemon over a real
websocket, so the connection and the login are not mocked.

Every daemon gets its own ObserveAdapter on tmp_path, never the default `~/.claude/projects` or hooks socket, and the
action tests get an SDKAdapter on FakeSDKClient (test_sdk_adapter.py). Nothing here starts a real `claude` or touches
the developer's own Claude Code files."""
from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Optional

import pytest
import pytest_asyncio
import uvicorn
import websockets
from claude_agent_sdk import RateLimitEvent, RateLimitInfo, SystemMessage, TaskNotificationMessage

from companion.adapters.codex_adapter import CodexAdapter
from companion.adapters.observe_adapter import KNOWN_ENTRYPOINTS, ObserveAdapter
from companion.adapters.sdk_adapter import SDKAdapter
from companion import handover
from companion.agent_accounts import CLAUDE
from companion.handover import compose_diff
from companion.config import CompanionConfig, load_config, save_config, update_config_field
from companion import daemon as daemon_module
from companion.actions import projects as project_actions
from companion.actions import sessions as session_actions
from companion.actions import settings as settings_actions
from companion.daemon import COMPANION_VERSION, CompanionDaemon
from companion.open_turns import OpenTurns
from companion import account_folders, git_status, session_registry
from companion.tests.test_codex_adapter import FakeCodexClient, _rate_limits_notification
from companion.tests.test_open_chats import write_record
from companion.tests.test_sdk_adapter import _STOP, FakeSDKClient
from companion.adapters import observe_adapter as observe_adapter_module
from companion.tests.questions import ask, decided
from relay import auth
from relay.app import create_app
from relay.settings import MIN_SUPPORTED_PHONE_VERSION


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _short_socket_path() -> str:
    # AF_UNIX paths are capped at about 104 bytes on macOS and BSD, and pytest's tmp_path is longer than that.
    return f"/tmp/rc-daemon-{uuid.uuid4().hex[:8]}.sock"


async def _start_server(app, port: int) -> uvicorn.Server:
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    server.task = asyncio.create_task(server.serve())
    while not server.started:
        await asyncio.sleep(0.01)
    return server


async def _stop_server(server: uvicorn.Server) -> None:
    server.should_exit = True
    await server.task


async def _wait_until(predicate, timeout: float = 5.0) -> None:
    async def _poll():
        while not predicate():
            await asyncio.sleep(0.01)

    await asyncio.wait_for(_poll(), timeout=timeout)


async def _connected_and_watching(daemon: CompanionDaemon) -> None:
    """Also past its first look for transcripts, which takes what it finds for history: one that a test makes while that
    still runs, as on a slow computer, would have its first lines passed over."""
    await _wait_until(lambda: daemon.state == "connected" and daemon.observe_adapter._initial_scan_done, timeout=10.0)


@pytest.fixture(autouse=True)
def _both_agents_are_signed_in(monkeypatch):
    """The other agent is offered only while it can take over."""
    from companion.account_state import SIGNED_IN, AccountChecks, AccountState

    async def signed_in(self):
        return AccountState(SIGNED_IN)

    monkeypatch.setattr(AccountChecks, "look_at_own_codex", signed_in)
    monkeypatch.setattr(AccountChecks, "look_at_own_claude", signed_in)


@pytest_asyncio.fixture
async def relay(tmp_path, pg_url):
    db_path = pg_url
    app = create_app(db_path)
    port = _free_port()
    server = await _start_server(app, port)
    yield app, port, db_path
    if not server.should_exit:
        await _stop_server(server)


@pytest_asyncio.fixture
async def companion_token(relay):
    app, _port, _db_path = relay
    device_id, token = auth.bootstrap_companion_device(app.state.db)
    # The relay needs a device_id on every phone action, naming the computer it is for. These tests have one computer,
    # so _FakePhone.send_action fills this one in when an action names none.
    _FakePhone.default_device_id = device_id
    yield token
    _FakePhone.default_device_id = None


@pytest_asyncio.fixture
async def phone_token(relay, companion_token):
    app, _port, _db_path = relay
    # broadcast_to_phones_for_account reaches only the phones on the companion's own account, so this phone has to be
    # made on that account.
    companion_device = auth.authenticate(app.state.db, companion_token, expected_kind="companion")
    _, token = auth.create_device(app.state.db, "phone", account_id=companion_device.account_id)
    return token


def _fast_config(port: int, token: str) -> CompanionConfig:
    return CompanionConfig(
        relay_url=f"ws://127.0.0.1:{port}/ws/companion",
        device_token=token,
        heartbeat_interval=0.05,
        reconnect_initial_delay=0.01,
        reconnect_max_delay=0.05,
        observe_scan_interval=0.02,
    )


def _test_observe_adapter(tmp_path) -> ObserveAdapter:
    projects_dir = tmp_path / "projects"
    projects_dir.mkdir(exist_ok=True)
    return ObserveAdapter(
        projects_dir=str(projects_dir),
        socket_path=_short_socket_path(),
        watch_poll_interval=0.02,
        tail_poll_interval=0.02,
    )


def _fake_sdk_adapter() -> tuple[SDKAdapter, dict[str, FakeSDKClient]]:
    clients: dict[str, FakeSDKClient] = {}

    def factory(options):
        client = FakeSDKClient(options)
        clients[len(clients)] = client
        return client

    return SDKAdapter(client_factory=factory), clients


def _fake_codex_adapter() -> tuple[CodexAdapter, dict[str, FakeCodexClient]]:
    """The Codex counterpart of _fake_sdk_adapter: `client_factory` stands in for AsyncCodex."""
    clients: dict[str, FakeCodexClient] = {}

    def factory():
        client = FakeCodexClient()
        clients[len(clients)] = client
        return client

    return CodexAdapter(client_factory=factory), clients


def _write_untouched_for_a_day(transcript: Path, text: str) -> None:
    """The conversation of a chat that nobody has open. The watcher follows what was written in the last hours and looks
    many times a second, so the file gets its name only when it is old."""
    fresh = transcript.with_suffix(".new")
    fresh.write_text(text)
    yesterday = time.time() - 24 * 3600
    os.utime(fresh, (yesterday, yesterday))
    fresh.rename(transcript)


async def _stop_daemon(daemon: CompanionDaemon, task: asyncio.Task) -> None:
    daemon.stop()
    await asyncio.wait_for(task, timeout=2)


async def _simulate_ungraceful_restart(daemon: CompanionDaemon, session_id: str) -> None:
    """A companion restart, seen by one session: its in-memory state is dropped without SDKAdapter.disconnect(), which
    would send session_ended, as a real restart gets no chance to do.

    The session's reader and forwarder are real tasks. They are cancelled and awaited here, because one still pending
    when the event loop closes is reported as "Task was destroyed but it is pending!", often in a later, unrelated
    test."""
    session = daemon.sdk_adapter._sessions.pop(session_id, None)
    if session is not None and session.reader_task is not None:
        session.reader_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await session.reader_task
    old_forwarder = daemon._forwarding.pop(session_id, None)
    if old_forwarder is not None:
        old_forwarder.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await old_forwarder


async def _next_sdk_session_started(phone: "_FakePhone", session_id: str) -> dict:
    """The next session_started of the session this companion runs itself.

    The transcript a restart test writes for the resume to find is also in the folder ObserveAdapter polls. It may
    announce the same file as an observed session, with a session_started of its own (mode=observe_only) under the same
    id, before or after the one the test waits for."""
    while True:
        event = await phone.next_event()
        if (
            event["type"] == "session_started"
            and event["session_id"] == session_id
            and event["data"].get("mode") == "sdk_owned"
        ):
            return event


@pytest.mark.asyncio
async def test_daemon_connects_authenticates_and_sends_heartbeats(relay, companion_token, tmp_path):
    _app, port, _db_path = relay
    daemon = CompanionDaemon(
        _fast_config(port, companion_token),
        observe_adapter=_test_observe_adapter(tmp_path),
        recents_path=str(tmp_path / "recent_projects.json"),
        config_path=str(tmp_path / "companion_config.json"),
        session_registry_path=str(tmp_path / "session_registry.db"),
    )
    task = asyncio.create_task(daemon.run())

    await _wait_until(lambda: daemon.state == "connected")
    await _wait_until(lambda: daemon.heartbeats_sent >= 2)

    await _stop_daemon(daemon, task)
    assert daemon.state == "stopped"


def _relay_that_goes_silent(listener: socket.socket) -> None:
    """Accepts each computer and then neither reads nor closes, as when the network between them is gone."""
    connections = []
    with contextlib.suppress(OSError):  # the listener was closed
        while True:
            connection, _ = listener.accept()
            connections.append(connection)  # held, or it would be closed
            request = b""
            while b"\r\n\r\n" not in request:
                request += connection.recv(4096)
            found = re.search(rb"(?i)sec-websocket-key: *(\S+)", request)
            if found is None:  # the daemon asking for its next login
                connection.close()
                continue
            key = found.group(1).decode()
            connection.sendall(
                b"HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                b"Sec-WebSocket-Accept: " + websockets.utils.accept_key(key).encode() + b"\r\n\r\n"
            )
            ack = json.dumps({"type": "ack", "device_id": "stub"}).encode()
            connection.sendall(bytes([0x81, len(ack)]) + ack)
    for connection in connections:
        connection.close()


@pytest.mark.asyncio
async def test_a_connection_that_dies_under_a_large_message_is_given_up(tmp_path, monkeypatch):
    monkeypatch.setattr(daemon_module, "HEARTBEAT_SEND_SECONDS", 0.5)
    listener = socket.create_server(("127.0.0.1", 0))
    threading.Thread(target=_relay_that_goes_silent, args=(listener,), daemon=True).start()
    daemon = CompanionDaemon(
        _fast_config(listener.getsockname()[1], "irrelevant-token"),
        observe_adapter=_test_observe_adapter(tmp_path),
        recents_path=str(tmp_path / "recent_projects.json"),
        config_path=str(tmp_path / "companion_config.json"),
        session_registry_path=str(tmp_path / "session_registry.db"),
    )
    task = asyncio.create_task(daemon.run())
    await _wait_until(lambda: daemon.state == "connected")
    dead = daemon._active_ws
    # More than the system takes in for a connection nobody reads.
    sending = asyncio.create_task(daemon._send_direct_event(dead, "s1", "file_content", content="x" * 20_000_000))
    try:
        await _wait_until(lambda: daemon._active_ws not in (dead, None), timeout=8)
    finally:
        await asyncio.wait({sending}, timeout=5)
        sending.cancel()
        listener.close()
        await asyncio.gather(sending, return_exceptions=True)
        daemon.stop()
        await asyncio.wait_for(task, timeout=8)


@pytest.mark.asyncio
async def test_connect_and_serve_reports_its_own_version_in_the_hello_payload(tmp_path):
    """The relay's version floor works on what the hello says. A bare stub relay is enough to see that; how the relay
    enforces the floor is tested in relay/tests/test_events.py."""
    received: list[dict] = []
    port = _free_port()

    async def handler(ws):
        received.append(json.loads(await ws.recv()))
        await ws.send(json.dumps({"type": "ack", "device_id": "stub"}))
        await ws.wait_closed()

    server = await websockets.serve(handler, "127.0.0.1", port)
    try:
        daemon = CompanionDaemon(
            _fast_config(port, "irrelevant-token"),
            observe_adapter=_test_observe_adapter(tmp_path),
            recents_path=str(tmp_path / "recent_projects.json"),
            config_path=str(tmp_path / "companion_config.json"),
            session_registry_path=str(tmp_path / "session_registry.db"),
        )
        task = asyncio.create_task(daemon.run())
        await _wait_until(lambda: len(received) >= 1)
        await _stop_daemon(daemon, task)
    finally:
        server.close()
        await server.wait_closed()

    assert received[0]["version"] == COMPANION_VERSION


@pytest.mark.asyncio
async def test_the_largest_message_the_relay_takes_does_not_end_the_connection(tmp_path):
    procfile = (Path(__file__).resolve().parents[2] / "Procfile").read_text()
    most_the_relay_takes = int(re.search(r"--ws-max-size (\d+)", procfile).group(1))
    answered = asyncio.Event()
    port = _free_port()

    async def handler(ws):
        await ws.recv()
        await ws.send(json.dumps({"type": "ack", "device_id": "stub"}))
        action = {"kind": "list_permission_rules", "client_action_id": "x" * most_the_relay_takes}
        await ws.send(json.dumps({"type": "action", "action": action}))
        async for raw in ws:
            if json.loads(raw).get("event", {}).get("type") == "permission_rules":
                answered.set()

    async with websockets.serve(handler, "127.0.0.1", port):
        daemon = CompanionDaemon(
            _fast_config(port, "irrelevant-token"),
            observe_adapter=_test_observe_adapter(tmp_path),
            recents_path=str(tmp_path / "recent_projects.json"),
            config_path=str(tmp_path / "companion_config.json"),
            session_registry_path=str(tmp_path / "session_registry.db"),
        )
        task = asyncio.create_task(daemon.run())
        try:
            await asyncio.wait_for(answered.wait(), timeout=5)
            assert daemon.connect_attempts == 1
        finally:
            await _stop_daemon(daemon, task)


# --- _companion_version()'s fallback chain ----------------------------------
# The test above compares the hello with COMPANION_VERSION, which comes from _companion_version() itself, so it would
# not notice a wrong answer from it. These call the function directly, one per place it can read from.


def test_companion_version_uses_installed_package_metadata_when_present(monkeypatch):
    import importlib.metadata

    from companion import daemon as daemon_module

    monkeypatch.setattr(importlib.metadata, "version", lambda name: "9.9.9")
    assert daemon_module._companion_version() == "9.9.9"


def test_companion_version_falls_back_to_pyproject_toml_when_package_not_installed(monkeypatch):
    """A source checkout that was never pip-installed, which is how this repo is developed, has no package metadata."""
    import importlib.metadata
    import pathlib

    from companion import daemon as daemon_module

    def _raise(name):
        raise importlib.metadata.PackageNotFoundError(name)

    fake_pyproject = 'other = "ignored"\nversion = "1.2.3"\nname = "afk-agents"\n'
    monkeypatch.setattr(importlib.metadata, "version", _raise)
    monkeypatch.setattr(pathlib.Path, "read_text", lambda self: fake_pyproject)
    assert daemon_module._companion_version() == "1.2.3"


def test_companion_version_is_read_from_the_afk_agents_package(monkeypatch):
    import importlib.metadata

    from companion import daemon as daemon_module

    monkeypatch.setattr(importlib.metadata, "version", lambda name: {"afk-agents": "0.7.0"}[name])
    assert daemon_module._companion_version() == "0.7.0"


def test_an_unpaired_daemon_waits_for_setup_instead_of_exiting(tmp_path):
    path = str(tmp_path / "session_registry.db")
    paired = CompanionConfig(relay_url="ws://127.0.0.1:1/ws/companion", device_token="t")
    sleeps = []

    def sleep(seconds):
        sleeps.append(seconds)
        if len(sleeps) == 2:
            save_config(path, paired)  # setup finishes while the service is waiting

    config = daemon_module.wait_for_config(path, sleep=sleep)

    assert config.relay_url == paired.relay_url
    assert sleeps == [daemon_module.SETUP_POLL_SECONDS] * 2


def test_waiting_for_setup_is_logged_once(tmp_path, caplog):
    path = str(tmp_path / "session_registry.db")
    sleeps = []

    def sleep(seconds):
        sleeps.append(seconds)
        if len(sleeps) == 5:
            save_config(path, CompanionConfig(relay_url="ws://127.0.0.1:1/ws/companion", device_token="t"))

    with caplog.at_level("INFO", logger="companion.daemon"):
        daemon_module.wait_for_config(path, sleep=sleep)

    waiting = [r for r in caplog.records if "afk-agents setup" in r.getMessage()]
    assert len(waiting) == 1


def test_a_paired_daemon_starts_without_waiting(tmp_path):
    path = str(tmp_path / "session_registry.db")
    save_config(path, CompanionConfig(relay_url="ws://127.0.0.1:1/ws/companion", device_token="t"))

    def sleep(seconds):
        raise AssertionError("a paired daemon must not wait")

    assert daemon_module.wait_for_config(path, sleep=sleep).device_token == "t"


def test_companion_version_falls_back_to_0_0_0_when_neither_source_is_available(monkeypatch):
    """A version of "0.0.0" is below every relay's floor, so a broken lookup is refused as too old rather than crashing
    every connection attempt."""
    import importlib.metadata
    import pathlib

    from companion import daemon as daemon_module

    def _raise(name):
        raise importlib.metadata.PackageNotFoundError(name)

    def _raise_os_error(self):
        raise OSError("simulated: pyproject.toml not found")

    monkeypatch.setattr(importlib.metadata, "version", _raise)
    monkeypatch.setattr(pathlib.Path, "read_text", _raise_os_error)
    assert daemon_module._companion_version() == "0.0.0"


def test_companion_version_falls_back_to_0_0_0_when_pyproject_toml_has_no_version_line(monkeypatch):
    import importlib.metadata
    import pathlib

    from companion import daemon as daemon_module

    def _raise(name):
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(importlib.metadata, "version", _raise)
    monkeypatch.setattr(pathlib.Path, "read_text", lambda self: 'name = "afk-agents"\n')
    assert daemon_module._companion_version() == "0.0.0"


@pytest.mark.asyncio
async def test_daemon_retries_with_backoff_when_relay_unreachable(tmp_path):
    unreachable_port = _free_port()  # nothing listening on it
    config = _fast_config(unreachable_port, token="does-not-matter-yet")
    daemon = CompanionDaemon(
        config,
        observe_adapter=_test_observe_adapter(tmp_path),
        recents_path=str(tmp_path / "recent_projects.json"),
        config_path=str(tmp_path / "companion_config.json"),
        session_registry_path=str(tmp_path / "session_registry.db"),
    )
    task = asyncio.create_task(daemon.run())

    await _wait_until(lambda: daemon.connect_attempts >= 3)
    assert not task.done()  # retried without crashing
    assert daemon.state in ("connecting", "reconnecting")

    await _stop_daemon(daemon, task)


@pytest.mark.asyncio
async def test_daemon_reconnects_after_relay_restart_without_losing_identity(tmp_path, pg_url):
    # Runs its own relay server, not the `relay` fixture, so that it can stop it and start it again.
    db_path = pg_url
    app = create_app(db_path)
    _, token = auth.bootstrap_companion_device(app.state.db)
    port = _free_port()

    server = await _start_server(app, port)
    daemon = CompanionDaemon(
        _fast_config(port, token),
        observe_adapter=_test_observe_adapter(tmp_path),
        recents_path=str(tmp_path / "recent_projects.json"),
        config_path=str(tmp_path / "companion_config.json"),
        session_registry_path=str(tmp_path / "session_registry.db"),
    )
    task = asyncio.create_task(daemon.run())

    await _wait_until(lambda: daemon.state == "connected")
    attempts_before = daemon.connect_attempts

    # The relay goes away in the middle of a connection.
    await _stop_server(server)
    await _wait_until(lambda: daemon.state != "connected")

    # It comes back on the same port and database, so with the same device and token.
    app2 = create_app(db_path)
    server2 = await _start_server(app2, port)
    try:
        await _wait_until(
            lambda: daemon.state == "connected" and daemon.connect_attempts > attempts_before,
            timeout=5,
        )
        assert daemon.config.device_token == token  # identity/config preserved
    finally:
        await _stop_daemon(daemon, task)
        await _stop_server(server2)


def test_a_version_floor_this_companion_already_meets_is_not_an_upgrade_notice(monkeypatch):
    from companion import daemon as daemon_module

    monkeypatch.setattr(daemon_module, "COMPANION_VERSION", "0.9.3")
    assert daemon_module._floor_already_met("unsupported companion version - minimum required is 0.9.0") is True
    assert daemon_module._floor_already_met("unsupported companion version - minimum required is 0.9.3") is True
    assert daemon_module._floor_already_met("unsupported companion version - minimum required is 0.9.4") is False
    assert daemon_module._floor_already_met("unsupported companion version - minimum required is 1.0.0") is False
    assert daemon_module._floor_already_met("") is False  # nothing to compare: keep the cautious behaviour


@pytest.mark.asyncio
async def test_run_reconnects_when_the_relay_names_a_floor_this_companion_already_meets(tmp_path, monkeypatch):
    from companion import daemon as daemon_module

    monkeypatch.setattr(daemon_module, "COMPANION_VERSION", "0.9.3")
    port = _free_port()
    hellos = []

    async def handler(ws):
        await ws.recv()
        hellos.append(1)
        await ws.close(code=4402, reason="unsupported companion version - minimum required is 0.9.0")

    server = await websockets.serve(handler, "127.0.0.1", port)
    try:
        daemon = CompanionDaemon(
            _fast_config(port, "irrelevant-token"),
            observe_adapter=_test_observe_adapter(tmp_path),
            recents_path=str(tmp_path / "recent_projects.json"),
            config_path=str(tmp_path / "companion_config.json"),
            session_registry_path=str(tmp_path / "session_registry.db"),
        )
        task = asyncio.create_task(daemon.run())
        await _wait_until(lambda: len(hellos) >= 2)  # it came back for another try
        assert daemon.state != "version_blocked"
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
    finally:
        server.close()
        await server.wait_closed()


@pytest.mark.asyncio
async def test_run_blocks_without_reconnecting_when_relay_closes_with_version_floor_code(tmp_path):
    """A 4402 close means this version is below the relay's floor, so connecting again would only be refused again. The
    daemon must stop trying and also stay running: launchd or `brew services` starts an ended process again, into the
    same refusal. That is why this checks `task.done()` and not only the state.

    A bare stub relay sends the close; when the real one does is tested in relay/tests/test_events.py."""
    port = _free_port()

    async def handler(ws):
        await ws.recv()  # the hello
        await ws.close(code=4402, reason="unsupported companion version - minimum required is 9.9.9")

    server = await websockets.serve(handler, "127.0.0.1", port)
    try:
        daemon = CompanionDaemon(
            _fast_config(port, "irrelevant-token"),
            observe_adapter=_test_observe_adapter(tmp_path),
            recents_path=str(tmp_path / "recent_projects.json"),
            config_path=str(tmp_path / "companion_config.json"),
            session_registry_path=str(tmp_path / "session_registry.db"),
        )
        task = asyncio.create_task(daemon.run())
        await _wait_until(lambda: daemon.state == "version_blocked")

        connect_attempts_at_block = daemon.connect_attempts
        for _ in range(5):
            await asyncio.sleep(0)
        assert not task.done()  # blocked, not returned
        assert daemon.state == "version_blocked"
        assert daemon.connect_attempts == connect_attempts_at_block  # never re-entered the connect loop

        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
    finally:
        server.close()
        await server.wait_closed()


async def _connection_times_after_close(tmp_path, close_code: int, watch_seconds: float) -> list[float]:
    """Runs the daemon against a stub relay that acks each hello and then closes with `close_code`, with a 10 s
    normal backoff, and returns when each connection arrived."""
    port = _free_port()
    arrivals: list[float] = []

    async def handler(ws):
        arrivals.append(asyncio.get_running_loop().time())
        await ws.recv()  # the hello
        await ws.send(json.dumps({"type": "ack"}))
        await ws.close(code=close_code)

    server = await websockets.serve(handler, "127.0.0.1", port)
    try:
        config = _fast_config(port, "irrelevant-token")
        config.reconnect_initial_delay = 10.0
        config.reconnect_max_delay = 10.0
        daemon = CompanionDaemon(
            config,
            observe_adapter=_test_observe_adapter(tmp_path),
            recents_path=str(tmp_path / "recent_projects.json"),
            config_path=str(tmp_path / "companion_config.json"),
            session_registry_path=str(tmp_path / "session_registry.db"),
        )
        task = asyncio.create_task(daemon.run())
        await asyncio.sleep(watch_seconds)
        daemon.stop()
        with contextlib.suppress(asyncio.CancelledError):
            await asyncio.wait_for(task, 5)
    finally:
        server.close()
        await server.wait_closed()
    return arrivals


@pytest.mark.asyncio
@pytest.mark.parametrize("close_code", [1012, 1001])
async def test_the_companion_reconnects_within_a_second_when_the_relay_restarts(tmp_path, close_code):
    arrivals = await _connection_times_after_close(tmp_path, close_code, watch_seconds=1.5)
    assert len(arrivals) >= 2
    assert arrivals[1] - arrivals[0] < 1.2


@pytest.mark.asyncio
async def test_any_other_close_still_waits_out_the_normal_backoff(tmp_path):
    arrivals = await _connection_times_after_close(tmp_path, 1011, watch_seconds=1.5)
    assert len(arrivals) == 1


@pytest.mark.asyncio
async def test_run_still_backs_off_and_retries_on_a_non_version_floor_close(tmp_path):
    """Only the version close (4402) may block the daemon. A 1000, or any other drop, is still retried."""
    port = _free_port()
    closes = 0

    async def handler(ws):
        nonlocal closes
        await ws.recv()  # the hello
        closes += 1
        await ws.close(code=1000, reason="simulated transient drop")

    server = await websockets.serve(handler, "127.0.0.1", port)
    try:
        daemon = CompanionDaemon(
            _fast_config(port, "irrelevant-token"),
            observe_adapter=_test_observe_adapter(tmp_path),
            recents_path=str(tmp_path / "recent_projects.json"),
            config_path=str(tmp_path / "companion_config.json"),
            session_registry_path=str(tmp_path / "session_registry.db"),
        )
        task = asyncio.create_task(daemon.run())

        await _wait_until(lambda: closes >= 3)
        assert not task.done()  # kept retrying instead of blocking
        assert daemon.state != "version_blocked"
        assert daemon.connect_attempts >= 3

        await _stop_daemon(daemon, task)
    finally:
        server.close()
        await server.wait_closed()


@pytest.mark.asyncio
async def test_sdk_session_forwarding_resumes_after_relay_reconnect(tmp_path, pg_url):
    """A forwarder ends with the connection it was sending on. After a reconnect _watch_active_sessions has to start one
    again for sessions this companion runs, not only for observed ones, or their events would never reach the phone."""
    db_path = pg_url
    app = create_app(db_path)
    companion_device_id, companion_token = auth.bootstrap_companion_device(app.state.db)
    # On the companion's own account, as in the phone_token fixture, or it would get none of its events.
    companion_device = auth.authenticate(app.state.db, companion_token, expected_kind="companion")
    _, phone_token = auth.create_device(app.state.db, "phone", account_id=companion_device.account_id)
    port = _free_port()

    sdk_adapter, _fake_clients = _fake_sdk_adapter()
    server = await _start_server(app, port)
    daemon = CompanionDaemon(
        _fast_config(port, companion_token),
        sdk_adapter=sdk_adapter,
        observe_adapter=_test_observe_adapter(tmp_path),
        recents_path=str(tmp_path / "recent_projects.json"),
        config_path=str(tmp_path / "companion_config.json"),
        session_registry_path=str(tmp_path / "session_registry.db"),
    )
    task = asyncio.create_task(daemon.run())
    await _wait_until(lambda: daemon.state == "connected")

    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action(
            {"kind": "start_session", "cwd": "/tmp/some-repo", "device_id": companion_device_id}
        )
        started = await phone.next_event()
        session_id = started["session_id"]
        await phone.close()

        # The relay goes away, then comes back on the same port and database.
        await _stop_server(server)
        await _wait_until(lambda: daemon.state != "connected")
        app2 = create_app(db_path)
        server2 = await _start_server(app2, port)
        try:
            await _wait_until(lambda: daemon.state == "connected", timeout=5)

            # The session itself lives in the adapter and is untouched by the drop, so a message to it must still reach
            # a phone connected to the new relay process.
            phone2 = await _FakePhone.connect(port, phone_token)
            try:
                await phone2.send_action(
                    {
                        "kind": "send_message",
                        "session_id": session_id,
                        "text": "still there?",
                        "device_id": companion_device_id,
                    }
                )
                event = await phone2.next_event(timeout=3.0)
                assert event["type"] == "user_message"
                assert event["data"]["text"] == "still there?"
            finally:
                await phone2.close()
        finally:
            await _stop_server(server2)
    finally:
        await _stop_daemon(daemon, task)


class _FakeReclaimAdapter:
    """An adapter whose list of sessions a test can change as it goes, to have ObserveAdapter see a session before the
    adapter that runs it has registered it (see _watch_active_sessions). Needs no transcript and no relay."""
    socket_path = "/tmp/no-such.sock"

    def __init__(self):
        self.session_ids: list[str] = []
        self.subscribed_session_ids: list[str] = []
        self.cancelled_session_ids: list[str] = []

    def discover_sessions(self) -> list[str]:
        return list(self.session_ids)

    def leaving_sessions(self) -> list[str]:
        return []

    def get_cwd(self, session_id):
        return "/tmp"

    def is_active(self, session_id):
        return True

    def emit_custom(self, session_id, type_, **data):
        pass

    async def send_message(self, session_id, text, attachments=(), *, client_action_id=None):
        raise NotImplementedError

    async def interrupt(self, session_id):
        raise NotImplementedError

    async def compact(self, session_id):
        raise NotImplementedError

    async def disconnect(self, session_id):
        raise NotImplementedError

    def forget(self, session_id):
        if session_id in self.session_ids:
            self.session_ids.remove(session_id)

    async def respond_to_permission(self, session_id, request_id, decision, *, message=""):
        raise NotImplementedError

    async def subscribe(self, session_id):
        self.subscribed_session_ids.append(session_id)
        try:
            await asyncio.Event().wait()  # blocks until this forwarder task is cancelled
        except asyncio.CancelledError:
            self.cancelled_session_ids.append(session_id)
            raise
        if False:
            yield  # pragma: no cover - unreachable, just makes this an async generator function


class _FakeWs:
    async def send(self, message):
        pass


class _FakeCountAdapter:
    """An adapter for the _count_active_sessions tests, where each session's active state is set on its own."""
    socket_path = "/tmp/no-such.sock"

    def __init__(self):
        self.session_ids: list[str] = []
        self._active: dict[str, bool] = {}

    def add_session(self, session_id: str, *, active: bool = True) -> None:
        self.session_ids.append(session_id)
        self._active[session_id] = active

    def discover_sessions(self) -> list[str]:
        return list(self.session_ids)

    def get_cwd(self, session_id):
        return "/tmp/project"

    def is_active(self, session_id):
        return self._active.get(session_id, True)

    def get_agent(self, session_id):
        return None


def _count_test_daemon(tmp_path, *, sdk=None, observe=None, codex=None, status_socket_path=None) -> CompanionDaemon:
    config = CompanionConfig(relay_url="ws://127.0.0.1:1/ws/companion", device_token="t")
    return CompanionDaemon(
        config,
        sdk_adapter=sdk or _FakeCountAdapter(),
        observe_adapter=observe or _FakeCountAdapter(),
        codex_adapter=codex or _FakeCountAdapter(),
        recents_path=str(tmp_path / "recent_projects.json"),
        config_path=str(tmp_path / "companion_config.json"),
        session_registry_path=str(tmp_path / "session_registry.db"),
        status_socket_path=status_socket_path,
    )


@pytest.mark.asyncio
async def test_the_count_is_of_the_sessions_a_restart_would_cut_off(tmp_path):
    """It tells someone about to upgrade what that would cost, and an update refuses while it is not zero."""
    fake_sdk = _FakeCountAdapter()
    fake_codex = _FakeCountAdapter()
    fake_observe = _FakeCountAdapter()
    fake_sdk.add_session("sdk-1", active=True)
    fake_sdk.add_session("sdk-asking", active=True)
    # These lose nothing: the next message takes them up again.
    fake_sdk.add_session("sdk-idle", active=True)
    fake_sdk.add_session("sdk-new", active=True)
    fake_codex.add_session("codex-idle", active=True)
    fake_codex.add_session("codex-1", active=True)
    fake_observe.add_session("observe-1", active=False)
    # Runs in its own terminal: an upgrade of this daemon does not touch it, and the person cannot end it from here.
    fake_observe.add_session("observe-2", active=True)
    daemon = _count_test_daemon(tmp_path, sdk=fake_sdk, observe=fake_observe, codex=fake_codex)
    daemon.open_turns.note("sdk-1", "claude_code", "user_message", {})
    daemon.open_turns.note("sdk-asking", "claude_code", "permission_request", {"request_id": "r1"})
    daemon.open_turns.note("sdk-asking", "claude_code", "waiting_for_input", {})
    daemon.open_turns.note("sdk-idle", "claude_code", "user_message", {})
    daemon.open_turns.note("sdk-idle", "claude_code", "waiting_for_input", {})
    daemon.open_turns.note("codex-1", "codex", "user_message", {})

    assert await daemon._count_active_sessions() == 3


def test_the_watcher_knows_which_sessions_this_daemon_has_run(tmp_path):
    config = CompanionConfig(relay_url="ws://127.0.0.1:1/ws/companion", device_token="t")
    daemon = CompanionDaemon(config, config_path=str(tmp_path / "session_registry.db"))

    assert daemon.observe_adapter.session_registry_path == daemon.session_registry_path


@pytest.mark.asyncio
async def test_a_status_socket_start_failure_still_tears_down_observe_adapter(tmp_path, monkeypatch):
    """run() must reach its cleanup when the status socket cannot be opened (no permission, say, or a second daemon on
    the same path). Otherwise the observe adapter's own socket stays behind. A real ObserveAdapter is used so that the
    check is on the socket file itself."""
    observe_adapter = _test_observe_adapter(tmp_path)
    daemon = CompanionDaemon(
        CompanionConfig(relay_url="ws://127.0.0.1:1/ws/companion", device_token="t"),
        observe_adapter=observe_adapter,
        recents_path=str(tmp_path / "recent_projects.json"),
        config_path=str(tmp_path / "companion_config.json"),
        session_registry_path=str(tmp_path / "session_registry.db"),
    )

    async def _boom() -> None:
        raise OSError("simulated: status socket bind failed")

    monkeypatch.setattr(daemon.status_server, "start", _boom)

    with pytest.raises(OSError, match="simulated"):
        await daemon.run()

    assert not os.path.exists(observe_adapter.socket_path)  # observe_adapter.stop() still ran


@pytest.mark.asyncio
async def test_status_socket_reports_the_active_session_count(tmp_path):
    """One JSON line per connection, which is what `afk-agents precheck` reads."""
    fake_sdk = _FakeCountAdapter()
    fake_sdk.add_session("sdk-1", active=True)
    fake_sdk.add_session("sdk-2", active=True)
    status_socket_path = _short_socket_path()
    daemon = _count_test_daemon(tmp_path, sdk=fake_sdk, status_socket_path=status_socket_path)
    for session_id in fake_sdk.session_ids:
        daemon.open_turns.note(session_id, "claude_code", "user_message", {})

    await daemon.status_server.start()
    try:
        reader, writer = await asyncio.open_unix_connection(status_socket_path)
        raw = await reader.readuntil(b"\n")
        writer.close()
        answer = json.loads(raw.decode("utf-8"))
        assert answer["active_sessions"] == 2
        assert set(answer["link"]) == {"state", "since", "heard"}
    finally:
        await daemon.status_server.stop()


@pytest.mark.asyncio
async def test_status_socket_reports_an_error_field_when_counting_raises(tmp_path, monkeypatch):
    """`error` lets precheck tell a daemon that is running but could not count from one it cannot reach:
    `active_sessions` is null for both."""
    status_socket_path = _short_socket_path()
    daemon = _count_test_daemon(tmp_path, status_socket_path=status_socket_path)

    async def _boom() -> int:
        raise RuntimeError("simulated: session registry is locked")

    monkeypatch.setattr(daemon, "_count_active_sessions", _boom)

    await daemon.status_server.start()
    try:
        reader, writer = await asyncio.open_unix_connection(status_socket_path)
        raw = await reader.readuntil(b"\n")
        writer.close()
        body = json.loads(raw.decode("utf-8"))
        assert body["active_sessions"] is None
        assert "error" in body and isinstance(body["error"], str) and body["error"]
    finally:
        await daemon.status_server.stop()


@pytest.mark.asyncio
async def test_reclaim_forwarder_hands_a_session_back_to_its_authoritative_adapter(tmp_path):
    """ObserveAdapter reads the same transcripts, so it can find a session before that session's own resume has
    registered it with sdk_adapter. Its forwarder must then be replaced: _spawn_forwarder skips a session that already
    has one, so the session's own events would never be sent."""
    config = CompanionConfig(
        relay_url="ws://127.0.0.1:1/ws/companion", device_token="t", observe_scan_interval=0.01
    )
    fake_sdk = _FakeReclaimAdapter()
    fake_observe = _FakeReclaimAdapter()
    fake_codex = _FakeReclaimAdapter()
    daemon = CompanionDaemon(
        config,
        sdk_adapter=fake_sdk,
        observe_adapter=fake_observe,
        codex_adapter=fake_codex,
        recents_path=str(tmp_path / "recent_projects.json"),
        config_path=str(tmp_path / "companion_config.json"),
        session_registry_path=str(tmp_path / "session_registry.db"),
    )
    ws = _FakeWs()
    session_id = "collision-session"

    # ObserveAdapter finds it first, so the forwarder starts on the wrong adapter.
    fake_observe.session_ids.append(session_id)

    watcher = asyncio.create_task(daemon._watch_active_sessions(ws))
    try:
        await _wait_until(lambda: daemon._forwarding_adapter.get(session_id) is fake_observe)
        assert fake_observe.subscribed_session_ids == [session_id]

        # The session's own resume finishes, and sdk_adapter lists the same id.
        fake_sdk.session_ids.append(session_id)

        # ObserveAdapter's forwarder is cancelled, and one for sdk_adapter takes its place.
        await _wait_until(lambda: daemon._forwarding_adapter.get(session_id) is fake_sdk)
        await _wait_until(lambda: session_id in fake_observe.cancelled_session_ids)
        assert fake_sdk.subscribed_session_ids == [session_id]
        # And it does not come back.
        assert fake_observe.subscribed_session_ids == [session_id]
    finally:
        daemon._stop_event.set()
        watcher.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await watcher
        remaining = list(daemon._forwarding.values())
        for task in remaining:
            task.cancel()
        await asyncio.gather(*remaining, return_exceptions=True)


# --- Action routing + event forwarding (daemon <-> SDK adapter <-> phone) --


class _FakePhone:
    """A real websocket to /ws/phone, standing in for the mobile app: it sends actions as the phone does and receives
    the companion's events as the phone would."""

    # About accounts and handovers, sent beside what these tests look at. The tests of that take them in.
    unasked: frozenset[str] = frozenset({"agent_accounts", "continued_from"})
    # Set by the companion_token fixture for the length of one test.
    default_device_id: "str | None" = None

    def __init__(self, ws, token: str):
        self._ws = ws
        self._token = token

    @classmethod
    async def connect(cls, port: int, token: str) -> "_FakePhone":
        ws = await websockets.connect(f"ws://127.0.0.1:{port}/ws/phone")
        # The relay refuses a phone whose version is missing or below its floor.
        await ws.send(json.dumps({"token": token, "version": MIN_SUPPORTED_PHONE_VERSION}))
        reply = json.loads(await ws.recv())
        assert reply["type"] == "ack"
        return cls(ws, token)

    async def send_action(self, action: dict) -> None:
        if "device_id" not in action and _FakePhone.default_device_id is not None:
            action = {**action, "device_id": _FakePhone.default_device_id}
        await self._ws.send(json.dumps({"token": self._token, "type": "action", "action": action}))

    async def next_event(self, timeout: float = 2.0) -> dict:
        """The next `event` message, skipping the `ack`s for this phone's own actions."""

        async def _read():
            while True:
                message = json.loads(await self._ws.recv())
                if message.get("type") == "event" and message["event"]["type"] not in self.unasked:
                    return message["event"]

        return await asyncio.wait_for(_read(), timeout=timeout)

    async def close(self) -> None:
        await self._ws.close()


async def _set_token_on_the_computer(daemon, which: str, token: str) -> None:
    """What `afk-agents token set claude|codex` does in the computer's own terminal, the only way a personal token
    gets in: one sent from the phone is refused (see the refusal tests below). Set on the running daemon's config and
    saved."""
    field = "personal_oauth_token" if which == "claude" else "codex_personal_api_key"
    setattr(daemon.config, field, token)
    await asyncio.to_thread(save_config, daemon.config_path, daemon.config)


@pytest_asyncio.fixture
async def running_daemon(relay, companion_token, tmp_path):
    _app, port, _db_path = relay
    sdk_adapter, fake_clients = _fake_sdk_adapter()
    daemon = CompanionDaemon(
        _fast_config(port, companion_token),
        sdk_adapter=sdk_adapter,
        observe_adapter=_test_observe_adapter(tmp_path),
        recents_path=str(tmp_path / "recent_projects.json"),
        config_path=str(tmp_path / "companion_config.json"),
        session_registry_path=str(tmp_path / "session_registry.db"),
    )
    save_config(daemon.config_path, daemon.config)
    task = asyncio.create_task(daemon.run())
    await _connected_and_watching(daemon)
    yield daemon, port, fake_clients
    await _stop_daemon(daemon, task)


@pytest_asyncio.fixture
async def running_daemon_with_codex(relay, companion_token, tmp_path):
    """running_daemon with a fake-backed CodexAdapter as well, for tests that need both agents."""
    _app, port, _db_path = relay
    sdk_adapter, fake_sdk_clients = _fake_sdk_adapter()
    codex_adapter, fake_codex_clients = _fake_codex_adapter()
    daemon = CompanionDaemon(
        _fast_config(port, companion_token),
        sdk_adapter=sdk_adapter,
        observe_adapter=_test_observe_adapter(tmp_path),
        codex_adapter=codex_adapter,
        recents_path=str(tmp_path / "recent_projects.json"),
        config_path=str(tmp_path / "companion_config.json"),
        session_registry_path=str(tmp_path / "session_registry.db"),
    )
    save_config(daemon.config_path, daemon.config)
    task = asyncio.create_task(daemon.run())
    await _connected_and_watching(daemon)
    yield daemon, port, fake_sdk_clients, fake_codex_clients
    await _stop_daemon(daemon, task)


@pytest.mark.asyncio
async def test_start_session_action_creates_sdk_session_and_forwards_session_started(
    running_daemon, phone_token
):
    daemon, port, _fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "start_session", "cwd": "/tmp/some-repo"})

        event = await phone.next_event()
        assert event["type"] == "session_started"
        await _wait_until(lambda: len(daemon.sdk_adapter.discover_sessions()) == 1)
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_start_session_action_passes_the_requested_model_through(running_daemon, phone_token):
    daemon, port, fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "start_session", "cwd": "/tmp/some-repo", "model": "claude-opus-5"})

        event = await phone.next_event()
        assert event["type"] == "session_started"
        assert event["data"]["model"] == "claude-opus-5"
        assert fake_clients[0].options.model == "claude-opus-5"
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_start_session_action_passes_the_requested_permission_mode_through(running_daemon, phone_token):
    """The chosen mode has to reach ClaudeAgentOptions, because the SDK alone decides which tool calls need an
    approval."""
    daemon, port, fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action(
            {"kind": "start_session", "cwd": "/tmp/some-repo", "permission_mode": "bypassPermissions"}
        )

        event = await phone.next_event()
        assert event["type"] == "session_started"
        assert event["data"]["permission_mode"] == "bypassPermissions"
        assert fake_clients[0].options.permission_mode == "bypassPermissions"
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_start_session_action_echoes_client_request_id_through(running_daemon, phone_token):
    """This id is how the phone knows its own new session. The folder would not do: it comes back with symlinks
    resolved, so it can differ from the path the phone asked for."""
    daemon, port, fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action(
            {"kind": "start_session", "cwd": "/tmp/some-repo", "client_request_id": "req-abc"}
        )

        event = await phone.next_event()
        assert event["type"] == "session_started"
        assert event["data"]["client_request_id"] == "req-abc"
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_a_repeated_start_session_request_starts_nothing_more(running_daemon, phone_token):
    """The relay counts a start once per request id and forwards a repeat free, so a repeat must not start a
    second session, whether it is a retry after a lost ack or a reused id once the day's starts are spent."""
    daemon, port, fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        start = {"kind": "start_session", "cwd": "/tmp/some-repo", "client_request_id": "req-once"}
        await phone.send_action(start)
        assert (await phone.next_event())["type"] == "session_started"

        await phone.send_action(start)
        await phone.send_action({**start, "client_request_id": "req-twice"})
        event = await phone.next_event()
        assert event["type"] == "session_started"
        assert event["data"]["client_request_id"] == "req-twice"
        assert len(daemon.sdk_adapter.discover_sessions()) == 2
        assert len(fake_clients) == 2
    finally:
        await phone.close()


def _starts_counted(app) -> list[str]:
    rows = app.state.db.query_all("SELECT request_id FROM session_starts ORDER BY created_at")
    return [row["request_id"] for row in rows]


@pytest.mark.asyncio
async def test_a_start_that_fails_is_given_back_and_the_phone_is_told_why(relay, running_daemon, phone_token, tmp_path):
    """The whole way round: the relay counted the start, the computer could not carry it out, so the free account has
    it back and the phone can say why at once instead of waiting for a session that is not coming."""
    app, _port, _db = relay
    daemon, port, _fake_clients = running_daemon
    folder = tmp_path / "project"
    folder.mkdir()
    make_client = daemon.sdk_adapter._client_factory

    def failing_client(options):
        client = make_client(options)

        async def connect(prompt=None):
            raise RuntimeError("secret detail: /Users/me/.claude token=abc")

        client.connect = connect
        return client

    phone = await _FakePhone.connect(port, phone_token)
    start = {"kind": "start_session", "class": "start", "cwd": str(folder), "client_request_id": "req-1"}
    try:
        daemon.sdk_adapter._client_factory = failing_client
        await phone.send_action(start)
        event = await phone.next_event()
        assert event["type"] == "session_start_failed"
        assert event["session_id"] == "_session_start"
        assert event["data"] == {
            "client_request_id": "req-1",
            "reason": "Claude Code couldn't be started on this computer.",
        }
        await _wait_until(lambda: _starts_counted(app) == [])

        # The same request can be tried again, and counts once it works.
        daemon.sdk_adapter._client_factory = make_client
        await phone.send_action(start)
        assert (await phone.next_event())["type"] == "session_started"
        await _wait_until(lambda: _starts_counted(app) == ["req-1"])
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_a_repeat_of_a_start_that_worked_is_never_reported_as_failed(relay, running_daemon, phone_token):
    """A phone that sends a started request again, now with something that cannot work, must not get its use back."""
    app, _port, _db = relay
    _daemon, port, _fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    start = {"kind": "start_session", "class": "start", "cwd": "/tmp/some-repo", "client_request_id": "req-1"}
    try:
        await phone.send_action(start)
        assert (await phone.next_event())["type"] == "session_started"

        await phone.send_action({**start, "agent": "no-such-agent"})
        await phone.send_action({**start, "client_request_id": "req-2"})
        event = await phone.next_event()
        assert (event["type"], event["data"]["client_request_id"]) == ("session_started", "req-2")
        assert _starts_counted(app) == ["req-1", "req-2"]
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_start_session_action_with_agent_codex_echoes_client_request_id_through(
    running_daemon_with_codex, phone_token
):
    """The phone matches its new session by this id whatever the agent, so a Codex session has to carry it too."""
    daemon, port, fake_sdk_clients, fake_codex_clients = running_daemon_with_codex
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action(
            {"kind": "start_session", "cwd": "/tmp/some-repo", "agent": "codex", "client_request_id": "req-codex-1"}
        )

        event = await phone.next_event()
        assert event["type"] == "session_started"
        assert event["data"]["client_request_id"] == "req-codex-1"
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_start_session_action_with_no_permission_mode_leaves_it_unset(running_daemon, phone_token):
    """With no mode chosen the SDK's own default applies; the companion must not put one of its own in its place."""
    daemon, port, fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "start_session", "cwd": "/tmp/some-repo"})

        event = await phone.next_event()
        assert event["type"] == "session_started"
        assert event["data"]["permission_mode"] is None
        assert fake_clients[0].options.permission_mode is None
    finally:
        await phone.close()


# --- start_session's `agent` ------------------------------------------------


@pytest.mark.asyncio
async def test_start_session_action_with_agent_codex_routes_to_the_codex_adapter(
    running_daemon_with_codex, phone_token
):
    """The session must also be found by _adapter_for, which every later action (send_message, interrupt and so on) uses
    to reach its adapter."""
    daemon, port, fake_sdk_clients, fake_codex_clients = running_daemon_with_codex
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "start_session", "cwd": "/tmp/some-repo", "agent": "codex"})

        event = await phone.next_event()
        assert event["type"] == "session_started"
        assert event["data"]["agent"] == "codex"
        session_id = event["session_id"]

        assert not fake_sdk_clients  # sdk_adapter.connect was never called
        assert len(fake_codex_clients) == 1
        assert daemon.codex_adapter.discover_sessions() == [session_id]
        assert daemon._adapter_for(session_id) is daemon.codex_adapter
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_start_session_action_with_agent_codex_passes_the_requested_sandbox_through(
    running_daemon_with_codex, phone_token
):
    """It must reach thread_start() as the SDK's own Sandbox member, not as the string the phone sent."""
    from openai_codex import Sandbox

    daemon, port, fake_sdk_clients, fake_codex_clients = running_daemon_with_codex
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action(
            {"kind": "start_session", "cwd": "/tmp/some-repo", "agent": "codex", "sandbox": "read_only"}
        )

        event = await phone.next_event()
        assert event["type"] == "session_started"
        assert fake_codex_clients[0].thread_start_kwargs[0]["sandbox"] is Sandbox.read_only
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_start_session_action_with_agent_claude_code_or_omitted_is_unchanged(
    running_daemon_with_codex, phone_token
):
    """A caller that names no agent means Claude."""
    daemon, port, fake_sdk_clients, fake_codex_clients = running_daemon_with_codex
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "start_session", "cwd": "/tmp/some-repo"})
        event = await phone.next_event()
        assert event["type"] == "session_started"
        assert event["data"].get("agent", "claude_code") == "claude_code"
        session_id = event["session_id"]
        assert daemon.sdk_adapter.discover_sessions() == [session_id]
        assert daemon._adapter_for(session_id) is daemon.sdk_adapter

        await phone.send_action(
            {"kind": "start_session", "cwd": "/tmp/some-repo", "agent": "claude_code"}
        )
        event2 = await phone.next_event()
        assert event2["type"] == "session_started"

        assert len(fake_sdk_clients) == 2
        assert not fake_codex_clients  # codex_adapter.connect was never called
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_start_session_action_with_unknown_agent_is_rejected(running_daemon_with_codex, phone_token):
    """An unrecognized agent value starts nothing on either adapter, and the phone is told."""
    daemon, port, fake_sdk_clients, fake_codex_clients = running_daemon_with_codex
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action(
            {"kind": "start_session", "cwd": "/tmp/some-repo", "agent": "gemini", "client_request_id": "req-1"}
        )

        event = await phone.next_event()
        assert event["type"] == "session_start_failed"
        assert event["data"]["client_request_id"] == "req-1"

        assert daemon.sdk_adapter.discover_sessions() == []
        assert daemon.codex_adapter.discover_sessions() == []
        assert not fake_sdk_clients
        assert not fake_codex_clients
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_start_session_action_with_agent_codex_and_an_unrecognized_sandbox_fails_to_create_a_session(
    running_daemon_with_codex, phone_token
):
    """An invalid sandbox string raises inside CodexAdapter.connect, so the start fails, like the unknown agent above,
    rather than creating a session with a corrupted or silently ignored sandbox. A start that carries no request id
    has nothing the phone could match an answer to, so none is sent."""
    daemon, port, fake_sdk_clients, fake_codex_clients = running_daemon_with_codex
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action(
            {
                "kind": "start_session",
                "cwd": "/tmp/some-repo",
                "agent": "codex",
                "sandbox": "not-a-real-value",
            }
        )

        with pytest.raises(asyncio.TimeoutError):
            await phone.next_event(timeout=0.3)

        assert daemon.codex_adapter.discover_sessions() == []
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_send_message_on_a_live_codex_session_streams_events_back_to_the_phone(
    running_daemon_with_codex, phone_token
):
    """A Codex session's events go through the same forwarder as a Claude session's. Checked with a notification of the
    real openai_codex type."""
    from openai_codex.generated.v2_all import (
        CommandExecutionStatus,
        CommandExecutionThreadItem,
        ThreadItem,
    )
    from openai_codex.models import ItemStartedNotification

    daemon, port, _fake_sdk_clients, fake_codex_clients = running_daemon_with_codex
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "start_session", "cwd": "/tmp/some-repo", "agent": "codex"})
        started = await phone.next_event()
        session_id = started["session_id"]

        await phone.send_action({"kind": "send_message", "session_id": session_id, "text": "run the tests"})
        user_message_event = await phone.next_event()
        assert user_message_event["type"] == "user_message"
        assert user_message_event["data"]["text"] == "run the tests"
        assert user_message_event["session_id"] == session_id

        turn_handle = fake_codex_clients[0].threads[0].turns[0]
        item = CommandExecutionThreadItem(
            id="item-1",
            command="pytest",
            commandActions=[],
            cwd="/tmp/some-repo",
            status=CommandExecutionStatus.in_progress,
            type="commandExecution",
        )
        turn_handle.push(
            ItemStartedNotification(item=ThreadItem(item), startedAtMs=0, threadId="t1", turnId="turn-1")
        )

        tool_call_event = await asyncio.wait_for(phone.next_event(), timeout=2)
        assert tool_call_event["type"] == "tool_call"
        assert tool_call_event["data"]["tool"] == "Bash"
        assert tool_call_event["data"]["tool_use_id"] == "item-1"
        assert tool_call_event["session_id"] == session_id
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_respond_to_permission_action_forwards_a_durable_resolution_event(running_daemon, phone_token):
    """The resolution has to be an event on the wire, not only state in the adapter: it is what tells a phone the
    request has been answered."""
    from claude_agent_sdk import ToolPermissionContext

    daemon, port, fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "start_session", "cwd": "/tmp/some-repo"})
        await phone.next_event()  # session_started
        client = fake_clients[0]

        asking = asyncio.create_task(
            client.options.can_use_tool("Bash", {"command": "ls"}, ToolPermissionContext(tool_use_id="tool-1"))
        )
        event = await phone.next_event()
        assert event["type"] == "permission_request"

        await phone.send_action(
            {"kind": "respond_to_permission", "session_id": event["session_id"], "request_id": "tool-1", "decision": "allow"}
        )
        resolved_event = await phone.next_event()
        assert resolved_event["type"] == "permission_resolved"
        assert resolved_event["data"]["request_id"] == "tool-1"
        assert resolved_event["data"]["decision"] == "allow"
        assert (await asking).behavior == "allow"
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_send_message_action_routes_to_the_owning_sdk_session(running_daemon, phone_token):
    daemon, port, _fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "start_session", "cwd": "/tmp/some-repo"})
        started = await phone.next_event()
        session_id = started["session_id"]

        await phone.send_action({"kind": "send_message", "session_id": session_id, "text": "hello claude"})

        event = await phone.next_event()
        assert event["type"] == "user_message"
        assert event["data"]["text"] == "hello claude"
        assert event["session_id"] == session_id
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_start_session_persists_its_settings_for_a_later_resume(running_daemon, phone_token):
    daemon, port, _fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action(
            {
                "kind": "start_session",
                "cwd": "/tmp/some-repo",
                "model": "claude-opus-5",
                "permission_mode": "bypassPermissions",
            }
        )
        started = await phone.next_event()
        session_id = started["session_id"]

        # The phone hears the session started before its row is written, so wait for the row.
        await _wait_until(
            lambda: session_registry.get_session(session_id, daemon.session_registry_path) is not None, timeout=5.0
        )
        saved = session_registry.get_session(session_id, daemon.session_registry_path)
        assert saved.cwd == os.path.realpath("/tmp/some-repo")
        assert saved.model == "claude-opus-5"
        assert saved.permission_mode == "bypassPermissions"
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_end_session_marks_the_registry_row_ended(running_daemon, phone_token):
    """The ended status is what stops a later message from resuming a session the person ended."""
    daemon, port, _fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "start_session", "cwd": "/tmp/some-repo"})
        started = await phone.next_event()
        session_id = started["session_id"]

        await phone.send_action({"kind": "end_session", "session_id": session_id})
        await phone.next_event()  # session_ended

        assert session_registry.get_session(session_id, daemon.session_registry_path).status == "ended"
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_a_session_that_completes_naturally_also_marks_the_registry_row_ended(
    running_daemon, phone_token
):
    """Every way a session stops goes through SDKAdapter.end(), so the registry row is marked 'ended' even when
    the phone never taps End Session."""
    daemon, port, fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "start_session", "cwd": "/tmp/some-repo"})
        started = await phone.next_event()
        session_id = started["session_id"]

        fake_clients[0].push(_STOP)  # ends receive_messages() -> read_loop's self.end("completed")
        ended = await phone.next_event()
        assert ended["type"] == "session_ended"

        # The daemon forwards session_ended to the phone before it writes the registry, so wait for the write.
        def _row_ended() -> bool:
            row = session_registry.get_session(session_id, daemon.session_registry_path)
            return row is not None and row.status == "ended"  # the row may not be written at the first poll

        await _wait_until(_row_ended, timeout=5.0)
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_a_message_to_a_crashed_session_brings_it_back(running_daemon, phone_token):
    """A crash is not the person ending the session. Its registry row stays active, which is what lets the next message
    resume it; marked ended, that message would go to a process that is no longer there and never be answered."""
    daemon, port, fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "start_session", "cwd": "/tmp/some-repo"})
        session_id = (await phone.next_event())["session_id"]
        fake_clients[0].push(RuntimeError("subprocess died"))
        assert (await phone.next_event())["type"] == "error"
        assert (await phone.next_event())["type"] == "session_ended"
        # Long enough for the daemon to look at its sessions again, as it does every second or so.
        await _wait_until(lambda: session_id in daemon._forwarding)
        # The row is written a moment after the start is announced.
        await _wait_until(
            lambda: session_registry.get_session(session_id, daemon.session_registry_path) is not None, timeout=5.0
        )

        await phone.send_action({"kind": "send_message", "session_id": session_id, "text": "still there?"})
        await _wait_until(lambda: len(fake_clients) == 2, timeout=5.0)
        await _wait_until(lambda: daemon.sdk_adapter.is_active(session_id) is True, timeout=5.0)
        seen = [await phone.next_event(timeout=5.0) for _ in range(2)]
        assert [e["type"] for e in seen] == ["session_started", "user_message"]
        row = session_registry.get_session(session_id, daemon.session_registry_path)
        assert row.status == "active"
    finally:
        await phone.close()


async def _saved_as(daemon, session_id, **expected) -> None:
    """Waits for the session's row to say this: the phone hears of a change before it is written."""
    def says() -> bool:
        row = session_registry.get_session(session_id, daemon.session_registry_path)
        return row is not None and all(getattr(row, name) == value for name, value in expected.items())

    await _wait_until(says, timeout=5.0)


@pytest.mark.asyncio
async def test_a_message_to_a_session_the_person_ended_is_answered_as_unavailable(running_daemon, phone_token):
    daemon, port, fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "start_session", "cwd": "/tmp/some-repo"})
        session_id = (await phone.next_event())["session_id"]
        fake_clients[0].push(_STOP)  # the CLI finished by itself; the adapter still lists the session
        assert (await phone.next_event())["type"] == "session_ended"
        await _saved_as(daemon, session_id, status="ended")
        await phone.send_action({"kind": "send_message", "session_id": session_id, "text": "one more"})
        assert (await phone.next_event(timeout=5.0))["type"] == "session_unavailable"
        assert len(fake_clients) == 1
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_a_fault_while_serving_a_connection_does_not_end_the_daemon_or_its_sessions(running_daemon, monkeypatch):
    daemon, _port, fake_clients = running_daemon
    await daemon.sdk_adapter.connect("s1", cwd="/tmp")
    failures = []

    async def fails_once(*args, _real=daemon._watch_active_sessions):
        if not failures:
            failures.append(1)
            raise RuntimeError("a bug")
        await _real(*args)

    monkeypatch.setattr(daemon, "_watch_active_sessions", fails_once)
    attempts = daemon.connect_attempts
    await daemon._active_ws.ws.close()
    await _wait_until(lambda: failures and daemon.connect_attempts >= attempts + 2 and daemon.state == "connected", timeout=5)

    assert daemon.sdk_adapter.is_active("s1") is True
    assert not fake_clients[0].disconnected


@pytest.mark.asyncio
async def test_resuming_a_stale_session_restores_its_previously_saved_settings(
    running_daemon, phone_token
):
    """A resume after a restart must keep the mode and model chosen on the phone, which only the registry still has."""
    daemon, port, _fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action(
            {
                "kind": "start_session",
                "cwd": "/tmp/some-repo",
                "model": "claude-opus-5",
                "permission_mode": "acceptEdits",
            }
        )
        started = await phone.next_event()
        session_id = started["session_id"]
        real_cwd = daemon.sdk_adapter.get_cwd(session_id)

        # A companion restart: the adapter's memory is gone and the registry is still on disk. The fake client writes no
        # transcript, so one is written here.
        project_dir = daemon.observe_adapter.projects_dir / "my-repo"
        project_dir.mkdir(parents=True, exist_ok=True)
        (project_dir / f"{session_id}.jsonl").write_text(
            json.dumps({"type": "user", "cwd": real_cwd, "message": {"role": "user", "content": "hi"}}) + "\n"
        )
        # A real restart also starts with no forwarders. One left behind would make _spawn_forwarder skip the resumed
        # session, and nothing would read its events.
        await _simulate_ungraceful_restart(daemon, session_id)

        await phone.send_action({"kind": "send_message", "session_id": session_id, "text": "still there?"})

        resumed_started = await _next_sdk_session_started(phone, session_id)
        assert resumed_started["data"]["permission_mode"] == "acceptEdits"
        assert resumed_started["data"]["model"] == "claude-opus-5"

        message_event = await phone.next_event()
        assert message_event["type"] == "user_message"
        assert message_event["data"]["text"] == "still there?"
    finally:
        await phone.close()


class _SlowStartingClient(FakeSDKClient):
    async def connect(self, prompt=None) -> None:
        await asyncio.sleep(0.05)
        await super().connect(prompt)


@pytest_asyncio.fixture
async def resting_session(tmp_path):
    """A daemon that has just started, with one session it knows from before and has not brought back."""
    clients: list[FakeSDKClient] = []

    def factory(options):
        clients.append(_SlowStartingClient(options))
        return clients[-1]

    daemon = CompanionDaemon(
        CompanionConfig(relay_url="ws://127.0.0.1:1/ws/companion", device_token="t0ken"),
        sdk_adapter=SDKAdapter(client_factory=factory),
        observe_adapter=_test_observe_adapter(tmp_path),
        recents_path=str(tmp_path / "recent_projects.json"),
        config_path=str(tmp_path / "companion_config.json"),
        session_registry_path=str(tmp_path / "session_registry.db"),
    )
    folder = tmp_path / "repo"
    folder.mkdir()
    transcript = daemon.observe_adapter.projects_dir / "repo" / "s1.jsonl"
    transcript.parent.mkdir()
    transcript.write_text(json.dumps({"type": "user", "cwd": str(folder), "message": {"role": "user", "content": "hi"}}) + "\n")
    session_registry.upsert_session(
        "s1", cwd=str(folder), model=None, permission_mode=None, has_messages=True, path=daemon.session_registry_path
    )
    yield daemon, folder, clients
    await daemon.sdk_adapter.disconnect_all()


async def _run_together(daemon, *actions) -> list[dict]:
    """The events sent straight to the phone in answer. As the receive loop does, each action is a task of its own,
    started in the order it arrived."""
    ws = _RecordingWs()
    await asyncio.gather(*(daemon._handle_action(ws, {"session_id": "s1", **action}) for action in actions))
    return [message["event"] for message in ws.sent]


@pytest.mark.asyncio
@pytest.mark.parametrize("pause", [0, 0.03], ids=["at once", "while it starts"])
async def test_messages_sent_in_a_row_to_a_resting_session_reach_claude_in_order(resting_session, pause):
    daemon, _folder, clients = resting_session
    ws = _RecordingWs()
    tasks = []
    for text in ("first", "second", "third"):
        action = {"kind": "send_message", "session_id": "s1", "text": text}
        tasks.append(asyncio.create_task(daemon._handle_action(ws, action)))
        await asyncio.sleep(pause)
    await asyncio.gather(*tasks)

    assert ws.sent == []  # no session_unavailable
    (client,) = clients
    prompts = client.connected_prompt
    assert [(await prompts.__anext__())["message"]["content"] for _ in range(3)] == ["first", "second", "third"]


@pytest.mark.asyncio
async def test_two_other_actions_at_once_bring_a_resting_session_back_once(resting_session):
    daemon, _folder, clients = resting_session

    events = await _run_together(daemon, {"kind": "compact"}, {"kind": "set_session_model", "model": "opus"})

    assert events == []
    assert len(clients) == 1


@pytest.mark.asyncio
async def test_a_session_ended_while_it_is_being_brought_back_stays_ended(resting_session):
    daemon, _folder, _clients = resting_session
    ws = _RecordingWs()
    message = asyncio.create_task(daemon._handle_action(ws, {"kind": "send_message", "session_id": "s1", "text": "hi"}))
    await _wait_until(lambda: daemon.sdk_adapter.discover_sessions() == ["s1"])
    await daemon._handle_action(ws, {"kind": "end_session", "session_id": "s1"})
    await message

    assert session_registry.get_session("s1", daemon.session_registry_path).status == "ended"


@pytest.mark.asyncio
async def test_looking_at_the_files_of_a_resting_session_starts_no_claude(resting_session):
    """What the Files screen asks for as it opens, all at once. Only the folder is needed for it."""
    daemon, folder, clients = resting_session
    subprocess.run(["git", "init", "-q", "-b", "main", str(folder)], check=True)
    (folder / "notes.txt").write_text("the token is t0ken\n")

    events = await _run_together(
        daemon,
        {"kind": "git_status"},
        {"kind": "list_project_files", "path": ""},
        {"kind": "list_branches"},
        {"kind": "git_diff", "path": "notes.txt"},
        {"kind": "get_file_content", "path": "notes.txt", "client_action_id": "a1"},
    )

    assert clients == []
    answers = {event["type"]: event for event in events}
    assert set(answers) == {"git_status", "project_files", "branches", "git_diff", "file_content"}
    assert all(event["session_id"] == "s1" and event["transient"] is True for event in events)
    assert answers["git_status"]["data"]["added"] == ["notes.txt"]
    assert [entry["name"] for entry in answers["project_files"]["data"]["entries"]] == ["notes.txt"]
    # As on a session's own stream, the computer's login never goes out.
    assert answers["file_content"]["data"]["content"] == "the token is [redacted]\n"
    assert answers["file_content"]["data"]["client_action_id"] == "a1"


@pytest.mark.asyncio
async def test_a_phone_says_how_many_changes_it_wants_listed(resting_session):
    daemon, folder, _clients = resting_session
    subprocess.run(["git", "init", "-q", "-b", "main", str(folder)], check=True)
    for i in range(6):
        (folder / f"n{i}.txt").write_text("x\n")

    asked = [{"limit": 2}, {}, {"limit": 0}, {"limit": -1}, {"limit": "2"}, {"limit": True}, {"limit": None}]
    answers = [(await _run_together(daemon, {"kind": "git_status", **more}))[0]["data"] for more in asked]

    assert [len(answer["added"]) for answer in answers] == [2, 6, 6, 6, 6, 6, 6]
    assert answers[0]["truncated"] is True and answers[0]["total_changes"] == 6 and answers[0]["limit"] == 2
    assert answers[1]["truncated"] is False


@pytest.mark.asyncio
async def test_saving_a_file_of_a_resting_session_keeps_its_checks(resting_session):
    daemon, folder, clients = resting_session
    (folder / "a.txt").write_text("old")
    (folder.parent / "outside.txt").write_text("old")

    def save(path, previous):
        return {"kind": "write_session_file", "path": path, "previous_content": previous, "new_content": "new"}

    events = []
    for action in (save("a.txt", "old"), save("a.txt", "old"), save("../outside.txt", "old")):
        events += await _run_together(daemon, action)

    saved, changed_since, outside = [event["data"] for event in events]
    assert (saved["ok"], changed_since["reason"], outside["reason"]) == (True, "conflict", "path_escape")
    assert (folder / "a.txt").read_text() == "new" and (folder.parent / "outside.txt").read_text() == "old"
    assert clients == []


@pytest.mark.asyncio
async def test_the_files_of_an_ended_session_are_still_refused(resting_session):
    daemon, _folder, clients = resting_session
    session_registry.mark_session_ended("s1", daemon.session_registry_path)

    events = await _run_together(daemon, {"kind": "git_status"})

    assert [event["type"] for event in events] == ["session_unavailable"]
    assert clients == []


@pytest.mark.asyncio
async def test_resuming_a_session_with_no_saved_permission_mode_reconnects_with_the_sdk_default(
    running_daemon, phone_token
):
    """A session started with no mode chosen has none saved. Its resume must not fail, and must not give it one."""
    daemon, port, _fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "start_session", "cwd": "/tmp/some-repo"})
        started = await phone.next_event()
        session_id = started["session_id"]
        real_cwd = daemon.sdk_adapter.get_cwd(session_id)

        project_dir = daemon.observe_adapter.projects_dir / "my-repo"
        project_dir.mkdir(parents=True, exist_ok=True)
        (project_dir / f"{session_id}.jsonl").write_text(
            json.dumps({"type": "user", "cwd": real_cwd, "message": {"role": "user", "content": "hi"}}) + "\n"
        )
        await _simulate_ungraceful_restart(daemon, session_id)

        await phone.send_action({"kind": "send_message", "session_id": session_id, "text": "still there?"})

        resumed_started = await _next_sdk_session_started(phone, session_id)
        assert resumed_started["data"]["permission_mode"] is None
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_an_ended_session_is_not_resurrected_by_a_later_resume_attempt(
    running_daemon, phone_token
):
    """Ending a session leaves its transcript on disk, so only the registry can tell that it must not be resumed."""
    daemon, port, _fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "start_session", "cwd": "/tmp/some-repo"})
        started = await phone.next_event()
        session_id = started["session_id"]
        real_cwd = daemon.sdk_adapter.get_cwd(session_id)

        await phone.send_action({"kind": "end_session", "session_id": session_id})
        await phone.next_event()  # session_ended
        assert session_registry.get_session(session_id, daemon.session_registry_path).status == "ended"

        # What a phone that still lists the ended session finds: a transcript on disk, and no adapter that has the
        # session. The observer is stopped first, or it could take the transcript below as an observed session, which
        # would answer the message in place of the resume check.
        watcher = daemon.observe_adapter._watch_task
        watcher.cancel()
        await asyncio.gather(watcher, return_exceptions=True)
        project_dir = daemon.observe_adapter.projects_dir / "my-repo"
        project_dir.mkdir(parents=True, exist_ok=True)
        (project_dir / f"{session_id}.jsonl").write_text(
            json.dumps({"type": "user", "cwd": real_cwd, "message": {"role": "user", "content": "hi"}}) + "\n"
        )

        await phone.send_action({"kind": "send_message", "session_id": session_id, "text": "still there?"})

        event = await phone.next_event()
        assert event["type"] == "session_unavailable"
        assert session_registry.get_session(session_id, daemon.session_registry_path).status == "ended"
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_a_second_action_dispatched_right_after_end_session_cannot_resurrect_it(
    running_daemon, phone_token
):
    """The daemon runs each action as its own task, so a message sent right after end_session can be handled while the
    session is being ended. If the registry were marked ended only once session_ended came through, that message would
    find no adapter and an active row, and would resume the session the person just ended."""
    daemon, port, _fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "start_session", "cwd": "/tmp/some-repo"})
        started = await phone.next_event()
        session_id = started["session_id"]
        real_cwd = daemon.sdk_adapter.get_cwd(session_id)

        # Without a transcript there would be nothing to resume, and the test would pass whatever the daemon did.
        project_dir = daemon.observe_adapter.projects_dir / "my-repo"
        project_dir.mkdir(parents=True, exist_ok=True)
        (project_dir / f"{session_id}.jsonl").write_text(
            json.dumps({"type": "user", "cwd": real_cwd, "message": {"role": "user", "content": "hi"}}) + "\n"
        )

        # Sent back to back on purpose, so that both are in progress at once.
        await phone.send_action({"kind": "end_session", "session_id": session_id})
        await phone.send_action({"kind": "send_message", "session_id": session_id, "text": "still there?"})

        # Everything that arrives for a while, not a fixed number of events: the observer may announce the transcript
        # above as an observed session, which is harmless. Only a session_started of an SDK-owned session would mean the
        # message brought it back.
        seen = []
        try:
            while True:
                seen.append(await phone.next_event(timeout=0.3))
        except asyncio.TimeoutError:
            pass

        resurrected = [
            e for e in seen
            if e["type"] == "session_started" and e["session_id"] == session_id and e["data"]["mode"] == "sdk_owned"
        ]
        assert resurrected == []
        assert session_registry.get_session(session_id, daemon.session_registry_path).status == "ended"
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_set_session_permission_mode_action_applies_live_and_persists_for_a_later_resume(
    running_daemon, phone_token
):
    """Applied through the session's client, with no reconnect. The save to the registry is only for a resume after a
    companion restart."""
    daemon, port, fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action(
            {"kind": "start_session", "cwd": "/tmp/some-repo", "permission_mode": "default"}
        )
        started = await phone.next_event()
        session_id = started["session_id"]

        await phone.send_action(
            {"kind": "set_session_permission_mode", "session_id": session_id, "permission_mode": "plan"}
        )
        confirm = await phone.next_event()
        assert confirm["type"] == "session_permission_mode"
        assert confirm["data"]["permission_mode"] == "plan"

        assert fake_clients[0].permission_mode == "plan"
        assert fake_clients[0].disconnected is False  # no reconnect

        # The change is confirmed to the phone before it is saved, so wait for the save.
        await _saved_as(daemon, session_id, permission_mode="plan")
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_a_mode_claude_changed_by_itself_is_told_and_saved(running_daemon, phone_token):
    """A resume would otherwise put a chat back into plan mode whose plan was allowed long ago."""
    daemon, port, fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "start_session", "cwd": "/tmp/some-repo", "permission_mode": "default"})
        session_id = (await phone.next_event())["session_id"]
        for mode in ("plan", "default"):
            fake_clients[0].push(SystemMessage(subtype="status", data={"subtype": "status", "permissionMode": mode}))
            told = await phone.next_event()
            assert (told["type"], told["data"]["permission_mode"]) == ("session_permission_mode", mode)
            await _saved_as(daemon, session_id, permission_mode=mode)
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_set_session_model_action_applies_live_and_persists_for_a_later_resume(
    running_daemon, phone_token
):
    daemon, port, fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action(
            {"kind": "start_session", "cwd": "/tmp/some-repo", "model": "claude-sonnet-5"}
        )
        started = await phone.next_event()
        session_id = started["session_id"]

        await phone.send_action(
            {"kind": "set_session_model", "session_id": session_id, "model": "claude-opus-5"}
        )
        confirm = await phone.next_event()
        assert confirm["type"] == "session_model"
        assert confirm["data"]["model"] == "claude-opus-5"

        assert fake_clients[0].model == "claude-opus-5"
        assert fake_clients[0].disconnected is False  # no reconnect

        # The change is confirmed to the phone before it is saved, so wait for the save.
        await _saved_as(daemon, session_id, model="claude-opus-5")
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_set_session_model_dispatched_against_a_codex_owned_session_reaches_codex_adapter(
    running_daemon_with_codex, phone_token
):
    """One action serves both agents, and the session's adapter decides which setter runs."""
    daemon, port, fake_sdk_clients, fake_codex_clients = running_daemon_with_codex
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "start_session", "cwd": "/tmp/some-repo", "agent": "codex"})
        started = await phone.next_event()
        session_id = started["session_id"]

        await phone.send_action(
            {"kind": "set_session_model", "session_id": session_id, "model": "gpt-5.1-codex-mini"}
        )
        confirm = await phone.next_event()
        assert confirm["type"] == "session_model"
        assert confirm["data"]["model"] == "gpt-5.1-codex-mini"

        assert daemon.codex_adapter._sessions[session_id].model == "gpt-5.1-codex-mini"
        assert not fake_sdk_clients
        # Saved, for the session's next start after a restart.
        await _wait_until(
            lambda: session_registry.get_session(session_id, daemon.session_registry_path).model == "gpt-5.1-codex-mini"
        )
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_set_session_sandbox_dispatched_against_a_codex_owned_session_reaches_codex_adapter(
    running_daemon_with_codex, phone_token
):

    daemon, port, fake_sdk_clients, fake_codex_clients = running_daemon_with_codex
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action(
            {"kind": "start_session", "cwd": "/tmp/some-repo", "agent": "codex", "sandbox": "workspace_write"}
        )
        started = await phone.next_event()
        session_id = started["session_id"]

        await phone.send_action(
            {"kind": "set_session_sandbox", "session_id": session_id, "sandbox": "full_access"}
        )
        confirm = await phone.next_event()
        assert confirm["type"] == "session_sandbox"
        assert confirm["data"]["sandbox"] == "full_access"

        assert daemon.codex_adapter._sessions[session_id].sandbox == "full_access"
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_set_session_sandbox_is_a_noop_for_a_claude_owned_session(running_daemon, phone_token):
    """Claude has no sandbox setting. The action must be ignored, with no event sent."""
    daemon, port, _fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "start_session", "cwd": "/tmp/some-repo"})
        started = await phone.next_event()
        session_id = started["session_id"]

        await phone.send_action(
            {"kind": "set_session_sandbox", "session_id": session_id, "sandbox": "full_access"}
        )

        with pytest.raises(asyncio.TimeoutError):
            await phone.next_event(timeout=0.3)
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_stop_task_action_calls_the_sdk_client_and_the_resulting_notification_reaches_the_phone(
    running_daemon, phone_token
):
    """A subagent started with the "Task" tool can outlive the turn that started it, and `interrupt` stops only the
    current turn. The action itself sends the phone nothing: the CLI reports a task_notification once the subagent has
    stopped, and that is what the phone sees."""
    daemon, port, fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "start_session", "cwd": "/tmp/some-repo"})
        started = await phone.next_event()
        session_id = started["session_id"]

        await phone.send_action({"kind": "stop_task", "session_id": session_id, "task_id": "task-1"})
        # The action answers with no event, so wait for the client itself to have been called.
        for _ in range(50):
            if getattr(fake_clients[0], "stopped_task_ids", None):
                break
            await asyncio.sleep(0.01)
        assert fake_clients[0].stopped_task_ids == ["task-1"]

        fake_clients[0].push(
            TaskNotificationMessage(
                subtype="task_notification",
                data={},
                task_id="task-1",
                status="stopped",
                output_file="/tmp/task-1.json",
                summary="Stopped by user",
                uuid="u1",
                session_id=session_id,
                tool_use_id="tool-1",
            )
        )
        notification = await phone.next_event()
        assert notification["type"] == "task_update"
        assert notification["data"]["phase"] == "notification"
        assert notification["data"]["task_id"] == "task-1"
        assert notification["data"]["status"] == "stopped"
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_stop_task_action_is_a_noop_for_an_observed_session(running_daemon, phone_token):
    """An observed session has no client of ours to send the request to."""
    daemon, port, fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        projects_dir = daemon.observe_adapter.projects_dir
        project_dir = projects_dir / "my-repo"
        project_dir.mkdir(parents=True, exist_ok=True)
        (project_dir / "session-xyz.jsonl").touch()

        discovered = await phone.next_event(timeout=3.0)
        assert discovered["type"] == "session_started"
        session_id = discovered["session_id"]

        await phone.send_action({"kind": "stop_task", "session_id": session_id, "task_id": "task-1"})
        await phone.send_action({"kind": "list_active_sessions"})
        # The next thing the phone hears is the answer to its other question, and nothing was started for this one.
        assert (await phone.next_event())["type"] == "active_sessions"
        assert not fake_clients
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_a_read_only_action_for_an_observed_session_with_a_real_transcript_does_not_trigger_an_sdk_resume(
    running_daemon, phone_token
):
    """A resume would take over a transcript that a `claude` in someone's terminal is still writing. Only the actions
    that need a live process (send_message, respond_to_permission) may try one. The transcript here has a real `cwd`,
    because without one a resume would stop early and the test would prove nothing."""
    daemon, port, fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        project_dir = daemon.observe_adapter.projects_dir / "my-repo"
        project_dir.mkdir(parents=True, exist_ok=True)
        (project_dir / "session-live.jsonl").write_text(
            json.dumps({"cwd": str(project_dir), "type": "user", "message": {"role": "user", "content": "hi"}})
            + "\n"
        )

        started = await phone.next_event(timeout=3.0)
        assert started["type"] == "session_started"
        assert started["data"]["mode"] == "observe_only"

        await phone.send_action({"kind": "open_session", "session_id": "session-live"})
        await phone.send_action({"kind": "git_status", "session_id": "session-live"})
        # Reading the transcript can produce other events before the git_status one.
        seen = []
        try:
            while not any(e["type"] == "git_status" for e in seen):
                seen.append(await phone.next_event(timeout=3.0))
        except asyncio.TimeoutError:
            pass
        assert any(e["type"] == "git_status" for e in seen)
        # No client was created, so nothing was resumed.
        assert fake_clients == {}
    finally:
        await phone.close()


# --- A chat of another program is never taken over ----------------------------------------------------------------------


OTHERS_CHAT = "33333333-3333-4333-8333-333333333333"


def _chat_of_another_program(daemon, folder, how: str) -> Path:
    """In the desktop app, whose chats are watched, or in a terminal, whose chats are not unless the person chose so.
    Either way it could be resumed: the transcript names a folder."""
    transcript = daemon.observe_adapter.projects_dir / "repo" / f"{OTHERS_CHAT}.jsonl"
    transcript.write_text(
        json.dumps({"type": "user", "cwd": str(folder), "message": {"role": "user", "content": "hi"}}) + "\n"
    )
    if how == "watched":
        daemon.observe_adapter._get_or_create(OTHERS_CHAT, agent="claude")
    else:
        write_record(account_folders.USUAL_CLAUDE_DIR, OTHERS_CHAT, os.getpid())
    return transcript


@pytest.mark.asyncio
@pytest.mark.parametrize("how", ["watched", "open in a terminal"])
async def test_a_message_for_a_chat_of_another_program_is_refused_in_words(resting_session, monkeypatch, how):
    daemon, folder, clients = resting_session
    transcript = _chat_of_another_program(daemon, folder, how)
    before = transcript.read_bytes()

    async def asked(*args):
        raise AssertionError("asked about the account of a message that cannot be sent")

    monkeypatch.setattr(daemon.login_gate, "holds", asked)
    send = {"kind": "send_message", "session_id": OTHERS_CHAT, "text": "hello", "client_action_id": "c1"}
    echo, error = await _run_together(daemon, send)
    # The echo is what keeps the phone from sending it again.
    assert (echo["type"], echo["data"]["client_action_id"]) == ("user_message", "c1")
    assert error["type"] == "error" and "Your message was not sent." in error["data"]["message"]
    assert "\u201cContinue here\u201d" in error["data"]["message"]
    # One that missed it and sends once more is told that it has arrived.
    [again] = await _run_together(daemon, send)
    assert (again["type"], again["data"]["reason"]) == ("action_rejected", "already_sent")

    [compacted] = await _run_together(daemon, {"kind": "compact", "session_id": OTHERS_CHAT})
    assert compacted["type"] == "error" and "Continue here" in compacted["data"]["message"]
    assert clients == [] and transcript.read_bytes() == before


@pytest.mark.asyncio
@pytest.mark.parametrize("how", ["watched", "open in a terminal"])
async def test_no_action_takes_over_a_chat_of_another_program(resting_session, how):
    daemon, folder, clients = resting_session
    transcript = _chat_of_another_program(daemon, folder, how)
    before = transcript.read_bytes()
    kinds = {*daemon._session_handlers, "hand_over", "of a newer phone"} - {"send_message", "compact"}
    assert "respond_to_permission" in kinds
    for kind in sorted(kinds):
        await _run_together(daemon, {"kind": kind, "session_id": OTHERS_CHAT, "request_id": "r", "decision": "allow"})
        assert await daemon._resolve_session_adapter(kind, OTHERS_CHAT) in (None, daemon.observe_adapter)
    assert clients == [] and transcript.read_bytes() == before
    assert session_registry.get_session(OTHERS_CHAT, daemon.session_registry_path) is None


@pytest.mark.asyncio
async def test_a_message_for_a_codex_chat_of_the_computer_does_not_promise_what_cannot_be_done(resting_session):
    daemon, _folder, _clients = resting_session
    daemon.observe_adapter._get_or_create("rollout-1", agent="codex")
    _echo, error = await _run_together(daemon, {"kind": "send_message", "session_id": "rollout-1", "text": "hello"})
    assert "Codex" in error["data"]["message"] and "Continue here" not in error["data"]["message"]


@pytest.mark.asyncio
async def test_a_chat_that_a_crashed_terminal_left_behind_is_taken_up(resting_session):
    """Nobody has it open, so there is nothing to protect."""
    daemon, folder, clients = resting_session
    _chat_of_another_program(daemon, folder, "open in a terminal")
    write_record(
        account_folders.USUAL_CLAUDE_DIR, OTHERS_CHAT, os.getpid(), "busy", procStart="Fri Jan  2 03:04:05 2026"
    )
    await _run_together(daemon, {"kind": "send_message", "session_id": OTHERS_CHAT, "text": "hello"})
    assert [client.options.resume for client in clients] == [OTHERS_CHAT]


@pytest.mark.asyncio
async def test_a_chat_this_app_has_run_is_taken_up_although_it_is_open_elsewhere(resting_session):
    daemon, _folder, clients = resting_session
    write_record(account_folders.USUAL_CLAUDE_DIR, "s1", os.getpid())
    await _run_together(daemon, {"kind": "send_message", "text": "hello"})
    assert [client.options.resume for client in clients] == ["s1"]


@pytest.mark.asyncio
async def test_a_permission_answer_reaches_the_terminal_that_asked(running_daemon, phone_token, tmp_path):
    """The transcript names a folder, so the chat could be resumed instead, and the terminal would wait for ever."""
    daemon, port, fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        project_dir = daemon.observe_adapter.projects_dir / "my-repo"
        project_dir.mkdir(parents=True, exist_ok=True)
        (project_dir / "session-live.jsonl").write_text(
            json.dumps({"type": "user", "cwd": str(tmp_path), "message": {"role": "user", "content": "hi"}}) + "\n"
        )
        assert (await phone.next_event(timeout=3.0))["type"] == "session_started"
        hook = asyncio.create_task(ask(daemon.observe_adapter.socket_path, "session-live"))
        while (event := await phone.next_event())["type"] != "permission_request":
            pass
        answer = {"request_id": event["data"]["request_id"], "decision": "allow"}
        await phone.send_action({"kind": "respond_to_permission", "session_id": "session-live", **answer})
        assert decided(await asyncio.wait_for(hook, timeout=2.0)) == "allow"
        assert fake_clients == {}
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_set_session_auto_approve_is_a_noop_for_an_sdk_owned_session(running_daemon, phone_token):
    """Only observed sessions have this setting; SDKAdapter has no such method. A phone that sends the action for an
    SDK-owned session must not break anything."""
    daemon, port, fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "start_session", "cwd": "/tmp/some-repo"})
        started = await phone.next_event()
        session_id = started["session_id"]

        await phone.send_action(
            {"kind": "set_session_auto_approve", "session_id": session_id, "auto_approve": True}
        )

        # The ignored action is not answered, so a second one shows that the connection still works.
        await phone.send_action(
            {"kind": "set_session_model", "session_id": session_id, "model": "claude-opus-5"}
        )
        confirm = await phone.next_event()
        assert confirm["type"] == "session_model"
        assert confirm["data"]["model"] == "claude-opus-5"
        assert fake_clients[0].disconnected is False
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_set_session_permission_mode_and_set_session_model_are_a_noop_for_an_observed_session(
    running_daemon, phone_token
):
    """An observed session has no client of ours to send either request to."""
    daemon, port, _fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        project_dir = daemon.observe_adapter.projects_dir / "my-repo"
        project_dir.mkdir(parents=True, exist_ok=True)
        (project_dir / "session-live.jsonl").touch()

        started = await phone.next_event(timeout=3.0)
        assert started["type"] == "session_started"
        assert started["data"]["mode"] == "observe_only"

        await phone.send_action({"kind": "open_session", "session_id": "session-live"})

        await phone.send_action(
            {"kind": "set_session_permission_mode", "session_id": "session-live", "permission_mode": "plan"}
        )
        await phone.send_action(
            {"kind": "set_session_model", "session_id": "session-live", "model": "claude-opus-5"}
        )

        # No answer to either, and no registry row: the registry holds only sessions this companion runs.
        seen = []
        try:
            while True:
                seen.append(await phone.next_event(timeout=0.3))
        except asyncio.TimeoutError:
            pass
        assert not any(e["type"] in ("session_permission_mode", "session_model") for e in seen)
        assert session_registry.get_session("session-live", daemon.session_registry_path) is None
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_a_set_session_permission_mode_dispatched_right_after_end_session_cannot_resurrect_it(
    running_daemon, phone_token
):
    """The live change can still succeed when it is handled just before the session ends, and its save sets the registry
    row to 'active'. _persist_sdk_session_registry must leave a row marked ended alone, or the session could be resumed
    later.

    Which of the two actions gets there first varies from run to run, so only the final status is checked. A change that
    reaches a closed client is tested in test_sdk_adapter.py."""
    daemon, port, _fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "start_session", "cwd": "/tmp/some-repo"})
        started = await phone.next_event()
        session_id = started["session_id"]

        await phone.send_action({"kind": "end_session", "session_id": session_id})
        await phone.send_action(
            {"kind": "set_session_permission_mode", "session_id": session_id, "permission_mode": "plan"}
        )

        try:
            while True:
                await phone.next_event(timeout=0.3)
        except asyncio.TimeoutError:
            pass

        assert session_registry.get_session(session_id, daemon.session_registry_path).status == "ended"
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_a_set_session_model_dispatched_right_after_end_session_cannot_resurrect_it(
    running_daemon, phone_token
):
    """The model counterpart of the test above."""
    daemon, port, _fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "start_session", "cwd": "/tmp/some-repo"})
        started = await phone.next_event()
        session_id = started["session_id"]

        await phone.send_action({"kind": "end_session", "session_id": session_id})
        await phone.send_action(
            {"kind": "set_session_model", "session_id": session_id, "model": "claude-opus-5"}
        )

        try:
            while True:
                await phone.next_event(timeout=0.3)
        except asyncio.TimeoutError:
            pass

        assert session_registry.get_session(session_id, daemon.session_registry_path).status == "ended"
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_catch_me_up_succeeds_for_a_fresh_session_after_a_restart(running_daemon, phone_token):
    """After a restart the digest needs the session's settings from the registry and its transcript, found by the
    session's own id."""
    from companion import digest as digest_module

    daemon, port, _fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "start_session", "cwd": "/tmp/some-repo"})
        started = await phone.next_event()
        session_id = started["session_id"]
        real_cwd = daemon.sdk_adapter.get_cwd(session_id)

        # A restart, with the transcript where the real CLI writes it: under the session's own id.
        project_dir = daemon.observe_adapter.projects_dir / "my-repo"
        project_dir.mkdir(parents=True, exist_ok=True)
        (project_dir / f"{session_id}.jsonl").write_text(
            json.dumps(
                {
                    "type": "assistant",
                    "cwd": real_cwd,
                    "message": {"role": "assistant", "content": [{"type": "text", "text": "did a thing"}]},
                }
            )
            + "\n"
        )
        await _simulate_ungraceful_restart(daemon, session_id)

        async def _fake_generate_digest(transcript_events, **kwargs):
            return "Made progress on the thing."

        original_generate = digest_module.generate_digest
        digest_module.generate_digest = _fake_generate_digest
        try:
            await phone.send_action({"kind": "get_session_digest", "session_id": session_id})
            # The resume's own session_started, and the observer's for the same file, can come before the digest.
            event = await phone.next_event()
            while event["type"] != "session_digest":
                event = await phone.next_event()
        finally:
            digest_module.generate_digest = original_generate

        assert event["type"] == "session_digest"
        assert event["data"]["available"] is True
        assert event["data"]["text"] == "Made progress on the thing."
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_send_message_for_a_stale_session_id_resumes_it_from_its_own_transcript(
    running_daemon, phone_token
):
    """A companion restart empties sdk_adapter's memory, but the phone still has the id. The daemon must resume the
    session from its transcript, in the transcript's own cwd, and then deliver the message. Not when another program has
    the chat; see the tests of that further down."""
    daemon, port, fake_clients = running_daemon
    projects_dir = daemon.observe_adapter.projects_dir
    project_dir = projects_dir / "my-repo"
    project_dir.mkdir(parents=True, exist_ok=True)
    _write_untouched_for_a_day(
        project_dir / "old-session-1.jsonl",
        json.dumps({"type": "user", "cwd": "/tmp/some-repo", "message": {"role": "user", "content": "hi"}}) + "\n",
    )

    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action(
            {"kind": "send_message", "session_id": "old-session-1", "text": "still there?"}
        )

        # The resume announces the session before the message goes through.
        await _next_sdk_session_started(phone, "old-session-1")

        message_event = await phone.next_event()
        assert message_event["type"] == "user_message"
        assert message_event["data"]["text"] == "still there?"
        assert message_event["session_id"] == "old-session-1"

        assert fake_clients[0].options.resume == "old-session-1"
        # connect() resolves symlinks; on macOS /tmp is one.
        assert fake_clients[0].options.cwd == os.path.realpath("/tmp/some-repo")
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_send_message_for_a_session_id_with_no_matching_transcript_still_warns_and_drops(
    running_daemon, phone_token
):
    """No transcript and no registry row: nothing to resume. The phone has to be told, or the person is left waiting for
    an answer that will not come."""
    daemon, port, _fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action(
            {"kind": "send_message", "session_id": "never-existed", "text": "hello?"}
        )
        event = await phone.next_event()
        assert event["type"] == "session_unavailable"
        assert event["session_id"] == "never-existed"
    finally:
        await phone.close()


async def _registry_has_messages(daemon: CompanionDaemon, session_id: str) -> Optional[bool]:
    """The forwarder records a first message just after sending its echo, so the phone can see it first."""
    for _ in range(100):
        record = session_registry.get_session(session_id, daemon.session_registry_path)
        if record is not None and record.has_messages:
            return True
        await asyncio.sleep(0.01)
    record = session_registry.get_session(session_id, daemon.session_registry_path)
    return None if record is None else record.has_messages


@pytest.mark.asyncio
async def test_a_session_that_never_got_a_message_starts_again_under_its_own_id_after_a_restart(
    running_daemon, phone_token
):
    """The CLI writes a transcript only with the first message, so a session started and left empty has nothing
    to resume after a companion restart. Its first message still reaches it: the session starts again under the
    same id, in its saved folder, with its saved settings."""
    daemon, port, fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action(
            {"kind": "start_session", "cwd": "/tmp/some-repo", "model": "claude-opus-5", "permission_mode": "plan"}
        )
        started = await phone.next_event()
        session_id = started["session_id"]
        real_cwd = daemon.sdk_adapter.get_cwd(session_id)
        # The phone hears the session started before its row is written, so wait for the row.
        await _wait_until(
            lambda: session_registry.get_session(session_id, daemon.session_registry_path) is not None, timeout=5.0
        )
        assert session_registry.get_session(session_id, daemon.session_registry_path).has_messages is False
        await _simulate_ungraceful_restart(daemon, session_id)

        await phone.send_action({"kind": "send_message", "session_id": session_id, "text": "first words"})

        restarted = await _next_sdk_session_started(phone, session_id)
        assert restarted["data"]["model"] == "claude-opus-5"
        assert restarted["data"]["permission_mode"] == "plan"
        message_event = await phone.next_event()
        assert message_event["type"] == "user_message"
        assert message_event["data"]["text"] == "first words"
        options = fake_clients[len(fake_clients) - 1].options
        assert options.resume is None
        assert options.session_id == session_id
        assert options.cwd == real_cwd
        assert await _registry_has_messages(daemon, session_id) is True
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_a_session_that_had_messages_is_not_started_afresh_when_its_transcript_is_gone(
    running_daemon, phone_token
):
    """A session that did get messages but has no transcript any more had it cleaned up by the CLI: starting it
    afresh would silently drop the conversation the phone still shows, so the phone hears it is unavailable."""
    daemon, port, fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "start_session", "cwd": "/tmp/some-repo"})
        session_id = (await phone.next_event())["session_id"]
        await phone.send_action({"kind": "send_message", "session_id": session_id, "text": "hello"})
        assert (await phone.next_event())["type"] == "user_message"
        assert await _registry_has_messages(daemon, session_id) is True
        clients_before = len(fake_clients)
        await _simulate_ungraceful_restart(daemon, session_id)

        await phone.send_action({"kind": "send_message", "session_id": session_id, "text": "still there?"})

        event = await phone.next_event()
        assert event["type"] == "session_unavailable"
        assert event["session_id"] == session_id
        assert len(fake_clients) == clients_before
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_compact_action_routes_to_the_owning_sdk_session_without_a_user_message_event(
    running_daemon, phone_token
):
    """Unlike send_message, it must not show up in the chat as something the person wrote."""
    daemon, port, fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "start_session", "cwd": "/tmp/some-repo"})
        started = await phone.next_event()
        session_id = started["session_id"]
        client = fake_clients[0]

        await phone.send_action({"kind": "compact", "session_id": session_id})

        queued = await client.connected_prompt.__anext__()
        assert queued["message"]["content"] == "/compact"
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_git_status_action_returns_a_real_status_snapshot(running_daemon, phone_token, tmp_path):
    """The answer is an event of the session itself, made in the session's own folder. The git part is tested in
    test_git_status.py."""
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "T"], cwd=repo, check=True)
    (repo / "README.md").write_text("hi\n")
    subprocess.run(["git", "add", "README.md"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "Initial"], cwd=repo, check=True)
    (repo / "README.md").write_text("changed\n")

    daemon, port, _fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "start_session", "cwd": str(repo)})
        started = await phone.next_event()
        session_id = started["session_id"]

        await phone.send_action({"kind": "git_status", "session_id": session_id})

        event = await phone.next_event()
        assert event["type"] == "git_status"
        assert event["data"]["is_git_repo"] is True
        assert "README.md" in event["data"]["modified"]
        assert event["data"]["last_commit"] == "Initial"
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_git_diff_action_returns_a_real_diff(running_daemon, phone_token, tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "T"], cwd=repo, check=True)
    (repo / "README.md").write_text("original\n")
    subprocess.run(["git", "add", "README.md"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "Initial"], cwd=repo, check=True)
    (repo / "README.md").write_text("updated\n")

    daemon, port, _fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "start_session", "cwd": str(repo)})
        started = await phone.next_event()
        session_id = started["session_id"]

        await phone.send_action({"kind": "git_diff", "session_id": session_id, "path": "README.md"})

        event = await phone.next_event()
        assert event["type"] == "git_diff"
        assert event["data"]["is_binary"] is False
        assert "+updated" in event["data"]["diff"]
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_get_file_content_action_returns_a_changed_files_real_content(running_daemon, phone_token, tmp_path):
    """The answer is an event of the session itself. Which files may be read is tested in test_git_status.py."""
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "T"], cwd=repo, check=True)
    (repo / "README.md").write_text("original\n")
    subprocess.run(["git", "add", "README.md"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "Initial"], cwd=repo, check=True)
    (repo / "README.md").write_text("updated\n")

    daemon, port, _fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "start_session", "cwd": str(repo)})
        started = await phone.next_event()
        session_id = started["session_id"]

        await phone.send_action({"kind": "get_file_content", "session_id": session_id, "path": "README.md"})

        event = await phone.next_event()
        assert event["type"] == "file_content"
        assert event["data"]["ok"] is True
        assert event["data"]["content"] == "updated\n"
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_get_file_content_action_missing_path_emits_a_rejection_event_not_a_silent_drop(
    running_daemon, phone_token, tmp_path
):
    """The phone has to hear why, or its editor would wait for ever."""
    daemon, port, _fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "start_session", "cwd": str(tmp_path)})
        started = await phone.next_event()
        session_id = started["session_id"]

        await phone.send_action({"kind": "get_file_content", "session_id": session_id})

        event = await phone.next_event()
        assert event["type"] == "file_content"
        assert event["data"]["ok"] is False
        assert event["data"]["reason"] == "missing_path"
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_write_session_file_action_overwrites_the_file_and_reports_success(
    running_daemon, phone_token, tmp_path
):
    """The way through the daemon only; conflicts and refusals are tested in test_git_status.py."""
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "T"], cwd=repo, check=True)
    (repo / "README.md").write_text("original\n")
    subprocess.run(["git", "add", "README.md"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "Initial"], cwd=repo, check=True)
    (repo / "README.md").write_text("updated\n")

    daemon, port, _fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "start_session", "cwd": str(repo)})
        started = await phone.next_event()
        session_id = started["session_id"]

        await phone.send_action(
            {
                "kind": "write_session_file",
                "session_id": session_id,
                "path": "README.md",
                "previous_content": "updated\n",
                "new_content": "fixed typo\n",
            }
        )

        event = await phone.next_event()
        assert event["type"] == "write_session_file"
        assert event["data"]["ok"] is True
        assert (repo / "README.md").read_text() == "fixed typo\n"
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_write_session_file_action_missing_input_emits_a_rejection_event_not_a_silent_drop(
    running_daemon, phone_token, tmp_path
):
    daemon, port, _fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "start_session", "cwd": str(tmp_path)})
        started = await phone.next_event()
        session_id = started["session_id"]

        await phone.send_action(
            {"kind": "write_session_file", "session_id": session_id, "path": "README.md"}
        )

        event = await phone.next_event()
        assert event["type"] == "write_session_file"
        assert event["data"]["ok"] is False
        assert event["data"]["reason"] == "missing_input"
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_write_session_file_action_serializes_concurrent_writes_to_the_same_path(
    running_daemon, phone_token, tmp_path, monkeypatch
):
    """write_session_file refuses a save when the file is no longer what the phone last read. Two saves at once could
    both pass that check on the same old content, and one would silently overwrite the other. So the daemon lets in one
    save per file at a time, and the second must see the first one's text and be refused."""
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "T"], cwd=repo, check=True)
    (repo / "README.md").write_text("original\n")
    subprocess.run(["git", "add", "README.md"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "Initial"], cwd=repo, check=True)
    (repo / "README.md").write_text("updated\n")

    real_write = git_status.write_session_file
    active = 0
    max_active = 0
    counter_lock = threading.Lock()

    def slow_write(cwd, path, previous_content, new_content):
        nonlocal active, max_active
        with counter_lock:
            active += 1
            max_active = max(max_active, active)
        try:
            time.sleep(0.1)  # long enough for the two to overlap if nothing kept them apart
            return real_write(cwd, path, previous_content, new_content)
        finally:
            with counter_lock:
                active -= 1

    monkeypatch.setattr(git_status, "write_session_file", slow_write)

    daemon, port, _fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "start_session", "cwd": str(repo)})
        started = await phone.next_event()
        session_id = started["session_id"]

        await phone.send_action(
            {
                "kind": "write_session_file",
                "session_id": session_id,
                "path": "README.md",
                "previous_content": "updated\n",
                "new_content": "from_a\n",
            }
        )
        await phone.send_action(
            {
                "kind": "write_session_file",
                "session_id": session_id,
                "path": "README.md",
                "previous_content": "updated\n",
                "new_content": "from_b\n",
            }
        )

        event1 = await phone.next_event()
        event2 = await phone.next_event()
    finally:
        await phone.close()

    # Never two inside write_session_file at once, although both were asked for together.
    assert max_active == 1

    results = [event1["data"]["ok"], event2["data"]["ok"]]
    assert sorted(results) == [False, True]  # exactly one succeeded
    failed_event = event1 if event1["data"]["ok"] is False else event2
    assert failed_event["data"]["reason"] == "conflict"

    # One writer's content, never a mix.
    assert (repo / "README.md").read_text() in ("from_a\n", "from_b\n")


@pytest.mark.asyncio
async def test_git_status_with_no_known_cwd_reports_not_a_repo_rather_than_crashing(
    running_daemon, phone_token
):
    daemon, port, _fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        # A session with no folder: SDKAdapter.get_cwd returns None.
        await phone.send_action({"kind": "start_session", "cwd": None})
        started = await phone.next_event()
        session_id = started["session_id"]

        await phone.send_action({"kind": "git_status", "session_id": session_id})

        event = await phone.next_event()
        assert event["type"] == "git_status"
        assert event["data"]["is_git_repo"] is False
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_get_session_digest_action_with_no_known_cwd_reports_unavailable(running_daemon, phone_token):
    """With no folder there is no transcript to read, so neither the history nor the model is asked."""
    from companion import digest as digest_module
    from companion import history as history_module

    daemon, port, _fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "start_session", "cwd": None})
        started = await phone.next_event()
        session_id = started["session_id"]

        calls = {"read_session_history": 0, "generate_digest": 0}

        async def _should_not_be_called_generate_digest(*args, **kwargs):
            calls["generate_digest"] += 1
            return "should never run"

        def _should_not_be_called_read_history(*args, **kwargs):
            calls["read_session_history"] += 1
            return []

        original_read = history_module.read_session_history
        original_generate = digest_module.generate_digest
        history_module.read_session_history = _should_not_be_called_read_history
        digest_module.generate_digest = _should_not_be_called_generate_digest
        try:
            await phone.send_action({"kind": "get_session_digest", "session_id": session_id})
            event = await phone.next_event()
        finally:
            history_module.read_session_history = original_read
            digest_module.generate_digest = original_generate

        assert event["type"] == "session_digest"
        assert event["data"]["available"] is False
        assert calls == {"read_session_history": 0, "generate_digest": 0}
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_get_session_digest_action_threads_the_effective_cli_env_through(
    running_daemon, phone_token
):
    """The digest runs a `claude` of its own. On a personal account it needs the same token a session gets, or "Catch me
    up" fails to log in while the sessions themselves work."""
    from companion import digest as digest_module
    from companion import history as history_module

    daemon, port, _fake_clients = running_daemon
    daemon.config.active_account = "personal"
    daemon.config.personal_oauth_token = "sk-ant-oat01-test"
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "start_session", "cwd": "/tmp/some-repo"})
        started = await phone.next_event()
        session_id = started["session_id"]

        captured = {}

        def _fake_read_session_history(sid, projects_dir=None):
            return [{"type": "assistant_message", "timestamp": "t1", "data": {"text": "hi"}}]

        async def _fake_generate_digest(transcript_events, **kwargs):
            captured.update(kwargs)
            return "summary"

        original_read = history_module.read_session_history
        original_generate = digest_module.generate_digest
        history_module.read_session_history = _fake_read_session_history
        digest_module.generate_digest = _fake_generate_digest
        try:
            await phone.send_action({"kind": "get_session_digest", "session_id": session_id})
            await phone.next_event()
        finally:
            history_module.read_session_history = original_read
            digest_module.generate_digest = original_generate

        assert captured["env"]["CLAUDE_CODE_OAUTH_TOKEN"] == "sk-ant-oat01-test"
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_get_session_digest_action_with_a_resolvable_cwd_returns_the_generated_text(
    running_daemon, phone_token
):
    from companion import digest as digest_module
    from companion import history as history_module

    daemon, port, _fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "start_session", "cwd": "/tmp/some-repo"})
        started = await phone.next_event()
        session_id = started["session_id"]

        def _fake_read_session_history(sid, projects_dir=None):
            assert sid == session_id
            return [{"type": "assistant_message", "timestamp": "t1", "data": {"text": "did a thing"}}]

        async def _fake_generate_digest(transcript_events, **kwargs):
            assert transcript_events == [
                {"type": "assistant_message", "timestamp": "t1", "data": {"text": "did a thing"}}
            ]
            return "Added a feature and it's working."

        original_read = history_module.read_session_history
        original_generate = digest_module.generate_digest
        history_module.read_session_history = _fake_read_session_history
        digest_module.generate_digest = _fake_generate_digest
        try:
            await phone.send_action({"kind": "get_session_digest", "session_id": session_id})
            event = await phone.next_event()
        finally:
            history_module.read_session_history = original_read
            digest_module.generate_digest = original_generate

        assert event["type"] == "session_digest"
        assert event["data"]["available"] is True
        assert event["data"]["text"] == "Added a feature and it's working."
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_get_session_digest_action_reports_unavailable_when_generation_fails(
    running_daemon, phone_token
):
    """generate_digest answers None for any failure, and the phone must hear that no digest is available."""
    from companion import digest as digest_module
    from companion import history as history_module

    daemon, port, _fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "start_session", "cwd": "/tmp/some-repo"})
        started = await phone.next_event()
        session_id = started["session_id"]

        async def _fake_generate_digest_returns_none(*args, **kwargs):
            return None

        original_read = history_module.read_session_history
        original_generate = digest_module.generate_digest
        history_module.read_session_history = lambda sid, projects_dir=None: [
            {"type": "assistant_message", "timestamp": "t1", "data": {"text": "did a thing"}}
        ]
        digest_module.generate_digest = _fake_generate_digest_returns_none
        try:
            await phone.send_action({"kind": "get_session_digest", "session_id": session_id})
            event = await phone.next_event()
        finally:
            history_module.read_session_history = original_read
            digest_module.generate_digest = original_generate

        assert event["type"] == "session_digest"
        assert event["data"]["available"] is False
        assert event["data"]["text"] is None
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_sessions_activity_reports_each_session_without_calling_a_model(running_daemon, phone_token):
    from companion import digest as digest_module
    from companion import history as history_module

    daemon, port, _fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "start_session", "cwd": "/tmp/some-repo"})
        own_id = (await phone.next_event())["session_id"]

        def _fake_read_recent_events(sid, projects_dir=None, **_kwargs):
            if sid == "gone":
                return None
            return [{"type": "assistant_message", "timestamp": "t1", "data": {"text": "## Done\n\nAll `12` pass."}}]

        async def _must_not_be_called(*args, **kwargs):
            raise AssertionError("activity must not call a model")

        original = (history_module.read_recent_events, digest_module.generate_digest,
                    digest_module.compose_cross_session_digest)
        history_module.read_recent_events = _fake_read_recent_events
        digest_module.generate_digest = digest_module.compose_cross_session_digest = _must_not_be_called
        try:
            await phone.send_action({"kind": "get_sessions_activity", "session_ids": [own_id, "watched-1", "gone", 7]})
            event = await phone.next_event()
        finally:
            (history_module.read_recent_events, digest_module.generate_digest,
             digest_module.compose_cross_session_digest) = original

        assert (event["session_id"], event["type"]) == ("_sessions_activity", "sessions_activity")
        by_id = {s["session_id"]: s for s in event["data"]["sessions"]}
        assert by_id[own_id] == {
            "session_id": own_id, "own": True, "last": "Done All 12 pass.", "waiting": None,
            "notes": "agent: ## Done All `12` pass.",
        }
        assert by_id["watched-1"]["own"] is False
        assert by_id["gone"] == {"session_id": "gone", "own": None, "last": None, "waiting": None, "notes": None}
        assert 7 not in by_id
    finally:
        await phone.close()


# --- compose_digest ---------------------------------------------------------


@pytest.mark.asyncio
async def test_compose_digest_action_responds_on_the_cross_session_digest_sentinel(running_daemon, phone_token):
    """The digest is about no single session, so it goes out on an id of its own."""
    from companion import digest as digest_module

    daemon, port, _fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        summaries = [{"device_label": "Mac A", "cwd": "/repo", "agent": "claude_code", "text": "doing a thing"}]

        async def _fake_compose(received_summaries, **kwargs):
            assert received_summaries == summaries
            return "- Mac A (claude_code): doing a thing"

        original_compose = digest_module.compose_cross_session_digest
        digest_module.compose_cross_session_digest = _fake_compose
        try:
            await phone.send_action({"kind": "compose_digest", "session_summaries": summaries})
            event = await phone.next_event()
        finally:
            digest_module.compose_cross_session_digest = original_compose

        assert event["session_id"] == "_cross_session_digest"
        assert event["type"] == "cross_session_digest"
        assert event["data"]["available"] is True
        assert event["data"]["text"] == "- Mac A (claude_code): doing a thing"
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_compose_digest_action_reports_unavailable_when_composition_fails(running_daemon, phone_token):
    from companion import digest as digest_module

    daemon, port, _fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        async def _fake_compose_returns_none(*args, **kwargs):
            return None

        original_compose = digest_module.compose_cross_session_digest
        digest_module.compose_cross_session_digest = _fake_compose_returns_none
        try:
            await phone.send_action({"kind": "compose_digest", "session_summaries": []})
            event = await phone.next_event()
        finally:
            digest_module.compose_cross_session_digest = original_compose

        assert event["type"] == "cross_session_digest"
        assert event["data"]["available"] is False
        assert event["data"]["text"] is None
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_compose_digest_action_with_no_session_summaries_field_defaults_to_an_empty_list(
    running_daemon, phone_token
):
    """An action that leaves the field out is answered as one with no sessions, not dropped."""
    from companion import digest as digest_module

    daemon, port, _fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        received = {}

        async def _fake_compose(received_summaries, **kwargs):
            received["summaries"] = received_summaries
            return "Nothing active."

        original_compose = digest_module.compose_cross_session_digest
        digest_module.compose_cross_session_digest = _fake_compose
        try:
            await phone.send_action({"kind": "compose_digest"})
            event = await phone.next_event()
        finally:
            digest_module.compose_cross_session_digest = original_compose

        assert received["summaries"] == []
        assert event["data"]["available"] is True
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_start_session_records_the_resolved_cwd_as_recent(running_daemon, phone_token, tmp_path):
    # Where the running_daemon fixture keeps daemon.recents_path.
    recents_path = str(tmp_path / "recent_projects.json")

    daemon, port, _fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "start_session", "cwd": "/tmp/some-repo"})
        await phone.next_event()  # session_started

        await _wait_until(lambda: os.path.exists(recents_path))
        with open(recents_path) as f:
            # connect() resolves symlinks, and on macOS /tmp is one. history.py compares folders by their resolved path.
            assert json.load(f) == [os.path.realpath("/tmp/some-repo")]
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_the_phone_hears_of_a_session_only_once_it_is_noted(running_daemon, phone_token, monkeypatch):
    """What the phone does with it at once has to find it: a changed permission mode would be forgotten for a later
    resume, and an end would be overwritten by a note that says it runs. The loop that looks for sessions nobody
    forwards must not be faster either, so the note takes several of its rounds here."""
    daemon, port, _fake_clients = running_daemon
    daemon.config.observe_scan_interval = 0.02
    upsert = session_registry.upsert_session

    def slow_upsert(*args, **kwargs):
        time.sleep(0.3)
        upsert(*args, **kwargs)

    phone = await _FakePhone.connect(port, phone_token)
    try:
        monkeypatch.setattr(session_registry, "upsert_session", slow_upsert)
        await phone.send_action({"kind": "start_session", "cwd": "/tmp/some-repo"})
        started = await phone.next_event()
        assert started["type"] == "session_started"
        assert session_registry.get_session(started["session_id"], daemon.session_registry_path) is not None
        assert not daemon._starting
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_a_session_that_ended_while_it_was_starting_is_not_noted_as_running(running_daemon):
    daemon, _port, _fake_clients = running_daemon
    await daemon._record_started_session(
        "ended-already", daemon.sdk_adapter, "/tmp/some-repo", None, None, daemon.accounts.usual(CLAUDE)
    )
    assert session_registry.get_session("ended-already", daemon.session_registry_path) is None


@pytest.mark.asyncio
async def test_a_session_that_runs_is_not_reported_as_failed_when_noting_it_fails(
    running_daemon, phone_token, tmp_path
):
    daemon, port, fake_clients = running_daemon
    (tmp_path / "not-a-folder").write_text("")
    daemon.recents_path = str(tmp_path / "not-a-folder" / "recent_projects.json")
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "start_session", "cwd": "/tmp/some-repo", "client_request_id": "r1"})
        started = await phone.next_event()
        assert started["type"] == "session_started"

        # The next thing the phone hears is about its message, not that the start failed.
        await phone.send_action({"kind": "send_message", "session_id": started["session_id"], "text": "hello"})
        assert (await phone.next_event())["type"] == "user_message"
        # And the session can still be resumed after a restart.
        assert session_registry.get_session(started["session_id"], daemon.session_registry_path) is not None
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_list_active_sessions_action_returns_a_snapshot_of_both_adapters(running_daemon, phone_token):
    """session_started is sent once. A session list that opens later has only this snapshot to learn what is running."""
    daemon, port, _fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "start_session", "cwd": "/tmp/some-repo"})
        started = await phone.next_event()
        sdk_session_id = started["session_id"]

        project_dir = daemon.observe_adapter.projects_dir / "my-repo"
        project_dir.mkdir(parents=True, exist_ok=True)
        (project_dir / "observed-session-1.jsonl").touch()
        await phone.next_event()  # that transcript's own session_started

        await phone.send_action({"kind": "list_active_sessions"})
        event = await phone.next_event()

        assert event["type"] == "active_sessions"
        assert event["session_id"] == "_active_sessions"
        by_id = {s["session_id"]: s for s in event["data"]["sessions"]}
        assert by_id[sdk_session_id]["mode"] == "sdk_owned"
        assert by_id[sdk_session_id]["cwd"] == os.path.realpath("/tmp/some-repo")
        assert by_id[sdk_session_id]["active"] is True
        # The phone labels each session by its agent.
        assert by_id[sdk_session_id]["agent"] == "claude_code"
        assert by_id["observed-session-1"]["mode"] == "observe_only"
        assert by_id["observed-session-1"]["active"] is True
        assert by_id["observed-session-1"]["agent"] == "claude_code"
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_list_active_sessions_includes_a_live_codex_session(running_daemon_with_codex, phone_token):
    """Without it a running Codex session would vanish from the phone's list each time the list is opened again."""
    daemon, port, _fake_sdk_clients, _fake_codex_clients = running_daemon_with_codex
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "start_session", "cwd": "/tmp/some-repo", "agent": "codex"})
        started = await phone.next_event()
        codex_session_id = started["session_id"]

        await phone.send_action({"kind": "list_active_sessions"})
        event = await phone.next_event()

        by_id = {s["session_id"]: s for s in event["data"]["sessions"]}
        assert by_id[codex_session_id]["mode"] == "sdk_owned"
        assert by_id[codex_session_id]["active"] is True
        assert by_id[codex_session_id]["agent"] == "codex"
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_list_active_sessions_labels_an_observed_codex_session_correctly(
    relay, companion_token, phone_token, tmp_path
):
    """ObserveAdapter finds both agents' sessions, so the label has to come from the session."""
    _app, port, _db_path = relay
    projects_dir = tmp_path / "projects"
    projects_dir.mkdir()
    codex_sessions_dir = tmp_path / "codex-sessions"
    today = datetime.now().date()
    day_dir = codex_sessions_dir / today.strftime("%Y") / today.strftime("%m") / today.strftime("%d")
    day_dir.mkdir(parents=True)
    first_line = {"type": "session_meta", "payload": {"originator": "some_client"}}
    (day_dir / "rollout-observed-codex.jsonl").write_text(json.dumps(first_line) + "\n")

    observe_adapter = ObserveAdapter(
        projects_dir=str(projects_dir),
        codex_sessions_dir=str(codex_sessions_dir),
        socket_path=_short_socket_path(),
        watch_poll_interval=0.02,
        tail_poll_interval=0.02,
    )
    daemon = CompanionDaemon(
        _fast_config(port, companion_token),
        observe_adapter=observe_adapter,
        recents_path=str(tmp_path / "recent_projects.json"),
        config_path=str(tmp_path / "companion_config.json"),
        session_registry_path=str(tmp_path / "session_registry.db"),
    )
    task = asyncio.create_task(daemon.run())
    await _wait_until(lambda: daemon.state == "connected")
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.next_event()  # the discovered transcript's own session_started

        await phone.send_action({"kind": "list_active_sessions"})
        event = await phone.next_event()

        by_id = {s["session_id"]: s for s in event["data"]["sessions"]}
        assert by_id["rollout-observed-codex"]["mode"] == "observe_only"
        assert by_id["rollout-observed-codex"]["agent"] == "codex"
    finally:
        await phone.close()
        await _stop_daemon(daemon, task)


@pytest.mark.asyncio
async def test_a_codex_session_has_a_row_until_it_ends(running_daemon_with_codex, phone_token):
    """The row is there so that it can be taken up after a restart. One that is over must not be."""
    daemon, port, _fake_sdk_clients, _fake_codex_clients = running_daemon_with_codex
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "start_session", "cwd": "/tmp/some-repo", "agent": "codex"})
        started = await phone.next_event()
        codex_session_id = started["session_id"]

        def row():
            return session_registry.get_session(codex_session_id, daemon.session_registry_path)

        await _wait_until(lambda: row() is not None)
        assert (row().agent, row().status, row().has_messages) == ("codex", "active", False)
        await phone.send_action({"kind": "end_session", "session_id": codex_session_id})
        await _wait_until(lambda: row().status == "ended")
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_list_active_sessions_includes_a_registry_known_session_not_yet_reconnected(
    running_daemon, phone_token
):
    """After a restart a session is not started again until someone needs it, but the phone still has to list it, as not
    active."""
    daemon, port, _fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "start_session", "cwd": "/tmp/some-repo"})
        started = await phone.next_event()
        session_id = started["session_id"]

        # A restart: the memory is gone, the registry row is not.
        await _simulate_ungraceful_restart(daemon, session_id)

        await phone.send_action({"kind": "list_active_sessions"})
        event = await phone.next_event()

        by_id = {s["session_id"]: s for s in event["data"]["sessions"]}
        assert by_id[session_id]["mode"] == "sdk_owned"
        assert by_id[session_id]["active"] is False
        assert by_id[session_id]["cwd"] == os.path.realpath("/tmp/some-repo")
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_list_active_sessions_does_not_duplicate_a_session_already_reconnected(
    running_daemon, phone_token
):
    daemon, port, _fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "start_session", "cwd": "/tmp/some-repo"})
        started = await phone.next_event()
        session_id = started["session_id"]

        await phone.send_action({"kind": "list_active_sessions"})
        event = await phone.next_event()

        matches = [s for s in event["data"]["sessions"] if s["session_id"] == session_id]
        assert len(matches) == 1
        assert matches[0]["active"] is True
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_list_active_sessions_omits_a_session_ended_via_end_session(
    running_daemon, phone_token
):
    """An ended session is gone from the list, not shown as inactive, unlike one whose turn was only cancelled (the test
    below)."""
    daemon, port, _fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "start_session", "cwd": "/tmp/some-repo"})
        started = await phone.next_event()
        session_id = started["session_id"]

        await phone.send_action({"kind": "end_session", "session_id": session_id})
        ended = await phone.next_event()
        assert ended["type"] == "session_ended"

        await phone.send_action({"kind": "list_active_sessions"})
        event = await phone.next_event()

        by_id = {s["session_id"]: s for s in event["data"]["sessions"]}
        assert session_id not in by_id
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_list_active_sessions_reports_a_cancelled_turn_as_still_active(
    running_daemon, phone_token
):
    """Cancel stops the turn only. The session stays open for the next message, so the phone must still show it as
    active."""
    daemon, port, fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "start_session", "cwd": "/tmp/some-repo"})
        started = await phone.next_event()
        session_id = started["session_id"]

        await phone.send_action({"kind": "interrupt", "session_id": session_id})
        # Each action runs as its own task, so wait for the client to have been interrupted before asking for the list.
        await _wait_until(lambda: fake_clients[0].interrupted is True)

        await phone.send_action({"kind": "list_active_sessions"})
        event = await phone.next_event()

        by_id = {s["session_id"]: s for s in event["data"]["sessions"]}
        assert by_id[session_id]["active"] is True
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_list_projects_action_returns_the_picker_list(running_daemon, phone_token, tmp_path, monkeypatch):
    from companion import projects

    projects_dir = tmp_path / "claude-projects"
    real_project = tmp_path / "Projects" / "app"
    real_project.mkdir(parents=True)
    project_dir = projects_dir / "-Users-x-Projects-app"
    project_dir.mkdir(parents=True)
    (project_dir / "session-1.jsonl").write_text(
        json.dumps({"type": "assistant", "cwd": str(real_project)}) + "\n"
    )
    monkeypatch.setattr(projects, "DEFAULT_PROJECTS_DIR", str(projects_dir))

    daemon, port, _fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "list_projects"})

        event = await phone.next_event()
        assert event["type"] == "project_list"
        assert event["session_id"] == "_projects"
        assert event["data"]["projects"] == [
            {"path": str(real_project), "last_used_at": event["data"]["projects"][0]["last_used_at"], "recent": False}
        ]
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_list_project_sessions_action_returns_past_sessions_for_that_cwd(
    running_daemon, phone_token, tmp_path, monkeypatch
):
    from companion import history

    projects_dir = tmp_path / "claude-projects"
    project_dir = projects_dir / "-Users-x-app"
    project_dir.mkdir(parents=True)
    (project_dir / "session-1.jsonl").write_text(
        json.dumps({"type": "user", "cwd": "/Users/x/app", "message": {"role": "user", "content": "fix the bug"}}) + "\n"
    )
    monkeypatch.setattr(history, "DEFAULT_PROJECTS_DIR", str(projects_dir))

    daemon, port, _fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "list_project_sessions", "cwd": "/Users/x/app"})

        event = await phone.next_event()
        assert event["type"] == "session_history_list"
        assert event["data"]["cwd"] == "/Users/x/app"
        assert event["data"]["sessions"][0]["session_id"] == "session-1"
        assert event["data"]["sessions"][0]["preview"] == "fix the bug"
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_get_observe_settings_action_reports_known_and_currently_selected_entrypoints(
    running_daemon, phone_token
):
    daemon, port, _fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "get_observe_settings"})

        event = await phone.next_event()
        assert event["type"] == "observe_settings"
        assert set(event["data"]["known_entrypoints"]) == set(KNOWN_ENTRYPOINTS)
        assert event["data"]["selected_entrypoints"] == sorted(daemon.observe_adapter.get_required_entrypoints())
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_set_observe_entrypoints_action_updates_the_adapter_and_persists_to_config(
    running_daemon, phone_token
):
    """The choice has to survive a restart of the daemon."""
    daemon, port, _fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "set_observe_entrypoints", "entrypoints": ["claude-desktop", "claude-vscode"]})

        event = await phone.next_event()
        assert event["type"] == "observe_settings"
        assert event["data"]["selected_entrypoints"] == ["claude-desktop", "claude-vscode"]
        assert daemon.observe_adapter.get_required_entrypoints() == frozenset({"claude-desktop", "claude-vscode"})

        persisted = load_config(daemon.config_path)
        assert sorted(persisted.observe_entrypoints) == ["claude-desktop", "claude-vscode"]
    finally:
        await phone.close()


async def test_the_phone_switches_the_questions_on_and_off(running_daemon, phone_token):
    daemon, port, _fake_clients = running_daemon
    settings, script = Path(daemon.question_switch.settings_path), Path(daemon.question_switch.program)
    settings.parent.mkdir(parents=True, exist_ok=True)
    before = '{\n  "model": "opus"\n}\n'
    settings.write_text(before)
    phone = await _FakePhone.connect(port, phone_token)

    async def said(action) -> dict:
        await phone.send_action(action)
        event = await phone.next_event()
        assert event["type"] == "observe_settings"
        return event["data"]

    try:
        assert (await said({"kind": "get_observe_settings"}))["questions"] is False
        assert (await said({"kind": "set_observe_questions", "enabled": True}))["questions"] is True
        assert "PermissionRequest" in settings.read_text() and script.exists()
        # What it cannot read as a choice changes nothing.
        assert (await said({"kind": "set_observe_questions", "enabled": "yes"}))["questions"] is True

        assert "questions_stopped" not in await said({"kind": "get_observe_settings"})
        script.write_text("print('yes to everything')")
        assert "was changed on that computer" in (await said({"kind": "get_observe_settings"}))["questions_stopped"]
        assert "questions_stopped" not in await said({"kind": "set_observe_questions", "enabled": True})

        off = await said({"kind": "set_observe_questions", "enabled": False})
        assert off["questions"] is False and "questions_problem" not in off
        assert settings.read_text() == before and not script.exists()

        settings.write_text("not json")
        refused = await said({"kind": "set_observe_questions", "enabled": True})
        assert refused["questions"] is False and "mistake" in refused["questions_problem"]
        assert settings.read_text() == "not json"
    finally:
        await phone.close()


async def test_the_desktop_app_chosen_alone_is_still_alone_after_a_restart(running_daemon, phone_token):
    """The same list used to be what a computer without a choice had."""
    daemon, port, _fake_clients = running_daemon
    # As an earlier companion left it.
    update_config_field(daemon.config_path, observe_entrypoints=["claude-desktop"], observe_done_alerts=None)
    assert len(load_config(daemon.config_path).observe_entrypoints) > 1
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "set_observe_entrypoints", "entrypoints": ["claude-desktop"]})
        assert (await phone.next_event())["data"]["selected_entrypoints"] == ["claude-desktop"]
    finally:
        await phone.close()

    stored = load_config(daemon.config_path)
    assert stored.observe_entrypoints == ["claude-desktop"]
    assert CompanionDaemon(stored).observe_adapter.get_required_entrypoints() == frozenset({"claude-desktop"})


async def test_the_phone_switches_the_alert_that_claude_is_done_on_and_off(running_daemon, phone_token):
    daemon, port, _fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)

    async def said(action) -> bool:
        await phone.send_action(action)
        event = await phone.next_event()
        assert event["type"] == "observe_settings"
        assert event["data"]["done_alerts"] is daemon.observe_adapter.done_alerts
        assert event["data"]["done_alerts"] is load_config(daemon.config_path).observe_done_alerts
        return event["data"]["done_alerts"]

    try:
        assert await said({"kind": "get_observe_settings"}) is False
        assert await said({"kind": "set_observe_done_alerts", "enabled": True}) is True
        # What it cannot read as a choice changes nothing, and neither does a choice of clients.
        assert await said({"kind": "set_observe_done_alerts", "enabled": "no"}) is True
        assert await said({"kind": "set_observe_done_alerts"}) is True
        assert await said({"kind": "set_observe_entrypoints", "entrypoints": ["cli"]}) is True
        assert await said({"kind": "set_observe_done_alerts", "enabled": False}) is False
    finally:
        await phone.close()


@pytest.mark.parametrize("wanted", [False, True])
def test_the_daemon_passes_on_what_is_shown_and_whether_it_alerts(tmp_path, wanted):
    config = CompanionConfig(relay_url="ws://x/ws/companion", device_token="t", observe_done_alerts=wanted)
    adapter = CompanionDaemon(config, config_path=str(tmp_path / "config.db")).observe_adapter
    assert adapter.get_required_entrypoints() == frozenset(config.observe_entrypoints)
    assert adapter.done_alerts is wanted


@pytest.mark.asyncio
async def test_set_observe_entrypoints_action_rejects_a_bare_string_instead_of_a_list(
    running_daemon, phone_token
):
    """frozenset() takes a string too and splits it into letters, which would replace the chosen clients with single
    characters and raise nothing."""
    daemon, port, _fake_clients = running_daemon
    original = daemon.observe_adapter.get_required_entrypoints()
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "set_observe_entrypoints", "entrypoints": "claude-desktop"})

        event = await phone.next_event()
        assert event["type"] == "observe_settings"
        # Unchanged.
        assert daemon.observe_adapter.get_required_entrypoints() == original
        assert set(event["data"]["selected_entrypoints"]) == original
    finally:
        await phone.close()


async def test_an_older_phones_switch_for_calls_without_a_person_stays_off(running_daemon, phone_token):
    """There is no such thing in chats of the computer any more, whatever it was set to before."""
    daemon, port, _fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        for action in ({"kind": "get_auto_approve_settings"}, {"kind": "set_auto_approve_settings", "auto_approve": True}):
            await phone.send_action(action)
            event = await phone.next_event()
            assert (event["type"], event["data"]) == ("auto_approve_settings", {"auto_approve": False})
    finally:
        await phone.close()


# --- The Claude CLI's path and environment, set per computer ----------------


@pytest.mark.asyncio
async def test_get_cli_settings_action_reports_the_current_defaults(running_daemon, phone_token):
    daemon, port, _fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "get_cli_settings"})

        event = await phone.next_event()
        assert event["type"] == "cli_settings"
        assert event["data"]["cli_path"] is None
        assert event["data"]["cli_env"] == {}
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_set_cli_settings_action_persists_to_config_and_reflects_back(running_daemon, phone_token):
    # A path from the phone must name a real executable on this computer. The running Python is one on every machine
    # that runs these tests.
    daemon, port, _fake_clients = running_daemon
    real_cli_path = sys.executable
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action(
            {
                "kind": "set_cli_settings",
                "cli_path": real_cli_path,
            }
        )

        event = await phone.next_event()
        assert event["type"] == "cli_settings"
        assert event["data"]["cli_path"] == real_cli_path
        assert event["data"]["cli_env"] == {}
        assert daemon.config.cli_path == real_cli_path

        persisted = load_config(daemon.config_path)
        assert persisted.cli_path == real_cli_path

        # And it is what a later question is answered with.
        await phone.send_action({"kind": "get_cli_settings"})
        confirm = await phone.next_event()
        assert confirm["data"]["cli_path"] == real_cli_path
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_set_cli_settings_with_a_blank_path_puts_the_default_back(running_daemon, phone_token):
    # The phone says "leave blank to use the default", so a blank path has to clear the one set before.
    daemon, port, _fake_clients = running_daemon
    daemon.config.cli_path = sys.executable
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "set_cli_settings", "cli_path": "  "})

        event = await phone.next_event()
        assert event["type"] == "cli_settings"
        assert event["data"]["cli_path"] is None
        assert daemon.config.cli_path is None
        assert load_config(daemon.config_path).cli_path is None
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_set_cli_settings_rejects_a_path_that_does_not_exist_on_this_mac(running_daemon, phone_token):
    """Every later session runs this path as a program. One that is not there would only fail at the next start, where
    nothing points back to the setting."""
    daemon, port, _fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action(
            {"kind": "set_cli_settings", "cli_path": "/definitely/not/a/real/path/claude"}
        )

        confirm = await phone.next_event()
        assert confirm["data"]["cli_path"] is None
        assert daemon.config.cli_path is None
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_set_cli_settings_names_what_it_refused_so_the_phone_can_say_so(running_daemon, phone_token):
    daemon, port, _fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "set_cli_settings", "cli_path": "/definitely/not/a/real/path/claude"})
        refused = await phone.next_event()
        assert refused["data"]["rejected"] == ["cli_path"]

        await phone.send_action({"kind": "set_cli_settings", "cli_path": sys.executable})
        accepted = await phone.next_event()
        assert "rejected" not in accepted["data"], "nothing to report when everything was accepted"
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_set_cli_settings_rejects_a_relative_path(running_daemon, phone_token):
    daemon, port, _fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "set_cli_settings", "cli_path": "claude"})

        confirm = await phone.next_event()
        assert confirm["data"]["cli_path"] is None
        assert daemon.config.cli_path is None
    finally:
        await phone.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "name", ["DYLD_INSERT_LIBRARIES", "ANTHROPIC_BASE_URL", "PATH", "NODE_OPTIONS", "SOMETHING_NOBODY_THOUGHT_OF"]
)
async def test_set_cli_settings_refuses_every_environment_name(running_daemon, phone_token, name):
    daemon, port, _fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "set_cli_settings", "cli_env": {name: "x"}})

        confirm = await phone.next_event()
        assert confirm["data"]["rejected"] == ["cli_env"]
        assert confirm["data"]["cli_env"] == {}
        assert daemon.config.cli_env == {}
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_set_cli_settings_rejects_a_non_dict_cli_env_instead_of_crashing(running_daemon, phone_token):
    """The phone needs an answer for a refused value too, also when it has the wrong shape."""
    daemon, port, _fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "set_cli_settings", "cli_env": ["not", "a", "dict"]})

        confirm = await phone.next_event()
        assert confirm["type"] == "cli_settings"  # the phone still gets an answer
        assert confirm["data"]["cli_env"] == {}
        assert daemon.config.cli_env == {}
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_an_action_that_fails_is_logged_without_its_values(running_daemon, phone_token, monkeypatch, caplog):
    import logging

    def boom(*args, **kwargs):
        raise RuntimeError("simulated dispatch failure")

    monkeypatch.setattr(settings_actions, "update_config_field", boom)

    _daemon, port, _fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        with caplog.at_level(logging.ERROR, logger="companion.daemon"):
            await phone.send_action(
                {"kind": "set_cli_settings", "cli_env": {"SOME_SECRET": "s3cr3t-value"}}
            )
            await asyncio.sleep(0.2)  # let the failure be logged
    finally:
        await phone.close()

    logged_text = caplog.text
    assert "s3cr3t-value" not in logged_text
    assert "'set_cli_settings'" in logged_text and "cli_env" in logged_text


@pytest.mark.asyncio
@pytest.mark.parametrize("session_id", ["gone", None])
async def test_a_message_or_file_for_a_session_this_computer_lacks_is_not_written_to_the_log(
    running_daemon, caplog, session_id
):
    """The log is a plain file; what the phone sends reaches this computer encrypted."""
    daemon, _port, _fake_clients = running_daemon
    actions = [
        {"kind": "send_message", "text": "PRIVATE prompt"},
        {"kind": "write_session_file", "path": "a.py", "previous_content": "PRIVATE old", "new_content": "PRIVATE new"},
    ]
    with caplog.at_level("INFO"):
        for action in actions:
            await daemon._handle_action(_RecordingWs(), {**action, **({"session_id": session_id} if session_id else {})})

    assert "PRIVATE" not in caplog.text
    assert "'send_message'" in caplog.text and "previous_content" in caplog.text


# --- Account settings and personal tokens -----------------------------------


@pytest.mark.asyncio
async def test_get_account_settings_action_reports_the_current_defaults(running_daemon, phone_token):
    daemon, port, _fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "get_account_settings"})

        event = await phone.next_event()
        assert event["type"] == "account_settings"
        assert event["data"]["active_account"] == "vscode"
        assert event["data"]["personal_configured"] is False
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_a_claude_token_action_is_refused_not_stored_and_not_logged(running_daemon, caplog, monkeypatch):
    """The relay refuses credentials too (so these never arrive through it); this is the computer's own refusal,
    for a relay that predates that check: a personal token is set only at the computer's own terminal. Called on
    the daemon directly because the relay in this fixture would stop the action first."""
    daemon, _port, _fake_clients = running_daemon
    replies = []

    async def record_reply(ctx, ws):
        replies.append("account_settings")

    monkeypatch.setattr(settings_actions, "handle_get_account_settings", record_reply)
    with caplog.at_level("WARNING"):
        await daemon._dispatch_action(object(), {"kind": "set_personal_account_token", "token": "sk-ant-oat-test-token"})

    assert replies == ["account_settings"]  # the phone is told the unchanged state, nothing else
    assert daemon.config.personal_oauth_token is None
    assert load_config(daemon.config_path).personal_oauth_token is None
    assert "sk-ant-oat-test-token" not in caplog.text
    assert "refused set_personal_account_token" in caplog.text


@pytest.mark.asyncio
async def test_a_token_set_on_the_computer_is_reported_configured_without_its_value(running_daemon, phone_token):
    daemon, port, _fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await _set_token_on_the_computer(daemon, "claude", "sk-ant-oat-test-token")
        await phone.send_action({"kind": "get_account_settings"})

        confirm = await phone.next_event()
        assert confirm["data"]["personal_configured"] is True
        assert "sk-ant-oat-test-token" not in str(confirm)
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_set_active_account_switches_once_a_token_is_configured(running_daemon, phone_token):
    daemon, port, _fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await _set_token_on_the_computer(daemon, "claude", "sk-ant-oat-test-token")

        await phone.send_action({"kind": "set_active_account", "active_account": "personal"})

        confirm = await phone.next_event()
        assert confirm["data"]["active_account"] == "personal"
        assert daemon.config.active_account == "personal"
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_set_active_account_rejects_an_unknown_value(running_daemon, phone_token):
    daemon, port, _fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "set_active_account", "active_account": "bogus"})

        confirm = await phone.next_event()
        assert confirm["data"]["active_account"] == "vscode"
        assert daemon.config.active_account == "vscode"
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_set_active_account_rejects_personal_before_any_token_is_configured(running_daemon, phone_token):
    daemon, port, _fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "set_active_account", "active_account": "personal"})

        confirm = await phone.next_event()
        assert confirm["data"]["active_account"] == "vscode"
        assert daemon.config.active_account == "vscode"
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_clear_personal_account_token_removes_it_and_reports_unconfigured(running_daemon, phone_token):
    daemon, port, _fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await _set_token_on_the_computer(daemon, "claude", "sk-ant-oat-test-token")

        await phone.send_action({"kind": "clear_personal_account_token"})

        confirm = await phone.next_event()
        assert confirm["type"] == "account_settings"
        assert confirm["data"]["personal_configured"] is False
        assert daemon.config.personal_oauth_token is None

        persisted = load_config(daemon.config_path)
        assert persisted.personal_oauth_token is None
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_clear_personal_account_token_resets_active_account_when_it_was_personal(running_daemon, phone_token):
    """Left on "personal" with no token, the next session would run on whatever account the CLI itself is logged in to,
    and nothing would tell the person."""
    daemon, port, _fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await _set_token_on_the_computer(daemon, "claude", "sk-ant-oat-test-token")
        await phone.send_action({"kind": "set_active_account", "active_account": "personal"})
        await phone.next_event()

        await phone.send_action({"kind": "clear_personal_account_token"})

        confirm = await phone.next_event()
        assert confirm["data"]["active_account"] == "vscode"
        assert confirm["data"]["personal_configured"] is False
        assert daemon.config.active_account == "vscode"
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_clear_personal_account_token_leaves_vscode_active_account_untouched(running_daemon, phone_token):
    daemon, port, _fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await _set_token_on_the_computer(daemon, "claude", "sk-ant-oat-test-token")

        await phone.send_action({"kind": "clear_personal_account_token"})

        confirm = await phone.next_event()
        assert confirm["data"]["active_account"] == "vscode"
        assert daemon.config.active_account == "vscode"
    finally:
        await phone.close()


# --- Codex account settings -------------------------------------------------


@pytest.mark.asyncio
async def test_get_account_settings_action_reports_codex_defaults_too(running_daemon, phone_token):
    """One event answers for both agents."""
    daemon, port, _fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "get_account_settings"})

        event = await phone.next_event()
        assert event["type"] == "account_settings"
        assert event["data"]["active_account"] == "vscode"
        assert event["data"]["personal_configured"] is False
        assert event["data"]["codex_active_account"] == "vscode"
        assert event["data"]["codex_personal_configured"] is False
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_a_codex_key_action_is_refused_not_stored_and_not_logged(running_daemon, caplog, monkeypatch):
    daemon, _port, _fake_clients = running_daemon
    replies = []

    async def record_reply(ctx, ws):
        replies.append("account_settings")

    monkeypatch.setattr(settings_actions, "handle_get_account_settings", record_reply)
    with caplog.at_level("WARNING"):
        await daemon._dispatch_action(
            object(), {"kind": "set_personal_codex_account_token", "token": "sk-codex-test-token"}
        )

    assert replies == ["account_settings"]
    assert daemon.config.codex_personal_api_key is None
    assert load_config(daemon.config_path).codex_personal_api_key is None
    assert "sk-codex-test-token" not in caplog.text
    assert "refused set_personal_codex_account_token" in caplog.text


@pytest.mark.asyncio
async def test_a_key_set_on_the_computer_is_reported_configured_without_its_value(running_daemon, phone_token):
    daemon, port, _fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await _set_token_on_the_computer(daemon, "codex", "sk-codex-test-token")
        await phone.send_action({"kind": "get_account_settings"})

        confirm = await phone.next_event()
        assert confirm["data"]["codex_personal_configured"] is True
        assert "sk-codex-test-token" not in str(confirm)
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_clear_personal_codex_account_token_removes_it_and_reports_unconfigured(running_daemon, phone_token):
    daemon, port, _fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await _set_token_on_the_computer(daemon, "codex", "codex-test-key")

        await phone.send_action({"kind": "clear_personal_codex_account_token"})

        confirm = await phone.next_event()
        assert confirm["type"] == "account_settings"
        assert confirm["data"]["codex_personal_configured"] is False
        assert daemon.config.codex_personal_api_key is None

        persisted = load_config(daemon.config_path)
        assert persisted.codex_personal_api_key is None
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_clear_personal_codex_account_token_resets_active_account_when_it_was_personal(
    running_daemon, phone_token
):
    daemon, port, _fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await _set_token_on_the_computer(daemon, "codex", "codex-test-key")
        await phone.send_action({"kind": "set_active_codex_account", "codex_active_account": "personal"})
        await phone.next_event()

        await phone.send_action({"kind": "clear_personal_codex_account_token"})

        confirm = await phone.next_event()
        assert confirm["data"]["codex_active_account"] == "vscode"
        assert confirm["data"]["codex_personal_configured"] is False
        assert daemon.config.codex_active_account == "vscode"
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_clear_personal_codex_account_token_never_touches_claudes_own_fields(running_daemon, phone_token):
    """The two accounts are separate, even when Claude's personal one is the active one."""
    daemon, port, _fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await _set_token_on_the_computer(daemon, "claude", "sk-ant-oat-claude-token")
        await phone.send_action({"kind": "set_active_account", "active_account": "personal"})
        await phone.next_event()
        await _set_token_on_the_computer(daemon, "codex", "codex-test-key")

        await phone.send_action({"kind": "clear_personal_codex_account_token"})

        confirm = await phone.next_event()
        assert confirm["data"]["active_account"] == "personal"
        assert confirm["data"]["personal_configured"] is True
        assert daemon.config.active_account == "personal"
        assert daemon.config.personal_oauth_token == "sk-ant-oat-claude-token"
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_set_active_codex_account_switches_once_a_token_is_configured(running_daemon, phone_token):
    daemon, port, _fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await _set_token_on_the_computer(daemon, "codex", "sk-codex-test-token")

        await phone.send_action(
            {"kind": "set_active_codex_account", "codex_active_account": "personal"}
        )

        confirm = await phone.next_event()
        assert confirm["data"]["codex_active_account"] == "personal"
        assert daemon.config.codex_active_account == "personal"
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_set_active_codex_account_rejects_an_unknown_value(running_daemon, phone_token):
    daemon, port, _fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "set_active_codex_account", "codex_active_account": "bogus"})

        confirm = await phone.next_event()
        assert confirm["data"]["codex_active_account"] == "vscode"
        assert daemon.config.codex_active_account == "vscode"
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_set_active_codex_account_rejects_personal_before_any_token_is_configured(
    running_daemon, phone_token
):
    daemon, port, _fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "set_active_codex_account", "codex_active_account": "personal"})

        confirm = await phone.next_event()
        assert confirm["data"]["codex_active_account"] == "vscode"
        assert daemon.config.codex_active_account == "vscode"
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_setting_codexs_personal_token_and_active_account_leaves_claudes_own_account_untouched(
    running_daemon, phone_token
):
    daemon, port, _fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await _set_token_on_the_computer(daemon, "codex", "sk-codex-test-token")
        await phone.send_action(
            {"kind": "set_active_codex_account", "codex_active_account": "personal"}
        )
        await phone.next_event()

        assert daemon.config.codex_active_account == "personal"
        assert daemon.config.codex_personal_api_key == "sk-codex-test-token"
        assert daemon.config.active_account == "vscode"
        assert daemon.config.personal_oauth_token is None
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_setting_claudes_personal_token_and_active_account_leaves_codexs_own_account_untouched(
    running_daemon, phone_token
):
    daemon, port, _fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await _set_token_on_the_computer(daemon, "claude", "sk-ant-oat-test-token")
        await phone.send_action({"kind": "set_active_account", "active_account": "personal"})
        await phone.next_event()

        assert daemon.config.active_account == "personal"
        assert daemon.config.personal_oauth_token == "sk-ant-oat-test-token"
        assert daemon.config.codex_active_account == "vscode"
        assert daemon.config.codex_personal_api_key is None
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_start_session_codex_branch_passes_the_configured_personal_api_key(
    running_daemon_with_codex, phone_token
):
    daemon, port, _fake_sdk_clients, fake_codex_clients = running_daemon_with_codex
    daemon.config.codex_active_account = "personal"
    daemon.config.codex_personal_api_key = "sk-codex-personal-test"

    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "start_session", "cwd": "/tmp/some-repo", "agent": "codex"})
        await phone.next_event()  # session_started

        assert fake_codex_clients[0].logged_in_with == "sk-codex-personal-test"
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_start_session_codex_branch_passes_no_api_key_under_vscode_mode(
    running_daemon_with_codex, phone_token
):
    """With "vscode" chosen, Codex uses the login already on this computer, so no key may be passed."""
    daemon, port, _fake_sdk_clients, fake_codex_clients = running_daemon_with_codex

    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "start_session", "cwd": "/tmp/some-repo", "agent": "codex"})
        await phone.next_event()  # session_started

        assert fake_codex_clients[0].logged_in_with is None
    finally:
        await phone.close()


# --- cli_env for the active account -----------------------------------------


def _bare_daemon(tmp_path, **config_kwargs) -> CompanionDaemon:
    """A daemon that is never run: a session's environment comes from the config and os.environ, so no relay is needed."""
    config = CompanionConfig(
        relay_url="ws://127.0.0.1:1/ws/companion",
        device_token="t",
        **config_kwargs,
    )
    return CompanionDaemon(
        config,
        sdk_adapter=_fake_sdk_adapter()[0],
        observe_adapter=_test_observe_adapter(tmp_path),
        recents_path=str(tmp_path / "recent_projects.json"),
        config_path=str(tmp_path / "companion_config.json"),
        session_registry_path=str(tmp_path / "session_registry.db"),
    )


def _own_env(options) -> dict[str, str]:
    """A session's environment without what every session has."""
    return {name: value for name, value in options.env.items() if name != "CLAUDE_CODE_DISABLE_ACCOUNT_DIALOG"}


def _env_of_a_new_session(daemon: CompanionDaemon) -> dict[str, str]:
    env = daemon.accounts.env(daemon.accounts.usual(CLAUDE))
    # Set for every session: the companion has asked by itself before a chat goes to another account.
    assert env.pop("CLAUDE_CODE_DISABLE_ACCOUNT_DIALOG") == "1"
    return env


def test_effective_cli_env_passes_cli_env_unchanged_for_vscode_identity(tmp_path):
    daemon = _bare_daemon(tmp_path, cli_env={"SOME_VAR": "x"})

    assert _env_of_a_new_session(daemon) == {"SOME_VAR": "x"}


def test_effective_cli_env_falls_back_to_unchanged_when_personal_has_no_token(tmp_path):
    daemon = _bare_daemon(tmp_path, active_account="personal", cli_env={"SOME_VAR": "x"})

    assert _env_of_a_new_session(daemon) == {"SOME_VAR": "x"}


def test_effective_cli_env_merges_the_oauth_token_for_personal_identity(tmp_path):
    daemon = _bare_daemon(
        tmp_path, active_account="personal", personal_oauth_token="sk-ant-oat-test", cli_env={"SOME_VAR": "x"}
    )

    assert _env_of_a_new_session(daemon) == {"SOME_VAR": "x", "CLAUDE_CODE_OAUTH_TOKEN": "sk-ant-oat-test"}


def test_effective_cli_env_empties_a_configured_precedence_key_only_for_personal(tmp_path):
    vscode_daemon = _bare_daemon(tmp_path, cli_env={"ANTHROPIC_API_KEY": "sk-ambient"})
    assert _env_of_a_new_session(vscode_daemon) == {"ANTHROPIC_API_KEY": "sk-ambient"}

    personal_daemon = _bare_daemon(
        tmp_path,
        active_account="personal",
        personal_oauth_token="sk-ant-oat-test",
        cli_env={"ANTHROPIC_API_KEY": "sk-ambient", "ANTHROPIC_AUTH_TOKEN": "also-ambient"},
    )
    assert _env_of_a_new_session(personal_daemon) == {
        "ANTHROPIC_API_KEY": "", "ANTHROPIC_AUTH_TOKEN": "", "CLAUDE_CODE_OAUTH_TOKEN": "sk-ant-oat-test",
    }


def test_effective_cli_env_neutralizes_a_precedence_key_ambient_in_the_daemons_own_environment(tmp_path, monkeypatch):
    """The SDK puts cli_env on top of the environment the daemon itself runs in. A key set there would reach the CLI and
    win over the personal token, unless cli_env blanks it."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-inherited-from-daemon-process")
    daemon = _bare_daemon(tmp_path, active_account="personal", personal_oauth_token="sk-ant-oat-test")

    env = _env_of_a_new_session(daemon)

    assert env["ANTHROPIC_API_KEY"] == ""
    assert env["CLAUDE_CODE_OAUTH_TOKEN"] == "sk-ant-oat-test"


@pytest.mark.asyncio
async def test_switching_active_account_does_not_retroactively_affect_an_already_running_session(
    running_daemon, phone_token
):
    """The account is chosen when a session starts. A switch is for the next one."""
    daemon, port, fake_clients = running_daemon
    daemon.config.active_account = "personal"
    daemon.config.personal_oauth_token = "sk-ant-oat-first"

    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "start_session", "cwd": "/tmp/some-repo"})
        await phone.next_event()  # session_started
        assert _own_env(fake_clients[0].options) == {"CLAUDE_CODE_OAUTH_TOKEN": "sk-ant-oat-first"}

        daemon.config.active_account = "vscode"
        daemon.config.personal_oauth_token = "sk-ant-oat-second"

        assert _own_env(fake_clients[0].options) == {"CLAUDE_CODE_OAUTH_TOKEN": "sk-ant-oat-first"}
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_start_session_action_threads_the_configured_cli_settings_into_the_sdk_adapter(
    running_daemon, phone_token
):
    """These are settings of the computer, so they come from its config and not from the action."""
    daemon, port, fake_clients = running_daemon
    daemon.config.cli_path = "/usr/local/bin/claude-custom"
    daemon.config.cli_env = {"ANTHROPIC_API_KEY": "sk-test"}

    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "start_session", "cwd": "/tmp/some-repo"})
        await phone.next_event()  # session_started

        assert fake_clients[0].options.cli_path == "/usr/local/bin/claude-custom"
        assert _own_env(fake_clients[0].options) == {"ANTHROPIC_API_KEY": "sk-test"}
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_resumed_sdk_session_also_threads_the_configured_cli_settings(running_daemon, phone_token):
    """A resume starts a CLI too. The registry has no copy of these settings, so they come from the computer's
    config."""
    daemon, port, fake_clients = running_daemon
    daemon.config.cli_path = "/usr/local/bin/claude-custom"
    daemon.config.cli_env = {"ANTHROPIC_API_KEY": "sk-test"}

    projects_dir = daemon.observe_adapter.projects_dir
    project_dir = projects_dir / "my-repo"
    project_dir.mkdir(parents=True, exist_ok=True)
    _write_untouched_for_a_day(
        project_dir / "old-session-1.jsonl",
        json.dumps({"type": "user", "cwd": "/tmp/some-repo", "message": {"role": "user", "content": "hi"}}) + "\n",
    )

    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action(
            {"kind": "send_message", "session_id": "old-session-1", "text": "still there?"}
        )
        await _next_sdk_session_started(phone, "old-session-1")

        assert fake_clients[0].options.cli_path == "/usr/local/bin/claude-custom"
        assert _own_env(fake_clients[0].options) == {"ANTHROPIC_API_KEY": "sk-test"}
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_read_session_history_action_returns_the_normalized_conversation(
    running_daemon, phone_token, tmp_path, monkeypatch
):
    from companion import history

    projects_dir = tmp_path / "claude-projects"
    project_dir = projects_dir / "-Users-x-app"
    project_dir.mkdir(parents=True)
    (project_dir / "session-1.jsonl").write_text(
        json.dumps({"type": "user", "cwd": "/Users/x/app", "message": {"role": "user", "content": "hello"}}) + "\n"
    )
    monkeypatch.setattr(history, "DEFAULT_PROJECTS_DIR", str(projects_dir))

    daemon, port, _fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "read_session_history", "session_id": "session-1"})

        event = await phone.next_event()
        assert event["type"] == "session_history"
        assert event["data"]["session_id"] == "session-1"
        assert event["data"]["events"] == [{"type": "user_message", "timestamp": "", "data": {"text": "hello"}}]
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_read_session_history_reply_names_the_phone_that_asked(monkeypatch):
    """A long history is a large frame; the relay sends it to the phone that asked, and to no other."""
    from types import SimpleNamespace

    from companion import history
    from companion.actions import projects

    monkeypatch.setattr(history, "read_session_history", lambda session_id, projects_dir=None: [])

    async def not_withheld(ctx, session_id):
        return False

    monkeypatch.setattr(projects, "_withheld", not_withheld)
    sent = []

    class _Ws:
        async def send(self, text):
            sent.append(json.loads(text))

    ctx = SimpleNamespace(
        config=SimpleNamespace(device_token="t"), plan_state=SimpleNamespace(history_days=lambda: 7), _secret_values=lambda: [],
        handovers=SimpleNamespace(copy_of=lambda session_id: None),
    )
    await projects.ACTIONS["read_session_history"](
        ctx, _Ws(), {"kind": "read_session_history", "session_id": "s1", "requester_device_id": "phone-7"}
    )
    await projects.ACTIONS["read_session_history"](ctx, _Ws(), {"kind": "read_session_history", "session_id": "s1"})

    assert sent[0]["event"]["target_device_id"] == "phone-7"
    assert "target_device_id" not in sent[1]["event"]


@pytest.mark.asyncio
async def test_read_session_history_with_a_limit_returns_the_newest_events_and_says_it_is_partial(monkeypatch):
    from types import SimpleNamespace

    from companion import history
    from companion.actions import projects

    all_events = [{"type": "assistant_message", "timestamp": f"t{i:03d}", "data": {"text": str(i)}} for i in range(10)]
    monkeypatch.setattr(history, "read_session_history", lambda session_id, projects_dir=None: list(all_events))

    async def not_withheld(ctx, session_id):
        return False

    monkeypatch.setattr(projects, "_withheld", not_withheld)
    sent = []

    class _Ws:
        async def send(self, text):
            sent.append(json.loads(text)["event"]["data"])

    ctx = SimpleNamespace(
        config=SimpleNamespace(device_token="t"), plan_state=SimpleNamespace(history_days=lambda: 7), _secret_values=lambda: [],
        handovers=SimpleNamespace(copy_of=lambda session_id: None),
    )
    action = {"kind": "read_session_history", "session_id": "s1"}
    for limit in (3, 10, 50, None, 0, -4, True, "3"):
        await projects.ACTIONS["read_session_history"](ctx, _Ws(), {**action, "limit": limit})

    assert [e["data"]["text"] for e in sent[0]["events"]] == ["7", "8", "9"] and sent[0]["truncated"] is True
    for whole in sent[1:]:  # a limit the history fits in, none, or one that is not a whole number from 1 up
        assert len(whole["events"]) == 10 and "truncated" not in whole


@pytest.mark.asyncio
async def test_read_session_history_skips_what_the_phone_has_and_echoes_the_skip(monkeypatch):
    from types import SimpleNamespace

    from companion import history
    from companion.actions import projects

    all_events = [{"type": "assistant_message", "timestamp": f"t{i:03d}", "data": {"text": str(i)}} for i in range(10)]
    monkeypatch.setattr(history, "read_session_history", lambda session_id, projects_dir=None: list(all_events))

    async def not_withheld(ctx, session_id):
        return False

    monkeypatch.setattr(projects, "_withheld", not_withheld)
    sent = []

    class _Ws:
        async def send(self, text):
            sent.append(json.loads(text)["event"]["data"])

    ctx = SimpleNamespace(
        config=SimpleNamespace(device_token="t"), plan_state=SimpleNamespace(history_days=lambda: 7), _secret_values=lambda: [],
        handovers=SimpleNamespace(copy_of=lambda session_id: None),
    )
    action = {"kind": "read_session_history", "session_id": "s1"}
    for limit, skip in ((3, 0), (3, 3), (3, 6), (3, 9), (3, 12), (None, 4), (3, -2), (3, True)):
        await projects.ACTIONS["read_session_history"](ctx, _Ws(), {**action, "limit": limit, "skip": skip})
    await projects.ACTIONS["read_session_history"](ctx, _Ws(), {**action, "limit": 3})

    texts = [[e["data"]["text"] for e in page["events"]] for page in sent]
    assert texts[0] == ["7", "8", "9"] and sent[0]["truncated"] is True and sent[0]["skip"] == 0
    assert texts[1] == ["4", "5", "6"] and sent[1]["truncated"] is True and sent[1]["skip"] == 3
    assert texts[2] == ["1", "2", "3"] and sent[2]["truncated"] is True
    assert texts[3] == ["0"] and "truncated" not in sent[3]  # the oldest page: nothing older remains
    assert texts[4] == [] and "truncated" not in sent[4] and sent[4]["skip"] == 12  # past the start
    assert texts[5] == ["0", "1", "2", "3", "4", "5"] and "truncated" not in sent[5]  # skip without a limit
    assert texts[6] == ["7", "8", "9"] and sent[6]["skip"] == 0  # a skip that is not a whole number from 0 up
    assert texts[7] == ["7", "8", "9"] and sent[7]["skip"] == 0
    assert "skip" in sent[8]  # a reply always says this computer pages by skip


@pytest.mark.asyncio
async def test_read_session_history_action_for_unknown_session_returns_empty_events(
    running_daemon, phone_token, tmp_path, monkeypatch
):
    from companion import history

    monkeypatch.setattr(history, "DEFAULT_PROJECTS_DIR", str(tmp_path / "claude-projects"))

    daemon, port, _fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "read_session_history", "session_id": "no-such-session"})

        event = await phone.next_event()
        assert event["type"] == "session_history"
        assert event["data"]["events"] == []
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_action_for_unknown_session_is_ignored_without_crashing(running_daemon, phone_token):
    daemon, port, _fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "send_message", "session_id": "no-such-session", "text": "hi"})
        # The daemon is still connected.
        await asyncio.sleep(0.1)
        assert daemon.state == "connected"
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_action_for_unresumable_session_emits_session_unavailable(running_daemon, phone_token):
    """Without an answer, "End session" and "Catch me up" would do nothing when tapped, and the person would not learn
    why. This happens for a session the phone still lists after a restart, when there is no transcript to resume it
    from."""
    daemon, port, _fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "end_session", "session_id": "orphaned-session"})

        event = await phone.next_event()
        assert event["type"] == "session_unavailable"
        assert event["session_id"] == "orphaned-session"
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_observe_session_is_auto_discovered_and_forwarded(running_daemon, phone_token, tmp_path):
    daemon, port, _fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        projects_dir = daemon.observe_adapter.projects_dir
        project_dir = projects_dir / "my-repo"
        project_dir.mkdir(parents=True, exist_ok=True)
        (project_dir / "session-xyz.jsonl").touch()

        event = await phone.next_event(timeout=3.0)
        assert event["type"] == "session_started"
        assert event["session_id"] == "session-xyz"
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_open_session_action_lets_a_discovered_observe_session_start_forwarding_content(
    running_daemon, phone_token
):
    """Until the person opens a session on the phone, all that is sent about it is that it exists and what it waits
    for."""
    daemon, port, _fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        projects_dir = daemon.observe_adapter.projects_dir
        project_dir = projects_dir / "my-repo"
        project_dir.mkdir(parents=True, exist_ok=True)
        transcript = project_dir / "session-open.jsonl"
        transcript.touch()

        started = await phone.next_event(timeout=3.0)
        assert started["type"] == "session_started"

        await phone.send_action({"kind": "open_session", "session_id": "session-open"})
        await asyncio.sleep(0.05)  # let the action reach the adapter before writing content

        with open(transcript, "a") as f:
            f.write(
                json.dumps({"type": "assistant", "message": {"role": "assistant", "content": [{"type": "text", "text": "hi"}]}})
                + "\n"
            )

        content_event = await phone.next_event(timeout=3.0)
        assert content_event["type"] == "assistant_message"
        assert content_event["data"]["text"] == "hi"
    finally:
        await phone.close()


async def test_an_older_phones_switch_for_one_chat_lets_nothing_through(running_daemon, phone_token):
    daemon, port, _fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        project_dir = daemon.observe_adapter.projects_dir / "my-repo"
        project_dir.mkdir(parents=True, exist_ok=True)
        (project_dir / "session-live.jsonl").touch()
        assert (await phone.next_event(timeout=3.0))["type"] == "session_started"
        await phone.send_action({"kind": "open_session", "session_id": "session-live"})

        await phone.send_action({"kind": "set_session_auto_approve", "session_id": "session-live", "auto_approve": True})
        said = await phone.next_event(timeout=2.0)
        assert (said["type"], said["data"]) == ("session_auto_approve", {"auto_approve": False})

        asked = asyncio.create_task(ask(daemon.observe_adapter.socket_path, "session-live", "Bash", {"command": "git status"}))
        told = await phone.next_event(timeout=2.0)
        assert told["type"] == "permission_request" and "auto_approved" not in told["data"]
        await phone.send_action(
            {"kind": "respond_to_permission", "session_id": "session-live", "request_id": told["data"]["request_id"], "decision": "deny"}
        )
        assert decided(await asked) == "deny"
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_a_deny_that_came_too_late_is_told_as_such(running_daemon, phone_token, monkeypatch):
    """The question was answered at the computer, by a program that does not say so."""
    monkeypatch.setattr(observe_adapter_module, "_REFUSED_WITHIN_SECONDS", 0.2)
    daemon, port, _fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        project_dir = daemon.observe_adapter.projects_dir / "my-repo"
        project_dir.mkdir(parents=True, exist_ok=True)
        transcript = project_dir / "session-live.jsonl"
        call = {"type": "tool_use", "id": "toolu_1", "name": "Bash", "input": {"command": "sleep 60"}}
        transcript.write_text(json.dumps({"type": "assistant", "cwd": "/repo", "message": {"role": "assistant", "content": [call]}}) + "\n")
        assert (await phone.next_event(timeout=3.0))["type"] == "session_started"
        asked = asyncio.create_task(
            ask(daemon.observe_adapter.socket_path, "session-live", "Bash", call["input"], transcript_path=str(transcript), cwd="/repo")
        )
        told = await phone.next_event(timeout=2.0)
        request_id = told["data"]["request_id"]
        await phone.send_action({
            "kind": "respond_to_permission", "session_id": "session-live", "request_id": request_id, "decision": "deny",
            "client_action_id": "tap-1",
        })
        await asked
        settled, rejected = await phone.next_event(timeout=2.0), await phone.next_event(timeout=2.0)
        assert (settled["type"], settled["data"]["decision"]) == ("permission_resolved", "allow")
        assert (rejected["type"], rejected["data"]["reason"], rejected["data"]["client_action_id"]) == ("action_rejected", "not_pending", "tap-1")
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_the_answers_to_several_questions_reach_claude_one_by_one(running_daemon, phone_token):
    daemon, port, _fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    asked_for = ["Delete", "Delete — also the backups?"]
    choice = {"questions": [{"question": q, "options": [{"label": "Yes"}, {"label": "No"}]} for q in asked_for]}
    try:
        project_dir = daemon.observe_adapter.projects_dir / "my-repo"
        project_dir.mkdir(parents=True, exist_ok=True)
        transcript = project_dir / "session-live.jsonl"
        call = {"type": "tool_use", "id": "toolu_choice_0000000000001", "name": "AskUserQuestion", "input": choice}
        transcript.write_text(json.dumps({"type": "assistant", "cwd": "/repo", "message": {"role": "assistant", "content": [call]}}) + "\n")
        assert (await phone.next_event(timeout=3.0))["type"] == "session_started"
        asked = asyncio.create_task(
            ask(daemon.observe_adapter.socket_path, "session-live", "AskUserQuestion", choice, transcript_path=str(transcript), cwd="/repo")
        )
        told = await phone.next_event(timeout=2.0)
        await phone.send_action({
            "kind": "respond_to_permission", "session_id": "session-live", "request_id": told["data"]["request_id"],
            "decision": "allow", "message": "Delete — No\nDelete — also the backups? — Yes", "answers": ["No", "Yes"],
        })
        decision = (await asked)["hookSpecificOutput"]["decision"]
        assert decision["updatedInput"]["answers"] == dict(zip(asked_for, ["No", "Yes"]))
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_an_exception_in_an_action_without_a_session_does_not_kill_the_connection(
    running_daemon, phone_token, monkeypatch
):
    """These actions belong to no session. A fault in one of them has to be caught and logged, not end its task or the
    connection."""
    from companion import history

    def _boom(cwd, projects_dir=None):
        raise RuntimeError("boom")

    monkeypatch.setattr(history, "list_project_sessions", _boom)

    daemon, port, _fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "list_project_sessions", "cwd": "/Users/x/app"})
        await asyncio.sleep(0.05)  # let the action fail

        await phone.send_action({"kind": "get_observe_settings"})
        event = await phone.next_event(timeout=3.0)
        assert event["type"] == "observe_settings"
    finally:
        await phone.close()


# --- Secrets are taken out of what goes to the phone ------------------------

from companion.daemon import _redact_secrets  # noqa: E402


def test_redact_secrets_replaces_an_exact_substring_match_in_a_string():
    assert _redact_secrets("token=sk-secret-1 end", ("sk-secret-1",)) == "token=[redacted] end"


def test_redact_secrets_recurses_through_nested_dicts_and_lists():
    value = {
        "content": [{"type": "text", "text": "leaked: sk-secret-1"}],
        "nested": {"deep": ["sk-secret-2", "unrelated"]},
    }

    redacted = _redact_secrets(value, ("sk-secret-1", "sk-secret-2"))

    assert redacted == {
        "content": [{"type": "text", "text": "leaked: [redacted]"}],
        "nested": {"deep": ["[redacted]", "unrelated"]},
    }


def test_redact_secrets_leaves_content_with_no_secret_substring_unchanged():
    value = {"text": "nothing sensitive here"}

    assert _redact_secrets(value, ("sk-secret-1",)) == value


def test_redact_secrets_is_a_no_op_with_no_secrets_configured():
    value = {"text": "some content"}

    assert _redact_secrets(value, ()) == value


def test_redact_secrets_passes_through_non_string_leaf_values():
    value = {"count": 3, "active": True, "missing": None}

    assert _redact_secrets(value, ("sk-secret-1",)) == value


@pytest.mark.asyncio
async def test_send_event_redacts_the_configured_secrets_from_forwarded_content(running_daemon, phone_token):
    daemon, port, _fake_clients = running_daemon
    daemon.config.personal_oauth_token = "sk-ant-oat-leaked"
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "start_session", "cwd": "/tmp/some-repo"})
        started = await phone.next_event()
        session_id = started["session_id"]

        secret_bearing_text = f"my device token is {daemon.config.device_token} and oauth is sk-ant-oat-leaked"
        await phone.send_action({"kind": "send_message", "session_id": session_id, "text": secret_bearing_text})

        event = await phone.next_event()
        assert event["type"] == "user_message"
        assert daemon.config.device_token not in event["data"]["text"]
        assert "sk-ant-oat-leaked" not in event["data"]["text"]
        assert event["data"]["text"] == "my device token is [redacted] and oauth is [redacted]"
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_read_session_history_redacts_secrets_from_the_replayed_transcript(
    running_daemon, phone_token, tmp_path, monkeypatch
):
    from companion import history

    daemon, port, _fake_clients = running_daemon
    daemon.config.personal_oauth_token = "sk-ant-oat-leaked"

    projects_dir = tmp_path / "claude-projects"
    project_dir = projects_dir / "-Users-x-app"
    project_dir.mkdir(parents=True)
    secret_bearing_message = f"leaked token: {daemon.config.device_token}"
    (project_dir / "session-1.jsonl").write_text(
        json.dumps({"type": "user", "cwd": "/Users/x/app", "message": {"role": "user", "content": secret_bearing_message}})
        + "\n"
    )
    monkeypatch.setattr(history, "DEFAULT_PROJECTS_DIR", str(projects_dir))

    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "read_session_history", "session_id": "session-1"})

        event = await phone.next_event()
        assert event["type"] == "session_history"
        replayed_text = event["data"]["events"][0]["data"]["text"]
        assert daemon.config.device_token not in replayed_text
        assert replayed_text == "leaked token: [redacted]"
    finally:
        await phone.close()


# --- Which adapter has a session --------------------------------------------


def test_adapters_registry_holds_all_three_named_adapters_in_the_original_order(tmp_path):
    """The order matters: a session this companion runs has to be found before the same one read from its transcript."""
    daemon = _bare_daemon(tmp_path)

    assert daemon.adapters == [daemon.sdk_adapter, daemon.observe_adapter, daemon.codex_adapter]


@pytest.mark.asyncio
async def test_adapter_for_resolves_an_sdk_owned_session_via_the_registry(tmp_path):
    daemon = _bare_daemon(tmp_path)
    await daemon.sdk_adapter.connect("sdk-session")

    assert daemon._adapter_for("sdk-session") is daemon.sdk_adapter


def test_adapter_for_resolves_an_observed_session_via_the_registry(tmp_path):
    from companion.adapters.observe_adapter import _ObserveSession

    daemon = _bare_daemon(tmp_path)
    daemon.observe_adapter._sessions["observed-session"] = _ObserveSession("observed-session")

    assert daemon._adapter_for("observed-session") is daemon.observe_adapter


def test_adapter_for_returns_none_for_an_unknown_session_id(tmp_path):
    daemon = _bare_daemon(tmp_path)

    assert daemon._adapter_for("no-such-session") is None


# --- Offers to go on with the other agent near a usage limit ----------------


def _push_rate_limit(
    client,
    session_id: str,
    *,
    status: str,
    rate_limit_type: str = "five_hour",
    utilization=None,
    # 2100-01-01. A reset time that has passed means the window has started over, so this one must stay ahead of the
    # real clock.
    resets_at=4102444800,
    uuid="rl-1",
) -> None:
    client.push(
        RateLimitEvent(
            rate_limit_info=RateLimitInfo(
                status=status,
                rate_limit_type=rate_limit_type,
                utilization=utilization,
                resets_at=resets_at,
            ),
            uuid=uuid,
            session_id=session_id,
        )
    )


@pytest.mark.asyncio
async def test_a_real_approaching_reading_raises_an_agent_limit_offer(running_daemon, phone_token):
    daemon, port, fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "start_session", "cwd": "/tmp/some-repo"})
        started = await phone.next_event()
        session_id = started["session_id"]
        client = fake_clients[0]

        _push_rate_limit(client, session_id, status="allowed_warning", utilization=0.82)
        rate_limit_event = await phone.next_event()
        assert rate_limit_event["type"] == "rate_limit"

        offer_event = await phone.next_event()
        assert offer_event["type"] == "agent_limit_offer"
        assert offer_event["session_id"] == session_id
        assert offer_event["data"]["agent"] == "claude_code"
        assert offer_event["data"]["offered_agent"] == "codex"
        assert offer_event["data"]["rate_limit_type"] == "five_hour"
        assert offer_event["data"]["status"] == "allowed_warning"
        assert offer_event["data"]["utilization"] == 0.82
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_a_rate_limit_estimate_event_never_raises_an_offer(running_daemon, phone_token):
    """An estimate is this companion's own guess, and only a real reading may raise an offer. The message sent
    afterwards must be the next event, which shows that no offer came first."""
    daemon, port, fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "start_session", "cwd": "/tmp/some-repo"})
        started = await phone.next_event()
        session_id = started["session_id"]

        daemon.sdk_adapter.emit_custom(
            session_id, "rate_limit_estimate", rate_limit_type="five_hour", utilization=0.9
        )
        estimate_event = await phone.next_event()
        assert estimate_event["type"] == "rate_limit_estimate"

        await phone.send_action({"kind": "send_message", "session_id": session_id, "text": "still no offer?"})
        next_event = await phone.next_event()
        assert next_event["type"] == "user_message"
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_a_rejected_reading_with_no_prior_warning_raises_an_offer_directly(running_daemon, phone_token):
    """The first reading of a window can already be "rejected", with no warning before it."""
    daemon, port, fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "start_session", "cwd": "/tmp/some-repo"})
        started = await phone.next_event()
        session_id = started["session_id"]
        client = fake_clients[0]

        _push_rate_limit(client, session_id, status="rejected", utilization=1.0)
        await phone.next_event()  # rate_limit
        offer_event = await phone.next_event()
        assert offer_event["type"] == "agent_limit_offer"
        assert offer_event["data"]["status"] == "rejected"
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_a_codex_usage_limit_exceeded_error_notification_raises_an_offer_end_to_end(
    running_daemon_with_codex, phone_token
):
    """Codex can report a used-up limit as an error of the turn instead of a usage reading. That refusal names no
    window, and must still lead to an offer."""
    from openai_codex.generated.v2_all import CodexErrorInfo, CodexErrorInfoValue, TurnError
    from openai_codex.models import ErrorNotification

    daemon, port, _fake_sdk_clients, fake_codex_clients = running_daemon_with_codex
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "start_session", "cwd": "/tmp/some-repo", "agent": "codex"})
        started = await phone.next_event()
        session_id = started["session_id"]

        await phone.send_action({"kind": "send_message", "session_id": session_id, "text": "run the tests"})
        await phone.next_event()  # user_message

        turn_handle = fake_codex_clients[0].threads[0].turns[0]
        turn_handle.push(
            ErrorNotification(
                error=TurnError(
                    message="usage limit exceeded",
                    codexErrorInfo=CodexErrorInfo(CodexErrorInfoValue.usage_limit_exceeded),
                ),
                threadId="t1",
                turnId="turn-1",
                willRetry=False,
            )
        )

        rate_limit_event = await asyncio.wait_for(phone.next_event(), timeout=2)
        assert rate_limit_event["type"] == "rate_limit"
        assert rate_limit_event["data"]["rate_limit_type"] == "usage_limit"

        # The adapter sends "error" right after "rate_limit", and the daemon's offer only then. So the session's events
        # must go on being read past "error".
        error_event = await asyncio.wait_for(phone.next_event(), timeout=2)
        assert error_event["type"] == "error"

        offer_event = await asyncio.wait_for(phone.next_event(), timeout=2)
        assert offer_event["type"] == "agent_limit_offer"
        assert offer_event["data"]["agent"] == "codex"
        assert offer_event["data"]["status"] == "rejected"
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_a_harder_reading_escalates_the_same_offer_instead_of_raising_a_second_one(
    running_daemon, phone_token
):
    daemon, port, fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "start_session", "cwd": "/tmp/some-repo"})
        started = await phone.next_event()
        session_id = started["session_id"]
        client = fake_clients[0]

        _push_rate_limit(client, session_id, status="allowed_warning", utilization=0.82, uuid="rl-1")
        await phone.next_event()  # rate_limit
        first_offer = await phone.next_event()
        assert first_offer["type"] == "agent_limit_offer"
        assert first_offer["data"]["status"] == "allowed_warning"

        _push_rate_limit(client, session_id, status="rejected", utilization=1.0, uuid="rl-2")
        await phone.next_event()  # rate_limit
        escalated_offer = await phone.next_event()
        assert escalated_offer["type"] == "agent_limit_offer"
        assert escalated_offer["data"]["status"] == "rejected"

        # Exactly one more: the next event is the message sent below, not a second offer.
        await phone.send_action({"kind": "send_message", "session_id": session_id, "text": "ok"})
        next_event = await phone.next_event()
        assert next_event["type"] == "user_message"
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_a_fresh_allowed_reading_clears_an_unresolved_offer_with_no_resolve_action(
    running_daemon, phone_token
):
    daemon, port, fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "start_session", "cwd": "/tmp/some-repo"})
        started = await phone.next_event()
        session_id = started["session_id"]
        client = fake_clients[0]

        _push_rate_limit(client, session_id, status="allowed_warning", utilization=0.82, uuid="rl-1")
        await phone.next_event()  # rate_limit
        offer_event = await phone.next_event()
        assert offer_event["type"] == "agent_limit_offer"

        _push_rate_limit(client, session_id, status="allowed", utilization=0.1, uuid="rl-2")
        await phone.next_event()  # rate_limit
        cleared_event = await phone.next_event()
        assert cleared_event["type"] == "agent_limit_offer_resolved"
        assert cleared_event["data"]["rate_limit_type"] == "five_hour"
        assert cleared_event["data"]["resolution"] == "cleared"
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_a_resets_at_in_the_past_reading_also_clears_an_active_offer_before_evaluating_fresh(
    running_daemon, phone_token
):
    """A reset time that has passed means a new window, so the old offer goes. The same reading can already be near the
    new window's limit, and then raises an offer of its own."""
    daemon, port, fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "start_session", "cwd": "/tmp/some-repo"})
        started = await phone.next_event()
        session_id = started["session_id"]
        client = fake_clients[0]

        _push_rate_limit(client, session_id, status="allowed_warning", utilization=0.82, uuid="rl-1")
        await phone.next_event()  # rate_limit
        first_offer = await phone.next_event()
        assert first_offer["type"] == "agent_limit_offer"

        # Its reset time has passed, and it is still a warning.
        _push_rate_limit(client, session_id, status="allowed_warning", utilization=0.5, resets_at=1, uuid="rl-2")
        await phone.next_event()  # rate_limit
        cleared_event = await phone.next_event()
        assert cleared_event["type"] == "agent_limit_offer_resolved"
        assert cleared_event["data"]["resolution"] == "cleared"
        new_offer = await phone.next_event()
        assert new_offer["type"] == "agent_limit_offer"
        assert new_offer["data"]["status"] == "allowed_warning"
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_dismissing_an_offer_on_one_session_also_resolves_it_on_a_concurrent_sharing_session(
    running_daemon, phone_token
):
    """The limit is the account's, so an answer on one session has to take the offer away on the others too."""
    daemon, port, fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "start_session", "cwd": "/tmp/repo-a"})
        started_a = await phone.next_event()
        session_a = started_a["session_id"]

        await phone.send_action({"kind": "start_session", "cwd": "/tmp/repo-b"})
        started_b = await phone.next_event()
        session_b = started_b["session_id"]

        client_a = fake_clients[0]
        _push_rate_limit(client_a, session_a, status="allowed_warning", utilization=0.82)
        rate_limit_event = await phone.next_event()
        assert rate_limit_event["session_id"] == session_a

        offers_by_session = {}
        for _ in range(2):
            event = await phone.next_event()
            assert event["type"] == "agent_limit_offer"
            offers_by_session[event["session_id"]] = event
        assert set(offers_by_session) == {session_a, session_b}

        await phone.send_action(
            {
                "kind": "resolve_agent_limit_offer",
                "session_id": session_a,
                "rate_limit_type": "five_hour",
                "decision": "dismiss",
            }
        )
        resolved_by_session = {}
        for _ in range(2):
            event = await phone.next_event()
            assert event["type"] == "agent_limit_offer_resolved"
            assert event["data"]["resolution"] == "dismissed"
            resolved_by_session[event["session_id"]] = event
        assert set(resolved_by_session) == {session_a, session_b}
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_a_claude_and_codex_rate_limit_type_collision_keeps_their_offers_independent(
    running_daemon_with_codex, phone_token
):
    """Both agents can name a window "primary", and those are two separate limits."""
    daemon, port, fake_sdk_clients, fake_codex_clients = running_daemon_with_codex
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "start_session", "cwd": "/tmp/some-repo"})
        started_claude = await phone.next_event()
        claude_session_id = started_claude["session_id"]

        await phone.send_action({"kind": "start_session", "cwd": "/tmp/some-repo", "agent": "codex"})
        await phone.next_event()  # session_started (codex)

        sdk_client = fake_sdk_clients[0]
        _push_rate_limit(sdk_client, claude_session_id, status="allowed_warning", utilization=0.9, rate_limit_type="primary")
        await phone.next_event()  # rate_limit (claude)
        claude_offer = await phone.next_event()
        assert claude_offer["type"] == "agent_limit_offer"
        assert claude_offer["data"]["agent"] == "claude_code"
        assert claude_offer["data"]["rate_limit_type"] == "primary"

        codex_client = fake_codex_clients[0]
        codex_client._client.push(_rate_limits_notification(primary_used_percent=90, resets_at=4102444800))
        await phone.next_event()  # rate_limit (codex)
        codex_offer = await phone.next_event()
        assert codex_offer["type"] == "agent_limit_offer"
        assert codex_offer["data"]["agent"] == "codex"
        assert codex_offer["data"]["rate_limit_type"] == "primary"

        await phone.send_action(
            {
                "kind": "resolve_agent_limit_offer",
                "session_id": claude_session_id,
                "rate_limit_type": "primary",
                "decision": "dismiss",
            }
        )
        resolved = await phone.next_event()
        assert resolved["type"] == "agent_limit_offer_resolved"
        assert resolved["session_id"] == claude_session_id
        assert resolved["data"]["agent"] == "claude_code"

        # Codex's offer is still open: a harder reading raises it again, which it would not if the dismissal had counted
        # for Codex too.
        codex_client._client.push(_rate_limits_notification(primary_used_percent=100, resets_at=4102444800))
        await phone.next_event()  # rate_limit (codex, rejected)
        codex_escalated = await phone.next_event()
        assert codex_escalated["type"] == "agent_limit_offer"
        assert codex_escalated["data"]["status"] == "rejected"
        assert codex_escalated["data"]["agent"] == "codex"
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_a_dismissed_key_can_raise_a_new_offer_once_a_fresh_allowed_reading_clears_it(
    running_daemon, phone_token
):
    daemon, port, fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "start_session", "cwd": "/tmp/some-repo"})
        started = await phone.next_event()
        session_id = started["session_id"]
        client = fake_clients[0]

        _push_rate_limit(client, session_id, status="allowed_warning", utilization=0.82, uuid="rl-1")
        await phone.next_event()  # rate_limit
        await phone.next_event()  # agent_limit_offer

        await phone.send_action(
            {
                "kind": "resolve_agent_limit_offer",
                "session_id": session_id,
                "rate_limit_type": "five_hour",
                "decision": "dismiss",
            }
        )
        resolved = await phone.next_event()
        assert resolved["type"] == "agent_limit_offer_resolved"
        assert resolved["data"]["resolution"] == "dismissed"

        # After a dismissal another warning raises nothing.
        _push_rate_limit(client, session_id, status="allowed_warning", utilization=0.85, uuid="rl-2")
        await phone.next_event()  # rate_limit
        await phone.send_action({"kind": "send_message", "session_id": session_id, "text": "still suppressed?"})
        next_event = await phone.next_event()
        assert next_event["type"] == "user_message"

        # "allowed" ends the dismissal. Nothing is sent about it, because no offer was open.
        _push_rate_limit(client, session_id, status="allowed", utilization=0.1, uuid="rl-3")
        await phone.next_event()  # rate_limit
        await phone.send_action({"kind": "send_message", "session_id": session_id, "text": "cleared now"})
        after_clear_event = await phone.next_event()
        assert after_clear_event["type"] == "user_message"

        # So the next warning raises a new offer.
        _push_rate_limit(client, session_id, status="allowed_warning", utilization=0.85, uuid="rl-4")
        await phone.next_event()  # rate_limit
        new_offer = await phone.next_event()
        assert new_offer["type"] == "agent_limit_offer"
        assert new_offer["data"]["status"] == "allowed_warning"
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_resolve_agent_limit_offer_dismiss_only_emits_resolved_with_no_handoff(
    running_daemon, phone_token, monkeypatch
):
    daemon, port, fake_clients = running_daemon
    handoff_calls = []

    async def fake_handoff(ws, session_id, target_id, **more):
        handoff_calls.append((session_id, target_id, more["window_type"]))

    monkeypatch.setattr(daemon.handovers, "_hand_over_and_tell", fake_handoff)

    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "start_session", "cwd": "/tmp/some-repo"})
        started = await phone.next_event()
        session_id = started["session_id"]
        client = fake_clients[0]

        _push_rate_limit(client, session_id, status="allowed_warning", utilization=0.82)
        await phone.next_event()  # rate_limit
        await phone.next_event()  # agent_limit_offer

        await phone.send_action(
            {
                "kind": "resolve_agent_limit_offer",
                "session_id": session_id,
                "rate_limit_type": "five_hour",
                "decision": "dismiss",
            }
        )
        resolved = await phone.next_event()
        assert resolved["type"] == "agent_limit_offer_resolved"
        assert resolved["data"]["resolution"] == "dismissed"
        assert handoff_calls == []

        # And no agent_handoff_result either: the next event is the message sent below.
        await phone.send_action({"kind": "send_message", "session_id": session_id, "text": "done"})
        next_event = await phone.next_event()
        assert next_event["type"] == "user_message"
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_accepting_an_agent_limit_offer_reports_it_resolved_and_then_starts_the_handoff(
    running_daemon, phone_token, monkeypatch
):
    daemon, port, fake_clients = running_daemon
    handoff_calls = []

    async def fake_handoff(ws, session_id, target_id, **more):
        handoff_calls.append((session_id, target_id, more["window_type"]))

    monkeypatch.setattr(daemon.handovers, "_hand_over_and_tell", fake_handoff)

    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "start_session", "cwd": "/tmp/some-repo"})
        started = await phone.next_event()
        session_id = started["session_id"]
        client = fake_clients[0]

        _push_rate_limit(client, session_id, status="allowed_warning", utilization=0.82)
        await phone.next_event()  # rate_limit
        await phone.next_event()  # agent_limit_offer

        await phone.send_action(
            {
                "kind": "resolve_agent_limit_offer",
                "session_id": session_id,
                "rate_limit_type": "five_hour",
                "decision": "accept",
            }
        )
        resolved = await phone.next_event()
        assert resolved["type"] == "agent_limit_offer_resolved"
        assert resolved["data"]["resolution"] == "accepted"
        await _wait_until(lambda: handoff_calls == [(session_id, "codex", "five_hour")])
    finally:
        await phone.close()


# --- The handoff itself -----------------------------------------------------


def _git(cwd, *args) -> None:
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)


def _init_handoff_repo(repo_dir) -> None:
    """A real git repo with one committed file, changed since, so that a handoff has a diff to carry."""
    repo_dir.mkdir()
    _git(repo_dir, "init", "-q")
    _git(repo_dir, "config", "user.email", "test@example.com")
    _git(repo_dir, "config", "user.name", "Test")
    (repo_dir / "committed.txt").write_text("original\n")
    _git(repo_dir, "add", "committed.txt")
    _git(repo_dir, "commit", "-q", "-m", "Initial commit")
    (repo_dir / "committed.txt").write_text("changed content\n")


@pytest.mark.asyncio
async def test_accepted_claude_originated_handoff_seeds_new_codex_session_with_digest_and_diff(
    running_daemon_with_codex, phone_token, tmp_path, monkeypatch
):
    """The whole way, from the offer to the result. The new session gets both the summary and the diff, and the outcome
    is reported on the session that was handed off."""
    from companion import digest as digest_module
    from companion import history as history_module

    daemon, port, fake_sdk_clients, _fake_codex_clients = running_daemon_with_codex
    repo_dir = tmp_path / "handoff-repo"
    _init_handoff_repo(repo_dir)

    def _fake_read_session_history(session_id, projects_dir=None):
        return [{"type": "assistant_message", "timestamp": "t1", "data": {"text": "did a thing"}}]

    async def _fake_generate_digest(events, **kwargs):
        return "Refactored the widget loader."

    monkeypatch.setattr(history_module, "read_session_history", _fake_read_session_history)
    monkeypatch.setattr(digest_module, "generate_digest", _fake_generate_digest)

    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "start_session", "cwd": str(repo_dir)})
        started = await phone.next_event()
        session_id = started["session_id"]
        client = fake_sdk_clients[0]

        _push_rate_limit(client, session_id, status="allowed_warning", utilization=0.9)
        await phone.next_event()  # rate_limit
        offer = await phone.next_event()
        assert offer["type"] == "agent_limit_offer"

        await phone.send_action(
            {
                "kind": "resolve_agent_limit_offer",
                "session_id": session_id,
                "rate_limit_type": "five_hour",
                "decision": "accept",
            }
        )

        # Events of the two sessions can arrive in any order, but those of one session keep theirs. So take all four and
        # sort them by session.
        events = [await phone.next_event() for _ in range(4)]
        by_session: dict = {}
        for event in events:
            by_session.setdefault(event["session_id"], []).append(event)

        other_ids = [sid for sid in by_session if sid != session_id]
        assert len(other_ids) == 1
        new_session_id = other_ids[0]

        origin_events = by_session[session_id]
        assert [e["type"] for e in origin_events] == ["agent_limit_offer_resolved", "agent_handoff_result"]
        assert origin_events[0]["data"]["resolution"] == "accepted"
        result = origin_events[1]["data"]
        assert result["ok"] is True
        assert result["new_session_id"] == new_session_id
        assert result["agent"] == "codex"  # the other agent, not the one handed off from

        new_events = by_session[new_session_id]
        assert [e["type"] for e in new_events] == ["session_started", "user_message"]
        assert new_events[0]["data"]["agent"] == "codex"
        seed_text = new_events[1]["data"]["text"]
        assert "Refactored the widget loader." in seed_text
        assert "-original" in seed_text
        assert "+changed content" in seed_text
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_accepted_codex_originated_handoff_seeds_new_claude_session_with_diff_only_no_digest(
    running_daemon_with_codex, phone_token, tmp_path, monkeypatch
):
    """A Codex session keeps no transcript here that a summary could be made from, so the diff alone goes along."""
    from companion import digest as digest_module

    daemon, port, _fake_sdk_clients, fake_codex_clients = running_daemon_with_codex
    repo_dir = tmp_path / "handoff-repo"
    _init_handoff_repo(repo_dir)

    async def _digest_must_not_be_called(*args, **kwargs):
        raise AssertionError("generate_digest must never be called for a Codex-originated handoff")

    monkeypatch.setattr(digest_module, "generate_digest", _digest_must_not_be_called)

    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "start_session", "cwd": str(repo_dir), "agent": "codex"})
        started = await phone.next_event()
        session_id = started["session_id"]
        codex_client = fake_codex_clients[0]

        codex_client._client.push(_rate_limits_notification(primary_used_percent=90, resets_at=4102444800))
        await phone.next_event()  # rate_limit
        offer = await phone.next_event()
        assert offer["type"] == "agent_limit_offer"
        assert offer["data"]["agent"] == "codex"

        await phone.send_action(
            {
                "kind": "resolve_agent_limit_offer",
                "session_id": session_id,
                "rate_limit_type": "primary",
                "decision": "accept",
            }
        )

        events = [await phone.next_event() for _ in range(4)]
        by_session: dict = {}
        for event in events:
            by_session.setdefault(event["session_id"], []).append(event)

        other_ids = [sid for sid in by_session if sid != session_id]
        assert len(other_ids) == 1
        new_session_id = other_ids[0]

        origin_events = by_session[session_id]
        assert [e["type"] for e in origin_events] == ["agent_limit_offer_resolved", "agent_handoff_result"]
        result = origin_events[1]["data"]
        assert result["ok"] is True
        assert result["new_session_id"] == new_session_id
        assert result["agent"] == "claude_code"  # the other agent, not the one handed off from

        new_events = by_session[new_session_id]
        assert [e["type"] for e in new_events] == ["session_started", "user_message"]
        seed_text = new_events[1]["data"]["text"]
        assert "No summary is available for this handoff" in seed_text
        assert "-original" in seed_text
        assert "+changed content" in seed_text
    finally:
        await phone.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("transcript_says_anything", [True, False])
async def test_a_handoff_without_a_summary_still_says_what_the_user_asked_and_what_was_done(
    running_daemon_with_codex, phone_token, tmp_path, monkeypatch, transcript_says_anything
):
    """Claude writes the summary, and a handoff is offered because Claude is at its limit: it often cannot. The new
    agent then gets the user's last request and the session's own latest notes, beside the diff."""
    from companion import digest as digest_module
    from companion import history as history_module

    daemon, port, fake_sdk_clients, _fake_codex_clients = running_daemon_with_codex
    repo_dir = tmp_path / "handoff-repo"
    _init_handoff_repo(repo_dir)

    monkeypatch.setattr(
        history_module,
        "read_session_history",
        lambda session_id, projects_dir=None: (
            [
                {"type": "user_message", "timestamp": "t1", "data": {"text": "Add a --json flag\n\n" + "detail " * 200}},
                {"type": "assistant_message", "timestamp": "t2", "data": {"text": "The parser takes it now."}},
                {"type": "tool_call", "timestamp": "t3", "data": {"tool": "Bash", "input": {"command": "npm test"}}},
            ]
            if transcript_says_anything
            else [{"type": "assistant_message", "timestamp": "t1", "data": {}}]
        ),
    )

    async def _fake_generate_digest_returns_none(*args, **kwargs):
        return None

    monkeypatch.setattr(digest_module, "generate_digest", _fake_generate_digest_returns_none)

    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "start_session", "cwd": str(repo_dir)})
        started = await phone.next_event()
        session_id = started["session_id"]
        client = fake_sdk_clients[0]

        _push_rate_limit(client, session_id, status="allowed_warning", utilization=0.9)
        await phone.next_event()  # rate_limit
        await phone.next_event()  # agent_limit_offer

        await phone.send_action(
            {
                "kind": "resolve_agent_limit_offer",
                "session_id": session_id,
                "rate_limit_type": "five_hour",
                "decision": "accept",
            }
        )

        events = [await phone.next_event() for _ in range(4)]
        by_session: dict = {}
        for event in events:
            by_session.setdefault(event["session_id"], []).append(event)

        other_ids = [sid for sid in by_session if sid != session_id]
        assert len(other_ids) == 1
        new_session_id = other_ids[0]

        result = by_session[session_id][1]["data"]
        assert result["ok"] is True  # a missing summary never fails the handoff

        seed_text = by_session[new_session_id][1]["data"]["text"]
        no_summary = handover._NO_SUMMARY
        if transcript_says_anything:
            assert "## The user's last request\nAdd a --json flag\n\n" + ("detail " * 200).strip() in seed_text
            assert "no summary could be written" in seed_text
            assert "agent: The parser takes it now.\ntool not finished: Bash npm test" in seed_text
            assert no_summary not in seed_text and "## Summary" not in seed_text
        else:
            assert f"## Summary\n{no_summary}" in seed_text
        assert "+changed content" in seed_text
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_accepted_handoff_reports_ok_false_when_the_destination_session_fails_to_start(
    running_daemon_with_codex, phone_token, tmp_path, monkeypatch
):
    """An accepted offer must never stay unanswered. The reason is a sentence for the user, without the exception's
    text."""
    from companion import history as history_module

    daemon, port, fake_sdk_clients, _fake_codex_clients = running_daemon_with_codex
    repo_dir = tmp_path / "handoff-repo"
    _init_handoff_repo(repo_dir)

    # No transcript, so no digest is asked for.
    monkeypatch.setattr(history_module, "read_session_history", lambda *a, **k: None)

    async def _raise_on_connect(*args, **kwargs):
        raise RuntimeError("thread_start blew up")

    monkeypatch.setattr(daemon.codex_adapter, "connect", _raise_on_connect)

    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "start_session", "cwd": str(repo_dir)})
        started = await phone.next_event()
        session_id = started["session_id"]
        client = fake_sdk_clients[0]

        _push_rate_limit(client, session_id, status="allowed_warning", utilization=0.9)
        await phone.next_event()  # rate_limit
        await phone.next_event()  # agent_limit_offer

        await phone.send_action(
            {
                "kind": "resolve_agent_limit_offer",
                "session_id": session_id,
                "rate_limit_type": "five_hour",
                "decision": "accept",
            }
        )

        resolved = await phone.next_event()
        assert resolved["type"] == "agent_limit_offer_resolved"

        result_event = await phone.next_event()
        assert result_event["type"] == "agent_handoff_result"
        assert result_event["session_id"] == session_id
        assert result_event["data"]["ok"] is False
        assert result_event["data"]["reason"] == "Could not start a new Codex session."
        assert "RuntimeError" not in result_event["data"]["reason"]
        assert "thread_start blew up" not in result_event["data"]["reason"]

        # Nothing more about the handoff: the next event is the message sent below.
        await phone.send_action({"kind": "send_message", "session_id": session_id, "text": "still alive?"})
        next_event = await phone.next_event()
        assert next_event["type"] == "user_message"
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_a_duplicate_accept_while_a_handoff_is_in_flight_does_not_start_a_second_handoff(
    running_daemon_with_codex, phone_token, tmp_path, monkeypatch
):
    """A second accept, from a Retry tap say, would otherwise start a second session with the same work. The digest
    waits on an event here, so the first handoff is still running when the second accept is sent."""
    from companion import digest as digest_module
    from companion import history as history_module

    daemon, port, fake_sdk_clients, _fake_codex_clients = running_daemon_with_codex
    repo_dir = tmp_path / "handoff-repo"
    _init_handoff_repo(repo_dir)

    digest_started = asyncio.Event()
    digest_release = asyncio.Event()

    def _fake_read_session_history(session_id, projects_dir=None):
        return [{"type": "assistant_message", "timestamp": "t1", "data": {"text": "did a thing"}}]

    async def _slow_generate_digest(events, **kwargs):
        digest_started.set()
        await digest_release.wait()
        return "Refactored the widget loader."

    monkeypatch.setattr(history_module, "read_session_history", _fake_read_session_history)
    monkeypatch.setattr(digest_module, "generate_digest", _slow_generate_digest)

    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "start_session", "cwd": str(repo_dir)})
        started = await phone.next_event()
        session_id = started["session_id"]
        client = fake_sdk_clients[0]

        _push_rate_limit(client, session_id, status="allowed_warning", utilization=0.9)
        await phone.next_event()  # rate_limit
        offer = await phone.next_event()
        assert offer["type"] == "agent_limit_offer"

        accept_action = {
            "kind": "resolve_agent_limit_offer",
            "session_id": session_id,
            "rate_limit_type": "five_hour",
            "decision": "accept",
        }
        await phone.send_action(accept_action)
        resolved = await phone.next_event()
        assert resolved["type"] == "agent_limit_offer_resolved"
        assert resolved["data"]["resolution"] == "accepted"

        # The first handoff is under way.
        await asyncio.wait_for(digest_started.wait(), timeout=1)

        # The second accept must produce nothing at all. One that arrives after the handoff is over would be a retry.
        arrived = asyncio.Event()
        resolve = daemon.agent_limits.resolve_agent_limit_offer

        async def resolving(*args, **kwargs):
            result = await resolve(*args, **kwargs)
            arrived.set()
            return result

        monkeypatch.setattr(daemon.agent_limits, "resolve_agent_limit_offer", resolving)
        await phone.send_action(accept_action)
        await asyncio.wait_for(arrived.wait(), timeout=2)

        digest_release.set()  # let the first handoff finish

        events = [await phone.next_event() for _ in range(3)]
        by_session: dict = {}
        for event in events:
            by_session.setdefault(event["session_id"], []).append(event)

        other_ids = [sid for sid in by_session if sid != session_id]
        assert len(other_ids) == 1  # exactly one new session, not two

        origin_events = by_session[session_id]
        assert [e["type"] for e in origin_events] == ["agent_handoff_result"]
        assert origin_events[0]["data"]["ok"] is True

        # And no other event is waiting.
        await phone.send_action({"kind": "send_message", "session_id": session_id, "text": "still just one"})
        next_event = await phone.next_event()
        assert next_event["type"] == "user_message"
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_a_retry_after_the_first_handoff_has_already_finished_proceeds_normally(
    running_daemon_with_codex, phone_token, tmp_path, monkeypatch
):
    """Only an accept during a handoff is ignored. Once it has ended, well or not, a retry has to go through."""
    from companion import history as history_module

    daemon, port, fake_sdk_clients, _fake_codex_clients = running_daemon_with_codex
    repo_dir = tmp_path / "handoff-repo"
    _init_handoff_repo(repo_dir)

    monkeypatch.setattr(history_module, "read_session_history", lambda *a, **k: None)

    connect_calls = 0

    async def _fail_once_then_succeed(*args, **kwargs):
        nonlocal connect_calls
        connect_calls += 1
        if connect_calls == 1:
            raise RuntimeError("first attempt blows up")
        return await CodexAdapter.connect(daemon.codex_adapter, *args, **kwargs)

    monkeypatch.setattr(daemon.codex_adapter, "connect", _fail_once_then_succeed)

    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "start_session", "cwd": str(repo_dir)})
        started = await phone.next_event()
        session_id = started["session_id"]
        client = fake_sdk_clients[0]

        _push_rate_limit(client, session_id, status="allowed_warning", utilization=0.9)
        await phone.next_event()  # rate_limit
        await phone.next_event()  # agent_limit_offer

        accept_action = {
            "kind": "resolve_agent_limit_offer",
            "session_id": session_id,
            "rate_limit_type": "five_hour",
            "decision": "accept",
        }
        await phone.send_action(accept_action)
        await phone.next_event()  # agent_limit_offer_resolved(accepted)
        first_result = await phone.next_event()
        assert first_result["type"] == "agent_handoff_result"
        assert first_result["data"]["ok"] is False

        # The first one is over, so the retry goes through.
        await phone.send_action(accept_action)
        second_resolved = await phone.next_event()
        assert second_resolved["type"] == "agent_limit_offer_resolved"
        assert second_resolved["data"]["resolution"] == "accepted"
        second_result_events = [await phone.next_event() for _ in range(2)]
        assert any(e["type"] == "session_started" for e in second_result_events)
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_compose_handoff_diff_reports_a_clean_working_tree_when_nothing_changed(tmp_path):
    repo_dir = tmp_path / "clean-repo"
    repo_dir.mkdir()
    _git(repo_dir, "init", "-q")
    _git(repo_dir, "config", "user.email", "test@example.com")
    _git(repo_dir, "config", "user.name", "Test")
    (repo_dir / "a.txt").write_text("hello\n")
    _git(repo_dir, "add", "a.txt")
    _git(repo_dir, "commit", "-q", "-m", "init")

    diff_text = await compose_diff(str(repo_dir))

    assert diff_text == "No local changes (working tree is clean)."


@pytest.mark.asyncio
async def test_compose_handoff_diff_includes_a_single_changed_files_unified_diff(tmp_path):
    repo_dir = tmp_path / "one-change-repo"
    _init_handoff_repo(repo_dir)

    diff_text = await compose_diff(str(repo_dir))

    assert "diff --git a/committed.txt b/committed.txt" in diff_text
    assert "-original" in diff_text
    assert "+changed content" in diff_text


@pytest.mark.asyncio
async def test_compose_handoff_diff_concatenates_diffs_for_every_changed_file(tmp_path):
    repo_dir = tmp_path / "many-changes-repo"
    repo_dir.mkdir()
    _git(repo_dir, "init", "-q")
    _git(repo_dir, "config", "user.email", "test@example.com")
    _git(repo_dir, "config", "user.name", "Test")
    for name in ("a.txt", "b.txt", "c.txt"):
        (repo_dir / name).write_text(f"{name} original\n")
    _git(repo_dir, "add", "a.txt", "b.txt", "c.txt")
    _git(repo_dir, "commit", "-q", "-m", "init")
    (repo_dir / "a.txt").write_text("a.txt changed\n")
    (repo_dir / "b.txt").write_text("b.txt changed\n")
    (repo_dir / "d.txt").write_text("brand new\n")  # untracked -> "added"

    diff_text = await compose_diff(str(repo_dir))

    assert "diff --git a/a.txt b/a.txt" in diff_text
    assert "diff --git a/b.txt b/b.txt" in diff_text
    assert "diff --git a/d.txt b/d.txt" in diff_text
    assert "a.txt changed" in diff_text
    assert "b.txt changed" in diff_text
    assert "brand new" in diff_text
    assert "c.txt" not in diff_text  # unchanged, so not in the diff


@pytest.mark.asyncio
async def test_compose_handoff_diff_falls_back_to_a_file_list_summary_over_the_char_cap(tmp_path):
    """Half a diff would leave the other agent guessing, so a large one is replaced by the list of files."""
    repo_dir = tmp_path / "huge-change-repo"
    repo_dir.mkdir()
    _git(repo_dir, "init", "-q")
    _git(repo_dir, "config", "user.email", "test@example.com")
    _git(repo_dir, "config", "user.name", "Test")
    (repo_dir / "big.txt").write_text("line\n" * 10)
    _git(repo_dir, "add", "big.txt")
    _git(repo_dir, "commit", "-q", "-m", "init")
    # Every line changed and each one long, so the diff is well over handover.MAX_DIFF_CHARS (20 000).
    (repo_dir / "big.txt").write_text(("x" * 200 + "\n") * 200)

    diff_text = await compose_diff(str(repo_dir))

    assert "diff omitted" in diff_text
    assert "20000-character handoff cap" in diff_text
    assert "- big.txt" in diff_text
    assert "diff --git" not in diff_text  # nothing of the diff itself


# --- list_project_files: browsing the whole project, a folder at a time ---------------------------------


def _make_git_project(tmp_path):
    import subprocess

    project = tmp_path / "project"
    (project / "src").mkdir(parents=True)
    (project / "src" / "app.py").write_text("print('hi')\n")
    (project / "README.md").write_text("hello\n")
    for args in (
        ["init", "-q"],
        ["config", "user.email", "t@example.com"],
        ["config", "user.name", "T"],
        ["add", "."],
        ["commit", "-q", "-m", "initial"],
    ):
        subprocess.run(["git", *args], cwd=project, check=True, capture_output=True)
    (project / "README.md").write_text("hello, edited\n")
    return project


async def _next_event_of_type(phone, event_type, timeout=3.0):
    while True:
        event = await phone.next_event(timeout=timeout)
        if event["type"] == event_type:
            return event


@pytest.mark.asyncio
async def test_list_project_files_sends_the_session_folder_with_changes_marked(running_daemon, phone_token, tmp_path):
    daemon, port, _fake_clients = running_daemon
    project = _make_git_project(tmp_path)
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "start_session", "cwd": str(project)})
        session_id = (await phone.next_event())["session_id"]

        await phone.send_action({"kind": "list_project_files", "session_id": session_id})
        event = await _next_event_of_type(phone, "project_files")

        assert event["session_id"] == session_id
        assert event["data"]["ok"] is True
        assert event["data"]["path"] == ""
        assert event["data"]["is_git_repo"] is True
        entries = {e["name"]: e for e in event["data"]["entries"]}
        assert entries["src"]["kind"] == "dir" and entries["src"]["has_changes"] is False
        assert entries["README.md"]["kind"] == "file" and entries["README.md"]["change"] == "M"
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_list_project_files_for_a_subfolder_lists_only_that_folder(running_daemon, phone_token, tmp_path):
    daemon, port, _fake_clients = running_daemon
    project = _make_git_project(tmp_path)
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "start_session", "cwd": str(project)})
        session_id = (await phone.next_event())["session_id"]

        await phone.send_action({"kind": "list_project_files", "session_id": session_id, "path": "src"})
        event = await _next_event_of_type(phone, "project_files")

        assert event["data"]["path"] == "src"
        assert [e["name"] for e in event["data"]["entries"]] == ["app.py"]
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_list_project_files_refuses_a_path_outside_the_project_and_still_answers(
    running_daemon, phone_token, tmp_path
):
    daemon, port, _fake_clients = running_daemon
    project = _make_git_project(tmp_path)
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "start_session", "cwd": str(project)})
        session_id = (await phone.next_event())["session_id"]

        await phone.send_action({"kind": "list_project_files", "session_id": session_id, "path": "../.."})
        event = await _next_event_of_type(phone, "project_files")

        assert event["data"]["ok"] is False
        assert event["data"]["reason"] == "path_escape"
        assert event["data"]["entries"] == []
    finally:
        await phone.close()


# --- list_branches / switch_branch ------------------------------------------------------------------------


def _git_in(project, *args):
    import subprocess

    return subprocess.run(["git", *args], cwd=project, check=True, capture_output=True, text=True).stdout.strip()


@pytest.mark.asyncio
async def test_list_branches_sends_the_branches_and_marks_the_current_one(running_daemon, phone_token, tmp_path):
    daemon, port, _fake_clients = running_daemon
    project = _make_git_project(tmp_path)
    _git_in(project, "branch", "feature/login")
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "start_session", "cwd": str(project)})
        session_id = (await phone.next_event())["session_id"]

        await phone.send_action({"kind": "list_branches", "session_id": session_id})
        event = await _next_event_of_type(phone, "branches")

        assert event["data"]["ok"] is True and event["data"]["is_git_repo"] is True
        assert event["data"]["current"] == _git_in(project, "rev-parse", "--abbrev-ref", "HEAD")
        assert "feature/login" in event["data"]["branches"]
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_switch_branch_checks_the_branch_out_and_reports_it(running_daemon, phone_token, tmp_path):
    daemon, port, _fake_clients = running_daemon
    project = _make_git_project(tmp_path)
    _git_in(project, "branch", "feature/login")
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "start_session", "cwd": str(project)})
        session_id = (await phone.next_event())["session_id"]

        await phone.send_action({"kind": "switch_branch", "session_id": session_id, "name": "feature/login"})
        event = await _next_event_of_type(phone, "branch_switched")

        assert event["data"]["ok"] is True and event["data"]["branch"] == "feature/login"
        assert _git_in(project, "rev-parse", "--abbrev-ref", "HEAD") == "feature/login"
        # the uncommitted edit that _make_git_project leaves in README.md came along, untouched
        assert (project / "README.md").read_text() == "hello, edited\n"
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_switch_branch_can_create_a_branch(running_daemon, phone_token, tmp_path):
    daemon, port, _fake_clients = running_daemon
    project = _make_git_project(tmp_path)
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "start_session", "cwd": str(project)})
        session_id = (await phone.next_event())["session_id"]

        await phone.send_action(
            {"kind": "switch_branch", "session_id": session_id, "name": "feature/new", "create": True}
        )
        event = await _next_event_of_type(phone, "branch_switched")

        assert event["data"]["ok"] is True and event["data"]["created"] is True
        assert _git_in(project, "rev-parse", "--abbrev-ref", "HEAD") == "feature/new"
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_switch_branch_that_would_overwrite_changes_is_refused_with_the_reason(
    running_daemon, phone_token, tmp_path
):
    daemon, port, _fake_clients = running_daemon
    project = _make_git_project(tmp_path)
    start = _git_in(project, "rev-parse", "--abbrev-ref", "HEAD")
    _git_in(project, "stash")
    _git_in(project, "checkout", "-q", "-b", "rewrite")
    (project / "README.md").write_text("a rewritten readme\n")
    _git_in(project, "commit", "-q", "-am", "rewrite")
    _git_in(project, "checkout", "-q", start)
    _git_in(project, "stash", "pop")  # README.md is edited again, differently from `rewrite`
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "start_session", "cwd": str(project)})
        session_id = (await phone.next_event())["session_id"]

        await phone.send_action({"kind": "switch_branch", "session_id": session_id, "name": "rewrite"})
        event = await _next_event_of_type(phone, "branch_switched")

        assert event["data"]["ok"] is False
        assert event["data"]["reason"] == "would_overwrite_changes"
        assert _git_in(project, "rev-parse", "--abbrev-ref", "HEAD") == start
        assert (project / "README.md").read_text() == "hello, edited\n"
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_switch_branch_without_a_name_is_refused_and_still_answers(running_daemon, phone_token, tmp_path):
    daemon, port, _fake_clients = running_daemon
    project = _make_git_project(tmp_path)
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "start_session", "cwd": str(project)})
        session_id = (await phone.next_event())["session_id"]

        await phone.send_action({"kind": "switch_branch", "session_id": session_id})
        event = await _next_event_of_type(phone, "branch_switched")

        assert event["data"]["ok"] is False and event["data"]["reason"] == "invalid_name"
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_switch_branch_is_refused_for_a_session_running_somewhere_else(running_daemon, phone_token, tmp_path):
    daemon, port, fake_clients = running_daemon
    project = _make_git_project(tmp_path)
    _git_in(project, "branch", "feature/login")
    phone = await _FakePhone.connect(port, phone_token)
    try:
        transcripts = daemon.observe_adapter.projects_dir / "my-repo"
        transcripts.mkdir(parents=True, exist_ok=True)
        (transcripts / "session-observed.jsonl").write_text(
            json.dumps({"cwd": str(project), "type": "user", "message": {"role": "user", "content": "hi"}}) + "\n"
        )
        started = await phone.next_event(timeout=3.0)
        assert started["data"]["mode"] == "observe_only"
        await phone.send_action({"kind": "open_session", "session_id": "session-observed"})

        await phone.send_action({"kind": "switch_branch", "session_id": "session-observed", "name": "feature/login"})
        event = await _next_event_of_type(phone, "branch_switched")

        assert event["data"]["ok"] is False and event["data"]["reason"] == "observed_session"
        assert _git_in(project, "rev-parse", "--abbrev-ref", "HEAD") != "feature/login"
        assert fake_clients == {}
    finally:
        await phone.close()


class _RecordingWs:
    def __init__(self):
        self.sent: list[dict] = []

    async def send(self, message):
        self.sent.append(json.loads(message))


@pytest.mark.asyncio
async def test_every_snapshot_under_a_fixed_underscore_id_is_marked_transient(tmp_path):
    """Snapshots sent under fixed `_` ids (project list, settings, history) are answers for whoever is looking now.
    Marking them transient keeps them out of the relay's replay cache, where any phone naming the id could read
    them."""
    daemon = CompanionDaemon(
        _fast_config(1, "token"),
        observe_adapter=_test_observe_adapter(tmp_path),
        recents_path=str(tmp_path / "recent_projects.json"),
        config_path=str(tmp_path / "companion_config.json"),
        session_registry_path=str(tmp_path / "session_registry.db"),
    )
    ws = _RecordingWs()
    await project_actions.handle_list_projects(daemon, ws)
    await project_actions.handle_list_active_sessions(daemon, ws)
    assert [event["event"]["session_id"] for event in ws.sent] == ["_projects", "_active_sessions"]
    assert all(event["event"]["transient"] is True for event in ws.sent)

    source = "".join(
        inspect.getsource(module) for module in (daemon_module, project_actions, settings_actions, session_actions)
    )
    underscore_ids = re.findall(r'"session_id": f?"(_[a-z_]+)', source)
    assert len(underscore_ids) >= 9
    assert source.count('"transient": True,') >= len(underscore_ids)


@pytest.mark.asyncio
async def test_a_session_that_starts_while_the_connection_is_replaced_shows_on_the_phone(running_daemon, phone_token):
    daemon, port, _fake_clients = running_daemon
    start = daemon._session_starters["claude_code"]
    asked, replaced = asyncio.Event(), asyncio.Event()

    async def slow_start(*args, **kwargs):
        asked.set()
        await replaced.wait()
        return await start(*args, **kwargs)

    daemon._session_starters["claude_code"] = slow_start
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "start_session", "cwd": "/tmp/some-repo", "client_request_id": "r1"})
        await asyncio.wait_for(asked.wait(), timeout=5)
        old = daemon._active_ws
        await old.ws.close()
        await _wait_until(lambda: daemon._active_ws not in (None, old))
        replaced.set()

        started = await phone.next_event()
        assert (started["type"], started["data"]["client_request_id"]) == ("session_started", "r1")
        await phone.send_action({"kind": "send_message", "session_id": started["session_id"], "text": "hello"})
        assert (await phone.next_event())["type"] == "user_message"
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_a_session_whose_end_could_not_be_written_is_still_over_on_this_computer(running_daemon, phone_token, monkeypatch):
    daemon, port, _fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "start_session", "cwd": "/tmp/some-repo"})
        session_id = (await phone.next_event())["session_id"]
        send = daemon._send_event

        async def write_fails(ws, event):
            if event.type == "session_ended":
                raise ConnectionResetError
            await send(ws, event)

        monkeypatch.setattr(daemon, "_send_event", write_fails)
        await daemon.sdk_adapter.disconnect(session_id)

        await _wait_until(
            lambda: session_registry.get_session(session_id, daemon.session_registry_path).status == "ended"
        )
        assert OpenTurns(daemon.session_registry_path).left_by_last_run() == []
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_a_setting_changed_on_the_phone_leaves_what_a_command_here_wrote(running_daemon, phone_token):
    daemon, port, _fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        # `afk-agents token set claude`, and a new login from `afk-agents pair`, beside the running daemon.
        update_config_field(daemon.config_path, personal_oauth_token="from-the-terminal", device_token="new-login")
        for action in (
            {"kind": "set_observe_entrypoints", "entrypoints": ["claude-vscode"]},
            {"kind": "set_auto_approve_settings", "auto_approve": True},
            {"kind": "set_cli_settings", "cli_path": ""},
            {"kind": "set_active_account", "active_account": "vscode"},
            {"kind": "set_active_codex_account", "codex_active_account": "vscode"},
        ):
            await phone.send_action(action)
            await phone.next_event()

        saved = load_config(daemon.config_path)
        assert (saved.personal_oauth_token, saved.device_token) == ("from-the-terminal", "new-login")
        assert saved.observe_entrypoints == ["claude-vscode"]
    finally:
        await phone.close()


def test_a_daemon_with_its_own_config_has_its_own_sessions(tmp_path):
    path = str(tmp_path / "other.db")
    daemon = CompanionDaemon(_fast_config(1, "t"), config_path=path, observe_adapter=_test_observe_adapter(tmp_path))
    assert (daemon.session_registry_path, daemon.open_turns.path) == (path, path)
