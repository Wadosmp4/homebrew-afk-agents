"""Tests for companion/daemon.py.

These run the real relay app (U1) as a live uvicorn server on localhost and
connect the real CompanionDaemon over a real websocket - no mocks for the
connection/auth chain, per the plan's own integration test scenarios.

Every daemon under test gets an explicit tmp_path-scoped ObserveAdapter
(never the real default `~/.claude/projects` / hooks socket paths) and, for
action-routing tests, a fake-backed SDKAdapter (see test_sdk_adapter.py's
FakeSDKClient) so nothing here spawns a real `claude` subprocess or touches
the developer's actual Claude Code state.
"""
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
from typing import Optional

import pytest
import pytest_asyncio
import uvicorn
import websockets
from claude_agent_sdk import RateLimitEvent, RateLimitInfo, TaskNotificationMessage

from companion.adapters.codex_adapter import CodexAdapter
from companion.adapters.observe_adapter import KNOWN_ENTRYPOINTS, ObserveAdapter
from companion.adapters.sdk_adapter import SDKAdapter
from companion.config import CompanionConfig, load_config, save_config, update_config_field
from companion import daemon as daemon_module
from companion.actions import projects as project_actions
from companion.actions import sessions as session_actions
from companion.actions import settings as settings_actions
from companion.daemon import COMPANION_VERSION, CompanionDaemon
from companion.open_turns import OpenTurns
from companion import git_status, session_registry
from companion.tests.test_codex_adapter import FakeCodexClient, _rate_limits_notification
from companion.tests.test_sdk_adapter import _STOP, FakeSDKClient
from relay import auth
from relay.app import create_app
from relay.settings import MIN_SUPPORTED_PHONE_VERSION


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _short_socket_path() -> str:
    # AF_UNIX paths are capped at ~104 bytes on macOS/BSD - pytest's
    # tmp_path is nested too deep to use directly (see test_observe_adapter.py).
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


async def _wait_until(predicate, timeout: float = 2.0) -> None:
    async def _poll():
        while not predicate():
            await asyncio.sleep(0.01)

    await asyncio.wait_for(_poll(), timeout=timeout)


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
    # U2 (R8/KD6): every phone-sent action must now carry a device_id
    # naming its target companion. Every test in this file predates
    # multi-Mac support and only ever connects one companion, so rather
    # than threading device_id through every one of _FakePhone's ~40 call
    # sites, _FakePhone.send_action auto-fills it from this one companion
    # whenever a test's action dict doesn't already set one - scoped by
    # this fixture's own teardown, so it never leaks between tests.
    _FakePhone.default_device_id = device_id
    yield token
    _FakePhone.default_device_id = None


@pytest_asyncio.fixture
async def phone_token(relay, companion_token):
    app, _port, _db_path = relay
    # Relay Multi-Tenancy plan (011): broadcast_to_phones_for_account only
    # reaches phones sharing the originating companion's own account_id -
    # every test in this file predates multi-tenancy and assumes one
    # companion/phone pair share a single "universe", so this phone must be
    # minted into the SAME account as the companion_token fixture above
    # (auth.create_device's own account_id param, per its docstring: "pass
    # the vouching device's own account_id to inherit an existing pairing
    # lineage"), not a fresh, unrelated one of its own.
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
    """Mirrors _fake_sdk_adapter above, one level down - CodexAdapter's own
    injection point (client_factory) stands in for AsyncCodex, per
    test_codex_adapter.py's own FakeCodexClient convention."""
    clients: dict[str, FakeCodexClient] = {}

    def factory():
        client = FakeCodexClient()
        clients[len(clients)] = client
        return client

    return CodexAdapter(client_factory=factory), clients


async def _stop_daemon(daemon: CompanionDaemon, task: asyncio.Task) -> None:
    daemon.stop()
    await asyncio.wait_for(task, timeout=2)


async def _simulate_ungraceful_restart(daemon: CompanionDaemon, session_id: str) -> None:
    """A handful of resume tests simulate a companion restart by dropping a
    session's in-memory state directly, bypassing SDKAdapter.disconnect()'s
    normal (graceful, session_ended-emitting) teardown - the whole point is
    that a real restart doesn't get a chance to run that. But the dropped
    session's own reader_task/forwarder task are real asyncio.Tasks that
    don't stop just because nothing references the session dict entry
    anymore; left merely cancel()'d and never awaited, they can still be
    pending when this test's event loop closes, and asyncio reports that
    asynchronously (often during a *later*, unrelated test) as "Task was
    destroyed but it is pending!" - the root cause of this suite's
    intermittent failures before this helper existed. Cancelling *and*
    awaiting both here, before the dict entries are dropped, ensures they
    actually finish first."""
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
    """The hand-written transcript these restart-simulation tests write
    into observe_adapter.projects_dir (to give the SDK-adapter's own resume
    path something to find) also sits in the directory ObserveAdapter
    independently polls (observe_scan_interval=0.02s in tests - see
    _fast_config) - it can (harmlessly) notice the same file as a *new
    observed session* and emit its own unrelated session_started
    (mode=observe_only, no permission_mode key at all) for the same
    session_id, racing the SDK adapter's own resumed session_started
    (mode=sdk_owned). Already documented and worked around this exact way
    in test_a_set_session_permission_mode_dispatched_right_after_end_session_
    cannot_resurrect_it above - this hoists the same filtering into a
    shared helper for the other resume tests that only expect one
    session_started and would otherwise intermittently receive the
    observe_only decoy first."""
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


@pytest.mark.asyncio
async def test_connect_and_serve_reports_its_own_version_in_the_hello_payload(tmp_path):
    """Update Safety plan (U1/R1): the hello payload must report this
    companion's own version (KTD1: importlib.metadata.version, cached at
    import time as companion.daemon.COMPANION_VERSION), so the relay can
    enforce its version floor (R2). Uses a bare stub "relay" (raw
    websockets.serve, not the real FastAPI app) rather than the `relay`
    fixture - this test only needs to prove what the daemon actually sends
    on the wire; the real relay's own floor-enforcement behavior is
    covered separately in relay/tests/test_events.py."""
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


# --- _companion_version()'s fallback chain (Update Safety plan U1, KTD1) ----
#
# Code review finding (testing): the only existing coverage above compares
# the wire payload to COMPANION_VERSION, the same runtime-computed constant -
# tautological, since it would pass even if _companion_version() itself
# silently regressed. These call the function directly with each branch's
# dependency mocked out.


def test_companion_version_uses_installed_package_metadata_when_present(monkeypatch):
    import importlib.metadata

    from companion import daemon as daemon_module

    monkeypatch.setattr(importlib.metadata, "version", lambda name: "9.9.9")
    assert daemon_module._companion_version() == "9.9.9"


def test_companion_version_falls_back_to_pyproject_toml_when_package_not_installed(monkeypatch):
    """The dev/test workflow this repo actually uses (source checkout, no
    `pip install -e .`) hits exactly this branch - see the function's own
    docstring for the test breakage this fix was written to prevent."""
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
    """Belt-and-suspenders last resort: "0.0.0" is always below any relay
    version floor, so a broken lookup degrades to "rejected as too old"
    rather than crashing every connection attempt (see the function's own
    docstring)."""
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
    # Owns its own relay server lifecycle (rather than the `relay` fixture)
    # so it can stop and restart it mid-test to simulate a real drop.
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

    # Mid-session drop: the relay process goes away entirely.
    await _stop_server(server)
    await _wait_until(lambda: daemon.state != "connected")

    # Relay comes back on the same port, same db -> same device/token.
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
    """Update Safety plan (U2/R10/KTD9/AE8): a 4402 close (KTD6 - "version
    below the supported floor") must stop this companion from ever
    re-entering the connect/backoff cycle, not merely exit run()'s inner
    while loop for one iteration. Uses a bare stub "relay" (raw
    websockets.serve, mirroring test_connect_and_serve_reports_its_own_
    version_in_the_hello_payload above) that acks the hello and then closes
    with 4402 - the real relay's own floor-enforcement decision (whether to
    send 4402 at all) is covered separately in relay/tests/test_events.py;
    this test only needs to prove how the daemon reacts to receiving it.

    Asserting `not task.done()` after a few `asyncio.sleep(0)` yields (not
    just that the while loop exited) is the whole point here: a plain
    `return` from run() would also make daemon.state end up something other
    than "connecting"/"reconnecting", but would let the task finish - which
    is exactly the bug KTD9 warns a bare `return` would silently reintroduce
    via launchd/brew services' KeepAlive respawning the process into the
    same retry loop R10 exists to eliminate."""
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
        assert not task.done()  # blocked, not returned - see docstring above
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
    """Regression coverage for the branch added alongside the 4402 handling
    above: a ConnectionClosed with any *other* code (a transient relay
    restart, an ordinary 1000 close, etc.) must still fall through to the
    existing reconnect/backoff behavior, not be mistaken for a version-floor
    rejection."""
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
    """Regression test: an SDK-owned session started before a relay drop
    must keep forwarding events after the daemon reconnects - previously
    only observe-only sessions were rediscovered on reconnect, so an
    SDK-owned session's forwarder silently died with the old connection
    and was never restarted (see _watch_active_sessions)."""
    db_path = pg_url
    app = create_app(db_path)
    companion_device_id, companion_token = auth.bootstrap_companion_device(app.state.db)
    # Relay Multi-Tenancy plan (011): see phone_token fixture's own comment
    # above - this phone must share the companion's own account_id or it
    # never receives that companion's broadcasts at all.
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

        # Relay drops entirely, then comes back on the same port/db.
        await _stop_server(server)
        await _wait_until(lambda: daemon.state != "connected")
        app2 = create_app(db_path)
        server2 = await _start_server(app2, port)
        try:
            await _wait_until(lambda: daemon.state == "connected", timeout=5)

            # The SDK session survived the drop (adapter-side state is
            # untouched) - sending it a message must still reach a phone
            # reconnected to the relay's new process.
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
    """Minimal AdapterProtocol double for exercising _watch_active_sessions/
    _reclaim_forwarder's ObserveAdapter-vs-authoritative-adapter collision
    handling in isolation - no real transcript file or relay connection
    needed, just two adapter doubles whose discover_sessions() lists can be
    mutated mid-test to simulate ObserveAdapter's poll noticing a session
    before the authoritative adapter's own resume/connect() call finishes
    registering it (see _watch_active_sessions's own docstring)."""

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
    """Minimal adapter double for testing _gather_active_sessions/
    _count_active_sessions (Update Safety plan U3, R4) - unlike
    _FakeReclaimAdapter above (hardcoded is_active()=True), each session's
    active state is set individually via add_session, so a mix of
    genuinely-active and inactive sessions can be exercised in one
    adapter."""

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
async def test_count_active_sessions_counts_only_active_true_across_adapters(tmp_path):
    """R4 (Update Safety plan U3), AE3 + test scenario 4: the pre-check's
    whole point is a count of sessions an upgrade could actually disrupt -
    genuinely active ones (active: True) that this daemon runs, not
    every session this daemon has ever heard of. One inactive session
    (mirroring a restart-recovered-but-not-yet-reconnected entry -
    _gather_active_sessions's own docstring) must not be counted."""
    fake_sdk = _FakeCountAdapter()
    fake_codex = _FakeCountAdapter()
    fake_observe = _FakeCountAdapter()
    fake_sdk.add_session("sdk-1", active=True)
    fake_codex.add_session("codex-1", active=True)
    fake_observe.add_session("observe-1", active=False)
    # Runs in its own terminal: an upgrade of this daemon does not touch it, and the person cannot end it from here.
    fake_observe.add_session("observe-2", active=True)
    daemon = _count_test_daemon(tmp_path, sdk=fake_sdk, observe=fake_observe, codex=fake_codex)

    assert await daemon._count_active_sessions() == 2


@pytest.mark.asyncio
async def test_a_status_socket_start_failure_still_tears_down_observe_adapter(tmp_path, monkeypatch):
    """Code review finding (reliability, U3): status_server.start() sits
    between observe_adapter.start() and the try/finally that calls
    observe_adapter.stop() - if it raises (a permission error, or two
    daemon instances contending for the same default status_socket_path,
    exactly the scenario status_socket_path's own constructor comment
    calls out), the exception used to propagate straight out of run()
    with observe_adapter.stop() never called, leaking its bound Unix
    socket. Moved status_server.start() inside the try so a failure there
    still reaches finally. Proven here via a real ObserveAdapter (not the
    _FakeCountAdapter used elsewhere in this file) so the assertion is
    "the real hooks socket file is gone", the same observable cleanup
    ObserveAdapter.stop() itself performs - not a mock-call assertion that
    could pass without the real teardown path actually running."""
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
    """Test scenario 1/2: a client connecting to the status socket
    (companion/cli.py's `precheck`, or a raw client in this test) gets back
    one JSON line reporting the count - AE3's "reports 2 active sessions"."""
    fake_sdk = _FakeCountAdapter()
    fake_sdk.add_session("sdk-1", active=True)
    fake_sdk.add_session("sdk-2", active=True)
    status_socket_path = _short_socket_path()
    daemon = _count_test_daemon(tmp_path, sdk=fake_sdk, status_socket_path=status_socket_path)

    await daemon.status_server.start()
    try:
        reader, writer = await asyncio.open_unix_connection(status_socket_path)
        raw = await reader.readuntil(b"\n")
        writer.close()
        assert json.loads(raw.decode("utf-8")) == {"active_sessions": 2}
    finally:
        await daemon.status_server.stop()


@pytest.mark.asyncio
async def test_status_socket_reports_an_error_field_when_counting_raises(tmp_path, monkeypatch):
    """Code review finding (testing/correctness, U3): a client connecting
    while _count_active_sessions() itself raises previously got back
    `{"active_sessions": null}` - indistinguishable from a daemon that
    can't be reached at all, since precheck's own OSError-catch produces
    the same null. The response now carries an `error` field in that case
    so precheck (below) can tell "daemon is up but failed internally"
    apart from "daemon is unreachable"."""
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
    """code-review finding (P1): _forwarding_adapter/_watch_active_sessions/
    _reclaim_forwarder implement a nontrivial race-condition fix with zero
    prior test coverage. ObserveAdapter's poll can notice a session_id (it
    scans the same on-disk transcript directory an SDK-owned session's own
    transcript lives in) before that session's own resume/connect() call
    finishes registering it with sdk_adapter - without the reclaim,
    ObserveAdapter's forwarder would permanently win that session_id's
    slot (the "already forwarding" guard in _spawn_forwarder never
    re-checks who actually owns it), and the SDK-owned session's own
    events would never be forwarded at all, not even after the resume
    completes."""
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

    # ObserveAdapter is first to discover it - a genuine tick of
    # _watch_active_sessions spawns its forwarder here, the wrong adapter
    # winning the race this test exists to cover.
    fake_observe.session_ids.append(session_id)

    watcher = asyncio.create_task(daemon._watch_active_sessions(ws))
    try:
        await _wait_until(lambda: daemon._forwarding_adapter.get(session_id) is fake_observe)
        assert fake_observe.subscribed_session_ids == [session_id]

        # The authoritative adapter's own resume/connect completes -
        # sdk_adapter now discovers the same session_id too.
        fake_sdk.session_ids.append(session_id)

        # The reclaim: the wrongly-held ObserveAdapter forwarder is
        # cancelled and replaced by one bound to sdk_adapter instead.
        await _wait_until(lambda: daemon._forwarding_adapter.get(session_id) is fake_sdk)
        await _wait_until(lambda: session_id in fake_observe.cancelled_session_ids)
        assert fake_sdk.subscribed_session_ids == [session_id]
        # Not re-forwarded a second time once already reclaimed.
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
    """A second real WebSocket connection to /ws/phone, standing in for
    the mobile client - actions are sent phone-shaped
    (`{"token", "type": "action", "action": {...}}`), and forwarded
    companion events arrive the same way U7's dashboard will receive them.
    """

    # Set/cleared by the companion_token fixture for the duration of each
    # test - see that fixture's own comment for why this exists.
    default_device_id: "str | None" = None

    def __init__(self, ws, token: str):
        self._ws = ws
        self._token = token

    @classmethod
    async def connect(cls, port: int, token: str) -> "_FakePhone":
        ws = await websockets.connect(f"ws://127.0.0.1:{port}/ws/phone")
        # Update Safety plan (U1/R2): the relay now hard-blocks a connect
        # with no "version" field (treated as below floor) - a
        # floor-satisfying version keeps this stand-in phone connecting
        # normally rather than every test using it tripping the new
        # rejection.
        await ws.send(json.dumps({"token": token, "version": MIN_SUPPORTED_PHONE_VERSION}))
        reply = json.loads(await ws.recv())
        assert reply["type"] == "ack"
        return cls(ws, token)

    async def send_action(self, action: dict) -> None:
        if "device_id" not in action and _FakePhone.default_device_id is not None:
            action = {**action, "device_id": _FakePhone.default_device_id}
        await self._ws.send(json.dumps({"token": self._token, "type": "action", "action": action}))

    async def next_event(self, timeout: float = 2.0) -> dict:
        """Read messages until an `event` arrives, skipping `ack`s for the
        action this phone itself just sent."""

        async def _read():
            while True:
                message = json.loads(await self._ws.recv())
                if message.get("type") == "event":
                    return message["event"]

        return await asyncio.wait_for(_read(), timeout=timeout)

    async def close(self) -> None:
        await self._ws.close()


async def _set_token_on_the_computer(daemon, which: str, token: str) -> None:
    """What `afk-agents token set claude|codex` does at the computer's own terminal - the only way a
    personal token gets in (one sent from the phone is refused, see the refusal tests below). Done here directly
    on the running daemon's config, then saved, so the settings handlers see it."""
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
    await _wait_until(lambda: daemon.state == "connected")
    yield daemon, port, fake_clients
    await _stop_daemon(daemon, task)


@pytest_asyncio.fixture
async def running_daemon_with_codex(relay, companion_token, tmp_path):
    """Multi-Agent Adapter plan (009), U1: same shape as running_daemon
    above, plus a fake-backed CodexAdapter so agent-routing tests can
    assert against both adapters without either spawning a real `claude`
    subprocess or a real Codex client/network call."""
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
    await _wait_until(lambda: daemon.state == "connected")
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
    """The phone's chosen permission mode reaches ClaudeAgentOptions
    directly, mirroring how `model` threads through: native SDK behavior
    alone governs tool-call approval."""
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
    """Bug fix (user report): lets the requesting phone recognize its own
    freshly-created session on session_started without comparing cwd
    strings - cwd comparison broke whenever sdk_adapter.py's realpath
    resolution produced a different string than the raw path requested
    (e.g. a symlinked project folder)."""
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
    """Merge (main): the client_request_id bug fix (2aba83b) applies equally
    to Codex-started sessions - mobile's reduceEvent() matches ANY
    session_started event by client_request_id regardless of agent, so a
    Codex session must echo it back just like an SDK-owned one does above."""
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
    """R7: a start_session action that doesn't choose a mode (every
    session before this feature existed, or any client that hasn't
    adopted the picker) leaves ClaudeAgentOptions.permission_mode as None
    - the SDK's own default governs, not a residual app-side policy
    underneath it."""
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


# --- Multi-Agent Adapter plan (009), U1: start_session's `agent` routing --


@pytest.mark.asyncio
async def test_start_session_action_with_agent_codex_routes_to_the_codex_adapter(
    running_daemon_with_codex, phone_token
):
    """R1/R2: an explicit agent: "codex" must reach codex_adapter.connect,
    never sdk_adapter.connect - and the resulting session must be
    discoverable via _adapter_for (the same registry lookup every other
    action - send_message, interrupt, etc. - depends on to find its
    owning adapter)."""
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
    """Codex Model & Sandbox Config plan (001), U2 (R6): sandbox threads
    through start_session's Codex branch into CodexAdapter.connect exactly
    like model already does above, reaching thread_start() as the resolved
    Sandbox enum member (U1), not the raw wire string - a regression back to
    forwarding the wire string unconverted, or to dropping it entirely,
    would fail this assertion."""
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
    """R2 regression: today's default behavior (agent omitted, or sent
    explicitly as "claude_code") must still route to sdk_adapter exactly as
    it did before this field existed, and must never touch codex_adapter at
    all."""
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
    """R3/AE2: a Codex-owned session must forward events through the same
    _spawn_forwarder path an SDK-owned one already uses - proven here with
    a real openai_codex notification/item shape (mirroring
    test_codex_adapter.py's own tool_call coverage), not just a
    connect()-level assertion."""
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
    """U1 (connection-resilience plan): the phone sees permission_resolved
    over the wire too, not just internally on the adapter - it must
    survive the full daemon -> _send_event -> relay -> phone path."""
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
    """R5: an explicitly-ended session must not be silently resurrected by
    a later resume attempt - see the ended-session resume test below for
    the other half of this."""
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


@pytest.mark.asyncio
async def test_a_message_to_a_session_the_person_ended_is_answered_as_unavailable(running_daemon, phone_token):
    daemon, port, fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "start_session", "cwd": "/tmp/some-repo"})
        session_id = (await phone.next_event())["session_id"]
        fake_clients[0].push(_STOP)  # the CLI finished by itself; the adapter still lists the session
        assert (await phone.next_event())["type"] == "session_ended"
        await _wait_until(
            lambda: session_registry.get_session(session_id, daemon.session_registry_path).status == "ended", timeout=5.0
        )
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
    """session_registry.py's saved record (written by start_session) is
    what lets a restart-triggered resume come back with the same
    permission_mode/model the phone had actually chosen, instead of
    always falling back to the SDK's own default."""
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

        # Simulate a companion restart: sdk_adapter's in-memory state is
        # wiped (the FakeSDKClient never wrote a real transcript, so one is
        # written here by hand), but the saved settings survive on disk.
        project_dir = daemon.observe_adapter.projects_dir / "my-repo"
        project_dir.mkdir(parents=True, exist_ok=True)
        (project_dir / f"{session_id}.jsonl").write_text(
            json.dumps({"type": "user", "cwd": real_cwd, "message": {"role": "user", "content": "hi"}}) + "\n"
        )
        # A real restart starts self._forwarding empty too (it's a fresh
        # CompanionDaemon instance) - without also clearing this stale
        # entry, _spawn_forwarder's "already forwarding" guard would skip
        # wiring up the resumed session, and the events below would queue
        # forever with nothing reading them. _simulate_ungraceful_restart
        # drops both the sdk_adapter session and the forwarder task.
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


@pytest.mark.asyncio
async def test_resuming_a_session_with_no_saved_permission_mode_reconnects_with_the_sdk_default(
    running_daemon, phone_token
):
    """R7/AE3: a session started before this feature shipped (or simply
    started with no mode chosen) has no permission_mode saved at all -
    resuming it must not error, and must not retroactively assign it a
    mode; it reconnects exactly like any other None (SDK default)."""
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
    """R5: ending a session doesn't delete its CLI transcript, so a stale
    phone-side reference to an already-ended session must not resume it
    just because the transcript still exists on disk - _try_resume_sdk_session
    checks the registry's status before ever attempting sdk_adapter.connect."""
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

        # The transcript still exists on disk (ending a session doesn't
        # delete it) and the daemon has no in-memory adapter for it anymore
        # (disconnect() already popped it) - exactly the state a stale
        # phone-side reference to an ended session would find.
        # Otherwise the observer can pick up the transcript below and own the session as observed before the
        # send_message arrives, which answers it instead of the resume check this test is about.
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
    """code-review finding (adversarial, P0): _receive_loop dispatches every
    inbound action as its own unordered asyncio.create_task, so a second
    action for the same session_id sent immediately after end_session -
    without waiting for the resulting session_ended event - used to be able
    to race SDKAdapter.disconnect()'s synchronous pop-from-_sessions
    against the registry's *reactive* 'ended' write (which only happened
    later, once _forward_events observed the session_ended event). The
    fix makes the end_session dispatch mark the registry 'ended'
    synchronously, before disconnect() ever runs - closing that window
    entirely, not just narrowing it. Both actions are sent back-to-back
    here, deliberately not synchronized, to exercise exactly that race."""
    daemon, port, _fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "start_session", "cwd": "/tmp/some-repo"})
        started = await phone.next_event()
        session_id = started["session_id"]
        real_cwd = daemon.sdk_adapter.get_cwd(session_id)

        # A transcript must exist for a resurrection to even be possible -
        # _try_resume_sdk_session bails out before the status check if it
        # can't find one at all.
        project_dir = daemon.observe_adapter.projects_dir / "my-repo"
        project_dir.mkdir(parents=True, exist_ok=True)
        (project_dir / f"{session_id}.jsonl").write_text(
            json.dumps({"type": "user", "cwd": real_cwd, "message": {"role": "user", "content": "hi"}}) + "\n"
        )

        # Deliberately not synchronized - both actions are in flight before
        # either is awaited to completion.
        await phone.send_action({"kind": "end_session", "session_id": session_id})
        await phone.send_action({"kind": "send_message", "session_id": session_id, "text": "still there?"})

        # Collect events for a bounded window rather than an exact count -
        # the hand-written transcript above also sits in the directory
        # observe_adapter independently scans, so it can (harmlessly)
        # notice it as a *new observed session* and emit its own unrelated
        # session_started (mode=observe_only) in this same window. That's a
        # side effect of this test's own setup, not a resurrection - the
        # actual signal under test is a *resumed SDK-owned* session_started
        # for this session_id, which would mean send_message won the race.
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
    """The mode is applied live through the session's client, with no reconnect. It is also saved to the
    registry, but only so a resume after a companion restart keeps it; the save is not what applies it."""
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
        assert fake_clients[0].disconnected is False  # applied live, no reconnect

        # The change is confirmed to the phone before it is saved, so wait for the save.
        await _wait_until(
            lambda: session_registry.get_session(session_id, daemon.session_registry_path).permission_mode == "plan",
            timeout=5.0,
        )
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_set_session_model_action_applies_live_and_persists_for_a_later_resume(
    running_daemon, phone_token
):
    """The model counterpart of the permission-mode test above: applied live, saved for a later resume."""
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
        assert fake_clients[0].disconnected is False  # applied live, no reconnect

        # The change is confirmed to the phone before it is saved, so wait for the save.
        await _wait_until(
            lambda: session_registry.get_session(session_id, daemon.session_registry_path).model == "claude-opus-5",
            timeout=5.0,
        )
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_set_session_model_dispatched_against_a_codex_owned_session_reaches_codex_adapter(
    running_daemon_with_codex, phone_token
):
    """Codex Model & Sandbox Config plan (001), U2 (KTD5): set_session_model
    is widened to branch by adapter rather than gaining a Codex-specific
    action name - a Codex-owned session's dispatch reaches
    CodexAdapter.set_session_model directly (no await - it's local state,
    no SDK round-trip - and no session_registry persistence, since a Codex
    session never gets a registry row in the first place), not
    SDKAdapter.set_session_model."""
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
        # Never touched sdk_adapter, and nothing was persisted into
        # session_registry - that registry only ever holds SDK-owned rows.
        assert not fake_sdk_clients
        assert session_registry.get_session(session_id, daemon.session_registry_path) is None
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_set_session_sandbox_dispatched_against_a_codex_owned_session_reaches_codex_adapter(
    running_daemon_with_codex, phone_token
):
    """Codex Model & Sandbox Config plan (001), U2 (R7/KTD5): new
    set_session_sandbox action, guarded to CodexAdapter only - reaches
    CodexAdapter.set_session_sandbox and applies live with no reconnect,
    mirroring set_session_model's own live-apply shape directly above."""
    from openai_codex import Sandbox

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

        assert daemon.codex_adapter._sessions[session_id].sandbox is Sandbox.full_access
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_set_session_sandbox_is_a_noop_for_a_claude_owned_session(running_daemon, phone_token):
    """Codex Model & Sandbox Config plan (001), U2 (R6/KTD5): unlike
    set_session_model (widened above to a shared branch covering both
    adapters), set_session_sandbox is guarded to `adapter is
    self.codex_adapter` only, since Claude has no sandbox concept -
    dispatching it against an SDK-owned (Claude) session must be a clean
    no-op, matching the existing observe-only-session no-op convention for
    set_session_permission_mode/set_session_model."""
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
    """Bug fix (user report): a background subagent dispatched via the
    "Task" tool keeps running after the dispatching turn's own
    waiting_for_input fires - stop_task lets the phone actually cancel it,
    unlike interrupt (which only cancels the current live turn). No
    confirmation event fires directly from the action itself (unlike
    set_session_permission_mode/set_session_model above) - per
    ClaudeSDKClient.stop_task()'s own docstring, a task_notification
    message follows asynchronously once the CLI subprocess actually stops
    it, which SDKAdapter._handle_message turns into a task_update event
    through the normal read loop, exercised here end to end."""
    daemon, port, fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "start_session", "cwd": "/tmp/some-repo"})
        started = await phone.next_event()
        session_id = started["session_id"]

        await phone.send_action({"kind": "stop_task", "session_id": session_id, "task_id": "task-1"})
        # No confirmation event fires from the action dispatch itself -
        # give the (unordered) dispatch task a moment to actually run
        # before asserting on the fake client's own recorded state.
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
    """SDK-owned only, same guard as set_session_permission_mode/
    set_session_model above - ObserveAdapter has no client of ours to send
    this control request to."""
    daemon, port, _fake_clients = running_daemon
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
        # No crash, no event, no AttributeError propagating - just a clean
        # no-op, same convention as test_set_session_auto_approve_is_a_noop_
        # for_an_sdk_owned_session above.
        await asyncio.sleep(0.05)
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_a_read_only_action_for_an_observed_session_with_a_real_transcript_does_not_trigger_an_sdk_resume(
    running_daemon, phone_token
):
    """code-review finding (P1): every existing observe-session test above
    creates its transcript via `.touch()` (empty file), which makes
    history.find_transcript_cwd return None and short-circuits
    _try_resume_sdk_session before it ever reaches sdk_adapter.connect -
    none of them actually exercised the realistic case of a genuinely
    observe-only session whose transcript has real content (an actual `cwd`
    field, exactly like every real Claude Code transcript has). Before the
    fix, _handle_action's dispatch preamble tried
    `_adapter_for(session_id, include_observed=False)` first for every
    action kind, which excludes observe_adapter - for a session_id with no
    session_registry row (never started via this companion) and a real
    transcript, that fell through to _try_resume_sdk_session, which found a
    resolvable cwd and unconditionally called self.sdk_adapter.connect(...),
    converting a passive observed session into an SDK-owned one as a side
    effect of a read-only action. The fix restricts that fast path to
    send_message/respond_to_permission only - git_status (a read-only
    action) must resolve via the normal include_observed=True lookup and
    reach observe_adapter directly, with zero SDK client ever created."""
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
        # A live transcript can also produce extra session_started/no-op
        # observe-poll events before the git_status result arrives (unlike
        # the empty-transcript tests above) - drain until it shows up
        # rather than assuming it's the very next event.
        seen = []
        try:
            while not any(e["type"] == "git_status" for e in seen):
                seen.append(await phone.next_event(timeout=3.0))
        except asyncio.TimeoutError:
            pass
        assert any(e["type"] == "git_status" for e in seen)
        # The whole point: no SDK resume attempt happened for this
        # genuinely observe-only session just because a real transcript
        # (rather than an empty .touch()'d one) let find_transcript_cwd
        # resolve a cwd.
        assert fake_clients == {}
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_set_session_auto_approve_is_a_noop_for_an_sdk_owned_session(running_daemon, phone_token):
    """code-review finding: SDKAdapter no longer defines
    set_session_auto_approve at all (replaced by set_session_permission_mode/
    set_session_model above) - only ObserveAdapter still has it, for its own
    separate, untouched mechanism (R11). Dispatching the legacy action
    against an SDK-owned session must be a clean no-op (no confirmation
    event, no crash) rather than an AttributeError caught by the generic
    per-action exception logger - the connection must stay healthy for a
    subsequent action afterward."""
    daemon, port, fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "start_session", "cwd": "/tmp/some-repo"})
        started = await phone.next_event()
        session_id = started["session_id"]

        await phone.send_action(
            {"kind": "set_session_auto_approve", "session_id": session_id, "auto_approve": True}
        )

        # No confirmation event for the no-op dispatch - prove the
        # connection is still healthy by sending a real action afterward
        # and getting its own confirmation.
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
    """R8: ObserveAdapter has no `client` of ours to send a live control
    request to at all (permission_mode/model are native-SDK concepts,
    unlike the shared-name set_session_auto_approve action which both
    adapters happen to implement) - the dispatch branches for both new
    actions guard on `adapter is self.sdk_adapter`, so an observed
    session's dispatch must be a clean no-op rather than an
    AttributeError caught by the generic per-action exception logger."""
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

        # No confirmation for either - and no registry row at all, since
        # session_registry is an SDK-owned-session concept an observed
        # session was never written into in the first place.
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
    """Mirrors test_a_second_action_dispatched_right_after_end_session_cannot_resurrect_it
    above for the new live-control-request actions (U3): a
    concurrently-dispatched end_session must not let
    set_session_permission_mode's own persistence side effect flip an
    already-ended registry row back to 'active'.

    Which side actually wins this race is not deterministic (and not the
    thing under test here) - SDKAdapter.set_session_permission_mode's own
    CLIConnectionError catch (test_sdk_adapter.py's own dedicated race
    test covers that directly) only guards the case where end_session's
    disconnect() reaches the client first; it can't do anything about
    set_session_permission_mode's own `session_id in _sessions` lookup
    winning ahead of end_session's pop, in which case the live change
    itself genuinely succeeds (a session that's about to end anyway
    briefly changing mode first is harmless on its own). What must hold
    regardless of which side wins is the one thing actually asserted
    below: _persist_sdk_session_registry's own status=='ended' guard
    (code-review finding, added alongside this test) stops that
    successful change's persistence write - upsert_session sets
    status='active' unconditionally by design, for the ordinary resume
    path - from undoing end_session's own synchronous 'ended' write.
    Both actions are sent back-to-back here, deliberately not
    synchronized, to exercise whichever interleaving actually occurs."""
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
    """Model's counterpart to the permission-mode race test directly
    above - see that test's docstring for the full race explanation,
    including why only the final registry status (not which side won the
    live-apply race) is asserted."""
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
    """End-to-end regression test for the bug this plan exists to fix: a
    freshly-started (never-before-resumed) session's digest must succeed
    after a restart, using the registry (not the old JSON file) for its
    settings and the transcript filed under this session's own id (U1)."""
    from companion import digest as digest_module

    daemon, port, _fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "start_session", "cwd": "/tmp/some-repo"})
        started = await phone.next_event()
        session_id = started["session_id"]
        real_cwd = daemon.sdk_adapter.get_cwd(session_id)

        # Simulate a restart, then write the transcript exactly where U1's
        # fix makes the real CLI file it: under this session's own id.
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
            # The resume's own session_started (forwarding restarts via
            # _watch_active_sessions's own poll, a background task
            # independent of this dispatch) can land before or after the
            # digest event, and can itself arrive as more than one event -
            # same pre-existing timing race documented on
            # test_resuming_a_stale_session_restores_its_previously_saved_settings.
            # Not this plan's regression to fix; tolerate any number of
            # leading non-digest events rather than assuming at most one.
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
    """Regression test: sdk_adapter's in-memory _sessions is wiped by every
    companion restart, but the phone doesn't know that - it can still send
    an action for a session_id from before the restart. Rather than
    silently dropping it, the daemon should reconnect via the SDK's own
    resume support (using the transcript's own recorded cwd) and then
    deliver the action against the now-live session."""
    daemon, port, fake_clients = running_daemon
    projects_dir = daemon.observe_adapter.projects_dir
    project_dir = projects_dir / "my-repo"
    project_dir.mkdir(parents=True, exist_ok=True)
    (project_dir / "old-session-1.jsonl").write_text(
        json.dumps({"type": "user", "cwd": "/tmp/some-repo", "message": {"role": "user", "content": "hi"}}) + "\n"
    )

    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action(
            {"kind": "send_message", "session_id": "old-session-1", "text": "still there?"}
        )

        # connect()'s own session_started fires first (the reconnect), then
        # the original action actually goes through. _next_sdk_session_started
        # also filters out observe_adapter's own unrelated session_started
        # for the same file (see that helper's own docstring).
        await _next_sdk_session_started(phone, "old-session-1")

        message_event = await phone.next_event()
        assert message_event["type"] == "user_message"
        assert message_event["data"]["text"] == "still there?"
        assert message_event["session_id"] == "old-session-1"

        assert fake_clients[0].options.resume == "old-session-1"
        # os.path.realpath'd by connect() itself (macOS resolves /tmp ->
        # /private/tmp) - same regression this whole resolution exists to
        # avoid, see sdk_adapter.py's connect() comment.
        assert fake_clients[0].options.cwd == os.path.realpath("/tmp/some-repo")
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_send_message_for_a_session_id_with_no_matching_transcript_still_warns_and_drops(
    running_daemon, phone_token
):
    """No transcript anywhere means this was never a real session on this
    machine - resume must not be attempted, and the underlying action
    (send_message here) is dropped the same way it always was (logged, no
    crash). fix(review): the phone now gets an explicit session_unavailable
    event instead of pure silence - discovered via real-device testing
    that silence left a real user stuck with no signal at all."""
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
    """Unlike send_message, compact must not surface as a fake chat
    bubble - it goes straight into the session's outbound queue."""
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
    """U10 (R16): the git_status action's result rides the session's own
    event stream (emit_custom), computed against the session's real cwd -
    companion/git_status.py's own tests cover the git plumbing itself."""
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
    """Quick-Edit Changed Files plan, U1: the get_file_content action's
    result rides the session's own event stream, same shape as
    git_status/git_diff above - companion/git_status.py's own tests cover
    the validation/read logic itself."""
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
    """Covers KTD10: diverges from _handle_git_diff's own silent-log-and-
    drop precedent for a missing path."""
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
    """Quick-Edit Changed Files plan, U2: covers AE1 at the full dispatch
    level - companion/git_status.py's own tests cover the conflict/
    rejection logic itself."""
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
    """Covers KTD10, same convention as get_file_content's own missing-path
    test above."""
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
    """code-review finding (P1): write_session_file's own read-compare-write
    conflict check (git_status.py) is race-safe only *within* one call -
    nothing serialized two concurrently-dispatched saves for the same
    (session_id, path) before this fix, so both could pass their own check
    against the same stale content and one would silently overwrite the
    other. Directly asserts the daemon's per-(session_id, path) lock
    enforces mutual exclusion: an artificial delay is injected into
    git_status.write_session_file itself so two concurrent dispatches
    would provably overlap in real wall-clock time without the lock, then
    this checks no more than one call is ever inside it at once - and that
    the second, now genuinely serialized after the first, correctly sees
    the first's already-written content as a conflict rather than
    clobbering it."""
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
            time.sleep(0.1)  # widen the window a real race would need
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

    # The lock's whole point: never two calls inside write_session_file for
    # the same path at once, even though both dispatches were in flight
    # concurrently and each sleeps long enough to overlap without it.
    assert max_active == 1

    results = [event1["data"]["ok"], event2["data"]["ok"]]
    assert sorted(results) == [False, True]  # exactly one succeeded
    failed_event = event1 if event1["data"]["ok"] is False else event2
    assert failed_event["data"]["reason"] == "conflict"

    # The file itself ended up with exactly one writer's content, never a
    # mix of both and never silently reverted.
    assert (repo / "README.md").read_text() in ("from_a\n", "from_b\n")


@pytest.mark.asyncio
async def test_git_status_with_no_known_cwd_reports_not_a_repo_rather_than_crashing(
    running_daemon, phone_token
):
    daemon, port, _fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        # start_session with no cwd at all - SDKAdapter.get_cwd returns None.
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
    """U2 (AFK Digest plan): mirrors git_status's own no-cwd early-return -
    no cwd means no transcript to read, so this reports unavailable
    immediately rather than calling history.read_session_history or
    digest.generate_digest at all."""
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
    """fix(review): discovered via real-device testing - digest generation's
    one-shot CLI subprocess previously carried no env override at all, so a
    personal-account companion's CLAUDE_CODE_OAUTH_TOKEN never reached it -
    "Catch me up" failed with an auth error even though a real session's
    own connect() (which does pass _effective_cli_env()) worked fine with
    the same account."""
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
    """Covers AE1: a resolvable cwd + a successful digest.generate_digest
    call reports available=True with the generated text."""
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
    """Covers AE2: digest.generate_digest's own fail-closed None (no
    ANTHROPIC_API_KEY, timeout, or any other failure) surfaces as
    available=False, never an exception out of the action dispatch."""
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


# --- Cross-Session Digest plan (010), U1: compose_digest action --------


@pytest.mark.asyncio
async def test_compose_digest_action_responds_on_the_cross_session_digest_sentinel(running_daemon, phone_token):
    """Covers the plan's own sentinel-session_id convention - not scoped
    to a real session_id, so this rides a raw event the same way
    get_account_settings does, not an adapter's emit_custom."""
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
    """A malformed/absent session_summaries must not crash the dispatch -
    treated as an empty list of active sessions, same fail-soft posture
    as every other action handler in this file."""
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
    # Same tmp_path the running_daemon fixture used to build daemon.recents_path.
    recents_path = str(tmp_path / "recent_projects.json")

    daemon, port, _fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "start_session", "cwd": "/tmp/some-repo"})
        await phone.next_event()  # session_started

        await _wait_until(lambda: os.path.exists(recents_path))
        with open(recents_path) as f:
            # realpath-resolved (see sdk_adapter.py's connect()) - macOS's
            # /tmp is itself a symlink to /private/tmp, which is exactly
            # the class of mismatch this resolution exists to avoid (see
            # history.py's list_project_sessions).
            assert json.load(f) == [os.path.realpath("/tmp/some-repo")]
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_a_session_that_ended_while_it_was_starting_is_not_noted_as_running(running_daemon):
    daemon, _port, _fake_clients = running_daemon
    await daemon._record_started_session("ended-already", daemon.sdk_adapter, "/tmp/some-repo", None, None)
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
        # And the session can still be resumed after a restart. That is noted beside the events the phone gets.
        await _wait_until(
            lambda: session_registry.get_session(started["session_id"], daemon.session_registry_path) is not None
        )
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_list_active_sessions_action_returns_a_snapshot_of_both_adapters(running_daemon, phone_token):
    """Regression test: SessionListScreen.tsx has no other way to learn
    what's already running once its own component instance has been
    unmounted and remounted (it only ever finds out about a session by
    witnessing its session_started event live) - this snapshot is what
    lets it repopulate on mount instead of showing nothing."""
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
        # Cross-Session Digest plan (010): the one field that snapshot path
        # was missing (unlike the live session_started event, which already
        # carries it per Multi-Agent Adapter plan KTD4) - needed so the
        # phone's own cross-session orchestration can label each collected
        # session by agent, per R2.
        assert by_id[sdk_session_id]["agent"] == "claude_code"
        assert by_id["observed-session-1"]["mode"] == "observe_only"
        assert by_id["observed-session-1"]["active"] is True
        assert by_id["observed-session-1"]["agent"] == "claude_code"
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_list_active_sessions_includes_a_live_codex_session(running_daemon_with_codex, phone_token):
    """Code-review finding: this snapshot previously only knew about
    sdk_adapter/observe_adapter (from before codex_adapter was wired into
    the live registry) - a live Codex session was entirely absent from
    it, disappearing from the phone's list on any remount that lost
    live-witnessed state (nav away/back, app background/kill + reopen),
    even though the daemon was still actively forwarding its events."""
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
    """Code-review finding: the observe_adapter half of this snapshot used
    to hardcode "agent": "claude_code" unconditionally, which was correct
    only back when Claude Code was the only agent ObserveAdapter could
    ever discover. An observed session can genuinely be Codex now."""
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
async def test_starting_a_codex_session_never_creates_a_session_registry_row(
    running_daemon_with_codex, phone_token
):
    """Code-review finding: a session_registry row only exists to support
    _try_resume_sdk_session after a restart, which resolves cwd via
    observe_adapter.projects_dir (~/.claude/projects) - a Codex
    session_id can never match there, so a Codex row could never actually
    be resumed. Writing one anyway would leave it permanently 'active'
    forever, since the end-marking gates are (correctly) sdk_adapter-only
    - simplest fix is to never create the row for codex_adapter sessions
    in the first place."""
    daemon, port, _fake_sdk_clients, _fake_codex_clients = running_daemon_with_codex
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "start_session", "cwd": "/tmp/some-repo", "agent": "codex"})
        started = await phone.next_event()
        codex_session_id = started["session_id"]

        assert session_registry.get_session(codex_session_id, daemon.session_registry_path) is None
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_list_active_sessions_includes_a_registry_known_session_not_yet_reconnected(
    running_daemon, phone_token
):
    """R4/KTD3: a session known from before a restart must still show up
    in the list (visible), even though "stay lazy" means it hasn't been
    reconnected to a live CLI process yet (not active) - proactive
    visibility without proactive reconnection."""
    daemon, port, _fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "start_session", "cwd": "/tmp/some-repo"})
        started = await phone.next_event()
        session_id = started["session_id"]

        # Simulate a restart: in-memory state gone, registry row survives.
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
async def test_list_active_sessions_excludes_an_ended_registry_row(running_daemon, phone_token):
    daemon, port, _fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "start_session", "cwd": "/tmp/some-repo"})
        started = await phone.next_event()
        session_id = started["session_id"]

        await phone.send_action({"kind": "end_session", "session_id": session_id})
        await phone.next_event()  # session_ended

        await phone.send_action({"kind": "list_active_sessions"})
        event = await phone.next_event()

        assert session_id not in {s["session_id"] for s in event["data"]["sessions"]}
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_list_active_sessions_omits_a_session_ended_via_end_session(
    running_daemon, phone_token
):
    """U5: end_session -> SDKAdapter.disconnect() removes the session from
    _sessions entirely (unlike interrupt(), which now leaves it in place
    and still active - see the sibling test below) - it must not reappear
    in a later snapshot at all, active or not."""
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
    """U5: Cancel (interrupt) is turn-only - the session stays open and
    usable, so it must still read as active afterward."""
    daemon, port, fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "start_session", "cwd": "/tmp/some-repo"})
        started = await phone.next_event()
        session_id = started["session_id"]

        await phone.send_action({"kind": "interrupt", "session_id": session_id})
        # _handle_action runs as its own unordered asyncio.create_task (see
        # its own comment) - wait for the fake client to actually observe
        # the interrupt before trusting the snapshot below reflects it.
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
    """R: 'give an ability to choose what clients to use' - the choice
    must survive a daemon restart, not just apply in memory."""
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


@pytest.mark.asyncio
async def test_set_observe_entrypoints_action_rejects_a_bare_string_instead_of_a_list(
    running_daemon, phone_token
):
    """code-review finding (P2): a bare string instead of a list must be
    rejected outright, not passed to frozenset() - frozenset() happily
    iterates a str's individual characters instead of raising, which would
    silently corrupt the configured entrypoint set (e.g. "claude-desktop"
    becoming the single-character set {'c','l','a',...}) rather than
    failing loudly."""
    daemon, port, _fake_clients = running_daemon
    original = daemon.observe_adapter.get_required_entrypoints()
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "set_observe_entrypoints", "entrypoints": "claude-desktop"})

        event = await phone.next_event()
        assert event["type"] == "observe_settings"
        # Unchanged - the malformed payload never reached frozenset().
        assert daemon.observe_adapter.get_required_entrypoints() == original
        assert set(event["data"]["selected_entrypoints"]) == original
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_get_auto_approve_settings_action_reports_the_current_global_policy(running_daemon, phone_token):
    daemon, port, _fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "get_auto_approve_settings"})

        event = await phone.next_event()
        assert event["type"] == "auto_approve_settings"
        assert event["data"] == {"auto_approve": False}
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_set_auto_approve_settings_action_applies_globally_and_persists_to_config(
    running_daemon, phone_token
):
    """This is a global switch, not per-session - it must apply to
    ObserveAdapter (terminal-started sessions) immediately, and survive a
    daemon restart, not just apply in memory for this connection."""
    daemon, port, _fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "set_auto_approve_settings", "auto_approve": True})

        event = await phone.next_event()
        assert event["type"] == "auto_approve_settings"
        assert event["data"]["auto_approve"] is True
        assert daemon.observe_adapter.get_auto_approve() is True

        persisted = load_config(daemon.config_path)
        assert persisted.observe_auto_approve is True
    finally:
        await phone.close()


# --- U4: per-Mac CLI binary/profile setting -------------------------------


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
    # sys.executable (the running Python interpreter) is a real, absolute,
    # executable path on any machine these tests run on - _is_valid_remote_cli_path
    # (companion/daemon.py) now requires that of a phone-supplied cli_path,
    # so a fixed made-up path like "/usr/local/bin/claude-custom" would be
    # rejected here rather than exercising the persist-and-reflect-back path
    # this test is actually about (see the rejection tests below for that).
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

        # A subsequent get_cli_settings reflects the persisted values too,
        # not just the immediate confirmation reply above.
        await phone.send_action({"kind": "get_cli_settings"})
        confirm = await phone.next_event()
        assert confirm["data"]["cli_path"] == real_cli_path
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_set_cli_settings_with_a_blank_path_puts_the_default_back(running_daemon, phone_token):
    # The phone's own hint says "leave blank to use the default"; without this a path, once set,
    # could never be cleared from the phone.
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
    """A phone action is a code-execution-adjacent primitive once accepted
    (cli_path feeds straight into the subprocess spawned for every later
    session) - a path with nothing on disk at it is rejected outright
    rather than persisted and left to fail confusingly at the next
    start_session."""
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
    """code-review finding (P2): cli_env had no shape check before
    `dict(cli_env)`, which raises ValueError uncaught for a list (or other
    non-dict-shaped) payload - dropping the whole action with no
    confirm-back event at all, unlike every other rejection path in this
    method. A malformed cli_env must be rejected the same
    reject-but-still-confirm-back way an invalid cli_path already is."""
    daemon, port, _fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "set_cli_settings", "cli_env": ["not", "a", "dict"]})

        confirm = await phone.next_event()
        assert confirm["type"] == "cli_settings"  # confirm-back still fires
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
            await asyncio.sleep(0.2)  # let the dispatch task's exception logger run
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


# --- U2: account-settings actions and custom-token setup ---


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
    """Design fix (user report): a cleared token can't be left as the
    active identity - the next session would silently fall back to
    whatever the CLI's own ambient auth resolves to, with nothing on this
    screen ever telling the user their chosen identity stopped applying."""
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


# --- Codex Agent Integration plan (002), U2: Codex account settings -------


@pytest.mark.asyncio
async def test_get_account_settings_action_reports_codex_defaults_too(running_daemon, phone_token):
    """R8: the same account_settings event now also carries Codex's own,
    independent fields, alongside Claude's own (still present, unchanged)."""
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
    """R10: clearing Codex's key must never affect Claude's own
    personal_oauth_token/active_account, even when Claude's own personal
    identity is active at the time."""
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
    """Test scenario 1: mirrors
    test_set_active_account_rejects_personal_before_any_token_is_configured
    exactly, one level over."""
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
    """Test scenario 2 (AE4/R10), half A: configuring and switching Codex's
    account must never write to Claude's own active_account/
    personal_oauth_token fields."""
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
    """Test scenario 2 (AE4/R10), half B: the reverse direction - Claude's
    own existing account-switch actions must never write to Codex's
    codex_active_account/codex_personal_api_key fields."""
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
    """PKTD3: when codex_active_account is "personal", start_session's
    codex_adapter.connect call must pass the configured
    codex_personal_api_key through."""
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
    """PKTD3: the default "vscode" mode must reach codex_adapter.connect
    with no api_key at all - today's implicit-default behavior, unchanged."""
    daemon, port, _fake_sdk_clients, fake_codex_clients = running_daemon_with_codex

    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "start_session", "cwd": "/tmp/some-repo", "agent": "codex"})
        await phone.next_event()  # session_started

        assert fake_codex_clients[0].logged_in_with is None
    finally:
        await phone.close()


# --- U3: active-account-aware cli_env for new session spawns ---


def _bare_daemon(tmp_path, **config_kwargs) -> CompanionDaemon:
    """A CompanionDaemon that's never connected/run - _effective_cli_env
    only touches self.config and os.environ, so this avoids the full
    relay/websocket harness for tests that only exercise it directly."""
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


def test_effective_cli_env_passes_cli_env_unchanged_for_vscode_identity(tmp_path):
    daemon = _bare_daemon(tmp_path, cli_env={"SOME_VAR": "x"})

    assert daemon._effective_cli_env() == {"SOME_VAR": "x"}


def test_effective_cli_env_falls_back_to_unchanged_when_personal_has_no_token(tmp_path):
    daemon = _bare_daemon(tmp_path, active_account="personal", cli_env={"SOME_VAR": "x"})

    assert daemon._effective_cli_env() == {"SOME_VAR": "x"}


def test_effective_cli_env_merges_the_oauth_token_for_personal_identity(tmp_path):
    daemon = _bare_daemon(
        tmp_path, active_account="personal", personal_oauth_token="sk-ant-oat-test", cli_env={"SOME_VAR": "x"}
    )

    assert daemon._effective_cli_env() == {"SOME_VAR": "x", "CLAUDE_CODE_OAUTH_TOKEN": "sk-ant-oat-test"}


def test_effective_cli_env_strips_a_configured_precedence_key_only_for_personal(tmp_path):
    vscode_daemon = _bare_daemon(tmp_path, cli_env={"ANTHROPIC_API_KEY": "sk-ambient"})
    assert vscode_daemon._effective_cli_env() == {"ANTHROPIC_API_KEY": "sk-ambient"}

    personal_daemon = _bare_daemon(
        tmp_path,
        active_account="personal",
        personal_oauth_token="sk-ant-oat-test",
        cli_env={"ANTHROPIC_API_KEY": "sk-ambient", "ANTHROPIC_AUTH_TOKEN": "also-ambient"},
    )
    assert personal_daemon._effective_cli_env() == {"CLAUDE_CODE_OAUTH_TOKEN": "sk-ant-oat-test"}


def test_effective_cli_env_neutralizes_a_precedence_key_ambient_in_the_daemons_own_environment(tmp_path, monkeypatch):
    """KTD3's real bite: claude_agent_sdk merges cli_env ON TOP of this
    process's own inherited os.environ, so a precedence key set in the
    daemon's own environment (not phone-set cli_env) would otherwise still
    reach the spawned CLI unless explicitly neutralized here."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-inherited-from-daemon-process")
    daemon = _bare_daemon(tmp_path, active_account="personal", personal_oauth_token="sk-ant-oat-test")

    env = daemon._effective_cli_env()

    assert env["ANTHROPIC_API_KEY"] == ""
    assert env["CLAUDE_CODE_OAUTH_TOKEN"] == "sk-ant-oat-test"


@pytest.mark.asyncio
async def test_switching_active_account_does_not_retroactively_affect_an_already_running_session(
    running_daemon, phone_token
):
    """R3: _effective_cli_env() is only consulted at the two connect() call
    sites (session start / resume) - it has no mechanism to reach back into
    an already-spawned SDK client, so a later account switch must only be
    visible to the *next* start_session call, not the one already running."""
    daemon, port, fake_clients = running_daemon
    daemon.config.active_account = "personal"
    daemon.config.personal_oauth_token = "sk-ant-oat-first"

    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "start_session", "cwd": "/tmp/some-repo"})
        await phone.next_event()  # session_started
        assert fake_clients[0].options.env == {"CLAUDE_CODE_OAUTH_TOKEN": "sk-ant-oat-first"}

        daemon.config.active_account = "vscode"
        daemon.config.personal_oauth_token = "sk-ant-oat-second"

        assert fake_clients[0].options.env == {"CLAUDE_CODE_OAUTH_TOKEN": "sk-ant-oat-first"}
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_start_session_action_threads_the_configured_cli_settings_into_the_sdk_adapter(
    running_daemon, phone_token
):
    """Unlike model/permission_mode, cli_path/cli_env have no phone-side
    per-request equivalent (KTD5) - start_session must read them straight
    from self.config, not from the action payload."""
    daemon, port, fake_clients = running_daemon
    daemon.config.cli_path = "/usr/local/bin/claude-custom"
    daemon.config.cli_env = {"ANTHROPIC_API_KEY": "sk-test"}

    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "start_session", "cwd": "/tmp/some-repo"})
        await phone.next_event()  # session_started

        assert fake_clients[0].options.cli_path == "/usr/local/bin/claude-custom"
        assert fake_clients[0].options.env == {"ANTHROPIC_API_KEY": "sk-test"}
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_resumed_sdk_session_also_threads_the_configured_cli_settings(running_daemon, phone_token):
    """_try_resume_sdk_session is the other of the two connect() call
    sites (KTD5) - it must also read cli_path/cli_env from self.config
    directly, since there's no saved SessionSettings equivalent for a
    Mac-level setting."""
    daemon, port, fake_clients = running_daemon
    daemon.config.cli_path = "/usr/local/bin/claude-custom"
    daemon.config.cli_env = {"ANTHROPIC_API_KEY": "sk-test"}

    projects_dir = daemon.observe_adapter.projects_dir
    project_dir = projects_dir / "my-repo"
    project_dir.mkdir(parents=True, exist_ok=True)
    (project_dir / "old-session-1.jsonl").write_text(
        json.dumps({"type": "user", "cwd": "/tmp/some-repo", "message": {"role": "user", "content": "hi"}}) + "\n"
    )

    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action(
            {"kind": "send_message", "session_id": "old-session-1", "text": "still there?"}
        )
        await _next_sdk_session_started(phone, "old-session-1")

        assert fake_clients[0].options.cli_path == "/usr/local/bin/claude-custom"
        assert fake_clients[0].options.env == {"ANTHROPIC_API_KEY": "sk-test"}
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
        config=SimpleNamespace(device_token="t"), plan_state=SimpleNamespace(history_days=lambda: 7), _secret_values=lambda: []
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
        config=SimpleNamespace(device_token="t"), plan_state=SimpleNamespace(history_days=lambda: 7), _secret_values=lambda: []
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
        config=SimpleNamespace(device_token="t"), plan_state=SimpleNamespace(history_days=lambda: 7), _secret_values=lambda: []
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
        # No crash - just confirm the daemon connection survives (still
        # answers a subsequent heartbeat-triggered ack cycle) rather than
        # asserting a negative on timing.
        await asyncio.sleep(0.1)
        assert daemon.state == "connected"
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_action_for_unresumable_session_emits_session_unavailable(running_daemon, phone_token):
    """fix(review): discovered via real-device testing - a session_id the
    phone still references that neither adapter knows about AND
    _try_resume_sdk_session can't resume (no matching on-disk transcript,
    e.g. the companion restarted before the session ever wrote one)
    previously left the phone with zero signal - "End Session"/"Catch me
    up" both just silently did nothing forever. The daemon must now emit
    an explicit session_unavailable event on this session's own stream so
    the phone can tell the user plainly rather than leave them stuck."""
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
    """R: 'do not connect automatically to opened session, just show that
    it exists' - discovery alone only gets the phone session_started;
    content requires the phone to explicitly open_session first."""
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


def _send_hook(socket_path: str, event: str, payload: dict) -> dict:
    body = dict(payload)
    body["_hook_event"] = event
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.connect(socket_path)
        s.sendall(json.dumps(body).encode() + b"\n")
        s.shutdown(socket.SHUT_WR)
        data = b""
        while True:
            chunk = s.recv(4096)
            if not chunk:
                break
            data += chunk
    return json.loads(data.decode()) if data else {}


async def _send_hook_async(socket_path: str, event: str, payload: dict) -> dict:
    return await asyncio.to_thread(_send_hook, socket_path, event, payload)


@pytest.mark.asyncio
async def test_set_auto_approve_settings_does_not_retroactively_affect_an_already_discovered_session(
    running_daemon, phone_token
):
    """End-to-end: an observed session's auto_approve is
    snapshotted once, at discovery time (ObserveAdapter._get_or_create) -
    not read live from the global setting on every hook call anymore.
    Turning the global switch on from the phone, via
    set_auto_approve_settings, changes what *new* sessions get; a session
    already discovered before that keeps prompting until either it's
    individually overridden (see the next test) or it's re-discovered
    fresh. This matches how a phone-started session's own auto_approve
    has always worked (frozen at start_session time) - the two session
    types are now consistent instead of one being "live" and one not."""
    daemon, port, _fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        projects_dir = daemon.observe_adapter.projects_dir
        project_dir = projects_dir / "my-repo"
        project_dir.mkdir(parents=True, exist_ok=True)
        (project_dir / "session-live.jsonl").touch()

        started = await phone.next_event(timeout=3.0)
        assert started["type"] == "session_started"
        assert started["data"]["auto_approve"] is False

        await phone.send_action({"kind": "set_auto_approve_settings", "auto_approve": True})
        settings_event = await phone.next_event(timeout=2.0)
        assert settings_event["type"] == "auto_approve_settings"
        assert settings_event["data"]["auto_approve"] is True

        hook_task = asyncio.create_task(
            _send_hook_async(
                daemon.observe_adapter.socket_path,
                "PermissionRequest",
                {"session_id": "session-live", "tool_use_id": "tool-1", "tool_name": "Bash", "tool_input": {"command": "pytest"}},
            )
        )

        permission_event = await phone.next_event(timeout=2.0)
        assert permission_event["type"] == "permission_request"
        assert "auto_approved" not in permission_event["data"]  # still a real prompt, not auto-approved

        await phone.send_action(
            {"kind": "respond_to_permission", "session_id": "session-live", "request_id": "tool-1", "decision": "allow"}
        )
        response = await asyncio.wait_for(hook_task, timeout=2.0)
        assert response["permissionDecision"] == "allow"
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_set_session_auto_approve_overrides_just_that_one_observed_session(running_daemon, phone_token):
    """The per-session override (companion/adapters/observe_adapter.py's
    set_session_auto_approve) is how you actually change an
    already-discovered session's behavior mid-conversation - unlike the
    global setting (previous test), this takes effect immediately for
    the specific session it targets."""
    daemon, port, _fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        projects_dir = daemon.observe_adapter.projects_dir
        project_dir = projects_dir / "my-repo"
        project_dir.mkdir(parents=True, exist_ok=True)
        (project_dir / "session-live.jsonl").touch()

        started = await phone.next_event(timeout=3.0)
        assert started["type"] == "session_started"

        # Matches the real mobile flow (SessionDashboardScreen sends this on
        # mount, before the auto-approve toggle is ever reachable) - a
        # session must be opened before non-lifecycle events like
        # session_auto_approve forward to the phone (_ObserveSession.emit).
        await phone.send_action({"kind": "open_session", "session_id": "session-live"})

        await phone.send_action(
            {"kind": "set_session_auto_approve", "session_id": "session-live", "auto_approve": True}
        )
        confirm_event = await phone.next_event(timeout=2.0)
        assert confirm_event["type"] == "session_auto_approve"
        assert confirm_event["data"]["auto_approve"] is True

        response = await _send_hook_async(
            daemon.observe_adapter.socket_path,
            "PermissionRequest",
            {"session_id": "session-live", "tool_use_id": "tool-1", "tool_name": "Bash", "tool_input": {"command": "git status"}},
        )
        assert response == {"permissionDecision": "allow", "permissionDecisionReason": ""}

        permission_event = await phone.next_event(timeout=2.0)
        assert permission_event["type"] == "permission_request"
        assert permission_event["data"]["auto_approved"] is True
        assert permission_event["data"]["judged_by"] == "policy"
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_an_exception_in_one_of_the_new_sentinel_actions_does_not_kill_the_connection(
    running_daemon, phone_token, monkeypatch
):
    """Regression test: list_project_sessions/read_session_history/
    open_session/get_observe_settings/set_observe_entrypoints previously
    ran outside any try/except, unlike the session-scoped actions below
    them - an exception there would propagate out of the fire-and-forget
    _handle_action task uncaught (only asyncio's own "exception was never
    retrieved" warning, never our logging) rather than being caught and
    logged, and would have no test coverage proving the connection itself
    survives it."""
    from companion import history

    def _boom(cwd, projects_dir=None):
        raise RuntimeError("boom")

    monkeypatch.setattr(history, "list_project_sessions", _boom)

    daemon, port, _fake_clients = running_daemon
    phone = await _FakePhone.connect(port, phone_token)
    try:
        await phone.send_action({"kind": "list_project_sessions", "cwd": "/Users/x/app"})
        await asyncio.sleep(0.05)  # let the failing action run and get caught

        # The connection itself must still be usable afterward.
        await phone.send_action({"kind": "get_observe_settings"})
        event = await phone.next_event(timeout=3.0)
        assert event["type"] == "observe_settings"
    finally:
        await phone.close()


# --- U6: secret redaction from forwarded event content ---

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


# --- Multi-Agent Adapter plan (009), U2: registry-based dispatch -------


def test_adapters_registry_holds_all_three_named_adapters_in_the_original_order(tmp_path):
    """Multi-Agent Adapter plan (009), U1 (R1): codex_adapter joins the
    registry as the third member, appended after sdk_adapter/observe_adapter
    - existing short-circuit order (SDK-owned sessions resolve before
    observed ones) is preserved, Codex-owned ones resolve last."""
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


# --- Agent Limit Handoff plan, U2: offer detection, escalation, dismissal --


def _push_rate_limit(
    client,
    session_id: str,
    *,
    status: str,
    rate_limit_type: str = "five_hour",
    utilization=None,
    # A comfortably-future epoch (2100-01-01T00:00:00Z) - _agent_limit_window_has_reset
    # treats any resets_at <= now as an already-passed window (KTD5), so
    # this must stay ahead of the real wall clock for every test below
    # that means "this window hasn't reset yet", unlike
    # test_sdk_adapter.py's own 1700000000 fixture value (2023), which
    # exists only to prove the field round-trips, never to model "not yet
    # reset" against a real clock.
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
    """Key Decision (R2): only a real "rate_limit" reading can trigger an
    offer - a calibrated "rate_limit_estimate" alone never does. Proven the
    same way test_sdk_adapter.py's own
    test_task_started_message_does_not_end_the_session proves an absence:
    send a distinguishable follow-up action and confirm it's the very next
    event, rather than racing a timeout against a negative assertion."""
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
    """State-diagram's own last transition: None --(rejected, no prior
    warning)--> Exceeded, skipping Approaching entirely - a session can go
    straight from no offer to a hard-limit offer if the first reading it
    ever sees for this key is already "rejected"."""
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
    """Code-review fix (P2): a Codex hard usage/budget rejection reaching
    the daemon via ErrorNotification.codex_error_info (not the
    AccountRateLimitsUpdatedNotification path U1's other tests exercise)
    used to emit rate_limit_type=None, which _handle_rate_limit_reading
    silently drops - so this exact scenario, the hard-rejection case the
    whole Agent Limit Handoff feature exists for on the Codex side, never
    raised an offer at all. Exercises the real end-to-end path (turn error
    -> rate_limit -> agent_limit_offer), not codex_adapter.py in isolation."""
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

        # "error" arrives next (codex_adapter.py's own ErrorNotification
        # handling emits it right after "rate_limit", per KTD1) - the
        # daemon's reaction to "rate_limit" (raising agent_limit_offer)
        # queues behind it. subscribe()'s own post-"error" drain (a
        # follow-on fix - "error" used to end the subscription immediately,
        # permanently orphaning whatever the daemon had just queued in
        # reaction to the preceding "rate_limit") is what still delivers it.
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

        # One logical offer, not two - the very next thing on the wire
        # after the escalation is an unrelated action's own event, not a
        # second agent_limit_offer trailing behind it.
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
    """KTD5's clearing condition (resets_at in the past) and a fresh raise
    from that same reading's own (still-elevated) status aren't mutually
    exclusive - this isolates that judgment call from the plain
    fresh-allowed-status case covered above."""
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

        # This reading's own resets_at (epoch 1) has already passed, even
        # though its status is still elevated - a brand-new window already
        # past its own threshold at read time.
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
    """AE3/R4: two sessions sharing the same (agent, rate_limit_type) key
    (the same account-wide window) both see the resolution, not just the
    session the dismiss action was dispatched against."""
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
    """The `agent` component of the offer key is what keeps this apart -
    without it, Claude's and Codex's own independent "primary" vocabularies
    (a coincidental string collision) would conflate two unrelated
    windows."""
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

        # The Codex key for the same rate_limit_type string is untouched -
        # proven by a harder Codex reading still escalating normally (it
        # would be silently suppressed if the Claude dismiss above had
        # wrongly resolved the Codex key too).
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

        # Suppressed while dismissed - another approaching reading raises
        # nothing further.
        _push_rate_limit(client, session_id, status="allowed_warning", utilization=0.85, uuid="rl-2")
        await phone.next_event()  # rate_limit
        await phone.send_action({"kind": "send_message", "session_id": session_id, "text": "still suppressed?"})
        next_event = await phone.next_event()
        assert next_event["type"] == "user_message"

        # A fresh "allowed" reading clears the remembered dismissal (KTD5) -
        # silently, since there was no active offer left to clear (it was
        # already resolved, not merely raised).
        _push_rate_limit(client, session_id, status="allowed", utilization=0.1, uuid="rl-3")
        await phone.next_event()  # rate_limit
        await phone.send_action({"kind": "send_message", "session_id": session_id, "text": "cleared now"})
        after_clear_event = await phone.next_event()
        assert after_clear_event["type"] == "user_message"

        # A subsequent approaching reading raises a brand-new offer.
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

    async def fake_handoff(session_id, agent, rate_limit_type):
        handoff_calls.append((session_id, agent, rate_limit_type))

    monkeypatch.setattr(daemon.agent_limits, "_start_agent_handoff", fake_handoff)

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

        # No agent_handoff_result trails behind it either - the next event
        # on the wire is an unrelated action's own event.
        await phone.send_action({"kind": "send_message", "session_id": session_id, "text": "done"})
        next_event = await phone.next_event()
        assert next_event["type"] == "user_message"
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_resolve_agent_limit_offer_accept_emits_resolved_then_calls_the_u3_handoff_seam(
    running_daemon, phone_token, monkeypatch
):
    daemon, port, fake_clients = running_daemon
    handoff_calls = []

    async def fake_handoff(session_id, agent, rate_limit_type):
        handoff_calls.append((session_id, agent, rate_limit_type))

    monkeypatch.setattr(daemon.agent_limits, "_start_agent_handoff", fake_handoff)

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
        assert handoff_calls == [(session_id, "claude_code", "five_hour")]
    finally:
        await phone.close()


# --- Agent Limit Handoff plan, U3: actual handoff orchestration ----------


def _git(cwd, *args) -> None:
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)


def _init_handoff_repo(repo_dir) -> None:
    """A minimal real git repo (mirrors test_git_status.py's own `repo`
    fixture) with one committed file, then changed - just enough for
    _compose_handoff_diff to have real diff content to fold into a
    handoff's seed message. No mocking of `git` itself, matching
    test_git_status.py's own test scenarios."""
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
    """Scenarios 1 & 6: a Claude-originated handoff that's accepted starts
    a fresh Codex session on the same cwd, reports ok=True + the new
    session's id back on the *origin* session's own stream, and seeds the
    new session's first message with both the digest and the diff - driven
    end to end through the real resolve_agent_limit_offer dispatch path
    (offer -> resolve -> handoff -> result), the same way U2's own tests
    exercise resolve_agent_limit_offer, rather than calling
    daemon._start_agent_handoff directly."""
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

        # The remaining 4 events (resolved + the new session's own
        # session_started/user_message + the origin's own final
        # agent_handoff_result) can interleave across the two sessions'
        # independent forwarder tasks - collected as a flat batch and
        # partitioned by session_id rather than assumed in a fixed global
        # order. Order *within* one session's own stream is still causal
        # (single queue, single forwarder) and asserted below.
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
        assert result["agent"] == "codex"  # differs from the origin's own "claude_code" (scenario 6)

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
    """Scenarios 2 & 6: a Codex-originated handoff skips the digest
    entirely - permanently, not as a failure case, since Codex sessions
    have no persisted on-disk transcript generate_digest could read (see
    _compose_handoff_seed_message's own docstring) - but still succeeds,
    seeding the new Claude session with just the diff."""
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
        assert result["agent"] == "claude_code"  # differs from the origin's own "codex" (scenario 6)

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
    from companion import agent_limit_coordinator as agent_limit_coordinator_module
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
        assert result["ok"] is True  # a fail-closed digest never fails the handoff itself

        seed_text = by_session[new_session_id][1]["data"]["text"]
        no_summary = agent_limit_coordinator_module._HANDOFF_NO_DIGEST_LINE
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
    """Scenario 5: _start_session_for_agent raising for the destination
    agent (simulated here by making codex_adapter.connect blow up) must
    surface as a specific, user-facing ok=False reason on the *origin*
    session's own stream - never an unanswered accept, and never a raw
    exception message leaking into the reason string."""
    from companion import history as history_module

    daemon, port, fake_sdk_clients, _fake_codex_clients = running_daemon_with_codex
    repo_dir = tmp_path / "handoff-repo"
    _init_handoff_repo(repo_dir)

    # No digest work is needed to prove this failure path - a bare None
    # keeps this test focused on the destination-start failure alone.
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

        # No event is left unsent afterward - the very next event on the
        # wire is an unrelated, later action's own event, not some
        # trailing/duplicate handoff artifact.
        await phone.send_action({"kind": "send_message", "session_id": session_id, "text": "still alive?"})
        next_event = await phone.next_event()
        assert next_event["type"] == "user_message"
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_a_duplicate_accept_while_a_handoff_is_in_flight_does_not_start_a_second_handoff(
    running_daemon_with_codex, phone_token, tmp_path, monkeypatch
):
    """Code-review fix (P1): a Retry tap (AgentLimitOfferCard's own
    handleRetry has no server-independent guard) or any other re-dispatch of
    resolve_agent_limit_offer(accept) for a key whose handoff hasn't
    finished yet must not launch a second, independent _start_agent_handoff
    - see _resolve_agent_limit_offer's own in-flight guard
    (_agent_limit_handoffs_in_progress). Uses a digest call that blocks on
    an asyncio.Event to deterministically catch the first handoff mid-flight
    before dispatching the duplicate, rather than racing on scheduling
    order."""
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

        # The first handoff has now genuinely reached its async digest call
        # - _agent_limit_handoffs_in_progress holds the key at this point.
        await asyncio.wait_for(digest_started.wait(), timeout=1)

        # A duplicate accept for the same key arrives while that handoff is
        # still in flight - must produce nothing at all (no re-emitted
        # resolved event, no second handoff).
        await phone.send_action(accept_action)

        digest_release.set()  # let the one legitimate handoff finish

        events = [await phone.next_event() for _ in range(3)]
        by_session: dict = {}
        for event in events:
            by_session.setdefault(event["session_id"], []).append(event)

        other_ids = [sid for sid in by_session if sid != session_id]
        assert len(other_ids) == 1  # exactly one new session, not two

        origin_events = by_session[session_id]
        assert [e["type"] for e in origin_events] == ["agent_handoff_result"]
        assert origin_events[0]["data"]["ok"] is True

        # Nothing else was left queued by the duplicate accept.
        await phone.send_action({"kind": "send_message", "session_id": session_id, "text": "still just one"})
        next_event = await phone.next_event()
        assert next_event["type"] == "user_message"
    finally:
        await phone.close()


@pytest.mark.asyncio
async def test_a_retry_after_the_first_handoff_has_already_finished_proceeds_normally(
    running_daemon_with_codex, phone_token, tmp_path, monkeypatch
):
    """The in-flight guard must not block a genuine retry dispatched AFTER
    the first handoff has already completed (successfully or not) - only a
    duplicate arriving WHILE one is still running is rejected."""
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

        # The first handoff has fully finished (in-flight set cleared) - a
        # fresh accept for the same key (the card's own Retry) must proceed
        # normally, not be silently swallowed by the duplicate-accept guard.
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
    """Scenario 4 (zero changed files)."""
    daemon = _bare_daemon(tmp_path)
    repo_dir = tmp_path / "clean-repo"
    repo_dir.mkdir()
    _git(repo_dir, "init", "-q")
    _git(repo_dir, "config", "user.email", "test@example.com")
    _git(repo_dir, "config", "user.name", "Test")
    (repo_dir / "a.txt").write_text("hello\n")
    _git(repo_dir, "add", "a.txt")
    _git(repo_dir, "commit", "-q", "-m", "init")

    diff_text = await daemon.agent_limits._compose_handoff_diff(str(repo_dir))

    assert diff_text == "No local changes (working tree is clean)."


@pytest.mark.asyncio
async def test_compose_handoff_diff_includes_a_single_changed_files_unified_diff(tmp_path):
    """Scenario 4 (one changed file)."""
    daemon = _bare_daemon(tmp_path)
    repo_dir = tmp_path / "one-change-repo"
    _init_handoff_repo(repo_dir)

    diff_text = await daemon.agent_limits._compose_handoff_diff(str(repo_dir))

    assert "diff --git a/committed.txt b/committed.txt" in diff_text
    assert "-original" in diff_text
    assert "+changed content" in diff_text


@pytest.mark.asyncio
async def test_compose_handoff_diff_concatenates_diffs_for_every_changed_file(tmp_path):
    """Scenario 4 (many changed files, mixing modified and added)."""
    daemon = _bare_daemon(tmp_path)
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

    diff_text = await daemon.agent_limits._compose_handoff_diff(str(repo_dir))

    assert "diff --git a/a.txt b/a.txt" in diff_text
    assert "diff --git a/b.txt b/b.txt" in diff_text
    assert "diff --git a/d.txt b/d.txt" in diff_text
    assert "a.txt changed" in diff_text
    assert "b.txt changed" in diff_text
    assert "brand new" in diff_text
    assert "c.txt" not in diff_text  # unchanged file never enters the diff at all


@pytest.mark.asyncio
async def test_compose_handoff_diff_falls_back_to_a_file_list_summary_over_the_char_cap(tmp_path):
    """Scenario 4 (a changeset exceeding _MAX_HANDOFF_DIFF_CHARS)."""
    daemon = _bare_daemon(tmp_path)
    repo_dir = tmp_path / "huge-change-repo"
    repo_dir.mkdir()
    _git(repo_dir, "init", "-q")
    _git(repo_dir, "config", "user.email", "test@example.com")
    _git(repo_dir, "config", "user.name", "Test")
    (repo_dir / "big.txt").write_text("line\n" * 10)
    _git(repo_dir, "add", "big.txt")
    _git(repo_dir, "commit", "-q", "-m", "init")
    # A diff comfortably over _MAX_HANDOFF_DIFF_CHARS (20_000) - every line
    # changed, each long enough that the unified diff itself (not just the
    # raw file content) clears the cap.
    (repo_dir / "big.txt").write_text(("x" * 200 + "\n") * 200)

    diff_text = await daemon.agent_limits._compose_handoff_diff(str(repo_dir))

    assert "diff omitted" in diff_text
    assert "20000-character handoff cap" in diff_text
    assert "- big.txt" in diff_text
    assert "diff --git" not in diff_text  # the actual diff content itself never leaks through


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
        await _wait_until(lambda: session_registry.get_session(session_id, daemon.session_registry_path) is not None)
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
        assert saved.observe_entrypoints == ["claude-vscode"] and saved.observe_auto_approve is True
    finally:
        await phone.close()


def test_a_daemon_with_its_own_config_has_its_own_sessions(tmp_path):
    path = str(tmp_path / "other.db")
    daemon = CompanionDaemon(_fast_config(1, "t"), config_path=path, observe_adapter=_test_observe_adapter(tmp_path))
    assert (daemon.session_registry_path, daemon.open_turns.path) == (path, path)
