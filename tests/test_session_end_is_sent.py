"""The phone always hears that a session ended, whether or not anyone was forwarding its events at that moment."""
from __future__ import annotations

import asyncio
import json

import pytest

from companion import session_registry
from companion.tests.test_daemon import (
    CompanionDaemon,
    _fake_codex_adapter,
    _fake_sdk_adapter,
    _fast_config,
    _short_socket_path,
    _test_observe_adapter,
    _wait_until,
)
from companion.tests.test_sdk_adapter import _failed_result


class _Connection:
    def __init__(self):
        self.sent: list[tuple[str, str]] = []

    async def send(self, message):
        event = json.loads(message).get("event") or {}
        self.sent.append((event.get("type"), event.get("data", {}).get("reason")))

    def kinds(self):
        return [kind for kind, _ in self.sent]


@pytest.fixture
def daemon(tmp_path):
    sdk_adapter, clients = _fake_sdk_adapter()
    config = _fast_config(1, "token")
    config.observe_scan_interval = 0.1
    daemon = CompanionDaemon(
        config,
        sdk_adapter=sdk_adapter,
        codex_adapter=_fake_codex_adapter()[0],
        observe_adapter=_test_observe_adapter(tmp_path),
        recents_path=str(tmp_path / "recents.json"),
        session_registry_path=str(tmp_path / "registry.db"),
        config_path=str(tmp_path / "config.db"),
        status_socket_path=_short_socket_path(),
    )
    daemon.clients = clients
    return daemon


async def _stop(daemon, watcher):
    tasks = [watcher, *daemon._forwarding.values()]
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)


@pytest.mark.parametrize("agent", ["claude_code", "codex"])
async def test_a_session_ended_before_a_new_connection_forwards_anything(daemon, tmp_path, agent):
    old, new = _Connection(), _Connection()
    session_id = await daemon._start_session_for_agent(old, agent, cwd=str(tmp_path))
    await _wait_until(lambda: old.kinds() == ["session_started"])
    # What `_serve_connection` does when a connection is over.
    task = daemon._forwarding[session_id]
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)

    watcher = asyncio.create_task(daemon._watch_active_sessions(new))
    await daemon._dispatch_action(new, {"kind": "end_session", "session_id": session_id})
    assert new.sent == []

    await _wait_until(lambda: ("session_ended", "disconnected") in new.sent)
    await _wait_until(lambda: not daemon._forwarding)
    await asyncio.sleep(0.25)
    assert new.kinds().count("session_ended") == 1 and not daemon._forwarding
    await _stop(daemon, watcher)


async def test_a_session_ended_while_there_is_no_connection_is_reported_on_the_next(daemon, tmp_path):
    old, new = _Connection(), _Connection()
    session_id = await daemon._start_session_for_agent(old, "claude_code", cwd=str(tmp_path))
    await _wait_until(lambda: old.kinds() == ["session_started"])
    daemon._forwarding[session_id].cancel()
    await asyncio.sleep(0)
    await daemon.sdk_adapter.disconnect(session_id)

    watcher = asyncio.create_task(daemon._watch_active_sessions(new))
    await _wait_until(lambda: "session_ended" in new.kinds())
    await _wait_until(lambda: session_registry.get_session(session_id, daemon.session_registry_path).status == "ended")
    await _stop(daemon, watcher)


async def test_a_failed_turn_does_not_stop_the_forwarding(daemon, tmp_path):
    connection = _Connection()
    session_id = await daemon._start_session_for_agent(connection, "claude_code", cwd=str(tmp_path))
    daemon.clients[0].push(_failed_result("API Error: 500"))
    await _wait_until(lambda: "error" in connection.kinds())
    await asyncio.sleep(0.01)

    # No scan runs here, so only a forwarder that is still there can send this.
    await daemon._dispatch_action(connection, {"kind": "end_session", "session_id": session_id})

    await _wait_until(lambda: "session_ended" in connection.kinds())


async def test_an_unknown_session_is_reported_only_to_a_phone_that_is_looking(daemon):
    """Stored, it would tell a phone that catches up later that a session is lost which has been brought back since."""
    sent = []

    class Connection:
        async def send(self, message):
            sent.append(json.loads(message)["event"])

    await daemon._dispatch_action(Connection(), {"kind": "send_message", "session_id": "gone", "text": "hi"})

    assert [(e["type"], e.get("transient")) for e in sent] == [("session_unavailable", True)]
