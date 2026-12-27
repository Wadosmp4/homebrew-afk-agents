"""What a restart of the companion leaves open, and how the next start closes it (open_turns.py)."""
from __future__ import annotations

import asyncio
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from companion import open_turns as open_turns_module
from companion.open_turns import OpenTurns
from companion.tests.test_daemon import (
    CompanionDaemon,
    _FakePhone,
    _fake_codex_adapter,
    _fake_sdk_adapter,
    _fast_config,
    _stop_daemon,
    _test_observe_adapter,
    _wait_until,
    companion_token,  # noqa: F401 - fixture
    phone_token,  # noqa: F401 - fixture
    relay,  # noqa: F401 - fixture
)


def _noted(path, *events):
    turns = OpenTurns(str(path))
    for session_id, event_type, data in events:
        if turns.note(session_id, "claude_code", event_type, data):
            turns.save(session_id)
    return OpenTurns(str(path)).left_by_last_run()


def test_a_turn_and_its_request_are_still_open_for_the_next_run(tmp_path):
    left = _noted(
        tmp_path / "r.db",
        ("s1", "session_started", {}),
        ("s1", "user_message", {"text": "go"}),
        ("s1", "permission_request", {"request_id": "r1"}),
        ("s1", "permission_request", {"request_id": "auto", "auto_approved": True}),
    )
    assert [(t.session_id, t.turn_open, t.requests) for t in left] == [("s1", True, ["r1"])]


def test_an_answered_request_and_a_finished_turn_are_not_open(tmp_path):
    left = _noted(
        tmp_path / "r.db",
        ("s1", "user_message", {}),
        ("s1", "permission_request", {"request_id": "r1"}),
        ("s1", "permission_resolved", {"request_id": "r1"}),
        ("s1", "waiting_for_input", {}),
    )
    assert [(t.turn_open, t.requests) for t in left] == [(False, [])]


def test_a_request_outlives_the_turn_that_ended_around_it(tmp_path):
    left = _noted(
        tmp_path / "r.db",
        ("s1", "permission_request", {"request_id": "from-a-subagent"}),
        ("s1", "waiting_for_input", {}),
    )
    assert [(t.turn_open, t.requests) for t in left] == [(False, ["from-a-subagent"])]


def test_a_turn_claude_starts_by_itself_is_open(tmp_path):
    left = _noted(
        tmp_path / "r.db", ("s1", "waiting_for_input", {}), ("s1", "task_update", {"phase": "turn_started"})
    )
    assert [t.turn_open for t in left] == [True]


def test_an_ended_session_leaves_nothing(tmp_path):
    assert _noted(tmp_path / "r.db", ("s1", "user_message", {}), ("s1", "session_ended", {})) == []


def test_only_changes_are_written(tmp_path):
    turns = OpenTurns(str(tmp_path / "r.db"))
    assert turns.note("s1", "claude_code", "user_message", {})
    turns.save("s1")
    assert not turns.note("s1", "claude_code", "tool_call", {})
    assert not turns.note("s1", "claude_code", "context_usage", {})


def test_a_write_that_was_cut_short_is_made_up_for(tmp_path):
    turns = OpenTurns(str(tmp_path / "r.db"))
    turns.note("s1", "claude_code", "user_message", {})
    turns.save("s1")
    assert turns.note("s1", "claude_code", "waiting_for_input", {})  # and the write never happens
    assert turns.note("s1", "claude_code", "context_usage", {}), "still to be written"
    turns.save("s1")
    assert [t.turn_open for t in OpenTurns(turns.path).left_by_last_run()] == [False]


# --- through the daemon ---


class _Mac:
    """A computer that can stop and start again on the same files."""

    def __init__(self, port, token, tmp_path):
        self.port, self.token, self.tmp_path = port, token, tmp_path

    async def start(self):
        sdk, self.claudes = _fake_sdk_adapter()
        codex, self.codexes = _fake_codex_adapter()
        self.daemon = CompanionDaemon(
            _fast_config(self.port, self.token),
            sdk_adapter=sdk,
            codex_adapter=codex,
            observe_adapter=_test_observe_adapter(self.tmp_path),
            recents_path=str(self.tmp_path / "recent_projects.json"),
            config_path=str(self.tmp_path / "companion_config.json"),
            session_registry_path=str(self.tmp_path / "session_registry.db"),
        )
        self.task = asyncio.create_task(self.daemon.run())
        await _wait_until(lambda: self.daemon.state == "connected")

    async def stop(self):
        await _stop_daemon(self.daemon, self.task)


async def _started(phone, **action):
    await phone.send_action({"kind": "start_session", "cwd": "/tmp/some-repo", **action})
    while (event := await phone.next_event())["type"] != "session_started":
        pass
    return event["session_id"]


async def _until(phone, event_type):
    seen = []
    while not seen or seen[-1]["type"] != event_type:
        seen.append(await phone.next_event())
    return seen


@pytest.mark.asyncio
async def test_a_restart_in_the_middle_of_an_approval_is_told_to_the_phone(relay, companion_token, phone_token, tmp_path):  # noqa: F811
    _app, port, _db = relay
    mac = _Mac(port, companion_token, tmp_path)
    await mac.start()
    phone = await _FakePhone.connect(port, phone_token)
    try:
        session_id = await _started(phone)
        await phone.send_action({"kind": "send_message", "session_id": session_id, "text": "go"})
        await _until(phone, "user_message")
        session = mac.daemon.sdk_adapter._sessions[session_id]
        asking = asyncio.create_task(session.can_use_tool("Bash", {"command": "ls"}, None))
        request_id = (await _until(phone, "permission_request"))[-1]["data"]["request_id"]
        await _wait_until(lambda: [t.requests for t in OpenTurns(mac.daemon.open_turns.path).left_by_last_run()] == [[request_id]])

        await mac.stop()
        await asyncio.gather(asking, return_exceptions=True)
        await mac.start()

        closed = await _until(phone, "error")
        resolved = [e for e in closed if e["type"] == "permission_resolved"]
        assert [(e["session_id"], e["data"]["request_id"], e["data"]["decision"]) for e in resolved] == [
            (session_id, request_id, "deny")
        ]
        assert "restarted" in closed[-1]["data"]["message"]
        await _wait_until(lambda: OpenTurns(mac.daemon.open_turns.path).left_by_last_run() == [])
    finally:
        await phone.close()
        await mac.stop()


@pytest.mark.asyncio
async def test_a_session_that_was_waiting_for_the_user_is_left_alone(relay, companion_token, phone_token, tmp_path):  # noqa: F811
    _app, port, _db = relay
    mac = _Mac(port, companion_token, tmp_path)
    await mac.start()
    phone = await _FakePhone.connect(port, phone_token)
    try:
        idle = await _started(phone)
        codex = await _started(phone, agent="codex")
        await _wait_until(lambda: len(OpenTurns(mac.daemon.open_turns.path).left_by_last_run()) == 2)
        await mac.stop()
        await mac.start()
        await _wait_until(lambda: mac.daemon._left_open == [])
        assert [e for e in await _drain(phone) if e["session_id"] in (idle, codex)] == []
    finally:
        await phone.close()
        await mac.stop()


async def _drain(phone):
    events = []
    while True:
        try:
            events.append(await asyncio.wait_for(phone.next_event(), 0.5))
        except (asyncio.TimeoutError, TimeoutError, AssertionError):
            return events


@pytest.mark.asyncio
async def test_a_codex_session_from_before_sessions_were_written_down_is_over(relay, companion_token, phone_token, tmp_path):  # noqa: F811
    """A companion that did not note Codex's own name for the conversation started it, so nothing can take it up."""
    _app, port, _db = relay
    mac = _Mac(port, companion_token, tmp_path)
    await mac.start()
    phone = await _FakePhone.connect(port, phone_token)
    try:
        codex = await _started(phone, agent="codex")
        await _wait_until(lambda: len(OpenTurns(mac.daemon.open_turns.path).left_by_last_run()) == 1)
        await mac.stop()
        with sqlite3.connect(mac.daemon.session_registry_path) as conn:
            conn.execute("DELETE FROM sessions")
        await mac.start()
        assert (await _until(phone, "session_ended"))[-1]["session_id"] == codex
    finally:
        await phone.close()
        await mac.stop()


@pytest.mark.asyncio
async def test_events_go_out_even_when_nothing_can_be_written_down(relay, companion_token, phone_token, tmp_path, monkeypatch):  # noqa: F811
    _app, port, _db = relay

    def full(self, session_id):
        raise OSError("No space left on device")

    monkeypatch.setattr(open_turns_module.OpenTurns, "save", full)
    mac = _Mac(port, companion_token, tmp_path)
    await mac.start()
    phone = await _FakePhone.connect(port, phone_token)
    try:
        session_id = await _started(phone)
        await phone.send_action({"kind": "send_message", "session_id": session_id, "text": "go"})
        await _until(phone, "user_message")
    finally:
        await phone.close()
        await mac.stop()


@pytest.mark.asyncio
async def test_a_turn_that_ends_as_the_companion_stops_is_still_noted_as_over(tmp_path):
    path = str(tmp_path / "registry.db")
    daemon = CompanionDaemon(
        _fast_config("ws://127.0.0.1:9", "token"),
        sdk_adapter=_fake_sdk_adapter()[0],
        observe_adapter=_test_observe_adapter(tmp_path),
        codex_adapter=_fake_codex_adapter()[0],
        recents_path=str(tmp_path / "recent_projects.json"),
        config_path=str(tmp_path / "companion_config.json"),
        session_registry_path=path,
    )
    # One thread, and it is busy: what is to be written has to wait, as on a busy computer.
    loop, busy = asyncio.get_running_loop(), threading.Event()
    loop.set_default_executor(ThreadPoolExecutor(max_workers=1))
    await daemon._note_open_turn("claude_code", "s1", "user_message", {})
    blocker = loop.run_in_executor(None, busy.wait, 5)
    noting = asyncio.create_task(daemon._note_open_turn("claude_code", "s1", "waiting_for_input", {}))
    await asyncio.sleep(0.05)

    noting.cancel()
    await asyncio.wait({noting})
    busy.set()
    await blocker
    await loop.run_in_executor(None, lambda: None)

    assert [turn.turn_open for turn in OpenTurns(path).left_by_last_run()] == [False]
