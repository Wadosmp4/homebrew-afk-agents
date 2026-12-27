"""What was under way when the companion stops (an update, a reboot, a crash) is neither lost nor done twice: what the agent
said and the relay has not confirmed, and which of the phone's messages the agent has."""
from __future__ import annotations

import asyncio
import contextlib
import json
import os
import signal
import sqlite3
from datetime import datetime, timedelta, timezone

import pytest

from companion import daemon as daemon_module
from companion.config import load_config, save_config
from companion.daemon import CompanionDaemon
from companion.delivered import DeliveredMessages
from companion.event_outbox import EventOutbox
from companion.tests.test_daemon import (
    _fake_sdk_adapter, _fast_config, _free_port, _start_server, _stop_server, _test_observe_adapter, _wait_until,
)
from companion.tests.test_sealed_delivery import _messages_in_relay
from relay import auth
from relay.app import create_app

EVENT = {"session_id": "s1", "event_id": 0, "type": "content", "timestamp": "now", "data": {"sealed": {"v": 1, "e": 1}}}


def _numbered(n: int) -> dict:
    return {**EVENT, "timestamp": str(n)}


# --- the outbox on disk ---


async def test_what_waits_is_there_in_order_for_the_next_run_and_what_was_confirmed_is_not(tmp_path):
    path = str(tmp_path / "companion.db")
    outbox = EventOutbox(path)
    refs = [outbox.add(_numbered(n)) for n in range(4)]
    await outbox.save()
    outbox.settle({"type": "ack", "event_id": 7, "ref": refs[1]})
    outbox.add(_numbered(4))
    await outbox.save()

    later = EventOutbox(path)
    await later.load()

    assert [event["timestamp"] for _ref, event in later.waiting()] == ["0", "2", "3", "4"]
    # Under the same names, by which the relay knows those that it has after all.
    assert [ref for ref, _event in later.waiting()][:3] == [refs[0], refs[2], refs[3]]
    # And ahead of anything new.
    later.add(_numbered(5))
    assert [event["timestamp"] for _ref, event in later.waiting()][-1] == "5"


async def test_an_event_that_is_confirmed_at_once_is_never_written(tmp_path):
    path = str(tmp_path / "companion.db")
    outbox = EventOutbox(path)
    ref = outbox.add(EVENT)
    await outbox.save_what_lasts()  # the first look only notes what is there
    outbox.settle({"type": "ack", "event_id": 1, "ref": ref})
    await outbox.save_what_lasts()
    assert not os.path.exists(path)

    outbox.add(EVENT)
    await outbox.save_what_lasts()
    await outbox.save_what_lasts()
    later = EventOutbox(path)
    await later.load()
    assert len(later) == 1


async def test_another_login_leaves_nothing_of_the_one_before(tmp_path):
    path = str(tmp_path / "companion.db")
    outbox = EventOutbox(path)
    outbox.add(EVENT)
    await outbox.save()
    outbox.clear()
    await outbox.save()

    later = EventOutbox(path)
    await later.load()
    assert len(later) == 0


async def test_a_file_that_cannot_be_written_or_read_stops_nothing(tmp_path, monkeypatch):
    path = str(tmp_path / "companion.db")
    outbox = EventOutbox(path)
    outbox.add(EVENT)

    def full(_path):
        raise sqlite3.OperationalError("database or disk is full")

    with monkeypatch.context() as patch:
        patch.setattr("companion.event_outbox.private_files.connect", full)
        await outbox.save()
        await outbox.load()
    assert len(outbox) == 1
    # Made up for as soon as it can be.
    await outbox.save()
    later = EventOutbox(path)
    await later.load()
    assert len(later) == 1


# --- a whole computer ---


class Computer:
    def __init__(self, tmp_path, port: int, token: str):
        self.tmp_path, self.config_path = tmp_path, str(tmp_path / "companion.db")
        save_config(self.config_path, _fast_config(port, token))
        self.port, self.token = port, token

    async def start(self, connected: bool = True) -> None:
        self.adapter, self.clients = _fake_sdk_adapter()
        self.daemon = CompanionDaemon(
            load_config(self.config_path), sdk_adapter=self.adapter,
            observe_adapter=_test_observe_adapter(self.tmp_path), config_path=self.config_path,
            recents_path=str(self.tmp_path / "recents.json"),
        )
        self.task = asyncio.create_task(self.daemon.run())
        if connected:
            await _wait_until(lambda: self.daemon.state == "connected")

    async def stop(self) -> None:
        self.daemon.stop()
        await asyncio.wait_for(self.task, 5)

    async def crash(self) -> None:
        """Nothing of the way out runs."""
        self.daemon._keep_what_was_not_sent = lambda: asyncio.sleep(0)
        await self.stop()

    async def talk(self, session_id: str = "s1"):
        await self.adapter.connect(session_id, cwd=str(self.tmp_path))
        return self.adapter._sessions[session_id]

    @property
    def given(self) -> int:
        """How many messages the agent was given."""
        return self.adapter._sessions["s1"].outbound.qsize()


@pytest.fixture
async def relay_and_computer(tmp_path, pg_url):
    app = create_app(pg_url)
    _id, token = auth.bootstrap_companion_device(app.state.db)
    port = _free_port()
    server = await _start_server(app, port)
    computer = Computer(tmp_path, port, token)
    await computer.start()
    running = [server]

    async def relay_goes():
        await _stop_server(running.pop())

    async def relay_comes():
        running.append(await _start_server(create_app(pg_url), port))

    yield app, computer, relay_goes, relay_comes
    with contextlib.suppress(asyncio.CancelledError):
        await computer.stop()
    for server in running:
        await _stop_server(server)


@pytest.mark.parametrize("how", ["stop", "crash"])
async def test_what_an_agent_said_without_a_connection_arrives_after_a_restart(relay_and_computer, how):
    app, computer, relay_goes, relay_comes = relay_and_computer
    session = await computer.talk()
    session.emit("assistant_message", text="before")
    await _wait_until(lambda: _messages_in_relay(app, computer.daemon, "s1") == ["before"])

    await relay_goes()
    await _wait_until(lambda: computer.daemon.state != "connected")
    for n in range(3):
        session.emit("assistant_message", text=f"offline {n}")
    if how == "crash":
        await asyncio.sleep(3 * daemon_module.SAVE_UNSENT_SECONDS)
    await getattr(computer, how)()
    await relay_comes()
    await computer.start()

    expected = ["before", "offline 0", "offline 1", "offline 2"]
    await _wait_until(lambda: len(_messages_in_relay(app, computer.daemon, "s1")) >= 4)
    await _wait_until(lambda: len(computer.daemon.event_outbox) == 0)
    assert _messages_in_relay(app, computer.daemon, "s1") == expected


async def test_a_turn_that_ended_without_a_connection_is_not_called_interrupted_after_a_restart(relay_and_computer):
    app, computer, relay_goes, relay_comes = relay_and_computer
    session = await computer.talk()
    session.emit("user_message", text="go")
    await _wait_until(lambda: len(computer.daemon.event_outbox) == 0 and _messages_in_relay(app, computer.daemon, "s1"))
    await relay_goes()
    await _wait_until(lambda: computer.daemon.state != "connected")
    session.emit("assistant_message", text="done")
    session.emit("waiting_for_input")
    await computer.stop()
    await relay_comes()
    await computer.start()
    await _wait_until(lambda: "done" in _messages_in_relay(app, computer.daemon, "s1"))
    await asyncio.sleep(0.2)

    types = [row["type"] for row in app.state.db.query_all("SELECT type FROM replay_events ORDER BY event_id")]
    assert "waiting_for_input" in types and "error" not in types


async def test_a_session_that_only_waits_is_not_told_to_have_ended_by_an_orderly_stop(relay_and_computer):
    app, computer, _goes, _comes = relay_and_computer
    session = await computer.talk()
    session.emit("assistant_message", text="done")
    session.emit("waiting_for_input")
    await _wait_until(lambda: len(computer.daemon.event_outbox) == 0 and _messages_in_relay(app, computer.daemon, "s1"))

    await computer.stop()
    await computer.start()
    await asyncio.sleep(0.2)

    types = {row["type"] for row in app.state.db.query_all("SELECT type FROM replay_events WHERE session_id = 's1'")}
    assert "session_ended" not in types and "error" not in types


async def test_a_stop_does_not_wait_for_a_relay_that_never_answers(tmp_path, monkeypatch):
    async def silent(reader, writer):
        await reader.read()

    server = await asyncio.start_server(silent, "127.0.0.1", 0)
    computer = Computer(tmp_path, server.sockets[0].getsockname()[1], "token")
    await computer.start(connected=False)
    await asyncio.sleep(0.1)

    # The service manager kills what is not gone after a while, and with it goes what was to be written down.
    began = asyncio.get_running_loop().time()
    await computer.stop()
    assert asyncio.get_running_loop().time() - began < 2.5
    server.close()


async def test_the_stop_signal_ends_the_companion_in_order(relay_and_computer, monkeypatch):
    """`brew services restart`, `systemctl restart` and a shutdown all send it. Untouched, it would end the process where
    it stands."""
    _app, computer, _goes, _comes = relay_and_computer
    await computer.stop()
    stopped = []

    class Daemon:
        def __init__(self):
            self.over = asyncio.Event()

        def stop(self):
            stopped.append(True)
            self.over.set()

        async def run(self):
            os.kill(os.getpid(), signal.SIGTERM)
            await asyncio.wait_for(self.over.wait(), 2)

    before = signal.getsignal(signal.SIGTERM)
    try:
        await daemon_module.run_until_stopped(Daemon())
        assert stopped == [True]
    finally:
        signal.signal(signal.SIGTERM, before)


# --- the phone's messages ---


async def test_a_message_given_to_the_agent_is_known_in_the_next_run(tmp_path):
    path = str(tmp_path / "companion.db")
    delivered = DeliveredMessages(path, keep=3)
    for n in range(5):
        await delivered.add(("s1", f"m{n}"))
    await delivered.forget(("s1", "m4"))
    assert ("s1", "m3") in delivered and ("s1", "m4") not in delivered and ("s1", "m0") not in delivered

    later = DeliveredMessages(path, keep=3)
    assert ("s1", "m3") not in later, "it was another run that delivered it"
    assert await later.when_before(("s1", "m3")) is not None
    assert await later.when_before(("s1", "m4")) is None
    assert await later.when_before(("s1", "m0")) is None  # only so many are kept


def _transcript(tmp_path, *said: tuple[str, datetime]) -> None:
    folder = tmp_path / "projects" / "-demo"
    folder.mkdir(parents=True, exist_ok=True)
    lines = [
        json.dumps({"type": "user", "cwd": str(tmp_path), "timestamp": at.isoformat(), "message": {"role": "user", "content": text}})
        for text, at in said
    ]
    (folder / "s1.jsonl").write_text("\n".join(lines) + "\n")


@pytest.mark.parametrize(
    ("in_transcript", "given_again"),
    [
        # The agent wrote it down: it has it, whatever became of the echo.
        ([("fix it", 1)], False),
        # The companion died between noting it and the agent reading it.
        ([], True),
        # The same words from an hour before are another message.
        ([("fix it", -3600)], True),
    ],
)
async def test_a_message_repeated_after_a_restart_is_given_again_only_if_the_agent_does_not_have_it(
    relay_and_computer, tmp_path, in_transcript, given_again
):
    _app, computer, _goes, _comes = relay_and_computer
    await computer.daemon.delivered_sends.add(("s1", "m1"))
    now = datetime.now(timezone.utc)
    _transcript(tmp_path, ("hello", now - timedelta(hours=2)), *((t, now + timedelta(seconds=s)) for t, s in in_transcript))
    await computer.stop()
    await computer.start()
    await computer.talk()

    # Twice at once: the phone sends it again when the computer is back, and the first copy may only have been slow.
    action = {"kind": "send_message", "session_id": "s1", "text": "fix it", "client_action_id": "m1"}
    await asyncio.gather(*(computer.daemon._dispatch_action(None, dict(action)) for _ in range(2)))
    await computer.daemon._dispatch_action(None, action)

    await asyncio.sleep(0.1)
    assert computer.given == int(given_again)
