"""What a session does reaches the relay exactly once, whatever happens to the connection in between."""
from __future__ import annotations

import asyncio
import contextlib
import json
import time

import psycopg
import pytest

from companion import daemon as daemon_module
from companion import e2ee, event_outbox, sealed_link
from companion.config import CompanionConfig, save_config
from companion.daemon import CompanionDaemon
from companion.event_outbox import EventOutbox
from companion.keyring import Keyring
from companion.open_turns import OpenTurn
from companion.sealed_link import SealedLink
from companion.tests.test_daemon import (
    _fake_sdk_adapter,
    _fast_config,
    _free_port,
    _start_server,
    _stop_daemon,
    _stop_server,
    _test_observe_adapter,
    _wait_until,
)
from relay import auth
from relay.app import create_app

COMPUTER_ID = "computer-1"


class Socket:
    """A connection that records what is written to it, and can be dead without saying so until the write fails."""

    def __init__(self, dead: bool = False):
        self.dead = dead
        self.sent: list[dict] = []

    async def send(self, text):
        if self.dead:
            raise ConnectionResetError
        self.sent.append(json.loads(text))


@pytest.fixture
def keyring(tmp_path):
    path = str(tmp_path / "session_registry.db")
    config = CompanionConfig(relay_url="wss://relay.example/ws/companion", device_token="token")
    save_config(path, config)
    keyring = Keyring(config, path)
    keyring.set_computer_id(COMPUTER_ID)
    return keyring


def _message(text: str, session_id: str = "s1", **fields) -> str:
    event = {"session_id": session_id, "event_id": 0, "type": "assistant_message", "timestamp": "now",
             "data": {"text": text}, **fields}
    return json.dumps({"token": "token", "type": "event", "event": event})


def _text(keyring, event) -> str:
    epoch = next(e for e in keyring._epochs() if e["n"] == event["data"]["sealed"]["e"])
    header = [keyring.computer_id, event["session_id"], event["type"], None, event["data"].get("push"), epoch["n"]]
    body = e2ee.open_sealed(
        e2ee.b64decode(epoch["k"]), "event", event["session_id"], header, event["data"]["sealed"]
    )
    return json.loads(body)["data"]["text"]


def _stored(wire: dict, event_id: int = 1) -> dict:
    return {"type": "ack", "device_id": COMPUTER_ID, "event_id": event_id, "ref": wire["ref"]}


async def test_an_unconfirmed_event_is_sent_again_unchanged_on_the_next_connection(keyring):
    outbox = EventOutbox()
    first = SealedLink(Socket(), keyring, outbox)
    await first.send(_message("one"))
    await first.send(_message("two"))
    one, two = first.ws.sent
    await first.receive(_stored(one))

    second = SealedLink(Socket(), keyring, outbox)
    await second.resend_unconfirmed()

    # The same sealed text, so a phone that had it already recognises its sequence number.
    assert second.ws.sent == [two]
    await second.receive(_stored(two))
    assert len(outbox) == 0


async def test_an_event_whose_write_failed_is_kept(keyring):
    outbox = EventOutbox()
    with pytest.raises(ConnectionResetError):
        await SealedLink(Socket(dead=True), keyring, outbox).send(_message("one"))

    link = SealedLink(Socket(), keyring, outbox)
    await link.resend_unconfirmed()

    assert [_text(keyring, w["event"]) for w in link.ws.sent] == ["one"]


async def test_new_events_wait_for_the_ones_being_sent_again(keyring):
    outbox = EventOutbox()
    await SealedLink(Socket(), keyring, outbox).send(_message("one"))
    link = SealedLink(Socket(), keyring, outbox)

    sending = asyncio.create_task(link.send(_message("two")))
    await asyncio.sleep(0)
    assert link.ws.sent == []
    await link.resend_unconfirmed()
    await sending

    assert [_text(keyring, w["event"]) for w in link.ws.sent] == ["one", "two"]


async def test_an_event_cancelled_while_it_waits_is_not_lost(keyring):
    outbox = EventOutbox()
    await SealedLink(Socket(), keyring, outbox).send(_message("one"))
    link = SealedLink(Socket(), keyring, outbox)
    sending = asyncio.create_task(link.send(_message("two")))
    await asyncio.sleep(0)
    sending.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await sending

    later = SealedLink(Socket(), keyring, outbox)
    await later.resend_unconfirmed()

    assert [_text(keyring, w["event"]) for w in later.ws.sent] == ["one", "two"]


async def test_the_token_in_use_now_goes_with_an_event_sent_again(keyring):
    outbox = EventOutbox()
    await SealedLink(Socket(), keyring, outbox).send(_message("one"))
    keyring.config.device_token = "replacement"

    link = SealedLink(Socket(), keyring, outbox)
    await link.resend_unconfirmed()

    assert link.ws.sent[0]["token"] == "replacement"


@pytest.mark.parametrize("fields", [{"transient": True}, {"session_id": "_projects"}])
async def test_an_answer_only_a_phone_looking_now_wants_is_not_kept(keyring, fields):
    outbox = EventOutbox()
    link = SealedLink(Socket(), keyring, outbox)
    await link.send(_message("listing", **fields))

    assert len(link.ws.sent) == 1 and "ref" not in link.ws.sent[0]
    assert len(outbox) == 0


@pytest.mark.parametrize("detail", ["malformed_event", "unsealed_event", "plan_limit"])
async def test_an_event_the_relay_will_never_take_is_not_sent_for_ever(keyring, detail):
    outbox = EventOutbox()
    link = SealedLink(Socket(), keyring, outbox)
    await link.send(_message("one"))
    await link.receive({"type": "error", "detail": detail, "ref": link.ws.sent[0]["ref"]})
    assert len(outbox) == 0


async def test_an_event_the_relay_was_too_busy_for_is_sent_again(keyring, monkeypatch):
    monkeypatch.setattr(sealed_link, "BUSY_RETRY_SECONDS", 0.01)
    link = SealedLink(Socket(), keyring)
    await link.send(_message("one"))
    await link.receive({"type": "error", "detail": "event_rate_limited", "ref": link.ws.sent[0]["ref"]})
    await _wait_until(lambda: len(link.ws.sent) == 2)
    assert link.ws.sent[0] == link.ws.sent[1]


def _busy(wire: dict) -> dict:
    return {"type": "error", "detail": "event_rate_limited", "ref": wire["ref"]}


def _texts(keyring, socket) -> list[str]:
    return [_text(keyring, wire["event"]) for wire in socket.sent]


async def test_only_so_much_is_on_its_way_without_an_answer(keyring, monkeypatch):
    monkeypatch.setattr(sealed_link, "MAX_UNANSWERED_EVENTS", 3)
    link = SealedLink(Socket(), keyring)
    sending = [asyncio.create_task(link.send(_message(f"m{n}"))) for n in range(5)]
    await asyncio.sleep(0.01)
    assert _texts(keyring, link.ws) == ["m0", "m1", "m2"]

    await link.receive(_stored(link.ws.sent[1]))
    await asyncio.sleep(0.01)
    assert _texts(keyring, link.ws) == ["m0", "m1", "m2", "m3"]

    await link.receive(_stored(link.ws.sent[0]))
    await asyncio.gather(*sending)
    assert _texts(keyring, link.ws)[-1] == "m4"


async def test_large_events_count_by_their_size_and_one_may_always_go(keyring, monkeypatch):
    monkeypatch.setattr(sealed_link, "MAX_UNANSWERED_CHARS", 5000)
    link = SealedLink(Socket(), keyring)
    sending = [asyncio.create_task(link.send(_message(size * "x"))) for size in (9000, 1)]
    await asyncio.sleep(0.01)
    assert len(link.ws.sent) == 1

    await link.receive(_stored(link.ws.sent[0]))
    await asyncio.gather(*sending)
    assert len(link.ws.sent) == 2


async def test_what_was_left_unconfirmed_goes_in_the_same_portions(keyring, monkeypatch):
    monkeypatch.setattr(sealed_link, "MAX_UNANSWERED_EVENTS", 2)
    outbox = EventOutbox()
    for n in range(3):
        outbox.add({"session_id": "s1", "n": n})
    link = SealedLink(Socket(), keyring, outbox)
    resending = asyncio.create_task(link.resend_unconfirmed())
    await asyncio.sleep(0.01)
    assert [wire["event"]["n"] for wire in link.ws.sent] == [0, 1]
    await link.receive(_stored(link.ws.sent[0]))
    await resending
    assert [wire["event"]["n"] for wire in link.ws.sent] == [0, 1, 2]


async def test_a_question_does_not_wait_behind_another_sessions_backlog(keyring, monkeypatch):
    monkeypatch.setattr(sealed_link, "MAX_UNANSWERED_EVENTS", 5)
    link = SealedLink(Socket(), keyring)

    async def long_session():
        for n in range(500):
            await link.send(_message(f"old {n}", "busy"))

    backlog = asyncio.create_task(long_session())
    await asyncio.sleep(0.01)
    question = asyncio.create_task(link.send(_message("question", "other")))
    answered = 0
    while not question.done():
        await asyncio.sleep(0)
        if answered < len(link.ws.sent):
            await link.receive(_stored(link.ws.sent[answered]))
            answered += 1

    assert len(link.ws.sent) <= 7
    # In its own session the order holds.
    old = [text for text in _texts(keyring, link.ws) if text != "question"]
    assert old == [f"old {n}" for n in range(len(old))]
    backlog.cancel()


async def test_what_waited_goes_by_turns_so_a_question_is_not_behind_another_sessions_backlog(keyring):
    outbox, first = EventOutbox(), Socket(dead=True)
    link = SealedLink(first, keyring, outbox)
    for session_id, text in [*(("busy", f"b{n}") for n in range(50)), ("asks", "a question"), ("asks", "and more")]:
        with contextlib.suppress(ConnectionResetError):
            await link.send(_message(text, session_id))
    link.ended()

    second = Socket()
    await SealedLink(second, keyring, outbox).resend_unconfirmed()

    order = [_text(keyring, message["event"]) for message in second.sent]
    assert order[:4] == ["b0", "a question", "b1", "and more"]
    assert [text for text in order if text.startswith("b")] == [f"b{n}" for n in range(50)]


async def test_an_answer_a_phone_waits_for_goes_out_whatever_else_waits(keyring, monkeypatch):
    monkeypatch.setattr(sealed_link, "MAX_UNANSWERED_EVENTS", 1)
    link = SealedLink(Socket(), keyring)
    await link.send(_message("one"))
    waiting = asyncio.create_task(link.send(_message("two")))
    await asyncio.wait_for(link.send(_message("listing", transient=True)), timeout=1)
    assert _texts(keyring, link.ws) == ["one", "listing"]
    waiting.cancel()


async def test_after_a_refusal_everything_behind_it_goes_again_in_order_before_anything_new(keyring, monkeypatch):
    monkeypatch.setattr(sealed_link, "BUSY_RETRY_SECONDS", 0.02)
    link = SealedLink(Socket(), keyring)
    for text in ("one", "two", "three"):
        await link.send(_message(text))
    one, two, three = link.ws.sent
    await link.receive(_stored(one))
    await link.receive(_busy(two))
    # Offered once although it cannot be stored either: the relay tells phones of a request it could not store.
    await link.send(_message("four"))
    four = link.ws.sent[-1]
    for wire in (three, four):
        await link.receive(_busy(wire))
    link.ws.sent.clear()

    await _wait_until(lambda: len(link.ws.sent) == 1)
    later = asyncio.create_task(link.send(_message("five")))
    await asyncio.sleep(0.05)
    assert link.ws.sent == [two]  # whether the relay takes events again is found out with one
    await link.receive(_stored(two))
    await later
    assert _texts(keyring, link.ws) == ["two", "three", "four", "five"]


async def test_a_relay_that_stores_nothing_is_asked_less_and_less_often(keyring, monkeypatch):
    monkeypatch.setattr(sealed_link, "BUSY_RETRY_SECONDS", 0.02)
    link = SealedLink(Socket(), keyring)
    await link.send(_message("one"))
    answered = 0
    for _ in range(40):
        if answered < len(link.ws.sent):
            await link.receive(_busy(link.ws.sent[answered]))
            answered += 1
        await asyncio.sleep(0.01)
    # At 20, 60, 140 and 300 ms; every 20 ms would be up to twenty times.
    assert 3 <= len(link.ws.sent) <= 6


async def test_a_refused_event_keeps_its_place_for_the_next_connection(keyring):
    outbox = EventOutbox()
    first = SealedLink(Socket(), keyring, outbox)
    await first.send(_message("one"))
    await first.send(_message("two"))
    await first.receive(_busy(first.ws.sent[0]))
    first.ended()

    second = SealedLink(Socket(), keyring, outbox)
    await second.resend_unconfirmed()

    assert _texts(keyring, second.ws) == ["one", "two"]


async def test_a_relay_that_does_not_know_refs_confirms_events_in_order(keyring):
    outbox = EventOutbox()
    link = SealedLink(Socket(), keyring, outbox)
    for text in ("one", "two", "three"):
        await link.send(_message(text))

    await link.receive({"type": "ack", "device_id": COMPUTER_ID})  # a heartbeat's
    await link.receive({"type": "ack", "device_id": COMPUTER_ID, "event_id": 1})
    await link.receive({"type": "error", "detail": "plan_limit"})

    assert [_text(keyring, event) for _ref, event in outbox.waiting()] == ["three"]


class Tunnel:
    """The network between the computer and the relay. `swallow` is a link that died unnoticed: what the computer
    writes is accepted and goes nowhere. `deafen` loses only the relay's answers."""

    def __init__(self, relay_port: int):
        self.relay_port, self.port = relay_port, _free_port()
        self.swallow = self.deafen = False
        self.writers: list[asyncio.StreamWriter] = []

    async def start(self):
        self.server = await asyncio.start_server(self._handle, "127.0.0.1", self.port)

    async def _handle(self, reader, writer):
        relay_reader, relay_writer = await asyncio.open_connection("127.0.0.1", self.relay_port)
        self.writers += [writer, relay_writer]

        async def pump(source, sink, lost):
            with contextlib.suppress(OSError):
                while chunk := await source.read(65536):
                    if not lost():
                        sink.write(chunk)
                        await sink.drain()
            sink.close()

        await asyncio.gather(
            pump(reader, relay_writer, lambda: self.swallow),
            pump(relay_reader, writer, lambda: self.swallow or self.deafen),
        )

    def cut(self):
        self.swallow = self.deafen = False
        for writer in self.writers:
            writer.transport.abort()
        self.writers.clear()

    async def stop(self):
        self.cut()
        self.server.close()
        await self.server.wait_closed()


@contextlib.asynccontextmanager
async def _running(tmp_path, pg_url):
    app = create_app(pg_url)
    _computer_id, token = auth.bootstrap_companion_device(app.state.db)
    port = _free_port()
    server = await _start_server(app, port)
    tunnel = Tunnel(port)
    await tunnel.start()
    adapter, clients = _fake_sdk_adapter()
    config_path = str(tmp_path / "companion_config.db")
    config = _fast_config(tunnel.port, token)
    save_config(config_path, config)
    daemon = CompanionDaemon(
        config,
        sdk_adapter=adapter,
        observe_adapter=_test_observe_adapter(tmp_path),
        recents_path=str(tmp_path / "recent_projects.json"),
        config_path=config_path,
        session_registry_path=str(tmp_path / "session_registry.db"),
    )
    task = asyncio.create_task(daemon.run())
    try:
        await _wait_until(lambda: daemon.state == "connected", timeout=5)
        await adapter.connect("session-1", cwd=str(tmp_path))
        session = adapter._sessions["session-1"]
        session.emit("assistant_message", text="before")
        await _wait_until(lambda: _messages_in_relay(app, daemon, "session-1") == ["before"], timeout=5)
        await _wait_until(lambda: len(daemon.event_outbox) == 0)
        yield app, daemon, tunnel, session
    finally:
        await _stop_daemon(daemon, task)
        await tunnel.stop()
        await _stop_server(server)


def _messages_in_relay(app, daemon, session_id) -> list[str]:
    rows = app.state.db.query_all(
        "SELECT session_id, type, data FROM replay_events WHERE session_id = ? ORDER BY event_id", (session_id,)
    )
    texts = []
    for row in rows:
        event = {**row, "data": json.loads(row["data"])}
        with contextlib.suppress(KeyError, StopIteration, Exception):
            texts.append(_text(daemon.keyring, event))
    return texts


async def test_events_written_to_a_dead_connection_arrive_after_the_reconnect(tmp_path, pg_url):
    async with _running(tmp_path, pg_url) as (app, daemon, tunnel, session):
        tunnel.swallow = True
        for n in range(20):
            session.emit("assistant_message", text=f"lost {n}")
        await asyncio.sleep(0.1)
        tunnel.cut()
        session.emit("assistant_message", text="after")

        expected = ["before", *(f"lost {n}" for n in range(20)), "after"]
        await _wait_until(lambda: len(_messages_in_relay(app, daemon, session.session_id)) >= 22, timeout=5)
        assert _messages_in_relay(app, daemon, session.session_id) == expected
        await _wait_until(lambda: len(daemon.event_outbox) == 0)


async def test_events_whose_confirmation_was_lost_are_stored_once(tmp_path, pg_url):
    async with _running(tmp_path, pg_url) as (app, daemon, tunnel, session):
        tunnel.deafen = True
        for n in range(5):
            session.emit("assistant_message", text=f"m{n}")
        await _wait_until(lambda: len(_messages_in_relay(app, daemon, session.session_id)) == 6, timeout=5)
        assert len(daemon.event_outbox) == 5
        tunnel.cut()

        await _wait_until(lambda: len(daemon.event_outbox) == 0, timeout=5)
        assert _messages_in_relay(app, daemon, session.session_id) == ["before", *(f"m{n}" for n in range(5))]


async def test_a_long_backlog_does_not_end_the_connection(tmp_path, pg_url, monkeypatch):
    """The relay reads on only once it has stored what it read, and the answer to a keepalive ping waits as long."""
    monkeypatch.setattr(sealed_link, "MAX_UNANSWERED_EVENTS", 20)
    connect = daemon_module.websockets.connect
    monkeypatch.setattr(
        daemon_module.websockets,
        "connect",
        lambda *args, **options: connect(*args, **{**options, "ping_interval": 0.5, "ping_timeout": 0.5}),
    )
    async with _running(tmp_path, pg_url) as (app, daemon, _tunnel, session):
        cache, append = app.state.event_cache, app.state.event_cache.append

        def slowly(*args):
            time.sleep(0.005)
            return append(*args)

        monkeypatch.setattr(cache, "append", slowly)
        connections = daemon.connect_attempts
        for n in range(400):
            session.emit("assistant_message", text=f"m{n}")

        await _wait_until(
            lambda: app.state.db.query_one("SELECT COUNT(*) AS n FROM replay_events")["n"] >= 401, timeout=20
        )
        assert daemon.connect_attempts == connections


async def test_events_a_full_database_refused_are_stored_in_order_on_the_same_connection(tmp_path, pg_url, monkeypatch):
    monkeypatch.setattr(sealed_link, "BUSY_RETRY_SECONDS", 0.05)
    monkeypatch.setattr(event_outbox, "MAX_CONNECTIONS_PER_EVENT", 1)
    async with _running(tmp_path, pg_url) as (app, daemon, _tunnel, session):
        cache, append, connections = app.state.event_cache, app.state.event_cache.append, daemon.connect_attempts

        def full(*_args):
            raise psycopg.errors.DiskFull("no space left")

        monkeypatch.setattr(cache, "append", full)
        for n in range(10):
            session.emit("assistant_message", text=f"full {n}")
        await asyncio.sleep(0.3)
        monkeypatch.setattr(cache, "append", append)
        session.emit("assistant_message", text="after")

        expected = ["before", *(f"full {n}" for n in range(10)), "after"]
        await _wait_until(lambda: len(_messages_in_relay(app, daemon, session.session_id)) == len(expected), timeout=5)
        assert _messages_in_relay(app, daemon, session.session_id) == expected
        assert daemon.connect_attempts == connections


async def test_events_a_failing_database_refused_are_stored_once_it_is_back(tmp_path, pg_url, monkeypatch):
    async with _running(tmp_path, pg_url) as (app, daemon, _tunnel, session):
        cache, append = app.state.event_cache, app.state.event_cache.append

        def broken(*_args):
            raise OSError("the database is not there")

        monkeypatch.setattr(cache, "append", broken)
        session.emit("assistant_message", text="during")
        await asyncio.sleep(0.2)
        monkeypatch.setattr(cache, "append", append)

        await _wait_until(lambda: _messages_in_relay(app, daemon, session.session_id) == ["before", "during"], timeout=5)
        await _wait_until(lambda: len(daemon.event_outbox) == 0)


async def test_an_event_that_can_never_be_stored_does_not_block_the_computer_for_good(tmp_path, pg_url, monkeypatch):
    """Whatever the relay does with it (here it fails every time), one event must not keep all the others from
    arriving: they wait behind it on every new connection."""
    async with _running(tmp_path, pg_url) as (app, daemon, _tunnel, session):
        cache, append, poison = app.state.event_cache, app.state.event_cache.append, []

        def store(account_id, device_id, event, data=None):
            nonce = event["data"]["sealed"]["n"]
            if not poison:
                poison.append(nonce)
            if nonce == poison[0]:
                raise RuntimeError("this one always fails")
            return append(account_id, device_id, event, data)

        monkeypatch.setattr(cache, "append", store)
        for text in ("poison", "one", "two"):
            session.emit("assistant_message", text=text)

        await _wait_until(lambda: _messages_in_relay(app, daemon, session.session_id) == ["before", "one", "two"], timeout=10)
        await _wait_until(lambda: len(daemon.event_outbox) == 0)


async def test_only_an_event_that_ends_connection_after_connection_is_given_up(keyring, monkeypatch):
    monkeypatch.setattr(event_outbox, "MAX_CONNECTIONS_PER_EVENT", 3)
    outbox = EventOutbox()
    first = SealedLink(Socket(), keyring, outbox)
    await first.send(_message("one"))
    await first.send(_message("two"))
    first.ended()
    SealedLink(Socket(), keyring, outbox).ended()  # over before anything was written to it
    second = SealedLink(Socket(), keyring, outbox)
    await second.resend_unconfirmed()
    second.ended()
    assert len(outbox) == 2

    third = SealedLink(Socket(), keyring, outbox)
    await third.resend_unconfirmed()
    third.ended()

    assert [_text(keyring, event) for _ref, event in outbox.waiting()] == ["two"]
    fourth = SealedLink(Socket(), keyring, outbox)
    await fourth.resend_unconfirmed()
    fourth.ended()
    assert len(outbox) == 1  # the count starts over for the next one


def test_a_refusal_that_names_no_event_is_not_taken_for_the_oldest_one_waiting():
    """The relay names the event it answers about. One it does not name was never kept here."""
    outbox = EventOutbox()
    first, second = outbox.add({"type": "content"}), outbox.add({"type": "content"})
    outbox.settle({"type": "ack", "event_id": 1, "ref": first})

    outbox.settle({"type": "error", "detail": "malformed_event"})

    assert [ref for ref, _event in outbox.waiting()] == [second]


async def test_a_sender_that_waits_for_its_turn_is_let_go_when_the_connection_ends(keyring):
    outbox = EventOutbox()
    dead = SealedLink(Socket(dead=True), keyring, outbox)
    with contextlib.suppress(ConnectionResetError):
        await dead.send(_message("one"))
    behind = SealedLink(Socket(dead=True), keyring, outbox)
    sending = asyncio.create_task(behind.send(_message("two")))
    await asyncio.sleep(0)

    behind.ended()

    with pytest.raises(ConnectionResetError):
        await asyncio.wait_for(sending, timeout=1)
    assert len(outbox) == 2


async def test_what_a_restart_ended_is_told_once_even_if_the_connection_fails_half_way(keyring, tmp_path):
    daemon = CompanionDaemon(keyring.config, config_path=keyring.path, recents_path=str(tmp_path / "recents.json"),
                             observe_adapter=_test_observe_adapter(tmp_path))
    daemon._left_open = [OpenTurn("s1", "claude_code", turn_open=True, requests=["r1"]), OpenTurn("s2", "codex")]
    failing = SealedLink(Socket(dead=True), keyring, daemon.event_outbox)
    with pytest.raises(ConnectionResetError):
        await daemon._close_left_open(failing)

    link = SealedLink(Socket(), keyring, daemon.event_outbox)
    await link.resend_unconfirmed()
    await daemon._close_left_open(link)

    told = [(m["event"]["session_id"], m["event"]["type"]) for m in link.ws.sent]
    assert told == [("s1", "permission_resolved"), ("s1", "error"), ("s2", "session_ended")]
