"""A computer follows the relay to a new address when a phone it trusts says so, and in no other case. Real relays that
share a database, a real daemon and really sealed commands."""
from __future__ import annotations

import asyncio
import contextlib
import json
import socket
import sqlite3

import pytest
import uvicorn
import websockets

from companion import e2ee
from companion.actions import relay_move
from companion.adapters.observe_adapter import ObserveAdapter
from companion.config import CompanionConfig, load_config, save_config
from companion.daemon import CompanionDaemon
from e2e.phone_keys import PhoneKeys
from relay import auth
from relay.app import create_app
from relay.settings import RelaySettings


async def _until(condition, seconds: float = 5.0) -> None:
    async with asyncio.timeout(seconds):
        while not condition():
            await asyncio.sleep(0.01)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@contextlib.asynccontextmanager
async def _serving(app):
    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    task = asyncio.create_task(server.serve())
    await _until(lambda: server.started)
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        await task


class Relays:
    """The old relay and the new one."""

    def __init__(self, old_app, old, new_app, new):
        self.old_app, self.old, self.new_app, self.new = old_app, old, new_app, new


@pytest.fixture
async def relays(pg_url):
    old_app, new_app = create_app(pg_url), create_app(pg_url)
    async with _serving(old_app) as old, _serving(new_app) as new:
        yield Relays(old_app, old, new_app, new)


class Computer:
    def __init__(self, daemon, path, device_id, account_id, phones):
        self.daemon, self.path, self.id, self.account_id = daemon, path, device_id, account_id
        # The logins of the account's phones, from before the computer connected: it stops trusting any that the relay
        # does not name then.
        self.phones = phones

    def is_at(self, app) -> bool:
        return self.id in app.state.registry.connected_companion_ids()

    def saved(self) -> CompanionConfig:
        return load_config(self.path)


class Phone:
    """A phone of the computer's account that the computer trusts, connected to the old relay."""

    def __init__(self, ws, token, keys, computer_id):
        self.ws, self.token, self.keys, self.computer_id = ws, token, keys, computer_id

    def command(self, url, move) -> str:
        action = {"kind": "use_relay", "device_id": self.computer_id, "url": url, "move": move}
        return json.dumps({"token": self.token, "type": "action", "action": self.keys.seal_action(action)})

    async def tell(self, url, move) -> dict:
        """Sends the command and returns what the computer says to it."""
        await self.ws.send(self.command(url, move))
        return await self.answer()

    async def answer(self) -> dict:
        async with asyncio.timeout(5):
            while True:
                message = json.loads(await self.ws.recv())
                event = self.keys.open_event(message["event"]) if message["type"] == "event" else None
                if event is not None and event["type"] == "relay_move":
                    return event["data"]


@pytest.fixture
async def computer(relays, tmp_path):
    db = relays.old_app.state.db
    computer_id, token = auth.create_device(db, "companion")
    account_id = auth.authenticate(db, token).account_id
    # Pro, because a free account's second phone is paused.
    db.execute(
        "INSERT INTO owner_grants (account_id, until, revoked_at, created_at, note) VALUES (?, NULL, NULL, ?, ?)",
        (account_id, "2026-12-27T00:00:00+00:00", "test"),
    )
    phones = [auth.create_device(db, "phone", account_id=account_id) for _ in range(2)]
    path = str(tmp_path / "session_registry.db")
    save_config(
        path,
        CompanionConfig(
            relay_url=relays.old.replace("http", "ws") + "/ws/companion", device_token=token,
            reconnect_initial_delay=0.01, reconnect_max_delay=0.02,
        ),
    )
    daemon = CompanionDaemon(
        load_config(path), config_path=path,
        observe_adapter=ObserveAdapter(projects_dir=str(tmp_path / "projects")),
        recents_path=str(tmp_path / "recents.json"),
    )
    running = asyncio.create_task(daemon.run())
    this = Computer(daemon, path, computer_id, account_id, phones)
    await _until(lambda: this.is_at(relays.old_app))
    yield this
    daemon.stop()
    await asyncio.wait_for(running, timeout=5)


@contextlib.asynccontextmanager
async def _phone(relays, computer, base=None):
    phone_id, token = computer.phones.pop()
    keys = PhoneKeys(phone_id)
    keyring = computer.daemon.keyring
    keyring.trust(phone_id, keys.keys.public)
    epochs = {epoch["n"]: e2ee.b64decode(epoch["k"]) for epoch in keyring._epochs()}
    keys.computers[computer.id] = {"public": keyring.public_key, "epochs": epochs}
    async with websockets.connect((base or relays.old).replace("http", "ws") + "/ws/phone", close_timeout=1) as ws:
        await ws.send(json.dumps({"token": token, "version": "1.4.0"}))
        assert json.loads(await ws.recv())["type"] == "ack"
        yield Phone(ws, token, keys, computer.id)


@pytest.fixture
async def phone(relays, computer):
    async with _phone(relays, computer) as this:
        yield this


async def test_the_computer_moves_and_keeps_its_login_keys_and_phones(relays, computer, phone):
    before = computer.saved()

    assert await phone.tell(relays.new, 2) == {"moved": True, "reason": None}
    await _until(lambda: computer.is_at(relays.new_app))

    assert not computer.is_at(relays.old_app)
    after = computer.saved()
    assert after.relay_url == relays.new.replace("http", "ws") + "/ws/companion" and after.relay_move == 2
    after.relay_url, after.relay_move = before.relay_url, before.relay_move
    assert after == before
    assert before.e2ee_private_key and phone.keys.phone_id in before.e2ee_phones


@contextlib.asynccontextmanager
async def _not_a_relay():
    async def answer(reader, writer):
        await reader.readuntil(b"\r\n\r\n")
        writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nhi")
        await writer.drain()
        writer.close()

    server = await asyncio.start_server(answer, "127.0.0.1", 0)
    async with server:
        yield f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}"


async def _stays(computer, relays, phone, url, move, reason) -> None:
    attempts, before = computer.daemon.connect_attempts, computer.saved()

    assert await phone.tell(url, move) == {"moved": False, "reason": reason}

    await asyncio.sleep(0.1)
    assert computer.is_at(relays.old_app) and computer.daemon.connect_attempts == attempts
    assert computer.saved() == before == computer.daemon.config


async def test_a_wrong_address_changes_nothing_and_the_phone_is_told_why(relays, computer, phone):
    await _stays(computer, relays, phone, f"http://127.0.0.1:{_free_port()}", 1, "unreachable")
    async with _not_a_relay() as website:
        await _stays(computer, relays, phone, website, 1, "unreachable")
    for unusable in ("http://relay.example", "ftp://relay.example", "https://", "", None, 7, ["https://relay.example"]):
        await _stays(computer, relays, phone, unusable, 1, "bad_address")

    # None of it stands in the way of the right one, which has the same number.
    assert (await phone.tell(relays.new, 1))["moved"] is True


async def test_a_relay_that_does_not_know_this_login_is_not_the_new_one(relays, computer, phone, pg_url):
    stranger = create_app(pg_url)
    # Stands in for another database: this one says the login is another computer's.
    original = auth.authenticate_with_plan_stamp
    async with _serving(stranger) as url:
        def elsewhere(db, token, **kwargs):
            return (None, None) if db is stranger.state.db else original(db, token, **kwargs)

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(auth, "authenticate_with_plan_stamp", elsewhere)
            await _stays(computer, relays, phone, url, 1, "login_unknown")


async def test_a_relay_that_takes_it_for_another_computer_is_not_the_new_one(relays, computer, phone):
    async def answer(ws):
        await ws.recv()
        await ws.send(json.dumps({"type": "ack", "device_id": "someone-else"}))

    async with websockets.serve(answer, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        await _stays(computer, relays, phone, f"http://127.0.0.1:{port}", 1, "login_unknown")


async def test_a_relay_that_would_refuse_this_version_is_not_moved_to(relays, computer, phone, pg_url):
    async with _serving(create_app(pg_url, RelaySettings(min_supported_companion_version="99.0.0"))) as url:
        await _stays(computer, relays, phone, url, 1, "too_old")


async def test_a_relay_that_never_answers_is_given_up(relays, computer, phone, monkeypatch):
    monkeypatch.setattr(relay_move, "TRIAL_SECONDS", 0.2)

    async def silent(ws):
        await ws.wait_closed()

    async with websockets.serve(silent, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        await _stays(computer, relays, phone, f"http://127.0.0.1:{port}", 1, "unreachable")


async def test_an_address_that_cannot_be_saved_is_not_used(relays, computer, phone, monkeypatch):
    def full(*args, **kwargs):
        raise sqlite3.OperationalError("database or disk is full")

    monkeypatch.setattr(relay_move, "update_config_field", full)
    await _stays(computer, relays, phone, relays.new, 1, "not_saved")


async def test_an_old_command_cannot_send_a_computer_back(relays, computer, phone):
    there = phone.command(relays.new, 1)
    await phone.ws.send(there)
    assert (await phone.answer())["moved"] is True
    await _until(lambda: computer.is_at(relays.new_app))
    # The owner moves the relay back, which is move 2.
    async with _phone(relays, computer, relays.new) as other:
        assert (await other.tell(relays.old, 2))["moved"] is True
    await _until(lambda: computer.is_at(relays.old_app))

    # The first command again, as a relay could repeat it: it has run, so nothing answers.
    await phone.ws.send(there)
    # And a new one from a phone whose app knows only the first move.
    assert await phone.tell(relays.new, 1) == {"moved": False, "reason": "older_move"}

    await asyncio.sleep(0.1)
    assert computer.is_at(relays.old_app) and not computer.is_at(relays.new_app)
    assert computer.saved().relay_move == 2


@pytest.mark.parametrize("number", [None, True, "3", 1.0])
async def test_a_move_without_a_number_is_refused(relays, computer, phone, number):
    await _stays(computer, relays, phone, relays.new, number, "older_move")


async def test_a_phone_that_was_removed_moves_nothing(relays, computer, phone):
    computer.daemon.keyring.forget(phone.keys.phone_id)

    # Straight to the computer, as a relay that ignores the removal would pass it on.
    wire = {**json.loads(phone.command(relays.new, 1))["action"], "requester_device_id": phone.keys.phone_id}
    await relays.old_app.state.registry.send_to_companion(
        computer.id, computer.account_id, {"type": "action", "action": wire}
    )

    await asyncio.sleep(0.3)
    assert computer.is_at(relays.old_app) and computer.saved().relay_move == 0


async def test_a_paused_computer_can_be_told_once_the_old_relay_allows_more_computers(relays, computer, phone):
    """What docs/OPERATOR.md has the owner set on the old relay: a free account's further computers take no commands."""
    db = relays.old_app.state.db
    auth.create_device(db, "companion", account_id=computer.account_id)
    db.execute("UPDATE devices SET created_at = '2026-01-01' WHERE kind = 'companion' AND device_id != ?", (computer.id,))
    db.execute("DELETE FROM owner_grants")
    db.execute("UPDATE devices SET created_at = '2026-01-01' WHERE device_id = ?", (phone.keys.phone_id,))
    await relays.old_app.state.gateway.notify_plan_changed(computer.account_id)
    await phone.ws.send(phone.command(relays.new, 1))
    async with asyncio.timeout(5):
        while (refused := json.loads(await phone.ws.recv()))["type"] != "error":
            pass
    assert refused["detail"] == "plan_limit"

    relays.old_app.state.settings.free_computers = 100
    await relays.old_app.state.gateway.notify_plan_changed(computer.account_id)
    assert (await phone.tell(relays.new, 1))["moved"] is True
    await _until(lambda: computer.is_at(relays.new_app))


async def test_two_phones_that_say_the_same_move_it_once(relays, computer, phone):
    async with _phone(relays, computer) as second:
        await asyncio.gather(
            phone.ws.send(phone.command(relays.new, 1)), second.ws.send(second.command(relays.new, 1))
        )
        await _until(lambda: computer.is_at(relays.new_app))
        await asyncio.sleep(0.3)
    assert computer.is_at(relays.new_app) and computer.daemon.state == "connected"


async def test_a_connection_begun_just_before_the_address_was_saved_is_given_up_too(relays, computer, phone):
    """The computer connected to the old address while the new one was being saved, so it is connected to one and has the
    other on record."""
    computer.daemon.config.relay_url = relays.new.replace("http", "ws") + "/ws/companion"

    assert (await phone.tell(relays.new, 1))["moved"] is True
    await _until(lambda: computer.is_at(relays.new_app))
