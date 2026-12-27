"""The daemon's real connection against a relay that accepts only sealed messages, with a phone that has the keys."""
from __future__ import annotations

import asyncio
import base64
import json
import sqlite3

import pytest

from companion import e2ee
from companion.config import CompanionConfig, save_config
from companion.daemon import CompanionDaemon
from companion.keyring import Keyring
from companion.sealed_link import MAX_FRAME_BYTES, SealedLink
from companion.secret_store import SecretStoreError

COMPUTER_ID, PHONE_ID = "computer-1", "phone-1"


class Socket:
    def __init__(self):
        self.sent: list[dict] = []
        self.frames: list[str] = []

    async def send(self, text):
        self.frames.append(text)
        self.sent.append(json.loads(text))


class Phone:
    def __init__(self, computer_public):
        self.keys = e2ee.generate_keypair()
        self.computer_public = computer_public
        self.key = e2ee.pair_key(self.keys.private, computer_public, computer_public, self.keys.public)

    def offer(self, secret):
        proof = e2ee.pairing_proof(secret, self.computer_public, self.keys.public, PHONE_ID)
        return {"type": "key_offer", "from_device_id": PHONE_ID,
                "offer": {"k": e2ee.b64encode(self.keys.public), "p": proof}}

    def epochs(self, grant):
        header = [e2ee.b64encode(self.computer_public), e2ee.b64encode(self.keys.public)]
        body = json.loads(e2ee.open_sealed(self.key, "grant", "", header, grant))
        return {int(n): e2ee.b64decode(k) for n, k in body["epochs"].items()}

    def action(self, action, command_id="c1"):
        header = [COMPUTER_ID, PHONE_ID, None, "other", None, None, None]
        body = {"action": action, "id": command_id, "sent_at": __import__("time").time() * 1000}
        sealed = e2ee.seal(self.key, "action", "", header, json.dumps(body).encode())
        wire = {"device_id": COMPUTER_ID, "requester_device_id": PHONE_ID, "class": "other", "sealed": sealed}
        return {"type": "action", "action": wire}


@pytest.fixture
def link(tmp_path):
    path = str(tmp_path / "session_registry.db")
    config = CompanionConfig(relay_url="wss://relay.example/ws/companion", device_token="token")
    save_config(path, config)
    keyring = Keyring(config, path)
    keyring.set_computer_id(COMPUTER_ID)
    return SealedLink(Socket(), keyring)


def run(coroutine):
    return asyncio.run(coroutine)


def _paired(link):
    phone = Phone(link.keyring.public_key)
    run(link.receive(phone.offer(link.keyring.new_pairing_secret(ttl=300))))
    [grant] = [m for m in link.ws.sent if m["type"] == "key_grant"]
    phone.keys_by_epoch = phone.epochs(grant["grant"])
    link.ws.sent.clear()
    return phone


def _event_message(**data):
    event = {"session_id": "s1", "event_id": 0, "type": "assistant_message", "timestamp": "now", "data": data}
    return json.dumps({"token": "token", "type": "event", "event": event})


def _read_event(phone, wire):
    event = wire["event"]
    data, envelope = event["data"], event["data"]["sealed"]
    header = [COMPUTER_ID, event["session_id"], event["type"], data.get("request_id"), data.get("push"), envelope["e"]]
    return json.loads(
        e2ee.open_sealed(phone.keys_by_epoch[envelope["e"]], "event", event["session_id"], header, envelope)
    )


def test_an_event_leaves_sealed_with_only_the_header_readable(link):
    phone = _paired(link)
    run(link.send(_event_message(text="the secret plan")))

    [wire] = link.ws.sent
    assert wire["event"]["type"] == "content"
    assert set(wire["event"]["data"]) == {"sealed"}
    assert "secret plan" not in link.ws.frames[-1] and "assistant_message" not in link.ws.frames[-1]
    body = _read_event(phone, wire)
    assert (body["type"], body["data"]) == ("assistant_message", {"text": "the secret plan"})


def test_an_event_too_large_for_the_relay_is_shortened_and_still_sent(link):
    phone = _paired(link)
    run(link.send(_event_message(text="x" * (6 * 1024 * 1024), name="kept")))

    assert len(link.ws.frames[-1]) <= MAX_FRAME_BYTES
    body = _read_event(phone, link.ws.sent[0])
    assert body["data"]["name"] == "kept" and body["data"]["text"].endswith("(shortened: too large to send)")


def test_nothing_is_sent_before_the_relay_has_named_this_computer(link):
    link.keyring.config.computer_id = None
    run(link.send(_event_message(text="x")))
    assert link.ws.sent == []


def test_a_command_is_opened_and_stamped_with_what_the_relay_says(link):
    phone = _paired(link)
    wire = phone.action({"kind": "send_message", "text": "go", "plan": "invented", "requester_device_id": "someone"})
    wire["action"]["plan"] = {"tier": "free"}

    message = run(link.receive(wire))

    assert message["action"]["text"] == "go"
    assert message["action"]["requester_device_id"] == PHONE_ID and message["action"]["plan"] == {"tier": "free"}


@pytest.mark.parametrize(
    "message",
    [
        {"type": "action", "action": {"kind": "send_message", "requester_device_id": PHONE_ID}},
        # Nor can the relay say yes to Claude, or have the settings of Claude Code changed.
        {
            "type": "action",
            "action": {
                "kind": "respond_to_permission", "session_id": "s1", "request_id": "r1", "decision": "allow",
                "requester_device_id": PHONE_ID,
            },
        },
        {"type": "action", "action": {"kind": "set_observe_questions", "enabled": True, "requester_device_id": PHONE_ID}},
        {"type": "action", "action": None},
        {"type": "transfer", "from_device_id": PHONE_ID, "transfer": {"kind": "offer", "transfer_id": "t"}},
        {"type": "transfer", "from_device_id": "stranger", "transfer": {"kind": "offer"}},
        {"type": "transfer", "from_device_id": PHONE_ID, "transfer": {"kind": "chunk", "data": "not base64!"}},
    ],
)
def test_readable_or_foreign_messages_are_dropped(link, message):
    _paired(link)
    assert run(link.receive(message)) is None


def test_other_messages_pass_through(link):
    assert run(link.receive({"type": "plan", "tier": "pro"})) == {"type": "plan", "tier": "pro"}


def test_a_file_offer_and_its_chunks_are_sealed_both_ways(link):
    phone = _paired(link)
    offer = {"kind": "offer", "transfer_id": "t1", "size": 5, "name": "private.pdf", "sha256": "ab", "session_id": "s1"}
    chunk = {"kind": "chunk", "transfer_id": "t1", "offset": 0, "data": base64.b64encode(b"hello").decode()}
    for transfer in (offer, chunk):
        run(link.send(json.dumps({"token": "token", "type": "transfer", "device_id": PHONE_ID, "transfer": transfer})))

    sent_offer, sent_chunk = [m["transfer"] for m in link.ws.sent]
    assert set(sent_offer) == {"kind", "transfer_id", "size", "sealed"} and "private.pdf" not in link.ws.frames[0]
    assert set(sent_chunk) == {"kind", "transfer_id", "offset", "data"} and b"hello" not in base64.b64decode(sent_chunk["data"])

    # The phone's own offer and chunk, sealed the same way in the other direction.
    hidden = json.dumps({"name": "photo.jpg", "sha256": "cd", "session_id": "s1"}).encode()
    envelope = e2ee.seal(phone.key, "transfer", "t2", [PHONE_ID, COMPUTER_ID, "t2", "offer", 5, None], hidden)
    incoming = {"kind": "offer", "transfer_id": "t2", "size": 5, "sealed": envelope}
    opened = run(link.receive({"type": "transfer", "from_device_id": PHONE_ID, "transfer": incoming}))
    assert opened["transfer"]["name"] == "photo.jpg" and "sealed" not in opened["transfer"]

    sealed = e2ee.seal(phone.key, "chunk", "t2", [PHONE_ID, COMPUTER_ID, "t2", 0], b"world")
    raw = e2ee.b64decode(sealed["n"]) + e2ee.b64decode(sealed["c"])
    incoming = {"kind": "chunk", "transfer_id": "t2", "offset": 0, "data": base64.b64encode(raw).decode()}
    opened = run(link.receive({"type": "transfer", "from_device_id": PHONE_ID, "transfer": incoming}))
    assert base64.b64decode(opened["transfer"]["data"]) == b"world"


def test_removing_a_phone_sends_the_others_a_new_key(link):
    phone = _paired(link)
    other = e2ee.generate_keypair()
    link.keyring.trust("phone-2", other.public)

    run(link.receive({"type": "phones", "ids": [PHONE_ID]}))

    [message] = link.ws.sent
    assert message["device_id"] == PHONE_ID
    assert len(phone.epochs(message["grant"])) == 2


def test_a_trusted_phone_can_forget_another_and_vouch_for_a_new_one(link):
    phone = _paired(link)
    newcomer = e2ee.generate_keypair()

    run(link.receive(phone.action({"kind": "trust_phone", "phone_id": "phone-3",
                                   "key": e2ee.b64encode(newcomer.public)}, "v1")))
    assert link.keyring.phone_ids() == [PHONE_ID, "phone-3"]

    run(link.receive(phone.action({"kind": "forget_phone", "phone_id": "phone-3"}, "v2")))
    assert link.keyring.phone_ids() == [PHONE_ID]


def test_an_offer_without_proof_is_answered_with_no_grant(link):
    phone = Phone(link.keyring.public_key)
    run(link.receive(phone.offer(bytes(16))))

    assert link.ws.sent == [{"token": "token", "type": "key_grant", "device_id": PHONE_ID, "grant": None}]


def test_every_connection_sends_the_current_keys_to_the_trusted_phones(link, tmp_path):
    phone = _paired(link)
    daemon = CompanionDaemon(
        link.keyring.config, config_path=link.keyring.path, status_socket_path=str(tmp_path / "s")
    )
    daemon.keyring = link.keyring
    daemon._stop_event.set()

    run(daemon._rotate_keys_loop(link))

    [message] = link.ws.sent
    assert message["type"] == "key_grant" and message["device_id"] == PHONE_ID
    assert phone.epochs(message["grant"])


async def test_a_command_that_cannot_be_recorded_is_dropped_and_the_next_one_works(link, tmp_path, monkeypatch):
    """Recording a command's id is what stops it running twice, so with the disk full it must not run. The daemon, and
    every session it runs, must outlive that."""
    phone = Phone(link.keyring.public_key)
    await link.receive(phone.offer(link.keyring.new_pairing_secret(ttl=300)))
    daemon = CompanionDaemon(
        link.keyring.config, config_path=link.keyring.path, status_socket_path=str(tmp_path / "s")
    )
    handled = []

    async def handle(_ws, action):
        handled.append(action["kind"])

    monkeypatch.setattr(daemon, "_handle_action", handle)
    open_action, full = link.keyring.open_action, [True]

    def disk(wire):
        if full.pop() if full else False:
            raise sqlite3.OperationalError("database or disk is full")
        return open_action(wire)

    monkeypatch.setattr(link.keyring, "open_action", disk)

    async def frames():
        yield json.dumps(phone.action({"kind": "list_projects"}, "c1"))
        yield json.dumps(phone.action({"kind": "get_cli_settings"}, "c2"))

    link.ws.__class__ = type("Frames", (Socket,), {"__aiter__": lambda self: frames()})
    await daemon._receive_loop(link)
    await asyncio.sleep(0)

    assert handled == ["get_cli_settings"]


async def test_a_locked_keychain_does_not_end_the_connection(link, tmp_path, monkeypatch):
    daemon = CompanionDaemon(
        link.keyring.config, config_path=link.keyring.path, status_socket_path=str(tmp_path / "s")
    )
    daemon.keyring = link.keyring

    def locked():
        daemon._stop_event.set()
        raise SecretStoreError("the Keychain is locked")

    monkeypatch.setattr(link.keyring, "rotate_if_due", locked)
    await daemon._rotate_keys_loop(link)
