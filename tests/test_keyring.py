"""What a computer trusts and what it will run. The phone side is played with the same primitives."""
from __future__ import annotations

from pathlib import Path
import json

import pytest

from companion import e2ee
from companion.config import CompanionConfig, load_config, save_config
from companion.keyring import COMMAND_MAX_AGE_SECONDS, ROTATE_AFTER_SECONDS, Keyring, event_header
from companion.secret_store import SecretStoreError

COMPUTER_ID = "computer-1"


class Clock:
    def __init__(self):
        self.now = 1_800_000_000.0

    def __call__(self):
        return self.now


class Phone:
    def __init__(self, phone_id="phone-1"):
        self.id = phone_id
        self.keys = e2ee.generate_keypair()
        self.epochs: dict[int, bytes] = {}

    def pair_key(self, computer_public):
        return e2ee.pair_key(self.keys.private, computer_public, computer_public, self.keys.public)

    def offer(self, secret, computer_public):
        proof = e2ee.pairing_proof(secret, computer_public, self.keys.public, self.id)
        return {"k": e2ee.b64encode(self.keys.public), "p": proof}

    def take_grant(self, computer_public, grant):
        header = [e2ee.b64encode(computer_public), e2ee.b64encode(self.keys.public)]
        body = json.loads(e2ee.open_sealed(self.pair_key(computer_public), "grant", "", header, grant))
        assert body["computer_id"] == COMPUTER_ID
        self.known_phones = body["phones"]
        self.epochs = {int(n): e2ee.b64decode(k) for n, k in body["epochs"].items()}

    def command(self, computer_public, action, sent_at, command_id="c-1", session_id=None, cls="other", **ids):
        header = {
            "device_id": COMPUTER_ID, "requester_device_id": self.id, "session_id": session_id, "class": cls,
            "client_action_id": None, "client_request_id": None, "rate_limit_type": None, **ids,
        }
        body = {"action": action, "id": command_id, "sent_at": int(sent_at * 1000)}
        bound = [COMPUTER_ID, self.id, session_id, cls]
        bound += [header[name] for name in ("client_action_id", "client_request_id", "rate_limit_type")]
        sealed = e2ee.seal(self.pair_key(computer_public), "action", session_id or "", bound, json.dumps(body).encode())
        return {**header, "sealed": sealed}

    def read(self, session_id, cls, request_id, push, envelope):
        header = [COMPUTER_ID, session_id, cls, request_id, push, envelope["e"]]
        opened = e2ee.open_sealed(self.epochs[envelope["e"]], "event", session_id, header, envelope)
        return json.loads(opened)


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def path(tmp_path):
    path = str(tmp_path / "session_registry.db")
    save_config(path, CompanionConfig(relay_url="wss://relay.example/ws/companion", device_token="t"))
    return path


def _keyring(path, clock):
    ring = Keyring(load_config(path), path, clock=clock)
    ring.set_computer_id(COMPUTER_ID)
    return ring


def _paired(ring, clock, phone=None):
    phone = phone or Phone()
    secret = ring.new_pairing_secret(ttl=300)
    grant = ring.accept_offer(phone.id, phone.offer(secret, ring.public_key))
    assert grant is not None
    phone.take_grant(ring.public_key, grant)
    return phone


def test_keys_and_trusted_phones_survive_a_restart(path, clock):
    ring = _keyring(path, clock)
    phone = _paired(ring, clock)

    again = _keyring(path, clock)

    assert again.public_key == ring.public_key
    assert again.phone_ids() == [phone.id]


def test_a_trusted_phone_reads_what_the_computer_publishes(path, clock):
    ring = _keyring(path, clock)
    phone = _paired(ring, clock)

    envelope = ring.seal_event("session-1", "content", None, None, {"type": "assistant_message", "data": {"text": "hi"}})
    body = phone.read("session-1", "content", None, None, envelope)

    assert body["data"] == {"text": "hi"} and body["seq"] > 0


def test_sequence_numbers_rise_within_a_session_even_across_a_restart(path, clock):
    ring = _keyring(path, clock)
    phone = _paired(ring, clock)
    read = lambda r: phone.read("s", "content", None, None, r.seal_event("s", "content", None, None, {}))["seq"]

    first, second = read(ring), read(ring)
    clock.now += 1
    third = read(_keyring(path, clock))

    assert first < second < third


@pytest.mark.parametrize("spoil", ["wrong secret", "swapped key", "wrong phone id", "expired", "used twice"])
def test_a_phone_that_did_not_see_the_screen_is_not_trusted(path, clock, spoil):
    ring = _keyring(path, clock)
    phone = Phone()
    secret = ring.new_pairing_secret(ttl=300)
    offer = phone.offer(secret, ring.public_key)
    phone_id = phone.id
    if spoil == "wrong secret":
        offer = phone.offer(bytes(16), ring.public_key)
    if spoil == "swapped key":
        offer["k"] = e2ee.b64encode(e2ee.generate_keypair().public)
    if spoil == "wrong phone id":
        phone_id = "someone-else"
    if spoil == "expired":
        clock.now += 301
    if spoil == "used twice":
        assert ring.accept_offer(phone.id, offer) is not None
        ring.forget(phone.id)

    assert ring.accept_offer(phone_id, offer) is None
    assert ring.phone_ids() == []


@pytest.mark.parametrize("offer", [None, {}, {"k": 5, "p": "x"}, {"k": "AAAA", "p": "x"}, {"k": "A" * 43, "p": "é"}])
def test_a_malformed_offer_is_ignored(path, clock, offer):
    ring = _keyring(path, clock)
    ring.new_pairing_secret(ttl=300)
    assert ring.accept_offer("phone-1", offer) is None


def test_two_processes_that_read_the_config_before_there_were_keys_end_up_with_the_same_ones(path, clock):
    service_config, command_config = load_config(path), load_config(path)

    command = Keyring(command_config, path, clock=clock)
    service = Keyring(service_config, path, clock=clock)

    assert service.public_key == command.public_key


def test_the_stored_key_list_stays_small_however_often_phones_are_removed(path, clock):
    ring = _keyring(path, clock)
    for _ in range(60):
        ring.rotate()

    stored = load_config(path).e2ee_epochs
    assert len(json.loads(stored)) == 16 and len(stored) < 2000


def test_a_grant_lists_the_trusted_phones(path, clock):
    ring = _keyring(path, clock)
    first, second = _paired(ring, clock, Phone("first")), _paired(ring, clock, Phone("second"))
    first.take_grant(ring.public_key, ring.grant(first.id))
    assert first.known_phones == {
        "first": e2ee.b64encode(first.keys.public),
        "second": e2ee.b64encode(second.keys.public),
    }


def test_a_trusted_phone_that_missed_its_grant_gets_it_again_but_not_with_another_key(path, clock):
    ring = _keyring(path, clock)
    phone = _paired(ring, clock)
    same = {"k": e2ee.b64encode(phone.keys.public), "p": "stale"}
    other = {"k": e2ee.b64encode(e2ee.generate_keypair().public), "p": "stale"}

    assert ring.accept_offer(phone.id, same) is not None
    assert ring.accept_offer(phone.id, other) is None


def test_a_removed_phone_cannot_read_what_comes_after_or_send_commands(path, clock):
    ring = _keyring(path, clock)
    stays, goes = _paired(ring, clock, Phone("stays")), _paired(ring, clock, Phone("goes"))

    assert ring.sync_phones(["stays"]) is True
    stays.take_grant(ring.public_key, ring.grant(stays.id))
    envelope = ring.seal_event("s", "content", None, None, {})

    assert envelope["e"] not in goes.epochs
    assert stays.read("s", "content", None, None, envelope)
    assert ring.grant(goes.id) is None
    assert ring.open_action(goes.command(ring.public_key, {"kind": "x"}, clock.now)) is None


def test_a_removed_phone_loses_the_key_once_it_can_be_stored_again(path, clock, monkeypatch):
    ring = _keyring(path, clock)
    _paired(ring, clock, Phone("stays"))
    goes = _paired(ring, clock, Phone("goes"))
    with monkeypatch.context() as locked:
        locked.setattr(ring, "_save_epochs", lambda epochs: (_ for _ in ()).throw(SecretStoreError("locked")))
        with pytest.raises(SecretStoreError):
            ring.sync_phones(["stays"])

    # The relay sends the same list again on the next connection.
    assert ring.sync_phones(["stays"]) is True
    assert ring.seal_event("s", "content", None, None, {})["e"] not in goes.epochs


def test_syncing_with_the_same_phones_changes_nothing(path, clock):
    ring = _keyring(path, clock)
    phone = _paired(ring, clock)
    assert ring.sync_phones([phone.id, "a-phone-never-paired"]) is False


def test_keys_rotate_weekly_and_old_ones_are_dropped_once_nothing_can_replay_them(path, clock):
    ring = _keyring(path, clock)
    phone = _paired(ring, clock)
    first = ring.seal_event("s", "content", None, None, {})["e"]

    assert ring.rotate_if_due() is False
    clock.now += ROTATE_AFTER_SECONDS + 1
    assert ring.rotate_if_due() is True
    phone.take_grant(ring.public_key, ring.grant(phone.id))
    assert first in phone.epochs and len(phone.epochs) == 2

    clock.now += 9 * 24 * 3600
    ring.rotate_if_due()
    phone.take_grant(ring.public_key, ring.grant(phone.id))
    assert first not in phone.epochs


def test_a_command_from_a_trusted_phone_is_opened_once(path, clock):
    ring = _keyring(path, clock)
    phone = _paired(ring, clock)
    wire = phone.command(ring.public_key, {"kind": "send_message", "text": "go"}, clock.now)

    assert ring.open_action(wire) == {"kind": "send_message", "text": "go"}
    assert ring.open_action(wire) is None
    assert _keyring(path, clock).open_action(wire) is None


@pytest.mark.parametrize("age", [COMMAND_MAX_AGE_SECONDS + 1, -COMMAND_MAX_AGE_SECONDS - 1])
def test_a_command_outside_the_time_window_is_refused(path, clock, age):
    ring = _keyring(path, clock)
    phone = _paired(ring, clock)
    assert ring.open_action(phone.command(ring.public_key, {"kind": "x"}, clock.now - age)) is None


@pytest.mark.parametrize(
    "change",
    [
        {"session_id": "another"}, {"class": "start"}, {"requester_device_id": "phone-2"},
        {"client_action_id": "added"}, {"rate_limit_type": "added"}, {"sealed": None},
    ],
)
def test_a_command_the_relay_altered_is_refused(path, clock, change):
    ring = _keyring(path, clock)
    phone = _paired(ring, clock)
    wire = phone.command(ring.public_key, {"kind": "x"}, clock.now)
    assert ring.open_action({**wire, **change}) is None


@pytest.mark.parametrize(
    "action, cls",
    [
        ({"kind": "start_session"}, "other"),
        ({"kind": "resolve_agent_limit_offer", "decision": "accept"}, "other"),
        ({"kind": "send_message"}, "start"),
    ],
)
def test_a_command_cannot_claim_a_cheaper_class_than_it_is(path, clock, action, cls):
    ring = _keyring(path, clock)
    phone = _paired(ring, clock)
    assert ring.open_action(phone.command(ring.public_key, action, clock.now, cls=cls)) is None


@pytest.mark.parametrize("name", ["client_action_id", "client_request_id", "rate_limit_type"])
def test_what_the_relay_counts_by_must_be_what_the_command_says(path, clock, name):
    ring = _keyring(path, clock)
    phone = _paired(ring, clock)

    def opens(sealed_id, told_id, command_id):
        action = {"kind": "start_session", name: sealed_id}
        return ring.open_action(
            phone.command(ring.public_key, action, clock.now, command_id=command_id, cls="start", **{name: told_id})
        )

    assert opens("a-new-one", "counted-already", "c-1") is None
    assert opens("a-new-one", None, "c-2") is None
    assert opens("same", "same", "c-3") is not None


def test_the_header_session_must_be_the_sealed_one(path, clock):
    ring = _keyring(path, clock)
    phone = _paired(ring, clock)
    wire = phone.command(ring.public_key, {"kind": "x", "session_id": "b"}, clock.now, session_id="a")
    assert ring.open_action(wire) is None


@pytest.mark.parametrize(
    "event_type, data, expected",
    [
        ("permission_request", {"request_id": "r"}, ("permission_request", "r", "permission_requested")),
        ("permission_request", {"request_id": "r", "auto_approved": True}, ("content", None, None)),
        ("permission_resolved", {"request_id": "r"}, ("permission_resolved", "r", None)),
        ("session_ended", {"reason": "completed"}, ("session_ended", None, "task_completed")),
        ("session_ended", {"reason": "interrupted"}, ("session_ended", None, None)),
        ("waiting_for_input", {}, ("waiting_for_input", None, "waiting_for_input")),
        ("waiting_for_input", {"silent": True}, ("waiting_for_input", None, None)),
        ("error", {}, ("error", None, "error")),
        ("error", {"message": "x", "silent": True}, ("error", None, None)),
        ("turn_over_alert", {"ended_as": "waiting_for_input"}, ("waiting_for_input", None, "waiting_for_input")),
        ("turn_over_alert", {"ended_as": "error"}, ("error", None, "error")),
        ("turn_over_alert", {}, ("content", None, None)),
        # Whether a chat may still go on is a question to the person, under the setting for "waiting for you".
        ("continue_at_reset", {"state": "asks"}, ("waiting_for_input", None, "waiting_for_input")),
        ("continue_at_reset", {"state": "waiting"}, ("content", None, None)),
        ("continue_at_reset", {"state": "failed"}, ("content", None, None)),
        ("session_started", {"cwd": "/x"}, ("session_started", None, None)),
        ("session_model", {"model": "opus"}, ("session_model", None, None)),
        ("session_permission_mode", {"mode": "plan"}, ("session_permission_mode", None, None)),
        ("session_sandbox", {"sandbox": "read-only"}, ("session_sandbox", None, None)),
        ("session_auto_approve", {"auto_approve": True}, ("session_auto_approve", None, None)),
        ("assistant_message", {"text": "x"}, ("content", None, None)),
    ],
)
def test_what_the_relay_is_told_about_an_event(event_type, data, expected):
    assert event_header(event_type, data) == expected


def test_commands_are_counted_as_the_phone_says_they_are():
    """The phone writes the class beside the sealed command and this computer drops one that does not match. The phone's
    tests read the same list (mobile/__tests__/sealer.test.ts)."""
    from companion.keyring import command_class

    listed = json.loads((Path(__file__).parents[2] / "docs" / "protocol" / "command-classes.json").read_text())["classes"]
    assert listed and [(action, command_class(action)) for action, _ in listed] == [(action, cls) for action, cls in listed]
