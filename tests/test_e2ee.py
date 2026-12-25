"""The primitives of docs/protocol/e2ee-v1.md. The vectors are shared with the phone app's tests."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from companion import e2ee

VECTORS = json.loads((Path(__file__).parent / "e2ee_vectors.json").read_text())
D = e2ee.b64decode


def test_bound_fields_cannot_run_into_each_other():
    assert e2ee.bind("ab", "c") != e2ee.bind("a", "bc")
    assert e2ee.bind("a", None) != e2ee.bind("a", "")
    assert e2ee.bind("a") != e2ee.bind("a", None)
    assert e2ee.bind(7) == e2ee.bind("7")


def test_both_ends_derive_the_same_pair_key():
    computer, phone = e2ee.generate_keypair(), e2ee.generate_keypair()

    at_computer = e2ee.pair_key(computer.private, phone.public, computer.public, phone.public)
    at_phone = e2ee.pair_key(phone.private, computer.public, computer.public, phone.public)

    assert at_computer == at_phone and len(at_computer) == 32


KEY = bytes(range(32))
HEADER = ["computer-1", "session-1", "content", None, None, 1]


def _sealed():
    return e2ee.seal(KEY, "event", "session-1", HEADER, b"the plaintext")


def test_a_sealed_message_opens_with_the_same_key_and_header():
    assert e2ee.open_sealed(KEY, "event", "session-1", HEADER, _sealed()) == b"the plaintext"


@pytest.mark.parametrize(
    "key, purpose, scope, header",
    [
        (bytes(32), "event", "session-1", HEADER),
        (KEY, "action", "session-1", HEADER),
        (KEY, "event", "session-2", HEADER),
        (KEY, "event", "session-1", ["computer-2", *HEADER[1:]]),
        (KEY, "event", "session-1", [*HEADER[:-1], 2]),
        (KEY, "event", "session-1", HEADER[:-1]),
    ],
)
def test_anything_the_relay_could_change_stops_it_opening(key, purpose, scope, header):
    with pytest.raises(e2ee.SealError):
        e2ee.open_sealed(key, purpose, scope, header, _sealed())


@pytest.mark.parametrize(
    "envelope",
    [None, [], {}, {"v": 2}, {"v": 1, "n": "x", "c": "y"}, {"v": 1, "n": 5, "c": None}, {"v": 1, "n": "!!!!", "c": "A"}],
)
def test_a_malformed_envelope_is_an_error_not_a_crash(envelope):
    with pytest.raises(e2ee.SealError):
        e2ee.open_sealed(KEY, "event", "session-1", HEADER, envelope)


def test_each_message_has_its_own_nonce():
    assert _sealed()["n"] != _sealed()["n"]


def test_the_pairing_proof_depends_on_every_part():
    secret, computer, phone = bytes(16), bytes(32), bytes([1]) * 32
    proof = e2ee.pairing_proof(secret, computer, phone, "phone-1")

    assert e2ee.proof_matches(proof, secret, computer, phone, "phone-1")
    assert not e2ee.proof_matches(proof, bytes([2]) * 16, computer, phone, "phone-1")
    assert not e2ee.proof_matches(proof, secret, computer, bytes([3]) * 32, "phone-1")
    assert not e2ee.proof_matches(proof, secret, computer, phone, "phone-2")
    assert not e2ee.proof_matches(None, secret, computer, phone, "phone-1")


def test_the_pairing_text_round_trips():
    text = e2ee.pairing_text("12345678", bytes(range(32)), bytes(16), "https://relay.example")

    assert text.startswith("AFKP1.")
    assert e2ee.parse_pairing_text(f"  {text}\n") == e2ee.PairingText(
        "12345678", bytes(range(32)), bytes(16), "https://relay.example"
    )


@pytest.mark.parametrize("text", ["", "AFKP1.", "AFKP1.@@@", "AFKP2.e30", "AFKP1.e30", "AFK1.aHR0cHM6Ly9yZWxheS5leGFtcGxlLmNvbQ", "12345678"])
def test_text_that_is_not_a_pairing_code_is_refused(text):
    with pytest.raises(ValueError):
        e2ee.parse_pairing_text(text)


def test_the_key_agreement_matches_the_published_x25519_vector():
    # RFC 7748, section 6.1.
    alice = bytes.fromhex("77076d0a7318a57d3c16c17251b26645df4c2f87ebc0992ab177fba51db92c2a")
    bob_public = bytes.fromhex("de9edb7d7b7dc1b4d35b61c2ece435373f8343c85b78674dadfc7e146f882b4f")
    shared = "4a5d9d5ba4ce2de1728e3bf480350f25e07e21c947d19e3376f09b3c1e161742"

    assert e2ee.shared_secret(alice, bob_public).hex() == shared


def test_every_shared_vector_reproduces():
    pair = VECTORS["pair"]
    computer_public = e2ee.public_key(D(pair["computer_private"]))
    phone_public = e2ee.public_key(D(pair["phone_private"]))
    assert e2ee.b64encode(computer_public) == pair["computer_public"]
    assert e2ee.b64encode(phone_public) == pair["phone_public"]
    key = e2ee.pair_key(D(pair["computer_private"]), phone_public, computer_public, phone_public)
    assert e2ee.b64encode(key) == pair["pair_key"]

    proof = VECTORS["proof"]
    assert e2ee.pairing_proof(D(proof["secret"]), computer_public, phone_public, proof["phone_id"]) == proof["proof"]

    assert VECTORS["messages"]
    for message in VECTORS["messages"]:
        sealed = e2ee.seal(
            D(message["key"]), message["purpose"], message["scope"], message["header"],
            D(message["plaintext"]), nonce=D(message["envelope"]["n"]),
        )
        assert sealed == message["envelope"], message["purpose"]
        opened = e2ee.open_sealed(
            D(message["key"]), message["purpose"], message["scope"], message["header"], message["envelope"]
        )
        assert opened == D(message["plaintext"])


@pytest.mark.parametrize("text", ["a+b/", "ab==", "a b", "ab\n", "é", 7, None])
def test_only_unpadded_base64url_is_decoded(text):
    with pytest.raises(ValueError):
        e2ee.b64decode(text)
