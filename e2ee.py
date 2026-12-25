"""The primitives of the end-to-end protocol, docs/protocol/e2ee-v1.md. The phone's copy is
mobile/lib/crypto/e2ee.ts; companion/tests/e2ee_vectors.json holds both to the same bytes."""
from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
import re
import os
from dataclasses import dataclass
from typing import Any, Optional, Sequence

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

VERSION = 1
LABEL = "afk-e2ee/1"
# Not the invitation code's prefix (invite.py): the two go in different places.
PAIRING_PREFIX = "AFKP1."
KEY_BYTES = 32
NONCE_BYTES = 12
PAIRING_SECRET_BYTES = 16


class SealError(Exception):
    """A message that is not for this key and header, or is not a sealed message at all."""


@dataclass(frozen=True)
class KeyPair:
    private: bytes
    public: bytes


@dataclass(frozen=True)
class PairingText:
    code: str
    computer_public: bytes
    secret: bytes
    relay_url: Optional[str] = None
    # The code is a computer asking an already paired phone to let it into the account.
    approve: bool = False


def b64encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def b64decode(text: str) -> bytes:
    # A regular expression, because this runs over every byte of a file sent from the phone.
    if not isinstance(text, str) or _BASE64URL.fullmatch(text) is None:
        raise ValueError("not base64url")
    try:
        return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))
    except binascii.Error as exc:
        raise ValueError("not base64url") from exc


_BASE64URL = re.compile(r"[A-Za-z0-9_-]*")


def bind(*fields: Any) -> bytes:
    """An unambiguous encoding of several values: each as a 4-byte length and its bytes."""
    out = bytearray()
    for value in fields:
        if value is None:
            out += b"\xff\xff\xff\xff"
            continue
        raw = value if isinstance(value, bytes) else str(value).encode("utf-8")
        out += len(raw).to_bytes(4, "big") + raw
    return bytes(out)


def _derive(key: bytes, *info: Any) -> bytes:
    return HKDF(algorithm=hashes.SHA256(), length=KEY_BYTES, salt=None, info=bind(*info)).derive(key)


def new_key() -> bytes:
    return os.urandom(KEY_BYTES)


def generate_keypair() -> KeyPair:
    private = X25519PrivateKey.generate().private_bytes(
        serialization.Encoding.Raw, serialization.PrivateFormat.Raw, serialization.NoEncryption()
    )
    return KeyPair(private, public_key(private))


def public_key(private: bytes) -> bytes:
    return (
        X25519PrivateKey.from_private_bytes(private)
        .public_key()
        .public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    )


def shared_secret(private: bytes, peer_public: bytes) -> bytes:
    """Raises ValueError for a key of the wrong length or one that would give an all-zero secret."""
    return X25519PrivateKey.from_private_bytes(private).exchange(X25519PublicKey.from_public_bytes(peer_public))


def pair_key(own_private: bytes, peer_public: bytes, computer_public: bytes, phone_public: bytes) -> bytes:
    return _derive(shared_secret(own_private, peer_public), LABEL, "pair", computer_public, phone_public)


def seal(
    key: bytes, purpose: str, scope: str, header: Sequence[Any], plaintext: bytes, nonce: Optional[bytes] = None
) -> dict[str, Any]:
    """`scope` picks the subkey, `header` is what the receiver must be told unchanged for the message to open.
    `nonce` is only for reproducing test vectors."""
    nonce = nonce or os.urandom(NONCE_BYTES)
    cipher = ChaCha20Poly1305(_derive(key, LABEL, purpose, scope))
    sealed = cipher.encrypt(nonce, plaintext, bind(LABEL, purpose, *header))
    return {"v": VERSION, "n": b64encode(nonce), "c": b64encode(sealed)}


def open_sealed(key: bytes, purpose: str, scope: str, header: Sequence[Any], envelope: Any) -> bytes:
    if not isinstance(envelope, dict) or envelope.get("v") != VERSION:
        raise SealError("not a sealed message")
    try:
        nonce, sealed = b64decode(envelope.get("n")), b64decode(envelope.get("c"))
        if len(nonce) != NONCE_BYTES:
            raise ValueError("bad nonce")
        cipher = ChaCha20Poly1305(_derive(key, LABEL, purpose, scope))
        return cipher.decrypt(nonce, sealed, bind(LABEL, purpose, *header))
    except (InvalidTag, ValueError, TypeError) as exc:
        raise SealError("the message does not open") from exc


def pairing_proof(secret: bytes, computer_public: bytes, phone_public: bytes, phone_id: str) -> str:
    key = _derive(secret, LABEL, "pairing")
    return b64encode(hmac.new(key, bind(LABEL, "offer", computer_public, phone_public, phone_id), hashlib.sha256).digest())


def proof_matches(proof: Any, secret: bytes, computer_public: bytes, phone_public: bytes, phone_id: str) -> bool:
    if not isinstance(proof, str) or not proof.isascii():
        return False
    return hmac.compare_digest(proof, pairing_proof(secret, computer_public, phone_public, phone_id))


def pairing_text(
    code: str, computer_public: bytes, secret: bytes, relay_url: Optional[str] = None, approve: bool = False
) -> str:
    fields: dict[str, Any] = {"c": code, "k": b64encode(computer_public), "s": b64encode(secret)}
    if approve:
        fields["a"] = 1
    if relay_url:
        fields["r"] = relay_url
    return PAIRING_PREFIX + b64encode(json.dumps(fields, separators=(",", ":")).encode("utf-8"))


def parse_pairing_text(text: str) -> PairingText:
    text = "".join(text.split())
    if not text.startswith(PAIRING_PREFIX):
        raise ValueError("not a pairing code")
    try:
        fields = json.loads(b64decode(text[len(PAIRING_PREFIX) :]))
        code, relay_url = fields["c"], fields.get("r")
        computer_public, secret = b64decode(fields["k"]), b64decode(fields["s"])
    except (KeyError, TypeError, AttributeError, RecursionError, ValueError) as exc:
        raise ValueError("not a pairing code") from exc
    if (
        not isinstance(code, str)
        or not (relay_url is None or isinstance(relay_url, str))
        or len(computer_public) != KEY_BYTES
        or len(secret) != PAIRING_SECRET_BYTES
    ):
        raise ValueError("not a pairing code")
    return PairingText(code, computer_public, secret, relay_url, fields.get("a") == 1)
