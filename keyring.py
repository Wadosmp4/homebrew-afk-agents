"""What this computer trusts: its own key pair, the phones paired with it, the keys it publishes under, and the
commands it has already run. See docs/protocol/e2ee-v1.md."""
from __future__ import annotations

import contextlib
import json
import sqlite3
import time
from typing import Any, Callable, Iterable, Optional

from . import e2ee, private_files
from .config import CompanionConfig, load_config, update_config_field

ROTATE_AFTER_SECONDS = 7 * 24 * 3600
# A replaced key outlives anything the relay can still replay under it.
KEEP_REPLACED_SECONDS = 8 * 24 * 3600
# The Keychain tool takes one command line of limited length, which bounds the stored list.
MAX_EPOCHS = 16
# How far a command's send time may be from this computer's clock, either way.
COMMAND_MAX_AGE_SECONDS = 24 * 3600

# The events whose type the relay is told. It keeps the inbox by the first six. Of the others it puts the newest in front
# of a catch-up, or a phone that missed the change would show the permission mode or model the session started with.
_STATE_CLASSES = frozenset(
    {
        "session_started",
        "permission_request",
        "permission_resolved",
        "waiting_for_input",
        "session_ended",
        "error",
        "session_model",
        "session_permission_mode",
        "session_sandbox",
        "session_auto_approve",
    }
)
_PAIRING_SECRETS_TABLE = "CREATE TABLE IF NOT EXISTS pairing_secrets (secret TEXT PRIMARY KEY, expires_at REAL)"
_PUSH_CATEGORIES = {
    "waiting_for_input": "waiting_for_input",
    "error": "error",
    "permission_request": "permission_requested",
}


def event_header(event_type: str, data: dict[str, Any]) -> tuple[str, Optional[str], Optional[str]]:
    """What the relay is told about an event: its class, the approval it concerns and the notification it earns.
    A request approved automatically is plain content, so it raises no inbox row and no notification. One marked `silent`
    keeps its class, for the state it puts the session in, and earns no notification. The alert that follows it goes by
    the same class, so that the phone's setting and the words for that kind hold for it."""
    if event_type == "turn_over_alert":
        event_type = data.get("ended_as", "content")
    if event_type == "continue_at_reset" and data.get("state") == "asks":
        # The chat waits for the person, who is asked whether it may still go on.
        event_type = "waiting_for_input"
    if event_type == "permission_request" and data.get("auto_approved") is True:
        return "content", None, None
    cls = event_type if event_type in _STATE_CLASSES else "content"
    request_id = data.get("request_id") if event_type in ("permission_request", "permission_resolved") else None
    if event_type == "session_ended":
        push = None if data.get("reason") in ("interrupted", "disconnected") else "task_completed"
    else:
        push = _PUSH_CATEGORIES.get(event_type)
    if data.get("silent") is True:
        push = None
    return cls, request_id if isinstance(request_id, str) else None, push


def store_pairing_secret(path: str, secret: bytes, ttl: float, clock: Callable[[], float] = time.time) -> None:
    """Records a secret shown on screen, where the running service looks for it when a phone answers."""
    with contextlib.closing(private_files.connect(path)) as conn, conn:
        conn.execute("PRAGMA secure_delete = ON")
        conn.execute(_PAIRING_SECRETS_TABLE)
        conn.execute("DELETE FROM pairing_secrets WHERE expires_at < ?", (clock(),))
        conn.execute("INSERT INTO pairing_secrets VALUES (?, ?)", (e2ee.b64encode(secret), clock() + ttl))


def command_class(action: dict[str, Any]) -> str:
    """The free-plan allowance a command spends, which the relay counts without seeing the command."""
    if action.get("kind") == "start_session":
        return "start"
    if action.get("kind") == "resolve_agent_limit_offer" and action.get("decision") == "accept":
        return "handoff"
    # Between accounts of one agent it is not one of the handoffs that the free plan counts.
    if action.get("kind") == "hand_over" and action.get("to_other_agent") is True:
        return "handoff"
    return "other"


_COUNTED_IDS = ("client_action_id", "client_request_id", "rate_limit_type")


def _text(value: Any) -> Optional[str]:
    return value if isinstance(value, str) else None


class Keyring:
    def __init__(self, config: CompanionConfig, path: str, clock: Callable[[], float] = time.time) -> None:
        self.config = config
        self.path = path
        self.clock = clock
        self._last_seq = 0
        with self._db() as conn:
            conn.execute(_PAIRING_SECRETS_TABLE)
            conn.execute("CREATE TABLE IF NOT EXISTS seen_commands (id TEXT PRIMARY KEY, sent_at REAL)")
        self._adopt_stored_keys()
        if not config.e2ee_private_key:
            self._save(e2ee_private_key=e2ee.b64encode(e2ee.generate_keypair().private))
        if not config.e2ee_epochs:
            self._save_epochs([self._new_epoch(1)])

    def _adopt_stored_keys(self) -> None:
        """Another process (`afk-agents setup` or `pairing-code`) may have made the keys since this config was read.
        Making a second set would leave the code it showed useless."""
        if self.config.e2ee_private_key and self.config.e2ee_epochs:
            return
        try:
            stored = load_config(self.path)
        except FileNotFoundError:
            return
        for name in ("e2ee_private_key", "e2ee_epochs", "e2ee_phones", "computer_id"):
            if value := getattr(stored, name):
                setattr(self.config, name, value)

    @contextlib.contextmanager
    def _db(self):
        with contextlib.closing(private_files.connect(self.path)) as conn, conn:
            conn.execute("PRAGMA secure_delete = ON")
            yield conn

    def _save(self, **fields: Any) -> None:
        update_config_field(self.path, **fields)
        for name, value in fields.items():
            setattr(self.config, name, value)

    # --- identity ---

    @property
    def _private(self) -> bytes:
        return e2ee.b64decode(self.config.e2ee_private_key)

    @property
    def public_key(self) -> bytes:
        return e2ee.public_key(self._private)

    @property
    def computer_id(self) -> Optional[str]:
        return self.config.computer_id

    def set_computer_id(self, computer_id: str) -> None:
        """The id the relay knows this computer by, which every seal is bound to."""
        if computer_id != self.config.computer_id:
            self._save(computer_id=computer_id)

    # --- event keys ---

    def _epochs(self) -> list[dict[str, Any]]:
        return json.loads(self.config.e2ee_epochs)

    def _save_epochs(self, epochs: list[dict[str, Any]]) -> None:
        self._save(e2ee_epochs=json.dumps(epochs))

    def _new_epoch(self, number: int) -> dict[str, Any]:
        return {"n": number, "k": e2ee.b64encode(e2ee.new_key()), "at": self.clock()}

    def rotate(self) -> None:
        epochs = self._epochs()
        epochs.append(self._new_epoch(epochs[-1]["n"] + 1))
        # An epoch was replaced when its successor began.
        cutoff = self.clock() - KEEP_REPLACED_SECONDS
        kept = [epoch for epoch, successor in zip(epochs, epochs[1:]) if successor["at"] > cutoff] + epochs[-1:]
        self._save_epochs(kept[-MAX_EPOCHS:])

    def rotate_if_due(self) -> bool:
        if self.clock() - self._epochs()[-1]["at"] < ROTATE_AFTER_SECONDS:
            return False
        self.rotate()
        return True

    def seal_event(
        self, session_id: str, cls: str, request_id: Optional[str], push: Optional[str], body: dict[str, Any]
    ) -> dict[str, Any]:
        epoch = self._epochs()[-1]
        # Time-based, so it keeps rising after a restart without being written down.
        self._last_seq = max(self._last_seq + 1, int(self.clock() * 1_000_000))
        plaintext = json.dumps({**body, "seq": self._last_seq}).encode("utf-8")
        header = [self.computer_id, session_id, cls, request_id, push, epoch["n"]]
        envelope = e2ee.seal(e2ee.b64decode(epoch["k"]), "event", session_id, header, plaintext)
        return {**envelope, "e": epoch["n"]}

    # --- phones ---

    def phone_ids(self) -> list[str]:
        return sorted(self.config.e2ee_phones)

    def pair_key(self, phone_id: str) -> Optional[bytes]:
        encoded = self.config.e2ee_phones.get(phone_id)
        if encoded is None:
            return None
        peer = e2ee.b64decode(encoded)
        return e2ee.pair_key(self._private, peer, self.public_key, peer)

    def new_pairing_secret(self, ttl: float) -> bytes:
        """A secret to show on screen."""
        secret = e2ee.new_key()[: e2ee.PAIRING_SECRET_BYTES]
        store_pairing_secret(self.path, secret, ttl, self.clock)
        return secret

    def accept_offer(self, phone_id: str, offer: Any) -> Optional[dict[str, Any]]:
        """Trusts the phone and returns its grant, if the offer proves the phone saw a code this computer showed."""
        try:
            phone_public = e2ee.b64decode(offer["k"])
            proof = offer["p"]
            if len(phone_public) != e2ee.KEY_BYTES:
                return None
            # Fails for a key that would make the shared secret all zeros.
            e2ee.shared_secret(self._private, phone_public)
        except (KeyError, TypeError, ValueError):
            return None
        # A phone already trusted with this very key asks again when its grant never arrived. It needs no new secret.
        if self.config.e2ee_phones.get(phone_id) == offer["k"]:
            return self.grant(phone_id)
        public = self.public_key
        with self._db() as conn:
            rows = conn.execute("SELECT secret FROM pairing_secrets WHERE expires_at >= ?", (self.clock(),)).fetchall()
            for (encoded,) in rows:
                if e2ee.proof_matches(proof, e2ee.b64decode(encoded), public, phone_public, phone_id):
                    conn.execute("DELETE FROM pairing_secrets WHERE secret = ?", (encoded,))
                    break
            else:
                return None
        self.trust(phone_id, phone_public)
        return self.grant(phone_id)

    def trust(self, phone_id: str, phone_public: bytes) -> None:
        self._save(e2ee_phones={**self.config.e2ee_phones, phone_id: e2ee.b64encode(phone_public)})

    def forget(self, phone_id: str) -> bool:
        """Stops trusting a phone and starts a key it never had."""
        return self.sync_phones([other for other in self.config.e2ee_phones if other != phone_id])

    def sync_phones(self, live_ids: Iterable[str]) -> bool:
        """Drops trusted phones that are no longer in the account. True if any were, with a new key in place."""
        live = set(live_ids)
        kept = {phone_id: key for phone_id, key in self.config.e2ee_phones.items() if phone_id in live}
        if len(kept) == len(self.config.e2ee_phones):
            return False
        # The key first: if it cannot be stored now, the list stays as it was and the next one from the relay tries
        # again. The other way round, the removed phone would keep the key in use until the weekly change.
        self.rotate()
        self._save(e2ee_phones=kept)
        return True

    def grant(self, phone_id: str) -> Optional[dict[str, Any]]:
        """This computer's current and recent keys, sealed for one trusted phone."""
        key = self.pair_key(phone_id)
        if key is None or self.computer_id is None:
            return None
        body = {
            "computer_id": self.computer_id,
            "epochs": {str(e["n"]): e["k"] for e in self._epochs()},
            # So a phone the user already has can vouch for a newer one to their other computers.
            "phones": dict(self.config.e2ee_phones),
        }
        header = [e2ee.b64encode(self.public_key), self.config.e2ee_phones[phone_id]]
        return e2ee.seal(key, "grant", "", header, json.dumps(body).encode("utf-8"))

    # --- commands ---

    def open_action(self, wire: dict[str, Any]) -> Optional[dict[str, Any]]:
        """The command inside `wire`, or None unless a trusted phone sealed it for this computer, it matches what
        the relay was told about it, it is recent and it has not run before."""
        phone_id = wire.get("requester_device_id")
        key = self.pair_key(phone_id) if isinstance(phone_id, str) else None
        if key is None:
            return None
        session_id, cls = wire.get("session_id"), wire.get("class")
        header = [
            self.computer_id, phone_id, session_id, cls,
            wire.get("client_action_id"), wire.get("client_request_id"), wire.get("rate_limit_type"),
        ]
        try:
            scope = session_id if isinstance(session_id, str) else ""
            body = json.loads(e2ee.open_sealed(key, "action", scope, header, wire.get("sealed")))
            action, command_id, sent_at = body["action"], body["id"], body["sent_at"] / 1000
            if not isinstance(action, dict) or not isinstance(command_id, str):
                return None
        except (e2ee.SealError, ValueError, KeyError, TypeError, RecursionError):
            return None
        if command_class(action) != cls or action.get("session_id") not in (None, session_id):
            return None
        # The relay counts a free account's starts by these. A command may not say one thing there and another here.
        if any(_text(action.get(name)) != wire.get(name) for name in _COUNTED_IDS):
            return None
        now = self.clock()
        if abs(now - sent_at) > COMMAND_MAX_AGE_SECONDS:
            return None
        with self._db() as conn:
            conn.execute("DELETE FROM seen_commands WHERE sent_at < ?", (now - COMMAND_MAX_AGE_SECONDS,))
            try:
                conn.execute("INSERT INTO seen_commands VALUES (?, ?)", (f"{phone_id}/{command_id}", sent_at))
            except sqlite3.IntegrityError:
                return None
        return action
