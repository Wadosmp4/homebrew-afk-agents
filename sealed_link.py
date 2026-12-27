"""The relay connection with end-to-end encryption on it. Everything the companion sends or receives passes through
here, so no send site can leave a message readable. See docs/protocol/e2ee-v1.md."""
from __future__ import annotations

import asyncio
import base64
import binascii
import contextlib
import json
import logging
from typing import Any, Callable, Optional

import websockets.exceptions

from . import e2ee
from .event_outbox import EventOutbox, needs_confirmation
from .keyring import Keyring, event_header

logger = logging.getLogger(__name__)

# The relay closes a connection that sends a larger frame.
MAX_FRAME_BYTES = 4 * 1024 * 1024 - 64 * 1024
_CLEAR_TRANSFER_FIELDS = ("kind", "transfer_id", "size", "offset")
# Phone commands about trust, answered here and never shown to a session.
_FORGET_PHONE = "forget_phone"
_TRUST_PHONE = "trust_phone"
# What may be on its way to the relay without an answer. The relay reads on only once it has stored what it read, so a
# keepalive ping waits behind every event sent before it, and one not answered in ten seconds ends the connection.
MAX_UNANSWERED_EVENTS = 100
MAX_UNANSWERED_CHARS = 256 * 1024
# How long to wait before sending again what the relay could not store, and the most that grows to while it still cannot.
BUSY_RETRY_SECONDS = 1.0
MAX_BUSY_RETRY_SECONDS = 30.0
# Meanwhile new events go on being offered once each, because the relay tells phones of a request it could not store. Past
# this many waiting ones they stay with their sessions.
MAX_WAITING_WHILE_REFUSED = 1000


def _trim(value: Any, limit: int) -> Any:
    if isinstance(value, str):
        return value if len(value) <= limit else value[:limit] + "... (shortened: too large to send)"
    if isinstance(value, list):
        return [_trim(item, limit) for item in value]
    if isinstance(value, dict):
        return {key: _trim(item, limit) for key, item in value.items()}
    return value


def _by_turns(waiting: list[tuple[str, dict[str, Any]]]) -> list[tuple[str, dict[str, Any]]]:
    """One event of each session after the other, each session's in their order. After hours without a connection one
    session can have hundreds, and another a question that somebody has to answer."""
    turns: dict[Any, int] = {}
    placed = []
    for ref, event in waiting:
        turn = turns[event.get("session_id")] = turns.get(event.get("session_id"), -1) + 1
        placed.append((turn, (ref, event)))
    return [entry for _turn, entry in sorted(placed, key=lambda item: item[0])]


class SealedLink:
    def __init__(self, ws: Any, keyring: Keyring, outbox: Optional[EventOutbox] = None) -> None:
        self.ws = ws
        self.keyring = keyring
        self.outbox = outbox if outbox is not None else EventOutbox()
        # What earlier connections left unconfirmed. Events sent from now on wait until it has been written to this
        # connection, so a session's events reach the relay in the order they happened.
        self._unconfirmed = _by_turns(self.outbox.waiting())
        self._caught_up = asyncio.Event()
        if not self._unconfirmed:
            self._caught_up.set()
        self.is_over = False
        # Every write of an event that the relay stores. First come, first served: each session waits here with one event
        # at a time, so one with thousands behind it does not hold up another session's question.
        self._turn = asyncio.Lock()
        # The events sent and not answered yet, with the length of each.
        self._unanswered: dict[str, int] = {}
        self._refused = False
        self._again: Optional[asyncio.Task] = None
        # Set by every answer, for whoever waits for one.
        self._news = asyncio.Event()
        # Not confirmed yet, and written to this connection.
        self._written: set[str] = set()

    def __aiter__(self):
        return self.ws.__aiter__()

    async def close(self, *args: Any, **kwargs: Any) -> None:
        await self.ws.close(*args, **kwargs)

    async def ping(self) -> Any:
        """Something to wait for until the relay has answered."""
        return await self.ws.ping()

    def ended(self) -> None:
        """The connection is over."""
        self.is_over = True
        # Whoever still waits to write to it finds that out now, instead of waiting for good.
        self._caught_up.set()
        self._news.set()
        if self._again is not None:
            self._again.cancel()
        self.outbox.connection_ended(self._written)

    # --- sending ---

    async def send(self, text: str) -> None:
        message = json.loads(text)
        if message.get("type") == "event":
            event = self._seal_event(message["event"])
            if event is None:
                return
            if not needs_confirmation(event):
                await self.ws.send(self._event_frame(event))
                return
            # Kept before anything here can wait: a caller cancelled from now on has not lost it.
            ref = self.outbox.add(event)
            await self._caught_up.wait()
            await self._until(lambda: not self._refused or len(self.outbox) <= MAX_WAITING_WHILE_REFUSED)
            async with self._turn:
                await self._write_event(ref, event)
            return
        if message.get("type") == "transfer":
            sealed = self._seal_transfer(message.get("device_id"), message.get("transfer"))
            frame = None if sealed is None else json.dumps({**message, "transfer": sealed})
        else:
            frame = text
        if frame is not None:
            await self.ws.send(frame)

    def keep(self, event: dict[str, Any]) -> None:
        """Seals an event for the next connection, without one now."""
        if needs_confirmation(event) and (sealed := self._seal_event(event)) is not None:
            self.outbox.add(sealed)

    async def resend_unconfirmed(self) -> None:
        """Runs once at the start of a connection, beside the loop that reads the answers."""
        async with self._turn:
            for ref, event in self._unconfirmed:
                await self._write_event(ref, event)
        if self._unconfirmed:
            logger.info("sent %d events again that the relay had not confirmed", len(self._unconfirmed))
            self._unconfirmed = []
        self._caught_up.set()

    async def _until(self, ready: Callable[[], bool]) -> None:
        while not ready() and not self.is_over:
            self._news.clear()
            await self._news.wait()

    async def _write_event(self, ref: str, event: dict[str, Any]) -> None:
        """Only while holding `_turn`."""
        await self._until(
            lambda: len(self._unanswered) < MAX_UNANSWERED_EVENTS
            and sum(self._unanswered.values()) < MAX_UNANSWERED_CHARS
        )
        # The token is added as it is written, because it may have been replaced since the event was sealed.
        frame = self._event_frame(event, ref)
        self._unanswered[ref] = len(frame)
        self._written.add(ref)
        await self.ws.send(frame)

    def _answered(self, message: dict[str, Any]) -> bool:
        """Takes one answer from the relay. True when it could not store the event and wants it again."""
        busy = self.outbox.settle(message)
        for ref in [ref for ref in self._unanswered if ref == busy or self.outbox.get(ref) is None]:
            del self._unanswered[ref]
            if ref != busy:
                self._written.discard(ref)
        if busy is not None:
            self._refused = True
            if self._again is None:
                logger.warning("the relay cannot store events right now: they are kept here and sent again")
                self._again = asyncio.create_task(self._send_refused_again())
        self._news.set()
        return busy is not None

    async def _send_refused_again(self) -> None:
        """Until the relay takes them. It refuses everything that follows a refused event until it has that one, so all
        of them go again in their order, before anything new: a session's events arrive as they happened."""
        pause = BUSY_RETRY_SECONDS
        with contextlib.suppress(OSError, websockets.exceptions.WebSocketException):
            while self._refused:
                await asyncio.sleep(pause)
                pause = min(pause * 2, MAX_BUSY_RETRY_SECONDS)
                async with self._turn:
                    await self._until(lambda: not self._unanswered)
                    self._refused = False
                    waiting = [(ref, event) for ref, event in self.outbox.waiting() if ref in self._written]
                    # The first alone: the others go only once it is known that the relay takes events again.
                    for ref, event in waiting[:1]:
                        await self._write_event(ref, event)
                        await self._until(lambda: not self._unanswered)
                    for ref, event in waiting[1:]:
                        if self._refused:
                            break
                        pause = BUSY_RETRY_SECONDS
                        await self._write_event(ref, event)
            self._again = None

    def _event_frame(self, event: dict[str, Any], ref: Optional[str] = None) -> str:
        message = {"token": self.keyring.config.device_token, "type": "event", "event": event}
        return json.dumps(message if ref is None else {**message, "ref": ref})

    def _seal_event(self, event: dict[str, Any]) -> Optional[dict[str, Any]]:
        if self.keyring.computer_id is None:
            logger.warning("not sending an event: the relay has not said which computer this is")
            return None
        session_id, data = str(event.get("session_id")), event.get("data") or {}
        cls, request_id, push = event_header(event.get("type", ""), data)
        header = {key: value for key, value in (("request_id", request_id), ("push", push)) if value is not None}
        limit = None
        while True:
            body = {"type": event.get("type"), "data": data if limit is None else _trim(data, limit)}
            sealed = self.keyring.seal_event(session_id, cls, request_id, push, body)
            wire = {**event, "type": cls, "data": {**header, "sealed": sealed}}
            if len(self._event_frame(wire)) <= MAX_FRAME_BYTES:
                return wire
            if limit is not None and limit <= 64:
                logger.warning("dropping a %s event too large to send even shortened", event.get("type"))
                return None
            limit = 256 * 1024 if limit is None else limit // 4

    def _seal_transfer(self, phone_id: Any, transfer: Any) -> Optional[dict[str, Any]]:
        key = self.keyring.pair_key(phone_id) if isinstance(phone_id, str) else None
        if key is None or not isinstance(transfer, dict):
            return None
        sender, transfer_id = self.keyring.computer_id, str(transfer.get("transfer_id"))
        clear = {name: transfer[name] for name in _CLEAR_TRANSFER_FIELDS if name in transfer}
        if transfer.get("kind") == "chunk":
            header = [sender, phone_id, transfer_id, transfer.get("offset")]
            envelope = e2ee.seal(key, "chunk", transfer_id, header, base64.b64decode(transfer["data"]))
            raw = e2ee.b64decode(envelope["n"]) + e2ee.b64decode(envelope["c"])
            return {**clear, "data": base64.b64encode(raw).decode("ascii")}
        hidden = {name: value for name, value in transfer.items() if name not in clear}
        header = [sender, phone_id, transfer_id, transfer.get("kind"), transfer.get("size"), transfer.get("offset")]
        return {**clear, "sealed": e2ee.seal(key, "transfer", transfer_id, header, json.dumps(hidden).encode("utf-8"))}

    # --- receiving ---

    async def receive(self, message: dict[str, Any]) -> Optional[dict[str, Any]]:
        """The message as the daemon should handle it, or None when it was dealt with here or cannot be trusted."""
        kind = message.get("type")
        if kind in ("ack", "error"):
            return None if self._answered(message) else message
        if kind == "action":
            return await self._receive_action(message.get("action"))
        if kind == "transfer":
            transfer = self._open_transfer(message.get("from_device_id"), message.get("transfer"))
            return None if transfer is None else {**message, "transfer": transfer}
        if kind == "phones":
            ids = message.get("ids")
            if isinstance(ids, list) and self.keyring.sync_phones([i for i in ids if isinstance(i, str)]):
                await self.send_grants()
            return None
        if kind == "key_offer":
            await self._receive_offer(message.get("from_device_id"), message.get("offer"))
            return None
        return message

    async def _receive_action(self, wire: Any) -> Optional[dict[str, Any]]:
        if not isinstance(wire, dict):
            return None
        action = self.keyring.open_action(wire)
        if action is None:
            logger.warning("dropping a command that no trusted phone sealed for this computer, or a repeated one")
            return None
        if action.get("kind") == _FORGET_PHONE:
            phone_id = action.get("phone_id")
            if isinstance(phone_id, str) and self.keyring.forget(phone_id):
                await self.send_grants()
            return None
        if action.get("kind") == _TRUST_PHONE:
            await self._trust_vouched(action.get("phone_id"), action.get("key"))
            return None
        # Who asked, and their plan, are the relay's to say. It stamps both from the authenticated connection, and
        # the command only opened because that phone's key matches.
        stamped = {name: wire[name] for name in ("device_id", "requester_device_id", "plan") if name in wire}
        return {"type": "action", "action": {**action, **stamped}}

    async def _trust_vouched(self, phone_id: Any, key: Any) -> None:
        try:
            public = e2ee.b64decode(key)
            e2ee.shared_secret(e2ee.generate_keypair().private, public)
        except (TypeError, ValueError):
            return
        if isinstance(phone_id, str):
            self.keyring.trust(phone_id, public)
            await self.send_grants()

    async def _receive_offer(self, phone_id: Any, offer: Any) -> None:
        if not isinstance(phone_id, str):
            return
        newly = phone_id not in self.keyring.phone_ids()
        grant = self.keyring.accept_offer(phone_id, offer)
        await self._send_grant(phone_id, grant)
        if grant is not None and newly:
            # The others learn the new phone's key, so one of them can vouch for it elsewhere.
            await self.send_grants(skip=phone_id)

    async def send_grants(self, skip: Optional[str] = None) -> None:
        for phone_id in self.keyring.phone_ids():
            if phone_id != skip and (grant := self.keyring.grant(phone_id)) is not None:
                await self._send_grant(phone_id, grant)

    async def _send_grant(self, phone_id: str, grant: Optional[dict[str, Any]]) -> None:
        message = {"token": self.keyring.config.device_token, "type": "key_grant", "device_id": phone_id, "grant": grant}
        await self.ws.send(json.dumps(message))

    def _open_transfer(self, phone_id: Any, wire: Any) -> Optional[dict[str, Any]]:
        key = self.keyring.pair_key(phone_id) if isinstance(phone_id, str) else None
        if key is None or not isinstance(wire, dict):
            return None
        receiver, transfer_id = self.keyring.computer_id, str(wire.get("transfer_id"))
        clear = {name: wire[name] for name in _CLEAR_TRANSFER_FIELDS if name in wire}
        try:
            if wire.get("kind") == "chunk":
                raw = base64.b64decode(wire["data"], validate=True)
                envelope = {
                    "v": e2ee.VERSION,
                    "n": e2ee.b64encode(raw[: e2ee.NONCE_BYTES]),
                    "c": e2ee.b64encode(raw[e2ee.NONCE_BYTES :]),
                }
                header = [phone_id, receiver, transfer_id, wire.get("offset")]
                data = e2ee.open_sealed(key, "chunk", transfer_id, header, envelope)
                return {**clear, "data": base64.b64encode(data).decode("ascii")}
            header = [phone_id, receiver, transfer_id, wire.get("kind"), wire.get("size"), wire.get("offset")]
            hidden = json.loads(e2ee.open_sealed(key, "transfer", transfer_id, header, wire.get("sealed")))
            return {**hidden, **clear}
        except (e2ee.SealError, KeyError, TypeError, ValueError, binascii.Error, RecursionError):
            logger.warning("dropping a transfer message that does not open")
            return None
