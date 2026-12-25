"""The relay connection with end-to-end encryption on it. Everything the companion sends or receives passes through
here, so no send site can leave a message readable. See docs/protocol/e2ee-v1.md."""
from __future__ import annotations

import asyncio
import base64
import binascii
import contextlib
import json
import logging
from typing import Any, Optional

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
# How long to wait before sending again an event the relay was too busy for.
BUSY_RETRY_SECONDS = 1.0


def _trim(value: Any, limit: int) -> Any:
    if isinstance(value, str):
        return value if len(value) <= limit else value[:limit] + "... (shortened: too large to send)"
    if isinstance(value, list):
        return [_trim(item, limit) for item in value]
    if isinstance(value, dict):
        return {key: _trim(item, limit) for key, item in value.items()}
    return value


class SealedLink:
    def __init__(self, ws: Any, keyring: Keyring, outbox: Optional[EventOutbox] = None) -> None:
        self.ws = ws
        self.keyring = keyring
        self.outbox = outbox if outbox is not None else EventOutbox()
        # What earlier connections left unconfirmed. Events sent from now on wait until it has been written to this
        # connection, so a session's events reach the relay in the order they happened.
        self._unconfirmed = self.outbox.waiting()
        self._caught_up = asyncio.Event()
        if not self._unconfirmed:
            self._caught_up.set()
        self.is_over = False
        self._retries: set[asyncio.Task] = set()
        self._written: set[str] = set()

    def __aiter__(self):
        return self.ws.__aiter__()

    async def close(self, *args: Any, **kwargs: Any) -> None:
        await self.ws.close(*args, **kwargs)

    def ended(self) -> None:
        """The connection is over."""
        self.is_over = True
        # Whoever still waits to write to it finds that out now, instead of waiting for good.
        self._caught_up.set()
        for task in self._retries:
            task.cancel()
        self.outbox.connection_ended(self._written)

    # --- sending ---

    async def send(self, text: str) -> None:
        message = json.loads(text)
        if message.get("type") == "event":
            event = self._seal_event(message["event"])
            if event is None:
                return
            if not needs_confirmation(event):
                await self._write_event(event)
                return
            # Kept before anything here can wait: a caller cancelled from now on has not lost it.
            ref = self.outbox.add(event)
            await self._caught_up.wait()
            await self._write_event(event, ref)
            return
        if message.get("type") == "transfer":
            sealed = self._seal_transfer(message.get("device_id"), message.get("transfer"))
            frame = None if sealed is None else json.dumps({**message, "transfer": sealed})
        else:
            frame = text
        if frame is not None:
            await self.ws.send(frame)

    async def resend_unconfirmed(self) -> None:
        """Runs once at the start of a connection, beside the loop that reads the answers."""
        for ref, event in self._unconfirmed:
            await self._write_event(event, ref)
        if self._unconfirmed:
            logger.info("sent %d events again that the relay had not confirmed", len(self._unconfirmed))
            self._unconfirmed = []
        self._caught_up.set()

    async def _send_when_less_busy(self, ref: str) -> None:
        await asyncio.sleep(BUSY_RETRY_SECONDS)
        event = self.outbox.get(ref)
        if event is not None:
            with contextlib.suppress(OSError, websockets.exceptions.WebSocketException):
                await self._write_event(event, ref)

    async def _write_event(self, event: dict[str, Any], ref: Optional[str] = None) -> None:
        if ref is not None:
            self._written.add(ref)
        # The token is added as it is written, because it may have been replaced since the event was sealed.
        await self.ws.send(self._event_frame(event, ref))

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
            busy = self.outbox.settle(message)
            if busy is not None:
                task = asyncio.create_task(self._send_when_less_busy(busy))
                self._retries.add(task)
                task.add_done_callback(self._retries.discard)
            return message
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
