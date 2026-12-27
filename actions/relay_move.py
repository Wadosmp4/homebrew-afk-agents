"""Following the relay to a new address.

The relay's address is in no public file, so a computer cannot look up where the relay went. The phone app learns it from
an update, and tells every computer paired with it in a sealed command while the old relay still runs
(docs/protocol/e2ee-v1.md, "When the relay moves").

The relay itself cannot send a computer elsewhere. It is not trusted, and one in the wrong hands for an hour could
otherwise take every computer along for good.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import sqlite3
import weakref
from typing import Any, Optional

import websockets

from ..config import update_config_field
from ..invite import check_ws_url
from ..login_requests import connect
from ..secret_store import SecretStoreError

logger = logging.getLogger(__name__)

# A relay whose database was asleep takes up to twenty seconds to answer the first login.
TRIAL_SECONDS = 30.0

# Why this computer stays where it is, as the phone is told (mobile/lib/relay/followRelay.ts).
BAD_ADDRESS = "bad_address"
OLDER_MOVE = "older_move"
UNREACHABLE = "unreachable"
LOGIN_UNKNOWN = "login_unknown"
TOO_OLD = "too_old"
NOT_SAVED = "not_saved"

_REFUSALS = {4401: LOGIN_UNKNOWN, 4402: TOO_OLD}

# One move at a time: two phones can send the same one, and an older one must not be saved over a newer one.
_locks: "weakref.WeakKeyDictionary[Any, asyncio.Lock]" = weakref.WeakKeyDictionary()


async def on_use_relay(ctx, ws: "websockets.WebSocketClientProtocol", action: dict[str, Any]) -> None:
    """`url` is the relay's new https:// address and `move` the number of the move, which only ever rises."""
    async with _locks.setdefault(ctx, asyncio.Lock()):
        reason = await _move(ctx, action.get("url"), action.get("move"))
        if reason is None:
            logger.info("the relay has a new address, connecting there")
        else:
            logger.warning("staying at this relay address: %s", reason)
        # The connection can have dropped during the trial. The phone then asks again, if there is still a need to.
        with contextlib.suppress(OSError, websockets.exceptions.WebSocketException):
            await ctx._send_direct_event(
                ws, "_relay_move", "relay_move", transient=True, moved=reason is None, reason=reason
            )
        # Also when the address was saved before: this connection can have begun just before that, at the old one.
        if reason is None and ctx._active_ws is not None:
            await ctx._active_ws.close()


async def _move(ctx, url: Any, move: Any) -> Optional[str]:
    """None once this computer uses `url`, else why it stays where it is."""
    try:
        address = _websocket_address(url)
    except ValueError:
        return BAD_ADDRESS
    # A phone whose app is older than the last move, or a command held back since then.
    if type(move) is not int or move < ctx.config.relay_move:
        return OLDER_MOVE
    if address == ctx.config.relay_url:
        return None
    reason = await _try_login(ctx, address)
    if reason is not None:
        return reason
    try:
        await asyncio.to_thread(update_config_field, ctx.config_path, relay_url=address, relay_move=move)
    except (SecretStoreError, sqlite3.Error, OSError):
        return NOT_SAVED
    ctx.config.relay_url, ctx.config.relay_move = address, move
    return None


def _websocket_address(url: Any) -> str:
    if not isinstance(url, str) or not url.startswith("http"):
        raise ValueError("not a relay address")
    return check_ws_url("ws" + url.rstrip("/").removeprefix("http") + "/ws/companion")


async def _try_login(ctx, address: str) -> Optional[str]:
    """Logs in at `address` as this computer and hangs up. None when it is this computer's own account there."""

    async def attempt() -> Any:
        async with connect(address, close_timeout=1) as trial:
            await trial.send(json.dumps({**ctx._hello(), "trial": True}))
            return json.loads(await trial.recv())

    try:
        answer = await asyncio.wait_for(attempt(), TRIAL_SECONDS)
    except websockets.exceptions.ConnectionClosed as exc:
        return _REFUSALS.get(exc.code, UNREACHABLE)
    except (OSError, asyncio.TimeoutError, websockets.exceptions.WebSocketException, ValueError):
        return UNREACHABLE
    if not isinstance(answer, dict) or answer.get("type") != "ack":
        return UNREACHABLE
    return None if answer.get("device_id") == ctx.config.computer_id else LOGIN_UNKNOWN
