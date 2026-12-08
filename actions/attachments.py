"""Files the agent sent to the phone: the phone downloads one with `fetch_file`.

    {"kind": "fetch_file", "session_id", "offer_id", "requester_device_id", "client_action_id"?}

`offer_id` comes from a `file_offer` event. Only a copy this computer kept in the session's `outgoing/` folder can be
fetched, never a path. The copy is served from disk, so the session need not be running: a download never resumes
or wakes it. The relay sets `requester_device_id` to the phone that sent the action, whatever the phone
put there, and the transfer goes to that phone only. Refusals are an `action_rejected` event with `reason`:

  - `not_offered`: no such offer in this session (or the id is not an id at all).
  - `expired`: the copy was offered but has since been deleted by the retention sweep.
"""
from __future__ import annotations

import asyncio
import functools
import logging
from typing import Any

from ..attachments import is_valid_id

logger = logging.getLogger(__name__)


async def on_fetch_file(ctx, ws, action: dict[str, Any]) -> None:
    session_id = action.get("session_id")
    offer_id = action.get("offer_id")

    async def reject(reason: str) -> None:
        await ctx.emit_session_event(
            ws,
            session_id,
            "action_rejected",
            reason=reason,
            offer_id=offer_id if is_valid_id(offer_id) else None,
            client_action_id=action.get("client_action_id"),
        )

    if not is_valid_id(session_id):
        logger.warning("fetch_file with an invalid session id")
        return
    if not is_valid_id(offer_id):
        await reject("not_offered")
        return
    file = await asyncio.to_thread(ctx.attachments.lookup_outgoing, session_id, offer_id)
    if file is None:
        swept = await asyncio.to_thread(ctx.attachments.was_swept, session_id, offer_id)
        await reject("expired" if swept else "not_offered")
        return
    requester = action.get("requester_device_id")
    if not isinstance(requester, str) or not requester:
        # The relay always sets it; without it there is no phone to address.
        logger.warning("fetch_file for %s arrived with no requester", offer_id)
        return
    ws = ctx._active_ws
    if ws is None or ctx.outgoing_transfers is None:
        # The connection dropped since the action arrived; the phone fetches again once it is back.
        logger.info("fetch_file for %s dropped: no connection to the relay", offer_id)
        return
    await ctx.outgoing_transfers.start(file, requester, functools.partial(ctx._send_transfer, ws))


ACTIONS = {
    "fetch_file": on_fetch_file,
}
