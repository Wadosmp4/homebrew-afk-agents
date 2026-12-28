"""Actions on this computer's accounts: listing, adding, naming and removing them. Signing in happens at the computer."""
from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime, timezone
from typing import Any, Optional

from ..agent_accounts import CODEX, FOLDER, SECRET, AccountError, AgentAccount
from ..session_accounts import NEEDS_PRO, PRO_ONLY
from . import settings
from .common import requester_of

logger = logging.getLogger(__name__)


async def on_list(ctx, ws, action: dict[str, Any]) -> None:
    await ctx.accounts_view.send(ws, watch=action.get("watch") is True, usage=action.get("usage") is True)


async def on_add(ctx, ws, action: dict[str, Any]) -> None:
    async def add() -> AgentAccount:
        if not await asyncio.to_thread(ctx.accounts.included):
            raise _Refused(PRO_ONLY, NEEDS_PRO)
        account = await asyncio.to_thread(ctx.accounts.store.add, action.get("agent"), action.get("name"))
        # Made before the person runs the command, which signs in to this folder.
        await ctx.accounts.make_folder(account)
        return account

    await _answer(ctx, ws, action, add)


async def on_rename(ctx, ws, action: dict[str, Any]) -> None:
    async def rename() -> AgentAccount:
        account = await _named(ctx, action)
        if account.kind != FOLDER:
            raise _Refused("This account cannot be renamed.")
        await asyncio.to_thread(ctx.accounts.store.rename, account.id, action.get("name"))
        return account

    await _answer(ctx, ws, action, rename)


async def on_remove(ctx, ws, action: dict[str, Any]) -> None:
    async def remove() -> AgentAccount:
        account = await _named(ctx, action)
        if account.kind == SECRET:
            clear = (
                settings.handle_clear_personal_codex_account_token
                if account.agent == CODEX
                else settings.handle_clear_personal_account_token
            )
            await clear(ctx, ws)
            return account
        if account.kind != FOLDER:
            raise _Refused("The computer's own login cannot be removed here.")
        if await ctx.accounts.works(account):
            raise _Refused("A session is working on this account. End or stop it first.")
        if not await ctx.accounts.remove(account):
            raise _Refused(
                f"\u201c{account.name}\u201d could not be signed out on the computer, so it was kept. Try again in a moment."
            )
        return account

    await _answer(ctx, ws, action, remove)


async def on_offer_at_limit(ctx, ws, action: dict[str, Any]) -> None:
    if isinstance(action.get("on"), bool):
        await asyncio.to_thread(ctx.accounts.set_offers_at_limit, action["on"])
    await ctx.accounts_view.send(ws)


async def on_computer_chats_go_on(ctx, ws, action: dict[str, Any]) -> None:
    if isinstance(action.get("on"), bool):
        await ctx.computer_chats.set_goes_on(action["on"])
    await ctx.accounts_view.send(ws)


# ----------------------------------------------------------------------------------------------------------------------


class _Refused(Exception):
    def __init__(self, text: str, code: Optional[str] = None) -> None:
        super().__init__(text)
        self.code = code


async def _named(ctx, action: dict[str, Any]) -> AgentAccount:
    asked = action.get("account_id")
    account = await asyncio.to_thread(ctx.accounts.get, asked) if isinstance(asked, str) else None
    if account is None:
        raise _Refused("That account is no longer on this computer.")
    return account


async def _answer(ctx, ws, action: dict[str, Any], do) -> None:
    """Does it, tells the phone that asked how it went, and every phone how things stand now."""
    reason: Optional[str] = None
    code: Optional[str] = None
    account: Optional[AgentAccount] = None
    try:
        account = await do()
    except _Refused as exc:
        reason, code = str(exc), exc.code
    except AccountError as exc:
        reason = str(exc)
    except Exception:
        # Not its text, which nobody wrote for the person.
        logger.exception("%s failed", action.get("kind"))
        reason = "That did not work on the computer. Try again."
    event = {
        "session_id": "_agent_accounts",
        "event_id": 0,
        "transient": True,
        **requester_of(action),
        "type": "agent_account_result",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "data": {
            "request_id": action.get("request_id") if isinstance(action.get("request_id"), str) else None,
            "ok": reason is None,
            "reason": reason,
            "code": code,
            "account_id": account.id if account is not None else None,
        },
    }
    # First how things stand, so that the phone knows the new account when it hears that it was added.
    await ctx.accounts_view.send(ws, watch=action.get("kind") == "add_agent_account")
    await ws.send(json.dumps({"token": ctx.config.device_token, "type": "event", "event": event}))


ACTIONS = {
    "list_agent_accounts": on_list,
    "add_agent_account": on_add,
    "rename_agent_account": on_rename,
    "remove_agent_account": on_remove,
    "set_offer_accounts_at_limit": on_offer_at_limit,
    "set_computer_chats_go_on": on_computer_chats_go_on,
}
