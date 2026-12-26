"""What the phone sees of this computer's accounts: one snapshot of all of them, sent when a phone asks and when
something in it changes.

A snapshot and not events of sessions, because an event of a session moves it to the top of the phone's list. The relay
does not say when a phone connects, so a phone asks each time it does.
"""
from __future__ import annotations

import asyncio
import json
import logging
import sqlite3
from datetime import datetime, timezone
from time import monotonic
from typing import Any, Optional

from . import account_state, login_identity
from .account_state import AccountState
from .agent_accounts import AGENTS, CLAUDE, FOLDER, OWN, AgentAccount

logger = logging.getLogger(__name__)

SESSION_ID = "_agent_accounts"
EVENT = "agent_accounts"

# While a phone shows the accounts or a card with a sign-in command, a new sign-in in the terminal appears by itself.
# The phone repeats its request before the time is over for as long as it does.
WATCH_SECONDS = 90.0
LOOK_EVERY_SECONDS = 3.0


class AccountsView:
    def __init__(self, ctx: Any) -> None:
        self._ctx = ctx
        self._sent: Optional[str] = None
        self._watch_until = 0.0
        self._watching: Optional[asyncio.Task] = None
        self._sending: Optional[asyncio.Task] = None
        self._send_again = False
        self._lock = asyncio.Lock()

    # -- when it is sent -----------------------------------------------------------------------------------------------

    async def send(self, ws: Any, *, watch: bool = False) -> None:
        """For a phone that asks."""
        await self._send(ws, always=True)
        if watch:
            self._watch_until = monotonic() + WATCH_SECONDS
            if self._watching is None or self._watching.done():
                self._watching = asyncio.create_task(self._watch())

    def changed(self) -> None:
        """Something in it may be different: every phone is told, if it is. Many calls at once make one or two looks."""
        if self._sending is not None and not self._sending.done():
            self._send_again = True
            return
        self._sending = asyncio.create_task(self._send_changes())

    async def _send_changes(self) -> None:
        while True:
            self._send_again = False
            ws = self._ctx._active_ws
            # Without a connection the phones ask when there is one again.
            if ws is not None:
                await self._send(ws, always=False)
            if not self._send_again:
                return

    async def _watch(self) -> None:
        while monotonic() < self._watch_until:
            await asyncio.sleep(LOOK_EVERY_SECONDS)
            if self._ctx._active_ws is None:
                return
            await self._send(self._ctx._active_ws, always=False)

    async def _send(self, ws: Any, *, always: bool) -> None:
        async with self._lock:
            try:
                data = await self.snapshot()
            except (sqlite3.Error, OSError):
                logger.exception("could not list the accounts")
                return
            text = json.dumps(data, sort_keys=True)
            if text == self._sent and not always:
                return
            self._sent = text
            event = {
                "session_id": SESSION_ID,
                "event_id": 0,
                "transient": True,
                "type": EVENT,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "data": data,
            }
            await ws.send(json.dumps({"token": self._ctx.config.device_token, "type": "event", "event": event}))

    async def note_plan(self, before: Optional[str]) -> None:
        """Called for every word of the relay about the plan. `before` is the tier until then, None when this is the
        first: a phone that needs the accounts asks for them after connecting."""
        if before is not None and before != self._ctx.plan_state.tier:
            self.changed()
        try:
            await asyncio.to_thread(self._ctx.accounts.note_plan)
        except (sqlite3.Error, OSError):
            logger.exception("could not keep the plan for after a restart")

    # -- what is in it -------------------------------------------------------------------------------------------------

    async def snapshot(self) -> dict[str, Any]:
        accounts = self._ctx.accounts
        listed = [account for agent in AGENTS for account in await asyncio.to_thread(accounts.all, agent)]
        entries = await asyncio.gather(*(self._entry(account) for account in listed))
        return {
            "accounts": list(entries),
            # Whether accounts beside the computer's own login can be used. Without Pro they are shown locked.
            "included": await asyncio.to_thread(accounts.included),
            "offer_at_limit": await asyncio.to_thread(accounts.offers_at_limit),
            # What a project starts with that has no choice of its own.
            "usual": {agent: accounts.usual(agent).id for agent in AGENTS},
        }

    async def _entry(self, account: AgentAccount) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "id": account.id,
            "agent": account.agent,
            "kind": account.kind,
            "name": account.name,
            "address": None,
            "organization": None,
            "plan": None,
            "status": None,
            "problem": None,
            "signed_in_until": None,
            "sign_in_command": None,
            # The added account that the computer's own login is.
            "same_as": None,
        }
        if account.kind == OWN:
            await self._describe_own(account, entry)
        elif account.kind == FOLDER:
            await self._describe_added(account, entry)
        return entry

    async def _describe_own(self, account: AgentAccount, entry: dict[str, Any]) -> None:
        if account.agent != CLAUDE:
            return
        login = await asyncio.to_thread(self._ctx.accounts.login, account)
        if login is None:
            return
        _name_login(entry, login)
        entry["status"] = account_state.SIGNED_IN
        added = await asyncio.to_thread(self._ctx.accounts.with_login, login)
        entry["same_as"] = added.id if added is not None else None

    async def _describe_added(self, account: AgentAccount, entry: dict[str, Any]) -> None:
        accounts = self._ctx.accounts
        state: AccountState = await accounts.state(account)
        login = state.login if state.status in (account_state.SIGNED_IN, account_state.FOLDER, account_state.TWIN) else account.login
        if login is not None:
            _name_login(entry, login)
        entry.update(
            status=state.status,
            problem=account_state.why_not(account, state),
            plan=state.plan,
            signed_in_until=state.ends_at,
            sign_in_command=await accounts.checks.sign_in_command(account),
        )


def _name_login(entry: dict[str, Any], login: login_identity.Login) -> None:
    entry["address"] = login.address
    entry["organization"] = login.company
