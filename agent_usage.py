"""Asks an account how much of its limits it has used, without sending a message.

Claude Code answers this to a control request that the SDK has no public method for, so the request and the shape of its
answer are known here only. Whatever goes wrong is "not known", which the phone shows as such.
"""
from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable
from datetime import datetime
from typing import Any, Optional

from .adapters.base import cancel_and_wait
from .agent_accounts import CLAUDE, AgentAccount
from .codex_questions import ask_codex
from .limit_book import ALLOWED, REJECTED, LimitBook, Window

logger = logging.getLogger(__name__)

# An answer takes one to two seconds, with the start of a process.
ANSWER_SECONDS = 15.0
# An answer is used again for this long: a phone that opens three screens asks three times.
FRESH_SECONDS = 60.0

_WINDOWS = ("five_hour", "seven_day", "seven_day_opus", "seven_day_sonnet")


async def ask_claude(client: Any) -> Optional[list[Window]]:
    """The windows of the account this connected client runs on, None when it does not say."""
    try:
        answer = await asyncio.wait_for(client._query._send_control_request({"subtype": "get_usage"}), ANSWER_SECONDS)
    except Exception as exc:
        logger.info("claude did not say how much is used (%s)", type(exc).__name__)
        return None
    return windows_of_answer(answer, time.time())


def windows_of_answer(answer: Any, now: float) -> Optional[list[Window]]:
    limits = answer.get("rate_limits") if isinstance(answer, dict) else None
    if not isinstance(limits, dict):
        return None
    found = []
    for window_type in _WINDOWS:
        entry = limits.get(window_type)
        used = entry.get("utilization") if isinstance(entry, dict) else None
        if isinstance(used, (int, float)) and not isinstance(used, bool):
            found.append(
                Window(window_type, REJECTED if used >= 100 else ALLOWED, float(used), _seconds(entry.get("resets_at")), now)
            )
    return found or None


def _seconds(text: Any) -> Optional[float]:
    try:
        moment = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except (AttributeError, ValueError):
        return None
    return moment.timestamp() if moment.tzinfo is not None else None


class UsageQuestions:
    def __init__(self, ctx: Any, book: LimitBook, clock: Callable[[], float] = time.time) -> None:
        self._ctx = ctx
        self._book = book
        self._clock = clock
        self._answered: dict[str, float] = {}
        # One question for an account at a time. Those who ask meanwhile take its answer.
        self._locks: dict[str, asyncio.Lock] = {}
        # The programs started to be asked something, each with where its answer goes.
        self._started: dict[asyncio.Task, asyncio.Future] = {}

    async def stop(self) -> None:
        """One that is closing already is waited for: cut short, it would be left running."""
        for task, answer in list(self._started.items()):
            if answer.done():
                await asyncio.wait([task])
            else:
                await cancel_and_wait(task)

    async def ask(self, account: AgentAccount, *, fresh: bool = False) -> bool:
        """Brings the book up to date for this account. False when nothing could be learned."""
        who = await asyncio.to_thread(self._ctx.accounts.who, account)
        asked_at = self._clock()
        async with self._locks.setdefault(who, asyncio.Lock()):
            answered = self._answered.get(who)
            if answered is not None and answered >= (asked_at if fresh else asked_at - FRESH_SECONDS):
                return True
            windows = await self._windows(account)
            if windows is None:
                return False
            self._book.note(who, windows)
            self._answered[who] = self._clock()
            return True

    async def _windows(self, account: AgentAccount) -> Optional[list[Window]]:
        ask = ask_claude if account.agent == CLAUDE else ask_codex
        adapter = self._ctx.sdk_adapter if account.agent == CLAUDE else self._ctx.codex_adapter
        # A session that is open answers at once.
        for session_id in await self._ctx.accounts.open_sessions(account):
            client = adapter.client_of(session_id)
            if client is not None and (windows := await ask(client)) is not None:
                return windows
        answer: asyncio.Future = asyncio.get_running_loop().create_future()
        task = asyncio.create_task(self._ask_a_new_one(account, ask, answer))
        self._started[task] = answer
        task.add_done_callback(self._started.pop)
        try:
            return await answer
        except asyncio.CancelledError:
            # Not when the answer was there: then it is closing.
            if answer.cancelled():
                task.cancel()
            raise

    async def _ask_a_new_one(self, account: AgentAccount, ask: Callable[[Any], Any], answer: asyncio.Future) -> None:
        """Runs as a task of its own, so that nobody waits for the program to close once it has answered. That takes most of
        a second."""
        try:
            async with self._ctx.accounts.quiet_client(account) as client:
                windows = await ask(client)
                if not answer.done():
                    answer.set_result(windows)
        except Exception as exc:
            logger.info("could not start %s to ask how much is used (%s)", account.agent, type(exc).__name__)
        finally:
            if not answer.done():
                answer.set_result(None)
