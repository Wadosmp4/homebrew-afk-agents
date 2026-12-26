"""What a connected Codex says about its account, without a message: who is signed in, and how much is used.

Codex names an address and a plan and no organization. One address can have a private plan and a seat in a workspace,
which are two accounts, so whether the plan is a workspace's stands in for the organization. A change of plan within
either is not another account.
"""
from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import AsyncIterator, Mapping
from typing import Any, Optional

from .adapters.codex_adapter import window_name
from .limit_book import ALLOWED, REJECTED, Window
from .login_identity import Login

logger = logging.getLogger(__name__)

ANSWER_SECONDS = 15.0
_PRIVATE_PLANS = frozenset({"free", "go", "plus", "pro", "prolite"})


@contextlib.asynccontextmanager
async def quiet_codex(adapter: Any, env: Optional[Mapping[str, str]]) -> AsyncIterator[Any]:
    """Codex started only to be asked something. It has no conversation, so nothing is left behind."""
    client = adapter.client_for(env)
    try:
        yield client
    finally:
        with contextlib.suppress(Exception):
            await asyncio.wait_for(client.close(), ANSWER_SECONDS)


async def who_is_signed_in(client: Any) -> tuple[Optional[Login], Optional[str]]:
    """(login, plan), None for what is not known: a key has no address, and nobody may be signed in."""
    try:
        answer = await asyncio.wait_for(client.account(), ANSWER_SECONDS)
    except Exception as exc:
        logger.info("Codex did not say who is signed in (%s)", type(exc).__name__)
        return None, None
    account = getattr(answer, "account", None)
    account = getattr(account, "root", account)
    address = getattr(account, "email", None)
    plan = getattr(account, "plan_type", None)
    plan = getattr(plan, "value", plan)
    if not isinstance(address, str) or not address:
        return None, None
    return Login(address, "private" if plan in _PRIVATE_PLANS else "workspace", address), plan


async def ask_codex(client: Any) -> Optional[list[Window]]:
    """The usage windows of the account this client runs on, None when it does not say, as for a key."""
    try:
        from openai_codex.generated.v2_all import GetAccountRateLimitsResponse

        answer = await asyncio.wait_for(
            client._client.request("account/rateLimits/read", None, response_model=GetAccountRateLimitsResponse),
            ANSWER_SECONDS,
        )
        snapshot = answer.rate_limits
    except Exception as exc:
        logger.info("Codex did not say how much is used (%s)", type(exc).__name__)
        return None
    now = time.time()
    return [
        Window(
            window_name(name, window),
            REJECTED if window.used_percent >= 100 else ALLOWED,
            float(window.used_percent),
            float(window.resets_at) if window.resets_at is not None else None,
            now,
        )
        for name, window in (("primary", snapshot.primary), ("secondary", snapshot.secondary))
        if window is not None
    ] or None
