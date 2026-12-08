"""The account's plan as the relay last sent it, and the two limits this computer applies from it.

The relay enforces every limit that costs it something. The AI risk judge and past-session history never pass
through the relay, so they are applied here, from the relay's `{"type": "plan", ...}` message (relay/gateway.py,
relay/plans.py `plan_to_wire`):

- the judge runs only on Pro; on free, a call the rules can't decide goes to the phone, as with the judge off;
- on free, sessions whose last activity is older than the plan's `free_limits.history_days` are withheld.

Only that message changes the plan here. Phone actions also arrive stamped with the plan, but a relay too old to
stamp it would forward whatever the phone put there, so the stamp is not trusted.

Until a plan arrives (an older relay sends none, and nothing is kept across restarts) the companion behaves as it
did before plans existed: the judge follows local config and all history shows. A plan received once is kept across
reconnects, so a dropped connection never turns the judge back on for a free account.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Optional

FREE = "free"
PRO = "pro"


@dataclass(frozen=True)
class Plan:
    tier: str
    source: Optional[str]
    # Only set on free: how many days back past sessions stay visible.
    history_days: Optional[int]
    paused: bool


def _parse(message: Any) -> Optional[Plan]:
    """The plan in `message`, or None when it is not one this companion can apply safely."""
    if not isinstance(message, dict):
        return None
    tier = message.get("tier")
    if tier not in (FREE, PRO):
        return None
    history_days: Optional[int] = None
    if tier == FREE:
        limits = message.get("free_limits")
        days = limits.get("history_days") if isinstance(limits, dict) else None
        # bool is an int subclass; `true` is not a number of days.
        if not isinstance(days, int) or isinstance(days, bool) or days < 0:
            return None
        history_days = days
    source = message.get("source")
    return Plan(
        tier=tier,
        source=source if isinstance(source, str) else None,
        history_days=history_days,
        paused=message.get("paused") is True,
    )


class PlanState:
    def __init__(self, *, clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc)):
        self._clock = clock
        self._plan: Optional[Plan] = None

    def update(self, message: Any) -> bool:
        """Takes a `plan` message from the relay. Returns whether what this computer applies changed; a malformed
        message changes nothing and keeps the previous plan."""
        plan = _parse(message)
        if plan is None or plan == self._plan:
            return False
        self._plan = plan
        return True

    @property
    def known(self) -> bool:
        return self._plan is not None

    @property
    def tier(self) -> Optional[str]:
        return self._plan.tier if self._plan is not None else None

    @property
    def paused(self) -> bool:
        """The relay refuses new work for a paused computer; nothing here changes because of it."""
        return self._plan is not None and self._plan.paused

    def judge_allowed(self) -> bool:
        return self._plan is None or self._plan.tier == PRO

    def history_days(self) -> Optional[int]:
        """The visible history window in days, or None when nothing is withheld."""
        return self._plan.history_days if self._plan is not None else None

    def history_cutoff(self) -> Optional[datetime]:
        """Sessions last active before this are withheld; None when nothing is."""
        days = self.history_days()
        return None if days is None else self._clock() - timedelta(days=days)

    def describe(self) -> str:
        """A one-line summary for the log, free of anything account-identifying."""
        if self._plan is None:
            return "none"
        paused = ", this computer is paused" if self._plan.paused else ""
        return f"{self._plan.tier} ({self._plan.source or 'unknown source'}{paused})"
