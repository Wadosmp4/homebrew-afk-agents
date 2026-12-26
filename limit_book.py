"""What is known about the usage limits of each account: every window's use and reset time, from the readings that come
with each turn and from the answers to a question (agent_usage.py).

An account is named by whose it is and not by its entry (session_accounts.SessionAccounts.who), so the computer's login
and an added account that are one and the same share all of this.
"""
from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Optional

ALLOWED = "allowed"
WARNING = "allowed_warning"
REJECTED = "rejected"

# Windows that count the use of one model only, by the family of the models they are for.
MODEL_WINDOWS = {"seven_day_opus": "opus", "seven_day_sonnet": "sonnet"}
# A model to go on with when one family is used up. It has a window of its own.
OTHER_MODEL = {"opus": "sonnet", "sonnet": "opus"}
# Paid extra usage. It is what a session goes on with beyond its limits, not one of them.
_PAID = frozenset({"overage"})


def family_of(model: Optional[str]) -> Optional[str]:
    """"opus" for "claude-opus-5-6". None for a model without a window of its own, and when it is not known."""
    return next((family for family in OTHER_MODEL if family in (model or "").lower()), None)


@dataclass(frozen=True)
class Window:
    type: str
    status: str
    # 0 to 100, None when a refusal did not say.
    used_percent: Optional[float]
    # In seconds since 1970, None when not known.
    resets_at: Optional[float]
    read_at: float

    def is_over(self, now: float) -> bool:
        return self.resets_at is not None and self.resets_at <= now

    @property
    def is_reached(self) -> bool:
        return self.status == REJECTED or (self.used_percent is not None and self.used_percent >= 100)

    def counts_for(self, family: Optional[str]) -> bool:
        """A window of one model says nothing about a session on another. Which model runs is not always known."""
        return self.type not in MODEL_WINDOWS or MODEL_WINDOWS[self.type] == family


class LimitBook:
    def __init__(self, clock: Callable[[], float] = time.time) -> None:
        self._clock = clock
        self._windows: dict[str, dict[str, Window]] = {}

    def note(self, who: str, windows: list[Window]) -> None:
        self._windows.setdefault(who, {}).update({w.type: w for w in windows if w.type not in _PAID})

    def forget(self, who: str, window_type: str) -> None:
        self._windows.get(who, {}).pop(window_type, None)

    def window(self, who: str, window_type: str) -> Optional[Window]:
        """The last one read, also when its time has passed."""
        return self._windows.get(who, {}).get(window_type)

    def windows(self, who: str) -> list[Window]:
        """Those of the present. One whose reset time has passed started over, and nothing is known of the new one."""
        now = self._clock()
        return [w for w in self._windows.get(who, {}).values() if not w.is_over(now)]

    def reached(self, who: str, family: Optional[str]) -> list[Window]:
        """The limits that stop a session on this kind of model now."""
        return [w for w in self.windows(who) if w.is_reached and w.counts_for(family)]

    def used(self, who: str, family: Optional[str]) -> Optional[float]:
        """How full the fullest window is that counts, in percent. None when nothing is known."""
        known = [w.used_percent for w in self.windows(who) if w.counts_for(family) and w.used_percent is not None]
        return max(known, default=None)

    def free_at(self, who: str, family: Optional[str]) -> Optional[float]:
        """When all its reached limits have reset. None when it has none, and when one of them did not say."""
        reached = self.reached(who, family)
        if not reached or any(w.resets_at is None for w in reached):
            return None
        return max(w.resets_at for w in reached if w.resets_at is not None)

    def read_at(self, who: str) -> Optional[float]:
        return max((w.read_at for w in self.windows(who)), default=None)


def windows_of_reading(data: Mapping[str, Any], now: float) -> list[Window]:
    """The windows in one `rate_limit` event. Claude Code reports one that changed, and since 2.1.300 or so all of them
    beside it."""
    found: dict[str, Window] = {}
    raw = data.get("raw")
    every = raw.get("unifiedWindows") if isinstance(raw, Mapping) else None
    for window_type, entry in every.items() if isinstance(every, Mapping) else ():
        if isinstance(entry, Mapping):
            found[window_type] = Window(
                window_type,
                entry["status"] if entry.get("status") in (ALLOWED, WARNING, REJECTED) else ALLOWED,
                _percent(entry.get("utilization")),
                _still_to_come(entry.get("resetsAt"), now),
                now,
            )
    window_type, status = data.get("rate_limit_type"), data.get("status")
    if isinstance(window_type, str) and status in (ALLOWED, WARNING, REJECTED):
        beside = found.get(window_type)
        used = _percent(data.get("utilization"))
        found[window_type] = Window(
            window_type,
            status,
            used if used is not None else (beside.used_percent if beside is not None else None),
            _still_to_come(data.get("resets_at"), now) or (beside.resets_at if beside is not None else None),
            now,
        )
    return list(found.values())


def _percent(fraction: Any) -> Optional[float]:
    return float(fraction) * 100 if isinstance(fraction, (int, float)) and not isinstance(fraction, bool) else None


def _still_to_come(value: Any, now: float) -> Optional[float]:
    """A reset time that has passed is the one of the window before: this reading is of the new one, whose time is not
    known yet."""
    moment = float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None
    return moment if moment is not None and moment > now else None
