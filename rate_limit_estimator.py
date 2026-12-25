"""A live guess at how much of a usage window is spent, between two real readings.

The CLI reports a window only when its status changes, so after a reading the number stands still while Claude, and the
subagents that go on after a turn, use more. This counts the tokens the companion's own sessions report (turns through
ResultMessage.model_usage, tasks through their progress and end) and carries the last reading forward.

It is a guess for two reasons that no tuning removes:

1. It is a straight line through this account's own last two readings. How Anthropic computes a window is not
   documented.
2. A limit belongs to the account, and this sees only what sessions of this companion use. Anything else on the account
   (another computer, the web app, the API) makes the guess too low.

A real reading always replaces the guess, and the phone marks a guess as one. One instance serves all sessions, because
they share the account's limit.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional


@dataclass
class _WindowEstimate:
    last_real_utilization: float
    # This estimator's own _cumulative_tokens value at the moment
    # last_real_utilization was reported - the baseline every subsequent
    # estimate() call for this window measures forward from.
    last_real_tokens: int
    # None until a second, distinct real reading lets us compute a slope -
    # a single reading has nothing to calibrate against yet.
    tokens_per_utilization: Optional[float] = None


# Tasks and sessions whose totals are kept. Nothing here says when one is over, so the first seen go first; one that
# is still running then counts its whole total once more, a small error in what is an approximation anyway.
_MAX_TRACKED = 1000


def _remember(totals: dict[str, int], key: str, value: int) -> None:
    totals[key] = value
    if len(totals) > _MAX_TRACKED:
        del totals[next(iter(totals))]


class RateLimitEstimator:
    def __init__(self) -> None:
        self._cumulative_tokens = 0
        self._windows: dict[str, _WindowEstimate] = {}
        # task_id -> last-seen cumulative total_tokens for that task, so a
        # later progress/notification reading for the same task_id
        # contributes only its own delta - TaskUsage.total_tokens is each
        # task's own running total, not an increment since the last one.
        self._task_totals: dict[str, int] = {}
        # session_id -> the running total its last turn reported, and the tokens its tasks have added since.
        self._session_totals: dict[str, int] = {}
        self._counted_from_tasks: dict[str, int] = {}

    def record_turn_usage(
        self, model_usage: Optional[dict[str, Any]], *, session_id: str = "", resumed: bool = False
    ) -> None:
        """ResultMessage.model_usage: keyed by model name, each a claude_agent_sdk.ModelUsage dict. Each turn reports
        the session's running total, subagents included, so only what it grew by is added, less what
        `record_task_usage` already counted of it. `resumed`: the total may carry on from an earlier process, so the
        first one is only where counting starts. None (a CLI that does not report it) is a no-op: an estimate that
        can't advance for a given turn is exactly as honest as this class gets when the input data isn't there."""
        if not model_usage:
            return
        total = sum(
            (entry.get("inputTokens") or 0)
            + (entry.get("outputTokens") or 0)
            + (entry.get("cacheReadInputTokens") or 0)
            + (entry.get("cacheCreationInputTokens") or 0)
            for entry in model_usage.values()
        )
        previous = self._session_totals.get(session_id)
        _remember(self._session_totals, session_id, total)
        counted = self._counted_from_tasks.pop(session_id, 0)
        if previous is None and resumed:
            return
        # A total that went down was reset (`/clear`), and is all new.
        grew = total - previous if previous is not None and total >= previous else total
        self._cumulative_tokens += max(0, grew - counted)

    def record_task_usage(self, task_id: str, usage: Optional[dict[str, Any]], *, session_id: str = "") -> None:
        """TaskProgressMessage/TaskNotificationMessage.usage
        (claude_agent_sdk.TaskUsage) - total_tokens is that task's own
        running cumulative total, so only the delta since the last known
        reading for this exact task_id is added, whether this call came
        from a progress tick or the final notification."""
        if not usage:
            return
        total = usage.get("total_tokens")
        if total is None:
            return
        previous = self._task_totals.get(task_id, 0)
        if total > previous:
            self._cumulative_tokens += total - previous
            counted = self._counted_from_tasks.get(session_id, 0)
            _remember(self._counted_from_tasks, session_id, counted + total - previous)
        _remember(self._task_totals, task_id, total)

    def record_real_reading(self, rate_limit_type: str, utilization: Optional[float]) -> None:
        """A genuine RateLimitEvent for this window. Always replaces the
        stored baseline reading; only recalibrates the slope
        (tokens_per_utilization) when this reading's utilization and the
        estimator's own token counter both moved forward from the previous
        reading - a repeat of the same utilization (nothing changed) or a
        window reset (utilization drops even though tokens rose) would
        poison the slope with a zero/negative denominator instead of
        genuinely recalibrating it. On a reset, the stale pre-reset slope
        is kept rather than discarded - it's a reasonable estimate of this
        account's own token-cost-per-percent to keep extrapolating from
        until the next post-reset pair of readings recalibrates it
        properly; explicit reset detection isn't needed for this to
        self-heal."""
        if utilization is None:
            return
        previous = self._windows.get(rate_limit_type)
        tokens_per_utilization = previous.tokens_per_utilization if previous else None
        if previous is not None:
            token_delta = self._cumulative_tokens - previous.last_real_tokens
            utilization_delta = utilization - previous.last_real_utilization
            if token_delta > 0 and utilization_delta > 0:
                tokens_per_utilization = token_delta / utilization_delta
        self._windows[rate_limit_type] = _WindowEstimate(
            last_real_utilization=utilization,
            last_real_tokens=self._cumulative_tokens,
            tokens_per_utilization=tokens_per_utilization,
        )

    def estimate(self, rate_limit_type: str) -> Optional[float]:
        """Best current guess at this window's utilization (0.0-1.0), or
        None when no real reading has ever arrived for it, or one has but
        hasn't calibrated a slope yet (needs a second distinct reading
        first) - both cases mean there is nothing honest to extrapolate,
        not a zero. Clamped to 1.0: this window's own utilization can't
        exceed "fully consumed" (a separate "overage" rate_limit_type
        tracks pay-as-you-go usage beyond it, not this window going over
        100%), and an unbounded compounding extrapolation over a long gap
        between real readings could otherwise drift well past it."""
        window = self._windows.get(rate_limit_type)
        if window is None or window.tokens_per_utilization is None:
            return None
        token_delta = self._cumulative_tokens - window.last_real_tokens
        if token_delta <= 0:
            return window.last_real_utilization
        return min(1.0, window.last_real_utilization + token_delta / window.tokens_per_utilization)

    def calibrated_types(self) -> list[str]:
        """Every rate_limit_type with enough real history to extrapolate
        from right now - the set SDKAdapter should emit a fresh
        rate_limit_estimate for after recording new usage."""
        return [rate_limit_type for rate_limit_type, window in self._windows.items() if window.tokens_per_utilization is not None]
