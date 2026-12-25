"""What every adapter offers the daemon, which picks the one that owns a session and calls it through
`AdapterProtocol`. A `typing.Protocol`, so the adapters need no common base class.

A method an adapter cannot carry out stays in the protocol and returns `UnsupportedOperation`: the phone then gets a
clear answer instead of an error.

`set_session_auto_approve` is left out: it only means something for a watched session. What a Claude session run here
may do is decided by its permission mode."""
from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from typing import Any, Optional, Protocol, runtime_checkable

from .events import Event


@dataclass(frozen=True)
class UnsupportedOperation:
    """A capability a given adapter genuinely doesn't have, reported rather
    than raised, so a phone tapping an unavailable control gets a clear
    "can't do that" instead of a generic error. `reason` has no default, so
    that each call site states its own."""

    operation: str
    reason: str


def release_subscribers(session: Any) -> None:
    """Ends the subscriptions to a session that another one is about to replace under the same id. The daemon forwards
    each id once, so a subscription left waiting on the old one would keep the new one's events from ever being sent."""
    session.events.put_nowait(None)


async def drain_session_events(session: Any) -> AsyncIterator[Event]:
    """The body of every adapter's `subscribe()`, for any `session` with an `.events` queue.

    "session_ended" and "error" end the subscription, after what is already in the queue behind them: the daemon can
    add an event in answer to one that came just before (an agent-limit offer after a rejected rate limit), and that
    one would otherwise never be sent. Only what is there at that moment is taken, so this never waits."""
    while True:
        event = await session.events.get()
        if event is None:
            return  # see `release_subscribers`
        yield event
        if event.type in ("session_ended", "error"):
            while not session.events.empty():
                queued = session.events.get_nowait()
                if queued is None:
                    return
                yield queued
            return


async def cancel_and_wait(task: Optional[Any]) -> None:
    """Cancels a background task and waits until it is over. Without the wait the task can outlive its owner and
    surface later as "Task was destroyed but it is pending!" against whatever runs next. None is a no-op."""
    if task is None:
        return
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task


@runtime_checkable
class AdapterProtocol(Protocol):
    def discover_sessions(self) -> list[str]: ...

    # `attachments` holds resolved `companion.attachments.IncomingFile` records, in the order the phone sent them.
    async def send_message(self, session_id: str, text: str, attachments: Sequence[Any] = ()) -> Any: ...

    async def interrupt(self, session_id: str) -> Any: ...

    async def compact(self, session_id: str) -> Any: ...

    async def disconnect(self, session_id: str) -> Any: ...

    async def respond_to_permission(
        self, session_id: str, request_id: str, decision: str, *, message: str = ""
    ) -> Any: ...

    def get_cwd(self, session_id: str) -> Optional[str]: ...

    def is_active(self, session_id: str) -> Optional[bool]: ...

    def emit_custom(self, session_id: str, type_: str, **data: Any) -> None: ...

    def subscribe(self, session_id: str) -> AsyncIterator[Event]: ...
