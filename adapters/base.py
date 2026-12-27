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

    "session_ended" ends it, after what is already in the queue behind that: the daemon can add an event in answer to one
    that came just before (an agent-limit offer after a rejected rate limit), and that one would otherwise never be
    sent. Only what is there at that moment is taken, so this never waits. An "error" ends nothing: a turn failed, and
    the session goes on."""
    while True:
        event = await session.events.get()
        if event is None:
            return  # see `release_subscribers`
        if event.type == "session_ended":
            session.end_taken = True
        yield event
        if event.type == "session_ended":
            while not session.events.empty():
                queued = session.events.get_nowait()
                if queued is None:
                    return
                yield queued
            return


class OwnSessions:
    """The sessions of an adapter that runs them itself. A session that is ended is off the list at once, so that nothing
    more is asked of it, but the phone must still hear that it ended, and between two connections (and for a moment after
    each is made) nobody is subscribed. So it is kept aside until its `session_ended` has been taken."""

    def __init__(self) -> None:
        self._sessions: dict[str, Any] = {}
        self._leaving: dict[str, Any] = {}

    def discover_sessions(self) -> list[str]:
        return list(self._sessions)

    def leaving_sessions(self) -> list[str]:
        """Those no longer listed whose end nobody has taken yet."""
        return [session_id for session_id in self._leaving if session_id not in self._sessions]

    def _let_go(self, session_id: str) -> Optional[Any]:
        """Takes a session off the list. The caller must see to it that `session_ended` is emitted."""
        session = self._sessions.pop(session_id, None)
        if session is not None and not session.end_taken:
            self._leaving[session_id] = session
        return session

    def take_waiting(self, session_id: str) -> list[Event]:
        """What nobody has taken yet of this session's events."""
        session = self._sessions.get(session_id) or self._leaving.get(session_id)
        taken: list[Event] = []
        while session is not None and not session.events.empty():
            if (event := session.events.get_nowait()) is not None:
                taken.append(event)
        return taken

    async def subscribe(self, session_id: str) -> AsyncIterator[Event]:
        """This session's events as they occur, until it ends."""
        session = self._sessions.get(session_id) or self._leaving.get(session_id)
        if session is None:
            raise KeyError(f"no such session: {session_id}")
        async for event in drain_session_events(session):
            if session.end_taken and self._leaving.get(session_id) is session:
                del self._leaving[session_id]
            yield event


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
    # `client_action_id` is the phone's own name for this message; its echo (`user_message`) carries it.
    async def send_message(
        self, session_id: str, text: str, attachments: Sequence[Any] = (), *, client_action_id: Optional[str] = None
    ) -> Any: ...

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
