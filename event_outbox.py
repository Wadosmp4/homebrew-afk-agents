"""Events the relay has not confirmed storing yet.

A connection that has died still accepts writes for up to twenty seconds, and whatever was written into it is gone. An
event is therefore kept here from before it is first written until the relay confirms it, and written again first thing
on the next connection. The relay may have stored it and only its answer was lost: `ref` lets it recognise the repeat,
and a phone ignores a sealed event whose sequence number it has already applied."""
from __future__ import annotations

import itertools
import logging
import secrets
from collections import OrderedDict
from typing import Any, Container, Optional

logger = logging.getLogger(__name__)

# How many connections in a row may end on the same event before it is given up. The oldest goes first on each, so one
# that ends the connection every time (the relay fails on it, or it is too large for this network) would keep all the
# others from ever arriving. Only connections the relay accepted count: with its database gone it accepts none.
MAX_CONNECTIONS_PER_EVENT = 20
# The relay's answers that mean an event will never be stored, however often it is sent.
_FINAL_REFUSALS = frozenset({"malformed_event", "unsealed_event", "plan_limit"})
RATE_LIMITED = "event_rate_limited"


def needs_confirmation(event: dict[str, Any]) -> bool:
    """Whether the relay stores this event. Answers to a phone's request and `_` snapshots only matter to a phone that
    is looking now, and are asked for again."""
    return event.get("transient") is not True and not str(event.get("session_id", "")).startswith("_")


class EventOutbox:
    """Lives as long as the daemon, across connections. Kept in the order the events were added."""

    def __init__(self) -> None:
        # A restarted daemon numbers from one again, and the relay still remembers the last one's.
        self._run = secrets.token_hex(6)
        self._numbers = itertools.count(1)
        self._waiting: OrderedDict[str, dict[str, Any]] = OrderedDict()
        # The oldest event when a connection last ended on it, and how many in a row have.
        self._suspect: tuple[Optional[str], int] = (None, 0)
        self._relay_names_refs = False

    def __len__(self) -> int:
        return len(self._waiting)

    def add(self, sealed_event: dict[str, Any]) -> str:
        ref = f"{self._run}.{next(self._numbers)}"
        self._waiting[ref] = sealed_event
        return ref

    def clear(self) -> None:
        self._waiting.clear()

    def waiting(self) -> list[tuple[str, dict[str, Any]]]:
        return list(self._waiting.items())

    def get(self, ref: str) -> Optional[dict[str, Any]]:
        return self._waiting.get(ref)

    def connection_ended(self, written: Container[str]) -> None:
        """`written`: the refs that were sent on the connection that has just ended."""
        oldest = next(iter(self._waiting), None)
        if oldest is None or oldest not in written:
            return
        ref, times = self._suspect
        self._suspect = (oldest, times + 1 if ref == oldest else 1)
        if self._suspect[1] >= MAX_CONNECTIONS_PER_EVENT:
            event = self._waiting.pop(oldest)
            logger.error(
                "giving up on a %s event of session %s: %d connections in a row ended on it",
                event.get("type"), event.get("session_id"), self._suspect[1],
            )

    def settle(self, reply: dict[str, Any]) -> Optional[str]:
        """Takes one answer from the relay. Returns the ref of an event it was too busy for, to be sent again."""
        kind, detail = reply.get("type"), reply.get("detail")
        stored = kind == "ack" and isinstance(reply.get("event_id"), int)
        refused = kind == "error" and detail in _FINAL_REFUSALS
        busy = kind == "error" and detail == RATE_LIMITED
        if not (stored or refused or busy):
            return None
        ref = reply.get("ref")
        if isinstance(ref, str):
            self._relay_names_refs = True
        elif self._relay_names_refs:
            return None  # about an event that was sent without one, and is not kept here
        else:
            # A relay from before `ref` answers in the order it was sent, so this is about the oldest.
            ref = next(iter(self._waiting), None)
        if ref not in self._waiting:
            return None
        if busy:
            if not self._relay_names_refs:
                self._waiting.move_to_end(ref)  # the next answer is about the one after it
            return ref
        del self._waiting[ref]
        return None
