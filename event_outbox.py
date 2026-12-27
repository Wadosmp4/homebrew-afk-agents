"""Events the relay has not confirmed storing yet.

A connection that has died still accepts writes for up to twenty seconds, and whatever was written into it is gone. An
event is therefore kept here from before it is first written until the relay confirms it, and written again first thing
on the next connection. The relay may have stored it and only its answer was lost: `ref` lets it recognise the repeat,
and a phone ignores a sealed event whose sequence number it has already applied.

The companion can stop while events wait: an update, a reboot, a crash. So those that wait longer than a moment are also
kept on disk, sealed as they are, and the next run sends them first."""
from __future__ import annotations

import asyncio
import contextlib
import itertools
import json
import logging
import secrets
import sqlite3
from collections import OrderedDict
from typing import Any, Container, Optional

from . import private_files

logger = logging.getLogger(__name__)

# How many connections in a row may end on the same event before it is given up. The oldest goes first on each, so one
# that ends the connection every time (the relay fails on it, or it is too large for this network) would keep all the
# others from ever arriving. Only connections the relay accepted count: with its database gone it accepts none.
MAX_CONNECTIONS_PER_EVENT = 20
# The relay's answers that mean an event will never be stored, however often it is sent.
_FINAL_REFUSALS = frozenset({"malformed_event", "unsealed_event", "plan_limit"})
RATE_LIMITED = "event_rate_limited"
_TABLE = "CREATE TABLE IF NOT EXISTS unsent_events (ref TEXT PRIMARY KEY, event TEXT)"


def needs_confirmation(event: dict[str, Any]) -> bool:
    """Whether the relay stores this event. Answers to a phone's request and `_` snapshots only matter to a phone that
    is looking now, and are asked for again."""
    return event.get("transient") is not True and not str(event.get("session_id", "")).startswith("_")


class EventOutbox:
    """Lives as long as the daemon, across connections. Kept in the order the events were added. Without a path nothing is
    kept on disk."""

    def __init__(self, path: Optional[str] = None) -> None:
        self.path = path
        # The refs on disk, and those that waited at the last look.
        self._on_disk: set[str] = set()
        self._seen_waiting: set[str] = set()
        self._saving = asyncio.Lock()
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

    # --- on disk ---

    async def load(self) -> None:
        """What the last run left, ahead of anything this one has added."""
        if self.path is None:
            return

        def read() -> list[tuple[str, str]]:
            with self._db() as conn:
                return conn.execute("SELECT ref, event FROM unsent_events ORDER BY rowid").fetchall()

        try:
            left = {ref: json.loads(event) for ref, event in await asyncio.to_thread(read)}
        except (sqlite3.Error, OSError, ValueError):
            logger.exception("could not read what the last run had not sent")
            return
        self._waiting = OrderedDict({**left, **self._waiting})
        self._on_disk = set(left)

    async def save_what_lasts(self) -> None:
        """Called every now and then. Writes what waited at the last call and still does. Almost every event is confirmed in
        between, and is never written."""
        lasting = self._seen_waiting & self._waiting.keys()
        self._seen_waiting = set(self._waiting)
        await self._save(lasting)

    async def save(self) -> None:
        await self._save(self._waiting.keys())

    async def _save(self, wanted: Container[str]) -> None:
        if self.path is None:
            return
        async with self._saving:
            # In the order they wait in, which is the order they are read back in.
            new = [(ref, event) for ref, event in self._waiting.items() if ref in wanted and ref not in self._on_disk]
            gone = [ref for ref in self._on_disk if ref not in self._waiting]
            if not new and not gone:
                return

            def write() -> None:
                with self._db() as conn:
                    conn.executemany("DELETE FROM unsent_events WHERE ref = ?", [(ref,) for ref in gone])
                    conn.executemany(
                        "INSERT OR REPLACE INTO unsent_events VALUES (?, ?)", [(ref, json.dumps(e)) for ref, e in new]
                    )

            try:
                await asyncio.to_thread(write)
            except (sqlite3.Error, OSError) as exc:
                logger.warning("could not write down what is not sent yet: %s", type(exc).__name__)
                return
            self._on_disk = (self._on_disk - set(gone)) | {ref for ref, _event in new}

    @contextlib.contextmanager
    def _db(self):
        with contextlib.closing(private_files.connect(self.path)) as conn, conn:
            conn.execute("PRAGMA secure_delete = ON")
            conn.execute(_TABLE)
            yield conn

    # --- in memory ---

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
