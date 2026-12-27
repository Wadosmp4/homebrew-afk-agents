"""Which of the phone's messages an agent was given, by session and the phone's own name for the message.

The phone sends a message again when it has not seen the agent get it: the echo was lost with the connection, or this
companion stopped in between. The agent must not get it twice, so this is remembered on disk as well. One from an earlier
run is only known to have been on its way to an agent that died with that run, so whoever asks looks further
(`accept_message` in actions/sessions.py)."""
from __future__ import annotations

import asyncio
import contextlib
import logging
import sqlite3
import time
from collections import OrderedDict
from typing import Callable, Optional

from . import private_files

logger = logging.getLogger(__name__)

Key = tuple[str, str]
# Far more than any phone has unconfirmed at once; only the newest are kept.
KEPT = 1000
_TABLE = (
    "CREATE TABLE IF NOT EXISTS delivered_messages "
    "(session_id TEXT, message_id TEXT, at REAL, PRIMARY KEY (session_id, message_id))"
)


class DeliveredMessages:
    def __init__(self, path: Optional[str] = None, keep: int = KEPT, clock: Callable[[], float] = time.time) -> None:
        """Without a path they are remembered in memory only."""
        self.path, self.keep, self.clock = path, keep, clock
        self._this_run: "OrderedDict[Key, None]" = OrderedDict()

    def __contains__(self, key: Key) -> bool:
        """Whether this run gave it to an agent, or is about to."""
        return key in self._this_run

    def __len__(self) -> int:
        return len(self._this_run)

    def claim(self, key: Key) -> bool:
        """Whether the caller is the first in this run to take this message. Two copies of one can arrive together, and
        what is looked up for the first takes a moment."""
        if key in self._this_run:
            return False
        self._this_run[key] = None
        while len(self._this_run) > self.keep:
            self._this_run.popitem(last=False)
        return True

    def release(self, key: Key) -> None:
        """The message was not taken after all, so the next copy of it counts as the first."""
        self._this_run.pop(key, None)

    async def add(self, key: Key) -> None:
        self.claim(key)
        await self._write("INSERT OR REPLACE INTO delivered_messages VALUES (?, ?, ?)", (*key, self.clock()))

    async def forget(self, key: Key) -> None:
        """It did not get there after all."""
        self.release(key)
        await self._write("DELETE FROM delivered_messages WHERE session_id = ? AND message_id = ?", key)

    async def when_before(self, key: Key) -> Optional[float]:
        """When an earlier run gave it to an agent. None when none did."""
        if self.path is None:
            return None

        def read() -> Optional[float]:
            with contextlib.closing(private_files.connect(self.path)) as conn, conn:
                conn.execute(_TABLE)
                row = conn.execute(
                    "SELECT at FROM delivered_messages WHERE session_id = ? AND message_id = ?", key
                ).fetchone()
            return row[0] if row else None

        try:
            return await asyncio.to_thread(read)
        except (sqlite3.Error, OSError):
            logger.exception("could not read which messages were delivered")
            return None

    async def _write(self, statement: str, values: tuple) -> None:
        if self.path is None:
            return

        def write() -> None:
            with contextlib.closing(private_files.connect(self.path)) as conn, conn:
                conn.execute(_TABLE)
                conn.execute(statement, values)
                conn.execute(
                    "DELETE FROM delivered_messages WHERE rowid NOT IN "
                    "(SELECT rowid FROM delivered_messages ORDER BY rowid DESC LIMIT ?)",
                    (self.keep,),
                )

        try:
            await asyncio.to_thread(write)
        except (sqlite3.Error, OSError):
            # The message still goes to the agent. It could be given twice only if the companion also stops right now.
            logger.exception("could not write down which messages were delivered")
