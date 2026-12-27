"""Sessions that go on by themselves once their usage limit has reset.

Nobody is there when it happens, so it is done at most once for each reset, and only while everything is still as it was
when the person asked for it: the same account, the same unfinished work. Whatever is unclear ends the waiting and says
why, or keeps it waiting when only the network is missing.

Times are compared with the wall clock in short steps. A laptop sleeps through a reset, and Python's own clocks stand
still meanwhile.
"""
from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import logging
import os
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Optional

from . import history, private_files
from .limit_book import family_of
from .session_accounts import NEEDS_PRO
from .session_registry import DEFAULT_SESSION_REGISTRY_PATH
from .stops import HANDOVER, LIMIT, SIGNED_OUT, Stop

logger = logging.getLogger(__name__)

# After the reset, before anything is sent: the two clocks need not agree.
AFTER_RESET_SECONDS = 60.0
# A computer that wakes from sleep by itself does so for seconds. It counts as awake after this long without a gap.
AWAKE_SECONDS = 120.0
GAP_SECONDS = 50.0
# Longer after the reset the person is asked: they may be at work in the same folder by then.
TOO_LATE_SECONDS = 12 * 3600.0
# How often the reset may turn out to be later, and how often the message may fail for another reason.
MOST_MOVES = 5
# How long after each failure of another kind it is tried again. An outage of the provider lasts minutes, not seconds.
RETRY_SECONDS = (60.0, 5 * 60.0, 15 * 60.0)
# Without a network, asking the account starts a process each time.
OFFLINE_SECONDS = 120.0
KEPT_SECONDS = 30 * 24 * 3600.0
# When an account is at its limit and does not say until when.
ASK_AGAIN_SECONDS = 15 * 60.0

WAITING = "waiting"
SENT = "sent"
# Too late to go on unasked.
ASKS = "asks"
FAILED = "failed"

CAFFEINATE = "/usr/bin/caffeinate"

WAITING_NEEDS_PRO = "Continuing by itself is part of Pro."

_LOOK_FIRST = (
    "Look at the current state of the files before you change anything. Do not repeat what is already done. Then go on "
    "with the request that was not finished. If nothing is left to do, say so and wait."
)
AFTER_RESET = f"The usage limit that stopped this chat has reset. {_LOOK_FIRST}"
WITH_ANOTHER_MODEL = f"The usage limit of the model used so far is reached, so this chat goes on with another one. {_LOOK_FIRST}"
GO_ON = f"This chat was stopped and can go on now. {_LOOK_FIRST}"


@dataclass(frozen=True)
class Waiting:
    session_id: str
    stop_id: str
    state: str
    # The reset it waits for, in seconds since 1970.
    due: float
    moves: int = 0
    failures: int = 0
    sent_at: Optional[float] = None
    # Why it ended, for the person.
    reason: Optional[str] = None
    # Not looked at before this, after something failed.
    not_before: float = 0.0


class WaitingStore:
    def __init__(self, path: Optional[str] = None) -> None:
        self.path = path if path is not None else DEFAULT_SESSION_REGISTRY_PATH

    def put(self, row: Waiting) -> None:
        with self._db() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO waiting_sessions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                dataclasses.astuple(row),
            )

    def get(self, session_id: str) -> Optional[Waiting]:
        return next((row for row in self.all() if row.session_id == session_id), None)

    def all(self) -> list[Waiting]:
        if not os.path.exists(self.path):
            return []
        with self._db() as conn:
            rows = conn.execute(
                "SELECT session_id, stop_id, state, due, moves, failures, sent_at, reason, not_before "
                "FROM waiting_sessions ORDER BY due"
            ).fetchall()
        return [Waiting(*row) for row in rows]

    def drop(self, session_id: str) -> None:
        with self._db() as conn:
            conn.execute("DELETE FROM waiting_sessions WHERE session_id = ?", (session_id,))

    @contextlib.contextmanager
    def _db(self):
        with contextlib.closing(private_files.connect(self.path)) as conn, conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS waiting_sessions (session_id TEXT PRIMARY KEY, stop_id TEXT NOT NULL, "
                "state TEXT NOT NULL, due REAL NOT NULL, moves INTEGER NOT NULL, failures INTEGER NOT NULL, "
                "sent_at REAL, reason TEXT, not_before REAL NOT NULL)"
            )
            yield conn


class KeepAwake:
    """Keeps a Mac that is plugged in from going to sleep by itself. On battery `caffeinate -s` does nothing, so this never
    empties one, and it ends with this process whatever happens to it."""

    def __init__(self) -> None:
        self._process: Optional[subprocess.Popen] = None

    def update(self, needed: bool) -> None:
        if self._process is not None and self._process.poll() is not None:
            self._process = None
        if needed and self._process is None and sys.platform == "darwin":
            try:
                self._process = subprocess.Popen(
                    [CAFFEINATE, "-s", "-w", str(os.getpid())],
                    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
            except OSError:
                logger.warning("could not keep this Mac awake while a session waits", exc_info=True)
        elif not needed and self._process is not None:
            self._process.terminate()
            self._process.wait()
            self._process = None


class WaitingSessions:
    def __init__(self, ctx: Any, clock: Callable[[], float] = time.time, awake: Optional[KeepAwake] = None) -> None:
        self._ctx = ctx
        self._clock = clock
        self.store = WaitingStore(ctx.session_registry_path)
        self._awake = awake if awake is not None else KeepAwake()
        self._last_look: Optional[float] = None
        self._awake_since = float("-inf")
        # One change at a time: a tap, a tick and the end of a turn can all be about one row.
        self._lock = asyncio.Lock()
        # What could not be said because there was no connection.
        self._untold: list[tuple[str, str, dict[str, Any]]] = []

    # -- what the person taps ----------------------------------------------------------------------------------------------

    async def on_continue_at_reset(self, ws: Any, session_id: str, action: dict[str, Any]) -> None:
        async with self._lock:
            stop = await self._stop(session_id, action.get("stop_id"))
            due = await self._free_at(stop) if stop is not None else None
            if stop is None or stop.kind != LIMIT:
                await self._refuse(ws, session_id, "This chat has gone on since.", "went_on")
            elif not await asyncio.to_thread(self._ctx.accounts.included):
                await self._refuse(ws, session_id, WAITING_NEEDS_PRO, NEEDS_PRO)
            elif due is None:
                await self._refuse(ws, session_id, "It is not known when this limit resets.", None)
            else:
                known = await asyncio.to_thread(self.store.get, session_id)
                if known is None or known.stop_id != stop.id or known.state != WAITING:
                    await asyncio.to_thread(self.store.put, Waiting(session_id, stop.id, WAITING, due))
                await self._say(session_id, WAITING, until=_iso(due), stop_id=stop.id)
        self._changed()

    async def on_cancel(self, ws: Any, session_id: str, action: dict[str, Any]) -> None:
        async with self._lock:
            await self._drop(session_id, "cancelled")
        self._changed()

    async def on_continue_now(self, ws: Any, session_id: str, action: dict[str, Any]) -> None:
        """Goes on at once: after the reset, or before it with another model."""
        async with self._lock:
            stop = await self._stop(session_id, action.get("stop_id"))
            if stop is None:
                await self._refuse(ws, session_id, "This chat has gone on since.", "went_on")
                return
            row = await asyncio.to_thread(self.store.get, session_id)
            if (row is not None and row.state == SENT) or self._ctx.open_turns.is_open(session_id):
                return  # going on already: tapped twice, or on two phones
            model = action.get("model")
            text = {LIMIT: AFTER_RESET, SIGNED_OUT: GO_ON, HANDOVER: GO_ON}[stop.kind]
            if isinstance(model, str) and model:
                if not await self._ctx.change_model(session_id, model):
                    await self._refuse(ws, session_id, "The model could not be changed on the computer. Try again.", None)
                    return
                text = WITH_ANOTHER_MODEL
            await self._drop(session_id, "dropped")
        # Like a message of the person: with every check, and the question about another login if there is one to ask.
        await self._ctx._dispatch_session_scoped_action(
            ws, "send_message", {"kind": "send_message", "session_id": session_id, "text": text}
        )
        self._changed()

    # -- what happens to a session -----------------------------------------------------------------------------------------------

    async def note_answer(self, session_id: str) -> None:
        """The agent has answered, whoever asked."""
        async with self._lock:
            row = await asyncio.to_thread(self.store.get, session_id)
            if row is not None:
                await self._drop(session_id, "done" if row.state == SENT else "dropped")

    async def note_gone(self, session_id: str) -> None:
        """The session was handed over or has ended."""
        async with self._lock:
            await self._drop(session_id, "dropped")

    async def note_stopped(self, session_id: str, stop: Stop) -> None:
        """A turn was refused. By the limit it goes on waiting, for the time that is known now."""
        async with self._lock:
            row = await asyncio.to_thread(self.store.get, session_id)
            if row is None or row.state not in (WAITING, SENT):
                return
            if stop.kind != LIMIT:
                await self._fail(row, "Its account is signed out on your computer.")
                return
            due = await self._free_at(stop) or self._clock() + ASK_AGAIN_SECONDS
            # A message of the person's that was refused costs nothing.
            await self._move(row, due, counts=row.state == SENT, stop_id=stop.id)

    async def note_failed(self, session_id: str) -> None:
        """A turn ended with another error."""
        async with self._lock:
            row = await asyncio.to_thread(self.store.get, session_id)
            if row is not None and row.state == SENT:
                await self._try_again(row)

    # -- time -------------------------------------------------------------------------------------------------------------------------

    async def start(self) -> None:
        """After a restart: what became of the ones a message was on its way to."""
        async with self._lock:
            for row in await asyncio.to_thread(self.store.all):
                if row.state != SENT:
                    continue
                if await asyncio.to_thread(self._arrived, row):
                    # Its turn was cut short by the restart, which the session itself says.
                    await asyncio.to_thread(self.store.drop, row.session_id)
                else:
                    await self._try_again(row)

    async def tick(self) -> None:
        """Called every few seconds, also without a connection."""
        now = self._clock()
        if self._last_look is not None and not 0 <= now - self._last_look <= GAP_SECONDS:
            self._awake_since = now
        self._last_look = now
        rows = await asyncio.to_thread(self.store.all)
        waiting = [row for row in rows if row.state == WAITING]
        self._awake.update(any(row.due - now <= TOO_LATE_SECONDS for row in waiting))
        if now - self._awake_since < AWAKE_SECONDS:
            return
        served: set[str] = set()
        for row in waiting:
            if max(row.due + AFTER_RESET_SECONDS, row.not_before) <= now:
                async with self._lock:
                    current = await asyncio.to_thread(self.store.get, row.session_id)
                    if current == row:
                        # One session of an account in each look, so that several do not start at the same second.
                        await self._go_on(row, served)
                self._changed()

    def stop(self) -> None:
        self._awake.update(False)

    def sweep(self, now: float) -> None:
        """Forgets why a session did not go on, once nobody has looked at it for a month."""
        for row in self.store.all():
            if row.state in (ASKS, FAILED) and row.due < now - KEPT_SECONDS:
                self.store.drop(row.session_id)

    async def tell_what_is_left(self) -> None:
        """There is a connection again."""
        untold, self._untold = self._untold, []
        for session_id, type_, data in untold:
            await self._tell(session_id, type_, data)

    # -- for the phone's view ------------------------------------------------------------------------------------------------------------

    async def all(self) -> list[dict[str, Any]]:
        """Those that wait now, for the list of sessions."""
        rows = await asyncio.to_thread(self.store.all)
        return [{"session_id": row.session_id, "until": _iso(row.due)} for row in rows if row.state == WAITING]

    async def of_session(self, session_id: str) -> Optional[dict[str, Any]]:
        row = await asyncio.to_thread(self.store.get, session_id)
        return {"state": row.state, "until": _iso(row.due), "reason": row.reason} if row is not None else None

    # ----------------------------------------------------------------------------------------------------------------------------------------

    async def _go_on(self, row: Waiting, served: set[str]) -> None:
        ctx = self._ctx
        now = self._clock()
        stop = await self._stop(row.session_id, row.stop_id)
        if stop is None or await ctx.handovers.went_on(stop):
            await self._drop(row.session_id, "dropped")
            return
        if ctx.open_turns.is_open(row.session_id):
            return  # at work already, by itself or for the person; its answer ends the waiting
        if now > row.due + TOO_LATE_SECONDS:
            await asyncio.to_thread(self.store.put, _with(row, state=ASKS))
            await self._say(row.session_id, ASKS, until=_iso(row.due), stop_id=row.stop_id)
            return
        if not await asyncio.to_thread(ctx.accounts.included):
            await self._fail(row, WAITING_NEEDS_PRO)
            return
        now_on = await ctx.login_gate.standing(row.session_id)
        refusal = await ctx.accounts.refusal(now_on.account)
        if refusal is not None:
            await self._fail(row, str(refusal))
            return
        if now_on.moves_unasked:
            name = now_on.login.name if now_on.login is not None else None
            await self._fail(row, f"Your computer is signed in to {name or 'another account'} now. Send a message to go on with it.")
            return
        who = await asyncio.to_thread(ctx.accounts.who, now_on.account)
        if who in served:
            return
        served.add(who)
        known = await ctx.agent_limits.usage.ask(now_on.account, fresh=True)
        if not known and ctx._active_ws is None:
            # No network, it seems. Looked at again until it is too late.
            await asyncio.to_thread(self.store.put, _with(row, not_before=now + OFFLINE_SECONDS))
            return
        if ctx.agent_limits.book.reached(who, family_of(stop.model)):
            await self._move(row, await self._free_at(stop) or now + ASK_AGAIN_SECONDS, counts=True)
            return
        adapter = await ctx._resolve_session_adapter("send_message", row.session_id)
        # One that can only be watched takes no message.
        if adapter is None or adapter is ctx.observe_adapter:
            why = ctx._cannot_go_on.pop(row.session_id, None)
            await self._fail(row, str(why) if why is not None else "The chat could not be opened on your computer.")
            return
        sent = _with(row, state=SENT, sent_at=now)
        await asyncio.to_thread(self.store.put, sent)
        logger.info("session %r goes on by itself after its limit has reset", row.session_id)
        try:
            await ctx.send_to_session(row.session_id, AFTER_RESET)
        except Exception:
            logger.exception("session %r did not take the message it goes on with", row.session_id)
            await self._try_again(sent)

    async def _stop(self, session_id: str, stop_id: Any) -> Optional[Stop]:
        """The stop this is about, None when the session has gone on since or was handed over."""
        stop = await asyncio.to_thread(self._ctx.agent_limits.stops.of_session, session_id)
        return stop if stop is not None and stop.id == stop_id and stop.handed_to is None else None

    async def _free_at(self, stop: Stop) -> Optional[float]:
        account = await asyncio.to_thread(self._ctx.accounts.get, stop.account)
        if account is None:
            return stop.resets_at
        who = await asyncio.to_thread(self._ctx.accounts.who, account)
        return self._ctx.agent_limits.free_at(stop, who, family_of(stop.model))

    def _arrived(self, row: Waiting) -> bool:
        """Whether the message is in the conversation. One of Codex's cannot be read here, and is not sent twice."""
        saved_at = history.asked_at(row.session_id, str(self._ctx.observe_adapter.projects_dir))
        if saved_at is None:
            return history.find_transcript(row.session_id, str(self._ctx.observe_adapter.projects_dir)) is None
        return row.sent_at is not None and saved_at >= row.sent_at - 5

    async def _move(self, row: Waiting, due: float, *, counts: bool, stop_id: Optional[str] = None) -> None:
        moves = row.moves + int(counts)
        if moves > MOST_MOVES:
            await self._fail(row, "The limit has reset later than expected too often.")
            return
        await asyncio.to_thread(
            self.store.put, _with(row, state=WAITING, due=due, moves=moves, stop_id=stop_id or row.stop_id, sent_at=None)
        )
        if due != row.due or row.state != WAITING:
            await self._say(row.session_id, WAITING, until=_iso(due), stop_id=stop_id or row.stop_id)

    async def _try_again(self, row: Waiting) -> None:
        if row.failures >= len(RETRY_SECONDS):
            await self._fail(row, "Going on by itself failed several times.")
            return
        again = self._clock() + RETRY_SECONDS[row.failures]
        await asyncio.to_thread(
            self.store.put, _with(row, state=WAITING, failures=row.failures + 1, sent_at=None, not_before=again)
        )

    async def _fail(self, row: Waiting, reason: str) -> None:
        """It will not go on, and not because of the person: they are told as of any error, also when the app is closed."""
        await asyncio.to_thread(self.store.put, _with(row, state=FAILED, reason=reason))
        await self._say(row.session_id, FAILED, stop_id=row.stop_id, reason=reason)
        await self._tell(row.session_id, "error", {"message": f"This chat did not go on by itself. {reason}"})

    async def _drop(self, session_id: str, state: str) -> None:
        row = await asyncio.to_thread(self.store.get, session_id)
        if row is None:
            return
        await asyncio.to_thread(self.store.drop, session_id)
        if row.state in (WAITING, SENT):
            await self._say(session_id, state, stop_id=row.stop_id)

    async def _refuse(self, ws: Any, session_id: str, reason: str, code: Optional[str]) -> None:
        await self._say(session_id, "refused", reason=reason, code=code)

    async def _say(self, session_id: str, state: str, **data: Any) -> None:
        await self._tell(session_id, "continue_at_reset", {"state": state, **data})

    async def _tell(self, session_id: str, type_: str, data: dict[str, Any]) -> None:
        ctx = self._ctx
        open_now = any(adapter.is_active(session_id) for adapter in (ctx.sdk_adapter, ctx.codex_adapter))
        if ctx._active_ws is None and not open_now:
            self._untold.append((session_id, type_, data))
            return
        await ctx.tell_of_session(ctx._active_ws, session_id, type_, **data)

    def _changed(self) -> None:
        self._ctx.accounts_view.changed()


def _with(row: Waiting, **changed: Any) -> Waiting:
    return dataclasses.replace(row, **changed)


def _iso(moment: float) -> str:
    return datetime.fromtimestamp(moment, timezone.utc).isoformat()
