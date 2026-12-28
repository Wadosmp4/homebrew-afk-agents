"""Sessions that go on by themselves once their usage limit has reset. With Pro that is every one of the phone's that a limit
has stopped, and the chats of other programs on this computer that computer_chats.py finds fit for it.

Nobody is there when it happens, so it is done at most once for each reset, and only while everything is still as it was
when the limit stopped the work: the same account, the same unfinished work. Whatever is unclear ends the waiting and says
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
from .agent_accounts import AgentAccount
from .computer_chats import HERE, Hold, NotNow
from .computer_chats import THERE as ON_THE_COMPUTER
from .continue_session import CannotContinue
from .limit_book import family_of
from .session_accounts import NEEDS_PRO, AccountUnusable
from .session_registry import DEFAULT_SESSION_REGISTRY_PATH
from .stops import HANDOVER, LIMIT, SIGNED_OUT, Stop

logger = logging.getLogger(__name__)

# After the reset, before anything is sent: the two clocks need not agree.
AFTER_RESET_SECONDS = 60.0
# A computer that wakes from sleep by itself does so for seconds. It counts as awake after this long without a gap.
AWAKE_SECONDS = 120.0
GAP_SECONDS = 50.0
# Longer after the reset the person is asked first: they may have sat down by then, and want to decide themselves.
LATE_SECONDS = 3600.0
# For how long after the reset they are asked. Then it is a stopped chat like any other.
ASKS_SECONDS = 12 * 3600.0
# How long before a reset a Mac that is plugged in is kept awake for it.
KEEP_AWAKE_SECONDS = 12 * 3600.0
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
# Too late to go on unasked: one tap lets it.
ASKS = "asks"
FAILED = "failed"
# The person has said that this one is not to go on by itself.
OFF = "off"
# Claude Code goes on with this chat by itself, in the terminal it is open in.
THERE = "there"
# What the phone is told of. The others look to it as if nothing had been arranged.
_SHOWN = frozenset({WAITING, SENT, ASKS, FAILED})

# How long after the reset Claude Code may take in its terminal. It needs about a minute.
ITS_OWN_SECONDS = 15 * 60.0
# How often in a row a chat goes on without a word of the person: about a day of 5-hour limits.
MOST_IN_A_ROW = 5

CAFFEINATE = "/usr/bin/caffeinate"

WAITING_NEEDS_PRO = "Continuing by itself is part of Pro."
_ENOUGH = f"It has done so {MOST_IN_A_ROW} times in a row. Send a message to go on."
_NOT_THERE = "Claude Code was going to on your computer, and has not."
_CUT_OFF = "The program on your computer was started anew just then."
# Why a chat was not gone on with in time.
_WAS_OFF = "Your computer, or AFK Agents on it, was off when the limit ended."
_WAS_ASLEEP = "Your computer was asleep when the limit ended."
_HAD_NO_NETWORK = "Your computer had no connection when the limit ended."
_NOT_IN_TIME = "Your computer could not go on with it in time."
_USE_THE_BUTTON = "Use \u201cContinue here\u201d to go on with this chat."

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
    # For the person: why it ended, or what it still waits for after the reset.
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

    def times_in_a_row(self, session_id: str) -> int:
        """How often this session has gone on by itself since the person last wrote to it."""
        if not os.path.exists(self.path):
            return 0
        with self._db() as conn:
            row = conn.execute("SELECT times FROM went_on_alone WHERE session_id = ?", (session_id,)).fetchone()
        return row[0] if row is not None else 0

    def set_times_in_a_row(self, session_id: str, times: int) -> None:
        with self._db() as conn:
            if times:
                conn.execute("INSERT OR REPLACE INTO went_on_alone VALUES (?, ?)", (session_id, times))
            else:
                conn.execute("DELETE FROM went_on_alone WHERE session_id = ?", (session_id,))

    @contextlib.contextmanager
    def _db(self):
        with contextlib.closing(private_files.connect(self.path)) as conn, conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS waiting_sessions (session_id TEXT PRIMARY KEY, stop_id TEXT NOT NULL, "
                "state TEXT NOT NULL, due REAL NOT NULL, moves INTEGER NOT NULL, failures INTEGER NOT NULL, "
                "sent_at REAL, reason TEXT, not_before REAL NOT NULL)"
            )
            conn.execute("CREATE TABLE IF NOT EXISTS went_on_alone (session_id TEXT PRIMARY KEY, times INTEGER NOT NULL)")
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
        self._first_look: Optional[float] = None
        self._awake_since = float("-inf")
        # One change at a time: a tap, a tick and the end of a turn can all be about one row.
        self._lock = asyncio.Lock()
        # What keeps a chat waiting after its reset, in the words for when it is late (computer_chats.Hold.late).
        self._held_by: dict[str, str] = {}
        # Those of which the person has just said "not this one", while the lock was held for a start.
        self._taken_back: set[str] = set()
        # What could not be said because there was no connection.
        self._untold: list[tuple[str, str, dict[str, Any]]] = []

    # -- what the person taps ----------------------------------------------------------------------------------------------

    async def on_continue_at_reset(self, ws: Any, session_id: str, action: dict[str, Any]) -> None:
        # Before the lock: it has one of its own, which is always taken first.
        chats = self._ctx.computer_chats
        hold = await chats.let_go_on(session_id) if await chats.has(session_id) else None
        async with self._lock:
            stop = await self._stop(session_id, action.get("stop_id"))
            due = await self._free_at(stop) if stop is not None else None
            if stop is None or stop.kind != LIMIT:
                await self._refuse(ws, session_id, "This chat has gone on since.", "went_on")
            elif not await asyncio.to_thread(self._ctx.accounts.included):
                await self._refuse(ws, session_id, WAITING_NEEDS_PRO, NEEDS_PRO)
            elif due is None:
                await self._refuse(ws, session_id, "It is not known when this limit resets.", None)
            elif hold is not None:
                await self._refuse(ws, session_id, hold.reason, None)
            else:
                await asyncio.to_thread(self.store.set_times_in_a_row, session_id, 0)
                known = await asyncio.to_thread(self.store.get, session_id)
                if known is None or known.stop_id != stop.id or known.state != WAITING:
                    await asyncio.to_thread(self.store.put, Waiting(session_id, stop.id, WAITING, due))
                await self._say(session_id, WAITING, until=_iso(due), stop_id=stop.id)
        self._changed()

    async def on_cancel(self, ws: Any, session_id: str, action: dict[str, Any]) -> None:
        """Not this one. That is kept for as long as this stop is open, or it would be arranged anew in a moment."""
        self._taken_back.add(session_id)
        try:
            async with self._lock:
                await self._call_off(session_id)
        finally:
            self._taken_back.discard(session_id)
        self._changed()

    def is_taken_back(self, session_id: str) -> bool:
        """Asked at the last moment of a start, which takes seconds and holds the lock."""
        return session_id in self._taken_back

    async def call_off(self, session_id: str) -> bool:
        """The same without a tap. Whether it was waiting."""
        async with self._lock:
            return await self._call_off(session_id)

    async def _call_off(self, session_id: str) -> bool:
        row = await asyncio.to_thread(self.store.get, session_id)
        if row is None:
            stop = await asyncio.to_thread(self._ctx.agent_limits.stops.of_session, session_id)
            if stop is not None and stop.kind == LIMIT:
                # Not arranged yet, and it must not be in a moment.
                off = Waiting(session_id, stop.id, OFF, stop.resets_at or self._clock())
                await asyncio.to_thread(self.store.put, off)
            return False
        if row.state == OFF:
            return False
        await asyncio.to_thread(self.store.put, _with(row, state=OFF, reason=None))
        await self._say(session_id, "cancelled", stop_id=row.stop_id)
        return row.state in (WAITING, SENT)

    async def on_continue_now(self, ws: Any, session_id: str, action: dict[str, Any]) -> None:
        """Goes on at once: after the reset, or before it with another model."""
        async with self._lock:
            stop = await self._stop(session_id, action.get("stop_id"))
            if stop is None:
                await self._refuse(ws, session_id, "This chat has gone on since.", "went_on")
                return
            row = await asyncio.to_thread(self.store.get, session_id)
            if await self._ctx.computer_chats.has(session_id):
                # Asked, or kept waiting after the reset by somebody at the computer: a tap decides.
                if row is None or row.state not in (ASKS, WAITING) or self._clock() < row.due:
                    await self._refuse(ws, session_id, _USE_THE_BUTTON, None)
                else:
                    await self._go_on_in_a_copy(row, stop, set(), tapped=True)
                self._changed()
                return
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

    # -- without a tap -----------------------------------------------------------------------------------------------------------------

    async def arrange(self, session_id: str, stop_id: str, goes_on: Optional[str], due: float) -> bool:
        """How it stands with a chat of another program now: whether it goes on in a copy, on the computer, or not at all.
        What the person or an earlier try has decided about this stop stays. Whether anything has changed."""
        state = {HERE: WAITING, ON_THE_COMPUTER: THERE}.get(goes_on or "")
        async with self._lock:
            row = await asyncio.to_thread(self.store.get, session_id)
            if row is not None and row.stop_id != stop_id:
                await self._drop(session_id, "dropped")
                row = None
            if row is not None and row.state not in (WAITING, THERE):
                return False
            if row is None:
                # One whose time has passed is not started because something else has changed.
                if state is None or due <= self._clock():
                    return False
                await self._begin(session_id, stop_id, state, due)
            elif state is None:
                await self._drop(session_id, "dropped")
            elif row.state != state:
                await asyncio.to_thread(self.store.put, _with(row, state=state))
                if state == WAITING:
                    await self._say(session_id, WAITING, until=_iso(row.due), stop_id=stop_id)
            else:
                return False
            return True

    async def _begin(self, session_id: str, stop_id: str, state: str, due: float) -> None:
        await asyncio.to_thread(self.store.put, Waiting(session_id, stop_id, state, due))
        if state == WAITING:
            await self._say(session_id, WAITING, until=_iso(due), stop_id=stop_id)

    async def _arrange_own(self) -> None:
        """Every session of the phone's that a limit has stopped goes on by itself with Pro. Looked at again and again, so
        that Pro bought on the card counts for the chat it was bought for."""
        ctx = self._ctx
        known = {row.session_id for row in await asyncio.to_thread(self.store.all)}
        stops = [stop for stop in await asyncio.to_thread(ctx.agent_limits.stops.all) if stop.session_id not in known]
        if stops and await asyncio.to_thread(ctx.accounts.included):
            for stop in stops:
                await self._arrange_one(stop)

    async def _arrange_one(self, stop: Stop) -> None:
        ctx = self._ctx
        if stop.kind != LIMIT or stop.handed_to is not None or await ctx.computer_chats.has(stop.session_id):
            return
        if ctx.open_turns.is_open(stop.session_id):
            return  # at work again, with another model perhaps
        due = await self._free_at(stop)
        if due is None or due <= self._clock():
            return
        async with self._lock:
            if await asyncio.to_thread(self.store.get, stop.session_id) is not None:
                return
            if await asyncio.to_thread(self.store.times_in_a_row, stop.session_id) >= MOST_IN_A_ROW:
                await self._fail(Waiting(stop.session_id, stop.id, WAITING, due), _ENOUGH)
            else:
                await self._begin(stop.session_id, stop.id, WAITING, due)
        self._changed()

    async def note_person(self, session_id: str) -> None:
        """The person has written to this session."""
        await asyncio.to_thread(self.store.set_times_in_a_row, session_id, 0)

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
            if row is not None and row.state in (WAITING, SENT):
                if stop.kind != LIMIT:
                    await self._fail(row, "Its account is signed out on your computer.")
                    return
                due = await self._free_at(stop) or self._clock() + ASK_AGAIN_SECONDS
                # A message of the person's that was refused costs nothing.
                await self._move(row, due, counts=row.state == SENT, stop_id=stop.id)
                return
            if row is not None and (row.stop_id != stop.id or row.state in (ASKS, FAILED)):
                # About an earlier piece of work, or an earlier reset: the person has written since.
                await asyncio.to_thread(self.store.drop, session_id)
        await self._arrange_own()

    async def note_turn_over(self, session_id: str) -> bool:
        """A turn has ended. One that went on by itself and has not answered was stopped by the person. Whether that was
        so."""
        async with self._lock:
            row = await asyncio.to_thread(self.store.get, session_id)
            if row is None or row.state != SENT:
                return False
            await self._drop(session_id, "dropped")
            return True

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
                if await self._ctx.computer_chats.has(row.session_id):
                    # Whether its copy was started can no longer be told, and a second one would do the same work.
                    await self._fail(row, _CUT_OFF)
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
        self._first_look = self._first_look if self._first_look is not None else now
        await self._arrange_own()
        rows = await asyncio.to_thread(self.store.all)
        waiting = [row for row in rows if row.state == WAITING]
        there = [row for row in rows if row.state == THERE]
        self._awake.update(any(row.due - now <= KEEP_AWAKE_SECONDS for row in (*waiting, *there)))
        if now - self._awake_since < AWAKE_SECONDS:
            return
        for row in there:
            # This program may have been started as the computer woke up.
            if now - max(row.due, self._awake_since, self._first_look) >= ITS_OWN_SECONDS:
                async with self._lock:
                    if await asyncio.to_thread(self.store.get, row.session_id) == row:
                        await self._fail(row, _NOT_THERE)
                self._changed()
        for row in rows:
            if row.state in (WAITING, ASKS) and now > row.due + ASKS_SECONDS:
                async with self._lock:
                    if await asyncio.to_thread(self.store.get, row.session_id) == row:
                        await self._drop(row.session_id, "dropped")
                self._changed()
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
            if row.state in (ASKS, FAILED, OFF) and row.due < now - KEPT_SECONDS:
                self.store.drop(row.session_id)

    async def tell_what_is_left(self) -> None:
        """There is a connection again."""
        untold, self._untold = self._untold, []
        for session_id, type_, data in untold:
            await self.tell(session_id, type_, data)

    # -- for the phone's view ------------------------------------------------------------------------------------------------------------

    async def all(self) -> list[dict[str, Any]]:
        """Those that wait now, for the list of sessions."""
        rows = await asyncio.to_thread(self.store.all)
        return [{"session_id": row.session_id, "until": _iso(row.due)} for row in rows if row.state == WAITING]

    async def of_session(self, session_id: str) -> Optional[dict[str, Any]]:
        row = await asyncio.to_thread(self.store.get, session_id)
        if row is None or row.state not in _SHOWN:
            return None
        return {"state": row.state, "until": _iso(row.due), "reason": row.reason}

    # ----------------------------------------------------------------------------------------------------------------------------------------

    async def _go_on(self, row: Waiting, served: set[str]) -> None:
        ctx = self._ctx
        now = self._clock()
        stop = await self._stop(row.session_id, row.stop_id)
        is_of_computer = await ctx.computer_chats.has(row.session_id)
        if stop is None or (not is_of_computer and await ctx.handovers.went_on(stop)):
            await self._drop(row.session_id, "dropped")
            return
        if not is_of_computer and ctx.open_turns.is_open(row.session_id):
            return  # at work already, by itself or for the person; its answer ends the waiting
        if now > row.due + LATE_SECONDS:
            late = _with(row, state=ASKS, reason=self._why_late(row))
            await asyncio.to_thread(self.store.put, late)
            await self._say(row.session_id, ASKS, until=_iso(row.due), stop_id=row.stop_id, reason=late.reason)
            return
        if not await asyncio.to_thread(ctx.accounts.included):
            await self._fail(row, WAITING_NEEDS_PRO)
            return
        if is_of_computer:
            await self._go_on_in_a_copy(row, stop, served)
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
        assert now_on.account is not None
        if not await self._has_room(row, stop, now_on.account, served):
            return
        adapter = await ctx._resolve_session_adapter("send_message", row.session_id)
        # One that can only be watched takes no message.
        if adapter is None or adapter is ctx.observe_adapter:
            why = ctx._cannot_go_on.pop(row.session_id, None)
            await self._fail(row, str(why) if why is not None else "The chat could not be opened on your computer.")
            return
        if self.is_taken_back(row.session_id):
            return
        sent = _with(row, state=SENT, sent_at=now)
        await asyncio.to_thread(self.store.put, sent)
        times = await asyncio.to_thread(self.store.times_in_a_row, row.session_id)
        await asyncio.to_thread(self.store.set_times_in_a_row, row.session_id, times + 1)
        logger.info("session %r goes on by itself after its limit has reset", row.session_id)
        try:
            await ctx.send_to_session(row.session_id, AFTER_RESET)
        except Exception:
            logger.exception("session %r did not take the message it goes on with", row.session_id)
            await self._try_again(sent)

    async def _has_room(self, row: Waiting, stop: Stop, account: AgentAccount, served: set[str]) -> bool:
        """Whether the account can take the work now, by its own word. When it cannot, that is written down."""
        ctx = self._ctx
        now = self._clock()
        who = await asyncio.to_thread(ctx.accounts.who, account)
        if who in served:
            return False
        served.add(who)
        known = await ctx.agent_limits.usage.ask(account, fresh=True)
        if not known and ctx._active_ws is None:
            # No network, it seems. Looked at again until it is late.
            self._held_by[row.session_id] = _HAD_NO_NETWORK
            await asyncio.to_thread(self.store.put, _with(row, not_before=now + OFFLINE_SECONDS))
            return False
        if ctx.agent_limits.book.reached(who, family_of(stop.model)):
            await self._move(row, await self._free_at(stop) or now + ASK_AGAIN_SECONDS, counts=True)
            return False
        return True

    def _why_late(self, row: Waiting) -> str:
        held_by = self._held_by.pop(row.session_id, None)
        if held_by is not None:
            return held_by
        if self._first_look is not None and self._first_look > row.due:
            return _WAS_OFF
        return _WAS_ASLEEP if self._awake_since > row.due else _NOT_IN_TIME

    async def _go_on_in_a_copy(self, row: Waiting, stop: Stop, served: set[str], *, tapped: bool = False) -> None:
        """A chat of another program, which stays as it is. `tapped`: the person was asked, and has said yes just now."""
        chats = self._ctx.computer_chats
        try:
            if (hold := await chats.hold(row.session_id, tapped=tapped)) is not None:
                raise NotNow(hold)
            if not await self._has_room(row, stop, await chats.account(row.session_id), served):
                return
            # Before it starts, so that a restart in the middle cannot start another one.
            await asyncio.to_thread(self.store.put, _with(row, state=SENT, sent_at=self._clock(), reason=None))
            self._changed()
            new_id = await chats.go_on(row.session_id, stop, AFTER_RESET, tapped=tapped)
        except NotNow as exc:
            await self._not_now(row, exc.hold, tapped)
            return
        except (CannotContinue, AccountUnusable) as exc:
            await self._not_at_all(row, str(exc), tapped)
            return
        except Exception:
            logger.exception("chat %r did not go on in a copy", row.session_id)
            await self._not_at_all(row, "That did not work on your computer.", tapped)
            return
        logger.info("chat %r goes on in session %r after its limit has reset", row.session_id, new_id)
        self._held_by.pop(row.session_id, None)
        await asyncio.to_thread(self.store.set_times_in_a_row, new_id, 0 if tapped else 1)
        await self._drop(row.session_id, "done")

    async def _not_now(self, row: Waiting, hold: Optional[Hold], tapped: bool) -> None:
        if hold is None:
            await self._drop(row.session_id, "dropped")
            if tapped:
                await self._refuse(None, row.session_id, "This chat has gone on since.", "went_on")
        elif tapped or hold.final:
            await self._not_at_all(row, hold.reason, tapped)
        else:
            self._held_by[row.session_id] = hold.late
            await asyncio.to_thread(self.store.put, _with(row, reason=hold.reason))

    async def _not_at_all(self, row: Waiting, reason: str, tapped: bool) -> None:
        """After a tap the question stays, with what was in the way: it can be over in a moment."""
        if not tapped:
            await self._fail(row, reason)
            return
        await asyncio.to_thread(self.store.put, row)
        await self._refuse(None, row.session_id, reason, None)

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
        # Of a chat of another program its card says it: nobody is woken over what is done at the computer.
        if not await self._ctx.computer_chats.has(row.session_id):
            await self.tell(row.session_id, "error", {"message": f"This chat did not go on by itself. {reason}"})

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
        await self.tell(session_id, "continue_at_reset", {"state": state, **data})

    async def tell(self, session_id: str, type_: str, data: dict[str, Any]) -> None:
        """An event of this session, kept until there is a connection."""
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
