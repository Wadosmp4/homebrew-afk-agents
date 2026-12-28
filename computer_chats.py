"""Chats of other programs on this computer (Claude Code in a terminal or in VS Code, Codex in a terminal) that a usage limit
has stopped, and that can go on by themselves in a copy after the reset.

waiting_sessions.py does the waiting, for these as for the phone's own sessions. This part knows what only such a chat has: a
transcript to read, another program that may have it open or go on with it by itself, and a person who may sit in front of
it. Two must never do the same work, so a copy starts only when nothing speaks against it, and whoever goes on with the old
chat stops the copy.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import sqlite3
import sys
import time
from collections.abc import Callable, Iterator
from dataclasses import astuple, dataclass, fields, replace
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Optional

from . import account_folders, limit_stops, open_chats, private_files, program_options, session_registry
from .adapters.base import cancel_and_wait
from .agent_accounts import CLAUDE, CODEX, AgentAccount
from .continue_session import AT_WORK, CannotContinue
from .done_alerts import LastInput, seconds_since_input
from .handover import STOPPING_SECONDS
from .limit_stops import CANCELLED, CLAUDE_DESKTOP, CLAUDE_VSCODE, GOES_ON, LimitStop
from .session_registry import DEFAULT_SESSION_REGISTRY_PATH
from .stops import LIMIT, Stop

logger = logging.getLogger(__name__)

# Whether chats of this computer go on by themselves: "on", "off", or nothing while the person has not been asked.
_SETTING = "computer_chats_go_on"

# Nothing starts by itself unless nobody has touched keyboard or mouse for this long. Whoever is there may be at work in the
# same folder, also when the chat itself is closed.
AWAY_SECONDS = 10 * 60.0
# How often the old chat is looked at while its copy is at work. While the copy rests, or waits for another reset, `look` is
# often enough.
WATCH_SECONDS = 2.0
# Finding out who holds a file open goes through every process of the computer.
HELD_SECONDS = 60.0
KEPT_SECONDS = 30 * 24 * 3600.0
# For how many days after a stop Codex's folders are looked through. A limit lasts a week at most.
MOST_FORK_DAYS = 9

# How a chat that no program has open was left.
CLOSED = "closed"
# The program was killed or has crashed. Its next start removes the traces, so this is kept.
KILLED = "killed"
ENDED = "ended"
UNCLEAR = "unclear"
# Its program has gone over to another chat, as with /clear.
LEFT = "left"
# Nothing that is seen later takes these back: what they were seen by is gone with the program.
_STAYS = frozenset({KILLED, LEFT})

# Claude Code's own switch for going on after a limit. The person can set it, or the company whose computer it is.
_ITS_SETTING = "autoContinueAtUsageLimit"
_COMPANY_SETTINGS = Path("/Library/Application Support/ClaudeCode" if sys.platform == "darwin" else "/etc/claude-code")

# Where a chat goes on by itself: in a copy that this companion starts, or in the terminal it is open in.
HERE = "here"
THERE = "there"

_NAMES = {CLAUDE: "Claude Code", CODEX: "Codex"}
_ENDED = "It was ended on your computer."
_OPEN_AND_UNSEEN = "It is still open on your computer, which cannot tell whether somebody is using it."


@dataclass(frozen=True)
class ComputerChat:
    session_id: str
    # The stop on record for it (stops.py), and the refusal in the transcript that it stands for.
    stop_id: str
    mark: str
    agent: str
    path: str
    program: str
    # Who was signed in when it was seen, None when nobody knows. Not every transcript says whose chat it is.
    who: Optional[str]
    # When the limit resets, in seconds since 1970.
    due: float
    # The switch for all such chats is on.
    wanted: bool = False
    # The person has asked for this one. It counts against what stood in the way then (`despite`), and not against what
    # somebody does at the computer afterwards.
    asked: bool = False
    # CLOSED, KILLED, ENDED, LEFT or UNCLEAR. None while a program has it open.
    left_as: Optional[str] = None
    # The chat that went on with it.
    copy: Optional[str] = None
    # The copy goes on by itself, and the person has not written to it: going on with this one stops it.
    watched: bool = False
    # The program that had it open: its number and start, the folder it runs in, and whether it was started with options of
    # its own (program_options.py). None when it was never seen.
    pid: Optional[int] = None
    started: Optional[str] = None
    folder: Optional[str] = None
    options: Optional[str] = None
    despite: Optional[str] = None
    # It was closed and has been opened again. None when not.
    reopened: Optional[bool] = None


_COLUMNS = ", ".join(field.name for field in fields(ComputerChat))


@dataclass(frozen=True)
class Hold:
    """Why a chat does not go on at this moment, for the person."""

    reason: str
    # Waiting longer would not change it.
    final: bool = False
    # The same for when it has kept the chat waiting for too long.
    late: str = "Your computer could not go on with it in time."


class NotNow(Exception):
    def __init__(self, hold: Optional[Hold]) -> None:
        super().__init__(hold.reason if hold is not None else "gone on")
        # None when somebody has gone on with the chat.
        self.hold = hold


class ComputerChatStore:
    def __init__(self, path: Optional[str] = None) -> None:
        self.path = path if path is not None else DEFAULT_SESSION_REGISTRY_PATH

    def add(self, row: ComputerChat) -> None:
        with self._db() as conn:
            places = ", ".join("?" * len(fields(row)))
            conn.execute(f"INSERT OR REPLACE INTO computer_chats ({_COLUMNS}) VALUES ({places})", astuple(row))

    def set(self, session_id: str, **changed: Any) -> Optional[ComputerChat]:
        """The row with this changed, None when it is gone. Only what is named is written: a look, a tap and a start can
        each be about the same chat, and none may undo what another has noted."""
        with self._db() as conn:
            conn.execute(
                f"UPDATE computer_chats SET {', '.join(f'{name} = ?' for name in changed)} WHERE session_id = ?",
                (*changed.values(), session_id),
            )
        return self.get(session_id)

    def get(self, session_id: str) -> Optional[ComputerChat]:
        return next(iter(self._read("WHERE session_id = ?", session_id)), None)

    def of_copy(self, session_id: str) -> Optional[ComputerChat]:
        """The chat that this session goes on with."""
        return next(iter(self._read("WHERE copy = ?", session_id)), None)

    def all(self) -> list[ComputerChat]:
        return self._read("ORDER BY due")

    def drop(self, session_id: str) -> None:
        with self._db() as conn:
            conn.execute("DELETE FROM computer_chats WHERE session_id = ?", (session_id,))

    def forget_older_than(self, moment: float) -> None:
        if os.path.exists(self.path):
            with self._db() as conn:
                conn.execute("DELETE FROM computer_chats WHERE due < ?", (moment,))

    def _read(self, where: str, *values: str) -> list[ComputerChat]:
        if not os.path.exists(self.path):
            return []
        with self._db() as conn:
            rows = conn.execute(f"SELECT {_COLUMNS} FROM computer_chats {where}", values).fetchall()
        return [ComputerChat(*row[:8], *map(bool, row[8:10]), *row[10:12], bool(row[12]), *row[13:]) for row in rows]

    @contextlib.contextmanager
    def _db(self):
        with contextlib.closing(private_files.connect(self.path)) as conn, conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS computer_chats (session_id TEXT PRIMARY KEY, stop_id TEXT NOT NULL, "
                "mark TEXT NOT NULL, agent TEXT NOT NULL, path TEXT NOT NULL, program TEXT NOT NULL, who TEXT, "
                "due REAL NOT NULL, wanted INTEGER NOT NULL, asked INTEGER NOT NULL, left_as TEXT, copy TEXT, "
                "watched INTEGER NOT NULL)"
            )
            session_registry.ensure_table_columns(
                conn,
                "computer_chats",
                {
                    "pid": "INTEGER", "started": "TEXT", "folder": "TEXT", "options": "TEXT", "despite": "TEXT",
                    "reopened": "INTEGER",
                },
            )
            yield conn


class ComputerChats:
    def __init__(
        self, ctx: Any, clock: Callable[[], float] = time.time, last_input: LastInput = seconds_since_input
    ) -> None:
        self._ctx = ctx
        self._clock = clock
        self._last_input = last_input
        # Whether this computer can say when somebody last used it.
        self._sees_who_is_there = sys.platform == "darwin"
        self.store = ComputerChatStore(ctx.session_registry_path)
        # path -> its size and time when it was last read, and what it said.
        self._read_as: dict[str, tuple[tuple[int, int], Optional[LimitStop]]] = {}
        # path -> when it was last looked for who holds it open, and the answer.
        self._held: dict[str, tuple[float, Optional[list[int]]]] = {}
        # (transcript, transcript or stop) -> whether the first was made from the second. That never changes.
        self._made_from: dict[tuple[str, str], bool] = {}
        self._watching: Optional[asyncio.Task] = None
        # One change of a row at a time: a look, a tap and the watch can all be about the same.
        self._lock = asyncio.Lock()

    # -- the switch, and what the person taps ----------------------------------------------------------------------------

    def setting(self) -> dict[str, bool]:
        """For the phone. It offers the switch by itself only until it has an answer. Blocking."""
        value = self._ctx.accounts.store.setting(_SETTING)
        return {
            "go_on": value == "on",
            "answered": value is not None,
            # Without that each chat needs a tap, and none waits until nobody is there.
            "sees_who_is_there": self._sees_who_is_there,
        }

    async def set_goes_on(self, on: bool) -> None:
        """For all chats of this computer. One whose limit is over already is not started because somebody turns this on
        (WaitingSessions.arrange)."""
        async with self._lock:
            await asyncio.to_thread(self._ctx.accounts.store.set_setting, _SETTING, "on" if on else "off")
            for row in await asyncio.to_thread(self.store.all):
                if row.wanted != on:
                    await asyncio.to_thread(self.store.set, row.session_id, wanted=on)
        await self.look()

    async def let_go_on(self, session_id: str) -> Optional[Hold]:
        """The person wants this one to go on by itself. What stands in the way of that, if anything does."""
        async with self._lock:
            row = await asyncio.to_thread(self.store.get, session_id)
            found = await self._found(row) if row is not None else None
            if row is None or found is None or row.copy is not None:
                return Hold("This chat has gone on since.", final=True)
            row = await self._look_how_it_was_left(row, found)
            if await asyncio.to_thread(self._goes_on_there, row, found):
                return Hold("Claude Code goes on with this chat by itself on your computer.", final=True)
            if row.left_as is None and not self._sees_who_is_there:
                return Hold(_OPEN_AND_UNSEEN, final=True)
            stands = await asyncio.to_thread(lambda: {kind for kind, _ in self._in_the_way(row, found)})
            await asyncio.to_thread(self.store.set, session_id, asked=True, despite=" ".join(sorted(stands)))
            return None

    # -- what has become of them -------------------------------------------------------------------------------------------

    async def has(self, session_id: str) -> bool:
        return await asyncio.to_thread(self.store.get, session_id) is not None

    async def look(self) -> None:
        """Called every few seconds, and after each change of the switch."""
        await self._look_at_the_copied()
        async with self._lock:
            rows = {row.session_id: row for row in await asyncio.to_thread(self.store.all)}
            chats = {chat_id: (path, agent) for chat_id, path, agent in self._ctx.observe_adapter.transcripts()}
            for row in rows.values():
                chats.setdefault(row.session_id, (Path(row.path), row.agent))
            changed = False
            for session_id, (path, agent) in chats.items():
                try:
                    changed |= await self._look_at(session_id, path, agent, rows.get(session_id))
                except Exception:
                    logger.exception("could not see whether a limit has stopped session %r", session_id)
        if changed:
            self._ctx.accounts_view.changed()

    async def _look_at(self, session_id: str, path: Path, agent: str, row: Optional[ComputerChat]) -> bool:
        """Whether there is news for the phone."""
        if row is not None and row.watched:
            return False  # its copy has to be stopped first
        try:
            found = await asyncio.to_thread(self._read, path, agent)
        except FileNotFoundError:
            found = None
        except OSError:
            return False
        if row is not None and (found is None or found.mark != row.mark):
            await self._forget(row)
            if found is None:
                return True
            row = None
        if found is None or (row is not None and row.copy is not None):
            return False
        if row is None:
            row = await self._note(session_id, path, agent, found)
            if row is None:
                return False
            await self._arrange(await self._look_how_it_was_left(row, found), found)
            return True
        now = await self._look_how_it_was_left(row, found)
        return await self._arrange(now, found) or now != row

    async def _note(self, session_id: str, path: Path, agent: str, found: LimitStop) -> Optional[ComputerChat]:
        """A limit has stopped this chat. None when that is nobody's business here: the limit is over already, or this
        companion runs the chat itself."""
        ctx = self._ctx
        if found.resets_at <= self._clock() or await ctx.continued.is_known_here(session_id):
            return None
        agent = CODEX if agent == "codex" else CLAUDE
        account = await ctx.continued.account_at_stop(session_id, agent, path)
        stops = ctx.agent_limits.stops
        stop = await asyncio.to_thread(stops.note, session_id, LIMIT, account.id, list(found.limits), found.model)
        row = ComputerChat(
            session_id,
            stop.id,
            found.mark,
            agent,
            str(path),
            found.program,
            await self._who(account),
            found.resets_at,
            wanted=(await asyncio.to_thread(self.setting))["go_on"],
        )
        await asyncio.to_thread(self.store.add, row)
        return row

    async def _forget(self, row: ComputerChat) -> None:
        """Somebody has gone on with it, or it is gone."""
        await self._ctx.waiting.note_gone(row.session_id)
        current = await asyncio.to_thread(self.store.get, row.session_id)
        if current is not None and current.copy != row.copy:
            return  # its copy has started meanwhile, and has to be stopped first
        stops = self._ctx.agent_limits.stops
        stop = await asyncio.to_thread(stops.of_session, row.session_id)
        if stop is not None and stop.id == row.stop_id:
            await asyncio.to_thread(stops.close, row.session_id)
        await asyncio.to_thread(self.store.drop, row.session_id)

    async def _arrange(self, row: ComputerChat, found: LimitStop) -> bool:
        """Has it wait for its reset or not, as things stand now. Whether that has changed anything."""
        goes_on = None
        if (row.wanted or row.asked) and await asyncio.to_thread(self._ctx.accounts.included):
            if await asyncio.to_thread(self._goes_on_there, row, found):
                goes_on = THERE
            elif await asyncio.to_thread(self._why_not, row, found) is None:
                goes_on = HERE
        return await self._ctx.waiting.arrange(row.session_id, row.stop_id, goes_on, row.due)

    async def about(self, session_id: str) -> Optional[dict[str, Any]]:
        """For the card on the phone. None for a session that is none of these."""
        row = await asyncio.to_thread(self.store.get, session_id)
        if row is None:
            return None
        about: dict[str, Any] = {
            "program": row.program, "goes_on_there": False, "why_not": None,
            # program_options.py: whether a copy could do what the chat's own options forbid.
            "options": row.options or program_options.UNKNOWN,
            "is_open": row.left_as is None,
            # The copy goes on by itself, and is where going on from the phone leads.
            "copy_at_work": await self.copy_at_work(session_id) is not None,
        }
        found = await self._found(row) if row.copy is None else None
        if found is not None:
            about["goes_on_there"] = await asyncio.to_thread(self._goes_on_there, row, found)
            if not about["goes_on_there"]:
                about["why_not"] = await asyncio.to_thread(self._why_not, row, found)
        return about

    # -- what stands in the way ----------------------------------------------------------------------------------------------

    def _goes_on_there(self, row: ComputerChat, found: LimitStop) -> bool:
        """Only in the program that was set to: one that opens the chat again does not go on with it. Blocking."""
        if row.left_as is not None:
            return False
        programs = self._open_in(row)
        if any(chat.entrypoint == CLAUDE_DESKTOP for chat in programs):
            return True  # that one goes on by itself without a word
        return found.said == GOES_ON and (not programs or found.said_at is None or any(
            not open_chats.has_started_since(chat.started, found.said_at) for chat in programs
        ))

    def _why_not(self, row: ComputerChat, found: LimitStop) -> Optional[str]:
        """Why this chat does not go on by itself, None when it does. Blocking."""
        if row.left_as is None and not self._sees_who_is_there:
            return _OPEN_AND_UNSEEN
        answered = (row.despite or "").split() if row.asked else []
        return next((why for kind, why in self._in_the_way(row, found) if kind not in answered), None)

    def _in_the_way(self, row: ComputerChat, found: LimitStop) -> Iterator[tuple[str, str]]:
        """(kind, sentence) of all that keeps this chat from going on unless the person says so on the phone. Blocking."""
        name = _NAMES[row.agent]
        if row.left_as == LEFT:
            yield LEFT, "On your computer another chat was opened in its place."
        if row.left_as == UNCLEAR:
            yield UNCLEAR, f"It was closed on your computer, and {name} does not say whether that was meant to end it."
        if found.said == CANCELLED:
            yield CANCELLED, _ENDED if row.left_as == ENDED else "Going on by itself was cancelled on your computer."
        # A window that is closed after going on was cancelled ends nothing more: that writes one such line.
        if row.left_as == ENDED and (found.said != CANCELLED or found.closing_lines != 1):
            yield ENDED, _ENDED
        if row.agent == CLAUDE and _is_turned_off():
            yield "turned_off", "Going on after a usage limit is turned off in Claude Code on your computer."
        # What that means for a copy the phone adds to each of these reasons (`about`).
        if row.options == program_options.OWN:
            yield "own_options", "It was started with options of its own."
        elif row.options != program_options.PLAIN:
            yield "unknown_options", "It is not known how it was started on your computer."
        if row.who is None:
            yield "unknown_account", "It is not known which account it was on."
        for fork in self._forks(row, found.at):  # each is a reason of its own
            yield f"fork:{fork}", "Somebody goes on with it in another chat on your computer."
        if not self._sees_who_is_there:
            yield "unseen", "Your computer cannot tell whether somebody is using it."

    def _as_it_was_let_go_on(self, row: ComputerChat, found: LimitStop) -> ComputerChat:
        """The tap is over once something new stands in the way: it was the earlier word. Blocking."""
        if not row.asked:
            return row
        answered = set((row.despite or "").split())
        stands = {kind for kind, _ in self._in_the_way(row, found)}
        if not stands <= answered:
            return replace(row, asked=False, despite=None)
        # What has gone since is new when it comes again.
        return replace(row, despite=" ".join(sorted(stands)))

    async def hold(self, session_id: str, *, tapped: bool = False) -> Optional[Hold]:
        """What keeps it from going on at this moment. Everything is looked at anew. Raises NotNow without a hold when
        somebody has gone on with it. `tapped`: the person has just said on the phone that it is to go on, so it does not
        matter whether somebody is at the computer. Two at the same work are kept apart all the same."""
        row = await asyncio.to_thread(self.store.get, session_id)
        if row is None or row.copy is not None:
            raise NotNow(None)
        if not tapped and not (row.wanted or row.asked):
            return Hold("Going on by itself was turned off.")
        try:
            found = await asyncio.to_thread(self._read, Path(row.path), row.agent)
        except FileNotFoundError:
            raise NotNow(None) from None
        except OSError:
            return Hold("The chat could not be read on your computer.")
        if found is None or found.mark != row.mark:
            raise NotNow(None)
        self._held.pop(row.path, None)
        row = await self._look_how_it_was_left(row, found)
        if await self._found(row) != found:
            return Hold("The chat has just changed on your computer.")
        if await asyncio.to_thread(self._goes_on_there, row, found):
            return Hold("Claude Code goes on with it by itself.")
        why = await asyncio.to_thread(self._why_not, row, found) if not tapped else None
        if why is not None:
            return Hold(why, final=True)
        if any(chat.at_work for chat in await asyncio.to_thread(self._open_in, row)):
            name = _NAMES[row.agent]
            return Hold(
                f"{name} is at work in it on your computer.", late=f"{name} was at work in it on your computer."
            )
        if tapped:
            return None
        quiet = await self._last_input()
        if quiet is None:
            # A closed one that the person has let go on is not kept from it by that.
            is_let = row.asked and row.left_as is not None
            return None if is_let else Hold("Your computer cannot tell whether somebody is using it.", final=True)
        if quiet < AWAY_SECONDS:
            return Hold(
                "Somebody is using your computer. The chat goes on when nobody has for ten minutes.",
                late="Somebody was using your computer.",
            )
        return None

    async def _look_how_it_was_left(self, row: ComputerChat, found: LimitStop) -> ComputerChat:
        now = await asyncio.to_thread(self._look_at_its_program, row)
        now = replace(now, left_as=await asyncio.to_thread(self._how_it_was_left, now, found))
        if now.left_as is None and (row.left_as is not None or row.pid not in (None, now.pid)):
            now = replace(now, reopened=True)
        now = await asyncio.to_thread(self._as_it_was_let_go_on, now, found)
        if await self._found(row) != found:
            # What a program writes when it ends has come after this was read. The next look tells.
            return row
        changed = {name: value for name, value in vars(now).items() if value != getattr(row, name)}
        if changed:
            await asyncio.to_thread(self.store.set, row.session_id, **changed)
        return now

    def _look_at_its_program(self, row: ComputerChat) -> ComputerChat:
        """Notes the program that has the chat open, for when it is gone. What it was started with can be read only now."""
        if row.agent == CODEX:
            held_by = self._holders(row.path)
            programs = [(pid, open_chats.started_at(pid), None) for pid in held_by or () if pid != row.pid]
            folders = [account_folders.usual_dir(CODEX)]
        else:
            programs = [
                (chat.pid, chat.started, chat.folder)
                for chat in self._open_in(row)
                if (chat.pid, chat.started) != (row.pid, row.started)
            ]
            folders = self._folders()
        for pid, started, folder in programs:
            # A record without a time, or one from another system, can lead to a program that is not meant.
            can_be_told = open_chats.is_running(pid, started)
            options = program_options.of_program(pid, row.agent, folders) if can_be_told else program_options.UNKNOWN
            # Once it had options of its own, opening it again without them does not undo what was left out.
            options = program_options.OWN if row.options == program_options.OWN else options
            row = replace(row, pid=pid, started=started, folder=folder, options=options)
        return row

    def _how_it_was_left(self, row: ComputerChat, found: LimitStop) -> Optional[str]:
        if row.agent == CODEX:
            # It says nothing about how it was closed.
            held_by = self._holders(row.path)
            return row.left_as if held_by is None else None if held_by else UNCLEAR
        if self._open_in(row):
            return None
        if row.left_as in _STAYS:
            return row.left_as
        if row.pid is not None and open_chats.is_running(row.pid, row.started):
            # It removes its record a moment before it ends.
            return LEFT if open_chats.shown_by(row.pid, row.started, self._folders()) is not None else None
        if found.said == CANCELLED:
            return ENDED
        if row.program == CLAUDE_VSCODE and not row.reopened:
            # A new chat there ends the program of the old one, just as closing the window does.
            elsewhere = row.folder is not None and open_chats.others_in(
                row.folder, CLAUDE_VSCODE, row.session_id, self._folders()
            )
            return UNCLEAR if elsewhere or row.left_as == UNCLEAR else CLOSED
        if open_chats.left_behind(row.session_id, self._folders()):
            return KILLED
        if found.closing_lines > 1:
            return ENDED
        if row.reopened:
            # One line can be of a window that was closed, or of /exit when the program before has crashed. An older version
            # writes nothing for either.
            return UNCLEAR
        # Leaving it on purpose would have cancelled that it goes on.
        return CLOSED if found.said == GOES_ON or found.closing_lines == 1 else UNCLEAR

    def options_of(self, session_id: str, agent: str, transcript: Path) -> str:
        """Whether the chat has options of its own, for one that the person continues on the phone. Blocking."""
        row = self.store.get(session_id) or ComputerChat(
            session_id, "", "", agent, str(transcript), "", None, 0.0
        )
        self._held.pop(str(transcript), None)
        return self._look_at_its_program(row).options or program_options.UNKNOWN

    def _forks(self, row: ComputerChat, since: float) -> Iterator[str]:
        """The chats that were made from this one, which begin with the same conversation, and in which somebody has gone on
        with it `since` it was stopped, or wanted to. One made for something else, which a limit has stopped as well, stands
        still like this one."""
        path = Path(row.path)
        for folder in self._where_forks_go(path, row.agent, since):
            for other in folder.glob("*.jsonl"):
                try:
                    if other != path and other.stat().st_mtime > since and self._is_made_from(other, path, row.agent):
                        if self._is_ours(other, row.agent):
                            continue
                        if self._read(other, row.agent) is None or self._is_made_since(other, row, since):
                            yield other.stem
                except OSError:
                    continue

    def _where_forks_go(self, path: Path, agent: str, since: float) -> list[Path]:
        """Claude Code keeps the chats of a folder together, and Codex those of a day. A fork that runs in a worktree is
        with that one's, so all are looked at: only few files have changed since, and what one begins with decides."""
        if agent != CODEX:
            return list(path.parents[1].glob("*"))
        first, days = date.fromtimestamp(since), int((self._clock() - since) // 86400) + 2
        return [path.parents[3] / (first + timedelta(days=n)).strftime("%Y/%m/%d") for n in range(min(days, MOST_FORK_DAYS))]

    def _is_made_from(self, other: Path, path: Path, agent: str) -> bool:
        pair = str(other), str(path)
        known = self._made_from.get(pair)
        if known is not None:
            return known
        if agent == CODEX:
            forked, thread = limit_stops.codex_forked_from(other), limit_stops.codex_thread(path)
            made = forked is not None and thread is not None and forked[0] == thread[0]
        else:
            begins = limit_stops.first_message_of(other)
            if begins is None:
                return False  # nothing is said in it yet
            # After a chat was compacted, a fork begins with what was left of it.
            made = limit_stops.says(path, begins)
        self._made_from[pair] = made
        return made

    def _is_made_since(self, other: Path, row: ComputerChat, since: float) -> bool:
        """Whether this fork was made after the limit had stopped the chat."""
        pair = str(other), row.mark
        if pair not in self._made_from:
            if row.agent == CODEX:
                forked = limit_stops.codex_forked_from(other)
                self._made_from[pair] = forked is None or forked[2] is None or forked[2] > since
            else:
                self._made_from[pair] = limit_stops.says(other, row.mark)  # it has taken the refusal over
        return self._made_from[pair]

    def _is_ours(self, transcript: Path, agent: str) -> bool:
        registry = self._ctx.session_registry_path
        if agent == CODEX:
            forked = limit_stops.codex_forked_from(transcript)
            return forked is not None and session_registry.has_codex_thread(forked[1], registry)
        return session_registry.get_session(transcript.stem, registry) is not None

    def _folders(self) -> list[str]:
        """A terminal can be signed in to an added account as well, and Claude Code then keeps its records there."""
        added = (account.folder for account in self._ctx.accounts.store.added(CLAUDE) if account.folder is not None)
        return [account_folders.usual_dir(CLAUDE), *added]

    def _open_in(self, row: ComputerChat) -> list[open_chats.OpenChat]:
        return open_chats.find(row.session_id, self._folders()) if row.agent == CLAUDE else []

    def _holders(self, path: str) -> Optional[list[int]]:
        known = self._held.get(path)
        if known is None or not 0 <= self._clock() - known[0] < HELD_SECONDS:
            known = self._held[path] = self._clock(), open_chats.holders(path)
        return known[1]

    def _read(self, path: Path, agent: str) -> Optional[LimitStop]:
        info = os.stat(path)
        now = info.st_size, info.st_mtime_ns
        known = self._read_as.get(str(path))
        if known is None or known[0] != now:
            known = self._read_as[str(path)] = now, limit_stops.read(path, "codex" if agent == "codex" else CLAUDE)
        return known[1]

    async def _found(self, row: ComputerChat) -> Optional[LimitStop]:
        """The stop as the transcript says it, None when it is not that one any more."""
        try:
            found = await asyncio.to_thread(self._read, Path(row.path), row.agent)
        except OSError:
            return None
        return found if found is not None and found.mark == row.mark else None

    # -- going on ---------------------------------------------------------------------------------------------------------------

    async def account(self, session_id: str) -> AgentAccount:
        """The account it goes on with, which is the one it was on. Raises like `go_on`."""
        with _at_work_is_not_now():
            account = await self._ctx.continued.account_to_go_on_with(session_id)
        row = await asyncio.to_thread(self.store.get, session_id)
        if row is not None and row.who is not None and row.who != await self._who(account):
            raise CannotContinue(f"{_NAMES[row.agent]} on your computer is signed in to another account now.")
        return account

    async def _who(self, account: AgentAccount) -> Optional[str]:
        """None when nobody is signed in, or it cannot be told."""
        if await self._ctx.accounts.login_now(account) is None:
            return None
        return await asyncio.to_thread(self._ctx.accounts.who, account)

    async def go_on(self, session_id: str, stop: Stop, first_message: str, *, tapped: bool = False) -> str:
        """Starts the copy and gives it its first message. Returns its id. Raises NotNow, CannotContinue or
        AccountUnusable when it has not begun to work."""
        ctx = self._ctx
        row = await asyncio.to_thread(self.store.get, session_id)
        found = await self._found(row) if row is not None else None
        if row is None or found is None:
            raise NotNow(None)

        async def still_free() -> None:
            hold = await self.hold(session_id, tapped=tapped)
            if hold is None and ctx.waiting.is_taken_back(session_id):
                hold = Hold("It was taken back.")
            if hold is not None:
                raise NotNow(hold)

        async def note(new_id: str, account: AgentAccount) -> None:
            try:
                # Starting took seconds, and the person may be back.
                await still_free()
                if await asyncio.to_thread(self.store.set, session_id, copy=new_id, watched=True) is None:
                    raise NotNow(None)
                await asyncio.to_thread(ctx.agent_limits.stops.hand_over, stop.id, new_id, account.id)
            except Exception:
                # Also when it cannot be written down: nobody would stop a copy that nobody knows of.
                await ctx.end_unused_session(new_id)
                raise

        with _at_work_is_not_now():
            new_id = await ctx.continued.go_on_by_itself(session_id, found, still_free, note, by_itself=not tapped)
        try:
            await ctx.send_to_session(new_id, first_message)
        except Exception:
            logger.exception("session %r did not take the message it goes on with", new_id)
            await ctx.waiting.tell(
                new_id, "error", {"message": "This chat was to go on by itself, and that did not work. Send a message to go on."}
            )
        self._watch_soon()
        return new_id

    async def copy_at_work(self, session_id: str) -> Optional[str]:
        """The chat that goes on with this one by itself. Whoever wants to go on from the phone is led there: another copy
        would do the same work. None once the person has written to it or ended it."""
        row = await asyncio.to_thread(self.store.get, session_id)
        if row is None or row.copy is None or not row.watched:
            return None
        return None if await self._ctx.continued.is_over(row.copy) else row.copy

    async def note_continued(self, session_id: str, new_id: str, account_id: str) -> None:
        """The person has gone on with it from the phone, in a copy that is theirs. Called with the lock held under which
        chats are copied, so this waits for no other one."""
        row = await asyncio.to_thread(self.store.set, session_id, copy=new_id, watched=False)
        if row is not None:
            await asyncio.to_thread(self._ctx.agent_limits.stops.hand_over, row.stop_id, new_id, account_id)

    async def call_off(self, session_id: str) -> None:
        """The person has gone on with it, so it does not go on by itself any more."""
        if await self.has(session_id):
            await self._ctx.waiting.note_gone(session_id)
            self._ctx.accounts_view.changed()

    # -- while the copy is at work ---------------------------------------------------------------------------------------------------

    async def start(self) -> None:
        """After a restart: the old chats of the copies are watched again."""
        self._watch_soon()

    async def stop(self) -> None:
        await cancel_and_wait(self._watching)

    def sweep(self, now: float) -> None:
        self.store.forget_older_than(now - KEPT_SECONDS)

    async def note_person(self, session_id: str) -> None:
        """The person has written to this session. If it is a copy, it is theirs from here on, whatever becomes of the old
        chat."""
        row = await asyncio.to_thread(self.store.of_copy, session_id)
        if row is not None and row.watched:
            await asyncio.to_thread(self.store.set, row.session_id, watched=False)

    def rules_answer(self, session_id: str) -> bool:
        """Whether a rule that the person has saved may answer in this session. Not in a copy that nobody has written to yet:
        the old chat would have asked them, and Claude can have changed the files that the allowed command runs. Blocking."""
        try:
            row = self.store.of_copy(session_id)
        except (sqlite3.Error, OSError):
            return False
        return row is None or not row.watched

    def _watch_soon(self) -> None:
        if self._watching is None or self._watching.done():
            self._watching = asyncio.create_task(self._watch())

    async def _watch(self) -> None:
        """For as long as a copy is at work."""
        while await self._look_at_the_copied():
            await asyncio.sleep(WATCH_SECONDS)

    async def _look_at_the_copied(self) -> bool:
        """Stops the copies of chats that somebody has gone on with. Whether another one is at work."""
        at_work = False
        try:
            for row in await asyncio.to_thread(self.store.all):
                if not row.watched or row.copy is None:
                    continue
                if await asyncio.to_thread(self._has_moved, row):
                    await self._stop_the_copy(row)
                else:
                    at_work |= self._ctx.agent_limits.adapter_of(row.agent).is_at_work(row.copy)
        except (sqlite3.Error, OSError):
            logger.exception("could not look at the chats whose copies are at work")
            return True
        except Exception:
            logger.exception("could not stop the copy of a chat that somebody went on with")
            return True
        if at_work:
            self._watch_soon()  # it was at rest, and works again
        return at_work

    def _has_moved(self, row: ComputerChat) -> bool:
        try:
            found = self._read(Path(row.path), row.agent)
        except OSError:
            return False  # deleted, or out of reach for a moment: nobody is at work in it
        return found is None or found.mark != row.mark

    async def _stop_the_copy(self, row: ComputerChat) -> None:
        """Somebody goes on with the old chat, or its program does. The one who is there has the work."""
        ctx = self._ctx
        assert row.copy is not None
        async with self._lock:
            current = await asyncio.to_thread(self.store.get, row.session_id)
            if current is None or not current.watched or current.copy != row.copy:
                return
            was_waiting = await ctx.waiting.call_off(row.copy)
            was_at_work = await ctx.agent_limits.adapter_of(row.agent).come_to_rest(row.copy, STOPPING_SECONDS)
            # From here on the old chat is one like any other, and can be stopped by a limit again.
            await self._forget(row)
        if was_at_work or was_waiting:
            logger.info("session %r was stopped, because the chat it is a copy of goes on", row.copy)
            for session_id, is_copy in ((row.copy, True), (row.session_id, False)):
                await ctx.waiting.tell(
                    session_id, "copy_stopped", {"copy": row.copy, "origin": row.session_id, "is_copy": is_copy}
                )
        ctx.accounts_view.changed()


@contextlib.contextmanager
def _at_work_is_not_now():
    try:
        yield
    except CannotContinue as exc:
        if exc.code == AT_WORK:
            raise NotNow(Hold(str(exc))) from None
        raise


def _is_turned_off() -> bool:
    """Whether Claude Code has been told not to go on by itself. Blocking."""
    return any(
        _settings_in(path).get(_ITS_SETTING) is False
        for path in (
            Path(account_folders.usual_dir(CLAUDE)) / "settings.json",
            _COMPANY_SETTINGS / "managed-settings.json",
            *sorted(_COMPANY_SETTINGS.glob("managed-settings.d/*.json")),
        )
    )


def _settings_in(path: Path) -> dict[str, Any]:
    try:
        settings = json.loads(path.read_bytes())
    except (OSError, ValueError, RecursionError):
        return {}
    return settings if isinstance(settings, dict) else {}
