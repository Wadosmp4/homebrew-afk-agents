"""The adapter for sessions started outside the app, in a terminal or an editor: found and followed, never controlled.

Two sources feed one stream per session:

  1. The JSONL transcripts the agents write: ~/.claude/projects/*/*.jsonl and, for Codex,
     ~/.codex/sessions/YYYY/MM/DD/rollout-*.jsonl. They hold the conversation, and the end of a turn when it ended
     normally.
  2. A Unix socket for what a transcript does not hold: the questions Claude puts to the person, when they have switched
     on that these come to the phone too (question_hook.py). Codex has none.

`send_message`, `interrupt` and the like return `UnsupportedOperation`, so that the phone gets a clear answer instead
of an error.

How Codex writes a transcript is documented nowhere. See _normalize_codex_line for what was checked.
"""
from __future__ import annotations

import asyncio
import contextlib
import functools
import json
import logging
import os
import re
import sqlite3
import stat
import time
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Optional

from .. import live_questions, open_chats, private_files, session_registry
from ..done_alerts import AWAY_SECONDS, LastInput, nobody_is_there, seconds_since_input
from ..history import BY_REQUEST, PREVIEW_MAX_CHARS, last_cwd, name_in, parse_time, persons_words, session_name
from ..live_questions import Question
from ..shown_calls import CHANGED_MEANWHILE, PLAN_TOOL, QUESTION_TOOL, beside, is_one_of_a_kind, shown_input
from .base import UnsupportedOperation
from .base import cancel_and_wait, drain_session_events
from .events import (
    TRANSIENT_EVENT_TYPES,
    Event,
    EventSequencer,
    shorten_tool_input,
    truncate_tool_result_content,
)

logger = logging.getLogger(__name__)

DEFAULT_PROJECTS_DIR = os.path.expanduser("~/.claude/projects")
DEFAULT_CODEX_SESSIONS_DIR = os.path.expanduser("~/.codex/sessions")
DEFAULT_SOCKET_PATH = os.path.expanduser("~/.config/afk-agents/hooks.sock")
DEFAULT_WATCH_POLL_INTERVAL = 1.0
DEFAULT_TAIL_POLL_INTERVAL = 0.5
# A transcript nobody has written to for a while is looked at this many times less often, and its session leaves its
# place to another one.
QUIET_AFTER_SECONDS = 10 * 60
QUIET_POLL_FACTOR = 4
# How much of a transcript is read before other work gets a turn: a large file can appear whole (a forked session).
TAIL_READ_BYTES = 1024 * 1024
# How often it is looked whether Claude is really done.
DEFAULT_WORK_POLL_INTERVAL = 5.0
# How often transcripts too old to watch are looked at for new activity.
DEFAULT_STALE_CHECK_INTERVAL = 10.0
# A folder changed this recently is listed again whatever its time says: on some disks two changes within one tick of
# the clock leave the same time.
_FOLDER_SETTLED_SECONDS = 3.0
# ~/.claude/projects can hold months of transcripts, some of them 70 MB and more. Following them all from the start
# keeps the processor busy for minutes, so only recent ones are watched, and only so many that are being written to.
DEFAULT_MAX_WATCHED_SESSIONS = 20
DEFAULT_STALE_AFTER_SECONDS = 6 * 3600  # only watch transcripts touched recently

# ~/.claude/projects is shared by every Claude Code client on the computer, so the user chooses which clients' sessions
# they want to see. Each transcript line names the client that wrote it (`entrypoint`), and a session counts once one of
# its lines names a chosen one. None chosen means no filter.
# "cli" is `claude` in a terminal.
KNOWN_ENTRYPOINTS = ("claude-desktop", "claude-vscode", "cli", "sdk-py", "sdk-ts")
# The client comes after the message in a line, so a first message with pictures puts it megabytes into the file.
_ENTRYPOINT_SCAN_BYTES = 65536
_ENTRYPOINT_SCAN_BLOCKS = 512
# A script started from a chat (`claude -p`) goes by the name of that chat's client, and says so behind it.
_ENTRYPOINT_FIELD = re.compile(rb'"entrypoint"\s*:\s*"([^"\\]{1,100})"(\s*,\s*"entrypointInherited"\s*:\s*true)?')
_A_SCRIPT = "sdk-cli"
_ENTRYPOINT_FIELD_BYTES = 128


# How the `openai-codex` package, through which this companion runs its Codex sessions, names itself in their
# transcripts.
_OWN_CODEX_ORIGINATOR = "codex_python_sdk"
_CODEX_FIRST_LINE_BYTES = 1024 * 1024
# How long this companion takes at most to note a session it has started.
_NOTED_WITHIN_SECONDS = 60.0
# The project's instructions and the environment come before the person's first message.
_CODEX_REQUEST_SCAN_LINES = 50
# Reasons to pass over a transcript: for now, and until the user chooses other clients.
_NOT_YET_KNOWN = "not yet known"
_OTHER_CLIENT = "of a client not chosen"


def _codex_first_line(path: Path) -> Optional[dict]:
    """What the first line of a Codex transcript says about the session: its folder and the client that started it.
    None while that line is not complete, {} when it says nothing this knows."""
    with open(path, "rb") as f:
        line = f.readline(_CODEX_FIRST_LINE_BYTES)
    if not line.endswith(b"\n") and len(line) < _CODEX_FIRST_LINE_BYTES:
        return None
    try:
        payload = json.loads(line)["payload"]
    except (ValueError, KeyError, TypeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _folder_in(path: Path, agent: str) -> Optional[str]:
    """The folder a session works in, by what its transcript holds already. Blocking."""
    if agent != "codex":
        return last_cwd(path)
    try:
        cwd = (_codex_first_line(path) or {}).get("cwd")
    except OSError:
        return None
    return cwd if isinstance(cwd, str) and cwd else None


def _name_in(path: Path, agent: str) -> Optional[tuple[int, str]]:
    """What to call the session (history.name_in), by what its transcript holds already. Blocking."""
    if agent != "codex":
        return session_name(path)
    try:
        with open(path, "rb") as f:
            for _ in range(_CODEX_REQUEST_SCAN_LINES):
                line = f.readline(_CODEX_FIRST_LINE_BYTES)
                if not line:
                    break
                with contextlib.suppress(ValueError, KeyError, TypeError):
                    payload = json.loads(line)["payload"]
                    if payload["type"] == "user_message" and isinstance(payload["message"], str) and payload["message"]:
                        return BY_REQUEST, payload["message"][:PREVIEW_MAX_CHARS]
    except OSError:
        pass
    return None


# What Claude Code writes as a message of the user when they stop a turn in the terminal.
_INTERRUPTED = "[Request interrupted by user"


def _clients_named(path: Path) -> Optional[frozenset[str]]:
    """The clients in the first part of the file that names any. Empty when it has not said yet which one wrote it (it
    starts with bookkeeping lines, or the first message is still being written), None when it cannot be read. Blocking."""
    before = b""
    try:
        with open(path, "rb") as f:
            for _ in range(_ENTRYPOINT_SCAN_BLOCKS):
                block = f.read(_ENTRYPOINT_SCAN_BYTES)
                named = _ENTRYPOINT_FIELD.findall(before + block)
                if named:
                    return frozenset(_A_SCRIPT if script else name.decode("utf-8", "replace") for name, script in named)
                if len(block) < _ENTRYPOINT_SCAN_BYTES:
                    break
                before = block[-_ENTRYPOINT_FIELD_BYTES:]
    except OSError:
        return None
    return frozenset()


def _entrypoint_verdict(path: Path, required_entrypoints: frozenset[str]) -> str:
    """"match", "unknown" or "mismatch". An "unknown" one is looked at again later, not turned away."""
    named = _clients_named(path)
    if named is None:
        return "mismatch"
    if not named:
        return "unknown"
    return "match" if named & required_entrypoints else "mismatch"


# A question answered at the computer within this time never reaches the phone. Claude Code waits as long before it says
# that it needs someone.
DEFAULT_TELL_AFTER_SECONDS = 6.0
# A file to be written comes with the question whole.
_QUESTION_MAX_BYTES = 64 * 1024 * 1024


class ObserveAdapter:
    def __init__(
        self,
        projects_dir: Optional[str] = None,
        socket_path: Optional[str] = None,
        watch_poll_interval: float = DEFAULT_WATCH_POLL_INTERVAL,
        tail_poll_interval: float = DEFAULT_TAIL_POLL_INTERVAL,
        max_watched_sessions: int = DEFAULT_MAX_WATCHED_SESSIONS,
        stale_after_seconds: float = DEFAULT_STALE_AFTER_SECONDS,
        required_entrypoints: Optional[frozenset[str]] = None,
        done_alerts: bool = False,
        codex_sessions_dir: Optional[str] = None,
        stale_check_interval: float = DEFAULT_STALE_CHECK_INTERVAL,
        session_registry_path: Optional[str] = None,
        tell_after_seconds: Optional[float] = None,
        last_input: LastInput = seconds_since_input,
        away_after_seconds: float = AWAY_SECONDS,
        work_poll_interval: float = DEFAULT_WORK_POLL_INTERVAL,
    ):
        self.projects_dir = Path(projects_dir or DEFAULT_PROJECTS_DIR)
        # Which sessions this companion has run itself. Those are never watched; None knows of none.
        self.session_registry_path = session_registry_path
        self.codex_sessions_dir = Path(codex_sessions_dir or DEFAULT_CODEX_SESSIONS_DIR)
        self.socket_path = socket_path or DEFAULT_SOCKET_PATH
        self._watch_poll_interval = watch_poll_interval
        self._tail_poll_interval = tail_poll_interval
        self._max_watched_sessions = max_watched_sessions
        self._stale_after_seconds = stale_after_seconds
        self._required_entrypoints = required_entrypoints or frozenset()
        # Whether the end of a turn is a notification when nobody is at the computer. A question is one in any case: it
        # comes only to those who asked for that.
        self.done_alerts = done_alerts
        self._last_input = last_input
        self._away_after_seconds = away_after_seconds
        self._work_poll_interval = work_poll_interval
        self._sessions: dict[str, "_ObserveSession"] = {}
        self._known_transcripts: set[Path] = set()
        self._opened_session_ids: set[str] = set()
        # Transcripts still to be decided on, each with whether what it holds is old (so that it is skipped, not
        # replayed as new, when it is finally watched): those waiting for a free place, and those of a client that has
        # just been chosen.
        self._undecided: dict[Path, bool] = {}
        # Transcripts passed over because the user did not choose the client that wrote them.
        self._other_clients: set[Path] = set()
        # The agents of which the log has said that some sessions are left out.
        self._said_full: set[str] = set()
        # Each folder of transcripts with its time when it was last listed and what was in it, so that one in which no
        # file has come or gone is not listed again on every pass.
        self._listed: dict[Path, tuple[int, list[Path]]] = {}
        # Transcripts too old to watch, each with its size when that was decided. Someone may go on with yesterday's
        # session, and what they then write starts there.
        self._stale: dict[Path, int] = {}
        self._resume_at: dict[Path, int] = {}
        self._stale_check_interval = stale_check_interval
        self._next_stale_check = 0.0
        self._server: Optional[asyncio.AbstractServer] = None
        # The socket this object has made, when it has made one.
        self._socket_made: Optional[tuple[int, int]] = None
        self._tell_after_seconds = DEFAULT_TELL_AFTER_SECONDS if tell_after_seconds is None else tell_after_seconds
        # Questions that only the computer can answer, while the phone is told of them.
        self._told_only: set[asyncio.Task] = set()
        self._asking: set[asyncio.Task] = set()
        # The calls that have had a question, so that no two questions are taken for one.
        self._calls_asked_about: set[str] = set()
        self._watch_task: Optional[asyncio.Task] = None
        # False during the first pass of the watch loop. A file found then may hold months of history, which is skipped;
        # one that appears later is new and is read from its start.
        self._initial_scan_done = False

    def discover_sessions(self) -> list[str]:
        return list(self._sessions)

    def transcripts(self) -> list[tuple[str, Path, str]]:
        """(session id, transcript, "claude" or "codex") of the sessions that are being watched."""
        return [
            (session.session_id, session.transcript, session.agent or "claude")
            for session in self._sessions.values()
            if session.transcript is not None and not session._ended
        ]

    def forget(self, session_id: str) -> None:
        """Stops watching a session another adapter runs. Its transcript stays known, so it is not found again."""
        session = self._sessions.pop(session_id, None)
        if session is not None:
            session.drop_alert()
            if session.tail_task is not None:
                session.tail_task.cancel()

    def get_required_entrypoints(self) -> frozenset[str]:
        return self._required_entrypoints

    def set_required_entrypoints(self, entrypoints: frozenset[str]) -> None:
        """A session already watched stays, so that a setting does not take it from under someone reading it. One the
        old choice left out is looked at again, and shows from there on."""
        self._required_entrypoints = entrypoints
        for path in self._other_clients:
            self._known_transcripts.discard(path)
            self._undecided[path] = True
        self._other_clients.clear()

    async def start(self) -> None:
        self.projects_dir.mkdir(parents=True, exist_ok=True)
        self.codex_sessions_dir.mkdir(parents=True, exist_ok=True)
        private_files.make_folder(os.path.dirname(self.socket_path))
        if os.path.exists(self.socket_path):
            os.remove(self.socket_path)  # stale socket from a prior crashed run

        self._server = await asyncio.start_unix_server(
            self._handle_question, path=self.socket_path, limit=_QUESTION_MAX_BYTES
        )
        self._socket_made = private_files.mark_of(self.socket_path)
        os.chmod(self.socket_path, stat.S_IRUSR | stat.S_IWUSR)  # 0600 - local privilege surface (Risk)
        self._watch_task = asyncio.create_task(self._watch_projects_dir())

    async def stop(self) -> None:
        await cancel_and_wait(self._watch_task)
        # Nobody answers for the person because this program ends: the question stays at the computer, and comes again
        # when the program is back (hook_bridge.py).
        for connection in list(self._asking):
            connection.cancel()
        for task in list(self._told_only):
            task.cancel()
        tail_tasks = [session.tail_task for session in self._sessions.values() if session.tail_task is not None]
        for task in tail_tasks:
            task.cancel()
        for session in self._sessions.values():
            session.drop_alert()
        if tail_tasks:
            await asyncio.gather(*tail_tasks, return_exceptions=True)
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
        private_files.remove_own(self.socket_path, self._socket_made)

    # --- unsupported remote-control operations ------------------------------
    #
    # Returned, not raised and not sent as an `error` event: that one says that the session failed. The phone does not
    # offer these for a watched session, so this only answers another client, or one that is behind.

    def open_session(self, session_id: str) -> None:
        """Starts sending this session's content. The phone asks for it when the user opens a watched session; until
        then only that it exists is sent (see _ObserveSession.emit)."""
        # Remembered even when the session is not known yet: a phone that asks for it before discovery (or just after
        # a restart) must still see its content once the session turns up.
        self._opened_session_ids.add(session_id)
        session = self._sessions.get(session_id)
        if session is not None:
            session.mark_opened()

    async def send_message(
        self, session_id: str, text: str, attachments: Sequence[Any] = (), *, client_action_id: Optional[str] = None
    ) -> UnsupportedOperation:
        return UnsupportedOperation(operation="send_message", reason="not supported for observed sessions")

    async def interrupt(self, session_id: str) -> UnsupportedOperation:
        return UnsupportedOperation(operation="interrupt", reason="not supported for observed sessions")

    async def compact(self, session_id: str) -> UnsupportedOperation:
        """There is no client of ours to send it through."""
        return UnsupportedOperation(operation="compact", reason="not supported for observed sessions")

    async def disconnect(self, session_id: str) -> UnsupportedOperation:
        """Someone else's session is not the phone's to end."""
        return UnsupportedOperation(operation="end_session", reason="not supported for observed sessions")

    # --- permission round-trip ----------------------------------------------

    async def respond_to_permission(
        self, session_id: str, request_id: str, decision: str, *, message: str = "", answers: Optional[list[str]] = None
    ) -> bool:
        """False when the question had been answered at the computer by then."""
        session = self._get(session_id)
        waiting = session.waiting.get(request_id)
        if decision != "deny" or waiting is None or waiting.call_id is None:
            session.resolve_permission(request_id, decision, message, answers)
            return True
        if await asyncio.to_thread(live_questions.says_when_answered, waiting.question):
            session.resolve_permission(request_id, decision, message)
            return True
        return await session.deny_and_see(request_id, message)

    def pending_request(self, session_id: str, request_id: str) -> Optional[tuple[Any, Any, Optional[str]]]:
        """(tool, input, cwd) of a request this session still waits on, or None."""
        session = self._sessions.get(session_id)
        if session is None or request_id not in session.waiting or request_id not in session.told:
            return None
        question = session.waiting[request_id].question
        return question.tool, question.tool_input, question.cwd or session.cwd

    def may_remember(self, session_id: str, request_id: str) -> bool:
        """Never: a saved rule answers nothing in these sessions. A rule for `npm test` allows whatever the project's files
        say by then, and here Claude can have changed them unasked. Only a person answers."""
        return False

    def pending_request_ids(self) -> list[str]:
        """Of the requests the phone has been told of, also those it cannot answer."""
        return [rid for session in list(self._sessions.values()) for rid in session.told]

    async def subscribe(self, session_id: str) -> AsyncIterator[Event]:
        """This session's events as they occur, until it ends (see `drain_session_events`)."""
        session = self._get(session_id)
        async for event in drain_session_events(session):
            yield event

    def get_cwd(self, session_id: str) -> Optional[str]:
        """The folder this session works in; None until a transcript line has named it."""
        session = self._sessions.get(session_id)
        return session.cwd if session is not None else None

    def is_active(self, session_id: str) -> Optional[bool]:
        """False once it has ended, None for an unknown session."""
        session = self._sessions.get(session_id)
        return None if session is None else not session._ended

    def emit_custom(self, session_id: str, type_: str, **data: Any) -> None:
        """Lets the daemon put something of its own (a git status, a digest) on this session's stream."""
        self._get(session_id).emit(type_, **data)

    def _get(self, session_id: str) -> "_ObserveSession":
        try:
            return self._sessions[session_id]
        except KeyError:
            raise KeyError(f"unknown observed session: {session_id}") from None

    def _get_or_create(self, session_id: str, agent: Optional[str] = None) -> "_ObserveSession":
        session = self._sessions.get(session_id)
        if session is None:
            # `agent` is only known when a transcript was found. Only Claude Code brings questions, so None means Claude.
            session = _ObserveSession(
                session_id,
                agent=agent,
                on_turn_over=self._turn_is_over,
            )
            if session_id in self._opened_session_ids:
                session.mark_opened()
            self._sessions[session_id] = session
        return session

    def _watched_count_for_agent(self, agent: str) -> int:
        """How many of this agent's sessions hold a place. Everything that is not Codex counts as Claude, a session the
        hooks announced (`agent` None) included. Ended sessions stay in `_sessions`, for `is_active` and the like, but
        must not count: the limit is on sessions at once, not on all there ever were."""
        is_codex = agent == "codex"
        # A place belongs to a session that is being used. Nothing says when one is closed on the computer, so one that
        # has been quiet for a while gives its place up, or the sessions of a day would keep a new one from being
        # watched. It is still followed, and takes a place again when it goes on.
        now = time.time()
        return sum(
            1
            for s in self._sessions.values()
            if not s._ended and (s.agent == "codex") == is_codex and now - s.last_activity <= QUIET_AFTER_SECONDS
        )

    def get_agent(self, session_id: str) -> Optional[str]:
        """The session's agent by the name the phone knows, "claude_code" or "codex". Inside this module Claude is
        "claude" or None."""
        session = self._sessions.get(session_id)
        if session is None:
            return None
        return "claude_code" if session.agent in (None, "claude") else session.agent

    # --- JSONL transcript discovery + tailing -------------------------------

    async def _watch_projects_dir(self) -> None:
        while True:
            try:
                is_initial_scan = not self._initial_scan_done
                # The scan, the stat calls and the reads below block, so they run in threads: a folder with hundreds of
                # transcripts would hold up everything else on each pass.
                if time.monotonic() >= self._next_stale_check:
                    self._next_stale_check = time.monotonic() + self._stale_check_interval
                    woken, gone = await asyncio.to_thread(self._woken_transcripts)
                    for path in woken:
                        self._resume_at[path] = self._stale.pop(path)
                        self._known_transcripts.discard(path)
                    for path in gone:
                        del self._stale[path]
                        if path.stem in self._sessions:
                            self._sessions[path.stem].end("disconnected")
                candidates = await asyncio.to_thread(self._new_transcripts)
                for path, agent in candidates:
                    existed = self._undecided.setdefault(path, is_initial_scan)
                    # Capped per agent (not against one shared total) so a burst of transcripts from one root can't
                    # consume the whole budget and starve the other's discovery - each agent gets the same ceiling.
                    # A transcript turned away for the cap stays undecided: it is looked at again on the next poll,
                    # and watched as soon as a session that has gone quiet has given its place up.
                    if self._watched_count_for_agent(agent) >= self._max_watched_sessions:
                        if agent not in self._said_full:
                            self._said_full.add(agent)
                            logger.info(
                                "%d %s sessions are being used at once, so others are not shown until one has been "
                                "quiet for %d minutes",
                                self._max_watched_sessions, agent, QUIET_AFTER_SECONDS // 60,
                            )
                        continue
                    chosen = self._required_entrypoints
                    skip_reason = await asyncio.to_thread(
                        self._check_transcript_eligibility, path, agent
                    )
                    if chosen is not self._required_entrypoints:
                        continue  # chosen anew while this one was looked at by the old choice
                    # A transcript that is skipped stays skipped (known) so a huge projects_dir is not re-read on every
                    # poll; a young one that has not yet named its client is the exception.
                    del self._undecided[path]
                    if skip_reason == _NOT_YET_KNOWN:
                        continue
                    self._known_transcripts.add(path)
                    resume_at = self._resume_at.pop(path, None)
                    if skip_reason == _OTHER_CLIENT:
                        self._other_clients.add(path)
                    if skip_reason is not None:
                        continue
                    about = await asyncio.to_thread(_About.read, path, agent)
                    self._start_watching_transcript(
                        path, agent, skip_existing_content=existed, resume_at=resume_at, about=about
                    )
                self._initial_scan_done = True
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # pragma: no cover - defensive
                # An odd file name or a disk hiccup must not end the discovery of sessions until the next restart.
                logger.warning("session discovery scan failed, will retry next poll: %s", exc)
            await asyncio.sleep(self._watch_poll_interval)

    def _new_transcripts(self) -> list[tuple[Path, str]]:
        """The candidates not decided on yet, latest written first: with more recent sessions than places, those are
        the ones someone is looking for. Those too old to watch are put aside here. Blocking."""
        fresh_after = time.time() - self._stale_after_seconds
        written_at: dict[Path, float] = {}
        new = []
        for path, agent in self._list_candidate_transcripts():
            if path in self._known_transcripts:
                continue
            try:
                info = path.stat()
            except OSError:
                continue  # it has gone since, or leads nowhere
            if info.st_mtime < fresh_after:
                self._stale[path] = info.st_size
                self._known_transcripts.add(path)
                self._undecided.pop(path, None)
                continue
            written_at[path] = info.st_mtime
            new.append((path, agent))
        new.sort(key=lambda candidate: written_at[candidate[0]], reverse=True)
        return new

    def _woken_transcripts(self) -> tuple[list[Path], list[Path]]:
        """Of those passed over as too old, the ones that have been written to since and the ones that are gone.
        Blocking, like the scan."""
        fresh_after = time.time() - self._stale_after_seconds
        woken, gone = [], []
        for path in list(self._stale):
            try:
                if path.stat().st_mtime > fresh_after:
                    woken.append(path)
            except FileNotFoundError:
                gone.append(path)
            except OSError:
                continue
        return woken, gone

    def _list_candidate_transcripts(self) -> list[tuple[Path, str]]:
        """(path, agent) of every transcript that could be watched, Claude's first. Blocking.

        Codex keeps a folder per day and never removes one, so only the days that can still hold a recent transcript
        are looked at, not the whole history on every pass."""
        folders: list[Path] = []
        with contextlib.suppress(FileNotFoundError):
            folders = sorted(self.projects_dir.iterdir())
        claude = [(p, "claude") for folder in folders for p in self._transcripts_in(folder)]
        codex = [
            (p, "codex")
            for folder in self._codex_candidate_date_dirs()
            for p in self._transcripts_in(folder)
            if p.name.startswith("rollout-")
        ]
        return claude + codex

    def _transcripts_in(self, folder: Path) -> list[Path]:
        """The transcripts in one folder, listed anew only when a file in it has come or gone, which changes the
        folder's own time. Writing to a file that is there does not."""
        try:
            changed_at = folder.stat().st_mtime_ns
            known = self._listed.get(folder)
            if known is not None and known[0] == changed_at:
                return known[1]
            looked_at = time.time_ns()
            found = [folder / name for name in sorted(os.listdir(folder)) if name.endswith(".jsonl")]
        except OSError:
            return []  # not a folder, or gone
        if looked_at - changed_at > _FOLDER_SETTLED_SECONDS * 1e9:
            self._listed[folder] = (changed_at, found)
        return found

    def _codex_candidate_date_dirs(self) -> list[Path]:
        """The day folders that can hold a transcript written within `_stale_after_seconds`, and one more to be
        safe."""
        days_back = int(self._stale_after_seconds // 86400) + 2
        today = datetime.now().date()
        return [
            self.codex_sessions_dir / day.strftime("%Y") / day.strftime("%m") / day.strftime("%d")
            for offset in range(days_back)
            for day in [today - timedelta(days=offset)]
        ]

    def _check_transcript_eligibility(self, path: Path, agent: str = "claude") -> Optional[str]:
        """None when this transcript is to be watched, else why not. Blocking."""
        if agent == "claude":
            # Watched, it would show on the phone as a session of another app, which takes no messages, and a message
            # from the phone is what brings it back after a restart.
            try:
                if self._is_our_own(path.stem):
                    return "own"
            except (sqlite3.Error, OSError):
                return _NOT_YET_KNOWN
        # Only Claude Code names the client in its transcripts, so the filter leaves Codex alone.
        if agent == "claude" and self._required_entrypoints:
            verdict = _entrypoint_verdict(path, self._required_entrypoints)
            if verdict == "unknown":
                return _NOT_YET_KNOWN
            if verdict == "mismatch":
                return _OTHER_CLIENT
        if agent == "codex":
            try:
                first = _codex_first_line(path)
            except OSError:
                return "unreadable"
            if first is None:
                return _NOT_YET_KNOWN
            if first.get("originator") == _OWN_CODEX_ORIGINATOR:
                # codex_adapter.py already sends it, under another id.
                return "own"
            # A copy goes by the name of the program that the conversation is from.
            if first.get("forked_from_id") and first.get("source") != "cli":
                try:
                    path_of_ours = self.session_registry_path
                    if path_of_ours is not None and session_registry.has_codex_thread(str(first.get("id")), path_of_ours):
                        return "own"
                    # This companion may have made it a moment ago, and not noted it yet.
                    if time.time() - parse_time(first["timestamp"]).timestamp() < _NOTED_WITHIN_SECONDS:
                        return _NOT_YET_KNOWN
                except (sqlite3.Error, OSError):
                    return _NOT_YET_KNOWN
                except (KeyError, TypeError, ValueError, AttributeError):
                    pass
        return None

    async def _comes_to_rest(self, session: "_ObserveSession") -> bool:
        """Claude Code ends a turn whose agents still work, and starts another by itself when they are done. Between the two
        its record says for a moment that nothing is going on, so it has to say that twice. False when the chat is closed:
        whoever did that was there, and a script is gone with its answer."""
        quiet = 0
        while True:
            at_work = await asyncio.to_thread(self._is_at_work, session)
            if at_work is None:
                return False
            quiet = 0 if at_work else quiet + 1
            if quiet == 2:
                return True
            await asyncio.sleep(self._work_poll_interval)

    def _is_at_work(self, session: "_ObserveSession") -> Optional[bool]:
        """By the record Claude Code keeps beside its transcripts while a program has the chat open. None when none has.
        Codex keeps no such record, and neither did Claude Code at first. Blocking."""
        folder = str(self.projects_dir.parent)
        if session.agent == "codex" or not open_chats.has_records(folder):
            return False
        chats = open_chats.find(session.session_id, [folder])
        return any(chat.at_work for chat in chats) if chats else None

    def _is_our_own(self, session_id: str) -> bool:
        """Whether this companion has run the session itself. Blocking."""
        path = self.session_registry_path
        return path is not None and session_registry.get_session(session_id, path) is not None

    def _start_watching_transcript(
        self,
        path: Path,
        agent: str = "claude",
        *,
        skip_existing_content: bool,
        resume_at: Optional[int] = None,
        about: Optional["_About"] = None,
    ) -> None:
        session = self._get_or_create(path.stem, agent=agent)
        session.transcript = path
        if about is not None:
            session.cwd = session.cwd or about.cwd
            session.name = session.name or about.name
        size = 0
        with contextlib.suppress(OSError):
            info = path.stat()
            size, session.last_activity = info.st_size, info.st_mtime
        session.announce()
        if resume_at is not None:
            offset = resume_at
        else:
            # Whatever a file held before the companion started is history, not something that happens now.
            offset = size if skip_existing_content else 0
        session.catching_up = offset < size
        session.tail_task = asyncio.create_task(self._tail_file(path, session, offset, already_there=size))

    def _turn_is_over(self, session: "_ObserveSession", ended_as: str) -> None:
        if self.done_alerts:
            session.drop_alert()
            session.alert_task = asyncio.create_task(self._alert_if_nobody_is_there(session, ended_as))

    async def _alert_if_nobody_is_there(self, session: "_ObserveSession", ended_as: str) -> None:
        if session.of_a_script or not await self._comes_to_rest(session):
            return
        if not await nobody_is_there(self._last_input, self._away_after_seconds):
            return
        # Asked at the end, because all of it can have changed meanwhile. A question that waits has had its own alert. The
        # transcript of a session this companion runs can be found before the registry knows the session, which alerts by
        # itself.
        try:
            alerts_by_itself = await asyncio.to_thread(self._is_our_own, session.session_id)
        except (sqlite3.Error, OSError):
            alerts_by_itself = False  # It was none when its transcript was found.
        if self.done_alerts and not session.waiting and not alerts_by_itself:
            session.emit("turn_over_alert", ended_as=ended_as)

    async def _tail_file(
        self, path: Path, session: "_ObserveSession", offset: int = 0, *, already_there: int = 0
    ) -> None:
        """`already_there` is how much the file held when it was found."""
        pending = bytearray()
        try:
            while True:
                with open(path, "rb") as f:  # noqa: ASYNC230 - a local file, and only its newest part is read
                    size = os.fstat(f.fileno()).st_size
                    if size < offset:
                        # Someone wrote it anew. What it holds now was there before; what comes next is news.
                        offset = size
                        already_there = min(already_there, size)
                        pending.clear()
                    f.seek(offset)
                    chunk = f.read(TAIL_READ_BYTES)
                offset += len(chunk)
                pending += chunk
                if b"\n" in chunk:
                    *lines, rest = bytes(pending).split(b"\n")
                    pending = bytearray(rest)
                    for line in lines:
                        if line.strip():
                            self._normalize_line(session, line)
                if session.catching_up and offset >= already_there:
                    session.caught_up()
                if len(chunk) == TAIL_READ_BYTES:
                    await asyncio.sleep(0)
                    continue
                quiet_for = time.time() - session.last_activity
                if quiet_for > self._stale_after_seconds:
                    # From here on it is looked at with the other old ones, from the start of a half-written line.
                    self._stale[path] = offset - len(pending)
                    return
                quiet = quiet_for > QUIET_AFTER_SECONDS
                await asyncio.sleep(self._tail_poll_interval * (QUIET_POLL_FACTOR if quiet else 1))
        except asyncio.CancelledError:
            raise
        except FileNotFoundError:
            # Its owner deleted it. Nothing went wrong, so nobody is notified.
            session.end("disconnected")
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("transcript tail for %s failed: %s", session.session_id, exc)
            session.emit("error", message=str(exc))

    def _normalize_line(self, session: "_ObserveSession", raw_line: bytes) -> None:
        session.last_activity = time.time()
        try:
            entry = json.loads(raw_line.decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            return

        try:
            if session.agent == "codex":
                self._normalize_codex_line(session, entry)
            else:
                self._normalize_claude_entry(session, entry)
        except Exception as exc:
            # The transcript belongs to another program and its format can change. A line in a shape this does not
            # know is left out; ending the watch over it would lose everything that comes after.
            if not session.skipped_a_line:
                session.skipped_a_line = True
                logger.warning("skipping a transcript line of %s: %s", session.session_id, type(exc).__name__)

    def _normalize_claude_entry(self, session: "_ObserveSession", entry: dict) -> None:
        # Every entry carries the folder, also one with no message in it.
        session.learn(entry.get("cwd"), name_in(entry))
        session.of_a_script = session.of_a_script or entry.get("entrypointInherited") is True

        entry_type = entry.get("type")
        entry_timestamp = entry.get("timestamp")
        content = entry.get("message", {}).get("content")
        if content is None:
            return

        if entry_type == "assistant":
            for block in content if isinstance(content, list) else []:
                if block.get("type") == "text":
                    session.open_turn()
                    session.emit("assistant_message", text=block["text"])
                elif block.get("type") == "tool_use":
                    session.open_turn()
                    if entry_timestamp:
                        session.tool_started_at[block["id"]] = entry_timestamp
                    session.emit("tool_call", tool_use_id=block["id"], tool=block["name"], input=shorten_tool_input(block.get("input")))
            # The transcript says when a turn is over: its last assistant entry carries stop_reason "end_turn".
            # Without this a watched session never reports the end of a turn, and the phone
            # reads it as working for ever. "max_tokens" is no end: Claude Code has Claude go on by itself.
            # When the API refused, Claude Code has given up on the turn.
            if entry.get("message", {}).get("stop_reason") == "end_turn" or entry.get("isApiErrorMessage") is True:
                self._turn_is_done(session)
        elif entry_type == "user" and entry.get("isMeta") is True:
            return  # Claude Code's own words to Claude
        elif entry_type == "user":
            if isinstance(content, str):
                self._user_text(session, content)
            elif isinstance(content, list):
                for block in content:
                    if block.get("type") == "tool_result":
                        tool_use_id = block.get("tool_use_id")
                        session.note_result(
                            tool_use_id, is_error=bool(block.get("is_error", False)), content=block.get("content")
                        )
                        duration_ms = self._duration_since(session, tool_use_id, entry_timestamp)
                        session.emit(
                            "tool_result",
                            tool_use_id=tool_use_id,
                            content=truncate_tool_result_content(block.get("content")),
                            is_error=bool(block.get("is_error", False)),
                            duration_ms=duration_ms,
                        )
                    elif block.get("type") == "text":
                        self._user_text(session, block["text"])

    def _user_text(self, session: "_ObserveSession", text: str) -> None:
        if text.startswith(_INTERRUPTED):
            self._turn_is_done(session, stopped=True)
        elif (words := persons_words(text)) is not None:
            session.open_turn()
            session.emit("user_message", text=words)

    @staticmethod
    def _turn_is_done(session: "_ObserveSession", error: Optional[str] = None, *, stopped: bool = False) -> None:
        """A turn finished or failed, or was `stopped` at the computer. The last is no alert to anybody, because whoever did
        it was there, and is told only to someone who has opened the session: they saw the turn begin."""
        if not session.turn_open:
            return
        session.close_turn()
        if stopped and not session.opened:
            return
        if error is not None:
            session.emit_end_of_turn("error", message=error)
        else:
            session.emit_end_of_turn("waiting_for_input", worth_an_alert=not stopped, source="transcript")

    def _normalize_codex_line(self, session: "_ObserveSession", entry: dict) -> None:
        """A line of a Codex transcript as events. The messages and the ends of turns were checked against files written
        by Codex 0.147, the tool calls were not; a line that does not fit is skipped."""
        entry_type = entry.get("type")

        if entry_type == "session_meta":
            session.learn((entry.get("payload") or {}).get("cwd"))
            return

        payload = entry.get("payload") or {}
        item_type = payload.get("type")
        if entry_type == "event_msg":
            self._normalize_codex_event(session, item_type, payload)
            return
        if entry_type != "response_item":
            return
        timestamp = entry.get("timestamp")

        if item_type == "message":
            role = payload.get("role")
            content = payload.get("content")
            if not isinstance(content, list):
                return
            text = "".join(
                block.get("text", "")
                for block in content
                if isinstance(block, dict) and block.get("type") in ("input_text", "output_text", "text")
            )
            if not text:
                return
            # What the user typed is taken from `event_msg`. A message with their role here can also be Codex's own: the
            # project's AGENTS.md, the environment, a note that the last turn was stopped.
            if role == "assistant":
                session.open_turn()
                session.emit("assistant_message", text=text)
        elif item_type == "function_call":
            session.open_turn()
            call_id = payload.get("call_id")
            if timestamp and call_id:
                session.tool_started_at[call_id] = timestamp
            session.emit(
                "tool_call",
                tool_use_id=call_id,
                tool=payload.get("name"),
                input=shorten_tool_input(payload.get("arguments")),
            )
        elif item_type == "function_call_output":
            call_id = payload.get("call_id")
            duration_ms = self._duration_since(session, call_id, timestamp)
            session.emit(
                "tool_result",
                tool_use_id=call_id,
                content=truncate_tool_result_content(payload.get("output")),
                # Whether a line says that a call failed is not known, so every call is shown as a success.
                is_error=False,
                duration_ms=duration_ms,
            )

    def _normalize_codex_event(self, session: "_ObserveSession", kind: Optional[str], payload: dict) -> None:
        if kind == "task_started":
            session.open_turn()
        elif kind == "user_message" and isinstance(payload.get("message"), str) and payload["message"]:
            session.learn(name=(BY_REQUEST, payload["message"][:PREVIEW_MAX_CHARS]))
            session.open_turn()
            session.emit("user_message", text=payload["message"])
        elif kind == "turn_aborted":
            self._turn_is_done(session, stopped=True)
        elif kind == "task_complete":
            error = payload.get("error")
            message = error.get("message") if isinstance(error, dict) else None
            self._turn_is_done(session, message if isinstance(message, str) else None)

    @staticmethod
    def _duration_since(session: "_ObserveSession", tool_use_id: Optional[str], result_timestamp: Optional[str]) -> Optional[float]:
        started = session.tool_started_at.pop(tool_use_id, None) if tool_use_id else None
        if started is None or not result_timestamp:
            return None
        try:
            start = parse_time(started)
            end = parse_time(result_timestamp)
        except ValueError:
            return None
        return max((end - start).total_seconds() * 1000, 0.0)

    # --- questions Claude puts to the person ---------------------------------

    async def _handle_question(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        """One question, from hook_bridge.py. The line that goes back is what Claude Code reads: an answer, or `{}`, which
        leaves the question at the computer."""
        task = asyncio.current_task()
        self._asking.add(task)
        answer = live_questions.NO_ANSWER
        try:
            question = live_questions.read(await reader.readline())
            if question is not None:
                answer = await self._ask_phone(question, reader, writer)
        except asyncio.CancelledError:
            # Without a line: the program that asks tries again.
            writer.close()
            return
        except Exception as exc:
            # Not its contents: a question holds commands and file text.
            logger.warning("a question from a chat on this computer was not handled: %s", type(exc).__name__)
        finally:
            self._asking.discard(task)
        with contextlib.suppress(OSError):
            writer.write(json.dumps(answer).encode("utf-8") + b"\n")
            await writer.drain()
        writer.close()

    async def _ask_phone(
        self, question: Question, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> dict[str, Any]:
        session = await self._session_asking(question)
        if session is None:
            return live_questions.NO_ANSWER
        if not question.waits:
            self._start_telling(question, session)
            return live_questions.NO_ANSWER
        # Claude Code ends the hook when it is declined at the computer. When it is allowed there, only its record and
        # the call's result say so.
        gone = asyncio.create_task(reader.read())
        there = asyncio.create_task(live_questions.until_answered_there(question))
        try:
            # One that is asked again after a restart had its call before.
            taken = set() if question.asked_before is not None else self._calls_asked_about
            call_id = await live_questions.call_of(question, taken)
            if call_id is not None:
                self._calls_asked_about.add(call_id)
            if question.tool == QUESTION_TOOL and not is_one_of_a_kind(call_id):
                self._start_telling(question, session)
                return live_questions.NO_ANSWER
            tell_in = self._tell_after_seconds - (question.asked_before or 0.0)
            while True:
                answer = await self._wait_for_either(question, session, call_id, {gone, there}, gone, writer, tell_in)
                if answer is not _CHANGED:
                    return answer
                question, tell_in = replace(question, card=None), 0.0
        finally:
            gone.cancel()
            there.cancel()

    async def _wait_for_either(
        self,
        question: Question,
        session: "_ObserveSession",
        call_id: Optional[str],
        settled_there: set[asyncio.Task],
        gone: asyncio.Task,
        writer: asyncio.StreamWriter,
        tell_in: float,
    ) -> dict[str, Any]:
        """The phone's answer in Claude's words, none when the question was settled at the computer, or `_CHANGED` when what
        the phone showed is no longer what is asked."""
        if not session.stands_now(question):
            return live_questions.NO_ANSWER

        look = functools.partial(
            shown_input, question.tool, question.tool_input, question.cwd or session.cwd, runs_in=session.other_folder(question)
        )
        shown = await asyncio.to_thread(look)
        aside = await asyncio.to_thread(beside, question.tool, shown, session.shown_cwd)
        if question.tool == PLAN_TOOL:
            # Claude is given back the plan that the person saw.
            question = replace(question, tool_input=shown)
        # A choice stands in the conversation as its call, and the phone answers it by the call's id. Everything else goes
        # by an id of ours, as nobody can say where a call's id has been before.
        request_id = call_id if question.tool == QUESTION_TOOL else live_questions.card_id(question, shown)
        answer = session.wait_for_answer(request_id, question, shown, call_id, look)
        settled = {answer, *settled_there}
        if question.card == request_id:
            # The phone has its card from before the restart. It keeps it, as this comes before the companion says what
            # still waits; a request that was closed once stays closed there.
            session.told.add(request_id)
        elif question.card is not None:
            session.close_card(question.card, "deny", CHANGED_MEANWHILE)
            tell_in = 0.0
        try:
            if request_id not in session.told:
                done, _ = await asyncio.wait(settled, timeout=max(tell_in, 0), return_when=asyncio.FIRST_COMPLETED)
                if not done:
                    session.tell_question(request_id, question, shown, aside)
                    # The program that asks keeps it for a companion that is started anew.
                    writer.write(json.dumps({"card": request_id}).encode("utf-8") + b"\n")
            await asyncio.wait(settled, return_when=asyncio.FIRST_COMPLETED)
            if not answer.done():
                session.answered_there(request_id, "deny" if gone.done() and question.client == "cli" else "allow")
            return answer.result()
        finally:
            session.forget_question(request_id)

    def _start_telling(self, question: Question, session: "_ObserveSession") -> None:
        task = asyncio.create_task(self._tell_only(replace(question, waits=False), session))
        self._told_only.add(task)
        task.add_done_callback(self._told_only.discard)

    async def _tell_only(self, question: Question, session: "_ObserveSession") -> None:
        """The phone hears that Claude waits for the person, when only the computer can take the answer."""
        await asyncio.sleep(self._tell_after_seconds)
        if not await asyncio.to_thread(live_questions.waits_there, question):
            return
        shown = await asyncio.to_thread(
            shown_input, question.tool, question.tool_input, question.cwd or session.cwd, runs_in=session.other_folder(question)
        )
        aside = await asyncio.to_thread(beside, question.tool, shown, session.shown_cwd)
        session.tell_question(question.id, question, shown, aside)
        try:
            await live_questions.until_nothing_waits_there(question)
            session.answered_there(question.id, "allow")
        finally:
            session.forget_question(question.id)

    async def _session_asking(self, question: Question) -> Optional["_ObserveSession"]:
        """The chat a question belongs to, or None when it is not for the phone: a chat of a client that was not chosen,
        or one that this companion runs, which asks the phone by itself."""
        if self._required_entrypoints and question.client not in self._required_entrypoints:
            return None
        if self.session_registry_path is not None:
            own = await asyncio.to_thread(session_registry.get_session, question.session_id, self.session_registry_path)
            if own is not None:
                return None
        session = self._get_or_create(question.session_id)
        # It can ask before its transcript was found.
        session.learn(question.cwd)
        session.announce()
        return session


# What is sent about a session nobody has opened on a phone yet. That it exists and what it waits for must always arrive
# (notifications depend on it); its content only from `mark_opened` on. What came before is in the history
# (companion/history.py).
_ALWAYS_FORWARD_TYPES = frozenset(
    {
        "session_started",
        "session_ended",
        "error",
        "permission_request",
        "waiting_for_input",
        "turn_over_alert",
        # Goes with permission_request: a phone that got the request must also learn that it is settled.
        "permission_resolved",
        # Answers to something the phone asked for ("Catch me up"). Gated on `opened` they would be dropped
        # whenever the phone asks before it has opened the session. The transient types (file, folder, diff and
        # branch answers) are the other answers of this kind.
        "session_digest",
    }
    | TRANSIENT_EVENT_TYPES
)


# What would be a notification in a session this companion runs. Here an alert is an event of its own ("turn_over_alert"),
# because whether anybody is at the computer is known only later, while the phone's list shows the end at once.
_NOTIFYING_TYPES = frozenset({"waiting_for_input", "error"})


# What the phone shows in place of the answer, which it does not get.
_ANSWERED_THERE = "Answered on the computer"
_STILL_THERE = "That was no answer to this, so it still waits on the computer."
# What `_wait_for_either` gives when the question has to be asked again with another card.
_CHANGED: dict[str, Any] = {"changed": True}
# A call that was denied has its result at once. One that was allowed has it when it is done.
_REFUSED_WITHIN_SECONDS = 3.0


@dataclass(frozen=True)
class _Waiting:
    """A question while it waits for the phone."""

    question: Question
    # What the card says of the call.
    shown: Any
    # Of the call it is about, when that was found.
    call_id: Optional[str]
    # In Claude's words: none when it was settled at the computer, or `_CHANGED`.
    answer: "asyncio.Future[dict[str, Any]]"
    # What the card would say now.
    look: Callable[[], Any]
    began: float = field(default_factory=time.monotonic)

    def age(self) -> float:
        return time.monotonic() - self.began + (self.question.asked_before or 0.0)

    def has_changed(self) -> bool:
        """A link can be put in place of a file while the question waits, by a command that needs no permission. A plan is a
        file, which the person can edit."""
        return self.look() != self.shown


@dataclass(frozen=True)
class _About:
    """What a transcript says of its session when it is found."""

    cwd: Optional[str]
    name: Optional[tuple[int, str]]

    @classmethod
    def read(cls, path: Path, agent: str) -> "_About":
        """Blocking."""
        return cls(_folder_in(path, agent), _name_in(path, agent))


class _ObserveSession:
    """The state of one watched session. Durations come from the transcript's own timestamps, not from a clock here."""

    def __init__(
        self,
        session_id: str,
        *,
        agent: Optional[str] = None,
        on_turn_over: Callable[["_ObserveSession", str], None] = lambda session, ended_as: None,
    ):
        self.session_id = session_id
        self._on_turn_over = on_turn_over
        self.alert_task: Optional[asyncio.Task] = None
        # Shown only to someone who sees every client's chats, and never an alert.
        self.of_a_script = False
        # "codex", or "claude"/None for Claude. Only "codex" is named in events (see _agent_tag).
        self.agent = agent
        self.sequencer = EventSequencer(session_id)
        self.events: asyncio.Queue[Event] = asyncio.Queue()
        self.waiting: dict[str, _Waiting] = {}
        # Those the phone has been told of.
        self.told: set[str] = set()
        # Calls the phone has denied without anybody knowing yet whether that came in time.
        self.denied_calls: dict[str, "asyncio.Future[Any]"] = {}
        self.tail_task: Optional[asyncio.Task] = None
        self.transcript: Optional[Path] = None  # not found yet for one that has only asked something
        # When this session's transcript last had a line, or when it was found: what the watch cap counts by.
        self.last_activity = time.time()
        self.tool_started_at: dict[str, str] = {}
        self.skipped_a_line = False  # said once per session, not for every such line
        self.cwd: Optional[str] = None
        # The folder the phone was told of. Claude can go to another one.
        self.shown_cwd: Optional[str] = None
        # What the phone calls the session until someone opens it there: what is said in it is not sent before that. With
        # how good a name it is (history.name_in).
        self.name: Optional[tuple[int, str]] = None
        self.opened = False
        # True from the first step of a turn until its end has been seen in the transcript.
        self.turn_open = False
        # True while what the file already held is read, which can be a whole earlier conversation (a forked session).
        # The turns in it ended long ago, and each end can be a notification, so only the last one is kept, and sent if no
        # other turn follows it there.
        self.catching_up = False
        self._last_end: Optional[tuple[str, bool, dict[str, Any]]] = None
        # Whether the folder was known, and the name, when the session was last announced.
        self._announced: Optional[tuple[bool, Optional[str]]] = None
        self._ended = False
        self.end_taken = False  # set by drain_session_events

    def emit(self, type_: str, **data: Any) -> Event:
        if type_ in _NOTIFYING_TYPES:
            data["silent"] = True
        event = self.sequencer.emit(type_, **data)
        if self.opened or type_ in _ALWAYS_FORWARD_TYPES:
            self.events.put_nowait(event)
        return event

    def emit_end_of_turn(self, type_: str, *, worth_an_alert: bool = True, **data: Any) -> None:
        if self.catching_up:
            self._last_end = (type_, worth_an_alert, data)
            return
        self.emit(type_, **data)
        if worth_an_alert:
            self._on_turn_over(self, type_)

    def caught_up(self) -> None:
        self.catching_up = False
        if self._last_end is not None:
            type_, worth_an_alert, data = self._last_end
            self._last_end = None
            self.emit_end_of_turn(type_, worth_an_alert=worth_an_alert, **data)

    def open_turn(self) -> None:
        self.turn_open = True
        self._last_end = None
        self.drop_alert()

    def drop_alert(self) -> None:
        """Whoever goes on with the chat has seen that Claude was done."""
        if self.alert_task is not None:
            self.alert_task.cancel()
            self.alert_task = None

    def close_turn(self) -> None:
        self.turn_open = False

    def mark_opened(self) -> None:
        self.opened = True

    def learn(self, cwd: Optional[str] = None, name: Optional[tuple[int, str]] = None) -> None:
        """Takes the folder and the name a line gives. The phone's list shows both, so the session is announced again when
        its folder was not known before or it is called something else now. That it has moved to another folder is no
        news there."""
        news = bool(cwd) and self.cwd is None
        self.cwd = cwd or self.cwd
        # Of the messages only the first names the session. A title can be changed.
        if name is not None and (self.name is None or (name[0] > BY_REQUEST and name[0] >= self.name[0])):
            news = news or name != self.name
            self.name = name
        if news:
            self.announce()

    def announce(self) -> None:
        """Tells the phone of the session, once for what is known of it: both its file and a question asked in it can make
        a session known."""
        title = self.name[1] if self.name is not None else None
        if self._announced == (self.cwd is not None, title):
            return
        self._announced = (self.cwd is not None, title)
        self.shown_cwd = self.cwd
        about = {"cwd": self.cwd, "title": title}
        self.emit(
            "session_started",
            mode="observe_only",
            # A companion that starts announces every session of the last hours. By the time of the announcement the phone
            # would list them all as in use just now, above the sessions that are.
            active_at=datetime.fromtimestamp(self.last_activity, tz=timezone.utc).isoformat(),
            **{name: value for name, value in about.items() if value is not None},
            **self._agent_tag(),
        )

    def _agent_tag(self) -> dict[str, str]:
        """The phone takes a session without an agent for a Claude one."""
        return {"agent": self.agent} if self.agent and self.agent != "claude" else {}

    def end(self, reason: str) -> None:
        if self._ended:
            return
        self._ended = True
        self.drop_alert()
        for request_id in list(self.waiting):
            self.answered_there(request_id, "deny")
        self.emit("session_ended", reason=reason)

    # -- questions --

    def stands_now(self, question: Question) -> bool:
        """Whether this question is the one on the screen. In a chat of a terminal there is one at a time, so of two the later
        one is, and the other was answered there. They come in any order after a restart."""
        if not question.in_a_terminals_chat:
            return True
        for request_id, waiting in list(self.waiting.items()):
            other = waiting.question
            if not other.in_a_terminals_chat or other.pid != question.pid or other.same_call_as(question):
                continue
            if (question.asked_before or 0.0) > waiting.age():
                return False
            self.answered_there(request_id, "allow")
        return True

    def other_folder(self, question: Question) -> Optional[str]:
        """Where a command would run, when that is not the folder the phone shows for the chat."""
        return question.cwd if question.cwd and question.cwd != self.shown_cwd else None

    def wait_for_answer(
        self, request_id: str, question: Question, shown: Any, call_id: Optional[str], look: Callable[[], Any]
    ) -> "asyncio.Future[dict[str, Any]]":
        if request_id in self.waiting:
            raise ValueError("this question waits already")
        self.waiting[request_id] = _Waiting(question, shown, call_id, asyncio.get_running_loop().create_future(), look)
        return self.waiting[request_id].answer

    def tell_question(self, request_id: str, question: Question, shown: Any, aside: dict[str, str]) -> None:
        self.told.add(request_id)
        self.emit(
            "permission_request",
            request_id=request_id,
            tool=question.tool,
            input=shown,
            rule_eligible=False,
            # The phone shows such a one without its buttons.
            **({} if question.waits else {"only_there": True}),
            **aside,
        )

    def note_result(self, call_id: Any, *, is_error: bool, content: Any = None) -> None:
        if call_id in self.denied_calls and not self.denied_calls[call_id].done():
            self.denied_calls[call_id].set_result(content if is_error else None)
        for request_id, waiting in list(self.waiting.items()):
            if call_id is not None and waiting.call_id == call_id:
                self.answered_there(request_id, "deny" if is_error else "allow")

    def resolve_permission(
        self, request_id: str, decision: str, message: str = "", answers: Optional[list[str]] = None
    ) -> None:
        """The phone's answer. Raises KeyError for a request that does not wait for one."""
        waiting = self._waiting_for_the_phone(request_id)
        answer = live_questions.answer_for_claude(waiting.question, decision, message, answers)
        if answer == live_questions.NO_ANSWER:
            self.answered_there(request_id, "deny", _STILL_THERE)
            return
        if decision == "allow" and waiting.has_changed():
            decision, message, answer = "deny", CHANGED_MEANWHILE, _CHANGED
        del self.waiting[request_id]
        waiting.answer.set_result(answer)
        self._settled(request_id, decision, message)

    def _waiting_for_the_phone(self, request_id: str) -> _Waiting:
        waiting = self.waiting.get(request_id)
        if waiting is None or request_id not in self.told:
            raise KeyError(f"no pending permission request: {request_id}")
        return waiting

    async def deny_and_see(self, request_id: str, message: str) -> bool:
        """For a program that does not say when a question was answered there. Whether the Deny came first shows in the
        call's result."""
        try:
            waiting = self._waiting_for_the_phone(request_id)
        except KeyError:
            return False
        del self.waiting[request_id]
        waiting.answer.set_result(live_questions.answer_for_claude(waiting.question, "deny", message))
        result = self.denied_calls[waiting.call_id] = asyncio.get_running_loop().create_future()
        try:
            said = str(await asyncio.wait_for(result, _REFUSED_WITHIN_SECONDS))
        except asyncio.TimeoutError:
            said = ""
        finally:
            self.denied_calls.pop(waiting.call_id, None)
        counted = (message or live_questions.DENIED) in said
        self.close_card(request_id, *(("deny", message) if counted else ("allow", _ANSWERED_THERE)))
        return counted

    def close_card(self, request_id: str, decision: str, message: str) -> None:
        """Of a request the phone has been told of, though this companion may not know it."""
        self.told.discard(request_id)
        self.emit("permission_resolved", request_id=request_id, decision=decision, message=message)

    def answered_there(self, request_id: str, decision: str, message: str = "") -> None:
        """It was settled at the computer. Whether that was a yes is not always known; the phone only has to know that it
        is over."""
        waiting = self.waiting.pop(request_id, None)
        if waiting is not None:
            waiting.answer.set_result(live_questions.NO_ANSWER)
            if decision == "allow" and waiting.question.tool == QUESTION_TOOL:
                message = _ANSWERED_THERE
        self._settled(request_id, decision, message)

    def forget_question(self, request_id: str) -> None:
        self.waiting.pop(request_id, None)
        self.told.discard(request_id)

    def _settled(self, request_id: str, decision: str, message: str) -> None:
        """Recorded for a phone that replays the session."""
        if request_id in self.told:
            self.close_card(request_id, decision, message)
