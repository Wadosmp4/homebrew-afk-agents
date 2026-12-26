"""The adapter for sessions started outside the app, in a terminal or an editor: found and followed, never controlled.

Two sources feed one stream per session:

  1. The JSONL transcripts the agents write: ~/.claude/projects/*/*.jsonl and, for Codex,
     ~/.codex/sessions/YYYY/MM/DD/rollout-*.jsonl. They hold the conversation, and the end of a turn when it ended
     normally.
  2. A Unix socket for Claude Code's hooks (hooks_installer.py), for what a transcript does not hold: permission
     requests, and the start and end of a session. Codex has none.

`send_message`, `interrupt` and the like return `UnsupportedOperation`, so that the phone gets a clear answer instead
of an error.

How Codex writes a transcript is documented nowhere. See _normalize_codex_line for what was checked.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import re
import sqlite3
import stat
import time
from collections.abc import AsyncIterator, Sequence
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Optional
from uuid import uuid4

from .. import auto_approve as approval_policy
from .. import permission_rules, private_files, session_registry
from ..history import is_machine_text, last_cwd, parse_time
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
_ENTRYPOINT_FIELD = re.compile(rb'"entrypoint"\s*:\s*"([^"\\]{1,100})"')
_ENTRYPOINT_FIELD_BYTES = 128


# How the `openai-codex` package, through which this companion runs its Codex sessions, names itself in their
# transcripts.
_OWN_CODEX_ORIGINATOR = "codex_python_sdk"
_CODEX_FIRST_LINE_BYTES = 1024 * 1024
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


# What Claude Code writes as a message of the user when they stop a turn in the terminal.
_INTERRUPTED = "[Request interrupted by user"


def _entrypoint_verdict(path: Path, required_entrypoints: frozenset[str]) -> str:
    """"match", "unknown" or "mismatch", by the first part of the file that names a client. "unknown" is a transcript
    that has not said which client wrote it yet (it starts with bookkeeping lines, or the first message is still being
    written): looked at again later, not turned away."""
    named: set[bytes] = set()
    before = b""
    try:
        with open(path, "rb") as f:
            for _ in range(_ENTRYPOINT_SCAN_BLOCKS):
                block = f.read(_ENTRYPOINT_SCAN_BYTES)
                named.update(_ENTRYPOINT_FIELD.findall(before + block))
                if named:
                    break
                if len(block) < _ENTRYPOINT_SCAN_BYTES:
                    return "unknown"
                before = block[-_ENTRYPOINT_FIELD_BYTES:]
    except OSError:
        return "mismatch"
    return "match" if any(entrypoint.encode() in named for entrypoint in required_entrypoints) else "mismatch"


# Hook events that mean Claude is not at work and waits for something.
_WAITING_HOOK_EVENTS = ("Stop", "Notification")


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
        auto_approve: bool = False,
        codex_sessions_dir: Optional[str] = None,
        permission_rules_path: Optional[str] = None,
        stale_check_interval: float = DEFAULT_STALE_CHECK_INTERVAL,
        session_registry_path: Optional[str] = None,
    ):
        self.projects_dir = Path(projects_dir or DEFAULT_PROJECTS_DIR)
        # Where "always allow in this project" rules are kept; None turns rule matching off.
        self.permission_rules_path = permission_rules_path
        # Which sessions this companion has run itself. Those are never watched; None knows of none.
        self.session_registry_path = session_registry_path
        self.codex_sessions_dir = Path(codex_sessions_dir or DEFAULT_CODEX_SESSIONS_DIR)
        self.socket_path = socket_path or DEFAULT_SOCKET_PATH
        self._watch_poll_interval = watch_poll_interval
        self._tail_poll_interval = tail_poll_interval
        self._max_watched_sessions = max_watched_sessions
        self._stale_after_seconds = stale_after_seconds
        self._required_entrypoints = required_entrypoints or frozenset()
        # The default each newly discovered session copies (see _ObserveSession). Global rather than chosen per
        # session at start, because an observed session is started in a terminal, not by the phone.
        self._auto_approve = auto_approve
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
        self._watch_task: Optional[asyncio.Task] = None
        # False during the first pass of the watch loop. A file found then may hold months of history, which is skipped;
        # one that appears later is new and is read from its start.
        self._initial_scan_done = False

    def discover_sessions(self) -> list[str]:
        return list(self._sessions)

    def forget(self, session_id: str) -> None:
        """Stops watching a session another adapter runs. Its transcript stays known, so it is not found again."""
        session = self._sessions.pop(session_id, None)
        if session is not None and session.tail_task is not None:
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

    def get_auto_approve(self) -> bool:
        return self._auto_approve

    def set_auto_approve(self, value: bool) -> None:
        self._auto_approve = value

    async def start(self) -> None:
        self.projects_dir.mkdir(parents=True, exist_ok=True)
        self.codex_sessions_dir.mkdir(parents=True, exist_ok=True)
        private_files.make_folder(os.path.dirname(self.socket_path))
        if os.path.exists(self.socket_path):
            os.remove(self.socket_path)  # stale socket from a prior crashed run

        self._server = await asyncio.start_unix_server(self._handle_hook_connection, path=self.socket_path)
        os.chmod(self.socket_path, stat.S_IRUSR | stat.S_IWUSR)  # 0600 - local privilege surface (Risk)
        self._watch_task = asyncio.create_task(self._watch_projects_dir())

    async def stop(self) -> None:
        await cancel_and_wait(self._watch_task)
        # A hook script still waiting for an answer would hang when the socket goes away.
        for session in self._sessions.values():
            for request_id in list(session.pending):
                session.resolve_permission(request_id, "deny", "Companion shutting down before this was answered")
        tail_tasks = [session.tail_task for session in self._sessions.values() if session.tail_task is not None]
        for task in tail_tasks:
            task.cancel()
        if tail_tasks:
            await asyncio.gather(*tail_tasks, return_exceptions=True)
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
        if os.path.exists(self.socket_path):
            os.remove(self.socket_path)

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

    def set_session_auto_approve(self, session_id: str, auto_approve: Optional[bool] = None) -> bool:
        """Turns auto-approval on or off for this one session, whatever the default for new ones is. None leaves it as
        it is. False for an unknown session."""
        session = self._sessions.get(session_id)
        if session is None:
            return False
        if auto_approve is not None:
            session.auto_approve = auto_approve
        session.emit("session_auto_approve", auto_approve=session.auto_approve)
        return True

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
        self, session_id: str, request_id: str, decision: str, *, message: str = ""
    ) -> None:
        session = self._get(session_id)
        session.resolve_permission(request_id, decision, message)

    def pending_request(self, session_id: str, request_id: str) -> Optional[tuple[Any, Any, Optional[str]]]:
        """(tool, input, cwd) of a request this session still waits on, or None."""
        session = self._sessions.get(session_id)
        if session is None or request_id not in session.pending:
            return None
        return session.pending_details.get(request_id, (None, None, session.cwd))

    def pending_request_ids(self) -> list[str]:
        return [rid for session in list(self._sessions.values()) for rid in session.pending]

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
            # `agent` is only known when a transcript was found. The hooks are Claude Code's, so None means Claude.
            session = _ObserveSession(
                session_id,
                auto_approve=self._auto_approve,
                agent=agent,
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
                    # What is read from its start names the folder by itself.
                    cwd = await asyncio.to_thread(_folder_in, path, agent) if existed or resume_at is not None else None
                    self._start_watching_transcript(
                        path, agent, skip_existing_content=existed, resume_at=resume_at, cwd=cwd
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
        if agent == "claude" and self.session_registry_path is not None:
            # Watched, it would show on the phone as a session of another app, which takes no messages, and a message
            # from the phone is what brings it back after a restart.
            try:
                if session_registry.get_session(path.stem, self.session_registry_path) is not None:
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
        return None

    def _start_watching_transcript(
        self,
        path: Path,
        agent: str = "claude",
        *,
        skip_existing_content: bool,
        resume_at: Optional[int] = None,
        cwd: Optional[str] = None,
    ) -> None:
        session = self._get_or_create(path.stem, agent=agent)
        if session.cwd is None:
            session.cwd = cwd
        session.start()
        size = 0
        with contextlib.suppress(OSError):
            info = path.stat()
            size, session.last_activity = info.st_size, info.st_mtime
        if resume_at is not None:
            offset = resume_at
        else:
            # Whatever a file held before the companion started is history, not something that happens now.
            offset = size if skip_existing_content else 0
        session.catching_up = offset < size
        session.tail_task = asyncio.create_task(self._tail_file(path, session, offset, already_there=size))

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
        entry_cwd = entry.get("cwd")
        if entry_cwd:
            session.cwd = entry_cwd
            session.note_cwd_known()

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
            # Without this, a session watched without the Stop hook never reports the end of a turn, and the phone
            # reads it as working for ever. "max_tokens" is no end: Claude Code has Claude go on by itself.
            if entry.get("message", {}).get("stop_reason") == "end_turn" and session.turn_open:
                session.close_turn()
                session.emit_end_of_turn("waiting_for_input", source="transcript")
            elif entry.get("isApiErrorMessage") is True:
                # The API refused, and Claude Code has given up on the turn.
                self._turn_ended_otherwise(session)
        elif entry_type == "user" and entry.get("isMeta") is True:
            return  # Claude Code's own words to Claude
        elif entry_type == "user":
            if isinstance(content, str):
                self._user_text(session, content)
            elif isinstance(content, list):
                for block in content:
                    if block.get("type") == "tool_result":
                        tool_use_id = block.get("tool_use_id")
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
            self._turn_ended_otherwise(session)
        elif not is_machine_text(text):
            session.open_turn()
            session.emit("user_message", text=text)

    @staticmethod
    def _turn_ended_otherwise(session: "_ObserveSession", error: Optional[str] = None) -> None:
        """A turn was stopped at the computer or failed. Told only to someone who has opened the session: they saw the
        turn begin. For everybody else it would be a notification about something that happened in front of its user."""
        if not session.turn_open:
            return
        session.close_turn()
        if not session.opened:
            return
        if error is not None:
            session.emit_end_of_turn("error", message=error)
        else:
            session.emit_end_of_turn("waiting_for_input", source="transcript")

    def _normalize_codex_line(self, session: "_ObserveSession", entry: dict) -> None:
        """A line of a Codex transcript as events. The messages and the ends of turns were checked against files written
        by Codex 0.147, the tool calls were not; a line that does not fit is skipped."""
        entry_type = entry.get("type")

        if entry_type == "session_meta":
            cwd = (entry.get("payload") or {}).get("cwd")
            if cwd:
                session.cwd = cwd
                session.note_cwd_known()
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
            session.open_turn()
            session.emit("user_message", text=payload["message"])
        elif kind == "turn_aborted":
            self._turn_ended_otherwise(session)
        elif kind == "task_complete":
            error = payload.get("error")
            message = error.get("message") if isinstance(error, dict) else None
            self._turn_ended_otherwise(session, message if isinstance(message, str) else None)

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

    # --- hooks Unix socket ---------------------------------------------------

    async def _handle_hook_connection(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        response: dict[str, Any] = {}
        try:
            raw = await reader.readuntil(b"\n")
        except asyncio.IncompleteReadError as exc:
            raw = exc.partial
        except asyncio.LimitOverrunError:
            raw = b""

        try:
            payload = json.loads(raw.decode("utf-8")) if raw.strip() else {}
        except (json.JSONDecodeError, UnicodeDecodeError):
            payload = {}

        try:
            response = await self._dispatch_hook(payload)
        except Exception:
            # The hook script still gets an answer below, one that decides nothing, so Claude Code asks in the terminal.
            # Not its contents: a payload holds commands and file text.
            logger.exception("a hook call was not handled (%s)", payload.get("_hook_event") if isinstance(payload, dict) else None)
        finally:
            writer.write(json.dumps(response).encode("utf-8") + b"\n")
            with contextlib.suppress(Exception):
                await writer.drain()
            writer.close()

    async def _dispatch_hook(self, payload: dict[str, Any]) -> dict[str, Any]:
        event_name = payload.get("_hook_event")
        session_id = payload.get("session_id") or payload.get("sessionId")
        if not session_id:
            return {}

        if event_name == "SessionStart":
            session = self._get_or_create(session_id)
            session.start()
            return {}

        # Anything else must be about a session already known here.
        session = self._sessions.get(session_id)
        if session is None:
            return {}

        if event_name == "SessionEnd":
            session.end("hook")
            return {}
        if event_name in _WAITING_HOOK_EVENTS:
            # A Stop for a turn the transcript has already announced is the same turn ending.
            if event_name == "Stop" and session.announced_from_transcript:
                session.announced_from_transcript = False
                return {}
            session.turn_open = False
            session.emit("waiting_for_input", source=event_name, message=payload.get("message"))
            return {}
        if event_name == "PermissionRequest":
            request_id = payload.get("tool_use_id") or str(uuid4())
            tool_name = payload.get("tool_name")
            tool_input = payload.get("tool_input")
            cwd = session.cwd or (payload.get("cwd") if isinstance(payload.get("cwd"), str) else None)
            structured = approval_policy.is_structured_question(tool_input)
            # The never-allow check runs whatever the session's auto-approve setting: rule eligibility includes it,
            # and the policy below consults it too.
            denylisted = approval_policy.is_denylisted(tool_name, tool_input, session.cwd)
            eligible = permission_rules.is_rule_eligible(tool_name, tool_input, cwd)
            if eligible and self.permission_rules_path is not None:
                if await asyncio.to_thread(
                    permission_rules.matches, tool_name, tool_input, cwd, self.permission_rules_path
                ):
                    session.emit(
                        "permission_request",
                        request_id=request_id,
                        tool=tool_name,
                        input=tool_input,
                        auto_approved=True,
                        judged_by="rule",
                        rule_eligible=True,
                    )
                    return {"permissionDecision": "allow", "permissionDecisionReason": ""}

            # The denylist wins over the session's auto-approve, and a call the policy approves is still shown. A
            # question for the user is never answered here: "allow" would send it back without the chosen answer.
            if not structured and session.auto_approve:
                if not denylisted and approval_policy.is_auto_approvable(tool_name, tool_input, cwd=session.cwd):
                    session.emit(
                        "permission_request",
                        request_id=request_id,
                        tool=tool_name,
                        input=tool_input,
                        auto_approved=True,
                        judged_by="policy",
                    )
                    return {"permissionDecision": "allow", "permissionDecisionReason": ""}

            future: asyncio.Future = asyncio.get_event_loop().create_future()
            session.pending[request_id] = future
            session.pending_details[request_id] = (tool_name, tool_input, cwd)
            session.emit(
                "permission_request",
                request_id=request_id,
                tool=tool_name,
                input=tool_input,
                rule_eligible=eligible,
            )
            decision, message = await future
            return {"permissionDecision": decision, "permissionDecisionReason": message}

        return {}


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
        # Goes with permission_request: a phone that got the request must also learn that it is settled.
        "permission_resolved",
        # Answers to something the phone asked for ("Catch me up"). Gated on `opened` they would be dropped
        # whenever the phone asks before it has opened the session. The transient types (file, folder, diff and
        # branch answers) are the other answers of this kind.
        "session_digest",
    }
    | TRANSIENT_EVENT_TYPES
)


class _ObserveSession:
    """The state of one watched session. Durations come from the transcript's own timestamps, not from a clock here."""

    def __init__(
        self,
        session_id: str,
        *,
        auto_approve: bool = False,
        agent: Optional[str] = None,
    ):
        self.session_id = session_id
        # "codex", or "claude"/None for Claude. Only "codex" is named in events (see _agent_tag).
        self.agent = agent
        self.sequencer = EventSequencer(session_id)
        self.events: asyncio.Queue[Event] = asyncio.Queue()
        self.pending: dict[str, asyncio.Future] = {}
        self.pending_details: dict[str, tuple[Any, Any, Optional[str]]] = {}
        self.tail_task: Optional[asyncio.Task] = None
        # When this session's transcript last had a line, or when it was found: what the watch cap counts by.
        self.last_activity = time.time()
        self.tool_started_at: dict[str, str] = {}
        self.skipped_a_line = False  # said once per session, not for every such line
        self.cwd: Optional[str] = None
        self.opened = False
        # True from the first step of a turn until its end has been seen in the transcript. `announced_from_transcript`
        # then says the Stop hook for that same turn, when one arrives, must not announce it a second time.
        self.turn_open = False
        self.announced_from_transcript = False
        # True while what the file already held is read, which can be a whole earlier conversation (a forked session).
        # The turns in it ended long ago, and each end is a notification, so only the last one is kept, and sent if no
        # other turn follows it there.
        self.catching_up = False
        self._last_end: Optional[tuple[str, dict[str, Any]]] = None
        self._cwd_announced = False
        self._started = False
        self._ended = False
        self.end_taken = False  # set by drain_session_events
        # A copy of the default at the time it was found, so changing the default does not change a running session.
        self.auto_approve = auto_approve

    def emit(self, type_: str, **data: Any) -> Event:
        event = self.sequencer.emit(type_, **data)
        if self.opened or type_ in _ALWAYS_FORWARD_TYPES:
            self.events.put_nowait(event)
        return event

    def emit_end_of_turn(self, type_: str, **data: Any) -> None:
        if self.catching_up:
            self._last_end = (type_, data)
        else:
            self.emit(type_, **data)

    def caught_up(self) -> None:
        self.catching_up = False
        if self._last_end is not None:
            type_, data = self._last_end
            self._last_end = None
            self.emit(type_, **data)

    def open_turn(self) -> None:
        self.turn_open = True
        self.announced_from_transcript = False
        self._last_end = None

    def close_turn(self) -> None:
        self.turn_open = False
        self.announced_from_transcript = True

    def mark_opened(self) -> None:
        self.opened = True

    def note_cwd_known(self) -> None:
        """Announces the session with its folder, so that the list can show the project's name. For a new one that is a
        second time: its folder is not known yet when the file is found."""
        if self._cwd_announced or self.cwd is None:
            return
        self._cwd_announced = True
        self.emit(
            "session_started",
            mode="observe_only",
            cwd=self.cwd,
            auto_approve=self.auto_approve,
            **self._agent_tag(),
        )

    def start(self) -> None:
        """Announces the session, once: both the file and the SessionStart hook can make it known."""
        if self._started:
            return
        self._started = True
        if self.cwd is not None:
            self.note_cwd_known()
            return
        self.emit(
            "session_started",
            mode="observe_only",
            auto_approve=self.auto_approve,
            **self._agent_tag(),
        )

    def _agent_tag(self) -> dict[str, str]:
        """The phone takes a session without an agent for a Claude one."""
        return {"agent": self.agent} if self.agent and self.agent != "claude" else {}

    def end(self, reason: str) -> None:
        if self._ended:
            return
        self._ended = True
        # A hook script still waiting for an answer would hang for ever.
        for request_id in list(self.pending):
            self.resolve_permission(request_id, "deny", "Session ended before this was answered")
        self.emit("session_ended", reason=reason)

    def resolve_permission(self, request_id: str, decision: str, message: str = "") -> None:
        future = self.pending.pop(request_id, None)
        self.pending_details.pop(request_id, None)
        if future is None:
            raise KeyError(f"no pending permission request: {request_id}")
        future.set_result((decision, message))
        # Recorded for a phone that replays the session.
        self.emit("permission_resolved", request_id=request_id, decision=decision, message=message)
