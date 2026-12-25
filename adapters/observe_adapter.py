"""Observe-only adapter (U4): discovers and exposes Claude Code sessions
started manually in a terminal, read-only, with permission-response
support via hooks (R5, R6, KTD2).

Two independent data sources feed the same per-session event stream:

  1. JSONL transcript tailing (~/.claude/projects/*/*.jsonl) - the source
     of truth for conversation content: assistant messages, tool calls,
     tool results, and the human's own typed messages.
  2. The hooks Unix socket (hooks_installer.py installs the hook commands
     that reach it) - the source of truth for session lifecycle
     (SessionStart/SessionEnd), turn-boundary notifications (Stop/
     Notification), and permission requests, since none of those are
     represented as JSONL lines.

`send_message` and `interrupt` are unsupported here per R5 - they return an
`UnsupportedOperation` result rather than raising, so a phone tapping Stop
on an observed session gets a clear "can't do that" instead of a generic
error.

Codex agent integration plan, U6 (R12/KTD5): a Codex CLI session started
outside the app writes its own transcript to
~/.codex/sessions/YYYY/MM/DD/rollout-<timestamp>-<uuid>.jsonl - one file
per session, no hooks socket equivalent (Codex has no hooks mechanism this
app integrates with). `_watch_projects_dir` polls *this* directory tree
too, alongside ~/.claude/projects, tagging anything it finds agent="codex"
(mirroring the live CodexAdapter's own session_started tagging - see
codex_adapter.py - for consistency with the mobile agent badge). No Codex
CLI install/transcript was available on the dev machine this was built on,
so the per-line schema below is a best-effort mapping, not hands-on
verified - see _normalize_codex_line's own docstring.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import re
import stat
import time
from collections.abc import AsyncIterator, Sequence
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Optional
from uuid import uuid4

from .. import auto_approve as approval_policy
from .. import permission_rules
from ..history import parse_time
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
# A second watched root, run alongside DEFAULT_PROJECTS_DIR above, not
# replacing it - see the module docstring.
DEFAULT_CODEX_SESSIONS_DIR = os.path.expanduser("~/.codex/sessions")
DEFAULT_SOCKET_PATH = os.path.expanduser("~/.config/afk-agents/hooks.sock")
DEFAULT_WATCH_POLL_INTERVAL = 1.0
DEFAULT_TAIL_POLL_INTERVAL = 0.5
# A transcript nobody has written to for a while is looked at this many times less often.
QUIET_AFTER_SECONDS = 10 * 60
QUIET_POLL_FACTOR = 4
# How much of a transcript is read before other work gets a turn: a large file can appear whole (a forked session).
TAIL_READ_BYTES = 1024 * 1024
# How often transcripts too old to watch are looked at for new activity.
DEFAULT_STALE_CHECK_INTERVAL = 10.0
# Safeguards for pointing this at the real ~/.claude/projects, which can
# hold months of history across every project ever touched - without
# these, watching it reproduces the CPU-storm incident (tailing dozens of
# transcripts, some 70+MB, from byte 0, all at once). Neither limit
# applies to test fixtures (freshly-created files are never stale, and
# tests watch far fewer than the cap).
DEFAULT_MAX_WATCHED_SESSIONS = 20
DEFAULT_STALE_AFTER_SECONDS = 6 * 3600  # only watch transcripts touched recently

# ~/.claude/projects is shared machine-wide across every Claude Code
# client (Desktop app, VS Code extension, plain terminal CLI, a custom
# Agent SDK script) and every project ever opened in any of them -
# pointing the watcher at it means an unrelated repo worked on from, say,
# the VS Code extension shows up in the phone's Sessions list too. Each
# transcript line records which client wrote it (`entrypoint`), so
# `required_entrypoints` scopes discovery to a chosen subset - a session
# qualifies once at least one of its lines matches one of them (see
# _matches_required_entrypoints). None/empty (the class default) means no
# filtering, matching every existing caller/test that doesn't care about
# this. The actual choice is user-configurable at runtime (R: "give an
# ability to choose what clients to use") via set_required_entrypoints -
# companion/daemon.py persists it in CompanionConfig and applies it on
# both startup and a phone-sent set_observe_entrypoints action.
KNOWN_ENTRYPOINTS = ("claude-desktop", "claude-vscode", "sdk-py", "sdk-ts")
_ENTRYPOINT_SCAN_BYTES = 65536


def _entrypoint_verdict(path: Path, required_entrypoints: frozenset[str]) -> str:
    """"match", "unknown" or "mismatch" from ONE read of the file's head. "unknown" is a short transcript that has not
    said which client wrote it yet (it starts with bookkeeping lines, or was just created; the first real message
    carries `entrypoint`): looked at again later, not turned away for good. Reading once matters: a second read could
    see a message appended since the first and call a file of the right client a mismatch."""
    try:
        with open(path, "rb") as f:
            chunk = f.read(_ENTRYPOINT_SCAN_BYTES)
    except OSError:
        return "mismatch"
    if any(
        re.search(rb'"entrypoint"\s*:\s*"' + re.escape(entrypoint.encode()) + rb'"', chunk) is not None
        for entrypoint in required_entrypoints
    ):
        return "match"
    if len(chunk) < _ENTRYPOINT_SCAN_BYTES and b'"entrypoint"' not in chunk:
        return "unknown"
    return "mismatch"


# Hook events that map directly onto a lifecycle/waiting event, per this
# unit's judgment call on KTD2's hook set (see module docstring): there's
# no dedicated "notification" event type in R6's model, so Stop/Notification
# both surface as `waiting_for_input` - the closest fit for "Claude isn't
# actively doing anything and is waiting on something".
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
    ):
        self.projects_dir = Path(projects_dir or DEFAULT_PROJECTS_DIR)
        # Where "always allow in this project" rules are kept; None turns rule matching off.
        self.permission_rules_path = permission_rules_path
        # U6: same fixture-directory-injection convention as projects_dir
        # above (tests override this to a tmp_path tree rather than
        # touching the real ~/.codex/sessions).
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
        # Transcripts waiting for a free place, each with whether it already existed when the daemon started (so its
        # old content is skipped, not replayed as new, when it is finally watched).
        self._turned_away_for_cap: dict[Path, bool] = {}
        # Transcripts too old to watch, each with its size when that was decided. Someone may go on with yesterday's
        # session, and what they then write starts there.
        self._stale: dict[Path, int] = {}
        self._resume_at: dict[Path, int] = {}
        self._stale_check_interval = stale_check_interval
        self._next_stale_check = 0.0
        self._server: Optional[asyncio.AbstractServer] = None
        self._watch_task: Optional[asyncio.Task] = None
        # True only for the very first watch-loop pass: a file discovered
        # then already existed before we started watching (possibly months
        # of real history), vs. one that appears later, which is by
        # definition new activity that just started - see
        # _start_watching_transcript's skip_existing_content param.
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
        """Changes take effect only for transcripts discovered from now on
        - a session already being watched keeps streaming (KD7-style: don't
        yank a session out from under the phone mid-conversation just
        because a setting changed), and a transcript already rejected by
        the old filter stays rejected until next restart, same trade-off
        `_known_transcripts` already makes for the staleness/cap filters."""
        self._required_entrypoints = entrypoints

    def get_auto_approve(self) -> bool:
        return self._auto_approve

    def set_auto_approve(self, value: bool) -> None:
        self._auto_approve = value

    async def start(self) -> None:
        self.projects_dir.mkdir(parents=True, exist_ok=True)
        self.codex_sessions_dir.mkdir(parents=True, exist_ok=True)
        os.makedirs(os.path.dirname(self.socket_path) or ".", exist_ok=True)
        if os.path.exists(self.socket_path):
            os.remove(self.socket_path)  # stale socket from a prior crashed run

        self._server = await asyncio.start_unix_server(self._handle_hook_connection, path=self.socket_path)
        os.chmod(self.socket_path, stat.S_IRUSR | stat.S_IWUSR)  # 0600 - local privilege surface (Risk)
        self._watch_task = asyncio.create_task(self._watch_projects_dir())

    async def stop(self) -> None:
        # cancel() alone only *schedules* cancellation - without awaiting
        # each task afterward, a still-pending one (a coroutine suspended
        # on a queue/socket read) can outlive this daemon shutdown, leaked
        # and later destroyed by the interpreter with no one left to await
        # it (asyncio's own "Task was destroyed but it is pending!"
        # warning, and - if it was itself waiting on a selector-registered
        # fd - a "RuntimeError: Event loop is closed" from that coroutine's
        # own cleanup running after the loop that owned it already closed).
        await cancel_and_wait(self._watch_task)
        # Code-review fix (P2): mirrors _ObserveSession.end()'s own
        # deny-pending-before-teardown above (see its docstring) - a
        # session that hasn't ended yet can still have a PermissionRequest
        # hook call blocked on `await future` (_dispatch_hook) at the
        # moment this whole adapter is shutting down; closing the socket
        # out from under it would otherwise leave that hook script
        # suspended forever with no answer ever coming back.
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

    # --- unsupported remote-control operations (R5) ------------------------
    #
    # Returning `UnsupportedOperation` rather than raising, or emitting a
    # normal `error` event, is deliberate: `error` terminates this
    # session's `subscribe()` stream (see below), which is correct for a
    # fatal SDK/subprocess crash but wrong for "you tapped Stop on a
    # session you can't control" - that shouldn't kill the feed. U7's
    # mobile client instead disables the input bar proactively using
    # `session_started`'s `mode` field (R5's test scenario), so this
    # path is never actually reached from the app; it stays defensive for
    # any other action-sending client.

    def open_session(self, session_id: str) -> None:
        """R: 'do not connect automatically ... just show that it exists' -
        the phone calls this (daemon.py's open_session action) when the
        user actually taps into a discovered session; only then does its
        content start forwarding (see _ObserveSession.emit). Silently a
        no-op for an unknown session_id - a phone request racing ahead of
        this adapter's own discovery isn't an error to surface."""
        # Remembered even when the session is not known yet: a phone that asks for it before discovery (or just after
        # a restart) must still see its content once the session turns up.
        self._opened_session_ids.add(session_id)
        session = self._sessions.get(session_id)
        if session is not None:
            session.mark_opened()

    def set_session_auto_approve(self, session_id: str, auto_approve: Optional[bool] = None) -> bool:
        """Override this one session's own (already-snapshotted, see
        _get_or_create) auto_approve directly - lets the phone
        turn auto-approval off (or on) for a session already in progress,
        independent of the global default and of any other session.
        `None` leaves it untouched, same
        convention as daemon.py's set_auto_approve_settings. Returns False
        (no-op) for an unknown session_id, matching open_session's own
        "a phone request racing ahead of discovery isn't an error"
        posture."""
        session = self._sessions.get(session_id)
        if session is None:
            return False
        if auto_approve is not None:
            session.auto_approve = auto_approve
        session.emit("session_auto_approve", auto_approve=session.auto_approve)
        return True

    async def send_message(self, session_id: str, text: str, attachments: Sequence[Any] = ()) -> UnsupportedOperation:
        return UnsupportedOperation(operation="send_message", reason="not supported for observed sessions")

    async def interrupt(self, session_id: str) -> UnsupportedOperation:
        return UnsupportedOperation(operation="interrupt", reason="not supported for observed sessions")

    async def compact(self, session_id: str) -> UnsupportedOperation:
        """An observed session isn't driven by our own ClaudeSDKClient -
        there's no client here to send `/compact` through, and no
        context_usage was ever emitted for it to react to in the first
        place (see events.py's registration comment)."""
        return UnsupportedOperation(operation="compact", reason="not supported for observed sessions")

    async def disconnect(self, session_id: str) -> UnsupportedOperation:
        """U5: ending a session (as opposed to interrupt()'s turn-only
        Cancel) isn't this phone's call to make for a session it's only
        observing - server-side backstop mirroring send_message/interrupt/
        compact above, alongside the mobile-side End Session gate."""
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
        """See drain_session_events's own docstring - drains anything
        already queued behind a terminal "session_ended"/"error" event
        before actually stopping, rather than orphaning it."""
        session = self._get(session_id)
        async for event in drain_session_events(session):
            yield event

    def get_cwd(self, session_id: str) -> Optional[str]:
        """U10 (R16): captured from the JSONL transcript entries' own
        `cwd` field (see _normalize_line) - None until at least one
        transcript line with a `cwd` has been seen for this session."""
        session = self._sessions.get(session_id)
        return session.cwd if session is not None else None

    def is_active(self, session_id: str) -> Optional[bool]:
        """For the Sessions screen's list_active_sessions snapshot
        (daemon.py) - None for an unknown session_id, distinct from False
        (a real, already-ended one) so the caller can tell "never existed"
        from "existed and ended" if it ever needs to."""
        session = self._sessions.get(session_id)
        return None if session is None else not session._ended

    def emit_custom(self, session_id: str, type_: str, **data: Any) -> None:
        """U10: see SDKAdapter.emit_custom's docstring - same purpose,
        same "lets the daemon inject a computed result into this
        session's own stream" contract, for observe-only sessions."""
        self._get(session_id).emit(type_, **data)

    def _get(self, session_id: str) -> "_ObserveSession":
        try:
            return self._sessions[session_id]
        except KeyError:
            raise KeyError(f"unknown observed session: {session_id}") from None

    def _get_or_create(self, session_id: str, agent: Optional[str] = None) -> "_ObserveSession":
        session = self._sessions.get(session_id)
        if session is None:
            # Snapshot, not a live reference - see _ObserveSession's own
            # comment on these two attributes for why.
            #
            # U6: `agent` is only ever passed by the transcript-discovery
            # path (_start_watching_transcript) - the hooks path
            # (_dispatch_hook's SessionStart) never passes it, since Codex
            # has no hooks integration; a session already created via
            # hooks is therefore always agent=None (Claude), consistent
            # with how it already behaved before this unit.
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
        """Code-review fix: how many already-watched sessions count against
        `agent`'s own per-agent budget (see _watch_projects_dir's cap
        check) - "codex" counts only real Codex sessions; any other value
        counts everything else (a hooks-created session's `agent` is
        always None per _get_or_create's own comment, and must still count
        toward Claude's budget, not escape capping entirely).

        Code-review fix: only sessions still open count against the
        budget - an already-`_ended` `_ObserveSession` is never evicted
        from `_sessions` (is_active/get_cwd/etc. still need to answer
        "existed and ended" for it), but without this exclusion here that
        meant max_watched_sessions became a *lifetime* cap per agent
        (every session ever created, ended or not) instead of the
        concurrent-session cap it's meant to be: once enough terminal
        sessions had ever finished for an agent, every subsequent real
        session for that agent was silently skipped forever."""
        is_codex = agent == "codex"
        # A session whose transcript has been quiet for as long as a transcript may be stale before it is not watched at
        # all no longer holds a place: without this, sessions left open in a terminal for a day filled the budget and
        # every newer session was skipped. Its tail keeps running, so it streams again if it wakes up.
        now = time.time()
        return sum(
            1
            for s in self._sessions.values()
            if not s._ended
            and (s.agent == "codex") == is_codex
            and now - s.last_activity <= self._stale_after_seconds
        )

    def get_agent(self, session_id: str) -> Optional[str]:
        """Code-review fix: exposes a session's real agent to callers
        outside this module (companion/daemon.py's list_active_sessions
        snapshot) the same way get_cwd/is_active already do - without
        this, an observed Codex session had no way to report itself as
        anything but the hardcoded "claude_code" default.

        Normalizes this module's own internal "claude" tag (see
        _list_candidate_transcripts) to the external wire value
        "claude_code" - that split was harmless while session.agent never
        left this module (_agent_tag only rides non-default/"codex"
        values onto the wire), but this accessor is a new boundary where
        it would otherwise leak through for the first time."""
        session = self._sessions.get(session_id)
        if session is None:
            return None
        return "claude_code" if session.agent in (None, "claude") else session.agent

    # --- JSONL transcript discovery + tailing -------------------------------

    async def _watch_projects_dir(self) -> None:
        while True:
            try:
                is_initial_scan = not self._initial_scan_done
                # Real usage points this at ~/.claude/projects, which can hold
                # hundreds of transcripts across every project ever touched -
                # the glob itself, and the per-file stat + up-to-64KB
                # entrypoint scan below, are synchronous filesystem I/O that
                # would otherwise block every other coroutine (message
                # handling, other sessions' tail loops) for the duration of
                # one poll tick. Offloaded to a thread rather than run inline.
                #
                # U6: candidates now come from two independently-globbed roots
                # - ~/.claude/projects (agent "claude") and ~/.codex/sessions
                # (agent "codex", one directory level deeper for the
                # YYYY/MM/DD nesting) - run through the same discover/dedup/
                # cap/stale/tail pipeline below, just tagged by source.
                if time.monotonic() >= self._next_stale_check:
                    self._next_stale_check = time.monotonic() + self._stale_check_interval
                    for path in await asyncio.to_thread(self._woken_transcripts):
                        self._resume_at[path] = self._stale.pop(path)
                        self._known_transcripts.discard(path)
                candidates = await asyncio.to_thread(self._new_transcripts)
                for path, agent in candidates:
                    # Capped per agent (not against one shared total) so a burst of transcripts from one root can't
                    # consume the whole budget and starve the other's discovery - each agent gets the same ceiling.
                    # A transcript turned away for the cap is not remembered: it is looked at again on the next poll,
                    # and watched as soon as an idle session has given its place up.
                    agent_count = self._watched_count_for_agent(agent)
                    if agent_count >= self._max_watched_sessions:
                        if path not in self._turned_away_for_cap:
                            self._turned_away_for_cap[path] = is_initial_scan
                            logger.info(
                                "not watching %s yet: already watching %d %s sessions (max %d)",
                                path, agent_count, agent, self._max_watched_sessions,
                            )
                        continue
                    existed_at_startup = self._turned_away_for_cap.pop(path, is_initial_scan)
                    skip_reason = await asyncio.to_thread(
                        self._check_transcript_eligibility, path, agent
                    )
                    # A transcript that is skipped stays skipped (known) so a huge or stale projects_dir is not
                    # re-read on every poll; a young one that has not yet named its client is the exception.
                    if skip_reason != "entrypoint-unknown":
                        self._known_transcripts.add(path)
                    if skip_reason is not None:
                        continue
                    self._start_watching_transcript(
                        path, agent, skip_existing_content=existed_at_startup, resume_at=self._resume_at.pop(path, None)
                    )
                self._initial_scan_done = True
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # pragma: no cover - defensive, mirrors read_loop/_drive_turn/_tail_file's own crash handling
                # Code-review fix (P1): every other background loop in this
                # codebase (read_loop, _drive_turn, _tail_file) wraps its
                # body in `except Exception` - this one didn't, so a
                # transient OSError, a weird filename, or a disk hiccup
                # killed session discovery silently and permanently: no new
                # sessions would ever be found again until a full daemon
                # restart, with no log line to explain why. Caught and
                # logged here instead, same as its sibling loops, so the
                # loop survives and keeps polling.
                logger.warning("session discovery scan failed, will retry next poll: %s", exc)
            await asyncio.sleep(self._watch_poll_interval)

    def _new_transcripts(self) -> list[tuple[Path, str]]:
        """The candidates not decided on yet, latest written first: with more recent sessions than places, those are
        the ones someone is looking for."""

        def written_at(candidate: tuple[Path, str]) -> float:
            try:
                return candidate[0].stat().st_mtime
            except OSError:
                return 0.0

        new = [c for c in self._list_candidate_transcripts() if c[0] not in self._known_transcripts]
        return sorted(new, key=written_at, reverse=True) if len(new) > 1 else new

    def _woken_transcripts(self) -> list[Path]:
        """Those passed over as too old that have been written to since. Blocking, like the scan."""
        fresh_after = time.time() - self._stale_after_seconds
        woken = []
        for path in list(self._stale):
            with contextlib.suppress(OSError):
                if path.stat().st_mtime > fresh_after:
                    woken.append(path)
        return woken

    def _list_candidate_transcripts(self) -> list[tuple[Path, str]]:
        """The synchronous glob half of the watch loop, run off the event
        loop via asyncio.to_thread by the caller - see _watch_projects_dir.
        Returns (path, agent) pairs from both watched roots, Claude first
        (matches prior ordering/behavior for that root exactly).

        Efficiency fix (simplify pass): unlike projects_dir (bounded by the
        number of distinct project checkouts), codex_sessions_dir is
        nested by calendar date and never pruned - every day this feature
        has ever been used adds another leaf directory. A plain `*/*/*/`
        glob would re-walk that entire history on every 1s poll tick
        forever, even though anything from a date directory older than
        _stale_after_seconds is guaranteed to be rejected as stale by
        _check_transcript_eligibility anyway. Only glob the date
        directories that could plausibly still be within that window."""
        claude = [(p, "claude") for p in sorted(self.projects_dir.glob("*/*.jsonl"))]
        codex = [
            (p, "codex")
            for date_dir in self._codex_candidate_date_dirs()
            for p in sorted(date_dir.glob("rollout-*.jsonl"))
        ]
        return claude + codex

    def _codex_candidate_date_dirs(self) -> list[Path]:
        """The YYYY/MM/DD directories under codex_sessions_dir that could
        still hold a non-stale transcript, per _list_candidate_transcripts'
        own comment - today's plus enough trailing days to cover
        _stale_after_seconds (with a one-day safety margin), so a longer-
        than-default staleness window never silently drops a directory
        that's still eligible."""
        days_back = int(self._stale_after_seconds // 86400) + 2
        today = datetime.now().date()
        return [
            self.codex_sessions_dir / day.strftime("%Y") / day.strftime("%m") / day.strftime("%d")
            for offset in range(days_back)
            for day in [today - timedelta(days=offset)]
        ]

    def _check_transcript_eligibility(self, path: Path, agent: str = "claude") -> Optional[str]:
        """The synchronous (stat + bounded file read) half of deciding
        whether to watch a newly-discovered transcript - run off the event
        loop via asyncio.to_thread by the caller. Returns None when
        eligible, else a short skip reason (unused beyond truthiness
        today, but named for whoever adds logging here next)."""
        try:
            info = path.stat()
        except OSError:
            return "unreadable"
        if time.time() - info.st_mtime > self._stale_after_seconds:
            self._stale[path] = info.st_size
            return "stale"  # old history, not a live/recent session
        # required_entrypoints (KNOWN_ENTRYPOINTS) is a Claude Code-only
        # concept - see the module-level comment on KNOWN_ENTRYPOINTS - a
        # Codex rollout file has no "entrypoint" field to match, so this
        # filter simply doesn't apply to it rather than rejecting every
        # Codex session whenever a Claude-specific entrypoint is set.
        if agent == "claude" and self._required_entrypoints:
            verdict = _entrypoint_verdict(path, self._required_entrypoints)
            if verdict == "unknown":
                return "entrypoint-unknown"  # looked at again on the next poll
            if verdict == "mismatch":
                return "entrypoint-mismatch"  # not written by a client the user chose to see
        return None

    def _start_watching_transcript(
        self, path: Path, agent: str = "claude", *, skip_existing_content: bool, resume_at: Optional[int] = None
    ) -> None:
        session_id = path.stem
        session = self._get_or_create(session_id, agent=agent)
        session.start()
        initial_offset = resume_at or 0
        if skip_existing_content and resume_at is None:
            # Only for files that already existed at startup - they can
            # hold megabytes of real history from before this daemon ran,
            # and reading/emitting all of that as if it just happened is
            # both wasteful and not what "observe what's happening now"
            # means. A file that appears *after* startup is by definition
            # new activity, so it's read from the start like always.
            try:
                initial_offset = path.stat().st_size
            except OSError:
                initial_offset = 0
        session.tail_task = asyncio.create_task(self._tail_file(path, session, initial_offset))

    async def _tail_file(self, path: Path, session: "_ObserveSession", offset: int = 0) -> None:
        pending = bytearray()
        try:
            while True:
                with open(path, "rb") as f:  # noqa: ASYNC230 - a local file, and only its newest part is read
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
                if len(chunk) == TAIL_READ_BYTES:
                    await asyncio.sleep(0)
                    continue
                quiet = time.time() - session.last_activity > QUIET_AFTER_SECONDS
                await asyncio.sleep(self._tail_poll_interval * (QUIET_POLL_FACTOR if quiet else 1))
        except asyncio.CancelledError:
            raise
        except FileNotFoundError:
            # Its owner deleted it. Nothing went wrong, so nobody is notified.
            session.end("disconnected")
        except Exception as exc:  # pragma: no cover - defensive, mirrors U3's crash handling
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
        # U10 (R16): every real transcript entry carries the session's cwd;
        # capture it regardless of whether this particular line has
        # message content, so git_status/git_diff work as soon as any
        # line has arrived, not only after the first content-bearing one.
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
                    session.turn_open = True
                    session.announced_from_transcript = False
                    session.emit("assistant_message", text=block["text"])
                elif block.get("type") == "tool_use":
                    session.turn_open = True
                    session.announced_from_transcript = False
                    if entry_timestamp:
                        session.tool_started_at[block["id"]] = entry_timestamp
                    session.emit("tool_call", tool_use_id=block["id"], tool=block["name"], input=shorten_tool_input(block.get("input")))
            # The transcript says when a turn is over: its last assistant entry carries stop_reason "end_turn".
            # Without this, a session watched without the Stop hook never reports the end of a turn, and the phone
            # reads it as working for ever.
            if entry.get("message", {}).get("stop_reason") == "end_turn" and session.turn_open:
                session.turn_open = False
                session.announced_from_transcript = True
                session.emit("waiting_for_input", source="transcript")
        elif entry_type == "user":
            if isinstance(content, str):
                session.turn_open = True
                session.announced_from_transcript = False
                session.emit("user_message", text=content)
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
                        session.turn_open = True
                        session.announced_from_transcript = False
                        session.emit("user_message", text=block["text"])

    def _normalize_codex_line(self, session: "_ObserveSession", entry: dict) -> None:
        """U6 (R12): best-effort mapping of a Codex CLI rollout JSONL line
        onto the same normalized events the Claude Code branch above
        produces - modeled on the session_meta + response_item wrapping
        used by Codex's own OpenAI-Responses-API-shaped item types
        (message/function_call/function_call_output), per external
        research cited in this unit's plan. NOT hands-on verified against
        a real ~/.codex/sessions file - no Codex CLI install or transcript
        was available on the dev machine this was built on (see this
        unit's report). A line whose shape doesn't match what's expected
        below is silently skipped rather than raising, same defensive
        posture as the Claude Code branch's own `.get()` chains - a schema
        mismatch degrades to "some content missing," not a crash."""
        entry_type = entry.get("type")

        if entry_type == "session_meta":
            cwd = (entry.get("payload") or {}).get("cwd")
            if cwd:
                session.cwd = cwd
                session.note_cwd_known()
            return

        if entry_type != "response_item":
            return
        payload = entry.get("payload") or {}
        item_type = payload.get("type")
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
            if role == "user":
                session.emit("user_message", text=text)
            elif role == "assistant":
                session.emit("assistant_message", text=text)
        elif item_type == "function_call":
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
                # Unlike the Claude-transcript branch above (which reads a
                # real is_error field off its own entry shape),
                # function_call_output's actual rollout payload wasn't
                # hands-on confirmed to carry an equivalent success/failure
                # signal (see this method's own docstring) - always
                # reporting success here is a known gap, not a verified
                # "never fails", until a real transcript confirms whether
                # one exists to read.
                is_error=False,
                duration_ms=duration_ms,
            )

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
            # Code-review fix (P3): previously only try/finally here - a
            # failure inside _dispatch_hook propagated unhandled with no
            # application-level log line, and the hook script still only
            # ever got the bare `{}` fallback the `finally` below already
            # sends (no permissionDecision). Logging this doesn't change
            # that response behavior at all - it just makes an otherwise
            # silent failure visible.
            logger.exception("hook dispatch failed for payload %r", payload)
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

        # Anything else must reference a session we're already tracking -
        # reject rather than acting on an unrecognized hook payload (Risk:
        # "reject hook payloads that don't match a ... session it is
        # actually tracking").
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

            # Layered: the denylist always wins; a policy-approved call
            # still emits this event (tagged auto_approved) for
            # transparency, just without blocking on a phone response. The
            # switch is the session's own (see _ObserveSession).
            #
            # A structured question (AskUserQuestion) is excluded entirely,
            # same as SDKAdapter - "is this safe to run" is the wrong
            # question for it (asking a question is never "risky"), and
            # unlike a normal tool call, "allow" here doesn't carry the
            # phone's chosen answer back; only the blocking human-prompt
            # path below (respond_to_permission with the chosen label as
            # `message`) can. Auto-approving it here would silently
            # "answer" it with a bare allow-no-message before the phone
            # ever gets to choose - the exact regression this guard exists
            # to prevent.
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


#  R: "do not connect automatically to opened session, just show that it
# exists" - discovering a transcript starts the internal tail (needed
# regardless, to learn its cwd for the Sessions list) but must not forward
# its full content to every phone before anyone has actually asked to look
# at it. Lifecycle/notification-worthy events always forward - the
# Sessions list needs session_started/session_ended, and a permission
# request or "waiting for input" must reach the phone even with the
# dashboard closed (that's the whole point of push notifications for
# those categories - see mobile/screens/SettingsScreen.tsx). Everything
# else (actual conversation content) only starts flowing once
# `mark_opened()` is called (ObserveAdapter.open_session, wired to a
# phone-sent `open_session` action - see daemon.py). Content from before
# that point isn't backfilled - companion/history.py's read-only
# transcript browsing covers "what happened before I looked."
_ALWAYS_FORWARD_TYPES = frozenset(
    {
        "session_started",
        "session_ended",
        "error",
        "permission_request",
        "waiting_for_input",
        # U1 (connection-resilience plan): resolves an already-always-
        # forwarded permission_request - if this were gated on `opened`
        # like ordinary conversation content, a phone that saw the
        # request (e.g. via push notification) but never opened the
        # dashboard would never learn it was resolved, reintroducing the
        # exact "looks pending forever" bug R5/R6 exist to fix.
        "permission_resolved",
        # Answers to something the phone asked for ("Catch me up"). Gated on `opened` they would be dropped
        # whenever the phone asks before it has opened the session. The transient types (file, folder, diff and
        # branch answers) are the other answers of this kind.
        "session_digest",
    }
    | TRANSIENT_EVENT_TYPES
)


class _ObserveSession:
    """U9: `duration_ms` here comes from JSONL entries' own `timestamp`
    fields (wall-clock ISO strings every real transcript entry carries),
    not a monotonic clock like U3's SDK-owned session - `tool_started_at`
    tracks the entry timestamp captured when each tool_call was emitted."""

    def __init__(
        self,
        session_id: str,
        *,
        auto_approve: bool = False,
        agent: Optional[str] = None,
    ):
        self.session_id = session_id
        # U6: "claude" (the transcript-discovery path's own default,
        # _list_candidate_transcripts) and None (the hooks path, which
        # never passes this) are both treated as "the default agent, don't
        # tag it" below - only "codex" ever rides the emitted event, same
        # as the live CodexAdapter's own session_started (codex_adapter.py)
        # and matching what the mobile agent badge already expects
        # (SessionListScreen.tsx: no badge unless agent is set and isn't
        # the default).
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
        self.cwd: Optional[str] = None  # U10 (R16): captured from a JSONL entry's own `cwd` field
        self.opened = False
        # True from the first step of a turn until its end has been seen in the transcript. `announced_from_transcript`
        # then says the Stop hook for that same turn, when one arrives, must not announce it a second time.
        self.turn_open = False
        self.announced_from_transcript = False
        self._cwd_announced = False
        self._started = False
        self._ended = False
        # Copied from the adapter's global setting when this session was
        # first discovered (see ObserveAdapter._get_or_create), not re-read
        # afterward, so toggling the global setting changes what *new*
        # sessions get, not what an already-running one is doing. A
        # specific session can still be overridden individually - see
        # ObserveAdapter.set_session_auto_approve.
        self.auto_approve = auto_approve

    def emit(self, type_: str, **data: Any) -> Event:
        event = self.sequencer.emit(type_, **data)
        if self.opened or type_ in _ALWAYS_FORWARD_TYPES:
            self.events.put_nowait(event)
        return event

    def mark_opened(self) -> None:
        self.opened = True

    def note_cwd_known(self) -> None:
        """Called once `cwd` is first set - re-announces `session_started`
        (always-forward) with it, so the Sessions list can show a real
        project name instead of a bare session id even before the phone
        opens this session (cwd isn't known yet at the original `start()`,
        which fires from mere file discovery)."""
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
        """Idempotent, mirroring `end()` - a session becomes known via
        *either* the JSONL file watcher or the SessionStart hook, often
        both, so both call sites route through here rather than emitting
        `session_started` directly (a real bug this guard fixes: without
        it, every session got two "Session started" events)."""
        if self._started:
            return
        self._started = True
        self.emit(
            "session_started",
            mode="observe_only",
            auto_approve=self.auto_approve,
            **self._agent_tag(),
        )

    def _agent_tag(self) -> dict[str, str]:
        """U6: only a real non-default agent (currently just "codex")
        rides the emitted event at all - see this class's __init__ comment
        on self.agent for why "claude"/None both mean "don't tag it"."""
        return {"agent": self.agent} if self.agent and self.agent != "claude" else {}

    def end(self, reason: str) -> None:
        if self._ended:
            return
        self._ended = True
        # Code-review fix (P2): mirrors SDKAdapter.disconnect()/
        # CodexAdapter.disconnect()'s own deny-pending-before-teardown -
        # without this, a PermissionRequest hook call still blocked on
        # `await future` (_dispatch_hook) when this session ends (a
        # SessionEnd hook, or the observed CLI process itself exiting)
        # was left permanently suspended, leaking the hook script's own
        # process/connection forever with no answer ever coming back.
        for request_id in list(self.pending):
            self.resolve_permission(request_id, "deny", "Session ended before this was answered")
        self.emit("session_ended", reason=reason)

    def resolve_permission(self, request_id: str, decision: str, message: str = "") -> None:
        future = self.pending.pop(request_id, None)
        self.pending_details.pop(request_id, None)
        if future is None:
            raise KeyError(f"no pending permission request: {request_id}")
        future.set_result((decision, message))
        # U1 (connection-resilience plan): parity with SDKAdapter's own
        # _Session.resolve_permission - durable recording for an
        # observe-only session's manually-resolved permission too.
        self.emit("permission_resolved", request_id=request_id, decision=decision, message=message)
