"""SDK-owned Claude adapter (U3): sessions the companion itself starts and
drives via the Claude Agent SDK's bidirectional streaming client, with full
remote control (R4, R11) per KTD1 - `can_use_tool` wired to a per-session
pending-approvals queue, not `permission_prompt_tool_name` (the two are
mutually exclusive; only the callback form round-trips a decision from a
remote device).

Every SDK callback normalizes into the shared event model
(companion/adapters/events.py, R6) before the relay/mobile client ever see
it - see that module's docstring for why adapters may not leak SDK-specific
fields beyond what's captured in each event's `data`.
"""
from __future__ import annotations

import asyncio
import base64
import contextlib
import logging
import os
import re
import stat
import warnings
from collections.abc import AsyncIterator, Callable, Sequence
from dataclasses import replace
from pathlib import Path
from time import monotonic
from typing import Any, Optional
from uuid import uuid4

from claude_agent_sdk import (
    AssistantMessage,
    CanUseToolShadowedWarning,
    ClaudeAgentOptions,
    ClaudeSDKClient,
    CLIConnectionError,
    PermissionResultAllow,
    PermissionResultDeny,
    RateLimitEvent,
    ResultMessage,
    SystemMessage,
    TaskNotificationMessage,
    TaskProgressMessage,
    TaskStartedMessage,
    TaskUpdatedMessage,
    TERMINAL_TASK_STATUSES,
    TextBlock,
    ThinkingBlock,
    ToolResultBlock,
    ToolUseBlock,
    UserMessage,
    create_sdk_mcp_server,
    tool,
)

from .. import permission_rules, secrets_guard
from ..attachments import (
    MAX_FILE_BYTES,
    AttachmentStore,
    FileTooLarge,
    IncomingFile,
    attachment_kind,
    attachment_metadata,
    format_attachment_note,
)
from ..auto_approve import is_ordinary_edit
from ..auto_approve import is_structured_question as _is_structured_question
from ..rate_limit_estimator import RateLimitEstimator
from ..session_registry import DEFAULT_SESSION_REGISTRY_PATH
from .base import cancel_and_wait, drain_session_events, release_subscribers
from .cli_support import THOUGHT_SUMMARY_ARGS, ThoughtSummarySupport, exited_before_answering
from .events import Event, EventSequencer, truncate_tool_result_content

logger = logging.getLogger(__name__)

ClientFactory = Callable[[ClaudeAgentOptions], Any]
# (cli_path, the session's environment, its working directory) -> whether that CLI takes THOUGHT_SUMMARY_ARGS. Called
# from a thread.
SummarySupportCheck = Callable[[Optional[str], dict[str, str], Optional[str]], bool]

# code-review finding: set_session_permission_mode/set_session_model's own
# control-request awaits had no bound - an unresponsive CLI subprocess would
# hang the dispatching task forever, with no confirmation event and no
# registry write, leaving the phone's own client-side optimistic-UI timeout
# as the only thing that ever notices. Bounded the same way every other
# await-on-an-external-process call in this codebase is, rather than left
# open-ended.
# The tools Accept edits mode allows without asking, for a file in the project.
EDIT_TOOLS = frozenset({"Edit", "Write", "MultiEdit", "NotebookEdit"})
_LIVE_CONTROL_REQUEST_TIMEOUT_SECONDS = 10.0

# A CLI that does not know an option exits while reading its arguments. One that ran longer than this before exiting
# failed for another reason, and starting it again would only double the wait.
_IMMEDIATE_EXIT_SECONDS = 10.0

# The in-process MCP server every session gets, and the name the CLI knows its one tool by. Listed in
# `allowed_tools` so the CLI runs it without asking: the tool asks itself, through the session's own permission
# request, before it sends anything from outside the project.
AFK_SERVER = "afk"
SEND_TO_PHONE = "send_to_phone"
SEND_TO_PHONE_TOOL = f"mcp__{AFK_SERVER}__{SEND_TO_PHONE}"

# A thought's text is a summary the phone shows a line or two of; this keeps one long reasoning block from
# bloating the relay's stored events. Longer text is cut at a word boundary and ends with THOUGHT_TRIMMED_MARK.
MAX_THOUGHT_TEXT_CHARS = 1500
THOUGHT_TRIMMED_MARK = "…"

# What moves the conversation on, and so starts the stretch the next thought is measured over. Everything else can
# arrive while Claude is still thinking (a subagent's progress, a usage reading, the answer to a phone opening Files),
# and would cut a minute's thought down to a second.
_CONVERSATION_EVENT_TYPES = frozenset(
    {
        "session_started",
        "user_message",
        "thought",
        "assistant_message",
        "tool_call",
        "tool_result",
        "permission_request",
        "permission_resolved",
        "waiting_for_input",
        "error",
    }
)

# Task types Claude Code runs for its own upkeep (`dream` tidies its memory). Nobody waits on them, so they are not
# reported and do not hold back the end of a turn.
_HOUSEKEEPING_TASK_TYPES = frozenset({"dream"})


def trim_thought_text(text: str) -> str:
    """`text` as is when it fits the cap, else its start cut at a word boundary (a hard cut when the cap holds no
    whitespace), marked as trimmed and no longer than the cap."""
    if len(text) <= MAX_THOUGHT_TEXT_CHARS:
        return text
    budget = MAX_THOUGHT_TEXT_CHARS - len(THOUGHT_TRIMMED_MARK)
    head = text[:budget]
    if not text[budget].isspace():
        boundary = max(head.rfind(" "), head.rfind("\n"), head.rfind("\t"))
        if boundary > 0:
            head = head[:boundary]
    return head.rstrip() + THOUGHT_TRIMMED_MARK


def _parent_field(parent_tool_use_id: Optional[str]) -> dict[str, str]:
    """Marks what a subagent did with the call that started it, so the phone can tell it from Claude's own steps."""
    return {} if parent_tool_use_id is None else {"parent_tool_use_id": parent_tool_use_id}


# How long background tasks may stay silent before a held-back "waiting for input" is announced anyway.
STALE_TASK_SECONDS = 600.0

# When a task it started ends, Claude usually goes on by itself, and the CLI opens that turn about a tenth of a second
# later; for a message it left for a turn of its own that takes about half a second. A held-back "waiting for input" waits this long for it: announced in between, it would tell the user, and send
# a notification, that Claude is waiting for them while it is already at work again.
CARRY_ON_SECONDS = 1.0

# Settings that point the CLI at a provider other than Anthropic's own API. Such a provider may have no
# token-counting endpoint, and then the CLI answers a context reading by sending real requests carrying every
# tool definition (about 26k input tokens each time), so the reading is not asked for.
_OTHER_PROVIDER_ENV_KEYS = (
    "CLAUDE_CODE_USE_BEDROCK",
    "CLAUDE_CODE_USE_VERTEX",
    "CLAUDE_CODE_USE_FOUNDRY",
    "CLAUDE_CODE_USE_MANTLE",
)
_ANTHROPIC_API_HOST = "api.anthropic.com"


def context_reading_is_free(session_env: dict[str, str]) -> bool:
    """Whether `get_context_usage` is answered by Anthropic's free token-counting endpoint. The session's own
    environment wins over the companion's, as it does for the CLI it starts."""
    env = {**os.environ, **session_env}
    if any(env.get(key, "").strip().lower() not in ("", "0", "false") for key in _OTHER_PROVIDER_ENV_KEYS):
        return False
    base_url = env.get("ANTHROPIC_BASE_URL", "").strip()
    return not base_url or _ANTHROPIC_API_HOST in base_url
# The SDK warns that an allowed tool bypasses `can_use_tool`; for this one tool that is the point.
warnings.filterwarnings("ignore", message=f".*{SEND_TO_PHONE_TOOL}", category=CanUseToolShadowedWarning)
_SEND_TO_PHONE_DESCRIPTION = (
    "Send a file from this computer to the user's phone, where it shows up in the chat for them to open or save. "
    "Use it when the user asks you to send, share or give them a file, or when a file (a report, an export, an "
    "image, a build) is the most useful answer to what they asked. `path` is relative to the working directory or "
    "absolute; `caption` is an optional short note shown with the file. Files up to 100 MB. Files outside the "
    "project need the user's approval first."
)


class SDKAdapter:
    """Manages the SDK-owned sessions this companion process started.

    `client_factory` defaults to the real `ClaudeSDKClient` and exists so
    tests can substitute a fake that speaks the same connect/
    receive_messages/interrupt/disconnect interface without spawning a
    real `claude` subprocess.
    """

    def __init__(
        self,
        client_factory: Optional[ClientFactory] = None,
        *,
        cwd: Optional[str] = None,
        permission_rules_path: Optional[str] = None,
        session_attachments_dir: Optional[Callable[[str], Path]] = None,
        attachments: Optional[AttachmentStore] = None,
        supports_thought_summaries: Optional[SummarySupportCheck] = None,
    ):
        # A substituted client runs no CLI, so by default there is none whose version could be asked for.
        if supports_thought_summaries is None and client_factory is None:
            supports_thought_summaries = ThoughtSummarySupport()
        self._supports_thought_summaries = supports_thought_summaries
        self._client_factory: ClientFactory = client_factory or (lambda options: ClaudeSDKClient(options))
        self._default_cwd = os.path.realpath(cwd) if cwd else None
        # Where "always allow in this project" rules are kept. None turns rule matching off (tests that don't
        # exercise rules never read the user's real file).
        self.permission_rules_path = permission_rules_path
        # Creates a session's folder for files from the phone and returns it (blocking I/O). The folder goes in
        # the session's `add_dirs`, so Claude reads those files without a permission prompt. None leaves
        # `add_dirs` empty.
        # The daemon's config database, whose credentials sessions are told not to read.
        self.config_path = DEFAULT_SESSION_REGISTRY_PATH
        self.session_attachments_dir = session_attachments_dir
        # Where `send_to_phone` keeps the copies it offers. None leaves the tool off: there would be nowhere to
        # keep them.
        self.attachments = attachments
        self._sessions: dict[str, "_Session"] = {}
        # Held so a release in progress is not garbage-collected before it finishes.
        self._release_tasks: set[asyncio.Task] = set()
        # Bug fix (user report): one estimator for this whole adapter, not
        # per-session - an account's rate limit is shared across every
        # session this companion happens to be driving concurrently, so the
        # token counter and per-window calibration must be too. See
        # rate_limit_estimator.py's own module docstring for why this
        # exists and what it can't do.
        self._rate_limit_estimator = RateLimitEstimator()

    def discover_sessions(self) -> list[str]:
        return list(self._sessions)

    async def connect(
        self,
        session_id: str,
        *,
        cwd: Optional[str] = None,
        model: Optional[str] = None,
        permission_mode: Optional[str] = None,
        resume: Optional[str] = None,
        cli_path: Optional[str] = None,
        # Code-review fix (P3): a mutable {} default is created once at
        # function-definition time and shared across every call that omits
        # this argument - latent today (daemon.py's own callers always
        # pass an explicit fresh dict), but a landmine for any future/test
        # caller that doesn't. `None` (materialized to a fresh {} below)
        # is the safe sentinel instead.
        cli_env: Optional[dict[str, str]] = None,
        client_request_id: Optional[str] = None,
    ) -> None:
        # Code-review fix (P1): a crashed session (read_loop's own except
        # branch, see its own comment) now marks itself `_ended` the same
        # way a normal completion already does, so this guard must allow
        # reconnecting under the same session_id once the previous
        # occupant is actually done - only a still-live entry blocks a
        # fresh connect(). Without this, a crash permanently blocked any
        # future reconnect attempt for that session_id until a full
        # daemon restart wiped this adapter's in-memory _sessions.
        existing = self._sessions.get(session_id)
        if existing is not None and not existing._ended:
            raise ValueError(f"session already connected: {session_id}")

        cli_env = cli_env if cli_env is not None else {}
        session = _Session(
            session_id,
            rate_limit_estimator=self._rate_limit_estimator,
            permission_rules_path=self.permission_rules_path,
            attachments=self.attachments,
            reads_context=context_reading_is_free(cli_env),
        )
        # Resolved (not just whatever string the phone sent) so this
        # matches what the real `claude` subprocess itself records as its
        # transcript's own cwd (it resolves symlinks internally - e.g.
        # macOS's /tmp -> /private/tmp - confirmed empirically). Companion's
        # own bookkeeping (recent-projects list, git status scope) and
        # history.py's later cwd-based transcript lookup both need to agree
        # with that resolved form, or a real session can end up invisible
        # in "past sessions for this project" purely from a path-string
        # mismatch, not any real absence of history.
        resolved_cwd = os.path.realpath(cwd) if cwd else self._default_cwd
        session.cwd = resolved_cwd  # U10 (R16): the git-status scope
        self._sessions[session_id] = session
        if existing is not None:
            release_subscribers(existing)
        # `model=None`/`permission_mode=None` both leave ClaudeAgentOptions'
        # own default (whatever the bundled CLI resolves on its own)
        # untouched - the phone's model/permission-mode pickers only
        # override either when the user actually picked one. The session's
        # native permission_mode is the sole governor of tool-call
        # approval: can_use_tool checks no app-side policy.
        # `resume` (a session_id, not a bool) reconnects to that session's
        # own existing transcript instead of starting a fresh one - used by
        # daemon.py's _try_resume_sdk_session after a companion restart
        # wiped this adapter's in-memory _sessions. fork_session defaults
        # to False, so the resumed conversation keeps the same session_id
        # rather than being copied to a new one - required here since our
        # own bookkeeping below keys on the session_id the caller passed in.
        # `cli_env` must stay dict-shaped here, never collapsed to None -
        # ClaudeAgentOptions.env is dict-typed (default_factory=dict), not
        # Optional, on the SDK side, and the real subprocess transport
        # unconditionally dict-unpacks it (**self._options.env) when
        # building the child process's environment. Unlike `model=None`
        # (a legitimate "leave the SDK default alone" sentinel for an
        # Optional[str] field), env=None would raise a TypeError on every
        # single session start, not just when a CLI profile is configured.
        add_dirs: list[Path] = []
        if self.session_attachments_dir is not None:
            try:
                add_dirs.append(await asyncio.to_thread(self.session_attachments_dir, session_id))
            except Exception:
                # The session still starts; only files sent from the phone would then need a permission prompt.
                logger.warning("could not create the attachments folder for %s", session_id, exc_info=True)
        mcp_servers: dict[str, Any] = {}
        allowed_tools: list[str] = []
        if self.attachments is not None:
            mcp_servers[AFK_SERVER] = session.afk_server()
            allowed_tools.append(SEND_TO_PHONE_TOOL)
        extra_args = await self._thought_summary_args(cli_path, cli_env, session.cwd)
        if self._sessions.get(session_id) is not session:
            logger.info("session %s was ended before its CLI was started", session_id)
            return
        options = ClaudeAgentOptions(
            cwd=session.cwd,
            add_dirs=add_dirs,
            mcp_servers=mcp_servers,
            allowed_tools=allowed_tools,
            disallowed_tools=secrets_guard.deny_rules(self.config_path),
            model=model,
            permission_mode=permission_mode,
            can_use_tool=session.can_use_tool,
            resume=resume,
            # Forces the CLI subprocess to file its transcript under this
            # exact session_id (see subprocess_cli.py's --session-id flag) -
            # without this, a fresh session's transcript is written under an
            # id the CLI invented itself, and every transcript lookup keyed
            # on this session_id (history.py) silently finds nothing.
            # NOT combined with resume: ClaudeAgentOptions.session_id's own
            # docstring forbids that unless fork_session is also set, and
            # fork_session forks onto a *new* id - the opposite of what a
            # resume needs. resume=resume alone already resolves correctly
            # once a fresh session's id lines up with its transcript per
            # this same fix.
            session_id=session_id if resume is None else None,
            cli_path=cli_path,
            env=cli_env,
            extra_args=extra_args,
        )
        session.on_cli_too_old = lambda: self._release_old_cli(session)
        session.on_crashed = lambda: self._in_background(self._stop_client(session))
        session.resumed = resume is not None

        try:
            await self._start_client(session, options)
        except BaseException as exc:
            # Left registered, a session that never started would refuse every later attempt under its id as already
            # connected.
            if self._sessions.get(session_id) is session:
                if isinstance(exc, Exception):
                    # Also what ends a subscription already waiting on this session, so that the next attempt gets a
                    # new one.
                    session.emit("error", message=str(exc))
                del self._sessions[session_id]
                session.retire()
            raise
        # Code-review fix (P3, narrow race): a concurrently-dispatched
        # disconnect() (daemon.py dispatches every phone action as its own
        # unordered asyncio.create_task, same race set_session_permission_
        # mode/set_session_model/stop_task already guard against) can pop
        # this exact session back out of _sessions while the await above
        # was still in flight. Left unchecked, connect() would still
        # finish anyway: emitting session_started and creating a
        # reader_task for a session nothing else references any more -
        # untracked, never cancelled, and leaked for the life of the
        # process. Back out (and make sure the now-connected client
        # doesn't itself leak) rather than resurrecting it.
        if self._sessions.get(session_id) is not session:
            logger.info(
                "connect() for %s lost a race with a concurrent disconnect() - backing out", session_id
            )
            with contextlib.suppress(Exception):
                await session.client.disconnect()
            return
        # `mode` lets the mobile client (U7) tell an SDK-owned session
        # (full remote control) from an observe-only one (no
        # send_message/interrupt, per R5) without a side-channel - see
        # observe_adapter.py's matching emit for why this one bit matters.
        session.emit(
            "session_started",
            mode="sdk_owned",
            cwd=session.cwd,
            model=model,
            permission_mode=permission_mode,
            # Bug fix (user report): lets the requesting phone match this
            # event to its own in-flight start_session call without
            # comparing cwd strings, which breaks whenever session.cwd's
            # realpath resolution (see above) differs from the raw path the
            # phone sent - e.g. a symlinked project folder. None on any
            # caller that isn't a phone-initiated request (e.g.
            # _try_resume_sdk_session after a companion restart).
            client_request_id=client_request_id,
        )
        session.reader_task = asyncio.create_task(session.read_loop())
        # One reading as soon as the session is up, so the phone's context meter shows before the first turn
        # ends; a resumed session can already be far into its window. Its own task: the CLI answers this
        # control request on its own time, and the conversation must not wait on it.
        session.context_task = asyncio.create_task(session._emit_context_usage())

    async def _thought_summary_args(
        self, cli_path: Optional[str], cli_env: dict[str, str], cwd: Optional[str]
    ) -> dict[str, Optional[str]]:
        if self._supports_thought_summaries is None:
            return {}
        try:
            supported = await asyncio.to_thread(self._supports_thought_summaries, cli_path, cli_env, cwd)
        except Exception:
            logger.warning("could not check whether claude supports thought summaries", exc_info=True)
            return {}
        return dict(THOUGHT_SUMMARY_ARGS) if supported else {}

    async def _start_client(self, session: "_Session", options: ClaudeAgentOptions) -> None:
        """Connects `session` to a new CLI process. One that exits at once when asked for thought summaries is started
        again without them: a version number is only a good guess at what a CLI accepts, and a session must not fail
        over an extra.

        The session stays registered in between, so a message sent meanwhile waits in its queue for the second
        process instead of being lost."""
        session.client = self._client_factory(options)
        started_at = monotonic()
        try:
            await session.client.connect(session.prompt_stream())
            return
        except Exception as exc:
            if (
                not options.extra_args
                or not exited_before_answering(exc)
                or monotonic() - started_at >= _IMMEDIATE_EXIT_SECONDS
                or self._sessions.get(session.session_id) is not session
            ):
                raise
            logger.warning(
                "claude exited at once for %s (%s) - starting it again without thought summaries",
                session.session_id,
                str(exc).partition("\n")[0],
            )
        with contextlib.suppress(Exception):
            await session.client.disconnect()
        if self._sessions.get(session.session_id) is not session:
            return  # ended while the first process was being let go; connect() backs out
        session.client = self._client_factory(replace(options, extra_args={}))
        await session.client.connect(session.prompt_stream())

    async def send_message(self, session_id: str, text: str, attachments: Sequence[IncomingFile] = ()) -> None:
        session = self._get(session_id)
        content: Any = text
        if attachments:
            # Read before anything is emitted, so a file that vanished since it was resolved fails the send
            # instead of leaving a bubble for a message Claude never got.
            content = await asyncio.to_thread(_message_content, text, attachments)
        # A new turn starts: whatever "waiting for input" was being held back for the previous one is moot.
        session.deferred_waiting = None
        session.message_left = not session.turn_over
        session.turn_over = False
        if attachments:
            session.emit("user_message", text=text, attachments=[attachment_metadata(f) for f in attachments])
        else:
            session.emit("user_message", text=text)
        await session.outbound.put(content)

    async def interrupt(self, session_id: str) -> None:
        """Cancels the in-flight turn only - the session itself stays open
        and usable afterward (U5/R7: "Cancel" is turn-only; ending the
        session entirely is a separate, explicit action - see disconnect()
        below)."""
        session = self._sessions.get(session_id)
        if session is None:
            # daemon.py dispatches every phone action as its own unordered
            # asyncio.create_task, so a concurrently-dispatched End Session
            # (disconnect(), which pops from _sessions) can beat this
            # Cancel here - the session is already gone, so there's no
            # turn left to cancel. Using _get() here would raise KeyError,
            # caught only by daemon.py's generic action-failure logger with
            # no signal back to the phone that tapped Cancel.
            return
        # A tool call still awaiting an answer (can_use_tool blocked on its
        # own Future - see resolve_permission) never gets resolved by
        # client.interrupt() itself - the CLI then has to abandon a turn
        # that's still mid-await on our own permission callback, which it
        # reports back as a ResultMessage with subtype error_during_execution
        # rather than a clean cancellation. Deny anything pending first so
        # can_use_tool returns normally before the interrupt cuts the turn
        # off, same as if the phone had tapped Deny itself.
        for request_id in list(session.pending):
            session.resolve_permission(request_id, "deny", "Session interrupted before this was answered")
        await session.client.interrupt()

    async def compact(self, session_id: str) -> None:
        """Trigger the CLI's own compaction on demand, rather than waiting
        for it to fire automatically once auto_compact_threshold is
        crossed (see _emit_context_usage) - there's no dedicated SDK
        control request for this (only interrupt/set_permission_mode/
        set_model/get_context_usage/etc., checked against
        claude_agent_sdk's internal Query class), so this relies on the
        same path the interactive CLI itself uses: the literal "/compact"
        slash command is intercepted by the CLI before reaching the model,
        same as typing it at the prompt. Goes straight to `outbound`, not
        through send_message, so it doesn't emit a `user_message` event -
        this is a maintenance action, not something the phone said to
        Claude, and shouldn't show up as a fake chat bubble."""
        session = self._get(session_id)
        await session.outbound.put("/compact")

    async def set_session_permission_mode(self, session_id: str, mode: str) -> bool:
        """Change this one session's native permission mode live,
        mid-session, via the SDK's own control-request mechanism - no
        reconnect, no fresh ClaudeAgentOptions. Returns False (no-op) for
        an unknown session_id, same convention as every other method
        here.

        A concurrently-dispatched end_session (daemon.py dispatches every
        phone action as its own unordered asyncio.create_task) can
        disconnect this session's client between our own `session_id in
        _sessions` lookup and this control request actually reaching the
        subprocess - the SDK surfaces that as CLIConnectionError, not a
        KeyError, since the session_id lookup above already succeeded.
        Caught here (not left to propagate into daemon.py's generic
        per-action exception logger, which would log an indistinguishable
        crash) and logged identifiably so a real crash still stands out."""
        session = self._sessions.get(session_id)
        if session is None:
            return False
        try:
            await asyncio.wait_for(
                session.client.set_permission_mode(mode), timeout=_LIVE_CONTROL_REQUEST_TIMEOUT_SECONDS
            )
        except CLIConnectionError:
            logger.info(
                "set_session_permission_mode for %s raced a concurrent end_session and lost - client already disconnected",
                session_id,
            )
            return False
        except asyncio.TimeoutError:
            logger.warning("set_session_permission_mode for %s timed out waiting on the CLI subprocess", session_id)
            return False
        session.emit("session_permission_mode", permission_mode=mode)
        session.settle_pending_for_mode(mode)
        return True

    async def set_session_model(self, session_id: str, model: str) -> bool:
        """R10: model's counterpart to set_session_permission_mode above -
        same live control-request mechanism (no reconnect), same
        unknown-session/racing-end_session handling. See that method's
        docstring for both."""
        session = self._sessions.get(session_id)
        if session is None:
            return False
        try:
            await asyncio.wait_for(session.client.set_model(model), timeout=_LIVE_CONTROL_REQUEST_TIMEOUT_SECONDS)
        except CLIConnectionError:
            logger.info(
                "set_session_model for %s raced a concurrent end_session and lost - client already disconnected",
                session_id,
            )
            return False
        except asyncio.TimeoutError:
            logger.warning("set_session_model for %s timed out waiting on the CLI subprocess", session_id)
            return False
        session.emit("session_model", model=model)
        return True

    async def stop_task(self, session_id: str, task_id: str) -> bool:
        """Bug fix (user report): stops a background subagent this session
        dispatched via the "Task" tool - claude_agent_sdk.ClaudeSDKClient's
        own stop_task() control request, same live-control-request shape
        as set_session_permission_mode/set_session_model above (bounded
        wait, same unknown-session/racing-end_session handling, see that
        method's docstring for both).

        Does not emit anything itself - per stop_task()'s own docstring, a
        task_notification message (TaskNotificationMessage, status
        'stopped') follows asynchronously through the normal read_loop once
        the CLI subprocess actually stops it, which _handle_message already
        turns into a task_update event above. Returns False (no-op, same
        convention as every other method here) for an unknown session_id or
        an unknown/already-finished task_id - claude_agent_sdk's own
        stop_task() raises neither in that case (confirmed via its
        docstring/signature), but nothing here assumes what it does when
        the task_id is already terminal beyond "don't crash the read loop
        over it"."""
        session = self._sessions.get(session_id)
        if session is None:
            return False
        try:
            await asyncio.wait_for(session.client.stop_task(task_id), timeout=_LIVE_CONTROL_REQUEST_TIMEOUT_SECONDS)
        except CLIConnectionError:
            logger.info(
                "stop_task for %s/%s raced a concurrent end_session and lost - client already disconnected",
                session_id,
                task_id,
            )
            return False
        except asyncio.TimeoutError:
            logger.warning("stop_task for %s/%s timed out waiting on the CLI subprocess", session_id, task_id)
            return False
        return True

    async def respond_to_permission(
        self, session_id: str, request_id: str, decision: str, *, message: str = ""
    ) -> None:
        session = self._get(session_id)
        session.resolve_permission(request_id, decision, message)

    def pending_request(self, session_id: str, request_id: str) -> Optional[tuple[str, Any, Optional[str]]]:
        """(tool, input, cwd) of a request this session still waits on, or None."""
        session = self._sessions.get(session_id)
        if session is None or request_id not in session.pending:
            return None
        tool, tool_input = session.pending_details.get(request_id, ("", None))
        return tool, tool_input, session.cwd

    def pending_request_ids(self) -> list[str]:
        return [rid for session in self._sessions.values() for rid in session.pending]

    async def disconnect(self, session_id: str) -> None:
        session = self._sessions.pop(session_id, None)
        if session is None:
            return
        # F3/R5: ending a session must durably deny any permission request
        # still open on it, same as interrupt()'s own deny-pending loop
        # above - otherwise a phone that replays this session's history
        # later sees a permission_request with no matching resolution and
        # reads it as still pending forever.
        for request_id in list(session.pending):
            session.resolve_permission(request_id, "deny", "Session ended before this was answered")
        # cancel_and_wait: cancel() only *schedules* cancellation - without
        # awaiting the task afterward, disconnect() can return (and a
        # test's event loop can close) while read_loop() is still pending,
        # which asyncio reports as "Task was destroyed but it is pending!"
        # and, if it was itself awaiting a queue .get(), sometimes a
        # "RuntimeError: Event loop is closed" from that coroutine being
        # garbage-collected after the loop is gone.
        await cancel_and_wait(session.reader_task)
        await cancel_and_wait(session.context_task)
        # The session is over for the person who ended it the moment it is announced. Stopping the CLI behind it can
        # take 5-15 s (it gets 5 s to finish on its own, then SIGTERM, then SIGKILL, and one busy with a turn or
        # tools does not exit on its own), so that is not waited on before telling the phone.
        session.end("disconnected")
        # None while connect() is still preparing the start; it sees the session is gone and starts nothing.
        if session.client is not None:
            await session.client.disconnect()

    def _release_old_cli(self, session: "_Session") -> None:
        """Lets go of a session whose `claude` process is too old for its model, without ending the session. That
        process keeps running the version it started with, so updating Claude Code does not reach it, and every
        further message would fail the same way. With it gone the next message resumes the session from its
        transcript (daemon._try_resume_sdk_session) in a new process, which runs whatever `claude` is installed
        by then."""
        self._in_background(self._drop_old_cli(session))

    def _in_background(self, work: Any) -> None:
        task = asyncio.create_task(work)
        self._release_tasks.add(task)
        task.add_done_callback(self._release_tasks.discard)

    @staticmethod
    async def _stop_client(session: "_Session") -> None:
        with contextlib.suppress(Exception):
            await session.client.disconnect()

    async def _drop_old_cli(self, session: "_Session") -> None:
        if self._sessions.get(session.session_id) is not session:
            return
        del self._sessions[session.session_id]
        for request_id in list(session.pending):
            session.resolve_permission(request_id, "deny", "Claude Code was too old to go on with this")
        session.retire()
        release_subscribers(session)
        await cancel_and_wait(session.reader_task)
        await cancel_and_wait(session.context_task)
        with contextlib.suppress(Exception):
            await session.client.disconnect()

    async def disconnect_all(self) -> None:
        """Daemon shutdown (companion/daemon.py's run()): every still-active
        session's reader_task must be cancelled and awaited before the
        process exits, or it's leaked - orphaned, pending, and destroyed by
        the interpreter with no one left to await it. discover_sessions()'s
        own snapshot is taken once up front since disconnect() mutates
        _sessions as it goes."""
        for session_id in self.discover_sessions():
            await self.disconnect(session_id)

    def get_cwd(self, session_id: str) -> Optional[str]:
        """U10 (R16): the working directory git_status/git_diff should
        run against for this session, or None if unknown (never raises -
        the daemon reports "no cwd known" rather than crashing an action)."""
        session = self._sessions.get(session_id)
        return session.cwd if session is not None else None

    def is_active(self, session_id: str) -> Optional[bool]:
        """For the Sessions screen's list_active_sessions snapshot
        (daemon.py) - disconnect() ends a session (_ended=True, a
        session_ended event) and removes it from _sessions; interrupt()
        (U5: turn-only) leaves both untouched, so a cancelled turn still
        reads as active here. None for an unknown session_id, distinct
        from False."""
        session = self._sessions.get(session_id)
        return None if session is None else not session._ended

    def emit_custom(self, session_id: str, type_: str, **data: Any) -> None:
        """U10: lets the daemon inject a result it computed itself (e.g. a
        git_status snapshot) into this session's own event stream, so it
        gets a proper sequenced event_id and rides the same relay
        caching/replay/mobile-listener path as everything else."""
        self._get(session_id).emit(type_, **data)

    async def subscribe(self, session_id: str) -> AsyncIterator[Event]:
        """Yield this session's normalized events as they occur, until the
        session ends or errors (then the generator returns, after draining
        anything already queued behind that terminal event - see
        drain_session_events's own docstring)."""
        session = self._get(session_id)
        async for event in drain_session_events(session):
            yield event

    def _get(self, session_id: str) -> "_Session":
        try:
            return self._sessions[session_id]
        except KeyError:
            raise KeyError(f"unknown SDK-owned session: {session_id}") from None


# What the API answers when the Claude Code CLI a session runs on is too old for the chosen model.
_CLI_TOO_OLD = re.compile(
    r"Claude Code (\d+(?:\.\d+)+) does not support this model; version (\d+(?:\.\d+)+) or newer is required"
)


def cli_too_old_message(text: Optional[str]) -> Optional[str]:
    """Plain words for the API's "this Claude Code is too old for the model" refusal, or None for any other text.
    The raw message tells the reader to update the desktop app, but a session runs on the `claude` command the
    companion found on this computer, which updating the desktop app does not touch."""
    match = _CLI_TOO_OLD.search(text or "")
    if match is None:
        return None
    have, need = match.groups()
    return (
        f"Claude Code on your computer ({have}) is too old for this model; {need} or newer is needed. "
        "Run `claude update` in a terminal on that computer, then send your message again."
    )


def _tool_error(text: str) -> dict:
    return {"content": [{"type": "text", "text": text}], "is_error": True}


def _message_content(text: str, attachments: Sequence[IncomingFile]) -> list[dict]:
    """The caption, then each `embed` picture as an image block, then a note with every saved file's path so
    Claude can open the originals and other files itself. Reads the pictures: call from a thread."""
    blocks: list[dict] = []
    if text:
        blocks.append({"type": "text", "text": text})
    for file in attachments:
        if file.role == "embed":
            data = base64.b64encode(Path(file.path).read_bytes()).decode("ascii")
            blocks.append({"type": "image", "source": {"type": "base64", "media_type": file.mime, "data": data}})
    blocks.append({"type": "text", "text": format_attachment_note(attachments)})
    return blocks


class _Session:
    """One SDK-owned session's mutable state: the SDK client, the shared
    event sequencer/queue, the outbound message stream driving the
    bidirectional connection, and the pending-approvals queue KTD1 calls
    for (respond_to_permission resolves a Future here, unblocking the
    can_use_tool callback the SDK is awaiting on)."""

    def __init__(
        self,
        session_id: str,
        *,
        rate_limit_estimator: RateLimitEstimator,
        permission_rules_path: Optional[str] = None,
        attachments: Optional[AttachmentStore] = None,
        reads_context: bool = True,
    ):
        self.session_id = session_id
        self.reads_context = reads_context
        self.permission_rules_path = permission_rules_path
        self.attachments = attachments
        self.sequencer = EventSequencer(session_id)
        self.events: asyncio.Queue[Event] = asyncio.Queue()
        # A plain string, or a list of content blocks for a message with attachments.
        self.outbound: asyncio.Queue[Any] = asyncio.Queue()
        self.pending: dict[str, asyncio.Future] = {}
        self.pending_details: dict[str, tuple[str, Any]] = {}
        self.tool_started_at: dict[str, float] = {}
        # When the conversation last moved (see _CONVERSATION_EVENT_TYPES): a thought's duration is the gap since then, so
        # one that follows a slow tool starts at the tool's result, not at its call.
        self.last_step_at = monotonic()
        self.housekeeping_tasks: set[str] = set()
        # Bug fix (user report): shared across every session this adapter
        # drives (see SDKAdapter.__init__'s own comment) - not this
        # session's own private tracker.
        self.rate_limit_estimator = rate_limit_estimator
        self.client: Any = None
        self.reader_task: Optional[asyncio.Task] = None
        self.context_task: Optional[asyncio.Task] = None
        self.cwd: Optional[str] = None
        self._ended = False
        # Subagents (the "Task" tool) that have started and not yet reported a terminal state. The CLI
        # reports the dispatching turn as finished (ResultMessage) while such a subagent is still
        # running; "waiting for input" must not be announced until both are done.
        self.active_tasks: set[str] = set()
        # The subtype of a finished turn whose "waiting_for_input" is being held back, until nothing is left running and
        # Claude has not gone on by itself.
        self.deferred_waiting: Optional[str] = None
        # When the last report about a background task arrived, and the timer that looks at a held-back "waiting for
        # input" again: once the tasks have been silent for too long, or when Claude did not go on after the last.
        self.last_task_report = monotonic()
        self._held_wait_timer: Optional[asyncio.TimerHandle] = None
        # The last turn is over as far as the phone knows, so it has to be told when Claude starts one by itself.
        self.turn_over = True
        # A message arrived while a turn ran. Claude may have read it then, or have left it for a turn of its own.
        self.message_left = False
        # Called once when a turn fails because the CLI under this session is too old, so the adapter can let go
        # of that process (see SDKAdapter._release_old_cli).
        self.on_cli_too_old: Optional[Callable[[], None]] = None
        # Called when reading from the CLI failed, so the adapter can stop a process that may still be running.
        self.on_crashed: Optional[Callable[[], None]] = None
        # Whether this process took over an earlier conversation: its token totals then start from that one's.
        self.resumed = False
        # The whole percents last sent as estimates, by window.
        self.sent_estimates: dict[str, int] = {}

    def retire(self) -> None:
        """Stops this session's own bookkeeping without announcing that it ended: its conversation goes on, in a
        new process, the next time a message for it arrives."""
        self._ended = True
        self.active_tasks.clear()
        self._drop_held_wait()

    def emit(self, type_: str, **data: Any) -> Event:
        event = self.sequencer.emit(type_, **data)
        if type_ in _CONVERSATION_EVENT_TYPES:
            self.last_step_at = monotonic()
        self.events.put_nowait(event)
        return event

    def end(self, reason: str) -> None:
        """Emit `session_ended` at most once - interrupt(), disconnect(),
        and a natural end-of-stream in read_loop can all reach here."""
        if self._ended:
            return
        self._ended = True
        self.active_tasks.clear()
        self._drop_held_wait()
        self.emit("session_ended", reason=reason)

    async def prompt_stream(self):
        """The AsyncIterable prompt the SDK's bidirectional streaming
        client consumes (KTD1) - each item is written verbatim as a JSON
        line to the CLI subprocess's stdin, so the shape must match the
        SDK's own streaming user-message format exactly."""
        while True:
            content = await self.outbound.get()
            yield {
                "type": "user",
                "session_id": "",
                "message": {"role": "user", "content": content},
                "parent_tool_use_id": None,
            }

    async def can_use_tool(self, tool_name: str, tool_input: dict, context: Any):
        """The KTD1 callback: block until `respond_to_permission` resolves
        the Future for this request, then translate the decision into the
        SDK's PermissionResultAllow/Deny.

        Each Allow covers one request: allowing `Bash` once must not let a
        later, different command run unasked. What the user chose to
        repeat is a project rule instead (permission_rules.py), checked
        first and never for a call on the never-allow list. A rule hit is
        still emitted, marked `auto_approved` and `judged_by: "rule"`, so
        the feed shows what ran.

        The session's chosen native permission mode decides which calls
        reach this callback at all; nothing else here judges a call."""
        request_id = getattr(context, "tool_use_id", None) or str(uuid4())
        eligible = await asyncio.to_thread(permission_rules.is_rule_eligible, tool_name, tool_input, self.cwd)
        if eligible and self.permission_rules_path is not None:
            if await asyncio.to_thread(
                permission_rules.matches, tool_name, tool_input, self.cwd, self.permission_rules_path
            ):
                self.emit(
                    "permission_request",
                    request_id=request_id,
                    tool=tool_name,
                    input=tool_input,
                    auto_approved=True,
                    judged_by="rule",
                    rule_eligible=True,
                )
                return PermissionResultAllow()

        decision, message = await self._ask(request_id, tool_name, tool_input, rule_eligible=eligible)
        if decision == "allow" and _is_structured_question(tool_input) and message:
            # A structured-choice tool call can't be "allowed" through in
            # the normal sense: allowing it just lets the real tool run,
            # and this is a headless SDK session with no interactive
            # terminal for it to read an answer from - it would come back
            # empty. The deny-reason message is the only channel this
            # callback has for returning free-form text to Claude, so the
            # phone's chosen option rides back through it instead. Gated on
            # decision == "allow" specifically - a real deny-with-reason on
            # a structured question (message set, decision == "deny") must
            # fall through to the plain deny path below with its own
            # message intact, not get misread as an answered question.
            return PermissionResultDeny(message=f"User answered: {message}")
        if decision == "allow":
            return PermissionResultAllow()
        return PermissionResultDeny(message=message or "denied by user")

    async def _ask(self, request_id: str, tool_name: str, tool_input: Any, *, rule_eligible: bool) -> tuple[str, str]:
        """Shows the phone a permission card and waits for its (decision, message)."""
        future: asyncio.Future = asyncio.get_event_loop().create_future()
        self.pending[request_id] = future
        self.pending_details[request_id] = (tool_name, tool_input)
        self.emit(
            "permission_request", request_id=request_id, tool=tool_name, input=tool_input, rule_eligible=rule_eligible
        )
        try:
            return await future
        except asyncio.CancelledError:
            # Claude took the question back (it gave up on that tool call), so the card on the phone goes too.
            if self.pending.pop(request_id, None) is not None:
                self.pending_details.pop(request_id, None)
                self.emit("permission_resolved", request_id=request_id, decision="deny", message="No longer needed")
            raise

    # -- send_to_phone ------------------------------------------------------------------------------------------

    def afk_server(self) -> Any:
        @tool(
            SEND_TO_PHONE,
            _SEND_TO_PHONE_DESCRIPTION,
            {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "The file to send."},
                    "caption": {"type": "string", "description": "A short note shown with the file."},
                },
                "required": ["path"],
            },
        )
        async def send_to_phone(args: dict) -> dict:
            return await self.send_to_phone(args)

        return create_sdk_mcp_server(AFK_SERVER, tools=[send_to_phone])

    def _readable_without_asking(self, real_path: str) -> bool:
        """Inside the project or this session's attachments folder, after following every symlink: the places
        the session can read anyway."""
        roots = []
        if self.cwd:
            roots.append(os.path.realpath(self.cwd))
        if self.attachments is not None:
            with contextlib.suppress(ValueError):
                roots.append(os.path.realpath(self.attachments.session_dir(self.session_id)))
        return any(real_path == root or real_path.startswith(root.rstrip(os.sep) + os.sep) for root in roots)

    async def send_to_phone(self, args: dict) -> dict:
        """Copies a file into the session's `outgoing/` folder and announces it with a stored `file_offer` event;
        the phone downloads it later by offer id. The copy is what the phone gets, so edits made after this call
        don't change it."""
        raw_path, caption = args.get("path"), args.get("caption")
        if not isinstance(raw_path, str) or not raw_path.strip():
            return _tool_error("Give the path of the file to send.")
        if not isinstance(caption, str) or not caption.strip():
            caption = None
        if self.attachments is None:
            return _tool_error("Sending files to the phone is not available in this session.")
        expanded = os.path.expanduser(raw_path)
        if not os.path.isabs(expanded) and self.cwd:
            expanded = os.path.join(self.cwd, expanded)
        real_path = os.path.realpath(expanded)
        try:
            info = await asyncio.to_thread(os.stat, real_path)
        except OSError:
            return _tool_error(f"Not sent: {raw_path} does not exist.")
        if stat.S_ISDIR(info.st_mode):
            return _tool_error(f"Not sent: {raw_path} is a folder. Send a file, or make an archive of the folder first.")
        if not stat.S_ISREG(info.st_mode):
            return _tool_error(f"Not sent: {raw_path} is not a regular file.")
        if info.st_size > MAX_FILE_BYTES:
            return _tool_error(f"Not sent: {raw_path} is over 100 MB, the most the phone can receive.")

        if not self._readable_without_asking(real_path):
            request_id = f"send-{uuid4().hex}"
            # The resolved path, so the card shows the file that would actually leave, not a symlink's name.
            decision, message = await self._ask(request_id, SEND_TO_PHONE, {"path": real_path}, rule_eligible=False)
            if decision != "allow":
                said = f" They said: {message}" if message else ""
                return _tool_error(f"Not sent: the user declined sending {raw_path} to the phone.{said}")

        name = os.path.basename(real_path)
        try:
            kept = await asyncio.to_thread(self.attachments.save_outgoing, self.session_id, real_path, name=name)
        except FileTooLarge:
            return _tool_error(f"Not sent: {raw_path} is over 100 MB, the most the phone can receive.")
        except (OSError, ValueError) as exc:
            logger.warning("send_to_phone could not copy a file (%s)", type(exc).__name__)
            return _tool_error(f"Not sent: {raw_path} could not be read.")
        self.emit(
            "file_offer",
            offer_id=kept.offer_id,
            name=kept.name,
            mime=kept.mime,
            size=kept.size,
            sha256=kept.sha256,
            kind=attachment_kind(kept.mime),
            caption=caption,
        )
        logger.info("send_to_phone offered %s: %d bytes", kept.offer_id, kept.size)
        return {
            "content": [
                {
                    "type": "text",
                    "text": f"Sent {kept.name} ({kept.size} bytes) to the user's phone. It appears in the chat, "
                    "where they can open or save it.",
                }
            ]
        }

    def settle_pending_for_mode(self, mode: str) -> None:
        """A mode change reaches only the requests that come after it, but someone who switches to a mode that would
        have allowed what is waiting expects it to go ahead: allow those requests now. A question for the user is
        never answered on their behalf, and an edit "Accept edits" would still ask about (outside the project, or to
        a file that decides what runs next) stays on the phone."""
        for request_id, (tool_name, tool_input) in list(self.pending_details.items()):
            if _is_structured_question(tool_input):
                continue
            accepted_edit = tool_name in EDIT_TOOLS and is_ordinary_edit(tool_input, self.cwd)
            if mode == "bypassPermissions" or (mode == "acceptEdits" and accepted_edit):
                self.resolve_permission(request_id, "allow")

    def resolve_permission(self, request_id: str, decision: str, message: str = "") -> None:
        future = self.pending.pop(request_id, None)
        self.pending_details.pop(request_id, None)
        if future is None:
            raise KeyError(f"no pending permission request: {request_id}")
        if future.done():
            return  # taken back a moment ago; `_ask` says so
        future.set_result((decision, message))
        # U1 (connection-resilience plan): the one call site every
        # resolution path shares - respond_to_permission and interrupt()'s
        # deny-pending loop both land here - so both get durable recording
        # for free, symmetric with permission_request's own auto_approved
        # self-documenting shape.
        self.emit("permission_resolved", request_id=request_id, decision=decision, message=message)

    async def read_loop(self) -> None:
        try:
            async for message in self.client.receive_messages():
                self._handle_message(message)
                if isinstance(message, ResultMessage):
                    await self._emit_context_usage()
            self.end("completed")
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # SDK/subprocess crash - surface, don't go quiet
            logger.warning("SDK-owned session %s crashed: %s", self.session_id, exc)
            for request_id in list(self.pending):
                self.resolve_permission(request_id, "deny", "Claude Code stopped before this was answered")
            self.emit("error", message=str(exc))
            # Code-review fix (P1): previously only the normal-completion
            # path below called self.end("completed") - this branch left
            # `_ended` False forever, so is_active() reported True forever,
            # the session stayed in SDKAdapter._sessions, and any reconnect
            # attempt for this session_id was permanently blocked by
            # connect()'s "already connected" guard until a full daemon
            # restart. "crashed" is a distinct reason (mirroring
            # disconnect()'s own "disconnected") so a durable session_ended
            # event still records how this session actually stopped.
            self.end("crashed")
            if self.on_crashed is not None:
                self.on_crashed()

    async def _emit_context_usage(self) -> None:
        """Polled once when the session connects and once per completed turn (ResultMessage), not on every
        message: mid-turn the number is still moving, matching when the CLI's own /context command would read
        it. Best-effort: a disconnected client, or a test double that doesn't implement get_context_usage,
        must never crash the read loop over what's a nice-to-have status update. Skipped where the reading would
        be billed (see `context_reading_is_free`): the meter is then absent rather than costly."""
        if self._ended or not self.reads_context:
            return
        try:
            usage = await self.client.get_context_usage()
        except Exception as exc:
            logger.debug("context usage poll failed for %s: %s", self.session_id, exc)
            return
        self.emit(
            "context_usage",
            total_tokens=usage.get("totalTokens"),
            max_tokens=usage.get("maxTokens"),
            percentage=usage.get("percentage"),
            is_auto_compact_enabled=usage.get("isAutoCompactEnabled"),
            auto_compact_threshold=usage.get("autoCompactThreshold"),
            model=usage.get("model"),
        )

    def _announce_turn_finished(self, subtype: str) -> None:
        """A turn ended cleanly: "waiting for input" now, or later when Claude may yet go on by itself. It does so
        when a task it started ends, and for a message that it left for a turn of its own."""
        self.turn_over = True
        message_left, self.message_left = self.message_left, False
        if self.active_tasks:
            self.deferred_waiting = subtype
            self._look_at_held_wait_in(STALE_TASK_SECONDS)
            # Without this the phone cannot tell Claude working on from everyone waiting for the task.
            self.emit("task_update", phase="turn_ended")
        elif message_left:
            self.deferred_waiting = subtype
            self._look_at_held_wait_in(CARRY_ON_SECONDS)
        else:
            self.deferred_waiting = None
            self.emit("waiting_for_input", subtype=subtype)

    def _task_started(self, task_id: str) -> None:
        self.active_tasks.add(task_id)
        self.last_task_report = monotonic()

    def _task_ended(self, task_id: str) -> None:
        self.active_tasks.discard(task_id)
        self.last_task_report = monotonic()
        if self.deferred_waiting is not None and not self.active_tasks:
            self._look_at_held_wait_in(CARRY_ON_SECONDS)

    def _turn_started(self) -> None:
        """The CLI opened a turn. After a message from the phone that is no news. Otherwise Claude goes on by itself,
        because a task it started is done or a message sent during the last turn was left for a turn of its own. The
        wait held back for the turn before is then moot: this one announces its own end, and the old wait would be
        taken for it."""
        self._drop_held_wait()
        self.last_step_at = monotonic()  # the wait for a task was no thinking
        if self.turn_over:
            self.turn_over = False
            self.emit("task_update", phase="turn_started")

    def _drop_held_wait(self) -> None:
        self.deferred_waiting = None
        self._cancel_held_wait_timer()

    def _look_at_held_wait_in(self, delay: float) -> None:
        self._cancel_held_wait_timer()
        self._held_wait_timer = asyncio.get_running_loop().call_later(delay, self._look_at_held_wait)

    def _cancel_held_wait_timer(self) -> None:
        if self._held_wait_timer is not None:
            self._held_wait_timer.cancel()
            self._held_wait_timer = None

    def _look_at_held_wait(self) -> None:
        """Announces a held-back "waiting for input" when nothing is left running. A task whose end was never reported
        (its report was lost, or the CLI never sent one) would hold it back for good, leaving the session reading as
        working for ever, so once no task has reported anything for STALE_TASK_SECONDS they are treated as over."""
        self._held_wait_timer = None
        if self.deferred_waiting is None:
            return
        silent_for = monotonic() - self.last_task_report
        if self.active_tasks and silent_for < STALE_TASK_SECONDS:
            self._look_at_held_wait_in(STALE_TASK_SECONDS - silent_for)
            return
        if self.active_tasks:
            self._give_up_on_silent_tasks(silent_for)
        subtype, self.deferred_waiting = self.deferred_waiting, None
        self.emit("waiting_for_input", subtype=subtype)

    def _give_up_on_silent_tasks(self, silent_for: float) -> None:
        logger.warning(
            "session %s: no report from %d background task(s) for %.0f s - treating them as finished",
            self.session_id, len(self.active_tasks), silent_for,
        )
        for task_id in sorted(self.active_tasks):
            self.emit("task_update", phase="notification", task_id=task_id, status="expired")
        self.active_tasks.clear()

    def _handle_message(self, message: Any) -> None:
        if getattr(message, "parent_tool_use_id", None) is None:
            self._forward_message(message)
            return
        # What a subagent does goes on beside Claude's own thinking, so it does not start the next thought's time over.
        last_step_at = self.last_step_at
        self._forward_message(message)
        self.last_step_at = last_step_at

    def _forward_message(self, message: Any) -> None:
        if isinstance(message, AssistantMessage):
            # A subagent answers Claude, not the user. Sent on, its words would read as Claude's own, and the phone
            # takes a reply as proof that a question still waiting for the user was answered.
            is_claudes_own = message.parent_tool_use_id is None
            if is_claudes_own:
                # A turn is running, whether or not the CLI said that it opened one.
                self._drop_held_wait()
            for block in message.content:
                if isinstance(block, ThinkingBlock):
                    if is_claudes_own:
                        self.emit(
                            "thought",
                            text=trim_thought_text(block.thinking),
                            duration_ms=(monotonic() - self.last_step_at) * 1000,
                        )
                elif isinstance(block, TextBlock):
                    # The raw refusal is also the failed turn's error, which says it in plain words.
                    if is_claudes_own and cli_too_old_message(block.text) is None:
                        self.emit("assistant_message", text=block.text)
                elif isinstance(block, ToolUseBlock):
                    self.tool_started_at[block.id] = monotonic()
                    self.emit(
                        "tool_call",
                        tool_use_id=block.id,
                        tool=block.name,
                        input=block.input,
                        **_parent_field(message.parent_tool_use_id),
                    )
                elif isinstance(block, ToolResultBlock):
                    self._handle_tool_result(block, message.parent_tool_use_id)
        elif isinstance(message, UserMessage):
            # The SDK parses a tool's result into a user-type message, so this is where results reach us. A
            # plain-text user message (an echoed prompt) is a string and carries no result blocks.
            if isinstance(message.content, list):
                for block in message.content:
                    if isinstance(block, ToolResultBlock):
                        self._handle_tool_result(block, message.parent_tool_use_id)
        elif isinstance(message, ResultMessage):
            if message.is_error:
                self.turn_over = True
                too_old = cli_too_old_message(message.result)
                self.emit("error", message=too_old or message.result or f"turn ended with error: {message.subtype}")
                if too_old is not None and self.on_cli_too_old is not None:
                    self.on_cli_too_old()
            else:
                self._announce_turn_finished(message.subtype)
            # Bug fix (user report): this turn's own token usage, recorded
            # regardless of is_error - a failed turn still spent tokens
            # getting there. See rate_limit_estimator.py's own docstring
            # for why this exists.
            self.rate_limit_estimator.record_turn_usage(
                message.model_usage, session_id=self.session_id, resumed=self.resumed
            )
            self._emit_rate_limit_estimates()
        elif isinstance(message, RateLimitEvent):
            self._handle_rate_limit(message)
        elif isinstance(message, SystemMessage) and message.subtype == "init":
            self._turn_started()
        elif getattr(message, "task_id", None) in self.housekeeping_tasks:
            # Later messages name the task but not its type.
            if isinstance(message, TaskNotificationMessage):
                self.housekeeping_tasks.discard(message.task_id)
        # A subagent or background command keeps running after the turn that started it has ended. These four messages
        # are the CLI's reports on it; with them the phone knows what is still running, and stop_task() has something
        # to stop.
        elif isinstance(message, TaskStartedMessage):
            if getattr(message, "task_type", None) in _HOUSEKEEPING_TASK_TYPES:
                self.housekeeping_tasks.add(message.task_id)
                return
            self._task_started(message.task_id)
            started_fields = {}
            # claude-agent-sdk is allowed from 0.2.0, whose task-start message has no task_type; the key is left out
            # rather than sent as a null placeholder.
            task_type = getattr(message, "task_type", None)
            if task_type is not None:
                started_fields["task_type"] = task_type
            self.emit(
                "task_update",
                phase="started",
                task_id=message.task_id,
                description=message.description,
                tool_use_id=message.tool_use_id,
                **started_fields,
            )
        elif isinstance(message, TaskProgressMessage):
            self.last_task_report = monotonic()
            self.emit(
                "task_update",
                phase="progress",
                task_id=message.task_id,
                description=message.description,
                tool_use_id=message.tool_use_id,
            )
            # Bug fix (user report): a periodic progress tick is exactly
            # when a token-hungry subagent's usage would otherwise go
            # unnoticed until it finally finishes - record and re-estimate
            # here too, not only at the notification below.
            self.rate_limit_estimator.record_task_usage(
                message.task_id, message.usage, session_id=self.session_id
            )
            self._emit_rate_limit_estimates()
        elif isinstance(message, TaskUpdatedMessage):
            self.emit(
                "task_update",
                phase="updated",
                task_id=message.task_id,
                status=message.status,
            )
            if message.status in TERMINAL_TASK_STATUSES:
                self._task_ended(message.task_id)
        elif isinstance(message, TaskNotificationMessage):
            # The authoritative "this task is over" signal - stop_task()'s
            # own docstring says a stopped task always reports here with
            # status 'stopped'; a naturally-finished one reports 'completed'
            # or 'failed'. All three are terminal (claude_agent_sdk's own
            # TERMINAL_TASK_STATUSES agrees, though that frozenset also
            # includes TaskUpdatedMessage's 'killed', not reachable from
            # this message type).
            self.emit(
                "task_update",
                phase="notification",
                task_id=message.task_id,
                status=message.status,
                summary=message.summary,
                tool_use_id=message.tool_use_id,
            )
            # The task_update above goes out first, so the held "waiting for input" lands after it.
            self._task_ended(message.task_id)
            # Bug fix (user report): this task's final usage total - see
            # record_task_usage's own docstring for why only the delta
            # since the last progress tick (if any) actually gets added.
            self.rate_limit_estimator.record_task_usage(
                message.task_id, message.usage, session_id=self.session_id
            )
            self._emit_rate_limit_estimates()

    def _emit_rate_limit_estimates(self) -> None:
        """Bug fix (user report): a fresh guess for every window with
        enough real history to extrapolate from, sent right after new
        token usage was just recorded - see rate_limit_estimator.py's own
        module docstring for what this can and can't do. A window with no
        real reading yet, or only one (nothing to calibrate a slope from),
        is silently skipped rather than guessing at it - see estimate()'s
        own docstring for why None isn't "assume zero"."""
        for rate_limit_type in self.rate_limit_estimator.calibrated_types():
            utilization = self.rate_limit_estimator.estimate(rate_limit_type)
            if utilization is None:
                continue
            # The phone shows whole percents, and every event stored pushes an older one out of the session's window.
            percent = round(utilization * 100)
            if self.sent_estimates.get(rate_limit_type) == percent:
                continue
            self.sent_estimates[rate_limit_type] = percent
            self.emit("rate_limit_estimate", rate_limit_type=rate_limit_type, utilization=utilization)

    def _handle_rate_limit(self, message: RateLimitEvent) -> None:
        # Pushed by the CLI only on a status transition (e.g.
        # allowed -> allowed_warning), one window (five_hour/seven_day/...)
        # per event - there's no on-demand "get current usage" call, so the
        # phone only ever learns what's changed since this session started,
        # not necessarily every window's live state. `utilization` is
        # nullable in the CLI's own payload (claude_agent_sdk's parser reads
        # it as `info.get("utilization")` with no default) - a null here
        # means the CLI itself didn't report a percentage for this
        # transition, not a bug on this side. Logged at info level (fires
        # rarely - only on an actual status transition) so a real payload
        # can be inspected without needing debug logging enabled.
        info = message.rate_limit_info
        logger.info("rate_limit_event for %s: %r", self.session_id, info.raw)
        self.emit(
            "rate_limit",
            rate_limit_type=info.rate_limit_type,
            status=info.status,
            utilization=info.utilization,
            resets_at=info.resets_at,
            overage_status=info.overage_status,
            overage_resets_at=info.overage_resets_at,
            raw=info.raw,
        )
        # Bug fix (user report): a real reading always wins - recalibrates
        # (or starts calibrating) this window's own estimate from here.
        # Skipped when rate_limit_type itself is nullable-and-null in the
        # CLI's own payload - nothing to calibrate for a window we don't
        # even know the identity of.
        if info.rate_limit_type is not None:
            self.sent_estimates.pop(info.rate_limit_type, None)
            self.rate_limit_estimator.record_real_reading(info.rate_limit_type, info.utilization)

    def _handle_tool_result(self, block: ToolResultBlock, parent_tool_use_id: Optional[str] = None) -> None:
        started_at = self.tool_started_at.pop(block.tool_use_id, None)
        duration_ms = (monotonic() - started_at) * 1000 if started_at is not None else None
        self.emit(
            "tool_result",
            tool_use_id=block.tool_use_id,
            content=truncate_tool_result_content(block.content),
            is_error=bool(block.is_error),
            duration_ms=duration_ms,
            **_parent_field(parent_tool_use_id),
        )
