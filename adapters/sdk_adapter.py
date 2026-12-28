"""The adapter for Claude sessions the companion starts itself, through the Claude Agent SDK's streaming client, with
full remote control.

A tool call that needs an answer reaches the phone through `can_use_tool`: only that callback can carry a decision
back from another device. `permission_prompt_tool_name`, the SDK's other way, excludes it.

Everything the SDK reports becomes an event of the shared model (events.py) before the relay or the phone sees it.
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
from collections import deque
from collections.abc import Callable, Mapping, Sequence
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
    PermissionUpdate,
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

from .. import login_identity, permission_rules, secrets_guard
from ..attachments import (
    MAX_FILE_BYTES,
    AttachmentStore,
    FileTooLarge,
    IncomingFile,
    attachment_kind,
    format_attachment_note,
    message_echo,
)
from ..auto_approve import is_ordinary_edit
from ..rate_limit_estimator import RateLimitEstimator
from ..session_registry import DEFAULT_SESSION_REGISTRY_PATH
from ..shown_calls import CHANGED_MEANWHILE, PLAN_TOOL, QUESTION_TOOL, THEN, beside, is_an_answer_to, shown_input
from .base import OwnSessions, cancel_and_wait, release_subscribers
from .cli_support import (
    THOUGHT_SUMMARY_ARGS,
    SessionStartError,
    ThoughtSummarySupport,
    exited_before_answering,
    reason_of,
)
from .events import Event, EventSequencer, shorten_tool_input, truncate_tool_result_content

logger = logging.getLogger(__name__)

ClientFactory = Callable[[ClaudeAgentOptions], Any]
# The most characters one message of the CLI may have. The SDK ends the session at a longer one, and its own limit of 1 MB is
# less than a screenshot: the CLI writes a file Claude opened as base64 and twice, and the API takes files up to 32 MB.
_MAX_CLI_MESSAGE_CHARS = 128 * 1024 * 1024

# (cli_path, the session's environment, its working directory) -> whether that CLI takes THOUGHT_SUMMARY_ARGS. Called
# from a thread.
SummarySupportCheck = Callable[[Optional[str], dict[str, str], Optional[str]], bool]

# The tools Accept edits mode allows without asking, for a file in the project.
EDIT_TOOLS = frozenset({"Edit", "Write", "MultiEdit", "NotebookEdit"})
# How long to wait for the CLI to confirm a change to a running session. Without a bound, one that does not answer
# would hold the action for ever.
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
# later; for a message it left for a turn of its own that takes about half a second. A held-back "waiting for input"
# waits this long for it: announced in between, it would tell the user, and send a notification, that Claude is waiting
# for them while it is already at work again.
CARRY_ON_SECONDS = 1.0

_ANTHROPIC_API_HOST = "api.anthropic.com"


def context_reading_is_free(session_env: dict[str, str]) -> bool:
    """Whether `get_context_usage` is answered by Anthropic's free token-counting endpoint. Another provider may have
    none, and then the CLI answers a context reading by sending real requests carrying every tool definition (about 26k
    input tokens each time). The session's own environment wins over the companion's, as it does for the CLI it
    starts."""
    env = {**os.environ, **session_env}
    if login_identity.uses_other_provider(env):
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


class SDKAdapter(OwnSessions):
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
        super().__init__()
        # A substituted client runs no CLI, so by default there is none whose version could be asked for.
        if supports_thought_summaries is None and client_factory is None:
            supports_thought_summaries = ThoughtSummarySupport()
        self._supports_thought_summaries = supports_thought_summaries
        self._client_factory: ClientFactory = client_factory or (lambda options: ClaudeSDKClient(options))
        self._default_cwd = os.path.realpath(cwd) if cwd else None
        # Where "always allow in this project" rules are kept. None turns rule matching off (tests that don't
        # exercise rules never read the user's real file).
        self.permission_rules_path = permission_rules_path
        # Whether saved rules may answer in this session. Set by the daemon; asked from a thread.
        self.rules_answer: Callable[[str], bool] = lambda session_id: True
        # The daemon's config database, whose credentials sessions are told not to read.
        self.config_path = DEFAULT_SESSION_REGISTRY_PATH
        # Creates a session's folder for files from the phone and returns it (blocking I/O). The folder goes in
        # the session's `add_dirs`, so Claude reads those files without a permission prompt. None leaves
        # `add_dirs` empty.
        self.session_attachments_dir = session_attachments_dir
        # Where `send_to_phone` keeps the copies it offers. None leaves the tool off: there would be nowhere to
        # keep them.
        self.attachments = attachments
        # Held so a release in progress is not garbage-collected before it finishes.
        self._release_tasks: set[asyncio.Task] = set()
        # One for all sessions: they draw on the same account's limits.
        self._rate_limit_estimator = RateLimitEstimator()

    async def connect(
        self,
        session_id: str,
        *,
        cwd: Optional[str] = None,
        model: Optional[str] = None,
        permission_mode: Optional[str] = None,
        resume: Optional[str] = None,
        cli_path: Optional[str] = None,
        cli_env: Optional[dict[str, str]] = None,
        client_request_id: Optional[str] = None,
        read_context: bool = True,
        fork: bool = False,
        more_dirs: Sequence[Path] = (),
        settings: Optional[str] = None,
        allowed_tools: Sequence[str] = (),
        tools_file: Optional[str] = None,
        account: Optional[Mapping[str, str]] = None,
    ) -> None:
        """`account` goes out with session_started: what the phone calls the account the session runs on. `tools_file`
        names MCP servers beside this app's own. With `fork` the session begins as a copy of the conversation `resume`
        names, which can also be a file, and goes on under its own id. `more_dirs` can be read without asking."""
        # One that crashed or ended may be started again under its id; only a live one stands in the way.
        existing = self._sessions.get(session_id)
        if existing is not None and not existing._ended:
            raise ValueError(f"session already connected: {session_id}")

        cli_env = cli_env if cli_env is not None else {}
        session = _Session(
            session_id,
            rate_limit_estimator=self._rate_limit_estimator,
            permission_rules_path=self.permission_rules_path,
            rules_answer=lambda: self.rules_answer(session_id),
            attachments=self.attachments,
            # A reading sends the whole conversation to the service to be counted, which `read_context=False` rules out
            # for a chat that this login has not been given.
            reads_context=read_context and context_reading_is_free(cli_env),
            permission_mode=permission_mode,
        )
        # Symlinks resolved, because the CLI writes the resolved path into its transcript (macOS /tmp becomes
        # /private/tmp), and history.py finds a session's transcript by comparing the two.
        resolved_cwd = os.path.realpath(cwd) if cwd else self._default_cwd
        session.cwd = resolved_cwd
        self._sessions[session_id] = session
        if existing is not None:
            release_subscribers(existing)
        # None for `model` or `permission_mode` leaves the CLI's own default. The permission mode alone decides which
        # tool calls ask: `can_use_tool` adds no policy of this app's.
        #
        # `resume` is a session id: that session goes on from its transcript under the same id, as the SDK only makes a
        # new one with `fork_session`.
        #
        # `cli_env` must be a dict, never None: the SDK unpacks `env` into the child's environment.
        add_dirs: list[Path] = list(more_dirs)
        if self.session_attachments_dir is not None:
            try:
                add_dirs.append(await asyncio.to_thread(self.session_attachments_dir, session_id))
            except Exception:
                # The session still starts; only files sent from the phone would then need a permission prompt.
                logger.warning("could not create the attachments folder for %s", session_id, exc_info=True)
        mcp_servers: dict[str, Any] = {}
        allowed = list(allowed_tools)
        if self.attachments is not None:
            mcp_servers[AFK_SERVER] = session.afk_server()
            allowed.append(SEND_TO_PHONE_TOOL)
        extra_args = await self._thought_summary_args(cli_path, cli_env, session.cwd)
        if tools_file is not None:
            extra_args["mcp-config"] = tools_file
        if self._sessions.get(session_id) is not session:
            logger.info("session %s was ended before its CLI was started", session_id)
            return
        options = ClaudeAgentOptions(
            # Claude Code's own prompt, as in a terminal. With none given the SDK passes an empty one in its place, and
            # Claude then works without its coding and safety instructions.
            system_prompt={"type": "preset", "preset": "claude_code"},
            cwd=session.cwd,
            add_dirs=add_dirs,
            mcp_servers=mcp_servers,
            allowed_tools=allowed,
            settings=settings,
            disallowed_tools=secrets_guard.deny_rules(self.config_path),
            model=model,
            permission_mode=permission_mode,
            can_use_tool=session.can_use_tool,
            resume=resume,
            fork_session=fork,
            # Makes the CLI file its transcript under this id. Without it the CLI invents one, and history.py finds
            # nothing under ours. Not together with a plain `resume`, which the SDK forbids and which keeps the id.
            session_id=session_id if resume is None or fork else None,
            cli_path=cli_path,
            env=cli_env,
            extra_args=extra_args,
            max_buffer_size=_MAX_CLI_MESSAGE_CHARS,
            stderr=session.said.append,
        )
        session.on_cli_too_old = lambda: self._release_old_cli(session)
        session.on_stream_over = lambda: self._in_background(self._stop_client(session))
        session.resumed = resume is not None

        try:
            await self._start_client(session, options)
        except BaseException as exc:
            said = reason_of(session.said) if isinstance(exc, Exception) and exited_before_answering(exc) else ""
            # Left registered, a session that never started would refuse every later attempt under its id as already
            # connected.
            if self._sessions.get(session_id) is session:
                if isinstance(exc, Exception):
                    session.emit("error", message=said or str(exc))
                del self._sessions[session_id]
                session.retire()
                release_subscribers(session)
            if said:
                raise SessionStartError(said) from exc
            raise
        # The phone can end the session while the client is still connecting (every action is a task of its own). It is
        # then gone from `_sessions`, and going on would leave a reader and a CLI nobody can stop.
        if self._sessions.get(session_id) is not session:
            logger.info(
                "connect() for %s lost a race with a concurrent disconnect() - backing out", session_id
            )
            with contextlib.suppress(Exception):
                await session.client.disconnect()
            return
        # `mode` is how the phone tells a session it can control from one it only watches.
        session.emit(
            "session_started",
            mode="sdk_owned",
            cwd=session.cwd,
            model=model,
            permission_mode=permission_mode,
            # How the phone that asked knows its new session. Comparing folders would not do: `cwd` has its symlinks
            # resolved. None when no phone asked (a resume).
            client_request_id=client_request_id,
            **(account or {}),
        )
        session.reader_task = asyncio.create_task(session.read_loop())
        # One reading as soon as the session is up, so the phone's context meter shows before the first turn
        # ends; a resumed session can already be far into its window.
        session.read_context_usage()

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
                not THOUGHT_SUMMARY_ARGS.keys() & options.extra_args.keys()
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
        session.said.clear()
        others = {name: value for name, value in options.extra_args.items() if name not in THOUGHT_SUMMARY_ARGS}
        session.client = self._client_factory(replace(options, extra_args=others))
        await session.client.connect(session.prompt_stream())

    async def send_message(
        self,
        session_id: str,
        text: str,
        attachments: Sequence[IncomingFile] = (),
        *,
        client_action_id: Optional[str] = None,
        echo: bool = True,
    ) -> None:
        """`echo=False` is for a message the phone has been told of already."""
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
        if echo:
            session.emit("user_message", **message_echo(text, attachments, client_action_id))
        await session.outbound.put(content)

    async def interrupt(self, session_id: str) -> None:
        """Cancels the turn under way. The session stays open; ending it is `disconnect`."""
        session = self._sessions.get(session_id)
        if session is None:
            # The user ended the session at the same moment, and that action ran first. Nothing left to cancel.
            return
        # `interrupt` does not settle a permission question that is still open, and the CLI would then report the turn
        # as failed (error_during_execution) instead of cancelled. So those are denied first.
        for request_id in list(session.pending):
            session.resolve_permission(request_id, "deny", "Session interrupted before this was answered")
        session.cancel_requested = not session.turn_over
        await session.client.interrupt()

    async def compact(self, session_id: str) -> None:
        """Has the CLI compact the conversation now. The SDK has no control request for it, so this sends the
        "/compact" command, which the CLI takes itself. It goes straight to `outbound`, so that it does not show up in
        the chat as something the user said."""
        session = self._get(session_id)
        await session.outbound.put("/compact")

    async def set_session_permission_mode(self, session_id: str, mode: str) -> bool:
        """Changes a running session's permission mode through the SDK's control request, without a reconnect. False
        when it did not take effect: the session is unknown, the CLI did not answer in time, or the user ended the
        session at the same moment, which the SDK reports as CLIConnectionError."""
        session = self._sessions.get(session_id)
        if session is None:
            return False
        before = session.mode
        # It says nothing when it is in that mode already.
        session.unconfirmed_mode = mode if mode != before else None
        try:
            await asyncio.wait_for(
                session.client.set_permission_mode(mode), timeout=_LIVE_CONTROL_REQUEST_TIMEOUT_SECONDS
            )
        except CLIConnectionError:
            logger.info(
                "set_session_permission_mode for %s raced a concurrent end_session and lost - client already disconnected",
                session_id,
            )
            session.unconfirmed_mode = None
            return False
        except asyncio.TimeoutError:
            logger.warning("set_session_permission_mode for %s timed out waiting on the CLI subprocess", session_id)
            session.unconfirmed_mode = None
            return False
        session.picked_mode = mode
        # Claude's own word on it can have come first. Otherwise it is said here, also when nothing changed: the phone
        # waits for it.
        if session.mode != mode or before == mode:
            session.mode = mode
            session.emit("session_permission_mode", permission_mode=mode)
        session.settle_pending_for_mode(mode)
        return True

    async def set_session_model(self, session_id: str, model: str) -> bool:
        """The same for the model."""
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
        """Stops a subagent or background command, in the same way. Emits nothing itself: the CLI reports the stopped
        task with a TaskNotificationMessage, which `_forward_message` turns into a `task_update`."""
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
        session = self._let_go(session_id)
        if session is None:
            return
        # Told to the phone as well, or one that replays this session would show the request as still waiting.
        for request_id in list(session.pending):
            session.resolve_permission(request_id, "deny", "Session ended before this was answered")
        await cancel_and_wait(session.reader_task)
        await cancel_and_wait(session.context_task)
        # The session is over for the person who ended it the moment it is announced. Stopping the CLI behind it can
        # take 5-15 s (it gets 5 s to finish on its own, then SIGTERM, then SIGKILL, and one busy with a turn or
        # tools does not exit on its own), so that is not waited on before telling the phone.
        session.end("disconnected")
        # None while connect() is still preparing the start; it sees the session is gone and starts nothing.
        if session.client is not None:
            await session.client.disconnect()

    def client_of(self, session_id: str) -> Any:
        """The connected client of a session, for a question that is not part of its conversation."""
        session = self._sessions.get(session_id)
        return None if session is None or session._ended or session.reader_task is None else session.client

    def model_of(self, session_id: str) -> Optional[str]:
        """The model that last answered in this session, as Claude names it."""
        session = self._sessions.get(session_id)
        return session.model_at_work if session is not None else None

    async def offers_model(self, session_id: str, model: str) -> bool:
        """Whether the account a session runs on has this model. True when Claude does not say which it has."""
        client = self.client_of(session_id)
        try:
            info = await client.get_server_info() if client is not None else None
        except Exception:
            info = None
        offered = [str(entry.get("value") or "").lower() for entry in (info or {}).get("models") or [] if isinstance(entry, dict)]
        wanted = model.lower()
        return not offered or any(name in wanted or wanted in name for name in offered if name and name != "default")

    async def use_default_model(self, session_id: str) -> None:
        client = self.client_of(session_id)
        if client is not None:
            await asyncio.wait_for(client.set_model(None), _LIVE_CONTROL_REQUEST_TIMEOUT_SECONDS)

    def is_at_work(self, session_id: str) -> bool:
        """Whether a turn is under way, or something it has left running in the background."""
        session = self._sessions.get(session_id)
        return session is not None and not session._ended and (not session.turn_over or bool(session.active_tasks))

    async def come_to_rest(self, session_id: str, seconds: float) -> bool:
        """Stops the turn under way and everything it left running in the background, and waits for that. False when
        there was nothing to stop."""
        session = self._sessions.get(session_id)
        if session is None or (session.turn_over and not session.active_tasks):
            return False
        if not session.turn_over:
            await self.interrupt(session_id)
        for task_id in list(session.active_tasks):
            await self.stop_task(session_id, task_id)
        deadline = monotonic() + seconds
        while monotonic() < deadline and not (session.turn_over and not session.active_tasks) and not session._ended:
            await asyncio.sleep(0.05)
        # What did not end in time goes with the process.
        session.turn_over = True
        session.active_tasks.clear()
        return True

    async def let_go_if_idle(self, session_id: str) -> None:
        """Ends the process of a session that has nothing to do, without ending the session: its next message resumes it
        in a new one, which reads the login and settings of that moment."""
        session = self._sessions.get(session_id)
        if session is not None and session.turn_over and not session.active_tasks:
            await self._let_go_of_process(session, "No longer needed")

    def _release_old_cli(self, session: "_Session") -> None:
        """Lets go of a session whose `claude` process is too old for its model, without ending the session. That
        process keeps running the version it started with, so updating Claude Code does not reach it, and every
        further message would fail the same way. With it gone the next message resumes the session from its
        transcript (daemon._try_resume_sdk_session) in a new process, which runs whatever `claude` is installed
        by then."""
        self._in_background(self._let_go_of_process(session, "Claude Code was too old to go on with this"))

    def _in_background(self, work: Any) -> None:
        task = asyncio.create_task(work)
        self._release_tasks.add(task)
        task.add_done_callback(self._release_tasks.discard)

    @staticmethod
    async def _stop_client(session: "_Session") -> None:
        with contextlib.suppress(Exception):
            await session.client.disconnect()

    async def _let_go_of_process(self, session: "_Session", why: str) -> None:
        if self._sessions.get(session.session_id) is not session:
            return
        del self._sessions[session.session_id]
        for request_id in list(session.pending):
            session.resolve_permission(request_id, "deny", why)
        session.retire()
        release_subscribers(session)
        await cancel_and_wait(session.reader_task)
        await cancel_and_wait(session.context_task)
        with contextlib.suppress(Exception):
            await session.client.disconnect()

    async def disconnect_all(self) -> None:
        """For the daemon's shutdown. Works on a snapshot, since `disconnect` changes `_sessions`."""
        for session_id in self.discover_sessions():
            await self.disconnect(session_id)

    def get_cwd(self, session_id: str) -> Optional[str]:
        """The folder this session works in, or None if unknown."""
        session = self._sessions.get(session_id)
        return session.cwd if session is not None else None

    def is_active(self, session_id: str) -> Optional[bool]:
        """Whether the session can still take a message. A cancelled turn leaves it active; None for an unknown id."""
        session = self._sessions.get(session_id)
        return None if session is None else not session._ended

    def emit_custom(self, session_id: str, type_: str, **data: Any) -> None:
        """Lets the daemon put something of its own (a git status, a digest) on this session's stream."""
        self._get(session_id).emit(type_, **data)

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


# What stopped a turn, for the reasons after which it can be gone on with: the error of Claude's last answer -> the
# `code` of the event. A session that runs on paid extra usage is past its limit too, but nothing stops it.
STOPPED_BY = {"rate_limit": "limit", "authentication_failed": "signed_out"}

# How the CLI says that a turn ended because it was cancelled.
_CANCELLED_REASONS = frozenset({"aborted_streaming", "aborted_tools"})
# What the CLI notes about its own state beside the errors of a turn.
_CLI_DIAGNOSTIC = "[ede_diagnostic]"

# To Claude, when an answer in words came back for a call that was only to be allowed or denied.
_NO_YES = "The user picked an answer, and did not allow this."


def _why_it_failed(result: ResultMessage) -> str:
    """The API's refusal is in `result`; what stopped the CLI itself is in `errors`."""
    errors = [e for e in getattr(result, "errors", None) or [] if not e.startswith(_CLI_DIAGNOSTIC)]
    return result.result or "; ".join(errors) or f"turn ended with error: {result.subtype}"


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
    """The state of one session: its client, its events, the messages on their way to Claude, and the permission
    questions that wait for an answer."""

    def __init__(
        self,
        session_id: str,
        *,
        rate_limit_estimator: RateLimitEstimator,
        permission_rules_path: Optional[str] = None,
        rules_answer: Callable[[], bool] = lambda: True,
        attachments: Optional[AttachmentStore] = None,
        reads_context: bool = True,
        permission_mode: Optional[str] = None,
    ):
        self.session_id = session_id
        self.reads_context = reads_context
        self.permission_rules_path = permission_rules_path
        self.rules_answer = rules_answer
        self.attachments = attachments
        self.sequencer = EventSequencer(session_id)
        self.events: asyncio.Queue[Event] = asyncio.Queue()
        # A plain string, or a list of content blocks for a message with attachments.
        self.outbound: asyncio.Queue[Any] = asyncio.Queue()
        self.pending: dict[str, asyncio.Future] = {}
        self.pending_details: dict[str, tuple[str, Any]] = {}
        self.pending_shown: dict[str, Any] = {}
        # Every id a request of this session has had.
        self.asked: set[str] = set()
        self.tool_started_at: dict[str, float] = {}
        # When the conversation last moved (see _CONVERSATION_EVENT_TYPES). A thought's duration is the gap since then,
        # so one that follows a slow tool starts at the tool's result, not at its call.
        self.last_step_at = monotonic()
        self.housekeeping_tasks: set[str] = set()
        self.rate_limit_estimator = rate_limit_estimator
        self.client: Any = None
        self.reader_task: Optional[asyncio.Task] = None
        self.context_task: Optional[asyncio.Task] = None
        # The context window has changed since it was last read.
        self.context_outdated = False
        self.cwd: Optional[str] = None
        # The permission mode the person last picked, and the one Claude is in, which it can change by itself.
        self.picked_mode = permission_mode
        self.mode = permission_mode
        # A pick that Claude has yet to confirm. What it says before that is from before the pick.
        self.unconfirmed_mode: Optional[str] = None
        self._ended = False
        self.end_taken = False  # see OwnSessions
        # Subagents (the "Task" tool) that have started and not yet reported a terminal state. The CLI
        # reports the dispatching turn as finished (ResultMessage) while such a subagent is still
        # running; "waiting for input" must not be announced until both are done.
        self.active_tasks: set[str] = set()
        # Known from its answers. What was asked for can be "default" or a short name.
        self.model_at_work: Optional[str] = None
        # Why the API refused the last request, in the CLI's own word, until the turn ends.
        self.refused_because: Optional[str] = None
        # The last lines the CLI wrote beside its messages: why it ended, when it did not start.
        self.said: deque[str] = deque(maxlen=20)
        # The subtype of a finished turn whose "waiting_for_input" is being held back, until nothing is left running and
        # Claude has not gone on by itself.
        self.deferred_waiting: Optional[str] = None
        # When the last report about a background task arrived, and the timer that looks at a held-back "waiting for
        # input" again: once the tasks have been silent for too long, or when Claude did not go on after the last.
        self.last_task_report = monotonic()
        self._held_wait_timer: Optional[asyncio.TimerHandle] = None
        # The last turn is over as far as the phone knows, so it has to be told when Claude starts one by itself.
        self.turn_over = True
        # The user cancelled the turn that is running.
        self.cancel_requested = False
        # A message arrived while a turn ran. Claude may have read it then, or have left it for a turn of its own.
        self.message_left = False
        # Called once when a turn fails because the CLI under this session is too old, so the adapter can let go
        # of that process (see SDKAdapter._release_old_cli).
        self.on_cli_too_old: Optional[Callable[[], None]] = None
        # Called when there is nothing more to read from the CLI, so the adapter can stop a process that may still be
        # running.
        self.on_stream_over: Optional[Callable[[], None]] = None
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
        """Emits `session_ended`, once: a disconnect, a crash and the end of the stream can all reach here."""
        if self._ended:
            return
        self._ended = True
        self.active_tasks.clear()
        self._drop_held_wait()
        self.emit("session_ended", reason=reason)

    async def prompt_stream(self):
        """What the SDK reads the user's messages from. Each item goes to the CLI as it is, so its shape must be the
        SDK's streaming user message."""
        while True:
            content = await self.outbound.get()
            yield {
                "type": "user",
                "session_id": "",
                "message": {"role": "user", "content": content},
                "parent_tool_use_id": None,
            }

    async def can_use_tool(self, tool_name: str, tool_input: dict, context: Any):
        """Asks the phone and waits for its answer. The session's permission mode decides which calls get here;
        nothing else in this app judges a call.

        An Allow covers this one request: allowing `Bash` once must not let a later, different command run unasked.
        What the user chose to repeat is a project rule (permission_rules.py), looked up first, and never for a call on
        the never-allow list. A call a rule allowed is still emitted, marked `auto_approved`, so the feed shows what
        ran."""
        request_id = getattr(context, "tool_use_id", None) or str(uuid4())
        if request_id in self.asked and tool_name != QUESTION_TOOL:
            # Some programs that stand in for the API number their calls anew in each answer. An Allow for one of them that
            # was held back on its way must not meet the next. A choice is answered by its call.
            request_id = str(uuid4())
        self.asked.add(request_id)
        shown = await asyncio.to_thread(shown_input, tool_name, tool_input, self.cwd)
        aside = await asyncio.to_thread(beside, tool_name, shown, self.cwd)
        eligible = await asyncio.to_thread(self.rules_answer) and await asyncio.to_thread(
            permission_rules.is_rule_eligible, tool_name, tool_input, self.cwd
        )
        if eligible and self.permission_rules_path is not None:
            if await asyncio.to_thread(
                permission_rules.matches, tool_name, tool_input, self.cwd, self.permission_rules_path
            ):
                self.emit(
                    "permission_request",
                    request_id=request_id,
                    tool=tool_name,
                    input=shown,
                    auto_approved=True,
                    judged_by="rule",
                    rule_eligible=True,
                    **aside,
                )
                return PermissionResultAllow()

        decision, message = await self._ask(request_id, tool_name, tool_input, shown, rule_eligible=eligible, **aside)
        while message == CHANGED_MEANWHILE:
            # Under an id of its own: the phone never reopens a request that is over.
            shown = await asyncio.to_thread(shown_input, tool_name, tool_input, self.cwd)
            aside = await asyncio.to_thread(beside, tool_name, shown, self.cwd)
            decision, message = await self._ask(str(uuid4()), tool_name, tool_input, shown, rule_eligible=eligible, **aside)
        if decision == "allow" and tool_name == QUESTION_TOOL:
            # Allowing the question tool would run it, and with no terminal it comes back empty. The reason of a denial
            # is the only text this callback can hand to Claude, so the chosen answer goes back as one. Only for an
            # Allow: a real denial with a reason must reach Claude as that.
            return PermissionResultDeny(message=f"User answered: {message}")
        if decision == "allow" and tool_name == PLAN_TOOL:
            return PermissionResultAllow(
                updated_permissions=[PermissionUpdate(type="setMode", mode=self._mode_after_a_plan(), destination="session")]
            )
        if decision == "allow":
            return PermissionResultAllow()
        return PermissionResultDeny(message=message or "denied by user")

    def _mode_after_a_plan(self) -> str:
        """Claude Code goes back to the mode from before the plan by itself. When plan mode was picked in the place of one
        that changes files unasked, that is no longer what the person wants."""
        return self.picked_mode if self.picked_mode not in (None, "plan") else "default"

    async def _ask(
        self, request_id: str, tool_name: str, tool_input: Any, shown: Any, *, rule_eligible: bool, **aside: str
    ) -> tuple[str, str]:
        """Shows the phone a permission card and waits for its (decision, message). `aside` is what `beside` found."""
        future: asyncio.Future = asyncio.get_event_loop().create_future()
        self.pending[request_id] = future
        self.pending_details[request_id] = (tool_name, tool_input)
        self.pending_shown[request_id] = shown
        if tool_name == PLAN_TOOL and (after := self._mode_after_a_plan()) != "default":
            shown = {**shown, THEN: after}
        self.emit(
            "permission_request", request_id=request_id, tool=tool_name, input=shown, rule_eligible=rule_eligible, **aside
        )
        try:
            return await future
        except asyncio.CancelledError:
            # Claude took the question back (it gave up on that tool call), so the card on the phone goes too.
            if self.pending.pop(request_id, None) is not None:
                self.pending_details.pop(request_id, None)
                self.pending_shown.pop(request_id, None)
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
            decision, message = await self._ask(
                request_id, SEND_TO_PHONE, {"path": real_path}, {"path": real_path}, rule_eligible=False
            )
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
            if tool_name == QUESTION_TOOL:
                continue
            accepted_edit = tool_name in EDIT_TOOLS and is_ordinary_edit(tool_input, self.cwd)
            if mode == "bypassPermissions" or (mode == "acceptEdits" and accepted_edit):
                self.resolve_permission(request_id, "allow")

    def resolve_permission(self, request_id: str, decision: str, message: str = "") -> None:
        future = self.pending.get(request_id)
        if future is None:
            raise KeyError(f"no pending permission request: {request_id}")
        if future.done():
            return  # taken back a moment ago; `_ask`, about to run, takes it off the list and says so
        del self.pending[request_id]
        tool_name, tool_input = self.pending_details.pop(request_id, ("", None))
        shown = self.pending_shown.pop(request_id, tool_input)
        if decision == "allow" and not is_an_answer_to(tool_name, message):
            decision, message = "deny", "The user gave no answer." if tool_name == QUESTION_TOOL else _NO_YES
        elif decision == "allow" and shown_input(tool_name, tool_input, self.cwd) != shown:
            # A link was put in place of a file while the question waited, or the plan was written anew.
            decision, message = "deny", CHANGED_MEANWHILE
        future.set_result((decision, message))
        # Every way a request is settled passes here, so each of them is recorded for a phone that replays the session.
        self.emit("permission_resolved", request_id=request_id, decision=decision, message=message)

    async def read_loop(self) -> None:
        try:
            async for message in self.client.receive_messages():
                self._handle_message(message)
                if isinstance(message, ResultMessage):
                    self.read_context_usage()
            self._deny_what_waits()
            self.end("completed")
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # SDK/subprocess crash - surface, don't go quiet
            logger.warning("SDK-owned session %s crashed: %s", self.session_id, exc)
            self._deny_what_waits()
            self.emit("error", message=str(exc))
            # Marks the session as over, so that a new process may take over its id. "crashed" keeps the registry from
            # counting it as ended: the next message resumes it.
            self.end("crashed")
        if self.on_stream_over is not None:
            self.on_stream_over()

    def _deny_what_waits(self) -> None:
        for request_id in list(self.pending):
            self.resolve_permission(request_id, "deny", "Claude Code stopped before this was answered")

    def read_context_usage(self) -> None:
        """Has the context meter brought up to date, in a task of its own. The CLI answers by asking the API, which can
        take seconds. Waited for, everything Claude does meanwhile would reach the phone late, and Claude going on by
        itself would be read after CARRY_ON_SECONDS and be taken for waiting."""
        self.context_outdated = True
        if self.context_task is None or self.context_task.done():
            self.context_task = asyncio.create_task(self._keep_context_usage_current())

    async def _keep_context_usage_current(self) -> None:
        while self.context_outdated:
            self.context_outdated = False
            await self._emit_context_usage()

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
        if self._ended:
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

    def _note_mode(self, message: SystemMessage) -> None:
        """Claude Code says so whenever its permission mode changes, and at the start of each turn. The phone has to show the
        one that holds: Claude can go into plan mode by itself, and the end of a plan changes it again."""
        mode = message.data.get("permissionMode") if isinstance(message.data, dict) else None
        if self.unconfirmed_mode is not None and mode != self.unconfirmed_mode and message.subtype != "init":
            return
        self.unconfirmed_mode = None
        # A session started without one is shown as the default.
        if isinstance(mode, str) and mode != (self.mode or "default"):
            self.mode = mode
            self.emit("session_permission_mode", permission_mode=mode)

    def _forward_message(self, message: Any) -> None:
        if isinstance(message, SystemMessage) and message.subtype in ("init", "status"):
            self._note_mode(message)
        if isinstance(message, AssistantMessage):
            # A subagent answers Claude, not the user. Sent on, its words would read as Claude's own, and the phone
            # takes a reply as proof that a question still waiting for the user was answered.
            is_claudes_own = message.parent_tool_use_id is None
            if is_claudes_own:
                self.refused_because = message.error
                if message.error is None and message.model:
                    self.model_at_work = message.model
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
                        # The refusal of a request is worded as an answer, and is none.
                        self.emit("assistant_message", text=block.text, **({"refused": True} if message.error else {}))
                elif isinstance(block, ToolUseBlock):
                    self.tool_started_at[block.id] = monotonic()
                    self.emit(
                        "tool_call",
                        tool_use_id=block.id,
                        tool=block.name,
                        input=shorten_tool_input(block.input),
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
            # The CLI reports a cancelled turn as a failed one. An older one does not say why.
            cancelled = getattr(message, "terminal_reason", None) in _CANCELLED_REASONS or (
                self.cancel_requested and message.subtype == "error_during_execution"
            )
            self.cancel_requested = False
            if message.is_error and not cancelled:
                self.turn_over = True
                too_old = cli_too_old_message(message.result)
                code = STOPPED_BY.get(self.refused_because or "")
                self.emit("error", message=too_old or _why_it_failed(message), **({"code": code} if code else {}))
                if too_old is not None and self.on_cli_too_old is not None:
                    self.on_cli_too_old()
            else:
                self._announce_turn_finished(message.subtype)
            # A failed turn spent tokens too.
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
            # Counted while it runs, not only at its end: a subagent can use a lot by then.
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
            # Always the end of a task, whatever its status says.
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
            self.rate_limit_estimator.record_task_usage(
                message.task_id, message.usage, session_id=self.session_id
            )
            self._emit_rate_limit_estimates()

    def _emit_rate_limit_estimates(self) -> None:
        """A new guess for every usage window that has enough real readings to go by, sent after tokens were counted.
        See rate_limit_estimator.py for what it can and cannot know."""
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
        # The CLI sends one window at a time, and only when its status changes, so a phone may not know every window.
        # `utilization` can be null in the CLI's own message. Logged at info level because it is rare and its real
        # shape is worth seeing.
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
