"""The adapter for OpenAI Codex sessions the companion starts, through the `openai-codex` package.

A turn is a stream of notifications. The items in it (a command, a file change, an MCP call, a message) become the same
`tool_call`/`tool_result`/`assistant_message` events a Claude session sends, so the phone needs nothing of its own for
Codex.

No approvals: Codex's `ApprovalMode` holds for a whole thread and has no question per tool call, so sessions run under
`auto_review` (Codex's own judgement) and `respond_to_permission` is unsupported.

A subagent Codex starts is reported as a call of the tool "Task", which the phone already draws as a running subagent.
There is no way to stop only the subagent. It is part of the turn, so cancelling the turn stops it too.
"""
from __future__ import annotations

import asyncio
import contextlib
import functools
import json
import logging
import os
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from ..attachments import format_attachment_note, message_echo
from .base import OwnSessions, UnsupportedOperation, cancel_and_wait, release_subscribers
from .events import Event, EventSequencer, shorten_tool_input, truncate_tool_result_content

logger = logging.getLogger(__name__)

ClientFactory = Callable[[], Any]

# The kinds of items shown as a tool call and its result. Others (reasoning, plan updates, web search) are not shown.
_TOOL_ITEM_TYPES = ("commandExecution", "mcpToolCall", "fileChange")

# A Codex process that does not answer must not hold up the end of a session, and with it the daemon's shutdown.
_DISCONNECT_CALL_TIMEOUT_SECONDS = 10.0

# Codex reports a used percent and no "getting close" status as the Claude CLI does. These two thresholds make one of
# it. Our own choice, not something Codex documents.
_RATE_LIMIT_REJECTED_USED_PERCENT = 100
_RATE_LIMIT_APPROACHING_USED_PERCENT = 85

# Reading the account notifications goes through a private attribute of the SDK. A failure is retried this many times in
# a row, so that a passing one does not end the usage readings for the rest of the session.
_DRAIN_RETRY_BASE_DELAY_SECONDS = 1.0
_DRAIN_RETRY_MAX_DELAY_SECONDS = 30.0
_DRAIN_MAX_CONSECUTIVE_FAILURES = 5

# The window name for a hard usage or budget refusal: the error that carries it names no window.
HARD_LIMIT = "usage_limit"

# Shown when Codex gives no reason.
_TURN_FAILED = "Codex turn failed"

# Shown when the Codex process of a session is gone. Its conversation is on disk, and the next message takes it up again.
ENGINE_STOPPED = "Codex stopped unexpectedly on your computer. Send a message to go on."

# How many calls into one session's Codex may wait at once. Threads are only made as they are needed, usually two or three.
_THREADS_PER_SESSION = 32


# Logging in with a key replaces the login stored in the user's own Codex folder, which their terminal uses too. With
# this setting the engine holds the key in memory for this one process, and everything else about their Codex setup
# (settings, instructions, skills, saved sessions) applies as usual.
_KEY_IN_MEMORY_ONLY = 'cli_auth_credentials_store="ephemeral"'


class CodexLoginError(Exception):
    """The separate OpenAI key could not be used without touching the user's own Codex login."""


def _give_own_threads(client: Any) -> None:
    """Has every call of this client wait on threads of its own. The SDK waits on asyncio's shared ones, and holds one of
    them for as long as the session is open, to read the usage notifications. There are only a few of those (cores + 4),
    and everything else the companion does off the event loop needs one: about a dozen open sessions would stop it all.

    The threads end with the client: closing it wakes those that wait, and an executor nobody holds lets go of the rest."""
    calls = getattr(client, "_client", None)
    if not hasattr(calls, "_call_sync"):
        return  # a stand-in, which has no process to wait for
    threads = ThreadPoolExecutor(max_workers=_THREADS_PER_SESSION, thread_name_prefix="codex")

    async def call(fn: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Any:
        return await asyncio.get_running_loop().run_in_executor(threads, functools.partial(fn, *args, **kwargs))

    calls._call_sync = call


def _engine_is_gone(exc: BaseException) -> bool:
    """Whether a failed call means that the Codex process ended or can no longer be read, not that it refused."""
    from openai_codex.errors import CodexError, JsonRpcError

    return isinstance(exc, BrokenPipeError) or (isinstance(exc, CodexError) and not isinstance(exc, JsonRpcError))


class CodexThreadGone(Exception):
    """Codex does not find the conversation a session is to go on with, or does not take it."""


def new_client(env: Optional[Mapping[str, str]] = None, *, key_in_memory: bool = False) -> Any:
    """`env` is laid over this process's own for the engine alone. It names the folder of an added account."""
    from openai_codex import AsyncCodex, CodexConfig

    return AsyncCodex(
        CodexConfig(config_overrides=(_KEY_IN_MEMORY_ONLY,) if key_in_memory else (), env=dict(env) if env else None)
    )


def _login_file() -> str:
    return os.path.join(os.environ.get("CODEX_HOME") or os.path.expanduser("~/.codex"), "auth.json")


def _read_login() -> Optional[bytes]:
    try:
        with open(_login_file(), "rb") as f:
            return f.read()
    except FileNotFoundError:
        return None


def _put_back_login(before: Optional[bytes]) -> None:
    if before is None:
        with contextlib.suppress(FileNotFoundError):
            os.remove(_login_file())
        return
    # Written in place, which keeps the file's own permissions.
    with open(_login_file(), "wb") as f:
        f.write(before)


async def _login_with_key(client: Any, api_key: str) -> None:
    """Logs this one client in with the user's separate key. An engine that ignores `_KEY_IN_MEMORY_ONLY` would write
    the key over their own login, so that is looked for, undone, and the session does not start. Only our key turning
    up in the file counts as that: the user's own Codex may renew its login there at any moment."""
    before = await asyncio.to_thread(_read_login)
    await client.login_api_key(api_key)
    after = await asyncio.to_thread(_read_login)
    key = api_key.encode("utf-8")
    if after is not None and key in after and (before is None or key not in before):
        await asyncio.to_thread(_put_back_login, before)
        raise CodexLoginError(
            "This version of Codex cannot use a separate OpenAI key without replacing your own Codex login, so the "
            "session was not started and your login was put back. Update Codex, or choose the computer's own login."
        )


def _is_spawn_subagent_call(item: Any) -> bool:
    """Whether this item starts a subagent. The other `collabAgentToolCall` tools (sendInput, wait, closeAgent and so
    on) manage one that already runs, and shown the same way each would look like another subagent."""
    from openai_codex.generated.v2_all import CollabAgentTool

    return getattr(item, "type", None) == "collabAgentToolCall" and getattr(item, "tool", None) == CollabAgentTool.spawn_agent


def _tool_name_for_item(item: Any) -> str:
    item_type = getattr(item, "type", None)
    if item_type == "commandExecution":
        return "Bash"
    if item_type == "mcpToolCall":
        return getattr(item, "tool", "McpTool")
    if item_type == "fileChange":
        return "ApplyPatch"
    if _is_spawn_subagent_call(item):
        # Claude's name for it, which mobile/lib/toolDescriptions.ts shows as a running subagent.
        return "Task"
    return item_type or "unknown"


def _tool_input_for_item(item: Any) -> dict[str, Any]:
    item_type = getattr(item, "type", None)
    if item_type == "commandExecution":
        return {"command": getattr(item, "command", "")}
    if item_type == "mcpToolCall":
        return {"arguments": getattr(item, "arguments", None)}
    if item_type == "fileChange":
        return {"changes": [str(change) for change in getattr(item, "changes", [])]}
    if _is_spawn_subagent_call(item):
        return {"prompt": getattr(item, "prompt", None) or ""}
    return {}


def _sandbox_from_wire(sandbox: Optional[str]) -> Optional[Any]:
    """The sandbox a phone asked for, by the enum member's name ("workspace_write"), not its value
    ("workspace-write"). None stays None; an unknown name raises KeyError, which each caller deals with in its own
    way."""
    from openai_codex import Sandbox

    return Sandbox[sandbox] if sandbox is not None else None


# Codex names its two windows only "primary" and "secondary". By their length they are the same two as Claude's.
_WINDOWS_BY_MINUTES = {300: "five_hour", 10080: "seven_day"}


def window_name(name: str, window: Any) -> str:
    return _WINDOWS_BY_MINUTES.get(getattr(window, "window_duration_mins", None) or 0, name)


def _status_from_used_percent(used_percent: int, rate_limit_reached_type: Optional[Any]) -> str:
    """The Claude CLI's status word ("allowed", "allowed_warning", "rejected") for one Codex usage window.
    `rate_limit_reached_type` can report a stop at less than 100%, when a workspace's credits are used up for
    example."""
    if rate_limit_reached_type is not None or used_percent >= _RATE_LIMIT_REJECTED_USED_PERCENT:
        return "rejected"
    if used_percent >= _RATE_LIMIT_APPROACHING_USED_PERCENT:
        return "allowed_warning"
    return "allowed"


def _tool_result_for_item(item: Any) -> tuple[Any, bool]:
    """(content, is_error), with the content as a Claude tool result has it: a text or a list of blocks."""
    item_type = getattr(item, "type", None)
    status = getattr(item, "status", None)
    status_value = getattr(status, "value", status)
    is_error = status_value in ("failed", "declined")
    if item_type == "commandExecution":
        return getattr(item, "aggregated_output", None) or "", is_error
    if item_type == "mcpToolCall":
        error = getattr(item, "error", None)
        if error is not None:
            return error.message, True
        result = getattr(item, "result", None)
        if result is None:
            return "", is_error
        # A server may answer with structured data only.
        structured = result.structured_content
        return result.content or ("" if structured is None else json.dumps(structured, ensure_ascii=False)), is_error
    if item_type == "fileChange":
        return f"{len(getattr(item, 'changes', []))} file(s) changed", is_error
    if _is_spawn_subagent_call(item):
        return ("Subagent failed" if is_error else "Subagent finished"), is_error
    return "", is_error


class CodexAdapter(OwnSessions):
    """Owns every Codex session this companion starts."""

    def __init__(self, client_factory: Optional[ClientFactory] = None, *, cwd: Optional[str] = None):
        super().__init__()
        self._client_factory = client_factory
        self._cwd = cwd
        # Held so that a client being closed is not garbage-collected before it is.
        self._closing: set[asyncio.Task] = set()

    async def connect(
        self,
        session_id: str,
        *,
        cwd: Optional[str] = None,
        model: Optional[str] = None,
        sandbox: Optional[str] = None,
        api_key: Optional[str] = None,
        client_request_id: Optional[str] = None,
        env: Optional[Mapping[str, str]] = None,
        thread_id: Optional[str] = None,
        fork: bool = False,
        account: Optional[Mapping[str, str]] = None,
    ) -> None:
        """`thread_id` is the conversation to go on with, or with `fork` the one to begin from in a new one. Raises
        CodexThreadGone when Codex does not have it: starting an empty one in its place would look like a memory loss.
        `account` goes out with session_started: what the phone calls the account the session runs on.

        `api_key` is resolved by the caller, never read from this process's own environment: the daemon is the one
        place that knows whether the user chose their separate key ("personal") or the computer's own login
        ("vscode", no key passed). Without a key Codex uses whatever login it finds on this computer; with one, only
        this session does (see `_login_with_key`).

        An unknown `sandbox` raises: a session must not start with other access than the user chose."""
        # One whose engine stopped may be started again under its id; only a live one stands in the way.
        existing = self._sessions.get(session_id)
        if existing is not None and not existing._ended:
            raise ValueError(f"session already connected: {session_id}")

        from openai_codex import ApprovalMode
        from openai_codex.errors import InvalidRequestError

        client = self.client_for(env, key_in_memory=bool(api_key))
        _give_own_threads(client)
        # Until the session below exists nothing else holds the client, so whatever fails here has to close it.
        try:
            sandbox_enum = _sandbox_from_wire(sandbox)
            if api_key:
                await _login_with_key(client, api_key)
            resolved_cwd = cwd or self._cwd
            how = {"approval_mode": ApprovalMode.auto_review, "cwd": resolved_cwd, "model": model, "sandbox": sandbox_enum}
            if thread_id is None:
                thread = await client.thread_start(**how)
            else:
                try:
                    thread = await (client.thread_fork if fork else client.thread_resume)(thread_id, **how)
                except InvalidRequestError as exc:
                    # How Codex says that it does not have it. Any other error is a trouble of the moment.
                    logger.warning("Codex did not take up thread of session %s: %s", session_id, exc)
                    raise CodexThreadGone(session_id) from exc
        except Exception:
            await client.close()
            raise

        session = _CodexSession(session_id, client=client, thread=thread)
        session.cwd = resolved_cwd
        session.model = model
        session.sandbox = sandbox_enum
        self._sessions[session_id] = session
        if existing is not None:
            release_subscribers(existing)
        # `model` and `sandbox` as they came from the phone, the same words `session_model`/`session_sandbox` use later:
        # the dashboard shows the latest of either.
        session.emit(
            "session_started",
            mode="sdk_owned",
            agent="codex",
            cwd=resolved_cwd,
            model=model,
            sandbox=sandbox,
            client_request_id=client_request_id,
            **(account or {}),
        )
        # For the whole session, not per turn: usage readings come on the client's global stream, whether or not a turn
        # is running.
        session.notification_task = asyncio.create_task(self._drain_account_notifications(session))

    def client_for(self, env: Optional[Mapping[str, str]], *, key_in_memory: bool = False) -> Any:
        """A client that is not connected yet, on the account this environment names."""
        if self._client_factory is None:
            return new_client(env, key_in_memory=key_in_memory)
        return self._client_factory(env=env) if env else self._client_factory()

    def client_of(self, session_id: str) -> Any:
        """The connected client of a session, for a question that is not part of its conversation."""
        session = self._sessions.get(session_id)
        return session.client if session is not None and not session._ended else None

    def thread_of(self, session_id: str) -> Optional[str]:
        """What Codex calls this session's conversation."""
        session = self._sessions.get(session_id)
        thread_id = getattr(session.thread, "id", None) if session is not None else None
        return thread_id if isinstance(thread_id, str) and thread_id else None

    async def send_message(
        self,
        session_id: str,
        text: str,
        attachments: Sequence[Any] = (),
        *,
        client_action_id: Optional[str] = None,
        echo: bool = True,
    ) -> None:
        """`echo=False` is for a message the phone has been told of already."""
        from openai_codex import TextInput

        session = self._get(session_id)
        turn_input: Any = _turn_input(text, attachments) if attachments else TextInput(text=text)
        if echo:
            session.emit("user_message", **message_echo(text, attachments, client_action_id))
        # One at a time and in the order they arrived: the daemon runs every action from the phone as its own task.
        async with session.send_lock:
            added = await self._add_to_running_turn(session, turn_input)
            # Ending the session is one of the ways the running turn it waited for can be over.
            if not added and self._sessions.get(session_id) is session:
                await self._start_turn(session, turn_input)

    @staticmethod
    async def _add_to_running_turn(session: "_CodexSession", turn_input: Any) -> bool:
        """Hands a message to the turn that is under way, which answers it on the stream already being read. Starting
        another turn instead would not work: the engine folds the message into the running one all the same, and the
        new turn it names never reports anything. False once no turn is running."""
        running = session.stream_task
        if running is None or not session.turn_is_running():
            return False
        try:
            await session.current_turn.steer(turn_input)
            return True
        except Exception as exc:
            # It ended a moment ago, or is of a kind that takes no additions. Its last output is still being read.
            logger.info("Codex session %s: waiting for the running turn to end: %s", session.session_id, exc)
        await asyncio.wait({running})
        return False

    async def _start_turn(self, session: "_CodexSession", turn_input: Any) -> None:
        # A Cancel that comes from here on (its own task, like every action) leaves a request, which `_drive_turn` acts
        # on: `current_turn` is still the turn before, and the engine refuses to interrupt one it has not begun yet.
        session.turn_starting = True
        session.interrupt_requested = False
        try:
            turn_handle = await session.thread.turn(
                turn_input, model=session.model, sandbox=session.sandbox
            )
        except Exception as exc:
            session.turn_starting = False
            if _engine_is_gone(exc):
                self._engine_stopped(session, exc)
                return
            logger.warning("Codex turn failed to start for session %s: %s", session.session_id, exc)
            session.emit("error", message=str(exc))
            return
        if self._sessions.get(session.session_id) is not session:
            return  # ended while the turn was starting; nobody would stop its task any more
        session.current_turn = turn_handle
        session.stream_task = asyncio.create_task(self._drive_turn(session, turn_handle))

    async def interrupt(self, session_id: str) -> None:
        # The user may have ended the session at the same moment. Nothing left to cancel then.
        session = self._sessions.get(session_id)
        if session is None:
            return
        if session.turn_starting:
            session.interrupt_requested = True
        elif session.turn_is_running():
            await self._interrupt_turn(session)

    async def come_to_rest(self, session_id: str, seconds: float) -> bool:
        """Stops the turn under way and waits for its end. False when there was none."""
        session = self._sessions.get(session_id)
        if session is None or not (session.turn_starting or session.turn_is_running()):
            return False
        await self.interrupt(session_id)
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline and (session.turn_starting or session.turn_is_running()):
            await asyncio.sleep(0.05)
        return True

    @staticmethod
    async def _interrupt_turn(session: "_CodexSession") -> None:
        try:
            await session.current_turn.interrupt()
        except Exception as exc:
            # It ended a moment ago, which its own last notification says.
            logger.info("Codex session %s: the turn was not interrupted: %s", session.session_id, exc)

    async def compact(self, session_id: str) -> None:
        session = self._get(session_id)
        try:
            await session.thread.compact()
        except Exception as exc:
            if _engine_is_gone(exc):
                self._engine_stopped(session, exc)
                return
            logger.warning("Codex compact failed for session %s: %s", session_id, exc)
            session.emit("error", message=str(exc))

    async def disconnect(self, session_id: str) -> None:
        session = self._let_go(session_id)
        if session is None:
            return
        session.closing = True
        if session.turn_is_running():
            try:
                await asyncio.wait_for(self._interrupt_turn(session), timeout=_DISCONNECT_CALL_TIMEOUT_SECONDS)
            except asyncio.TimeoutError:
                logger.warning(
                    "interrupting Codex turn on disconnect timed out for session_id=%r - giving up and proceeding with cleanup",
                    session_id,
                )
        # Before the readers are cancelled: the closing is what wakes the threads they wait on, and the SDK does not wake
        # that of a turn whose reader is gone already.
        await self._close_client(session)
        await cancel_and_wait(session.stream_task)
        await cancel_and_wait(session.notification_task)
        session.end("disconnected")

    @staticmethod
    async def _close_client(session: "_CodexSession") -> None:
        """Never raises: what comes after it must run, as nobody else can tell the phone that the session is over."""
        try:
            await asyncio.wait_for(session.client.close(), timeout=_DISCONNECT_CALL_TIMEOUT_SECONDS)
        except asyncio.TimeoutError:
            logger.warning(
                "closing Codex client on disconnect timed out for session_id=%r - giving up and proceeding with cleanup",
                session.session_id,
            )
        except BrokenPipeError:
            pass  # its process has ended already
        except Exception:
            logger.exception("failed to close Codex client on disconnect for session_id=%r", session.session_id)

    def _engine_stopped(self, session: "_CodexSession", exc: BaseException) -> None:
        """Ends a session whose Codex process is gone, once: every call that waits on it fails at the same time. One that
        is being closed has it gone on purpose."""
        if session._ended or session.closing:
            return
        # As text: a log record that is kept would keep the exception, and with it the client and its threads.
        logger.warning("the Codex process of session %s is gone: %s", session.session_id, str(exc))
        self._close_open_items(session, session.progress)
        session.emit("error", message=ENGINE_STOPPED)
        session.end("crashed")
        task = asyncio.create_task(self._close_client(session))
        self._closing.add(task)
        task.add_done_callback(self._closing.discard)

    async def disconnect_all(self) -> None:
        """For the daemon's shutdown."""
        for session_id in self.discover_sessions():
            await self.disconnect(session_id)

    async def respond_to_permission(
        self, session_id: str, request_id: str, decision: str, *, message: str = ""
    ) -> UnsupportedOperation:
        return UnsupportedOperation(
            operation="respond_to_permission", reason="not supported for Codex sessions"
        )

    def set_session_auto_approve(self, session_id: str, auto_approve: Optional[bool] = None) -> bool:
        # Codex has no auto-approve per session, so there is nothing to apply.
        return False

    def set_session_model(self, session_id: str, model: Optional[str]) -> bool:
        """Takes effect with the session's next turn; nothing is asked of the SDK."""
        session = self._sessions.get(session_id)
        if session is None:
            return False
        session.model = model
        session.emit("session_model", model=model)
        return True

    def set_session_sandbox(self, session_id: str, sandbox: Optional[str]) -> bool:
        """Takes effect with the session's next turn. An unknown or missing sandbox changes nothing: taken as "none
        asked for", it would send the next turn without the limit the user had set."""
        if sandbox is None:
            return False
        session = self._sessions.get(session_id)
        if session is None:
            return False
        try:
            sandbox_enum = _sandbox_from_wire(sandbox)
        except KeyError:
            return False
        session.sandbox = sandbox_enum
        session.emit("session_sandbox", sandbox=sandbox)
        return True

    def get_cwd(self, session_id: str) -> Optional[str]:
        session = self._sessions.get(session_id)
        return session.cwd if session is not None else None

    def is_active(self, session_id: str) -> Optional[bool]:
        session = self._sessions.get(session_id)
        return None if session is None else not session._ended

    def emit_custom(self, session_id: str, type_: str, **data: Any) -> None:
        self._get(session_id).emit(type_, **data)

    def _get(self, session_id: str) -> "_CodexSession":
        session = self._sessions.get(session_id)
        if session is None:
            raise KeyError(f"no such Codex session: {session_id}")
        return session

    async def _drive_turn(self, session: "_CodexSession", turn_handle: Any) -> None:
        """Turns the notifications of one turn into events until it is over. A task of its own, so that `send_message`
        returns when the turn has started."""
        progress = session.progress = _TurnProgress()
        try:
            async for raw_notification in turn_handle.stream():
                if session.closing:
                    continue  # the user has ended the session; how its turn stops is no news
                # The SDK wraps each one as Notification(method, payload).
                notification = (
                    raw_notification.payload if hasattr(raw_notification, "payload") else raw_notification
                )
                # The first one means that the engine has begun the turn.
                session.turn_starting = False
                if session.interrupt_requested:
                    session.interrupt_requested = False
                    await self._interrupt_turn(session)
                await self._handle_notification(session, notification, progress)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if _engine_is_gone(exc):
                self._engine_stopped(session, exc)
                return
            logger.warning("Codex turn stream crashed for session %s: %s", session.session_id, exc)
            self._close_open_items(session, progress)
            session.emit("error", message=str(exc))
        finally:
            session.turn_starting = False

    async def _drain_account_notifications(self, session: "_CodexSession") -> None:
        """Reads the client's global notifications for as long as the session lives, for the usage readings among them.

        `AsyncCodex` has no public way to them, so this reaches into its `_client`, which may change with any release
        of the package. A failed read is retried a few times (see _DRAIN_MAX_CONSECUTIVE_FAILURES); a notification that
        cannot be handled is skipped."""
        from openai_codex.generated.v2_all import AccountRateLimitsUpdatedNotification

        consecutive_failures = 0
        while True:
            try:
                notification = await session.client._client.next_notification()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if _engine_is_gone(exc):
                    # Said once. Another read would wait for ever, and hold its thread.
                    self._engine_stopped(session, exc)
                    return
                consecutive_failures += 1
                if consecutive_failures > _DRAIN_MAX_CONSECUTIVE_FAILURES:
                    logger.error(
                        "Codex account-notification drain giving up for session %s after %d consecutive "
                        "failures: %s",
                        session.session_id,
                        consecutive_failures,
                        exc,
                    )
                    return
                logger.warning(
                    "Codex account-notification drain hit a transient error for session %s "
                    "(attempt %d/%d), retrying: %s",
                    session.session_id,
                    consecutive_failures,
                    _DRAIN_MAX_CONSECUTIVE_FAILURES,
                    exc,
                )
                await asyncio.sleep(
                    min(_DRAIN_RETRY_BASE_DELAY_SECONDS * consecutive_failures, _DRAIN_RETRY_MAX_DELAY_SECONDS)
                )
                continue

            consecutive_failures = 0
            try:
                payload = notification.payload if hasattr(notification, "payload") else notification
                if isinstance(payload, AccountRateLimitsUpdatedNotification):
                    self._emit_rate_limit_from_snapshot(session, payload.rate_limits)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning(
                    "Codex account-notification drain failed to process a notification for session %s: %s",
                    session.session_id,
                    exc,
                )

    @staticmethod
    def _emit_rate_limit_from_snapshot(session: "_CodexSession", snapshot: Any) -> None:
        """One `rate_limit` event per usage window. Its percent becomes the fraction Claude's readings use; the fields it
        has no counterpart for are None."""
        for name, window in (("primary", snapshot.primary), ("secondary", snapshot.secondary)):
            if window is None:
                continue
            rate_limit_type = window_name(name, window)
            status = _status_from_used_percent(window.used_percent, snapshot.rate_limit_reached_type)
            # Codex sends these with every answer. Each one stored pushes something of the conversation out of what the
            # relay keeps, so only a change is sent. The reset time can be off by a second between two of them.
            minute = None if window.resets_at is None else round(window.resets_at / 60)
            reading = (status, window.used_percent, minute)
            if session.sent_rate_limits.get(rate_limit_type) == reading:
                continue
            session.sent_rate_limits[rate_limit_type] = reading
            session.emit(
                "rate_limit",
                rate_limit_type=rate_limit_type,
                status=status,
                utilization=window.used_percent / 100.0,
                resets_at=window.resets_at,
                overage_status=None,
                overage_resets_at=None,
                raw=None,
            )

    @staticmethod
    def _close_open_items(session: "_CodexSession", progress: "_TurnProgress") -> None:
        """Closes every call still open with a failed result."""
        for item_id in sorted(progress.open_item_ids):
            session.emit(
                "tool_result", tool_use_id=item_id, content="Turn ended before this finished", is_error=True
            )
        progress.open_item_ids.clear()

    async def _handle_notification(
        self, session: "_CodexSession", notification: Any, progress: "_TurnProgress"
    ) -> None:
        from openai_codex.models import (
            ErrorNotification,
            ItemCompletedNotification,
            ItemStartedNotification,
            TurnCompletedNotification,
        )
        from openai_codex.generated.v2_all import TurnStatus

        if isinstance(notification, TurnCompletedNotification):
            # The last message of a turn, whether it completed, failed or was interrupted. A command that was running
            # when it was stopped is never reported as finished, and would go on spinning on the phone.
            self._close_open_items(session, progress)
            if notification.turn.status is TurnStatus.failed:
                # The error is the end of this turn, and has usually been reported already. "Waiting for input" on top
                # would show the session as fine and notify the user twice.
                if not progress.failed:
                    session.emit("error", message=getattr(notification.turn.error, "message", None) or _TURN_FAILED)
                return
            # What tells the phone that the agent is done and it is the user's turn, as SDKAdapter does.
            session.emit("waiting_for_input", subtype="codex_turn_completed")
            return

        if isinstance(notification, ItemStartedNotification):
            item = notification.item.root if hasattr(notification.item, "root") else notification.item
            item_type = getattr(item, "type", None)
            item_id = getattr(item, "id", None)
            if (item_type in _TOOL_ITEM_TYPES or _is_spawn_subagent_call(item)) and item_id not in progress.seen_item_ids:
                progress.seen_item_ids.add(item_id)
                if item_id is not None:
                    progress.open_item_ids.add(item_id)
                session.emit(
                    "tool_call",
                    tool_use_id=item_id,
                    tool=_tool_name_for_item(item),
                    input=shorten_tool_input(_tool_input_for_item(item)),
                )
            return

        if isinstance(notification, ItemCompletedNotification):
            item = notification.item.root if hasattr(notification.item, "root") else notification.item
            item_type = getattr(item, "type", None)
            item_id = getattr(item, "id", None)
            if item_type in _TOOL_ITEM_TYPES or _is_spawn_subagent_call(item):
                progress.open_item_ids.discard(item_id)
                content, is_error = _tool_result_for_item(item)
                session.emit(
                    "tool_result",
                    tool_use_id=item_id,
                    content=truncate_tool_result_content(content),
                    is_error=is_error,
                )
            elif item_type == "agentMessage":
                session.emit("assistant_message", text=getattr(item, "text", ""))
            return

        if isinstance(notification, ErrorNotification):
            if notification.will_retry:
                # Codex tries again by itself ("Reconnecting... 1/5") and the turn goes on. If it gives up, another
                # one follows that says so.
                logger.info("Codex session %s: %s", session.session_id, notification.error.message)
                return
            self._close_open_items(session, progress)
            # A hard usage or budget refusal is also a reading of the usage limits, and what an offer to go on with
            # Claude is made from. A full context window is not one. `root` can also be a richer model, which equals
            # neither.
            codex_error_info = notification.error.codex_error_info
            code: dict[str, str] = {}
            if codex_error_info is not None:
                from openai_codex.generated.v2_all import CodexErrorInfoValue

                if codex_error_info.root == CodexErrorInfoValue.unauthorized:
                    code = {"code": "signed_out"}
                if codex_error_info.root in (
                    CodexErrorInfoValue.usage_limit_exceeded,
                    CodexErrorInfoValue.session_budget_exceeded,
                ):
                    code = {"code": "limit"}
                    session.emit(
                        "rate_limit",
                        rate_limit_type=HARD_LIMIT,
                        status="rejected",
                        utilization=None,
                        resets_at=None,
                        overage_status=None,
                        overage_resets_at=None,
                        raw=None,
                    )
            progress.failed = True
            session.emit("error", message=getattr(notification.error, "message", _TURN_FAILED), **code)
            return


@dataclass
class _TurnProgress:
    """What `_drive_turn` keeps while it reads one turn."""

    seen_item_ids: set[str] = field(default_factory=set)
    # Calls started and not reported as finished. If the turn ends first nothing else closes them, and they would go on
    # spinning on the phone.
    open_item_ids: set[str] = field(default_factory=set)
    # The phone has been told that this turn failed.
    failed: bool = False


class _CodexSession:
    def __init__(self, session_id: str, *, client: Any, thread: Any):
        self.session_id = session_id
        self.client = client
        self.thread = thread
        self.sequencer = EventSequencer(session_id)
        self.events: asyncio.Queue[Event] = asyncio.Queue()
        self.cwd: Optional[str] = None
        self.model: Optional[str] = None
        self.sandbox: Optional[Any] = None
        # The last reading sent for each usage window.
        self.sent_rate_limits: dict[str, tuple] = {}
        self.current_turn: Optional[Any] = None
        self.progress = _TurnProgress()
        self.stream_task: Optional[asyncio.Task] = None
        self.notification_task: Optional[asyncio.Task] = None
        # From asking for a turn until its first notification. A Cancel that comes then is kept in
        # `interrupt_requested`.
        self.turn_starting = False
        self.interrupt_requested = False
        # Held while a message is handed over, so that a second one cannot start a turn beside the first.
        self.send_lock = asyncio.Lock()
        # The session is being ended, and its Codex process with it.
        self.closing = False
        self._ended = False
        self.end_taken = False  # see OwnSessions

    def turn_is_running(self) -> bool:
        return self.stream_task is not None and not self.stream_task.done()

    def emit(self, type_: str, **data: Any) -> Event:
        event = self.sequencer.emit(type_, **data)
        self.events.put_nowait(event)
        return event

    def end(self, reason: str) -> None:
        if self._ended:
            return
        self._ended = True
        self.emit("session_ended", reason=reason)


def _turn_input(text: str, attachments: Sequence[Any]) -> list:
    """The caption, with a path note for files Codex should open itself, followed by one `LocalImageInput` per
    picture prepared for viewing. Codex's sandbox already lets it read the attachments folder."""
    from openai_codex import LocalImageInput, TextInput

    pictures = [f for f in attachments if f.role == "embed"]
    others = [f for f in attachments if f.role != "embed"]
    caption = text
    if others:
        note = format_attachment_note(others)
        caption = f"{text}\n\n{note}" if text else note
    items: list = [TextInput(text=caption)] if caption else []
    items.extend(LocalImageInput(path=str(f.path)) for f in pictures)
    return items
