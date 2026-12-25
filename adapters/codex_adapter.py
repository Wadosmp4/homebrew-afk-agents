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
import logging
import os
from collections.abc import AsyncIterator, Sequence
from typing import Any, Callable, Optional

from ..attachments import attachment_metadata, format_attachment_note
from .base import UnsupportedOperation
from .base import cancel_and_wait, drain_session_events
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
_HARD_LIMIT_ERROR_RATE_LIMIT_TYPE = "usage_limit"


# Logging in with a key replaces the login stored in the user's own Codex folder, which their terminal uses too. With
# this setting the engine holds the key in memory for this one process, and everything else about their Codex setup
# (settings, instructions, skills, saved sessions) applies as usual.
_KEY_IN_MEMORY_ONLY = 'cli_auth_credentials_store="ephemeral"'


class CodexLoginError(Exception):
    """The separate OpenAI key could not be used without touching the user's own Codex login."""


def _new_client(*, key_in_memory: bool) -> Any:
    from openai_codex import AsyncCodex, CodexConfig

    return AsyncCodex(CodexConfig(config_overrides=(_KEY_IN_MEMORY_ONLY,)) if key_in_memory else None)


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


def _status_from_used_percent(used_percent: int, rate_limit_reached_type: Optional[Any]) -> str:
    """The Claude CLI's status word ("allowed", "allowed_warning", "rejected") for one Codex usage window.
    `rate_limit_reached_type` can report a stop at less than 100%, when a workspace's credits are used up for
    example."""
    if rate_limit_reached_type is not None or used_percent >= _RATE_LIMIT_REJECTED_USED_PERCENT:
        return "rejected"
    if used_percent >= _RATE_LIMIT_APPROACHING_USED_PERCENT:
        return "allowed_warning"
    return "allowed"


def _tool_result_for_item(item: Any) -> tuple[str, bool]:
    """(content, is_error)."""
    item_type = getattr(item, "type", None)
    status = getattr(item, "status", None)
    status_value = getattr(status, "value", status)
    is_error = status_value in ("failed", "declined")
    if item_type == "commandExecution":
        return getattr(item, "aggregated_output", None) or "", is_error
    if item_type == "mcpToolCall":
        error = getattr(item, "error", None)
        if error is not None:
            return str(error), True
        return str(getattr(item, "result", "")), is_error
    if item_type == "fileChange":
        return f"{len(getattr(item, 'changes', []))} file(s) changed", is_error
    if _is_spawn_subagent_call(item):
        return ("Subagent failed" if is_error else "Subagent finished"), is_error
    return "", is_error


class CodexAdapter:
    """Owns every Codex session this companion starts."""

    def __init__(self, client_factory: Optional[ClientFactory] = None, *, cwd: Optional[str] = None):
        self._sessions: dict[str, "_CodexSession"] = {}
        self._client_factory = client_factory
        self._cwd = cwd

    def discover_sessions(self) -> list[str]:
        return list(self._sessions)

    async def connect(
        self,
        session_id: str,
        *,
        cwd: Optional[str] = None,
        model: Optional[str] = None,
        sandbox: Optional[str] = None,
        api_key: Optional[str] = None,
        client_request_id: Optional[str] = None,
    ) -> None:
        """`api_key` is resolved by the caller, never read from this process's own environment: the daemon is the one
        place that knows whether the user chose their separate key ("personal") or the computer's own login
        ("vscode", no key passed). Without a key Codex uses whatever login it finds on this computer; with one, only
        this session does (see `_login_with_key`).

        An unknown `sandbox` raises: a session must not start with other access than the user chose."""
        if session_id in self._sessions:
            raise ValueError(f"session already connected: {session_id}")

        from openai_codex import ApprovalMode

        client = (
            self._client_factory() if self._client_factory is not None else _new_client(key_in_memory=bool(api_key))
        )
        # Until the session below exists nothing else holds the client, so whatever fails here has to close it.
        try:
            sandbox_enum = _sandbox_from_wire(sandbox)
            if api_key:
                await _login_with_key(client, api_key)
            resolved_cwd = cwd or self._cwd
            thread = await client.thread_start(
                approval_mode=ApprovalMode.auto_review, cwd=resolved_cwd, model=model, sandbox=sandbox_enum
            )
        except Exception:
            await client.close()
            raise

        session = _CodexSession(session_id, client=client, thread=thread)
        session.cwd = resolved_cwd
        session.model = model
        session.sandbox = sandbox_enum
        self._sessions[session_id] = session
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
        )
        # For the whole session, not per turn: usage readings come on the client's global stream, whether or not a turn
        # is running.
        session.notification_task = asyncio.create_task(self._drain_account_notifications(session))

    async def send_message(self, session_id: str, text: str, attachments: Sequence[Any] = ()) -> None:
        from openai_codex import TextInput

        session = self._get(session_id)
        if attachments:
            turn_input: Any = _turn_input(text, attachments)
            session.emit("user_message", text=text, attachments=[attachment_metadata(f) for f in attachments])
        else:
            turn_input = TextInput(text=text)
            session.emit("user_message", text=text)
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
        if running is None or running.done():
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
        # `current_turn` points at the new turn only once `thread.turn` returns. A Cancel in between (its own task,
        # like every action) sees `turn_starting` and leaves a request, rather than reaching for the previous turn.
        session.turn_starting = True
        try:
            turn_handle = await session.thread.turn(
                turn_input, model=session.model, sandbox=session.sandbox
            )
        except Exception as exc:
            session.turn_starting = False
            logger.warning("Codex turn failed to start for session %s: %s", session.session_id, exc)
            session.emit("error", message=str(exc))
            return
        session.current_turn = turn_handle
        session.turn_starting = False
        if session.interrupt_requested:
            session.interrupt_requested = False
            await turn_handle.interrupt()
        session.stream_task = asyncio.create_task(self._drive_turn(session, turn_handle))

    async def interrupt(self, session_id: str) -> None:
        # The user may have ended the session at the same moment. Nothing left to cancel then.
        session = self._sessions.get(session_id)
        if session is None:
            return
        if session.turn_starting:
            # `current_turn` is still the one before. `_start_turn` acts on the request once it has the new one.
            session.interrupt_requested = True
            return
        if session.current_turn is not None:
            await session.current_turn.interrupt()

    async def compact(self, session_id: str) -> None:
        session = self._get(session_id)
        try:
            await session.thread.compact()
        except Exception as exc:
            logger.warning("Codex compact failed for session %s: %s", session_id, exc)
            session.emit("error", message=str(exc))

    async def disconnect(self, session_id: str) -> None:
        session = self._sessions.pop(session_id, None)
        if session is None:
            return
        if session.current_turn is not None:
            try:
                await asyncio.wait_for(
                    session.current_turn.interrupt(), timeout=_DISCONNECT_CALL_TIMEOUT_SECONDS
                )
            except asyncio.TimeoutError:
                logger.warning(
                    "interrupting Codex turn on disconnect timed out for session_id=%r - giving up and proceeding with cleanup",
                    session_id,
                )
            except Exception:
                logger.exception("failed to interrupt Codex turn on disconnect for session_id=%r", session_id)
        await cancel_and_wait(session.stream_task)
        await cancel_and_wait(session.notification_task)
        # Whatever closing does, `session.end` below must run: nobody else can tell the phone that the session is over.
        try:
            await asyncio.wait_for(session.client.close(), timeout=_DISCONNECT_CALL_TIMEOUT_SECONDS)
        except asyncio.TimeoutError:
            logger.warning(
                "closing Codex client on disconnect timed out for session_id=%r - giving up and proceeding with cleanup",
                session_id,
            )
        except Exception:
            logger.exception("failed to close Codex client on disconnect for session_id=%r", session_id)
        session.end("disconnected")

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

    async def subscribe(self, session_id: str) -> AsyncIterator[Event]:
        """This session's events as they occur, until it ends or a turn fails (see `drain_session_events`)."""
        session = self._get(session_id)
        async for event in drain_session_events(session):
            yield event

    def _get(self, session_id: str) -> "_CodexSession":
        session = self._sessions.get(session_id)
        if session is None:
            raise KeyError(f"no such Codex session: {session_id}")
        return session

    async def _drive_turn(self, session: "_CodexSession", turn_handle: Any) -> None:
        """Turns the notifications of one turn into events until it is over. A task of its own, so that `send_message`
        returns when the turn has started."""
        seen_item_ids: set[str] = set()
        # Calls started and not reported as finished. If the turn ends first nothing else closes them, and they would go
        # on spinning on the phone.
        open_item_ids: set[str] = set()
        try:
            async for raw_notification in turn_handle.stream():
                # The SDK wraps each one as Notification(method, payload).
                notification = (
                    raw_notification.payload if hasattr(raw_notification, "payload") else raw_notification
                )
                await self._handle_notification(session, notification, seen_item_ids, open_item_ids)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("Codex turn stream crashed for session %s: %s", session.session_id, exc)
            # Before "error", which ends the subscription.
            self._emit_synthetic_errors_for_open_items(session, open_item_ids)
            session.emit("error", message=str(exc))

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
        """One `rate_limit` event per usage window. Codex names its two windows only "primary" and "secondary". Its
        percent becomes the fraction Claude's readings use; the fields it has no counterpart for are None."""
        for rate_limit_type, window in (("primary", snapshot.primary), ("secondary", snapshot.secondary)):
            if window is None:
                continue
            session.emit(
                "rate_limit",
                rate_limit_type=rate_limit_type,
                status=_status_from_used_percent(window.used_percent, snapshot.rate_limit_reached_type),
                utilization=window.used_percent / 100.0,
                resets_at=window.resets_at,
                overage_status=None,
                overage_resets_at=None,
                raw=None,
            )

    @staticmethod
    def _emit_synthetic_errors_for_open_items(session: "_CodexSession", open_item_ids: set[str]) -> None:
        """Closes every call still open with a failed result (see `open_item_ids` in `_drive_turn`)."""
        for item_id in sorted(open_item_ids):
            session.emit(
                "tool_result", tool_use_id=item_id, content="Turn ended before this finished", is_error=True
            )
        open_item_ids.clear()

    async def _handle_notification(
        self, session: "_CodexSession", notification: Any, seen_item_ids: set[str], open_item_ids: set[str]
    ) -> None:
        from openai_codex.models import (
            ErrorNotification,
            ItemCompletedNotification,
            ItemStartedNotification,
            TurnCompletedNotification,
        )

        if isinstance(notification, TurnCompletedNotification):
            # The last message of a turn, whether it completed, failed or was interrupted. A command that was running
            # when it was stopped is never reported as finished, and would go on spinning on the phone.
            self._emit_synthetic_errors_for_open_items(session, open_item_ids)
            # What tells the phone that the agent is done and it is the user's turn, as SDKAdapter does.
            session.emit("waiting_for_input", subtype="codex_turn_completed")
            return

        if isinstance(notification, ItemStartedNotification):
            item = notification.item.root if hasattr(notification.item, "root") else notification.item
            item_type = getattr(item, "type", None)
            item_id = getattr(item, "id", None)
            if (item_type in _TOOL_ITEM_TYPES or _is_spawn_subagent_call(item)) and item_id not in seen_item_ids:
                seen_item_ids.add(item_id)
                if item_id is not None:
                    open_item_ids.add(item_id)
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
                open_item_ids.discard(item_id)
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
            # Before "error", which ends the subscription.
            self._emit_synthetic_errors_for_open_items(session, open_item_ids)
            # A hard usage or budget refusal is also a reading of the usage limits, and what an offer to go on with
            # Claude is made from. A full context window is not one. `root` can also be a richer model, which equals
            # neither.
            codex_error_info = notification.error.codex_error_info
            if codex_error_info is not None:
                from openai_codex.generated.v2_all import CodexErrorInfoValue

                if codex_error_info.root in (
                    CodexErrorInfoValue.usage_limit_exceeded,
                    CodexErrorInfoValue.session_budget_exceeded,
                ):
                    session.emit(
                        "rate_limit",
                        rate_limit_type=_HARD_LIMIT_ERROR_RATE_LIMIT_TYPE,
                        status="rejected",
                        utilization=None,
                        resets_at=None,
                        overage_status=None,
                        overage_resets_at=None,
                        raw=None,
                    )
            session.emit("error", message=getattr(notification.error, "message", "Codex turn failed"))
            return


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
        self.current_turn: Optional[Any] = None
        self.stream_task: Optional[asyncio.Task] = None
        self.notification_task: Optional[asyncio.Task] = None
        # Between asking for a turn and having its handle. A Cancel that comes then is kept in `interrupt_requested`.
        self.turn_starting = False
        self.interrupt_requested = False
        # Held while a message is handed over, so that a second one cannot start a turn beside the first.
        self.send_lock = asyncio.Lock()
        self._ended = False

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
