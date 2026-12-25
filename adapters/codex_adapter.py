"""Multi-Agent Adapter plan (009), U3: an OpenAI Codex CLI adapter proving
`AdapterProtocol` (companion/adapters/base.py) against a real second agent,
mirroring `SDKAdapter`/`_Session`'s two-level structure as closely as
Codex's actual SDK allows.

Spiked hands-on against the real `openai-codex` PyPI package (v0.147.0)
before writing this, per the plan's own execution note - two findings
that reshaped scope versus the plan's original assumption:

1. The SDK genuinely exists and is well-formed: `AsyncCodex.thread_start()`
   returns an `AsyncThread`; `thread.turn(TextInput(...))` returns an
   `AsyncTurnHandle` whose `.stream()` yields typed `Notification`s live as
   the turn progresses - `ItemStartedNotification`/`ItemCompletedNotification`
   carry a `ThreadItem` discriminated by a `type` string
   ("commandExecution", "mcpToolCall", "fileChange", "agentMessage", ...),
   which maps directly onto this app's existing `tool_call`/`tool_result`/
   `assistant_message` event shapes - no new EVENT_TYPES needed.
2. `ApprovalMode` is a coarse, thread-level, two-value enum
   (`deny_all`/`auto_review`) - there is no per-tool-call interactive
   callback like `claude_agent_sdk`'s `can_use_tool`. A real interactive
   approval loop only exists through Codex's separate hooks/Guardian-review
   system, which this plan explicitly scoped out of this round (that's
   `ObserveAdapter`'s model, not `SDKAdapter`'s). Per product decision:
   this adapter ships without interactive approval - Codex sessions run
   under `ApprovalMode.auto_review` (Codex's own built-in judgment), and
   `respond_to_permission`/`set_session_auto_approve` are
   `UnsupportedOperation`, the same precedent `ObserveAdapter` already
   sets for a capability one adapter genuinely lacks.

`compact` IS implemented for real (`AsyncThread.compact()` exists on the
real SDK) - no reason to leave working functionality unsupported.

Subagent visibility (user-reported: Codex sessions showed no equivalent of
Claude's "Running subagent" indicator at all, and Cancel had nothing to
reach): a `collabAgentToolCall` item with `tool == CollabAgentTool.
spawn_agent` is Codex's own subagent-dispatch primitive - mapped onto the
same `tool_call`/`tool_result` shape as `commandExecution` etc., using the
literal tool name `"Task"` so mobile's existing Claude-authored rendering
(mobile/lib/toolDescriptions.ts) picks it up with no Codex-specific mobile
code. Unlike claude_agent_sdk's Task tool, there is no SDK-level
`stop_task`-equivalent to cancel *just* the subagent - see
_is_spawn_subagent_call's own docstring for the other CollabAgentTool
values this deliberately excludes. The existing plain `interrupt()`
(already sent by the phone's Cancel button whenever a turn is active) is
the only cancellation path; since a `collabAgentToolCall` item is a normal
child item of the same turn, not a claude_agent_sdk-style detached
background process, interrupting the turn also stops it - there is no
known equivalent of Claude's "subagent outlives the turn" scenario to
cover here.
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

# Item `type` discriminators this adapter maps onto tool_call/tool_result -
# see the module docstring's spike-finding #1. Anything else (reasoning,
# plan updates, web search, etc.) is not yet surfaced as its own event;
# R3 only requires "at minimum" tool-call/tool-result/permission-request-
# equivalent coverage, not an exhaustive mapping of Codex's full item set.
_TOOL_ITEM_TYPES = ("commandExecution", "mcpToolCall", "fileChange")

# Code-review fix (P2): matches sdk_adapter.py's own
# _LIVE_CONTROL_REQUEST_TIMEOUT_SECONDS pattern - disconnect()'s calls
# into the Codex SDK (current_turn.interrupt()/client.close()) had no
# bound at all, unlike every one of sdk_adapter.py's own live-control
# requests. An unresponsive subprocess on either call would hang
# disconnect() (and therefore disconnect_all() at daemon shutdown)
# indefinitely. Defined locally rather than importing sdk_adapter's own
# constant - these two adapter modules otherwise share no runtime
# coupling, and the value itself is the only thing worth mirroring.
_DISCONNECT_CALL_TIMEOUT_SECONDS = 10.0

# Multi-Agent Adapter plan (009), U1: Codex's own AccountRateLimitsUpdated
# snapshot has no CLI-computed "approaching" concept the way Claude's own
# allowed/allowed_warning/rejected tri-state does (claude_agent_sdk's CLI
# decides that server-side and just tells this app the resulting status) -
# these two thresholds synthesize the same vocabulary from Codex's raw
# used_percent (a 0-100 int). A starting default per the plan's own KTD1,
# tunable later; not derived from any documented Codex behavior.
_RATE_LIMIT_REJECTED_USED_PERCENT = 100
_RATE_LIMIT_APPROACHING_USED_PERCENT = 85

# Code-review fix (P2): _drain_account_notifications previously died
# permanently on any single non-cancellation exception from
# next_notification() - a plausible transient blip against the documented-
# unstable private SDK attribute it reaches into (see that method's own
# docstring) would silently and permanently disable Codex rate-limit
# visibility for the rest of the session. These bound a short backoff-and-
# retry loop instead: consecutive failures reset to 0 on any successful
# notification, so a session that's mostly healthy never approaches the cap
# - only a truly persistent failure (e.g. the private attribute genuinely
# disappearing in a future SDK release) exhausts it and gives up.
_DRAIN_RETRY_BASE_DELAY_SECONDS = 1.0
_DRAIN_RETRY_MAX_DELAY_SECONDS = 30.0
_DRAIN_MAX_CONSECUTIVE_FAILURES = 5

# Code-review fix (P2): the rate_limit_type used for a hard usage/budget
# rejection surfaced via ErrorNotification.codex_error_info (see
# _handle_notification's own comment on this emission) - this
# ErrorNotification carries no specific primary/secondary window of its
# own, unlike AccountRateLimitsUpdatedNotification, so a stable sentinel
# distinct from those window names (and from Claude's own five_hour/
# seven_day/... vocabulary) is used instead of a stale guess.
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
    """A `collabAgentToolCall` item's own `tool` field distinguishes actually
    spawning a new subagent (`spawnAgent`) from the other multi-agent
    management calls on an *already-running* one (`sendInput`/`resumeAgent`/
    `wait`/`closeAgent`) - only the former is a new "Running subagent" the
    phone hasn't seen yet; the others are follow-up management calls on it,
    not additional dispatches, and mapping them the same way would show a
    fresh "Running subagent" bubble for what's really one ongoing subagent's
    lifecycle. See _handle_notification's own comment for why this is kept
    separate from _TOOL_ITEM_TYPES's generic type-only dispatch."""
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
        # "Task" (not a Codex-native name) deliberately matches
        # claude_agent_sdk's own Task-tool dispatch verbatim - mobile/lib/
        # toolDescriptions.ts already renders tool: "Task" as "Running
        # subagent" with zero Codex-specific mobile code needed.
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
        # toolDescriptions.ts's Task case reads description ?? prompt -
        # Codex's own spawn call only ever carries `prompt`.
        return {"prompt": getattr(item, "prompt", None) or ""}
    return {}


def _sandbox_from_wire(sandbox: Optional[str]) -> Optional[Any]:
    """Codex Model & Sandbox Config plan (001), simplify pass: the one
    place the wire-string -> Sandbox enum conversion lives, called from both
    connect() and set_session_sandbox() - previously duplicated in each.
    `sandbox` is a wire string using the SDK's *member name* convention
    ("workspace_write"), not its hyphenated enum *value* ("workspace-write"),
    so this is always a name-based `Sandbox[sandbox]` lookup, never
    `Sandbox(sandbox)` - the latter raises ValueError for every valid wire
    string. Returns None unchanged for a None input (connect()'s own
    "no sandbox requested" case); raises KeyError for an unrecognized name,
    same as a bare `Sandbox[sandbox]` would - each call site decides for
    itself whether that should propagate (connect(), fail-closed) or be
    caught (set_session_sandbox(), fail-soft)."""
    from openai_codex import Sandbox

    return Sandbox[sandbox] if sandbox is not None else None


def _status_from_used_percent(used_percent: int, rate_limit_reached_type: Optional[Any]) -> str:
    """Maps one Codex RateLimitWindow's raw used_percent (plus the
    snapshot-level rate_limit_reached_type, which can report a hard stop
    for reasons other than used_percent hitting 100 - e.g. workspace
    credits depleted) onto the same RateLimitStatus vocabulary Claude
    sessions already report ("allowed" | "allowed_warning" | "rejected" -
    see claude_agent_sdk.types.RateLimitInfo). See the module-level
    threshold constants' own comment for why these specific numbers."""
    if rate_limit_reached_type is not None or used_percent >= _RATE_LIMIT_REJECTED_USED_PERCENT:
        return "rejected"
    if used_percent >= _RATE_LIMIT_APPROACHING_USED_PERCENT:
        return "allowed_warning"
    return "allowed"


def _tool_result_for_item(item: Any) -> tuple[str, bool]:
    """Returns (content, is_error), matching sdk_adapter.py's own
    tool_result shape."""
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
    """Owns every Codex-driven session this companion starts, mirroring
    SDKAdapter's own role for Claude Code sessions."""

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

        Codex Model & Sandbox Config plan (001), U1: `sandbox` is converted
        via the shared `_sandbox_from_wire()` helper above (name-based
        lookup, not value-based - see its own docstring for why). An
        unrecognized wire string raises (KeyError) here and propagates
        uncaught out of connect() - fails closed at daemon.py's existing
        start_session outer exception handler, no new handling needed in
        this adapter."""
        # Code-review fix (P1): unlike SDKAdapter.connect() (which raises
        # if session_id is already connected), this used to just overwrite
        # the dict entry outright - orphaning the previous session's
        # client/thread (never closed) and leaking its stream_task if a
        # turn was still in flight (never cancelled). Same guard
        # SDKAdapter's own connect() uses.
        if session_id in self._sessions:
            raise ValueError(f"session already connected: {session_id}")

        from openai_codex import ApprovalMode

        client = (
            self._client_factory() if self._client_factory is not None else _new_client(key_in_memory=bool(api_key))
        )
        # Code-review fix: a failure anywhere in this setup sequence must
        # not leak the just-constructed client - nothing else can reach it
        # to close it otherwise, since it's never stored until the
        # _CodexSession below is actually created. This also covers an
        # unrecognized sandbox string's KeyError, which must close the
        # client identically to any other setup failure.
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
        # KTD4: agent="codex" is the only shape difference from SDKAdapter's
        # own session_started - mobile reads it for KTD5's minimal labeling,
        # defaulting to "claude_code" everywhere else so no existing event
        # payload needs to change shape.
        #
        # code-review finding: model/sandbox must be included here, matching
        # SDKAdapter's own session_started (which carries model/permission_mode) -
        # the dashboard's derivedModel/derivedSandbox both read the latest of
        # session_started or a live session_model/session_sandbox event, so
        # without these fields a freshly created Codex session showed
        # "Default"/"Workspace write" regardless of what was actually chosen,
        # until some later live change happened to fire its own event. Wire
        # strings (model/sandbox as passed in, not sandbox_enum) match what
        # set_session_model/set_session_sandbox already emit on a live change.
        #
        # Merge (main): client_request_id (bug fix, user report - 2aba83b)
        # mirrors sdk_adapter.py's own connect() - mobile's reduceEvent()
        # matches ANY session_started event by client_request_id regardless
        # of agent, not just SDK-owned ones.
        session.emit(
            "session_started",
            mode="sdk_owned",
            agent="codex",
            cwd=resolved_cwd,
            model=model,
            sandbox=sandbox,
            client_request_id=client_request_id,
        )
        # U1: one long-lived background task per session (started here, not
        # per-turn like stream_task) - AccountRateLimitsUpdatedNotification
        # arrives on the client's *global* notification stream, independent
        # of whatever turn is or isn't currently running, so this has to
        # cover the session's entire lifetime rather than a single
        # send_message() call. See _drain_account_notifications's own
        # docstring for the private-attribute access path this depends on.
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
        # Code-review fix: lenient lookup, matching SDKAdapter.interrupt()'s
        # own deliberate leniency - daemon.py's unordered per-action
        # asyncio.create_task dispatch can race a "Cancel" against an "End
        # Session" tapped on the same session in close succession, and the
        # session may already be gone from self._sessions by the time this
        # runs. The raising _get() reintroduced the exact KeyError
        # SDKAdapter's own test_interrupt_is_a_clean_noop_when_end_session_
        # already_won_the_race exists to pin.
        session = self._sessions.get(session_id)
        if session is None:
            return
        if session.turn_starting:
            # See send_message's own comment on turn_starting: current_turn
            # is guaranteed stale (either None, or the previous, already-
            # finished turn) for the whole window a new turn is still being
            # set up - touching it here would either no-op or interrupt the
            # wrong turn. Record the request instead; send_message honors
            # it the instant the real turn handle exists.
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
        # cancel_and_wait: cancel() only schedules cancellation - without
        # awaiting each task afterward, it can still be pending when the
        # caller (or a test's event loop) tears down, which asyncio reports
        # as "Task was destroyed but it is pending!". notification_task in
        # particular otherwise loops forever (see its own docstring).
        await cancel_and_wait(session.stream_task)
        await cancel_and_wait(session.notification_task)
        # Code-review fix: close() must not skip session.end() - the
        # session is already popped from self._sessions above, so if close()
        # raises here, nothing else will ever emit session_ended, stranding
        # any forwarder/subscriber blocked on session.events.get().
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
        """Mirrors SDKAdapter.disconnect_all() - see its own docstring for
        why daemon shutdown needs this rather than letting active sessions'
        stream_tasks leak."""
        for session_id in self.discover_sessions():
            await self.disconnect(session_id)

    async def respond_to_permission(
        self, session_id: str, request_id: str, decision: str, *, message: str = ""
    ) -> UnsupportedOperation:
        # See module docstring's spike-finding #2: no per-call interactive
        # approval exists in the SDK surface this adapter integrates with.
        return UnsupportedOperation(
            operation="respond_to_permission", reason="not supported for Codex sessions"
        )

    def set_session_auto_approve(self, session_id: str, auto_approve: Optional[bool] = None) -> bool:
        # Not part of AdapterProtocol (see base.py), kept for parity with
        # ObserveAdapter's method of this name. False is the same "no-op,
        # nothing to apply" signal ObserveAdapter uses for an unknown
        # session_id; Codex has no per-session auto-approve to set, only the
        # coarse, thread-level ApprovalMode.
        return False

    def set_session_model(self, session_id: str, model: Optional[str]) -> bool:
        """Codex Model & Sandbox Config plan (001), U1: no SDK round-trip -
        purely local state, applied starting with the session's next
        send_message()/turn() call (KTD2). Mirrors sdk_adapter.py's own
        set_session_model emit/return-bool shape, minus its
        asyncio.wait_for/CLIConnectionError handling, which this
        local-state-only path doesn't need."""
        session = self._sessions.get(session_id)
        if session is None:
            return False
        session.model = model
        session.emit("session_model", model=model)
        return True

    def set_session_sandbox(self, session_id: str, sandbox: Optional[str]) -> bool:
        """Same shape as set_session_model above. Uses the same shared
        `_sandbox_from_wire()` helper connect() does, but an unrecognized
        wire string is caught here (unlike connect()'s deliberate fail-closed
        raise) since this is a live user action against an already-running
        session, not session creation - returns False and leaves the
        session's stored sandbox unchanged rather than raising.

        code-review finding: `sandbox=None` must fail the same way as any
        other unrecognized value here, even though `_sandbox_from_wire(None)`
        itself returns None (no exception) - that None-passthrough is only
        correct for connect()'s own "no sandbox requested" semantics. Left
        unguarded, a live action missing its sandbox field would silently
        clear session.sandbox to None instead of leaving it unchanged, and
        the next turn() call would send the real SDK no sandbox override at
        all - a fail-open regression on a safety-relevant control."""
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
        """See drain_session_events's own docstring - the terminal-event
        drain there is what first caught, and fixed, this exact bug: a
        Codex hard-rejection's "rate_limit" immediately followed by "error"
        (see _handle_notification's own comment on that emission) used to
        silently orphan the agent_limit_offer daemon.py raises reacting to
        "rate_limit", since it landed behind the already-queued "error"."""
        session = self._get(session_id)
        async for event in drain_session_events(session):
            yield event

    def _get(self, session_id: str) -> "_CodexSession":
        session = self._sessions.get(session_id)
        if session is None:
            raise KeyError(f"no such Codex session: {session_id}")
        return session

    async def _drive_turn(self, session: "_CodexSession", turn_handle: Any) -> None:
        """Consumes the turn's live notification stream and translates each
        item into the shared Event model, mirroring how SDKAdapter's
        read_loop translates claude_agent_sdk messages. Runs as a background
        task (send_message returns as soon as the turn starts, not once it
        finishes) so the phone sees tool calls/results as they happen."""
        seen_item_ids: set[str] = set()
        # Code-review fix (P2, prior review, previously unapplied):
        # `open_item_ids` tracks any tool-call item (including a
        # collabAgentToolCall/spawnAgent "Task" dispatch) that's been
        # started but not yet completed. Codex's own Task-tool aliasing
        # deliberately doesn't emit a claude_agent_sdk-style task_update
        # (see module docstring) - the mobile transcript's "Running
        # subagent" bubble (or any other still-open tool_call) is only
        # ever cleared by this adapter's own tool_result event. If the
        # turn errors (either the stream itself crashing below, or Codex
        # reporting ErrorNotification - see _handle_notification) before a
        # still-open item's own ItemCompletedNotification ever arrives,
        # nothing else would ever emit that closing tool_result, leaving
        # the phone showing a permanently "running" bubble with no cancel
        # affordance.
        open_item_ids: set[str] = set()
        try:
            async for raw_notification in turn_handle.stream():
                # Code-review fix (P0): stream() yields the SDK's own
                # Notification(method, payload) wrapper (see
                # _drain_account_notifications's own docstring for the
                # source citation) - _handle_notification's isinstance
                # checks below need the unwrapped payload, the same
                # hasattr-guarded unwrap already used there.
                notification = (
                    raw_notification.payload if hasattr(raw_notification, "payload") else raw_notification
                )
                await self._handle_notification(session, notification, seen_item_ids, open_item_ids)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("Codex turn stream crashed for session %s: %s", session.session_id, exc)
            # Order matters: subscribe() stops forwarding this session's
            # events entirely as soon as it yields one typed "error" (see
            # its own docstring) - emitting the synthetic tool_result(s)
            # first means they still reach a live subscriber; emitting
            # them after "error" would queue them somewhere nothing is
            # listening to any more.
            self._emit_synthetic_errors_for_open_items(session, open_item_ids)
            session.emit("error", message=str(exc))

    async def _drain_account_notifications(self, session: "_CodexSession") -> None:
        """Multi-Agent Adapter plan (009), U1: consumes the client's
        *global* notification stream (independent of any particular
        turn/thread) for as long as the session lives, watching for
        AccountRateLimitsUpdatedNotification - mirrors _drive_turn's own
        task-loop shape, but this one is started once in connect() rather
        than once per send_message(), since rate-limit snapshots can arrive
        with no turn active at all.

        `session.client._client.next_notification()` reaches AsyncCodex's
        internal `_client` (an AsyncCodexClient) directly - AsyncCodex
        itself exposes no public next_notification() method. This is a
        documented stability risk (see the plan's own KTD1): an
        undocumented private attribute of the real SDK, not part of its
        public contract, that could change across openai-codex releases
        with no deprecation warning.

        Own-research finding (verified directly against the installed
        openai-codex 0.147.0 source, not carried over from the plan's own
        assumption): next_notification() returns the SDK's own
        `Notification(method, payload)` wrapper dataclass
        (openai_codex/client.py's MessageRouter.next_global_notification,
        used identically by AsyncTurnHandle.stream() for turn-scoped
        notifications) - not the raw typed payload directly. `.payload` is
        unwrapped below using the same hasattr-guarded convention
        _handle_notification's own ItemStartedNotification/
        ItemCompletedNotification branches already use for ThreadItem's
        analogous root-model wrapping, rather than assuming the attribute
        is always present.

        Code-review fix (P2): a transient failure from next_notification()
        itself no longer ends this loop for the rest of the session's life
        - it retries with a short backoff, up to
        _DRAIN_MAX_CONSECUTIVE_FAILURES in a row (resetting on any
        subsequent success), unlike _drive_turn's own stream crash handling
        (there's no in-flight turn state to reconcile here - no open
        tool-call items, no turn to mark errored - this is a side-channel
        feed, not the turn's own result path). A failure while *processing*
        an already-received notification is narrower (the fetch itself
        succeeded) and is logged and skipped without counting against the
        retry cap."""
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
        """KTD1: a RateLimitSnapshot carries up to two independent windows
        (primary/secondary) with no Codex equivalent to Claude's own
        window-identity strings ("five_hour"/"seven_day"/...) - "primary"/
        "secondary" (the SDK's own field names) are used as rate_limit_type
        instead. Mobile's RATE_LIMIT_LABEL falls back to the raw string for
        anything it doesn't recognize (confirmed against
        SessionDashboardScreen.tsx), so this doesn't break the existing
        Usage Limits modal - it just shows an unlabeled window key until a
        later unit gives Codex's windows their own labels.

        utilization is normalized from Codex's 0-100 int used_percent to
        the 0.0-1.0 fraction Claude's own rate_limit event already reports
        (mobile renders `utilization * 100` directly) - confirmed against
        SessionDashboardScreen.tsx's own rendering, not assumed from the
        plan text alone.

        overage_status/overage_resets_at/raw are Claude-specific (pay-as-
        you-go overage, and the CLI's own raw wire dict) - Codex has no
        equivalent for any of the three, so all stay None rather than
        fabricating a value, matching sdk_adapter.py's own field shape."""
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
        """See _drive_turn's own comment on `open_item_ids` for why this
        exists. Emits one synthetic is_error tool_result per still-open
        item_id, same (tool_use_id, content, is_error) shape every other
        tool_result emission in this adapter already uses (see
        _tool_result_for_item)."""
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
            # `or _is_spawn_subagent_call(item)`: a `collabAgentToolCall`
            # item's own type isn't in _TOOL_ITEM_TYPES (it isn't an
            # ordinary command/MCP/file-change tool), but a spawnAgent call
            # specifically should still render as "Running subagent" -
            # mirroring claude_agent_sdk's own Task-tool dispatch (see
            # mobile/lib/toolDescriptions.ts) so the phone shows the same
            # thing, and Cancel's existing interrupt() has something visible
            # to be canceling.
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
            # Code-review fix (P2): see _drive_turn's own comment on
            # open_item_ids - an ErrorNotification is Codex's own in-band
            # "this turn failed" signal, same real-world trigger the
            # module docstring describes ("if a Codex turn errors between
            # a subagent's start and completion notifications"), not only
            # a hard stream crash. Emitted *before* "error" below - see
            # _drive_turn's except-branch comment on why the order matters
            # (subscribe() stops forwarding once it yields an "error").
            self._emit_synthetic_errors_for_open_items(session, open_item_ids)
            # U1: usage_limit_exceeded/session_budget_exceeded are Codex's
            # own hard usage/budget rejections - alongside the existing
            # generic "error" below (not instead of it, per KTD1), also
            # emit "rate_limit" with a rejected status so the phone's
            # existing Usage Limits modal (built for Claude's own rejected
            # status) picks this up with no Codex-specific mobile code.
            # context_window_exceeded is a per-turn context overflow, not a
            # usage/quota condition - deliberately excluded (see the plan's
            # own scope note), and codex_error_info is itself optional, so
            # neither case reaches this block at all.
            #
            # Code-review fix (P2): this used to emit rate_limit_type=None,
            # which both known consumers (this app's own daemon.py
            # _handle_rate_limit_reading, and SessionDashboardScreen.tsx's
            # rate_limit handler) treat as "nothing to key on" and silently
            # drop - so the whole point of this emission (Usage Limits
            # modal update, and a new agent_limit_offer for the exact hard-
            # rejection scenario the Agent Limit Handoff feature exists for)
            # never happened. This ErrorNotification carries no specific
            # window of its own to attribute the rejection to (unlike
            # AccountRateLimitsUpdatedNotification's primary/secondary), so
            # rather than guessing at a stale last-seen window, this uses a
            # stable sentinel type distinct from both those window names and
            # from Claude's own vocabulary (five_hour/seven_day/...) - the
            # (agent, rate_limit_type) key this feeds into already includes
            # `agent`, so no cross-agent collision risk.
            #
            # codex_error_info.root: CodexErrorInfo is a RootModel wrapping
            # either the plain CodexErrorInfoValue enum or one of several
            # richer error-detail models - only the enum member form is
            # ever one of the two rate-limit values, so comparing `root`
            # directly (rather than assuming it's always the enum) is safe:
            # `in` against richer model instances is simply False, never an
            # exception.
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
        # U1: distinct from stream_task - this one is started once in
        # connect() and lives for the whole session, not per-turn. See
        # _drain_account_notifications's own docstring.
        self.notification_task: Optional[asyncio.Task] = None
        # Code-review fix (P2): see send_message/interrupt's own comments -
        # `turn_starting` covers the window between dispatching
        # `thread.turn(...)` and it actually resolving into `current_turn`;
        # `interrupt_requested` records a Cancel that arrived during that
        # window, so it can be honored the instant the turn handle exists
        # instead of being silently missed.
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
