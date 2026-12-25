"""Tests for companion/adapters/codex_adapter.py.

The real `openai-codex` package is installed in this dev environment (used
for the plan's own hands-on spike - see codex_adapter.py's module
docstring), but no test here makes a real subprocess or network call: a
fake client/thread/turn-handle stand in for AsyncCodex/AsyncThread/
AsyncTurnHandle (mirroring test_sdk_adapter.py's FakeSDKClient
convention), while every *event/notification shape* is a real
openai_codex.models/generated dataclass - only the transport boundary is
faked, matching that file's own module docstring rationale."""
from __future__ import annotations

import asyncio

import pytest
from openai_codex.generated.v2_all import (
    AgentMessageThreadItem,
    CodexErrorInfo,
    CodexErrorInfoValue,
    CollabAgentTool,
    CollabAgentToolCallStatus,
    CollabAgentToolCallThreadItem,
    CommandExecutionStatus,
    CommandExecutionThreadItem,
    McpToolCallStatus,
    McpToolCallThreadItem,
    RateLimitReachedType,
    RateLimitSnapshot,
    RateLimitWindow,
    ThreadItem,
    Turn,
    TurnError,
    TurnStatus,
)
from openai_codex.models import (
    AccountRateLimitsUpdatedNotification,
    ErrorNotification,
    ItemCompletedNotification,
    ItemStartedNotification,
    Notification,
    TurnCompletedNotification,
    TurnStartedNotification,
)

from openai_codex import Sandbox

from companion.adapters.base import AdapterProtocol
from companion.adapters.codex_adapter import CodexAdapter, UnsupportedOperation

_STOP = object()


class FakeTurnHandle:
    """Stands in for AsyncTurnHandle - stream() is the real surface
    _drive_turn consumes; tests push notifications onto it directly,
    the same way test_sdk_adapter.py's FakeSDKClient.push feeds
    receive_messages().

    Code-review fix: the real AsyncTurnHandle.stream() yields the SDK's own
    Notification(method, payload) wrapper dataclass (see
    openai_codex/api.py's stream(), which forwards next_turn_notification()'s
    return value unchanged) - never the bare typed payload. push() wraps
    whatever's given the same way, so tests exercise the real stream() shape
    instead of one _drive_turn's isinstance checks could never see in
    production."""

    def __init__(self):
        self._notifications: asyncio.Queue = asyncio.Queue()
        self.begun = False
        self.interrupted = False
        self.steered: list = []
        self.raise_on_steer: Exception | None = None

    def push(self, notification) -> None:
        wrapped = (
            notification
            if isinstance(notification, Notification)
            else Notification(method=type(notification).__name__, payload=notification)
        )
        self._notifications.put_nowait(wrapped)

    def stop(self) -> None:
        self._notifications.put_nowait(_STOP)

    async def stream(self):
        # As the engine does: it answers `thread.turn` first and begins the turn a few milliseconds later.
        await asyncio.sleep(0)
        self.begun = True
        turn = Turn(id="turn-1", items=[], status=TurnStatus.in_progress)
        yield Notification(method="turn/started", payload=TurnStartedNotification(threadId="t1", turn=turn))
        while True:
            notification = await self._notifications.get()
            if notification is _STOP:
                return
            yield notification

    async def interrupt(self) -> None:
        if not self.begun:
            raise RuntimeError("no active turn to interrupt")
        self.interrupted = True
        self.stop()

    async def steer(self, input) -> None:
        if self.raise_on_steer is not None:
            raise self.raise_on_steer
        self.steered.append(input)


class FakeThread:
    """Stands in for AsyncThread."""

    def __init__(self):
        self.turns: list[FakeTurnHandle] = []
        self.turn_kwargs: list[dict] = []
        self.turn_inputs: list = []
        self.compact_calls = 0
        self.raise_on_turn: Exception | None = None
        self.raise_on_compact: Exception | None = None

    async def turn(self, input, **kwargs):
        if self.raise_on_turn is not None:
            raise self.raise_on_turn
        self.turn_kwargs.append(kwargs)
        self.turn_inputs.append(input)
        handle = FakeTurnHandle()
        self.turns.append(handle)
        return handle

    async def compact(self):
        self.compact_calls += 1
        if self.raise_on_compact is not None:
            raise self.raise_on_compact


class FakeGlobalNotificationStream:
    """Stands in for AsyncCodexClient (AsyncCodex's own internal `_client`
    attribute) - _drain_account_notifications reaches
    session.client._client.next_notification() directly, since AsyncCodex
    itself exposes no public method for it (see that method's own
    docstring). Blocks forever when nothing has been pushed, the same way
    the real SDK's next_notification() blocks on an empty global
    notification queue - so a test that never calls push() sees the drain
    task sit idle rather than erroring or busy-looping."""

    def __init__(self):
        self._notifications: asyncio.Queue = asyncio.Queue()

    def push(self, notification) -> None:
        self._notifications.put_nowait(notification)

    def push_error(self, exc: BaseException) -> None:
        """Code-review fix (P2) test support: queues an exception to be
        raised BY next_notification() itself (a transient SDK-level
        failure), distinct from push()'s normal notification delivery -
        exercises _drain_account_notifications's own retry-with-backoff
        path rather than its separate notification-processing try/except."""
        self._notifications.put_nowait(exc)

    async def next_notification(self):
        item = await self._notifications.get()
        if isinstance(item, BaseException):
            raise item
        return item


class FakeCodexClient:
    """Stands in for AsyncCodex."""

    def __init__(self):
        self.threads: list[FakeThread] = []
        self.thread_start_kwargs: list[dict] = []
        self.logged_in_with: str | None = None
        self.closed = False
        self.close_calls = 0
        self.raise_on_thread_start: Exception | None = None
        self.raise_on_close: Exception | None = None
        # Own research finding (verified against the installed openai-codex
        # 0.147.0 source, not assumed from the plan text): AsyncCodex's own
        # internal attribute really is named `_client` and really does
        # expose an async next_notification() - see codex_adapter.py's
        # _drain_account_notifications docstring for the full citation.
        self._client = FakeGlobalNotificationStream()

    async def login_api_key(self, api_key: str) -> None:
        self.logged_in_with = api_key

    async def thread_start(self, **kwargs):
        if self.raise_on_thread_start is not None:
            raise self.raise_on_thread_start
        thread = FakeThread()
        self.threads.append(thread)
        self.thread_start_kwargs.append(kwargs)
        return thread

    async def close(self) -> None:
        self.close_calls += 1
        if self.raise_on_close is not None:
            raise self.raise_on_close
        self.closed = True


@pytest.fixture
async def adapter(monkeypatch):
    """Mirrors test_sdk_adapter.py's own `adapter` fixture teardown - a
    session connect()'d here but never explicitly disconnect()'d by the
    test body would otherwise leave its stream_task running forever,
    cancel()'d by nothing and awaited by no one, leaked until the
    interpreter garbage-collects it at some later, unpredictable point
    (surfacing as a misattributed "Task was destroyed but it is pending!"
    warning against whatever unrelated test happens to be running then -
    this was the root cause of a run of test_daemon.py flakiness this
    fixture's missing teardown was silently contributing to)."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    clients: dict[str, FakeCodexClient] = {}

    def factory():
        client = FakeCodexClient()
        clients["latest"] = client
        return client

    a = CodexAdapter(client_factory=factory)
    a._test_clients = clients  # type: ignore[attr-defined]
    yield a

    for session_id in list(a.discover_sessions()):
        await a.disconnect(session_id)


def test_codex_adapter_conforms_to_adapter_protocol(adapter):
    assert isinstance(adapter, AdapterProtocol)


@pytest.mark.asyncio
async def test_connect_creates_a_session_and_discover_sessions_reflects_it(adapter):
    await adapter.connect("s1", cwd="/repo")

    assert adapter.discover_sessions() == ["s1"]
    client = adapter._test_clients["latest"]
    assert len(client.threads) == 1


@pytest.mark.asyncio
async def test_connect_emits_session_started_with_agent_codex(adapter):
    await adapter.connect("s1", cwd="/repo")

    events = adapter.subscribe("s1")
    event = await events.__anext__()

    assert event.type == "session_started"
    assert event.data["agent"] == "codex"
    assert event.data["cwd"] == "/repo"


@pytest.mark.asyncio
async def test_connect_includes_model_and_sandbox_in_session_started(adapter):
    """code-review finding: unlike SDKAdapter's own session_started (which
    carries model/permission_mode), CodexAdapter's originally didn't - the
    dashboard's derivedModel/derivedSandbox both read the latest of
    session_started or a live session_model/session_sandbox event, so a
    freshly created Codex session with a non-default model/sandbox showed
    "Default"/"Workspace write" until some later live change fired its own
    event."""
    await adapter.connect("s1", cwd="/repo", model="gpt-5.2-codex", sandbox="full_access")

    events = adapter.subscribe("s1")
    event = await events.__anext__()

    assert event.type == "session_started"
    assert event.data["model"] == "gpt-5.2-codex"
    assert event.data["sandbox"] == "full_access"


@pytest.mark.asyncio
async def test_connect_with_no_model_or_sandbox_emits_session_started_with_both_none(adapter):
    await adapter.connect("s1", cwd="/repo")

    events = adapter.subscribe("s1")
    event = await events.__anext__()

    assert event.type == "session_started"
    assert event.data["model"] is None
    assert event.data["sandbox"] is None


@pytest.mark.asyncio
async def test_send_message_reports_a_tool_call_event_shaped_like_claude_codes(adapter):
    """Covers AE2: a command-execution item started notification becomes a
    tool_call event identically shaped (tool/input/tool_use_id) to a
    Claude Code tool_call event."""
    await adapter.connect("s1", cwd="/repo")
    events = adapter.subscribe("s1")
    await events.__anext__()  # session_started

    await adapter.send_message("s1", "run the tests")
    await events.__anext__()  # user_message

    turn_handle = adapter._test_clients["latest"].threads[0].turns[0]
    item = CommandExecutionThreadItem(
        id="item-1",
        command="pytest",
        commandActions=[],
        cwd="/repo",
        status=CommandExecutionStatus.in_progress,
        type="commandExecution",
    )
    turn_handle.push(ItemStartedNotification(item=ThreadItem(item), startedAtMs=0, threadId="t1", turnId="turn-1"))

    tool_call_event = await asyncio.wait_for(events.__anext__(), timeout=1)
    assert tool_call_event.type == "tool_call"
    assert tool_call_event.data["tool"] == "Bash"
    assert tool_call_event.data["input"] == {"command": "pytest"}
    assert tool_call_event.data["tool_use_id"] == "item-1"


@pytest.mark.asyncio
async def test_a_completed_command_execution_item_reports_a_tool_result_event(adapter):
    await adapter.connect("s1", cwd="/repo")
    events = adapter.subscribe("s1")
    await events.__anext__()  # session_started
    await adapter.send_message("s1", "run the tests")
    await events.__anext__()  # user_message

    turn_handle = adapter._test_clients["latest"].threads[0].turns[0]
    completed_item = CommandExecutionThreadItem(
        id="item-1",
        command="pytest",
        commandActions=[],
        cwd="/repo",
        status=CommandExecutionStatus.completed,
        aggregatedOutput="3 passed",
        exitCode=0,
        type="commandExecution",
    )
    turn_handle.push(
        ItemCompletedNotification(item=ThreadItem(completed_item), completedAtMs=1, threadId="t1", turnId="turn-1")
    )

    tool_result_event = await asyncio.wait_for(events.__anext__(), timeout=1)
    assert tool_result_event.type == "tool_result"
    assert tool_result_event.data["tool_use_id"] == "item-1"
    assert tool_result_event.data["content"] == "3 passed"
    assert tool_result_event.data["is_error"] is False


@pytest.mark.asyncio
async def test_a_failed_mcp_tool_call_reports_an_error_tool_result(adapter):
    await adapter.connect("s1", cwd="/repo")
    events = adapter.subscribe("s1")
    await events.__anext__()  # session_started
    await adapter.send_message("s1", "search the docs")
    await events.__anext__()  # user_message

    turn_handle = adapter._test_clients["latest"].threads[0].turns[0]
    failed_item = McpToolCallThreadItem(
        id="item-2",
        arguments={"query": "foo"},
        server="docs",
        tool="search",
        status=McpToolCallStatus.failed,
        type="mcpToolCall",
    )
    turn_handle.push(ItemCompletedNotification(item=ThreadItem(failed_item), completedAtMs=1, threadId="t1", turnId="turn-1"))

    tool_result_event = await asyncio.wait_for(events.__anext__(), timeout=1)
    assert tool_result_event.type == "tool_result"
    assert tool_result_event.data["is_error"] is True


def _collab_spawn_item(status: CollabAgentToolCallStatus, **overrides) -> CollabAgentToolCallThreadItem:
    fields = dict(
        id="item-4",
        agentsStates={},
        receiverThreadIds=["agent-t1"],
        senderThreadId="t1",
        status=status,
        tool=CollabAgentTool.spawn_agent,
        prompt="investigate the failing test",
        type="collabAgentToolCall",
    )
    fields.update(overrides)
    return CollabAgentToolCallThreadItem(**fields)


@pytest.mark.asyncio
async def test_a_spawn_agent_collab_call_reports_a_tool_call_event_shaped_like_claudes_task_tool(adapter):
    """Same "same flow as Claude" convention as the other item-type tests
    above: a Codex subagent dispatch (collabAgentToolCall/spawnAgent) is
    reported using the literal tool name "Task", identically to
    claude_agent_sdk's own Task-tool dispatch, so mobile's existing
    rendering (mobile/lib/toolDescriptions.ts's "Running subagent") applies
    with no Codex-specific mobile code."""
    await adapter.connect("s1", cwd="/repo")
    events = adapter.subscribe("s1")
    await events.__anext__()  # session_started
    await adapter.send_message("s1", "investigate the failing test")
    await events.__anext__()  # user_message

    turn_handle = adapter._test_clients["latest"].threads[0].turns[0]
    item = _collab_spawn_item(CollabAgentToolCallStatus.in_progress)
    turn_handle.push(ItemStartedNotification(item=ThreadItem(item), startedAtMs=0, threadId="t1", turnId="turn-1"))

    tool_call_event = await asyncio.wait_for(events.__anext__(), timeout=1)
    assert tool_call_event.type == "tool_call"
    assert tool_call_event.data["tool"] == "Task"
    assert tool_call_event.data["input"] == {"prompt": "investigate the failing test"}
    assert tool_call_event.data["tool_use_id"] == "item-4"


@pytest.mark.asyncio
async def test_a_completed_spawn_agent_call_reports_a_tool_result_event(adapter):
    await adapter.connect("s1", cwd="/repo")
    events = adapter.subscribe("s1")
    await events.__anext__()  # session_started
    await adapter.send_message("s1", "investigate the failing test")
    await events.__anext__()  # user_message

    turn_handle = adapter._test_clients["latest"].threads[0].turns[0]
    item = _collab_spawn_item(CollabAgentToolCallStatus.completed)
    turn_handle.push(ItemCompletedNotification(item=ThreadItem(item), completedAtMs=1, threadId="t1", turnId="turn-1"))

    tool_result_event = await asyncio.wait_for(events.__anext__(), timeout=1)
    assert tool_result_event.type == "tool_result"
    assert tool_result_event.data["tool_use_id"] == "item-4"
    assert tool_result_event.data["is_error"] is False


@pytest.mark.asyncio
async def test_a_failed_spawn_agent_call_reports_an_error_tool_result(adapter):
    await adapter.connect("s1", cwd="/repo")
    events = adapter.subscribe("s1")
    await events.__anext__()  # session_started
    await adapter.send_message("s1", "investigate the failing test")
    await events.__anext__()  # user_message

    turn_handle = adapter._test_clients["latest"].threads[0].turns[0]
    item = _collab_spawn_item(CollabAgentToolCallStatus.failed)
    turn_handle.push(ItemCompletedNotification(item=ThreadItem(item), completedAtMs=1, threadId="t1", turnId="turn-1"))

    tool_result_event = await asyncio.wait_for(events.__anext__(), timeout=1)
    assert tool_result_event.type == "tool_result"
    assert tool_result_event.data["is_error"] is True


@pytest.mark.asyncio
async def test_a_non_spawn_collab_agent_call_is_not_reported_as_a_new_tool_call(adapter):
    """R3 (see _is_spawn_subagent_call's own docstring): sendInput/
    resumeAgent/wait/closeAgent are management calls on an already-running
    subagent, not new dispatches - they must not each generate their own
    "Running subagent" bubble."""
    await adapter.connect("s1", cwd="/repo")
    events = adapter.subscribe("s1")
    await events.__anext__()  # session_started
    await adapter.send_message("s1", "investigate the failing test")
    await events.__anext__()  # user_message

    turn_handle = adapter._test_clients["latest"].threads[0].turns[0]
    item = _collab_spawn_item(CollabAgentToolCallStatus.in_progress, tool=CollabAgentTool.wait, id="item-5")
    turn_handle.push(ItemStartedNotification(item=ThreadItem(item), startedAtMs=0, threadId="t1", turnId="turn-1"))

    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(events.__anext__(), timeout=0.2)


@pytest.mark.asyncio
async def test_a_completed_agent_message_item_reports_an_assistant_message_event(adapter):
    await adapter.connect("s1", cwd="/repo")
    events = adapter.subscribe("s1")
    await events.__anext__()  # session_started
    await adapter.send_message("s1", "hello")
    await events.__anext__()  # user_message

    turn_handle = adapter._test_clients["latest"].threads[0].turns[0]
    message_item = AgentMessageThreadItem(id="item-3", text="Hi, how can I help?", type="agentMessage")
    turn_handle.push(
        ItemCompletedNotification(item=ThreadItem(message_item), completedAtMs=1, threadId="t1", turnId="turn-1")
    )

    assistant_event = await asyncio.wait_for(events.__anext__(), timeout=1)
    assert assistant_event.type == "assistant_message"
    assert assistant_event.data["text"] == "Hi, how can I help?"


@pytest.mark.asyncio
async def test_an_error_notification_reports_an_error_event(adapter):
    await adapter.connect("s1", cwd="/repo")
    events = adapter.subscribe("s1")
    await events.__anext__()  # session_started
    await adapter.send_message("s1", "hello")
    await events.__anext__()  # user_message

    turn_handle = adapter._test_clients["latest"].threads[0].turns[0]
    turn_handle.push(
        ErrorNotification(
            error=TurnError(message="rate limited"), threadId="t1", turnId="turn-1", willRetry=False
        )
    )

    error_event = await asyncio.wait_for(events.__anext__(), timeout=1)
    assert error_event.type == "error"
    assert error_event.data["message"] == "rate limited"


@pytest.mark.asyncio
async def test_interrupt_stops_the_underlying_turn(adapter):
    await adapter.connect("s1", cwd="/repo")
    events = adapter.subscribe("s1")
    await events.__anext__()  # session_started
    await adapter.send_message("s1", "hello")
    await events.__anext__()  # user_message

    turn_handle = adapter._test_clients["latest"].threads[0].turns[0]
    await _begun(turn_handle)
    await adapter.interrupt("s1")

    assert turn_handle.interrupted is True


@pytest.mark.asyncio
async def test_a_cancel_right_after_sending_still_stops_the_turn(adapter):
    """The engine refuses to interrupt a turn it has not begun. The Cancel must wait for that, and never cost the turn
    its reader: the session would read as working for ever."""
    await adapter.connect("s1", cwd="/repo")
    events = adapter.subscribe("s1")
    await events.__anext__()  # session_started
    await adapter.send_message("s1", "hello")
    await events.__anext__()  # user_message

    turn = adapter._test_clients["latest"].threads[0].turns[0]
    assert not turn.begun
    await adapter.interrupt("s1")

    await _until(lambda: turn.interrupted)


@pytest.mark.asyncio
async def test_disconnect_closes_the_client_and_is_active_reflects_it(adapter):
    await adapter.connect("s1", cwd="/repo")

    await adapter.disconnect("s1")

    client = adapter._test_clients["latest"]
    assert client.closed is True
    assert adapter.is_active("s1") is None  # unknown after disconnect, same as SDKAdapter's own contract
    assert adapter.discover_sessions() == []


@pytest.mark.asyncio
async def test_is_active_is_true_for_a_connected_session(adapter):
    await adapter.connect("s1", cwd="/repo")

    assert adapter.is_active("s1") is True


@pytest.mark.asyncio
async def test_compact_calls_the_real_thread_compact(adapter):
    await adapter.connect("s1", cwd="/repo")

    await adapter.compact("s1")

    thread = adapter._test_clients["latest"].threads[0]
    assert thread.compact_calls == 1


@pytest.mark.asyncio
async def test_respond_to_permission_is_unsupported(adapter):
    await adapter.connect("s1", cwd="/repo")

    result = await adapter.respond_to_permission("s1", "req-1", "allow")

    assert isinstance(result, UnsupportedOperation)
    assert result.operation == "respond_to_permission"


@pytest.mark.asyncio
async def test_set_session_auto_approve_returns_false_not_unsupported_operation(adapter):
    """Not part of AdapterProtocol (see base.py's own comment) - kept for
    parity with ObserveAdapter's own method of this name. False is its
    "no-op, nothing to apply" signal, matching ObserveAdapter's own
    convention for an unknown session_id, rather than UnsupportedOperation
    (there's no per-session auto-approve for Codex to actually set, only
    the coarse, thread-level ApprovalMode)."""
    await adapter.connect("s1", cwd="/repo")

    result = adapter.set_session_auto_approve("s1", auto_approve=True)

    assert result is False


@pytest.mark.asyncio
async def test_connect_logs_in_with_an_api_key_when_one_is_configured(adapter):
    """Codex Agent Integration plan (002), U2 (PKTD3): connect() now takes
    an explicit, caller-resolved api_key instead of reading OPENAI_API_KEY
    out of this process's own environment - the daemon is the one place
    that resolves codex_active_account/codex_personal_api_key into this
    parameter (personal mode: test scenario 4)."""
    await adapter.connect("s1", cwd="/repo", api_key="sk-codex-test")

    client = adapter._test_clients["latest"]
    assert client.logged_in_with == "sk-codex-test"


@pytest.mark.asyncio
async def test_connect_skips_login_with_no_api_key_configured(adapter):
    """"vscode" mode (test scenario 3): no api_key passed at all means
    login_api_key is never called - the default, unchanged behavior."""
    await adapter.connect("s1", cwd="/repo")

    client = adapter._test_clients["latest"]
    assert client.logged_in_with is None


@pytest.mark.asyncio
async def test_connect_skips_login_when_api_key_is_explicitly_none(adapter):
    """Same as the no-argument case above, but for a caller (the daemon,
    under "vscode" mode) that passes api_key=None explicitly rather than
    omitting it - both must be equally inert."""
    await adapter.connect("s1", cwd="/repo", api_key=None)

    client = adapter._test_clients["latest"]
    assert client.logged_in_with is None


# --- Code-review fixes ---------------------------------------------------


@pytest.mark.asyncio
async def test_a_normal_turn_completion_reports_waiting_for_input(adapter):
    """Covers P0 fix: TurnCompletedNotification previously fell through
    unhandled, so a phone never learned an ordinary Codex turn had
    finished."""
    await adapter.connect("s1", cwd="/repo")
    events = adapter.subscribe("s1")
    await events.__anext__()  # session_started
    await adapter.send_message("s1", "hello")
    await events.__anext__()  # user_message

    turn_handle = adapter._test_clients["latest"].threads[0].turns[0]
    turn = Turn(id="turn-1", items=[], status=TurnStatus.completed)
    turn_handle.push(TurnCompletedNotification(threadId="t1", turn=turn))

    event = await asyncio.wait_for(events.__anext__(), timeout=1)
    assert event.type == "waiting_for_input"


@pytest.mark.asyncio
async def test_interrupt_is_a_clean_noop_when_the_session_is_already_gone(adapter):
    """Covers P2 fix: interrupt() must not reintroduce the raising-_get()
    KeyError SDKAdapter's own equivalent regression test exists to pin -
    a Cancel racing an already-completed End Session must be a silent
    no-op, not an exception."""
    await adapter.connect("s1", cwd="/repo")
    await adapter.disconnect("s1")

    await adapter.interrupt("s1")  # must not raise


@pytest.mark.asyncio
async def test_disconnect_still_ends_the_session_when_client_close_raises(adapter):
    """Covers P1 fix: a failing client.close() must not skip session.end(),
    or nothing ever emits session_ended and subscribers hang."""
    await adapter.connect("s1", cwd="/repo")
    events = adapter.subscribe("s1")
    await events.__anext__()  # session_started

    client = adapter._test_clients["latest"]
    client.raise_on_close = RuntimeError("connection reset")

    await adapter.disconnect("s1")

    event = await asyncio.wait_for(events.__anext__(), timeout=1)
    assert event.type == "session_ended"


@pytest.mark.asyncio
async def test_send_message_reports_an_error_event_when_turn_start_fails(adapter):
    """Covers P1 fix: a thread.turn() failure must not vanish silently
    after the message already shows as sent."""
    await adapter.connect("s1", cwd="/repo")
    events = adapter.subscribe("s1")
    await events.__anext__()  # session_started

    thread = adapter._test_clients["latest"].threads[0]
    thread.raise_on_turn = RuntimeError("turn failed to start")

    await adapter.send_message("s1", "hello")
    await events.__anext__()  # user_message

    event = await asyncio.wait_for(events.__anext__(), timeout=1)
    assert event.type == "error"
    assert "turn failed to start" in event.data["message"]


def _command(status=CommandExecutionStatus.in_progress) -> CommandExecutionThreadItem:
    return CommandExecutionThreadItem(
        command="sleep 20", commandActions=[], cwd="/repo", id="command-1", status=status, type="commandExecution"
    )


def _started(item) -> ItemStartedNotification:
    return ItemStartedNotification(item=ThreadItem(item), startedAtMs=0, threadId="t1", turnId="turn-1")


def _said(text: str) -> ItemCompletedNotification:
    item = AgentMessageThreadItem(id=f"message-{text}", text=text, type="agentMessage")
    return ItemCompletedNotification(completedAtMs=0, item=ThreadItem(item), threadId="t1", turnId="turn-1")


def _turn_over(status: TurnStatus) -> TurnCompletedNotification:
    return TurnCompletedNotification(threadId="t1", turn=Turn(id="turn-1", items=[], status=status))


def _gave_up(message: str, *, will_retry: bool) -> ErrorNotification:
    return ErrorNotification(error=TurnError(message=message), threadId="t1", turnId="turn-1", willRetry=will_retry)


async def _until(happened) -> None:
    for _ in range(200):
        if happened():
            return
        await asyncio.sleep(0.005)
    raise AssertionError("it did not happen in time")


async def _begun(turn: FakeTurnHandle) -> None:
    await _until(lambda: turn.begun)
    await asyncio.sleep(0)  # and the adapter has read that it has


async def _next(events):
    event = await asyncio.wait_for(events.__anext__(), timeout=1)
    return event.type, event.data


async def _working_session(adapter):
    """A session whose first turn is under way: its events, thread and turn."""
    await adapter.connect("s1", cwd="/repo")
    events = adapter.subscribe("s1")
    await events.__anext__()  # session_started
    await adapter.send_message("s1", "first")
    await events.__anext__()  # user_message
    thread = adapter._test_clients["latest"].threads[0]
    return events, thread, thread.turns[0]


@pytest.mark.asyncio
async def test_a_message_during_a_turn_goes_into_that_turn_and_loses_none_of_its_output(adapter):
    events, thread, turn = await _working_session(adapter)

    await adapter.send_message("s1", "second")

    assert await _next(events) == ("user_message", {"text": "second"})
    assert [i.text for i in turn.steered] == ["second"]
    assert len(thread.turns) == 1
    turn.push(_said("about the first"))
    turn.push(_said("about the second"))
    assert await _next(events) == ("assistant_message", {"text": "about the first"})
    assert await _next(events) == ("assistant_message", {"text": "about the second"})


@pytest.mark.asyncio
async def test_a_message_the_running_turn_does_not_take_starts_the_next_one_after_its_last_output(adapter):
    events, thread, turn = await _working_session(adapter)
    turn.raise_on_steer = RuntimeError("no active turn to steer")

    sending = asyncio.create_task(adapter.send_message("s1", "second"))
    assert (await _next(events))[0] == "user_message"
    await asyncio.sleep(0.02)
    assert len(thread.turns) == 1, "the running turn still has something to say"
    turn.push(_said("the end of the first"))
    turn.push(_turn_over(TurnStatus.completed))
    turn.stop()
    await asyncio.wait_for(sending, timeout=1)

    assert [i.text for i in thread.turn_inputs] == ["first", "second"]
    assert await _next(events) == ("assistant_message", {"text": "the end of the first"})
    assert (await _next(events))[0] == "waiting_for_input"
    thread.turns[1].push(_said("about the second"))
    assert await _next(events) == ("assistant_message", {"text": "about the second"})


@pytest.mark.asyncio
async def test_two_messages_sent_at_once_do_not_start_two_turns(adapter):
    await adapter.connect("s1", cwd="/repo")
    thread = adapter._test_clients["latest"].threads[0]
    start_turn = thread.turn

    async def slow_turn(*args, **kwargs):
        await asyncio.sleep(0.02)
        return await start_turn(*args, **kwargs)

    thread.turn = slow_turn
    await asyncio.gather(adapter.send_message("s1", "first"), adapter.send_message("s1", "second"))

    assert [i.text for i in thread.turn_inputs] == ["first"]
    assert [i.text for i in thread.turns[0].steered] == ["second"]


@pytest.mark.asyncio
async def test_ending_a_session_with_a_message_waiting_for_its_turn_starts_nothing(adapter):
    _events, thread, turn = await _working_session(adapter)
    turn.raise_on_steer = RuntimeError("no active turn to steer")
    sending = asyncio.create_task(adapter.send_message("s1", "second"))
    await asyncio.sleep(0.02)

    await adapter.disconnect("s1")
    await asyncio.wait_for(sending, timeout=1)

    assert len(thread.turns) == 1


@pytest.mark.asyncio
async def test_an_error_codex_retries_by_itself_does_not_end_the_turn(adapter):
    events, _thread, turn = await _working_session(adapter)
    turn.push(_started(_command()))
    assert (await _next(events))[0] == "tool_call"

    turn.push(_gave_up("Reconnecting... 1/5", will_retry=True))
    turn.push(_said("back again"))

    assert await _next(events) == ("assistant_message", {"text": "back again"})

    turn.push(_gave_up("Too much demand", will_retry=False))
    assert (await _next(events))[0] == "tool_result"
    assert await _next(events) == ("error", {"message": "Too much demand"})


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [TurnStatus.interrupted, TurnStatus.failed])
async def test_a_command_still_running_when_its_turn_ends_is_closed(adapter, status):
    events, _thread, turn = await _working_session(adapter)
    turn.push(_started(_command()))
    assert (await _next(events))[0] == "tool_call"

    turn.push(_turn_over(status))

    kind, data = await _next(events)
    assert (kind, data["tool_use_id"], data["is_error"]) == ("tool_result", "command-1", True)
    assert (await _next(events))[0] == ("waiting_for_input" if status is TurnStatus.interrupted else "error")


@pytest.mark.asyncio
async def test_a_failed_turn_ends_with_its_error_and_nothing_after_it(adapter):
    """Codex reports the error and then the end of the turn. "Waiting for input" for the second would show the session
    as idle and notify the user twice."""
    _events, _thread, turn = await _working_session(adapter)
    session = adapter._sessions["s1"]

    turn.push(_gave_up("Too much demand", will_retry=False))
    turn.push(_turn_over(TurnStatus.failed))
    turn.stop()
    await asyncio.wait_for(asyncio.shield(session.stream_task), timeout=1)

    sent = [session.events.get_nowait() for _ in range(session.events.qsize())]
    assert [(e.type, e.data) for e in sent] == [("error", {"message": "Too much demand"})]


@pytest.mark.asyncio
async def test_a_failed_turn_without_an_error_of_its_own_still_says_why(adapter):
    events, _thread, turn = await _working_session(adapter)
    failed = Turn(id="turn-1", items=[], status=TurnStatus.failed, error=TurnError(message="bad request"))

    turn.push(TurnCompletedNotification(threadId="t1", turn=failed))

    assert await _next(events) == ("error", {"message": "bad request"})


@pytest.mark.asyncio
async def test_compact_reports_an_error_event_on_failure_instead_of_raising(adapter):
    """Covers P2 fix: compact() previously had zero error handling."""
    await adapter.connect("s1", cwd="/repo")
    events = adapter.subscribe("s1")
    await events.__anext__()  # session_started

    thread = adapter._test_clients["latest"].threads[0]
    thread.raise_on_compact = RuntimeError("compact failed")

    await adapter.compact("s1")  # must not raise

    event = await asyncio.wait_for(events.__anext__(), timeout=1)
    assert event.type == "error"
    assert "compact failed" in event.data["message"]


@pytest.mark.asyncio
async def test_connect_closes_the_client_and_reraises_when_thread_start_fails(adapter):
    """Covers P2 fix: a failed thread_start() previously leaked the
    already-constructed client with nothing left to close it."""
    clients: dict[str, FakeCodexClient] = {}

    def factory():
        client = FakeCodexClient()
        client.raise_on_thread_start = RuntimeError("thread_start failed")
        clients["latest"] = client
        return client

    failing_adapter = CodexAdapter(client_factory=factory)

    with pytest.raises(RuntimeError, match="thread_start failed"):
        await failing_adapter.connect("s1", cwd="/repo")

    assert clients["latest"].close_calls == 1


@pytest.mark.asyncio
async def test_unsupported_operation_reasons_differ_between_adapters():
    """Covers maintainability fix: UnsupportedOperation is now shared from
    base.py (no duplicate class), with each adapter passing its own
    explicit reason rather than relying on a class-level default."""
    from companion.adapters.observe_adapter import ObserveAdapter

    observe_result = await ObserveAdapter().send_message("s1", "hi")
    codex_adapter = CodexAdapter(client_factory=lambda: FakeCodexClient())
    await codex_adapter.connect("s1", cwd="/repo")
    codex_result = await codex_adapter.respond_to_permission("s1", "req-1", "allow")

    assert observe_result.reason == "not supported for observed sessions"
    assert codex_result.reason == "not supported for Codex sessions"


# --- Codex Model & Sandbox Config plan (2026-08-27-001), U1 --------------


@pytest.mark.asyncio
async def test_connect_converts_sandbox_wire_string_to_enum_by_name(adapter):
    """The SDK's real Sandbox enum values are hyphenated
    ("workspace-write") while this app's wire strings are the underscored
    member names ("workspace_write") - a value-based Sandbox(value) lookup
    raises ValueError for every valid wire string. This asserts the exact
    enum member reached thread_start(), so a regression back to
    value-based lookup fails the test rather than passing on a
    coincidentally-equal string."""
    await adapter.connect("s1", cwd="/repo", sandbox="workspace_write")

    client = adapter._test_clients["latest"]
    assert client.thread_start_kwargs[0]["sandbox"] is Sandbox.workspace_write


@pytest.mark.asyncio
async def test_set_session_model_applies_starting_with_the_next_send_message(adapter):
    await adapter.connect("s1", cwd="/repo")
    events = adapter.subscribe("s1")
    await events.__anext__()  # session_started

    result = adapter.set_session_model("s1", "gpt-5.1-codex-mini")
    assert result is True

    await adapter.send_message("s1", "hello")
    await events.__anext__()  # user_message

    thread = adapter._test_clients["latest"].threads[0]
    assert thread.turn_kwargs[-1]["model"] == "gpt-5.1-codex-mini"


@pytest.mark.asyncio
async def test_set_session_sandbox_applies_starting_with_the_next_send_message(adapter):
    await adapter.connect("s1", cwd="/repo")
    events = adapter.subscribe("s1")
    await events.__anext__()  # session_started

    result = adapter.set_session_sandbox("s1", "full_access")
    assert result is True

    await adapter.send_message("s1", "hello")
    await events.__anext__()  # user_message

    thread = adapter._test_clients["latest"].threads[0]
    assert thread.turn_kwargs[-1]["sandbox"] is Sandbox.full_access


@pytest.mark.asyncio
async def test_connect_with_an_unrecognized_sandbox_string_raises_and_propagates(adapter):
    """Fails closed at the daemon.py layer (start_session's existing outer
    exception handler) - not silently swallowed inside connect()."""
    with pytest.raises(KeyError):
        await adapter.connect("s1", cwd="/repo", sandbox="not-a-real-value")


@pytest.mark.asyncio
async def test_set_session_sandbox_with_an_unrecognized_string_returns_false_and_leaves_sandbox_unchanged(adapter):
    await adapter.connect("s1", cwd="/repo", sandbox="read_only")

    result = adapter.set_session_sandbox("s1", "not-a-real-value")

    assert result is False
    session = adapter._sessions["s1"]
    assert session.sandbox is Sandbox.read_only


@pytest.mark.asyncio
async def test_set_session_sandbox_with_none_returns_false_and_leaves_sandbox_unchanged(adapter):
    """code-review finding: the simplify pass's shared _sandbox_from_wire()
    helper returns None (no exception) for a None input - correct for
    connect()'s own "no sandbox requested" semantics, but set_session_sandbox
    must still fail closed for None here (matching the unrecognized-string
    case above), not silently clear session.sandbox to None and report
    success - that would be a fail-open regression on a safety-relevant
    control the next turn() call would inherit."""
    await adapter.connect("s1", cwd="/repo", sandbox="read_only")

    result = adapter.set_session_sandbox("s1", None)

    assert result is False
    session = adapter._sessions["s1"]
    assert session.sandbox is Sandbox.read_only


@pytest.mark.asyncio
async def test_set_session_model_against_an_unknown_session_id_returns_false(adapter):
    result = adapter.set_session_model("does-not-exist", "gpt-5.1-codex-mini")

    assert result is False


@pytest.mark.asyncio
async def test_set_session_sandbox_against_an_unknown_session_id_returns_false(adapter):
    result = adapter.set_session_sandbox("does-not-exist", "full_access")

    assert result is False


@pytest.mark.asyncio
async def test_connect_with_no_model_or_sandbox_still_calls_turn_with_both_none(adapter):
    """Regression: a session connected with neither param set keeps today's
    behavior - turn() is still called, now explicitly carrying
    model=None, sandbox=None rather than omitting the kwargs."""
    await adapter.connect("s1", cwd="/repo")
    events = adapter.subscribe("s1")
    await events.__anext__()  # session_started

    await adapter.send_message("s1", "hello")
    await events.__anext__()  # user_message

    thread = adapter._test_clients["latest"].threads[0]
    assert thread.turn_kwargs[-1]["model"] is None
    assert thread.turn_kwargs[-1]["sandbox"] is None


@pytest.mark.asyncio
async def test_set_session_model_emits_a_session_model_event(adapter):
    await adapter.connect("s1", cwd="/repo")
    events = adapter.subscribe("s1")
    await events.__anext__()  # session_started

    adapter.set_session_model("s1", "gpt-5.1-codex-mini")

    event = await asyncio.wait_for(events.__anext__(), timeout=1)
    assert event.type == "session_model"
    assert event.data["model"] == "gpt-5.1-codex-mini"


@pytest.mark.asyncio
async def test_set_session_sandbox_emits_a_session_sandbox_event(adapter):
    await adapter.connect("s1", cwd="/repo")
    events = adapter.subscribe("s1")
    await events.__anext__()  # session_started

    adapter.set_session_sandbox("s1", "full_access")

    event = await asyncio.wait_for(events.__anext__(), timeout=1)
    assert event.type == "session_sandbox"
    assert event.data["sandbox"] == "full_access"


# --- Code-review fixes (2026-08 audit) ------------------------------------


@pytest.mark.asyncio
async def test_connect_raises_when_a_session_id_is_already_connected(adapter):
    """P1 fix: unlike SDKAdapter.connect() (which raises ValueError if
    session_id in self._sessions), this previously just overwrote the
    dict entry outright - orphaning the previous session's client/thread
    (never closed) and leaking its stream_task if one was in flight."""
    await adapter.connect("s1", cwd="/repo")

    with pytest.raises(ValueError):
        await adapter.connect("s1", cwd="/repo")


@pytest.mark.asyncio
async def test_a_cancel_arriving_while_a_turn_is_still_starting_is_not_missed(adapter):
    """P2 fix: session.current_turn wasn't reassigned until after
    `await session.thread.turn(...)` resolved in send_message(), so a
    Cancel tapped while that call was still in flight saw the previous
    (already-finished or None) current_turn and missed the newly-starting
    turn entirely."""
    await adapter.connect("s1", cwd="/repo")
    thread = adapter._test_clients["latest"].threads[0]

    turn_started = asyncio.Event()
    release_turn = asyncio.Event()
    real_turn = thread.turn

    async def slow_turn(*args, **kwargs):
        turn_started.set()
        await release_turn.wait()
        return await real_turn(*args, **kwargs)

    thread.turn = slow_turn

    send_task = asyncio.create_task(adapter.send_message("s1", "hello"))
    await asyncio.wait_for(turn_started.wait(), timeout=1)

    # Cancel tapped while thread.turn() is still in flight, before
    # session.current_turn is ever assigned to the newly-starting turn.
    await adapter.interrupt("s1")

    release_turn.set()
    await asyncio.wait_for(send_task, timeout=1)

    turn_handle = thread.turns[0]
    turn_handle.push(_turn_over(TurnStatus.interrupted))
    session = adapter._sessions["s1"]
    await asyncio.wait_for(asyncio.shield(session.stream_task), timeout=1)
    assert turn_handle.interrupted is True
    kinds = [session.events.get_nowait().type for _ in range(session.events.qsize())]
    assert kinds == ["session_started", "user_message", "waiting_for_input"]


@pytest.mark.asyncio
async def test_a_cancel_for_a_turn_that_never_started_does_not_stop_the_next_one(adapter):
    await adapter.connect("s1", cwd="/repo")
    thread = adapter._test_clients["latest"].threads[0]
    release = asyncio.Event()
    real_turn = thread.turn

    async def failing_turn(*args, **kwargs):
        await release.wait()
        raise RuntimeError("no network")

    thread.turn = failing_turn
    sending = asyncio.create_task(adapter.send_message("s1", "first"))
    await asyncio.sleep(0.01)
    await adapter.interrupt("s1")
    release.set()
    await asyncio.wait_for(sending, timeout=1)

    thread.turn = real_turn
    await adapter.send_message("s1", "second")
    await _begun(thread.turns[0])
    await asyncio.sleep(0.01)
    assert thread.turns[0].interrupted is False


@pytest.mark.asyncio
async def test_ending_a_session_whose_turn_is_over_interrupts_nothing(adapter):
    _events, _thread, turn = await _working_session(adapter)
    turn.push(_turn_over(TurnStatus.completed))
    turn.stop()
    await asyncio.wait_for(asyncio.shield(adapter._sessions["s1"].stream_task), timeout=1)

    await adapter.disconnect("s1")

    assert turn.interrupted is False


@pytest.mark.asyncio
async def test_a_turn_that_starts_after_its_session_ended_gets_no_reader(adapter):
    await adapter.connect("s1", cwd="/repo")
    thread = adapter._test_clients["latest"].threads[0]
    release = asyncio.Event()
    real_turn = thread.turn

    async def slow_turn(*args, **kwargs):
        await release.wait()
        return await real_turn(*args, **kwargs)

    thread.turn = slow_turn
    session = adapter._sessions["s1"]
    sending = asyncio.create_task(adapter.send_message("s1", "hello"))
    await asyncio.sleep(0.01)
    await adapter.disconnect("s1")
    release.set()
    await asyncio.wait_for(sending, timeout=1)

    assert session.stream_task is None


@pytest.mark.asyncio
async def test_disconnect_does_not_hang_past_the_timeout_when_interrupt_and_close_hang(adapter, monkeypatch):
    """P2 fix: current_turn.interrupt()/client.close() had no bound at
    all, unlike sdk_adapter.py's consistently-bounded live-control
    requests - an unresponsive subprocess against either call used to hang
    disconnect() (and therefore disconnect_all() at daemon shutdown)
    indefinitely."""
    from companion.adapters import codex_adapter as codex_adapter_module

    monkeypatch.setattr(codex_adapter_module, "_DISCONNECT_CALL_TIMEOUT_SECONDS", 0.05)

    await adapter.connect("s1", cwd="/repo")
    await adapter.send_message("s1", "hello")

    client = adapter._test_clients["latest"]
    turn_handle = client.threads[0].turns[0]

    hang_forever = asyncio.Event()

    async def hanging_interrupt():
        await hang_forever.wait()

    async def hanging_close():
        await hang_forever.wait()

    turn_handle.interrupt = hanging_interrupt
    client.close = hanging_close

    await asyncio.wait_for(adapter.disconnect("s1"), timeout=1)

    assert adapter.is_active("s1") is None


@pytest.mark.asyncio
async def test_disconnect_all_cleans_up_multiple_sessions_including_one_with_an_in_flight_turn(monkeypatch):
    """P1 gap (also called out by a prior review): disconnect_all() had
    zero test coverage at all."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    created_clients: list[FakeCodexClient] = []

    def factory():
        client = FakeCodexClient()
        created_clients.append(client)
        return client

    a = CodexAdapter(client_factory=factory)
    await a.connect("s1", cwd="/repo1")
    await a.connect("s2", cwd="/repo2")
    await a.connect("s3", cwd="/repo3")

    # s2 has an in-flight turn (and therefore a live stream_task) at the
    # moment of shutdown.
    await a.send_message("s2", "hello")
    await _begun(created_clients[1].threads[0].turns[0])

    assert set(a.discover_sessions()) == {"s1", "s2", "s3"}

    await a.disconnect_all()

    assert a.discover_sessions() == []
    for client in created_clients:
        assert client.closed is True
    turn_handle = created_clients[1].threads[0].turns[0]
    assert turn_handle.interrupted is True
    for session_id in ("s1", "s2", "s3"):
        assert a.is_active(session_id) is None


# --- Multi-Agent Adapter plan (009), U1: rate-limit signal parity --------


def _rate_limits_notification(
    *, primary_used_percent: int, resets_at: int = 1700000000, rate_limit_reached_type=None
) -> Notification:
    """Builds the real wrapper shape next_notification() actually returns
    (confirmed directly against the installed openai-codex 0.147.0 source -
    see codex_adapter.py's _drain_account_notifications docstring): a
    Notification(method, payload) dataclass, not the bare
    AccountRateLimitsUpdatedNotification the plan's own text assumed."""
    window = RateLimitWindow(usedPercent=primary_used_percent, resetsAt=resets_at)
    snapshot = RateLimitSnapshot(primary=window, rateLimitReachedType=rate_limit_reached_type)
    payload = AccountRateLimitsUpdatedNotification(rateLimits=snapshot)
    return Notification(method="account/rate_limits_updated", payload=payload)


@pytest.mark.asyncio
async def test_an_approaching_used_percent_emits_a_rate_limit_event_with_allowed_warning_status(adapter):
    """KTD1: used_percent >= 85 (with no rate_limit_reached_type) maps onto
    the approaching-equivalent status Claude sessions call
    "allowed_warning"."""
    await adapter.connect("s1", cwd="/repo")
    events = adapter.subscribe("s1")
    await events.__anext__()  # session_started

    client = adapter._test_clients["latest"]
    client._client.push(_rate_limits_notification(primary_used_percent=90))

    rate_limit_event = await asyncio.wait_for(events.__anext__(), timeout=1)
    assert rate_limit_event.type == "rate_limit"
    assert rate_limit_event.data["rate_limit_type"] == "primary"
    assert rate_limit_event.data["status"] == "allowed_warning"
    assert rate_limit_event.data["utilization"] == 0.90
    assert rate_limit_event.data["resets_at"] == 1700000000


@pytest.mark.asyncio
async def test_used_percent_at_100_emits_a_rate_limit_event_with_rejected_status(adapter):
    """KTD1: used_percent >= 100 maps onto the hard-limit-equivalent status
    Claude sessions call "rejected"."""
    await adapter.connect("s1", cwd="/repo")
    events = adapter.subscribe("s1")
    await events.__anext__()  # session_started

    client = adapter._test_clients["latest"]
    client._client.push(_rate_limits_notification(primary_used_percent=100))

    rate_limit_event = await asyncio.wait_for(events.__anext__(), timeout=1)
    assert rate_limit_event.type == "rate_limit"
    assert rate_limit_event.data["status"] == "rejected"


@pytest.mark.asyncio
async def test_a_rate_limit_reached_type_below_100_used_percent_still_emits_rejected_status(adapter):
    """KTD1 explicitly also treats rate_limit_reached_type being set as a
    hard-limit signal, independent of used_percent - Codex can report a
    hard stop for reasons other than the percentage itself hitting 100
    (e.g. workspace credits depleted)."""
    await adapter.connect("s1", cwd="/repo")
    events = adapter.subscribe("s1")
    await events.__anext__()  # session_started

    client = adapter._test_clients["latest"]
    client._client.push(
        _rate_limits_notification(
            primary_used_percent=40, rate_limit_reached_type=RateLimitReachedType.workspace_owner_credits_depleted
        )
    )

    rate_limit_event = await asyncio.wait_for(events.__anext__(), timeout=1)
    assert rate_limit_event.type == "rate_limit"
    assert rate_limit_event.data["status"] == "rejected"


@pytest.mark.asyncio
async def test_used_percent_below_the_approaching_threshold_reports_allowed(adapter):
    """Below both thresholds (and no rate_limit_reached_type), status stays
    "allowed" - a snapshot update still reaches the phone (so the dashboard
    reflects the real reading, same as Claude's own non-transition
    readings), it just doesn't offer a handoff."""
    await adapter.connect("s1", cwd="/repo")
    events = adapter.subscribe("s1")
    await events.__anext__()  # session_started

    client = adapter._test_clients["latest"]
    client._client.push(_rate_limits_notification(primary_used_percent=40))

    rate_limit_event = await asyncio.wait_for(events.__anext__(), timeout=1)
    assert rate_limit_event.type == "rate_limit"
    assert rate_limit_event.data["status"] == "allowed"


@pytest.mark.asyncio
async def test_a_usage_reading_is_sent_only_when_it_changes(adapter):
    """Codex sends one with every answer, and what the relay keeps of a session is limited."""
    await adapter.connect("s1", cwd="/repo")
    session, stream = adapter._sessions["s1"], adapter._test_clients["latest"]._client
    session.events.get_nowait()  # session_started
    for used, resets_at in ((40, 1700000040), (40, 1700000040), (40, 1700000041), (41, 1700000041), (41, 1700018000)):
        stream.push(_rate_limits_notification(primary_used_percent=used, resets_at=resets_at))
    await asyncio.sleep(0.01)

    sent = [session.events.get_nowait().data for _ in range(session.events.qsize())]
    assert [(d["utilization"], d["resets_at"]) for d in sent] == [(0.4, 1700000040), (0.41, 1700000041), (0.41, 1700018000)]


@pytest.mark.asyncio
async def test_a_usage_limit_exceeded_error_notification_emits_both_rate_limit_and_error(adapter):
    """R1's hard usage/budget-rejection case: alongside the existing generic
    "error" event (not instead of it, per KTD1), a "rate_limit" event with
    a rejected status is also emitted - the rate_limit event must arrive
    first, since subscribe() stops forwarding this session's events once it
    yields a typed "error" (see _drive_turn's own comment on that
    ordering)."""
    await adapter.connect("s1", cwd="/repo")
    events = adapter.subscribe("s1")
    await events.__anext__()  # session_started
    await adapter.send_message("s1", "hello")
    await events.__anext__()  # user_message

    turn_handle = adapter._test_clients["latest"].threads[0].turns[0]
    turn_handle.push(
        ErrorNotification(
            error=TurnError(
                message="usage limit exceeded",
                codexErrorInfo=CodexErrorInfo(CodexErrorInfoValue.usage_limit_exceeded),
            ),
            threadId="t1",
            turnId="turn-1",
            willRetry=False,
        )
    )

    rate_limit_event = await asyncio.wait_for(events.__anext__(), timeout=1)
    assert rate_limit_event.type == "rate_limit"
    assert rate_limit_event.data["status"] == "rejected"
    # Code-review fix (P2): rate_limit_type=None was silently dropped by
    # every known consumer (daemon.py's _handle_rate_limit_reading and
    # SessionDashboardScreen.tsx's rate_limit handler both gate on a truthy
    # value) - a real sentinel type is required for this emission to have
    # any observable effect at all.
    assert rate_limit_event.data["rate_limit_type"] == "usage_limit"

    error_event = await asyncio.wait_for(events.__anext__(), timeout=1)
    assert error_event.type == "error"
    assert error_event.data["message"] == "usage limit exceeded"


@pytest.mark.asyncio
async def test_a_session_budget_exceeded_error_notification_also_emits_a_rate_limit_event(adapter):
    """R1 names both usage_limit_exceeded and session_budget_exceeded as
    triggers for the same rejected-equivalent rate_limit event."""
    await adapter.connect("s1", cwd="/repo")
    events = adapter.subscribe("s1")
    await events.__anext__()  # session_started
    await adapter.send_message("s1", "hello")
    await events.__anext__()  # user_message

    turn_handle = adapter._test_clients["latest"].threads[0].turns[0]
    turn_handle.push(
        ErrorNotification(
            error=TurnError(
                message="session budget exceeded",
                codexErrorInfo=CodexErrorInfo(CodexErrorInfoValue.session_budget_exceeded),
            ),
            threadId="t1",
            turnId="turn-1",
            willRetry=False,
        )
    )

    rate_limit_event = await asyncio.wait_for(events.__anext__(), timeout=1)
    assert rate_limit_event.type == "rate_limit"
    assert rate_limit_event.data["status"] == "rejected"
    assert rate_limit_event.data["rate_limit_type"] == "usage_limit"


@pytest.mark.asyncio
async def test_a_context_window_exceeded_error_notification_emits_no_rate_limit_event(adapter):
    """Scope note: context_window_exceeded is a per-turn context overflow,
    not a usage/quota condition - behavior must stay exactly as it is
    today (only the existing generic "error" event, no new "rate_limit")."""
    await adapter.connect("s1", cwd="/repo")
    events = adapter.subscribe("s1")
    await events.__anext__()  # session_started
    await adapter.send_message("s1", "hello")
    await events.__anext__()  # user_message

    turn_handle = adapter._test_clients["latest"].threads[0].turns[0]
    turn_handle.push(
        ErrorNotification(
            error=TurnError(
                message="context window exceeded",
                codexErrorInfo=CodexErrorInfo(CodexErrorInfoValue.context_window_exceeded),
            ),
            threadId="t1",
            turnId="turn-1",
            willRetry=False,
        )
    )

    error_event = await asyncio.wait_for(events.__anext__(), timeout=1)
    assert error_event.type == "error"
    assert error_event.data["message"] == "context window exceeded"


@pytest.mark.asyncio
async def test_a_subscription_outlives_an_error_and_ends_after_what_is_behind_the_end(adapter):
    """An error is a failed turn, and the session goes on. The end of the session is the end of the subscription, but the
    daemon may have added an event in answer to one just before it."""
    await adapter.connect("s1", cwd="/repo")
    session = adapter._sessions["s1"]
    session.emit("error", message="boom")
    session.emit("waiting_for_input", subtype="test")
    session.emit("session_ended", reason="completed")
    session.emit("agent_limit_offer", rate_limit_type="usage_limit")

    seen = await asyncio.wait_for(_types_until_the_end(adapter.subscribe("s1")), timeout=1)

    assert seen[-4:] == ["error", "waiting_for_input", "session_ended", "agent_limit_offer"]


async def _types_until_the_end(events) -> list[str]:
    return [event.type async for event in events]


@pytest.mark.asyncio
async def test_the_echo_of_a_message_carries_the_phones_name_for_it(adapter):
    await adapter.connect("s1", cwd="/repo")
    await adapter.send_message("s1", "continue", client_action_id="ca-1")
    await adapter.send_message("s1", "continue")

    session = adapter._sessions["s1"]
    sent = [session.events.get_nowait() for _ in range(session.events.qsize())]
    assert [e.data for e in sent if e.type == "user_message"] == [
        {"text": "continue", "client_action_id": "ca-1"},
        {"text": "continue"},
    ]


@pytest.mark.asyncio
async def test_the_end_of_a_session_waits_for_whoever_subscribes_next(adapter):
    """Between two connections nobody is subscribed. The session is off the list at once, its last events are kept."""
    await adapter.connect("s1", cwd="/repo")
    await adapter.disconnect("s1")

    assert adapter.discover_sessions() == []
    assert adapter.leaving_sessions() == ["s1"]
    assert (await _types_until_the_end(adapter.subscribe("s1")))[-1] == "session_ended"
    assert adapter.leaving_sessions() == []


@pytest.mark.asyncio
async def test_a_session_whose_end_was_already_sent_leaves_nothing_behind(adapter):
    await adapter.connect("s1", cwd="/repo")
    subscription = asyncio.create_task(_types_until_the_end(adapter.subscribe("s1")))
    await asyncio.sleep(0)
    adapter._sessions["s1"].end("completed")
    assert (await asyncio.wait_for(subscription, timeout=1))[-1] == "session_ended"

    await adapter.disconnect("s1")

    assert adapter.leaving_sessions() == []


@pytest.mark.asyncio
async def test_disconnect_cancels_the_notification_drain_task_cleanly(adapter):
    """Matches stream_task's own existing teardown convention: the
    notification-drain task loops forever (nothing ever completes it on
    its own, unlike stream_task's turn-scoped stream), so disconnect() must
    cancel and await it - not merely cancel() it and move on, which would
    leave it pending past this test's own event-loop teardown (surfacing
    as a misattributed "Task was destroyed but it is pending!" warning
    against whatever test runs next - see the `adapter` fixture's own
    docstring for this exact failure mode)."""
    await adapter.connect("s1", cwd="/repo")
    session = adapter._sessions["s1"]
    notification_task = session.notification_task
    assert notification_task is not None
    assert not notification_task.done()

    await adapter.disconnect("s1")

    assert notification_task.cancelled() or notification_task.done()


@pytest.mark.asyncio
async def test_a_transient_drain_failure_recovers_instead_of_permanently_ending_the_task(adapter, monkeypatch):
    """Code-review fix (P2): a single non-cancellation exception from
    next_notification() itself (e.g. a transient blip against the
    documented-unstable private SDK attribute) must not permanently end
    Codex rate-limit visibility for the rest of the session - the drain
    loop retries and a subsequent real notification is still processed."""
    from companion.adapters import codex_adapter as codex_adapter_module

    monkeypatch.setattr(codex_adapter_module, "_DRAIN_RETRY_BASE_DELAY_SECONDS", 0.001)
    monkeypatch.setattr(codex_adapter_module, "_DRAIN_RETRY_MAX_DELAY_SECONDS", 0.01)

    await adapter.connect("s1", cwd="/repo")
    events = adapter.subscribe("s1")
    await events.__anext__()  # session_started

    client = adapter._test_clients["latest"]
    client._client.push_error(ConnectionError("transient blip"))
    client._client.push(_rate_limits_notification(primary_used_percent=90))

    rate_limit_event = await asyncio.wait_for(events.__anext__(), timeout=1)
    assert rate_limit_event.type == "rate_limit"
    assert rate_limit_event.data["status"] == "allowed_warning"

    session = adapter._sessions["s1"]
    assert not session.notification_task.done()  # still alive, not permanently ended


@pytest.mark.asyncio
async def test_the_drain_gives_up_after_exhausting_consecutive_failure_retries(adapter, monkeypatch):
    """The retry-with-backoff loop isn't infinite - a truly persistent
    failure (e.g. the private SDK attribute genuinely disappearing) must
    still end the task eventually rather than busy-looping forever."""
    from companion.adapters import codex_adapter as codex_adapter_module

    monkeypatch.setattr(codex_adapter_module, "_DRAIN_RETRY_BASE_DELAY_SECONDS", 0.001)
    monkeypatch.setattr(codex_adapter_module, "_DRAIN_RETRY_MAX_DELAY_SECONDS", 0.01)
    monkeypatch.setattr(codex_adapter_module, "_DRAIN_MAX_CONSECUTIVE_FAILURES", 3)

    await adapter.connect("s1", cwd="/repo")
    client = adapter._test_clients["latest"]
    for _ in range(4):
        client._client.push_error(RuntimeError("persistently broken"))

    session = adapter._sessions["s1"]
    await asyncio.wait_for(_wait_until_done(session.notification_task), timeout=1)
    assert session.notification_task.done()
    assert not session.notification_task.cancelled()  # gave up cleanly, wasn't cancelled from outside


async def _wait_until_done(task) -> None:
    while not task.done():
        await asyncio.sleep(0.001)


@pytest.mark.asyncio
async def test_a_turn_error_mid_subagent_produces_a_synthetic_error_tool_result_for_the_still_open_item(adapter):
    """P2 fix (prior review, previously unapplied): Codex's own 'Task'
    tool-call aliasing deliberately doesn't emit a task_update, so if a
    Codex turn errors between a subagent's start and completion
    notifications, nothing else was ever emitting the compensating
    tool_result - the mobile transcript showed a permanently 'running'
    bubble with no cancel affordance."""
    await adapter.connect("s1", cwd="/repo")
    events = adapter.subscribe("s1")
    await events.__anext__()  # session_started
    await adapter.send_message("s1", "investigate the failing test")
    await events.__anext__()  # user_message

    turn_handle = adapter._test_clients["latest"].threads[0].turns[0]
    started_item = _collab_spawn_item(CollabAgentToolCallStatus.in_progress)
    turn_handle.push(
        ItemStartedNotification(item=ThreadItem(started_item), startedAtMs=0, threadId="t1", turnId="turn-1")
    )
    tool_call_event = await asyncio.wait_for(events.__anext__(), timeout=1)
    assert tool_call_event.type == "tool_call"
    assert tool_call_event.data["tool"] == "Task"

    turn_handle.push(
        ErrorNotification(error=TurnError(message="rate limited"), threadId="t1", turnId="turn-1", willRetry=False)
    )

    # The synthetic tool_result must be forwarded *before* "error" -
    # subscribe() stops yielding anything for this session as soon as it
    # sees a typed "error" event, so emitting the closing tool_result
    # afterward would queue it somewhere no live subscriber ever sees it.
    synthetic_result = await asyncio.wait_for(events.__anext__(), timeout=1)
    assert synthetic_result.type == "tool_result"
    assert synthetic_result.data["tool_use_id"] == "item-4"
    assert synthetic_result.data["is_error"] is True

    error_event = await asyncio.wait_for(events.__anext__(), timeout=1)
    assert error_event.type == "error"


# --- messages with attachments ------------------------------------------------------------------------------


def _incoming(tmp_path, transfer_id, name, mime, role, data=b"bytes"):
    from companion.attachments import AttachmentStore, IncomingFile

    folder = AttachmentStore(tmp_path / "attachments").ensure_session_dirs("s1") / "incoming"
    path = folder / f"{transfer_id}-{name}"
    path.write_bytes(data)
    return IncomingFile(transfer_id, "s1", path, name, mime, len(data), role, "0" * 64)


@pytest.mark.asyncio
async def test_send_message_with_a_picture_turns_with_text_and_a_local_image(adapter, tmp_path):
    from openai_codex import LocalImageInput, TextInput

    picture = _incoming(tmp_path, "t1", "shot.jpg", "image/jpeg", "embed")
    original = _incoming(tmp_path, "t2", "shot.heic", "image/heic", "original")
    await adapter.connect("s1", cwd="/repo")
    events = adapter.subscribe("s1")
    await events.__anext__()  # session_started

    await adapter.send_message("s1", "what is this?", attachments=(picture, original))

    user_event = await asyncio.wait_for(events.__anext__(), timeout=1)
    assert user_event.type == "user_message"
    assert user_event.data["text"] == "what is this?"
    assert [a["id"] for a in user_event.data["attachments"]] == ["t1", "t2"]
    turn_input = adapter._test_clients["latest"].threads[0].turn_inputs[0]
    assert isinstance(turn_input, list)
    assert isinstance(turn_input[0], TextInput)
    assert turn_input[0].text.startswith("what is this?")
    assert str(original.path) in turn_input[0].text
    assert str(picture.path) not in turn_input[0].text
    assert turn_input[1:] == [LocalImageInput(path=str(picture.path))]


@pytest.mark.asyncio
async def test_text_only_send_message_still_turns_with_a_single_text_input(adapter):
    from openai_codex import TextInput

    await adapter.connect("s1", cwd="/repo")
    events = adapter.subscribe("s1")
    await events.__anext__()  # session_started

    await adapter.send_message("s1", "hello")

    user_event = await asyncio.wait_for(events.__anext__(), timeout=1)
    assert user_event.data == {"text": "hello"}
    assert adapter._test_clients["latest"].threads[0].turn_inputs == [TextInput(text="hello")]


@pytest.mark.asyncio
async def test_a_huge_output_reaches_the_phone_shortened(adapter):
    await adapter.connect("s1", cwd="/repo")
    events = adapter.subscribe("s1")
    await events.__anext__()  # session_started
    await adapter.send_message("s1", "print it")
    await events.__anext__()  # user_message
    turn_handle = adapter._test_clients["latest"].threads[0].turns[0]
    item = CommandExecutionThreadItem(
        id="item-1", command="cat big", commandActions=[], cwd="/repo", status=CommandExecutionStatus.completed,
        type="commandExecution", aggregatedOutput="x" * 1_000_000,
    )
    turn_handle.push(ItemCompletedNotification(item=ThreadItem(item), completedAtMs=0, threadId="t1", turnId="turn-1"))
    result = await asyncio.wait_for(events.__anext__(), timeout=1)
    assert result.type == "tool_result"
    assert len(result.data["content"]) < 10_000 and "truncated" in result.data["content"]
