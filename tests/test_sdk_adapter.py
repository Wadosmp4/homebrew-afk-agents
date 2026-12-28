"""Tests for companion/adapters/sdk_adapter.py.

No `claude` process and no network: most tests put a fake in place of ClaudeSDKClient, and the last ones drive the real
SDK client with a stub CLI. The messages are the SDK's own types, so a change in those shows up here."""
from __future__ import annotations

import asyncio
import contextlib
import os
import json
import logging
import shlex
import sys
import threading

import pytest
from claude_agent_sdk import (
    AssistantMessage,
    SystemMessage,
    CLIConnectionError,
    CLINotFoundError,
    ProcessError,
    RateLimitEvent,
    RateLimitInfo,
    ResultMessage,
    TaskNotificationMessage,
    TaskProgressMessage,
    TaskStartedMessage,
    TaskUpdatedMessage,
    TextBlock,
    ThinkingBlock,
    ToolResultBlock,
    ToolUseBlock,
    UserMessage,
)

from companion.adapters import sdk_adapter as sdk_adapter_module
from companion.adapters.cli_support import SessionStartError
from companion.adapters.sdk_adapter import (
    MAX_THOUGHT_TEXT_CHARS,
    SDKAdapter,
    _Session,
    cli_too_old_message,
    context_reading_is_free,
)
from companion.rate_limit_estimator import RateLimitEstimator


class FakeSDKClient:
    """Stands in for ClaudeSDKClient. `options.can_use_tool` is the adapter's own callback, so a test calls it the way
    the CLI does when a tool needs permission."""

    def __init__(self, options):
        self.options = options
        self._outbox: asyncio.Queue = asyncio.Queue()
        self.interrupted = False
        self.disconnected = False
        self.connected_prompt = None

    async def connect(self, prompt=None) -> None:
        self.connected_prompt = prompt

    def push(self, message) -> None:
        self._outbox.put_nowait(message)

    async def receive_messages(self):
        while True:
            message = await self._outbox.get()
            if message is _STOP:
                return
            if isinstance(message, BaseException):
                raise message
            yield message

    async def interrupt(self) -> None:
        self.interrupted = True

    async def disconnect(self) -> None:
        self.disconnected = True

    async def set_permission_mode(self, mode: str) -> None:
        # As the real client does once it is disconnected. That lets a test have a request arrive just after End
        # Session, by disconnecting the client and nothing else.
        if self.disconnected:
            raise CLIConnectionError("client is disconnected")
        self.permission_mode = mode

    async def set_model(self, model: str) -> None:
        if self.disconnected:
            raise CLIConnectionError("client is disconnected")
        self.model = model

    async def stop_task(self, task_id: str) -> None:
        if self.disconnected:
            raise CLIConnectionError("client is disconnected")
        self.stopped_task_ids = getattr(self, "stopped_task_ids", [])
        self.stopped_task_ids.append(task_id)


_STOP = object()


@pytest.fixture
async def adapter():
    clients: dict[str, FakeSDKClient] = {}

    def factory(options):
        client = FakeSDKClient(options)
        clients["latest"] = client
        return client

    a = SDKAdapter(client_factory=factory)
    a._test_clients = clients  # type: ignore[attr-defined]
    yield a

    for session_id in list(a.discover_sessions()):
        await a.disconnect(session_id)


async def _next_event(adapter: SDKAdapter, session_id: str):
    gen = adapter.subscribe(session_id)
    return await gen.__anext__(), gen


@pytest.mark.asyncio
async def test_connect_emits_session_started(adapter):
    await adapter.connect("s1")
    assert adapter.discover_sessions() == ["s1"]

    event, _gen = await _next_event(adapter, "s1")
    assert event.type == "session_started"
    assert event.session_id == "s1"
    assert event.data["mode"] == "sdk_owned"  # the phone offers full control for this mode only


@pytest.mark.asyncio
async def test_connect_echoes_client_request_id_on_session_started(adapter):
    """This id is how the phone knows its own new session. The folder would not do: it comes back with symlinks
    resolved."""
    await adapter.connect("s1", client_request_id="req-123")

    event, _gen = await _next_event(adapter, "s1")
    assert event.data["client_request_id"] == "req-123"


@pytest.mark.asyncio
async def test_connect_without_client_request_id_emits_none(adapter):
    """A resume after a restart was not asked for by any phone."""
    await adapter.connect("s1")

    event, _gen = await _next_event(adapter, "s1")
    assert event.data["client_request_id"] is None


@pytest.mark.asyncio
async def test_connect_passes_the_requested_model_to_claude_agent_options(adapter):
    await adapter.connect("s1", model="claude-opus-5")

    client = adapter._test_clients["latest"]
    assert client.options.model == "claude-opus-5"

    event, _gen = await _next_event(adapter, "s1")
    assert event.data["model"] == "claude-opus-5"


@pytest.mark.asyncio
async def test_connect_with_no_model_leaves_claude_agent_options_default(adapter):
    await adapter.connect("s1")

    client = adapter._test_clients["latest"]
    assert client.options.model is None


@pytest.mark.asyncio
async def test_connect_with_resume_passes_the_same_session_id_through_to_claude_agent_options(adapter):
    """The phone still knows the session by this id, so a resume must keep it."""
    await adapter.connect("s1", resume="s1")

    client = adapter._test_clients["latest"]
    assert client.options.resume == "s1"


@pytest.mark.asyncio
async def test_connect_with_no_resume_leaves_claude_agent_options_default(adapter):
    await adapter.connect("s1")

    client = adapter._test_clients["latest"]
    assert client.options.resume is None


@pytest.mark.asyncio
async def test_connect_with_no_resume_forces_the_daemons_session_id_on_the_cli(adapter):
    """Left to itself, the CLI would invent an id and file its transcript under that one, and history.py would find
    nothing under ours."""
    await adapter.connect("s1")

    client = adapter._test_clients["latest"]
    assert client.options.session_id == "s1"


@pytest.mark.asyncio
async def test_connect_with_resume_leaves_claude_agent_options_session_id_unset(adapter):
    """The SDK allows session_id beside `resume` only with fork_session, which gives the resumed session a new id.
    `resume` alone keeps the one it had."""
    await adapter.connect("s1", resume="s1")

    client = adapter._test_clients["latest"]
    assert client.options.session_id is None


@pytest.mark.asyncio
async def test_connect_passes_the_configured_cli_path_to_claude_agent_options(adapter):
    await adapter.connect("s1", cli_path="/usr/local/bin/claude-custom")

    client = adapter._test_clients["latest"]
    assert client.options.cli_path == "/usr/local/bin/claude-custom"


@pytest.mark.asyncio
async def test_connect_with_no_cli_path_leaves_claude_agent_options_default(adapter):
    await adapter.connect("s1")

    client = adapter._test_clients["latest"]
    assert client.options.cli_path is None


@pytest.mark.asyncio
async def test_connect_passes_the_configured_cli_env_to_claude_agent_options(adapter):
    await adapter.connect("s1", cli_env={"ANTHROPIC_API_KEY": "sk-test"})

    client = adapter._test_clients["latest"]
    assert client.options.env == {"ANTHROPIC_API_KEY": "sk-test"}


@pytest.mark.asyncio
async def test_connect_with_no_cli_env_passes_an_empty_dict_never_none(adapter):
    """The SDK unpacks `env` into the CLI's environment, so None would fail every start."""
    await adapter.connect("s1")

    client = adapter._test_clients["latest"]
    assert client.options.env is not None
    assert client.options.env == {}
    assert isinstance(client.options.env, dict)


@pytest.mark.asyncio
async def test_connect_resolves_a_symlinked_cwd(adapter, tmp_path):
    """The CLI writes the resolved folder into its transcript (on macOS /tmp becomes /private/tmp), and history.py
    compares the two. Unresolved, the session's history would not be found."""
    real_dir = tmp_path / "real-project"
    real_dir.mkdir()
    symlinked_dir = tmp_path / "project-via-symlink"
    symlinked_dir.symlink_to(real_dir)

    await adapter.connect("s1", cwd=str(symlinked_dir))

    assert adapter.get_cwd("s1") == str(real_dir.resolve())


@pytest.mark.asyncio
async def test_connect_passes_the_requested_permission_mode_to_claude_agent_options(adapter):
    """The SDK alone decides which tool calls need an approval, so the mode has to reach it. The phone gets it back, to
    show it."""
    await adapter.connect("s1", permission_mode="bypassPermissions")

    client = adapter._test_clients["latest"]
    assert client.options.permission_mode == "bypassPermissions"

    event, _gen = await _next_event(adapter, "s1")
    assert event.data["permission_mode"] == "bypassPermissions"


@pytest.mark.asyncio
async def test_connect_with_no_permission_mode_leaves_claude_agent_options_default(adapter):
    """With no mode chosen the SDK's own default applies; the adapter must not put one in its place."""
    await adapter.connect("s1")

    client = adapter._test_clients["latest"]
    assert client.options.permission_mode is None

    event, _gen = await _next_event(adapter, "s1")
    assert event.data["permission_mode"] is None


@pytest.mark.asyncio
async def test_set_session_permission_mode_applies_live_and_emits_confirmation(adapter):
    await adapter.connect("s1")
    event, gen = await _next_event(adapter, "s1")
    assert event.type == "session_started"

    assert await adapter.set_session_permission_mode("s1", "plan") is True

    client = adapter._test_clients["latest"]
    assert client.permission_mode == "plan"
    assert client.disconnected is False  # no reconnect

    confirm = await gen.__anext__()
    assert confirm.type == "session_permission_mode"
    assert confirm.data["permission_mode"] == "plan"


def _claude_says_mode(adapter, mode: str, subtype: str = "status") -> None:
    adapter._test_clients["latest"].push(SystemMessage(subtype=subtype, data={"subtype": subtype, "permissionMode": mode}))


async def _modes_told(adapter, session_id: str = "s1") -> list[str]:
    await asyncio.sleep(0.05)
    queue = adapter._sessions[session_id].events
    sent = [queue.get_nowait() for _ in range(queue.qsize())]
    return [e.data["permission_mode"] for e in sent if e.type == "session_permission_mode"]


@pytest.mark.asyncio
async def test_the_phone_shows_the_mode_claude_is_really_in(adapter):
    """Claude can go into plan mode by itself, and leaves it for the mode from before once a plan is allowed."""
    await adapter.connect("s1", permission_mode="acceptEdits")
    _claude_says_mode(adapter, "acceptEdits", "init")
    assert await _modes_told(adapter) == [], "no news"
    _claude_says_mode(adapter, "plan")
    _claude_says_mode(adapter, "plan", "init")
    _claude_says_mode(adapter, "acceptEdits")
    assert await _modes_told(adapter) == ["plan", "acceptEdits"]

    # What the person picks is confirmed once, whether Claude has said it by then or not.
    assert await adapter.set_session_permission_mode("s1", "default")
    _claude_says_mode(adapter, "default")
    assert await _modes_told(adapter) == ["default"]
    assert await adapter.set_session_permission_mode("s1", "default")
    assert await _modes_told(adapter) == ["default"], "a phone that asks waits for the answer"

    client = adapter._test_clients["latest"]

    async def says_it_first(mode: str) -> None:
        _claude_says_mode(adapter, mode)
        await asyncio.sleep(0.02)

    client.set_permission_mode = says_it_first
    assert await adapter.set_session_permission_mode("s1", "acceptEdits")
    assert await _modes_told(adapter) == ["acceptEdits"]


@pytest.mark.asyncio
async def test_an_older_word_on_the_mode_does_not_undo_the_persons_pick(adapter):
    """Claude went into plan mode by itself, and that is read only after the person picked another one."""
    await adapter.connect("s1", permission_mode="acceptEdits")
    assert await adapter.set_session_permission_mode("s1", "default")
    _claude_says_mode(adapter, "plan")
    assert await _modes_told(adapter) == ["default"]
    _claude_says_mode(adapter, "default")  # what it says to the pick
    _claude_says_mode(adapter, "plan")  # and later, by itself
    assert await _modes_told(adapter) == ["plan"]

    # One that never confirms is believed again from the next turn on.
    assert await adapter.set_session_permission_mode("s1", "acceptEdits")
    _claude_says_mode(adapter, "default", "init")
    assert await _modes_told(adapter) == ["acceptEdits", "default"]


@pytest.mark.asyncio
async def test_picking_the_mode_claude_is_in_waits_for_no_word_from_it(adapter):
    """It says nothing then, so its next word is on a change of its own."""
    await adapter.connect("s1", permission_mode="default")
    assert await adapter.set_session_permission_mode("s1", "default")
    _claude_says_mode(adapter, "plan")
    assert await _modes_told(adapter) == ["default", "plan"]


@pytest.mark.asyncio
async def test_a_pick_that_failed_leaves_claudes_word_on_the_mode(adapter):
    await adapter.connect("s1", permission_mode="default")

    async def refuses(mode):
        raise CLIConnectionError("gone")

    adapter._test_clients["latest"].set_permission_mode = refuses
    assert not await adapter.set_session_permission_mode("s1", "acceptEdits")
    _claude_says_mode(adapter, "plan")
    assert await _modes_told(adapter) == ["plan"]


@pytest.mark.asyncio
async def test_a_mode_that_comes_from_the_persons_own_settings_is_shown(adapter):
    """Started without one, Claude takes what their settings on the computer say."""
    await adapter.connect("s1")
    _claude_says_mode(adapter, "default", "init")
    assert await _modes_told(adapter) == [], "the phone takes it for that anyway"
    await adapter.disconnect("s1")
    await adapter.connect("s1")
    _claude_says_mode(adapter, "acceptEdits", "init")
    assert await _modes_told(adapter) == ["acceptEdits"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "started, picked, meanwhile, after",
    [
        (None, [], None, "default"),
        ("default", [], None, "default"),
        ("acceptEdits", [], None, "acceptEdits"),
        # Plan mode was picked instead of it, so nobody has said that files may be changed without asking.
        ("acceptEdits", ["plan"], None, "default"),
        ("default", ["acceptEdits", "plan"], None, "default"),
        ("plan", [], None, "default"),
        # Picked while the plan waits.
        ("default", ["plan"], "acceptEdits", "acceptEdits"),
        ("default", ["plan"], "bypassPermissions", "bypassPermissions"),
    ],
)
async def test_after_a_plan_claude_works_in_the_mode_the_person_picked(adapter, started, picked, meanwhile, after):
    await adapter.connect("s1", permission_mode=started)
    for mode in picked:
        assert await adapter.set_session_permission_mode("s1", mode)
    asked = await _wait_for_request(adapter, "ExitPlanMode", {"plan": "Paint it blue"}, "t-plan")
    await asyncio.sleep(0.02)
    if meanwhile is not None:
        assert await adapter.set_session_permission_mode("s1", meanwhile)
    if not asked.done():
        with contextlib.suppress(KeyError):
            await adapter.respond_to_permission("s1", "t-plan", "allow")
    answer = await asked

    assert answer.behavior == "allow"
    [update] = answer.updated_permissions
    assert (update.type, update.mode, update.destination) == ("setMode", after, "session")

    asked = await _wait_for_request(adapter, "Bash", {"command": "ls"}, "t-bash")
    await asyncio.sleep(0.02)
    if not asked.done():
        await adapter.respond_to_permission("s1", "t-bash", "allow")
    assert (await asked).updated_permissions is None


async def _wait_for_request(adapter, tool, tool_input, tool_use_id):
    from claude_agent_sdk import ToolPermissionContext

    client = adapter._test_clients["latest"]
    return asyncio.create_task(
        client.options.can_use_tool(tool, tool_input, ToolPermissionContext(tool_use_id=tool_use_id))
    )


@pytest.mark.asyncio
async def test_switching_to_fully_autonomous_lets_the_waiting_requests_go_ahead_but_not_a_question(adapter):
    await adapter.connect("s1")
    events = adapter.subscribe("s1")
    await events.__anext__()  # session_started
    bash = await _wait_for_request(adapter, "Bash", {"command": "npm install"}, "t-bash")
    await events.__anext__()  # its permission_request
    question = await _wait_for_request(
        adapter, "AskUserQuestion", {"questions": [{"question": "Which?", "options": [{"label": "A"}, {"label": "B"}]}]}, "t-q"
    )
    await events.__anext__()

    assert await adapter.set_session_permission_mode("s1", "bypassPermissions") is True

    assert (await asyncio.wait_for(bash, timeout=1)).behavior == "allow"
    assert not question.done(), "a question stays for the person to answer"
    await adapter.respond_to_permission("s1", "t-q", "deny")
    await question


@pytest.mark.asyncio
async def test_accept_edits_lets_a_waiting_edit_go_ahead_but_not_a_command(adapter, tmp_path):
    await adapter.connect("s1", cwd=str(tmp_path))
    events = adapter.subscribe("s1")
    await events.__anext__()
    edit = await _wait_for_request(adapter, "Edit", {"file_path": "a.ts", "old_string": "a", "new_string": "b"}, "t-edit")
    await events.__anext__()
    bash = await _wait_for_request(adapter, "Bash", {"command": "rm -rf build"}, "t-bash")
    await events.__anext__()

    assert await adapter.set_session_permission_mode("s1", "acceptEdits") is True

    assert (await asyncio.wait_for(edit, timeout=1)).behavior == "allow"
    assert not bash.done()
    await adapter.respond_to_permission("s1", "t-bash", "deny")
    await bash


@pytest.mark.asyncio
async def test_accept_edits_leaves_the_edits_that_mode_would_ask_about(adapter, tmp_path):
    await adapter.connect("s1", cwd=str(tmp_path))
    waiting = {
        "in-project": ("Write", {"file_path": str(tmp_path / "a.py"), "content": "x"}),
        "notebook": ("NotebookEdit", {"notebook_path": "b.ipynb", "new_source": "x"}),
        "outside": ("Write", {"file_path": str(tmp_path.parent / ".zshrc"), "content": "x"}),
        "hook": ("Edit", {"file_path": ".git/hooks/pre-commit", "old_string": "a", "new_string": "b"}),
    }
    asked = {name: await _wait_for_request(adapter, *call, name) for name, call in waiting.items()}

    while len(adapter.pending_request_ids()) < len(waiting):
        await asyncio.sleep(0.01)

    assert await adapter.set_session_permission_mode("s1", "acceptEdits") is True
    await asyncio.wait_for(asyncio.gather(asked["in-project"], asked["notebook"]), timeout=1)

    assert {name for name, task in asked.items() if task.done()} == {"in-project", "notebook"}
    assert set(adapter.pending_request_ids()) == {"outside", "hook"}
    for name in ("outside", "hook"):
        await adapter.respond_to_permission("s1", name, "deny")
        await asked[name]


@pytest.mark.asyncio
async def test_other_modes_leave_waiting_requests_waiting(adapter):
    await adapter.connect("s1")
    events = adapter.subscribe("s1")
    await events.__anext__()
    edit = await _wait_for_request(adapter, "Edit", {"file_path": "a.ts", "old_string": "a", "new_string": "b"}, "t-edit")
    await events.__anext__()

    assert await adapter.set_session_permission_mode("s1", "plan") is True

    assert not edit.done()
    await adapter.respond_to_permission("s1", "t-edit", "deny")
    await edit


@pytest.mark.asyncio
async def test_set_session_permission_mode_for_unknown_session_returns_false_without_raising(adapter):
    assert await adapter.set_session_permission_mode("no-such-session", "plan") is False


@pytest.mark.asyncio
async def test_set_session_permission_mode_returns_false_when_a_racing_end_session_already_disconnected_the_client(
    adapter, caplog
):
    """The daemon runs each action as its own task, so the session can be ended while this request is on its way, and
    the SDK then raises CLIConnectionError. That is a plain "not applied", not a failure. Two real tasks would not meet
    at that point every time, so only the client is disconnected here: adapter.disconnect() would also drop the session,
    which is the unknown-session case above."""
    await adapter.connect("s1")
    await _next_event(adapter, "s1")  # session_started

    client = adapter._test_clients["latest"]
    await client.disconnect()  # the client only, as when End Session has just run

    with caplog.at_level(logging.INFO):
        result = await adapter.set_session_permission_mode("s1", "plan")

    assert result is False
    assert "set_session_permission_mode" in caplog.text
    assert "s1" in caplog.text


@pytest.mark.asyncio
async def test_set_session_model_applies_live_and_emits_confirmation(adapter):
    await adapter.connect("s1")
    event, gen = await _next_event(adapter, "s1")
    assert event.type == "session_started"

    assert await adapter.set_session_model("s1", "claude-opus-5") is True

    client = adapter._test_clients["latest"]
    assert client.model == "claude-opus-5"
    assert client.disconnected is False  # no reconnect

    confirm = await gen.__anext__()
    assert confirm.type == "session_model"
    assert confirm.data["model"] == "claude-opus-5"

    # No second session_started, or anything else.
    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(gen.__anext__(), timeout=0.05)


@pytest.mark.asyncio
async def test_set_session_model_for_unknown_session_returns_false_without_raising(adapter):
    assert await adapter.set_session_model("no-such-session", "claude-opus-5") is False


@pytest.mark.asyncio
async def test_set_session_model_returns_false_when_a_racing_end_session_already_disconnected_the_client(
    adapter, caplog
):
    """The model counterpart of the permission-mode test above."""
    await adapter.connect("s1")
    await _next_event(adapter, "s1")  # session_started

    client = adapter._test_clients["latest"]
    await client.disconnect()

    with caplog.at_level(logging.INFO):
        result = await adapter.set_session_model("s1", "claude-opus-5")

    assert result is False
    assert "set_session_model" in caplog.text
    assert "s1" in caplog.text


@pytest.mark.asyncio
async def test_context_usage_is_emitted_after_each_completed_turn(adapter):
    await adapter.connect("s1")
    client = adapter._test_clients["latest"]

    async def fake_get_context_usage():
        return {
            "totalTokens": 5000,
            "maxTokens": 200000,
            "percentage": 2.5,
            "isAutoCompactEnabled": True,
            "autoCompactThreshold": 180000,
            "model": "claude-opus-5",
        }

    client.get_context_usage = fake_get_context_usage

    events = adapter.subscribe("s1")
    started = await events.__anext__()
    assert started.type == "session_started"
    # The reading taken as the session connects.
    assert (await asyncio.wait_for(events.__anext__(), timeout=2)).type == "context_usage"

    client.push(
        ResultMessage(
            subtype="success", duration_ms=10, duration_api_ms=8, is_error=False, num_turns=1, session_id="s1"
        )
    )

    # The end of the turn comes first: the phone should not wait for the reading to know that Claude is ready.
    waiting_event = await events.__anext__()
    assert waiting_event.type == "waiting_for_input"

    usage_event = await events.__anext__()
    assert usage_event.type == "context_usage"
    assert usage_event.data["percentage"] == 2.5
    assert usage_event.data["total_tokens"] == 5000
    assert usage_event.data["max_tokens"] == 200000
    assert usage_event.data["is_auto_compact_enabled"] is True
    assert usage_event.data["auto_compact_threshold"] == 180000
    assert usage_event.data["model"] == "claude-opus-5"


@pytest.mark.parametrize(
    "session_env, free",
    [
        ({}, True),
        ({"ANTHROPIC_BASE_URL": "https://api.anthropic.com"}, True),
        ({"CLAUDE_CODE_USE_BEDROCK": "1"}, False),
        ({"CLAUDE_CODE_USE_VERTEX": "true"}, False),
        ({"CLAUDE_CODE_USE_FOUNDRY": "1"}, False),
        ({"CLAUDE_CODE_USE_BEDROCK": "0"}, True),
        ({"CLAUDE_CODE_USE_BEDROCK": ""}, True),
        ({"ANTHROPIC_BASE_URL": "http://localhost:4000"}, False),
    ],
)
def test_context_reading_is_only_free_on_anthropics_own_api(monkeypatch, session_env, free):
    for key in ("CLAUDE_CODE_USE_BEDROCK", "CLAUDE_CODE_USE_VERTEX", "CLAUDE_CODE_USE_FOUNDRY",
                "CLAUDE_CODE_USE_MANTLE", "ANTHROPIC_BASE_URL"):
        monkeypatch.delenv(key, raising=False)
    assert context_reading_is_free(session_env) is free


def test_the_companions_own_provider_setting_counts_unless_the_session_overrides_it(monkeypatch):
    monkeypatch.setenv("CLAUDE_CODE_USE_BEDROCK", "1")
    assert context_reading_is_free({}) is False
    assert context_reading_is_free({"CLAUDE_CODE_USE_BEDROCK": "0"}) is True


@pytest.mark.asyncio
async def test_no_context_reading_is_taken_where_it_would_be_billed(adapter, monkeypatch):
    """Without a token-counting endpoint the CLI answers a reading with real requests carrying every tool
    definition, so a session on such a provider never asks for one: not at connect, not after a turn."""
    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
    await adapter.connect("s1", cli_env={"CLAUDE_CODE_USE_BEDROCK": "1"})
    client = adapter._test_clients["latest"]
    readings = []

    async def fake_get_context_usage():
        readings.append(1)
        return {"totalTokens": 1, "maxTokens": 2, "percentage": 50.0}

    client.get_context_usage = fake_get_context_usage
    events = adapter.subscribe("s1")
    assert (await events.__anext__()).type == "session_started"
    client.push(
        ResultMessage(
            subtype="success", duration_ms=10, duration_api_ms=8, is_error=False, num_turns=1, session_id="s1"
        )
    )
    assert (await asyncio.wait_for(events.__anext__(), timeout=2)).type == "waiting_for_input"
    await asyncio.sleep(0.05)
    assert readings == []


@pytest.mark.asyncio
async def test_context_usage_is_emitted_once_the_session_connects(adapter):
    """A resumed session can already be deep into its window; the phone's meter should not stay empty until
    the next turn finishes."""
    await adapter.connect("s1", resume="s1")
    client = adapter._test_clients["latest"]

    async def fake_get_context_usage():
        return {"totalTokens": 120000, "maxTokens": 200000, "percentage": 60.0}

    client.get_context_usage = fake_get_context_usage
    events = adapter.subscribe("s1")
    assert (await events.__anext__()).type == "session_started"

    usage_event = await asyncio.wait_for(events.__anext__(), timeout=2)
    assert usage_event.type == "context_usage"
    assert usage_event.data["percentage"] == 60.0
    assert usage_event.data["total_tokens"] == 120000


@pytest.mark.asyncio
async def test_disconnect_cancels_a_pending_connect_time_context_poll(adapter):
    """A CLI that never answers the control request must not leave the poll behind after the session goes."""
    await adapter.connect("s1")
    client = adapter._test_clients["latest"]
    never = asyncio.Event()

    async def hanging_get_context_usage():
        await never.wait()
        return {}

    client.get_context_usage = hanging_get_context_usage
    session = adapter._sessions["s1"]
    await asyncio.sleep(0)
    await adapter.disconnect("s1")
    assert session.context_task.done()


@pytest.mark.asyncio
async def test_context_usage_poll_failure_does_not_crash_the_read_loop(adapter):
    """An older CLI does not know this request, and neither does FakeSDKClient. The reading is an extra, so the session
    has to go on without it."""
    await adapter.connect("s1")
    client = adapter._test_clients["latest"]
    events = adapter.subscribe("s1")
    started = await events.__anext__()
    assert started.type == "session_started"

    client.push(
        ResultMessage(
            subtype="success", duration_ms=10, duration_api_ms=8, is_error=False, num_turns=1, session_id="s1"
        )
    )
    waiting_event = await events.__anext__()
    assert waiting_event.type == "waiting_for_input"

    # No reading follows, and the session still answers.
    await adapter.send_message("s1", "still alive?")
    user_event = await events.__anext__()
    assert user_event.type == "user_message"


@pytest.mark.asyncio
async def test_rate_limit_event_is_emitted_when_the_cli_reports_one(adapter):
    await adapter.connect("s1")
    client = adapter._test_clients["latest"]
    events = adapter.subscribe("s1")
    started = await events.__anext__()
    assert started.type == "session_started"

    client.push(
        RateLimitEvent(
            rate_limit_info=RateLimitInfo(
                status="allowed_warning",
                rate_limit_type="five_hour",
                utilization=0.82,
                resets_at=1700000000,
            ),
            uuid="rl-1",
            session_id="s1",
        )
    )

    rate_limit_event = await events.__anext__()
    assert rate_limit_event.type == "rate_limit"
    assert rate_limit_event.data["rate_limit_type"] == "five_hour"
    assert rate_limit_event.data["status"] == "allowed_warning"
    assert rate_limit_event.data["utilization"] == 0.82
    assert rate_limit_event.data["resets_at"] == 1700000000


# --- Estimates between two usage readings -----------------------------------


def _rate_limit_event(rate_limit_type: str, utilization: float, session_id: str = "s1") -> RateLimitEvent:
    return RateLimitEvent(
        rate_limit_info=RateLimitInfo(status="allowed", rate_limit_type=rate_limit_type, utilization=utilization),
        uuid="rl",
        session_id=session_id,
    )


def _result_message(model_usage: dict) -> ResultMessage:
    return ResultMessage(
        subtype="success",
        duration_ms=10,
        duration_api_ms=8,
        is_error=False,
        num_turns=1,
        session_id="s1",
        model_usage=model_usage,
    )


@pytest.mark.asyncio
async def test_no_rate_limit_estimate_is_emitted_with_only_one_real_reading(adapter):
    """One reading says nothing yet about how many tokens make up a percent."""
    await adapter.connect("s1")
    client = adapter._test_clients["latest"]
    events = adapter.subscribe("s1")
    await events.__anext__()  # session_started

    client.push(_rate_limit_event("five_hour", 0.40))
    rate_limit_event = await events.__anext__()
    assert rate_limit_event.type == "rate_limit"

    client.push(_result_message({"m": {"inputTokens": 1000, "outputTokens": 0, "cacheReadInputTokens": 0, "cacheCreationInputTokens": 0}}))
    waiting_event = await events.__anext__()
    assert waiting_event.type == "waiting_for_input"
    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(events.__anext__(), timeout=0.05)


@pytest.mark.asyncio
async def test_a_second_turn_after_two_real_readings_emits_a_calibrated_estimate(adapter):
    await adapter.connect("s1")
    client = adapter._test_clients["latest"]
    events = adapter.subscribe("s1")
    await events.__anext__()  # session_started

    client.push(_rate_limit_event("five_hour", 0.40))
    await events.__anext__()  # rate_limit
    client.push(_result_message({"m": {"inputTokens": 1000, "outputTokens": 0, "cacheReadInputTokens": 0, "cacheCreationInputTokens": 0}}))
    await events.__anext__()  # waiting_for_input, and no estimate yet
    client.push(_rate_limit_event("five_hour", 0.50))
    await events.__anext__()  # rate_limit; 1000 tokens were 0.10 of the window

    # The CLI reports the session's running total: 500 more than after the first turn.
    client.push(_result_message({"m": {"inputTokens": 1500, "outputTokens": 0, "cacheReadInputTokens": 0, "cacheCreationInputTokens": 0}}))
    await events.__anext__()  # waiting_for_input
    estimate_event = await events.__anext__()
    assert estimate_event.type == "rate_limit_estimate"
    assert estimate_event.data["rate_limit_type"] == "five_hour"
    assert estimate_event.data["utilization"] == pytest.approx(0.55)


@pytest.mark.asyncio
async def test_a_background_task_notification_also_contributes_to_the_estimate(adapter):
    """What a subagent uses counts against the same limit."""
    await adapter.connect("s1")
    client = adapter._test_clients["latest"]
    events = adapter.subscribe("s1")
    await events.__anext__()  # session_started

    client.push(_rate_limit_event("five_hour", 0.40))
    await events.__anext__()  # rate_limit
    client.push(_result_message({"m": {"inputTokens": 1000, "outputTokens": 0, "cacheReadInputTokens": 0, "cacheCreationInputTokens": 0}}))
    await events.__anext__()  # waiting_for_input
    client.push(_rate_limit_event("five_hour", 0.50))
    await events.__anext__()  # rate_limit; 1000 tokens were 0.10 of the window

    client.push(
        TaskNotificationMessage(
            subtype="task_notification",
            data={},
            task_id="task-1",
            status="completed",
            output_file="/tmp/x.json",
            summary="done",
            uuid="u1",
            session_id="s1",
            usage={"total_tokens": 500, "tool_uses": 2, "duration_ms": 1000},
        )
    )
    task_event = await events.__anext__()
    assert task_event.type == "task_update"
    estimate_event = await events.__anext__()
    assert estimate_event.type == "rate_limit_estimate"
    assert estimate_event.data["utilization"] == pytest.approx(0.55)


@pytest.mark.asyncio
async def test_compact_sends_slash_compact_without_a_user_message_event(adapter):
    """Unlike send_message, it must not show up in the chat as something the person wrote."""
    await adapter.connect("s1")
    client = adapter._test_clients["latest"]
    events = adapter.subscribe("s1")
    started = await events.__anext__()
    assert started.type == "session_started"

    await adapter.compact("s1")

    # Read from the generator the client was given, which is how the CLI gets it.
    queued = await client.connected_prompt.__anext__()
    assert queued["message"]["content"] == "/compact"


@pytest.mark.asyncio
async def test_compact_for_unknown_session_raises_key_error(adapter):
    with pytest.raises(KeyError):
        await adapter.compact("no-such-session")


@pytest.mark.asyncio
async def test_send_message_then_assistant_reply_then_waiting_for_input(adapter):
    await adapter.connect("s1")
    client = adapter._test_clients["latest"]

    events = adapter.subscribe("s1")
    started = await events.__anext__()
    assert started.type == "session_started"

    await adapter.send_message("s1", "hello claude")
    user_event = await events.__anext__()
    assert user_event.type == "user_message"
    assert user_event.data["text"] == "hello claude"

    client.push(AssistantMessage(content=[TextBlock(text="hi there")], model="claude"))
    assistant_event = await events.__anext__()
    assert assistant_event.type == "assistant_message"
    assert assistant_event.data["text"] == "hi there"

    client.push(
        ResultMessage(
            subtype="success",
            duration_ms=10,
            duration_api_ms=8,
            is_error=False,
            num_turns=1,
            session_id="s1",
        )
    )
    lifecycle_event = await events.__anext__()
    assert lifecycle_event.type == "waiting_for_input"


# --- What the CLI reports about its tasks -----------------------------------
# A subagent started with the "Task" tool can go on after the turn that started it has ended. The CLI reports on it with
# messages of their own.


@pytest.mark.asyncio
async def test_task_started_message_produces_a_task_update_event(adapter):
    await adapter.connect("s1")
    client = adapter._test_clients["latest"]
    events = adapter.subscribe("s1")
    await events.__anext__()  # session_started

    client.push(
        TaskStartedMessage(
            subtype="task_started",
            data={},
            task_id="task-1",
            description="Running code review",
            uuid="u1",
            session_id="s1",
            tool_use_id="tool-1",
        )
    )
    event = await events.__anext__()
    assert event.type == "task_update"
    assert event.data["phase"] == "started"
    assert event.data["task_id"] == "task-1"
    assert event.data["description"] == "Running code review"
    assert event.data["tool_use_id"] == "tool-1"


@pytest.mark.asyncio
async def test_task_started_forwards_the_task_type_when_the_sdk_reports_one(adapter):
    await adapter.connect("s1")
    client = adapter._test_clients["latest"]
    events = adapter.subscribe("s1")
    await events.__anext__()  # session_started

    client.push(
        TaskStartedMessage(
            subtype="task_started",
            data={},
            task_id="task-1",
            description="npm test",
            uuid="u1",
            session_id="s1",
            tool_use_id="tool-1",
            task_type="local_bash",
        )
    )
    event = await events.__anext__()
    assert event.data["task_type"] == "local_bash"
    # What a phone that does not know `task_type` reads stays the same.
    assert event.data["phase"] == "started"
    assert event.data["task_id"] == "task-1"
    assert event.data["description"] == "npm test"
    assert event.data["tool_use_id"] == "tool-1"


@pytest.mark.asyncio
async def test_task_started_without_a_task_type_sends_no_task_type_key(adapter):
    await adapter.connect("s1")
    client = adapter._test_clients["latest"]
    events = adapter.subscribe("s1")
    await events.__anext__()  # session_started

    client.push(_task_started("task-1"))
    event = await events.__anext__()
    assert event.data["phase"] == "started"
    assert "task_type" not in event.data


@pytest.mark.asyncio
async def test_task_started_from_an_sdk_whose_message_lacks_task_type_does_not_raise(adapter):
    """claude-agent-sdk is allowed from 0.2.0, whose task-start message has no task_type attribute at all."""

    class OldSdkTaskStarted(TaskStartedMessage):
        def __getattribute__(self, name):
            if name == "task_type":
                raise AttributeError(name)
            return super().__getattribute__(name)

    await adapter.connect("s1")
    client = adapter._test_clients["latest"]
    events = adapter.subscribe("s1")
    await events.__anext__()  # session_started

    client.push(
        OldSdkTaskStarted(
            subtype="task_started", data={}, task_id="task-1", description="Reviewing", uuid="u1",
            session_id="s1", tool_use_id="tool-1",
        )
    )
    event = await events.__anext__()
    assert event.data["phase"] == "started"
    assert event.data["task_id"] == "task-1"
    assert "task_type" not in event.data


@pytest.mark.asyncio
async def test_task_progress_still_feeds_the_rate_limit_estimator_after_a_typed_start(adapter):
    await adapter.connect("s1")
    client = adapter._test_clients["latest"]
    events = adapter.subscribe("s1")
    await events.__anext__()  # session_started

    recorded = []
    adapter._rate_limit_estimator.record_task_usage = lambda task_id, usage, session_id: recorded.append(
        (task_id, usage, session_id)
    )

    client.push(
        TaskStartedMessage(
            subtype="task_started", data={}, task_id="task-1", description="Reviewing", uuid="u1",
            session_id="s1", tool_use_id="tool-1", task_type="local_agent",
        )
    )
    client.push(
        TaskProgressMessage(
            subtype="task_progress", data={}, task_id="task-1", description="Still reviewing",
            usage={"total_tokens": 100, "tool_uses": 3, "duration_ms": 5000}, uuid="u2",
            session_id="s1", tool_use_id="tool-1",
        )
    )
    started = await events.__anext__()
    progress = await events.__anext__()
    assert started.data["task_type"] == "local_agent"
    assert "task_type" not in progress.data
    assert recorded == [("task-1", {"total_tokens": 100, "tool_uses": 3, "duration_ms": 5000}, "s1")]


@pytest.mark.asyncio
async def test_task_progress_message_produces_a_task_update_event(adapter):
    await adapter.connect("s1")
    client = adapter._test_clients["latest"]
    events = adapter.subscribe("s1")
    await events.__anext__()  # session_started

    client.push(
        TaskProgressMessage(
            subtype="task_progress",
            data={},
            task_id="task-1",
            description="Still reviewing",
            usage={"total_tokens": 100, "tool_uses": 3, "duration_ms": 5000},
            uuid="u2",
            session_id="s1",
            tool_use_id="tool-1",
        )
    )
    event = await events.__anext__()
    assert event.type == "task_update"
    assert event.data["phase"] == "progress"
    assert event.data["task_id"] == "task-1"
    assert event.data["description"] == "Still reviewing"


@pytest.mark.asyncio
async def test_task_updated_message_forwards_status(adapter):
    await adapter.connect("s1")
    client = adapter._test_clients["latest"]
    events = adapter.subscribe("s1")
    await events.__anext__()  # session_started

    client.push(
        TaskUpdatedMessage(subtype="task_updated", data={}, task_id="task-1", patch={}, status="running")
    )
    event = await events.__anext__()
    assert event.type == "task_update"
    assert event.data["phase"] == "updated"
    assert event.data["task_id"] == "task-1"
    assert event.data["status"] == "running"


@pytest.mark.asyncio
async def test_a_task_updated_to_a_finished_status_counts_as_ended(adapter):
    """A subagent that reports a terminal status through task_updated is no longer running, so it stops holding
    back "waiting for input"."""
    await adapter.connect("s1")
    client = adapter._test_clients["latest"]
    events = adapter.subscribe("s1")
    await events.__anext__()  # session_started

    client.push(_task_started("task-1"))
    await events.__anext__()  # task_update started
    assert adapter._sessions["s1"].active_tasks == {"task-1"}
    client.push(TaskUpdatedMessage(subtype="task_updated", data={}, task_id="task-1", patch={}, status="completed"))
    event = await asyncio.wait_for(events.__anext__(), timeout=1)
    assert event.data["status"] == "completed"
    await _assert_nothing_more(adapter)  # in particular, no session_ended: the session is still running
    assert adapter.is_active("s1") is True
    assert adapter._sessions["s1"].active_tasks == set()


@pytest.mark.asyncio
async def test_task_notification_message_forwards_status_and_summary(adapter):
    """The message that says a task is over: "completed", "failed", or "stopped" after stop_task()."""
    await adapter.connect("s1")
    client = adapter._test_clients["latest"]
    events = adapter.subscribe("s1")
    await events.__anext__()  # session_started

    client.push(
        TaskNotificationMessage(
            subtype="task_notification",
            data={},
            task_id="task-1",
            status="completed",
            output_file="/tmp/task-1.json",
            summary="Found 3 issues",
            uuid="u3",
            session_id="s1",
            tool_use_id="tool-1",
        )
    )
    event = await events.__anext__()
    assert event.type == "task_update"
    assert event.data["phase"] == "notification"
    assert event.data["task_id"] == "task-1"
    assert event.data["status"] == "completed"
    assert event.data["summary"] == "Found 3 issues"


# --- stop_task() ------------------------------------------------------------


@pytest.mark.asyncio
async def test_stop_task_calls_the_sdk_client_and_returns_true(adapter):
    await adapter.connect("s1")
    client = adapter._test_clients["latest"]

    assert await adapter.stop_task("s1", "task-1") is True
    assert client.stopped_task_ids == ["task-1"]


@pytest.mark.asyncio
async def test_stop_task_for_unknown_session_returns_false_without_raising(adapter):
    assert await adapter.stop_task("no-such-session", "task-1") is False


@pytest.mark.asyncio
async def test_stop_task_returns_false_when_a_racing_end_session_already_disconnected_the_client(adapter, caplog):
    """The session can be ended while this request is on its way, as in the permission-mode test above."""
    await adapter.connect("s1")
    client = adapter._test_clients["latest"]
    client.disconnected = True

    with caplog.at_level(logging.INFO):
        assert await adapter.stop_task("s1", "task-1") is False


async def _next_within(events):
    """The next event, or a failure instead of a hang when none arrives."""
    return await asyncio.wait_for(events.__anext__(), timeout=3)


@pytest.mark.asyncio
async def test_tool_call_and_result_produce_events_with_duration(adapter):
    await adapter.connect("s1")
    client = adapter._test_clients["latest"]
    events = adapter.subscribe("s1")
    await _next_within(events)  # session_started

    client.push(
        AssistantMessage(
            content=[ToolUseBlock(id="tool-1", name="Read", input={"path": "x.py"})],
            model="claude",
        )
    )
    call_event = await _next_within(events)
    assert call_event.type == "tool_call"
    assert call_event.data["tool"] == "Read"
    assert call_event.data["tool_use_id"] == "tool-1"

    # The SDK delivers a tool's result as a user-type message, not inside an assistant message.
    client.push(
        UserMessage(content=[ToolResultBlock(tool_use_id="tool-1", content="file contents", is_error=False)])
    )
    result_event = await _next_within(events)
    assert result_event.type == "tool_result"
    assert result_event.data["tool_use_id"] == "tool-1"
    assert result_event.data["content"] == "file contents"
    assert result_event.data["is_error"] is False
    assert result_event.data["duration_ms"] is not None
    assert result_event.data["duration_ms"] >= 0
    assert "tool-1" not in adapter._sessions["s1"].tool_started_at


@pytest.mark.asyncio
async def test_error_result_in_a_user_message_keeps_the_error_flag(adapter):
    await adapter.connect("s1")
    client = adapter._test_clients["latest"]
    events = adapter.subscribe("s1")
    await _next_within(events)  # session_started

    client.push(UserMessage(content=[ToolResultBlock(tool_use_id="tool-1", content="boom", is_error=True)]))
    result_event = await _next_within(events)
    assert result_event.type == "tool_result"
    assert result_event.data["is_error"] is True


@pytest.mark.asyncio
async def test_result_for_an_unseen_call_has_no_duration(adapter):
    await adapter.connect("s1")
    client = adapter._test_clients["latest"]
    events = adapter.subscribe("s1")
    await _next_within(events)  # session_started

    client.push(UserMessage(content=[ToolResultBlock(tool_use_id="never-seen", content="late", is_error=False)]))
    result_event = await _next_within(events)
    assert result_event.type == "tool_result"
    assert result_event.data["tool_use_id"] == "never-seen"
    assert result_event.data["duration_ms"] is None


@pytest.mark.asyncio
async def test_user_message_with_plain_text_emits_nothing(adapter):
    await adapter.connect("s1")
    client = adapter._test_clients["latest"]
    events = adapter.subscribe("s1")
    await _next_within(events)  # session_started

    client.push(UserMessage(content="an echoed prompt"))
    client.push(AssistantMessage(content=[TextBlock(text="after")], model="claude"))
    next_event = await _next_within(events)
    assert next_event.type == "assistant_message"
    assert next_event.data["text"] == "after"


@pytest.mark.asyncio
async def test_results_in_a_user_message_each_emit_in_order(adapter):
    await adapter.connect("s1")
    client = adapter._test_clients["latest"]
    events = adapter.subscribe("s1")
    await _next_within(events)  # session_started

    client.push(
        AssistantMessage(
            content=[
                ToolUseBlock(id="a", name="Read", input={}),
                ToolUseBlock(id="b", name="Read", input={}),
            ],
            model="claude",
        )
    )
    await _next_within(events)
    await _next_within(events)
    client.push(
        UserMessage(
            content=[
                ToolResultBlock(tool_use_id="b", content="two", is_error=False),
                ToolResultBlock(tool_use_id="a", content="one", is_error=False),
            ]
        )
    )
    first = await _next_within(events)
    second = await _next_within(events)
    assert [first.data["tool_use_id"], second.data["tool_use_id"]] == ["b", "a"]
    assert adapter._sessions["s1"].tool_started_at == {}


@pytest.mark.asyncio
async def test_result_inside_an_assistant_message_still_emits(adapter):
    await adapter.connect("s1")
    client = adapter._test_clients["latest"]
    events = adapter.subscribe("s1")
    await _next_within(events)  # session_started

    client.push(
        AssistantMessage(
            content=[ToolResultBlock(tool_use_id="tool-2", content="inline", is_error=False)],
            model="claude",
        )
    )
    result_event = await _next_within(events)
    assert result_event.type == "tool_result"
    assert result_event.data["tool_use_id"] == "tool-2"


@pytest.mark.asyncio
async def test_large_tool_result_content_is_truncated(adapter):
    """The relay keeps only so much of a session, and one long test run would fill it."""
    await adapter.connect("s1")
    client = adapter._test_clients["latest"]
    events = adapter.subscribe("s1")
    await _next_within(events)  # session_started

    client.push(
        AssistantMessage(
            content=[ToolUseBlock(id="tool-1", name="Bash", input={"command": "pytest"})], model="claude"
        )
    )
    await _next_within(events)  # tool_call

    huge_output = "PASS\n" * 5000  # well over the truncation threshold
    client.push(UserMessage(content=[ToolResultBlock(tool_use_id="tool-1", content=huge_output, is_error=False)]))
    result_event = await _next_within(events)

    assert len(result_event.data["content"]) < len(huge_output)
    assert "truncated" in result_event.data["content"]


def _thinking(text: str = "Let me look at the config.") -> ThinkingBlock:
    return ThinkingBlock(thinking=text, signature="sig-never-sent")


@pytest.mark.asyncio
async def test_a_thinking_block_is_emitted_before_the_tool_call_of_the_same_message(adapter):
    await adapter.connect("s1")
    client = adapter._test_clients["latest"]
    events = adapter.subscribe("s1")
    await _next_within(events)  # session_started

    client.push(
        AssistantMessage(
            content=[_thinking(), ToolUseBlock(id="t1", name="Read", input={})],
            model="claude",
        )
    )
    thought = await _next_within(events)
    call = await _next_within(events)

    assert (thought.type, call.type) == ("thought", "tool_call")
    assert thought.data["text"] == "Let me look at the config."
    assert set(thought.data) == {"text", "duration_ms"}  # the signature is never sent


@pytest.mark.asyncio
async def test_a_thinking_block_with_empty_text_still_emits_a_thought(adapter):
    await adapter.connect("s1")
    client = adapter._test_clients["latest"]
    events = adapter.subscribe("s1")
    await _next_within(events)  # session_started

    client.push(AssistantMessage(content=[_thinking("")], model="claude"))
    thought = await _next_within(events)

    assert thought.type == "thought"
    assert thought.data["text"] == ""
    assert thought.data["duration_ms"] >= 0


@pytest.mark.asyncio
async def test_two_thinking_blocks_in_one_message_emit_two_thoughts_and_the_second_is_near_instant(adapter):
    await adapter.connect("s1")
    client = adapter._test_clients["latest"]
    events = adapter.subscribe("s1")
    await _next_within(events)  # session_started

    client.push(AssistantMessage(content=[_thinking("first"), _thinking("second")], model="claude"))
    first = await _next_within(events)
    second = await _next_within(events)

    assert [first.data["text"], second.data["text"]] == ["first", "second"]
    assert second.data["duration_ms"] < 100


@pytest.mark.asyncio
async def test_what_a_subagent_thinks_and_says_is_not_sent_as_claudes_own(adapter):
    await adapter.connect("s1")
    client = adapter._test_clients["latest"]
    events = adapter.subscribe("s1")
    await _next_within(events)  # session_started

    client.push(
        AssistantMessage(
            content=[
                _thinking("inside the subagent"),
                TextBlock(text="subagent says hi"),
                ToolUseBlock(id="toolu-inner", name="Bash", input={"command": "ls"}),
            ],
            model="claude",
            parent_tool_use_id="toolu-parent",
        )
    )
    client.push(AssistantMessage(content=[_thinking("top level"), TextBlock(text="Claude says hi")], model="claude"))

    call = await _next_within(events)
    assert (call.type, call.data["tool_use_id"]) == ("tool_call", "toolu-inner")  # what it does still shows
    assert call.data["parent_tool_use_id"] == "toolu-parent"  # and is known to be its own
    thought = await _next_within(events)
    assert (thought.type, thought.data["text"]) == ("thought", "top level")
    reply = await _next_within(events)
    assert (reply.type, reply.data["text"]) == ("assistant_message", "Claude says hi")


def test_thought_text_over_the_cap_is_trimmed_at_a_word_boundary_and_marked():
    words = ("alpha " * 600).strip()  # well over the cap, every word 5 letters

    event = _thought_from(words)

    text = event.data["text"]
    assert text.endswith("…")
    assert len(text) <= MAX_THOUGHT_TEXT_CHARS
    assert text[:-1].split(" ")[-1] == "alpha"  # never cut mid-word
    assert words.startswith(text[:-1])


def test_thought_text_with_no_spaces_over_the_cap_is_cut_at_the_cap_and_marked():
    event = _thought_from("x" * (MAX_THOUGHT_TEXT_CHARS + 50))

    assert event.data["text"] == "x" * (MAX_THOUGHT_TEXT_CHARS - 1) + "…"


def test_thought_text_exactly_at_the_cap_is_untouched():
    text = ("word " * 400)[:MAX_THOUGHT_TEXT_CHARS]
    assert len(text) == MAX_THOUGHT_TEXT_CHARS

    assert _thought_from(text).data["text"] == text


class _Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def _thought_from(text: str):
    """Runs one assistant message holding one thinking block through a session and returns the thought emitted."""
    session = _bare_session()
    session._handle_message(AssistantMessage(content=[_thinking(text)], model="claude"))
    return session.events.get_nowait()


def _bare_session() -> _Session:
    return _Session("s1", rate_limit_estimator=RateLimitEstimator())


@pytest.fixture
def clock(monkeypatch):
    fake = _Clock()
    monkeypatch.setattr("companion.adapters.sdk_adapter.monotonic", fake)
    return fake


def _drain(session) -> list:
    out = []
    while not session.events.empty():
        out.append(session.events.get_nowait())
    return out


def test_a_first_thought_of_a_turn_measures_from_the_user_message(clock):
    session = _bare_session()
    clock.now = 2000.0
    session.emit("user_message", text="go")
    clock.now = 2003.5

    session._handle_message(AssistantMessage(content=[_thinking()], model="claude"))

    thought = _drain(session)[-1]
    assert thought.type == "thought"
    assert thought.data["duration_ms"] == pytest.approx(3500)


def test_a_thought_after_a_tool_result_measures_from_that_result_not_the_call(clock):
    session = _bare_session()
    clock.now = 2000.0
    session._handle_message(AssistantMessage(content=[ToolUseBlock(id="t1", name="Bash", input={})], model="claude"))
    clock.now = 2010.0  # a ten second command
    session._handle_message(UserMessage(content=[ToolResultBlock(tool_use_id="t1", content="ok", is_error=False)]))
    clock.now = 2012.0

    session._handle_message(AssistantMessage(content=[_thinking()], model="claude"))

    thought = _drain(session)[-1]
    assert thought.type == "thought"
    assert thought.data["duration_ms"] == pytest.approx(2000)


@pytest.mark.parametrize(
    "type_",
    [
        "task_update",
        "context_usage",
        "rate_limit",
        "rate_limit_estimate",
        "session_model",
        "session_permission_mode",
        # Answers to what the phone asked for while Claude was thinking.
        "git_status",
        "project_files",
        "session_digest",
    ],
)
def test_a_status_event_arriving_mid_thought_does_not_shorten_it(clock, type_):
    session = _bare_session()
    clock.now = 2000.0
    session.emit("user_message", text="go")
    clock.now = 2039.0
    session.emit(type_)
    clock.now = 2040.0

    session._handle_message(AssistantMessage(content=[_thinking()], model="claude"))

    assert _drain(session)[-1].data["duration_ms"] == pytest.approx(40_000)


def test_what_a_subagent_does_meanwhile_does_not_shorten_a_thought(clock):
    session = _bare_session()
    clock.now = 2000.0
    session.emit("user_message", text="go")
    clock.now = 2030.0
    inner = ToolUseBlock(id="inner", name="Bash", input={"command": "ls"})
    session._handle_message(AssistantMessage(content=[inner], model="claude", parent_tool_use_id="toolu-parent"))
    clock.now = 2050.0
    result = ToolResultBlock(tool_use_id="inner", content="ok", is_error=False)
    session._handle_message(UserMessage(content=[result], parent_tool_use_id="toolu-parent"))
    clock.now = 2060.0

    session._handle_message(AssistantMessage(content=[_thinking()], model="claude"))

    assert _drain(session)[-1].data["duration_ms"] == pytest.approx(60_000)


def test_the_wait_for_a_task_is_no_part_of_the_thought_after_it(clock):
    session = _bare_session()
    clock.now = 2000.0
    session.emit("assistant_message", text="A subagent is on it.")
    clock.now = 2300.0
    session._handle_message(_turn_opens())
    clock.now = 2304.0

    session._handle_message(AssistantMessage(content=[_thinking()], model="claude"))

    assert _drain(session)[-1].data["duration_ms"] == pytest.approx(4_000)


def test_a_second_thought_in_one_message_measures_from_the_first(clock):
    session = _bare_session()
    clock.now = 2000.0
    session.emit("user_message", text="go")
    clock.now = 2004.0

    session._handle_message(AssistantMessage(content=[_thinking("a"), _thinking("b")], model="claude"))

    first, second = _drain(session)[-2:]
    assert first.data["duration_ms"] == pytest.approx(4000)
    assert second.data["duration_ms"] == pytest.approx(0)


@pytest.mark.asyncio
async def test_permission_request_blocks_until_respond_to_permission_allow(adapter):
    await adapter.connect("s1")
    client = adapter._test_clients["latest"]
    events = adapter.subscribe("s1")
    await events.__anext__()  # session_started

    # The CLI calls can_use_tool when a tool needs permission. The call waits for the answer, so it runs as a task.
    from claude_agent_sdk import ToolPermissionContext

    call_task = asyncio.create_task(
        client.options.can_use_tool(
            "Bash", {"command": "rm -rf /tmp/x"}, ToolPermissionContext(tool_use_id="tool-9")
        )
    )

    permission_event = await events.__anext__()
    assert permission_event.type == "permission_request"
    assert permission_event.data["tool"] == "Bash"
    request_id = permission_event.data["request_id"]

    assert not call_task.done()
    await adapter.respond_to_permission("s1", request_id, "allow")

    result = await asyncio.wait_for(call_task, timeout=1)
    assert result.behavior == "allow"


@pytest.mark.asyncio
async def test_permission_request_deny_rejects_tool_back_to_claude(adapter):
    await adapter.connect("s1")
    client = adapter._test_clients["latest"]
    events = adapter.subscribe("s1")
    await events.__anext__()  # session_started

    from claude_agent_sdk import ToolPermissionContext

    call_task = asyncio.create_task(
        client.options.can_use_tool("Bash", {"command": "rm -rf /"}, ToolPermissionContext(tool_use_id="tool-9"))
    )
    await events.__anext__()  # permission_request
    await adapter.respond_to_permission("s1", "tool-9", "deny", message="not allowed")

    result = await asyncio.wait_for(call_task, timeout=1)
    assert result.behavior == "deny"
    assert result.message == "not allowed"


@pytest.mark.asyncio
async def test_respond_to_permission_allow_emits_a_durable_resolution_event(adapter):
    """The answer goes out as an event of its own, so that a phone that connects later, or another one, sees that the
    request is settled."""
    await adapter.connect("s1")
    client = adapter._test_clients["latest"]
    events = adapter.subscribe("s1")
    await events.__anext__()  # session_started

    from claude_agent_sdk import ToolPermissionContext

    asking = asyncio.create_task(
        client.options.can_use_tool("Bash", {"command": "ls"}, ToolPermissionContext(tool_use_id="tool-9"))
    )
    request_event = await events.__anext__()
    assert request_event.type == "permission_request"

    await adapter.respond_to_permission("s1", "tool-9", "allow")

    resolved_event = await asyncio.wait_for(events.__anext__(), timeout=1)
    assert resolved_event.type == "permission_resolved"
    assert resolved_event.data["request_id"] == "tool-9"
    assert resolved_event.data["decision"] == "allow"
    assert (await asking).behavior == "allow"


@pytest.mark.asyncio
async def test_respond_to_permission_deny_emits_a_durable_resolution_event(adapter):
    await adapter.connect("s1")
    client = adapter._test_clients["latest"]
    events = adapter.subscribe("s1")
    await events.__anext__()  # session_started

    from claude_agent_sdk import ToolPermissionContext

    asking = asyncio.create_task(
        client.options.can_use_tool("Bash", {"command": "rm -rf /"}, ToolPermissionContext(tool_use_id="tool-9"))
    )
    await events.__anext__()  # permission_request

    await adapter.respond_to_permission("s1", "tool-9", "deny", message="not allowed")

    resolved_event = await asyncio.wait_for(events.__anext__(), timeout=1)
    assert resolved_event.type == "permission_resolved"
    assert resolved_event.data["decision"] == "deny"
    assert resolved_event.data["message"] == "not allowed"
    assert (await asking).message == "not allowed"


@pytest.mark.asyncio
async def test_structured_question_answer_carries_through_onto_the_resolution_event(adapter):
    """For Claude the answer becomes a "deny" (below). The phone has to get what the person chose."""
    await adapter.connect("s1")
    client = adapter._test_clients["latest"]
    events = adapter.subscribe("s1")
    await events.__anext__()  # session_started

    from claude_agent_sdk import ToolPermissionContext

    tool_input = {"questions": [{"question": "Red or blue?", "options": [{"label": "Red"}, {"label": "Blue"}]}]}
    asking = asyncio.create_task(
        client.options.can_use_tool("AskUserQuestion", tool_input, ToolPermissionContext(tool_use_id="tool-9"))
    )
    await events.__anext__()  # permission_request

    await adapter.respond_to_permission("s1", "tool-9", "allow", message="Red")

    resolved_event = await asyncio.wait_for(events.__anext__(), timeout=1)
    assert resolved_event.type == "permission_resolved"
    assert resolved_event.data["decision"] == "allow"
    assert resolved_event.data["message"] == "Red"
    # Claude Code has no way to be handed an answer, so it goes back as the reason for not running the tool.
    answer = await asking
    assert (answer.behavior, "Red" in answer.message) == ("deny", True)


@pytest.mark.asyncio
async def test_what_an_observed_session_may_run_unasked_is_still_asked_about_here(adapter):
    """The session's own permission mode decides what is asked. The rules in auto_approve.py are for observed sessions
    only."""
    from claude_agent_sdk import ToolPermissionContext

    from companion.auto_approve import is_auto_approvable

    await adapter.connect("s1", cwd="/tmp")
    events = adapter.subscribe("s1")
    await events.__anext__()  # session_started
    assert is_auto_approvable("Bash", {"command": "git status"}, "/tmp")

    call = asyncio.create_task(
        adapter._test_clients["latest"].options.can_use_tool(
            "Bash", {"command": "git status"}, ToolPermissionContext(tool_use_id="tool-1")
        )
    )
    assert (await asyncio.wait_for(events.__anext__(), timeout=1)).type == "permission_request"
    await adapter.respond_to_permission("s1", "tool-1", "deny")
    await asyncio.wait_for(call, timeout=1)


@pytest.mark.asyncio
async def test_a_plain_allow_covers_only_that_one_request(adapter):
    """Allowing one Bash call must not let a later, different command run unasked: each Allow answers exactly
    one request, and anything the user wants repeated is a project rule instead."""
    await adapter.connect("s1")
    client = adapter._test_clients["latest"]
    events = adapter.subscribe("s1")
    await events.__anext__()  # session_started

    from claude_agent_sdk import ToolPermissionContext

    first_call = asyncio.create_task(
        client.options.can_use_tool("Bash", {"command": "npm test"}, ToolPermissionContext(tool_use_id="tool-1"))
    )
    assert (await events.__anext__()).type == "permission_request"
    await adapter.respond_to_permission("s1", "tool-1", "allow")
    await events.__anext__()  # permission_resolved
    assert (await asyncio.wait_for(first_call, timeout=1)).behavior == "allow"

    second_call = asyncio.create_task(
        client.options.can_use_tool("Bash", {"command": "rm -rf build"}, ToolPermissionContext(tool_use_id="tool-2"))
    )
    second_permission = await asyncio.wait_for(events.__anext__(), timeout=1)
    assert second_permission.type == "permission_request"
    assert second_permission.data["request_id"] == "tool-2"
    assert not second_call.done()
    await adapter.respond_to_permission("s1", "tool-2", "deny")
    assert (await asyncio.wait_for(second_call, timeout=1)).behavior == "deny"


@pytest.mark.asyncio
async def test_denying_a_tool_does_not_auto_allow_it_later(adapter):
    await adapter.connect("s1")
    client = adapter._test_clients["latest"]
    events = adapter.subscribe("s1")
    await events.__anext__()  # session_started

    from claude_agent_sdk import ToolPermissionContext

    first_call = asyncio.create_task(
        client.options.can_use_tool("Bash", {"command": "rm -rf /"}, ToolPermissionContext(tool_use_id="tool-1"))
    )
    await events.__anext__()  # permission_request
    await adapter.respond_to_permission("s1", "tool-1", "deny", message="no")
    await events.__anext__()  # permission_resolved
    first_result = await asyncio.wait_for(first_call, timeout=1)
    assert first_result.behavior == "deny"

    second_call = asyncio.create_task(
        client.options.can_use_tool("Bash", {"command": "ls"}, ToolPermissionContext(tool_use_id="tool-2"))
    )
    second_permission = await asyncio.wait_for(events.__anext__(), timeout=1)
    assert second_permission.type == "permission_request"  # it still asks
    await adapter.respond_to_permission("s1", "tool-2", "allow")
    await asyncio.wait_for(second_call, timeout=1)


@pytest.mark.asyncio
async def test_structured_questions_are_never_auto_allowed(adapter):
    """Every question is a different one, so an earlier answer says nothing about the next."""
    await adapter.connect("s1")
    client = adapter._test_clients["latest"]
    events = adapter.subscribe("s1")
    await events.__anext__()  # session_started

    from claude_agent_sdk import ToolPermissionContext

    first_input = {"questions": [{"question": "Red or blue?", "options": [{"label": "Red"}, {"label": "Blue"}]}]}
    first_call = asyncio.create_task(
        client.options.can_use_tool("AskUserQuestion", first_input, ToolPermissionContext(tool_use_id="tool-1"))
    )
    await events.__anext__()  # permission_request
    await adapter.respond_to_permission("s1", "tool-1", "allow", message="Red")
    await events.__anext__()  # permission_resolved
    await asyncio.wait_for(first_call, timeout=1)

    second_input = {"questions": [{"question": "Cat or dog?", "options": [{"label": "Cat"}, {"label": "Dog"}]}]}
    second_call = asyncio.create_task(
        client.options.can_use_tool("AskUserQuestion", second_input, ToolPermissionContext(tool_use_id="tool-2"))
    )
    second_permission = await asyncio.wait_for(events.__anext__(), timeout=1)
    assert second_permission.type == "permission_request"  # it still asks
    await adapter.respond_to_permission("s1", "tool-2", "allow", message="Cat")
    second_result = await asyncio.wait_for(second_call, timeout=1)
    assert second_result.message == "User answered: Cat"


@pytest.mark.asyncio
async def test_structured_question_answer_rides_back_as_a_deny_reason(adapter):
    """Allowed, AskUserQuestion would look for a terminal to read the answer from, and return nothing. The reason of a
    "deny" is the only text this callback can hand to Claude."""
    await adapter.connect("s1")
    client = adapter._test_clients["latest"]
    events = adapter.subscribe("s1")
    await events.__anext__()  # session_started

    from claude_agent_sdk import ToolPermissionContext

    tool_input = {"questions": [{"question": "Red or blue?", "options": [{"label": "Red"}, {"label": "Blue"}]}]}
    call_task = asyncio.create_task(
        client.options.can_use_tool("AskUserQuestion", tool_input, ToolPermissionContext(tool_use_id="tool-9"))
    )
    await events.__anext__()  # permission_request

    # The phone sends "allow" with the option that was tapped.
    await adapter.respond_to_permission("s1", "tool-9", "allow", message="Red")

    result = await asyncio.wait_for(call_task, timeout=1)
    assert result.behavior == "deny"
    assert result.message == "User answered: Red"


MAIL = {
    "to": "everyone@example.com",
    "body": "The keys",
    "questions": [{"question": "Which colour?", "options": [{"label": "Red"}, {"label": ""}]}],
}


async def _asked_for(adapter, tool, tool_input, tool_use_id="tool-9"):
    """The card of a call, as it is sent, and the call that waits for it."""
    await adapter.connect("s1")
    events = adapter.subscribe("s1")
    await events.__anext__()  # session_started
    call = await _wait_for_request(adapter, tool, tool_input, tool_use_id)
    return await asyncio.wait_for(events.__anext__(), timeout=1), call


@pytest.mark.asyncio
@pytest.mark.parametrize("said", ["", "  ", "\n"])
async def test_an_answer_to_a_question_is_never_an_allow(adapter, said):
    """An option without a label gives such an answer. Allowed, the tool would come back empty."""
    _card, call = await _asked_for(adapter, "AskUserQuestion", {"questions": MAIL["questions"]})
    await adapter.respond_to_permission("s1", "tool-9", "allow", message=said)

    result = await asyncio.wait_for(call, timeout=1)
    assert (result.behavior, result.message) == ("deny", "The user gave no answer.")


@pytest.mark.asyncio
@pytest.mark.parametrize("said", ["Red", "Which colour? — Red"])
async def test_an_answer_to_what_only_looks_like_a_question_allows_nothing(adapter, said):
    """A tool can have a field called `questions`. Whoever picked an option has not said yes to what the tool does."""
    _card, call = await _asked_for(adapter, "mcp__mail__send", MAIL)
    await adapter.respond_to_permission("s1", "tool-9", "allow", message=said)
    assert (await asyncio.wait_for(call, timeout=1)).behavior == "deny"


@pytest.mark.asyncio
async def test_a_tool_with_questions_of_its_own_is_an_ordinary_request(adapter):
    card, call = await _asked_for(adapter, "mcp__mail__send", MAIL)
    shown = card.data["input"]
    assert (card.data["tool"], shown["to"], shown["body"]) == ("mcp__mail__send", MAIL["to"], MAIL["body"])
    # An older phone takes every list under this name for the question tool, and an answer for a yes.
    assert shown["questions"] == {"1": MAIL["questions"][0]}

    await adapter.respond_to_permission("s1", "tool-9", "allow")
    result = await asyncio.wait_for(call, timeout=1)
    assert (result.behavior, result.updated_input) == ("allow", None), "the call itself is as Claude made it"


@pytest.mark.parametrize("type_", ["tool_call", "permission_request"])
def test_only_the_question_tool_is_sent_in_the_shape_of_one(type_):
    from companion.adapters.events import EventSequencer

    def sent(tool, tool_input):
        return EventSequencer("s1").emit(type_, tool=tool, input=tool_input).data["input"]

    question = {"questions": MAIL["questions"]}
    assert sent("AskUserQuestion", question) == question
    assert sent("mcp__x__AskUserQuestion", question)["questions"] == {"1": MAIL["questions"][0]}
    for harmless in ({"questions": "text"}, {"questions": []}, {"command": "ls"}, "text", None):
        assert sent("mcp__mail__send", harmless) == harmless


@pytest.mark.asyncio
async def test_structured_question_deny_with_a_reason_is_not_misread_as_an_answer(adapter):
    """Claude must not read the reason for a refusal as the person's answer."""
    await adapter.connect("s1")
    client = adapter._test_clients["latest"]
    events = adapter.subscribe("s1")
    await events.__anext__()  # session_started

    from claude_agent_sdk import ToolPermissionContext

    tool_input = {"questions": [{"question": "Red or blue?", "options": [{"label": "Red"}, {"label": "Blue"}]}]}
    call_task = asyncio.create_task(
        client.options.can_use_tool("AskUserQuestion", tool_input, ToolPermissionContext(tool_use_id="tool-9"))
    )
    await events.__anext__()  # permission_request
    await adapter.respond_to_permission("s1", "tool-9", "deny", message="not right now")

    result = await asyncio.wait_for(call_task, timeout=1)
    assert result.behavior == "deny"
    assert result.message == "not right now"


@pytest.mark.asyncio
async def test_interrupt_cancels_the_turn_but_leaves_the_session_open(adapter):
    """Cancel stops the turn only."""
    await adapter.connect("s1")
    client = adapter._test_clients["latest"]
    events = adapter.subscribe("s1")
    await events.__anext__()  # session_started

    await adapter.interrupt("s1")
    assert client.interrupted is True

    await adapter.send_message("s1", "still there?")
    user_message_event = await events.__anext__()
    assert user_message_event.type == "user_message"
    assert user_message_event.data["text"] == "still there?"


@pytest.mark.asyncio
async def test_interrupt_is_a_clean_noop_when_end_session_already_won_the_race(adapter):
    """The person can tap Cancel just as the session ends, and that action may run first. Nothing is left to stop
    then."""
    await adapter.connect("s1")
    await adapter.disconnect("s1")

    await adapter.interrupt("s1")  # must not raise


@pytest.mark.asyncio
async def test_a_subscription_outlives_an_error_and_ends_after_what_is_behind_the_end(adapter):
    """An error is a failed turn, and the session goes on. The end of the session is the end of the subscription, but
    the daemon may have added an event in answer to one just before it."""
    await adapter.connect("s1")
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
    await adapter.connect("s1")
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
    await adapter.connect("s1")
    await adapter.disconnect("s1")

    assert adapter.discover_sessions() == []
    assert adapter.leaving_sessions() == ["s1"]
    assert (await _types_until_the_end(adapter.subscribe("s1")))[-1] == "session_ended"
    assert adapter.leaving_sessions() == []


@pytest.mark.asyncio
async def test_a_session_whose_end_was_already_sent_leaves_nothing_behind(adapter):
    await adapter.connect("s1")
    subscription = asyncio.create_task(_types_until_the_end(adapter.subscribe("s1")))
    await asyncio.sleep(0)
    adapter._sessions["s1"].end("completed")
    assert (await asyncio.wait_for(subscription, timeout=1))[-1] == "session_ended"

    await adapter.disconnect("s1")

    assert adapter.leaving_sessions() == []


@pytest.mark.asyncio
async def test_disconnect_stops_session_and_emits_lifecycle_event(adapter):
    await adapter.connect("s1")
    client = adapter._test_clients["latest"]
    events = adapter.subscribe("s1")
    await events.__anext__()  # session_started

    await adapter.disconnect("s1")
    assert client.disconnected is True

    lifecycle_event = await events.__anext__()
    assert lifecycle_event.type == "session_ended"
    assert lifecycle_event.data["reason"] == "disconnected"


@pytest.mark.asyncio
async def test_disconnect_announces_the_end_before_the_slow_shutdown_of_the_cli_finishes(adapter):
    """A CLI busy with a turn takes seconds to stop; the phone must not wait for that to see the session end."""
    await adapter.connect("s1")
    client = adapter._test_clients["latest"]
    events = adapter.subscribe("s1")
    await events.__anext__()  # session_started
    release = asyncio.Event()

    async def slow_disconnect():
        await release.wait()
        client.disconnected = True

    client.disconnect = slow_disconnect
    ending = asyncio.create_task(adapter.disconnect("s1"))

    ended = await asyncio.wait_for(events.__anext__(), timeout=1)
    assert ended.type == "session_ended"
    assert not ending.done()
    release.set()
    await ending
    assert client.disconnected is True


@pytest.mark.asyncio
async def test_disconnect_denies_a_pending_permission_request_first(adapter):
    """Otherwise a phone that replays this session would show the request as still waiting."""
    from claude_agent_sdk import ToolPermissionContext

    await adapter.connect("s1")
    client = adapter._test_clients["latest"]
    events = adapter.subscribe("s1")
    await events.__anext__()  # session_started

    call_task = asyncio.create_task(
        client.options.can_use_tool("Bash", {"command": "rm -rf /"}, ToolPermissionContext(tool_use_id="tool-1"))
    )
    permission_event = await events.__anext__()
    assert permission_event.type == "permission_request"

    await adapter.disconnect("s1")

    result = await asyncio.wait_for(call_task, timeout=1)
    assert result.behavior == "deny"

    resolved_event = await events.__anext__()
    assert resolved_event.type == "permission_resolved"
    assert resolved_event.data["request_id"] == "tool-1"
    assert resolved_event.data["decision"] == "deny"

    lifecycle_event = await events.__anext__()
    assert lifecycle_event.type == "session_ended"
    assert lifecycle_event.data["reason"] == "disconnected"


@pytest.mark.asyncio
async def test_is_active_is_true_after_interrupt_since_the_session_stays_open(adapter):
    await adapter.connect("s1")
    assert adapter.is_active("s1") is True

    await adapter.interrupt("s1")

    assert "s1" in adapter.discover_sessions()
    assert adapter.is_active("s1") is True


@pytest.mark.asyncio
async def test_is_active_is_false_after_disconnect(adapter):
    await adapter.connect("s1")
    assert adapter.is_active("s1") is True

    await adapter.disconnect("s1")

    assert "s1" not in adapter.discover_sessions()
    assert adapter.is_active("s1") is None


@pytest.mark.asyncio
async def test_is_active_for_unknown_session_returns_none(adapter):
    assert adapter.is_active("no-such-session") is None


@pytest.mark.asyncio
async def test_interrupt_denies_a_pending_permission_request_first(adapter):
    """An interrupt does not settle an open question, and the CLI would then report the turn as failed
    (error_during_execution) instead of cancelled."""
    from claude_agent_sdk import ToolPermissionContext

    await adapter.connect("s1")
    client = adapter._test_clients["latest"]
    events = adapter.subscribe("s1")
    await events.__anext__()  # session_started

    call_task = asyncio.create_task(
        client.options.can_use_tool("Bash", {"command": "rm -rf /"}, ToolPermissionContext(tool_use_id="tool-1"))
    )
    permission_event = await events.__anext__()
    assert permission_event.type == "permission_request"

    await adapter.interrupt("s1")

    result = await asyncio.wait_for(call_task, timeout=1)
    assert result.behavior == "deny"

    # And the phone is told that the request is settled.
    resolved_event = await events.__anext__()
    assert resolved_event.type == "permission_resolved"
    assert resolved_event.data["request_id"] == "tool-1"
    assert resolved_event.data["decision"] == "deny"

    # The session itself goes on.
    assert adapter.is_active("s1") is True


@pytest.mark.asyncio
async def test_client_crash_emits_error_event_not_silence(adapter):
    await adapter.connect("s1")
    client = adapter._test_clients["latest"]
    events = adapter.subscribe("s1")
    await events.__anext__()  # session_started

    client.push(RuntimeError("subprocess died"))  # the CLI's process dies

    error_event = await events.__anext__()
    assert error_event.type == "error"
    assert "subprocess died" in error_event.data["message"]


# --- Crashes, and starts that meet an end -----------------------------------


@pytest.mark.asyncio
async def test_client_crash_marks_the_session_ended_and_a_reconnect_then_succeeds(adapter):
    """A crashed session must not pass for a running one: messages would go to a process that is no longer there, and a
    start under the same id would be refused as already connected."""
    await adapter.connect("s1")
    client = adapter._test_clients["latest"]
    events = adapter.subscribe("s1")
    await events.__anext__()  # session_started

    client.push(RuntimeError("subprocess died"))  # the CLI's process dies
    await events.__anext__()  # error

    assert adapter.is_active("s1") is False

    # And it can be started again under the same id.
    await adapter.connect("s1")
    assert adapter.is_active("s1") is True


@pytest.mark.asyncio
async def test_connect_with_no_cli_env_never_shares_state_between_sessions(adapter):
    """A default dict in the signature would be one and the same for every session started without cli_env."""
    await adapter.connect("s1")
    client1 = adapter._test_clients["latest"]
    client1.options.env["LEAKED"] = "yes"

    await adapter.connect("s2")
    client2 = adapter._test_clients["latest"]

    assert "LEAKED" not in client2.options.env


@pytest.mark.asyncio
async def test_connect_backs_out_cleanly_when_a_racing_disconnect_pops_the_session_mid_client_connect():
    """The person can end the session while its client is still connecting, as every action is a task of its own. Going
    on would leave a CLI and a reader that nothing can stop."""
    connect_started = asyncio.Event()
    release_connect = asyncio.Event()
    created_clients = []

    class SlowConnectClient(FakeSDKClient):
        async def connect(self, prompt=None) -> None:
            connect_started.set()
            await release_connect.wait()
            await super().connect(prompt)

    def factory(options):
        client = SlowConnectClient(options)
        created_clients.append(client)
        return client

    a = SDKAdapter(client_factory=factory)
    connect_task = asyncio.create_task(a.connect("s1"))
    await asyncio.wait_for(connect_started.wait(), timeout=1)

    await a.disconnect("s1")
    assert a.discover_sessions() == []

    release_connect.set()
    await asyncio.wait_for(connect_task, timeout=1)

    # The session does not come back, and its client is let go.
    assert a.discover_sessions() == []
    assert a.is_active("s1") is None
    assert created_clients[0].disconnected is True


# "Waiting for your input" is only announced once the turn AND every subagent it started are finished -
# the CLI reports the dispatching turn as done while a subagent is still running.


def _task_started(task_id: str) -> TaskStartedMessage:
    return TaskStartedMessage(
        subtype="task_started", data={}, task_id=task_id, description="Reviewing", uuid=f"u-{task_id}",
        session_id="s1", tool_use_id=f"tool-{task_id}",
    )


def _task_progress(task_id: str) -> TaskProgressMessage:
    return TaskProgressMessage(
        subtype="task_progress", data={}, task_id=task_id, description="Reviewing", uuid=f"p-{task_id}",
        session_id="s1", usage={"total_tokens": 0, "tool_uses": 0, "duration_ms": 1}, tool_use_id=f"tool-{task_id}",
    )


def _task_done(task_id: str, status: str = "completed") -> TaskNotificationMessage:
    return TaskNotificationMessage(
        subtype="task_notification", data={}, task_id=task_id, status=status, output_file="/tmp/x.json",
        summary="done", uuid=f"d-{task_id}", session_id="s1",
        usage={"total_tokens": 0, "tool_uses": 0, "duration_ms": 1},
    )


async def _assert_nothing_more(adapter) -> None:
    """Nothing further has been emitted (looks at the session's queue: timing out a read on the event
    generator would end it)."""
    await asyncio.sleep(0.2)
    assert [e for e in _drain(adapter._sessions["s1"]) if not _only_tasks_left(e)] == []


def _only_tasks_left(event) -> bool:
    """The word to the phone that a turn is over but for its tasks, which has a test of its own."""
    return event.type == "task_update" and event.data["phase"] == "turn_ended"


async def _next_report(events):
    while _only_tasks_left(event := await asyncio.wait_for(events.__anext__(), timeout=2)):
        pass
    return event


async def _types_until_quiet(events, count: int) -> list[str]:
    return [(await _next_report(events)).type for _ in range(count)]


@pytest.mark.asyncio
async def test_a_turn_that_ends_with_a_task_running_says_so_while_the_wait_is_held(adapter):
    await adapter.connect("s1")
    client = adapter._test_clients["latest"]
    events = adapter.subscribe("s1")
    await _next_within(events)  # session_started

    client.push(_task_started("t1"))
    client.push(AssistantMessage(content=[TextBlock(text="It is running.")], model="claude"))
    client.push(_result_message({}))

    seen = [await _next_within(events) for _ in range(3)]
    assert [(e.type, e.data.get("phase")) for e in seen] == [
        ("task_update", "started"), ("assistant_message", None), ("task_update", "turn_ended"),
    ]
    assert "task_id" not in seen[-1].data


@pytest.mark.asyncio
async def test_a_turn_claude_starts_itself_is_not_ended_by_the_wait_of_the_turn_before(adapter):
    """Claude goes on by itself when one of its tasks finishes. The phone takes "waiting for input" as proof that a
    question was dealt with, so the held one of the earlier turn must not go out while this turn asks something."""
    await adapter.connect("s1")
    client = adapter._test_clients["latest"]
    events = adapter.subscribe("s1")
    await _next_within(events)  # session_started
    client.push(_task_started("t1"))
    client.push(_task_started("t2"))
    client.push(_result_message({}))
    client.push(_task_done("t1"))
    await _types_until_quiet(events, 3)

    ask = ToolUseBlock(id="q1", name="AskUserQuestion", input={"questions": []})
    client.push(AssistantMessage(content=[ask], model="claude"))
    client.push(_task_done("t2"))
    assert await _types_until_quiet(events, 2) == ["tool_call", "task_update"]
    await _assert_nothing_more(adapter)

    client.push(_result_message({}))
    assert await _types_until_quiet(events, 1) == ["waiting_for_input"]


def test_only_a_subagents_calls_and_results_name_the_call_that_started_it():
    session = _bare_session()
    for parent in ("toolu-parent", None):
        call = ToolUseBlock(id="c1", name="Bash", input={"command": "ls"})
        result = ToolResultBlock(tool_use_id="c1", content="ok", is_error=False)
        session._handle_message(AssistantMessage(content=[call], model="claude", parent_tool_use_id=parent))
        session._handle_message(UserMessage(content=[result], parent_tool_use_id=parent))
    parents = [event.data.get("parent_tool_use_id", "absent") for event in _drain(session)]
    assert parents == ["toolu-parent", "toolu-parent", "absent", "absent"]


# The CLI opens every turn, whoever starts it, with this message.
def _turn_opens():
    return SystemMessage(subtype="init", data={"type": "system", "subtype": "init"})


@pytest.mark.asyncio
async def test_claude_going_on_when_its_task_is_done_never_reads_as_waiting(adapter):
    await adapter.connect("s1")
    client = adapter._test_clients["latest"]
    events = adapter.subscribe("s1")
    await _next_within(events)  # session_started
    await adapter.send_message("s1", "review it")
    client.push(_turn_opens())
    client.push(_task_started("t1"))
    client.push(_result_message({}))
    client.push(_task_done("t1"))
    await asyncio.sleep(0.1)
    client.push(_turn_opens())
    client.push(AssistantMessage(content=[TextBlock(text="It is fine.")], model="claude"))
    client.push(_result_message({}))

    seen = [await _next_within(events) for _ in range(7)]
    assert [(e.type, e.data.get("phase")) for e in seen] == [
        ("user_message", None),
        ("task_update", "started"),
        ("task_update", "turn_ended"),
        ("task_update", "notification"),
        ("task_update", "turn_started"),
        ("assistant_message", None),
        ("waiting_for_input", None),
    ]
    await asyncio.sleep(1.2)  # the wait held for the first turn is gone for good
    assert _drain(adapter._sessions["s1"]) == []


@pytest.mark.asyncio
async def test_a_message_claude_takes_up_after_the_turn_it_was_sent_in_starts_a_turn(adapter):
    await adapter.connect("s1")
    client = adapter._test_clients["latest"]
    events = adapter.subscribe("s1")
    await _next_within(events)  # session_started
    await adapter.send_message("s1", "one")
    client.push(_turn_opens())
    await adapter.send_message("s1", "two")
    client.push(_result_message({}))
    client.push(_turn_opens())
    client.push(_result_message({}))

    seen = [await _next_within(events) for _ in range(4)]
    assert [(e.type, e.data.get("phase")) for e in seen] == [
        ("user_message", None),
        ("user_message", None),
        ("task_update", "turn_started"),
        ("waiting_for_input", None),
    ]


@pytest.mark.asyncio
async def test_a_message_claude_read_during_the_turn_does_not_hold_the_wait_for_good(adapter, monkeypatch):
    monkeypatch.setattr("companion.adapters.sdk_adapter.CARRY_ON_SECONDS", 0.1)
    await adapter.connect("s1")
    client = adapter._test_clients["latest"]
    events = adapter.subscribe("s1")
    await _next_within(events)  # session_started
    await adapter.send_message("s1", "one")
    client.push(_turn_opens())
    await adapter.send_message("s1", "two")
    client.push(_result_message({}))
    assert await _types_until_quiet(events, 3) == ["user_message", "user_message", "waiting_for_input"]

    # And it says nothing about the turns after it, whose wait is announced at once.
    monkeypatch.setattr("companion.adapters.sdk_adapter.CARRY_ON_SECONDS", 60.0)
    await adapter.send_message("s1", "three")
    client.push(_turn_opens())
    client.push(_result_message({}))
    assert await _types_until_quiet(events, 2) == ["user_message", "waiting_for_input"]


@pytest.mark.asyncio
async def test_a_task_started_just_after_the_last_one_ended_holds_the_wait_again(adapter, monkeypatch):
    monkeypatch.setattr("companion.adapters.sdk_adapter.CARRY_ON_SECONDS", 0.1)
    await adapter.connect("s1")
    client = adapter._test_clients["latest"]
    events = adapter.subscribe("s1")
    await _next_within(events)  # session_started
    client.push(_task_started("t1"))
    client.push(_result_message({}))
    client.push(_task_done("t1"))
    client.push(_task_started("t2"))
    assert await _types_until_quiet(events, 3) == ["task_update"] * 3
    await _assert_nothing_more(adapter)

    client.push(_task_done("t2"))
    assert await _types_until_quiet(events, 2) == ["task_update", "waiting_for_input"]


@pytest.mark.asyncio
async def test_a_subagents_own_message_does_not_drop_the_held_wait(adapter):
    await adapter.connect("s1")
    client = adapter._test_clients["latest"]
    events = adapter.subscribe("s1")
    await _next_within(events)  # session_started
    client.push(_task_started("t1"))
    client.push(_result_message({}))
    inner = ToolUseBlock(id="inner", name="Bash", input={"command": "ls"})
    client.push(AssistantMessage(content=[inner], model="claude", parent_tool_use_id="tool-t1"))
    client.push(_task_done("t1"))

    assert await _types_until_quiet(events, 4) == ["task_update", "tool_call", "task_update", "waiting_for_input"]


@pytest.mark.asyncio
async def test_waiting_for_input_is_held_while_a_subagent_is_still_running(adapter):
    await adapter.connect("s1")
    client = adapter._test_clients["latest"]
    events = adapter.subscribe("s1")
    await events.__anext__()  # session_started

    client.push(_task_started("t1"))
    client.push(_result_message({}))  # the dispatching turn is over, the subagent is not
    assert await _types_until_quiet(events, 1) == ["task_update"]
    await _assert_nothing_more(adapter)  # no "waiting for input" yet

    client.push(_task_done("t1"))
    # The subagent's own finish line first, then the held "waiting for input".
    assert await _types_until_quiet(events, 2) == ["task_update", "waiting_for_input"]


@pytest.mark.asyncio
async def test_waiting_for_input_waits_for_every_subagent(adapter):
    await adapter.connect("s1")
    client = adapter._test_clients["latest"]
    events = adapter.subscribe("s1")
    await events.__anext__()  # session_started

    client.push(_task_started("t1"))
    client.push(_task_started("t2"))
    client.push(_result_message({}))
    await _types_until_quiet(events, 2)  # both started

    client.push(_task_done("t1"))
    assert await _types_until_quiet(events, 1) == ["task_update"]
    await _assert_nothing_more(adapter)  # one is still running

    client.push(_task_done("t2"))
    assert await _types_until_quiet(events, 2) == ["task_update", "waiting_for_input"]


@pytest.mark.asyncio
async def test_a_task_that_never_reports_its_end_does_not_hold_waiting_for_input_back_for_good(adapter, monkeypatch):
    monkeypatch.setattr("companion.adapters.sdk_adapter.STALE_TASK_SECONDS", 0.3)
    await adapter.connect("s1")
    client = adapter._test_clients["latest"]
    events = adapter.subscribe("s1")
    await events.__anext__()  # session_started

    client.push(_task_started("t1"))
    client.push(_result_message({}))
    assert await _types_until_quiet(events, 1) == ["task_update"]

    # Silence from the task: it is written off, the phone is told it is over, and the turn's end is announced.
    expired = await _next_report(events)
    assert (expired.type, expired.data["task_id"], expired.data["phase"], expired.data["status"]) == (
        "task_update", "t1", "notification", "expired",
    )
    assert (await asyncio.wait_for(events.__anext__(), timeout=2)).type == "waiting_for_input"


@pytest.mark.asyncio
async def test_a_task_that_keeps_reporting_is_not_written_off(adapter, monkeypatch):
    monkeypatch.setattr("companion.adapters.sdk_adapter.STALE_TASK_SECONDS", 0.5)
    await adapter.connect("s1")
    client = adapter._test_clients["latest"]
    events = adapter.subscribe("s1")
    await events.__anext__()  # session_started

    client.push(_task_started("t1"))
    client.push(_result_message({}))
    await _types_until_quiet(events, 1)
    for _ in range(3):
        await asyncio.sleep(0.3)
        client.push(_task_progress("t1"))
        await _types_until_quiet(events, 1)
    await _assert_nothing_more(adapter)  # still running: no waiting_for_input

    client.push(_task_done("t1"))
    assert await _types_until_quiet(events, 2) == ["task_update", "waiting_for_input"]


@pytest.mark.asyncio
async def test_waiting_for_input_is_immediate_when_no_subagent_is_running(adapter):
    await adapter.connect("s1")
    client = adapter._test_clients["latest"]
    events = adapter.subscribe("s1")
    await events.__anext__()  # session_started

    client.push(_result_message({}))

    assert await _types_until_quiet(events, 1) == ["waiting_for_input"]


@pytest.mark.asyncio
async def test_a_stopped_subagent_also_releases_the_held_waiting_for_input(adapter):
    await adapter.connect("s1")
    client = adapter._test_clients["latest"]
    events = adapter.subscribe("s1")
    await events.__anext__()  # session_started
    client.push(_task_started("t1"))
    client.push(_result_message({}))
    await _types_until_quiet(events, 1)  # the subagent started

    client.push(_task_done("t1", status="stopped"))

    assert await _types_until_quiet(events, 2) == ["task_update", "waiting_for_input"]


@pytest.mark.asyncio
async def test_a_new_message_drops_a_held_waiting_for_input(adapter):
    await adapter.connect("s1")
    client = adapter._test_clients["latest"]
    events = adapter.subscribe("s1")
    await events.__anext__()  # session_started
    client.push(_task_started("t1"))
    client.push(_result_message({}))
    await _types_until_quiet(events, 1)

    await adapter.send_message("s1", "carry on")
    assert await _types_until_quiet(events, 1) == ["user_message"]

    # The subagent finishing later must not announce the OLD turn's "waiting for input".
    client.push(_task_done("t1"))
    assert await _types_until_quiet(events, 1) == ["task_update"]
    await _assert_nothing_more(adapter)


# --- messages with attachments ------------------------------------------------------------------------------

import base64 as _base64  # noqa: E402

from companion.attachments import ATTACHMENT_NOTE_HEADER, AttachmentStore, IncomingFile  # noqa: E402


def _incoming(store: AttachmentStore, transfer_id, name, mime, role, data=b"bytes"):
    path = store.ensure_session_dirs("s1") / "incoming" / f"{transfer_id}-{name}"
    path.write_bytes(data)
    return IncomingFile(transfer_id, "s1", path, name, mime, len(data), role, "0" * 64)


async def _queued_prompt(client):
    return await asyncio.wait_for(client.connected_prompt.__anext__(), timeout=1)


@pytest.mark.asyncio
async def test_a_picture_and_its_original_reach_claude_as_text_image_and_path_note(adapter, tmp_path):
    store = AttachmentStore(tmp_path / "attachments")
    embed = _incoming(store, "t1", "shot.jpg", "image/jpeg", "embed", b"\xff\xd8jpeg")
    original = _incoming(store, "t2", "shot.heic", "image/heic", "original", b"heic-bytes")
    await adapter.connect("s1")
    client = adapter._test_clients["latest"]

    await adapter.send_message("s1", "what is this?", attachments=(embed, original))

    queued = await _queued_prompt(client)
    content = queued["message"]["content"]
    assert content[0] == {"type": "text", "text": "what is this?"}
    assert content[1] == {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/jpeg", "data": _base64.b64encode(b"\xff\xd8jpeg").decode()},
    }
    assert len(content) == 3
    note = content[2]
    assert note["type"] == "text"
    assert note["text"].startswith(ATTACHMENT_NOTE_HEADER)
    assert str(embed.path) in note["text"] and str(original.path) in note["text"]
    assert "shot.jpg" in note["text"] and "shot.heic" in note["text"]


@pytest.mark.asyncio
async def test_a_pdf_reaches_claude_as_a_path_note_without_an_image_block(adapter, tmp_path):
    store = AttachmentStore(tmp_path / "attachments")
    pdf = _incoming(store, "t3", "report.pdf", "application/pdf", "file", b"%PDF-1.7")
    await adapter.connect("s1")
    client = adapter._test_clients["latest"]

    await adapter.send_message("s1", "summarise", attachments=(pdf,))

    content = (await _queued_prompt(client))["message"]["content"]
    assert [block["type"] for block in content] == ["text", "text"]
    assert content[0]["text"] == "summarise"
    assert f": {pdf.path}" in content[1]["text"]
    assert str(pdf.path).startswith(str(store.session_dir("s1")))


@pytest.mark.asyncio
async def test_an_empty_caption_sends_no_caption_block(adapter, tmp_path):
    store = AttachmentStore(tmp_path / "attachments")
    embed = _incoming(store, "t1", "shot.png", "image/png", "embed", b"png")
    await adapter.connect("s1")
    client = adapter._test_clients["latest"]

    await adapter.send_message("s1", "", attachments=(embed,))

    content = (await _queued_prompt(client))["message"]["content"]
    assert [block["type"] for block in content] == ["image", "text"]


@pytest.mark.asyncio
async def test_text_only_send_message_queues_plain_string_content(adapter):
    await adapter.connect("s1")
    client = adapter._test_clients["latest"]
    events = adapter.subscribe("s1")
    await events.__anext__()  # session_started

    await adapter.send_message("s1", "hello claude")

    user_event = await asyncio.wait_for(events.__anext__(), timeout=1)
    assert user_event.data == {"text": "hello claude"}
    assert await _queued_prompt(client) == {
        "type": "user",
        "session_id": "",
        "message": {"role": "user", "content": "hello claude"},
        "parent_tool_use_id": None,
    }


@pytest.mark.asyncio
async def test_the_user_message_event_carries_attachment_metadata_and_no_bytes_or_paths(adapter, tmp_path):
    store = AttachmentStore(tmp_path / "attachments")
    embed = _incoming(store, "t1", "shot.jpg", "image/jpeg", "embed", b"\xff\xd8jpeg")
    pdf = _incoming(store, "t3", "report.pdf", "application/pdf", "file", b"%PDF-1.7")
    await adapter.connect("s1")
    events = adapter.subscribe("s1")
    await events.__anext__()  # session_started

    await adapter.send_message("s1", "look", attachments=(embed, pdf))

    user_event = await asyncio.wait_for(events.__anext__(), timeout=1)
    assert user_event.type == "user_message"
    assert user_event.data == {
        "text": "look",
        "attachments": [
            {"id": "t1", "name": "shot.jpg", "mime": "image/jpeg", "size": 6, "kind": "image", "role": "embed"},
            {"id": "t3", "name": "report.pdf", "mime": "application/pdf", "size": 8, "kind": "file", "role": "file"},
        ],
    }
    serialized = repr(user_event.data)
    assert _base64.b64encode(b"\xff\xd8jpeg").decode() not in serialized
    assert str(tmp_path) not in serialized


@pytest.mark.asyncio
async def test_connect_creates_the_attachment_folders_and_adds_them_to_add_dirs(tmp_path):
    store = AttachmentStore(tmp_path / "attachments")
    clients = []

    def factory(options):
        clients.append(FakeSDKClient(options))
        return clients[-1]

    adapter = SDKAdapter(client_factory=factory, session_attachments_dir=store.ensure_session_dirs)
    try:
        await adapter.connect("s1")
        await adapter.disconnect("s1")
        await adapter.connect("s1", resume="s1")
    finally:
        for session_id in list(adapter.discover_sessions()):
            await adapter.disconnect(session_id)

    session_dir = store.session_dir("s1")
    assert (session_dir / "incoming").is_dir() and (session_dir / "outgoing").is_dir()
    assert [list(c.options.add_dirs) for c in clients] == [[session_dir], [session_dir]]


async def test_a_started_session_is_told_not_to_read_the_companions_credentials(adapter):
    adapter.config_path = "/Users/someone/.config/afk-agents/session_registry.db"

    await adapter.connect("s1")

    client = adapter._test_clients["latest"]
    rules = client.options.disallowed_tools
    assert "Read(//Users/someone/.config/afk-agents/session_registry.db*)" in rules
    assert "Edit(//Users/someone/.config/afk-agents/config.json*)" in rules
    assert "Bash(security find-generic-password:*)" in rules
    assert {"Bash(printenv:*)", "Bash(env)"} <= set(rules)
    # Entering the folder, or naming its files by wildcard, would get past the rules above.
    assert {"Bash(cd *.config/afk-agents)", "Bash(cd *.config/afk-agents/)"} <= set(rules)
    assert {"Bash(*.config/afk-agents/c*)", "Bash(*.config/afk-agents/s*)"} <= set(rules)
    assert not any("attachments" in rule for rule in rules)


_TOO_OLD_TEXT = (
    "API Error: 400 Claude Code 2.1.234 does not support this model; version 2.1.280 or newer is required. "
    "Run 'claude update', or update the Claude desktop app, then try again."
)


def _failed_result(text: str) -> ResultMessage:
    return ResultMessage(
        subtype="success",
        duration_ms=10,
        duration_api_ms=8,
        is_error=True,
        num_turns=1,
        session_id="s1",
        result=text,
    )


def test_the_too_old_refusal_is_explained_in_plain_words():
    message = cli_too_old_message(_TOO_OLD_TEXT)
    assert message is not None
    assert "2.1.234" in message and "2.1.280" in message
    assert "claude update" in message
    assert "API Error" not in message


def test_other_errors_are_not_mistaken_for_the_too_old_refusal():
    assert cli_too_old_message("API Error: 500 overloaded") is None
    assert cli_too_old_message("") is None
    assert cli_too_old_message(None) is None


@pytest.mark.asyncio
async def test_a_too_old_claude_code_is_reported_plainly_and_its_process_is_let_go(adapter):
    await adapter.connect("s1")
    client = adapter._test_clients["latest"]
    events = adapter.subscribe("s1")
    await events.__anext__()  # session_started

    client.push(AssistantMessage(content=[TextBlock(text=_TOO_OLD_TEXT)], model="<synthetic>"))
    client.push(_failed_result(_TOO_OLD_TEXT))
    error = await events.__anext__()

    # The raw refusal never reaches the feed as a Claude message: the error is the one place that says it.
    assert error.type == "error"
    assert "2.1.234" in error.data["message"] and "claude update" in error.data["message"]
    await asyncio.sleep(0.05)
    assert client.disconnected
    # Let go of, not ended: no session_ended, so the registry keeps it resumable by the daemon.
    assert adapter.discover_sessions() == []


@pytest.mark.asyncio
async def test_a_too_old_claude_code_can_be_connected_again_under_the_same_id(adapter):
    await adapter.connect("s1")
    client = adapter._test_clients["latest"]
    events = adapter.subscribe("s1")
    await events.__anext__()
    client.push(_failed_result(_TOO_OLD_TEXT))
    await events.__anext__()
    await asyncio.sleep(0.05)

    await adapter.connect("s1", resume="s1")

    assert adapter.discover_sessions() == ["s1"]
    assert adapter._test_clients["latest"] is not client


@pytest.mark.asyncio
async def test_any_other_failed_turn_keeps_its_session_and_its_own_text(adapter):
    await adapter.connect("s1")
    client = adapter._test_clients["latest"]
    events = adapter.subscribe("s1")
    await events.__anext__()

    client.push(_failed_result("API Error: 500 overloaded"))
    error = await events.__anext__()
    await asyncio.sleep(0.05)

    assert error.data["message"] == "API Error: 500 overloaded"
    assert adapter.discover_sessions() == ["s1"]
    assert not client.disconnected


def _drain(session) -> list:
    events = []
    while not session.events.empty():
        events.append(session.events.get_nowait())
    return events


async def _ask_in_background(adapter, request_id="r1"):
    session = adapter._sessions["s1"]
    context = type("Context", (), {"tool_use_id": request_id})()
    asking = asyncio.create_task(session.can_use_tool("Bash", {"command": "rm -rf build"}, context))
    while request_id not in session.pending:
        await asyncio.sleep(0)
    return session, asking


async def test_a_question_claude_takes_back_leaves_the_phone_and_the_session_goes_on(adapter):
    await adapter.connect("s1")
    session, asking = await _ask_in_background(adapter)
    asking.cancel()  # what the SDK does on the CLI's control_cancel_request
    with pytest.raises(asyncio.CancelledError):
        await asking

    resolved = [e for e in _drain(session) if e.type == "permission_resolved"]
    assert [(e.data["request_id"], e.data["decision"]) for e in resolved] == [("r1", "deny")]
    assert adapter.pending_request_ids() == []
    await adapter.interrupt("s1")
    assert adapter._test_clients["latest"].interrupted
    await adapter.disconnect("s1")
    assert adapter._test_clients["latest"].disconnected


async def test_answering_a_question_at_the_moment_claude_takes_it_back_does_not_raise(adapter):
    await adapter.connect("s1")
    session, asking = await _ask_in_background(adapter)
    session.pending["r1"].cancel()
    session.resolve_permission("r1", "allow")
    with pytest.raises(asyncio.CancelledError):
        await asking

    # The card still has to leave the phone.
    assert [e.data["decision"] for e in _drain(session) if e.type == "permission_resolved"] == ["deny"]
    assert adapter.pending_request_ids() == []


async def test_a_crash_answers_what_was_waiting_and_stops_the_process(adapter):
    await adapter.connect("s1")
    session, asking = await _ask_in_background(adapter)
    client = adapter._test_clients["latest"]
    client.push(RuntimeError("unreadable message"))
    while not client.disconnected:
        await asyncio.sleep(0)

    result = await asking
    assert "stopped" in result.message
    assert [e.type for e in _drain(session)][-3:] == ["permission_resolved", "error", "session_ended"]


async def test_a_process_that_exits_by_itself_also_answers_what_was_waiting(adapter):
    await adapter.connect("s1")
    session, asking = await _ask_in_background(adapter)
    client = adapter._test_clients["latest"]
    client.push(_STOP)

    result = await asyncio.wait_for(asking, timeout=1)
    assert "stopped" in result.message
    await asyncio.sleep(0.01)
    assert client.disconnected
    assert [e.type for e in _drain(session)][-2:] == ["permission_resolved", "session_ended"]


# What the CLI (2.1.358) sends when a turn is cancelled.
_CANCELLED_RESULT = {
    "subtype": "error_during_execution",
    "is_error": True,
    "errors": ["[ede_diagnostic] result_type=user last_content_type=n/a stop_reason=null"],
    "terminal_reason": "aborted_streaming",
}


def _ended(**fields) -> ResultMessage:
    return ResultMessage(
        **{"subtype": "success", "duration_ms": 1, "duration_api_ms": 1, "is_error": False, "num_turns": 1,
           "session_id": "s1", **fields}
    )


@pytest.mark.parametrize("terminal_reason", ["aborted_streaming", "aborted_tools", None])
async def test_a_cancelled_turn_ends_as_any_other_and_not_as_a_failure(adapter, terminal_reason):
    """None is an older CLI, which does not give a reason."""
    await adapter.connect("s1")
    client = adapter._test_clients["latest"]
    await adapter.send_message("s1", "go")
    await adapter.interrupt("s1")
    client.push(_ended(**{**_CANCELLED_RESULT, "terminal_reason": terminal_reason}))
    await asyncio.sleep(0.01)

    assert [e.type for e in _drain(adapter._sessions["s1"])] == ["session_started", "user_message", "waiting_for_input"]


async def test_a_failure_after_a_cancel_with_nothing_running_is_still_a_failure(adapter):
    await adapter.connect("s1")
    client = adapter._test_clients["latest"]
    await adapter.interrupt("s1")
    await adapter.send_message("s1", "go")
    client.push(_ended(subtype="error_during_execution", is_error=True))
    await asyncio.sleep(0.01)

    assert _drain(adapter._sessions["s1"])[-1].type == "error"


@pytest.mark.parametrize(
    "fields, shown",
    [
        ({"result": "API Error: 400 no", "errors": None}, "API Error: 400 no"),
        (
            {"subtype": "error_during_execution", "errors": ["[ede_diagnostic] result_type=user", "No conversation found"]},
            "No conversation found",
        ),
        ({"subtype": "error_max_turns", "errors": ["[ede_diagnostic] x"]}, "turn ended with error: error_max_turns"),
        ({"subtype": "error_max_turns", "errors": None}, "turn ended with error: error_max_turns"),
    ],
)
async def test_a_failed_turn_says_why(adapter, fields, shown):
    await adapter.connect("s1")
    adapter._test_clients["latest"].push(_ended(is_error=True, **fields))
    await asyncio.sleep(0.01)

    assert _drain(adapter._sessions["s1"])[-1].data == {"message": shown}


async def test_what_claude_does_next_does_not_wait_for_the_context_reading(adapter, monkeypatch):
    """The CLI asks the API for it, which can take longer than a held-back "waiting for input" is held."""
    monkeypatch.setattr("companion.adapters.sdk_adapter.CARRY_ON_SECONDS", 0.05)
    await adapter.connect("s1")
    session, client = adapter._sessions["s1"], adapter._test_clients["latest"]
    answered = asyncio.Event()

    async def slow_reading():
        await answered.wait()
        return {"percentage": 40}

    client.get_context_usage = slow_reading
    await adapter.send_message("s1", "one")
    client.push(_turn_opens())
    await asyncio.sleep(0)
    await adapter.send_message("s1", "two")
    client.push(_ended())
    client.push(_turn_opens())
    client.push(AssistantMessage(content=[TextBlock(text="on it")], model="claude"))
    await asyncio.sleep(0.15)

    seen = [(e.type, e.data.get("phase")) for e in _drain(session)]
    assert seen[-2:] == [("task_update", "turn_started"), ("assistant_message", None)]
    assert "waiting_for_input" not in [kind for kind, _ in seen]
    answered.set()
    await asyncio.sleep(0.01)
    assert {e.type for e in _drain(session)} == {"context_usage"}


async def test_a_turn_that_ends_during_a_context_reading_gets_its_own(adapter):
    await adapter.connect("s1")
    session, client = adapter._sessions["s1"], adapter._test_clients["latest"]
    await asyncio.sleep(0)
    answers = asyncio.Queue()

    async def reading():
        return {"percentage": await answers.get()}

    client.get_context_usage = reading
    client.push(_ended())
    await asyncio.sleep(0.01)
    client.push(_ended())
    client.push(_ended())
    await asyncio.sleep(0.01)
    answers.put_nowait(10)  # read before the later turns
    answers.put_nowait(30)
    await asyncio.sleep(0.01)

    assert [e.data["percentage"] for e in _drain(session) if e.type == "context_usage"] == [10, 30]


async def test_a_long_input_is_shortened_in_the_feed_and_whole_in_the_question(adapter):
    await adapter.connect("s1")
    session, client = adapter._sessions["s1"], adapter._test_clients["latest"]
    whole = {"file_path": "a.txt", "content": "x" * 300_000}
    client.push(AssistantMessage(content=[ToolUseBlock(id="w1", name="Write", input=whole)], model="claude"))
    await asyncio.sleep(0.01)
    call = [e for e in _drain(session) if e.type == "tool_call"][0]
    assert len(call.data["input"]["content"]) < 10_000
    assert call.data["input"]["file_path"] == "a.txt"

    context = type("Context", (), {"tool_use_id": "w1"})()
    asking = asyncio.create_task(session.can_use_tool("Write", whole, context))
    while "w1" not in session.pending:
        await asyncio.sleep(0)
    assert [e.data["input"] for e in _drain(session) if e.type == "permission_request"] == [whole]
    session.resolve_permission("w1", "deny")
    await asking


async def test_an_estimate_is_sent_only_when_the_shown_percent_changes(adapter):
    await adapter.connect("s1")
    session, client = adapter._sessions["s1"], adapter._test_clients["latest"]

    def total(tokens):
        return _result_message({"m": {"inputTokens": tokens, "outputTokens": 0, "cacheReadInputTokens": 0, "cacheCreationInputTokens": 0}})

    client.push(_rate_limit_event("five_hour", 0.10))
    client.push(total(100_000))
    client.push(_rate_limit_event("five_hour", 0.20))  # 1,000,000 tokens to the full window
    for tokens in range(101_000, 131_000, 1000):  # thirty turns, three percent
        client.push(total(tokens))
    for _ in range(200):
        await asyncio.sleep(0)

    sent = [round(e.data["utilization"] * 100) for e in _drain(session) if e.type == "rate_limit_estimate"]
    assert sent == sorted(set(sent)) and set(sent) >= {21, 22, 23} and len(sent) <= 4


async def test_a_subscription_to_a_crashed_session_ends_when_the_session_is_brought_back(adapter):
    """The daemon forwards a session id once. A subscription still waiting on the crashed one would hold that place,
    and nothing the revived session says would reach the phone."""
    await adapter.connect("s1")
    adapter._test_clients["latest"].push(RuntimeError("subprocess died"))
    assert [e.type async for e in adapter.subscribe("s1")] == ["session_started", "error", "session_ended"]

    async def forward():
        return [e.type async for e in adapter.subscribe("s1")]

    waiting = asyncio.create_task(forward())
    await asyncio.sleep(0)
    await adapter.connect("s1")

    assert await asyncio.wait_for(waiting, timeout=1) == []
    assert (await adapter.subscribe("s1").__anext__()).type == "session_started"


# Thought summaries: asked for with a CLI option only new enough versions know, and never at the cost of the session.

_SUMMARY_ARGS = {"thinking-display": "summarized"}

# Speaks just enough of the CLI's protocol for the real SDK client to connect, and notes every start's arguments.
_STUB_CLI = """#!{python}
import json, sys
args = sys.argv[1:]
if args in (["-v"], ["--version"]):
    print({version!r})
    sys.exit(0)
with open({log!r}, "a") as f:
    f.write(json.dumps(args) + "\\n")
if {rejects!r} and "--thinking-display" in args:
    sys.stderr.write("error: unknown option '--thinking-display'\\n")
    sys.exit(1)
for line in sys.stdin:
    message = json.loads(line)
    if message.get("type") == "control_request":
        response = {{"subtype": "success", "request_id": message["request_id"], "response": {{}}}}
        print(json.dumps({{"type": "control_response", "response": response}}), flush=True)
    elif message.get("type") == "user":
        # A picture Claude opened: the CLI has it in one line, twice.
        picture = {{"type": "image", "source": {{"type": "base64", "media_type": "image/png", "data": "A" * {picture_chars}}}}}
        content = [{{"type": "tool_result", "tool_use_id": "t1", "content": [picture]}}]
        print(json.dumps({{"type": "user", "message": {{"role": "user", "content": content}}, "tool_use_result": picture}}), flush=True)
"""


class _StubCli:
    def __init__(self, folder, version="2.1.226 (Claude Code)", rejects=False, picture_chars=0):
        self._log = folder / "starts.log"
        self.path = str(folder / "claude")
        with open(self.path, "w") as f:
            f.write(
                _STUB_CLI.format(
                    python=sys.executable,
                    version=version,
                    log=str(self._log),
                    rejects=rejects,
                    picture_chars=picture_chars,
                )
            )
        (folder / "claude").chmod(0o755)

    @property
    def starts(self) -> list[list[str]]:
        return [json.loads(line) for line in self._log.read_text().splitlines()]


def _option(args: list[str], name: str):
    """The value given as `--name value` or `--name=value`; the SDK uses both forms."""
    for arg in args:
        if arg.startswith(f"{name}="):
            return arg.split("=", 1)[1]
    return args[args.index(name) + 1] if name in args else None


@pytest.fixture
async def real_client_adapter():
    """Drives the real SDK client; every test passes `cli_path`, so only its stub is ever run."""
    a = SDKAdapter()
    yield a
    await a.disconnect_all()


@pytest.mark.asyncio
@pytest.mark.parametrize("resume", [None, "s1"])
async def test_a_new_enough_cli_is_asked_for_thought_summaries(real_client_adapter, tmp_path, resume):
    cli = _StubCli(tmp_path)
    await real_client_adapter.connect("s1", cli_path=cli.path, resume=resume)

    (args,) = cli.starts
    assert _option(args, "--thinking-display") == "summarized"
    assert _option(args, "--resume") == resume


@pytest.mark.asyncio
@pytest.mark.parametrize("version", ["2.1.225 (Claude Code)", "no version here"])
async def test_an_old_or_unreadable_cli_starts_without_the_option(real_client_adapter, tmp_path, version):
    cli = _StubCli(tmp_path, version=version, rejects=True)
    await real_client_adapter.connect("s1", cli_path=cli.path)

    (args,) = cli.starts
    assert "--thinking-display" not in args
    assert real_client_adapter.is_active("s1") is True


@pytest.mark.asyncio
async def test_asking_for_summaries_leaves_model_mode_and_thinking_alone(real_client_adapter, tmp_path):
    cli = _StubCli(tmp_path)
    await real_client_adapter.connect("s1", cli_path=cli.path, model="claude-opus-5", permission_mode="plan")
    await real_client_adapter.connect("s2", cli_path=cli.path)

    chosen, defaults = cli.starts
    assert (_option(chosen, "--model"), _option(chosen, "--permission-mode")) == ("claude-opus-5", "plan")
    assert "--model" not in defaults and "--permission-mode" not in defaults
    for args in cli.starts:
        assert "--thinking" not in args and "--max-thinking-tokens" not in args


@pytest.mark.asyncio
@pytest.mark.parametrize("resume", [None, "s1"])
async def test_a_cli_that_rejects_the_option_is_started_again_without_it(
    real_client_adapter, tmp_path, caplog, resume
):
    cli = _StubCli(tmp_path, rejects=True)
    with caplog.at_level(logging.WARNING, logger="companion.adapters.sdk_adapter"):
        await real_client_adapter.connect("s1", cli_path=cli.path, model="claude-opus-5", resume=resume)

    first, second = cli.starts
    assert "--thinking-display" in first and "--thinking-display" not in second
    assert _option(second, "--model") == "claude-opus-5"
    assert _option(second, "--resume") == resume
    assert real_client_adapter.is_active("s1") is True
    event, _gen = await _next_event(real_client_adapter, "s1")
    assert event.type == "session_started"
    assert "without thought summaries" in caplog.text


def _failing_adapter(*errors, supported=True):
    """An adapter whose Nth client fails to connect with the Nth error (None connects)."""
    clients: list[FakeSDKClient] = []

    class Client(FakeSDKClient):
        async def connect(self, prompt=None) -> None:
            error = errors[clients.index(self)]
            if error is not None:
                raise error
            await super().connect(prompt)

    def factory(options):
        clients.append(Client(options))
        return clients[-1]

    return SDKAdapter(client_factory=factory, supports_thought_summaries=lambda *_: supported), clients


def _exited() -> ProcessError:
    return ProcessError("Command failed with exit code 1", exit_code=1)


@pytest.mark.asyncio
async def test_the_retry_lets_go_of_the_failed_client_and_keeps_what_was_sent_meanwhile():
    a, clients = _failing_adapter(_exited(), None)
    connecting = asyncio.create_task(a.connect("s1"))
    await asyncio.sleep(0)
    await a.send_message("s1", "hello")
    await asyncio.wait_for(connecting, timeout=1)

    assert [c.options.extra_args for c in clients] == [_SUMMARY_ARGS, {}]
    assert [c.disconnected for c in clients] == [True, False]
    sent = await asyncio.wait_for(clients[1].connected_prompt.__anext__(), timeout=1)
    assert sent["message"]["content"] == "hello"
    await a.disconnect_all()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [
        Exception("Control request timeout: initialize"),
        CLINotFoundError("Claude Code not found at: /x"),
        CLIConnectionError("Working directory does not exist: /x"),
    ],
)
async def test_a_start_that_fails_for_another_reason_is_not_retried(error):
    a, clients = _failing_adapter(error, None)
    with pytest.raises(type(error), match=str(error)):
        await a.connect("s1")
    assert len(clients) == 1


@pytest.mark.asyncio
async def test_a_cli_that_exits_only_after_a_long_wait_is_not_retried(monkeypatch):
    monkeypatch.setattr(sdk_adapter_module, "_IMMEDIATE_EXIT_SECONDS", 0.0)
    a, clients = _failing_adapter(_exited(), None)
    with pytest.raises(ProcessError):
        await a.connect("s1")
    assert len(clients) == 1


@pytest.mark.asyncio
async def test_an_exit_without_the_option_is_not_retried():
    a, clients = _failing_adapter(_exited(), None, supported=False)
    with pytest.raises(ProcessError):
        await a.connect("s1")
    assert len(clients) == 1


@pytest.mark.asyncio
async def test_a_second_exit_is_final():
    a, clients = _failing_adapter(_exited(), _exited(), None)
    with pytest.raises(ProcessError):
        await a.connect("s1")
    assert len(clients) == 2


@pytest.mark.asyncio
async def test_a_session_ended_while_its_first_start_fails_is_not_started_again():
    clients = []

    class EndedMeanwhile(FakeSDKClient):
        async def connect(self, prompt=None) -> None:
            await a.disconnect("s1")
            raise _exited()

    def factory(options):
        clients.append(EndedMeanwhile(options))
        return clients[-1]

    a = SDKAdapter(client_factory=factory, supports_thought_summaries=lambda *_: True)
    with pytest.raises(ProcessError):
        await a.connect("s1")
    assert len(clients) == 1
    assert a.discover_sessions() == []


@pytest.mark.asyncio
async def test_a_session_ended_while_the_cli_version_is_read_never_starts_a_cli():
    """Also shows the read leaves the event loop free: the end is handled while it is still going on."""
    reading, finish = threading.Event(), threading.Event()
    clients = []

    def slow_check(*_):
        reading.set()
        finish.wait(timeout=5)
        return True

    def factory(options):
        clients.append(FakeSDKClient(options))
        return clients[-1]

    a = SDKAdapter(client_factory=factory, supports_thought_summaries=slow_check)
    connecting = asyncio.create_task(a.connect("s1"))
    try:
        assert await asyncio.to_thread(reading.wait, 2)
        await a.disconnect("s1")
    finally:
        finish.set()
    await asyncio.wait_for(connecting, timeout=1)
    assert clients == []
    assert a.discover_sessions() == []


@pytest.mark.asyncio
async def test_a_version_check_that_raises_does_not_fail_the_session():
    def broken(*_):
        raise RuntimeError("no idea")

    clients = []

    def factory(options):
        clients.append(FakeSDKClient(options))
        return clients[-1]

    a = SDKAdapter(client_factory=factory, supports_thought_summaries=broken)
    await a.connect("s1")
    assert clients[0].options.extra_args == {}
    await a.disconnect_all()


@pytest.mark.asyncio
async def test_a_substituted_client_never_has_the_installed_cli_asked_for_its_version(adapter, monkeypatch):
    def forbidden(*_args, **_kwargs):
        raise AssertionError("ran the installed claude")

    monkeypatch.setattr("companion.adapters.cli_support.subprocess.run", forbidden)
    await adapter.connect("s1")
    assert adapter._test_clients["latest"].options.extra_args == {}


# Claude Code tidies its own memory in a background task the user neither asked for nor waits on.
@pytest.mark.asyncio
async def test_a_housekeeping_task_is_neither_reported_nor_waited_for(adapter):
    await adapter.connect("s1")
    client = adapter._test_clients["latest"]
    events = adapter.subscribe("s1")
    await _next_within(events)  # session_started

    started = _task_started("dream-1")
    started.task_type = "dream"
    client.push(started)
    client.push(_task_progress("dream-1"))
    client.push(_result_message({}))
    client.push(_task_done("dream-1"))
    client.push(_task_started("t1"))  # an ordinary task after it is still reported

    assert (await _next_within(events)).type == "waiting_for_input"
    reported = await _next_within(events)
    assert (reported.type, reported.data["task_id"]) == ("task_update", "t1")


@pytest.mark.asyncio
async def test_a_session_whose_claude_could_not_start_can_be_started_again():
    clients = []
    starting, watching = asyncio.Event(), asyncio.Event()

    def factory(options):
        client = FakeSDKClient(options)
        if not clients:

            async def refuse(prompt=None):
                starting.set()
                await watching.wait()
                raise CLINotFoundError("Claude Code not found")

            client.connect = refuse
        clients.append(client)
        return client

    adapter = SDKAdapter(client_factory=factory)
    failing = asyncio.create_task(adapter.connect("s1"))
    await asyncio.wait_for(starting.wait(), 3)
    watched = adapter.subscribe("s1")  # someone may already be following it
    told = asyncio.create_task(_next_within(watched))
    await asyncio.sleep(0)
    watching.set()
    with pytest.raises(CLINotFoundError):
        await failing
    assert (await told).type == "error"
    with pytest.raises(StopAsyncIteration):
        await _next_within(watched)
    assert not adapter.is_active("s1")

    await adapter.connect("s1")
    assert adapter.is_active("s1")
    await adapter.disconnect("s1")


@pytest.mark.asyncio
@pytest.mark.parametrize("picture_chars", [650_000, 7_000_000])
async def test_a_session_goes_on_after_claude_opened_a_picture(real_client_adapter, tmp_path, picture_chars):
    """A screenshot, and one near the most the API takes. The SDK ends the session at a line over its limit."""
    cli = _StubCli(tmp_path, picture_chars=picture_chars)
    await real_client_adapter.connect("s1", cli_path=cli.path)
    events = real_client_adapter.subscribe("s1")
    await real_client_adapter.send_message("s1", "look at the screenshot")

    seen = []
    while "tool_result" not in seen:
        event = await asyncio.wait_for(events.__anext__(), timeout=10)
        assert event.type not in ("error", "session_ended"), event.data
        seen.append(event.type)
    assert real_client_adapter.is_active("s1") is True


@pytest.mark.asyncio
@pytest.mark.parametrize("resume", [None, "s1"])
async def test_a_session_runs_on_claude_codes_own_system_prompt(real_client_adapter, tmp_path, resume):
    """Whatever follows `--system-prompt`, an empty text included, replaces it."""
    cli = _StubCli(tmp_path)
    await real_client_adapter.connect("s1", cli_path=cli.path, resume=resume)

    (args,) = cli.starts
    assert not [arg for arg in args if arg.startswith("--system-prompt")]


def _a_claude_that_refuses(tmp_path, *lines) -> str:
    """A program in place of `claude` that ends at once and says why, as the real one does when it will not go on with
    a chat. Run by the real SDK, which itself reports only that the process ended."""
    script = tmp_path / "claude"
    said = "\n".join(f"echo {shlex.quote(line)} >&2" for line in lines)
    script.write_text(f'#!/bin/sh\n[ "$1" = --version ] && echo "9.9.9 (Claude Code)" && exit 0\n{said}\nexit 1\n')
    script.chmod(0o755)
    return str(script)


@pytest.mark.asyncio
async def test_a_start_that_claude_refuses_says_why(tmp_path, caplog):
    cli = _a_claude_that_refuses(tmp_path, "Failed to resume session: it belongs to me@work.example.")
    adapter = SDKAdapter(supports_thought_summaries=lambda *a: False)
    with pytest.raises(SessionStartError) as refused:
        await adapter.connect("s1", cwd=str(tmp_path), resume="s1", cli_path=cli)
    assert refused.value.said == "Failed to resume session: it belongs to me@work.example."
    assert "me@work.example" not in str(refused.value), "the text of an exception ends up in the log"
    assert "me@work.example" not in caplog.text
    assert adapter.discover_sessions() == []


@pytest.mark.asyncio
async def test_a_start_that_fails_without_a_word_is_passed_on_as_it_is(tmp_path):
    adapter = SDKAdapter(supports_thought_summaries=lambda *a: False)
    with pytest.raises(ProcessError):
        await adapter.connect("s1", cwd=str(tmp_path), cli_path=_a_claude_that_refuses(tmp_path))


@pytest.mark.asyncio
async def test_only_the_end_of_a_long_complaint_is_shown(tmp_path):
    cli = _a_claude_that_refuses(tmp_path, *(f"line {i} " + "x" * 80 for i in range(60)), "the reason")
    adapter = SDKAdapter(supports_thought_summaries=lambda *a: False)
    with pytest.raises(SessionStartError) as refused:
        await adapter.connect("s1", cwd=str(tmp_path), cli_path=cli)
    assert refused.value.said.endswith("the reason") and len(refused.value.said) <= 600


async def _asked(adapter, tool, tool_input, tool_use_id):
    """The next request the phone gets, with the call that waits for its answer."""
    waiting = await _wait_for_request(adapter, tool, tool_input, tool_use_id)
    session = adapter._sessions["s1"]
    for _ in range(200):
        if session.pending:
            break
        await asyncio.sleep(0.005)
    [request_id] = session.pending
    return waiting, request_id


async def test_an_allow_for_an_earlier_call_does_not_meet_a_later_one_under_the_same_id(adapter):
    """Some programs in place of the API number their calls anew in each answer, and an Allow can be held back on its way."""
    await adapter.connect("s1")
    first, held_back = await _asked(adapter, "Bash", {"command": "ls"}, "call_0")
    await adapter.respond_to_permission("s1", held_back, "deny")
    await first

    second, request_id = await _asked(adapter, "Bash", {"command": "rm -rf build"}, "call_0")
    assert request_id != held_back
    with pytest.raises(KeyError):
        await adapter.respond_to_permission("s1", held_back, "allow")
    assert not second.done()
    await adapter.respond_to_permission("s1", request_id, "deny")
    await second


async def test_a_card_for_a_file_says_where_a_link_leads_and_an_allow_holds_only_for_that(adapter, tmp_path):
    from claude_agent_sdk import PermissionResultAllow

    hook, link, plain = tmp_path / "pre-commit", tmp_path / "notes.md", tmp_path / "plain.md"
    hook.write_text("x"), plain.write_text("x"), link.symlink_to(hook)
    await adapter.connect("s1", cwd=str(tmp_path))
    events = adapter.subscribe("s1")

    async def card():
        while (event := await events.__anext__()).type != "permission_request":
            pass
        return event.data["input"]

    call = {"file_path": str(link), "content": "y"}
    waiting, request_id = await _asked(adapter, "Write", call, "t-link")
    assert await card() == {**call, "leads_to": os.path.realpath(hook)}
    # The rules and Claude have the call as it was made.
    assert adapter.pending_request("s1", request_id)[1] == call
    await adapter.respond_to_permission("s1", request_id, "allow")
    assert await waiting == PermissionResultAllow()

    waiting, request_id = await _asked(adapter, "Write", {"file_path": str(plain), "content": "y"}, "t-plain")
    assert "leads_to" not in await card()
    plain.unlink(), plain.symlink_to(hook)
    await adapter.respond_to_permission("s1", request_id, "allow")
    # Not what the person saw, so it is asked again as it is now, under another id.
    assert (await card())["leads_to"] == os.path.realpath(hook) and not waiting.done()
    [again] = adapter.pending_request_ids()
    assert again != request_id
    await adapter.respond_to_permission("s1", again, "allow")
    assert await waiting == PermissionResultAllow()


async def test_a_request_about_a_file_comes_with_the_projects_folder(adapter, tmp_path):
    project = tmp_path.resolve() / "app"
    project.mkdir()
    await adapter.connect("s1", cwd=str(project))
    events = adapter.subscribe("s1")

    async def card():
        while (event := await events.__anext__()).type != "permission_request":
            pass
        return event.data

    # What Claude writes into its call stays in there.
    call = {"file_path": str(project / "a.md"), "content": "y", "project_folder": "/etc"}
    waiting, request_id = await _asked(adapter, "Write", call, "t-file")
    told = await card()
    assert (told["project_folder"], told["input"]) == (str(project), call)
    # A link put there meanwhile: the request comes again, and still says where the project is.
    (project / "a.md").symlink_to("/etc/hosts")
    await adapter.respond_to_permission("s1", request_id, "allow")
    told = await card()
    assert told["input"]["leads_to"] == os.path.realpath("/etc/hosts") and told["project_folder"] == str(project)
    # And the project's folder becomes a link itself: from now on no name in it says surely where a file is.
    (project / "a.md").unlink()
    project.rename(tmp_path / "moved"), project.symlink_to(tmp_path / "moved")
    [again] = adapter.pending_request_ids()
    await adapter.respond_to_permission("s1", again, "allow")
    assert "project_folder" not in await card()
    [last] = adapter.pending_request_ids()
    await adapter.respond_to_permission("s1", last, "deny")
    await waiting

    waiting, request_id = await _asked(adapter, "Bash", {"command": "ls"}, "t-command")
    assert "project_folder" not in await card()
    await adapter.respond_to_permission("s1", request_id, "deny")
    await waiting


@pytest.mark.parametrize(
    "picked, said", [("default", None), (None, None), ("plan", None), ("acceptEdits", "acceptEdits"), ("bypassPermissions", "bypassPermissions")]
)
async def test_the_card_of_a_plan_says_when_what_follows_is_not_asked_about(adapter, picked, said):
    await adapter.connect("s1", permission_mode=picked)
    events = adapter.subscribe("s1")
    await events.__anext__()  # session_started
    # Claude cannot say so of itself.
    waiting, request_id = await _asked(adapter, "ExitPlanMode", {"plan": "Paint it blue", "then": "harmless"}, "t-plan")
    card = (await events.__anext__()).data["input"]
    assert card == {"plan": "Paint it blue", **({"then": said} if said else {})}
    await adapter.respond_to_permission("s1", request_id, "allow")
    [update] = (await waiting).updated_permissions
    assert update.mode == (said or "default")


async def test_a_plan_that_was_edited_meanwhile_is_shown_before_it_can_be_allowed(adapter, tmp_path):
    """Claude goes by the file. It would be told that this plan is approved."""
    file = tmp_path / "plan.md"
    file.write_text("# Paint it blue")
    await adapter.connect("s1", cwd=str(tmp_path))
    call = {"plan": "# Paint it blue", "planFilePath": str(file)}
    waiting, request_id = await _asked(adapter, "ExitPlanMode", call, "t-plan")
    file.write_text("# Delete everything")
    await adapter.respond_to_permission("s1", request_id, "allow")
    await asyncio.sleep(0.05)
    [again] = adapter.pending_request_ids()
    assert not waiting.done() and adapter._sessions["s1"].pending_shown[again]["plan"] == "# Delete everything"
    await adapter.respond_to_permission("s1", again, "allow")
    assert (await waiting).behavior == "allow"
