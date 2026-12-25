"""Tests for companion/digest.py - the real claude_agent_sdk.query() is
never invoked here (that would spawn a real `claude` CLI subprocess);
`generate_digest`'s `query_fn` parameter is injected with a fake async
generator that yields the same message shapes the real SDK does. The
direct-API fast path is exercised
the same way, via an injected fake `api_client`.
"""
from __future__ import annotations

import asyncio
import json

import pytest
from claude_agent_sdk import AssistantMessage, TextBlock

from companion import digest


@pytest.fixture(autouse=True)
def _reset_api_client_cache():
    """get_api_client() caches its resolved client at module scope - reset
    it before and after every test here so one test's state never leaks
    into the next."""
    digest._api_client = None
    yield
    digest._api_client = None


def _fake_query(response_text: str, *, delay: float = 0.0):
    async def query_fn(*, prompt, options):
        if delay:
            await asyncio.sleep(delay)
        yield AssistantMessage(content=[TextBlock(text=response_text)], model="claude")

    return query_fn


class _FakeApiTextBlock:
    def __init__(self, text: str):
        self.type = "text"
        self.text = text


class _FakeApiResponse:
    def __init__(self, text: str, stop_reason: str = "end_turn"):
        self.content = [_FakeApiTextBlock(text)]
        self.stop_reason = stop_reason


class _FakeApiClient:
    def __init__(self, *, response_text=None, raises=None, delay: float = 0.0, stop_reason: str = "end_turn"):
        self._response_text = response_text
        self._stop_reason = stop_reason
        self._raises = raises
        self._delay = delay
        self.calls: list[dict] = []
        self.messages = self

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        if self._delay:
            await asyncio.sleep(self._delay)
        if self._raises:
            raise self._raises
        return _FakeApiResponse(self._response_text, self._stop_reason)


_SAMPLE_EVENTS = [
    {"type": "assistant_message", "timestamp": "t1", "data": {"text": "Adding tests for the parser"}},
    {"type": "tool_call", "timestamp": "t2", "data": {"tool": "Bash", "input": {"command": "npm test"}}},
    {"type": "tool_result", "timestamp": "t3", "data": {"content": "3 passed"}},
]


@pytest.mark.asyncio
async def test_a_successful_response_returns_the_summary_text():
    result = await digest.generate_digest(_SAMPLE_EVENTS, query_fn=_fake_query("Added tests, all passing."))
    assert result == "Added tests, all passing."


@pytest.mark.asyncio
async def test_an_exception_from_query_fails_closed_to_none():
    async def failing_query(*, prompt, options):
        raise RuntimeError("subprocess spawn failed")
        yield  # pragma: no cover - makes this a generator function

    result = await digest.generate_digest(_SAMPLE_EVENTS, query_fn=failing_query)
    assert result is None


@pytest.mark.asyncio
async def test_a_timeout_fails_closed_to_none():
    result = await digest.generate_digest(
        _SAMPLE_EVENTS, timeout_seconds=0.05, query_fn=_fake_query("slow summary", delay=1.0)
    )
    assert result is None


@pytest.mark.asyncio
async def test_an_empty_response_fails_closed_to_none():
    result = await digest.generate_digest(_SAMPLE_EVENTS, query_fn=_fake_query(""))
    assert result is None


@pytest.mark.asyncio
async def test_no_tools_are_offered_to_the_digest_session():
    """This summarizes, it never acts."""
    captured = {}

    async def query_fn(*, prompt, options):
        captured["tools"] = options.tools
        yield AssistantMessage(content=[TextBlock(text="a summary")], model="claude")

    await digest.generate_digest(_SAMPLE_EVENTS, query_fn=query_fn)
    assert captured["tools"] == []


@pytest.mark.asyncio
async def test_a_very_long_event_list_is_bounded_to_the_tail_in_the_prompt():
    long_events = [
        {"type": "tool_call", "timestamp": f"t{i}", "data": {"tool": "Bash", "input": {"command": f"cmd-{i}"}}}
        for i in range(500)
    ]
    captured = {}

    async def query_fn(*, prompt, options):
        captured["prompt"] = prompt
        yield AssistantMessage(content=[TextBlock(text="a summary")], model="claude")

    await digest.generate_digest(long_events, query_fn=query_fn)

    # The bound keeps the prompt from growing unbounded with session length -
    # the earliest events (cmd-0) must be dropped in favor of the most
    # recent ones (cmd-499), not the other way around.
    assert "cmd-499" in captured["prompt"]
    assert "cmd-0" not in captured["prompt"]


@pytest.mark.asyncio
async def test_a_safe_verdict_via_the_api_fast_path_returns_the_text_without_touching_the_cli_path():
    def cli_path_should_not_be_called(*, prompt, options):
        raise AssertionError("the CLI-subprocess path must not run when the API fast path succeeds")
        yield  # pragma: no cover - makes this a generator function

    api_client = _FakeApiClient(response_text="Added tests via the API path.")

    result = await digest.generate_digest(
        _SAMPLE_EVENTS, query_fn=cli_path_should_not_be_called, api_client=api_client
    )

    assert result == "Added tests via the API path."
    assert len(api_client.calls) == 1


@pytest.mark.asyncio
async def test_an_api_failure_falls_back_to_the_cli_subprocess_path():
    api_client = _FakeApiClient(raises=RuntimeError("connection reset"))

    result = await digest.generate_digest(
        _SAMPLE_EVENTS, query_fn=_fake_query("Added tests via the CLI path."), api_client=api_client
    )

    assert result == "Added tests via the CLI path."
    assert len(api_client.calls) == 1


@pytest.mark.asyncio
async def test_without_an_api_client_argument_the_cli_subprocess_path_runs_as_before():
    result = await digest.generate_digest(_SAMPLE_EVENTS, query_fn=_fake_query("A plain CLI-path summary."))
    assert result == "A plain CLI-path summary."


@pytest.mark.asyncio
async def test_the_configured_cli_env_is_threaded_into_the_cli_subprocess_call(monkeypatch):
    """fix(review): discovered via real-device testing - generate_digest's
    ClaudeAgentOptions never carried an `env` at all, so its one-shot CLI
    subprocess got none of _effective_cli_env()'s personal-account
    CLAUDE_CODE_OAUTH_TOKEN override - it fell back to the CLI's own
    default keychain session instead, which can be (and, live, was)
    expired even though the same account's token works fine for a real
    session's own connect(). "Catch me up" specifically failed with an
    auth error while regular messaging worked, because only send_message's
    path (SDKAdapter.connect) ever passed cli_env through."""
    captured_env = {}

    async def _capturing_query(*, prompt, options):
        captured_env.update(options.env)
        yield AssistantMessage(content=[TextBlock(text="summary")], model="claude")

    result = await digest.generate_digest(
        _SAMPLE_EVENTS, query_fn=_capturing_query, env={"CLAUDE_CODE_OAUTH_TOKEN": "sk-ant-oat01-test"}
    )

    assert result == "summary"
    assert captured_env["CLAUDE_CODE_OAUTH_TOKEN"] == "sk-ant-oat01-test"
    assert captured_env["ENABLE_CLAUDEAI_MCP_SERVERS"] == "false"


@pytest.mark.asyncio
async def test_with_no_env_argument_the_cli_subprocess_still_gets_a_dict_never_none():
    """Mirrors sdk_adapter.py's own CRITICAL regression coverage - the real
    subprocess transport unconditionally dict-unpacks ClaudeAgentOptions.env
    (**self._options.env); passing env=None would raise a TypeError."""
    captured_env = {}

    async def _capturing_query(*, prompt, options):
        captured_env["value"] = options.env
        yield AssistantMessage(content=[TextBlock(text="summary")], model="claude")

    await digest.generate_digest(_SAMPLE_EVENTS, query_fn=_capturing_query)

    assert isinstance(captured_env["value"], dict)
    assert captured_env["value"]["ENABLE_CLAUDEAI_MCP_SERVERS"] == "false"


@pytest.mark.asyncio
async def test_a_summary_leaves_out_what_the_user_has_set_up_for_their_own_sessions():
    """Their CLAUDE.md files, auto-memory and SessionStart hooks would ride along on every summary call. Their
    settings as a whole stay in effect, since those say which provider and login the CLI uses."""
    captured = {}

    async def _capturing_query(*, prompt, options):
        captured["options"] = options
        yield AssistantMessage(content=[TextBlock(text="summary")], model="claude")

    await digest.generate_digest(_SAMPLE_EVENTS, query_fn=_capturing_query)
    options = captured["options"]

    assert options.env["CLAUDE_CODE_DISABLE_CLAUDE_MDS"] == "1"
    assert options.env["CLAUDE_CODE_DISABLE_AUTO_MEMORY"] == "1"
    assert json.loads(options.settings) == {"disableAllHooks": True}
    assert options.setting_sources is None  # not []: that would drop the user's provider and login settings
    assert options.tools == []
    assert options.strict_mcp_config is True


@pytest.mark.asyncio
async def test_a_summary_reply_is_capped_in_length():
    captured = {}

    async def _capturing_query(*, prompt, options):
        captured["env"] = options.env
        yield AssistantMessage(content=[TextBlock(text="summary")], model="claude")

    await digest.compose_cross_session_digest([{"text": "x", "cwd": "/a"}], query_fn=_capturing_query)

    assert captured["env"]["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] == "600"


def test_get_api_client_returns_none_without_an_api_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert digest.get_api_client() is None


def test_get_api_client_returns_none_when_anthropic_is_not_installed(monkeypatch):
    # `anthropic` is an optional dependency, not installed in this project's
    # own test environment: a key is set, but the package isn't there.
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-fake-key")
    assert digest.get_api_client() is None


def test_get_api_client_returns_the_cached_client_without_re_checking_the_environment(monkeypatch):
    """Only a successful resolution is cached; seeding the cache exercises
    the hit without constructing a real client (`anthropic` isn't installed
    here)."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    sentinel = object()
    digest._api_client = sentinel
    assert digest.get_api_client() is sentinel


# --- Cross-Session Digest plan (010), U1: compose_cross_session_digest --

_SAMPLE_SESSION_SUMMARIES = [
    {"device_label": "Vadym's MacBook Pro", "cwd": "/repo/app", "agent": "claude_code", "text": "Adding tests, all passing."},
    {"device_label": "Vadym's Mac Studio", "cwd": "/repo/api", "agent": "codex", "text": "Refactoring the auth module."},
]


@pytest.mark.asyncio
async def test_compose_cross_session_digest_returns_the_merged_text():
    result = await digest.compose_cross_session_digest(
        _SAMPLE_SESSION_SUMMARIES, query_fn=_fake_query("- MacBook Pro (claude_code): adding tests\n- Mac Studio (codex): refactoring auth")
    )

    assert result == "- MacBook Pro (claude_code): adding tests\n- Mac Studio (codex): refactoring auth"


@pytest.mark.asyncio
async def test_compose_cross_session_digest_fails_closed_to_none_on_a_query_exception():
    async def _raising_query_fn(*, prompt, options):
        raise RuntimeError("subprocess crashed")
        yield  # pragma: no cover - makes this an async generator

    result = await digest.compose_cross_session_digest(_SAMPLE_SESSION_SUMMARIES, query_fn=_raising_query_fn)

    assert result is None


@pytest.mark.asyncio
async def test_compose_cross_session_digest_uses_the_api_client_without_calling_query_fn_when_it_succeeds():
    api_client = _FakeApiClient(response_text="Merged via the API path.")
    query_fn_calls: list[str] = []

    async def _tracking_query_fn(*, prompt, options):
        query_fn_calls.append(prompt)
        yield AssistantMessage(content=[TextBlock(text="should not be used")], model="claude")

    result = await digest.compose_cross_session_digest(
        _SAMPLE_SESSION_SUMMARIES, query_fn=_tracking_query_fn, api_client=api_client
    )

    assert result == "Merged via the API path."
    assert query_fn_calls == []


@pytest.mark.asyncio
async def test_compose_cross_session_digest_falls_back_to_query_fn_when_the_api_client_fails():
    api_client = _FakeApiClient(raises=RuntimeError("connection reset"))

    result = await digest.compose_cross_session_digest(
        _SAMPLE_SESSION_SUMMARIES, query_fn=_fake_query("Merged via the CLI path."), api_client=api_client
    )

    assert result == "Merged via the CLI path."


@pytest.mark.asyncio
async def test_compose_cross_session_digest_with_an_empty_list_still_calls_through():
    """No active sessions anywhere is a real (if unlikely) input the phone
    could send - must not raise, same fail-closed contract as any other
    input."""
    result = await digest.compose_cross_session_digest([], query_fn=_fake_query("Nothing active right now."))

    assert result == "Nothing active right now."


@pytest.mark.asyncio
async def test_a_reply_cut_off_by_the_token_limit_loses_only_its_unfinished_last_line():
    cut = "- Marketing: posts are live\n- Relay: deploy done\n- Jupiter: blocked on an appr"
    api_client = _FakeApiClient(response_text=cut, stop_reason="max_tokens")

    result = await digest.compose_cross_session_digest(_SAMPLE_SESSION_SUMMARIES, api_client=api_client)

    assert result == "- Marketing: posts are live\n- Relay: deploy done"


@pytest.mark.asyncio
async def test_a_complete_reply_is_never_trimmed():
    complete = "- Marketing: posts are live\n- Relay: deploy done"
    api_client = _FakeApiClient(response_text=complete)

    result = await digest.compose_cross_session_digest(_SAMPLE_SESSION_SUMMARIES, api_client=api_client)

    assert result == complete


@pytest.mark.asyncio
async def test_a_single_cut_off_line_is_kept_rather_than_returning_nothing():
    api_client = _FakeApiClient(response_text="- Marketing: posts are li", stop_reason="max_tokens")

    result = await digest.compose_cross_session_digest(_SAMPLE_SESSION_SUMMARIES, api_client=api_client)

    assert result == "- Marketing: posts are li"


@pytest.mark.asyncio
async def test_the_overview_prompt_sets_a_size_budget_and_an_order():
    api_client = _FakeApiClient(response_text="- ok")

    await digest.compose_cross_session_digest(_SAMPLE_SESSION_SUMMARIES, api_client=api_client)

    system = api_client.calls[0]["system"]
    assert "at most 6 bullets" in system
    assert "under 90 words" in system
    assert "needs the person first" in system


# --- prompt size, activity notes and the CLI call's options --------------------


def _event(kind, **data):
    return {"type": kind, "timestamp": "t", "data": data}


def test_a_session_full_of_huge_tool_output_still_makes_a_bounded_prompt():
    events = [_event("tool_result", content="x" * 50_000) for _ in range(100)]
    events.append(_event("assistant_message", text="All 12 tests pass now."))

    prompt = digest._format_events(events)

    assert len(prompt) <= digest.MAX_PROMPT_CHARS
    assert "All 12 tests pass now." in prompt


def test_a_long_message_keeps_its_start_and_its_end():
    events = [_event("assistant_message", text="STARTING " + "y" * 20_000 + " FINISHED")]

    prompt = digest._format_events(events)

    assert "STARTING" in prompt and "FINISHED" in prompt
    assert len(prompt) < 2_000


def test_recent_activity_reports_messages_actions_and_failures_but_not_successful_output():
    notes = digest.recent_activity(
        [
            _event("user_message", text="fix the\nparser"),
            _event("tool_call", tool_use_id="a", tool="Bash", input={"command": "npm test"}),
            _event("tool_result", tool_use_id="a", content="SECRET OUTPUT", is_error=False),
            _event("tool_result", tool_use_id="b", content="2 tests failed", is_error=True),
            _event("assistant_message", text="Two tests fail, looking."),
        ]
    )

    assert notes == (
        "person: fix the parser\ntool: Bash npm test\nfailed: 2 tests failed\nagent: Two tests fail, looking."
    )


def test_recent_activity_is_bounded_and_keeps_the_newest_lines():
    notes = digest.recent_activity([_event("assistant_message", text=f"step {i} " + "z" * 300) for i in range(100)])

    assert len(notes) <= digest.MAX_ACTIVITY_CHARS
    assert "step 99" in notes and "step 0 " not in notes


def test_recent_activity_of_a_session_with_nothing_to_report_is_none():
    assert digest.recent_activity([_event("tool_result", content="ok", is_error=False)]) is None


def test_the_overview_prompt_stays_bounded_with_many_sessions_and_keeps_each_newest_line():
    notes = "\n".join([f"agent: old line {i} " + "q" * 200 for i in range(30)] + ["agent: NEWEST"])
    summaries = [{"device_label": "Mac", "agent": "claude_code", "cwd": f"/p{i}", "text": notes} for i in range(40)]

    prompt = digest._format_session_summaries(summaries)

    assert len(prompt) < digest.MAX_OVERVIEW_PROMPT_CHARS + 40 * 100
    assert prompt.count("### Mac / claude_code") == 40
    assert prompt.count("agent: NEWEST") == 40


@pytest.mark.asyncio
@pytest.mark.parametrize("compose", [False, True])
async def test_the_cli_call_uses_the_fast_model_keeps_no_transcript_and_gets_the_account_env(compose):
    seen = []

    async def _query(*, prompt, options):
        seen.append(options)
        yield AssistantMessage(content=[TextBlock(text="ok")], model="claude")

    env = {"CLAUDE_CODE_OAUTH_TOKEN": "t"}
    if compose:
        await digest.compose_cross_session_digest(_SAMPLE_SESSION_SUMMARIES, query_fn=_query, env=env)
    else:
        await digest.generate_digest(_SAMPLE_EVENTS, query_fn=_query, env=env)

    options = seen[0]
    assert options.model == "haiku"
    assert options.thinking == {"type": "disabled"}
    assert options.extra_args == {"no-session-persistence": None}
    assert options.env["CLAUDE_CODE_OAUTH_TOKEN"] == "t"
    assert options.env["ENABLE_CLAUDEAI_MCP_SERVERS"] == "false"
    assert (options.tools, options.strict_mcp_config) == ([], True)


@pytest.mark.parametrize(
    ("tool", "tool_input", "waiting", "answered"),
    [
        (
            "AskUserQuestion",
            {"questions": [{"question": "Drop the old table or keep it?"}]},
            "waiting for the person's answer: Drop the old table or keep it?",
            "asked the person: Drop the old table or keep it?",
        ),
        (
            "ExitPlanMode",
            {"plan": "Move the relay"},
            "waiting for the person to approve a plan: Move the relay",
            "proposed a plan: Move the relay",
        ),
        ("Bash", {"command": "npm test"}, "tool not finished: Bash npm test", "tool: Bash npm test"),
    ],
)
def test_a_tool_call_without_a_result_reads_differently_from_a_finished_one(tool, tool_input, waiting, answered):
    call = _event("tool_call", tool_use_id="q1", tool=tool, input=tool_input)

    assert digest.recent_activity([call]) == waiting
    assert digest.recent_activity([call, _event("tool_result", tool_use_id="q1", content="ok")]) == answered


def test_machine_written_user_messages_are_not_reported_as_the_persons_words():
    notes = digest.recent_activity(
        [
            _event("user_message", text="ship it"),
            _event("user_message", text="<task-notification>\nbuild done\n</task-notification>"),
            _event("user_message", text="[Request interrupted by user]"),
            _event("user_message", text="This session is being continued from a previous conversation"),
            _event("user_message", text="<b> tags render wrong, please fix"),
        ]
    )

    assert notes == "person: ship it\nperson: <b> tags render wrong, please fix"


def test_the_last_word_is_the_start_of_the_latest_message_as_plain_short_text():
    events = [
        _event("assistant_message", text="old"),
        _event("assistant_message", text="## **Fixed** the `parser`\n\n- 12 tests pass\n- more detail"),
        _event("tool_call", tool_use_id="a", tool="Bash", input={}),
    ]

    assert digest.last_word(events) == "Fixed the parser 12 tests pass"
    assert len(digest.last_word([_event("assistant_message", text="w" * 900)])) == 200
    assert digest.last_word([_event("user_message", text="hi")]) is None


def test_a_session_waits_on_the_person_only_until_it_is_answered():
    ask = _event("tool_call", tool_use_id="q", tool="AskUserQuestion", input={"questions": [{"question": "Keep it?"}]})
    plan = _event("tool_call", tool_use_id="p", tool="ExitPlanMode", input={"plan": "x"})

    assert digest.waiting_on_person([ask]) == "Keep it?"
    assert digest.waiting_on_person([plan]) == "A plan is waiting for your approval"
    assert digest.waiting_on_person([ask, _event("tool_result", tool_use_id="q", content="yes")]) is None
    assert digest.waiting_on_person([ask, _event("user_message", text="never mind")]) is None
    assert digest.waiting_on_person([ask, _event("user_message", text="<task-notification>x")]) == "Keep it?"
    assert digest.waiting_on_person([_event("tool_call", tool_use_id="b", tool="Bash", input={})]) is None


@pytest.mark.asyncio
async def test_the_overview_is_told_how_many_sessions_there_are_and_given_no_example_count():
    api_client = _FakeApiClient(response_text="- ok")

    await digest.compose_cross_session_digest(_SAMPLE_SESSION_SUMMARIES, api_client=api_client)

    assert api_client.calls[0]["messages"][0]["content"].startswith("Active sessions: 2\n###")
    # An example such as "4 others running" gets copied into the answer.
    assert "others running" not in api_client.calls[0]["system"]


@pytest.mark.asyncio
async def test_a_summary_does_not_need_what_only_newer_pythons_have(monkeypatch):
    """`asyncio.timeout` came with Python 3.11; the companion supports 3.10."""
    monkeypatch.delattr(asyncio, "timeout")

    assert await digest.generate_digest(_SAMPLE_EVENTS, query_fn=_fake_query("Done.")) == "Done."
    assert await digest.compose_cross_session_digest([{"text": "x"}], query_fn=_fake_query("- app: done")) == "- app: done"
    api_client = _FakeApiClient(response_text="Done by the API.")
    assert await digest.generate_digest(_SAMPLE_EVENTS, api_client=api_client) == "Done by the API."
    assert await digest.generate_digest(_SAMPLE_EVENTS, query_fn=_fake_query("late", delay=5), timeout_seconds=0.01) is None


def _asked(text):
    return {"type": "user_message", "timestamp": "t", "data": {"text": text}}


def test_the_last_request_is_the_persons_own_and_whole():
    events = [_asked("first"), _asked("fix the parser\n\nand its tests"), *_SAMPLE_EVENTS]
    machine = [_asked("<system-reminder>note</system-reminder>"), _asked("  "), {"type": "user_message", "data": None}]

    assert digest.last_request([*events, *machine], max_chars=1000) == "fix the parser\n\nand its tests"
    assert digest.last_request(_SAMPLE_EVENTS, max_chars=1000) is None


def test_a_very_long_last_request_keeps_its_start_and_end():
    asked = digest.last_request([_asked("start " + "x" * 500 + " end")], max_chars=100)

    assert len(asked) < 120 and asked.startswith("start") and asked.endswith("end")
