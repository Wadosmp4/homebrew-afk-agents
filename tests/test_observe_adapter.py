"""Tests for companion/adapters/observe_adapter.py.

Uses a real filesystem transcript directory and a real Unix domain socket
(no mocks for the tail/socket boundary) - only the wall-clock polling
intervals are sped up for test speed.
"""
from __future__ import annotations

import asyncio
import os
import json
import socket
import uuid
from datetime import datetime

import pytest

from companion.adapters.observe_adapter import ObserveAdapter, _entrypoint_verdict

FAST_POLL = 0.01


def _short_socket_path() -> str:
    # AF_UNIX paths are capped at ~104 bytes on macOS/BSD - pytest's
    # tmp_path is nested too deep to use directly for the socket file
    # (though it's fine for the projects_dir, which is opened normally).
    return f"/tmp/rc-{uuid.uuid4().hex[:8]}.sock"


async def _wait_until(predicate, timeout: float = 2.0) -> None:
    async def _poll():
        while not predicate():
            await asyncio.sleep(0.005)

    await asyncio.wait_for(_poll(), timeout=timeout)


def _write_line(path, obj) -> None:
    with open(path, "a") as f:
        f.write(json.dumps(obj) + "\n")


@pytest.fixture
async def adapter(tmp_path):
    projects_dir = tmp_path / "projects"
    projects_dir.mkdir()
    socket_path = _short_socket_path()

    a = ObserveAdapter(
        projects_dir=str(projects_dir),
        socket_path=socket_path,
        watch_poll_interval=FAST_POLL,
        tail_poll_interval=FAST_POLL,
    )
    await a.start()
    yield a
    await a.stop()


def _send_hook(socket_path: str, event: str, payload: dict) -> dict:
    body = dict(payload)
    body["_hook_event"] = event
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.connect(socket_path)
        s.sendall(json.dumps(body).encode() + b"\n")
        s.shutdown(socket.SHUT_WR)
        data = b""
        while True:
            chunk = s.recv(4096)
            if not chunk:
                break
            data += chunk
    return json.loads(data.decode()) if data else {}


async def _send_hook_async(socket_path: str, event: str, payload: dict) -> dict:
    return await asyncio.to_thread(_send_hook, socket_path, event, payload)


@pytest.mark.asyncio
async def test_session_started_is_not_duplicated_when_both_hook_and_file_discovery_fire(adapter, tmp_path):
    """Regression test: a real session is normally noticed by *both* the
    SessionStart hook and the JSONL file watcher for the same session_id
    (hooks_installer.py registers SessionStart for every watched repo, and
    _watch_projects_dir independently discovers the new transcript file
    shortly after) - previously each path emitted its own session_started
    unconditionally, so every real session showed two "Session started"
    events in the mobile feed."""
    project_dir = tmp_path / "projects" / "my-repo"
    project_dir.mkdir()
    transcript = project_dir / "session-dup.jsonl"

    # Hook fires first (as it would in practice - SessionStart precedes
    # the first transcript write).
    await _send_hook_async(adapter.socket_path, "SessionStart", {"session_id": "session-dup"})
    events = adapter.subscribe("session-dup")
    started = await events.__anext__()
    assert started.type == "session_started"
    adapter.open_session("session-dup")

    # File discovery now also notices the same session.
    transcript.touch()
    await _wait_until(lambda: "session-dup" in adapter.discover_sessions())
    _write_line(
        transcript,
        {"type": "assistant", "message": {"role": "assistant", "content": [{"type": "text", "text": "hi"}]}},
    )

    # The next event must be the real content, not a second session_started.
    next_event = await events.__anext__()
    assert next_event.type == "assistant_message"


@pytest.mark.asyncio
async def test_content_events_are_not_forwarded_until_the_session_is_opened(adapter, tmp_path):
    """R: 'do not connect automatically to opened session, just show that
    it exists' - a discovered session's conversation content must not
    reach a phone that never asked to look at it. Only session_started/
    session_ended (the Sessions list's 'this exists' signal) forward
    unconditionally."""
    project_dir = tmp_path / "projects" / "my-repo"
    project_dir.mkdir()
    transcript = project_dir / "session-unopened.jsonl"
    transcript.touch()
    await _wait_until(lambda: "session-unopened" in adapter.discover_sessions())

    events = adapter.subscribe("session-unopened")
    started = await events.__anext__()
    assert started.type == "session_started"

    _write_line(
        transcript,
        {"type": "assistant", "message": {"role": "assistant", "content": [{"type": "text", "text": "should stay unforwarded"}]}},
    )
    await asyncio.sleep(FAST_POLL * 20)  # give the tail loop time to pick up and process the line
    # Never queued at all - checking the queue directly (rather than
    # racing events.__anext__() against a timeout) avoids cancelling the
    # subscribe() generator, which would leave it unusable afterward.
    assert adapter._sessions["session-unopened"].events.qsize() == 0

    # Opening now only surfaces *new* content from this point forward -
    # the earlier, unforwarded line never arrives.
    adapter.open_session("session-unopened")
    _write_line(
        transcript,
        {"type": "assistant", "message": {"role": "assistant", "content": [{"type": "text", "text": "after opening"}]}},
    )
    next_event = await events.__anext__()
    assert next_event.type == "assistant_message"
    assert next_event.data["text"] == "after opening"


@pytest.mark.asyncio
async def test_a_session_the_phone_opened_before_it_was_discovered_still_forwards(adapter, tmp_path):
    """The phone says a session is open on every reconnect, which can be before the daemon (just restarted) has found
    its transcript; once found, its content must reach the phone without another request."""
    adapter.open_session("session-early")
    project_dir = tmp_path / "projects" / "my-repo"
    project_dir.mkdir()
    transcript = project_dir / "session-early.jsonl"
    transcript.touch()
    await _wait_until(lambda: "session-early" in adapter.discover_sessions())
    events = adapter.subscribe("session-early")
    assert (await events.__anext__()).type == "session_started"

    _write_line(
        transcript,
        {"type": "assistant", "message": {"role": "assistant", "content": [{"type": "text", "text": "hello"}]}},
    )
    next_event = await asyncio.wait_for(events.__anext__(), timeout=5)
    assert next_event.type == "assistant_message"
    assert next_event.data["text"] == "hello"


@pytest.mark.asyncio
async def test_answers_to_a_request_are_forwarded_even_before_the_session_is_opened(adapter, tmp_path):
    """A digest, a file, a folder listing or a branch list is something the phone asked for, so dropping it because
    the session was never opened would leave the request unanswered."""
    project_dir = tmp_path / "projects" / "my-repo"
    project_dir.mkdir()
    (project_dir / "session-asked.jsonl").touch()
    await _wait_until(lambda: "session-asked" in adapter.discover_sessions())
    events = adapter.subscribe("session-asked")
    assert (await events.__anext__()).type == "session_started"

    for type_ in ("session_digest", "file_content", "project_files", "git_diff", "branches"):
        adapter.emit_custom("session-asked", type_)
        assert (await events.__anext__()).type == type_


@pytest.mark.asyncio
async def test_session_started_is_re_announced_with_cwd_once_known_even_if_unopened(adapter, tmp_path):
    """The Sessions list needs a project name (R: 'name would be good to
    have to differentiate') even before the phone opens the session - cwd
    isn't known at the original session_started (mere file discovery), so
    it rides a second, always-forwarded session_started instead."""
    project_dir = tmp_path / "projects" / "my-repo"
    project_dir.mkdir()
    transcript = project_dir / "session-named.jsonl"
    transcript.touch()
    await _wait_until(lambda: "session-named" in adapter.discover_sessions())

    events = adapter.subscribe("session-named")
    started = await events.__anext__()
    assert started.type == "session_started"
    assert started.data.get("cwd") is None

    _write_line(
        transcript,
        {"type": "user", "cwd": "/Users/x/my-repo", "message": {"role": "user", "content": "hi"}},
    )
    announced = await events.__anext__()
    assert announced.type == "session_started"
    assert announced.data["cwd"] == "/Users/x/my-repo"


@pytest.mark.asyncio
async def test_discovers_transcript_and_streams_normalized_events(adapter, tmp_path):
    project_dir = tmp_path / "projects" / "my-repo"
    project_dir.mkdir()
    transcript = project_dir / "session-abc.jsonl"
    transcript.touch()

    await _wait_until(lambda: "session-abc" in adapter.discover_sessions())

    events = adapter.subscribe("session-abc")
    started = await events.__anext__()
    assert started.type == "session_started"
    assert started.data["mode"] == "observe_only"  # U7 disables send/interrupt using this
    adapter.open_session("session-abc")  # R: content only forwards once opened

    _write_line(
        transcript,
        {"type": "assistant", "message": {"role": "assistant", "content": [{"type": "text", "text": "hi"}]}},
    )
    assistant_event = await events.__anext__()
    assert assistant_event.type == "assistant_message"
    assert assistant_event.data["text"] == "hi"

    _write_line(
        transcript,
        {"type": "user", "message": {"role": "user", "content": "what's up"}},
    )
    user_event = await events.__anext__()
    assert user_event.type == "user_message"
    assert user_event.data["text"] == "what's up"

    _write_line(
        transcript,
        {
            "type": "assistant",
            "message": {
                "role": "assistant",
                "content": [{"type": "tool_use", "id": "tool-1", "name": "Read", "input": {"path": "x.py"}}],
            },
        },
    )
    call_event = await events.__anext__()
    assert call_event.type == "tool_call"
    assert call_event.data["tool"] == "Read"

    _write_line(
        transcript,
        {
            "type": "user",
            "message": {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "tool-1", "content": "contents"}],
            },
        },
    )
    result_event = await events.__anext__()
    assert result_event.type == "tool_result"
    assert result_event.data["tool_use_id"] == "tool-1"


@pytest.mark.asyncio
async def test_the_end_of_a_turn_is_announced_from_the_transcript_once(adapter, tmp_path):
    """A session watched without the Stop hook must still report when a turn is over: its last assistant entry says
    stop_reason end_turn."""
    project_dir = tmp_path / "projects" / "my-repo"
    project_dir.mkdir()
    transcript = project_dir / "session-end.jsonl"
    transcript.touch()
    await _wait_until(lambda: "session-end" in adapter.discover_sessions())
    events = adapter.subscribe("session-end")
    await events.__anext__()  # session_started
    adapter.open_session("session-end")

    _write_line(transcript, {"type": "user", "message": {"role": "user", "content": "go"}})
    assert (await events.__anext__()).type == "user_message"
    _write_line(
        transcript,
        {
            "type": "assistant",
            "message": {
                "role": "assistant",
                "stop_reason": "tool_use",
                "content": [{"type": "tool_use", "id": "t1", "name": "Read", "input": {}}],
            },
        },
    )
    assert (await events.__anext__()).type == "tool_call"  # a step, not the end
    _write_line(
        transcript,
        {
            "type": "assistant",
            "message": {"role": "assistant", "stop_reason": "end_turn", "content": [{"type": "text", "text": "done"}]},
        },
    )
    assert (await events.__anext__()).type == "assistant_message"
    ended = await events.__anext__()
    assert (ended.type, ended.data["source"]) == ("waiting_for_input", "transcript")

    # The Stop hook for that same turn does not announce it again.
    await _send_hook_async(adapter.socket_path, "Stop", {"session_id": "session-end"})
    _write_line(transcript, {"type": "user", "message": {"role": "user", "content": "next"}})
    assert (await events.__anext__()).type == "user_message"


@pytest.mark.asyncio
async def test_a_subscription_outlives_an_error_and_ends_after_what_is_behind_the_end(adapter, tmp_path):
    """An error is a failed turn, and the session goes on. The end of the session is the end of the subscription, but the
    daemon may have added an event in answer to one just before it."""
    project_dir = tmp_path / "projects" / "my-repo"
    project_dir.mkdir()
    (project_dir / "session-abc.jsonl").touch()
    await _wait_until(lambda: "session-abc" in adapter.discover_sessions())
    session = adapter._sessions["session-abc"]
    session.emit("error", message="boom")
    session.emit("waiting_for_input", subtype="test")
    session.emit("session_ended", reason="completed")
    session.emit("session_digest", available=False)

    seen = await asyncio.wait_for(_types_until_the_end(adapter.subscribe("session-abc")), timeout=1)

    assert seen[-4:] == ["error", "waiting_for_input", "session_ended", "session_digest"]


async def _types_until_the_end(events) -> list[str]:
    return [event.type async for event in events]


@pytest.mark.asyncio
async def test_tool_result_duration_computed_from_entry_timestamps(adapter, tmp_path):
    """U9 (R14): unlike U3's SDK-owned session (a monotonic clock),
    duration here comes from the JSONL entries' own `timestamp` fields."""
    project_dir = tmp_path / "projects" / "my-repo"
    project_dir.mkdir()
    transcript = project_dir / "session-timed.jsonl"
    transcript.touch()
    await _wait_until(lambda: "session-timed" in adapter.discover_sessions())
    events = adapter.subscribe("session-timed")
    await events.__anext__()  # session_started
    adapter.open_session("session-timed")

    _write_line(
        transcript,
        {
            "type": "assistant",
            "timestamp": "2026-01-01T00:00:00.000Z",
            "message": {
                "role": "assistant",
                "content": [{"type": "tool_use", "id": "tool-1", "name": "Bash", "input": {"command": "pytest"}}],
            },
        },
    )
    await events.__anext__()  # tool_call

    _write_line(
        transcript,
        {
            "type": "user",
            "timestamp": "2026-01-01T00:00:02.500Z",
            "message": {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "tool-1", "content": "14 passed"}],
            },
        },
    )
    result_event = await events.__anext__()

    assert result_event.data["duration_ms"] == pytest.approx(2500, abs=1)


def _user(content, **fields) -> dict:
    return {"type": "user", "message": {"role": "user", "content": content}, **fields}


def _assistant(text, stop_reason=None, **fields) -> dict:
    content = [{"type": "text", "text": text}]
    return {"type": "assistant", "message": {"role": "assistant", "stop_reason": stop_reason, "content": content}, **fields}


async def _seen_in(tmp_path, agent, lines, *, opened=True) -> list[tuple[str, str]]:
    """What a watched session sends for these lines, as (type, text)."""
    transcript = tmp_path / "s1.jsonl"
    transcript.write_text("".join(json.dumps(line) + "\n" for line in lines))
    adapter = ObserveAdapter(
        projects_dir=str(tmp_path / "p"), codex_sessions_dir=str(tmp_path / "c"), socket_path=_short_socket_path(),
        tail_poll_interval=FAST_POLL,
    )
    session = adapter._get_or_create("s1", agent=agent)
    if opened:
        session.mark_opened()
    tail = asyncio.create_task(adapter._tail_file(transcript, session))
    await asyncio.sleep(FAST_POLL * 3)
    tail.cancel()
    sent = [session.events.get_nowait() for _ in range(session.events.qsize())]
    return [(e.type, e.data.get("text") or e.data.get("message")) for e in sent]


# The lines below have the shapes Claude Code 2.1.358 and Codex 0.147 write.


async def test_a_turn_stopped_in_the_terminal_is_over(tmp_path):
    stopped = _user([{"type": "text", "text": "[Request interrupted by user]"}])

    seen = await _seen_in(tmp_path, "claude", [_user("go"), _assistant("On it"), stopped])

    assert seen == [("user_message", "go"), ("assistant_message", "On it"), ("waiting_for_input", None)]


async def test_a_turn_the_api_refused_is_over(tmp_path):
    refused = _assistant("API Error: 400 no", "stop_sequence", isApiErrorMessage=True, error="unknown")

    seen = await _seen_in(tmp_path, "claude", [_user("go"), refused])

    assert seen == [("user_message", "go"), ("assistant_message", "API Error: 400 no"), ("waiting_for_input", None)]


async def test_an_answer_cut_at_the_token_limit_is_not_the_end_of_the_turn(tmp_path):
    """Claude Code tells Claude to go on, in words of its own that the user never typed."""
    go_on = _user("Output token limit hit. Resume directly", isMeta=True)
    lines = [_user("go"), _assistant("part one", "max_tokens"), go_on, _assistant("part two", "end_turn")]

    seen = await _seen_in(tmp_path, "claude", lines)

    assert seen == [
        ("user_message", "go"), ("assistant_message", "part one"), ("assistant_message", "part two"),
        ("waiting_for_input", None),
    ]


async def test_a_command_claude_code_carries_out_itself_starts_no_turn(tmp_path):
    lines = [
        _user("<local-command-caveat>The command below was run directly</local-command-caveat>", isMeta=True),
        _user("<command-name>/usage</command-name>\n<command-args></command-args>"),
        _user("<local-command-stdout>Set model</local-command-stdout>"),
    ]

    assert await _seen_in(tmp_path, "claude", lines) == []


@pytest.mark.parametrize("agent", ["claude", "codex"])
async def test_a_turn_stopped_at_the_computer_is_not_reported_to_someone_who_never_opened_the_session(tmp_path, agent):
    lines = {
        "claude": [_user("go"), _user([{"type": "text", "text": "[Request interrupted by user for tool use]"}])],
        "codex": [_codex_event("user_message", message="go"), _codex_event("turn_aborted", reason="interrupted")],
    }[agent]

    assert await _seen_in(tmp_path, agent, lines, opened=False) == []


def _codex_event(kind, **fields) -> dict:
    return {"type": "event_msg", "payload": {"type": kind, **fields}}


def _codex_message(role, text) -> dict:
    kind = "output_text" if role == "assistant" else "input_text"
    return {"type": "response_item", "payload": {"type": "message", "role": role, "content": [{"type": kind, "text": text}]}}


@pytest.mark.parametrize(
    "end, reported",
    [
        (_codex_event("task_complete", last_agent_message="done"), ("waiting_for_input", None)),
        (_codex_event("turn_aborted", reason="interrupted"), ("waiting_for_input", None)),
        (_codex_event("task_complete", error={"message": "bad request", "codex_error_info": "other"}), ("error", "bad request")),
    ],
)
async def test_a_watched_codex_turn_ends_and_shows_only_what_the_user_typed(tmp_path, end, reported):
    lines = [
        _codex_event("task_started", turn_id="t1"),
        _codex_message("developer", "<permissions instructions>"),
        _codex_message("user", "# AGENTS.md instructions for /repo"),
        _codex_message("user", "<environment_context>"),
        _codex_message("user", "fix it"),
        _codex_event("user_message", message="fix it", images=[]),
        _codex_event("agent_message", message="done"),
        _codex_message("assistant", "done"),
        end,
    ]

    seen = await _seen_in(tmp_path, "codex", lines)

    assert seen == [("user_message", "fix it"), ("assistant_message", "done"), reported]


@pytest.mark.parametrize("originator, watched", [("codex_python_sdk", False), ("codex-tui", True)])
async def test_a_codex_session_this_companion_runs_is_not_watched_as_well(tmp_path, originator, watched):
    codex_sessions_dir = tmp_path / "codex-sessions"
    day_dir, ts = _today_codex_day_dir(codex_sessions_dir)
    day_dir.mkdir(parents=True)
    adapter = ObserveAdapter(
        projects_dir=str(tmp_path / "p"), codex_sessions_dir=str(codex_sessions_dir), socket_path=_short_socket_path(),
        watch_poll_interval=FAST_POLL, tail_poll_interval=FAST_POLL,
    )
    await adapter.start()
    try:
        transcript = day_dir / f"rollout-{ts}-0199.jsonl"
        transcript.touch()  # its first line can come a moment after the file
        await asyncio.sleep(FAST_POLL * 5)
        assert adapter.discover_sessions() == []
        _begin_codex_transcript(transcript, originator)
        await asyncio.sleep(FAST_POLL * 10)
        assert adapter.discover_sessions() == ([transcript.stem] if watched else [])
    finally:
        await adapter.stop()


async def test_a_transcript_that_was_written_anew_and_shorter_is_followed_on(tmp_path):
    transcript = tmp_path / "s1.jsonl"
    transcript.write_text(json.dumps(_user("a long first message " * 20)) + "\n")
    adapter = ObserveAdapter(
        projects_dir=str(tmp_path / "p"), codex_sessions_dir=str(tmp_path / "c"), socket_path=_short_socket_path(),
        tail_poll_interval=FAST_POLL,
    )
    session = adapter._get_or_create("s1")
    session.mark_opened()
    tail = asyncio.create_task(adapter._tail_file(transcript, session, transcript.stat().st_size))
    try:
        await asyncio.sleep(FAST_POLL * 3)
        transcript.write_text(json.dumps(_user("kept")) + "\n")
        await asyncio.sleep(FAST_POLL * 5)
        _write_line(transcript, _user("next"))
        event = await asyncio.wait_for(session.events.get(), timeout=2)
    finally:
        tail.cancel()

    assert event.data["text"] == "next"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "agent, odd, said",
    [
        (
            "claude",
            [{"type": "note", "message": "plain text"}, ["a", "list"], {"type": "assistant", "message": {"content": [{"type": "text"}]}}],
            {"type": "assistant", "message": {"content": [{"type": "text", "text": "still here"}]}},
        ),
        (
            "codex",
            [{"type": "response_item", "payload": "plain text"}, ["a", "list"]],
            {
                "type": "response_item",
                "payload": {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "still here"}]},
            },
        ),
    ],
)
async def test_a_transcript_line_in_an_unknown_shape_is_left_out_and_the_watch_goes_on(tmp_path, caplog, agent, odd, said):
    transcript = tmp_path / "s1.jsonl"
    transcript.write_text("".join(json.dumps(line) + "\n" for line in odd))
    adapter = ObserveAdapter(
        projects_dir=str(tmp_path / "p"), codex_sessions_dir=str(tmp_path / "c"), socket_path=_short_socket_path(),
        tail_poll_interval=FAST_POLL,
    )
    session = adapter._get_or_create("s1", agent=agent)
    session.mark_opened()
    tail = asyncio.create_task(adapter._tail_file(transcript, session))
    try:
        await asyncio.sleep(FAST_POLL * 3)
        with open(transcript, "a") as f:
            f.write(json.dumps(said) + "\n")
        event = await asyncio.wait_for(session.events.get(), timeout=2)
    finally:
        tail.cancel()

    assert (event.type, event.data["text"]) == ("assistant_message", "still here")
    assert caplog.text.count("skipping a transcript line") == 1


@pytest.mark.asyncio
async def test_tool_result_without_a_matching_tool_call_has_no_duration(adapter, tmp_path):
    project_dir = tmp_path / "projects" / "my-repo"
    project_dir.mkdir()
    transcript = project_dir / "session-untimed.jsonl"
    transcript.touch()
    await _wait_until(lambda: "session-untimed" in adapter.discover_sessions())
    events = adapter.subscribe("session-untimed")
    await events.__anext__()  # session_started
    adapter.open_session("session-untimed")

    _write_line(
        transcript,
        {
            "type": "user",
            "timestamp": "2026-01-01T00:00:00.000Z",
            "message": {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "orphan-tool-use-id", "content": "x"}],
            },
        },
    )
    result_event = await events.__anext__()

    assert result_event.data["duration_ms"] is None


@pytest.mark.asyncio
async def test_large_tool_result_content_is_truncated(adapter, tmp_path):
    project_dir = tmp_path / "projects" / "my-repo"
    project_dir.mkdir()
    transcript = project_dir / "session-huge.jsonl"
    transcript.touch()
    await _wait_until(lambda: "session-huge" in adapter.discover_sessions())
    events = adapter.subscribe("session-huge")
    await events.__anext__()  # session_started
    adapter.open_session("session-huge")

    _write_line(
        transcript,
        {
            "type": "assistant",
            "message": {
                "role": "assistant",
                "content": [{"type": "tool_use", "id": "tool-1", "name": "Bash", "input": {"command": "pytest"}}],
            },
        },
    )
    await events.__anext__()  # tool_call

    huge_output = "PASS\n" * 5000
    _write_line(
        transcript,
        {
            "type": "user",
            "message": {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "tool-1", "content": huge_output}],
            },
        },
    )
    result_event = await events.__anext__()

    assert len(result_event.data["content"]) < len(huge_output)
    assert "truncated" in result_event.data["content"]


@pytest.mark.asyncio
async def test_concurrent_partial_write_does_not_double_emit_or_drop(adapter, tmp_path):
    project_dir = tmp_path / "projects" / "my-repo"
    project_dir.mkdir()
    transcript = project_dir / "session-partial.jsonl"
    transcript.touch()
    await _wait_until(lambda: "session-partial" in adapter.discover_sessions())
    events = adapter.subscribe("session-partial")
    await events.__anext__()  # session_started
    adapter.open_session("session-partial")

    line = json.dumps({"type": "assistant", "message": {"role": "assistant", "content": [{"type": "text", "text": "partial-safe"}]}})
    # Write in two chunks with no trailing newline on the first, simulating
    # a reader catching the file mid-write.
    with open(transcript, "a") as f:
        f.write(line[: len(line) // 2])
    await asyncio.sleep(FAST_POLL * 3)
    with open(transcript, "a") as f:
        f.write(line[len(line) // 2 :] + "\n")

    event = await asyncio.wait_for(events.__anext__(), timeout=2)
    assert event.type == "assistant_message"
    assert event.data["text"] == "partial-safe"


@pytest.mark.asyncio
async def test_permission_request_hook_round_trips_through_socket(adapter, tmp_path):
    project_dir = tmp_path / "projects" / "my-repo"
    project_dir.mkdir()
    transcript = project_dir / "session-perm.jsonl"
    transcript.touch()
    await _wait_until(lambda: "session-perm" in adapter.discover_sessions())
    events = adapter.subscribe("session-perm")
    await events.__anext__()  # session_started

    hook_task = asyncio.create_task(
        _send_hook_async(
            adapter.socket_path,
            "PermissionRequest",
            {"session_id": "session-perm", "tool_use_id": "tool-9", "tool_name": "Bash", "tool_input": {}},
        )
    )

    permission_event = await events.__anext__()
    assert permission_event.type == "permission_request"
    request_id = permission_event.data["request_id"]

    await adapter.respond_to_permission("session-perm", request_id, "allow")
    response = await asyncio.wait_for(hook_task, timeout=2)
    assert response["permissionDecision"] == "allow"


@pytest.mark.asyncio
async def test_respond_to_permission_emits_a_durable_resolution_event(adapter, tmp_path):
    """U1 (connection-resilience plan): parity with SDKAdapter - an
    observe-only session's manually-resolved permission is durable too,
    not only held in the answering phone's own memory."""
    project_dir = tmp_path / "projects" / "my-repo"
    project_dir.mkdir()
    transcript = project_dir / "session-perm-resolved.jsonl"
    transcript.touch()
    await _wait_until(lambda: "session-perm-resolved" in adapter.discover_sessions())
    events = adapter.subscribe("session-perm-resolved")
    await events.__anext__()  # session_started

    hook_task = asyncio.create_task(
        _send_hook_async(
            adapter.socket_path,
            "PermissionRequest",
            {"session_id": "session-perm-resolved", "tool_use_id": "tool-9", "tool_name": "Bash", "tool_input": {}},
        )
    )
    permission_event = await events.__anext__()
    assert permission_event.type == "permission_request"

    await adapter.respond_to_permission("session-perm-resolved", "tool-9", "allow")
    await asyncio.wait_for(hook_task, timeout=2)

    resolved_event = await asyncio.wait_for(events.__anext__(), timeout=2)
    assert resolved_event.type == "permission_resolved"
    assert resolved_event.data["request_id"] == "tool-9"
    assert resolved_event.data["decision"] == "allow"


@pytest.mark.asyncio
async def test_auto_approve_policy_allows_an_allowlisted_command_without_a_phone_round_trip(tmp_path):
    """A terminal-started session's PermissionRequest hook gets the same
    treatment as a phone-started one once the observed-session policy is
    enabled (ObserveAdapter(auto_approve=True)) - the hook response comes
    back "allow" immediately, with no respond_to_permission call needed,
    for a command companion/auto_approve.py's allowlist covers."""
    projects_dir = tmp_path / "projects"
    projects_dir.mkdir()
    project_dir = projects_dir / "my-repo"
    project_dir.mkdir()
    transcript = project_dir / "session-auto.jsonl"
    transcript.touch()

    a = ObserveAdapter(
        projects_dir=str(projects_dir),
        socket_path=_short_socket_path(),
        watch_poll_interval=FAST_POLL,
        tail_poll_interval=FAST_POLL,
        auto_approve=True,
    )
    await a.start()
    try:
        await _wait_until(lambda: "session-auto" in a.discover_sessions())
        events = a.subscribe("session-auto")
        await events.__anext__()  # session_started (no cwd yet)

        # Content written before start() is treated as pre-existing history
        # and skipped (see test_preexisting_transcript_content_is_not_replayed)
        # - the cwd-bearing line has to land after discovery, like any other
        # "new" transcript content, and re-announces session_started once
        # picked up (note_cwd_known).
        _write_line(transcript, {"type": "assistant", "cwd": str(project_dir), "message": {"role": "assistant", "content": []}})
        await _wait_until(lambda: a.get_cwd("session-auto") == str(project_dir))
        await events.__anext__()  # session_started (cwd now known)

        response = await _send_hook_async(
            a.socket_path,
            "PermissionRequest",
            {"session_id": "session-auto", "tool_use_id": "tool-1", "tool_name": "Bash", "tool_input": {"command": "git status"}},
        )
        assert response == {"permissionDecision": "allow", "permissionDecisionReason": ""}

        event = await events.__anext__()
        assert event.type == "permission_request"
        assert event.data["auto_approved"] is True
        assert event.data["judged_by"] == "policy"
    finally:
        await a.stop()


@pytest.mark.asyncio
async def test_auto_approve_policy_still_blocks_a_denylisted_command_for_observed_sessions(tmp_path):
    """The denylist wins for observed sessions too - git push always
    prompts, regardless of the observed-session auto_approve setting."""
    projects_dir = tmp_path / "projects"
    projects_dir.mkdir()
    project_dir = projects_dir / "my-repo"
    project_dir.mkdir()
    transcript = project_dir / "session-denylist.jsonl"
    transcript.touch()

    a = ObserveAdapter(
        projects_dir=str(projects_dir),
        socket_path=_short_socket_path(),
        watch_poll_interval=FAST_POLL,
        tail_poll_interval=FAST_POLL,
        auto_approve=True,
    )
    await a.start()
    try:
        await _wait_until(lambda: "session-denylist" in a.discover_sessions())
        events = a.subscribe("session-denylist")
        await events.__anext__()  # session_started

        hook_task = asyncio.create_task(
            _send_hook_async(
                a.socket_path,
                "PermissionRequest",
                {"session_id": "session-denylist", "tool_use_id": "tool-1", "tool_name": "Bash", "tool_input": {"command": "git push"}},
            )
        )
        permission_event = await events.__anext__()
        assert permission_event.type == "permission_request"
        assert "auto_approved" not in permission_event.data

        await a.respond_to_permission("session-denylist", "tool-1", "allow")
        response = await asyncio.wait_for(hook_task, timeout=2)
        assert response["permissionDecision"] == "allow"
    finally:
        await a.stop()


@pytest.mark.asyncio
async def test_auto_approve_off_by_default_still_prompts_for_observed_sessions(adapter, tmp_path):
    """The default ObserveAdapter() (as built by the `adapter` fixture,
    with no auto_approve kwarg) behaves exactly as before this feature -
    every permission request blocks on a phone response."""
    project_dir = tmp_path / "projects" / "my-repo"
    project_dir.mkdir()
    transcript = project_dir / "session-default.jsonl"
    transcript.touch()
    await _wait_until(lambda: "session-default" in adapter.discover_sessions())
    events = adapter.subscribe("session-default")
    await events.__anext__()  # session_started

    hook_task = asyncio.create_task(
        _send_hook_async(
            adapter.socket_path,
            "PermissionRequest",
            {"session_id": "session-default", "tool_use_id": "tool-1", "tool_name": "Bash", "tool_input": {"command": "pytest"}},
        )
    )
    permission_event = await events.__anext__()
    assert permission_event.type == "permission_request"
    assert "auto_approved" not in permission_event.data

    await adapter.respond_to_permission("session-default", "tool-1", "allow")
    await asyncio.wait_for(hook_task, timeout=2)


@pytest.mark.asyncio
async def test_a_denylisted_observed_session_command_goes_to_the_phone_even_with_auto_approve_on(tmp_path):
    projects_dir = tmp_path / "projects"
    projects_dir.mkdir()
    project_dir = projects_dir / "my-repo"
    project_dir.mkdir()
    transcript = project_dir / "session-llm-deny.jsonl"
    transcript.touch()

    a = ObserveAdapter(
        projects_dir=str(projects_dir),
        socket_path=_short_socket_path(),
        watch_poll_interval=FAST_POLL,
        tail_poll_interval=FAST_POLL,
        auto_approve=True,
    )
    await a.start()
    try:
        await _wait_until(lambda: "session-llm-deny" in a.discover_sessions())
        events = a.subscribe("session-llm-deny")
        await events.__anext__()  # session_started

        hook_task = asyncio.create_task(
            _send_hook_async(
                a.socket_path,
                "PermissionRequest",
                {"session_id": "session-llm-deny", "tool_use_id": "tool-1", "tool_name": "Bash", "tool_input": {"command": "git push"}},
            )
        )
        permission_event = await events.__anext__()
        assert permission_event.type == "permission_request"
        assert "auto_approved" not in permission_event.data

        await a.respond_to_permission("session-llm-deny", "tool-1", "allow")
        await asyncio.wait_for(hook_task, timeout=2)
    finally:
        await a.stop()


@pytest.mark.asyncio
async def test_auto_approve_never_resolves_a_structured_question(tmp_path):
    """AskUserQuestion must always fall through to the blocking
    human-prompt path, even with auto_approve on - "is this safe" is the
    wrong question for it (the real answer is the phone's chosen option,
    which only respond_to_permission can carry back). Auto-approving it
    would resolve the question with a bare allow before the phone ever
    chose."""
    projects_dir = tmp_path / "projects"
    projects_dir.mkdir()
    project_dir = projects_dir / "my-repo"
    project_dir.mkdir()
    transcript = project_dir / "session-question.jsonl"
    transcript.touch()

    a = ObserveAdapter(
        projects_dir=str(projects_dir),
        socket_path=_short_socket_path(),
        watch_poll_interval=FAST_POLL,
        tail_poll_interval=FAST_POLL,
        auto_approve=True,
    )
    await a.start()
    try:
        await _wait_until(lambda: "session-question" in a.discover_sessions())
        events = a.subscribe("session-question")
        await events.__anext__()  # session_started

        question_input = {
            "questions": [{"question": "Which files?", "options": [{"label": "Last commit"}, {"label": "Last 5"}]}]
        }
        hook_task = asyncio.create_task(
            _send_hook_async(
                a.socket_path,
                "PermissionRequest",
                {
                    "session_id": "session-question",
                    "tool_use_id": "tool-1",
                    "tool_name": "AskUserQuestion",
                    "tool_input": question_input,
                },
            )
        )

        permission_event = await events.__anext__()
        assert permission_event.type == "permission_request"
        assert "auto_approved" not in permission_event.data
        assert not hook_task.done()  # still blocked - not silently auto-resolved

        await a.respond_to_permission("session-question", "tool-1", "allow", message="Last commit")
        response = await asyncio.wait_for(hook_task, timeout=2)
        assert response == {"permissionDecision": "allow", "permissionDecisionReason": "Last commit"}
    finally:
        await a.stop()


@pytest.mark.asyncio
async def test_hook_for_unknown_session_is_rejected(adapter):
    response = await _send_hook_async(
        adapter.socket_path, "Stop", {"session_id": "no-such-session"}
    )
    assert response == {}
    assert "no-such-session" not in adapter.discover_sessions()


@pytest.mark.asyncio
async def test_send_message_and_interrupt_return_unsupported_result(adapter, tmp_path):
    project_dir = tmp_path / "projects" / "my-repo"
    project_dir.mkdir()
    (project_dir / "session-ro.jsonl").touch()
    await _wait_until(lambda: "session-ro" in adapter.discover_sessions())

    send_result = await adapter.send_message("session-ro", "hello")
    assert send_result.operation == "send_message"
    assert "not supported" in send_result.reason

    interrupt_result = await adapter.interrupt("session-ro")
    assert interrupt_result.operation == "interrupt"
    assert "not supported" in interrupt_result.reason

    compact_result = await adapter.compact("session-ro")
    assert compact_result.operation == "compact"
    assert "not supported" in compact_result.reason

    # U5: End Session isn't this phone's call to make for a session it's
    # only observing - server-side backstop alongside the mobile gate.
    disconnect_result = await adapter.disconnect("session-ro")
    assert disconnect_result.operation == "end_session"
    assert "not supported" in disconnect_result.reason


# --- Safeguards for watching the real ~/.claude/projects (not just test
# fixtures) - reproducing the CPU-storm incident at unit-test scale would
# mean tailing a real multi-MB history, so these instead assert the
# mechanism directly: existing content is skipped, old files are ignored,
# and the watched-session count is capped. -------------------------------


@pytest.mark.asyncio
async def test_preexisting_transcript_content_is_not_replayed(tmp_path):
    """Only new lines written after discovery show up - a transcript that
    already has megabytes of history by the time we notice it must not be
    read and emitted as if it just happened."""
    projects_dir = tmp_path / "projects"
    projects_dir.mkdir()
    project_dir = projects_dir / "my-repo"
    project_dir.mkdir()
    transcript = project_dir / "session-old-content.jsonl"
    _write_line(transcript, {"type": "assistant", "message": {"role": "assistant", "content": [{"type": "text", "text": "old, pre-existing turn"}]}})

    a = ObserveAdapter(projects_dir=str(projects_dir), socket_path=_short_socket_path(), watch_poll_interval=FAST_POLL, tail_poll_interval=FAST_POLL)
    await a.start()
    try:
        await _wait_until(lambda: "session-old-content" in a.discover_sessions())
        events = a.subscribe("session-old-content")
        started = await events.__anext__()
        assert started.type == "session_started"
        a.open_session("session-old-content")

        _write_line(transcript, {"type": "assistant", "message": {"role": "assistant", "content": [{"type": "text", "text": "new turn"}]}})
        new_event = await events.__anext__()
        assert new_event.type == "assistant_message"
        assert new_event.data["text"] == "new turn"
    finally:
        await a.stop()


@pytest.mark.asyncio
async def test_stale_transcript_is_never_watched(tmp_path):
    """A transcript untouched for longer than stale_after_seconds is old
    history, not a live session - real usage points this at ~/.claude/projects,
    which can hold months of dormant sessions across every project ever
    touched."""
    import os
    import time

    projects_dir = tmp_path / "projects"
    projects_dir.mkdir()
    project_dir = projects_dir / "my-repo"
    project_dir.mkdir()
    transcript = project_dir / "session-stale.jsonl"
    transcript.touch()
    old = time.time() - 1000
    os.utime(transcript, (old, old))

    a = ObserveAdapter(
        projects_dir=str(projects_dir),
        socket_path=_short_socket_path(),
        watch_poll_interval=FAST_POLL,
        tail_poll_interval=FAST_POLL,
        stale_after_seconds=500,
    )
    await a.start()
    try:
        await asyncio.sleep(FAST_POLL * 10)
        assert "session-stale" not in a.discover_sessions()
    finally:
        await a.stop()


@pytest.mark.asyncio
async def test_watched_session_count_is_capped(tmp_path):
    projects_dir = tmp_path / "projects"
    projects_dir.mkdir()
    project_dir = projects_dir / "my-repo"
    project_dir.mkdir()
    (project_dir / "session-a.jsonl").touch()
    (project_dir / "session-b.jsonl").touch()

    a = ObserveAdapter(
        projects_dir=str(projects_dir),
        socket_path=_short_socket_path(),
        watch_poll_interval=FAST_POLL,
        tail_poll_interval=FAST_POLL,
        max_watched_sessions=1,
    )
    await a.start()
    try:
        await _wait_until(lambda: len(a.discover_sessions()) >= 1)
        await asyncio.sleep(FAST_POLL * 10)
        assert len(a.discover_sessions()) == 1
    finally:
        await a.stop()


@pytest.mark.asyncio
async def test_a_session_left_idle_gives_its_place_to_a_newer_one(tmp_path, monkeypatch):
    """Sessions left open in a terminal must not fill the watch budget for good, or every newer session is skipped and
    never looked at again. One whose transcript has been quiet for the staleness window no longer holds a place, and a
    session turned away while the budget was full is watched as soon as there is room."""
    import time as real_time

    projects_dir = tmp_path / "projects"
    projects_dir.mkdir()
    project_dir = projects_dir / "my-repo"
    project_dir.mkdir()
    (project_dir / "session-a.jsonl").touch()

    a = ObserveAdapter(
        projects_dir=str(projects_dir),
        socket_path=_short_socket_path(),
        watch_poll_interval=FAST_POLL,
        tail_poll_interval=FAST_POLL,
        max_watched_sessions=1,
    )
    await a.start()
    try:
        await _wait_until(lambda: "session-a" in a.discover_sessions())
        (project_dir / "session-b.jsonl").touch()
        await asyncio.sleep(FAST_POLL * 10)
        assert a.discover_sessions() == ["session-a"]  # the budget is full, and a is still active

        # Seven hours on: a has been quiet since, b has just been written to.
        later = real_time.time() + 7 * 3600
        monkeypatch.setattr("companion.adapters.observe_adapter.time.time", lambda: later)
        os.utime(project_dir / "session-b.jsonl", (later, later))
        await _wait_until(lambda: "session-b" in a.discover_sessions())
    finally:
        await a.stop()


@pytest.mark.asyncio
async def test_a_session_from_a_client_not_in_required_entrypoints_is_never_watched(tmp_path):
    """~/.claude/projects is shared machine-wide across every client and
    project - required_entrypoints (R: 'give an ability to choose what
    clients to use') lets a session from an unrelated repo opened in a
    different client (e.g. the VS Code extension) stay out of the phone's
    Sessions list."""
    projects_dir = tmp_path / "projects"
    projects_dir.mkdir()
    project_dir = projects_dir / "other-repo"
    project_dir.mkdir()
    transcript = project_dir / "session-vscode.jsonl"
    _write_line(transcript, {"type": "user", "entrypoint": "claude-vscode", "cwd": str(project_dir)})

    a = ObserveAdapter(
        projects_dir=str(projects_dir),
        socket_path=_short_socket_path(),
        watch_poll_interval=FAST_POLL,
        tail_poll_interval=FAST_POLL,
        required_entrypoints=frozenset({"claude-desktop"}),
    )
    await a.start()
    try:
        await asyncio.sleep(FAST_POLL * 10)
        assert "session-vscode" not in a.discover_sessions()
    finally:
        await a.stop()


@pytest.mark.asyncio
async def test_a_transcript_that_has_not_named_its_client_yet_is_looked_at_again(tmp_path):
    """A transcript can start with bookkeeping lines and only name its client (`entrypoint`) with the first message;
    turning it away for good at that point hid the session for as long as the daemon ran."""
    projects_dir = tmp_path / "projects"
    project_dir = projects_dir / "my-repo"
    project_dir.mkdir(parents=True)
    transcript = project_dir / "session-late.jsonl"
    _write_line(transcript, {"type": "queue-operation", "operation": "enqueue"})

    a = ObserveAdapter(
        projects_dir=str(projects_dir),
        socket_path=_short_socket_path(),
        watch_poll_interval=FAST_POLL,
        tail_poll_interval=FAST_POLL,
        required_entrypoints=frozenset({"claude-desktop"}),
    )
    await a.start()
    try:
        await asyncio.sleep(FAST_POLL * 10)
        assert "session-late" not in a.discover_sessions()

        _write_line(transcript, {"type": "user", "entrypoint": "claude-desktop", "cwd": str(project_dir)})
        await _wait_until(lambda: "session-late" in a.discover_sessions())
    finally:
        await a.stop()


def test_the_entrypoint_verdict_comes_from_one_read_of_the_file(tmp_path):
    transcript = tmp_path / "session.jsonl"
    wanted = frozenset({"claude-desktop"})
    _write_line(transcript, {"type": "queue-operation"})
    assert _entrypoint_verdict(transcript, wanted) == "unknown"
    _write_line(transcript, {"type": "user", "entrypoint": "claude-vscode"})
    assert _entrypoint_verdict(transcript, wanted) == "mismatch"
    _write_line(transcript, {"type": "user", "entrypoint": "claude-desktop"})
    assert _entrypoint_verdict(transcript, wanted) == "match"
    assert _entrypoint_verdict(tmp_path / "missing.jsonl", wanted) == "mismatch"


@pytest.mark.asyncio
async def test_a_transcript_from_another_client_stays_turned_away_once_it_has_said_so(tmp_path):
    projects_dir = tmp_path / "projects"
    project_dir = projects_dir / "my-repo"
    project_dir.mkdir(parents=True)
    transcript = project_dir / "session-code.jsonl"
    _write_line(transcript, {"type": "user", "entrypoint": "claude-vscode", "cwd": str(project_dir)})

    a = ObserveAdapter(
        projects_dir=str(projects_dir),
        socket_path=_short_socket_path(),
        watch_poll_interval=FAST_POLL,
        tail_poll_interval=FAST_POLL,
        required_entrypoints=frozenset({"claude-desktop"}),
    )
    await a.start()
    try:
        await asyncio.sleep(FAST_POLL * 10)
        assert "session-code" not in a.discover_sessions()
        assert a._known_transcripts  # decided once, not read again on every poll
    finally:
        await a.stop()


@pytest.mark.asyncio
async def test_a_session_matching_one_of_several_required_entrypoints_is_watched(tmp_path):
    projects_dir = tmp_path / "projects"
    projects_dir.mkdir()
    project_dir = projects_dir / "my-repo"
    project_dir.mkdir()
    transcript = project_dir / "session-desktop.jsonl"
    _write_line(transcript, {"type": "user", "entrypoint": "claude-desktop", "cwd": str(project_dir)})

    a = ObserveAdapter(
        projects_dir=str(projects_dir),
        socket_path=_short_socket_path(),
        watch_poll_interval=FAST_POLL,
        tail_poll_interval=FAST_POLL,
        required_entrypoints=frozenset({"claude-desktop", "claude-vscode"}),
    )
    await a.start()
    try:
        await _wait_until(lambda: "session-desktop" in a.discover_sessions())
    finally:
        await a.stop()


@pytest.mark.asyncio
async def test_no_required_entrypoints_means_no_filtering(tmp_path):
    projects_dir = tmp_path / "projects"
    projects_dir.mkdir()
    project_dir = projects_dir / "my-repo"
    project_dir.mkdir()
    transcript = project_dir / "session-anything.jsonl"
    _write_line(transcript, {"type": "user", "entrypoint": "sdk-ts", "cwd": str(project_dir)})

    a = ObserveAdapter(
        projects_dir=str(projects_dir),
        socket_path=_short_socket_path(),
        watch_poll_interval=FAST_POLL,
        tail_poll_interval=FAST_POLL,
    )
    await a.start()
    try:
        await _wait_until(lambda: "session-anything" in a.discover_sessions())
    finally:
        await a.stop()


@pytest.mark.asyncio
async def test_set_required_entrypoints_changes_filtering_for_transcripts_discovered_after(tmp_path):
    projects_dir = tmp_path / "projects"
    projects_dir.mkdir()
    project_dir = projects_dir / "my-repo"
    project_dir.mkdir()

    a = ObserveAdapter(
        projects_dir=str(projects_dir),
        socket_path=_short_socket_path(),
        watch_poll_interval=FAST_POLL,
        tail_poll_interval=FAST_POLL,
        required_entrypoints=frozenset({"claude-desktop"}),
    )
    await a.start()
    try:
        assert a.get_required_entrypoints() == frozenset({"claude-desktop"})
        a.set_required_entrypoints(frozenset({"claude-vscode"}))
        assert a.get_required_entrypoints() == frozenset({"claude-vscode"})

        transcript = project_dir / "session-vscode.jsonl"
        _write_line(transcript, {"type": "user", "entrypoint": "claude-vscode", "cwd": str(project_dir)})
        await _wait_until(lambda: "session-vscode" in a.discover_sessions())
    finally:
        await a.stop()


@pytest.mark.asyncio
async def test_is_active_reflects_a_discovered_sessions_live_state(adapter, tmp_path):
    project_dir = tmp_path / "projects" / "my-repo"
    project_dir.mkdir()
    (project_dir / "session-a.jsonl").touch()
    await _wait_until(lambda: "session-a" in adapter.discover_sessions())

    assert adapter.is_active("session-a") is True

    await _send_hook_async(adapter.socket_path, "SessionEnd", {"session_id": "session-a"})

    assert adapter.is_active("session-a") is False


def test_is_active_for_unknown_session_returns_none(adapter):
    assert adapter.is_active("no-such-session") is None


@pytest.mark.asyncio
async def test_set_session_auto_approve_overrides_a_specific_sessions_snapshotted_state(adapter, tmp_path):
    """The per-session override lets the phone flip a single already-
    discovered session's behavior without touching the adapter-wide
    default or any other session - see ObserveAdapter.set_session_auto_approve."""
    project_dir = tmp_path / "projects" / "my-repo"
    project_dir.mkdir()
    (project_dir / "session-a.jsonl").touch()
    await _wait_until(lambda: "session-a" in adapter.discover_sessions())

    session = adapter._sessions["session-a"]
    assert session.auto_approve is False  # snapshotted from the adapter default (False)

    assert adapter.set_session_auto_approve("session-a", auto_approve=True) is True
    assert session.auto_approve is True


@pytest.mark.asyncio
async def test_set_session_auto_approve_none_leaves_that_field_untouched(adapter, tmp_path):
    project_dir = tmp_path / "projects" / "my-repo"
    project_dir.mkdir()
    (project_dir / "session-b.jsonl").touch()
    await _wait_until(lambda: "session-b" in adapter.discover_sessions())

    session = adapter._sessions["session-b"]
    adapter.set_session_auto_approve("session-b", auto_approve=True)
    assert session.auto_approve is True

    # None leaves it at its current value - same convention as daemon.py's set_auto_approve_settings.
    adapter.set_session_auto_approve("session-b", auto_approve=None)
    assert session.auto_approve is True


@pytest.mark.asyncio
async def test_set_session_auto_approve_only_affects_the_targeted_session(adapter, tmp_path):
    project_dir = tmp_path / "projects" / "my-repo"
    project_dir.mkdir()
    (project_dir / "session-c.jsonl").touch()
    (project_dir / "session-d.jsonl").touch()
    await _wait_until(lambda: "session-c" in adapter.discover_sessions() and "session-d" in adapter.discover_sessions())

    adapter.set_session_auto_approve("session-c", auto_approve=True)
    assert adapter._sessions["session-c"].auto_approve is True
    assert adapter._sessions["session-d"].auto_approve is False


@pytest.mark.asyncio
async def test_set_session_auto_approve_for_unknown_session_returns_false_without_raising(adapter):
    assert adapter.set_session_auto_approve("no-such-session", auto_approve=True) is False


@pytest.mark.asyncio
async def test_set_session_auto_approve_emits_a_confirmation_event_once_opened(adapter, tmp_path):
    """The confirmation event only reaches the phone once the session is
    opened (same forwarding rule as any other non-lifecycle event, see
    _ObserveSession.emit) - matches the real mobile flow, where the
    per-session toggle only appears inside an already-opened session."""
    project_dir = tmp_path / "projects" / "my-repo"
    project_dir.mkdir()
    (project_dir / "session-e.jsonl").touch()
    await _wait_until(lambda: "session-e" in adapter.discover_sessions())

    events = adapter.subscribe("session-e")
    started = await events.__anext__()
    assert started.type == "session_started"
    adapter.open_session("session-e")

    adapter.set_session_auto_approve("session-e", auto_approve=True)
    confirm = await events.__anext__()
    assert confirm.type == "session_auto_approve"
    assert confirm.data == {"auto_approve": True}


# --- U6 (Codex agent integration plan): observe-only Codex discovery -------
#
# A Codex session started outside the app (e.g. in a terminal) writes its
# transcript to ~/.codex/sessions/YYYY/MM/DD/rollout-<timestamp>-<uuid>.jsonl
# - structurally analogous to Claude Code's own ~/.claude/projects/*/*.jsonl,
# one directory level deeper for the year/month/day nesting. These tests use
# the same tmp_path fixture-directory-injection convention as the
# projects_dir tests above, via the new codex_sessions_dir constructor param.


def _begin_codex_transcript(path, originator="some_client") -> None:
    """The first line of every Codex transcript, which names the program that ran the session."""
    _write_line(path, {"type": "session_meta", "payload": {"originator": originator}})


def _today_codex_day_dir(codex_sessions_dir):
    """Code-review fix: _codex_candidate_date_dirs() (observe_adapter.py)
    only globs a trailing window from *today* - a hardcoded past-dated
    fixture would silently fall outside that window and start failing
    these tests on some future run with no code change involved.
    Computing "today" here keeps the fixture inside the watched window
    regardless of when the suite actually runs."""
    today = datetime.now().date()
    day_dir = codex_sessions_dir / today.strftime("%Y") / today.strftime("%m") / today.strftime("%d")
    timestamp = today.strftime("%Y-%m-%dT12-00-00")
    return day_dir, timestamp


@pytest.mark.asyncio
async def test_discovers_a_codex_rollout_transcript_and_tags_it_agent_codex(tmp_path):
    """R12/KTD5: an externally-started Codex session is discoverable the
    same way an externally-started Claude Code session already is - surfaced
    by discover_sessions() and tagged agent="codex" on its session_started
    event, mirroring how the live CodexAdapter tags its own sessions (see
    codex_adapter.py), for consistency with the mobile agent badge that
    reads this field."""
    projects_dir = tmp_path / "projects"
    projects_dir.mkdir()
    codex_sessions_dir = tmp_path / "codex-sessions"
    day_dir, ts = _today_codex_day_dir(codex_sessions_dir)
    day_dir.mkdir(parents=True)
    transcript = day_dir / f"rollout-{ts}-abc123.jsonl"
    _begin_codex_transcript(transcript)

    a = ObserveAdapter(
        projects_dir=str(projects_dir),
        codex_sessions_dir=str(codex_sessions_dir),
        socket_path=_short_socket_path(),
        watch_poll_interval=FAST_POLL,
        tail_poll_interval=FAST_POLL,
    )
    await a.start()
    try:
        session_id = f"rollout-{ts}-abc123"
        await _wait_until(lambda: session_id in a.discover_sessions())

        events = a.subscribe(session_id)
        started = await events.__anext__()
        assert started.type == "session_started"
        assert started.data["agent"] == "codex"
        assert started.data["mode"] == "observe_only"
    finally:
        await a.stop()


@pytest.mark.asyncio
async def test_codex_session_content_normalizes_user_and_assistant_messages(tmp_path):
    projects_dir = tmp_path / "projects"
    projects_dir.mkdir()
    codex_sessions_dir = tmp_path / "codex-sessions"
    day_dir, ts = _today_codex_day_dir(codex_sessions_dir)
    day_dir.mkdir(parents=True)
    transcript = day_dir / f"rollout-{ts}-def456.jsonl"
    _begin_codex_transcript(transcript)

    a = ObserveAdapter(
        projects_dir=str(projects_dir),
        codex_sessions_dir=str(codex_sessions_dir),
        socket_path=_short_socket_path(),
        watch_poll_interval=FAST_POLL,
        tail_poll_interval=FAST_POLL,
    )
    await a.start()
    try:
        session_id = f"rollout-{ts}-def456"
        await _wait_until(lambda: session_id in a.discover_sessions())

        events = a.subscribe(session_id)
        started = await events.__anext__()
        assert started.type == "session_started"
        a.open_session(session_id)

        _write_line(transcript, {"type": "session_meta", "payload": {"cwd": "/Users/x/codex-repo"}})
        announced = await events.__anext__()
        assert announced.type == "session_started"
        assert announced.data["cwd"] == "/Users/x/codex-repo"
        assert announced.data["agent"] == "codex"

        _write_line(
            transcript,
            {"type": "event_msg", "payload": {"type": "user_message", "message": "hi"}},
        )
        user_event = await events.__anext__()
        assert user_event.type == "user_message"
        assert user_event.data["text"] == "hi"

        _write_line(
            transcript,
            {"type": "response_item", "payload": {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "hello there"}]}},
        )
        assistant_event = await events.__anext__()
        assert assistant_event.type == "assistant_message"
        assert assistant_event.data["text"] == "hello there"

        _write_line(
            transcript,
            {"type": "response_item", "payload": {"type": "function_call", "call_id": "call-1", "name": "shell", "arguments": {"command": "ls"}}},
        )
        call_event = await events.__anext__()
        assert call_event.type == "tool_call"
        assert call_event.data["tool"] == "shell"

        _write_line(
            transcript,
            {"type": "response_item", "payload": {"type": "function_call_output", "call_id": "call-1", "output": "file.txt"}},
        )
        result_event = await events.__anext__()
        assert result_event.type == "tool_result"
        assert result_event.data["tool_use_id"] == "call-1"
    finally:
        await a.stop()


@pytest.mark.asyncio
async def test_claude_code_and_codex_discovery_coexist_without_interfering(tmp_path):
    """Regression test: the Codex watch (codex_sessions_dir) is a second
    root watched alongside the existing ~/.claude/projects watch, not a
    replacement for it - both a Claude Code transcript and a Codex rollout
    transcript, dropped at the same time, must each be discovered and
    tagged correctly (Claude sessions carry no `agent` field at all, same
    as before this unit; only Codex sessions get agent="codex")."""
    projects_dir = tmp_path / "projects"
    projects_dir.mkdir()
    project_dir = projects_dir / "my-repo"
    project_dir.mkdir()
    claude_transcript = project_dir / "session-claude-1.jsonl"
    claude_transcript.touch()

    codex_sessions_dir = tmp_path / "codex-sessions"
    day_dir, ts = _today_codex_day_dir(codex_sessions_dir)
    day_dir.mkdir(parents=True)
    codex_transcript = day_dir / f"rollout-{ts}-ghi789.jsonl"
    _begin_codex_transcript(codex_transcript)

    a = ObserveAdapter(
        projects_dir=str(projects_dir),
        codex_sessions_dir=str(codex_sessions_dir),
        socket_path=_short_socket_path(),
        watch_poll_interval=FAST_POLL,
        tail_poll_interval=FAST_POLL,
    )
    await a.start()
    try:
        claude_session_id = "session-claude-1"
        codex_session_id = f"rollout-{ts}-ghi789"
        await _wait_until(
            lambda: claude_session_id in a.discover_sessions() and codex_session_id in a.discover_sessions()
        )

        claude_events = a.subscribe(claude_session_id)
        claude_started = await claude_events.__anext__()
        assert claude_started.type == "session_started"
        assert "agent" not in claude_started.data or claude_started.data["agent"] is None

        codex_events = a.subscribe(codex_session_id)
        codex_started = await codex_events.__anext__()
        assert codex_started.type == "session_started"
        assert codex_started.data["agent"] == "codex"

        # Content still flows correctly for the pre-existing Claude path too.
        a.open_session(claude_session_id)
        _write_line(
            claude_transcript,
            {"type": "assistant", "message": {"role": "assistant", "content": [{"type": "text", "text": "still works"}]}},
        )
        claude_content = await claude_events.__anext__()
        assert claude_content.type == "assistant_message"
        assert claude_content.data["text"] == "still works"
    finally:
        await a.stop()


@pytest.mark.asyncio
async def test_a_codex_transcript_from_yesterday_is_still_discovered(tmp_path):
    """Code-review finding: the days_back>0 branch of
    _codex_candidate_date_dirs() (observe_adapter.py) - which is what makes
    a transcript from a day other than today discoverable at all - was
    previously only exercised by calendar accident (a hardcoded fixture
    date happening to land at offset=1), never deliberately. This pins the
    behavior down directly: a transcript dated yesterday, well within the
    default 6-hour staleness window's 2-day glob margin, must still be
    found."""
    from datetime import timedelta

    projects_dir = tmp_path / "projects"
    projects_dir.mkdir()
    codex_sessions_dir = tmp_path / "codex-sessions"
    yesterday = datetime.now().date() - timedelta(days=1)
    day_dir = codex_sessions_dir / yesterday.strftime("%Y") / yesterday.strftime("%m") / yesterday.strftime("%d")
    day_dir.mkdir(parents=True)
    ts = yesterday.strftime("%Y-%m-%dT23-59-00")
    transcript = day_dir / f"rollout-{ts}-jkl012.jsonl"
    _begin_codex_transcript(transcript)

    a = ObserveAdapter(
        projects_dir=str(projects_dir),
        codex_sessions_dir=str(codex_sessions_dir),
        socket_path=_short_socket_path(),
        watch_poll_interval=FAST_POLL,
        tail_poll_interval=FAST_POLL,
    )
    await a.start()
    try:
        session_id = f"rollout-{ts}-jkl012"
        await _wait_until(lambda: session_id in a.discover_sessions())

        events = a.subscribe(session_id)
        started = await events.__anext__()
        assert started.type == "session_started"
        assert started.data["agent"] == "codex"
    finally:
        await a.stop()


@pytest.mark.asyncio
async def test_a_full_claude_budget_does_not_starve_codex_discovery(tmp_path):
    """Code-review finding: before this fix, both roots shared one
    _max_watched_sessions counter, Claude-first - a burst of Claude
    transcripts alone could fill the whole cap and permanently (until
    restart) block every Codex candidate from ever being watched. Each
    agent must get its own independent budget of the same size an
    existing Claude-only user already had."""
    projects_dir = tmp_path / "projects"
    projects_dir.mkdir()
    project_dir = projects_dir / "my-repo"
    project_dir.mkdir()
    (project_dir / "session-a.jsonl").touch()
    (project_dir / "session-b.jsonl").touch()

    codex_sessions_dir = tmp_path / "codex-sessions"
    day_dir, ts = _today_codex_day_dir(codex_sessions_dir)
    day_dir.mkdir(parents=True)
    _begin_codex_transcript(day_dir / f"rollout-{ts}-mno345.jsonl")

    a = ObserveAdapter(
        projects_dir=str(projects_dir),
        codex_sessions_dir=str(codex_sessions_dir),
        socket_path=_short_socket_path(),
        watch_poll_interval=FAST_POLL,
        tail_poll_interval=FAST_POLL,
        max_watched_sessions=1,
    )
    await a.start()
    try:
        codex_session_id = f"rollout-{ts}-mno345"
        # A full Claude budget (max_watched_sessions=1, two Claude
        # candidates competing for it) must not block the Codex session
        # from also being watched under its own separate budget.
        await _wait_until(lambda: codex_session_id in a.discover_sessions())
        await asyncio.sleep(FAST_POLL * 10)
        claude_watched = [s for s in a.discover_sessions() if s.startswith("session-")]
        assert len(claude_watched) == 1
        assert codex_session_id in a.discover_sessions()
    finally:
        await a.stop()


# --- Code-review fixes (2026-08 audit) ------------------------------------


@pytest.mark.asyncio
async def test_watch_loop_survives_an_exception_mid_scan_and_keeps_discovering_later(tmp_path, monkeypatch):
    """P1 fix: _watch_projects_dir previously had no exception handling at
    all, unlike every other background loop in this codebase (read_loop,
    _drive_turn, _tail_file). Any unexpected error (a transient OSError, a
    weird filename, a disk hiccup) killed the task silently and
    permanently - no new sessions would ever be discovered again until a
    full daemon restart, with no log line to explain why."""
    projects_dir = tmp_path / "projects"
    projects_dir.mkdir()
    project_dir = projects_dir / "my-repo"
    project_dir.mkdir()

    a = ObserveAdapter(
        projects_dir=str(projects_dir),
        socket_path=_short_socket_path(),
        watch_poll_interval=FAST_POLL,
        tail_poll_interval=FAST_POLL,
    )

    real_list = a._list_candidate_transcripts
    calls = {"n": 0}

    def flaky_list():
        calls["n"] += 1
        if calls["n"] == 1:
            raise OSError("disk hiccup")
        return real_list()

    monkeypatch.setattr(a, "_list_candidate_transcripts", flaky_list)

    await a.start()
    try:
        await _wait_until(lambda: calls["n"] >= 1)
        # The loop must still be alive after that first failing pass - a
        # transcript created afterward is still discovered on a later poll.
        (project_dir / "session-after-error.jsonl").touch()
        await _wait_until(lambda: "session-after-error" in a.discover_sessions())
        assert not a._watch_task.done()
    finally:
        await a.stop()


@pytest.mark.asyncio
async def test_ended_sessions_no_longer_count_toward_the_watched_cap(tmp_path):
    """P1 fix: _watched_count_for_agent previously counted every session
    ever created for an agent, ended or not, turning max_watched_sessions
    into a lifetime cap per agent instead of a concurrent-session cap -
    once enough terminal sessions had ever finished for an agent, every
    subsequent real session for that agent was silently skipped forever."""
    projects_dir = tmp_path / "projects"
    projects_dir.mkdir()
    project_dir = projects_dir / "my-repo"
    project_dir.mkdir()
    (project_dir / "session-a.jsonl").touch()

    socket_path = _short_socket_path()
    a = ObserveAdapter(
        projects_dir=str(projects_dir),
        socket_path=socket_path,
        watch_poll_interval=FAST_POLL,
        tail_poll_interval=FAST_POLL,
        max_watched_sessions=1,
    )
    await a.start()
    try:
        await _wait_until(lambda: "session-a" in a.discover_sessions())

        # End it the same way a real terminal session closing does.
        await _send_hook_async(socket_path, "SessionEnd", {"session_id": "session-a"})
        await _wait_until(lambda: a.is_active("session-a") is False)

        # A fresh session should now fit within the same cap of 1 - the
        # already-ended one must not still be occupying the budget.
        (project_dir / "session-b.jsonl").touch()
        await _wait_until(lambda: "session-b" in a.discover_sessions())
    finally:
        await a.stop()


@pytest.mark.asyncio
async def test_session_end_denies_a_pending_permission_request_instead_of_hanging_forever(adapter, tmp_path):
    """P2 fix: a pending permission-request Future was never resolved when
    the session it belonged to ended, unlike SDKAdapter/CodexAdapter's own
    disconnect paths (both explicitly walk pending requests and deny them
    before tearing down). A PermissionRequest hook call blocking on `await
    future` was left permanently suspended if the observed session ended
    before the phone answered, leaking the real CLI's hook script forever."""
    project_dir = tmp_path / "projects" / "my-repo"
    project_dir.mkdir()
    transcript = project_dir / "session-end-pending.jsonl"
    transcript.touch()
    await _wait_until(lambda: "session-end-pending" in adapter.discover_sessions())
    events = adapter.subscribe("session-end-pending")
    await events.__anext__()  # session_started

    hook_task = asyncio.create_task(
        _send_hook_async(
            adapter.socket_path,
            "PermissionRequest",
            {"session_id": "session-end-pending", "tool_use_id": "tool-9", "tool_name": "Bash", "tool_input": {}},
        )
    )
    permission_event = await events.__anext__()
    assert permission_event.type == "permission_request"

    await _send_hook_async(adapter.socket_path, "SessionEnd", {"session_id": "session-end-pending"})

    response = await asyncio.wait_for(hook_task, timeout=2)
    assert response["permissionDecision"] == "deny"


@pytest.mark.asyncio
async def test_adapter_stop_denies_any_still_pending_permission_request(tmp_path):
    """Same P2 fix as the session-end case above, for the other trigger
    named in the audit: the whole adapter shutting down (daemon stop)
    while a permission request is still unanswered must not leave it
    hanging either."""
    projects_dir = tmp_path / "projects"
    projects_dir.mkdir()
    project_dir = projects_dir / "my-repo"
    project_dir.mkdir()
    (project_dir / "session-stop-pending.jsonl").touch()

    socket_path = _short_socket_path()
    a = ObserveAdapter(
        projects_dir=str(projects_dir),
        socket_path=socket_path,
        watch_poll_interval=FAST_POLL,
        tail_poll_interval=FAST_POLL,
    )
    await a.start()
    await _wait_until(lambda: "session-stop-pending" in a.discover_sessions())
    events = a.subscribe("session-stop-pending")
    await events.__anext__()  # session_started

    hook_task = asyncio.create_task(
        _send_hook_async(
            socket_path,
            "PermissionRequest",
            {"session_id": "session-stop-pending", "tool_use_id": "tool-9", "tool_name": "Bash", "tool_input": {}},
        )
    )
    permission_event = await events.__anext__()
    assert permission_event.type == "permission_request"

    await a.stop()

    response = await asyncio.wait_for(hook_task, timeout=2)
    assert response["permissionDecision"] == "deny"


@pytest.mark.asyncio
async def test_a_dispatch_hook_failure_is_logged_and_still_returns_the_fallback_response(adapter, monkeypatch, caplog):
    """P3 fix: _handle_hook_connection previously wrapped _dispatch_hook in
    only try/finally - a failure inside it sent the hook script a bare {}
    (no permissionDecision, same as today) but then propagated unhandled
    with no application-level log line at all."""
    async def boom(payload):
        raise RuntimeError("dispatch exploded")

    monkeypatch.setattr(adapter, "_dispatch_hook", boom)
    caplog.set_level("ERROR")

    response = await _send_hook_async(adapter.socket_path, "SessionStart", {"session_id": "whatever"})

    assert response == {}
    assert "dispatch exploded" in caplog.text


def _said(text: str, **fields) -> dict:
    return {"type": "assistant", "cwd": "/repo", "message": {"role": "assistant", "content": [{"type": "text", "text": text}]}, **fields}


def _queued(adapter, session_id) -> list:
    queue, events = adapter._sessions[session_id].events, []
    while not queue.empty():
        events.append(queue.get_nowait())
    return events


async def _running_adapter(tmp_path, **options):
    (tmp_path / "projects" / "repo").mkdir(parents=True, exist_ok=True)
    adapter = ObserveAdapter(
        projects_dir=str(tmp_path / "projects"), socket_path=_short_socket_path(), watch_poll_interval=FAST_POLL,
        tail_poll_interval=FAST_POLL, stale_check_interval=FAST_POLL, **options,
    )
    await adapter.start()
    return adapter


async def test_a_session_picked_up_again_after_a_day_shows_from_there_on(tmp_path):
    transcript = tmp_path / "projects" / "repo" / "yesterday.jsonl"
    transcript.parent.mkdir(parents=True)
    _write_line(transcript, _said("from yesterday"))
    os.utime(transcript, (1, 1))
    adapter = await _running_adapter(tmp_path)
    try:
        await _wait_until(lambda: transcript in adapter._stale)
        adapter.open_session("yesterday")
        await asyncio.sleep(FAST_POLL * 5)
        assert adapter.discover_sessions() == []

        _write_line(transcript, _said("back again"))
        await _wait_until(lambda: "yesterday" in adapter.discover_sessions())
        texts = []

        def arrived():
            texts.extend(e.data["text"] for e in _queued(adapter, "yesterday") if e.type == "assistant_message")
            return bool(texts)

        await _wait_until(arrived)
        assert texts == ["back again"]
    finally:
        await adapter.stop()


async def test_with_more_sessions_than_places_the_latest_are_watched(tmp_path):
    folder = tmp_path / "projects" / "repo"
    folder.mkdir(parents=True)
    now = datetime.now().timestamp()
    for age, name in enumerate(["z-newest", "m-middle", "a-oldest"]):
        _write_line(folder / f"{name}.jsonl", _said("hi"))
        os.utime(folder / f"{name}.jsonl", (now - age * 60, now - age * 60))
    adapter = await _running_adapter(tmp_path, max_watched_sessions=2)
    try:
        await _wait_until(lambda: len(adapter.discover_sessions()) == 2)
        assert set(adapter.discover_sessions()) == {"z-newest", "m-middle"}
    finally:
        await adapter.stop()


async def test_a_deleted_transcript_ends_its_session_without_an_error(adapter, tmp_path):
    folder = tmp_path / "projects" / "repo"
    folder.mkdir()
    _write_line(folder / "gone.jsonl", _said("hi"))
    await _wait_until(lambda: "gone" in adapter.discover_sessions())
    session = adapter._sessions["gone"]
    os.remove(folder / "gone.jsonl")
    await asyncio.wait_for(session.tail_task, timeout=2)

    events = _queued(adapter, "gone")
    assert "error" not in [e.type for e in events]
    # "disconnected" is an end that notifies nobody.
    assert [e.data["reason"] for e in events if e.type == "session_ended"] == ["disconnected"]


async def test_a_large_transcript_that_appears_whole_does_not_hold_up_everything_else(adapter, tmp_path):
    folder = tmp_path / "projects" / "repo"
    folder.mkdir()
    line = json.dumps(_said("x" * 900)) + "\n"
    whole = folder / "fork.tmp"
    whole.write_text(line * 12_000)  # about 12 MB
    await _wait_until(lambda: adapter._initial_scan_done)  # what is there before it counts as old
    longest, running = 0.0, True

    async def feel_the_loop():
        nonlocal longest
        loop = asyncio.get_running_loop()
        while running:
            before = loop.time()
            await asyncio.sleep(0.001)
            longest = max(longest, loop.time() - before)

    feeling = asyncio.create_task(feel_the_loop())
    adapter.open_session("fork")
    whole.rename(folder / "fork.jsonl")
    await _wait_until(
        lambda: "fork" in adapter._sessions and adapter._sessions["fork"].events.qsize() >= 12_000, timeout=20
    )
    running = False
    await feeling
    # Read in one go this took over a second at a time, growing with the square of the size.
    assert longest < 0.5


async def test_a_session_another_adapter_runs_is_let_go(adapter, tmp_path):
    folder = tmp_path / "projects" / "repo"
    folder.mkdir()
    _write_line(folder / "ours.jsonl", _said("hi"))
    await _wait_until(lambda: "ours" in adapter.discover_sessions())
    adapter.forget("ours")
    _write_line(folder / "ours.jsonl", _said("more"))
    await asyncio.sleep(FAST_POLL * 10)
    assert adapter.discover_sessions() == []
