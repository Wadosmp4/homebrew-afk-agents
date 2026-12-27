"""Tests for companion/adapters/observe_adapter.py, with real transcript files and a real Unix socket. Only the polling
is faster than in the daemon."""
from __future__ import annotations

import asyncio
import json
import os
import time
import uuid
from datetime import datetime
from typing import Optional

import pytest

from companion import session_registry
from companion.adapters.observe_adapter import (
    _ENTRYPOINT_SCAN_BYTES,
    KNOWN_ENTRYPOINTS,
    ObserveAdapter,
    _entrypoint_verdict,
)
from companion.config import OBSERVED_BY_DEFAULT
from companion.history import BY_REQUEST
from companion.keyring import event_header

FAST_POLL = 0.01


def _short_socket_path() -> str:
    # AF_UNIX paths are capped at about 104 bytes on macOS and BSD, and pytest's tmp_path is longer than that.
    return f"/tmp/rc-{uuid.uuid4().hex[:8]}.sock"


async def _wait_until(predicate, timeout: float = 2.0) -> None:
    async def _poll():
        while not predicate():
            await asyncio.sleep(0.005)

    await asyncio.wait_for(_poll(), timeout=timeout)


async def _start(adapter: ObserveAdapter) -> None:
    """Starts it and waits for its first scan, which takes what it finds for history: a file made while that scan still
    runs, as on a slow computer, would have its first lines passed over."""
    await adapter.start()
    await _wait_until(lambda: adapter._initial_scan_done, timeout=10.0)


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
    await _start(a)
    yield a
    await a.stop()


@pytest.mark.asyncio
async def test_content_events_are_not_forwarded_until_the_session_is_opened(adapter, tmp_path):
    """Every session on the computer is announced, but its conversation goes only to a phone that has opened it."""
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
    await asyncio.sleep(FAST_POLL * 20)  # long enough for the line to be read
    # Look at the queue itself: a time-out on the subscription would end it, and it is needed below.
    assert adapter._sessions["session-unopened"].events.qsize() == 0

    # From here on new content arrives. The line from before does not.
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
    """The list on the phone names a session by its folder, which the transcript tells only with its first message. So
    session_started goes out again then, also for a session nobody has opened."""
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
    assert started.data["mode"] == "observe_only"  # the phone offers no Send or Stop for this mode
    adapter.open_session("session-abc")  # content is sent only from here on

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
    assert (await events.__anext__()).data["title"] == "what's up"  # announced again, now that it has a name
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
    assert [(await events.__anext__()).type for _ in range(2)] == ["session_started", "user_message"]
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

    _write_line(transcript, {"type": "user", "message": {"role": "user", "content": "next"}})
    assert (await events.__anext__()).type == "user_message"


@pytest.mark.asyncio
async def test_a_subscription_outlives_an_error_and_ends_after_what_is_behind_the_end(adapter, tmp_path):
    """An error is a failed turn, and the session goes on. The end of the session is the end of the subscription, but
    the daemon may have added an event in answer to one just before it."""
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
    """The transcript can be read long after the fact, so the times in it count, not the clock here."""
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


async def _seen_in(tmp_path, agent, lines, *, opened=True, **options) -> list[tuple[str, str]]:
    """What a watched session sends for these lines, as (type, text), apart from saying that it exists."""
    transcript = tmp_path / "s1.jsonl"
    transcript.write_text("".join(json.dumps(line) + "\n" for line in lines))
    adapter = ObserveAdapter(
        projects_dir=str(tmp_path / "p"), codex_sessions_dir=str(tmp_path / "c"), socket_path=_short_socket_path(),
        tail_poll_interval=FAST_POLL, **options,
    )
    session = adapter._get_or_create("s1", agent=agent)
    if opened:
        session.mark_opened()
    tail = asyncio.create_task(adapter._tail_file(transcript, session))
    await asyncio.sleep(FAST_POLL * 3)
    tail.cancel()
    sent = [session.events.get_nowait() for _ in range(session.events.qsize())]
    return [(e.type, e.data.get("text") or e.data.get("message")) for e in sent if e.type != "session_started"]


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


async def test_what_the_person_said_behind_a_reminder_of_the_app_is_sent(tmp_path):
    """Claude Desktop puts what Claude should know in front of a first message, in the same text."""
    reminder = "<system-reminder>\nYou run in the desktop app.\n</system-reminder>\n\n"
    lines = [_user(f"{reminder}go"), _user(reminder), _user([{"type": "text", "text": f"{reminder}and the tests"}])]

    assert await _seen_in(tmp_path, "claude", lines) == [("user_message", "go"), ("user_message", "and the tests")]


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
    await _start(adapter)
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
    session.name = (BY_REQUEST, "a long first message")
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
    # The first part has no newline, like a file read in the middle of a write.
    with open(transcript, "a") as f:
        f.write(line[: len(line) // 2])
    await asyncio.sleep(FAST_POLL * 3)
    with open(transcript, "a") as f:
        f.write(line[len(line) // 2 :] + "\n")

    event = await asyncio.wait_for(events.__anext__(), timeout=2)
    assert event.type == "assistant_message"
    assert event.data["text"] == "partial-safe"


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

    # The phone offers no End Session here either; this answers one that asks all the same.
    disconnect_result = await adapter.disconnect("session-ro")
    assert disconnect_result.operation == "end_session"
    assert "not supported" in disconnect_result.reason


# --- Limits on what is watched ----------------------------------------------
# ~/.claude/projects can hold months of transcripts, and following them all keeps the processor busy for minutes. So old
# content is skipped, old files are left alone, and only so many sessions are watched at once.


@pytest.mark.asyncio
async def test_preexisting_transcript_content_is_not_replayed(tmp_path):
    """What was written before the daemon started is history, and must not reach the phone as if it had just
    happened."""
    projects_dir = tmp_path / "projects"
    projects_dir.mkdir()
    project_dir = projects_dir / "my-repo"
    project_dir.mkdir()
    transcript = project_dir / "session-old-content.jsonl"
    _write_line(transcript, {"type": "assistant", "message": {"role": "assistant", "content": [{"type": "text", "text": "old, pre-existing turn"}]}})

    a = ObserveAdapter(projects_dir=str(projects_dir), socket_path=_short_socket_path(), watch_poll_interval=FAST_POLL, tail_poll_interval=FAST_POLL)
    await _start(a)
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
    """The folder holds every session ever run on the computer, and only the recent ones can still be going."""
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
    await _start(a)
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
    await _start(a)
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
    await _start(a)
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
    """Every Claude Code client on the computer writes to the same folder, and the person chooses which ones to see on
    the phone."""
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
    await _start(a)
    try:
        await asyncio.sleep(FAST_POLL * 10)
        assert "session-vscode" not in a.discover_sessions()
    finally:
        await a.stop()


@pytest.mark.asyncio
async def test_a_transcript_that_has_not_named_its_client_yet_is_looked_at_again(tmp_path):
    """A transcript can start with bookkeeping lines and name its client (`entrypoint`) only with the first message.
    Turned away for good before that, the session would never show on the phone."""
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
    await _start(a)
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
    await _start(a)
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
    await _start(a)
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
    await _start(a)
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
    await _start(a)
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

    (project_dir / "session-a.jsonl").unlink()

    await _wait_until(lambda: adapter.is_active("session-a") is False)


def test_is_active_for_unknown_session_returns_none(adapter):
    assert adapter.is_active("no-such-session") is None


# --- Codex sessions started outside the app ---------------------------------
# Codex writes its transcripts to ~/.codex/sessions/YYYY/MM/DD/rollout-<timestamp>-<uuid>.jsonl.


def _begin_codex_transcript(path, originator="some_client") -> None:
    """The first line of every Codex transcript, which names the program that ran the session."""
    _write_line(path, {"type": "session_meta", "payload": {"originator": originator}})


def _today_codex_day_dir(codex_sessions_dir):
    """Today's folder, because only the last few days are searched: a fixed date would fall out of them one day."""
    today = datetime.now().date()
    day_dir = codex_sessions_dir / today.strftime("%Y") / today.strftime("%m") / today.strftime("%d")
    timestamp = today.strftime("%Y-%m-%dT12-00-00")
    return day_dir, timestamp


@pytest.mark.asyncio
async def test_discovers_a_codex_rollout_transcript_and_tags_it_agent_codex(tmp_path):
    """The phone shows which agent a session belongs to from this field, for its own Codex sessions and for observed
    ones alike."""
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
    await _start(a)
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
    await _start(a)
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
        assert (await events.__anext__()).data["title"] == "hi"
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
    """Both folders are watched at once. A Claude session carries no `agent`; only a Codex one does."""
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
    await _start(a)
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

        # And the Claude session's content still arrives.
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
    """A session started before midnight stays in the folder of that day."""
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
    await _start(a)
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
    """Each agent has its own limit. With a shared one, many Claude sessions would leave no place for any Codex
    session."""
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
    await _start(a)
    try:
        codex_session_id = f"rollout-{ts}-mno345"
        # Two Claude sessions compete for the one Claude place, and the Codex session has its own.
        await _wait_until(lambda: codex_session_id in a.discover_sessions())
        await asyncio.sleep(FAST_POLL * 10)
        claude_watched = [s for s in a.discover_sessions() if s.startswith("session-")]
        assert len(claude_watched) == 1
        assert codex_session_id in a.discover_sessions()
    finally:
        await a.stop()


# --- Faults, and the end of a session ---------------------------------------


@pytest.mark.asyncio
async def test_watch_loop_survives_an_exception_mid_scan_and_keeps_discovering_later(tmp_path, monkeypatch):
    """A passing error, such as a file that cannot be read, must not end the watching: no new session would show on the
    phone until the daemon was started again."""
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

    await _start(a)
    try:
        await _wait_until(lambda: calls["n"] >= 1)
        # A transcript made after the error is found.
        (project_dir / "session-after-error.jsonl").touch()
        await _wait_until(lambda: "session-after-error" in a.discover_sessions())
        assert not a._watch_task.done()
    finally:
        await a.stop()


@pytest.mark.asyncio
async def test_ended_sessions_no_longer_count_toward_the_watched_cap(tmp_path):
    """The limit is on sessions at the same time. If ended ones counted, no new session would be watched once enough of
    them had finished."""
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
    await _start(a)
    try:
        await _wait_until(lambda: "session-a" in a.discover_sessions())

        # As when it is deleted.
        (project_dir / "session-a.jsonl").unlink()
        await _wait_until(lambda: a.is_active("session-a") is False)

        # Its place is free for the next one.
        (project_dir / "session-b.jsonl").touch()
        await _wait_until(lambda: "session-b" in a.discover_sessions())
    finally:
        await a.stop()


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
    await _start(adapter)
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


def _texts(events) -> list[str]:
    return [e.data["text"] for e in events if e.type == "assistant_message"]


def _aged(path, minutes: float) -> None:
    then = datetime.now().timestamp() - minutes * 60
    os.utime(path, (then, then))


async def test_a_session_in_use_is_watched_although_quiet_ones_came_first(tmp_path):
    folder = tmp_path / "projects" / "repo"
    folder.mkdir(parents=True)
    for name in ("finished-1", "finished-2", "finished-3"):
        _write_line(folder / f"{name}.jsonl", _said("done"))
        _aged(folder / f"{name}.jsonl", 60)
    adapter = await _running_adapter(tmp_path, max_watched_sessions=2)
    try:
        await _wait_until(lambda: len(adapter.discover_sessions()) == 3)
        _write_line(folder / "just-begun.jsonl", _said("hi"))
        await _wait_until(lambda: "just-begun" in adapter.discover_sessions())
        # The others are not dropped for it: one that goes on shows again.
        adapter.open_session("finished-1")
        _write_line(folder / "finished-1.jsonl", _said("on again"))
        await _wait_until(lambda: "on again" in _texts(_queued(adapter, "finished-1")))
    finally:
        await adapter.stop()


async def test_the_log_says_once_that_sessions_are_left_out_and_names_no_old_ones(tmp_path, caplog):
    folder = tmp_path / "projects" / "repo"
    folder.mkdir(parents=True)
    for i in range(4):
        _write_line(folder / f"in-use-{i}.jsonl", _said("hi"))
        _write_line(folder / f"old-{i}.jsonl", _said("hi"))
        _aged(folder / f"old-{i}.jsonl", 60 * 24 * 30)
    with caplog.at_level("INFO", logger="companion.adapters.observe_adapter"):
        adapter = await _running_adapter(tmp_path, max_watched_sessions=2)
        try:
            await asyncio.sleep(FAST_POLL * 10)
            assert len(adapter.discover_sessions()) == 2
            # The old ones wait for no place, so nothing looks at them on every pass.
            assert sorted(path.stem for path in adapter._undecided) == sorted(
                {f"in-use-{i}" for i in range(4)} - set(adapter.discover_sessions())
            )
        finally:
            await adapter.stop()
    assert len([r for r in caplog.records if "not shown" in r.getMessage()]) == 1
    assert "old-" not in caplog.text


@pytest.mark.parametrize("chosen", [frozenset(), frozenset({"sdk-py"})])
async def test_a_session_this_companion_has_run_itself_is_never_watched(tmp_path, chosen):
    """After a restart nothing but the registry tells that it is one. Watched, it would take no more messages from the
    phone, and a message is what brings it back."""
    folder = tmp_path / "projects" / "repo"
    folder.mkdir(parents=True)
    registry = str(tmp_path / "registry.db")
    session_registry.upsert_session("ours", cwd="/repo", model=None, permission_mode=None, path=registry)
    for name in ("ours", "of-a-script"):
        _write_line(folder / f"{name}.jsonl", _said("hi", entrypoint="sdk-py"))
    adapter = await _running_adapter(tmp_path, required_entrypoints=chosen, session_registry_path=registry)
    try:
        await _wait_until(lambda: "of-a-script" in adapter.discover_sessions())
        _write_line(folder / "ours.jsonl", _said("more", entrypoint="sdk-py"))
        await asyncio.sleep(FAST_POLL * 10)
        assert adapter.discover_sessions() == ["of-a-script"]
    finally:
        await adapter.stop()


async def test_sessions_in_a_terminal_can_be_chosen_alone(tmp_path):
    assert "cli" in KNOWN_ENTRYPOINTS
    folder = tmp_path / "projects" / "repo"
    folder.mkdir(parents=True)
    for client in ("cli", "claude-desktop"):
        _write_line(folder / f"{client}.jsonl", _said("hi", entrypoint=client))
    adapter = await _running_adapter(tmp_path, required_entrypoints=frozenset({"cli"}))
    try:
        await asyncio.sleep(FAST_POLL * 10)
        assert adapter.discover_sessions() == ["cli"]
    finally:
        await adapter.stop()


@pytest.mark.parametrize("client, watched", [("claude-desktop", True), ("claude-vscode", False)])
async def test_a_first_message_with_a_picture_does_not_hide_which_client_wrote_it(tmp_path, client, watched):
    adapter = await _running_adapter(tmp_path, required_entrypoints=frozenset({"claude-desktop"}))
    transcript = tmp_path / "projects" / "repo" / "picture.jsonl"
    picture = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "A" * 300_000}}
    # As Claude Code writes it: the client after the message.
    line = json.dumps({"type": "user", "message": {"role": "user", "content": [picture]}, "entrypoint": client}) + "\n"
    try:
        # Half of the line first: a large one is not there in one piece.
        with open(transcript, "a") as f:
            f.write(line[:200_000])
        await asyncio.sleep(FAST_POLL * 5)
        assert adapter.discover_sessions() == []
        with open(transcript, "a") as f:
            f.write(line[200_000:])
        await asyncio.sleep(FAST_POLL * 10)
        assert adapter.discover_sessions() == (["picture"] if watched else [])
    finally:
        await adapter.stop()


def test_a_client_named_across_two_blocks_of_the_file_is_found(tmp_path):
    transcript = tmp_path / "session.jsonl"
    named = '"entrypoint": "claude-desktop"'
    for cut in range(1, len(named)):
        transcript.write_text("x" * (_ENTRYPOINT_SCAN_BYTES - cut) + named + "\n")
        assert _entrypoint_verdict(transcript, frozenset({"claude-desktop"})) == "match"


@pytest.mark.parametrize("agent", ["claude", "codex"])
async def test_a_session_that_was_there_before_the_companion_has_its_folder_at_once(tmp_path, agent):
    """It may not write again for hours, and until then its files, changes and name would be missing on the phone."""
    if agent == "claude":
        transcript = tmp_path / "projects" / "repo" / "quiet.jsonl"
        lines = [_said("hi", cwd="/repo"), _said("moved", cwd="/repo/worktree"), {"type": "last-prompt"}]
        folder = "/repo/worktree"
    else:
        day, stamp = _today_codex_day_dir(tmp_path / "codex")
        transcript = day / f"rollout-{stamp}-quiet.jsonl"
        lines = [{"type": "session_meta", "payload": {"originator": "codex_cli", "cwd": "/codex-repo"}}, {"type": "event_msg"}]
        folder = "/codex-repo"
    transcript.parent.mkdir(parents=True)
    for line in lines:
        _write_line(transcript, line)
    adapter = await _running_adapter(tmp_path, codex_sessions_dir=str(tmp_path / "codex"))
    try:
        await _wait_until(lambda: transcript.stem in adapter.discover_sessions())
        assert adapter.get_cwd(transcript.stem) == folder
        assert [(e.type, e.data["cwd"]) for e in _queued(adapter, transcript.stem)] == [("session_started", folder)]
    finally:
        await adapter.stop()


def _turn(n: int, ended: bool = True) -> list[dict]:
    end = {"role": "assistant", "content": [{"type": "text", "text": f"answer {n}"}], "stop_reason": "end_turn" if ended else None}
    return [{"type": "user", "cwd": "/repo", "message": {"role": "user", "content": f"question {n}"}}, {"type": "assistant", "message": end}]


@pytest.mark.parametrize("last_turn_ended", [True, False])
async def test_an_earlier_conversation_in_a_new_transcript_is_not_announced_turn_by_turn(adapter, tmp_path, last_turn_ended):
    """A forked session begins with everything that was said before. Each end of a turn is a notification."""
    folder = tmp_path / "projects" / "repo"
    folder.mkdir()
    adapter.open_session("fork")
    whole = folder / "fork.tmp"
    for n in range(5):
        for line in _turn(n, ended=n < 4 or last_turn_ended):
            _write_line(whole, line)
    whole.rename(folder / "fork.jsonl")
    await _wait_until(lambda: "fork" in adapter.discover_sessions() and not adapter._sessions["fork"].catching_up)
    events = _queued(adapter, "fork")
    assert _texts(events) == [f"answer {n}" for n in range(5)]  # for someone who has it open nothing is left out
    assert [e.type for e in events].count("waiting_for_input") == int(last_turn_ended)

    for line in _turn(5):
        _write_line(folder / "fork.jsonl", line)
    await _wait_until(lambda: "waiting_for_input" in [e.type for e in _queued(adapter, "fork")])


async def test_choosing_another_client_shows_its_running_sessions(tmp_path):
    folder = tmp_path / "projects" / "repo"
    folder.mkdir(parents=True)
    _write_line(folder / "editor.jsonl", _said("before", entrypoint="claude-vscode"))
    adapter = await _running_adapter(tmp_path, required_entrypoints=frozenset({"claude-desktop"}))
    try:
        await _wait_until(lambda: folder / "editor.jsonl" in adapter._other_clients)
        adapter.open_session("editor")
        adapter.set_required_entrypoints(frozenset({"claude-desktop", "claude-vscode"}))
        await _wait_until(lambda: "editor" in adapter.discover_sessions())
        _write_line(folder / "editor.jsonl", _said("after", entrypoint="claude-vscode"))
        events = []

        def arrived():
            events.extend(_queued(adapter, "editor"))
            return bool(_texts(events))

        await _wait_until(arrived)
        assert _texts(events) == ["after"]
    finally:
        await adapter.stop()


async def test_a_folder_in_which_no_file_came_or_went_is_not_listed_again(tmp_path, monkeypatch):
    folder = tmp_path / "projects" / "repo"
    folder.mkdir(parents=True)
    _write_line(folder / "first.jsonl", _said("hi"))
    _aged(folder, 5)
    listed = []
    listdir = os.listdir
    monkeypatch.setattr(
        "companion.adapters.observe_adapter.os.listdir", lambda path: listed.append(str(path)) or listdir(path)
    )
    adapter = await _running_adapter(tmp_path)
    try:
        await _wait_until(lambda: "first" in adapter.discover_sessions())
        await asyncio.sleep(FAST_POLL * 10)
        assert listed.count(str(folder)) == 1
        _write_line(folder / "second.jsonl", _said("hi"))
        await _wait_until(lambda: "second" in adapter.discover_sessions())
    finally:
        await adapter.stop()


async def test_a_session_nobody_has_used_for_hours_is_no_longer_read_until_it_goes_on(tmp_path):
    folder = tmp_path / "projects" / "repo"
    folder.mkdir(parents=True)
    for name in ("resumed", "deleted"):
        _write_line(folder / f"{name}.jsonl", _said("before"))
    adapter = await _running_adapter(tmp_path)
    try:
        await _wait_until(lambda: len(adapter.discover_sessions()) == 2)
        adapter.open_session("resumed")
        for name in ("resumed", "deleted"):
            with open(folder / f"{name}.jsonl", "a") as f:
                f.write(json.dumps(_said("half a line"))[:20])
            await asyncio.sleep(FAST_POLL * 5)
            _aged(folder / f"{name}.jsonl", 60 * 24)
            adapter._sessions[name].last_activity -= 24 * 3600
        await _wait_until(lambda: all(s.tail_task.done() for s in adapter._sessions.values()))

        with open(folder / "resumed.jsonl", "a") as f:
            f.write(json.dumps(_said("half a line"))[20:] + "\n")
        (folder / "deleted.jsonl").unlink()
        await _wait_until(lambda: adapter.is_active("deleted") is False)
        events = []

        def arrived():
            events.extend(_queued(adapter, "resumed"))
            return bool(_texts(events))

        await _wait_until(arrived)
        assert _texts(events) == ["half a line"]
        assert [e.type for e in events].count("session_started") == 1
    finally:
        await adapter.stop()


# As the daemon sets it up on a computer whose owner has chosen nothing.
BY_DEFAULT = {"required_entrypoints": frozenset(OBSERVED_BY_DEFAULT)}


def _asked_when_last_used(seconds: Optional[float]):
    async def last_input() -> Optional[float]:
        return seconds

    return last_input


# Someone has asked for alerts and is not at the computer.
ALERTS = {**BY_DEFAULT, "done_alerts": True, "last_input": _asked_when_last_used(3600.0), "work_poll_interval": FAST_POLL}


def _alerts(events) -> list[str]:
    """The notifications the events earn."""
    pushes = [event_header(e.type, e.data)[2] for e in events]
    return [push for push in pushes if push is not None]


async def _turn_in(folder, name: str, client: str, said: str = "done") -> None:
    _write_line(folder / f"{name}.jsonl", _user("go", entrypoint=client, cwd="/repo"))
    _write_line(folder / f"{name}.jsonl", _assistant(said, "end_turn", entrypoint=client))


async def _three_turns(adapter, folder, client: str, wanted: int) -> list:
    """What is sent of three turns, of which the last two are in a session someone has opened: that is to read it."""
    events = []
    for turn in range(1, 4):
        await _turn_in(folder, "s1", client)
        await _wait_until(lambda: "s1" in adapter.discover_sessions())
        await _wait_until(
            lambda turn=turn: events.extend(_queued(adapter, "s1"))
            or ([e.type for e in events].count("waiting_for_input"), len(_alerts(events))) == (turn, turn * wanted)
        )
        adapter.open_session("s1")
    await asyncio.sleep(FAST_POLL * 5)
    return events + _queued(adapter, "s1")


@pytest.mark.parametrize("client", OBSERVED_BY_DEFAULT)
async def test_claude_being_done_is_an_alert_only_for_whoever_asked_for_that(tmp_path, client):
    folder = tmp_path / "projects" / "repo"
    asked = []

    async def last_input():
        asked.append(1)
        return 3600.0

    adapter = await _running_adapter(tmp_path, last_input=last_input, **BY_DEFAULT)
    try:
        assert _alerts(await _three_turns(adapter, folder, client, 0)) == []
        assert asked == [], "nobody looks who is at the computer for an alert that is not wanted"
    finally:
        await adapter.stop()
    (folder / "s1.jsonl").unlink()

    adapter = await _running_adapter(tmp_path, **ALERTS)
    try:
        # One for each turn, under the setting that a chat started on the phone goes by.
        assert _alerts(await _three_turns(adapter, folder, client, 1)) == ["waiting_for_input"] * 3
    finally:
        await adapter.stop()


@pytest.mark.parametrize("wanted", [False, True])
async def test_the_switch_is_for_codex_in_a_terminal_too(tmp_path, wanted):
    day, stamp = _today_codex_day_dir(tmp_path / "codex")
    day.mkdir(parents=True, exist_ok=True)
    options = {**ALERTS, "done_alerts": wanted}
    adapter = await _running_adapter(tmp_path, codex_sessions_dir=str(tmp_path / "codex"), **options)
    rollout = day / f"rollout-{stamp}-c1.jsonl"
    try:
        for line in (
            {"type": "session_meta", "payload": {"originator": "codex-tui", "cwd": "/repo"}},
            _codex_event("task_started"),
            _codex_event("user_message", message="go"),
            _codex_event("task_complete"),
        ):
            _write_line(rollout, line)
        events = []
        await _wait_until(lambda: rollout.stem in adapter.discover_sessions())
        await _wait_until(
            lambda: events.extend(_queued(adapter, rollout.stem)) or "waiting_for_input" in [e.type for e in events]
        )
        await asyncio.sleep(FAST_POLL * 5)
        events += _queued(adapter, rollout.stem)
        assert _alerts(events) == (["waiting_for_input"] if wanted else [])
    finally:
        await adapter.stop()


async def _after_a_turn(tmp_path, then=None, **options) -> list[str]:
    """The alerts of one turn that ended while someone used the computer. `then`: what happens right after it."""
    folder = tmp_path / "projects" / "repo"
    adapter = await _running_adapter(tmp_path, **{**ALERTS, "away_after_seconds": FAST_POLL * 10, **options})
    events = []
    try:
        await _turn_in(folder, "s1", "cli")
        await _wait_until(lambda: "s1" in adapter.discover_sessions())
        await _wait_until(lambda: events.extend(_queued(adapter, "s1")) or "waiting_for_input" in [e.type for e in events])
        if then is not None:
            then(adapter, folder)
        await asyncio.sleep(FAST_POLL * 25)
        return _alerts(events + (_queued(adapter, "s1") if "s1" in adapter.discover_sessions() else []))
    finally:
        await adapter.stop()


async def test_whoever_is_at_the_computer_gets_no_alert(tmp_path):
    assert await _after_a_turn(tmp_path, last_input=_asked_when_last_used(0.0)) == []


def _left_as_it_ended():
    ended = time.monotonic()

    async def last_input() -> float:
        return time.monotonic() - ended

    return last_input


async def test_whoever_left_as_claude_was_finishing_gets_it_a_little_later(tmp_path):
    assert await _after_a_turn(tmp_path, last_input=_left_as_it_ended()) == ["waiting_for_input"]


def _goes_on(adapter, folder):
    _write_line(folder / "s1.jsonl", _user("and the tests", entrypoint="cli"))


def _switched_off(adapter, folder):
    adapter.done_alerts = False


def _taken_over(adapter, folder):
    adapter.forget("s1")


def _deleted(adapter, folder):
    (folder / "s1.jsonl").unlink()


@pytest.mark.parametrize("then", [_goes_on, _switched_off, _taken_over, _deleted])
async def test_an_alert_that_waits_goes_when_it_has_nothing_to_say_any_more(tmp_path, then):
    adapters = []

    def happens(adapter, folder):
        adapters.append(adapter._sessions["s1"])
        then(adapter, folder)

    assert await _after_a_turn(tmp_path, happens, last_input=_left_as_it_ended()) == []
    assert _alerts(list(adapters[0].events._queue)) == []


@pytest.mark.parametrize("agent", ["claude", "codex"])
async def test_a_turn_stopped_at_the_computer_is_no_alert(tmp_path, agent):
    """Whoever did it was there, also when they have left since."""
    lines = {
        "claude": [_user("go"), _user([{"type": "text", "text": "[Request interrupted by user]"}])],
        "codex": [_codex_event("user_message", message="go"), _codex_event("turn_aborted", reason="interrupted")],
    }[agent]
    options = {"done_alerts": True, "last_input": _asked_when_last_used(3600.0), "work_poll_interval": 0.0}
    seen = await _seen_in(tmp_path, agent, lines, **options)
    assert seen == [("user_message", "go"), ("waiting_for_input", None)]

    done = {"claude": _assistant("done", "end_turn"), "codex": _codex_event("task_complete")}[agent]
    assert ("turn_over_alert", None) in await _seen_in(tmp_path, agent, [lines[0], done], **options)


@pytest.mark.parametrize(
    "agent, end, alert",
    [
        ("claude", _assistant("API Error: 400 no", "stop_sequence", isApiErrorMessage=True, error="unknown"), "waiting_for_input"),
        ("codex", {"type": "event_msg", "payload": {"type": "task_complete", "error": {"message": "bad request"}}}, "error"),
    ],
)
async def test_a_turn_that_failed_is_an_alert_too(tmp_path, agent, end, alert):
    """Nobody has opened the session on the phone, and whoever left waits for an end that does not come."""
    lines = [_user("go") if agent == "claude" else _codex_event("user_message", message="go"), end]
    seen = await _seen_in(tmp_path, agent, lines, opened=False)
    assert [type_ for type_, _ in seen] == [alert]

    options = {"done_alerts": True, "last_input": _asked_when_last_used(3600.0), "work_poll_interval": 0.0}
    seen = await _seen_in(tmp_path, agent, lines, opened=False, **options)
    assert [type_ for type_, _ in seen] == [alert, "turn_over_alert"]


def _record(tmp_path, status: str) -> None:
    """What Claude Code keeps while it has the chat open. This process stands for it."""
    (tmp_path / "sessions").mkdir(exist_ok=True)
    (tmp_path / "sessions" / f"{os.getpid()}.json").write_text(json.dumps({"sessionId": "s1", "status": status}))


@pytest.mark.parametrize("status, alerts", [("busy", []), ("idle", ["waiting_for_input"]), ("shell", ["waiting_for_input"])])
async def test_claude_is_not_done_while_its_agents_work_on(tmp_path, status, alerts):
    """Its turn is over then, and it goes on by itself when they are. A command left running, such as a server, may never
    end, so that is no reason to wait."""
    _record(tmp_path, status)
    assert await _after_a_turn(tmp_path) == alerts


def _closed(tmp_path) -> None:
    (tmp_path / "sessions" / f"{os.getpid()}.json").unlink()


async def test_a_chat_that_was_closed_gives_no_alert(tmp_path):
    """Whoever closed it was there. And a script that an older Claude Code ran in an editor's chat ends so."""
    (tmp_path / "sessions").mkdir()
    assert await _after_a_turn(tmp_path) == []
    _record(tmp_path, "busy")
    assert await _after_a_turn(tmp_path, lambda adapter, folder: _closed(tmp_path)) == []


async def test_a_script_started_in_an_editors_chat_is_no_chat_of_the_person(tmp_path):
    """`claude -p` there goes by the editor's name. Claude Code says so in every line."""
    folder = tmp_path / "projects" / "repo"
    script = {"entrypoint": "claude-desktop", "entrypointInherited": True, "cwd": "/repo"}
    adapter = await _running_adapter(tmp_path, **ALERTS)
    try:
        for name, who in (("script", script), ("chat", {**script, "entrypointInherited": False})):
            _write_line(folder / f"{name}.jsonl", {"type": "user", **who, "message": {"role": "user", "content": "go"}})
            _write_line(folder / f"{name}.jsonl", _assistant("done", "end_turn", **who))
        await _wait_until(lambda: "chat" in adapter.discover_sessions())
        await asyncio.sleep(FAST_POLL * 10)
        assert adapter.discover_sessions() == ["chat"]
    finally:
        await adapter.stop()

    # Whoever sees every client's chats sees it, and gets no alert.
    adapter = await _running_adapter(tmp_path, **{**ALERTS, "required_entrypoints": frozenset()})
    try:
        _write_line(folder / "another.jsonl", {"type": "user", **script, "message": {"role": "user", "content": "go"}})
        _write_line(folder / "another.jsonl", _assistant("done", "end_turn", **script))
        await _wait_until(lambda: "another" in adapter.discover_sessions())
        await asyncio.sleep(FAST_POLL * 15)
        assert _alerts(_queued(adapter, "another")) == []
    finally:
        await adapter.stop()


async def test_the_alert_comes_once_the_agents_are_done(tmp_path):
    _record(tmp_path, "busy")
    assert await _after_a_turn(tmp_path, lambda adapter, folder: _record(tmp_path, "idle")) == ["waiting_for_input"]


async def test_the_moment_before_claude_goes_on_by_itself_is_not_the_end(tmp_path):
    """Its agents are done, and for a part of a second its record says that nothing is going on."""
    _record(tmp_path, "busy")
    folder = tmp_path / "projects" / "repo"
    adapter = await _running_adapter(tmp_path, **{**ALERTS, "work_poll_interval": FAST_POLL * 6})
    try:
        await _turn_in(folder, "s1", "cli")
        await _wait_until(lambda: "s1" in adapter.discover_sessions() and adapter._sessions["s1"].alert_task)
        first = adapter._sessions["s1"].alert_task
        _record(tmp_path, "idle")
        await asyncio.sleep(FAST_POLL * 9)
        _record(tmp_path, "busy")
        _write_line(folder / "s1.jsonl", _assistant("The agents are done", None, entrypoint="cli"))
        await _wait_until(first.done)
        _write_line(folder / "s1.jsonl", _assistant("All of it is done", "end_turn", entrypoint="cli"))
        _record(tmp_path, "idle")
        await asyncio.sleep(FAST_POLL * 30)
        assert _alerts(_queued(adapter, "s1")) == ["waiting_for_input"]
    finally:
        await adapter.stop()


async def test_a_chat_of_the_phone_alerts_once_also_when_its_file_was_found_before_it_was_noted(tmp_path):
    """It has its own alert. For a moment its transcript can be there before the registry knows the session."""
    registry = str(tmp_path / "registry.db")

    def noted(adapter, folder):
        session_registry.upsert_session("s1", cwd="/repo", model=None, permission_mode=None, path=registry)

    alerts = await _after_a_turn(tmp_path, noted, last_input=_left_as_it_ended(), session_registry_path=registry)
    assert alerts == []


async def test_what_a_chat_held_before_it_was_found_is_no_reason_for_an_alert(tmp_path):
    folder = tmp_path / "projects" / "repo"
    folder.mkdir(parents=True)
    await _turn_in(folder, "s1", "cli")
    adapter = await _running_adapter(tmp_path, **ALERTS)
    try:
        await _wait_until(lambda: "s1" in adapter.discover_sessions())
        await asyncio.sleep(FAST_POLL * 10)
        assert _alerts(_queued(adapter, "s1")) == []
    finally:
        await adapter.stop()


async def test_sessions_of_scripts_are_not_shown_by_default(tmp_path):
    folder = tmp_path / "projects" / "repo"
    folder.mkdir(parents=True)
    for client in ("sdk-py", "sdk-ts", "sdk-cli", "claude-vscode"):
        await _turn_in(folder, client, client)
    adapter = await _running_adapter(tmp_path, **BY_DEFAULT)
    try:
        await asyncio.sleep(FAST_POLL * 10)
        assert adapter.discover_sessions() == ["claude-vscode"]
    finally:
        await adapter.stop()


@pytest.mark.parametrize("agent", ["claude", "codex"])
async def test_a_session_nobody_has_opened_is_named_by_what_it_was_started_for(tmp_path, agent):
    """Several of one project would otherwise look the same in the phone's list."""
    if agent == "claude":
        transcript = tmp_path / "projects" / "repo" / "s1.jsonl"
        lines = [
            {"type": "queue-operation"},
            _user("<command-name>/clear</command-name>", entrypoint="cli"),
            _user("Fix the login page " * 20, entrypoint="cli", cwd="/repo"),
            _user("And the tests", entrypoint="cli", cwd="/repo"),
        ]
    else:
        day, stamp = _today_codex_day_dir(tmp_path / "codex")
        transcript = day / f"rollout-{stamp}-s1.jsonl"
        lines = [
            {"type": "session_meta", "payload": {"originator": "codex-tui", "cwd": "/repo"}},
            _codex_message("user", "<environment_context>"),
            _codex_event("user_message", message="Fix the login page " * 20),
            _codex_event("user_message", message="And the tests"),
        ]
    transcript.parent.mkdir(parents=True)
    for line in lines:
        _write_line(transcript, line)
    adapter = await _running_adapter(tmp_path, codex_sessions_dir=str(tmp_path / "codex"), **BY_DEFAULT)
    try:
        await _wait_until(lambda: transcript.stem in adapter.discover_sessions())
        [started] = _queued(adapter, transcript.stem)
        assert (started.type, started.data["cwd"]) == ("session_started", "/repo")
        assert started.data["title"] == ("Fix the login page " * 20)[:140]
    finally:
        await adapter.stop()


async def test_a_companion_that_starts_says_when_each_session_was_last_active(tmp_path):
    folder = tmp_path / "projects" / "repo"
    folder.mkdir(parents=True)
    for name, minutes in (("morning", 180), ("just-now", 0)):
        await _turn_in(folder, name, "cli")
        _aged(folder / f"{name}.jsonl", minutes)
    adapter = await _running_adapter(tmp_path, **BY_DEFAULT)
    try:
        await _wait_until(lambda: len(adapter.discover_sessions()) == 2)
        for name in ("morning", "just-now"):
            [started] = _queued(adapter, name)
            said = datetime.fromisoformat(started.data["active_at"]).timestamp()
            assert said == pytest.approx((folder / f"{name}.jsonl").stat().st_mtime, abs=0.01)
    finally:
        await adapter.stop()


async def test_a_session_is_called_what_it_is_called_on_the_computer(tmp_path):
    """Claude Code keeps the title in the transcript and writes it there again and again. The person's own counts for more
    than the one it makes up."""
    folder = tmp_path / "projects" / "repo"
    transcript = folder / "s1.jsonl"
    folder.mkdir(parents=True)
    _write_line(transcript, _user("Fix the login page", entrypoint="cli", cwd="/repo"))
    adapter = await _running_adapter(tmp_path, **BY_DEFAULT)
    calls = []

    async def called(name):
        await _wait_until(lambda: calls.extend(e.data.get("title") for e in _queued(adapter, "s1")) or name in calls)

    try:
        await _wait_until(lambda: "s1" in adapter.discover_sessions())
        await called("Fix the login page")
        made_up = {"type": "ai-title", "aiTitle": "Login page"}
        for line in (made_up, made_up, _user("And the tests", entrypoint="cli", cwd="/repo/web"), made_up):
            _write_line(transcript, line)
        await called("Login page")
        for line in ({"type": "custom-title", "customTitle": "Release 2"}, made_up, {"type": "custom-title", "customTitle": 5}):
            _write_line(transcript, line)
        await called("Release 2")
        _write_line(transcript, {"type": "custom-title", "customTitle": "Release 3"})
        await called("Release 3")
        assert calls == ["Fix the login page", "Login page", "Release 2", "Release 3"]
    finally:
        await adapter.stop()

    # Found by a companion that starts now.
    _write_line(transcript, made_up)
    adapter = await _running_adapter(tmp_path, **BY_DEFAULT)
    try:
        await _wait_until(lambda: "s1" in adapter.discover_sessions())
        assert [e.data["title"] for e in _queued(adapter, "s1")] == ["Release 3"]
    finally:
        await adapter.stop()
