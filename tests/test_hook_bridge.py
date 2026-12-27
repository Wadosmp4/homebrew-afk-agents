"""companion/hook_bridge.py run as Claude Code runs a hook: as a program of its own, talking to a real Unix socket."""
from __future__ import annotations

import asyncio
import contextlib
import json
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path

import pytest

from companion import hook_bridge

BRIDGE = Path(hook_bridge.__file__)
QUESTION = {
    "session_id": "s1", "transcript_path": "/c/projects/p/s1.jsonl", "cwd": "/repo", "tool_name": "Bash",
    "tool_input": {"command": "npm test"}, "permission_mode": "default", "model": "claude-opus-5-6",
}
ALLOW = {"hookSpecificOutput": {"hookEventName": "PermissionRequest", "decision": {"behavior": "allow"}}}


class _Companion:
    """Takes questions on a socket. `answer(question)` gives the line to send back, or None to hang up."""

    def __init__(self, answer):
        self.path, self.answer, self.asked = f"/tmp/rc-b-{uuid.uuid4().hex[:8]}.sock", answer, []
        self.left, self.tasks = asyncio.Event(), []

    async def __aenter__(self):
        self.server = await asyncio.start_unix_server(self._handle, path=self.path)
        return self

    async def __aexit__(self, *exc):
        self.server.close()
        with contextlib.suppress(OSError):
            os.unlink(self.path)

    async def _handle(self, reader, writer):
        self.asked.append(json.loads(await reader.readline()))
        answer = self.answer(self.asked[-1])
        if asyncio.iscoroutine(answer):
            self.tasks.append(asyncio.ensure_future(self._note_end(reader)))
            answer = await answer
        if answer is not None:
            writer.write(json.dumps(answer).encode() + b"\n")
        writer.close()

    async def _note_end(self, reader):
        await reader.read()
        self.left.set()


async def _start(socket_path, *, client="cli", hook_input=QUESTION, **env):
    process = await asyncio.create_subprocess_exec(
        sys.executable, "-I", "-S", str(BRIDGE), socket_path, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, env={"CLAUDE_CODE_ENTRYPOINT": client, "CLAUDE_PID": "4321", **env},
    )
    process.stdin.write(hook_input if isinstance(hook_input, bytes) else json.dumps(hook_input).encode())
    process.stdin.close()
    return process


async def _run(socket_path, **options) -> tuple[bytes, bytes, float]:
    began = time.monotonic()
    process = await _start(socket_path, **options)
    out, err = await asyncio.wait_for(process.communicate(), 20)
    assert process.returncode == 0
    return out, err, time.monotonic() - began


async def test_the_question_goes_to_the_companion_and_its_answer_to_claude():
    async with _Companion(lambda question: ALLOW) as companion:
        out, err, _ = await _run(companion.path, ANTHROPIC_API_KEY="secret", CLAUDE_CODE_MESSAGING_TOKEN="secret")
    assert (json.loads(out), err) == (ALLOW, b"")
    # What the companion has no use for stays here.
    passed_on = {name: QUESTION[name] for name in ("session_id", "transcript_path", "cwd", "tool_name", "tool_input")}
    [asked] = companion.asked
    assert asked.pop("age") < 5 and len(asked.pop("id")) == 32
    assert asked == {**passed_on, "client": "cli", "pid": 4321, "waits": True, "again": False}


async def test_no_two_questions_have_the_same_number():
    async with _Companion(lambda question: ALLOW) as companion:
        for _ in range(3):
            await _run(companion.path)
    assert len({question["id"] for question in companion.asked}) == 3


@pytest.mark.parametrize("client", ["sdk-cli", "sdk-py", "sdk-ts", "something-new", ""])
async def test_a_script_never_waits_for_the_phone(client):
    async with _Companion(lambda question: ALLOW) as companion:
        out, err, _ = await _run(companion.path, client=client)
    assert (out, err, companion.asked) == (b"", b"", [])


@pytest.mark.parametrize("attended, asked", [("0", 0), ("1", 1), (None, 1)])
async def test_what_an_editors_chat_starts_by_itself_does_not_wait_for_the_phone(attended, asked):
    """`claude -p` in a chat of the desktop app or VS Code goes by that app's name. An older version does not say
    whether somebody is there."""
    more = {} if attended is None else {"CLAUDE_CODE_SESSION_ATTENDED": attended}
    async with _Companion(lambda question: ALLOW) as companion:
        await _run(companion.path, client="claude-desktop", **more)
    assert len(companion.asked) == asked


async def test_what_is_asked_arrives_as_it_was_written_in_any_terminal():
    """Without UTF-8 in the terminal's own settings the text would come out garbled, or not at all."""
    said = {**QUESTION, "tool_input": {"command": "echo 'Grüße, 世界 — 👋'"}}
    async with _Companion(lambda question: ALLOW) as companion:
        for language in ("C", "en_US.ISO8859-1", "POSIX"):
            out, _, _ = await _run(
                companion.path, hook_input=json.dumps(said, ensure_ascii=False).encode(), LC_ALL=language, LANG=language,
                PYTHONUTF8="0", PYTHONCOERCECLOCALE="0",
            )
            assert json.loads(out) == ALLOW
    assert [question["tool_input"] for question in companion.asked] == [said["tool_input"]] * 3


async def test_the_card_the_phone_has_is_named_to_the_next_companion():
    """And it is no answer for Claude."""
    lines = [[{"card": "c1"}], [{"card": "c2"}, ALLOW]]

    async def says(reader, writer):
        companion.asked.append(json.loads(await reader.readline()))
        for line in lines.pop(0):
            writer.write(json.dumps(line).encode() + b"\n")
            await writer.drain()
        writer.close()

    companion = _Companion(None)
    companion._handle = says
    async with companion:
        out, err, _ = await _run(companion.path)
    assert (json.loads(out), err) == (ALLOW, b"")
    assert [question.get("card") for question in companion.asked] == [None, "c1"]


@pytest.mark.parametrize("client, held", [("cli", False), ("claude-vscode", True), ("claude-desktop", True)])
async def test_a_subagents_question_is_not_held_back_from_the_terminal(client, held):
    """There Claude Code shows it only when the hook has ended. The phone is told of it all the same."""
    async with _Companion(lambda question: ALLOW if question["waits"] else asyncio.sleep(60)) as companion:
        out, _, took = await _run(companion.path, client=client, hook_input={**QUESTION, "agent_id": "a1"})
        await asyncio.sleep(0.1)
    assert [question["waits"] for question in companion.asked] == [held]
    assert bool(out) is held and took < 3


@pytest.mark.parametrize("hook_input", [b"", b"nonsense", b"[]", b'"text"'])
async def test_nothing_is_said_when_something_is_wrong(hook_input):
    async with _Companion(lambda question: ALLOW) as companion:
        assert (await _run(companion.path, hook_input=hook_input))[:2] == (b"", b"")


async def test_without_a_companion_it_ends_at_once(tmp_path):
    out, err, took = await _run(str(tmp_path / "nobody.sock"))
    assert (out, err) == (b"", b"") and took < 3


async def test_a_companion_that_restarts_is_asked_again():
    answers = [None, ALLOW]
    async with _Companion(lambda question: answers.pop(0)) as companion:
        out, _, _ = await _run(companion.path)
    assert json.loads(out) == ALLOW
    # It says so, as the phone can have the question already.
    assert [question["again"] for question in companion.asked] == [False, True]
    assert companion.asked[1]["age"] > companion.asked[0]["age"]
    assert companion.asked[1]["id"] == companion.asked[0]["id"]  # it is the same question


async def test_a_companion_that_stays_away_is_not_waited_for(tmp_path):
    """Left behind, the program would run until the hook's own time limit, a day."""
    slow = tmp_path / "bridge.py"
    slow.write_text(BRIDGE.read_text().replace("_AWAY_SECONDS = 90.0", "_AWAY_SECONDS = 1.5"))
    async with _Companion(lambda question: None) as companion:
        process = await asyncio.create_subprocess_exec(
            sys.executable, "-I", "-S", str(slow), companion.path, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            env={"CLAUDE_CODE_ENTRYPOINT": "cli"},
        )
        process.stdin.write(json.dumps(QUESTION).encode())
        process.stdin.close()
        while not companion.asked:
            await asyncio.sleep(0.01)
        companion.server.close()
        os.unlink(companion.path)
        assert (await asyncio.wait_for(process.communicate(), 10))[0] == b""


async def test_the_companion_sees_that_claude_code_stopped_the_hook():
    """That is how a "no" at the computer shows."""
    async with _Companion(lambda question: asyncio.sleep(60)) as companion:
        process = await _start(companion.path)
        while not companion.asked:
            await asyncio.sleep(0.01)
        process.terminate()
        await asyncio.wait_for(companion.left.wait(), 5)
        await process.wait()
