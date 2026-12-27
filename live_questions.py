"""A question that Claude has put to the person in a chat of another program on this computer: a permission, a plan to
approve, or a choice between answers. It waits there and on the phone at once, and the first answer counts.

`hook_bridge.py` brings it here. This module reads it, puts the phone's answer in the words Claude Code expects, and
finds out when it was answered at the computer.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import time
from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional
from uuid import uuid4

from . import history, open_chats
from .question_hook import EVENT
from .shown_calls import PLAN_TOOL, QUESTION_TOOL, is_an_answer_to

# After a plan Claude Code goes back to the mode from before it, and that can be the one that changes files unasked. The
# card asks about the plan alone, so what follows is asked about.
_ASK_FROM_NOW_ON = [{"type": "setMode", "mode": "default", "destination": "session"}]
_NUMBER = re.compile(r"[0-9a-f]{32}")
_LOOK_SECONDS = 0.25
# A call and its question are written at the same moment.
_CALL_SECONDS = 1.0

# "Nothing from us": the question stays where it is.
NO_ANSWER: dict[str, Any] = {}


@dataclass(frozen=True)
class Question:
    # The hook's own number, which no other question has had or will have.
    id: str
    session_id: str
    tool: str
    tool_input: Any
    cwd: Optional[str]
    client: str
    transcript: Optional[Path]
    pid: Optional[int]
    # From a subagent of the chat, whose calls are not in the chat's own transcript.
    of_subagent: bool
    # Whether the phone can answer it. If not, it is only told.
    waits: bool
    # Asked of this companion after another one, or the same before a restart, had it: for how many seconds by now.
    asked_before: Optional[float] = None
    # The id under which the phone was told of it then.
    card: Optional[str] = None

    @property
    def in_a_terminals_chat(self) -> bool:
        """There Claude Code puts one question at a time."""
        return self.client == "cli" and not self.of_subagent

    def same_call_as(self, other: "Question") -> bool:
        return (self.tool, self.tool_input) == (other.tool, other.tool_input)

    @property
    def config_folder(self) -> Optional[str]:
        """Of the Claude Code that asks: an added account has another than the computer's own."""
        return str(self.transcript.parents[2]) if self.transcript is not None and len(self.transcript.parents) > 2 else None


def card_id(question: Question, shown: Any) -> str:
    """The id of a question on the phone. It holds what the card shows, so that an Allow for one card is none for another,
    also when the companion was started anew in between and forgot what it had shown."""
    return hashlib.sha256(f"{question.id}\n{json.dumps(shown, sort_keys=True)}".encode()).hexdigest()[:32]


def read(line: bytes) -> Optional[Question]:
    try:
        said = json.loads(line)
        session_id, tool = said["session_id"], said["tool_name"]
    except (ValueError, KeyError, TypeError, RecursionError):
        return None
    if not isinstance(session_id, str) or not history.is_valid_id(session_id) or not isinstance(tool, str):
        return None
    text = {name: value if isinstance(value := said.get(name), str) and value else None for name in ("cwd", "client", "transcript_path")}
    transcript = Path(text["transcript_path"]) if text["transcript_path"] else None
    pid, number, card = said.get("pid"), said.get("id"), said.get("card")
    return Question(
        id=number if isinstance(number, str) and _NUMBER.fullmatch(number) else uuid4().hex,
        session_id=session_id,
        tool=tool,
        tool_input=said.get("tool_input"),
        cwd=text["cwd"],
        client=text["client"] or "",
        transcript=transcript if transcript is not None and transcript.stem == session_id else None,
        pid=pid if isinstance(pid, int) and pid > 0 else None,
        of_subagent=bool(said.get("agent_id")),
        waits=said.get("waits") is True,
        asked_before=float(age) if said.get("again") is True and isinstance(age := said.get("age"), (int, float)) else None,
        card=card if isinstance(card, str) and card else None,
    )


# -- the answer ------------------------------------------------------------------------------------------------------


DENIED = "Denied from the phone."


def answer_for_claude(
    question: Question, decision: str, message: str, answers: Optional[list[str]] = None
) -> dict[str, Any]:
    """The phone's answer as the hook's output. Anything that is not clearly a yes or a no is none. `answers`: one for each
    of several questions, in their order."""
    if decision == "deny":
        return _decided(behavior="deny", message=message or DENIED)
    if decision != "allow" or not is_an_answer_to(question.tool, message):
        return NO_ANSWER
    if question.tool == QUESTION_TOOL:
        # Claude Code wants the input back with the answers in it, and a plan as the person saw it.
        given = _answers(question.tool_input, message, answers)
        if not given:
            return NO_ANSWER
        return _decided(behavior="allow", updatedInput={**question.tool_input, "answers": given})
    if question.tool == PLAN_TOOL:
        return _decided(behavior="allow", updatedInput=question.tool_input, updatedPermissions=_ASK_FROM_NOW_ON)
    return _decided(behavior="allow")


def _decided(**decision: Any) -> dict[str, Any]:
    return {"hookSpecificOutput": {"hookEventName": EVENT, "decision": decision}}


def _answers(tool_input: Any, text: str, given: Optional[list[str]]) -> dict[str, str]:
    """Claude Code takes the answers by the text of their question. A phone that does not send them one by one has them in
    one text (`answerText` in mobile/lib/questions.ts): the answer itself for a single question, else a line `question —
    answer` for each. What was typed instead of a choice stands at the end and is for every question without one. None at
    all when they could land with the wrong question."""
    questions = tool_input.get("questions") if isinstance(tool_input, dict) else None
    if not isinstance(questions, list):
        return {}
    asked = [q["question"] for q in questions if isinstance(q, dict) and isinstance(q.get("question"), str)]
    if len(asked) != len(questions) or len(set(asked)) != len(asked):
        return {}
    if given is not None:
        fits = len(given) == len(asked)
        return {question: answer for question, answer in zip(asked, given) if answer.strip()} if fits else {}
    # One that begins like another's line, up to its answer.
    if any(f"{one} — ".startswith(f"{other} — ") for one in asked for other in asked if one != other):
        return {}
    lines, answers = "\n" + text, {}
    marks = sorted(
        (at, question) for question in asked if (at := lines.find(f"\n{question} — ")) >= 0
    )
    typed = text if not marks else lines[1 : marks[0][0]]
    for n, (at, question) in enumerate(marks):
        end = marks[n + 1][0] if n + 1 < len(marks) else len(lines)
        answers[question] = lines[at + len(f"\n{question} — ") : end]
    open_ones = [question for question in asked if question not in answers]
    if marks and open_ones:
        last = marks[-1][1]
        answers[last], _, rest = answers[last].partition("\n")
        typed = typed or rest
    return {**answers, **{question: typed.strip() for question in open_ones if typed.strip()}}


# -- the call it belongs to ------------------------------------------------------------------------------------------


async def call_of(question: Question, taken: Collection[str]) -> Optional[str]:
    """The id of the call Claude asks about, by which its result is known later. The hook does not get it. `taken` are the
    calls of other questions: two calls of one answer can be the same word for word, and are asked about in their order.
    None when it cannot be found."""
    if question.of_subagent or question.transcript is None:
        return None
    until = time.monotonic() + _CALL_SECONDS
    while True:
        found = await asyncio.to_thread(_open_call, question, taken)
        if found is not None or time.monotonic() > until:
            return found
        await asyncio.sleep(_LOOK_SECONDS / 2)


def _open_call(question: Question, taken: Collection[str]) -> Optional[str]:
    """Blocking."""
    done: set[Any] = set()
    answer: Any = None
    found: Optional[str] = None
    # A file to be written stands in its call, and can be larger than what is read otherwise.
    room = 4 * len(json.dumps(question.tool_input)) + 128 * 1024
    for entry in history.latest_entries(question.transcript, room):
        message = entry.get("message") if isinstance(entry.get("message"), dict) else {}
        content = message.get("content")
        for block in reversed(content) if isinstance(content, list) else ():
            if not isinstance(block, dict):
                continue
            if block.get("type") == "tool_result":
                done.add(block.get("tool_use_id"))
            elif (
                block.get("type") == "tool_use"
                and isinstance(block.get("id"), str)
                and block["id"] not in done
                and block["id"] not in taken
                and block.get("name") == question.tool
                and block.get("input") == question.tool_input
            ):
                # Read from the end, so the last one found is the first that was written. Only of the same answer: a call
                # further back was never finished.
                if found is None or (answer is not None and message.get("id") == answer):
                    found, answer = block["id"], message.get("id")
    return found


# -- answered at the computer ----------------------------------------------------------------------------------------


async def until_answered_there(question: Question) -> None:
    """Returns once the question is gone from the computer's screen, by the record its Claude Code keeps. Never when there
    is no record, or it never says that the person is waited for."""
    folder, pid = question.config_folder, question.pid
    since: Optional[tuple[Any]] = None
    while folder is not None and pid is not None:
        wait = await asyncio.to_thread(open_chats.wait_of, question.session_id, pid, folder)
        waiting = wait is not None and wait[0]
        if question.asked_before is not None and wait is not None and not waiting and since is None:
            return  # answered while no companion was there to see it
        if since is None and waiting:
            since = (wait[1],)
        elif since is not None and (not waiting or (wait[1],) != since):
            return
        elif since is None and not _runs(pid):
            return
        await asyncio.sleep(_LOOK_SECONDS)
    await asyncio.Event().wait()


async def until_nothing_waits_there(question: Question) -> None:
    """For a question whose own end cannot be told from that of another: several subagents can ask at once, and the
    computer shows one after the other, with a moment between them."""
    looks = 0
    while looks < 3:
        looks = 0 if await asyncio.to_thread(waits_there, question) else looks + 1
        await asyncio.sleep(_LOOK_SECONDS)


def _runs(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        pass
    return True


def says_when_answered(question: Question) -> bool:
    """Whether the program that asks says in its record when a question was answered there. Older versions in an editor do
    not. Blocking."""
    folder, pid = question.config_folder, question.pid
    return folder is not None and pid is not None and open_chats.wait_of(question.session_id, pid, folder) is not None


def waits_there(question: Question) -> bool:
    """Whether the computer's screen shows a question of this chat now. Blocking."""
    if question.config_folder is None or question.pid is None:
        return False
    wait = open_chats.wait_of(question.session_id, question.pid, question.config_folder)
    return wait is not None and wait[0]
