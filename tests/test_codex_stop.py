"""How a Codex is stopped, and what becomes of what the person wrote meanwhile. The rig and its program are those of
test_codex_approvals.py. A command of that program goes on after a Cancel, as with the newer models."""
from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import time

import pytest

from companion.adapters import codex_adapter, codex_process
from companion.adapters.codex_adapter import ENGINE_STOPPED, CodexCannotAsk
from companion.adapters.codex_process import Program
from companion.tests.test_codex_approvals import Rig

pytestmark = pytest.mark.asyncio


@pytest.fixture
async def rig(tmp_path, request):
    """`request.param` are switches for the program."""
    rig = Rig(tmp_path, *getattr(request, "param", ()))
    yield rig
    await rig.stop()


# `timeout` makes a group of its own for what it runs, as this does.
IN_A_GROUP_OF_ITS_OWN = f"{sys.executable} -c \"import os, time; os.setpgid(0, 0); open('began', 'w'); time.sleep(1.5); open('late', 'w')\"; true"


async def began(rig, name: str = "began") -> None:
    for _ in range(300):
        if (rig.project / name).exists():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("the command did not begin")


def session_of(rig):
    return rig.adapter._sessions["s1"]


def said_to_codex(rig) -> list[tuple[str, list[str]]]:
    """(method, texts) of everything it was given to read."""
    return [
        (message["method"], [item["text"] for item in message["params"]["input"]])
        for message in rig.got()
        if message.get("method") in ("turn/start", "turn/steer")
    ]


@pytest.mark.parametrize("command", ["touch began; sleep 1.5; touch late", IN_A_GROUP_OF_ITS_OWN], ids=["plain", "own group"])
@pytest.mark.parametrize("how", ["cancel", "a change", "the end"])
async def test_what_runs_ends_before_the_phone_hears_that_it_did(rig, command, how):
    await rig.start(permission_mode="auto")
    await rig.send({"command": command})
    await began(rig)
    programs = codex_process.under(session_of(rig).client.pid())
    assert programs

    if how == "cancel":
        await rig.adapter.interrupt("s1")
        await rig.until("waiting_for_input")
    elif how == "a change":
        rig.adapter.set_session_permission_mode("s1", "default")
        await rig.adapter.send_message("s1", "go on")
    else:
        await rig.adapter.disconnect("s1")
        await rig.until("session_ended")

    assert codex_process._still_there(programs) == []
    if how != "the end":
        # The call is over on the phone too, and not before.
        assert (await rig.until("tool_result")).data["is_error"] is True
    await asyncio.sleep(1.7)
    assert not (rig.project / "late").exists()


async def test_the_end_of_a_call_is_told_when_it_is_true(rig, monkeypatch):
    await rig.start(permission_mode="auto")
    await rig.send({"command": "touch began; sleep 2"})
    await began(rig)
    seen = []

    async def slow(programs):
        await asyncio.sleep(0.3)
        seen.extend(event.type for event in rig.events)
        return True

    monkeypatch.setattr(codex_adapter, "end", slow)
    await rig.adapter.interrupt("s1")
    await rig.until("waiting_for_input")

    assert "tool_result" not in seen and "waiting_for_input" not in seen


async def test_what_was_put_in_the_background_lives_on(rig):
    await rig.start(permission_mode="auto")
    await rig.send({"command": "(touch began; sleep 0.8; touch late) >/dev/null 2>&1 &"}, {"pause": 5})
    await began(rig)
    await rig.until("tool_result")

    await rig.adapter.interrupt("s1")
    await asyncio.sleep(1)

    assert (rig.project / "late").exists()


async def test_only_what_descends_from_this_codex_is_ended(rig, tmp_path):
    other = subprocess.Popen(["sleep", "5"], process_group=0)
    try:
        mine = next(one for one in codex_process._all() if one.pid == other.pid)
        await rig.start(permission_mode="auto")
        await rig.send({"command": "touch began; sleep 3"})
        await began(rig)
        await rig.adapter.interrupt("s1")
        # Its number was given to another program meanwhile.
        assert await codex_process.end([Program(mine.pid, mine.parent, mine.group, "another moment")])
        assert other.poll() is None
        # One that shares the group of somebody else is ended alone.
        alone = subprocess.Popen(["sleep", "5"], process_group=other.pid)
        shown = next(one for one in codex_process._all() if one.pid == alone.pid)
        ending = asyncio.create_task(codex_process.end([shown]))
        assert await asyncio.to_thread(alone.wait, 3) != 0
        await ending
        assert other.poll() is None
    finally:
        other.kill()
        other.wait()


async def test_one_that_has_ended_and_was_not_collected_is_gone():
    program = subprocess.Popen(["sleep", "5"], process_group=0)
    shown = next(one for one in codex_process._all() if one.pid == program.pid)
    assert shown.path.endswith("sleep")

    assert await codex_process.end([shown]) is True  # nobody waits for it before this
    assert program.wait(1) != 0


async def test_a_program_that_does_not_want_to_end_is_made_to(rig, monkeypatch):
    monkeypatch.setattr(codex_process, "_GRACE_SECONDS", 0.2)
    await rig.start(permission_mode="auto")
    await rig.send({"command": "trap '' TERM; touch began; sleep 1; sleep 1; touch late"})
    await began(rig)

    await rig.adapter.interrupt("s1")

    await asyncio.sleep(2)
    assert not (rig.project / "late").exists()


@pytest.mark.parametrize("rig", [("--never-stops",)], indirect=True)
@pytest.mark.parametrize("how", ["cancel", "a change"])
async def test_a_codex_that_does_not_stop_is_ended(rig, how, monkeypatch):
    monkeypatch.setattr(codex_adapter, "_STOP_SECONDS", 0.2)
    await rig.start(permission_mode="auto")
    await rig.send({"pause": 30})
    await rig.until("user_message")
    since = time.monotonic()

    if how == "cancel":
        await rig.adapter.interrupt("s1")
        await rig.until("waiting_for_input")
    else:
        rig.adapter.set_session_permission_mode("s1", "default")
    await rig.send({"command": "touch made.txt"})

    if how == "a change":
        assert (await rig.until("permission_request")).data["input"] == {"command": "touch made.txt"}
    else:
        await rig.until("waiting_for_input", 2)
        assert (rig.project / "made.txt").exists()
    assert time.monotonic() - since < 2.5


# -- the next Codex ----------------------------------------------------------------------------------------------------


async def test_the_same_conversation_goes_on_with_who_answers_as_chosen(rig):
    await rig.start(sandbox="full_access")
    await rig.send({"pause": 5})
    await rig.quiet()
    await rig.adapter.interrupt("s1")

    await rig.send({"command": "touch made.txt"})
    await rig.answer(await rig.until("permission_request"))
    await rig.until("waiting_for_input", 2)

    assert (rig.project / "made.txt").exists()
    resumed = [message["params"] for message in rig.got() if message.get("method") == "thread/resume"]
    assert [(one["threadId"], one["sandbox"]) for one in resumed] == [("t1", "read-only")]
    told = [message for message in rig.got() if message.get("method") in ("thread/resume", "thread/settings/update", "turn/start")]
    # Before anything can run in it.
    assert [message["method"] for message in told[-3:]][0:2] != ["turn/start", "turn/start"]
    assert told[-2]["params"]["approvalPolicy"] == "untrusted" and told[-1]["method"] == "turn/start"


async def test_messages_that_come_meanwhile_are_answered_in_order(rig, monkeypatch):
    await rig.start(permission_mode="auto")
    await rig.send({"pause": 5})
    await rig.quiet()
    begin = rig.adapter._begin

    async def slow(*args, **how):
        await asyncio.sleep(0.3)
        return await begin(*args, **how)

    monkeypatch.setattr(rig.adapter, "_begin", slow)
    cancel = asyncio.create_task(rig.adapter.interrupt("s1"))
    await rig.until("waiting_for_input")
    await asyncio.gather(rig.adapter.send_message("s1", "one"), rig.adapter.send_message("s1", "two"), cancel)
    await rig.until("waiting_for_input", 2)

    assert [text for _, texts in said_to_codex(rig)[1:] for text in texts] == ["one", "two"]


async def test_a_cancel_while_codex_begins_again_also_holds_back_the_message(rig, monkeypatch):
    await rig.start(permission_mode="auto")
    await rig.send({"pause": 5})
    await rig.quiet()
    begin = rig.adapter._begin

    async def slow(*args, **how):
        await asyncio.sleep(0.3)
        return await begin(*args, **how)

    monkeypatch.setattr(rig.adapter, "_begin", slow)
    first = asyncio.create_task(rig.adapter.interrupt("s1"))
    await rig.until("waiting_for_input")
    message = asyncio.create_task(rig.adapter.send_message("s1", "wipe it"))
    await rig.until("user_message", 2)
    await rig.adapter.interrupt("s1")
    await asyncio.gather(first, message)
    await rig.until("waiting_for_input", 2)
    await rig.quiet()

    assert len(rig.of("waiting_for_input")) == 2
    assert len(said_to_codex(rig)) == 1
    # It is not lost either: Codex is told of it, and that it was cancelled.
    await rig.adapter.send_message("s1", "Hello")
    await rig.until("waiting_for_input", 3)
    assert said_to_codex(rig)[1] == (
        "turn/start", [codex_adapter._CANCELLED_UNREAD, "wipe it", codex_adapter._NOT_CANCELLED, "Hello"]
    )
    await rig.adapter.send_message("s1", "And now")
    await rig.until("waiting_for_input", 4)
    assert said_to_codex(rig)[2] == ("turn/start", ["And now"])


@pytest.mark.parametrize("rig", [("--no-second-time",)], indirect=True)
async def test_a_codex_that_does_not_come_back_is_said_and_nothing_is_lost(rig):
    await rig.start(permission_mode="auto")
    await rig.send({"pause": 5})
    await rig.quiet()

    rig.adapter.set_session_sandbox("s1", "read_only")
    await rig.adapter.send_message("s1", "do not lose me")

    assert (await rig.until("error")).data["message"] == ENGINE_STOPPED
    assert (await rig.until("session_ended")).data["reason"] == "crashed"
    rig.flags = ()
    await rig.start(permission_mode="auto", thread_id="t1")
    await rig.adapter.send_message("s1", "Hello")
    await rig.until("assistant_message")
    assert said_to_codex(rig)[-1] == ("turn/start", ["do not lose me", "Hello"])


async def test_an_own_key_is_given_to_the_next_codex_as_well(rig, monkeypatch):
    given = []

    async def login(client, key):
        given.append((client, key))

    monkeypatch.setattr(codex_adapter, "_login_with_key", login)
    await rig.start(permission_mode="auto", api_key="sk-test")
    await rig.send({"pause": 5})
    await rig.quiet()

    await rig.adapter.interrupt("s1")

    assert [key for _, key in given] == ["sk-test", "sk-test"]
    assert given[1][0] is session_of(rig).client is not given[0][0]


async def test_the_end_of_a_session_while_codex_begins_again_leaves_none(rig, monkeypatch):
    await rig.start(permission_mode="auto")
    await rig.send({"pause": 5})
    await rig.quiet()
    begin, begun = rig.adapter._begin, []

    async def slow(*args, **how):
        await asyncio.sleep(0.2)
        begun.append(await begin(*args, **how))
        return begun[0]

    monkeypatch.setattr(rig.adapter, "_begin", slow)
    cancel = asyncio.create_task(rig.adapter.interrupt("s1"))
    await rig.until("waiting_for_input")
    await rig.adapter.disconnect("s1")
    await cancel

    assert begun[0].client.pid() is None
    await rig.until("session_ended")
    assert rig.events[-1].type == "session_ended"


async def test_a_cancel_with_nothing_to_stop_keeps_codex(rig):
    await rig.start(permission_mode="auto")
    client = session_of(rig).client

    await rig.adapter.interrupt("s1")

    assert session_of(rig).client is client


async def test_the_answer_to_an_old_question_never_reaches_the_next_codex(rig):
    """Each counts its questions from 0, so an Allow would be for another one."""
    await rig.start()
    await rig.send({"command": "touch made.txt"})
    request = await rig.until("permission_request")
    approvals = session_of(rig).approvals
    waiting = approvals.waiting[request.data["request_id"]]
    await rig.adapter.interrupt("s1")
    before = rig.answers()

    approvals.waiting[request.data["request_id"]] = waiting
    await rig.answer(request)

    assert rig.of("permission_resolved")[-1].data["decision"] == "deny"
    assert rig.answers() == before


# -- what is read, and what is not --------------------------------------------------------------------------------------


@pytest.mark.parametrize("rig", [("--reads-nothing",)], indirect=True)
async def test_what_a_turn_did_not_read_is_handed_over_once_more_and_then_kept(rig):
    await rig.start(permission_mode="auto")
    await rig.adapter.send_message("s1", "Hello")
    await rig.until("waiting_for_input")
    await rig.quiet()

    assert said_to_codex(rig) == [("turn/start", ["Hello"])] * 2
    assert len(rig.of("waiting_for_input")) == 1 and len(rig.of("user_message")) == 1


@pytest.mark.parametrize("rig", [("--at-once",)], indirect=True)
async def test_the_end_of_a_turn_that_is_over_at_once_is_not_missed(rig):
    """The package drops the end of a turn whose number its caller has not read yet."""
    await rig.start(permission_mode="auto")
    for at in range(1, 41):
        await rig.adapter.send_message("s1", "Hello")
        await rig.until("waiting_for_input", at)


async def test_a_message_codex_refuses_is_said_and_keeps_no_other_from_it(rig):
    await rig.start(permission_mode="auto")
    thread, turn = session_of(rig).thread, session_of(rig).thread.turn

    async def refused(*args, **how):
        raise ValueError("too large")

    thread.turn = refused
    await rig.adapter.send_message("s1", "a picture")
    assert (await rig.until("error")).data["message"] == "too large"
    thread.turn = turn
    await rig.adapter.send_message("s1", "Hello")
    await rig.until("waiting_for_input")

    assert said_to_codex(rig) == [("turn/start", ["Hello"])]


# -- turns nobody asked for ----------------------------------------------------------------------------------------------


async def test_a_turn_codex_begins_by_itself_is_shown_and_cancel_reaches_it(rig):
    await rig.start(permission_mode="auto")
    await rig.send({"alone": [{"command": "touch began; sleep 1.5; touch late"}]})
    await began(rig)

    assert (await rig.until("task_update")).data == {"phase": "turn_started"}
    assert session_of(rig).at_work()
    await rig.until("tool_call")
    await rig.adapter.interrupt("s1")

    await rig.until("waiting_for_input", 2)
    await asyncio.sleep(1.7)
    assert not (rig.project / "late").exists()


async def test_a_turn_codex_begins_under_other_settings_than_chosen_is_stopped(rig):
    await rig.start(permission_mode="auto")
    await rig.send({"alone": [{"pause": 0.4}, {"command": "touch late"}]})
    rig.adapter.set_session_permission_mode("s1", "default")
    first = session_of(rig).client
    await rig.until("waiting_for_input")
    await asyncio.sleep(1)

    assert not (rig.project / "late").exists()
    assert session_of(rig).client is not first and not session_of(rig).at_work()
    assert rig.of("task_update", "tool_call") == []


async def test_a_subagent_that_begins_after_the_turn_makes_the_session_work_again(rig):
    await rig.start(permission_mode="auto")
    await rig.send({"subagent": [{"pause": 0.3}]})
    await rig.until("waiting_for_input")

    assert (await rig.until("task_update")).data == {"phase": "turn_started"}
    assert session_of(rig).at_work()
    await rig.until("waiting_for_input", 2)
    assert not session_of(rig).at_work()


@pytest.mark.parametrize("how", ["left alone", "cancel"])
async def test_a_command_that_only_a_subagent_left_is_work_until_it_is_over(rig, how, monkeypatch):
    # Codex says itself when it is over. The looks are for what it says nothing of.
    monkeypatch.setattr(codex_adapter, "_LOOK_SECONDS", 60)
    await rig.start(permission_mode="auto")
    await rig.send({"subagent": [{"leaves": "touch began; sleep 1; touch late"}]}, {"pause": 0.1})
    await rig.until("assistant_message")
    await rig.quiet()
    assert not session_of(rig).subagents_work() and session_of(rig).at_work()
    assert rig.of("waiting_for_input") == []

    if how == "cancel":
        await rig.adapter.interrupt("s1")
    await rig.until("waiting_for_input")

    assert (rig.project / "late").exists() is (how == "left alone")
    await asyncio.sleep(1.2)
    assert (rig.project / "late").exists() is (how == "left alone") and len(rig.of("waiting_for_input")) == 1


def _a_stop_nobody_asked_for(rig):
    return rig.adapter._stop(session_of(rig), "Codex began this by itself")


def _answered_without_a_word_of_waiting(rig) -> bool:
    types = [event.type for event in rig.events]
    return "waiting_for_input" not in types[: types.index("assistant_message")]


async def _until_read(rig) -> None:
    for _ in range(500):
        if not session_of(rig).unread:
            return
        await asyncio.sleep(0.01)
    raise AssertionError("not read")


async def test_a_message_caught_by_a_stop_nobody_asked_for_is_answered_after_it(rig, monkeypatch):
    """Whether Codex had read it by then is a matter of milliseconds."""
    await rig.start(permission_mode="auto")
    thread = session_of(rig).thread
    turn = thread.turn

    async def and_meanwhile(*args, **how):
        rig.adapter._in_background(_a_stop_nobody_asked_for(rig))
        await asyncio.sleep(0.01)
        return await turn(*args, **how)

    monkeypatch.setattr(thread, "turn", and_meanwhile)
    monkeypatch.setattr(codex_adapter, "_STOP_SECONDS", 0.0)
    await rig.adapter.send_message("s1", "Hello")
    await rig.until("assistant_message")

    assert said_to_codex(rig)[-1][1] in (["Hello"], [codex_adapter._GO_ON])
    assert _answered_without_a_word_of_waiting(rig)
    await rig.quiet()
    assert session_of(rig).unread == [] and len(rig.of("waiting_for_input")) == 1


async def test_a_message_that_was_read_and_not_answered_is_gone_on_with(rig):
    await rig.start(permission_mode="auto")
    await rig.send({"pause": 30})
    await _until_read(rig)

    await _a_stop_nobody_asked_for(rig)

    await rig.until("assistant_message")
    # It is in the conversation already, so it is not given a second time.
    assert [texts for _, texts in said_to_codex(rig)][1:] == [[codex_adapter._GO_ON]]
    assert _answered_without_a_word_of_waiting(rig)


async def test_a_message_that_was_not_even_handed_over_is_handed_over_after_the_stop(rig):
    await rig.start(sandbox="read_only")
    rig.adapter.set_session_sandbox("s1", "full_access")
    stops = []

    async def ends_meanwhile(*args):
        stops.append(asyncio.create_task(_a_stop_nobody_asked_for(rig)))
        await asyncio.sleep(0.01)
        raise BrokenPipeError

    session_of(rig).client.set_approvals = ends_meanwhile
    await rig.adapter.send_message("s1", "Hello")

    await rig.until("assistant_message")
    assert said_to_codex(rig) == [("turn/start", ["Hello"])]
    assert _answered_without_a_word_of_waiting(rig) and len(stops) == 1


async def test_a_cancel_during_such_a_stop_is_a_cancel(rig):
    await rig.start(permission_mode="auto")
    await rig.send({"pause": 30})
    await _until_read(rig)

    stop = asyncio.create_task(_a_stop_nobody_asked_for(rig))
    await asyncio.sleep(0)
    await rig.adapter.interrupt("s1")
    await stop
    await rig.quiet()

    assert len(said_to_codex(rig)) == 1
    assert [event.type for event in rig.events][2:] == ["waiting_for_input"]


async def test_a_cancel_just_after_such_a_stop_is_a_cancel_too(rig, monkeypatch):
    await rig.start(permission_mode="auto")
    await rig.send({"pause": 30})
    await _until_read(rig)
    again = rig.adapter._hand_over_again

    async def cancelled_first(session):
        await rig.adapter.interrupt("s1")
        await again(session)

    monkeypatch.setattr(rig.adapter, "_hand_over_again", cancelled_first)
    await _a_stop_nobody_asked_for(rig)
    await rig.quiet()

    assert len(said_to_codex(rig)) == 1
    assert [event.type for event in rig.events][2:] == ["waiting_for_input"]


async def test_an_answer_that_came_just_before_the_stop_is_enough(rig):
    await rig.start(permission_mode="auto")
    await rig.send()
    await rig.until("waiting_for_input")
    await _a_stop_nobody_asked_for(rig)
    await rig.quiet()

    assert len(said_to_codex(rig)) == 1 and len(rig.of("waiting_for_input")) == 1


async def test_what_the_person_was_told_of_is_not_gone_on_with(rig):
    """A turn that failed, and a message that Codex refused: each was said, and trying again is theirs to decide."""
    await rig.start(permission_mode="auto")
    await rig.send({"fails": True})
    await rig.until("error")
    await rig.quiet()
    await _a_stop_nobody_asked_for(rig)
    await rig.quiet()
    assert len(said_to_codex(rig)) == 1

    async def refused(*args, **how):
        raise ValueError("too large")

    session_of(rig).thread.turn = refused
    await rig.adapter.send_message("s1", "a picture")
    await rig.until("error", 2)
    await _a_stop_nobody_asked_for(rig)
    await rig.quiet()
    assert len(said_to_codex(rig)) == 1


async def test_an_answer_whose_turn_ended_as_the_stop_began_is_enough(rig, monkeypatch):
    await rig.start(permission_mode="auto")
    await rig.send({"pause": 0.3})
    await _until_read(rig)
    session = session_of(rig)

    async def ends_by_itself(*args):
        await asyncio.wait({session.stream_task}, timeout=5)

    monkeypatch.setattr(rig.adapter, "_ask_to_stop", ends_by_itself)
    await _a_stop_nobody_asked_for(rig)
    await rig.quiet()

    assert len(said_to_codex(rig)) == 1
    assert [event.type for event in rig.events][2:] == ["assistant_message", "waiting_for_input"]


async def test_a_message_that_was_added_to_a_turn_of_codexs_own_is_answered_too(rig):
    await rig.start(permission_mode="auto")
    await rig.send({"alone": [{"pause": 30}]})
    await rig.until("task_update")
    await rig.adapter.send_message("s1", "And this")
    await _until_read(rig)

    await _a_stop_nobody_asked_for(rig)

    await rig.until("assistant_message", 2)
    assert [texts for _, texts in said_to_codex(rig)][1:] == [["And this"], [codex_adapter._GO_ON]]


async def test_a_message_that_codexs_own_turn_had_read_is_gone_on_with(rig):
    """Codex adds a message to a turn that it began a moment before. That one runs with older settings and is ended."""
    await rig.start(permission_mode="auto")
    session = session_of(rig)
    turn = session.thread.turn

    async def added_to_its_own(*args, **how):
        handle = await turn(*args, **how)
        session.has_read(session.unread[0].handed)
        session.begun = "another"
        return handle

    session.thread.turn = added_to_its_own
    await rig.send({"pause": 30})

    await rig.until("assistant_message")
    assert [texts for _, texts in said_to_codex(rig)][1:] == [[codex_adapter._GO_ON]]


async def test_a_codex_that_adds_each_message_to_a_turn_of_its_own_is_given_up_with_words(rig, monkeypatch):
    await rig.start(permission_mode="auto")

    def always_another(self, value):
        self.__dict__["begun"] = None if value is None else "another"

    session_class = type(session_of(rig))
    monkeypatch.setattr(session_class, "begun", property(lambda self: "another", always_another), raising=False)
    await asyncio.wait_for(rig.adapter.send_message("s1", "do not lose me"), 20)

    assert (await rig.until("error")).data["message"] == codex_adapter._WORKS_ALONE
    assert (await rig.until("session_ended")).data["reason"] == "crashed"
    assert rig.of("waiting_for_input") == []


@pytest.mark.parametrize("rig", [("--works-alone",)], indirect=True)
async def test_a_codex_that_works_by_itself_each_time_is_given_up(rig):
    """As with a goal that was set in the terminal."""
    await rig.start(thread_id="t1")

    assert (await rig.until("error")).data["message"] == codex_adapter._WORKS_ALONE
    assert (await rig.until("session_ended")).data["reason"] == "crashed"
    assert session_of(rig).client.pid() is None


async def test_a_summary_says_nothing_and_the_next_message_waits_for_it(rig):
    await rig.start()
    await rig.adapter.compact("s1")
    await asyncio.sleep(0.1)
    assert session_of(rig).at_work()

    await rig.adapter.send_message("s1", "Hello")

    await rig.until("waiting_for_input")
    await rig.quiet()
    assert len(rig.of("waiting_for_input")) == 1 and rig.of("task_update", "error") == []
    assert said_to_codex(rig) == [("turn/start", ["Hello"])] or said_to_codex(rig)[-1] == ("turn/start", ["Hello"])


# -- a Codex nobody has looked at ----------------------------------------------------------------------------------------


@pytest.mark.parametrize("rig", [("--version=0.148.0",), ("--with=goals",), ("--with=something_new",)], indirect=True)
async def test_a_codex_nobody_looked_at_does_not_claim_to_ask(rig):
    with pytest.raises(CodexCannotAsk) as why:
        await rig.start(permission_mode="default")
    assert "Codex decides" in str(why.value)
    assert [message for message in rig.got() if message.get("method") == "thread/start"] == []

    await rig.start(permission_mode="auto")
    assert rig.adapter.set_session_permission_mode("s1", "default") is False
    assert (await rig.until("error")).data["message"] == str(why.value)
    assert (await rig.until("session_permission_mode")).data == {"permission_mode": "auto"}
    assert session_of(rig).mode == "auto"


# -- what nobody would stop ----------------------------------------------------------------------------------------------

# A command that ends at once when Codex ends it, and what it had started in a session of its own.
WITH_A_CHILD_APART = (
    f"{sys.executable} -c \"import subprocess, sys; subprocess.run([sys.executable, '-c', "
    "'import time; open(chr(98), chr(119)); time.sleep(1.5); open(chr(108), chr(119))'], start_new_session=True)\""
)


@pytest.mark.parametrize("rig", [("--ends-commands",)], indirect=True)
async def test_what_a_command_started_apart_is_ended_when_codex_ends_the_command_itself(rig):
    await rig.start(permission_mode="auto")
    await rig.send({"command": WITH_A_CHILD_APART})
    await began(rig, "b")

    await rig.adapter.interrupt("s1")

    await asyncio.sleep(1.8)
    assert not (rig.project / "l").exists()


@pytest.mark.parametrize("command", ["touch b; sleep 1.5; touch l", WITH_A_CHILD_APART], ids=["plain", "apart"])
async def test_what_ran_when_codex_crashed_is_ended(rig, command):
    await rig.start(permission_mode="auto")
    await rig.send({"command": command})
    await began(rig, "b")
    await asyncio.sleep(0.5)

    session_of(rig).client._client._sync._proc.kill()

    assert (await rig.until("error")).data["message"] == ENGINE_STOPPED
    await asyncio.sleep(1.8)
    assert not (rig.project / "l").exists()


# -- programs of the project ---------------------------------------------------------------------------------------------

SERVERS = {"mine": {"command": "python3", "args": ["server.py"]}, "other": {"command": "true"}}
WITH_BOTH = (f"--servers={json.dumps(SERVERS)}", f"--hooks={json.dumps([{'eventName': 'postToolUse', 'command': './x.sh'}, {'eventName': 'stop'}])}")


def configs(rig) -> list:
    return [m["params"].get("config") for m in rig.got() if m.get("method") in ("thread/start", "thread/resume")]


LEFT_OUT = {"hooks": {"state": {"h0": {"enabled": False}}}, "mcp_servers": {"mine": {"enabled": False}}}


@pytest.mark.parametrize("rig", [WITH_BOTH], indirect=True)
async def test_what_lies_in_the_project_is_left_out_and_said(rig):
    await rig.start()

    assert configs(rig) == [LEFT_OUT]
    assert (await rig.until("session_left_out")).data == {"servers": ["mine"], "hooks": ["PostToolUse"]}
    # Said once, however often Codex begins again.
    await rig.send({"pause": 5})
    await rig.quiet()
    await rig.adapter.interrupt("s1")
    assert configs(rig) == [LEFT_OUT] * 2 and len(rig.of("session_left_out")) == 1


@pytest.mark.parametrize("rig", [WITH_BOTH], indirect=True)
@pytest.mark.parametrize("how", [{"sandbox": "read_only"}, {"sandbox": "full_access"}, {"permission_mode": "auto"}])
async def test_it_stays_where_each_change_is_asked_until_that_is_changed(rig, how):
    await rig.start(**how)
    assert configs(rig) == [None] and rig.of("session_left_out") == []

    # Before the first message as well as after it.
    rig.adapter.set_session_sandbox("s1", "workspace_write")
    rig.adapter.set_session_permission_mode("s1", "default")
    await rig.send()
    await rig.until("waiting_for_input")
    assert configs(rig) == [None, LEFT_OUT]
    assert (await rig.until("session_left_out")).data["servers"] == ["mine"]
    # And back.
    rig.adapter.set_session_sandbox("s1", "read_only")
    await rig.send()
    await rig.until("waiting_for_input", 2)
    assert configs(rig) == [None, LEFT_OUT, None]


@pytest.mark.parametrize("rig", [("--nothing-kept",)], indirect=True)
async def test_a_change_before_the_first_message_begins_the_conversation_anew(rig):
    """Codex keeps none that nobody has written in."""
    told = []
    rig.adapter.on_new_thread = lambda session_id: told.append((session_id, rig.adapter.thread_of(session_id)))
    await rig.start(sandbox="read_only")
    rig.adapter.set_session_sandbox("s1", "workspace_write")

    await rig.adapter.send_message("s1", "Hello")
    await rig.until("waiting_for_input")

    assert rig.of("error") == [] and told == [("s1", "t2")]
    assert [m["params"]["threadId"] for m in rig.got() if m.get("method") == "turn/start"] == ["t2"]


@pytest.mark.parametrize("rig", [("--servers=" + json.dumps({"x": {"command": "npx", "args": ["tool"]}}),)], indirect=True)
async def test_a_server_whose_name_turns_up_in_the_project_is_left_out_from_then_on(rig):
    """A subagent has the servers started once more, so the next start of ours can be too late."""
    await rig.start()
    assert configs(rig) == [None]
    (rig.project / "node_modules" / "tool").mkdir(parents=True)
    await rig.send({"changes": []}, {"pause": 5})

    assert (await rig.until("session_left_out")).data["servers"] == ["x"]
    assert configs(rig) == [None, {"mcp_servers": {"x": {"enabled": False}}}]


@pytest.mark.parametrize(
    "rig",
    [("--hooks=" + json.dumps([{"eventName": "stop", "command": "./x.sh", "isManaged": True}]),)],
    indirect=True,
)
async def test_a_hook_from_the_project_that_nobody_can_leave_out_is_said(rig):
    with pytest.raises(CodexCannotAsk, match="A hook for Stop"):
        await rig.start()
    await rig.start(sandbox="read_only")
    rig.adapter.set_session_sandbox("s1", "workspace_write")
    await rig.adapter.send_message("s1", "Hello")

    assert "A hook for Stop" in (await rig.until("error")).data["message"]
    assert [m for m in rig.got() if m.get("method") == "turn/start"] == []


# -- no end of new ones --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("rig", [("--no-settings-at-first", '--settings={"sandbox_mode": "read-only"}')], indirect=True)
async def test_the_sandbox_that_is_known_at_a_later_start_is_kept(rig):
    """Else what was chosen would never be what this Codex was started for, and another one would be started without end."""
    await rig.start(permission_mode="auto", sandbox=None)
    rig.adapter.set_session_permission_mode("s1", "default")

    await asyncio.wait_for(rig.adapter.send_message("s1", "Hello"), 5)
    await rig.until("waiting_for_input")

    assert session_of(rig).sandbox == "read_only"
    assert len(configs(rig)) == 2


async def test_restarts_without_a_turn_in_between_come_to_an_end(rig, monkeypatch):
    """Whatever the reason. The message is kept for the next start."""
    await rig.start(permission_mode="auto")
    monkeypatch.setattr(codex_adapter._CodexSession, "needs_another_codex", lambda self: not (self._ended or self.closing))

    await asyncio.wait_for(rig.adapter.send_message("s1", "do not lose me"), 10)

    assert (await rig.until("error")).data["message"] == codex_adapter._NO_END_OF_STARTS
    assert (await rig.until("session_ended")).data["reason"] == "crashed"
    assert len(configs(rig)) == 1 + codex_adapter._STARTS_IN_A_ROW
    monkeypatch.undo()
    await rig.start(permission_mode="auto", thread_id="t1")
    await rig.adapter.send_message("s1", "Hello")
    await rig.until("assistant_message")
    assert said_to_codex(rig)[-1] == ("turn/start", ["do not lose me", "Hello"])


async def test_a_turn_makes_room_for_restarts_again(rig):
    await rig.start(permission_mode="auto")
    for at in range(codex_adapter._STARTS_IN_A_ROW + 2):
        rig.adapter.set_session_permission_mode("s1", ("default", "auto")[at % 2])
        await rig.adapter.send_message("s1", "Hello")
        await rig.until("waiting_for_input", at + 1)

    assert rig.of("error") == []


@pytest.mark.parametrize("rig", [("--servers=" + json.dumps({"x": {"command": "npx", "args": ["tool"]}}),)], indirect=True)
async def test_work_that_was_cut_off_for_a_server_is_said(rig):
    await rig.start()
    (rig.project / "node_modules" / "tool").mkdir(parents=True)
    await rig.send({"changes": []}, {"pause": 5})

    await rig.until("session_left_out")
    await rig.quiet()

    (said,) = rig.of("session_left_out")
    assert said.data == {"servers": ["x"], "cut_off": True}
    # At rest, and the person hears why before that.
    assert rig.events[-1].type == "waiting_for_input" and len(rig.of("waiting_for_input")) == 1


async def test_what_was_put_in_the_background_outlives_a_crash_at_rest(rig):
    await rig.start(permission_mode="auto")
    await rig.send({"command": "(touch began; sleep 1.6; touch late) >/dev/null 2>&1 & sleep 0.6"})
    await began(rig)
    await rig.until("waiting_for_input")
    await rig.quiet()

    session_of(rig).client._client._sync._proc.kill()

    await rig.until("error")
    await asyncio.sleep(1.5)
    assert (rig.project / "late").exists()


# -- where MCP servers are started ---------------------------------------------------------------------------------------

STAYS = {"x": {"command": "npx", "args": ["some-server"]}, "here": {"command": "npx", "args": ["some-server", "./data"]}}


@pytest.mark.parametrize("rig", [("--servers=" + json.dumps(STAYS),)], indirect=True)
async def test_a_server_that_can_do_without_the_project_is_started_away_from_it(rig, tmp_path):
    folder = tmp_path / "own" / "start"
    rig.adapter._servers_start_in = str(folder)
    await rig.start()

    assert configs(rig) == [{"mcp_servers": {"x": {"cwd": str(folder)}}}]
    assert rig.of("session_left_out") == []
    # It stays empty, whoever is started there.
    with pytest.raises(PermissionError):
        (folder / ".npmrc").write_text("x")
    # Not where each change is asked.
    rig.adapter.set_session_sandbox("s1", "read_only")
    await rig.send()
    await rig.until("waiting_for_input")
    assert configs(rig)[1:] == [None]


@pytest.mark.parametrize("rig", [("--servers=" + json.dumps(STAYS),)], indirect=True)
@pytest.mark.parametrize("what", ["something in it", "a link"])
async def test_a_folder_that_is_not_empty_is_not_used(rig, tmp_path, what):
    folder = tmp_path / "start"
    other = tmp_path / "other"
    other.mkdir()
    if what == "a link":
        folder.symlink_to(other)
    else:
        folder.mkdir()
        (folder / ".npmrc").write_text("x")
    rig.adapter._servers_start_in = str(folder)
    await rig.start()

    assert configs(rig) == [None]
    (other / "still mine").write_text("x")


@pytest.mark.parametrize("rig", [("--servers=" + json.dumps(STAYS), "--does-not-start=x,here,x")], indirect=True)
async def test_a_server_that_does_not_start_there_is_said_once(rig, tmp_path):
    rig.adapter._servers_start_in = str(tmp_path / "start")
    await rig.start()
    await rig.send({"pause": 5})
    await rig.quiet()
    await rig.adapter.interrupt("s1")
    await rig.quiet()
    assert len(configs(rig)) == 2

    # The one that was left in the project has trouble of its own, which is no news of ours.
    assert [event.data for event in rig.of("session_left_out")] == [{"not_started": ["x"]}]
