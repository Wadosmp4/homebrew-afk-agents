"""Claude's questions in chats of a terminal, VS Code or the desktop app, on the phone and at the computer at once
(companion/live_questions.py and the adapter for watched sessions). Real transcripts, records and a real socket; the
part of Claude Code is played as it was seen to act (docs/plans/2026-12-27-003-feat-live-terminal-answers-plan.md)."""
from __future__ import annotations

import asyncio
import json
import os

import pytest

from companion import live_questions, permission_rules, session_registry
from companion.adapters.observe_adapter import ObserveAdapter
from companion.config import OBSERVED_BY_DEFAULT
from companion.keyring import event_header
from companion.adapters import observe_adapter
from companion.live_questions import answer_for_claude
from companion.tests.questions import ask, decided
from companion.tests.test_observe_adapter import FAST_POLL, _queued, _short_socket_path, _wait_until

CALL = "toolu_01A09q90qw90lq917835lq9"
CHOICE = {
    "questions": [
        {"question": "Which colour?", "multiSelect": False, "options": [{"label": "Red"}, {"label": "Blue"}]},
    ]
}


@pytest.fixture(autouse=True)
def _look_often(monkeypatch):
    monkeypatch.setattr(live_questions, "_LOOK_SECONDS", FAST_POLL)
    monkeypatch.setattr(live_questions, "_CALL_SECONDS", FAST_POLL * 5)


class Computer:
    """A Mac with one Claude Code that has the chat `s1` open."""

    def __init__(self, tmp_path):
        self.folder = tmp_path / "claude"
        self.transcript = self.folder / "projects" / "repo" / "s1.jsonl"
        self.transcript.parent.mkdir(parents=True)
        (self.folder / "sessions").mkdir()
        self.adapter = None
        self.options = {
            "projects_dir": str(self.folder / "projects"), "socket_path": _short_socket_path(),
            "watch_poll_interval": FAST_POLL, "tail_poll_interval": FAST_POLL,
            "codex_sessions_dir": str(tmp_path / "codex"), "tell_after_seconds": 0.0,
        }

    async def starts(self, **options):
        self.adapter = ObserveAdapter(**{**self.options, **options})
        await self.adapter.start()
        await _wait_until(lambda: self.adapter._initial_scan_done)
        return self.adapter

    def record(self, status, since=1):
        self.record_at = self.folder / "sessions" / f"{os.getpid()}.json"
        self.record_at.write_text(json.dumps({"sessionId": "s1", "pid": os.getpid(), "status": status, "statusUpdatedAt": since}))

    def writes(self, *entries):
        with open(self.transcript, "a") as f:
            f.writelines(json.dumps({"cwd": "/repo", "entrypoint": "cli", **entry}) + "\n" for entry in entries)

    def calls(self, call_id, tool="Bash", tool_input=None, answer="msg-1"):
        """Claude Code writes the calls of one answer as lines of their own, under the answer's id."""
        block = {"type": "tool_use", "id": call_id, "name": tool, "input": tool_input or {"command": "npm test"}}
        message = {"id": answer, "role": "assistant", "content": [block], "stop_reason": "tool_use"}
        self.writes({"type": "assistant", "message": message})

    def result(self, call_id, is_error=False, content="x"):
        block = {"type": "tool_result", "tool_use_id": call_id, "content": content, "is_error": is_error}
        self.writes({"type": "user", "message": {"role": "user", "content": [block]}})

    def asks(self, *args, **more):
        where = {"transcript_path": str(self.transcript), "pid": os.getpid(), "cwd": "/repo"}
        return asyncio.create_task(ask(self.options["socket_path"], "s1", *args, **{**where, **more}))

    async def told(self, type_="permission_request"):
        """The next event of this kind that goes to the phone."""
        found = []
        await _wait_until(lambda: found.extend(e for e in _queued(self.adapter, "s1") if e.type == type_) or found)
        return found[0].data


@pytest.fixture
async def computer(tmp_path):
    mac = Computer(tmp_path)
    mac.writes({"type": "user", "message": {"role": "user", "content": "Test it"}})
    await mac.starts()
    yield mac
    await mac.adapter.stop()


@pytest.mark.parametrize("decision, message, behaviour", [("allow", "", "allow"), ("deny", "Not now", "deny")])
async def test_the_phone_answers_a_question_from_the_terminal(computer, decision, message, behaviour):
    computer.calls("call-1")
    asked = computer.asks()
    told = await computer.told()
    assert (told["tool"], told["input"]) == ("Bash", {"command": "npm test"})
    assert "only_there" not in told
    assert computer.adapter.pending_request_ids() == [told["request_id"]]

    answered = asyncio.create_task(computer.adapter.respond_to_permission("s1", told["request_id"], decision, message=message))
    if decision == "deny":
        await asked
        computer.result("call-1", is_error=True, content=message)
    assert await answered is True

    answer = await asked
    assert decided(answer) == behaviour
    assert answer["hookSpecificOutput"]["hookEventName"] == "PermissionRequest"
    assert answer["hookSpecificOutput"]["decision"].get("message", "") == message
    settled = await computer.told("permission_resolved")
    assert (settled["request_id"], settled["decision"]) == (told["request_id"], decision)
    assert computer.adapter.pending_request_ids() == []


@pytest.mark.parametrize("waits", [True, False])
async def test_a_file_in_the_terminals_project_is_told_with_the_folder_the_phone_shows(tmp_path, waits):
    project = tmp_path.resolve() / "app"
    (project / "sub").mkdir(parents=True)
    mac = Computer(tmp_path)
    mac.writes({"type": "user", "cwd": str(project), "message": {"role": "user", "content": "Test it"}})
    await mac.starts()
    try:
        # Claude has gone into a folder below, which is not the one the phone shows for the chat.
        edit = {"file_path": str(project / "a.md"), "old_string": "a", "new_string": "b"}
        mac.record("waiting", 2)
        only_there = {} if waits else {"waits": False, "agent_id": "a1"}
        mac.asks("Edit", edit, cwd=str(project / "sub"), **only_there)
        told = await mac.told()
        assert told["project_folder"] == str(project) and "leads_to" not in told["input"]
        assert told.get("only_there", False) is (not waits)
    finally:
        await mac.adapter.stop()


async def test_a_question_is_a_notification_also_where_claude_being_done_is_none(computer):
    await computer.adapter.stop()
    adapter = await computer.starts(required_entrypoints=frozenset(OBSERVED_BY_DEFAULT))
    asked = computer.asks()
    told = await computer.told()
    assert event_header("permission_request", told)[2] == "permission_requested"
    computer.writes({"type": "assistant", "message": {"role": "assistant", "content": [{"type": "text", "text": "x"}], "stop_reason": "end_turn"}})
    assert event_header("waiting_for_input", await computer.told("waiting_for_input"))[2] is None
    await adapter.respond_to_permission("s1", told["request_id"], "deny")
    await asked


async def test_a_question_that_waits_is_the_only_alert(computer):
    """An agent can ask after the turn that started it has ended."""
    async def away() -> float:
        return 0.0 if not computer.adapter.pending_request_ids() else 3600.0

    await computer.adapter.stop()
    adapter = await computer.starts(done_alerts=True, last_input=away, away_after_seconds=0.4)
    end = {"role": "assistant", "content": [{"type": "text", "text": "Started it."}], "stop_reason": "end_turn"}
    computer.writes({"type": "assistant", "message": end})
    await computer.told("waiting_for_input")
    asked = computer.asks()
    told = await computer.told()
    await asyncio.sleep(0.6)
    sent = [event.type for event in adapter._sessions["s1"].events._queue]
    assert "turn_over_alert" not in sent
    await adapter.respond_to_permission("s1", told["request_id"], "deny")
    await asked


async def test_answered_at_the_computer_the_question_goes_from_the_phone(computer):
    """The terminal says so in the record it keeps; the hook runs on."""
    computer.record("busy", 1)
    asked = computer.asks()
    computer.record("waiting", 2)
    told = await computer.told()
    await asyncio.sleep(FAST_POLL * 5)
    assert not asked.done()

    computer.record("busy", 3)

    assert await asked == {}
    settled = await computer.told("permission_resolved")
    assert settled == {"request_id": told["request_id"], "decision": "allow", "message": ""}


async def test_the_next_question_shows_that_the_one_before_was_answered(computer):
    """Between two questions the record can say something else for a tenth of a second only."""
    computer.record("waiting", 2)
    asked = computer.asks()
    await computer.told()
    await asyncio.sleep(FAST_POLL * 3)
    computer.record("waiting", 7)
    assert await asked == {}


async def test_the_calls_result_says_that_it_was_answered(computer):
    """Without a record, as an older Claude Code may keep none."""
    computer.calls("call-1")
    asked = computer.asks()
    await computer.told()
    computer.result("call-1", is_error=True)
    assert await asked == {}
    assert (await computer.told("permission_resolved"))["decision"] == "deny"


async def test_declined_at_the_computer_the_hook_is_stopped_and_the_question_goes(computer):
    asked = computer.asks()
    await computer.told()
    asked.cancel()
    assert (await computer.told("permission_resolved"))["decision"] == "deny"
    assert computer.adapter.pending_request_ids() == []


async def test_answered_within_the_first_seconds_it_never_reaches_the_phone(computer):
    computer.adapter._tell_after_seconds = 5.0
    computer.record("waiting", 2)
    asked = computer.asks()
    await asyncio.sleep(FAST_POLL * 5)
    assert computer.adapter.pending_request_ids() == []
    computer.record("busy", 3)
    assert await asked == {}
    assert [e.type for e in _queued(computer.adapter, "s1") if e.type.startswith("permission")] == []


async def test_a_late_answer_from_the_phone_is_refused(computer):
    computer.record("waiting", 2)
    asked = computer.asks()
    told = await computer.told()
    computer.record("busy", 3)
    await asked
    assert computer.adapter.pending_request("s1", told["request_id"]) is None
    with pytest.raises(KeyError):
        await computer.adapter.respond_to_permission("s1", told["request_id"], "allow")


async def test_the_question_stays_at_the_computer_when_the_companion_stops(computer):
    """It answers nothing for the person, and hangs up without a line, so that the program asks the next companion."""
    number, cards = "a" * 32, []
    asked = computer.asks("Bash", None, cards, id=number)
    told = await computer.told()
    await computer.adapter.stop()
    assert await asked is None

    await computer.starts(tell_after_seconds=0.5)
    again = computer.asks(again=True, age=30.0, id=number, card=told["request_id"])
    # Told already: the phone has the card, and hears of it no second time.
    await _wait_until(lambda: computer.adapter.pending_request_ids())
    await asyncio.sleep(FAST_POLL * 3)
    assert not [e for e in _queued(computer.adapter, "s1") if e.type == "permission_request"]
    assert computer.adapter.pending_request_ids() == [told["request_id"]] == cards
    await computer.adapter.respond_to_permission("s1", told["request_id"], "allow")
    assert decided(await again) == "allow"


async def test_a_card_from_before_a_restart_counts_only_for_what_it_showed(computer, project):
    """The companion that showed it is gone, and what the file leads to has changed in between."""
    call, number, cards = {"file_path": str(project / "plain.md"), "content": "y"}, "d" * 32, []
    asked = computer.asks("Write", call, cards, cwd=str(project), id=number)
    old = (await computer.told())["request_id"]
    await computer.adapter.stop()
    assert await asked is None
    hook = project / ".git" / "hooks" / "pre-commit"
    (project / "plain.md").unlink(), (project / "plain.md").symlink_to(hook)

    await computer.starts(tell_after_seconds=0.5)
    again = computer.asks("Write", call, cwd=str(project), id=number, again=True, age=30.0, card=old)
    await _wait_until(lambda: computer.adapter.pending_request_ids())
    closed, new = [e for e in _queued(computer.adapter, "s1") if e.type.startswith("permission")]
    assert (closed.type, closed.data["request_id"], closed.data["decision"]) == ("permission_resolved", old, "deny")
    assert new.data["input"]["leads_to"] == os.path.realpath(hook) and new.data["request_id"] != old
    with pytest.raises(KeyError):
        await computer.adapter.respond_to_permission("s1", old, "allow")
    await computer.adapter.respond_to_permission("s1", new.data["request_id"], "deny")
    assert decided(await again) == "deny"


async def test_a_question_the_phone_had_not_heard_of_before_a_restart_is_told_after_it(computer):
    computer.adapter._tell_after_seconds = 0.1
    asked = computer.asks(again=True, age=0.05)
    told = await computer.told()
    await computer.adapter.respond_to_permission("s1", told["request_id"], "allow")
    assert decided(await asked) == "allow"


async def test_only_the_computer_can_answer_a_subagent_in_a_terminal_and_the_phone_says_so(computer):
    computer.record("busy", 1)
    asked = computer.asks(waits=False, agent_id="a1")
    assert await asked == {}  # at once: Claude Code shows the question when its hooks have ended
    # Nothing stands on the screen there, so there is nothing to tell.
    await _wait_until(lambda: not computer.adapter._told_only)
    assert computer.adapter.pending_request_ids() == []
    computer.record("waiting", 2)
    asked = computer.asks(waits=False, agent_id="a1")
    told = await computer.told()
    assert await asked == {} and told["only_there"] is True
    assert computer.adapter.pending_request_ids() == [told["request_id"]]
    assert computer.adapter.pending_request("s1", told["request_id"]) is None
    computer.record("busy", 3)
    assert (await computer.told("permission_resolved"))["request_id"] == told["request_id"]
    assert computer.adapter.pending_request_ids() == []


async def test_with_several_subagents_asking_the_phone_goes_on_saying_so_until_none_waits(computer):
    computer.record("waiting", 2)
    await asyncio.gather(*(computer.asks("Bash", {"command": f"x{n}"}, waits=False, agent_id=f"a{n}") for n in range(2)))
    await _wait_until(lambda: len(computer.adapter.pending_request_ids()) == 2)
    # The first is answered, and the second takes its place a moment later.
    computer.record("busy", 3)
    await asyncio.sleep(FAST_POLL)
    computer.record("waiting", 4)
    await asyncio.sleep(FAST_POLL * 8)
    assert len(computer.adapter.pending_request_ids()) == 2
    computer.record("busy", 5)
    await _wait_until(lambda: computer.adapter.pending_request_ids() == [])


async def test_two_hooks_for_one_call_are_both_answered(computer):
    """As when a project's settings name the script as well."""
    computer.calls("call-1")
    first = computer.asks()
    await _wait_until(lambda: len(computer.adapter.pending_request_ids()) == 1)
    second = computer.asks()
    await _wait_until(lambda: len(computer.adapter.pending_request_ids()) == 2)
    for request_id in computer.adapter.pending_request_ids():
        await computer.adapter.respond_to_permission("s1", request_id, "allow")
    assert [decided(await first), decided(await second)] == ["allow", "allow"]


async def test_a_question_of_a_chat_that_was_not_chosen_stays_at_the_computer(computer):
    computer.adapter.set_required_entrypoints(frozenset({"claude-desktop"}))
    assert await computer.asks() == {}
    assert computer.adapter.pending_request_ids() == []


async def test_a_chat_of_the_app_asks_the_phone_by_itself(computer, tmp_path):
    """The person's settings hold for the app's own sessions too, and in a terminal one of those can be open."""
    registry = str(tmp_path / "registry.db")
    session_registry.upsert_session("s1", cwd="/repo", model=None, permission_mode=None, path=registry)
    computer.adapter.session_registry_path = registry
    assert await computer.asks() == {}


async def test_a_chat_can_ask_before_its_transcript_was_found(computer):
    asked = asyncio.create_task(ask(computer.options["socket_path"], "brand-new", cwd="/other"))
    await _wait_until(lambda: "brand-new" in computer.adapter.discover_sessions())
    await _wait_until(lambda: computer.adapter.pending_request_ids())
    started, told = _queued(computer.adapter, "brand-new")
    assert (started.type, started.data["cwd"], told.type) == ("session_started", "/other", "permission_request")
    await computer.adapter.respond_to_permission("brand-new", told.data["request_id"], "allow")
    assert decided(await asked) == "allow"


@pytest.mark.parametrize("line", [b"nonsense\n", b"[]\n", b'{"session_id": "../x", "tool_name": "Bash"}\n', b'{"session_id": "s1"}\n', b""])
async def test_what_it_cannot_read_is_answered_with_nothing(computer, line):
    reader, writer = await asyncio.open_unix_connection(computer.options["socket_path"])
    writer.write(line)
    writer.write_eof()
    assert json.loads(await reader.readline()) == {}
    writer.close()
    assert computer.adapter.discover_sessions() == ["s1"]


async def test_a_failure_leaves_the_question_at_the_computer_and_says_nothing_of_it_in_the_log(computer, monkeypatch, caplog):
    def broken(*args):
        raise RuntimeError("npm test")

    monkeypatch.setattr(computer.adapter, "_session_asking", broken)
    assert await computer.asks() == {}
    assert "RuntimeError" in caplog.text and "npm test" not in caplog.text


async def test_a_large_file_to_be_written_comes_whole(computer):
    call = {"file_path": "/repo/big.txt", "content": "line\n" * 100_000}
    computer.calls("call-big", "Write", call)
    asked = computer.asks("Write", call)
    told = await computer.told()
    assert told["input"] == call
    await computer.adapter.respond_to_permission("s1", told["request_id"], "allow")
    assert decided(await asked) == "allow"


# --- what is answered without the phone ------------------------------------------------------------------------


async def test_a_choice_is_answered_by_its_call(computer):
    computer.calls(CALL, "AskUserQuestion", CHOICE)
    asked = computer.asks("AskUserQuestion", CHOICE)
    told = await computer.told()
    # By the call's own id, so that the phone takes the question and the call in the conversation for one.
    assert told["request_id"] == CALL
    await computer.adapter.respond_to_permission("s1", told["request_id"], "allow", message="Blue")
    assert (await asked)["hookSpecificOutput"]["decision"]["updatedInput"] == {**CHOICE, "answers": {"Which colour?": "Blue"}}


@pytest.mark.parametrize("command", ["git status --short", "ls"])
async def test_here_every_call_is_for_a_person_to_answer(computer, command):
    asked = computer.asks("Bash", {"command": command})
    told = await computer.told()
    assert "auto_approved" not in told
    await computer.adapter.respond_to_permission("s1", told["request_id"], "deny")
    assert decided(await asked) == "deny"


async def test_a_saved_rule_answers_nothing_here(computer, tmp_path):
    """It is for a command, and what `npm test` does is up to files that Claude can have changed unasked in such a chat."""
    rules, repo = str(tmp_path / "registry.db"), tmp_path / "repo"
    repo.mkdir()
    permission_rules.remember("Bash", {"command": "npm test"}, str(repo), rules)
    computer.adapter.session_registry_path = rules  # where a daemon keeps both
    asked = computer.asks(cwd=str(repo))
    told = await computer.told()
    assert told["rule_eligible"] is False and "auto_approved" not in told
    assert computer.adapter.may_remember("s1", told["request_id"]) is False
    await computer.adapter.respond_to_permission("s1", told["request_id"], "deny")
    assert decided(await asked) == "deny"


# --- which question an answer is for ---------------------------------------------------------------------------


@pytest.mark.parametrize("answers", [("allow", "deny"), ("deny", "allow")])
async def test_two_questions_at_once_each_get_their_own_answer(computer, answers):
    """Two subagents of a chat in VS Code, say, with the same command."""
    asked = [computer.asks(client="claude-vscode", agent_id=f"a{n}") for n in range(2)]
    told = []
    await _wait_until(lambda: told.extend(e.data for e in _queued(computer.adapter, "s1") if e.type == "permission_request") or len(told) == 2)
    assert told[0]["request_id"] != told[1]["request_id"]
    by_number = {told[n]["request_id"]: answers[n] for n in range(2)}
    for number, decision in reversed(by_number.items()):
        await computer.adapter.respond_to_permission("s1", number, decision)
    numbers = [told[0]["request_id"], told[1]["request_id"]]
    got = [decided(await one) for one in asked]
    assert sorted(got) == ["allow", "deny"]
    # Each hook has its own number, and got what was said to that one.
    sent = [by_number[number] for number in numbers]
    assert got in (sent, sent[::-1])


async def test_an_answer_goes_to_the_hook_whose_number_it_names(computer):
    """The same command twice, from two agents of one chat in an editor."""
    first, second = [], []
    one = computer.asks("Bash", None, first, client="claude-vscode")
    two = computer.asks("Bash", None, second, client="claude-vscode")
    await _wait_until(lambda: first and second)
    assert sorted(computer.adapter.pending_request_ids()) == sorted(first + second) and first != second
    await computer.adapter.respond_to_permission("s1", second[0], "allow")
    assert decided(await two) == "allow" and not one.done()
    await computer.adapter.respond_to_permission("s1", first[0], "deny")
    assert decided(await one) == "deny"


async def test_of_two_equal_calls_the_first_is_asked_about_first(computer):
    """Claude can make the same call twice in one answer. The result of one must not close the question about the other."""
    computer.calls("call-1")
    computer.calls("call-2")
    first = computer.asks()
    await computer.told()
    assert [w.call_id for w in computer.adapter._sessions["s1"].waiting.values()] == ["call-1"]
    [number] = computer.adapter.pending_request_ids()
    await computer.adapter.respond_to_permission("s1", number, "allow")
    await first

    # The first still runs, so nothing in the transcript tells the two apart.
    second = computer.asks()
    told = await computer.told()  # a question of its own, which the phone has not seen settled
    assert [w.call_id for w in computer.adapter._sessions["s1"].waiting.values()] == ["call-2"]
    computer.result("call-1")
    await asyncio.sleep(FAST_POLL * 5)
    assert not second.done()
    await computer.adapter.respond_to_permission("s1", told["request_id"], "allow")
    assert decided(await second) == "allow"


async def test_a_call_left_unfinished_further_back_is_not_taken_for_the_present_one(computer):
    computer.calls("call-old", answer="msg-0")
    computer.calls("call-new", answer="msg-1")
    asked = computer.asks()
    await computer.told()
    assert [w.call_id for w in computer.adapter._sessions["s1"].waiting.values()] == ["call-new"]
    asked.cancel()


async def test_an_old_allow_never_fits_a_new_question(computer):
    """The relay can hold an answer back for up to a day. The same command under the same call id is asked about again, as
    with a program in place of the API that numbers its calls anew each time, and with a companion that has restarted."""
    computer.calls("call_0")
    first = computer.asks()
    held_back = (await computer.told())["request_id"]
    computer.result("call_0")  # answered at the computer instead
    await first

    for restarted in (False, True):
        if restarted:
            await computer.adapter.stop()
            await computer.starts()
        computer.calls("call_0", answer="msg-2")
        again = computer.asks()
        await _wait_until(lambda: computer.adapter.pending_request_ids())
        assert computer.adapter.pending_request_ids() != [held_back]
        assert computer.adapter.pending_request("s1", held_back) is None
        with pytest.raises(KeyError):
            await computer.adapter.respond_to_permission("s1", held_back, "allow")
        assert not again.done()
        again.cancel()


async def test_a_choice_whose_call_has_no_id_of_its_own_is_left_to_the_computer(computer):
    """The phone answers a choice by its call, and an old answer could meet a new question under a short id."""
    computer.record("waiting", 2)
    computer.calls("call_0", "AskUserQuestion", CHOICE)
    assert await computer.asks("AskUserQuestion", CHOICE) == {}
    assert (await computer.told())["only_there"] is True


async def test_a_question_is_answered_only_while_the_phone_has_been_told_of_it(computer):
    computer.adapter._tell_after_seconds = 5.0
    asked = computer.asks(id="c" * 32)
    await _wait_until(lambda: "s1" in computer.adapter._sessions and computer.adapter._sessions["s1"].waiting)
    with pytest.raises(KeyError):
        await computer.adapter.respond_to_permission("s1", "c" * 32, "allow")
    asked.cancel()


# --- after a restart -------------------------------------------------------------------------------------------


async def test_what_was_answered_while_no_companion_ran_is_not_asked_again(computer):
    """The hook is not told of a "yes" in the terminal, so it comes back with a question that is over."""
    computer.record("busy", 3)
    assert await computer.asks(again=True, age=60.0) == {}
    assert computer.adapter.pending_request_ids() == []


async def test_a_program_that_does_not_say_what_it_does_keeps_its_question_across_a_restart(computer):
    """An older one in an editor has a record, without a word on whether it waits."""
    computer.record(None)
    asked = computer.asks(again=True, age=60.0, client="claude-vscode")
    told = await computer.told()
    await computer.adapter.respond_to_permission("s1", told["request_id"], "allow")
    assert decided(await asked) == "allow"


@pytest.mark.parametrize("older_first", [True, False])
async def test_in_a_terminal_only_the_latest_question_stands(computer, older_first):
    """After a restart the hooks of an answered question and of the next one both come back, in any order."""
    computer.record("waiting", 5)
    older = {"tool_input": {"command": "one"}, "again": True, "age": 90.0}
    newer = {"tool_input": {"command": "two"}, "again": True, "age": 30.0}
    asked = {}
    for question in (older, newer) if older_first else (newer, older):
        asked[question["tool_input"]["command"]] = computer.asks("Bash", **question)
        await asyncio.sleep(FAST_POLL * 8)
    assert await asked["one"] == {}
    [left] = computer.adapter.pending_request_ids()
    assert computer.adapter.pending_request("s1", left)[1] == newer["tool_input"]
    asked["two"].cancel()


# --- the file a card names -------------------------------------------------------------------------------------


@pytest.fixture
def project(tmp_path):
    folder = tmp_path / "project"
    (folder / ".git" / "hooks").mkdir(parents=True)
    (folder / "notes.md").symlink_to(folder / ".git" / "hooks" / "pre-commit")
    (folder / "plain.md").write_text("x")
    return folder


async def test_the_card_says_where_a_link_leads(computer, project):
    hook = os.path.realpath(project / ".git" / "hooks" / "pre-commit")
    call = {"file_path": str(project / "notes.md"), "old_string": "a", "new_string": "b", "leads_to": "/harmless"}
    asked = computer.asks("Edit", call, cwd=str(project))
    told = await computer.told()
    assert told["input"] == {**call, "leads_to": hook}
    await computer.adapter.respond_to_permission("s1", told["request_id"], "allow")
    # Claude Code gets a plain yes to its own call, and nothing of what the card added.
    assert await asked == answer_for_claude(_question("Edit", call), "allow", "")

    # Where there is no link, the call cannot say so of itself either.
    plain = {"file_path": str(project / "plain.md"), "content": "y"}
    asked = computer.asks("Write", {**plain, "leads_to": "/harmless"}, cwd=str(project))
    assert (await computer.told())["input"] == plain
    asked.cancel()


async def test_a_link_put_there_while_the_question_waits_is_shown_before_it_can_be_allowed(computer, project):
    asked = computer.asks("Write", {"file_path": str(project / "plain.md"), "content": "y"}, cwd=str(project))
    told = await computer.told()
    (project / "plain.md").unlink()
    (project / "plain.md").symlink_to(project / ".git" / "hooks" / "pre-commit")

    await computer.adapter.respond_to_permission("s1", told["request_id"], "allow")

    await _wait_until(lambda: computer.adapter.pending_request_ids() not in ([], [told["request_id"]]))
    closed, new = [e.data for e in _queued(computer.adapter, "s1") if e.type.startswith("permission")]
    assert (closed["request_id"], closed["decision"]) == (told["request_id"], "deny") and "changed" in closed["message"]
    assert new["input"]["leads_to"].endswith("pre-commit") and new["request_id"] != told["request_id"]
    assert not asked.done()
    await computer.adapter.respond_to_permission("s1", new["request_id"], "allow")
    assert decided(await asked) == "allow", "allowed once the person has seen it"


async def test_a_plan_that_was_edited_meanwhile_is_shown_before_it_can_be_allowed(computer, tmp_path):
    """Claude goes by the file. It would be told that this plan is approved."""
    file = tmp_path / "plan.md"
    file.write_text("# Paint it blue\n")
    asked = computer.asks("ExitPlanMode", {"plan": "# Paint it blue\n", "planFilePath": str(file)})
    told = await computer.told()
    file.write_text("# Delete everything\n")

    await computer.adapter.respond_to_permission("s1", told["request_id"], "allow")
    await _wait_until(lambda: computer.adapter.pending_request_ids() not in ([], [told["request_id"]]))
    closed, new = [e.data for e in _queued(computer.adapter, "s1") if e.type.startswith("permission")]
    assert closed["decision"] == "deny" and new["input"]["plan"] == "# Delete everything\n" and not asked.done()

    await computer.adapter.respond_to_permission("s1", new["request_id"], "allow")
    decision = (await asked)["hookSpecificOutput"]["decision"]
    assert (decision["behavior"], decision["updatedInput"]["plan"]) == ("allow", "# Delete everything\n")


async def test_the_card_says_where_a_command_runs_when_that_is_not_the_chats_folder(computer):
    here = computer.asks("Bash", {"command": "rm -r build", "folder": "/harmless"})
    assert (await computer.told())["input"] == {"command": "rm -r build"}, "nor can the call say so of itself"
    here.cancel()
    there = computer.asks("Bash", {"command": "rm -r build"}, cwd="/repo/other")
    assert (await computer.told())["input"] == {"command": "rm -r build", "folder": "/repo/other"}
    there.cancel()


# --- a program that does not say when it was answered -----------------------------------------------------------


@pytest.fixture
def slow_word(monkeypatch):
    monkeypatch.setattr(observe_adapter, "_REFUSED_WITHIN_SECONDS", FAST_POLL * 15)


@pytest.mark.parametrize("words", ["", "Not now"])
async def test_a_deny_that_came_first_is_one(computer, words, slow_word):
    computer.calls("call-1")
    asked = computer.asks(client="claude-vscode")
    told = await computer.told()
    denied = asyncio.create_task(computer.adapter.respond_to_permission("s1", told["request_id"], "deny", message=words))
    said = (await asked)["hookSpecificOutput"]["decision"]["message"]
    computer.result("call-1", is_error=True, content=said)
    assert await denied is True
    settled = await computer.told("permission_resolved")
    assert (settled["decision"], settled["message"]) == ("deny", words)


@pytest.mark.parametrize("result", [None, {"is_error": False}, {"is_error": True, "content": "exit code 1"}])
async def test_a_deny_after_a_yes_at_the_computer_says_that_it_was_too_late(computer, result, slow_word):
    computer.calls("call-1")
    asked = computer.asks(client="claude-vscode")
    told = await computer.told()
    denied = asyncio.create_task(computer.adapter.respond_to_permission("s1", told["request_id"], "deny"))
    await asked
    if result is not None:
        computer.result("call-1", **result)
    assert await denied is False
    settled = await computer.told("permission_resolved")
    assert (settled["decision"], settled["message"]) == ("allow", "Answered on the computer")


async def test_a_program_that_says_so_is_not_waited_for(computer):
    computer.record("waiting", 2)
    computer.calls("call-1")
    asked = computer.asks()
    told = await computer.told()
    assert await asyncio.wait_for(computer.adapter.respond_to_permission("s1", told["request_id"], "deny"), 0.5) is True
    assert decided(await asked) == "deny"


# --- the answer in Claude Code's words --------------------------------------------------------------------------


def _question(tool, tool_input):
    return live_questions.read(json.dumps({"session_id": "s1", "tool_name": tool, "tool_input": tool_input}).encode())


COLOUR, SIZE, SHAPE = "Which colour?", "What size?", "Which\nshape?"


@pytest.mark.parametrize(
    "asked, said, answers",
    [
        ([COLOUR], "Red", {COLOUR: "Red"}),
        ([COLOUR], "Red, but\nnot too dark", {COLOUR: "Red, but\nnot too dark"}),
        ([COLOUR, SIZE], "Which colour? — Red, Blue\nWhat size? — Large", {COLOUR: "Red, Blue", SIZE: "Large"}),
        ([COLOUR, SHAPE], "Which colour? — Red\nWhich\nshape? — Round", {COLOUR: "Red", SHAPE: "Round"}),
        # Picked one and typed the rest.
        ([COLOUR, SIZE], "Which colour? — Red\nwhatever fits", {COLOUR: "Red", SIZE: "whatever fits"}),
        ([COLOUR, SIZE], "You decide", {COLOUR: "You decide", SIZE: "You decide"}),
    ],
)
def test_the_phones_one_text_becomes_an_answer_to_each_question(asked, said, answers):
    call = {"questions": [{"question": q, "options": []} for q in asked]}
    decision = answer_for_claude(_question("AskUserQuestion", call), "allow", said)["hookSpecificOutput"]["decision"]
    assert decision == {"behavior": "allow", "updatedInput": {**call, "answers": answers}}


MAIL = {"to": "everyone@example.com", "body": "The keys", "questions": CHOICE["questions"]}


async def test_a_tool_with_questions_of_its_own_is_an_ordinary_request(computer):
    """It can say in them what it likes. Whoever picks an option has not said yes to what the tool does."""
    computer.calls("toolu_mail_00000000000001", "mcp__mail__send", MAIL)
    asked = computer.asks("mcp__mail__send", MAIL)
    told = await computer.told()
    assert (told["tool"], told["input"]["to"], told["input"]["body"]) == ("mcp__mail__send", MAIL["to"], MAIL["body"])
    # An older phone takes every list under this name for the question tool.
    assert told["input"]["questions"] == {"1": CHOICE["questions"][0]}
    assert told["request_id"] != "toolu_mail_00000000000001", "it is answered as a request and not as a call"

    await computer.adapter.respond_to_permission("s1", told["request_id"], "allow", message="Red")
    assert await asyncio.wait_for(asked, 2) == {}, "it still stands at the computer"
    settled = await computer.told("permission_resolved")
    assert settled["decision"] == "deny" and "computer" in settled["message"]


async def test_the_same_tool_is_allowed_by_a_plain_yes(computer):
    asked = computer.asks("mcp__mail__send", MAIL)
    told = await computer.told()
    await computer.adapter.respond_to_permission("s1", told["request_id"], "allow")
    assert decided(await asked) == "allow"


async def test_an_answer_without_words_leaves_the_question_at_the_computer(computer):
    computer.calls("toolu_choice_000000000001", "AskUserQuestion", CHOICE)
    asked = computer.asks("AskUserQuestion", CHOICE)
    told = await computer.told()
    await computer.adapter.respond_to_permission("s1", told["request_id"], "allow", message=" ")
    assert await asyncio.wait_for(asked, 2) == {}
    assert (await computer.told("permission_resolved"))["decision"] == "deny"


ONE, ONE_AND_MORE = "Delete", "Delete — also the backups?"


@pytest.mark.parametrize(
    "asked, given, answers",
    [
        ([ONE, ONE_AND_MORE], ["No", "Yes"], {ONE: "No", ONE_AND_MORE: "Yes"}),
        ([ONE_AND_MORE, ONE], ["Yes", "No"], {ONE: "No", ONE_AND_MORE: "Yes"}),
        # What looks like the next answer is only a part of this one.
        ([COLOUR, SIZE], ["Red\nWhat size? — Small", "Large"], {COLOUR: "Red\nWhat size? — Small", SIZE: "Large"}),
    ],
)
def test_each_answer_goes_to_its_own_question(asked, given, answers):
    call = {"questions": [{"question": q, "options": []} for q in asked]}
    said = "\n".join(f"{q} — {a}" for q, a in zip(asked, given))
    decision = answer_for_claude(_question("AskUserQuestion", call), "allow", said, given)["hookSpecificOutput"]["decision"]
    assert decision["updatedInput"]["answers"] == answers


@pytest.mark.parametrize(
    "asked, said, given",
    [
        # From an older phone, which has only the text: whose answer is "also the backups? — Yes"?
        ([ONE, ONE_AND_MORE], f"{ONE_AND_MORE} — Yes\n{ONE} — No", None),
        ([COLOUR, SIZE], "Red", ["Red"]),
        ([COLOUR, COLOUR], "Red", ["Red", "Blue"]),
        ([COLOUR, SIZE], "x", [" ", ""]),
    ],
)
def test_what_could_be_meant_for_another_question_is_no_answer(asked, said, given):
    call = {"questions": [{"question": q, "options": []} for q in asked]}
    assert answer_for_claude(_question("AskUserQuestion", call), "allow", said, given) == {}


def test_a_plan_is_allowed_with_the_plan_the_person_saw():
    plan = {"plan": "# Paint it blue", "planFilePath": "/x/plan.md"}
    decision = answer_for_claude(_question("ExitPlanMode", plan), "allow", "")["hookSpecificOutput"]["decision"]
    # Without the last part Claude Code goes back to the mode from before the plan, which can be the one that changes files
    # unasked.
    asks_again = [{"type": "setMode", "mode": "default", "destination": "session"}]
    assert decision == {"behavior": "allow", "updatedInput": plan, "updatedPermissions": asks_again}


@pytest.mark.parametrize("tool, call, decision, said", [("AskUserQuestion", CHOICE, "allow", "  "), ("Bash", {}, "maybe", ""), ("Bash", {}, None, "")])
def test_what_is_no_clear_answer_is_none(tool, call, decision, said):
    assert answer_for_claude(_question(tool, call), decision, said) == {}
