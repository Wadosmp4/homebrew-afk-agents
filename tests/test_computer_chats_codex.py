"""Codex chats of a terminal: going on with one from the phone, and by itself after a usage limit, through the daemon and a real
relay with the scripted Codex of the end-to-end stack. The terminal is this test, which holds the transcript open or not."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

import pytest

pytest.importorskip("openai_codex")

from companion import computer_chats, open_chats
from companion.tests.test_codex_accounts import HOME, _signs_in, computer  # noqa: F401 - fixture
from companion.tests.test_continue_session import _continue
from companion.tests.test_daemon import (
    _wait_until,
    companion_token,  # noqa: F401 - fixture
    phone_token,  # noqa: F401 - fixture
    relay,  # noqa: F401 - fixture
)
from companion.tests.test_limit_cards import HOUR, cards
from companion.tests.test_limit_stops import AT, _iso, codex_end, codex_meta, codex_turn, codex_usage
from companion.tests.test_login_gate import login_file, phone  # noqa: F401 - fixture
from companion.waiting_sessions import AFTER_RESET

THREAD = "01a2b882-92c4-7a70-9bc0-169a5c086c2c"
CHAT = f"rollout-2026-12-27T19-18-14-{THREAD}"


@pytest.fixture
def holds_it():
    """A program that stands for Codex in a terminal and has this transcript open, started with these options."""
    started = []

    def start(path, *options, **env):
        script = path.with_name("codex.py")
        script.write_text("import time; time.sleep(300)")
        with open(path) as held:
            started.append(subprocess.Popen(
                [sys.executable, str(script), *options], stdin=held, env={**os.environ, **env}
            ))
        return started[-1]

    yield start
    for process in started:
        process.kill()
        process.wait()


@pytest.fixture
def codex_chat(computer, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setattr(computer_chats, "WATCH_SECONDS", 0.02)
    monkeypatch.setattr(computer_chats, "HELD_SECONDS", 0.0)
    _signs_in(computer, None, ("me@work.example", "business"))
    folder = tmp_path / "project"
    folder.mkdir()
    observe = computer.daemon.observe_adapter
    observe.codex_sessions_dir = tmp_path / "codex-sessions"
    computer.codex.conversations[THREAD] = ["build the thing"]

    class _Chat:
        ahead, quiet_for = 0.0, 3600.0

        def __init__(self):
            day = time.strftime("%Y/%m/%d")
            self.path = observe.codex_sessions_dir / day / f"{CHAT}.jsonl"
            chats, waiting = computer.daemon.computer_chats, computer.daemon.waiting
            for part in (chats, waiting, computer.daemon.agent_limits.stops, computer.daemon.agent_limits):
                part._clock = lambda: time.time() + self.ahead

            async def last_input():
                return self.quiet_for

            chats._last_input, chats._sees_who_is_there = last_input, True

        def write(self, *lines, **meta):
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text("".join(json.dumps(line) + "\n" for line in [codex_meta(cwd=str(folder), **meta), *lines]))

        def add(self, *lines):
            with open(self.path, "a") as f:
                f.write("".join(json.dumps(line) + "\n" for line in lines))

        async def seen(self, *lines, **meta):
            self.write(*lines, **meta)
            await _wait_until(lambda: CHAT in observe.discover_sessions())

        async def stopped(self, **how):
            await self.seen(*codex_turn(**how), codex_usage(resets_at=int(time.time() + 2 * HOUR)), codex_end())
            await computer.daemon.computer_chats.set_goes_on(True)

        async def pass_time(self, hours=0.0, minutes=3):
            self.ahead += hours * HOUR
            for _ in range(minutes * 3):
                self.ahead += 20
                await computer.daemon.agent_limits.tick()
                await computer.daemon.computer_chats.look()
                await computer.daemon.waiting.tick()

    return _Chat()


@pytest.mark.asyncio
async def test_a_codex_chat_goes_on_by_itself(phone, computer, codex_chat, holds_it):  # noqa: F811
    codex_chat.write()
    holds_it(codex_chat.path)
    await codex_chat.stopped(approval="never", sandbox="danger-full-access")
    card = (await cards(computer))[CHAT]
    assert (card["agent"], card["stage"], card["waiting"]["state"]) == ("codex", "stopped", "waiting")
    assert card["computer"] == {
        "program": "codex", "goes_on_there": False, "why_not": None, "options": "plain", "is_open": True,
        "copy_at_work": False} and card["ways"] == []
    await codex_chat.pass_time(2)
    await _wait_until(lambda: computer.prompts() == [AFTER_RESET])
    [client] = computer.codex.clients
    how = client.thread_start_kwargs[0]
    assert how["forked"] == THREAD and computer.codex.conversations[THREAD] == ["build the thing"]
    card = (await cards(computer))[CHAT]
    new_id = card["handed_to"]["session_id"]
    row = computer.row(new_id)
    assert (row.sandbox, row.permission_mode, row.origin) == ("read_only", "default", CHAT), "it asks from now on"
    assert client.approvals == [{"thread": client.threads[0].id, "approvalPolicy": "on-request", "approvalsReviewer": "user"}]
    await codex_chat.pass_time(minutes=20)
    assert computer.prompts() == [AFTER_RESET]


@pytest.mark.asyncio
async def test_one_that_was_closed_waits_for_a_tap(phone, computer, codex_chat):  # noqa: F811
    """Codex does not say whether somebody has left it on purpose."""
    await codex_chat.stopped()
    card = (await cards(computer))[CHAT]
    assert "Codex does not say" in card["computer"]["why_not"] and card["waiting"] is None
    await phone.send_action({"kind": "continue_at_reset", "session_id": CHAT, "stop_id": card["stop_id"]})
    await phone.until("continue_at_reset")
    await codex_chat.pass_time(2)
    await _wait_until(lambda: computer.prompts() == [AFTER_RESET])


@pytest.mark.asyncio
async def test_who_goes_on_in_the_terminal_has_the_work(phone, computer, codex_chat, holds_it):  # noqa: F811
    codex_chat.write()
    holds_it(codex_chat.path)
    await codex_chat.stopped()
    codex_chat.add(*codex_turn(time.time(), turn="t2"))
    await codex_chat.pass_time(2)
    assert computer.prompts() == [] and await cards(computer) == {}


@pytest.mark.asyncio
async def test_it_never_goes_on_with_another_login(phone, computer, codex_chat, holds_it):  # noqa: F811
    codex_chat.write()
    holds_it(codex_chat.path)
    await codex_chat.stopped()
    _signs_in(computer, None, HOME)
    await codex_chat.pass_time(2)
    waits = (await cards(computer))[CHAT]["waiting"]
    assert waits["state"] == "failed" and "another account" in waits["reason"] and computer.prompts() == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("options", "env", "is_a_reason"),
    [
        (["resume", THREAD, "--model", "gpt-5.5", "-C", "/tmp"], {"CODEX_MANAGED_BY_NPM": "1"}, False),
        (["--sandbox", "read-only", "-a", "untrusted"], {}, False),  # stands in the transcript
        (["-c", "sandbox_workspace_write.network_access=false"], {}, True),
        (["--config=tools.web_search=false"], {}, True),
        (["--profile", "strict"], {}, True),
        (["--add-dir", "/elsewhere"], {}, True),
        ([], {"CODEX_HOME": "/another/folder"}, True),
        ([], {"OPENAI_BASE_URL": "http://gateway.example"}, True),
    ],
)
async def test_codex_with_options_of_its_own_waits_for_a_tap(  # noqa: F811
    phone, computer, codex_chat, holds_it, options, env, is_a_reason  # noqa: F811
):
    codex_chat.write()
    holds_it(codex_chat.path, *options, **env)
    await codex_chat.stopped()
    card = (await cards(computer))[CHAT]
    if is_a_reason:
        assert "options of its own" in card["computer"]["why_not"] and card["waiting"] is None
    else:
        assert card["computer"]["why_not"] is None and card["waiting"]["state"] == "waiting"


def _forks(codex_chat, *after, made=None):
    now = time.time() + codex_chat.ahead
    fork = codex_chat.path.parents[3] / time.strftime("%Y/%m/%d", time.localtime(now)) / "rollout-fork.jsonl"
    fork.parent.mkdir(parents=True, exist_ok=True)
    lines = [codex_meta(id="another", forked_from_id=THREAD, timestamp=_iso(made or now)), *after]
    fork.write_text("".join(json.dumps(line) + "\n" for line in lines))
    os.utime(fork, (now + 60, now + 60))


@pytest.mark.asyncio
@pytest.mark.parametrize("days_later", [0, 3])
async def test_a_fork_in_codex_has_the_work(phone, computer, codex_chat, holds_it, days_later):  # noqa: F811
    codex_chat.write()
    holds_it(codex_chat.path)
    await codex_chat.stopped()
    codex_chat.ahead += days_later * 24 * HOUR
    _forks(codex_chat)
    await computer.daemon.computer_chats.look()
    assert "in another chat" in (await cards(computer))[CHAT]["computer"]["why_not"]


@pytest.mark.asyncio
async def test_a_fork_that_stands_at_the_limit_as_well_has_not(phone, computer, codex_chat, holds_it):  # noqa: F811
    codex_chat.write()
    holds_it(codex_chat.path)
    await codex_chat.stopped()
    stopped = [*codex_turn(), codex_usage(resets_at=int(time.time() + 2 * HOUR)), codex_end()]
    _forks(codex_chat, *stopped, made=AT - 60)
    await computer.daemon.computer_chats.look()
    card = (await cards(computer))[CHAT]
    assert card["computer"]["why_not"] is None and card["waiting"]["state"] == "waiting"
    _forks(codex_chat, *stopped, *codex_turn(time.time(), turn="t2"), made=AT - 60)
    await computer.daemon.computer_chats.look()
    assert "in another chat" in (await cards(computer))[CHAT]["computer"]["why_not"]


@pytest.mark.asyncio
async def test_a_fork_made_after_the_stop_has_the_work_also_when_it_was_refused(  # noqa: F811
    phone, computer, codex_chat, holds_it  # noqa: F811
):
    codex_chat.write()
    holds_it(codex_chat.path)
    await codex_chat.stopped()
    _forks(codex_chat, *codex_turn(), codex_usage(resets_at=int(time.time() + 2 * HOUR)), codex_end())
    await computer.daemon.computer_chats.look()
    card = (await cards(computer))[CHAT]
    assert "in another chat" in card["computer"]["why_not"] and card["waiting"] is None


@pytest.mark.asyncio
@pytest.mark.parametrize("how", ["a fork", "closed"])
@pytest.mark.parametrize("then", ["nothing more", "another tap"])
async def test_a_no_at_the_computer_after_the_tap_counts(  # noqa: F811
    phone, computer, codex_chat, holds_it, how, then  # noqa: F811
):
    """Codex writes nothing for its /quit, so any end of it may have been one."""
    codex_chat.write()
    program = holds_it(codex_chat.path)
    await codex_chat.stopped()
    chats = computer.daemon.computer_chats
    await chats.set_goes_on(False)

    async def tap():
        stop_id = (await cards(computer))[CHAT]["stop_id"]
        await phone.send_action({"kind": "continue_at_reset", "session_id": CHAT, "stop_id": stop_id})
        await _wait_until(lambda: computer.daemon.waiting.store.get(CHAT) is not None)

    await tap()
    await chats.look()
    assert (await cards(computer))[CHAT]["waiting"]["state"] == "waiting"
    if how == "a fork":
        _forks(codex_chat)
    else:
        program.kill()
        program.wait()
    await chats.look()
    card = (await cards(computer))[CHAT]
    assert ("in another chat" if how == "a fork" else "does not say") in card["computer"]["why_not"]
    assert card["waiting"] is None
    if then == "another tap":
        await tap()
    await codex_chat.pass_time(2, minutes=15)
    assert computer.prompts() == ([] if then == "nothing more" else [AFTER_RESET])


@pytest.mark.asyncio
async def test_a_moment_in_which_nobody_can_say_who_has_it_open_changes_nothing(  # noqa: F811
    phone, computer, codex_chat, monkeypatch  # noqa: F811
):
    await codex_chat.stopped()
    chats = computer.daemon.computer_chats
    stop_id = (await cards(computer))[CHAT]["stop_id"]
    await phone.send_action({"kind": "continue_at_reset", "session_id": CHAT, "stop_id": stop_id})
    await _wait_until(lambda: chats.store.get(CHAT).asked)
    with monkeypatch.context() as cannot:
        cannot.setattr(open_chats, "holders", lambda path: None)
        await chats.look()
    await chats.look()
    assert chats.store.get(CHAT).asked and (await cards(computer))[CHAT]["waiting"]["state"] == "waiting"


# -- from the phone ------------------------------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_codex_chat_of_a_terminal_can_be_continued_by_hand(phone, computer, codex_chat):  # noqa: F811
    await codex_chat.seen(*codex_turn(approval="untrusted"), codex_end(None))
    await phone.send_action({"kind": "continue_session", "session_id": CHAT, "client_request_id": "r1"})
    seen = {}
    while len(seen) < 2:  # in either order
        event = (await phone.until("continued_from", "session_continued"))[-1]
        seen[event["type"]] = event["data"]
    new_id, from_here = seen["session_continued"]["new_session_id"], seen["continued_from"]
    assert (from_here["agent"], from_here["origin_session_id"]) == ("codex", CHAT) and "by_itself" not in from_here
    assert computer.row(new_id).sandbox == "read_only" and computer.prompts() == []
    await phone.say(new_id, "go on")
    await _wait_until(lambda: computer.prompts() == ["go on"])


@pytest.mark.asyncio
@pytest.mark.parametrize("options", [[], ["-c", "x=1"], None])
async def test_what_a_copy_made_by_hand_may_do(phone, computer, codex_chat, holds_it, options):  # noqa: F811
    """What the last turn was allowed to, when nothing else is known to have held it back."""
    await codex_chat.seen(*codex_turn(), codex_end(None))
    if options is not None:
        holds_it(codex_chat.path, *options)
    new_id = (await _continue(phone, CHAT))["new_session_id"]
    assert computer.row(new_id).sandbox == ("workspace_write" if options == [] else "read_only")


@pytest.mark.asyncio
async def test_not_while_codex_is_at_work_there(phone, computer, codex_chat, holds_it):  # noqa: F811
    await codex_chat.seen(*codex_turn())
    program = holds_it(codex_chat.path)
    answer = await _continue(phone, CHAT)
    assert answer["code"] == "at_work" and "Codex is at work" in answer["reason"]
    program.kill()
    program.wait()
    # Closed in the middle of a turn, whose end nobody writes any more.
    assert "new_session_id" in await _continue(phone, CHAT)


@pytest.mark.asyncio
async def test_a_message_for_such_a_chat_leads_to_the_button(phone, computer, codex_chat):  # noqa: F811
    await codex_chat.seen(*codex_turn(), codex_end(None))
    await phone.say(CHAT, "hello")
    assert "Continue here" in (await phone.until("error"))[-1]["data"]["message"]


@pytest.mark.asyncio
async def test_only_chats_of_a_terminal(phone, computer, codex_chat):  # noqa: F811
    await codex_chat.seen(*codex_turn(), codex_end(None), originator="codex_vscode")
    answer = await _continue(phone, CHAT)
    assert (answer["code"], answer["reason"]) == ("not_available", "This Codex chat can't be continued from the phone.")


@pytest.mark.asyncio
async def test_the_copy_is_not_taken_for_a_chat_of_the_terminal(phone, computer, codex_chat, monkeypatch):  # noqa: F811
    """Codex gives a copy the name of the program that its conversation is from."""
    await codex_chat.seen(*codex_turn(), codex_end(None))
    observe = computer.daemon.observe_adapter
    new_id = (await _continue(phone, CHAT))["new_session_id"]
    await _wait_until(lambda: computer.row(new_id) is not None)
    made = {"source": "vscode", "forked_from_id": THREAD, "timestamp": _iso(time.time())}

    def appears(name, thread_id, **more):
        path = codex_chat.path.with_name(f"rollout-{name}.jsonl")
        path.write_text(json.dumps(codex_meta(id=thread_id, **{**made, **more})) + "\n")
        return path

    ours = appears("ours", computer.row(new_id).thread_id)
    assert observe._check_transcript_eligibility(ours, "codex") == "own"
    # Not noted yet, or made by another program: that shows a minute later.
    other = appears("other", "another-thread")
    assert observe._check_transcript_eligibility(other, "codex") == "not yet known"
    later = appears("later", "another-thread", timestamp=_iso(time.time() - 61))
    assert observe._check_transcript_eligibility(later, "codex") is None
    # The terminal's own copies are chats of the terminal.
    assert observe._check_transcript_eligibility(appears("cli", "x", source="cli"), "codex") is None


# -- who holds a file open --------------------------------------------------------------------------------------------------------


def test_who_holds_a_file_open(tmp_path, holds_it):
    path = tmp_path / "rollout.jsonl"
    path.write_text("x")
    assert open_chats.holders(str(path)) == []
    program = holds_it(path)
    assert open_chats.holders(str(path)) == [program.pid]
    program.kill()
    program.wait()
    assert open_chats.holders(str(path)) == []
    assert open_chats.holders(str(tmp_path / "gone")) is None


def test_a_computer_without_the_program_for_it_cannot_tell(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(open_chats, "_LSOF", str(tmp_path / "none"))
    assert open_chats.holders(str(tmp_path)) is None
