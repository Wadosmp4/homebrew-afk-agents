"""What must keep a chat of the computer from going on alone, found by a review with the real programs: options the old chat was
started with, a terminal that has gone over to another chat, a fork, an account nobody noted, a mode nobody could see, and a
person who takes it back in the last second. The same stand-ins as in test_computer_chats.py."""
from __future__ import annotations

import asyncio
import json
import os
import sqlite3
import subprocess
import sys

import pytest

from companion import account_folders, computer_chats, limit_stops, session_registry
from companion.tests.test_computer_chats import (
    CHAT,
    _card,
    _opens,
    _over,
    _state,
    _watches_closely,  # noqa: F401 - fixture
    chat,  # noqa: F401 - fixture
    login_file,  # noqa: F401 - fixture
    phone,  # noqa: F401 - fixture
)
from companion.tests.test_computer_chats import computer as computer  # noqa: F401 - fixture
from companion.tests.test_computer_chats import _computer, _plain_computer  # noqa: F401 - fixtures
from companion.tests.test_daemon import (
    _wait_until,
    companion_token,  # noqa: F401 - fixture
    phone_token,  # noqa: F401 - fixture
    relay,  # noqa: F401 - fixture
)
from companion.tests.test_limit_cards import HOUR, Claude, stopped
from companion.tests.test_limit_stops import CLOSING, ESC, SET, SET_BEFORE, person, refusal
from companion.tests.test_login_gate import HOME, WORK
from companion.tests.test_open_chats import terminal, write_record  # noqa: F401 - fixture
from companion.waiting_sessions import AFTER_RESET

NEW_CHAT = "33333333-3333-4333-8333-333333333333"
OWNER = {name: WORK[name] for name in ("accountUuid", "organizationUuid")}


@pytest.fixture
def runs():
    """Programs that stand for a Claude Code started with these options."""
    started = []

    def start(*options, wrap=(), **env):
        command = [*wrap, sys.executable, "-c", "import time; time.sleep(300)", *options]
        started.append(subprocess.Popen(command, env={**os.environ, **env}))
        return started[-1]

    yield start
    for process in started:
        process.kill()
        process.wait()


async def _tap(phone, computer, session_id=CHAT):  # noqa: F811
    """"Let it go on by itself"."""
    stop_id = (await _card(computer, session_id))["stop_id"]
    await phone.send_action({"kind": "continue_at_reset", "session_id": session_id, "stop_id": stop_id})
    chats, waiting = computer.daemon.computer_chats.store, computer.daemon.waiting.store
    await _wait_until(lambda: chats.get(session_id).asked and getattr(waiting.get(session_id), "state", None) == "waiting")


# -- C1: what the old chat was started with ------------------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "options",
    [
        ["--permission-mode", "acceptEdits", "--disallowedTools", "Write", "Bash(rm:*)"],
        ["--disallowed-tools=Write"],
        ["--allowedTools", "Read"],
        ["--settings", "/tmp/strict.json"],
        ["--settings=/tmp/strict.json"],
        ["--setting-sources", "user"],
        ["--tools", "Read,Grep"],
        ["--mcp-config", "x.json"],
        ["--strict-mcp-config"],
        ["--permission-prompt-tool", "mcp__mine__ask"],
        ["--agents", "{}"],
        ["--append-system-prompt", "never delete"],
        ["--add-dir", "/elsewhere"],
        ["--await-initialize"],
        ["--one-that-is-new"],
        ["-p"],
    ],
    ids=lambda options: options[-1] if len(options) == 1 else options[0] if len(options) == 2 else "several",
)
async def test_a_chat_started_with_options_of_its_own_waits_for_a_tap(phone, computer, chat, runs, options):  # noqa: F811
    program = runs(*options)
    _opens(program)
    await chat.seen(mode="acceptEdits")
    card = await _card(computer)
    assert "options of its own" in card["computer"]["why_not"] and card["waiting"] is None
    assert card["computer"]["options"] == "own", "the phone says what that means wherever a tap starts a copy"
    # Also once its window is closed, when nobody could read them any more.
    program.kill()
    program.wait()
    chat.add(SET, CLOSING)
    await computer.look()
    assert "options of its own" in (await _card(computer))["computer"]["why_not"]
    await _tap(phone, computer)
    await _over(computer)
    await _wait_until(lambda: computer.heard() == [AFTER_RESET])
    assert computer.claudes[0].options.permission_mode == "default"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "options",
    [
        [],
        ["--resume", CHAT, "--model", "opus", "--permission-mode", "plan", "--verbose"],
        ["-c"],
        ["--dangerously-skip-permissions"],
        # What the extension of VS Code passes to every chat.
        [
            "--output-format", "stream-json", "--verbose", "--input-format", "stream-json", "--max-thinking-tokens", "31999",
            "--permission-prompt-tool=stdio", "--resume=x", "--setting-sources=user,project,local", "--permission-mode=default",
            "--include-partial-messages", "--debug", "--debug-to-stderr", "--enable-auth-status", "--no-chrome",
            "--replay-user-messages",
        ],
        ["--setting-sources", "local,project,user", "--tools=default"],
    ],
)
async def test_options_that_forbid_and_load_nothing_are_no_reason(phone, computer, chat, runs, options):  # noqa: F811
    _opens(runs(*options))
    await chat.seen()
    assert (await _card(computer))["computer"]["why_not"] is None and await _state(computer) == "waiting"


@pytest.mark.asyncio
async def test_options_that_stand_in_the_environment_are_read_there(phone, computer, chat, runs):  # noqa: F811
    _opens(runs("--args-from-env", CLAUDE_CODE_ARGS_FROM_ENV=json.dumps(["--verbose", "--disallowedTools", "Write"])))
    await chat.seen()
    assert "options of its own" in (await _card(computer))["computer"]["why_not"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("env", "is_a_reason"),
    [
        ({"CLAUDE_CONFIG_DIR": "/another/folder"}, True),
        ({"CLAUDE_CODE_SAFE_MODE": "1"}, True),
        ({"ANTHROPIC_BASE_URL": "http://gateway.example"}, True),
        ({"CLAUDE_CODE_ENTRYPOINT": "claude-vscode", "CLAUDE_AGENT_SDK_VERSION": "1", "CLAUDE_CODE_SSE_PORT": "1"}, False),
        ({"EDITOR": "vi"}, False),
    ],
)
async def test_an_environment_of_its_own_counts_like_an_option(phone, computer, chat, runs, env, is_a_reason):  # noqa: F811
    _opens(runs(**env))
    await chat.seen()
    why = (await _card(computer))["computer"]["why_not"]
    assert ("options of its own" in why) if is_a_reason else (why is None)


@pytest.mark.asyncio
async def test_opening_it_again_without_them_does_not_undo_what_was_left_out(phone, computer, chat, runs):  # noqa: F811
    """The work that the limit stopped was begun with them."""
    strict, plain = runs("--disallowedTools", "Write"), runs("--resume", CHAT)
    record = _opens(strict)
    await chat.seen()
    os.unlink(record)
    strict.kill()
    strict.wait()
    _opens(plain)
    await computer.look()
    row = computer.daemon.computer_chats.store.get(CHAT)
    assert row.pid == plain.pid and "options of its own" in (await _card(computer))["computer"]["why_not"]


@pytest.mark.asyncio
async def test_a_chat_whose_program_nobody_saw_waits_for_a_tap(phone, computer, chat):  # noqa: F811
    """Closed before anybody looked, or running on another system that shares the folder."""
    await chat.seen(SET, CLOSING, opened=False)
    assert "not known" in (await _card(computer))["computer"]["why_not"]
    await _over(computer)
    assert computer.claudes == []


@pytest.mark.asyncio
@pytest.mark.skipif(sys.platform != "darwin", reason="a program of macOS")
async def test_a_chat_in_a_sandbox_waits_for_a_tap(phone, computer, chat, runs):  # noqa: F811
    _opens(runs(wrap=("/usr/bin/sandbox-exec", "-p", "(version 1)(allow default)")))
    await chat.seen()
    assert "options of its own" in (await _card(computer))["computer"]["why_not"]


@pytest.mark.asyncio
@pytest.mark.parametrize("known", ["options", "none", "closed"])
async def test_continue_here_begins_in_ask_and_says_what_it_leaves_out(phone, computer, chat, runs, known):  # noqa: F811
    if known != "closed":
        _opens(runs(*(["--disallowedTools", "Write"] if known == "options" else [])))
    chat.write(mode="acceptEdits")
    await phone.send_action({"kind": "continue_session", "session_id": CHAT, "client_request_id": "r1"})
    from_here = (await phone.until("continued_from"))[-1]["data"]
    await _wait_until(lambda: len(computer.claudes) == 1)
    assert computer.claudes[0].options.permission_mode == "default"
    assert from_here.get("own_options", False) is (known == "options")


# -- C2: the program goes on with another chat -----------------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("then", ["stays", "is closed as well"])
async def test_a_terminal_that_has_gone_over_to_another_chat_has_left_this_one(phone, computer, chat, terminal, then):  # noqa: F811
    """/clear and /resume: the same program, another chat."""
    _opens(terminal)
    await chat.seen()
    assert await _state(computer) == "waiting"
    _opens(terminal, session_id=NEW_CHAT)
    chat.add(CLOSING)
    await computer.look()
    card = await _card(computer)
    assert "another chat" in card["computer"]["why_not"] and card["waiting"] is None
    if then != "stays":
        terminal.kill()
        terminal.wait()
        await computer.look()
    await _over(computer, minutes=10)
    assert computer.claudes == []


@pytest.mark.asyncio
async def test_a_program_that_is_just_ending_has_not_gone_over_to_another_chat(phone, computer, chat, terminal):  # noqa: F811
    """Claude Code removes its record a moment before it ends."""
    record = _opens(terminal)
    await chat.seen(SET)
    os.unlink(record)
    chat.add(CLOSING)
    await computer.look()
    assert (await _card(computer))["computer"]["why_not"] is None
    terminal.kill()
    terminal.wait()
    await computer.look()
    assert (await _card(computer))["computer"]["why_not"] is None and await _state(computer) == "waiting"


@pytest.mark.asyncio
@pytest.mark.parametrize("where", ["in this folder", "in another folder"])
async def test_a_new_chat_in_vs_code_makes_it_unclear(phone, computer, chat, runs, where):  # noqa: F811
    old, new = runs(), runs()
    folder = str(chat.folder)
    record = _opens(old, entrypoint="claude-vscode", cwd=folder)
    await chat.seen(program="claude-vscode")
    write_record(
        account_folders.USUAL_CLAUDE_DIR, NEW_CHAT, new.pid, entrypoint="claude-vscode",
        cwd=folder if where == "in this folder" else "/elsewhere",
    )
    old.kill()
    old.wait()
    os.unlink(record)
    await computer.look()
    why = (await _card(computer))["computer"]["why_not"]
    if where == "in another folder":
        assert why is None
        return
    assert "does not say" in why
    # That stays so when VS Code is closed later.
    new.kill()
    new.wait()
    await computer.look()
    assert "does not say" in (await _card(computer))["computer"]["why_not"]


# -- I1: a fork --------------------------------------------------------------------------------------------------------------------


def _forks(chat, computer, *after, new_id=NEW_CHAT, folder=None):  # noqa: F811
    """Somebody goes on in a chat that begins with the same conversation, or what stands there `after` it."""
    first = [line for line in map(json.loads, chat.path.read_text().splitlines()) if line["type"] == "user"][0]
    lines = [{**first, "sessionId": new_id}, *(after or [person("on another way", computer.clock())])]
    path = (folder or chat.path.parent) / f"{new_id}.jsonl"
    path.parent.mkdir(exist_ok=True)
    path.write_text("".join(json.dumps(line) + "\n" for line in lines))
    os.utime(path, (computer.clock(), computer.clock()))
    return path


@pytest.mark.asyncio
@pytest.mark.parametrize("when", ["before the reset", "while it starts"])
async def test_a_fork_of_the_chat_has_the_work(phone, computer, chat, monkeypatch, when):  # noqa: F811
    await chat.seen(SET, CLOSING)

    def fork():
        _forks(chat, computer)

    if when == "before the reset":
        fork()
        await computer.look()
        assert "in another chat" in (await _card(computer))["computer"]["why_not"]
    else:
        connect = Claude.connect

        async def slowly(self, prompt=None):
            fork()
            await connect(self, prompt)

        monkeypatch.setattr(Claude, "connect", slowly)
    await _over(computer)
    assert computer.heard() == []


@pytest.mark.asyncio
async def test_a_fork_in_a_worktree_has_the_work_too(phone, computer, chat):  # noqa: F811
    """Claude Code files a chat under the folder it runs in, so that one is with another project."""
    await chat.seen(SET, CLOSING)
    _forks(chat, computer, folder=chat.path.parent.with_name("-code-app--claude-worktrees-other"))
    await computer.look()
    card = await _card(computer)
    assert "in another chat" in card["computer"]["why_not"] and card["waiting"] is None


@pytest.mark.asyncio
async def test_an_earlier_copy_of_ours_is_no_fork(phone, computer, chat):  # noqa: F811
    """Someone has continued the chat on the phone before, and gone on at the computer all the same."""
    await chat.seen(SET, CLOSING)
    session_registry.upsert_session(
        NEW_CHAT, cwd=str(chat.folder), model=None, permission_mode=None, path=computer.daemon.session_registry_path
    )
    first = [line for line in chat.path.read_text().splitlines() if json.loads(line)["type"] == "user"][0]
    ours = chat.path.with_name(f"{NEW_CHAT}.jsonl")
    ours.write_text(first + "\n")
    os.utime(ours, (computer.clock() + 60, computer.clock() + 60))
    await computer.look()
    assert (await _card(computer))["computer"]["why_not"] is None and await _state(computer) == "waiting"


async def _two_forks(chat, computer):  # noqa: F811
    """Both stopped by the same limit, and closed. The transcript of the second."""
    await chat.seen(SET, CLOSING)
    now = computer.clock()
    other = _forks(chat, computer, {"type": "session-owner", **OWNER}, refusal(now, int(now + 2 * HOUR)), SET, CLOSING)
    program = subprocess.Popen(["sleep", "300"])
    record = _opens(program, session_id=NEW_CHAT)
    await _wait_until(lambda: NEW_CHAT in computer.daemon.observe_adapter.discover_sessions())
    await computer.look()
    os.unlink(record)
    program.kill()
    program.wait()
    await computer.look()
    return other


@pytest.mark.asyncio
async def test_two_forks_at_the_same_limit_both_go_on(phone, computer, chat, monkeypatch):  # noqa: F811
    await _two_forks(chat, computer)
    assert (await _state(computer), await _state(computer, NEW_CHAT)) == ("waiting", "waiting")
    # As the real one, whose copy begins with the same conversation too.
    monkeypatch.setattr(
        Claude, "_write_its_transcript", lambda self: _forks(chat, computer, new_id=self.options.session_id)
    )
    await _over(computer, minutes=6)
    await _wait_until(lambda: computer.heard() == [AFTER_RESET, AFTER_RESET])
    copies = {computer.daemon.computer_chats.store.get(session_id).copy for session_id in (CHAT, NEW_CHAT)}
    assert copies == {claude.options.session_id for claude in computer.claudes}


@pytest.mark.asyncio
@pytest.mark.parametrize("stop_is_noticed", ["before it", "after it"])
async def test_a_fork_made_after_the_stop_has_the_work_also_when_it_was_refused(  # noqa: F811
    phone, computer, chat, runs, stop_is_noticed  # noqa: F811
):
    """Somebody wanted to go on with it there."""
    _opens(runs())
    chat.write()
    await _wait_until(lambda: CHAT in computer.daemon.observe_adapter.discover_sessions())
    await computer.daemon.computer_chats.set_goes_on(True)
    if stop_is_noticed == "before it":
        await computer.look()
        assert await _state(computer) == "waiting"
    else:
        computer.daemon.computer_chats.store.drop(CHAT)
    at = limit_stops.read(chat.path, "claude").at
    old = [json.loads(line) for line in chat.path.read_text().splitlines()]
    fork = _forks(chat, computer, *old, person("go on here", at + 1), refusal(at + 2, int(at + 2 * HOUR)), CLOSING)
    os.utime(fork, (at + 3, at + 3))
    computer.clock.ahead += 10
    _opens(runs(), session_id=NEW_CHAT)
    await _wait_until(lambda: NEW_CHAT in computer.daemon.observe_adapter.discover_sessions())
    await computer.look()
    assert "in another chat" in (await _card(computer))["computer"]["why_not"]
    assert (await _state(computer), await _state(computer, NEW_CHAT)) == (None, "waiting")
    await _over(computer, minutes=6)
    await _wait_until(lambda: computer.heard() == [AFTER_RESET])
    assert computer.daemon.computer_chats.store.get(NEW_CHAT).copy == computer.claudes[0].options.session_id


@pytest.mark.asyncio
async def test_a_fork_in_which_somebody_goes_on_after_the_limit_counts_again(phone, computer, chat):  # noqa: F811
    other = await _two_forks(chat, computer)
    with open(other, "a") as f:
        f.write(json.dumps(person("go on", computer.clock())) + "\n")
    os.utime(other, (computer.clock() + 1, computer.clock() + 1))
    await computer.look()
    assert "in another chat" in (await _card(computer))["computer"]["why_not"] and await _state(computer) is None


@pytest.mark.asyncio
async def test_other_chats_are_not_read_at_every_look(phone, computer, chat, monkeypatch):  # noqa: F811
    """They can run to hundreds of MB."""
    other = await _two_forks(chat, computer)
    no_fork = chat.path.with_name("a-large-one.jsonl")
    no_fork.write_text(json.dumps({**person("something else", computer.clock()), "uuid": "another"}) + "\n")
    os.utime(no_fork, (computer.clock() + 1, computer.clock() + 1))
    chats, read, looks = computer.daemon.computer_chats, [], limit_stops.read

    def reads(path, agent):
        read.append(path)
        return looks(path, agent)

    monkeypatch.setattr(limit_stops, "read", reads)
    says = limit_stops.says
    monkeypatch.setattr(limit_stops, "says", lambda path, words: read.append((path, words)) or says(path, words))
    row, chats._read_as, chats._made_from = chats.store.get(CHAT), {}, {}
    for _ in range(5):
        assert list(chats._forks(row, computer.clock() - 60)) == []
    assert len(read) == 4 and {(chat.path, "another"), other, (other, row.mark)} < set(read)


# -- I2: whose chat it was -----------------------------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_transcript_that_names_nobody_goes_by_who_was_signed_in(phone, computer, chat):  # noqa: F811
    await chat.seen(SET, CLOSING, owner=None)
    assert await _state(computer) == "waiting"
    computer.sign_in(HOME)
    await _over(computer)
    waits = (await _card(computer))["waiting"]
    assert waits["state"] == "failed" and "another account" in waits["reason"] and computer.claudes == []


@pytest.mark.asyncio
async def test_when_nobody_knows_whose_it_was_it_waits_for_a_tap(phone, computer, chat, login_file):  # noqa: F811
    login_file.unlink()
    await chat.seen(SET, CLOSING, owner=None)
    card = await _card(computer)
    assert "which account" in card["computer"]["why_not"] and card["waiting"] is None


# -- I3: the mode ---------------------------------------------------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("is_open", [True, False])
@pytest.mark.parametrize(("mode", "begins_in"), [("acceptEdits", "default"), ("auto", "default"), ("plan", "plan")])
async def test_a_copy_asks_because_a_later_choice_is_in_no_file(phone, computer, chat, terminal, is_open, mode, begins_in):  # noqa: F811
    """Claude Code writes a mode picked after the last turn down only when it is left with /exit."""
    if is_open:
        _opens(terminal, entrypoint="claude-vscode")
    await chat.seen(*([] if is_open else [SET, CLOSING]), mode=mode, program="claude-vscode" if is_open else "cli")
    await _over(computer)
    await _wait_until(lambda: computer.heard() == [AFTER_RESET])
    assert computer.claudes[0].options.permission_mode == begins_in


# -- I4: taken back in the last second -------------------------------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("how", ["not this one", "the switch"])
async def test_what_is_taken_back_while_it_starts_is_not_told_to_work(phone, computer, chat, monkeypatch, how):  # noqa: F811
    connect, begun, may_go_on = Claude.connect, asyncio.Event(), asyncio.Event()

    async def slowly(self, prompt=None):
        begun.set()
        await may_go_on.wait()
        await connect(self, prompt)

    monkeypatch.setattr(Claude, "connect", slowly)
    await chat.seen(SET, CLOSING)
    passing = asyncio.create_task(_over(computer))
    await asyncio.wait_for(begun.wait(), 20)
    await phone.send_action(
        {"kind": "cancel_continue", "session_id": CHAT}
        if how == "not this one"
        else {"kind": "set_computer_chats_go_on", "on": False}
    )
    await asyncio.sleep(0.3)
    may_go_on.set()
    await asyncio.wait_for(passing, 20)
    assert computer.heard() == [] and computer.daemon.sdk_adapter.discover_sessions() == []
    assert (await _card(computer))["waiting"] is None
    await computer.stay_awake(5)
    assert computer.heard() == []


@pytest.mark.asyncio
async def test_a_session_of_the_phone_that_is_taken_back_while_it_wakes_stays_still(phone, computer, monkeypatch):  # noqa: F811
    session_id = await stopped(phone, computer)
    await _wait_until(lambda: computer.daemon.waiting.store.get(session_id) is not None)
    resolve, begun, may_go_on = computer.daemon._resolve_session_adapter, asyncio.Event(), asyncio.Event()

    async def slowly(*args):
        begun.set()
        await may_go_on.wait()
        return await resolve(*args)

    monkeypatch.setattr(computer.daemon, "_resolve_session_adapter", slowly)
    passing = asyncio.create_task(_over(computer))
    await asyncio.wait_for(begun.wait(), 20)
    await phone.send_action({"kind": "cancel_continue", "session_id": session_id})
    await asyncio.sleep(0.3)
    may_go_on.set()
    await asyncio.wait_for(passing, 20)
    assert AFTER_RESET not in computer.heard() and await _state(computer, session_id) is None


# -- a tap, and a "no" at the computer after it ----------------------------------------------------------------------------------------


NOES = {
    "Esc": "cancelled",
    "/exit": "ended",
    "/exit during a wait": "ended",
    "/clear": "another chat was opened",
    "a fork": "in another chat",
    "a new chat in VS Code": "does not say",
    "the setting of Claude Code": "turned off",
}


@pytest.fixture
def says_no(computer, chat, runs):  # noqa: F811
    """What somebody can do at the computer with a chat that is open there."""
    programs = []

    def opens(how):
        program = "claude-vscode" if "VS Code" in how else "cli"
        programs.append(runs())
        programs.append(_opens(programs[0], entrypoint=program, cwd=str(chat.folder)))
        return program

    def closes(*lines):
        chat.add(*lines)
        process, record = programs
        if os.path.exists(record):
            os.unlink(record)
        process.kill()
        process.wait()

    def says(how):
        if how == "Esc":
            chat.add(SET, ESC)
        elif how == "/exit":
            closes(CLOSING, CLOSING)
        elif how == "/exit during a wait":
            closes(SET, ESC, CLOSING, CLOSING)
        elif how == "/clear":
            _opens(programs[0], session_id=NEW_CHAT)
            chat.add(CLOSING)
        elif how == "a fork":
            _forks(chat, computer)
        elif how == "a new chat in VS Code":
            write_record(
                account_folders.USUAL_CLAUDE_DIR, NEW_CHAT, runs().pid, entrypoint="claude-vscode", cwd=str(chat.folder)
            )
            closes()
        else:
            path = os.path.join(account_folders.USUAL_CLAUDE_DIR, "settings.json")
            with open(path, "w") as f:
                json.dump({"autoContinueAtUsageLimit": False}, f)

    says.opens, says.closes = opens, closes
    return says


@pytest.mark.asyncio
@pytest.mark.parametrize("how", NOES)
@pytest.mark.parametrize("then", ["nothing more", "another tap"])
async def test_a_no_at_the_computer_after_the_tap_counts(phone, computer, chat, says_no, how, then):  # noqa: F811
    program = says_no.opens(how)
    await chat.seen(on=False, program=program)
    await _tap(phone, computer)
    says_no(how)
    await computer.look()
    card = await _card(computer)
    assert NOES[how] in card["computer"]["why_not"] and card["waiting"] is None
    if then == "another tap":
        await _tap(phone, computer)
    await _over(computer, minutes=15)
    assert len(computer.claudes) == (0 if then == "nothing more" else 1)


@pytest.mark.asyncio
async def test_the_card_says_so_without_waiting_for_the_next_look(phone, computer, chat, says_no):  # noqa: F811
    says_no.opens("Esc")
    await chat.seen(on=False)
    await _tap(phone, computer)
    says_no("Esc")
    assert "cancelled" in (await _card(computer))["computer"]["why_not"]


@pytest.mark.asyncio
async def test_a_no_while_it_starts_counts_after_a_tap_too(phone, computer, chat, says_no, monkeypatch):  # noqa: F811
    says_no.opens("Esc")
    await chat.seen(on=False)
    await _tap(phone, computer)
    connect = Claude.connect

    async def slowly(self, prompt=None):
        says_no("Esc")
        await connect(self, prompt)

    monkeypatch.setattr(Claude, "connect", slowly)
    await _over(computer)
    assert len(computer.claudes) == 1 and computer.heard() == [], "started, and never told to do anything"


@pytest.mark.asyncio
async def test_closing_the_window_after_the_tap_is_no_no(phone, computer, chat, says_no):  # noqa: F811
    """Neither is what the tap has answered: here the Esc before it."""
    says_no.opens("Esc")
    await chat.seen(SET, ESC, on=False)
    assert "cancelled" in (await _card(computer))["computer"]["why_not"]
    await _tap(phone, computer)
    says_no.closes(CLOSING)
    await computer.look()
    card = await _card(computer)
    assert card["computer"]["why_not"] is None and card["waiting"]["state"] == "waiting"
    await _over(computer)
    await _wait_until(lambda: computer.heard() == [AFTER_RESET])


@pytest.mark.asyncio
async def test_ending_it_after_the_tap_counts_also_when_going_on_was_cancelled_before(phone, computer, chat, says_no):  # noqa: F811
    """With /exit the program writes one line more than for a closed window."""
    says_no.opens("Esc")
    await chat.seen(SET, ESC, on=False)
    await _tap(phone, computer)
    says_no("/exit")
    await computer.look()
    card = await _card(computer)
    assert "ended" in card["computer"]["why_not"] and card["waiting"] is None


@pytest.mark.asyncio
async def test_the_same_no_said_once_more_counts(phone, computer, chat, says_no, runs):  # noqa: F811
    """Ended, let go on, opened again at the computer and ended there."""
    says_no.opens("/exit")
    await chat.seen(on=False)
    says_no("/exit")
    await computer.look()
    await _tap(phone, computer)
    again = runs()
    record = _opens(again)
    await computer.look()
    assert await _state(computer) == "waiting"
    os.unlink(record)
    again.kill()
    again.wait()
    await computer.look()
    assert "ended" in (await _card(computer))["computer"]["why_not"]
    await _over(computer, minutes=15)
    assert computer.claudes == []


@pytest.mark.asyncio
async def test_a_tap_that_is_over_does_not_come_back(phone, computer, chat, says_no, runs):  # noqa: F811
    """Somebody opens the chat again after ending it, so nothing speaks against it any more. Nobody has asked for it either."""
    says_no.opens("/exit")
    await chat.seen(on=False)
    await _tap(phone, computer)
    says_no("/exit")
    await computer.look()
    _opens(runs())
    await computer.look()
    card = await _card(computer)
    assert card["computer"]["why_not"] is None and card["waiting"] is None
    await _over(computer, minutes=15)
    assert computer.claudes == []


@pytest.mark.asyncio
async def test_a_window_that_closes_during_a_look_does_not_end_the_tap(  # noqa: F811
    phone, computer, chat, says_no, monkeypatch  # noqa: F811
):
    """What the program writes when it ends comes after the transcript was read, and the program is gone when it is looked for."""
    says_no.opens("closed")
    await chat.seen(on=False)
    await _tap(phone, computer)
    look = computer_chats.ComputerChats._how_it_was_left

    def and_it_closes(self, row, found):
        if os.path.exists(chat.path.with_name("closed")):
            return look(self, row, found)
        chat.path.with_name("closed").touch()
        says_no.closes(CLOSING)
        return look(self, row, found)

    monkeypatch.setattr(computer_chats.ComputerChats, "_how_it_was_left", and_it_closes)
    await computer.look()
    await computer.look()
    assert (await _card(computer))["computer"]["why_not"] is None and await _state(computer) == "waiting"


@pytest.mark.asyncio
async def test_another_fork_after_the_tap_counts(phone, computer, chat):  # noqa: F811
    await chat.seen(SET, CLOSING)
    _forks(chat, computer)
    await computer.look()
    await _tap(phone, computer)
    await computer.look()
    assert await _state(computer) == "waiting", "the tap has answered this one"
    _forks(chat, computer, new_id=NEW_CHAT.replace("3", "4"))
    await computer.look()
    assert await _state(computer) is None
    await _over(computer, minutes=15)
    assert computer.claudes == []


# -- a chat that is opened again ---------------------------------------------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("program", ["cli", "claude-vscode"])
@pytest.mark.parametrize("go_ahead", ["the switch", "a tap", "a tap, and it was closed when it was first seen"])
async def test_one_that_ends_in_silence_after_it_was_opened_again_is_unclear(  # noqa: F811
    phone, computer, chat, runs, program, go_ahead  # noqa: F811
):
    """An older version writes nothing for /exit. What the first program wrote says nothing about how the second one ended."""
    await chat.seen(
        *([SET_BEFORE] if program == "cli" else []), on=go_ahead == "the switch", program=program,
        opened="closed" not in go_ahead,
    )
    if go_ahead != "the switch":
        await _tap(phone, computer)
    assert await _state(computer) == "waiting"
    again = runs()
    record = _opens(again)
    await computer.look()
    os.unlink(record)
    again.kill()
    again.wait()
    await computer.look()
    card = await _card(computer)
    assert "does not say" in card["computer"]["why_not"] and card["waiting"] is None
    await _over(computer, minutes=15)
    assert computer.claudes == []


@pytest.mark.asyncio
async def test_that_it_was_opened_again_is_seen_also_when_it_went_quickly(phone, computer, chat, runs):  # noqa: F811
    """The computer looks every twenty seconds."""
    for program in (first := runs(), second := runs()):
        record = _opens(program)
        if program is first:
            await chat.seen(SET_BEFORE)
        else:
            await computer.look()
        os.unlink(record)
        program.kill()
        program.wait()
    await computer.look()
    assert computer.daemon.computer_chats.store.get(CHAT).pid == second.pid
    assert "does not say" in (await _card(computer))["computer"]["why_not"]


@pytest.mark.asyncio
@pytest.mark.parametrize(("lines", "says_why"), [(1, "does not say"), (2, "ended")])
async def test_one_that_says_how_it_ended_after_it_was_opened_again(phone, computer, chat, runs, lines, says_why):  # noqa: F811
    """Also a chat of VS Code that somebody has opened in a terminal. One line can be of /exit there as well as of a window."""
    await chat.seen(program="claude-vscode")
    again = runs()
    record = _opens(again)
    await computer.look()
    chat.add(*[CLOSING] * lines)
    os.unlink(record)
    again.kill()
    again.wait()
    await computer.look()
    assert says_why in (await _card(computer))["computer"]["why_not"]


@pytest.mark.asyncio
@pytest.mark.parametrize("wait", [[SET], []], ids=["5-hour limit", "weekly limit"])
async def test_exit_after_a_crash_and_opening_it_again(phone, computer, chat, runs, wait):  # noqa: F811
    """The program that crashed has written no line, and /exit in the next one writes one, like a window that closes."""
    first, second = runs(), runs()
    left_behind = _opens(first)
    await chat.seen(*wait)
    first.kill()
    first.wait()
    await computer.look()
    assert await _state(computer) == "waiting"
    os.unlink(left_behind)  # as the next start does
    record = _opens(second)
    await computer.look()
    chat.add(CLOSING)
    os.unlink(record)
    second.kill()
    second.wait()
    await computer.look()
    card = await _card(computer)
    assert "does not say" in card["computer"]["why_not"] and card["waiting"] is None
    await _over(computer, minutes=15)
    assert computer.claudes == []


@pytest.mark.asyncio
async def test_one_that_the_desktop_app_has_open_is_left_alone(phone, computer, chat, runs):  # noqa: F811
    """It goes on by itself, and a copy beside it would do the same work."""
    await chat.seen(CLOSING)
    assert await _state(computer) == "waiting"
    app = runs()
    record = _opens(app, entrypoint="claude-desktop")
    await computer.look()
    card = await _card(computer)
    assert card["computer"]["goes_on_there"] is True and card["waiting"] is None
    await phone.send_action({"kind": "continue_at_reset", "session_id": CHAT, "stop_id": card["stop_id"]})
    while (said := (await phone.until("continue_at_reset"))[-1]["data"])["state"] != "refused":
        pass
    assert "by itself on your computer" in said["reason"]
    await _over(computer, minutes=10)
    assert computer.claudes == []
    os.unlink(record)


@pytest.mark.asyncio
async def test_a_terminal_that_opens_it_again_does_not_go_on_by_itself(phone, computer, chat, runs):  # noqa: F811
    first = runs()
    record = _opens(first)
    await chat.seen(SET)
    assert (await _card(computer))["computer"]["goes_on_there"] is True
    os.unlink(record)
    first.kill()
    first.wait()
    await asyncio.sleep(1.1)  # when a program was started is known to the second
    _opens(runs())
    await computer.look()
    card = await _card(computer)
    assert card["computer"]["goes_on_there"] is False and card["waiting"]["state"] == "waiting"
    # Unless it is told to there.
    chat.add(SET)
    await computer.look()
    assert (await _card(computer))["computer"]["goes_on_there"] is True


@pytest.mark.asyncio
async def test_a_chat_that_ends_during_the_last_look_before_the_first_message(phone, computer, chat, says_no, monkeypatch):  # noqa: F811
    says_no.opens("/exit")
    await chat.seen()
    look, ended = computer_chats.ComputerChats._how_it_was_left, []

    def and_it_ends(self, row, found):
        if computer.claudes and not ended:
            ended.append(True)
            says_no("/exit")
        return look(self, row, found)

    monkeypatch.setattr(computer_chats.ComputerChats, "_how_it_was_left", and_it_ends)
    await _over(computer, minutes=15)
    assert ended and computer.heard() == [], "started, and never told to do anything"


@pytest.mark.asyncio
@pytest.mark.parametrize("go_ahead", ["the switch", "a tap"])
async def test_a_window_that_closes_during_a_look_after_the_reset_changes_nothing(  # noqa: F811
    phone, computer, chat, says_no, monkeypatch, go_ahead  # noqa: F811
):
    """What is dropped then is never arranged again."""
    says_no.opens("closed")
    await chat.seen(on=go_ahead == "the switch")
    if go_ahead == "a tap":
        await _tap(phone, computer)
    computer.quiet_for = 30.0
    await _over(computer)
    look, closed = computer_chats.ComputerChats._how_it_was_left, []

    def and_it_closes(self, row, found):
        if not closed:
            closed.append(True)
            says_no.closes(CLOSING)
        return look(self, row, found)

    monkeypatch.setattr(computer_chats.ComputerChats, "_how_it_was_left", and_it_closes)
    await computer.look()
    assert await _state(computer) == "waiting"
    computer.quiet_for = 3600.0
    await computer.stay_awake(2)
    await _wait_until(lambda: computer.heard() == [AFTER_RESET])


# -- a table of an earlier build ----------------------------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_table_with_fewer_columns_is_added_to(phone, computer, chat):  # noqa: F811
    """And one in which they stand in another order is read and written by their names."""
    with sqlite3.connect(computer.daemon.session_registry_path) as conn:
        conn.execute("DROP TABLE IF EXISTS computer_chats")
        conn.execute(
            "CREATE TABLE computer_chats (session_id TEXT PRIMARY KEY, mark TEXT NOT NULL, stop_id TEXT NOT NULL, "
            "agent TEXT NOT NULL, path TEXT NOT NULL, program TEXT NOT NULL, who TEXT, due REAL NOT NULL, "
            "wanted INTEGER NOT NULL, asked INTEGER NOT NULL, left_as TEXT, copy TEXT, watched INTEGER NOT NULL)"
        )
        conn.execute("INSERT INTO computer_chats VALUES ('old', 'm', 's', 'claude_code', '/p', 'cli', NULL, 1, 1, 0, NULL, NULL, 0)")
    old = computer.daemon.computer_chats.store.get("old")
    assert (old.stop_id, old.mark, old.wanted, old.watched, old.pid, old.options) == ("s", "m", True, False, None, None)
    await chat.seen(SET, CLOSING)
    assert await _state(computer) == "waiting"
    await _over(computer)
    await _wait_until(lambda: computer.heard() == [AFTER_RESET])


# -- somebody is at the computer --------------------------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_closed_chat_waits_too_while_somebody_uses_the_computer(phone, computer, chat):  # noqa: F811
    await chat.seen(SET, CLOSING)
    computer.quiet_for = 30.0
    await _over(computer)
    card = await _card(computer)
    assert "using your computer" in card["waiting"]["reason"] and computer.claudes == []
    # Or they say on the phone that it may.
    await phone.send_action({"kind": "continue_now", "session_id": CHAT, "stop_id": card["stop_id"]})
    await _wait_until(lambda: computer.heard() == [AFTER_RESET])


@pytest.mark.asyncio
async def test_where_nobody_can_tell_closed_chats_wait_for_a_tap(phone, computer, chat):  # noqa: F811
    computer.daemon.computer_chats._sees_who_is_there, computer.quiet_for = False, None
    await chat.seen(SET, CLOSING)
    assert "cannot tell" in (await _card(computer))["computer"]["why_not"]
    assert (await computer.daemon.accounts_view.snapshot())["computer_chats"]["sees_who_is_there"] is False
    await _tap(phone, computer)
    await _over(computer)
    await _wait_until(lambda: computer.heard() == [AFTER_RESET])


# -- a full disk -------------------------------------------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_copy_that_cannot_be_written_down_is_ended(phone, computer, chat, monkeypatch):  # noqa: F811
    await chat.seen(SET, CLOSING)
    write = computer_chats.ComputerChatStore.set

    def full(self, session_id, **changed):
        if "copy" in changed:
            raise sqlite3.OperationalError("database or disk is full")
        return write(self, session_id, **changed)

    monkeypatch.setattr(computer_chats.ComputerChatStore, "set", full)
    await _over(computer)
    assert len(computer.claudes) == 1 and computer.heard() == []
    assert computer.daemon.sdk_adapter.discover_sessions() == []
