"""Chats of other programs on this computer that go on by themselves in a copy after a usage limit (computer_chats.py), through
the daemon and a real relay. Claude Code is played as in test_limit_cards.py, the terminal is a process that sleeps, with the
record that Claude Code would keep of it, and hours pass by a clock of the test's own."""
from __future__ import annotations

import asyncio
import json
import os
import subprocess
from types import SimpleNamespace

import pytest
from claude_agent_sdk import PermissionResultAllow, PermissionResultDeny

from companion import account_folders, computer_chats, open_chats, permission_rules
from companion.session_accounts import SessionAccounts
from companion.tests.test_continue_session import _answer, _continue
from companion.tests.test_daemon import (
    _wait_until,
    companion_token,  # noqa: F401 - fixture
    phone_token,  # noqa: F401 - fixture
    relay,  # noqa: F401 - fixture
)
from companion.tests.test_limit_cards import (
    HOUR,
    Claude,
    _plain_computer,  # noqa: F401 - fixture
    _result,
    cards,
    login_file,  # noqa: F401 - fixture
    phone,  # noqa: F401 - fixture
)
from companion.tests.test_limit_cards import computer as _computer  # noqa: F401 - fixture
from companion.tests.test_limit_stops import CLOSING, ESC, LEFT, SET, _iso, person, refusal, says
from companion.tests.test_login_gate import HOME, WORK, _Claude
from companion.tests.test_open_chats import terminal, write_record  # noqa: F401 - fixture
from companion.tests.test_waiting_sessions import computer  # noqa: F401 - fixture
from companion.waiting_sessions import AFTER_RESET

CHAT = "11111111-1111-4111-8111-111111111111"
OTHER_CHAT = "22222222-2222-4222-8222-222222222222"


@pytest.fixture(autouse=True)
def _watches_closely(monkeypatch):
    monkeypatch.setattr(computer_chats, "WATCH_SECONDS", 0.02)
    monkeypatch.setattr(computer_chats, "HELD_SECONDS", 0.0)


@pytest.fixture
def chat(computer, tmp_path):  # noqa: F811
    """A chat of a terminal, or of another program, that the 5-hour limit has stopped two hours before its reset."""
    project = tmp_path / "project"
    project.mkdir()

    class _Chat:
        path = computer.projects / "repo" / f"{CHAT}.jsonl"
        folder = project

        def write(self, *after, mode="plan", program="cli", resets_in=2 * HOUR, session_id=CHAT, owner=WORK):
            now = computer.clock()
            names_owner = {"type": "session-owner", **{k: owner[k] for k in ("accountUuid", "organizationUuid")}} if owner else {}
            lines = [
                *([names_owner] if owner else []),
                {**person(at=now - 60, mode=mode), "cwd": str(project)},
                refusal(now, int(now + resets_in), program),
                *after,
            ]
            path = self.path.with_name(f"{session_id}.jsonl")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(self._as_now(lines))
            return path

        def add(self, *lines, session_id=CHAT):
            with open(self.path.with_name(f"{session_id}.jsonl"), "a") as f:
                f.write(self._as_now(lines))

        def _as_now(self, lines):
            """What the program says is of the moment in which it says it."""
            now = {"timestamp": _iso(computer.clock())}
            return "".join(json.dumps({**line, **now} if line["type"] == "system" else line) + "\n" for line in lines)

        async def seen(self, *after, on=True, session_id=CHAT, opened=True, **more):
            """One that no program has open now was `opened` in one when its limit was reached, and that is gone."""
            program = None
            if opened and not open_chats.find(session_id, [account_folders.USUAL_CLAUDE_DIR]):
                program = subprocess.Popen(["sleep", "300"])
                record = _opens(program, session_id=session_id)
            self.write(*after, session_id=session_id, **more)
            await _wait_until(lambda: session_id in computer.daemon.observe_adapter.discover_sessions())
            if on:
                await computer.daemon.computer_chats.set_goes_on(True)
            await computer.look()
            if program is not None:
                os.unlink(record)
                program.kill()
                program.wait()
                await computer.look()

    return _Chat()


def _opens(process, status="idle", session_id=CHAT, **more):
    return write_record(account_folders.USUAL_CLAUDE_DIR, session_id, process.pid, status, **more)


async def _card(computer, session_id=CHAT):  # noqa: F811
    return (await cards(computer)).get(session_id)


async def _state(computer, session_id=CHAT):  # noqa: F811
    card = await _card(computer, session_id)
    return card["waiting"]["state"] if card and card["waiting"] else None


async def _over(computer, hours=2.0, minutes=4):  # noqa: F811
    """The reset passes, with the computer awake."""
    await computer.sleep(hours)
    await computer.stay_awake(minutes)


# -- going on ----------------------------------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_chat_whose_window_was_closed_goes_on_once_in_a_copy(phone, computer, chat):  # noqa: F811
    await chat.seen(SET, CLOSING)
    before = chat.path.read_bytes()
    card = await _card(computer)
    assert (card["stage"], card["waiting"]["state"], card["ways"]) == ("stopped", "waiting", [])
    assert card["computer"] == {
        "program": "cli", "goes_on_there": False, "why_not": None, "options": "plain", "is_open": False,
        "copy_at_work": False}
    snapshot = await computer.daemon.accounts_view.snapshot()
    assert [entry["session_id"] for entry in snapshot["waiting"]] == [CHAT]
    assert snapshot["computer_chats"] == {"go_on": True, "answered": True, "sees_who_is_there": True}

    computer.clock.ahead += 2 * HOUR - 300
    await computer.stay_awake(4)
    assert computer.claudes == [], "not before the time"
    await computer.stay_awake(5)
    await _wait_until(lambda: computer.heard() == [AFTER_RESET])
    [claude] = computer.claudes
    new_id = claude.options.session_id
    assert claude.options.fork_session is True and claude.options.permission_mode == "plan"
    from_here = (await phone.until("continued_from"))[-1]
    assert (from_here["session_id"], from_here["data"]["origin_session_id"]) == (new_id, CHAT)
    assert from_here["data"]["by_itself"] is True

    card = await _card(computer)
    assert (card["stage"], card["handed_to"]["session_id"], card["waiting"]) == ("handed_over", new_id, None)
    assert card["computer"]["copy_at_work"] is True
    assert chat.path.read_bytes() == before
    await computer.stay_awake(30)
    assert len(computer.claudes) == 1 and computer.heard() == [AFTER_RESET]


@pytest.mark.asyncio
async def test_a_chat_that_is_open_waits_until_nobody_is_there(phone, computer, chat, terminal):  # noqa: F811
    _opens(terminal, "busy", entrypoint="claude-vscode")
    await chat.seen(program="claude-vscode", mode="bypassPermissions")
    assert await _state(computer) == "waiting"
    await _over(computer)
    assert "at work" in (await _card(computer))["waiting"]["reason"] and computer.claudes == []
    _opens(terminal, "idle", entrypoint="claude-vscode")
    computer.quiet_for = 599.0
    await computer.stay_awake(2)
    waiting = (await _card(computer))["waiting"]
    assert waiting["state"] == "waiting" and "using your computer" in waiting["reason"] and computer.claudes == []
    computer.quiet_for = 600.0
    await computer.stay_awake(1)
    await _wait_until(lambda: computer.heard() == [AFTER_RESET])
    assert computer.claudes[0].options.permission_mode == "default", "it asks, whatever the old chat did"


async def _asks(phone, computer, chat, terminal):  # noqa: F811
    """Somebody has been at the computer for more than an hour since the reset. Returns the tap that lets it go on."""
    _opens(terminal, entrypoint="claude-vscode")
    await chat.seen(program="claude-vscode")
    computer.quiet_for = 3.0
    await _over(computer, minutes=62)
    card = await _card(computer)
    assert (card["waiting"]["state"], card["waiting"]["reason"]) == (
        "asks", "Somebody was using your computer."
    )
    assert computer.claudes == []
    return {"kind": "continue_now", "session_id": CHAT, "stop_id": card["stop_id"]}


async def _refused(phone):  # noqa: F811
    while (said := (await phone.until("continue_at_reset"))[-1]["data"])["state"] != "refused":
        pass
    return said


@pytest.mark.asyncio
async def test_one_tap_lets_a_late_one_go_on_also_with_somebody_there(phone, computer, chat, terminal):  # noqa: F811
    tap = await _asks(phone, computer, chat, terminal)
    before = chat.path.read_bytes()
    await phone.send_action(tap)
    await _wait_until(lambda: computer.heard() == [AFTER_RESET])
    card = await _card(computer)
    copy = computer.claudes[0].options.session_id
    assert card["handed_to"]["session_id"] == copy and card["waiting"] is None
    assert "by_itself" not in (await phone.until("continued_from"))[-1]["data"]
    assert chat.path.read_bytes() == before and computer.daemon.waiting.store.times_in_a_row(copy) == 0
    # Two taps, or two phones, make one copy.
    await phone.send_action(tap)
    assert (await _refused(phone))["code"] == "went_on" and len(computer.claudes) == 1


@pytest.mark.asyncio
async def test_that_tap_keeps_two_apart_all_the_same(phone, computer, chat, terminal):  # noqa: F811
    tap = await _asks(phone, computer, chat, terminal)
    _opens(terminal, "busy", entrypoint="claude-vscode")
    await phone.send_action(tap)
    assert "at work" in (await _refused(phone))["reason"]
    assert await _state(computer) == "asks" and computer.claudes == [], "it can be tapped again in a moment"
    _opens(terminal, "idle", entrypoint="claude-vscode")
    computer.sign_in(HOME)
    await phone.send_action(tap)
    assert (await _refused(phone))["reason"] and await _state(computer) == "asks" and computer.claudes == []
    computer.sign_in(WORK)
    chat.add(person("I do it myself", computer.clock()))
    await phone.send_action(tap)
    assert (await _refused(phone))["code"] == "went_on" and computer.claudes == []


@pytest.mark.asyncio
async def test_a_program_at_work_while_the_tapped_copy_starts_has_the_work(phone, computer, chat, terminal, monkeypatch):  # noqa: F811
    tap = await _asks(phone, computer, chat, terminal)
    connect = Claude.connect

    async def slowly(self, prompt=None):
        _opens(terminal, "busy", entrypoint="claude-vscode")
        await connect(self, prompt)

    monkeypatch.setattr(Claude, "connect", slowly)
    await phone.send_action(tap)
    assert "at work" in (await _refused(phone))["reason"]
    assert len(computer.claudes) == 1 and computer.heard() == [], "started, and never told to do anything"
    assert computer.daemon.sdk_adapter.discover_sessions() == [] and await _state(computer) == "asks"


@pytest.mark.asyncio
async def test_a_tap_that_meets_the_limit_again_waits_for_the_new_reset(phone, computer, chat, terminal):  # noqa: F811
    tap = await _asks(phone, computer, chat, terminal)
    computer.used["claude"] = {"five_hour": 100}
    await phone.send_action(tap)
    await _wait_until(lambda: computer.daemon.waiting.store.get(CHAT).state == "waiting")
    assert computer.daemon.waiting.store.get(CHAT).due > computer.clock() and computer.claudes == []


@pytest.mark.asyncio
async def test_before_it_asks_there_is_no_such_tap(phone, computer, chat):  # noqa: F811
    await chat.seen(SET, CLOSING)
    stop_id = (await _card(computer))["stop_id"]
    await phone.send_action({"kind": "continue_now", "session_id": CHAT, "stop_id": stop_id})
    assert "Continue here" in (await _refused(phone))["reason"] and computer.claudes == []


@pytest.mark.asyncio
async def test_a_computer_that_was_off_asks_before_a_closed_chat_goes_on(phone, computer, chat):  # noqa: F811
    await chat.seen(SET, CLOSING)
    await computer.stop()
    computer.clock.ahead += 5 * HOUR
    await computer.start()
    await computer.stay_awake()
    waits = (await _card(computer))["waiting"]
    assert waits["state"] == "asks" and "was off" in waits["reason"] and computer.claudes == []


@pytest.mark.asyncio
async def test_two_chats_do_not_start_in_the_same_look(phone, computer, chat):  # noqa: F811
    await chat.seen(SET, CLOSING)
    await chat.seen(SET, CLOSING, session_id=OTHER_CHAT)
    await computer.sleep(2.1)
    started = []
    for _ in range(12):
        before = len(computer.claudes)
        await computer.stay_awake(1 / 3)
        started.append(len(computer.claudes) - before)
    assert sum(started) == 2 and max(started) == 1


# -- what is left alone ------------------------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_terminal_that_goes_on_by_itself_is_left_alone(phone, computer, chat, terminal):  # noqa: F811
    _opens(terminal)
    await chat.seen(SET)
    card = await _card(computer)
    assert card["computer"]["goes_on_there"] is True and card["waiting"] is None
    assert (await computer.daemon.accounts_view.snapshot())["waiting"] == []
    await _over(computer, minutes=14)
    assert (await _card(computer))["waiting"] is None and computer.claudes == []
    await computer.stay_awake(3)
    waiting = (await _card(computer))["waiting"]
    assert waiting["state"] == "failed" and "has not" in waiting["reason"]
    await computer.stay_awake(30)
    assert computer.claudes == [], "in doubt nothing starts"


@pytest.mark.asyncio
@pytest.mark.parametrize("how", ["killed", "closed", "gave up"])
async def test_one_that_will_not_go_on_any_more_becomes_ours(phone, computer, chat, how):  # noqa: F811
    process = subprocess.Popen(["sleep", "300"])
    record = _opens(process)
    try:
        await chat.seen(SET)
        assert (await _card(computer))["computer"]["goes_on_there"] is True
        if how == "gave up":
            await computer.sleep(2.7)
            chat.add(says("Usage limit has reset · enter to continue"))
        else:
            process.kill()
            process.wait()
            if how == "closed":
                os.unlink(record)
                chat.add(CLOSING)
            await computer.look()
            assert await _state(computer) == "waiting"
            await computer.sleep(2.1)
        await computer.stay_awake()
        await _wait_until(lambda: computer.heard() == [AFTER_RESET])
    finally:
        process.kill()
        process.wait()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("after", "is_open", "says_why"),
    [
        ([SET, ESC], True, "cancelled"),
        ([SET, LEFT, CLOSING, CLOSING], False, "ended"),
        # An older version writes nothing more.
        ([SET, LEFT], False, "ended"),
        # At a limit where nothing was set, /exit writes two of these, and a window that closes one.
        ([CLOSING, CLOSING], False, "ended"),
        ([], False, "does not say"),
    ],
)
async def test_what_the_person_has_ended_waits_for_a_tap(phone, computer, chat, terminal, after, is_open, says_why):  # noqa: F811
    if is_open:
        _opens(terminal)
    await chat.seen(*after)
    card = await _card(computer)
    assert says_why in card["computer"]["why_not"] and card["waiting"] is None
    await phone.send_action({"kind": "continue_at_reset", "session_id": CHAT, "stop_id": card["stop_id"]})
    await _wait_until(lambda: computer.daemon.waiting.store.get(CHAT) is not None)
    assert await _state(computer) == "waiting" and (await _card(computer))["computer"]["why_not"] is None
    await _over(computer)
    await _wait_until(lambda: computer.heard() == [AFTER_RESET])


@pytest.mark.asyncio
async def test_without_that_tap_nothing_starts(phone, computer, chat):  # noqa: F811
    await chat.seen(CLOSING, CLOSING)
    await _over(computer, minutes=30)
    assert computer.claudes == [] and (await _card(computer))["stage"] == "over"


@pytest.mark.asyncio
@pytest.mark.parametrize("whose", ["the person's", "the company's", "the company's, in parts"])
async def test_who_told_claude_code_not_to_go_on_means_it(phone, computer, chat, terminal, tmp_path, monkeypatch, whose):  # noqa: F811
    _opens(terminal, entrypoint="claude-vscode")
    monkeypatch.setattr(computer_chats, "_COMPANY_SETTINGS", tmp_path)
    (tmp_path / "managed-settings.d").mkdir()
    settings = {
        "the person's": os.path.join(account_folders.USUAL_CLAUDE_DIR, "settings.json"),
        "the company's": tmp_path / "managed-settings.json",
        "the company's, in parts": tmp_path / "managed-settings.d" / "limits.json",
    }[whose]
    with open(settings, "w") as f:
        json.dump({"autoContinueAtUsageLimit": False}, f)
    await chat.seen(program="claude-vscode")
    assert "turned off in Claude Code" in (await _card(computer))["computer"]["why_not"]
    os.unlink(settings)
    await computer.look()
    assert await _state(computer) == "waiting"


@pytest.mark.asyncio
async def test_a_computer_that_cannot_tell_who_is_there_lets_no_open_chat_go_on(phone, computer, chat, terminal):  # noqa: F811
    computer.daemon.computer_chats._sees_who_is_there = False
    record = _opens(terminal, entrypoint="claude-vscode")
    await chat.seen(program="claude-vscode")
    card = await _card(computer)
    assert "still open" in card["computer"]["why_not"] and card["waiting"] is None
    # Not even with a tap.
    await phone.send_action({"kind": "continue_at_reset", "session_id": CHAT, "stop_id": card["stop_id"]})
    said = (await phone.until("continue_at_reset"))[-1]["data"]
    assert said["state"] == "refused" and "still open" in said["reason"]
    # Once it is closed, a tap is enough.
    os.unlink(record)
    terminal.kill()
    terminal.wait()
    await computer.look()
    card = await _card(computer)
    assert "cannot tell" in card["computer"]["why_not"] and card["waiting"] is None
    await phone.send_action({"kind": "continue_at_reset", "session_id": CHAT, "stop_id": card["stop_id"]})
    await _wait_until(lambda: computer.daemon.waiting.store.get(CHAT) is not None)


@pytest.mark.asyncio
@pytest.mark.parametrize("program", ["claude-desktop", "sdk-cli"])
async def test_the_desktop_app_and_scripts_have_no_card(phone, computer, chat, program):  # noqa: F811
    await chat.seen(program=program)
    assert await cards(computer) == {} and computer.daemon.computer_chats.store.all() == []


@pytest.mark.asyncio
async def test_a_limit_that_was_over_before_anybody_looked_starts_nothing(phone, computer, chat):  # noqa: F811
    await chat.seen(SET, CLOSING, resets_in=-60)
    await computer.stay_awake(5)
    assert await cards(computer) == {} and computer.claudes == []


# -- the switch ----------------------------------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_switch_is_off_until_the_person_says(phone, computer, chat):  # noqa: F811
    await chat.seen(SET, CLOSING, on=False)
    assert (await computer.daemon.accounts_view.snapshot())["computer_chats"] == {
        "go_on": False, "answered": False, "sees_who_is_there": True}
    assert (await _card(computer))["waiting"] is None
    await phone.send_action({"kind": "set_computer_chats_go_on", "on": True})
    await _wait_until(lambda: computer.daemon.waiting.store.get(CHAT) is not None)
    assert await _state(computer) == "waiting"
    await phone.send_action({"kind": "set_computer_chats_go_on", "on": False})
    await _wait_until(lambda: computer.daemon.waiting.store.get(CHAT) is None)
    assert (await computer.daemon.accounts_view.snapshot())["computer_chats"]["go_on"] is False
    await _over(computer, minutes=10)
    assert computer.claudes == []


@pytest.mark.asyncio
@pytest.mark.parametrize("how", ["only this one", "not now"])
async def test_with_the_switch_off_one_can_be_let_go_on(phone, computer, chat, how):  # noqa: F811
    await chat.seen(SET, CLOSING, on=False)
    await computer.daemon.computer_chats.set_goes_on(False)
    stop_id = (await _card(computer))["stop_id"]
    if how == "only this one":
        await phone.send_action({"kind": "continue_at_reset", "session_id": CHAT, "stop_id": stop_id})
        await phone.until("continue_at_reset")
    else:
        await phone.send_action(
            {"kind": "resolve_agent_limit_offer", "session_id": CHAT, "stop_id": stop_id, "decision": "dismiss"}
        )
        await _wait_until(lambda: computer.daemon.agent_limits.stops.get(stop_id).dismissed)
    await _over(computer)
    assert len(computer.claudes) == (1 if how == "only this one" else 0)


@pytest.mark.asyncio
async def test_turning_it_on_after_the_reset_starts_nothing_old(phone, computer, chat):  # noqa: F811
    await chat.seen(SET, CLOSING, on=False)
    await _over(computer, 2.5)
    await computer.daemon.computer_chats.set_goes_on(True)
    await computer.stay_awake(10)
    assert computer.claudes == [] and (await _card(computer))["stage"] == "over"


@pytest.mark.asyncio
async def test_not_this_one(phone, computer, chat):  # noqa: F811
    await chat.seen(SET, CLOSING)
    await phone.send_action({"kind": "cancel_continue", "session_id": CHAT})
    while (await phone.until("continue_at_reset"))[-1]["data"]["state"] != "cancelled":
        pass
    await _over(computer, minutes=10)
    assert computer.claudes == [] and (await _card(computer))["waiting"] is None


@pytest.mark.asyncio
async def test_it_is_part_of_pro(phone, computer, chat, monkeypatch):  # noqa: F811
    pro = [False]
    monkeypatch.setattr(SessionAccounts, "included", lambda self: pro[0])
    await chat.seen(SET, CLOSING)
    card = await _card(computer)
    assert card["stage"] == "stopped" and card["waiting"] is None
    await phone.send_action({"kind": "continue_at_reset", "session_id": CHAT, "stop_id": card["stop_id"]})
    assert (await phone.until("continue_at_reset"))[-1]["data"]["code"] == "pro"
    await _over(computer)
    assert computer.claudes == [] and (await _card(computer))["stage"] == "over", "the card still says when it is over"
    pro[0] = True
    await computer.stay_awake(5)
    assert computer.claudes == [], "bought by now, but the reset was before that"
    # By hand it goes on all the same.
    assert "new_session_id" in await _continue(phone)


# -- never two at the same work --------------------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_who_goes_on_at_the_computer_before_the_reset_has_the_work(phone, computer, chat):  # noqa: F811
    await chat.seen(SET, CLOSING)
    chat.add(person("I do it myself", computer.clock() + 5))
    await computer.look()
    assert await _card(computer) is None and computer.daemon.waiting.store.all() == []
    await _over(computer, minutes=10)
    assert computer.claudes == []


@pytest.mark.asyncio
async def test_the_same_chat_can_be_stopped_again(phone, computer, chat, terminal):  # noqa: F811
    await chat.seen(SET, CLOSING)
    now = computer.clock()
    record = _opens(terminal)
    chat.add(person("again", now + 5), refusal(now + 9, int(now + 4 * HOUR)), SET, CLOSING)
    await computer.look()
    os.unlink(record)
    terminal.kill()
    terminal.wait()
    await computer.look()
    assert await _state(computer) == "waiting"
    await _over(computer, 2.1)
    assert computer.claudes == [], "the later limit counts"
    await _over(computer, 2)
    await _wait_until(lambda: computer.heard() == [AFTER_RESET])


@pytest.mark.asyncio
async def test_who_comes_back_while_it_is_starting_has_the_work(phone, computer, chat, monkeypatch):  # noqa: F811
    connect, states = Claude.connect, []

    async def slowly(self, prompt=None):
        states.append(computer.daemon.waiting.store.get(CHAT).state)
        chat.add(person("I am back", computer.clock()))
        await connect(self, prompt)

    monkeypatch.setattr(Claude, "connect", slowly)
    await chat.seen(SET, CLOSING)
    await _over(computer)
    [claude] = computer.claudes
    assert states == ["sent"], "written down before it starts, for a restart in the middle"
    assert claude.heard == [], "it was not told to do anything"
    assert computer.daemon.sdk_adapter.discover_sessions() == []
    await computer.look()
    assert await _card(computer) is None and computer.daemon.computer_chats.store.all() == []


@pytest.mark.asyncio
async def test_a_program_that_goes_to_work_while_it_is_starting_has_it(phone, computer, chat, terminal, monkeypatch):  # noqa: F811
    """Before it has written a word."""
    connect = Claude.connect

    async def slowly(self, prompt=None):
        _opens(terminal, "busy", entrypoint="claude-vscode")
        await connect(self, prompt)

    monkeypatch.setattr(Claude, "connect", slowly)
    _opens(terminal, entrypoint="claude-vscode")
    await chat.seen(program="claude-vscode")
    await _over(computer, minutes=3)
    assert len(computer.claudes) == 1 and computer.heard() == []
    assert computer.daemon.sdk_adapter.discover_sessions() == []
    assert "at work" in (await _card(computer))["waiting"]["reason"]


@pytest.mark.asyncio
async def test_who_comes_back_stops_the_copy(phone, computer, chat, monkeypatch):  # noqa: F811
    monkeypatch.setattr(_Claude, "busy", True)
    await chat.seen(SET, CLOSING)
    await _over(computer)
    await _wait_until(lambda: computer.heard() == [AFTER_RESET])
    [claude] = computer.claudes
    monkeypatch.setattr(_Claude, "busy", False)
    chat.add(person("I am back", computer.clock()))
    await _wait_until(lambda: claude.interrupted)
    told = {}
    while len(told) < 2:
        event = (await phone.until("copy_stopped", timeout=15))[-1]
        told[event["session_id"]] = event["data"]
    copy = claude.options.session_id
    assert told == {
        copy: {"copy": copy, "origin": CHAT, "is_copy": True}, CHAT: {"copy": copy, "origin": CHAT, "is_copy": False},
    }
    assert await _card(computer) is None and computer.daemon.computer_chats.store.all() == []


@pytest.mark.asyncio
async def test_a_copy_that_waits_for_the_next_reset_is_called_off_too(phone, computer, chat):  # noqa: F811
    await chat.seen(SET, CLOSING)
    computer.refusing["claude"] = "LIMIT"
    await _over(computer)
    copy = (await phone.until("agent_limit_offer"))[-1]["session_id"]
    await cards(computer)
    assert await _state(computer, copy) == "waiting"
    old = await _card(computer)
    assert old["stage"] in ("handing_over", "handed_over") and old["handed_to"]["session_id"] == copy
    chat.add(person("I am back", computer.clock()))
    await computer.look()
    await phone.until("copy_stopped")
    assert await _state(computer, copy) is None
    computer.refusing.clear()
    await _over(computer, 2.2, 10)
    assert computer.heard() == [AFTER_RESET]


@pytest.mark.asyncio
async def test_a_copy_that_is_done_or_taken_over_is_left_alone(phone, computer, chat):  # noqa: F811
    await chat.seen(SET, CLOSING)
    await _over(computer)
    await _wait_until(lambda: computer.heard() == [AFTER_RESET])
    [claude] = computer.claudes
    await phone.until("waiting_for_input")
    await phone.say(claude.options.session_id, "well done, now this")
    await _wait_until(lambda: len(computer.heard()) == 2)
    assert computer.daemon.computer_chats.store.get(CHAT).watched is False
    chat.add(person("and I do something else here", computer.clock()))
    await computer.look()
    assert "copy_stopped" not in await phone.silent() and not claude.interrupted


@pytest.mark.asyncio
async def test_the_old_chat_is_watched_closely_only_while_the_copy_works(phone, computer, chat, monkeypatch):  # noqa: F811
    monkeypatch.setattr(_Claude, "busy", True)
    await chat.seen(SET, CLOSING)
    await _over(computer)
    await _wait_until(lambda: computer.heard() == [AFTER_RESET])
    chats, [claude] = computer.daemon.computer_chats, computer.claudes
    assert not chats._watching.done()
    monkeypatch.setattr(_Claude, "busy", False)
    claude.push(_result())
    await _wait_until(chats._watching.done)
    assert chats.store.get(CHAT).watched, "it is still stopped by whoever goes on with the old chat"
    # At work again, by itself: something it had left running in the background has ended.
    monkeypatch.setattr(type(computer.daemon.sdk_adapter), "is_at_work", lambda self, session_id: True)
    await computer.look()
    assert not chats._watching.done()


@pytest.mark.asyncio
async def test_a_restart_in_the_middle_starts_no_second_copy(phone, computer, chat):  # noqa: F811
    await chat.seen(SET, CLOSING)
    waiting = computer.daemon.waiting
    row = waiting.store.get(CHAT)
    await computer.stop()
    waiting.store.put(type(row)(**{**row.__dict__, "state": "sent", "sent_at": computer.clock()}))
    computer.clock.ahead += 2.1 * HOUR
    await computer.start()
    await computer.stay_awake(10)
    waits = (await _card(computer))["waiting"]
    assert waits["state"] == "failed" and "started anew" in waits["reason"] and computer.claudes == []


@pytest.mark.asyncio
async def test_a_restart_goes_on_watching(phone, computer, chat, monkeypatch):  # noqa: F811
    await chat.seen(SET, CLOSING)
    computer.refusing["claude"] = "LIMIT"
    await _over(computer)
    copy = (await phone.until("agent_limit_offer"))[-1]["session_id"]
    await cards(computer)
    await computer.stop()
    chat.add(person("I am back", computer.clock()))
    await computer.start()
    await _wait_until(lambda: computer.daemon.computer_chats.store.all() == [])
    await computer.stay_awake(3)
    assert await _state(computer, copy) is None


@pytest.mark.asyncio
async def test_who_wants_to_go_on_from_the_phone_is_led_to_the_copy_at_work(phone, computer, chat):  # noqa: F811
    await chat.seen(SET, CLOSING)
    await _over(computer)
    await _wait_until(lambda: computer.heard() == [AFTER_RESET])
    copy = computer.claudes[0].options.session_id
    assert (await _continue(phone))["new_session_id"] == copy and len(computer.claudes) == 1
    # Once it is the person's, the old chat can be continued again.
    await phone.say(copy, "well done")
    await _wait_until(lambda: len(computer.heard()) == 2)
    assert (await _card(computer))["computer"]["copy_at_work"] is False
    assert (await _continue(phone, request_id="r2"))["new_session_id"] != copy and len(computer.claudes) == 2


@pytest.mark.asyncio
async def test_a_copy_that_was_ended_leads_nobody_there(phone, computer, chat):  # noqa: F811
    await chat.seen(SET, CLOSING)
    await _over(computer)
    await _wait_until(lambda: computer.heard() == [AFTER_RESET])
    copy = computer.claudes[0].options.session_id
    await phone.send_action({"kind": "end_session", "session_id": copy})
    await phone.until("session_ended")
    await _wait_until(lambda: computer.row(copy).status == "ended")
    new_id = (await _continue(phone))["new_session_id"]
    assert new_id != copy and (await _card(computer))["handed_to"]["session_id"] == new_id


@pytest.mark.asyncio
@pytest.mark.parametrize("first", ["by itself", "by hand"])
async def test_a_tap_in_the_same_second_makes_no_second_chat(phone, computer, chat, monkeypatch, first):  # noqa: F811
    connect, begun, may_go_on = Claude.connect, asyncio.Event(), asyncio.Event()

    async def slowly(self, prompt=None):
        begun.set()
        await may_go_on.wait()
        await connect(self, prompt)

    monkeypatch.setattr(Claude, "connect", slowly)
    await chat.seen(SET, CLOSING)
    await computer.sleep(2)
    tap = {"kind": "continue_session", "session_id": CHAT, "client_request_id": "r1"}
    if first == "by hand":
        await phone.send_action(tap)
        await begun.wait()
    passing = asyncio.create_task(computer.stay_awake(4))
    await begun.wait()
    if first == "by itself":
        await phone.send_action(tap)
    await asyncio.sleep(0.3)
    may_go_on.set()
    answer = await _answer(phone)
    await asyncio.wait_for(passing, 10)
    [claude] = computer.claudes
    assert answer["new_session_id"] == claude.options.session_id
    await _wait_until(lambda: computer.heard() == ([AFTER_RESET] if first == "by itself" else []))
    assert (await _card(computer))["waiting"] is None and computer.daemon.waiting.store.all() == []


@pytest.mark.asyncio
async def test_a_copy_that_takes_no_message_says_so(phone, computer, chat, monkeypatch):  # noqa: F811
    async def fails(self, session_id, text):
        raise RuntimeError("gone")

    await chat.seen(SET, CLOSING)
    monkeypatch.setattr(type(computer.daemon), "send_to_session", fails)
    await _over(computer)
    copy = computer.claudes[0].options.session_id
    told = (await phone.until("error"))[-1]
    assert told["session_id"] == copy and "Send a message" in told["data"]["message"]
    await computer.stay_awake(5)
    assert len(computer.claudes) == 1


@pytest.mark.asyncio
async def test_going_on_by_hand_ends_the_waiting(phone, computer, chat):  # noqa: F811
    await chat.seen(SET, CLOSING)
    new_id = (await _continue(phone))["new_session_id"]
    card = await _card(computer)
    assert card["handed_to"]["session_id"] == new_id and card["waiting"] is None
    await _over(computer, minutes=10)
    assert computer.heard() == [] and len(computer.claudes) == 1


@pytest.mark.asyncio
async def test_a_saved_rule_answers_in_a_copy_only_once_the_person_is_there(phone, computer, chat, tmp_path):  # noqa: F811
    """The old chat would have asked. A rule for `npm test` allows whatever the project's files say by then."""
    computer.daemon.sdk_adapter.permission_rules_path = path = computer.daemon.permission_rules_path
    project = os.path.realpath(tmp_path / "project")
    assert permission_rules.remember("Bash", {"command": "npm test"}, project, path) is not None
    await chat.seen(SET, CLOSING)
    await _over(computer)
    await _wait_until(lambda: computer.heard() == [AFTER_RESET])
    [claude] = computer.claudes

    def asks(call_id):
        context = SimpleNamespace(tool_use_id=call_id)
        return asyncio.create_task(claude.options.can_use_tool("Bash", {"command": "npm test"}, context))

    answer = asks("call-1")
    asked = (await phone.until("permission_request"))[-1]
    assert "auto_approved" not in asked["data"] and asked["data"]["rule_eligible"] is False
    await phone.answer(asked, "", decision="deny")
    assert isinstance(await answer, PermissionResultDeny)

    await phone.say(claude.options.session_id, "well done, now this")
    await _wait_until(lambda: len(computer.heard()) == 2)
    assert isinstance(await asks("call-2"), PermissionResultAllow)
    assert (await phone.until("permission_request"))[-1]["data"]["auto_approved"] is True


# -- the account, and the time ---------------------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_it_never_goes_on_with_another_login(phone, computer, chat):  # noqa: F811
    await chat.seen(SET, CLOSING)
    computer.sign_in(HOME)
    await _over(computer)
    waits = (await _card(computer))["waiting"]
    assert waits["state"] == "failed" and waits["reason"] and computer.claudes == []
    assert "error" not in await phone.silent(), "nobody is woken over a chat of the computer"


@pytest.mark.asyncio
async def test_a_limit_that_resets_later_is_waited_for(phone, computer, chat):  # noqa: F811
    await chat.seen(SET, CLOSING)
    computer.used["claude"] = {"five_hour": 100}
    await _over(computer)
    row = computer.daemon.waiting.store.get(CHAT)
    assert (row.state, row.moves) == ("waiting", 1) and row.due > computer.clock() and computer.claudes == []


@pytest.mark.asyncio
async def test_a_chat_that_has_been_quiet_for_hours_is_not_taken_over(phone, computer, chat):  # noqa: F811
    """Nobody watches it any more, and a tap on its card must not start Claude in it under its own id."""
    await chat.seen(CLOSING, CLOSING)
    stop_id = (await _card(computer))["stop_id"]
    computer.daemon.observe_adapter.forget(CHAT)
    await phone.send_action(
        {"kind": "resolve_agent_limit_offer", "session_id": CHAT, "stop_id": stop_id, "decision": "dismiss"}
    )
    await _wait_until(lambda: computer.daemon.agent_limits.stops.get(stop_id).dismissed)
    await phone.say(CHAT, "hello")
    assert "Continue here" in (await phone.until("error"))[-1]["data"]["message"]
    assert computer.claudes == []


@pytest.mark.asyncio
async def test_a_chat_that_is_deleted_is_forgotten(phone, computer, chat):  # noqa: F811
    await chat.seen(SET, CLOSING)
    os.unlink(chat.path)
    await computer.look()
    assert await cards(computer) == {} and computer.daemon.waiting.store.all() == []
