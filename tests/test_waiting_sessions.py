"""A session goes on by itself after its usage limit has reset (waiting_sessions.py), through the daemon and a real relay.
Hours pass by a clock of the test's own."""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone

import pytest

from companion import daemon as daemon_module
from companion import waiting_sessions
from companion.session_accounts import SessionAccounts
from companion.stops import LIMIT, StopLimit
from companion.tests.test_daemon import (
    _simulate_ungraceful_restart,
    _wait_until,
    companion_token,  # noqa: F401 - fixture
    phone_token,  # noqa: F401 - fixture
    relay,  # noqa: F401 - fixture
)
from companion.tests.test_limit_cards import (
    HOUR,
    _Claude,
    _plain_computer,  # noqa: F401 - fixture
    add,
    cards,
    computer as _computer,  # noqa: F401 - fixture
    login_file,  # noqa: F401 - fixture
    phone,  # noqa: F401 - fixture
    stopped,
)
from companion.tests.test_login_gate import HOME
from companion.tests.test_session_accounts import _start
from companion.waiting_sessions import AFTER_RESET, WITH_ANOTHER_MODEL, KeepAwake


class _Clock:
    """The wall clock, as far ahead as the test says."""

    ahead = 0.0

    def __call__(self):
        return time.time() + self.ahead


class _Awake(KeepAwake):
    def __init__(self):
        super().__init__()
        self.needed = []

    def update(self, needed):
        self.needed.append(needed)


@pytest.fixture
async def computer(_computer, monkeypatch):  # noqa: F811
    # The test looks itself.
    monkeypatch.setattr(daemon_module, "LIMITS_CHECK_SECONDS", 3600)
    it = _computer
    it.clock, start = _Clock(), it.start
    it.now = it.clock

    def set_clock():
        daemon = it.daemon
        for part in (daemon.waiting, daemon.agent_limits, daemon.agent_limits.book, daemon.agent_limits.usage, daemon.agent_limits.stops):
            part._clock = it.clock
        it.awake = daemon.waiting._awake = _Awake()

    async def start_again():
        await start()
        daemon_sdk = it.daemon.sdk_adapter
        daemon_sdk._client_factory = it._client
        set_clock()

    async def sleep(hours):
        """Nothing looks at the clock meanwhile."""
        it.clock.ahead += hours * HOUR
        await it.daemon.agent_limits.tick()
        await it.daemon.waiting.tick()

    async def awake(minutes=3):
        """Looks every 20 seconds, as the daemon does."""
        for _ in range(int(minutes * 3)):
            it.clock.ahead += 20
            await it.daemon.agent_limits.tick()
            await it.daemon.waiting.tick()

    it.start, it.sleep, it.stay_awake = start_again, sleep, awake
    set_clock()
    return it


async def _waits(phone, computer, **more):  # noqa: F811
    session_id = await stopped(phone, computer, **more)
    stop_id = (await cards(computer))[session_id]["stop_id"]
    await phone.send_action({"kind": "continue_at_reset", "session_id": session_id, "stop_id": stop_id})
    said = (await phone.until("continue_at_reset"))[-1]["data"]
    assert said["state"] == "waiting" and said["until"] and said["stop_id"] == stop_id
    return session_id


async def _state(computer, session_id):
    card = (await cards(computer)).get(session_id)
    return card["waiting"] and card["waiting"]["state"] if card else None


@pytest.mark.asyncio
async def test_it_goes_on_once_after_the_reset(phone, computer):  # noqa: F811
    session_id = await _waits(phone, computer)
    assert await _state(computer, session_id) == "waiting"
    snapshot = await computer.daemon.accounts_view.snapshot()
    assert [entry["session_id"] for entry in snapshot["waiting"]] == [session_id]

    computer.clock.ahead += 2 * HOUR - 300
    await computer.stay_awake(4)
    assert computer.heard() == ["hello", "first LIMIT"], "not before the time"
    await computer.stay_awake(5)
    await _wait_until(lambda: computer.heard()[-1] == AFTER_RESET)
    assert (await phone.until("continue_at_reset"))[-1]["data"]["state"] == "done"
    await computer.stay_awake(10)
    assert computer.heard().count(AFTER_RESET) == 1
    assert session_id not in await cards(computer) and computer.daemon.waiting.store.all() == []


@pytest.mark.asyncio
async def test_a_restart_and_a_sleep_do_not_stop_it(phone, computer):  # noqa: F811
    session_id = await _waits(phone, computer)
    await computer.stop()
    await computer.start()
    assert await _state(computer, session_id) == "waiting"
    await computer.sleep(3.5)
    assert AFTER_RESET not in computer.heard(), "the lid may close again in a moment"
    await computer.stay_awake()
    await _wait_until(lambda: computer.heard()[-1] == AFTER_RESET)


@pytest.mark.asyncio
async def test_short_wakes_and_a_missing_network_use_nothing_up(phone, computer):  # noqa: F811
    session_id = await _waits(phone, computer)
    for _ in range(4):
        await computer.sleep(0.7)
        await computer.stay_awake(1)
    assert await _state(computer, session_id) == "waiting" and AFTER_RESET not in computer.heard()
    # Awake, and nothing can be reached: neither the relay nor the account.
    computer.used["claude"] = None
    ws, computer.daemon._active_ws = computer.daemon._active_ws, None
    before = len(computer.asked)
    await computer.stay_awake(6)
    assert computer.daemon.waiting.store.get(session_id).state == "waiting" and AFTER_RESET not in computer.heard()
    assert 1 <= len(computer.asked) - before <= 3, "each question starts a process"
    computer.daemon._active_ws = ws
    await computer.stay_awake(2.4)
    await _wait_until(lambda: computer.heard()[-1] == AFTER_RESET)


@pytest.mark.asyncio
async def test_a_reset_that_turns_out_later_is_waited_for(phone, computer):  # noqa: F811
    """The account was used somewhere else meanwhile."""
    session_id = await _waits(phone, computer)
    computer.used["claude"] = {"five_hour": 100}
    await computer.sleep(2.1)
    await computer.stay_awake()
    moved = (await phone.until("continue_at_reset"))[-1]["data"]
    assert moved["state"] == "waiting" and AFTER_RESET not in computer.heard()
    row = computer.daemon.waiting.store.get(session_id)
    assert row.moves == 1 and row.due > computer.clock()
    assert (await cards(computer))[session_id]["waiting"]["until"] == moved["until"]
    for _ in range(5):
        computer.clock.ahead += row.due - computer.clock() + 100
        await computer.stay_awake()
        row = computer.daemon.waiting.store.get(session_id)
    assert row.state == "failed" and "too often" in row.reason
    assert "did not go on by itself" in (await phone.until("error"))[-1]["data"]["message"]


@pytest.mark.asyncio
async def test_refused_again_it_waits_for_the_new_time(phone, computer):  # noqa: F811
    session_id = await _waits(phone, computer)
    computer.used["claude"] = None  # and the account does not say so before
    computer.refusing["claude"] = "LIMIT"
    await computer.sleep(2.1)
    await computer.stay_awake()
    await _wait_until(lambda: computer.daemon.waiting.store.get(session_id).moves == 1)
    row = computer.daemon.waiting.store.get(session_id)
    assert row.state == "waiting" and computer.heard().count(AFTER_RESET) == 1


@pytest.mark.asyncio
async def test_a_message_the_limit_refuses_leaves_it_waiting_and_an_answered_one_does_not(phone, computer):  # noqa: F811
    session_id = await _waits(phone, computer)
    await phone.say(session_id, "one more thing LIMIT")
    await phone.until("error")
    await cards(computer)
    assert await _state(computer, session_id) == "waiting" and computer.daemon.waiting.store.get(session_id).moves == 0
    await phone.say(session_id, "never mind")
    # The refused message has set the time once more, and the phone may hear of that only now.
    while (await phone.until("continue_at_reset"))[-1]["data"]["state"] != "dropped":
        pass
    await computer.sleep(3)
    await computer.stay_awake()
    assert AFTER_RESET not in computer.heard()


@pytest.mark.asyncio
@pytest.mark.parametrize("how", ["cancel", "end", "hand over", "vs code"])
async def test_what_else_ends_the_waiting(phone, computer, how):  # noqa: F811
    add(computer)
    session_id = await _waits(phone, computer)
    if how == "vs code":
        later = datetime.fromtimestamp(time.time() + 60, timezone.utc).isoformat()
        with open(computer.projects / "repo" / f"{session_id}.jsonl", "a") as f:
            f.write(json.dumps({"type": "assistant", "timestamp": later, "message": {"content": []}}) + "\n")
        await computer.sleep(3)
        await computer.stay_awake()
    else:
        await phone.send_action({
            "cancel": {"kind": "cancel_continue", "session_id": session_id},
            "end": {"kind": "end_session", "session_id": session_id},
            "hand over": {"kind": "hand_over", "session_id": session_id, "account_id": "claude-2"},
        }[how])
    ended = (await phone.until("continue_at_reset"))[-1]["data"]
    assert ended["state"] == ("cancelled" if how == "cancel" else "dropped")
    await computer.sleep(3)
    await computer.stay_awake()
    assert AFTER_RESET not in computer.heard() and computer.daemon.waiting.store.all() == []


@pytest.mark.asyncio
async def test_what_keeps_it_from_going_on_is_said(phone, computer, monkeypatch):  # noqa: F811
    session_id = await _waits(phone, computer)
    computer.sign_in(HOME)
    await computer.sleep(3)
    await computer.stay_awake()
    assert (await phone.until("continue_at_reset"))[-1]["data"]["state"] == "failed"
    told = (await phone.until("error"))[-1]["data"]["message"]
    assert "did not go on by itself" in told and "me@home.example" in told
    assert await _state(computer, session_id) == "failed" and AFTER_RESET not in computer.heard()


@pytest.mark.asyncio
@pytest.mark.parametrize("what, said", [("signed out", "is signed out"), ("removed", "was removed"), ("free", "part of Pro")])
async def test_an_added_account_that_is_gone_by_then(phone, computer, monkeypatch, what, said):  # noqa: F811
    account = add(computer)
    session_id = await _waits(phone, computer, account_id=account.id)
    if what == "signed out":
        (computer.tmp_path / "agent-accounts" / account.id / ".claude.json").unlink()
    elif what == "removed":
        computer.daemon.accounts.store.remove(account.id)
    else:
        monkeypatch.setattr(SessionAccounts, "included", lambda self: False)
    await computer.sleep(3)
    await computer.stay_awake()
    row = computer.daemon.waiting.store.get(session_id)
    assert row.state == "failed" and said in row.reason and AFTER_RESET not in computer.heard()


@pytest.mark.asyncio
async def test_without_pro_the_own_login_waits_for_nothing_either(phone, computer, monkeypatch):  # noqa: F811
    session_id = await _waits(phone, computer)
    monkeypatch.setattr(SessionAccounts, "included", lambda self: False)
    await computer.sleep(3)
    await computer.stay_awake()
    row = computer.daemon.waiting.store.get(session_id)
    assert (row.state, row.reason) == ("failed", "Continuing by itself is part of Pro.") and AFTER_RESET not in computer.heard()


@pytest.mark.asyncio
async def test_what_nobody_looked_at_in_a_month_is_forgotten(phone, computer):  # noqa: F811
    session_id = await _waits(phone, computer)
    waiting, stops = computer.daemon.waiting, computer.daemon.agent_limits.stops
    waiting.store.put(waiting_sessions._with(waiting.store.get(session_id), state="failed"))
    for days, kept in ((29, True), (31, False)):
        now = time.time() + days * 24 * HOUR
        computer.daemon.handovers.sweep(now)
        waiting.sweep(now)
        assert (stops.of_session(session_id) is not None, waiting.store.get(session_id) is not None) == (kept, kept)
    assert await cards(computer) == {}


@pytest.mark.asyncio
async def test_a_chat_that_cannot_be_opened_is_told_at_the_next_connection(phone, computer):  # noqa: F811
    session_id = await _waits(phone, computer)
    await _simulate_ungraceful_restart(computer.daemon, session_id)
    (computer.projects / "repo" / f"{session_id}.jsonl").unlink()
    computer.used["claude"] = {"five_hour": 3}
    ws, computer.daemon._active_ws = computer.daemon._active_ws, None
    await computer.sleep(3)
    await computer.stay_awake()
    assert computer.daemon.waiting.store.get(session_id).state == "failed"
    computer.daemon._active_ws = ws
    await computer.daemon.waiting.tell_what_is_left()
    assert "could not be opened" in (await phone.until("error"))[-1]["data"]["message"]


@pytest.mark.asyncio
async def test_too_late_it_asks(phone, computer):  # noqa: F811
    session_id = await _waits(phone, computer)
    await computer.sleep(15)
    await computer.stay_awake()
    assert (await phone.until("continue_at_reset"))[-1]["data"]["state"] == "asks"
    assert await _state(computer, session_id) == "asks" and AFTER_RESET not in computer.heard()
    stop_id = (await cards(computer))[session_id]["stop_id"]
    await phone.send_action({"kind": "continue_now", "session_id": session_id, "stop_id": stop_id})
    await _wait_until(lambda: computer.heard()[-1] == AFTER_RESET)


@pytest.mark.asyncio
@pytest.mark.parametrize("arrived", [True, False])
async def test_a_restart_while_the_message_was_on_its_way(phone, computer, monkeypatch, arrived):  # noqa: F811
    session_id = await _waits(phone, computer)
    monkeypatch.setattr(_Claude, "busy", True)
    await computer.sleep(2.1)
    await computer.stay_awake()
    await _wait_until(lambda: computer.heard()[-1] == AFTER_RESET)
    row = computer.daemon.waiting.store.get(session_id)
    assert row.state == "sent"
    if arrived:
        at = datetime.fromtimestamp(row.sent_at, timezone.utc).isoformat()
        with open(computer.projects / "repo" / f"{session_id}.jsonl", "a") as f:
            f.write(json.dumps({"type": "user", "timestamp": at, "message": {"role": "user", "content": AFTER_RESET}}) + "\n")
    else:
        # Something older is in it, and this is not.
        at = datetime.fromtimestamp(time.time() - 60, timezone.utc).isoformat()
        with open(computer.projects / "repo" / f"{session_id}.jsonl", "a") as f:
            f.write(json.dumps({"type": "user", "timestamp": at, "message": {"role": "user", "content": "hello"}}) + "\n")
    monkeypatch.setattr(_Claude, "busy", False)
    await computer.stop()
    await computer.start()
    await computer.stay_awake(5)
    assert computer.heard().count(AFTER_RESET) == (1 if arrived else 2)


@pytest.mark.asyncio
async def test_other_failures_are_tried_three_times(phone, computer):  # noqa: F811
    session_id = await _waits(phone, computer)
    waiting, pauses = computer.daemon.waiting, []
    for failures in (1, 2, 3):
        waiting.store.put(waiting_sessions._with(waiting.store.get(session_id), state="sent"))
        await waiting.note_failed(session_id)
        row = waiting.store.get(session_id)
        assert (row.state, row.failures) == ("waiting", failures)
        pauses.append(round(row.not_before - computer.clock()))
    assert pauses == [60, 300, 900], "an outage of a few minutes does not use them up"
    waiting.store.put(waiting_sessions._with(waiting.store.get(session_id), state="sent"))
    await waiting.note_failed(session_id)
    assert waiting.store.get(session_id).state == "failed"


@pytest.mark.asyncio
async def test_a_session_that_does_not_take_the_message_is_tried_again(phone, computer, monkeypatch):  # noqa: F811
    session_id = await _waits(phone, computer)

    async def fails(*args):
        raise RuntimeError("gone")

    with monkeypatch.context() as patched:
        patched.setattr(computer.daemon, "send_to_session", fails)
        await computer.sleep(2.1)
        await computer.stay_awake(2.4)
    row = computer.daemon.waiting.store.get(session_id)
    assert (row.state, row.failures, row.sent_at) == ("waiting", 1, None)
    await computer.stay_awake(1.4)
    await _wait_until(lambda: computer.heard()[-1] == AFTER_RESET)


@pytest.mark.asyncio
async def test_a_second_tap_on_continue_sends_nothing_twice(phone, computer, monkeypatch):  # noqa: F811
    session_id = await stopped(phone, computer)
    stop_id = (await cards(computer))[session_id]["stop_id"]
    computer.clock.ahead += 3 * HOUR
    monkeypatch.setattr(_Claude, "busy", True)
    for _ in range(2):
        await phone.send_action({"kind": "continue_now", "session_id": session_id, "stop_id": stop_id})
        await _wait_until(lambda: computer.heard()[-1] == AFTER_RESET)
        assert await phone.silent(0.2) is not None
    assert computer.heard().count(AFTER_RESET) == 1


@pytest.mark.asyncio
async def test_two_sessions_of_one_account_go_on_one_after_the_other(phone, computer):  # noqa: F811
    await _waits(phone, computer)
    await _waits(phone, computer)
    await computer.sleep(2.1)
    computer.clock.ahead += 40
    await computer.daemon.waiting.tick()
    computer.clock.ahead += 40
    await computer.daemon.waiting.tick()
    computer.clock.ahead += 40
    await computer.daemon.waiting.tick()
    await _wait_until(lambda: computer.heard().count(AFTER_RESET) == 1)
    computer.clock.ahead += 20
    await computer.daemon.waiting.tick()
    await _wait_until(lambda: computer.heard().count(AFTER_RESET) == 2)


@pytest.mark.asyncio
async def test_a_tap_that_comes_too_late_or_cannot_be_done(phone, computer, monkeypatch):  # noqa: F811
    session_id = await stopped(phone, computer)
    stop_id = (await cards(computer))[session_id]["stop_id"]

    async def tap(**more):
        await phone.send_action({"kind": "continue_at_reset", "session_id": session_id, "stop_id": stop_id, **more})
        return (await phone.until("continue_at_reset"))[-1]["data"]

    assert (await tap(stop_id="another"))["code"] == "went_on"
    # Twice is once.
    assert (await tap())["until"] == (await tap())["until"] and len(computer.daemon.waiting.store.all()) == 1
    computer.daemon.waiting.store.drop(session_id)
    monkeypatch.setattr(SessionAccounts, "included", lambda self: False)
    refused = await tap()
    assert (refused["state"], refused["code"]) == ("refused", "pro")
    monkeypatch.setattr(SessionAccounts, "included", lambda self: True)
    computer.daemon.agent_limits.stops.set_limits(stop_id, [StopLimit("usage_limit", None)])
    computer.daemon.agent_limits.book._windows.clear()
    assert "not known when" in (await tap())["reason"]
    assert computer.daemon.agent_limits.stops.get(stop_id).kind == LIMIT


@pytest.mark.asyncio
async def test_going_on_with_another_model(phone, computer, monkeypatch):  # noqa: F811
    session_id = await stopped(phone, computer, say="OPUS")
    card = (await cards(computer))[session_id]
    go_on = {"kind": "continue_now", "session_id": session_id, "stop_id": card["stop_id"], "model": card["other_model"]}

    async def fails(*args):
        return False

    with monkeypatch.context() as patched:
        patched.setattr(computer.daemon, "change_model", fails)
        await phone.send_action(go_on)
        refused = (await phone.until("continue_at_reset"))[-1]["data"]
    assert refused["state"] == "refused" and WITH_ANOTHER_MODEL not in computer.heard()
    await phone.send_action(go_on)
    await _wait_until(lambda: computer.heard()[-1] == WITH_ANOTHER_MODEL)
    assert computer.claudes[-1].model == "sonnet" and computer.row(session_id).model == "sonnet"


@pytest.mark.asyncio
async def test_the_mac_is_kept_awake_only_for_a_reset_that_is_near(phone, computer):  # noqa: F811
    session_id = (await _start(phone, "claude"))["session_id"]
    computer.reading(computer.claudes[0], "seven_day", "rejected", 1.0, resets_in=70 * HOUR)
    await phone.until("rate_limit")
    await phone.say(session_id, "LIMIT")
    await phone.until("agent_limit_offer")
    stop_id = (await cards(computer))[session_id]["stop_id"]
    await phone.send_action({"kind": "continue_at_reset", "session_id": session_id, "stop_id": stop_id})
    await phone.until("continue_at_reset")
    await computer.stay_awake(1)
    assert computer.awake.needed[-1] is False
    computer.clock.ahead += 60 * HOUR
    await computer.stay_awake(1)
    assert computer.awake.needed[-1] is True
    computer.daemon.waiting.store.drop(session_id)
    await computer.stay_awake(1)
    assert computer.awake.needed[-1] is False


def test_keeping_a_mac_awake_ends_with_the_need_for_it(monkeypatch):
    started = []

    class _Process:
        def __init__(self, command, **more):
            started.append(command)
            self.running = True

        def poll(self):
            return None if self.running else 0

        def terminate(self):
            self.running = False

        def wait(self):
            return 0

    monkeypatch.setattr(waiting_sessions.subprocess, "Popen", _Process)
    monkeypatch.setattr(sys, "platform", "darwin")
    awake = KeepAwake()
    awake.update(False)
    awake.update(True)
    awake.update(True)
    assert len(started) == 1 and started[0][:3] == [waiting_sessions.CAFFEINATE, "-s", "-w"]
    process = awake._process
    awake.update(False)
    assert not process.running and awake._process is None
    monkeypatch.setattr(sys, "platform", "linux")
    awake.update(True)
    assert len(started) == 1
