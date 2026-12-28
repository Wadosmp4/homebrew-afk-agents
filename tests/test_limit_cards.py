"""What a session can go on with when its account is near or at a limit or signed out (agent_limit_coordinator.py),
through the daemon and a real relay. Claude Code is played: a message with LIMIT in it is refused like the real one."""
from __future__ import annotations

import asyncio
import json
import sqlite3
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from claude_agent_sdk import AssistantMessage, RateLimitEvent, RateLimitInfo, ResultMessage, TextBlock

from companion import accounts_view, agent_usage
from companion.account_state import SIGNED_IN, SIGNED_OUT, AccountChecks, AccountState
from companion.agent_accounts import CLAUDE, CODEX
from companion.session_accounts import SessionAccounts
from companion.tests.test_daemon import (
    _wait_until,
    companion_token,  # noqa: F401 - fixture
    phone_token,  # noqa: F401 - fixture
    relay,  # noqa: F401 - fixture
)
from companion.tests.test_login_gate import HOME, OTHER, WORK, _Claude, login_file, phone  # noqa: F401
from companion.tests.test_session_accounts import _sign_in, _start, computer as _plain_computer  # noqa: F401

HOUR = 3600


def _result(refused=False, **more):
    return ResultMessage(
        subtype="success", duration_ms=1, duration_api_ms=1, is_error=refused, num_turns=1, session_id="s",
        **({"api_error_status": 429, "result": "You've hit your limit"} if refused else {}), **more,
    )


class Claude(_Claude):
    """Answers a message, or refuses it: LIMIT (the 5-hour one), OPUS (the weekly one of that model), EXPIRED."""

    computer = None

    async def _listen(self, prompt) -> None:
        async for message in prompt:
            said = message["message"]["content"]
            text = said if isinstance(said, str) else " ".join(b.get("text", "") for b in said)
            self.heard.append(said)
            self._write_its_transcript()
            if _Claude.busy:
                continue
            kind = next((k for k in ("LIMIT", "OPUS", "EXPIRED") if k in text), None) or self.computer.refuses(self)
            if kind is None:
                self.push(AssistantMessage(content=[TextBlock(text=f"Answer to {text[:20]}")], model="claude-opus-5-6"))
                self.push(_result())
                continue
            if kind != "EXPIRED":
                self.computer.reading(self, "seven_day_opus" if kind == "OPUS" else "five_hour", "rejected")
            error = "authentication_failed" if kind == "EXPIRED" else "rate_limit"
            self.push(AssistantMessage(content=[TextBlock(text="Refused")], model="<synthetic>", error=error))
            self.push(_result(refused=True))

    def _write_its_transcript(self) -> None:
        if self.options.fork_session:
            self.computer.write_chat(self.options.session_id, None)


class _Asked:
    """Claude Code started to be asked how much is used."""

    def __init__(self, computer, options):
        folder = options.env.get("CLAUDE_CONFIG_DIR")
        self._query = SimpleNamespace(_send_control_request=self._answer)
        self.name = Path(folder).name if folder else "claude"
        self._used = computer.used.get(self.name)
        self._now = computer.now
        computer.asked.append(self.name)

    async def connect(self):
        pass

    async def disconnect(self):
        pass

    async def _answer(self, request):
        assert request == {"subtype": "get_usage"}
        if self._used is None:
            return {"rate_limits_available": False, "rate_limits": None}
        at = time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime(self._now() + 5 * HOUR))
        return {"rate_limits": {name: {"utilization": used, "resets_at": at} for name, used in self._used.items()}}


@pytest.fixture
async def computer(_plain_computer, monkeypatch):  # noqa: F811
    it = _plain_computer
    it.used, it.asked, it.refusing, it.codex, it.now = {}, [], {}, AccountState(SIGNED_OUT), time.time
    it.refuses = lambda claude: it.refusing.get(Path(claude.options.env.get("CLAUDE_CONFIG_DIR", "claude")).name)

    def reading(claude, window, status, used=None, resets_in=2 * HOUR):
        info = {"status": status, "rateLimitType": window, "utilization": used, "resetsAt": int(it.now() + resets_in)}
        claude.push(RateLimitEvent(rate_limit_info=RateLimitInfo(
            status=status, resets_at=info["resetsAt"], rate_limit_type=window, utilization=used, raw=info,
        ), uuid="u", session_id="s"))

    it.reading = reading
    monkeypatch.setattr(Claude, "computer", it)
    it._client = lambda options: it.claudes.append(Claude(options)) or it.claudes[-1]
    it.daemon.sdk_adapter._client_factory = it._client
    monkeypatch.setattr(SessionAccounts, "_new_client", staticmethod(lambda options: _Asked(it, options)))

    async def codex(self):
        return it.codex

    monkeypatch.setattr(AccountChecks, "look_at_own_codex", codex)
    return it


def add(computer, name="Personal", login=HOME):
    """An added account that has been signed in to and looked at."""
    accounts = computer.daemon.accounts
    account = accounts.store.add(CLAUDE, name)
    if login is not None:
        _sign_in(account, login)
        accounts.store.note_looked_at(account.id)
    return account


async def stopped(phone, computer, account_id="claude", say="first LIMIT"):  # noqa: F811
    """A session of this account whose turn was stopped."""
    session_id = (await _start(phone, account_id))["session_id"]
    await phone.say(session_id, "hello")
    await phone.until("waiting_for_input")
    computer.write_chat(session_id, HOME if account_id == "claude-2" else WORK)
    await phone.say(session_id, say)
    await phone.until("agent_limit_offer")
    return session_id


async def cards(computer):
    limits = computer.daemon.agent_limits
    while limits._tasks:
        await asyncio.wait(limits._tasks)
        # A finished one leaves the set a moment later.
        await asyncio.sleep(0)
    return await limits.cards()


@pytest.mark.asyncio
async def test_a_limit_is_on_the_card_of_its_accounts_sessions_only(phone, computer):  # noqa: F811
    add(computer)
    other = (await _start(phone, "claude-2"))["session_id"]
    session_id = await stopped(phone, computer)
    card = (await cards(computer))[session_id]
    assert (card["stage"], card["stopped_by"], card["account_id"]) == ("stopped", "limit", "claude")
    assert [limit["type"] for limit in card["limits"]] == ["five_hour"] and card["resets_at"] == card["limits"][0]["resets_at"]
    assert other not in await cards(computer)
    # Another session of the same account, at rest: it is warned, with what could take over.
    computer.daemon.accounts.set_offers_at_limit(True)
    third = (await _start(phone, "claude"))["session_id"]
    assert (await cards(computer))[third]["stage"] == "near"


async def _ways(computer, session_id):
    card = (await cards(computer))[session_id]
    return [(way["account_id"], way["takes"]) for way in card["ways"]], card


@pytest.mark.asyncio
@pytest.mark.parametrize("offered", [True, False])
@pytest.mark.parametrize("codex", [SIGNED_IN, SIGNED_OUT])
async def test_who_can_take_over(phone, computer, offered, codex):  # noqa: F811
    add(computer)
    computer.daemon.accounts.set_offers_at_limit(offered)
    computer.codex = AccountState(codex)
    computer.used["claude-2"] = {"five_hour": 20, "seven_day": 45}
    ways, card = await _ways(computer, await stopped(phone, computer))
    assert ways == [
        *([("claude-2", "conversation")] if offered else []),
        *([("codex", "summary")] if codex == SIGNED_IN else []),
    ]
    assert card["others_not_offered"] is (not offered)
    if offered:
        assert card["ways"][0]["used_percent"] == 45, "its fullest window"


@pytest.mark.asyncio
async def test_the_one_with_the_most_room_comes_first_and_an_unknown_one_last(phone, computer):  # noqa: F811
    for name, login in (("A", HOME), ("B", OTHER), ("C", {**OTHER, "accountUuid": "acc-c"})):
        add(computer, name, login)
    computer.daemon.accounts.set_offers_at_limit(True)
    computer.used = {"claude-2": {"five_hour": 60}, "claude-4": {"five_hour": 10}}
    ways, _ = await _ways(computer, await stopped(phone, computer))
    assert [account_id for account_id, _ in ways] == ["claude-4", "claude-2", "claude-3"]


@pytest.mark.asyncio
async def test_what_the_card_says_when_nobody_can_take_over(phone, computer):  # noqa: F811
    full, out = add(computer, "Full"), add(computer, "Out", OTHER)
    _sign_in(out, OTHER)
    Path(out.folder, ".claude.json").unlink()
    computer.daemon.accounts.store.note_login(out.id, computer.daemon.accounts.store.get(full.id).login or _login(OTHER))
    computer.daemon.accounts.set_offers_at_limit(True)
    computer.used["claude-2"] = {"five_hour": 100}
    ways, card = await _ways(computer, await stopped(phone, computer))
    assert ways == [] and card["signed_out"] == ["claude-3"]
    assert [later["account_id"] for later in card["later"]] == ["claude-2"] and card["later"][0]["at"]


def _login(login):
    from companion.login_identity import Login

    return Login(login["accountUuid"], login["organizationUuid"], login["emailAddress"])


@pytest.mark.asyncio
async def test_alone_the_card_has_only_the_time(phone, computer):  # noqa: F811
    ways, card = await _ways(computer, await stopped(phone, computer))
    assert ways == card["later"] == card["signed_out"] == [] and card["others_not_offered"] is False
    assert card["resets_at"] is not None and card["other_model"] is None


@pytest.mark.asyncio
async def test_the_same_account_under_another_name_is_not_offered(phone, computer):  # noqa: F811
    add(computer, "Work", WORK)
    computer.daemon.accounts.set_offers_at_limit(True)
    session_id = await stopped(phone, computer, "claude-2")
    ways, _ = await _ways(computer, session_id)
    assert ways == []


@pytest.mark.asyncio
async def test_a_limit_of_one_model(phone, computer):  # noqa: F811
    add(computer)
    computer.daemon.accounts.set_offers_at_limit(True)
    computer.used["claude-2"] = {"five_hour": 5, "seven_day_opus": 100}
    session_id = await stopped(phone, computer, say="OPUS")
    ways, card = await _ways(computer, session_id)
    assert card["other_model"] == "sonnet"
    assert ways == [] and [later["account_id"] for later in card["later"]] == ["claude-2"], "its Opus is used up as well"


@pytest.mark.asyncio
async def test_without_pro_added_accounts_are_not_offered(phone, computer, monkeypatch):  # noqa: F811
    add(computer)
    computer.daemon.accounts.set_offers_at_limit(True)
    computer.codex = AccountState(SIGNED_IN)
    session_id = await stopped(phone, computer)
    monkeypatch.setattr(SessionAccounts, "included", lambda self: False)
    ways, _ = await _ways(computer, session_id)
    assert ways == [("codex", "summary")]


@pytest.mark.asyncio
async def test_a_warning_nobody_can_act_on_is_not_shown(phone, computer):  # noqa: F811
    session_id = (await _start(phone, "claude"))["session_id"]
    computer.reading(computer.claudes[0], "five_hour", "allowed_warning", 0.9)
    await phone.until("rate_limit")
    assert await cards(computer) == {} and "agent_limit_offer" not in await phone.silent()
    # The other agent is signed in to: now it is worth a card.
    computer.codex = AccountState(SIGNED_IN)
    card = (await cards(computer))[session_id]
    assert (card["stage"], [way["account_id"] for way in card["ways"]]) == ("near", ["codex"])


@pytest.mark.asyncio
async def test_not_now_near_a_limit_counts_for_all_sessions_until_one_is_stopped(phone, computer):  # noqa: F811
    computer.codex = AccountState(SIGNED_IN)
    one, two = (await _start(phone, "claude"))["session_id"], (await _start(phone, "claude"))["session_id"]
    computer.reading(computer.claudes[0], "five_hour", "allowed_warning", 0.9)
    await phone.until("agent_limit_offer")
    assert set(await cards(computer)) == {one, two}
    await phone.send_action({"kind": "resolve_agent_limit_offer", "session_id": one, "rate_limit_type": "five_hour", "decision": "dismiss"})
    await phone.until("agent_limit_offer_resolved")
    assert await cards(computer) == {}

    await phone.say(two, "LIMIT")
    await _wait_until(lambda: computer.daemon.agent_limits.stops.of_session(two) is not None)
    shown = await cards(computer)
    assert list(shown) == [two] and shown[two]["stage"] == "stopped" and not shown[two]["dismissed"]

    # "Not now" on a stopped one is kept, and can be taken back from the session's menu.
    for decision, dismissed in (("dismiss", True), ("show", False)):
        await phone.send_action({
            "kind": "resolve_agent_limit_offer", "session_id": two, "stop_id": shown[two]["stop_id"], "decision": decision,
        })
        await _wait_until(lambda want=dismissed: computer.daemon.agent_limits.stops.of_session(two).dismissed is want)


@pytest.mark.asyncio
async def test_not_now_is_over_when_the_limit_refuses_another_message(phone, computer):  # noqa: F811
    """With Pro the chat goes on by itself, and only its card has "Not this one"."""
    session_id = await stopped(phone, computer)
    stop_id = (await cards(computer))[session_id]["stop_id"]
    await phone.send_action(
        {"kind": "resolve_agent_limit_offer", "session_id": session_id, "stop_id": stop_id, "decision": "dismiss"}
    )
    await _wait_until(lambda: computer.daemon.agent_limits.stops.of_session(session_id).dismissed)
    first = computer.daemon.agent_limits.stops.of_session(session_id).at
    await phone.say(session_id, "one more LIMIT")
    await _wait_until(lambda: computer.daemon.agent_limits.stops.of_session(session_id).at > first)
    card = (await cards(computer))[session_id]
    assert (card["stop_id"], card["dismissed"], card["waiting"]["state"]) == (stop_id, False, "waiting")


@pytest.mark.asyncio
async def test_two_limits_make_one_card_with_the_later_time(phone, computer):  # noqa: F811
    session_id = (await _start(phone, "claude"))["session_id"]
    computer.reading(computer.claudes[0], "seven_day", "rejected", 1.0, resets_in=90 * HOUR)
    await phone.until("rate_limit")
    await phone.say(session_id, "LIMIT")
    await phone.until("agent_limit_offer")
    card = (await cards(computer))[session_id]
    assert {limit["type"] for limit in card["limits"]} == {"five_hour", "seven_day"}
    assert card["resets_at"] == next(limit["resets_at"] for limit in card["limits"] if limit["type"] == "seven_day")


@pytest.mark.asyncio
async def test_when_the_limit_has_reset_the_card_says_so_by_itself(phone, computer):  # noqa: F811
    session_id = await stopped(phone, computer)
    await cards(computer)
    limits = computer.daemon.agent_limits
    later = time.time() + 3 * HOUR
    limits._clock = limits.book._clock = limits.stops._clock = lambda: later
    await limits.tick()
    # An older phone's card leaves.
    assert (await phone.until("agent_limit_offer_resolved"))[-1]["data"]["resolution"] == "cleared"
    assert (await cards(computer))[session_id]["stage"] == "over"
    await limits.tick()
    assert "agent_limit_offer_resolved" not in await phone.silent(), "said once"


@pytest.mark.asyncio
async def test_a_stopped_session_is_still_known_after_a_restart(phone, computer):  # noqa: F811
    session_id = await stopped(phone, computer)
    before = (await cards(computer))[session_id]
    await computer.stop()
    await computer.start()
    after = (await cards(computer))[session_id]
    assert (after["stage"], after["stop_id"], after["resets_at"]) == ("stopped", before["stop_id"], before["resets_at"])


@pytest.mark.asyncio
async def test_a_session_that_answers_again_has_no_card(phone, computer):  # noqa: F811
    session_id = await stopped(phone, computer)
    await phone.say(session_id, "again")
    await phone.until("waiting_for_input")
    assert await cards(computer) == {}


@pytest.mark.asyncio
async def test_a_message_that_is_refused_again_keeps_the_same_stop(phone, computer):  # noqa: F811
    session_id = await stopped(phone, computer)
    before = (await cards(computer))[session_id]["stop_id"]
    await phone.say(session_id, "again LIMIT")
    await phone.until("error")
    assert (await cards(computer))[session_id]["stop_id"] == before


@pytest.mark.asyncio
async def test_paid_extra_usage_goes_on_and_stops_nothing(phone, computer):  # noqa: F811
    session_id = (await _start(phone, "claude"))["session_id"]
    computer.reading(computer.claudes[0], "five_hour", "rejected", 1.0)
    await phone.say(session_id, "hello")
    await phone.until("waiting_for_input")
    assert await cards(computer) == {} and computer.daemon.agent_limits.stops.all() == []


@pytest.mark.asyncio
async def test_a_sign_in_that_no_longer_holds(phone, computer):  # noqa: F811
    account = add(computer)
    session_id = await stopped(phone, computer, "claude-2", say="EXPIRED")
    card = (await cards(computer))[session_id]
    assert (card["stage"], card["stopped_by"], card["limits"]) == ("stopped", "signed_out", [])
    entry = next(e for e in (await computer.daemon.accounts_view.snapshot())["accounts"] if e["id"] == account.id)
    assert entry["status"] == "signed_out" and entry["sign_in_command"]
    # Its program goes on calling it signed in. Only a new sign-in, with another end, counts.
    Path(account.folder, "status.json").write_text(json.dumps(
        {"loggedIn": True, "authMethod": "claude.ai", "subscriptionType": "max", "loginExpiresAt": "2027-05-05"}
    ))
    assert (await cards(computer))[session_id]["stage"] == "over"


@pytest.mark.asyncio
async def test_only_the_sign_in_that_was_used_counts_as_refused(phone, computer, monkeypatch):  # noqa: F811
    account, accounts = add(computer), computer.daemon.accounts
    says = {"now": AccountState(SIGNED_OUT)}

    async def look(self, looked_at):
        return says["now"]

    def refused():
        return accounts.store.get(account.id).refused_sign_in

    monkeypatch.setattr(AccountChecks, "look", look)
    # The companion itself has refused a message, because nobody was signed in, and the person signs in right after.
    accounts.forget_state(account.id)
    assert (await accounts.state(account)).status == SIGNED_OUT
    says["now"] = AccountState(SIGNED_IN, ends_at="2028-01-01")
    await accounts.note_refused(account)
    assert refused() is None and (await accounts.state(account)).usable

    # The service refuses the one that was used, and the next one is there before that is written down.
    says["now"] = AccountState(SIGNED_IN, ends_at="2029-01-01")
    await accounts.note_refused(account)
    assert refused() == "2028-01-01" and (await accounts.state(account)).ends_at == "2029-01-01"

    # Without an end a new one could not be told from it, and the account would stay signed out for good.
    says["now"] = AccountState(SIGNED_IN)
    accounts.forget_state(account.id)
    await accounts.state(account)
    await accounts.note_refused(account)
    assert refused() == "2028-01-01"


@pytest.mark.asyncio
async def test_a_phone_that_looks_is_told_how_much_is_used(phone, computer, monkeypatch):  # noqa: F811
    monkeypatch.setattr(accounts_view, "AT_ONCE_SECONDS", 10)
    add(computer)
    computer.used = {"claude-2": {"five_hour": 30, "seven_day": 55}, "claude": None}
    await phone.send_action({"kind": "list_agent_accounts", "usage": True})
    entries = {e["id"]: e for e in (await phone.until("agent_accounts"))[-1]["data"]["accounts"]}
    assert not any(e["checking_usage"] for e in entries.values()), "whoever answers at once is not said to be asked"
    assert [(limit["type"], limit["used_percent"]) for limit in entries["claude-2"]["usage"]["limits"]] == [
        ("five_hour", 30), ("seven_day", 55),
    ]
    assert entries["claude-2"]["usage"]["read_at"] and entries["claude-2"]["limited_until"] is None
    assert entries["claude"]["usage"] is None, "not known is not nothing"
    asked = len(computer.asked)
    await phone.send_action({"kind": "list_agent_accounts", "usage": True})
    await phone.silent()
    assert computer.asked[asked:] == ["claude"], "an answer is used again for a minute"


@pytest.mark.asyncio
async def test_a_phone_sees_who_is_being_asked_and_each_answer_when_it_is_there(phone, computer, monkeypatch):  # noqa: F811
    add(computer)
    computer.used = {"claude-2": {"five_hour": 30}, "claude": {"five_hour": 60}}
    goes_on = {name: asyncio.Event() for name in ("claude", "claude-2", "closing")}
    answers, closed = _Asked._answer, []

    async def slowly(self, request):
        await goes_on[self.name].wait()
        return await answers(self, request)

    async def close(self):
        await goes_on["closing"].wait()
        closed.append(self.name)

    monkeypatch.setattr(_Asked, "_answer", slowly)
    monkeypatch.setattr(_Asked, "disconnect", close)

    async def seen():
        listed = (await phone.until("agent_accounts"))[-1]["data"]["accounts"]
        return {
            e["id"]: (e["checking_usage"], e["usage"] and e["usage"]["limits"][0]["used_percent"])
            for e in listed if e["agent"] == "claude_code"
        }

    await phone.send_action({"kind": "list_agent_accounts", "usage": True})
    assert await seen() == {"claude": (True, None), "claude-2": (True, None)}
    # A second look asks nobody again.
    await phone.send_action({"kind": "list_agent_accounts", "usage": True})
    assert await seen() == {"claude": (True, None), "claude-2": (True, None)}
    assert sorted(computer.asked) == ["claude", "claude-2"]

    goes_on["claude-2"].set()
    assert await seen() == {"claude": (True, None), "claude-2": (False, 30)}
    goes_on["claude"].set()
    assert await seen() == {"claude": (False, 60), "claude-2": (False, 30)}
    assert closed == [], "nobody waits for the program to close"
    goes_on["closing"].set()
    await _wait_until(lambda: sorted(closed) == ["claude", "claude-2"])
    await _wait_until(lambda: not computer.daemon.agent_limits.usage._started)


@pytest.mark.asyncio
@pytest.mark.parametrize("answered", [True, False])
async def test_a_companion_that_stops_leaves_no_question_behind(phone, computer, monkeypatch, answered):  # noqa: F811
    computer.used = {"claude": {"five_hour": 60}}
    closed, answers = [], _Asked._answer

    async def never(self, request):
        await asyncio.sleep(30)

    async def close(self):
        await asyncio.sleep(0.05)
        closed.append(self.name)

    monkeypatch.setattr(accounts_view, "AT_ONCE_SECONDS", 10 if answered else 0.01)
    monkeypatch.setattr(_Asked, "_answer", answers if answered else never)
    monkeypatch.setattr(_Asked, "disconnect", close)
    await phone.send_action({"kind": "list_agent_accounts", "usage": True})
    entry = (await phone.until("agent_accounts"))[-1]["data"]["accounts"][0]
    assert entry["checking_usage"] is not answered
    await computer.stop()
    assert closed == ["claude"], "its program has been closed in order"
    await computer.start()


@pytest.mark.asyncio
async def test_each_account_is_looked_at_once_for_a_phone_that_opens_the_list(phone, computer, monkeypatch):  # noqa: F811
    account = add(computer)
    looks, look, go_on = [], AccountChecks.look, asyncio.Event()

    async def slowly(self, looked_at):
        looks.append(looked_at.id)
        await go_on.wait()
        return await look(self, looked_at)

    monkeypatch.setattr(AccountChecks, "look", slowly)
    monkeypatch.setattr(accounts_view, "AT_ONCE_SECONDS", 0.01)
    accounts = computer.daemon.accounts
    accounts.forget_state(account.id)
    await phone.send_action({"kind": "list_agent_accounts", "usage": True})
    await _wait_until(lambda: accounts._look_at.get(account.id) is not None and computer.daemon.accounts_view._lock.locked())
    await asyncio.sleep(0.05)
    assert looks == [account.id]
    go_on.set()
    entry = {}
    while entry.get("checking_usage", True):
        entry = next(e for e in (await phone.until("agent_accounts"))[-1]["data"]["accounts"] if e["id"] == account.id)
    assert looks == [account.id] and entry["status"] == "signed_in"


@pytest.mark.asyncio
async def test_a_look_from_before_a_change_says_nothing_about_now(phone, computer, monkeypatch):  # noqa: F811
    account, accounts = add(computer), computer.daemon.accounts
    answers = []

    async def look(self, looked_at):
        answers.append(asyncio.get_running_loop().create_future())
        return await answers[-1]

    monkeypatch.setattr(AccountChecks, "look", look)
    accounts.forget_state(account.id)
    before = asyncio.create_task(accounts.state(account))
    await _wait_until(lambda: len(answers) == 1)
    accounts.forget_state(account.id)
    after, also_after = asyncio.create_task(accounts.state(account)), asyncio.create_task(accounts.state(account))
    await _wait_until(lambda: len(answers) == 2)
    # Whoever gives up leaves the answer to the others.
    also_after.cancel()
    answers[1].set_result(AccountState(SIGNED_IN, plan="now"))
    assert (await after).plan == "now"
    answers[0].set_result(AccountState(SIGNED_IN, plan="before"))
    assert (await before).plan == "before"
    assert (await accounts.state(account)).plan == "now" and len(answers) == 2

    # Asked for anew, it does not take the answer of a look that began before.
    accounts.forget_state(account.id)
    slow = asyncio.create_task(accounts.state(account))
    await _wait_until(lambda: len(answers) == 3)
    fresh = asyncio.create_task(accounts.state(account, fresh=True))
    await _wait_until(lambda: len(answers) == 4)
    await accounts.stop()
    assert await asyncio.gather(slow, fresh, return_exceptions=True) and not accounts._looks and not accounts._look_at
    assert slow.cancelled() and fresh.cancelled()


@pytest.mark.asyncio
async def test_a_look_from_before_the_sign_in_refuses_nobody(phone, computer, monkeypatch):  # noqa: F811
    account, accounts = add(computer), computer.daemon.accounts
    answers = []

    async def look(self, looked_at):
        answers.append(asyncio.get_running_loop().create_future())
        return await answers[-1]

    monkeypatch.setattr(AccountChecks, "look", look)
    accounts.forget_state(account.id)
    listing = asyncio.create_task(accounts.state(account))
    await _wait_until(lambda: len(answers) == 1)
    # The person signs in now and writes at once, while the list still looks.
    messages = [asyncio.create_task(accounts.state(account)) for _ in range(2)]
    await asyncio.sleep(0)
    answers[0].set_result(AccountState(SIGNED_OUT))
    assert (await listing).status == SIGNED_OUT
    await _wait_until(lambda: len(answers) == 2)
    answers[1].set_result(AccountState(SIGNED_IN))
    assert [state.status for state in await asyncio.gather(*messages)] == [SIGNED_IN, SIGNED_IN]
    assert len(answers) == 2, "and those two share the new look"


@pytest.mark.asyncio
async def test_a_list_that_could_not_be_made_is_made_again(phone, computer, monkeypatch):  # noqa: F811
    monkeypatch.setattr(accounts_view, "TRY_AGAIN_SECONDS", 0.01)
    view = computer.daemon.accounts_view
    snapshot, failures = view.snapshot, [sqlite3.OperationalError("database is locked")] * 2

    async def locked():
        if failures:
            raise failures.pop()
        return await snapshot()

    view._sent = None
    monkeypatch.setattr(view, "snapshot", locked)
    view.changed()
    assert (await phone.until("agent_accounts"))[-1]["data"]["accounts"] and not failures

    failures[:] = [sqlite3.OperationalError("database is locked")] * 100
    view.changed()
    await view._sending
    assert len(failures) == 100 - accounts_view.TRIES, "one that stays locked is let be"


@pytest.mark.asyncio
async def test_a_question_that_goes_wrong_ends_too(phone, computer, monkeypatch):  # noqa: F811
    async def broken(self):
        raise RuntimeError("no program")

    monkeypatch.setattr(accounts_view, "AT_ONCE_SECONDS", 10)
    monkeypatch.setattr(_Asked, "connect", broken)
    await phone.send_action({"kind": "list_agent_accounts", "usage": True})
    entry = (await phone.until("agent_accounts"))[-1]["data"]["accounts"][0]
    assert (entry["checking_usage"], entry["usage"]) == (False, None)


@pytest.mark.parametrize("answer", [None, [], {}, {"rate_limits": []}, {"rate_limits": {"five_hour": 5}}, {"rate_limits": {"five_hour": {"utilization": "x"}}}])
def test_an_answer_of_another_shape_is_not_known(answer):
    assert agent_usage.windows_of_answer(answer, 0) is None


@pytest.mark.asyncio
async def test_a_question_nobody_answers_is_given_up(monkeypatch):
    monkeypatch.setattr(agent_usage, "ANSWER_SECONDS", 0.05)

    async def silence(request):
        await asyncio.sleep(30)

    assert await agent_usage.ask_claude(SimpleNamespace(_query=SimpleNamespace(_send_control_request=silence))) is None
    assert await agent_usage.ask_claude(object()) is None


@pytest.mark.asyncio
async def test_a_codex_session_is_offered_claude(phone, computer):  # noqa: F811
    """The same way round for the other agent."""
    limits = computer.daemon.agent_limits
    account = computer.daemon.accounts.own(CODEX)
    limits.note_session("c1", account)
    limits.stops.note("c1", "limit", account.id, [])
    ways, card = await _ways(computer, "c1")
    assert card["agent"] == CODEX and ways == [("claude", "summary")] and card["resets_at"] is None


@pytest.mark.asyncio
async def test_an_answer_that_is_noted_slowly_does_not_undo_the_stop_after_it(phone, computer, monkeypatch):  # noqa: F811
    session_id = (await _start(phone, "claude"))["session_id"]
    limits = computer.daemon.agent_limits
    noted = limits._note_answer

    async def slowly(session_id):
        await asyncio.sleep(0.3)
        await noted(session_id)

    monkeypatch.setattr(limits, "_note_answer", slowly)
    await phone.say(session_id, "hello")
    await phone.until("waiting_for_input")
    await phone.say(session_id, "first LIMIT")
    await phone.until("agent_limit_offer")
    assert (await cards(computer))[session_id]["stage"] == "stopped"
    assert limits._latest == {}


@pytest.mark.asyncio
async def test_a_warning_the_account_itself_contradicts_is_over(phone, computer):  # noqa: F811
    add(computer)
    computer.daemon.accounts.set_offers_at_limit(True)
    session_id = (await _start(phone, "claude"))["session_id"]
    computer.reading(computer.claudes[0], "five_hour", "allowed_warning", 0.91)
    await phone.until("agent_limit_offer")
    assert (await cards(computer))[session_id]["stage"] == "near"
    # Asked later, it says that little is used: its window started over early.
    for used, shown in ((92, True), (4, False)):
        computer.used["claude"] = {"five_hour": used}
        limits = computer.daemon.agent_limits
        limits.usage._answered.clear()
        await limits.usage.ask(computer.daemon.accounts.get("claude"), fresh=True)
        assert (session_id in await cards(computer)) is shown
