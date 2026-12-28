"""Handing a session over to another account (handover.py), through the daemon and a real relay. Claude Code is played
as in test_limit_cards.py; it files a transcript for a forked chat with the first message, as the real one does."""
from __future__ import annotations

import asyncio
import json
import stat
import time
from datetime import datetime, timezone
from pathlib import Path

import pytest
from claude_agent_sdk import TaskStartedMessage

from companion.account_state import SIGNED_IN, AccountState
from companion.adapters.cli_support import SessionStartError
from companion.agent_accounts import CLAUDE
from companion.handover import Handovers, instruction
from companion.session_accounts import SessionAccounts
from companion.stops import HANDOVER, LIMIT, SIGNED_OUT
from companion.tests.test_daemon import (
    _simulate_ungraceful_restart,
    _wait_until,
    companion_token,  # noqa: F401 - fixture
    phone_token,  # noqa: F401 - fixture
    relay,  # noqa: F401 - fixture
)
from companion.tests.test_limit_cards import (
    OTHER,
    Claude,
    _Claude,
    _plain_computer,  # noqa: F401 - fixture
    _result,
    add,
    cards,
    computer,  # noqa: F401 - fixture
    login_file,  # noqa: F401 - fixture
    phone,  # noqa: F401 - fixture
    stopped,
)
from companion.tests.test_session_accounts import _start


async def _hand_over(phone, session_id, account_id="claude-2", **more):  # noqa: F811
    await phone.send_action({"kind": "hand_over", "session_id": session_id, "account_id": account_id, **more})
    return (await phone.until("agent_handoff_result"))[-1]["data"]


async def _origin(phone, seen):  # noqa: F811
    """What the new chat says of itself. Events of two sessions come in any order."""
    new_id = seen[-1]["data"]["new_session_id"]
    while not (said := [e for e in seen if e["type"] == "continued_from" and e["session_id"] == new_id]):
        seen = [*seen, *await phone.until("continued_from")]
    return said[0]["data"]


async def _stopped_and_card(phone, computer, **more):  # noqa: F811
    session_id = await stopped(phone, computer, **more)
    return session_id, (await cards(computer))[session_id]["stop_id"]


async def _a_chat(phone, computer):  # noqa: F811
    session_id = (await _start(phone, "claude"))["session_id"]
    await phone.say(session_id, "hello")
    await phone.until("waiting_for_input")
    computer.write_chat(session_id, None)
    return session_id


def _transcript(computer, session_id) -> Path:  # noqa: F811
    return computer.projects / "repo" / f"{session_id}.jsonl"


@pytest.mark.asyncio
async def test_a_stopped_session_goes_on_in_a_new_chat_with_everything_said(phone, computer):  # noqa: F811
    account = add(computer)
    session_id, stop_id = await _stopped_and_card(phone, computer)
    before = _transcript(computer, session_id).read_text()
    result = await _hand_over(phone, session_id, stop_id=stop_id, request_id="r1")
    assert (result["ok"], result["agent"], result["account_id"], result["stop_id"], result["request_id"]) == (
        True, CLAUDE, account.id, stop_id, "r1",
    )
    new_id = result["new_session_id"]
    options = computer.claudes[-1].options
    assert options.env["CLAUDE_CONFIG_DIR"] == account.folder
    assert options.fork_session is True and options.session_id == new_id and options.resume.endswith(f"{new_id}.jsonl")
    # It goes on by itself, told why and not to do anything twice.
    await _wait_until(lambda: computer.claudes[-1].heard == [instruction(LIMIT)])
    assert "usage limit" in instruction(LIMIT) and "Do not repeat" in instruction(LIMIT)

    await _wait_until(lambda: computer.daemon.agent_limits.stops.get(stop_id).accepted)
    card = (await cards(computer))[session_id]
    assert card["stage"] == "handed_over" and card["handed_to"] == {"session_id": new_id, "account_id": account.id}
    assert _transcript(computer, session_id).read_text() == before, "the old chat is as it was"
    assert computer.row(new_id).origin == session_id and computer.row(new_id).account == account.id
    assert not list(computer.daemon.handovers.copies.glob("*")), "the copy is not needed any more"


@pytest.mark.asyncio
async def test_the_new_chat_says_where_it_comes_from(phone, computer):  # noqa: F811
    add(computer)
    session_id = await _a_chat(phone, computer)
    await phone.send_action({"kind": "hand_over", "session_id": session_id, "account_id": "claude-2"})
    seen = await phone.until("agent_handoff_result")
    assert await _origin(phone, seen) == {
        "origin_session_id": session_id, "agent": CLAUDE, "account_id": "claude", "account_name": "Computer's login",
        "takes": "conversation", "missing_model": None,
    }


@pytest.mark.asyncio
async def test_a_session_at_rest_waits_for_the_next_message_and_what_is_said_later_stays_out(phone, computer):  # noqa: F811
    add(computer)
    session_id = await _a_chat(phone, computer)
    await _simulate_ungraceful_restart(computer.daemon, session_id)
    started = len(computer.claudes)
    result = await _hand_over(phone, session_id)
    new_id = result["new_session_id"]
    assert len(computer.claudes) == started + 1, "the old one was not woken for it"
    assert computer.claudes[-1].heard == []

    copy = Path(computer.claudes[-1].options.resume)
    assert stat.S_IMODE(copy.stat().st_mode) == 0o600 and stat.S_IMODE(copy.parent.stat().st_mode) == 0o700
    with open(_transcript(computer, session_id), "a") as f:
        f.write(json.dumps({"type": "user", "message": {"role": "user", "content": "said later"}}) + "\n")
    assert "said later" not in copy.read_text()

    # Until it has a conversation of its own, the phone reads the one it was given.
    await phone.send_action({"kind": "read_session_history", "session_id": new_id})
    history = (await phone.until("session_history"))[-1]["data"]
    assert [event["data"].get("text") for event in history["events"]] == ["hi"]

    await phone.say(new_id, "go on")
    await _wait_until(lambda: computer.claudes[-1].heard == ["go on"])
    await _wait_until(lambda: not copy.exists())


@pytest.mark.asyncio
async def test_a_restart_before_the_first_message_begins_from_the_copy_again(phone, computer):  # noqa: F811
    add(computer)
    session_id = await _a_chat(phone, computer)
    new_id = (await _hand_over(phone, session_id))["new_session_id"]
    await computer.stop()
    await computer.start()
    await phone.say(new_id, "go on")
    await _wait_until(lambda: computer.claudes[-1].heard == ["go on"])
    options = computer.claudes[-1].options
    assert options.fork_session and options.session_id == new_id and options.resume.endswith(f"{new_id}.jsonl")
    await phone.until("waiting_for_input")
    await computer.stop()
    await computer.start()
    await phone.say(new_id, "more")
    await _wait_until(lambda: computer.claudes[-1].heard == ["more"])
    assert computer.claudes[-1].options.resume == new_id and not computer.claudes[-1].options.fork_session


@pytest.mark.asyncio
async def test_a_working_session_is_stopped_with_all_it_started(phone, computer, monkeypatch):  # noqa: F811
    add(computer)
    session_id = await _a_chat(phone, computer)
    old = computer.claudes[-1]
    monkeypatch.setattr(_Claude, "busy", True)
    await phone.say(session_id, "long work")
    await phone.until("user_message")
    old.push(TaskStartedMessage(
        subtype="task_started", data={}, task_id="build", description="Build", uuid="u", session_id="s", tool_use_id=None,
    ))
    await phone.until("task_update")

    async def interrupt():
        old.interrupted = True
        old.push(_result(terminal_reason="aborted_tools"))

    async def stop_task(task_id):
        from claude_agent_sdk import TaskNotificationMessage

        old.stopped = task_id
        old.push(TaskNotificationMessage(
            subtype="task_notification", data={}, task_id=task_id, status="stopped", output_file="", summary="", uuid="u",
            session_id="s", tool_use_id=None, usage=None,
        ))

    old.interrupt, old.stop_task = interrupt, stop_task
    monkeypatch.setattr(_Claude, "busy", False)
    result = await _hand_over(phone, session_id)
    assert result["ok"] and old.interrupted and old.stopped == "build"
    assert old.disconnected, "a background command that ends later cannot wake it"
    await _wait_until(lambda: computer.claudes[-1].heard == [instruction(HANDOVER)])
    assert computer.row(session_id).status == "active", "it can be continued on its own account"


@pytest.mark.asyncio
async def test_one_stop_makes_one_new_chat(phone, computer):  # noqa: F811
    """Two phones, two targets, and a restart between them."""
    add(computer), add(computer, "Third", OTHER)
    session_id, stop_id = await _stopped_and_card(phone, computer)
    tap = {"kind": "hand_over", "session_id": session_id, "stop_id": stop_id}
    await phone.send_action({**tap, "account_id": "claude-2"})
    await phone.send_action({**tap, "account_id": "claude-3"})
    results = [(await phone.until("agent_handoff_result"))[-1]["data"] for _ in range(2)]
    assert len({result["new_session_id"] for result in results}) == 1 and all(result["ok"] for result in results)
    started = len(computer.claudes)
    await computer.stop()
    await computer.start()
    again = await _hand_over(phone, session_id, "claude-3", stop_id=stop_id)
    assert again["new_session_id"] == results[0]["new_session_id"] and len(computer.claudes) == started


@pytest.mark.asyncio
async def test_a_tap_that_arrives_twice_without_a_card_counts_once(phone, computer):  # noqa: F811
    add(computer)
    session_id = await _a_chat(phone, computer)
    first = await _hand_over(phone, session_id, request_id="r1")
    assert (await _hand_over(phone, session_id, request_id="r1"))["new_session_id"] == first["new_session_id"]
    # Handed over once more on purpose, at rest.
    assert (await _hand_over(phone, session_id, request_id="r2"))["new_session_id"] != first["new_session_id"]


@pytest.mark.asyncio
@pytest.mark.parametrize("where", ["here", "in VS Code"])
async def test_a_late_tap_starts_nothing_when_the_chat_has_gone_on(phone, computer, where):  # noqa: F811
    add(computer)
    session_id, stop_id = await _stopped_and_card(phone, computer)
    if where == "here":
        await phone.say(session_id, "again")
        await phone.until("waiting_for_input")
        await cards(computer)
    else:
        later = datetime.fromtimestamp(time.time() + 60, timezone.utc).isoformat()
        with open(_transcript(computer, session_id), "a") as f:
            f.write(json.dumps({"type": "assistant", "timestamp": later, "message": {"content": []}}) + "\n")
    started = len(computer.claudes)
    result = await _hand_over(phone, session_id, stop_id=stop_id)
    assert (result["ok"], result["code"]) == (False, "went_on") and len(computer.claudes) == started


@pytest.mark.asyncio
async def test_a_target_that_cannot_take_over_leaves_the_work_alone(phone, computer, monkeypatch):  # noqa: F811
    out, full = add(computer, "Out"), add(computer, "Full", OTHER)
    Path(out.folder, ".claude.json").unlink()
    computer.used["claude-3"] = {"five_hour": 100}
    session_id = await _a_chat(phone, computer)
    monkeypatch.setattr(_Claude, "busy", True)
    await phone.say(session_id, "long work")
    await phone.until("user_message")
    old, started = computer.claudes[-1], len(computer.claudes)
    for account_id, code in (
        (out.id, "new"), (full.id, "at_limit"), ("claude", None), ("claude-9", "removed"), (None, "removed"),
    ):
        result = await _hand_over(phone, session_id, account_id)
        assert (result["ok"], result["code"]) == (False, code), result
    monkeypatch.setattr(SessionAccounts, "included", lambda self: False)
    assert (await _hand_over(phone, session_id, full.id))["code"] == "pro"
    assert not old.interrupted and not old.disconnected and len(computer.claudes) == started


@pytest.mark.asyncio
async def test_a_message_an_expired_sign_in_left_unanswered_is_answered_in_the_new_chat(phone, computer):  # noqa: F811
    add(computer), add(computer, "Third", OTHER)
    session_id = await stopped(phone, computer, "claude-2", say="EXPIRED please")
    stop_id = (await cards(computer))[session_id]["stop_id"]
    assert (await _hand_over(phone, session_id, "claude-3", stop_id=stop_id))["ok"]
    await _wait_until(lambda: computer.claudes[-1].heard == [instruction(SIGNED_OUT)])


@pytest.mark.asyncio
async def test_a_target_that_is_refused_itself_frees_the_stop_for_another(phone, computer):  # noqa: F811
    add(computer), add(computer, "Third", OTHER)
    computer.refusing["claude-2"] = "LIMIT"
    session_id, stop_id = await _stopped_and_card(phone, computer)
    results = [await _hand_over(phone, session_id, stop_id=stop_id)]
    told = (await phone.until("agent_handoff_result"))[-1]
    # The refusal can be quicker than the word that it was handed over.
    first, refused = sorted([*results, told["data"]], key=lambda result: not result["ok"])
    assert first["ok"] and not refused["ok"]
    assert told["session_id"] == session_id and refused["code"] == "at_limit"
    assert "“Personal” is at its limit too" in refused["reason"]
    assert (await cards(computer))[session_id]["handed_to"] is None
    second = await _hand_over(phone, session_id, "claude-3", stop_id=stop_id)
    assert second["ok"] and second["new_session_id"] != first["new_session_id"]


def _refuses(monkeypatch, said):
    connect = Claude.connect

    async def refuse(self, prompt=None):
        if self.options.fork_session:
            raise SessionStartError(said)
        await connect(self, prompt)

    monkeypatch.setattr(Claude, "connect", refuse)


@pytest.mark.asyncio
async def test_a_company_that_keeps_its_conversations(phone, computer, monkeypatch):  # noqa: F811
    from companion.tests.test_login_gate import WORK

    add(computer)
    computer.codex = AccountState(SIGNED_IN)
    computer.daemon.accounts.set_offers_at_limit(True)
    session_id, stop_id = await _stopped_and_card(phone, computer)
    computer.write_chat(session_id, WORK)
    _refuses(monkeypatch, "Your organization's admins do not allow this session to continue with another account.")
    result = await _hand_over(phone, session_id, stop_id=stop_id)
    assert (result["ok"], result["code"]) == (False, "offer_summary") and "do not allow" in result["reason"]
    await computer.stop()
    await computer.start()
    computer.daemon.sdk_adapter._client_factory = computer._client
    assert (await cards(computer))[session_id]["ways"] == [], "neither the private account nor the other agent"
    for account_id in ("claude-2", "codex"):
        result = await _hand_over(phone, session_id, account_id, stop_id=stop_id, summary=True)
        assert (result["ok"], result["code"]) == (False, "company")
    assert not list(computer.daemon.handovers.copies.glob("*"))


@pytest.mark.asyncio
async def test_a_refusal_nobody_expected_sends_a_summary_only_when_told_to(phone, computer, monkeypatch):  # noqa: F811
    add(computer)
    session_id, stop_id = await _stopped_and_card(phone, computer)
    _refuses(monkeypatch, "Something new.")
    result = await _hand_over(phone, session_id, stop_id=stop_id)
    assert (result["ok"], result["code"]) == (False, "offer_summary") and "Something new." in result["reason"]
    assert (await cards(computer))[session_id]["handed_to"] is None
    result = await _hand_over(phone, session_id, stop_id=stop_id, summary=True)
    assert result["ok"] and not computer.claudes[-1].options.fork_session
    await _wait_until(lambda: computer.claudes[-1].heard)
    assert "## Summary" in computer.claudes[-1].heard[0] or "## The user's last request" in computer.claudes[-1].heard[0]


@pytest.mark.asyncio
async def test_a_conversation_that_is_gone_is_said_and_a_summary_goes_only_when_told_to(phone, computer, monkeypatch):  # noqa: F811
    add(computer)
    session_id, stop_id = await _stopped_and_card(phone, computer)
    _transcript(computer, session_id).unlink()
    started = len(computer.claudes)
    result = await _hand_over(phone, session_id, stop_id=stop_id)
    assert (result["ok"], result["code"]) == (False, "offer_summary") and "could not be found" in result["reason"]
    assert len(computer.claudes) == started
    await phone.send_action({
        "kind": "hand_over", "session_id": session_id, "account_id": "claude-2", "stop_id": stop_id, "summary": True,
    })
    seen = await phone.until("agent_handoff_result")
    assert seen[-1]["data"]["ok"] and (await _origin(phone, seen))["takes"] == "summary"
    await _wait_until(lambda: computer.claudes[-1].heard)
    assert "No summary is available" in computer.claudes[-1].heard[0]


@pytest.mark.asyncio
async def test_work_is_not_stopped_for_a_conversation_that_cannot_go_along(phone, computer, monkeypatch):  # noqa: F811
    add(computer)
    session_id = await _a_chat(phone, computer)
    _transcript(computer, session_id).unlink()
    monkeypatch.setattr(_Claude, "busy", True)
    await phone.say(session_id, "a long piece of work")
    await phone.until("user_message")
    assert (await _hand_over(phone, session_id))["code"] == "offer_summary"
    assert computer.daemon.open_turns.is_open(session_id)
    assert computer.daemon.agent_limits.stops.of_session(session_id) is None


@pytest.mark.asyncio
async def test_a_chat_nobody_wrote_to_starts_anew_on_the_other_account(phone, computer):  # noqa: F811
    add(computer)
    session_id = (await _start(phone, "claude"))["session_id"]
    result = await _hand_over(phone, session_id)
    assert result["ok"], result
    await phone.say(result["new_session_id"], "hello")
    await _wait_until(lambda: computer.claudes[-1].heard == ["hello"])
    assert not computer.claudes[-1].options.resume


@pytest.mark.asyncio
async def test_how_the_session_was_set_goes_along(phone, computer, monkeypatch):  # noqa: F811
    add(computer)
    session_id = (await _start(phone, "claude", model="claude-opus-5", permission_mode="acceptEdits"))["session_id"]
    await phone.say(session_id, "hello")
    await phone.until("waiting_for_input")
    computer.write_chat(session_id, None)
    files = computer.daemon.attachments.ensure_session_dirs(session_id)
    result = await _hand_over(phone, session_id)
    options = computer.claudes[-1].options
    assert (options.model, options.permission_mode) == ("claude-opus-5", "acceptEdits")
    assert str(computer.daemon.attachments.session_dir(session_id)) in map(str, options.add_dirs), files

    # An account without that model takes its usual one and says so.
    async def info(self):
        return {"models": [{"value": "default"}, {"value": "sonnet"}]}

    monkeypatch.setattr(Claude, "get_server_info", info, raising=False)
    await phone.send_action({"kind": "hand_over", "session_id": session_id, "account_id": "claude-2", "request_id": "x"})
    seen = await phone.until("agent_handoff_result")
    assert (await _origin(phone, seen))["missing_model"] == "claude-opus-5" and computer.claudes[-1].model is None
    assert computer.row(seen[-1]["data"]["new_session_id"]).model is None
    assert computer.row(result["new_session_id"]).model == "claude-opus-5"


@pytest.mark.asyncio
async def test_a_copy_nobody_went_on_with_is_deleted_after_a_month(phone, computer):  # noqa: F811
    add(computer)
    new_id = (await _hand_over(phone, await _a_chat(phone, computer)))["new_session_id"]
    handovers = computer.daemon.handovers
    handovers.sweep(time.time())
    assert handovers.copy_of(new_id) is not None
    handovers.sweep(time.time() + 31 * 24 * 3600)
    assert handovers.copy_of(new_id) is None


def test_an_id_from_a_phone_names_no_other_file(tmp_path):
    (tmp_path / "secret.jsonl").write_text("{}")
    handovers = Handovers(None, tmp_path / "chats")
    assert handovers.copy_of("../secret") is None


@pytest.mark.asyncio
async def test_the_old_chat_goes_on_by_itself_when_it_is_written_to(phone, computer):  # noqa: F811
    add(computer)
    session_id, stop_id = await _stopped_and_card(phone, computer)
    new_id = (await _hand_over(phone, session_id, stop_id=stop_id))["new_session_id"]
    await phone.say(session_id, "and here too")
    await _wait_until(lambda: "and here too" in computer.heard())
    # Both chats answer, and which one the phone hears first is open, so the old chat's stop can still be there. That its
    # account is near a limit may still be said.
    async def both_go_on():
        while {session_id, new_id} & {of for of, card in (await cards(computer)).items() if card["stop_id"]}:
            await asyncio.sleep(0.005)

    await asyncio.wait_for(both_go_on(), timeout=2.0)


async def _taken_over(phone, computer, monkeypatch, account_id="claude-2"):  # noqa: F811
    """A stopped session handed over to an account that is at work on it and has not answered."""
    add(computer)
    session_id, stop_id = await _stopped_and_card(phone, computer)
    monkeypatch.setattr(_Claude, "busy", True)
    result = await _hand_over(phone, session_id, account_id, stop_id=stop_id)
    assert result["ok"], result
    await _wait_until(lambda: computer.claudes[-1].heard)
    assert (await cards(computer))[session_id]["stage"] == "handing_over"
    return session_id, stop_id, result["new_session_id"]


@pytest.mark.asyncio
@pytest.mark.parametrize("how, stage", [("stopped", "handed_over"), ("failed", "handed_over"), ("ended", "stopped")])
async def test_a_new_chat_that_never_answered_leaves_no_card_waiting(phone, computer, monkeypatch, how, stage):  # noqa: F811
    session_id, _, new_id = await _taken_over(phone, computer, monkeypatch)
    if how == "ended":
        await phone.send_action({"kind": "end_session", "session_id": new_id})
        await phone.until("session_ended")
    else:
        failed = _result()
        failed.is_error, failed.subtype = how == "failed", "error_during_execution" if how == "failed" else "success"
        computer.claudes[-1].push(failed)
        await phone.until("error" if how == "failed" else "waiting_for_input")
    stops = computer.daemon.agent_limits.stops
    settled = (lambda: stops.of_session(session_id).handed_to is None) if how == "ended" else (
        lambda: stops.of_session(session_id).accepted
    )
    await _wait_until(settled)
    card = (await cards(computer))[session_id]
    assert card["stage"] == stage
    if how == "ended":
        assert card["handed_to"] is None and [way["account_id"] for way in card["ways"]] == ["claude-2"], "it can be handed over again"


@pytest.mark.asyncio
async def test_from_the_menu_an_old_chat_can_be_handed_over_once_more(phone, computer, monkeypatch):  # noqa: F811
    add(computer, "Third", OTHER)
    session_id, stop_id, new_id = await _taken_over(phone, computer, monkeypatch)
    # The card's own button shows the chat there is. The menu's starts one on the account that was picked.
    assert (await _hand_over(phone, session_id, "claude-3", stop_id=stop_id))["new_session_id"] == new_id
    result = await _hand_over(phone, session_id, "claude-3")
    assert result["ok"] and result["new_session_id"] != new_id, result
    assert computer.row(result["new_session_id"]).account == "claude-3"
