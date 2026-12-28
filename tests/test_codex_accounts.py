"""Codex accounts, Codex sessions that outlive a restart, and handing them over, through the daemon and a real relay with
the scripted Codex of the end-to-end stack. The last test asks the real engine, in throwaway folders and offline."""
from __future__ import annotations

import asyncio
import json
import os
import time
from pathlib import Path

import pytest
from claude_agent_sdk import SystemMessage

pytest.importorskip("openai_codex")

from companion.account_state import SIGNED_IN, AccountChecks, AccountState
from companion.adapters.codex_adapter import CodexAdapter, CodexThreadGone, new_client
from companion.agent_accounts import CODEX
from companion.codex_questions import who_is_signed_in
from companion.handover import instruction
from companion.session_accounts import SessionAccounts
from companion.stops import LIMIT
from companion.tests.test_daemon import (
    _wait_until,
    companion_token,  # noqa: F401 - fixture
    phone_token,  # noqa: F401 - fixture
    relay,  # noqa: F401 - fixture
)
from companion.tests.test_limit_cards import cards
from companion.tests.test_login_gate import _Computer, login_file, phone  # noqa: F401
from companion.tests.test_session_accounts import _start
from companion.tests.test_waiting_sessions import said_next
from companion.waiting_sessions import AFTER_RESET
from e2e.scripted_codex import ScriptedCodexFactory

WORK, HOME = ("me@work.example", "business"), ("me@home.example", "plus")


class _CodexComputer(_Computer):
    async def start(self) -> None:
        await super().start()
        self.daemon.codex_adapter._client_factory = self.codex

    def prompts(self) -> list[str]:
        return [text for client in self.codex.clients for thread in client.threads for text in thread.prompts]


@pytest.fixture
async def computer(relay, companion_token, tmp_path, login_file, monkeypatch):  # noqa: F811
    _app, port, _db = relay
    it = _CodexComputer(port, companion_token, tmp_path, login_file)
    it.codex = ScriptedCodexFactory()
    it.codex.logins = {None: WORK}

    async def signed_in(self, account=None):
        folder = getattr(account, "folder", None)
        return AccountState(SIGNED_IN if it.codex.logins.get(folder) else "signed_out")

    async def codex_state(self, account, program):
        return await signed_in(self, account)

    monkeypatch.setattr("companion.account_state.Programs.codex", lambda self: "/bin/echo")
    monkeypatch.setattr(AccountChecks, "look_at_own_codex", signed_in)
    monkeypatch.setattr(AccountChecks, "look_at_own_claude", signed_in)
    monkeypatch.setattr(AccountChecks, "_codex_state", codex_state)
    monkeypatch.setattr(SessionAccounts, "included", lambda self: True)
    await it.start()
    yield it
    await it.stop()


def _add(computer, name="Personal", login=HOME):
    account = computer.daemon.accounts.store.add(CODEX, name)
    os.makedirs(account.folder, exist_ok=True)
    computer.codex.logins[account.folder] = login
    return account


def _signs_in(computer, folder, login):
    """Codex writes its login file anew."""
    path = Path(folder or Path(computer.tmp_path / "usual-codex"))
    path.mkdir(exist_ok=True)
    (path / "auth.json").write_text(json.dumps({"n": os.urandom(8).hex()}))
    computer.codex.logins[folder] = login


async def _codex(phone, account_id=None, **more):  # noqa: F811
    return (await _start(phone, account_id, agent="codex", **more))["session_id"]


async def _card(computer, session_id):
    """The phone hears of the error a moment before the stop is written down."""
    await _wait_until(lambda: computer.daemon.agent_limits.stops.of_session(session_id) is not None)
    return (await cards(computer))[session_id]


async def _say(phone, session_id, text):  # noqa: F811
    await phone.say(session_id, text)
    return (await phone.until("waiting_for_input", "error", "permission_request"))[-1]


@pytest.mark.asyncio
async def test_a_codex_session_goes_on_after_a_restart_as_it_was(phone, computer):  # noqa: F811
    account = _add(computer)
    session_id = await _codex(phone, account.id, sandbox="read_only")
    await _say(phone, session_id, "remember fig")
    await phone.send_action({"kind": "set_session_model", "session_id": session_id, "model": "codex-small"})
    await phone.until("session_model")
    await _wait_until(lambda: computer.row(session_id).model == "codex-small")
    await computer.stop()
    await computer.start()
    await phone.send_action({"kind": "list_active_sessions"})
    listed = [s for s in (await phone.until("active_sessions"))[-1]["data"]["sessions"] if s["session_id"] == session_id]
    assert [(s["agent"], s["active"], s["account_id"]) for s in listed] == [("codex", False, account.id)]

    answer = await _say(phone, session_id, "The usage limit")
    assert answer["type"] == "waiting_for_input"
    client = computer.codex.clients[-1]
    how = client.thread_start_kwargs[0]
    assert client.home == account.folder and how["resumed"] == "thread-1" and how["model"] == "codex-small"
    assert how["sandbox"].name == "read_only", "a session that may only read must not come back with more"
    assert computer.codex.conversations["thread-1"] == ["remember fig", "The usage limit"]


@pytest.mark.asyncio
async def test_a_changed_sandbox_is_kept_too(phone, computer):  # noqa: F811
    session_id = await _codex(phone, sandbox="workspace_write")
    await _say(phone, session_id, "hello")
    await phone.send_action({"kind": "set_session_sandbox", "session_id": session_id, "sandbox": "read_only"})
    await _wait_until(lambda: computer.row(session_id).sandbox == "read_only")
    await phone.send_action({"kind": "set_session_model", "session_id": session_id})
    await phone.until("session_model")
    assert computer.row(session_id).model is None


@pytest.mark.asyncio
async def test_one_nobody_wrote_to_starts_anew_under_its_id(phone, computer):  # noqa: F811
    session_id = await _codex(phone)
    await computer.stop()
    await computer.start()
    assert (await _say(phone, session_id, "first"))["type"] == "waiting_for_input"
    assert "resumed" not in computer.codex.clients[-1].thread_start_kwargs[0]


@pytest.mark.asyncio
async def test_a_conversation_codex_no_longer_has_is_not_replaced_by_an_empty_one(phone, computer):  # noqa: F811
    session_id = await _codex(phone)
    await _say(phone, session_id, "hello")
    await computer.stop()
    computer.codex.conversations.clear()
    await computer.start()
    told = await _say(phone, session_id, "again")
    assert told["type"] == "error" and "no longer has this conversation" in told["data"]["message"]
    assert "was not sent" in told["data"]["message"] and computer.prompts() == ["hello"]


@pytest.mark.asyncio
async def test_an_engine_that_stopped_is_started_again(phone, computer):  # noqa: F811
    session_id = await _codex(phone)
    await _say(phone, session_id, "hello")
    adapter = computer.daemon.codex_adapter
    adapter._engine_stopped(adapter._sessions[session_id], RuntimeError("gone"))
    said = (await phone.until("error"))[-1]["data"]["message"]
    assert "Send a message to go on" in said
    assert (await _say(phone, session_id, "again"))["type"] == "waiting_for_input"
    assert computer.codex.conversations["thread-1"] == ["hello", "again"]


@pytest.mark.asyncio
async def test_a_resting_session_asks_before_it_goes_on_with_another_login(phone, computer):  # noqa: F811
    _signs_in(computer, None, WORK)
    session_id = await _codex(phone)
    await _say(phone, session_id, "hello")
    # An open one keeps the login it was started with.
    _signs_in(computer, None, HOME)
    assert (await _say(phone, session_id, "still open"))["type"] == "waiting_for_input"
    await computer.stop()
    await computer.start()
    question = await _say(phone, session_id, "and now?")
    assert question["type"] == "permission_request"
    asked = question["data"]["input"]["questions"][0]
    assert "me@work.example" in asked["question"] and "me@home.example" in asked["question"]
    await phone.answer(question, asked["options"][0]["label"])
    await _wait_until(lambda: computer.prompts()[-1:] == ["and now?"])


@pytest.mark.asyncio
async def test_a_change_of_plan_is_not_another_account(phone, computer):  # noqa: F811
    _signs_in(computer, None, HOME)
    session_id = await _codex(phone)
    await _say(phone, session_id, "hello")
    _signs_in(computer, None, ("me@home.example", "pro"))
    await computer.stop()
    await computer.start()
    assert (await _say(phone, session_id, "again"))["type"] == "waiting_for_input"
    # A seat in a workspace under the same address is one.
    _signs_in(computer, None, ("me@home.example", "business"))
    await computer.stop()
    await computer.start()
    assert (await _say(phone, session_id, "and now?"))["type"] == "permission_request"


@pytest.mark.asyncio
async def test_an_added_account_signed_in_as_somebody_else_is_refused(phone, computer):  # noqa: F811
    account = _add(computer)
    _signs_in(computer, account.folder, HOME)
    session_id = await _codex(phone, account.id)
    await _say(phone, session_id, "hello")
    await computer.stop()
    _signs_in(computer, account.folder, WORK)
    await computer.start()
    told = await _say(phone, session_id, "again")
    assert told["type"] == "error" and "belongs to me@home.example but is signed in as me@work.example" in told["data"]["message"]


@pytest.mark.asyncio
async def test_a_session_at_its_limit_takes_the_conversation_to_the_other_account(phone, computer):  # noqa: F811
    account = _add(computer)
    computer.daemon.accounts.set_offers_at_limit(True)
    session_id = await _codex(phone, sandbox="read_only")
    await _say(phone, session_id, "remember fig")
    told = await _say(phone, session_id, "stop at the limit")
    assert told["data"]["code"] == "limit"
    card = await _card(computer, session_id)
    assert (card["stage"], card["agent"]) == ("stopped", "codex")
    # The refusal named no time. The account did when it was asked.
    assert card["resets_at"] is not None and "five_hour" in {limit["type"] for limit in card["limits"]}
    assert [(way["account_id"], way["takes"]) for way in card["ways"]] == [(account.id, "conversation"), ("claude", "summary")]

    await phone.send_action({
        "kind": "hand_over", "session_id": session_id, "account_id": account.id, "stop_id": card["stop_id"],
    })
    result = (await phone.until("agent_handoff_result"))[-1]["data"]
    assert result["ok"], result
    client = computer.codex.clients[-1]
    assert client.home == account.folder and client.thread_start_kwargs[0]["forked"] == "thread-1"
    assert client.thread_start_kwargs[0]["sandbox"].name == "read_only"
    await _wait_until(lambda: client.threads[0].prompts == [instruction(LIMIT)])
    assert computer.codex.conversations["thread-1"] == ["remember fig", "stop at the limit"], "the old one is as it was"
    await _wait_until(lambda: computer.daemon.agent_limits.stops.of_session(session_id).accepted)
    assert computer.row(result["new_session_id"]).thread_id == client.threads[0].id


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "picked, then, asks",
    [
        (None, None, True),
        ("default", "plan", True),  # Claude goes into planning by itself, and that is saved
        ("acceptEdits", None, True),
        ("default", "a mode of a later version", True),
        ("auto", None, False),
        ("bypassPermissions", None, False),
    ],
)
async def test_codex_asks_whoever_was_asked_by_claude(phone, computer, picked, then, asks):  # noqa: F811
    """Without a word Codex decides for itself, and nobody would notice the difference."""
    session_id = (await _start(phone, "claude", **({"permission_mode": picked} if picked else {})))["session_id"]
    await phone.say(session_id, "hello")
    await phone.until("waiting_for_input")
    if then is not None:
        computer.claudes[-1].push(SystemMessage(subtype="status", data={"subtype": "status", "permissionMode": then}))
        await phone.until("session_permission_mode")
        await _wait_until(lambda: computer.row(session_id).permission_mode == then)
    await phone.send_action({"kind": "hand_over", "session_id": session_id, "account_id": "codex", "summary": True})
    result = (await phone.until("agent_handoff_result"))[-1]["data"]
    assert result["ok"], result
    assert computer.row(result["new_session_id"]).permission_mode == ("default" if asks else None)
    # And what Codex itself is told, once it works there.
    await _say(phone, result["new_session_id"], "go on")
    told = computer.codex.clients[-1].approvals
    assert [how["approvalsReviewer"] for how in told[-1:]] == (["user"] if asks else [])


@pytest.mark.asyncio
async def test_a_codex_session_goes_on_by_itself_too(phone, computer, monkeypatch):  # noqa: F811
    monkeypatch.setattr("companion.daemon.LIMITS_CHECK_SECONDS", 3600)
    session_id = await _codex(phone, sandbox="read_only")
    await _say(phone, session_id, "stop at the limit")
    stop_id = (await _card(computer, session_id))["stop_id"]
    await phone.send_action({"kind": "continue_at_reset", "session_id": session_id, "stop_id": stop_id})
    assert (await phone.until("continue_at_reset"))[-1]["data"]["state"] == "waiting"
    await computer.stop()
    await computer.start()
    computer.codex.limited.clear()
    waiting = computer.daemon.waiting
    ahead = waiting.store.get(session_id).due - time.time() + 300
    for part in (waiting, computer.daemon.agent_limits, computer.daemon.agent_limits.book):
        part._clock = lambda: time.time() + ahead
    waiting._last_look = waiting._clock()
    await waiting.tick()
    await _wait_until(lambda: computer.prompts()[-1:] == [AFTER_RESET])
    assert computer.codex.clients[-1].thread_start_kwargs[0]["resumed"] == "thread-1"
    assert (await said_next(phone))["state"] == "done"


@pytest.mark.asyncio
async def test_a_conversation_codex_does_not_hand_on_is_said(phone, computer):  # noqa: F811
    account = _add(computer)
    session_id = await _codex(phone)
    await _say(phone, session_id, "hello")
    computer.codex.conversations.clear()
    hand_over = {"kind": "hand_over", "session_id": session_id, "account_id": account.id}
    await phone.send_action(hand_over)
    result = (await phone.until("agent_handoff_result"))[-1]["data"]
    assert (result["ok"], result["code"]) == (False, "offer_summary") and "where Codex keeps it" in result["reason"]
    await phone.send_action({**hand_over, "summary": True})
    assert (await phone.until("agent_handoff_result"))[-1]["data"]["ok"]
    await _wait_until(
        lambda: computer.prompts()[-1].startswith("You're picking up a session handed off from Codex. Nothing was left unfinished.")
    )


@pytest.mark.asyncio
async def test_one_handed_over_at_rest_begins_again_from_the_first_after_a_restart(phone, computer):  # noqa: F811
    account = _add(computer)
    session_id = await _codex(phone)
    await _say(phone, session_id, "remember fig")
    await phone.send_action({"kind": "hand_over", "session_id": session_id, "account_id": account.id})
    new_id = (await phone.until("agent_handoff_result"))[-1]["data"]["new_session_id"]
    await computer.stop()
    await computer.start()
    assert (await _say(phone, new_id, "go on"))["type"] == "waiting_for_input"
    assert computer.codex.clients[-1].thread_start_kwargs[0]["forked"] == "thread-1"
    assert computer.codex.conversations[computer.row(new_id).thread_id] == ["remember fig", "go on"]


@pytest.mark.asyncio
async def test_a_sign_in_that_no_longer_holds_is_said_so(phone, computer):  # noqa: F811
    session_id = await _codex(phone)
    told = await _say(phone, session_id, "expired")
    assert told["data"]["code"] == "signed_out"
    await _wait_until(lambda: computer.daemon.agent_limits.stops.of_session(session_id) is not None)


@pytest.mark.asyncio
async def test_what_the_phone_sees_of_a_codex_account(phone, computer):  # noqa: F811
    account = _add(computer)
    computer.codex.used[account.folder] = 42
    await phone.send_action({"kind": "list_agent_accounts", "usage": True})
    entry = {}
    while not entry.get("usage"):
        snapshot = (await phone.until("agent_accounts"))[-1]["data"]
        entry = next(e for e in snapshot["accounts"] if e["id"] == account.id)
    assert (entry["address"], entry["plan"], entry["status"]) == ("me@home.example", "plus", "signed_in")
    assert [(limit["type"], limit["used_percent"]) for limit in entry["usage"]["limits"]] == [("five_hour", 42), ("seven_day", 10)]


async def test_without_a_key_or_a_login_nothing_is_known():
    class Nobody:
        async def account(self):
            raise RuntimeError("no")

    assert await who_is_signed_in(Nobody()) == (None, None)


async def test_the_real_codex_keeps_two_folders_apart(tmp_path, monkeypatch):
    """With invented keys and no way out to the network. The process's own variable stays what it is."""
    pytest.importorskip("codex_cli_bin")
    monkeypatch.setattr("companion.adapters.codex_adapter.new_client", new_client)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "own"))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    for name in ("own", "added"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "config.toml").write_text(
            'model = "gpt-5"\nmodel_provider = "nowhere"\n[analytics]\nenabled = false\n[model_providers.nowhere]\n'
            'name = "nowhere"\nbase_url = "http://127.0.0.1:9/v1"\nwire_api = "responses"\nrequires_openai_auth = true\n'
        )
    (tmp_path / "added" / "auth.json").write_text(json.dumps({"auth_mode": "apikey", "OPENAI_API_KEY": "sk-invented"}))
    adapter = CodexAdapter()
    added = {"CODEX_HOME": str(tmp_path / "added")}
    await asyncio.wait_for(adapter.connect("s1", cwd=str(tmp_path), env=added, sandbox="read_only"), 30)
    await asyncio.wait_for(adapter.connect("s2", cwd=str(tmp_path)), 30)
    try:
        signed_in = await adapter.client_of("s1").account()
        nobody = await adapter.client_of("s2").account()
        assert signed_in.account.root.type == "apiKey" and nobody.account is None
        assert adapter.thread_of("s1") and adapter.thread_of("s1") != adapter.thread_of("s2")
        assert os.environ["CODEX_HOME"] == str(tmp_path / "own")
        with pytest.raises(CodexThreadGone):
            await asyncio.wait_for(
                adapter.connect("s3", cwd=str(tmp_path), env=added, thread_id="00000000-0000-4000-8000-000000000000"), 30
            )
        assert "s3" not in adapter.discover_sessions()
    finally:
        await adapter.disconnect_all()


@pytest.mark.asyncio
async def test_a_moments_trouble_of_codex_is_not_a_lost_conversation(phone, computer):  # noqa: F811
    from openai_codex.errors import ServerBusyError

    session_id = await _codex(phone)
    await _say(phone, session_id, "hello")
    await computer.stop()
    await computer.start()
    computer.codex.fail_resume = ServerBusyError(-32000, "server overloaded")
    told = await _say(phone, session_id, "again")
    assert "could not go on just now" in told["data"]["message"] and "no longer has" not in told["data"]["message"]
    computer.codex.fail_resume = None
    assert (await _say(phone, session_id, "again"))["type"] == "waiting_for_input"


@pytest.mark.asyncio
async def test_a_codex_session_ended_while_it_is_brought_back_stays_ended(phone, computer, monkeypatch):  # noqa: F811
    session_id = await _codex(phone)
    await _say(phone, session_id, "hello")
    adapter = computer.daemon.codex_adapter
    adapter._engine_stopped(adapter._sessions[session_id], RuntimeError("gone"))
    await phone.until("session_ended")
    connect = adapter.connect

    async def slowly(*args, **how):
        await asyncio.sleep(0.3)
        await connect(*args, **how)

    monkeypatch.setattr(adapter, "connect", slowly)
    await phone.say(session_id, "again")
    await asyncio.sleep(0.1)
    await phone.send_action({"kind": "end_session", "session_id": session_id})
    await phone.until("session_ended")
    await _wait_until(lambda: computer.row(session_id).status == "ended")
    await asyncio.sleep(0.5)
    assert computer.row(session_id).status == "ended" and not adapter.is_active(session_id)


@pytest.mark.asyncio
async def test_no_second_codex_is_started_to_ask_who_an_open_session_belongs_to(phone, computer, monkeypatch):  # noqa: F811
    session_id = await _codex(phone)
    await _say(phone, session_id, "hello")
    accounts = computer.daemon.accounts

    async def asked(*args):
        raise AssertionError("asked although it is known")

    monkeypatch.setattr(accounts, "login_now", asked)
    assert (await _say(phone, session_id, "again"))["type"] == "waiting_for_input"


@pytest.mark.asyncio
@pytest.mark.parametrize("now, word", [("key", "is signed in as an API key"), ("silent", "did not say whether")])
async def test_a_used_account_does_not_go_on_with_a_key_or_with_nobody_knows_whom(phone, computer, monkeypatch, now, word):  # noqa: F811
    account = _add(computer)
    session_id = await _codex(phone, account.id)
    await _say(phone, session_id, "hello")
    await computer.stop()

    async def state(self, account, program):
        return AccountState(SIGNED_IN, account.login, plan="api_key" if now == "key" else None)

    monkeypatch.setattr(AccountChecks, "_codex_state", state)
    if now == "silent":
        computer.codex.logins[account.folder] = None
    await computer.start()
    told = await _say(phone, session_id, "again")
    assert told["type"] == "error" and word in told["data"]["message"], told
