"""Going on from the phone with a chat of another program, or with one that is over (continue_session.py), through the
daemon and a real relay. Claude Code is played as in test_limit_cards.py; the terminal is a process that sleeps, with the
record that Claude Code would keep of it."""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from companion import account_folders, history, login_identity, open_chats
from companion.account_state import AccountChecks
from companion.adapters.cli_support import SessionStartError
from companion.agent_accounts import CLAUDE
from companion.continue_session import ContinuedSessions
from companion.login_identity import ChatOwners, Login
from companion.session_accounts import SessionAccounts
from companion.tests.test_daemon import (
    _simulate_ungraceful_restart,
    _wait_until,
    _write_untouched_for_a_day,
    companion_token,  # noqa: F401 - fixture
    phone_token,  # noqa: F401 - fixture
    relay,  # noqa: F401 - fixture
)
from companion.tests.test_limit_cards import (
    Claude,
    _plain_computer,  # noqa: F401 - fixture
    add,
    computer,  # noqa: F401 - fixture
)
from companion.tests.test_login_gate import HOME, OTHER, WORK, _Claude, _Phone, login_file, phone  # noqa: F401
from companion.tests.test_open_chats import start_time, terminal, write_record  # noqa: F401
from companion.tests.test_session_accounts import _start
from relay import auth

CHAT = "11111111-1111-4111-8111-111111111111"


@pytest.fixture
def folder(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    return project


def _owner(login):
    return {"type": "session-owner", **{k: login[k] for k in ("accountUuid", "organizationUuid")}}


def _said(role, content, folder):
    return {"type": role, "cwd": str(folder), "message": {"role": role, "content": content}}


def _write(transcript, rows, untouched=True):
    transcript.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(row) + "\n" for row in rows)
    _write_untouched_for_a_day(transcript, text) if untouched else transcript.write_text(text)
    return transcript


def _chat(computer, folder, owner=WORK, session_id=CHAT, untouched=True):  # noqa: F811
    """One that was started in a terminal. An `untouched` one is not being watched."""
    rows = [_said("user", "hi", folder), _said("assistant", [{"type": "text", "text": "Hello."}], folder)]
    if owner is not None:
        rows.insert(0, _owner(owner))
    return _write(computer.projects / "repo" / f"{session_id}.jsonl", rows, untouched)


def _open_in_a_terminal(terminal, status="idle", session_id=CHAT):  # noqa: F811
    return write_record(account_folders.USUAL_CLAUDE_DIR, session_id, terminal.pid, status)


async def _answer(phone):  # noqa: F811
    event = (await phone.until("session_continued"))[-1]
    assert event["session_id"] == "_session_continued"
    return event["data"]


async def _continue(phone, session_id=CHAT, request_id="r1", **more):  # noqa: F811
    await phone.send_action(
        {"kind": "continue_session", "session_id": session_id, "client_request_id": request_id, **more}
    )
    answer = await _answer(phone)
    assert (answer["client_request_id"], answer["session_id"]) == (request_id, session_id)
    return answer


def _copies(computer):  # noqa: F811
    return sorted(path.name for path in computer.daemon.handovers.copies.glob("*"))


def _nothing_happened(computer, started=0):  # noqa: F811
    assert len(computer.claudes) == started and _copies(computer) == []


# -- a chat of another program -------------------------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["idle", "waiting", None])
async def test_a_chat_of_a_terminal_goes_on_in_a_new_one(phone, computer, folder, terminal, status):  # noqa: F811
    transcript = _chat(computer, folder)
    if status is not None:
        _open_in_a_terminal(terminal, status)
    before = transcript.read_bytes()
    await phone.send_action({"kind": "continue_session", "session_id": CHAT, "client_request_id": "r1"})
    seen = await phone.until("session_continued")
    new_id = seen[-1]["data"]["new_session_id"]
    assert seen[-1]["data"] == {"client_request_id": "r1", "session_id": CHAT, "new_session_id": new_id}
    assert new_id != CHAT

    options = computer.claudes[-1].options
    copy = Path(options.resume)
    assert options.fork_session is True and options.session_id == new_id
    assert copy.name == f"{new_id}.jsonl" and copy.read_bytes() == before
    assert options.cwd == os.path.realpath(folder)
    # Whatever the person has set as usual: what the old chat was allowed to do is not known.
    assert (options.model, options.permission_mode) == (None, "default"), "it asks before it acts"
    assert computer.claudes[-1].heard == [], "it waits for the person"

    while not (said := [e for e in seen if e["type"] == "continued_from"]):
        seen = await phone.until("continued_from")
    assert said[0]["session_id"] == new_id and said[0]["data"] == {
        "origin_session_id": None, "agent": CLAUDE, "account_id": None, "account_name": None,
        "takes": "conversation", "missing_model": None,
    }
    await _wait_until(lambda: computer.row(new_id) is not None)
    assert computer.row(new_id).origin == CHAT and computer.row(CHAT) is None

    await phone.say(new_id, "go on")
    await _wait_until(lambda: computer.claudes[-1].heard == ["go on"])
    await _wait_until(lambda: _copies(computer) == [])
    assert transcript.read_bytes() == before and len(computer.claudes) == 1


@pytest.mark.asyncio
async def test_a_chat_that_is_being_watched_goes_on_as_well(phone, computer, folder, terminal):  # noqa: F811
    transcript = _chat(computer, folder, untouched=False)
    before = transcript.read_bytes()
    _open_in_a_terminal(terminal)
    await _wait_until(lambda: CHAT in computer.daemon.observe_adapter.discover_sessions())
    assert (await _continue(phone))["new_session_id"] != CHAT
    assert transcript.read_bytes() == before


@pytest.mark.asyncio
async def test_not_while_claude_is_at_work_there(phone, computer, folder, terminal):  # noqa: F811
    _chat(computer, folder)
    _open_in_a_terminal(terminal, "busy")
    answer = await _continue(phone)
    assert answer == {
        "client_request_id": "r1", "session_id": CHAT, "code": "at_work",
        "reason": "Claude is at work in this chat on your computer. You can continue here when it has finished.",
    }
    _nothing_happened(computer)
    # The same tap again, once it has finished: a refusal is not remembered.
    _open_in_a_terminal(terminal)
    assert "new_session_id" in await _continue(phone)


@pytest.mark.asyncio
async def test_a_terminal_that_was_closed_in_the_middle_of_a_turn_is_not_at_work(phone, computer, folder):  # noqa: F811
    _chat(computer, folder)
    process = subprocess.Popen(["sleep", "300"])
    write_record(account_folders.USUAL_CLAUDE_DIR, CHAT, process.pid, "busy")
    process.kill()
    process.wait()
    assert "new_session_id" in await _continue(phone)


@pytest.mark.asyncio
async def test_a_terminal_on_an_added_account_is_seen_too(phone, computer, folder, terminal):  # noqa: F811
    _chat(computer, folder, HOME)
    account = add(computer)
    await computer.daemon.accounts.state(account)
    record = write_record(account.folder, CHAT, terminal.pid, "busy")
    assert (await _continue(phone))["code"] == "at_work"
    os.unlink(record)
    # Its account was added, so the new chat runs there and there is nothing to ask.
    assert "new_session_id" in await _continue(phone)
    assert computer.claudes[-1].options.env["CLAUDE_CONFIG_DIR"] == account.folder


@pytest.mark.asyncio
async def test_claude_that_begins_while_the_account_is_asked_about_is_not_copied_in_the_middle(
    phone, computer, folder, terminal, monkeypatch  # noqa: F811
):
    _chat(computer, folder)
    refusal = SessionAccounts.refusal

    async def slow(self, account):
        _open_in_a_terminal(terminal, "busy")
        return await refusal(self, account)

    monkeypatch.setattr(SessionAccounts, "refusal", slow)
    assert (await _continue(phone))["code"] == "at_work"
    _nothing_happened(computer)


# -- one tap, one chat -------------------------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_repeated_request_makes_no_second_chat(phone, computer, folder):  # noqa: F811
    _chat(computer, folder)
    for _ in range(2):
        await phone.send_action({"kind": "continue_session", "session_id": CHAT, "client_request_id": "r1"})
    first, second = await _answer(phone), await _answer(phone)
    assert first == second and len(computer.claudes) == 1
    # Later as well, whatever has become of the old chat since.
    os.unlink(computer.projects / "repo" / f"{CHAT}.jsonl")
    assert await _continue(phone) == first and len(computer.claudes) == 1


@pytest.mark.asyncio
async def test_two_requests_at_once_make_two_chats_that_know_everything(phone, computer, folder):  # noqa: F811
    transcript = _chat(computer, folder)
    for request_id in ("r1", "r2"):
        await phone.send_action({"kind": "continue_session", "session_id": CHAT, "client_request_id": request_id})
    answers = {answer["client_request_id"]: answer["new_session_id"] for answer in [await _answer(phone), await _answer(phone)]}
    assert set(answers) == {"r1", "r2"} and len({CHAT, *answers.values()}) == 3
    assert _copies(computer) == sorted(f"{new_id}.jsonl" for new_id in answers.values())
    for claude in computer.claudes:
        assert Path(claude.options.resume).read_bytes() == transcript.read_bytes()


@pytest.mark.asyncio
async def test_only_so_many_answers_are_kept(phone, computer, folder, monkeypatch):  # noqa: F811
    monkeypatch.setattr("companion.continue_session.ANSWERS_KEPT", 2)
    _chat(computer, folder)
    for request_id in ("r1", "r2", "r3"):
        await _continue(phone, request_id=request_id)
    assert [request_id for _, request_id in computer.daemon.continued._done] == ["r2", "r3"]


@pytest.mark.asyncio
async def test_only_the_phone_that_asked_hears_of_it(phone, computer, folder, relay):  # noqa: F811
    app, port, _db = relay
    account = app.state.db.query_one("SELECT account_id FROM devices WHERE kind = 'companion'")["account_id"]
    # Without Pro a second phone is paused.
    app.state.db.execute(
        "INSERT INTO owner_grants (account_id, until, revoked_at, created_at, note) VALUES (?, NULL, NULL, ?, 'test')",
        (account, "2026-12-27T00:00:00+00:00"),
    )
    other = await _Phone.connect(port, auth.create_device(app.state.db, "phone", account_id=account)[1])
    try:
        _chat(computer, folder)
        await _continue(phone)
        heard = await other.silent()
        assert "continued_from" in heard and "session_continued" not in heard
    finally:
        await other.close()


@pytest.mark.asyncio
async def test_the_new_chat_leads_back_only_to_one_the_phone_lists(phone, computer, folder):  # noqa: F811
    """Opened as a session, any other would have a message field, and what is written there would go into the original."""
    _chat(computer, folder, untouched=False)
    await _wait_until(lambda: CHAT in computer.daemon.observe_adapter.discover_sessions())
    await phone.send_action({"kind": "continue_session", "session_id": CHAT, "client_request_id": "r1"})
    seen = await phone.until("session_continued")
    while not (said := [e for e in seen if e["type"] == "continued_from"]):
        seen = await phone.until("continued_from")
    assert said[0]["data"]["origin_session_id"] == CHAT


# -- chats of this app -------------------------------------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("where", ["open", "at rest"])
async def test_a_chat_this_app_still_has_is_opened_and_not_copied(phone, computer, where):  # noqa: F811
    session_id = (await _start(phone, "claude"))["session_id"]
    await phone.say(session_id, "hello")
    await phone.until("waiting_for_input")
    computer.write_chat(session_id, WORK)
    if where == "at rest":
        await _simulate_ungraceful_restart(computer.daemon, session_id)
    for check in ({}, {"check": True}):
        answer = await _continue(phone, session_id, **check)
        assert answer.get("new_session_id", session_id) == session_id and "reason" not in answer
    _nothing_happened(computer, started=1)


@pytest.mark.asyncio
async def test_a_codex_chat_this_app_has_is_opened(phone, computer):  # noqa: F811
    await phone.send_action({"kind": "start_session", "cwd": "/tmp", "agent": "codex", "client_request_id": "c"})
    session_id = (await phone.until("session_started"))[-1]["session_id"]
    assert (await _continue(phone, session_id))["new_session_id"] == session_id


async def _ended(phone, computer, folder, **more):  # noqa: F811
    session_id = (await _start(phone, "claude", cwd=str(folder), **more))["session_id"]
    await phone.say(session_id, "hello")
    await phone.until("waiting_for_input")
    _chat(computer, folder, None, session_id)
    await phone.send_action({"kind": "end_session", "session_id": session_id})
    await phone.until("session_ended")
    return session_id


@pytest.mark.asyncio
async def test_a_chat_the_person_ended_is_copied_and_stays_ended(phone, computer, folder, monkeypatch):  # noqa: F811
    async def info(self):
        return {"models": [{"value": "default"}, {"value": "sonnet"}]}

    session_id = await _ended(phone, computer, folder, model="claude-opus-5", permission_mode="acceptEdits")
    new_id = (await _continue(phone, session_id))["new_session_id"]
    assert new_id != session_id
    options = computer.claudes[-1].options
    assert (options.model, options.permission_mode) == ("claude-opus-5", "acceptEdits")
    await _wait_until(lambda: computer.row(new_id) is not None)
    assert computer.row(session_id).status == "ended" and computer.row(new_id).model == "claude-opus-5"

    # The account does not have the model any more: its usual one is taken, and the chat says so.
    monkeypatch.setattr(Claude, "get_server_info", info, raising=False)
    await phone.send_action({"kind": "continue_session", "session_id": session_id, "client_request_id": "r2"})
    seen = await phone.until("session_continued")
    newest = seen[-1]["data"]["new_session_id"]
    while not (said := [e for e in seen if e["type"] == "continued_from" and e["session_id"] == newest]):
        seen = await phone.until("continued_from")
    assert said[0]["data"]["missing_model"] == "claude-opus-5" and computer.claudes[-1].model is None
    assert said[0]["data"]["origin_session_id"] == session_id


@pytest.mark.asyncio
async def test_a_chat_the_person_ended_still_belongs_to_its_account(phone, computer, folder):  # noqa: F811
    session_id = await _ended(phone, computer, folder)
    # What this run remembers of the session is gone as well.
    await computer.stop()
    await computer.start()
    computer.sign_in(HOME)
    answer = await _continue(phone, session_id)
    assert (answer["code"], answer["account_name"]) == ("other_account", "me@home.example")
    assert "me@work.example (Orion)" in answer["reason"]
    _nothing_happened(computer, started=1)


# -- what cannot be continued --------------------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_codex_chat_that_is_none_of_a_terminal_cannot_be_continued(phone, computer, tmp_path):  # noqa: F811
    observe = computer.daemon.observe_adapter
    observe._get_or_create("rollout-2026-12-27", agent="codex")
    assert await _continue(phone, "rollout-2026-12-27") == {
        "client_request_id": "r1", "session_id": "rollout-2026-12-27", "code": "not_available",
        "reason": "This Codex chat can't be continued from the phone.",
    }


@pytest.mark.asyncio
async def test_nothing_said_is_nothing_to_go_on_with(phone, computer, folder):  # noqa: F811
    assert (await _continue(phone))["code"] == "not_available", "no transcript"
    _write(computer.projects / "repo" / f"{CHAT}.jsonl", [
        {"type": "mode", "mode": "normal"}, _owner(WORK),
        _said("user", "<command-name>/clear</command-name>", folder), "not one of ours",
    ])
    answer = await _continue(phone)
    assert answer["code"] == "not_available" and "no conversation" in answer["reason"]
    assert (await _continue(phone, "../../secret"))["code"] == "not_available"
    _nothing_happened(computer)


@pytest.mark.asyncio
async def test_what_the_free_plan_hides_cannot_be_continued(phone, computer, folder):  # noqa: F811
    transcript = _chat(computer, folder)
    plan = {"type": "plan", "tier": "free", "free_limits": {"history_days": 3}}
    assert computer.daemon.plan_state.update(plan)
    assert (await _continue(phone, check=True)).get("ready") is True
    ten_days_ago = os.stat(transcript).st_mtime - 10 * 24 * 3600
    os.utime(transcript, (ten_days_ago, ten_days_ago))
    for check in ({}, {"check": True}):
        answer = await _continue(phone, **check)
        assert answer["code"] == "hidden" and "Pro" in answer["reason"]
    _nothing_happened(computer)
    computer.daemon.plan_state.update({"type": "plan", "tier": "pro"})
    assert "new_session_id" in await _continue(phone)


@pytest.mark.asyncio
async def test_a_folder_that_is_gone_is_said_before_anything_is_started(phone, computer, folder):  # noqa: F811
    _chat(computer, folder)
    folder.rmdir()
    answer = await _continue(phone)
    assert (answer["code"], answer["reason"]) == (None, "The folder of this chat is no longer on your computer.")
    _nothing_happened(computer)


@pytest.mark.asyncio
@pytest.mark.parametrize("failure, said, not_said", [
    (RuntimeError("spawn /Users/me/secret failed"), "Claude Code couldn't be started", "secret"),
    (SessionStartError("Something new."), "Claude Code did not take the conversation: Something new.", "ended instead"),
])
async def test_a_start_that_fails_is_answered_in_words_and_leaves_nothing_behind(
    phone, computer, folder, monkeypatch, failure, said, not_said  # noqa: F811
):
    transcript = _chat(computer, folder)
    before = transcript.read_bytes()

    async def fails(self, prompt=None):
        raise failure

    with monkeypatch.context() as broken:
        broken.setattr(Claude, "connect", fails)
        broken.setattr(Claude, "disconnect", _nothing_to_stop)
        answer = await _continue(phone)
    assert said in answer["reason"] and not_said not in answer["reason"] and answer["code"] is None
    assert _copies(computer) == [] and transcript.read_bytes() == before
    assert "new_session_id" in await _continue(phone), "the same tap again, once it works"


async def _nothing_to_stop(self):
    """For a Claude that never started."""


@pytest.mark.asyncio
async def test_a_failure_nobody_thought_of_is_answered_too(phone, computer, folder, monkeypatch):  # noqa: F811
    _chat(computer, folder)

    def broken(session_id, folders):
        raise RuntimeError("secret detail")

    monkeypatch.setattr(open_chats, "find", broken)
    answer = await _continue(phone)
    assert answer["reason"] == "This chat could not be continued on your computer. Try again." and answer["code"] is None
    monkeypatch.setattr(computer.daemon.handovers, "_copy", lambda session_id: None)
    monkeypatch.setattr(open_chats, "find", lambda session_id, folders: [])
    assert "could not be continued" in (await _continue(phone))["reason"], "a full disk"
    _nothing_happened(computer)


# -- whose the chat is -------------------------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_chat_goes_to_another_account_only_when_the_person_says_so(phone, computer, folder):  # noqa: F811
    _chat(computer, folder, HOME)
    answer = await _continue(phone)
    assert answer["code"] == "other_account" and answer["account_name"] == "me@work.example (Orion)"
    assert "me@work.example (Orion)" in answer["reason"] and answer["reason"].endswith("?")
    _nothing_happened(computer)
    for not_a_yes in ("", "Go on", True, "acc-h/org-h"):
        assert (await _continue(phone, go_on_with=not_a_yes))["code"] == "other_account"

    # Somebody signs in to a third account in between: the yes was for another one.
    computer.sign_in(OTHER)
    again = await _continue(phone, go_on_with=answer["asks_for"])
    assert (again["code"], again["account_name"]) == ("other_account", "me@other.example")
    _nothing_happened(computer)

    new_id = (await _continue(phone, go_on_with=again["asks_for"]))["new_session_id"]
    await _wait_until(lambda: computer.row(new_id) is not None)
    assert "me@other.example" in computer.row(new_id).login
    # Agreed once, the new chat is not asked about again.
    await phone.say(new_id, "go on")
    await _wait_until(lambda: computer.claudes[-1].heard == ["go on"])


@pytest.mark.asyncio
async def test_a_chat_that_changes_hands_in_the_terminal_is_looked_at_again(phone, computer, folder):  # noqa: F811
    """The person goes on with it there on another account, and then the computer is signed in to the first one again."""
    transcript = _chat(computer, folder, WORK)
    assert (await _continue(phone, check=True))["ready"] is True
    with open(transcript, "a") as f:
        f.write(json.dumps(_owner(HOME)) + "\n")
    assert (await _continue(phone, check=True))["code"] == "other_account"
    computer.sign_in(HOME)
    assert (await _continue(phone, check=True))["ready"] is True


@pytest.mark.asyncio
async def test_a_company_that_keeps_its_chats_is_asked_first(phone, computer, folder, monkeypatch):  # noqa: F811
    _chat(computer, folder, HOME)
    asks_for = (await _continue(phone))["asks_for"]
    said = "Your organization's admins do not allow this session to continue with another account."

    async def refuses(self, prompt=None):
        raise SessionStartError(said)

    monkeypatch.setattr(_Claude, "connect", refuses)
    monkeypatch.setattr(_Claude, "disconnect", _nothing_to_stop)
    assert said in (await _continue(phone, go_on_with=asks_for))["reason"]
    # From now on that is known, and nobody is asked for a yes that does not help.
    started = len(computer.claudes)
    for more in ({}, {"go_on_with": asks_for}, {"check": True}):
        answer = await _continue(phone, **more)
        assert (answer["reason"], answer["code"]) == (
            "The company this chat belongs to does not allow it to go to another account.", None,
        )
    assert len(computer.claudes) == started and _copies(computer) == []
    computer.sign_in(HOME)
    assert (await _continue(phone, check=True))["ready"] is True, "it stays in the company"


@pytest.mark.asyncio
async def test_an_account_that_cannot_be_used_says_why(phone, computer, folder, monkeypatch):  # noqa: F811
    account = add(computer)
    session_id = (await _start(phone, account.id, cwd=str(folder)))["session_id"]
    await phone.say(session_id, "hello")
    await phone.until("waiting_for_input")
    _chat(computer, folder, HOME, session_id)
    await phone.send_action({"kind": "end_session", "session_id": session_id})
    await phone.until("session_ended")

    with monkeypatch.context() as free:
        free.setattr(SessionAccounts, "included", lambda self: False)
        assert (await _continue(phone, session_id))["code"] == "pro"
    note = Path(account.folder, ".claude.json")
    signed_in = note.read_text()
    note.unlink()
    answer = await _continue(phone, session_id)
    assert answer["code"] == "signed_out" and "\u201cPersonal\u201d is signed out" in answer["reason"]
    note.write_text(signed_in)
    computer.daemon.accounts.store.remove(account.id)
    assert (await _continue(phone, session_id))["code"] == "removed"
    assert len(computer.claudes) == 1 and _copies(computer) == []


# -- asking without doing ------------------------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_check_says_what_a_tap_would_get_and_does_nothing(phone, computer, folder, terminal):  # noqa: F811
    _chat(computer, folder)
    assert await _continue(phone, check=True) == {"client_request_id": "r1", "session_id": CHAT, "ready": True}
    _open_in_a_terminal(terminal, "busy")
    checked = await _continue(phone, check=True)
    assert checked["code"] == "at_work" and checked == await _continue(phone)
    _open_in_a_terminal(terminal)
    computer.sign_in(HOME)
    checked = await _continue(phone, check=True)
    assert checked["asks_for"] and checked == await _continue(phone)
    assert (await _continue(phone, check=True, go_on_with=checked["asks_for"]))["ready"] is True
    _nothing_happened(computer)
    assert computer.daemon.continued._done == {} and computer.row(CHAT) is None


@pytest.mark.asyncio
async def test_a_check_is_not_remembered_as_the_answer_to_its_request(phone, computer, folder):  # noqa: F811
    _chat(computer, folder)
    assert (await _continue(phone, check=True))["ready"] is True
    new_id = (await _continue(phone))["new_session_id"]
    assert new_id != CHAT and (await _continue(phone, check=True))["ready"] is True
    assert (await _continue(phone))["new_session_id"] == new_id and len(computer.claudes) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("owner", [WORK, None])
async def test_checks_read_a_transcript_only_once(phone, computer, folder, monkeypatch, owner):  # noqa: F811
    transcript = _chat(computer, folder, owner)
    with open(transcript, "a") as f:
        for n in range(500):
            f.write(json.dumps(_said("user", f"message {n}", folder)) + "\n")
    read = []
    look = login_identity._owner_in
    monkeypatch.setattr(login_identity, "_owner_in", lambda line: read.append(line) or look(line))
    assert (await _continue(phone, check=True))["ready"] is True
    assert len(read) >= 500
    read.clear()
    assert (await _continue(phone, check=True))["ready"] is True
    assert read == []
    with open(transcript, "a") as f:
        f.write(json.dumps(_said("user", "one more", folder)) + "\n")
    assert (await _continue(phone, check=True))["ready"] is True
    assert len(read) == 1


@pytest.mark.asyncio
async def test_checks_ask_claude_code_about_an_account_once_a_minute(phone, computer, folder, monkeypatch):  # noqa: F811
    account = add(computer)
    session_id = (await _start(phone, account.id, cwd=str(folder)))["session_id"]
    await phone.say(session_id, "hello")
    await phone.until("waiting_for_input")
    _chat(computer, folder, HOME, session_id)
    await phone.send_action({"kind": "end_session", "session_id": session_id})
    await phone.until("session_ended")
    asked = []
    look = AccountChecks.look

    async def counted(self, account):
        asked.append(account.id)
        return await look(self, account)

    monkeypatch.setattr(AccountChecks, "look", counted)
    note = Path(account.folder, ".claude.json")
    signed_in = note.read_text()
    note.unlink()
    answers = [await _continue(phone, session_id, check=True) for _ in range(3)]
    assert [answer["code"] for answer in answers] == ["signed_out"] * 3 and len(asked) == 1
    # A tap always asks, and a new sign-in is seen by the next check.
    assert (await _continue(phone, session_id))["code"] == "signed_out" and len(asked) == 2
    note.write_text(signed_in)
    assert (await _continue(phone, session_id, check=True))["ready"] is True


# -- the parts -----------------------------------------------------------------------------------------------------------------


def test_the_owner_of_a_chat_that_grows(tmp_path):
    work, home = (Login(login["accountUuid"], login["organizationUuid"]) for login in (WORK, HOME))
    transcript, owners = tmp_path / "chat.jsonl", ChatOwners()
    assert owners.of(transcript) is None
    transcript.write_text(json.dumps(_owner(WORK)) + "\n")
    assert owners.of(transcript) == work
    line = json.dumps(_owner(HOME))
    with open(transcript, "a") as f:
        f.write(line[:20])
    assert owners.of(transcript) == work, "the rest of the line is still to come"
    with open(transcript, "a") as f:
        f.write(line[20:] + "\n")
    assert owners.of(transcript) == home
    transcript.write_text(json.dumps(_owner(WORK)) + "\n")
    assert owners.of(transcript) == work, "written anew"
    for n in range(ChatOwners.KEPT + 5):
        (tmp_path / f"{n}.jsonl").write_text(json.dumps(_owner(WORK)) + "\n")
        owners.of(tmp_path / f"{n}.jsonl")
    assert len(owners._read) == ChatOwners.KEPT


def test_whether_anything_was_said_is_known_from_the_first_message(tmp_path):
    transcript = tmp_path / "chat.jsonl"
    assert not history.has_conversation(transcript)
    transcript.write_text('{"type": "mode"}\n{half\n[]\n')
    assert not history.has_conversation(transcript)
    with open(transcript, "a") as f:
        f.write(json.dumps(_said("user", "hi", tmp_path)) + "\n")
    assert history.has_conversation(transcript)


@pytest.mark.asyncio
async def test_the_folders_that_are_looked_in(phone, computer, monkeypatch):  # noqa: F811
    looked = []
    monkeypatch.setattr(open_chats, "find", lambda session_id, folders: looked.extend(folders) or [])
    account = add(computer)
    it = ContinuedSessions(computer.daemon)
    it._open_in(CHAT)
    assert looked == [account_folders.USUAL_CLAUDE_DIR, account.folder]
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", "/somewhere/else")
    looked.clear()
    it._open_in(CHAT)
    assert looked[0] == "/somewhere/else"
