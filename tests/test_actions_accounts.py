"""The phone lists, adds, names and removes accounts, and which of it needs Pro (accounts_view.py, actions/accounts.py)."""
from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path

import pytest

from companion import accounts_view
from companion.agent_accounts import CLAUDE
from companion.tests.test_daemon import (
    _wait_until,
    companion_token,  # noqa: F401 - fixture
    phone_token,  # noqa: F401 - fixture
    relay,  # noqa: F401 - fixture
)
from companion.tests.test_login_gate import HOME, OTHER, WORK, _Claude, _Phone, login_file, phone  # noqa: F401
from companion.tests.test_session_accounts import _sign_in, _start, computer as _computer_of_any_plan
from relay import auth

computer = _computer_of_any_plan


@pytest.fixture(autouse=True)
def plan(monkeypatch):
    """The relay's word about the plan, given by the test."""
    from companion.plan_state import PlanState

    told = {"tier": "pro"}
    monkeypatch.setattr(PlanState, "tier", property(lambda self: told["tier"]))
    return told


@pytest.fixture(autouse=True)
def _real_plan_check(computer, monkeypatch):  # noqa: F811
    from companion.session_accounts import _PLAN, SessionAccounts

    monkeypatch.setattr(
        SessionAccounts,
        "included",
        lambda self: (self._ctx.plan_state.tier or self.store.setting(_PLAN)) == "pro",
    )


async def _ask(phone, kind="list_agent_accounts", **more):  # noqa: F811
    # One can be on its way by itself, as after the plan became known.
    await phone.silent(0.15)
    await phone.send_action({"kind": kind, "request_id": "r", **more})
    return (await phone.until("agent_accounts"))[-1]["data"]


async def _do(phone, kind, **more):  # noqa: F811
    await phone.send_action({"kind": kind, "request_id": "r", **more})
    seen = await phone.until("agent_account_result")
    snapshots = [e["data"] for e in seen if e["type"] == "agent_accounts"]
    return seen[-1]["data"], snapshots[-1] if snapshots else None


def _by_id(snapshot):
    return {entry["id"]: entry for entry in snapshot["accounts"]}


@pytest.mark.asyncio
async def test_with_nothing_added_there_is_the_computers_login(phone, computer):  # noqa: F811
    snapshot = await _ask(phone)
    assert [entry["id"] for entry in snapshot["accounts"]] == ["claude", "codex"]
    own = snapshot["accounts"][0]
    assert (own["name"], own["address"], own["organization"], own["status"]) == (
        "Computer's login", "me@work.example", "Orion", "signed_in",
    )
    assert snapshot["usual"] == {"claude_code": "claude", "codex": "codex"}
    assert own["sign_in_command"] is None and snapshot["included"] is True and snapshot["offer_at_limit"] is True


@pytest.mark.asyncio
async def test_adding_an_account_and_signing_in(phone, computer, monkeypatch):  # noqa: F811
    monkeypatch.setattr(accounts_view, "LOOK_EVERY_SECONDS", 0.05)
    result, snapshot = await _do(phone, "add_agent_account", agent=CLAUDE, name=" Personal ")
    assert result == {"request_id": "r", "ok": True, "reason": None, "code": None, "account_id": "claude-2"}
    entry = _by_id(snapshot)["claude-2"]
    folder = computer.daemon.accounts.store.get("claude-2").folder
    assert (entry["name"], entry["status"], entry["address"]) == ("Personal", "new", None)
    assert entry["sign_in_command"].startswith(f"CLAUDE_CONFIG_DIR={folder} ") and os.path.isdir(folder)

    # The person runs the command. Nobody asks again.
    _sign_in(computer.daemon.accounts.store.get("claude-2"), HOME)
    entry = _by_id((await phone.until("agent_accounts"))[-1]["data"])["claude-2"]
    assert (entry["status"], entry["address"], entry["plan"], entry["signed_in_until"]) == (
        "signed_in", "me@home.example", "max", "2027-02-01",
    )
    assert entry["problem"] is None


@pytest.mark.asyncio
async def test_the_look_for_a_sign_in_ends(phone, computer, monkeypatch):  # noqa: F811
    monkeypatch.setattr(accounts_view, "LOOK_EVERY_SECONDS", 0.02)
    monkeypatch.setattr(accounts_view, "WATCH_SECONDS", 0.1)
    await _ask(phone, watch=True)
    view = computer.daemon.accounts_view
    await _wait_until(lambda: view._watching is not None and view._watching.done())


@pytest.mark.asyncio
@pytest.mark.parametrize("more, reason", [
    ({"agent": CLAUDE, "name": ""}, "Give the account a name."),
    ({"agent": "gemini", "name": "x"}, "does not know that agent"),
    ({}, "does not know that agent"),
])
async def test_an_account_that_cannot_be_added(phone, computer, more, reason):  # noqa: F811
    result, snapshot = await _do(phone, "add_agent_account", **more)
    assert result["ok"] is False and reason in result["reason"] and len(snapshot["accounts"]) == 2


@pytest.mark.asyncio
async def test_renaming(phone, computer):  # noqa: F811
    await _do(phone, "add_agent_account", agent=CLAUDE, name="Personal")
    result, snapshot = await _do(phone, "rename_agent_account", account_id="claude-2", name="Private")
    assert result["ok"] and _by_id(snapshot)["claude-2"]["name"] == "Private"
    for account_id in ("claude", "claude-9", None):
        assert (await _do(phone, "rename_agent_account", account_id=account_id, name="x"))[0]["ok"] is False


@pytest.mark.asyncio
async def test_removing_signs_out_and_keeps_the_sessions(phone, computer):  # noqa: F811
    await _do(phone, "add_agent_account", agent=CLAUDE, name="Personal")
    account = computer.daemon.accounts.store.get("claude-2")
    _sign_in(account, HOME)
    session_id = (await _start(phone, "claude-2"))["session_id"]
    await phone.say(session_id, "hi")
    await phone.until("waiting_for_input")

    # A sign-out that does not work leaves it where it can be seen.
    result, snapshot = await _do(phone, "remove_agent_account", account_id="claude-2")
    assert result["ok"] is False and "could not be signed out" in result["reason"] and "claude-2" in _by_id(snapshot)

    script = Path(computer.script)
    script.write_text(script.read_text().replace(
        "#!/bin/sh\n", '#!/bin/sh\n[ "$2" = logout ] && { rm "$CLAUDE_CONFIG_DIR/.claude.json"; exit 0; }\n'
    ))
    result, snapshot = await _do(phone, "remove_agent_account", account_id="claude-2")
    assert result["ok"] is True and list(_by_id(snapshot)) == ["claude", "codex"]
    assert "me@home.example" not in json.dumps(snapshot)
    assert computer.row(session_id).status == "active"
    assert (await _do(phone, "remove_agent_account", account_id="claude-2"))[0]["ok"] is False


@pytest.mark.asyncio
async def test_an_account_at_work_is_not_removed(phone, computer, monkeypatch):  # noqa: F811
    await _do(phone, "add_agent_account", agent=CLAUDE, name="Personal")
    _sign_in(computer.daemon.accounts.store.get("claude-2"), HOME)
    session_id = (await _start(phone, "claude-2"))["session_id"]
    monkeypatch.setattr(_Claude, "busy", True)
    await phone.say(session_id, "long work")
    await phone.until("user_message")
    result, _ = await _do(phone, "remove_agent_account", account_id="claude-2")
    assert result["ok"] is False and "is working" in result["reason"]


@pytest.mark.asyncio
async def test_the_computers_login_cannot_be_removed(phone, computer):  # noqa: F811
    result, _ = await _do(phone, "remove_agent_account", account_id="claude")
    assert result["ok"] is False and computer.login_file.exists()


@pytest.mark.asyncio
async def test_a_saved_token_is_an_account_that_can_only_be_removed(phone, computer):  # noqa: F811
    config = computer.daemon.config
    config.personal_oauth_token, config.active_account = "sk-ant-oat01-SECRET", "personal"
    snapshot = await _ask(phone)
    entry = _by_id(snapshot)["claude-token"]
    assert snapshot["usual"]["claude_code"] == "claude-token"
    assert (entry["kind"], entry["name"]) == ("secret", "My token") and "SECRET" not in json.dumps(snapshot)
    assert (await _do(phone, "rename_agent_account", account_id="claude-token", name="x"))[0]["ok"] is False
    # An older app still turns the switch.
    await phone.send_action({"kind": "set_active_account", "active_account": "vscode"})
    await phone.until("account_settings")
    assert config.active_account == "vscode"
    result, snapshot = await _do(phone, "remove_agent_account", account_id="claude-token")
    assert result["ok"] and "claude-token" not in _by_id(snapshot) and config.personal_oauth_token is None


@pytest.mark.asyncio
async def test_the_computers_login_names_the_added_account_it_is(phone, computer):  # noqa: F811
    await _do(phone, "add_agent_account", agent=CLAUDE, name="Work")
    _sign_in(computer.daemon.accounts.store.get("claude-2"), WORK)
    await _ask(phone)
    assert _by_id(await _ask(phone))["claude"]["same_as"] == "claude-2"
    computer.sign_in(HOME)
    assert _by_id(await _ask(phone))["claude"]["same_as"] is None


@pytest.mark.asyncio
async def test_the_same_account_added_twice_says_so(phone, computer):  # noqa: F811
    for name in ("Personal", "Another"):
        await _do(phone, "add_agent_account", agent=CLAUDE, name=name)
    _sign_in(computer.daemon.accounts.store.get("claude-2"), HOME)
    await _ask(phone)
    _sign_in(computer.daemon.accounts.store.get("claude-3"), HOME)
    entry = _by_id(await _ask(phone))["claude-3"]
    assert entry["status"] == "twin" and "“Personal”" in entry["problem"] and entry["sign_in_command"]
    assert "same account" in (await _start(phone, "claude-3", cwd="/tmp"))["data"]["reason"]
    # Signed in again with the right one.
    _sign_in(computer.daemon.accounts.store.get("claude-3"), OTHER)
    assert _by_id(await _ask(phone))["claude-3"]["status"] == "signed_in"


@pytest.mark.asyncio
async def test_every_phone_hears_of_a_change(phone, computer, relay, companion_token):  # noqa: F811
    db = relay[0].state.db
    computer_device = auth.authenticate(db, companion_token, expected_kind="companion")
    # On the free plan the relay pauses every phone but one.
    db.execute(
        "INSERT INTO owner_grants (account_id, until, revoked_at, created_at, note) VALUES (?, NULL, NULL, ?, 'test')",
        (computer_device.account_id, "2026-01-01T00:00:00+00:00"),
    )
    _, token = auth.create_device(db, "phone", account_id=computer_device.account_id)
    other = await _Phone.connect(computer.port, token)
    try:
        await phone.send_action({"kind": "add_agent_account", "agent": CLAUDE, "name": "Personal", "request_id": "r"})
        assert "claude-2" in _by_id((await other.until("agent_accounts"))[-1]["data"])
    finally:
        await other.close()


@pytest.mark.asyncio
async def test_whether_the_card_offers_other_accounts(phone, computer):  # noqa: F811
    assert (await _ask(phone, "set_offer_accounts_at_limit", on=False))["offer_at_limit"] is False
    assert (await _ask(phone, "set_offer_accounts_at_limit", on="yes"))["offer_at_limit"] is False
    assert (await _ask(phone))["offer_at_limit"] is False, "what the person chose stays"
    assert (await _ask(phone, "set_offer_accounts_at_limit", on=True))["offer_at_limit"] is True


@pytest.mark.asyncio
async def test_added_accounts_are_part_of_pro(phone, computer, plan):  # noqa: F811
    await _do(phone, "add_agent_account", agent=CLAUDE, name="Personal")
    _sign_in(computer.daemon.accounts.store.get("claude-2"), HOME)
    session_id = (await _start(phone, "claude-2"))["session_id"]
    await phone.say(session_id, "first")
    await phone.until("waiting_for_input")

    plan["tier"] = "free"
    assert (await _ask(phone))["included"] is False
    refused = await _start(phone, "claude-2")
    assert refused["data"]["code"] == "pro" and refused["type"] == "session_start_failed"
    assert (await _do(phone, "add_agent_account", agent=CLAUDE, name="Third"))[0]["code"] == "pro"
    assert (await _start(phone, "claude"))["type"] == "session_started"
    # The session that was open when Pro ended.
    await phone.say(session_id, "second")
    told = (await phone.until("error"))[-1]["data"]
    assert told["code"] == "pro" and "was not sent" in told["message"] and computer.heard() == ["first"]

    plan["tier"] = "pro"
    await phone.say(session_id, "third")
    await _wait_until(lambda: computer.heard() == ["first", "third"])


@pytest.mark.asyncio
async def test_a_phone_hears_when_the_plan_ends_and_not_what_it_was(phone, computer, plan):  # noqa: F811
    view = computer.daemon.accounts_view
    await view.note_plan(None)
    assert await phone.silent(0.2) == []
    plan["tier"] = "free"
    await view.note_plan("pro")
    assert (await phone.until("agent_accounts"))[-1]["data"]["included"] is False


@pytest.mark.asyncio
@pytest.mark.parametrize("last, included", [("pro", True), ("free", False), (None, False)])
async def test_the_last_plan_counts_until_the_relay_has_said_it_again(phone, computer, plan, last, included):  # noqa: F811
    # The table is there from the first write on, and nothing need have been written yet.
    computer.daemon.accounts.store.set_setting("offer_at_limit", "off")
    with sqlite3.connect(computer.daemon.session_registry_path) as conn:
        conn.execute("DELETE FROM agent_account_settings")
    plan["tier"] = last
    await computer.daemon.accounts_view.note_plan(None)
    plan["tier"] = None
    assert computer.daemon.accounts.included() is included


@pytest.mark.asyncio
async def test_a_past_session_names_its_account_when_that_is_known(phone, computer, monkeypatch, tmp_path):  # noqa: F811
    monkeypatch.setattr("companion.history.DEFAULT_PROJECTS_DIR", str(computer.projects))
    cwd = str(tmp_path / "repo")
    os.makedirs(cwd)
    ids = [f"{n}1111111-1111-4111-8111-111111111111" for n in "123"]
    for session_id, owner in zip(ids, (HOME, WORK, None)):
        computer.write_chat(session_id, owner, cwd=cwd)
    listing = {"kind": "list_project_sessions", "cwd": cwd}
    await phone.send_action(listing)
    plain = (await phone.until("session_history_list"))[-1]["data"]["sessions"]
    assert len(plain) == 3 and not [s for s in plain if "account_id" in s], "nothing to tell apart"

    await _do(phone, "add_agent_account", agent=CLAUDE, name="Personal")
    _sign_in(computer.daemon.accounts.store.get("claude-2"), HOME)
    await _ask(phone)
    await phone.send_action(listing)
    named = {s["session_id"]: s.get("account_id") for s in (await phone.until("session_history_list"))[-1]["data"]["sessions"]}
    assert named == {ids[0]: "claude-2", ids[1]: "claude", ids[2]: None}


@pytest.mark.asyncio
async def test_a_project_names_the_account_it_was_last_started_with(phone, computer, monkeypatch):  # noqa: F811
    await _do(phone, "add_agent_account", agent=CLAUDE, name="Personal")
    _sign_in(computer.daemon.accounts.store.get("claude-2"), HOME)
    await _start(phone, "claude-2")
    path = os.path.realpath("/tmp/some-repo")
    monkeypatch.setattr("companion.projects.list_projects", lambda *a: [{"path": path, "name": "some-repo"}, {"path": "/x", "name": "x"}])
    await phone.send_action({"kind": "list_projects"})
    first, second = (await phone.until("project_list"))[-1]["data"]["projects"]
    assert first["accounts"] == {CLAUDE: "claude-2"} and "accounts" not in second
