"""Codex's questions through the daemon and a real relay, with the scripted Codex of the end-to-end stack: rules, a late
answer, a restart while one waits, and what is kept of the choice."""
from __future__ import annotations

import asyncio

import pytest

pytest.importorskip("openai_codex")

from companion import permission_rules
from companion.adapters.codex_adapter import CodexCannotAsk
from companion.agent_accounts import CLAUDE, CODEX
from companion.daemon import CompanionDaemon
from companion.handover import _asks_as_before, _Source
from companion.tests.test_codex_accounts import computer  # noqa: F401 - fixture
from companion.tests.test_daemon import (
    _fast_config,
    _wait_until,
    companion_token,  # noqa: F401 - fixture
    phone_token,  # noqa: F401 - fixture
    relay,  # noqa: F401 - fixture
)
from companion.tests.test_login_gate import login_file, phone  # noqa: F401
from companion.tests.test_session_accounts import _start

pytestmark = pytest.mark.asyncio
RUN = "please run: echo hello >> made.txt"


async def _asking(phone, computer, sandbox="workspace_write"):  # noqa: F811
    folder = _project(computer)
    folder.mkdir()
    how = {"permission_mode": "default", "sandbox": sandbox}
    return (await _start(phone, None, str(folder), agent="codex", **how))["session_id"]


def _project(computer):  # noqa: F811
    return computer.tmp_path / "project"


async def _request(phone, session_id):  # noqa: F811
    await phone.say(session_id, RUN)
    return (await phone.until("permission_request"))[-1]


async def _answer(phone, session_id, request, decision="allow", **more):  # noqa: F811
    await phone.send_action(
        {
            "kind": "respond_to_permission", "session_id": session_id, "request_id": request["data"]["request_id"],
            "decision": decision, **more,
        }
    )


async def test_the_choice_is_kept_and_an_older_phones_session_has_none(phone, computer):  # noqa: F811
    asking = await _asking(phone, computer)
    older = (await _start(phone, None, agent="codex", sandbox="workspace_write"))["session_id"]

    assert computer.row(asking).permission_mode == "default"
    assert computer.row(older).permission_mode is None

    await phone.send_action({"kind": "set_session_permission_mode", "session_id": asking, "permission_mode": "auto"})
    await phone.until("session_permission_mode")
    await _wait_until(lambda: computer.row(asking).permission_mode == "auto")
    # A mode of Claude's that Codex does not have.
    await phone.send_action({"kind": "set_session_permission_mode", "session_id": asking, "permission_mode": "acceptEdits"})
    await phone.send_action({"kind": "set_session_model", "session_id": asking, "model": "m"})
    await phone.until("session_model")
    assert computer.row(asking).permission_mode == "auto"


async def test_a_session_asks_again_after_a_restart(phone, computer):  # noqa: F811
    session_id = await _asking(phone, computer)
    await phone.say(session_id, "hello")
    await phone.until("waiting_for_input")
    await computer.stop()
    await computer.start()

    request = await _request(phone, session_id)

    assert request["session_id"] == session_id
    assert computer.codex.clients[-1].thread_start_kwargs[-1]["resumed"]
    assert computer.codex.clients[-1].approvals[-1]["approvalsReviewer"] == "user"


async def test_a_codex_that_cannot_be_relied_on_to_ask_says_so_when_a_session_goes_on(phone, computer, monkeypatch):  # noqa: F811
    session_id = await _asking(phone, computer)
    await phone.say(session_id, "hello")
    await phone.until("waiting_for_input")
    await computer.stop()
    await computer.start()

    async def cannot(*args, **how):
        raise CodexCannotAsk("Nobody looked at this one.")

    monkeypatch.setattr(computer.daemon.codex_adapter, "connect", cannot)
    await phone.say(session_id, "go on")

    assert (await phone.until("error"))[-1]["data"]["message"] == "Your message was not sent. Nobody looked at this one."


async def test_a_conversation_that_was_begun_anew_is_kept_under_its_new_name(phone, computer, monkeypatch):  # noqa: F811
    """A restart would else look for one that Codex does not have."""
    session_id = await _asking(phone, computer)
    before = computer.row(session_id).thread_id
    adapter = computer.daemon.codex_adapter
    monkeypatch.setattr(adapter, "thread_of", lambda _: "another")

    adapter.on_new_thread(session_id)

    await _wait_until(lambda: computer.row(session_id).thread_id == "another")
    assert before != "another"


async def test_a_restart_while_a_question_waits_settles_it_as_not_allowed(phone, computer):  # noqa: F811
    session_id = await _asking(phone, computer)
    request = await _request(phone, session_id)
    # Killed, not stopped: nothing of its own says goodbye.
    waiting = computer.daemon.codex_adapter
    waiting._sessions[session_id].client.listen(None)
    waiting._sessions.clear()
    await computer.stop()
    await computer.start()

    resolved = (await phone.until("permission_resolved"))[-1]

    assert (resolved["data"]["request_id"], resolved["data"]["decision"]) == (request["data"]["request_id"], "deny")
    # The answer that was on its way meanwhile.
    await _answer(phone, session_id, request, client_action_id="tap-1")
    late = (await phone.until("action_rejected"))[-1]
    assert (late["data"]["reason"], late["data"]["client_action_id"]) == ("not_pending", "tap-1")
    await asyncio.sleep(0.2)
    assert not (_project(computer) / "made.txt").exists()


async def test_a_daemons_own_adapter_looks_for_rules_where_they_are_saved(tmp_path):
    daemon = CompanionDaemon(_fast_config(1, "token"), session_registry_path=str(tmp_path / "registry.db"))

    assert daemon.codex_adapter.permission_rules_path == daemon.permission_rules_path == str(tmp_path / "registry.db")


async def test_always_allow_saves_a_rule_that_answers_the_next_time(phone, computer):  # noqa: F811
    computer.daemon.codex_adapter.permission_rules_path = computer.daemon.permission_rules_path
    session_id = await _asking(phone, computer, "full_access")
    request = await _request(phone, session_id)
    assert request["data"]["rule_eligible"] is True

    await _answer(phone, session_id, request, remember="project")
    saved = (await phone.until("permission_rule_saved"))[-1]
    await phone.until("waiting_for_input")

    assert (saved["data"]["rule"]["tool"], saved["data"]["rule"]["command"]) == ("Bash", "echo hello >> made.txt")
    assert len(permission_rules.list_rules(computer.daemon.permission_rules_path)) == 1
    again = await _request(phone, session_id)
    assert (again["data"]["auto_approved"], again["data"]["judged_by"]) == (True, "rule")
    await phone.until("waiting_for_input")
    assert (_project(computer) / "made.txt").read_text() == "hello\nhello\n"


async def test_a_rule_that_was_not_offered_is_not_saved_for_a_phone_that_asks(phone, computer):  # noqa: F811
    session_id = await _asking(phone, computer, "workspace_write")
    request = await _request(phone, session_id)
    assert request["data"]["rule_eligible"] is False

    await _answer(phone, session_id, request, remember="project")

    seen = await phone.until("waiting_for_input")
    assert "permission_rule_saved" not in [event["type"] for event in seen]
    assert permission_rules.list_rules(computer.daemon.permission_rules_path) == []


async def test_settings_of_the_project_are_said_with_every_start(phone, computer):  # noqa: F811
    computer.codex.project_settings = True
    folder = _project(computer)
    folder.mkdir()
    started = await _start(phone, None, str(folder), agent="codex")
    assert started["data"]["project_settings"] is True
    await phone.say(started["session_id"], "hello")
    await phone.until("waiting_for_input")
    await computer.stop()
    await computer.start()

    await phone.say(started["session_id"], "again")

    assert (await phone.until("session_started"))[-1]["data"]["project_settings"] is True


async def test_a_new_connection_tells_the_relay_which_questions_still_wait(phone, computer):  # noqa: F811
    """The relay drops the rest from the list of what waits, so without them this one would vanish from it."""
    request = await _request(phone, await _asking(phone, computer))

    assert computer.daemon._hello()["pending_request_ids"] == [request["data"]["request_id"]]


async def test_an_unknown_choice_starts_nothing(phone, computer):  # noqa: F811
    await phone.send_action(
        {
            "kind": "start_session", "agent": "codex", "cwd": "/tmp", "permission_mode": "bypassPermissions",
            "client_request_id": "odd",
        }
    )

    assert (await phone.until("session_start_failed"))[-1]["data"]["client_request_id"] == "odd"
    assert computer.daemon.codex_adapter.discover_sessions() == []


@pytest.mark.parametrize(
    ("agent", "mode", "expected"),
    [
        (CLAUDE, None, "default"),
        (CLAUDE, "default", "default"),
        (CLAUDE, "acceptEdits", "default"),
        (CLAUDE, "auto", None),
        (CLAUDE, "bypassPermissions", None),
        # Claude asks when it is told nothing.
        (CODEX, "auto", None),
        (CODEX, "default", None),
    ],
)
async def test_who_was_asked_by_one_agent_is_asked_by_the_other(agent, mode, expected):
    assert _asks_as_before(_Source("s", agent, None, "/", None, mode, None, None)) == expected
