"""Project rules: "always allow" for one exact command or one edit tool, per project, behind the never-allow list."""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest
from claude_agent_sdk import ToolPermissionContext

from companion import cli, permission_rules
from companion.actions import sessions as session_actions
from companion.actions import settings as settings_actions
from companion.adapters.observe_adapter import ObserveAdapter
from companion.adapters.sdk_adapter import SDKAdapter
from companion.tests.test_observe_adapter import FAST_POLL, _send_hook_async, _short_socket_path, _wait_until
from companion.tests.test_sdk_adapter import FakeSDKClient


@pytest.fixture
def projects(tmp_path):
    """Two git projects and the rules file."""
    a = tmp_path / "project-a"
    b = tmp_path / "project-b"
    for project in (a, b):
        (project / ".git").mkdir(parents=True)
        (project / "src").mkdir()
    return SimpleNamespace(a=str(a), b=str(b), rules=str(tmp_path / "registry.db"))


def _bash(command):
    return {"command": command}


# --- the module ------------------------------------------------------------------------------------------------


def test_the_project_is_the_git_root_of_the_session_folder(projects):
    assert permission_rules.project_for(projects.a + "/src") == projects.a


def test_a_folder_outside_git_is_its_own_project(tmp_path):
    folder = tmp_path / "loose"
    folder.mkdir()
    assert permission_rules.project_for(str(folder)) == str(folder.resolve())


def test_a_rule_matches_only_the_exact_command_in_its_own_project(projects):
    assert permission_rules.remember("Bash", _bash("npm test"), projects.a, projects.rules)
    assert permission_rules.matches("Bash", _bash("npm test"), projects.a + "/src", projects.rules)
    assert not permission_rules.matches("Bash", _bash("npm test && rm -rf build"), projects.a, projects.rules)
    assert not permission_rules.matches("Bash", _bash("npm test"), projects.b, projects.rules)


def test_an_edit_rule_covers_the_whole_tool_but_only_inside_the_project(projects):
    assert permission_rules.remember("Edit", {"file_path": projects.a + "/src/a.py"}, projects.a, projects.rules)
    assert permission_rules.matches("Edit", {"file_path": projects.a + "/src/b.py"}, projects.a, projects.rules)
    assert not permission_rules.matches("Edit", {"file_path": projects.b + "/src/b.py"}, projects.a, projects.rules)
    assert not permission_rules.matches("Edit", {"file_path": projects.a + "/.env"}, projects.a, projects.rules)
    assert not permission_rules.matches("Write", {"file_path": projects.a + "/src/b.py"}, projects.a, projects.rules)


@pytest.mark.parametrize(
    "tool,tool_input",
    [
        ("Bash", _bash("git push origin main")),
        ("AskUserQuestion", {"questions": [{"question": "Red or blue?", "options": []}]}),
        ("WebFetch", {"url": "https://example.com"}),
        ("mcp__github__create_issue", {"title": "x"}),
        ("Bash", {}),
    ],
)
def test_ineligible_calls_can_never_be_remembered_or_matched(projects, tool, tool_input):
    assert permission_rules.is_rule_eligible(tool, tool_input, projects.a) is False
    assert permission_rules.remember(tool, tool_input, projects.a, projects.rules) is None
    assert permission_rules.matches(tool, tool_input, projects.a, projects.rules) is False


def test_a_rule_stored_for_a_command_now_on_the_never_allow_list_does_not_apply(projects):
    """Written straight to the table, as if stored before the never-allow list grew to cover it."""
    permission_rules.remember("Bash", _bash("npm test"), projects.a, projects.rules)
    import sqlite3

    with sqlite3.connect(projects.rules) as conn:
        conn.execute(
            "INSERT INTO permission_rules VALUES (?, 'Bash', 'git push', '2026-01-01')", (projects.a,)
        )
    assert not permission_rules.matches("Bash", _bash("git push"), projects.a, projects.rules)


def test_removing_a_rule_stops_it_matching(projects):
    permission_rules.remember("Bash", _bash("npm test"), projects.a, projects.rules)
    assert permission_rules.remove_rule(projects.a, "Bash", "npm test", projects.rules)
    assert not permission_rules.matches("Bash", _bash("npm test"), projects.a, projects.rules)
    assert permission_rules.list_rules(projects.rules) == []


# --- SDK sessions -----------------------------------------------------------------------------------------------


@pytest.fixture
async def sdk(projects):
    clients = {}

    def factory(options):
        clients["latest"] = FakeSDKClient(options)
        return clients["latest"]

    adapter = SDKAdapter(client_factory=factory, permission_rules_path=projects.rules)
    adapter._test_clients = clients
    yield adapter
    await adapter.disconnect_all()


async def _sdk_session(sdk, cwd):
    await sdk.connect("s1", cwd=cwd)
    events = sdk.subscribe("s1")
    await events.__anext__()  # session_started
    return sdk._test_clients["latest"], events


@pytest.mark.asyncio
async def test_a_rule_approves_the_command_in_a_new_sdk_session_and_says_so(sdk, projects):
    permission_rules.remember("Bash", _bash("npm test"), projects.a, projects.rules)
    client, events = await _sdk_session(sdk, projects.a)
    result = await asyncio.wait_for(
        client.options.can_use_tool("Bash", _bash("npm test"), ToolPermissionContext(tool_use_id="t1")), timeout=1
    )
    assert result.behavior == "allow"
    event = await events.__anext__()
    assert (event.type, event.data["auto_approved"], event.data["judged_by"]) == ("permission_request", True, "rule")


@pytest.mark.asyncio
async def test_a_chained_command_still_prompts_in_an_sdk_session(sdk, projects):
    permission_rules.remember("Bash", _bash("npm test"), projects.a, projects.rules)
    client, events = await _sdk_session(sdk, projects.a)
    call = asyncio.create_task(
        client.options.can_use_tool("Bash", _bash("npm test && rm -rf build"), ToolPermissionContext(tool_use_id="t1"))
    )
    event = await asyncio.wait_for(events.__anext__(), timeout=1)
    assert event.type == "permission_request" and "auto_approved" not in event.data
    assert event.data["rule_eligible"] is False  # rm -rf is on the never-allow list
    await sdk.respond_to_permission("s1", "t1", "deny")
    await asyncio.wait_for(call, timeout=1)


@pytest.mark.asyncio
async def test_a_rule_for_a_denylisted_command_never_applies_in_an_sdk_session(sdk, projects):
    import sqlite3

    permission_rules.remember("Bash", _bash("npm test"), projects.a, projects.rules)  # creates the table
    with sqlite3.connect(projects.rules) as conn:
        conn.execute("INSERT INTO permission_rules VALUES (?, 'Bash', 'git push', 'x')", (projects.a,))
    client, events = await _sdk_session(sdk, projects.a)
    call = asyncio.create_task(
        client.options.can_use_tool("Bash", _bash("git push"), ToolPermissionContext(tool_use_id="t1"))
    )
    event = await asyncio.wait_for(events.__anext__(), timeout=1)
    assert "auto_approved" not in event.data
    await sdk.respond_to_permission("s1", "t1", "deny")
    await asyncio.wait_for(call, timeout=1)


@pytest.mark.asyncio
async def test_a_structured_question_is_never_matched_and_never_eligible(sdk, projects):
    client, events = await _sdk_session(sdk, projects.a)
    question = {"questions": [{"question": "Red or blue?", "options": [{"label": "Red"}]}]}
    call = asyncio.create_task(
        client.options.can_use_tool("AskUserQuestion", question, ToolPermissionContext(tool_use_id="t1"))
    )
    event = await asyncio.wait_for(events.__anext__(), timeout=1)
    assert event.data["rule_eligible"] is False
    await sdk.respond_to_permission("s1", "t1", "allow", message="Red")
    await asyncio.wait_for(call, timeout=1)


@pytest.mark.asyncio
async def test_pending_requests_are_reported_for_the_hello(sdk, projects):
    client, events = await _sdk_session(sdk, projects.a)
    call = asyncio.create_task(
        client.options.can_use_tool("Bash", _bash("npm test"), ToolPermissionContext(tool_use_id="t1"))
    )
    await asyncio.wait_for(events.__anext__(), timeout=1)
    assert sdk.pending_request_ids() == ["t1"]
    assert sdk.pending_request("s1", "t1") == ("Bash", _bash("npm test"), projects.a)
    await sdk.respond_to_permission("s1", "t1", "allow")
    await asyncio.wait_for(call, timeout=1)
    assert sdk.pending_request_ids() == []


# --- answering from the phone ---------------------------------------------------------------------------------


def _ctx(projects):
    return SimpleNamespace(permission_rules_path=projects.rules)


@pytest.mark.asyncio
async def test_allow_with_remember_stores_the_rule_and_allows(sdk, projects):
    client, events = await _sdk_session(sdk, projects.a)
    call = asyncio.create_task(
        client.options.can_use_tool("Bash", _bash("npm test"), ToolPermissionContext(tool_use_id="t1"))
    )
    await asyncio.wait_for(events.__anext__(), timeout=1)
    await session_actions.on_respond_to_permission(
        _ctx(projects),
        sdk,
        "s1",
        # The command and project the phone sends are ignored: the rule comes from the pending request.
        {
            "request_id": "t1",
            "decision": "allow",
            "remember": "project",
            "command": "rm -rf /",
            "project": "/",
            "client_action_id": "act-9",
        },
    )
    assert (await asyncio.wait_for(call, timeout=1)).behavior == "allow"
    assert [(r.project, r.tool, r.command) for r in permission_rules.list_rules(projects.rules)] == [
        (projects.a, "Bash", "npm test")
    ]
    # The phone is told exactly which rule was saved, so it can offer Undo.
    saved = await asyncio.wait_for(events.__anext__(), timeout=1)
    assert saved.type == "permission_rule_saved"
    assert saved.data["request_id"] == "t1"
    assert saved.data["client_action_id"] == "act-9"
    assert {k: saved.data["rule"][k] for k in ("project", "tool", "command")} == {
        "project": projects.a,
        "tool": "Bash",
        "command": "npm test",
    }

    second = await asyncio.wait_for(
        client.options.can_use_tool("Bash", _bash("npm test"), ToolPermissionContext(tool_use_id="t2")), timeout=1
    )
    assert second.behavior == "allow"


@pytest.mark.asyncio
async def test_a_rules_file_that_cannot_be_written_still_lets_the_allow_through(sdk, projects, monkeypatch):
    def broken(*_args, **_kwargs):
        raise permission_rules.sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(permission_rules, "remember", broken)
    client, events = await _sdk_session(sdk, projects.a)
    call = asyncio.create_task(
        client.options.can_use_tool("Bash", _bash("npm test"), ToolPermissionContext(tool_use_id="t1"))
    )
    await asyncio.wait_for(events.__anext__(), timeout=1)
    await session_actions.on_respond_to_permission(
        _ctx(projects), sdk, "s1", {"request_id": "t1", "decision": "allow", "remember": "project"}
    )
    assert (await asyncio.wait_for(call, timeout=1)).behavior == "allow"


@pytest.mark.asyncio
async def test_a_rules_file_that_cannot_be_read_asks_the_phone_instead_of_failing(sdk, projects):
    # A directory where the database should be: sqlite cannot open it.
    import os

    os.makedirs(projects.rules)
    client, events = await _sdk_session(sdk, projects.a)
    call = asyncio.create_task(
        client.options.can_use_tool("Bash", _bash("npm test"), ToolPermissionContext(tool_use_id="t1"))
    )
    asked = await asyncio.wait_for(events.__anext__(), timeout=1)
    assert asked.type == "permission_request"
    assert not asked.data.get("auto_approved")
    await session_actions.on_respond_to_permission(_ctx(projects), sdk, "s1", {"request_id": "t1", "decision": "deny"})
    assert (await asyncio.wait_for(call, timeout=1)).behavior == "deny"


def test_an_edit_rule_never_covers_files_that_decide_what_runs(projects):
    assert permission_rules.remember("Edit", {"file_path": projects.a + "/src/a.py"}, projects.a, projects.rules)
    for relative in (".git/hooks/pre-commit", ".claude/settings.json", "package.json", "scripts/run.sh", ".mcp.json"):
        assert not permission_rules.matches(
            "Edit", {"file_path": projects.a + "/" + relative}, projects.a, projects.rules
        ), relative


@pytest.mark.asyncio
async def test_deny_with_remember_stores_nothing(sdk, projects):
    client, events = await _sdk_session(sdk, projects.a)
    call = asyncio.create_task(
        client.options.can_use_tool("Bash", _bash("npm test"), ToolPermissionContext(tool_use_id="t1"))
    )
    await asyncio.wait_for(events.__anext__(), timeout=1)
    await session_actions.on_respond_to_permission(
        _ctx(projects), sdk, "s1", {"request_id": "t1", "decision": "deny", "remember": "project"}
    )
    await asyncio.wait_for(call, timeout=1)
    assert permission_rules.list_rules(projects.rules) == []


@pytest.mark.asyncio
async def test_answering_a_request_that_is_no_longer_pending_is_rejected(sdk, projects):
    _client, events = await _sdk_session(sdk, projects.a)
    await session_actions.on_respond_to_permission(
        _ctx(projects), sdk, "s1", {"request_id": "gone", "decision": "allow", "client_action_id": "act-1"}
    )
    event = await asyncio.wait_for(events.__anext__(), timeout=1)
    assert event.type == "action_rejected"
    assert event.data == {"request_id": "gone", "reason": "not_pending", "client_action_id": "act-1"}
    assert event.to_dict()["transient"] is True


@pytest.mark.asyncio
async def test_removing_a_rule_from_the_phone_makes_the_next_call_prompt(sdk, projects):
    permission_rules.remember("Bash", _bash("npm test"), projects.a, projects.rules)
    sent = []

    class _Ws:
        async def send(self, raw):
            sent.append(json.loads(raw))

    ctx = SimpleNamespace(permission_rules_path=projects.rules, config=SimpleNamespace(device_token="t"))
    await settings_actions.on_remove_permission_rule(
        ctx, _Ws(), {"project": projects.a, "tool": "Bash", "command": "npm test"}
    )
    assert sent[-1]["event"]["type"] == "permission_rules"
    assert sent[-1]["event"]["data"]["rules"] == []

    client, events = await _sdk_session(sdk, projects.a)
    call = asyncio.create_task(
        client.options.can_use_tool("Bash", _bash("npm test"), ToolPermissionContext(tool_use_id="t1"))
    )
    event = await asyncio.wait_for(events.__anext__(), timeout=1)
    assert "auto_approved" not in event.data
    await sdk.respond_to_permission("s1", "t1", "deny")
    await asyncio.wait_for(call, timeout=1)


@pytest.mark.asyncio
async def test_listing_rules_sends_them_as_a_snapshot(projects):
    permission_rules.remember("Bash", _bash("npm test"), projects.a, projects.rules)
    sent = []

    class _Ws:
        async def send(self, raw):
            sent.append(json.loads(raw))

    ctx = SimpleNamespace(permission_rules_path=projects.rules, config=SimpleNamespace(device_token="t"))
    await settings_actions.handle_list_permission_rules(ctx, _Ws())
    event = sent[0]["event"]
    assert event["session_id"] == "_permission_rules" and event["transient"] is True
    assert [(r["tool"], r["command"]) for r in event["data"]["rules"]] == [("Bash", "npm test")]


# --- observed sessions -----------------------------------------------------------------------------------------


@pytest.fixture
async def observe(tmp_path, projects):
    projects_dir = tmp_path / "transcripts"
    (projects_dir / "repo").mkdir(parents=True)
    (projects_dir / "repo" / "session-o.jsonl").touch()
    adapter = ObserveAdapter(
        projects_dir=str(projects_dir),
        socket_path=_short_socket_path(),
        watch_poll_interval=FAST_POLL,
        tail_poll_interval=FAST_POLL,
        permission_rules_path=projects.rules,
    )
    await adapter.start()
    await _wait_until(lambda: "session-o" in adapter.discover_sessions())
    yield adapter
    await adapter.stop()


def _hook(cwd, command, tool_use_id="h1"):
    return {
        "session_id": "session-o",
        "tool_use_id": tool_use_id,
        "tool_name": "Bash",
        "tool_input": _bash(command),
        "cwd": cwd,
    }


@pytest.mark.asyncio
async def test_an_observed_session_honours_a_rule_with_auto_approve_off(observe, projects):
    permission_rules.remember("Bash", _bash("npm test"), projects.a, projects.rules)
    events = observe.subscribe("session-o")
    await events.__anext__()  # session_started
    response = await _send_hook_async(observe.socket_path, "PermissionRequest", _hook(projects.a, "npm test"))
    assert response == {"permissionDecision": "allow", "permissionDecisionReason": ""}
    event = await asyncio.wait_for(events.__anext__(), timeout=2)
    assert event.data["judged_by"] == "rule"


@pytest.mark.asyncio
async def test_an_observed_session_never_rule_approves_a_denylisted_command(observe, projects):
    import sqlite3

    permission_rules.remember("Bash", _bash("npm test"), projects.a, projects.rules)
    with sqlite3.connect(projects.rules) as conn:
        conn.execute("INSERT INTO permission_rules VALUES (?, 'Bash', 'git push', 'x')", (projects.a,))
    events = observe.subscribe("session-o")
    await events.__anext__()  # session_started
    hook = asyncio.create_task(
        _send_hook_async(observe.socket_path, "PermissionRequest", _hook(projects.a, "git push"))
    )
    event = await asyncio.wait_for(events.__anext__(), timeout=2)
    assert "auto_approved" not in event.data and event.data["rule_eligible"] is False
    assert observe.pending_request_ids() == ["h1"]
    await observe.respond_to_permission("session-o", "h1", "deny")
    assert (await asyncio.wait_for(hook, timeout=2))["permissionDecision"] == "deny"


@pytest.mark.asyncio
async def test_an_observed_rule_in_another_project_does_not_apply(observe, projects):
    permission_rules.remember("Bash", _bash("npm test"), projects.a, projects.rules)
    events = observe.subscribe("session-o")
    await events.__anext__()  # session_started
    hook = asyncio.create_task(_send_hook_async(observe.socket_path, "PermissionRequest", _hook(projects.b, "npm test")))
    event = await asyncio.wait_for(events.__anext__(), timeout=2)
    assert "auto_approved" not in event.data and event.data["rule_eligible"] is True
    await observe.respond_to_permission("session-o", "h1", "allow")
    await asyncio.wait_for(hook, timeout=2)


# --- the AI judge and the account's plan -----------------------------------------------------------------------


def _plan_message(tier):
    return {"type": "plan", "tier": tier, "source": "none", "free_limits": {"history_days": 3}, "paused": False}


@pytest.fixture
async def judged(tmp_path, projects, monkeypatch):
    """An observed session with auto-approve and the AI judge both switched on, a judge that always answers safe
    and records each call, and the plan the adapter consults."""
    from companion import risk_judge
    from companion.plan_state import PlanState

    calls = []

    async def judge(tool_name, tool_input, cwd, **kwargs):
        calls.append(tool_input)
        return True

    monkeypatch.setattr(risk_judge, "judge_is_safe", judge)
    plan = PlanState()
    projects_dir = tmp_path / "judged"
    (projects_dir / "repo").mkdir(parents=True)
    (projects_dir / "repo" / "session-o.jsonl").touch()
    adapter = ObserveAdapter(
        projects_dir=str(projects_dir),
        socket_path=_short_socket_path(),
        watch_poll_interval=FAST_POLL,
        tail_poll_interval=FAST_POLL,
        auto_approve=True,
        llm_judge=True,
        permission_rules_path=projects.rules,
        judge_allowed=plan.judge_allowed,
    )
    await adapter.start()
    await _wait_until(lambda: "session-o" in adapter.discover_sessions())
    events = adapter.subscribe("session-o")
    await events.__anext__()  # session_started
    yield SimpleNamespace(adapter=adapter, plan=plan, calls=calls, events=events)
    await adapter.stop()


async def _judged_call(judged, projects, command, tool_use_id):
    """Sends one hook call the rules can't decide. Returns the event it produced and, when the phone was asked,
    the still-running hook; an auto-approved call returns its finished response instead."""
    hook = asyncio.create_task(
        _send_hook_async(judged.adapter.socket_path, "PermissionRequest", _hook(projects.a, command, tool_use_id))
    )
    event = await asyncio.wait_for(judged.events.__anext__(), timeout=2)
    return event, hook


@pytest.mark.asyncio
async def test_on_free_a_call_the_rules_cant_decide_goes_to_the_phone_without_the_judge(judged, projects):
    judged.plan.update(_plan_message("free"))
    event, hook = await _judged_call(judged, projects, "some-custom-script.sh", "h1")
    assert "auto_approved" not in event.data
    assert judged.calls == []
    assert judged.adapter.pending_request_ids() == ["h1"]
    await judged.adapter.respond_to_permission("session-o", "h1", "allow")
    assert (await asyncio.wait_for(hook, timeout=2))["permissionDecision"] == "allow"


@pytest.mark.asyncio
async def test_on_pro_the_judge_is_consulted_as_configured(judged, projects):
    judged.plan.update(_plan_message("pro"))
    event, hook = await _judged_call(judged, projects, "some-custom-script.sh", "h1")
    assert event.data["judged_by"] == "llm"
    assert judged.calls == [_bash("some-custom-script.sh")]
    assert (await asyncio.wait_for(hook, timeout=2))["permissionDecision"] == "allow"


@pytest.mark.asyncio
async def test_with_no_plan_yet_the_judge_follows_local_config(judged, projects):
    event, hook = await _judged_call(judged, projects, "some-custom-script.sh", "h1")
    assert event.data["judged_by"] == "llm"
    assert len(judged.calls) == 1
    await asyncio.wait_for(hook, timeout=2)


@pytest.mark.asyncio
async def test_a_lapse_mid_session_sends_the_next_undecided_call_to_the_phone(judged, projects):
    judged.plan.update(_plan_message("pro"))
    event, hook = await _judged_call(judged, projects, "some-custom-script.sh", "h1")
    assert event.data["judged_by"] == "llm"
    await asyncio.wait_for(hook, timeout=2)

    judged.plan.update(_plan_message("free"))
    event, hook = await _judged_call(judged, projects, "another-custom-script.sh", "h2")
    assert "auto_approved" not in event.data
    assert len(judged.calls) == 1
    await judged.adapter.respond_to_permission("session-o", "h2", "deny")
    assert (await asyncio.wait_for(hook, timeout=2))["permissionDecision"] == "deny"


@pytest.mark.asyncio
async def test_on_free_rules_and_rule_based_auto_approve_still_apply(judged, projects):
    judged.plan.update(_plan_message("free"))
    permission_rules.remember("Bash", _bash("npm test"), projects.a, projects.rules)
    event, hook = await _judged_call(judged, projects, "npm test", "h1")
    assert event.data["judged_by"] == "rule"
    await asyncio.wait_for(hook, timeout=2)
    event, hook = await _judged_call(judged, projects, "git status", "h2")
    assert event.data["judged_by"] == "policy"
    await asyncio.wait_for(hook, timeout=2)
    assert judged.calls == []


@pytest.mark.asyncio
async def test_on_free_a_session_judge_switch_keeps_the_choice_and_applies_it_after_an_upgrade(judged, projects):
    judged.plan.update(_plan_message("free"))
    judged.adapter.open_session("session-o")
    assert judged.adapter.set_session_auto_approve("session-o", llm_judge=True) is True
    confirm = await asyncio.wait_for(judged.events.__anext__(), timeout=2)
    assert confirm.type == "session_auto_approve"
    assert confirm.data["llm_judge"] is False
    assert confirm.data["llm_judge_choice"] is True
    assert confirm.data["llm_judge_allowed"] is False

    judged.plan.update(_plan_message("pro"))
    event, hook = await _judged_call(judged, projects, "some-custom-script.sh", "h1")
    assert event.data["judged_by"] == "llm"
    await asyncio.wait_for(hook, timeout=2)


# --- the CLI ---------------------------------------------------------------------------------------------------


def test_the_cli_lists_and_removes_rules_with_no_phone(projects, capsys):
    permission_rules.remember("Bash", _bash("npm test"), projects.a, projects.rules)
    permission_rules.remember("Edit", {"file_path": projects.a + "/src/x.py"}, projects.a, projects.rules)
    cli.main(["rules", "list", "--config-path", projects.rules])
    listed = capsys.readouterr().out
    assert "1. " in listed and "npm test" in listed and "any Edit" in listed

    cli.main(["rules", "remove", "1", "--config-path", projects.rules])
    assert [r.tool for r in permission_rules.list_rules(projects.rules)] == ["Edit"]

    with pytest.raises(SystemExit):
        cli.main(["rules", "remove", "9", "--config-path", projects.rules])


# --- the hello -------------------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_hello_carries_the_capability_and_the_requests_still_pending(sdk, projects, tmp_path):
    from companion.daemon import CompanionDaemon
    from companion.tests.test_daemon import _fast_config, _test_observe_adapter

    daemon = CompanionDaemon(
        _fast_config(1, "token"),
        sdk_adapter=sdk,
        observe_adapter=_test_observe_adapter(tmp_path),
        recents_path=str(tmp_path / "recent_projects.json"),
        config_path=str(tmp_path / "companion_config.json"),
        session_registry_path=projects.rules,
    )
    assert daemon._hello()["capabilities"] == ["permission_rules", "attachments", "find_folders", "plan"]
    assert daemon._hello()["pending_request_ids"] == []

    client, events = await _sdk_session(sdk, projects.a)
    call = asyncio.create_task(
        client.options.can_use_tool("Bash", _bash("npm test"), ToolPermissionContext(tool_use_id="t1"))
    )
    await asyncio.wait_for(events.__anext__(), timeout=1)
    assert daemon._hello()["pending_request_ids"] == ["t1"]
    await sdk.respond_to_permission("s1", "t1", "allow")
    await asyncio.wait_for(call, timeout=1)
