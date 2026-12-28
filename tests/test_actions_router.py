"""The daemon's action table: built from the area modules, with the credential refusals registered last."""
from __future__ import annotations

import pytest

from companion.actions import files_git, merge_handlers
from companion.actions import projects as project_actions
from companion.actions import sessions as session_actions
from companion.actions import settings as settings_actions
from companion.daemon import _CREDENTIAL_ACTION_KINDS_REFUSED, CompanionDaemon
from companion.tests.test_daemon import _RecordingWs, _fast_config, _test_observe_adapter

# Every action kind the daemon handles.
ACTION_KINDS = {
    "list_permission_rules", "remove_permission_rule",
    "list_projects", "find_folders", "list_active_sessions", "get_observe_settings", "get_auto_approve_settings",
    "get_cli_settings", "get_account_settings", "clear_personal_account_token",
    "clear_personal_codex_account_token", "start_session", "open_session", "list_project_sessions",
    "read_session_history", "set_observe_entrypoints", "set_observe_questions", "set_observe_done_alerts", "set_auto_approve_settings", "set_cli_settings",
    "use_relay",
    "set_active_account", "set_active_codex_account", "compose_digest", "get_sessions_activity",
    "set_personal_account_token", "set_personal_codex_account_token", "fetch_file",
    "list_agent_accounts", "add_agent_account", "rename_agent_account", "remove_agent_account",
    "set_offer_accounts_at_limit",
    "set_computer_chats_go_on",
}
SESSION_ACTION_KINDS = {
    "send_message", "interrupt", "compact", "end_session", "respond_to_permission", "resolve_agent_limit_offer",
    "git_status", "git_diff", "list_project_files", "list_branches", "switch_branch", "get_file_content",
    "write_session_file", "get_session_digest", "set_session_auto_approve", "set_session_permission_mode",
    "set_session_model", "set_session_sandbox", "stop_task",
}


@pytest.fixture
def daemon(tmp_path):
    return CompanionDaemon(
        _fast_config(1, "token"),
        observe_adapter=_test_observe_adapter(tmp_path),
        recents_path=str(tmp_path / "recent_projects.json"),
        config_path=str(tmp_path / "companion_config.json"),
        session_registry_path=str(tmp_path / "session_registry.db"),
    )


def test_every_action_kind_the_old_tables_handled_is_still_handled(daemon):
    assert set(daemon._action_handlers) == ACTION_KINDS
    assert set(daemon._session_handlers) == SESSION_ACTION_KINDS


def test_every_credential_kind_maps_to_the_refusal(daemon):
    for kind in _CREDENTIAL_ACTION_KINDS_REFUSED:
        assert daemon._action_handlers[kind].func is settings_actions.refuse_credential_action


def test_a_module_cannot_override_a_credential_refusal(daemon, monkeypatch):
    async def would_store_it(ctx, ws, action):
        raise AssertionError("a module's handler replaced the refusal")

    monkeypatch.setitem(settings_actions.ACTIONS, "set_personal_account_token", would_store_it)
    handlers = daemon._build_action_handlers()
    assert handlers["set_personal_account_token"].func is settings_actions.refuse_credential_action


def test_two_modules_claiming_one_kind_fails_at_start_up(daemon, monkeypatch):
    monkeypatch.setitem(project_actions.ACTIONS, "start_session", session_actions.ACTIONS["start_session"])
    with pytest.raises(ValueError, match="start_session"):
        daemon._build_action_handlers()
    with pytest.raises(ValueError, match="git_status"):
        merge_handlers(files_git.SESSION_ACTIONS, {"git_status": files_git.SESSION_ACTIONS["git_status"]})


@pytest.mark.asyncio
async def test_an_unknown_kind_is_logged_and_answered_with_nothing(daemon, caplog):
    ws = _RecordingWs()
    with caplog.at_level("WARNING"):
        await daemon._dispatch_action(ws, {"kind": "no_such_kind"})
    assert ws.sent == []
    assert "action missing session_id" in caplog.text
