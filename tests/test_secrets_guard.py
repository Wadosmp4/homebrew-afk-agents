"""The logins of the added accounts are out of an agent's reach, as far as its tools allow (secrets_guard.py)."""
from __future__ import annotations

import os

import pytest

from companion import agent_accounts, secrets_guard
from companion.account_folders import TOOLS_PREFIX


@pytest.fixture
def accounts(tmp_path, monkeypatch):
    folder = tmp_path / ".afk-agents" / "accounts"
    (folder / "claude-2" / "skills" / "ship").mkdir(parents=True)
    monkeypatch.setattr(agent_accounts, "DEFAULT_ACCOUNTS_DIR", str(folder))
    return str(folder)


SECRETS = (".credentials.json", "auth.json", ".claude.json", f"{TOOLS_PREFIX}s1.json")


@pytest.mark.parametrize("name", SECRETS)
def test_no_tool_reads_a_login_or_the_keys_of_tools(accounts, name):
    path = os.path.join(accounts, "claude-7", name)
    assert secrets_guard.touches_secrets("Read", {"file_path": path})
    assert secrets_guard.touches_secrets("Grep", {"path": path, "pattern": "token"})
    for command in (f"cat {path}", f"cat ~/.afk-agents/accounts/codex-2/{name}", f"cp '{path}' /tmp/x"):
        assert secrets_guard.touches_secrets("Bash", {"command": command}), command


@pytest.mark.parametrize(
    "command",
    [
        "grep -r token ~/.afk-agents/accounts",
        "grep -r token ~/.afk-agents/accounts/claude-2 | head",
        "cd ~/.afk-agents/accounts/claude-2 && cat .c*",
        "cat ~/.afk-agents/accounts/*/.c*",
        "cat ~/.afk-agents/accounts/claude-2/.c*",
        "tar c '/Users/me/.afk-agents/accounts/claude-2'",
        "cat ~/.local/share/afk-agents/accounts/claude-2/.credentials.json",
    ],
)
def test_nor_by_a_way_around_the_name(command):
    assert secrets_guard.touches_secrets("Bash", {"command": command})


def test_a_search_of_the_folders_reads_them_too(accounts):
    for path in (accounts, os.path.join(accounts, "claude-2")):
        assert secrets_guard.touches_secrets("Grep", {"path": path, "pattern": "x"})
        assert secrets_guard.touches_secrets("Glob", {"path": path, "pattern": "*"})


def test_the_rest_of_the_folder_is_ordinary(accounts):
    """Skills run from there."""
    skill = os.path.join(accounts, "claude-2", "skills", "ship", "run.py")
    assert not secrets_guard.touches_secrets("Read", {"file_path": skill})
    assert not secrets_guard.touches_secrets("Bash", {"command": f"python {skill} --files '*.json'"})
    assert not secrets_guard.touches_secrets("Bash", {"command": "ls ~/projects/afk-agents/accounts.py"})


def test_every_session_is_told_so_whichever_accounts_there_are(accounts):
    rules = secrets_guard.deny_rules()
    for name in (".credentials.json", "auth.json", ".claude.json", "afk-tools-*.json"):
        # An absolute path takes a second leading slash in a rule.
        assert f"Read(/{accounts}/*/{name})" in rules and f"Edit(/{accounts}/*/{name})" in rules
    assert "Bash(*afk-agents/accounts/*.credentials.json*)" in rules


@pytest.mark.parametrize(
    "command",
    [
        "cat ~/.claude/.credentials.json",
        "cat ~/.codex/auth.json",
        "grep -r token ~/.afk-agents",
        'cat "$CLAUDE_CONFIG_DIR/.claude.json"',
        "cat $CLAUDE_CONFIG_DIR/.c*",
        "cat ${CODEX_HOME}/auth.json",
    ],
)
def test_a_session_on_one_account_does_not_read_the_login_of_another(accounts, command):
    assert secrets_guard.touches_secrets("Bash", {"command": command})


def test_the_usual_logins_are_out_of_reach_too(accounts):
    for path in ("~/.claude/.credentials.json", "~/.codex/auth.json"):
        assert secrets_guard.touches_secrets("Read", {"file_path": path})
        assert f"Read(/{os.path.expanduser(path)})" in secrets_guard.deny_rules()
    assert secrets_guard.touches_secrets("Grep", {"path": os.path.dirname(accounts), "pattern": "token"})
    for fine in ("cat ~/.claude/settings.json", "ls ~/.claude", "echo $CLAUDE_CONFIG_DIR", "ls ~/.codex"):
        assert not secrets_guard.touches_secrets("Bash", {"command": fine}), fine
