"""The rows of the added accounts, and the account each project was last started with."""
from __future__ import annotations

import pytest

from companion import agent_accounts
from companion.agent_accounts import CLAUDE, CODEX, AccountError, AccountStore
from companion.login_identity import Login

WORK = Login("acc-w", "org-w", "me@work.example", "Orion")
HOME = Login("acc-h", "org-h", "me@home.example")


@pytest.fixture
def store(tmp_path):
    return AccountStore(str(tmp_path / "registry.db"), str(tmp_path / "accounts"))


def test_without_a_file_there_are_no_accounts_and_none_is_made(store, tmp_path):
    assert store.added() == [] and store.choices() == {} and store.get("claude-2") is None
    assert not (tmp_path / "registry.db").exists()


def test_accounts_are_numbered_from_two_for_each_agent(store, tmp_path):
    assert [store.add(CLAUDE, "Work").id, store.add(CLAUDE, "Home").id, store.add(CODEX, "Work").id] == [
        "claude-2", "claude-3", "codex-2",
    ]
    assert store.get("claude-2").folder == str(tmp_path / "accounts" / "claude-2")
    assert [a.name for a in store.added(CLAUDE)] == ["Work", "Home"]
    assert [a.id for a in store.added()] == ["claude-2", "codex-2", "claude-3"]


def test_a_new_name_leaves_the_folder_where_it_is(store):
    before = store.add(CLAUDE, "Work").folder
    store.rename("claude-2", "Company")
    assert (store.get("claude-2").name, store.get("claude-2").folder) == ("Company", before)


@pytest.mark.parametrize("given, kept", [("  Work \n stuff ", "Work stuff"), ('a "b" $(c)', 'a "b" $(c)'), ("Ärger 🙂", "Ärger 🙂")])
def test_names_are_one_line(store, given, kept):
    assert store.add(CLAUDE, given).name == kept


@pytest.mark.parametrize("name", ["", "   ", "\n", "x" * 25, None, 5, "work", "Computer's login", "my token"])
def test_names_that_cannot_be_used(store, name):
    store.add(CLAUDE, "Work")
    with pytest.raises(AccountError):
        store.add(CLAUDE, name)
    assert len(store.added()) == 1


def test_an_account_can_keep_its_own_name(store):
    store.add(CLAUDE, "Work")
    store.rename("claude-2", "WORK")
    assert store.get("claude-2").name == "WORK"


def test_a_removed_account_is_gone_and_its_number_is_not_used_again(store):
    store.add(CLAUDE, "Work")
    store.choose("/p", CLAUDE, "claude-2")
    store.remove("claude-2")
    store.remove("claude-2")
    assert store.added() == [] and store.get("claude-2") is None and store.choice("/p", CLAUDE) is None
    assert store.add(CLAUDE, "Work").id == "claude-3"


def test_an_account_that_comes_back_is_known_by_its_login(store):
    store.add(CLAUDE, "Work")
    assert store.note_login("claude-2", WORK) == []
    store.remove("claude-2")
    store.add(CLAUDE, "Home")
    assert store.note_login("claude-3", HOME) == []
    store.add(CLAUDE, "Work again")
    assert store.note_login("claude-4", WORK) == ["claude-2"]
    assert store.note_login("claude-4", WORK) == [], "its sessions were taken over once"


def test_what_is_noted_about_an_account(store):
    store.add(CLAUDE, "Work")
    account = store.get("claude-2")
    assert (account.login, account.used, account.looked_at, account.refused_sign_in) == (None, False, False, None)
    store.note_login("claude-2", WORK)
    store.note_used("claude-2")
    store.note_looked_at("claude-2")
    store.note_refused("claude-2", "2027-02-01T00:00:00Z")
    account = store.get("claude-2")
    assert (account.login, account.used, account.looked_at) == (WORK, True, True)
    assert account.refused_sign_in == "2027-02-01T00:00:00Z"


@pytest.mark.parametrize("account_id", ["claude", "codex", "claude-token", "claude-", "claude-x", "other-2", ""])
def test_only_added_accounts_can_be_changed(store, account_id):
    for change in (lambda: store.remove(account_id), lambda: store.rename(account_id, "New")):
        with pytest.raises(AccountError):
            change()


def test_the_last_choice_of_each_project_and_agent(store):
    store.choose("/p", CLAUDE, "claude-2")
    store.choose("/p", CODEX, "codex")
    store.choose("/p", CLAUDE, "claude")
    assert store.choices() == {("/p", CLAUDE): "claude", ("/p", CODEX): "codex"}


def test_an_added_account_ignores_keys_that_are_set_for_the_computer(store):
    claude = store.add(CLAUDE, "Work").env("/usual/plugins")
    assert claude["CLAUDE_CONFIG_DIR"].endswith("claude-2") and claude["CLAUDE_CODE_PLUGIN_CACHE_DIR"] == "/usual/plugins"
    assert claude["ANTHROPIC_API_KEY"] == claude["ANTHROPIC_AUTH_TOKEN"] == claude["CLAUDE_CODE_OAUTH_TOKEN"] == ""
    codex = store.add(CODEX, "Work").env()
    assert codex["CODEX_HOME"].endswith("codex-2") and codex["OPENAI_API_KEY"] == ""


def test_the_folders_are_not_inside_the_installed_program():
    assert agent_accounts.accounts_dir("darwin").endswith("/.afk-agents/accounts")
    assert "/.afk-agents/" not in agent_accounts.accounts_dir("linux")
    for platform in ("darwin", "linux"):
        assert "/.config/afk-agents" not in agent_accounts.accounts_dir(platform)


def test_the_agent_of_an_id():
    assert [agent_accounts.agent_of(i) for i in ("claude", "claude-2", "claude-token", "codex", "codex-7", "x")] == [
        CLAUDE, CLAUDE, CLAUDE, CODEX, CODEX, None,
    ]
