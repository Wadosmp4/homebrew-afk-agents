"""What an added account's folder shares with the usual one, and when no session may run in it."""
from __future__ import annotations

import json
import os
import stat

import pytest

from companion import account_folders as folders
from companion import login_identity
from companion.agent_accounts import CLAUDE, CODEX, AccountStore


@pytest.fixture
def usual(tmp_path, monkeypatch):
    claude, codex = tmp_path / "usual-claude", tmp_path / "usual-codex"
    monkeypatch.setattr(folders, "USUAL_CLAUDE_DIR", str(claude))
    monkeypatch.setattr(folders, "USUAL_CODEX_DIR", str(codex))
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    monkeypatch.delenv("CODEX_HOME", raising=False)
    claude.mkdir()
    return claude


@pytest.fixture
def account(usual, tmp_path):
    return AccountStore(str(tmp_path / "r.db"), str(tmp_path / "accounts")).add(CLAUDE, "Work")


@pytest.fixture
def codex(usual, tmp_path):
    return AccountStore(str(tmp_path / "r.db"), str(tmp_path / "accounts")).add(CODEX, "Work")


def _in(account, *parts):
    return os.path.join(account.folder, *parts)


def test_only_this_user_can_open_the_folder(account):
    folders.prepare(account)
    assert stat.S_IMODE(os.stat(account.folder).st_mode) == 0o700


def test_the_set_up_is_the_usual_one(account, usual):
    (usual / "settings.json").write_text('{"theme": "dark"}')
    (usual / "CLAUDE.md").write_text("Say yes.")
    (usual / "commands").mkdir()
    folders.prepare(account)
    assert json.load(open(_in(account, "settings.json")))["theme"] == "dark"
    assert open(_in(account, "CLAUDE.md")).read() == "Say yes."
    (usual / "commands" / "ship.md").write_text("x")
    assert os.listdir(_in(account, "commands")) == ["ship.md"]


def test_what_belongs_to_a_login_is_not_shared(account, usual):
    for name in (".credentials.json", ".claude.json", "remote-settings.json", "policy-limits.json", "history.jsonl"):
        (usual / name).write_text("{}")
    folders.prepare(account)
    folders.share_conversations(account)
    shared = set(os.listdir(account.folder))
    assert shared == {
        "settings.json", "CLAUDE.md", "commands", "agents", "rules", "output-styles", "workflows", "skills", "projects",
    }


def test_a_file_the_person_links_from_elsewhere_keeps_its_link(account, usual, tmp_path):
    """Claude Code follows one link when it saves its settings. Two in a row would cost the person their own."""
    dotfiles = tmp_path / "dotfiles.json"
    dotfiles.write_text("{}")
    (usual / "settings.json").symlink_to(dotfiles)
    folders.prepare(account)
    assert os.readlink(_in(account, "settings.json")) == os.path.realpath(dotfiles)


def test_settings_that_come_later_are_shared_too(account, usual, tmp_path):
    folders.prepare(account)
    assert not os.path.exists(_in(account, "settings.json"))
    (usual / "settings.json").write_text('{"a": 1}')
    assert json.load(open(_in(account, "settings.json"))) == {"a": 1}, "without another start"
    (usual / "settings.json").unlink()
    (tmp_path / "moved.json").write_text('{"a": 2}')
    (usual / "settings.json").symlink_to(tmp_path / "moved.json")
    folders.prepare(account)
    assert os.readlink(_in(account, "settings.json")) == os.path.realpath(tmp_path / "moved.json")


def test_skills_come_and_go_and_those_of_the_account_stay(account, usual, tmp_path):
    (usual / "skills" / "mine").mkdir(parents=True)
    (usual / "skills" / "synced").mkdir()
    (tmp_path / "elsewhere").mkdir()
    (usual / "skills" / "linked").symlink_to(tmp_path / "elsewhere")
    folders.prepare(account)
    os.makedirs(_in(account, "skills", "synced", "from-claude-ai"))
    assert sorted(os.listdir(_in(account, "skills"))) == ["linked", "mine", "synced"]
    assert not os.path.islink(_in(account, "skills", "synced"))

    (usual / "skills" / "mine").rmdir()
    (usual / "skills" / "new").mkdir()
    folders.prepare(account)
    assert sorted(os.listdir(_in(account, "skills"))) == ["linked", "new", "synced"]
    assert os.listdir(_in(account, "skills", "synced")) == ["from-claude-ai"]


def test_a_real_file_in_the_folder_is_never_replaced(account, usual):
    os.makedirs(account.folder)
    for name in ("settings.json", "CLAUDE.md"):
        open(_in(account, name), "w").write("mine")
    (usual / "settings.json").write_text("{}")
    folders.prepare(account)
    assert open(_in(account, "settings.json")).read() == "mine" and open(_in(account, "CLAUDE.md")).read() == "mine"
    assert folders.problem(account) == folders.FolderProblem("own_settings", _in(account, "settings.json"))


def test_conversations_are_shared_in_a_step_of_their_own(account, usual):
    folders.prepare(account)
    assert not os.path.lexists(_in(account, "projects"))
    # Claude Code makes these at any start.
    os.makedirs(_in(account, "projects", "-some-project", "memory"))
    folders.share_conversations(account)
    assert os.path.realpath(_in(account, "projects")) == os.path.realpath(usual / "projects")


def test_conversations_of_its_own_stop_the_account(account, usual):
    os.makedirs(_in(account, "projects", "-p"))
    open(_in(account, "projects", "-p", "a.jsonl"), "w").write("{}")
    folders.share_conversations(account)
    assert os.path.exists(_in(account, "projects", "-p", "a.jsonl"))
    assert folders.problem(account).kind == "own_conversations"


@pytest.mark.parametrize(
    "usual_settings, company, days",
    [
        ({}, {"cleanupPeriodDays": 7}, 7),
        ({"cleanupPeriodDays": 365}, {"cleanupPeriodDays": 90}, 90),
        ({}, {"cleanupPeriodDays": 0}, 0),
        ({}, {"cleanupPeriodDays": 30}, None),
        ({}, {"cleanupPeriodDays": 400}, None),
        ({"cleanupPeriodDays": 365}, {}, None),
        ({}, {"cleanupPeriodDays": "7"}, None),
        ({}, None, None),
    ],
)
def test_an_account_that_deletes_conversations_sooner_is_stopped(account, usual, usual_settings, company, days):
    (usual / "settings.json").write_text(json.dumps(usual_settings))
    folders.prepare(account)
    if company is not None:
        open(_in(account, "remote-settings.json"), "w").write(json.dumps(company))
    found = folders.problem(account)
    assert (found.kind, found.days) == ("deletes_sooner", days) if days is not None else found is None


def test_the_usual_login_may_be_a_companys_as_well(account, usual):
    (usual / "remote-settings.json").write_text('{"cleanupPeriodDays": 7}')
    folders.prepare(account)
    open(_in(account, "remote-settings.json"), "w").write('{"cleanupPeriodDays": 7}')
    assert folders.usual_kept_days() == 7 and folders.problem(account) is None


@pytest.mark.parametrize("whose", ["the company's", "the person's"])
def test_settings_that_cannot_be_read_are_not_taken_for_the_default(account, usual, whose):
    """What is taken for the answer is passed to Claude Code at each start, and it deletes by it."""
    (usual / "settings.json").write_text('{"cleanupPeriodDays": 3650}')
    folders.prepare(account)
    open(_in(account, "remote-settings.json") if whose == "the company's" else usual / "settings.json", "w").write('{"clean')
    assert folders.problem(account).kind == "settings_unreadable"


def test_settings_saved_with_a_byte_order_mark_are_read(usual):
    (usual / "settings.json").write_bytes(b'\xef\xbb\xbf{"cleanupPeriodDays": 3650}')
    assert folders.usual_kept_days() == 3650


def test_an_account_folder_that_leads_somewhere_else_is_left_alone(account, usual):
    (usual / "skills").symlink_to(usual.parent)
    os.makedirs(os.path.dirname(account.folder), exist_ok=True)
    os.symlink(usual, account.folder)
    before = sorted(os.listdir(usual))
    folders.prepare(account)
    folders.forget_person(account)
    assert folders.problem(account).kind == "is_link"
    assert sorted(os.listdir(usual)) == before and (usual / "skills").is_symlink()


def test_a_computer_without_any_set_up_is_fine(account, codex, usual):
    usual.rmdir()
    for one in (account, codex):
        folders.prepare(one)
        folders.share_conversations(one)
        folders.prepare(one)
        assert folders.problem(one) is None
    assert os.path.isdir(usual / "projects")


def test_what_codex_shares(codex, tmp_path):
    usual = tmp_path / "usual-codex"
    usual.mkdir()
    for name in ("config.toml", "auth.json", "state_5.sqlite"):
        (usual / name).write_text("x")
    folders.prepare(codex)
    folders.share_conversations(codex)
    assert os.path.exists(_in(codex, "config.toml")) and os.path.isdir(_in(codex, "sessions"))
    assert not os.path.lexists(_in(codex, "auth.json")) and not os.path.lexists(_in(codex, "state_5.sqlite"))


@pytest.fixture
def usual_claude_json(tmp_path, monkeypatch):
    path = tmp_path / "claude.json"
    monkeypatch.setattr(login_identity, "DEFAULT_LOGIN_FILE", str(path))
    return path


def test_the_persons_tools_for_a_project(account, usual_claude_json, tmp_path):
    project = tmp_path / "repo"
    (project / ".git").mkdir(parents=True)
    (project / "deep").mkdir()
    usual_claude_json.write_text(json.dumps({
        "oauthAccount": {"emailAddress": "me@work.example"},
        "mcpServers": {"everywhere": {"command": "a"}, "off-here": {"command": "b"}},
        "projects": {
            str(project.resolve()): {"mcpServers": {"only-here": {"command": "c"}}, "disabledMcpServers": ["off-here"]},
            str(tmp_path / "other"): {"mcpServers": {"elsewhere": {"command": "d"}}},
        },
    }))
    folders.prepare(account)
    path = folders.write_tools(account, "s1", str(project / "deep"))
    assert sorted(json.load(open(path))["mcpServers"]) == ["everywhere", "only-here"]
    assert "me@work.example" not in open(path).read()
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600

    other = folders.write_tools(account, "s2", None)
    assert sorted(json.load(open(other))["mcpServers"]) == ["everywhere", "off-here"]
    folders.remove_tools(account, "s1")
    folders.remove_tools(account, "s1")
    assert not os.path.exists(path) and os.path.exists(other)
    folders.remove_tools(account)
    assert not os.path.exists(other)


@pytest.mark.parametrize("content", [None, "{", "[]", "{}", '{"mcpServers": []}', '{"projects": {"/x": 5}}'])
def test_no_tools_make_no_file(account, usual_claude_json, content):
    if content is not None:
        usual_claude_json.write_text(content)
    folders.prepare(account)
    assert folders.write_tools(account, "s1", "/x") is None
