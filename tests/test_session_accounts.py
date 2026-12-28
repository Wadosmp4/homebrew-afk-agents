"""Every session runs on its own account: started, resumed, summed up and refused (session_accounts.py), through the
daemon and a real relay. Claude Code is played by a stand-in client and by a script that answers `claude auth status`."""
from __future__ import annotations

import json
import os
import sqlite3
import subprocess
from pathlib import Path

import pytest
from claude_agent_sdk import project_key_for_directory

from companion import account_folders, account_state, session_registry
from companion.account_state import AccountState
from companion.agent_accounts import CLAUDE, CODEX, AccountStore
from companion.session_accounts import SessionAccounts
from companion.tests.test_daemon import (
    _simulate_ungraceful_restart,
    _wait_until,
    companion_token,  # noqa: F401 - fixture
    phone_token,  # noqa: F401 - fixture
    relay,  # noqa: F401 - fixture
)
from companion.tests.test_login_gate import (
    HOME,
    OTHER,
    WORK,
    _Claude,
    _Computer,
    _a_chat,
    _at_rest,
    a_chat,  # noqa: F401 - fixture
    login_file,  # noqa: F401 - fixture
    phone,  # noqa: F401 - fixture
)

# Answers like `claude auth status`: signed in when the folder names an account. `status.json` beside it overrides.
_CLAUDE = """#!/bin/sh
[ -f "$CLAUDE_CONFIG_DIR/status.json" ] && { cat "$CLAUDE_CONFIG_DIR/status.json"; exit 0; }
grep -q oauthAccount "$CLAUDE_CONFIG_DIR/.claude.json" 2>/dev/null || { echo '{"loggedIn": false}'; exit 1; }
echo '{"loggedIn": true, "authMethod": "claude.ai", "subscriptionType": "max", "loginExpiresAt": "2027-02-01"}'
"""


class _FirstLook(_Claude):
    """Claude Code started without a message. A company's settings arrive a moment later."""

    company_settings: "dict | None" = None

    async def connect(self, prompt=None) -> None:
        folder = Path(self.options.env["CLAUDE_CONFIG_DIR"])
        assert not (folder / "projects").is_symlink(), "the shared conversations are not in reach yet"
        (folder / "projects" / "-x").mkdir(parents=True, exist_ok=True)
        if self.company_settings is not None:
            (folder / "remote-settings.json").write_text(json.dumps(self.company_settings))

    async def disconnect(self) -> None:
        pass


@pytest.fixture
async def computer(relay, companion_token, tmp_path, login_file, monkeypatch):  # noqa: F811
    script = tmp_path / "bin" / "claude"
    script.parent.mkdir()
    script.write_text(_CLAUDE)
    script.chmod(0o755)
    monkeypatch.setattr("companion.account_state.Programs.claude", lambda self, *a: (str(script), (2, 1, 357)))
    monkeypatch.setattr(_FirstLook, "company_settings", None)
    monkeypatch.setattr(SessionAccounts, "_new_client", staticmethod(_FirstLook))
    # The plan has tests of its own (test_actions_accounts.py).
    monkeypatch.setattr(SessionAccounts, "included", lambda self: True)
    _app, port, _db = relay
    it = _Computer(port, companion_token, tmp_path, login_file)
    it.script = str(script)
    it.sign_in(WORK)
    await it.start()
    yield it
    await it.stop()


def _sign_in(account, login) -> None:
    os.makedirs(account.folder, exist_ok=True)
    with open(os.path.join(account.folder, ".claude.json"), "w") as f:
        json.dump({"oauthAccount": login, "n": os.urandom(4).hex()}, f)


def _add(computer, name="Personal", login=HOME):
    accounts = computer.daemon.accounts
    account = accounts.store.add(CLAUDE, name)
    if login is not None:
        _sign_in(account, login)
    return account


async def _start(phone, account_id=None, cwd="/tmp/some-repo", **more):  # noqa: F811
    if account_id is not None:
        more["account_id"] = account_id
    await phone.send_action({"kind": "start_session", "cwd": cwd, "client_request_id": os.urandom(4).hex(), **more})
    return (await phone.until("session_started", "session_start_failed"))[-1]


@pytest.mark.asyncio
async def test_a_session_starts_on_the_chosen_account(phone, computer):  # noqa: F811
    account = _add(computer)
    started = await _start(phone, account.id)
    assert (started["data"]["account_id"], started["data"]["account_name"]) == ("claude-2", "Personal")

    options = computer.claudes[0].options
    assert options.env["CLAUDE_CONFIG_DIR"] == account.folder and options.cli_path == computer.script
    assert options.env["ANTHROPIC_API_KEY"] == ""
    # Every start deletes what it finds too old, by the computer's own period.
    assert json.loads(options.settings)["cleanupPeriodDays"] == 30
    assert os.path.realpath(os.path.join(account.folder, "projects")) == os.path.realpath(
        os.path.join(account_folders.USUAL_CLAUDE_DIR, "projects")
    )
    await _wait_until(lambda: computer.row(started["session_id"]) is not None)
    assert computer.row(started["session_id"]).account == "claude-2"
    assert "me@home.example" in computer.row(started["session_id"]).login
    assert computer.daemon.accounts.store.get("claude-2").used


@pytest.mark.asyncio
async def test_a_session_on_the_computers_login_is_started_as_before(phone, computer):  # noqa: F811
    _add(computer)
    started = await _start(phone)
    assert started["data"]["account_id"] == "claude"
    options = computer.claudes[0].options
    assert options.cli_path is None and options.settings is None
    assert "CLAUDE_CONFIG_DIR" not in options.env and "ANTHROPIC_API_KEY" not in options.env
    assert not [rule for rule in options.allowed_tools if "projects" in rule] and "mcp-config" not in options.extra_args


@pytest.mark.asyncio
async def test_a_resting_session_goes_on_with_its_account(phone, computer):  # noqa: F811
    account = _add(computer)
    session_id = (await _start(phone, account.id))["session_id"]
    await phone.say(session_id, "first")
    await phone.until("waiting_for_input")
    await phone.send_action({"kind": "set_session_model", "session_id": session_id, "model": "claude-opus-5"})
    await phone.send_action({"kind": "set_session_permission_mode", "session_id": session_id, "permission_mode": "plan"})
    await _wait_until(lambda: computer.row(session_id).permission_mode == "plan")
    assert computer.row(session_id).account == account.id, "kept when something else changes"

    computer.write_chat(session_id, HOME)
    await computer.stop()
    await computer.start()
    await phone.say(session_id, "second")
    await _wait_until(lambda: computer.heard()[-1:] == ["second"])
    assert computer.claudes[-1].options.env["CLAUDE_CONFIG_DIR"] == account.folder
    assert computer.claudes[-1].options.resume == session_id


@pytest.mark.asyncio
async def test_what_an_older_phone_starts_is_on_the_account_it_can_show(phone, computer):  # noqa: F811
    account = _add(computer)
    assert (await _start(phone, account.id))["data"]["account_id"] == account.id
    assert (await _start(phone))["data"]["account_id"] == "claude", "it cannot show another one"
    # Written down after the phone has heard of the session.
    choice = computer.daemon.accounts.store.choice
    await _wait_until(lambda: choice(os.path.realpath("/tmp/some-repo"), CLAUDE) == account.id)
    assert (await _start(phone, "by_project"))["data"]["account_id"] == account.id
    assert (await _start(phone, "by_project", cwd="/tmp/another"))["data"]["account_id"] == "claude"
    # Starting without a choice of its own changed nothing for the project.
    assert computer.daemon.accounts.store.choice(os.path.realpath("/tmp/some-repo"), CLAUDE) == account.id
    assert (await _start(phone, "claude"))["data"]["account_id"] == "claude"
    await _wait_until(lambda: computer.daemon.accounts.store.choice(os.path.realpath("/tmp/some-repo"), CLAUDE) == "claude")


@pytest.mark.asyncio
@pytest.mark.parametrize("asked", ["claude-9", "codex", "claude-token", "", 5])
async def test_an_account_that_is_not_there_starts_nothing(phone, computer, asked):  # noqa: F811
    answer = await _start(phone, cwd="/tmp", **{"account_id": asked})
    assert answer["data"].get("reason") == "That account is no longer on this computer."
    assert computer.claudes == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "login, status, said",
    [
        (None, None, "is signed out"),
        (HOME, '{"loggedIn": true, "authMethod": "api_key"}', "a key in Claude Code's settings"),
        (HOME, "gibberish", "did not say whether"),
    ],
)
async def test_an_account_that_cannot_be_used_says_why(phone, computer, login, status, said):  # noqa: F811
    account = _add(computer, login=login)
    if status is not None:
        os.makedirs(account.folder, exist_ok=True)
        Path(account.folder, "status.json").write_text(status)
    answer = await _start(phone, account.id, cwd="/tmp")
    assert said in answer["data"]["reason"] and "“Personal”" in answer["data"]["reason"]
    assert computer.claudes == [] and computer.daemon.accounts.store.choices() == {}
    if status is not None:
        # Asked anew the next time, without waiting for an old answer to pass.
        os.unlink(os.path.join(account.folder, "status.json"))
        assert (await _start(phone, account.id))["type"] == "session_started"


@pytest.mark.asyncio
@pytest.mark.parametrize("plan, settings, allowed", [
    ("team", {"cleanupPeriodDays": 7}, False),
    ("enterprise", {"cleanupPeriodDays": 90}, True),
    ("team", {}, True),
])
async def test_a_company_that_deletes_early_is_not_given_the_shared_conversations(
    phone, computer, plan, settings, allowed, monkeypatch  # noqa: F811
):
    account = _add(computer)
    Path(account.folder, "status.json").write_text(
        json.dumps({"loggedIn": True, "authMethod": "claude.ai", "subscriptionType": plan})
    )
    monkeypatch.setattr(_FirstLook, "company_settings", settings)
    answer = await _start(phone, account.id, cwd="/tmp")
    assert (answer["type"] == "session_started") is allowed
    assert Path(account.folder, "projects").is_symlink() is allowed
    if not allowed:
        assert "deleted after 7 days" in answer["data"]["reason"]


@pytest.mark.asyncio
async def test_a_company_that_shortens_the_time_later_is_stopped_at_the_next_start(phone, computer):  # noqa: F811
    account = _add(computer)
    session_id = (await _start(phone, account.id))["session_id"]
    await phone.say(session_id, "first")
    await phone.until("waiting_for_input")
    computer.write_chat(session_id, HOME)
    Path(account.folder, "remote-settings.json").write_text('{"cleanupPeriodDays": 1}')
    await _simulate_ungraceful_restart(computer.daemon, session_id)
    computer.daemon.accounts.forget_state(account.id)
    await phone.say(session_id, "second")
    told = (await phone.until("error"))[-1]["data"]["message"]
    assert "was not sent" in told and "deleted after 1 days" in told
    assert computer.heard() == ["first"]


@pytest.mark.asyncio
@pytest.mark.parametrize("resting", [False, True])
async def test_another_login_in_the_folder_is_refused(phone, computer, resting):  # noqa: F811
    """Claude Code goes on in an open session with whoever the folder is signed in as, so this is looked at each time."""
    account = _add(computer)
    session_id = (await _start(phone, account.id))["session_id"]
    await phone.say(session_id, "first")
    await phone.until("waiting_for_input")
    computer.write_chat(session_id, HOME)
    if resting:
        await _simulate_ungraceful_restart(computer.daemon, session_id)
    _sign_in(account, OTHER)
    await phone.say(session_id, "second", client_action_id="c2")
    seen = await phone.until("error")
    assert [e["data"]["client_action_id"] for e in seen if e["type"] == "user_message"] == ["c2"], "confirmed"
    told = seen[-1]["data"]["message"]
    assert "me@home.example" in told and "me@other.example" in told and "was not sent" in told
    assert computer.heard() == ["first"]

    os.unlink(os.path.join(account.folder, ".claude.json"))
    await phone.say(session_id, "third")
    assert "is signed out" in (await phone.until("error"))[-1]["data"]["message"]

    _sign_in(account, HOME)
    await phone.say(session_id, "fourth")
    await _wait_until(lambda: computer.heard() == ["first", "fourth"])


@pytest.mark.asyncio
async def test_a_removed_accounts_session_says_so_and_goes_on_when_it_is_back(phone, computer):  # noqa: F811
    account = _add(computer)
    session_id = (await _start(phone, account.id))["session_id"]
    await phone.say(session_id, "first")
    await phone.until("waiting_for_input")
    computer.write_chat(session_id, HOME)
    computer.daemon.accounts.store.remove(account.id)
    await phone.say(session_id, "second")
    assert "was removed from this computer" in (await phone.until("error"))[-1]["data"]["message"]

    again = _add(computer, "Private")
    await computer.daemon.accounts.state(again)
    assert computer.row(session_id).account == again.id
    await phone.say(session_id, "third")
    await _wait_until(lambda: computer.heard() == ["first", "third"])


@pytest.mark.asyncio
async def test_a_chat_goes_on_with_its_account_when_that_was_added(phone, computer, a_chat):  # noqa: F811
    """The computer signs in to somebody else, and the chat's own account is there too: nothing to ask."""
    session_id = await a_chat(phone, computer)
    work = _add(computer, "Work", WORK)
    await computer.daemon.accounts.state(work)
    computer.sign_in(HOME)
    await phone.say(session_id, "second")
    seen = await phone.until("waiting_for_input")
    assert "permission_request" not in [e["type"] for e in seen]
    assert [e["data"]["account_name"] for e in seen if e["type"] == "session_started" and "account_name" in e["data"]] == ["Work"]
    assert computer.claudes[-1].options.env["CLAUDE_CONFIG_DIR"] == work.folder
    assert computer.row(session_id).account == work.id


@pytest.mark.asyncio
async def test_a_session_at_work_cannot_be_moved_and_asks(phone, computer, monkeypatch):  # noqa: F811
    """Its process has the computer's new login already."""
    session_id = await _a_chat(phone, computer)
    await computer.daemon.accounts.state(_add(computer, "Work", WORK))
    monkeypatch.setattr(_Claude, "busy", True)
    await phone.say(session_id, "long work")
    await phone.until("user_message")
    computer.sign_in(HOME)
    await phone.say(session_id, "and this")
    assert "me@home.example" in (await phone.question())["data"]["input"]["questions"][0]["question"]
    assert computer.heard() == ["first", "long work"]


@pytest.mark.asyncio
async def test_a_chat_from_the_computer_opens_on_the_account_it_belongs_to(phone, computer):  # noqa: F811
    private = _add(computer)
    await computer.daemon.accounts.state(private)
    computer.write_chat("11111111-1111-4111-8111-111111111111", HOME, untouched=True)
    await phone.say("11111111-1111-4111-8111-111111111111", "hello")
    await _wait_until(lambda: computer.heard() == ["hello"])
    assert computer.claudes[0].options.env["CLAUDE_CONFIG_DIR"] == private.folder


@pytest.mark.asyncio
@pytest.mark.parametrize("switch, account_id", [("vscode", "claude"), ("personal", "claude-token")])
async def test_sessions_from_before_the_update_keep_the_account_they_had(phone, computer, switch, account_id):  # noqa: F811
    session_id = await _at_rest(phone, computer)
    computer.daemon.config.active_account = switch
    computer.daemon.config.personal_oauth_token = "sk-ant-oat01-test"
    with sqlite3.connect(computer.daemon.session_registry_path) as conn:
        conn.execute("UPDATE sessions SET account = NULL, login = NULL")
    await phone.say(session_id, "second")
    await _wait_until(lambda: computer.heard() == ["first", "second"])
    await _wait_until(lambda: computer.row(session_id).account == account_id)
    assert ("CLAUDE_CODE_OAUTH_TOKEN" in computer.claudes[-1].options.env) is (switch == "personal")


@pytest.mark.asyncio
async def test_the_persons_tools_are_there_and_their_file_is_not_kept(phone, computer, login_file):  # noqa: F811
    account = _add(computer)
    known = json.loads(login_file.read_text())
    login_file.write_text(json.dumps({**known, "mcpServers": {"tickets": {"command": "x", "env": {"KEY": "secret"}}}}))
    passed = {}

    async def connect(self, prompt=None):
        with open(self.options.extra_args["mcp-config"]) as f:
            passed.update(json.load(f)["mcpServers"])
        await _Claude.connect(self, prompt)

    computer._client = lambda options: computer.claudes.append(type("C", (_Claude,), {"connect": connect})(options)) or computer.claudes[-1]
    computer.daemon.sdk_adapter._client_factory = computer._client
    await _start(phone, account.id)
    assert list(passed) == ["tickets"]
    assert not [name for name in os.listdir(account.folder) if name.startswith(account_folders.TOOLS_PREFIX)]


@pytest.mark.asyncio
async def test_a_summary_is_written_by_the_sessions_own_account(phone, computer, monkeypatch):  # noqa: F811
    written = {}

    async def digest(events, **how):
        written.update(how)
        return "What happened."

    monkeypatch.setattr("companion.digest.generate_digest", digest)
    account = _add(computer)
    session_id = (await _start(phone, account.id))["session_id"]
    await phone.say(session_id, "first")
    await phone.until("waiting_for_input")
    computer.write_chat(session_id, HOME)
    await phone.send_action({"kind": "get_session_digest", "session_id": session_id})
    assert (await phone.until("session_digest"))[-1]["data"]["available"] is True
    assert written["env"]["CLAUDE_CONFIG_DIR"] == account.folder and written["cli_path"] == computer.script
    assert written["own_settings"]["cleanupPeriodDays"] == 30 and written["own_settings"]["env"]["ANTHROPIC_BASE_URL"] == ""


@pytest.mark.asyncio
async def test_the_overview_gives_each_account_only_its_own_notes(phone, computer, monkeypatch):  # noqa: F811
    asked = []

    async def overview(summaries, **how):
        asked.append((how["env"].get("CLAUDE_CONFIG_DIR"), [s["text"] for s in summaries]))
        return f"About {summaries[0]['text']}"

    monkeypatch.setattr("companion.digest.compose_cross_session_digest", overview)
    account = _add(computer)
    private = (await _start(phone, account.id))["session_id"]
    work = (await _start(phone, "claude"))["session_id"]
    notes = [
        {"session_id": work, "text": "work"},
        {"session_id": private, "text": "private"},
        {"text": "an older phone"},
        "nonsense",
    ]
    await phone.send_action({"kind": "compose_digest", "session_summaries": notes})
    text = (await phone.until("cross_session_digest"))[-1]["data"]["text"]
    assert asked == [(None, ["work", "an older phone"]), (account.folder, ["private"])]
    assert text == "Computer's login\nAbout work\n\nPersonal\nAbout private"

    asked.clear()
    await phone.send_action({"kind": "compose_digest", "session_summaries": notes[:1]})
    assert (await phone.until("cross_session_digest"))[-1]["data"]["text"] == "About work", "as before with one account"

    # Nobody else is given what was said on an account that was removed, or that the computer is no longer signed in to.
    asked.clear()
    computer.daemon.accounts.store.remove(account.id)
    await phone.say(work, "hello")
    await phone.until("waiting_for_input")
    computer.sign_in(OTHER)
    await phone.send_action({"kind": "compose_digest", "session_summaries": notes[:2]})
    assert (await phone.until("cross_session_digest"))[-1]["data"]["text"] is None and asked == []


def _repo(folder) -> Path:
    folder.mkdir(parents=True)
    git = ["git", "-C", str(folder), "-c", "user.name=x", "-c", "user.email=x@x.example"]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "commit", "-q", "--allow-empty", "-m", "a"], check=True)
    return folder


@pytest.mark.asyncio
async def test_memory_and_long_results_are_open_to_a_session_of_the_project(phone, computer, tmp_path):  # noqa: F811
    account = _add(computer)
    repo = _repo(tmp_path / "repo")
    subprocess.run(["git", "-C", str(repo), "worktree", "add", "-q", str(tmp_path / "tree"), "-b", "t"], check=True)
    (repo / "deep").mkdir()
    (tmp_path / "plain").mkdir()
    usual = os.path.join(os.path.realpath(account_folders.USUAL_CLAUDE_DIR), "projects")
    for cwd, project in ((repo, repo), (repo / "deep", repo), (tmp_path / "tree", repo), (tmp_path / "plain", tmp_path / "plain")):
        session_id = (await _start(phone, account.id, cwd=str(cwd)))["session_id"]
        options = computer.claudes[-1].options
        # One memory for a repository and its worktrees, as Claude Code has it.
        settings = json.loads(options.settings)
        # A gateway or a key in the shared settings, or in those of the project, is not for this account.
        assert set(settings.pop("env").items()) >= {("ANTHROPIC_BASE_URL", ""), ("ANTHROPIC_CUSTOM_HEADERS", ""), ("ANTHROPIC_API_KEY", "")}
        assert settings == {
            "cleanupPeriodDays": 30,
            "autoMemoryDirectory": os.path.join(usual, project_key_for_directory(str(project)), "memory"),
        }
        key = project_key_for_directory(str(cwd))
        assert [rule for rule in options.allowed_tools if "projects" in rule] == [
            f"Read(/{account.folder}/projects/{key}/{session_id}/**)", f"Read(/{usual}/{key}/{session_id}/**)",
        ], "of its own conversation: another one of the project can be another company's"


def test_a_memory_folder_of_the_persons_own_is_left_to_them(tmp_path, monkeypatch):
    usual = Path(account_folders.USUAL_CLAUDE_DIR)
    usual.mkdir()
    (usual / "settings.json").write_text('{"autoMemoryDirectory": "~/notes"}')
    assert account_folders.usual_memory_dir(str(tmp_path)) is None


def test_accounts_of_the_other_agent_are_kept_apart(tmp_path):
    from types import SimpleNamespace

    config = SimpleNamespace(
        cli_path=None, cli_env={}, active_account="vscode", personal_oauth_token=None,
        codex_active_account="personal", codex_personal_api_key="sk-x",
    )
    accounts = SessionAccounts(SimpleNamespace(config=config, session_registry_path=str(tmp_path / "r.db")))
    accounts.store.add(CODEX, "Company")
    assert [a.id for a in accounts.all(CLAUDE)] == ["claude"]
    assert [a.id for a in accounts.all(CODEX)] == ["codex", "codex-2", "codex-key"]
    assert accounts.usual(CODEX).id == "codex-key" and accounts.usual(CLAUDE).id == "claude"
    assert accounts.get("codex-2").name == "Company" and accounts.get("claude-2") is None and accounts.get(None) is None


def test_a_change_of_settings_keeps_the_account_of_a_row(tmp_path):
    path = str(tmp_path / "r.db")
    session_registry.upsert_session("s", cwd="/x", model=None, permission_mode=None, account="claude-2", login="{}", path=path)
    session_registry.upsert_session("s", cwd="/x", model="m", permission_mode="plan", path=path)
    row = session_registry.get_session("s", path)
    assert (row.account, row.login, row.model) == ("claude-2", "{}", "m")


def _of_a_company(account):
    status = {"loggedIn": True, "authMethod": "claude.ai", "subscriptionType": "team", "loginExpiresAt": "2027-02-01"}
    Path(account.folder, "status.json").write_text(json.dumps(status))


@pytest.mark.asyncio
@pytest.mark.parametrize("answers", [True, False])
async def test_a_company_without_settings_is_told_from_one_that_could_not_be_asked(phone, computer, monkeypatch, answers):  # noqa: F811
    """Its settings can say to delete conversations early, and what a slow connection hides would cost those of every
    account."""
    monkeypatch.setattr("companion.session_accounts.COMPANY_SETTINGS_SECONDS", 0.2)

    async def ask(client):
        return [] if answers else None

    monkeypatch.setattr("companion.session_accounts.ask_claude", ask)
    account = _add(computer)
    _of_a_company(account)
    started = await _start(phone, account.id, cwd="/tmp")
    if answers:
        assert started["type"] == "session_started"
        return
    assert "It is not known yet how long the company" in started["data"]["reason"]
    assert not computer.daemon.accounts.store.get(account.id).looked_at and computer.claudes == []
    assert not Path(account.folder, "projects").is_symlink()


@pytest.mark.asyncio
async def test_a_company_that_deletes_sooner_from_now_on_ends_the_session_that_brought_the_news(phone, computer, monkeypatch):  # noqa: F811
    monkeypatch.setattr("companion.daemon.COMPANY_LOOK_SECONDS", 0.2)
    account = _add(computer)
    session_id = (await _start(phone, account.id))["session_id"]
    Path(account.folder, "remote-settings.json").write_text('{"cleanupPeriodDays": 1}')
    told = (await phone.until("error"))[-1]
    assert told["session_id"] == session_id and "deleted after 1 days" in told["data"]["message"]
    assert not computer.daemon.sdk_adapter.is_active(session_id)
    await phone.say(session_id, "hello?")
    assert "deleted after 1 days" in (await phone.until("error"))[-1]["data"]["message"]


@pytest.mark.asyncio
async def test_a_session_nobody_can_take_up_can_still_be_ended_and_starts_nothing_for_it(phone, computer):  # noqa: F811
    account = _add(computer)
    gone, resting = [(await _start(phone, a))["session_id"] for a in (account.id, "claude")]
    await computer.stop()
    await computer.start()
    computer.daemon.accounts.store.remove(account.id)
    before = len(computer.claudes)
    for session_id in (gone, resting):
        await phone.send_action({"kind": "end_session", "session_id": session_id})
        seen = await phone.until("session_ended")
        assert seen[-1]["session_id"] == session_id and "error" not in [e["type"] for e in seen]
        assert computer.row(session_id).status == "ended"
    assert len(computer.claudes) == before


@pytest.mark.asyncio
async def test_a_choice_that_could_not_be_kept_does_not_undo_the_start(phone, computer, monkeypatch, caplog):  # noqa: F811
    def full(*args):
        raise sqlite3.OperationalError("database or disk is full")

    monkeypatch.setattr(computer.daemon.accounts.store, "choose", full)
    assert (await _start(phone, "claude"))["type"] == "session_started"
    assert "session_start_failed" not in await phone.silent(0.3)


@pytest.mark.asyncio
async def test_no_address_reaches_the_log(phone, computer, caplog):  # noqa: F811
    account = _add(computer)
    await _start(phone, account.id)
    _sign_in(account, OTHER)
    refused = await _start(phone, account.id, cwd="/tmp")
    assert "me@other.example" in refused["data"]["reason"], "the person sees it"
    assert "example" not in caplog.text


@pytest.mark.asyncio
async def test_what_the_last_run_left_of_a_start_is_gone(phone, computer):  # noqa: F811
    account = _add(computer)
    left = Path(account.folder, "afk-tools-s1.json")
    left.write_text("{}")
    await computer.stop()
    await computer.start()
    await _wait_until(lambda: not left.exists())


@pytest.mark.asyncio
async def test_a_removed_account_leaves_no_address(phone, computer):  # noqa: F811
    account = _add(computer)
    await _start(phone, account.id)
    accounts, folder = computer.daemon.accounts, Path(account.folder)
    (folder / "backups").mkdir(exist_ok=True)
    (folder / "backups" / ".claude.json.backup.1").write_text(json.dumps({"oauthAccount": HOME}))
    # Its program signs it out.
    (folder / "status.json").write_text('{"loggedIn": false}')
    assert await accounts.remove(accounts.store.get(account.id))
    assert not (folder / "backups").exists() and not (folder / ".claude.json").exists()
    with sqlite3.connect(computer.daemon.session_registry_path) as conn:
        [(login,)] = conn.execute("SELECT login FROM agent_accounts WHERE removed = 1").fetchall()
    assert "example" not in login and "acc-h" in login, "it is known again when it is added once more"


# -- accounts that are signed in on the computer and not in the list ------------------------------------------------------------


def _folder(computer, name, login=None):
    folder = Path(computer.daemon.accounts.store.folders_dir, name)
    folder.mkdir(parents=True)
    if login is not None:
        (folder / ".claude.json").write_text(json.dumps({"oauthAccount": login}))
    return folder


async def _listed(phone, agent=CLAUDE):  # noqa: F811
    await phone.send_action({"kind": "list_agent_accounts"})
    accounts = (await phone.until("agent_accounts"))[-1]["data"]["accounts"]
    return [(a["id"], a["name"], a["status"]) for a in accounts if a["agent"] == agent and a["kind"] == "folder"]


@pytest.mark.asyncio
async def test_an_account_that_is_signed_in_on_the_computer_is_listed_without_a_tap(phone, computer):  # noqa: F811
    _folder(computer, "claude-2", HOME)
    _folder(computer, "claude-3", {**OTHER, "organizationName": "Vega"})
    _folder(computer, "claude-4")
    # A company by its name, a private account by its address.
    expected = [("claude-2", "me", "signed_in"), ("claude-3", "Vega", "signed_in")]
    assert await _listed(phone) == expected
    assert await _listed(phone) == expected, "once"
    store = computer.daemon.accounts.store
    assert store.get("claude-2").login.address == HOME["emailAddress"]
    # It is one like any other.
    store.rename("claude-2", "Mine")
    assert (await _start(phone, "claude-2"))["data"]["account_name"] == "Mine"


@pytest.mark.asyncio
async def test_a_removed_account_does_not_come_back_by_itself(phone, computer):  # noqa: F811
    account = _add(computer)
    computer.daemon.accounts.store.remove(account.id)
    assert Path(account.folder, ".claude.json").exists()
    assert await _listed(phone) == []


@pytest.mark.asyncio
async def test_a_sign_in_that_is_listed_already_is_not_listed_twice(phone, computer):  # noqa: F811
    account = _add(computer)
    await _listed(phone)
    _folder(computer, "claude-7", HOME)
    assert [row[0] for row in await _listed(phone)] == [account.id]


@pytest.mark.asyncio
async def test_without_pro_nothing_is_added(phone, computer, monkeypatch):  # noqa: F811
    monkeypatch.setattr(SessionAccounts, "included", lambda self: False)
    _folder(computer, "claude-2", HOME)
    assert await _listed(phone) == []


@pytest.mark.asyncio
async def test_a_codex_folder_with_a_sign_in_is_listed_by_its_number(phone, computer, monkeypatch):  # noqa: F811
    async def signed_in(self, account):
        return AccountState(account_state.SIGNED_IN)

    monkeypatch.setattr(account_state.AccountChecks, "look", signed_in)
    monkeypatch.setattr(SessionAccounts, "_codex_state", lambda self, account, state: signed_in(self, account))
    (_folder(computer, "codex-2") / "auth.json").write_text("{}")
    _folder(computer, "codex-3")
    assert await _listed(phone, CODEX) == [("codex-2", "Account 2", "signed_in")]


@pytest.mark.asyncio
async def test_only_folders_of_accounts_are_looked_at_and_a_taken_name_is_not_used_again(computer, tmp_path):  # noqa: F811
    store = computer.daemon.accounts.store
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    for name in ("claude-1", "claude-02", "claude-x", "claude", "other-2", "claude-token", "codex-9"):
        _folder(computer, name, HOME)
    Path(store.folders_dir, "claude-5").symlink_to(elsewhere)
    Path(store.folders_dir, "claude-6").write_text("a file")
    assert [a.id for a in store.unknown_folders()] == ["codex-9"]

    store.add(CLAUDE, "Orion")
    assert store.adopt("claude-3", ["orion", None, "computer's LOGIN", "x" * 40]).name == "x" * 24
    assert store.adopt("claude-3", ["again"]) is None
    assert store.adopt("claude-4", ["", "\n"]).name == "Account 4"


@pytest.mark.asyncio
async def test_the_list_comes_also_when_the_look_for_others_fails(phone, computer, monkeypatch):  # noqa: F811
    def broken(self):
        raise OSError("no")

    account = _add(computer)
    monkeypatch.setattr(AccountStore, "unknown_folders", broken)
    assert [row[0] for row in await _listed(phone)] == [account.id]
