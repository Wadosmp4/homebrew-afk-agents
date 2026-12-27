"""What the agents' own programs say about an account. They are played by small scripts, run as the real ones are."""
from __future__ import annotations

import json
import os

import pytest

from companion import account_folders, account_state
from companion.account_state import AccountChecks, Programs
from companion.adapters import cli_support
from companion.agent_accounts import CLAUDE, CODEX, AccountStore
from companion.login_identity import Login

GOOD = {"loggedIn": True, "authMethod": "claude.ai", "subscriptionType": "max", "loginExpiresAt": "2027-02-01T00:00:00Z"}
WORK = {"accountUuid": "acc-w", "organizationUuid": "org-w", "emailAddress": "me@work.example"}


class _Scripts(Programs):
    def __init__(self, folder):
        self.path = folder / "claude"
        self.version = (2, 1, 357)
        self.log = folder / "calls.txt"

    def says(self, text, code=0, before=""):
        self.path.write_text(
            "#!/bin/sh\n"
            'if [ -n "$CODEX_HOME" ]; then key=$OPENAI_API_KEY; else key=$ANTHROPIC_API_KEY; fi\n'
            f'echo "$@ | ${{CLAUDE_CONFIG_DIR}}${{CODEX_HOME}} | key:$key" >> {self.log}\n'
            f"{before}\ncat <<'TEXT'\n{text}\nTEXT\nexit {code}\n"
        )
        self.path.chmod(0o755)

    def claude(self, configured, env):
        return (str(self.path), self.version) if self.path.exists() else None

    def codex(self):
        return str(self.path) if self.path.exists() else None

    def calls(self):
        return self.log.read_text().splitlines() if self.log.exists() else []


@pytest.fixture
def programs(tmp_path):
    return _Scripts(tmp_path)


@pytest.fixture
def checks(programs, tmp_path, monkeypatch):
    monkeypatch.setattr(account_folders, "USUAL_CLAUDE_DIR", str(tmp_path / "usual"))
    monkeypatch.setattr(account_folders, "USUAL_CODEX_DIR", str(tmp_path / "usual-codex"))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "the-computers-key")
    monkeypatch.setenv("OPENAI_API_KEY", "the-computers-key")
    return AccountChecks(cli_path=lambda: None, base_env=dict, programs=programs)


@pytest.fixture
def store(tmp_path):
    return AccountStore(str(tmp_path / "r.db"), str(tmp_path / "accounts"))


def _add(store, agent=CLAUDE, signed_in=WORK):
    account = store.add(agent, "Work")
    account_folders.prepare(account)
    if signed_in is not None:
        _sign_in(account, signed_in)
    return account


def _sign_in(account, login):
    with open(os.path.join(account.folder, ".claude.json"), "w") as f:
        json.dump({"oauthAccount": login, "n": os.urandom(4).hex()}, f)


@pytest.mark.asyncio
async def test_a_signed_in_account(checks, programs, store):
    programs.says(json.dumps(GOOD))
    account = _add(store)
    state = await checks.look(account)
    assert state.usable and (state.plan, state.ends_at) == ("max", "2027-02-01T00:00:00Z")
    assert state.login == Login("acc-w", "org-w", "me@work.example")
    # Asked about its own folder, and without the key that is set for the computer.
    assert programs.calls() == [f"auth status | {account.folder} | key:"]


@pytest.mark.asyncio
async def test_claude_is_told_whose_keychain_to_look_in(checks, programs, store, monkeypatch):
    monkeypatch.delenv("USER", raising=False)
    programs.says(json.dumps(GOOD), before='[ -n "$USER" ] || { echo \'{"loggedIn": false}\'; exit 1; }')
    assert (await checks.look(_add(store))).usable


@pytest.mark.asyncio
@pytest.mark.parametrize("known, status", [(None, account_state.NEW), (WORK, account_state.SIGNED_OUT)])
async def test_an_account_that_is_not_signed_in(checks, programs, store, known, status):
    programs.says('{"loggedIn": false, "authMethod": "none"}', code=1)
    account = _add(store, signed_in=None)
    if known:
        store.note_login(account.id, Login("acc-w", "org-w"))
    assert (await checks.look(store.get(account.id))).status == status


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["api_key", "oauth_token", None])
async def test_a_key_in_the_shared_settings_is_not_this_account(checks, programs, store, method):
    programs.says(json.dumps({**GOOD, "authMethod": method}))
    assert (await checks.look(_add(store))).status == account_state.KEY


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", ["", "Segmentation fault", "[]", "{}", '{"loggedIn": "yes"}'])
async def test_an_answer_nobody_can_read_says_nothing(checks, programs, store, answer):
    programs.says(answer, code=3)
    assert (await checks.look(_add(store))).status == account_state.UNKNOWN


@pytest.mark.asyncio
async def test_a_program_that_hangs_is_given_up(checks, programs, store, monkeypatch):
    monkeypatch.setattr(account_state, "ANSWER_SECONDS", 0.3)
    programs.says(json.dumps(GOOD), before="exec sleep 30")
    assert (await checks.look(_add(store))).status == account_state.UNKNOWN


@pytest.mark.asyncio
async def test_a_sign_in_the_service_refused_counts_until_there_is_a_new_one(checks, programs, store):
    programs.says(json.dumps(GOOD))
    account = _add(store)
    store.note_refused(account.id, GOOD["loginExpiresAt"])
    assert (await checks.look(store.get(account.id))).status == account_state.SIGNED_OUT
    programs.says(json.dumps({**GOOD, "loginExpiresAt": "2027-03-01T00:00:00Z"}))
    assert (await checks.look(store.get(account.id))).usable


@pytest.mark.asyncio
async def test_another_login_is_taken_until_a_session_has_run(checks, programs, store):
    programs.says(json.dumps(GOOD))
    account = _add(store)
    store.note_login(account.id, Login("acc-w", "org-w", "me@work.example"))
    _sign_in(account, {**WORK, "accountUuid": "acc-h", "emailAddress": "me@home.example"})
    assert (await checks.look(store.get(account.id))).usable
    store.note_used(account.id)
    state = await checks.look(store.get(account.id))
    assert state.status == account_state.OTHER_LOGIN and state.login.address == "me@home.example"


@pytest.mark.asyncio
async def test_an_address_beside_somebody_elses_login_is_not_believed(checks, programs, store):
    programs.says(json.dumps({**GOOD, "storedLoginOrganizationUuid": "org-h"}))
    assert (await checks.look(_add(store))).status == account_state.SIGNED_OUT
    programs.says(json.dumps({**GOOD, "storedLoginOrganizationUuid": "org-w"}))
    assert (await checks.look(store.get("claude-2"))).usable


@pytest.mark.asyncio
async def test_a_folder_that_cannot_be_used_says_why_and_who_it_is(checks, programs, store):
    programs.says(json.dumps(GOOD))
    account = _add(store)
    with open(os.path.join(account.folder, "remote-settings.json"), "w") as f:
        f.write('{"cleanupPeriodDays": 7}')
    state = await checks.look(account)
    assert (state.status, state.problem.days, state.login.address) == (account_state.FOLDER, 7, "me@work.example")


@pytest.mark.asyncio
@pytest.mark.parametrize("version, status", [((2, 1, 340), account_state.PROGRAM_TOO_OLD), ((2, 1, 341), account_state.SIGNED_IN)])
async def test_an_old_claude_code_cannot_keep_accounts_apart(checks, programs, store, version, status):
    programs.says(json.dumps(GOOD))
    programs.version = version
    assert (await checks.look(_add(store))).status == status


@pytest.mark.asyncio
async def test_without_the_program(checks, store):
    account = _add(store)
    assert (await checks.look(account)).status == account_state.PROGRAM_MISSING
    assert await checks.sign_in_command(account) is None and await checks.sign_out(account) is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "said, code, status",
    [
        ("Logged in using ChatGPT", 0, account_state.SIGNED_IN),
        ("Logged in using an API key - ***", 0, account_state.SIGNED_IN),
        ("Not logged in", 1, account_state.NEW),
        ("panicked at src/main.rs", 101, account_state.UNKNOWN),
    ],
)
async def test_codex(checks, programs, store, said, code, status):
    programs.says(said, code)
    account = _add(store, CODEX, signed_in=None)
    assert (await checks.look(account)).status == status
    assert programs.calls() == [f"login status | {account.folder} | key:"]


@pytest.mark.asyncio
async def test_the_command_that_signs_in(checks, programs, store, tmp_path, monkeypatch):
    programs.says("")
    claude, codex = store.add(CLAUDE, 'a"; rm -rf ~'), store.add(CODEX, "$(x)")
    monkeypatch.setenv("PATH", str(tmp_path / "nothing"))
    assert await checks.sign_in_command(claude) == f"CLAUDE_CONFIG_DIR={claude.folder} {programs.path} auth login"
    assert await checks.sign_in_command(codex) == f"CODEX_HOME={codex.folder} {programs.path} login"
    # Short where a terminal finds the same program by its name.
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "claude").symlink_to(programs.path)
    monkeypatch.setenv("PATH", str(tmp_path / "bin"))
    assert await checks.sign_in_command(claude) == f"CLAUDE_CONFIG_DIR={claude.folder} claude auth login"


@pytest.mark.asyncio
async def test_a_folder_with_a_space_is_quoted(checks, programs, tmp_path):
    programs.says("")
    account = AccountStore(str(tmp_path / "r.db"), str(tmp_path / "my accounts")).add(CLAUDE, "Work")
    assert f"CLAUDE_CONFIG_DIR='{account.folder}' " in await checks.sign_in_command(account)


@pytest.mark.asyncio
async def test_signing_out(checks, programs, store):
    programs.says('{"loggedIn": false}', code=1)
    account = _add(store)
    assert await checks.sign_out(account) is True
    assert programs.calls()[0] == f"auth logout | {account.folder} | key:"
    # Still signed in afterwards: the login is there, whatever the command said.
    programs.says(json.dumps(GOOD))
    assert await checks.sign_out(account) is False


@pytest.mark.asyncio
async def test_the_computers_own_login_is_never_signed_out(checks, programs):
    from companion.agent_accounts import OWN, AgentAccount

    programs.says('{"loggedIn": false}', code=1)
    with pytest.raises(ValueError):
        await checks.sign_out(AgentAccount("claude", CLAUDE, OWN, "Computer's login"))
    assert programs.calls() == []


def _claude(folder, version):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "claude"
    path.write_text(f'#!/bin/sh\necho "{version} (Claude Code)"\n')
    path.chmod(0o755)
    return path


def test_the_newest_claude_is_used_for_accounts(tmp_path, monkeypatch):
    on_path, other = _claude(tmp_path / "a", "2.1.300"), _claude(tmp_path / "b", "2.1.360")
    monkeypatch.setenv("PATH", str(tmp_path / "a") + ":/bin:/usr/bin")
    monkeypatch.setattr(cli_support, "_fallback_locations", lambda: [other, tmp_path / "gone" / "claude"])
    monkeypatch.setattr(cli_support, "_bundled_cli", lambda: tmp_path / "no-bundle")
    newest = cli_support.NewestClaude()
    assert newest(None, {}) == (str(other), (2, 1, 360))
    assert newest(str(on_path), {}) == (str(on_path), (2, 1, 300)), "the person's choice"
    # An update is seen without a restart.
    _claude(tmp_path / "a", "2.1.400")
    assert newest(None, {}) == (str(on_path), (2, 1, 400))
    monkeypatch.setattr(cli_support, "_fallback_locations", list)
    monkeypatch.setenv("PATH", "/bin:/usr/bin")
    assert newest(None, {}) is None


@pytest.mark.asyncio
async def test_an_account_is_signed_out_when_its_program_says_so_and_not_before(checks, programs, store):
    account = _add(store)
    # The service refused it, so it counts as signed out here. The login is still in the Keychain.
    store.note_refused(account.id, GOOD["loginExpiresAt"])
    programs.says(json.dumps(GOOD))
    assert not await checks.sign_out(store.get(account.id))
    programs.says('{"loggedIn": false}', code=1)
    # Something of its own in the folder is no reason to keep it.
    os.makedirs(os.path.join(account.folder, "projects", "-x"))
    open(os.path.join(account.folder, "projects", "-x", "1.jsonl"), "w").close()
    assert await checks.sign_out(store.get(account.id))


@pytest.mark.asyncio
async def test_no_program_is_judged_before_the_persons_path_is_known(programs, tmp_path):
    known = []

    async def path_known():
        known.append(True)

    checks = AccountChecks(cli_path=lambda: None, base_env=dict, programs=programs, path_known=path_known)
    await checks.program(CLAUDE)
    assert known == [True]


def test_a_gateway_of_the_computer_gets_no_other_account(store):
    env = store.add(CLAUDE, "Personal").env()
    assert (env["ANTHROPIC_BASE_URL"], env["ANTHROPIC_CUSTOM_HEADERS"], env["ANTHROPIC_AUTH_TOKEN"]) == ("", "", "")
