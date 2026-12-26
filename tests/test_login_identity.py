"""Which account a login and a chat belong to, read from Claude's own files."""
from __future__ import annotations

import json
import os

import pytest

from companion import login_identity
from companion.login_identity import Login

WORK = {"accountUuid": "acc-1", "organizationUuid": "org-1", "emailAddress": "me@work.example", "organizationName": "Orion"}


def _write(path, login=WORK, **extra):
    path.write_text(json.dumps({"oauthAccount": login, **extra}))
    return path


@pytest.fixture
def login_file(tmp_path, monkeypatch):
    path = tmp_path / "claude.json"
    monkeypatch.setattr(login_identity, "DEFAULT_LOGIN_FILE", str(path))
    for name in (*login_identity.OTHER_LOGIN_KEYS, *login_identity.OTHER_PROVIDER_KEYS, "CLAUDE_CONFIG_DIR"):
        monkeypatch.delenv(name, raising=False)
    return path


def test_the_login_of_this_computer(login_file):
    _write(login_file)
    assert login_identity.current_login({}) == Login("acc-1", "org-1", "me@work.example", "Orion")


def test_a_configuration_folder_has_its_own_login(login_file, tmp_path):
    _write(login_file)
    folder = tmp_path / "second"
    folder.mkdir()
    _write(folder / ".claude.json", {**WORK, "accountUuid": "acc-2", "emailAddress": "me@home.example"})
    assert login_identity.current_login({"CLAUDE_CONFIG_DIR": str(folder)}).address == "me@home.example"


def test_a_new_sign_in_is_seen_at_once(login_file):
    _write(login_file)
    assert login_identity.current_login({}).account_id == "acc-1"
    _write(login_file, {**WORK, "accountUuid": "acc-2"})
    os.utime(login_file, ns=(1, 1))
    assert login_identity.current_login({}).account_id == "acc-2"


@pytest.mark.parametrize("key", login_identity.OTHER_LOGIN_KEYS)
def test_a_key_or_token_is_used_in_place_of_the_login(login_file, key):
    """The address in the file then says nothing about where a message goes."""
    _write(login_file)
    assert login_identity.current_login({key: "x"}) is None
    assert login_identity.current_login({key: ""}) is not None, "Claude ignores an empty one"


@pytest.mark.parametrize("key", login_identity.OTHER_PROVIDER_KEYS)
def test_another_provider_is_used_in_place_of_the_login(login_file, key):
    _write(login_file)
    assert login_identity.current_login({key: "1"}) is None
    assert login_identity.current_login({key: "0"}) is not None


def test_a_key_of_the_companions_own_environment_counts_too(login_file, monkeypatch):
    _write(login_file)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    assert login_identity.current_login({}) is None
    assert login_identity.current_login({"ANTHROPIC_API_KEY": ""}) is not None


@pytest.mark.parametrize("content", ["", "{", "[]", "{}", '{"oauthAccount": 5}', '{"oauthAccount": {"emailAddress": "a@b"}}'])
def test_a_file_that_names_no_login(login_file, content):
    login_file.write_text(content)
    assert login_identity.current_login({}) is None


def test_no_file_at_all(login_file):
    assert login_identity.current_login({}) is None


def _chat(tmp_path, *rows):
    path = tmp_path / "chat.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def _owner(account="acc-1", organization="org-1", **extra):
    return {"type": "session-owner", "accountUuid": account, "organizationUuid": organization, "via": "login", **extra}


def test_the_owner_of_a_chat(tmp_path):
    chat = _chat(tmp_path, {"type": "mode"}, _owner(), {"type": "user", "message": {"content": "hi"}})
    assert login_identity.owner_of_chat(chat) == Login("acc-1", "org-1")


def test_the_last_owner_counts(tmp_path):
    """The command line writes a new one when it is told to go on with another account."""
    assert login_identity.owner_of_chat(_chat(tmp_path, _owner(), _owner("acc-2"))).account_id == "acc-2"


def test_a_message_that_talks_about_owners_is_not_one(tmp_path):
    said = {"type": "user", "message": {"content": json.dumps(_owner("acc-9"))}}
    assert login_identity.owner_of_chat(_chat(tmp_path, _owner(), said)).account_id == "acc-1"
    assert login_identity.owner_of_chat(_chat(tmp_path, said)) is None


def test_a_chat_without_an_owner_or_without_a_file(tmp_path):
    assert login_identity.owner_of_chat(_chat(tmp_path, {"type": "user"})) is None
    assert login_identity.owner_of_chat(tmp_path / "gone.jsonl") is None


def test_a_line_that_is_cut_short_does_not_hide_the_owner(tmp_path):
    path = _chat(tmp_path, _owner())
    with open(path, "a") as f:
        f.write('{"type":"session-owner","accountUu')
    assert login_identity.owner_of_chat(path).account_id == "acc-1"


def test_the_same_account_in_another_company_is_another_login():
    assert Login("a", "x", "me@work").same_as(Login("a", "x", None))
    assert not Login("a", "x").same_as(Login("a", "y"))
    assert not Login("a", "x").same_as(Login("b", "x"))


def test_what_is_stored_can_be_read_again():
    login = Login("acc-1", "org-1", "me@work.example", "Orion")
    assert Login.from_json(login.to_json()) == login
    for broken in (None, "", "{", "[]", '{"account_id": 5}'):
        assert Login.from_json(broken) is None


def test_names_for_people():
    assert Login("a", "x", "me@work.example", "Orion").name == "me@work.example (Orion)"
    assert Login("a", "x", "me@work.example").name == "me@work.example"
    # A private account's own organization is only the address again.
    assert Login("a", "x", "me@home.example", "me@home.example's Organization").name == "me@home.example"
    assert Login("a", "x").name is None
