"""The separate OpenAI key and the user's own Codex login: a session on the key must leave the login alone."""
from __future__ import annotations

import asyncio
import json
import os

import pytest

pytest.importorskip("openai_codex")

from companion.adapters import codex_adapter as codex_adapter_module
from companion.adapters.codex_adapter import CodexAdapter, CodexLoginError
from companion.tests.test_codex_adapter import FakeCodexClient

KEY = "sk-the-separate-key"
OWN_LOGIN = {"auth_mode": "apikey", "OPENAI_API_KEY": "sk-the-users-own"}


@pytest.fixture
def codex_home(tmp_path, monkeypatch):
    """A Codex folder of its own, never the real one, with a login in it and no way out to the network."""
    home = tmp_path / "codex"
    home.mkdir()
    (home / "auth.json").write_text(json.dumps(OWN_LOGIN))
    (home / "config.toml").write_text(
        'model = "gpt-5"\nmodel_provider = "nowhere"\n[analytics]\nenabled = false\n'
        '[model_providers.nowhere]\nname = "nowhere"\nbase_url = "http://127.0.0.1:9/v1"\n'
        'wire_api = "responses"\nrequires_openai_auth = true\n'
    )
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("CODEX_HOME", str(home))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    return home


def _own_login(home):
    return json.loads((home / "auth.json").read_text())


async def test_the_real_codex_uses_the_key_and_leaves_the_users_login_alone(codex_home):
    pytest.importorskip("codex_cli_bin")
    adapter = CodexAdapter()
    await asyncio.wait_for(adapter.connect("s1", cwd=str(codex_home), api_key=KEY), timeout=30)
    try:
        account = await adapter._sessions["s1"].client.account()
        assert account.account.root.type == "apiKey"
    finally:
        await adapter.disconnect("s1")

    assert _own_login(codex_home) == OWN_LOGIN
    holding_the_key = [
        os.path.join(folder, name)
        for folder, _, names in os.walk(codex_home)
        for name in names
        if KEY.encode() in open(os.path.join(folder, name), "rb").read()
    ]
    assert holding_the_key == []


class _WritesTheKey(FakeCodexClient):
    """A Codex that does not know the setting and saves the key as the login."""

    home = None

    async def login_api_key(self, api_key: str) -> None:
        (self.home / "auth.json").write_text(json.dumps({"auth_mode": "apikey", "OPENAI_API_KEY": api_key}))


@pytest.mark.parametrize("had_login", [True, False])
async def test_a_codex_that_saves_the_key_anyway_gets_undone_and_starts_nothing(codex_home, had_login):
    if not had_login:
        (codex_home / "auth.json").unlink()
    client = _WritesTheKey()
    client.home = codex_home
    adapter = CodexAdapter(client_factory=lambda: client)

    with pytest.raises(CodexLoginError, match="your login was put back"):
        await adapter.connect("s1", cwd="/repo", api_key=KEY)

    assert (codex_home / "auth.json").exists() is had_login
    if had_login:
        assert _own_login(codex_home) == OWN_LOGIN
    assert client.closed and client.threads == [] and adapter.discover_sessions() == []


async def test_a_login_the_users_own_codex_renews_meanwhile_is_kept(codex_home):
    renewed = {"auth_mode": "chatgpt", "tokens": {"access_token": "newer"}}

    class Renewing(FakeCodexClient):
        async def login_api_key(self, api_key: str) -> None:
            (codex_home / "auth.json").write_text(json.dumps(renewed))

    adapter = CodexAdapter(client_factory=Renewing)
    await adapter.connect("s1", cwd="/repo", api_key=KEY)
    await adapter.disconnect("s1")

    assert _own_login(codex_home) == renewed


def test_only_a_session_on_the_key_gets_the_setting(monkeypatch):
    from companion.adapters import codex_engine, codex_features

    configs = []
    monkeypatch.setattr(codex_engine, "Codex", configs.append)
    codex_adapter_module.new_client()
    codex_adapter_module.new_client(key_in_memory=True)
    codex_adapter_module.new_client({"CODEX_HOME": "/an/account"})

    always = codex_features.overrides()
    assert "features.goals=false" in always and "features.unified_exec=false" in always
    assert configs[0].config_overrides == always and configs[0].env is None
    assert configs[1].config_overrides == (*always, 'cli_auth_credentials_store="ephemeral"')
    assert configs[2].env == {"CODEX_HOME": "/an/account"} and configs[2].config_overrides == always
