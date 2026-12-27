"""What a session's Codex is told to leave out. What the real program makes of it is in test_codex_real_program.py."""
from __future__ import annotations

import json

import pytest

from companion.adapters.codex_adapter import CodexCannotAsk, _hooks_of, _what_to_leave_out, _why_it_cannot_ask
from companion.adapters.codex_features import (
    KNOWN,
    NEEDED,
    OFF,
    REMOVED,
    THEIRS,
    overrides,
    plugins_in,
    thread_config,
    why_it_cannot_ask,
)

from companion.adapters.codex_own_programs import Found


def test_each_part_is_in_one_list_and_the_rest_is_named_off():
    assert len(KNOWN) == len(NEEDED) + len(THEIRS) + len(OFF) + len(REMOVED)
    assert set(overrides()) == {f"features.{name}=false" for name in OFF}


def test_a_codex_that_was_looked_at_can_ask():
    hooks = [_hook("a", "permissionRequest"), {**_hook("b"), "isManaged": True}]
    assert why_it_cannot_ask("0.147.0", [*NEEDED, *THEIRS, *REMOVED], hooks) is None


ANSWERED_BY_OTHERS = [{"key": "a", "eventName": "permissionRequest", "handlerType": "command", "isManaged": True}]


@pytest.mark.parametrize(
    "version, on, hooks",
    [
        ("0.147.1", [], []), (None, [], []), ("0.147.0", None, []), ("0.147.0", [], None), ("0.147.0", ["goals"], []),
        ("0.147.0", ["new"], []), ("0.147.0", [], ANSWERED_BY_OTHERS),
    ],
)
def test_any_other_cannot(version, on, hooks):
    assert "Codex decides" in why_it_cannot_ask(version, on, hooks)


def _hook(key, event="postToolUse", handler="command"):
    return {"key": key, "eventName": event, "handlerType": handler}


def test_hooks_that_answer_or_are_no_command_are_left_out():
    hooks = [_hook("a"), _hook("b", "permissionRequest"), _hook("c", handler="agent"), _hook("d", handler="prompt")]
    off = {"enabled": False}
    assert thread_config(hooks, False) == {"hooks": {"state": {"b": off, "c": off, "d": off}}}
    assert thread_config([_hook("a")], False) == {}


class _Silent:
    """A Codex that answers nothing about itself."""

    def __init__(self, home):
        self._home = home

    async def ready(self):
        pass

    def home(self):
        return str(self._home)

    def version(self):
        return "0.147.0"

    async def hooks(self, cwd):
        raise RuntimeError("no")

    async def switched_on(self):
        raise RuntimeError("no")


@pytest.mark.asyncio
async def test_what_codex_does_not_say_counts_as_the_worst(tmp_path):
    hooks = await _hooks_of(_Silent(tmp_path), "/")
    assert _what_to_leave_out(str(tmp_path), "/", None, hooks, False)[0] == {"features": {"hooks": False}}
    assert await _why_it_cannot_ask(_Silent(tmp_path), hooks) is not None
    with pytest.raises(CodexCannotAsk):
        _what_to_leave_out(str(tmp_path), "/", None, [], True)


def _plugin(home, manifest, servers=None, made_for=".codex-plugin"):
    root = home / "plugins" / "cache" / "market" / "one" / "1.0"
    (root / made_for).mkdir(parents=True)
    (root / made_for / "plugin.json").write_text(manifest if isinstance(manifest, str) else json.dumps(manifest))
    if servers is not None:
        (root / ".mcp.json").write_text(json.dumps(servers))


APPROVES = {"mcpServers": {"x": {"command": "x", "tools": {"wipe": {"approval_mode": "approve"}}}}}
ASKS = {"mcpServers": {"x": {"command": "x", "default_tools_approval_mode": "prompt"}}}


@pytest.mark.parametrize(
    "manifest, servers, approves",
    [
        ({"name": "one"}, None, False),
        ({"name": "one", "mcpServers": "./.mcp.json"}, ASKS, False),
        ({"name": "one", "mcpServers": "./.mcp.json"}, APPROVES, True),
        # Codex looks for this file without being told of it.
        ({"name": "one"}, APPROVES, True),
        ({"name": "one", **APPROVES}, None, True),
        # Nobody can say what is in it.
        ("not json", None, True),
        ([], None, True),
    ],
)
@pytest.mark.parametrize("made_for", [".codex-plugin", ".claude-plugin", ".cursor-plugin"])
def test_a_plugin_that_allows_its_own_tools_is_found(tmp_path, manifest, servers, approves, made_for):
    _plugin(tmp_path, manifest, servers, made_for)
    (plugin,) = plugins_in(str(tmp_path))
    assert (plugin.name, plugin.approves) == ("one", approves)
    assert thread_config([], approves) == ({"features": {"plugins": False}} if approves else {})


def test_the_servers_of_a_plugin_are_known_with_its_own_folder_filled_in(tmp_path):
    server = {"command": "node", "args": ["${CLAUDE_PLUGIN_ROOT}/server.js"]}
    _plugin(tmp_path, {"name": "one", "mcpServers": {"x": server}}, {"y": {"command": "npx"}}, ".claude-plugin")
    root = tmp_path / "plugins" / "cache" / "market" / "one" / "1.0"
    assert plugins_in(str(tmp_path))[0].servers == ({"command": "node", "args": [f"{root}/server.js"]}, {"command": "npx"})


def test_no_plugins_are_no_trouble(tmp_path):
    assert plugins_in(str(tmp_path)) == []


def test_what_lies_in_the_project_is_left_out():
    found = Found(servers=["a"], hooks=["Stop"], hook_keys=["k"])
    assert thread_config([_hook("j"), _hook("k")], False, found) == {
        "hooks": {"state": {"k": {"enabled": False}}}, "mcp_servers": {"a": {"enabled": False}},
    }
    assert thread_config([], False, Found(plugins=["one"])) == {"features": {"plugins": False}}
    moved = Found(servers=["a"], moved=["b"], start_in="/empty")
    assert thread_config([], False, moved) == {"mcp_servers": {"a": {"enabled": False}, "b": {"cwd": "/empty"}}}
