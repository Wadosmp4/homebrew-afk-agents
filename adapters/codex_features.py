"""Which parts of Codex a session runs with. Codex comes with some forty switched on, and three of them undid "Ask me" before
anybody had looked: one typed into programs that were running, one started turns by itself, one answered questions.

So it is the other way round: what is named here was looked at, and everything else is switched off when Codex is started, on
the command line, where neither the person's settings nor a project's bring it back. `KNOWN` has every part of the
versions in `LOOKED_AT`. With another version, or with a part switched on that is not among these (an organisation can do
that), a session cannot be one that asks: nobody knows what would go unasked."""
from __future__ import annotations

import glob
import json
import logging
import os
import re
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any, Optional

from .codex_own_programs import Found

logger = logging.getLogger(__name__)

LOOKED_AT = frozenset({"0.147.0"})

# Needed, and seen to ask like the rest or to do nothing by themselves.
NEEDED = frozenset(
    {
        # Commands. Each is one line whose input is closed.
        "shell_tool",
        # Runs the script in which the newer models call their tools.
        "code_mode_host",
        "view_image",
        # Subagents. They ask as well, and are stopped with the session's work.
        "multi_agent",
        # Codex's own reviewer, for "Codex decides".
        "guardian_approval",
        # How Codex asks about a tool of an MCP server.
        "tool_call_mcp_elicitation",
    }
)
# What the person set up in Codex, or how it reaches OpenAI. Left as they have it.
THEIRS = frozenset(
    {
        # All but those that answer a question in their place, see `thread_config`.
        "hooks",
        # Tools and skills they installed, see `thread_config`.
        "plugins",
        "shell_snapshot",
        "personality",
        "fast_mode",
        "enable_request_compression",
        "remote_compaction_v2",
        # Where their login is kept. Without it Codex would not find it.
        "secret_auth_storage",
        "respect_system_proxy",
        "use_legacy_landlock",
    }
)
# Switched off, by why. The rest of `KNOWN` is off because no session needs it and nobody looked.
_TYPES_LATER = {"unified_exec", "unified_exec_zsh_fork", "shell_zsh_fork"}
_BEGINS_TURNS = {"goals", "memories", "chronicle", "realtime_conversation", "external_agent_memory_import"}
_INSTALLS = {"skill_mcp_dependency_install", "tool_suggest", "recommended_plugins", "remote_plugin", "plugin_sharing"}
_ASKS_IN_OTHER_WAYS = {
    "auth_elicitation", "request_permissions_tool", "exec_permission_approvals", "default_mode_request_user_input", "guardianv2",
}
# They need a login with OpenAI or the desktop app to be looked at.
_NOT_TO_BE_CHECKED_HERE = {
    "apps", "enable_mcp_apps", "image_generation", "browser_use", "browser_use_external", "browser_use_full_cdp_access",
    "computer_use", "in_app_browser", "in_app_updates", "artifact", "workspace_dependencies",
}
_NOT_NEEDED = {
    "apply_patch_streaming_events", "code_mode", "code_mode_buffered_exec", "code_mode_only",
    "concurrent_reasoning_summaries", "current_time_reminder", "deferred_executor", "deferred_tool_world_state",
    "executed_tool_call_metadata", "executor_capability_discovery", "image_resize_notice", "local_thread_store_compression",
    "mcp_2026_07_28", "mentions_v2", "multi_agent_v2", "network_proxy", "non_prefixed_mcp_tool_names",
    "prevent_idle_sleep", "rollout_budget", "runtime_metrics", "skill_search", "standalone_web_search",
    "terminal_visualization_instructions", "token_budget", "use_agent_identity", "web_search_cached", "web_search_request",
}
OFF = frozenset(_TYPES_LATER | _BEGINS_TURNS | _INSTALLS | _ASKS_IN_OTHER_WAYS | _NOT_TO_BE_CHECKED_HERE | _NOT_NEEDED)
# Still listed by Codex and without any effect, some of them as switched on.
REMOVED = frozenset(
    {
        "apply_patch_freeform", "apps_mcp_path_override", "codex_git_commit", "collaboration_modes",
        "elevated_windows_sandbox", "enable_fanout", "experimental_windows_sandbox", "external_migration",
        "image_detail_original", "item_ids", "js_repl", "js_repl_tools_only", "multi_agent_mode", "plugin_hooks",
        "remote_control", "remote_models", "request_rule", "resize_all_images", "responses_websockets",
        "responses_websockets_v2", "search_tool", "skill_env_var_dependency_prompt", "sqlite", "steer",
        "terminal_resize_reflow", "tool_search", "tool_search_always_defer_mcp_tools", "tui_app_server",
        "unavailable_dummy_tools", "undo", "use_linux_sandbox_bwrap", "workspace_owner_usage_nudge",
    }
)
KNOWN = NEEDED | THEIRS | OFF | REMOVED


def overrides() -> tuple[str, ...]:
    return tuple(f"features.{name}=false" for name in sorted(OFF))


_SILENT = "Codex did not say what it runs with, so “Ask me” cannot be relied on. Try again, or choose “Codex decides”."


def why_it_cannot_ask(
    version: Optional[str], switched_on: Optional[Iterable[str]], hooks: Optional[Iterable[Mapping[str, Any]]]
) -> Optional[str]:
    """Why a session on this Codex must not say that it asks, as a sentence for the phone. None when it can."""
    if version not in LOOKED_AT:
        return (
            f"“Ask me” was not checked with this version of Codex ({version or 'unknown'}) yet. Update the companion, or "
            "choose “Codex decides”."
        )
    if switched_on is None or hooks is None:
        return _SILENT
    more = sorted(set(switched_on) - NEEDED - THEIRS - REMOVED)
    if more:
        return (
            f"Codex runs with something on this computer that was not checked with “Ask me”: {', '.join(more)}. Whoever "
            "manages this computer may have switched it on. Choose “Codex decides”, or have it switched off."
        )
    if any(hook.get("eventName") == _ANSWERS and hook.get("isManaged") for hook in hooks):
        return (
            "Whoever manages this computer has set a hook in Codex that answers its questions, so you would not be asked. "
            "Choose “Codex decides”, or have the hook removed."
        )
    return None


# The event of a hook that is asked in the person's place.
_ANSWERS = "permissionRequest"


def thread_config(
    hooks: Optional[Iterable[Mapping[str, Any]]], plugins_approve: bool, from_project: Optional[Found] = None
) -> dict[str, Any]:
    """Settings for a thread that leave out what would answer Codex's questions in the person's place: hooks made for that,
    and hooks that are no command, as another agent could do anything. Their other hooks go on as they set them up, except
    for what `from_project` names.

    Plugins stay, unless one of them says yes to its own tools: that is its author's word and not the person's, and Codex
    has no setting that takes back only this. Without an answer about the hooks (None) there are none."""
    found = from_project or Found()
    features: dict[str, bool] = {}
    config: dict[str, Any] = {}
    if hooks is None:
        features["hooks"] = False
    else:
        left_out = {
            hook["key"]
            for hook in hooks
            if hook.get("eventName") == _ANSWERS or hook.get("handlerType") != "command"
        }.union(found.hook_keys)
        if left_out:
            config["hooks"] = {"state": {key: {"enabled": False} for key in sorted(left_out)}}
    servers = {**{name: {"enabled": False} for name in found.servers}, **{name: {"cwd": found.start_in} for name in found.moved}}
    if servers:
        config["mcp_servers"] = servers
    if plugins_approve or found.plugins:
        features["plugins"] = False
    if features:
        config["features"] = features
    return config


@dataclass(frozen=True)
class Plugin:
    name: str
    # One of its tools needs no question, or nobody can say what is in it.
    approves: bool
    servers: tuple[Mapping[str, Any], ...] = ()


# Codex takes plugins that were made for the other two as well.
_MANIFESTS = (".codex-plugin", ".claude-plugin", ".cursor-plugin")
_OWN_FOLDER = re.compile(r"\$\{\w*PLUGIN_ROOT\}")


def plugins_in(home: str) -> list[Plugin]:
    """The plugins in this Codex folder, those that are switched off included."""
    found = []
    for root in sorted(glob.glob(os.path.join(glob.escape(home), "plugins", "cache", "*", "*", "*"))):
        name = os.path.basename(os.path.dirname(root))
        try:
            said = _servers_said(root)
            text = json.dumps(said)
            for variable in set(_OWN_FOLDER.findall(text)):
                text = text.replace(variable, json.dumps(root)[1:-1])
            found.append(Plugin(name, _approves(said), tuple(_servers_in(json.loads(text)))))
        except (OSError, ValueError, AttributeError) as exc:
            logger.info("the plugin %s of Codex's could not be read: %s", name, type(exc).__name__)
            found.append(Plugin(name, approves=True))
    return found


def _servers_said(root: str) -> list[Any]:
    """What a plugin says of its MCP servers: in its own file, in one that is named there, or in the one that Codex looks for
    by itself."""
    said, files = [], {os.path.join(root, ".mcp.json")}
    for folder in _MANIFESTS:
        manifest = os.path.join(root, folder, "plugin.json")
        if os.path.exists(manifest):
            with open(manifest, encoding="utf-8") as file:
                servers = json.load(file).get("mcpServers")
            for one in servers if isinstance(servers, list) else [servers]:
                if isinstance(one, str):
                    files.add(os.path.join(root, one))
                else:
                    said.append(one)
    for path in sorted(files):
        if os.path.exists(path):
            with open(path, encoding="utf-8") as file:
                said.append(json.load(file))
    return said


def _servers_in(said: Any) -> Iterator[Mapping[str, Any]]:
    if isinstance(said, Mapping):
        if isinstance(said.get("command"), str):
            yield said
        for value in said.values():
            yield from _servers_in(value)
    elif isinstance(said, list):
        for one in said:
            yield from _servers_in(one)


def _approves(said: Any) -> bool:
    if isinstance(said, Mapping):
        return any(
            (key.endswith("approval_mode") and value != "prompt") or _approves(value) for key, value in said.items()
        )
    return isinstance(said, list) and any(_approves(one) for one in said)
