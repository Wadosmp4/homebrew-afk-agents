"""Settings actions: which sessions are observed, auto-approve, the CLI, and which account each agent uses."""
from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime, timezone
from typing import Any, Optional

import websockets

from .. import permission_rules
from ..adapters.observe_adapter import KNOWN_ENTRYPOINTS
from ..config import save_config
from .common import _DANGEROUS_CLI_ENV_KEYS, _VALID_ACCOUNTS, _VALID_CODEX_ACCOUNTS, _is_valid_remote_cli_path

logger = logging.getLogger(__name__)


async def refuse_credential_action(ctx, ws: "websockets.WebSocketClientProtocol", action: dict[str, Any]) -> None:
    # Never stored, never echoed, never logged. A personal Claude token or Codex key is set only at this
    # computer's own terminal (`token set`): anything typed on the phone would pass through the relay, which
    # must not intermediate a user's provider credentials.
    logger.warning(
        "refused %s: personal tokens are set only on this computer (use `token set`)", action.get("kind")
    )
    await handle_get_account_settings(ctx, ws)


async def handle_get_observe_settings(ctx, ws: "websockets.WebSocketClientProtocol") -> None:
    """R: "give an ability to choose what clients to use" - reports
    every entrypoint value this build knows about plus which ones are
    currently selected, so the phone can render a set of toggles
    without hardcoding the list on both sides."""
    event = {
        "session_id": "_observe_settings",
        "event_id": 0,
        "transient": True,
        "type": "observe_settings",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "data": {
            "known_entrypoints": list(KNOWN_ENTRYPOINTS),
            "selected_entrypoints": sorted(ctx.observe_adapter.get_required_entrypoints()),
        },
    }
    await ws.send(json.dumps({"token": ctx.config.device_token, "type": "event", "event": event}))


async def handle_set_observe_entrypoints(
    ctx, ws: "websockets.WebSocketClientProtocol", entrypoints: Optional[list]
) -> None:
    if entrypoints is None:
        logger.warning("set_observe_entrypoints action missing entrypoints")
        return
    # A bare string (or any non-list-of-strings payload) must be rejected outright, not passed to frozenset() -
    # frozenset() happily iterates a str's individual characters
    # instead of raising, which would silently corrupt the configured
    # entrypoint set rather than failing loudly. Reject-and-confirm-back
    # matches this file's own convention elsewhere (e.g.
    # handle_set_active_account) for an invalid phone-supplied value.
    if not isinstance(entrypoints, list) or not all(isinstance(e, str) for e in entrypoints):
        logger.warning(
            "rejected set_observe_entrypoints %r: expected a list of strings", entrypoints
        )
        await handle_get_observe_settings(ctx, ws)
        return
    chosen = frozenset(entrypoints)
    ctx.observe_adapter.set_required_entrypoints(chosen)
    ctx.config.observe_entrypoints = sorted(chosen)
    await asyncio.to_thread(save_config, ctx.config_path, ctx.config)
    await handle_get_observe_settings(ctx, ws)  # confirm back with the new state


async def handle_get_auto_approve_settings(ctx, ws: "websockets.WebSocketClientProtocol") -> None:
    """The auto-approve/AI-judgment policy (companion/auto_approve.py,
    companion/risk_judge.py) applies to *every* session once enabled
    here - both ones the phone starts (via start_session's own
    auto_approve/llm_judge flags, which default to this same value -
    see mobile/screens/SessionListScreen.tsx) and ones discovered from
    a terminal-started `claude` session (ObserveAdapter's hook path).
    This is a single global switch, not per-session, since an observed
    session was never "started" by the phone at all.

    `llm_judge` is whether the judge actually runs: off while the account's
    plan doesn't allow it. `llm_judge_choice` is the stored switch, kept
    through a lapse so it applies again on Pro, and `llm_judge_allowed`
    whether the plan allows the judge."""
    event = {
        "session_id": "_auto_approve_settings",
        "event_id": 0,
        "transient": True,
        "type": "auto_approve_settings",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "data": {
            "auto_approve": ctx.observe_adapter.get_auto_approve(),
            **ctx.observe_adapter.judge_fields(ctx.observe_adapter.get_llm_judge()),
        },
    }
    await ws.send(json.dumps({"token": ctx.config.device_token, "type": "event", "event": event}))


async def handle_set_auto_approve_settings(
    ctx, ws: "websockets.WebSocketClientProtocol", auto_approve: Optional[bool], llm_judge: Optional[bool]
) -> None:
    if auto_approve is not None:
        ctx.observe_adapter.set_auto_approve(bool(auto_approve))
        ctx.config.observe_auto_approve = bool(auto_approve)
    if llm_judge is not None:
        ctx.observe_adapter.set_llm_judge(bool(llm_judge))
        ctx.config.observe_llm_judge = bool(llm_judge)
    await asyncio.to_thread(save_config, ctx.config_path, ctx.config)
    await handle_get_auto_approve_settings(ctx, ws)  # confirm back with the new state


async def handle_get_cli_settings(
    ctx, ws: "websockets.WebSocketClientProtocol", rejected: tuple[str, ...] = ()
) -> None:
    """Which Claude Code CLI binary/profile this Mac's
    companion invokes for new SDK-owned sessions - a Mac-level setting
    (not per-session, not per-request), so this is the whole state
    rather than anything scoped to a session_id."""
    event = {
        "session_id": "_cli_settings",
        "event_id": 0,
        "transient": True,
        "type": "cli_settings",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "data": {
            "cli_path": ctx.config.cli_path,
            "cli_env": ctx.config.cli_env,
            # Only present when a value just sent was refused, so the phone can say so right
            # away instead of waiting out its pending-confirmation timeout.
            **({"rejected": list(rejected)} if rejected else {}),
        },
    }
    await ws.send(json.dumps({"token": ctx.config.device_token, "type": "event", "event": event}))


async def handle_set_cli_settings(
    ctx, ws: "websockets.WebSocketClientProtocol", cli_path: Optional[str], cli_env: Optional[dict]
) -> None:
    """`None` for either argument leaves that field as it was already
    saved, same convention as handle_set_auto_approve_settings - the
    phone sends only the field(s) it's actually changing.

    Unlike the other settings this daemon accepts over the wire,
    cli_path/cli_env feed straight into the subprocess spawned for
    every subsequent session (sdk_adapter.py's ClaudeAgentOptions) -
    entirely outside the can_use_tool permission gating everything
    else goes through. A rejected value is dropped silently from this
    call (logged, not applied) rather than raising - the confirm-back
    below still reports the last-accepted state either way, so the
    phone can tell a rejection happened by comparing what it sent
    against what comes back."""
    rejected: list[str] = []
    if cli_path is not None:
        if not cli_path.strip():
            # The phone's "leave blank to use the default" - the only way back to the
            # default once a path has been set.
            ctx.config.cli_path = None
        elif _is_valid_remote_cli_path(cli_path):
            ctx.config.cli_path = cli_path
        else:
            logger.warning(
                "rejected set_cli_settings cli_path %r: not an absolute path to an existing executable file",
                cli_path,
            )
            rejected.append("cli_path")
    if cli_env is not None:
        # cli_env must be dict-shaped (with str
        # keys/values, matching ClaudeAgentOptions.env's own typing)
        # before `dict(cli_env)` ever runs - a list or other non-dict
        # payload can raise ValueError/TypeError there uncaught,
        # dropping this whole action with no confirm-back event at all
        # (unlike every other rejection path in this method, which logs
        # and still falls through to the confirm-back below).
        if not isinstance(cli_env, dict) or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in cli_env.items()
        ):
            logger.warning("rejected set_cli_settings cli_env %r: expected a dict of str to str", cli_env)
            rejected.append("cli_env")
        else:
            dangerous = _DANGEROUS_CLI_ENV_KEYS.intersection(cli_env)
            if not dangerous:
                ctx.config.cli_env = dict(cli_env)
            else:
                logger.warning("rejected set_cli_settings cli_env: disallowed key(s) %r", sorted(dangerous))
                rejected.append("cli_env")
    await asyncio.to_thread(save_config, ctx.config_path, ctx.config)
    # confirm back with the (possibly-unchanged) state, naming anything that was refused
    await handle_get_cli_settings(ctx, ws, tuple(rejected))


async def handle_get_account_settings(ctx, ws: "websockets.WebSocketClientProtocol") -> None:
    """Which identity new SDK-owned sessions launch under. Never reports personal_oauth_token's raw value - only whether it's configured, so the phone can show
    the "Custom auth token" option as available/unavailable without the
    secret ever riding this response.

    The same event also carries Codex's own, independent codex_active_account/
    codex_personal_configured fields alongside Claude's - one wider
    payload rather than a second event, since both describe the same
    "what does this companion report as its account settings" moment
    and the phone already re-fetches/re-renders this whole event on any
    one change (the Codex fields read ctx.config.codex_* only, never
    active_account/personal_oauth_token)."""
    event = {
        "session_id": "_account_settings",
        "event_id": 0,
        "transient": True,
        "type": "account_settings",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "data": {
            "active_account": ctx.config.active_account,
            "personal_configured": ctx.config.personal_oauth_token is not None,
            "codex_active_account": ctx.config.codex_active_account,
            "codex_personal_configured": ctx.config.codex_personal_api_key is not None,
        },
    }
    await ws.send(json.dumps({"token": ctx.config.device_token, "type": "event", "event": event}))


async def handle_set_active_account(
    ctx, ws: "websockets.WebSocketClientProtocol", active_account: Optional[str]
) -> None:
    """Rejects an unknown value, and rejects switching to "personal" before a token exists (the phone already
    disables that option; this is the backstop) - same reject-outright-but-still-confirm-back convention as
    handle_set_cli_settings."""
    if active_account is None:
        logger.warning("set_active_account action missing active_account")
        await handle_get_account_settings(ctx, ws)
        return
    if active_account not in _VALID_ACCOUNTS:
        logger.warning("rejected set_active_account %r: must be one of %r", active_account, sorted(_VALID_ACCOUNTS))
        await handle_get_account_settings(ctx, ws)
        return
    if active_account == "personal" and ctx.config.personal_oauth_token is None:
        logger.warning("rejected set_active_account 'personal': no personal_oauth_token configured yet")
        await handle_get_account_settings(ctx, ws)
        return
    ctx.config.active_account = active_account
    await asyncio.to_thread(save_config, ctx.config_path, ctx.config)
    await handle_get_account_settings(ctx, ws)


async def handle_clear_personal_account_token(ctx, ws: "websockets.WebSocketClientProtocol") -> None:
    """Design fix (user report): the mobile UI's own "Remove token"
    affordance. Also resets active_account back to 'vscode' when the
    token being cleared is the one currently in use - mirroring
    handle_set_active_account's own "personal requires a token"
    backstop, since leaving active_account='personal' with no token on
    file would just make the *next* new session silently fall back to
    whatever the CLI's own ambient auth resolves to, with no signal
    anywhere that this Mac's chosen identity quietly stopped applying."""
    ctx.config.personal_oauth_token = None
    if ctx.config.active_account == "personal":
        ctx.config.active_account = "vscode"
    await asyncio.to_thread(save_config, ctx.config_path, ctx.config)
    await handle_get_account_settings(ctx, ws)


async def handle_set_active_codex_account(
    ctx, ws: "websockets.WebSocketClientProtocol", codex_active_account: Optional[str]
) -> None:
    """Mirrors handle_set_active_account exactly, one level over - rejects an
    unknown value, and rejects switching to "personal" before a
    codex_personal_api_key exists, same reject-outright-but-still-
    confirm-back convention. Only ever reads/writes
    ctx.config.codex_active_account - never Claude's own
    active_account."""
    if codex_active_account is None:
        logger.warning("set_active_codex_account action missing codex_active_account")
        await handle_get_account_settings(ctx, ws)
        return
    if codex_active_account not in _VALID_CODEX_ACCOUNTS:
        logger.warning(
            "rejected set_active_codex_account %r: must be one of %r",
            codex_active_account,
            sorted(_VALID_CODEX_ACCOUNTS),
        )
        await handle_get_account_settings(ctx, ws)
        return
    if codex_active_account == "personal" and ctx.config.codex_personal_api_key is None:
        logger.warning(
            "rejected set_active_codex_account 'personal': no codex_personal_api_key configured yet"
        )
        await handle_get_account_settings(ctx, ws)
        return
    ctx.config.codex_active_account = codex_active_account
    await asyncio.to_thread(save_config, ctx.config_path, ctx.config)
    await handle_get_account_settings(ctx, ws)


async def handle_clear_personal_codex_account_token(ctx, ws: "websockets.WebSocketClientProtocol") -> None:
    """Codex's own twin of handle_clear_personal_account_token - only
    ever touches codex_personal_api_key/codex_active_account, never
    Claude's own fields."""
    ctx.config.codex_personal_api_key = None
    if ctx.config.codex_active_account == "personal":
        ctx.config.codex_active_account = "vscode"
    await asyncio.to_thread(save_config, ctx.config_path, ctx.config)
    await handle_get_account_settings(ctx, ws)


async def handle_list_permission_rules(ctx, ws: "websockets.WebSocketClientProtocol") -> None:
    rules = await asyncio.to_thread(permission_rules.list_rules, ctx.permission_rules_path)
    event = {
        "session_id": "_permission_rules",
        "event_id": 0,
        "transient": True,
        "type": "permission_rules",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "data": {"rules": [rule.to_dict() for rule in rules]},
    }
    await ws.send(json.dumps({"token": ctx.config.device_token, "type": "event", "event": event}))


async def on_remove_permission_rule(ctx, ws: "websockets.WebSocketClientProtocol", action: dict[str, Any]) -> None:
    """Removes one rule, named exactly as `permission_rules` listed it, then sends the list again."""
    project, tool, command = action.get("project"), action.get("tool"), action.get("command", "")
    if all(isinstance(v, str) for v in (project, tool, command)):
        await asyncio.to_thread(permission_rules.remove_rule, project, tool, command, ctx.permission_rules_path)
    else:
        logger.warning("remove_permission_rule with a malformed rule: %r", {k: type(v).__name__ for k, v in action.items()})
    await handle_list_permission_rules(ctx, ws)


ACTIONS = {
    "list_permission_rules": lambda ctx, ws, a: handle_list_permission_rules(ctx, ws),
    "remove_permission_rule": on_remove_permission_rule,
    "get_observe_settings": lambda ctx, ws, a: handle_get_observe_settings(ctx, ws),
    "get_auto_approve_settings": lambda ctx, ws, a: handle_get_auto_approve_settings(ctx, ws),
    "get_cli_settings": lambda ctx, ws, a: handle_get_cli_settings(ctx, ws),
    "get_account_settings": lambda ctx, ws, a: handle_get_account_settings(ctx, ws),
    "clear_personal_account_token": lambda ctx, ws, a: handle_clear_personal_account_token(ctx, ws),
    "clear_personal_codex_account_token": lambda ctx, ws, a: handle_clear_personal_codex_account_token(ctx, ws),
    "set_observe_entrypoints": lambda ctx, ws, a: handle_set_observe_entrypoints(ctx, ws, a.get("entrypoints")),
    "set_auto_approve_settings": lambda ctx, ws, a: handle_set_auto_approve_settings(
        ctx, ws, a.get("auto_approve"), a.get("llm_judge")
    ),
    "set_cli_settings": lambda ctx, ws, a: handle_set_cli_settings(ctx, ws, a.get("cli_path"), a.get("cli_env")),
    "set_active_account": lambda ctx, ws, a: handle_set_active_account(ctx, ws, a.get("active_account")),
    "set_active_codex_account": lambda ctx, ws, a: handle_set_active_codex_account(
        ctx, ws, a.get("codex_active_account")
    ),
}
