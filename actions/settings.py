"""Settings actions: which sessions are observed, the CLI, which account each agent uses, and which relay
address this computer connects to."""
from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime, timezone
from typing import Any, Optional

import websockets

from .. import permission_rules
from ..adapters.observe_adapter import KNOWN_ENTRYPOINTS
from ..config import update_config_field
from ..question_hook import SettingsProblem
from .common import _PHONE_SETTABLE_CLI_ENV_KEYS, _VALID_ACCOUNTS, _VALID_CODEX_ACCOUNTS, _is_valid_remote_cli_path
from .relay_move import on_use_relay

logger = logging.getLogger(__name__)


async def _save(ctx, *names: str) -> None:
    """Writes only what was changed here. Saving the whole config would undo what a command on this computer (`token
    set`, `pair`) has written since the daemon read it."""
    await asyncio.to_thread(update_config_field, ctx.config_path, **{name: getattr(ctx.config, name) for name in names})


async def refuse_credential_action(ctx, ws: "websockets.WebSocketClientProtocol", action: dict[str, Any]) -> None:
    # Never stored, never echoed, never logged. A personal Claude token or Codex key is set only at this
    # computer's own terminal (`token set`): anything typed on the phone would pass through the relay, which
    # must not intermediate a user's provider credentials.
    logger.warning(
        "refused %s: personal tokens are set only on this computer (use `token set`)", action.get("kind")
    )
    await handle_get_account_settings(ctx, ws)


async def handle_get_observe_settings(
    ctx, ws: "websockets.WebSocketClientProtocol", problem: Optional[str] = None
) -> None:
    """Every client this build knows and the ones selected, so the phone does not keep a list of its own; whether
    Claude's questions in those chats come to the phone, and whether it is alerted when Claude is done there. `problem`: why
    the last change of the questions was not made. `questions_stopped`: why none comes although they are on."""
    stopped = await asyncio.to_thread(ctx.question_switch.trouble)
    event = {
        "session_id": "_observe_settings",
        "event_id": 0,
        "transient": True,
        "type": "observe_settings",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "data": {
            "known_entrypoints": list(KNOWN_ENTRYPOINTS),
            "selected_entrypoints": sorted(ctx.observe_adapter.get_required_entrypoints()),
            "questions": await asyncio.to_thread(ctx.question_switch.is_on),
            **({"questions_stopped": stopped} if stopped is not None else {}),
            "done_alerts": ctx.observe_adapter.done_alerts,
            **({"questions_problem": problem} if problem is not None else {}),
        },
    }
    await ws.send(json.dumps({"token": ctx.config.device_token, "type": "event", "event": event}))


async def handle_set_observe_entrypoints(
    ctx, ws: "websockets.WebSocketClientProtocol", entrypoints: Optional[list]
) -> None:
    if entrypoints is None:
        logger.warning("set_observe_entrypoints action missing entrypoints")
        return
    # frozenset() would take a bare string apart into its characters without an error, so anything but a list of
    # strings is refused, and the phone is told the state as it stands.
    if not isinstance(entrypoints, list) or not all(isinstance(e, str) for e in entrypoints):
        logger.warning(
            "rejected set_observe_entrypoints %r: expected a list of strings", entrypoints
        )
        await handle_get_observe_settings(ctx, ws)
        return
    chosen = frozenset(entrypoints)
    ctx.observe_adapter.set_required_entrypoints(chosen)
    ctx.config.observe_entrypoints = sorted(chosen)
    # With `observe_done_alerts`, whose presence says that this list was chosen (config._settle_observed).
    await _save(ctx, "observe_entrypoints", "observe_done_alerts")
    await handle_get_observe_settings(ctx, ws)  # confirm back with the new state


async def handle_set_observe_questions(ctx, ws: "websockets.WebSocketClientProtocol", enabled: Any) -> None:
    """Has Claude's questions in chats started on this computer come to the phone as well, or not any more. It writes to
    the person's own Claude Code settings, so the phone asks them first."""
    problem = None
    if isinstance(enabled, bool):
        try:
            await asyncio.to_thread(ctx.question_switch.turn, enabled)
        except SettingsProblem as exc:
            problem = str(exc)
        except OSError as exc:
            logger.warning("could not switch the questions: %s", type(exc).__name__)
            problem = "The companion could not write to its own folder on that computer."
    await handle_get_observe_settings(ctx, ws, problem)


async def handle_set_observe_done_alerts(ctx, ws: "websockets.WebSocketClientProtocol", enabled: Any) -> None:
    if isinstance(enabled, bool):
        ctx.observe_adapter.done_alerts = ctx.config.observe_done_alerts = enabled
        await _save(ctx, "observe_done_alerts")
    await handle_get_observe_settings(ctx, ws)


async def handle_get_auto_approve_settings(ctx, ws: "websockets.WebSocketClientProtocol") -> None:
    """For an older phone, which has a switch for calls that need no person in chats started on this computer. There every
    call is asked about, so it is told that the switch is off, whatever it sets."""
    event = {
        "session_id": "_auto_approve_settings",
        "event_id": 0,
        "transient": True,
        "type": "auto_approve_settings",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "data": {"auto_approve": False},
    }
    await ws.send(json.dumps({"token": ctx.config.device_token, "type": "event", "event": event}))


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
    """`None` leaves that field as it was: the phone sends only what it changes.

    Both feed straight into the process started for every later session, outside the permission prompts that everything
    else goes through, so a bad value is refused and logged. The answer names what was refused."""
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
        if not isinstance(cli_env, dict) or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in cli_env.items()
        ):
            # Values are never logged: a variable is a likely place for a secret.
            logger.warning("rejected set_cli_settings cli_env: expected a dict of str to str")
            rejected.append("cli_env")
        elif refused := sorted(set(cli_env) - _PHONE_SETTABLE_CLI_ENV_KEYS):
            logger.warning("rejected set_cli_settings cli_env: not settable from a phone: %r", refused)
            rejected.append("cli_env")
        else:
            ctx.config.cli_env = dict(cli_env)
    await _save(ctx, "cli_path", "cli_env")
    # confirm back with the (possibly-unchanged) state, naming anything that was refused
    await handle_get_cli_settings(ctx, ws, tuple(rejected))


async def handle_get_account_settings(ctx, ws: "websockets.WebSocketClientProtocol") -> None:
    """Which login new sessions use. Never a token itself, only whether one is configured, so the phone can offer that
    choice. Claude's and Codex's fields ride in one event because the phone shows them together."""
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
    await _save(ctx, "active_account")
    await handle_get_account_settings(ctx, ws)
    ctx.accounts_view.changed()


async def handle_clear_personal_account_token(ctx, ws: "websockets.WebSocketClientProtocol") -> None:
    """The phone's "Remove token". Also puts active_account back to "vscode" when it was the one in use: left at
    "personal" with no token, new sessions would use another login than the one shown, and nothing would say so."""
    ctx.config.personal_oauth_token = None
    if ctx.config.active_account == "personal":
        ctx.config.active_account = "vscode"
    await _save(ctx, "personal_oauth_token", "active_account")
    await handle_get_account_settings(ctx, ws)
    ctx.accounts_view.changed()


async def handle_set_active_codex_account(
    ctx, ws: "websockets.WebSocketClientProtocol", codex_active_account: Optional[str]
) -> None:
    """handle_set_active_account for Codex. Touches only Codex's own field."""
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
    await _save(ctx, "codex_active_account")
    await handle_get_account_settings(ctx, ws)
    ctx.accounts_view.changed()


async def handle_clear_personal_codex_account_token(ctx, ws: "websockets.WebSocketClientProtocol") -> None:
    """handle_clear_personal_account_token for Codex. Touches only Codex's own fields."""
    ctx.config.codex_personal_api_key = None
    if ctx.config.codex_active_account == "personal":
        ctx.config.codex_active_account = "vscode"
    await _save(ctx, "codex_personal_api_key", "codex_active_account")
    await handle_get_account_settings(ctx, ws)
    ctx.accounts_view.changed()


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
    "use_relay": on_use_relay,
    "list_permission_rules": lambda ctx, ws, a: handle_list_permission_rules(ctx, ws),
    "remove_permission_rule": on_remove_permission_rule,
    "get_observe_settings": lambda ctx, ws, a: handle_get_observe_settings(ctx, ws),
    "set_observe_done_alerts": lambda ctx, ws, a: handle_set_observe_done_alerts(ctx, ws, a.get("enabled")),
    "set_observe_questions": lambda ctx, ws, a: handle_set_observe_questions(ctx, ws, a.get("enabled")),
    "get_auto_approve_settings": lambda ctx, ws, a: handle_get_auto_approve_settings(ctx, ws),
    "get_cli_settings": lambda ctx, ws, a: handle_get_cli_settings(ctx, ws),
    "get_account_settings": lambda ctx, ws, a: handle_get_account_settings(ctx, ws),
    "clear_personal_account_token": lambda ctx, ws, a: handle_clear_personal_account_token(ctx, ws),
    "clear_personal_codex_account_token": lambda ctx, ws, a: handle_clear_personal_codex_account_token(ctx, ws),
    "set_observe_entrypoints": lambda ctx, ws, a: handle_set_observe_entrypoints(ctx, ws, a.get("entrypoints")),
    "set_auto_approve_settings": lambda ctx, ws, a: handle_get_auto_approve_settings(ctx, ws),
    "set_cli_settings": lambda ctx, ws, a: handle_set_cli_settings(ctx, ws, a.get("cli_path"), a.get("cli_env")),
    "set_active_account": lambda ctx, ws, a: handle_set_active_account(ctx, ws, a.get("active_account")),
    "set_active_codex_account": lambda ctx, ws, a: handle_set_active_codex_account(
        ctx, ws, a.get("codex_active_account")
    ),
}
