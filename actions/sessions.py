"""Actions on a session's lifecycle and turn: starting, opening, ending, per-session settings, digests."""
from __future__ import annotations

import asyncio
import json
import logging
import os
import sqlite3
from datetime import datetime, timezone
from dataclasses import dataclass
from typing import Any, Awaitable, Optional

import websockets
from claude_agent_sdk import CLINotFoundError

from .. import digest, history, permission_rules, session_registry
from ..adapters.codex_adapter import CodexCannotAsk, CodexLoginError
from ..adapters.events import Event
from ..agent_accounts import CLAUDE, AgentAccount
from ..attachments import IncomingFile, message_echo

from .common import requester_of
from ..session_accounts import GONE, AccountUnusable, ClaudeRun, digest_args

logger = logging.getLogger(__name__)

# More than a day's starts from any phone: a repeat only matters within the relay's daily allowance window.
STARTED_REQUESTS_KEPT = 512


async def on_start_session(ctx, ws: "websockets.WebSocketClientProtocol", action: dict[str, Any]) -> None:
    # A caller that names no agent means Claude.
    agent = action.get("agent") or "claude_code"
    request_id = action.get("client_request_id")
    if isinstance(request_id, str) and request_id:
        # Before anything that can fail: reporting a repeat as failed would have the relay give back the use the first
        # one was counted for, and that one started.
        if request_id in ctx._started_requests:
            # The first start's session_started is stored by the relay and replayed, so the phone still learns of it.
            logger.info("start_session repeated for a request already started; starting nothing")
            return
        ctx._started_requests[request_id] = None
        while len(ctx._started_requests) > STARTED_REQUESTS_KEPT:
            ctx._started_requests.popitem(last=False)
    else:
        request_id = None
    if agent not in ctx._session_starters:
        logger.warning(
            "rejected start_session agent %r: must be one of %r", agent, sorted(ctx._session_starters)
        )
        await _report_start_failed(ctx, ws, action, request_id, "This computer can't start that agent. Update its companion.")
        return
    try:
        account = await _asked_account(ctx, agent, action)
        await ctx._start_session_for_agent(
            ws,
            agent,
            account=account,
            cwd=action.get("cwd"),
            model=action.get("model"),
            permission_mode=action.get("permission_mode"),
            sandbox=action.get("sandbox"),
            # Echoed back on session_started, so the phone that asked knows its own new session. The folder would not
            # do: its path comes back with symlinks resolved.
            client_request_id=action.get("client_request_id"),
        )
    except Exception as exc:
        # Not the action itself: it names the user's folders. Nor why an account cannot be used, which names addresses.
        if isinstance(exc, AccountUnusable):
            logger.warning("start_session refused for agent %r: %s", agent, exc.code)
        else:
            logger.exception("start_session failed for agent %r", agent)
        reason = await asyncio.to_thread(_start_failure_reason, exc, agent, action.get("cwd"))
        await _report_start_failed(
            ctx, ws, action, request_id, reason, code=exc.code if isinstance(exc, AccountUnusable) else None
        )
        return
    if ACCOUNT_FIELD in action and action.get("cwd"):
        try:
            await asyncio.to_thread(ctx.accounts.store.choose, os.path.realpath(action["cwd"]), agent, account.id)
        except (sqlite3.Error, OSError):
            # The session runs. Only the next one in this folder has to be told again.
            logger.exception("could not remember the account chosen for a project")


# Which account a session is to run on. A phone that knows accounts always sends it, with BY_PROJECT for a folder that was
# typed by hand. Without it the request comes from an older phone, which could not show another account than the usual.
ACCOUNT_FIELD = "account_id"
BY_PROJECT = "by_project"


async def _asked_account(ctx, agent: str, action: dict[str, Any]) -> AgentAccount:
    if ACCOUNT_FIELD not in action:
        return ctx.accounts.usual(agent)
    asked = action[ACCOUNT_FIELD]
    if asked == BY_PROJECT:
        return await asyncio.to_thread(ctx.accounts.for_project, action.get("cwd"), agent)
    account = await asyncio.to_thread(ctx.accounts.get, asked) if isinstance(asked, str) else None
    if account is None or account.agent != agent:
        raise AccountUnusable("That account is no longer on this computer.", GONE)
    return account


def _start_failure_reason(exc: Exception, agent: str, cwd: Any) -> str:
    """What to show on the phone. Never an exception's own text, which can quote paths, settings and output, unless it
    was written for the user."""
    if isinstance(cwd, str) and cwd and not os.path.isdir(os.path.realpath(cwd)):
        return "That folder isn't on this computer."
    if isinstance(exc, AccountUnusable):
        return str(exc)
    if agent == "codex":
        if isinstance(exc, (CodexLoginError, CodexCannotAsk)):
            return str(exc)
        if isinstance(exc, ImportError):
            return "Codex isn't set up on this computer."
        return "Codex couldn't be started on this computer."
    if isinstance(exc, CLINotFoundError):
        return "Claude Code wasn't found on this computer."
    return "Claude Code couldn't be started on this computer."


async def _report_start_failed(
    ctx,
    ws: "websockets.WebSocketClientProtocol",
    action: dict[str, Any],
    request_id: Optional[str],
    reason: str,
    code: Optional[str] = None,
) -> None:
    """Tells the relay, which gives a free account its start back, and the phone that asked, which would otherwise wait
    for a session that is not coming. A start with no request id has nothing either of them could match."""
    if request_id is None:
        return
    # It may be tried again under the same id.
    ctx._started_requests.pop(request_id, None)
    # The one it was asked on may have been replaced in the seconds a start takes.
    ws = ctx._connection_for(ws) or ws
    token = ctx.config.device_token
    await ws.send(json.dumps({"token": token, "type": "start_failed", "client_request_id": request_id}))
    event = Event(
        session_id="_session_start",
        event_id=0,
        type="session_start_failed",
        timestamp=datetime.now(timezone.utc).isoformat(),
        data={"client_request_id": request_id, "reason": reason, **({"code": code} if code else {})},
    ).to_dict()
    event.update(requester_of(action))
    await ws.send(json.dumps({"token": token, "type": "event", "event": event}))


async def on_open_session(ctx, ws: "websockets.WebSocketClientProtocol", action: dict[str, Any]) -> None:
    # An observed session's content only starts forwarding once the phone actually opens it. A no-op for a
    # session this companion started, which forwards from the moment it was created.
    ctx.observe_adapter.open_session(action.get("session_id"))


async def on_end_session(ctx, adapter: Any, session_id: str, action: dict[str, Any]) -> None:
    # Mark the registry 'ended' here, before the adapter drops the session, not only reactively when
    # `_forward_events` sees session_ended. Otherwise another action for this id, dispatched in the window
    # between the adapter popping the session and the registry write landing, would find no adapter, see the
    # registry still 'active', and resurrect the session the user just ended. `_forward_events` keeps its own
    # mark for a session that ends on its own.
    if adapter in (ctx.sdk_adapter, ctx.codex_adapter):
        async with ctx._session_registry_lock:
            await asyncio.to_thread(session_registry.mark_session_ended, session_id, ctx.session_registry_path)
    await adapter.disconnect(session_id)


async def on_set_session_auto_approve(ctx, adapter: Any, session_id: str, action: dict[str, Any]) -> None:
    # An older phone's switch for one chat of this computer. In those every call is asked about.
    if adapter is ctx.observe_adapter:
        adapter.emit_custom(session_id, "session_auto_approve", auto_approve=False)


async def on_set_session_permission_mode(ctx, adapter: Any, session_id: str, action: dict[str, Any]) -> None:
    # Live, no-reconnect change, for sessions of our own (an observed session has no client of ours to send a
    # control request to). Persisted only when the adapter reports success, so a later restart-resume picks
    # up the live change; persisting is not what applies it.
    mode = action.get("permission_mode")
    if adapter is ctx.sdk_adapter:
        if await adapter.set_session_permission_mode(session_id, mode):
            await ctx._persist_sdk_session_registry(session_id, permission_mode=mode)
    elif adapter is ctx.codex_adapter:
        if ctx.codex_adapter.set_session_permission_mode(session_id, mode):
            await ctx.save_codex_settings(session_id, permission_mode=mode)


async def on_set_session_model(ctx, adapter: Any, session_id: str, action: dict[str, Any]) -> None:
    # Same shape as the permission mode above. A Codex session takes the same action, and None is its default model.
    if adapter is ctx.sdk_adapter:
        model = action.get("model")
        if await adapter.set_session_model(session_id, model):
            await ctx._persist_sdk_session_registry(session_id, model=model)
    elif adapter is ctx.codex_adapter:
        if await ctx.codex_adapter.choose_model(session_id, action.get("model")):
            await ctx.save_codex_settings(session_id, model=ctx.codex_adapter.model_of(session_id))


async def on_set_session_sandbox(ctx, adapter: Any, session_id: str, action: dict[str, Any]) -> None:
    # Codex only (Claude has no sandbox concept); a no-op for any other adapter.
    if adapter is ctx.codex_adapter:
        if ctx.codex_adapter.set_session_sandbox(session_id, action.get("sandbox")):
            await ctx.save_codex_settings(session_id, sandbox=action.get("sandbox"))


async def on_stop_task(ctx, adapter: Any, session_id: str, action: dict[str, Any]) -> None:
    # Stops a background subagent the session started with the "Task" tool. Claude sessions only (the other
    # adapters have no client of ours to send the control request to). Nothing to persist.
    if adapter is ctx.sdk_adapter:
        await adapter.stop_task(session_id, action.get("task_id"))


async def handle_session_digest(ctx, adapter, session_id: str) -> None:
    """On-demand "Catch me up". A session with no folder or transcript, or a digest that could not be made, is answered
    with available=False, never an exception."""
    cwd = adapter.get_cwd(session_id)
    if cwd is None:
        adapter.emit_custom(session_id, "session_digest", available=False, text=None)
        return
    events = await asyncio.to_thread(history.read_session_history, session_id, str(ctx.observe_adapter.projects_dir))
    # The direct-API path only when the user turned it on (CompanionConfig.digest_use_api).
    api_client = digest.get_api_client() if ctx.config.digest_use_api else None
    # Written by the session's own account, unless there is a key for it.
    run = await ctx.claude_run_for(session_id) if events else None
    if not events or (api_client is None and run is None):
        adapter.emit_custom(session_id, "session_digest", available=False, text=None)
        return
    text = await digest.generate_digest(events, api_client=api_client, **digest_args(run))
    adapter.emit_custom(session_id, "session_digest", available=text is not None, text=text)


# One catch-up asks about the sessions the phone would list; this bounds how many transcripts one request reads.
MAX_ACTIVITY_SESSIONS = 40


async def handle_sessions_activity(ctx, ws: "websockets.WebSocketClientProtocol", session_ids) -> None:
    """What the phone's catch-up list shows for each session, read from the transcripts with no model call: how the
    agent's last message starts, any question it is waiting on, notes for an optional written summary, and whether
    the session is the user's own (started or resumed from a phone) or one this computer only watches."""
    ids = [s for s in session_ids if isinstance(s, str)][:MAX_ACTIVITY_SESSIONS] if isinstance(session_ids, list) else []
    started_here = set(ctx.sdk_adapter.discover_sessions()) | set(ctx.codex_adapter.discover_sessions())
    try:
        async with ctx._session_registry_lock:
            records = await asyncio.to_thread(session_registry.list_known_sessions, path=ctx.session_registry_path)
        started_here |= {record.session_id for record in records}
    except Exception:
        logger.exception("session_registry read failed; only running sessions count as the user's own")
    projects_dir = str(ctx.observe_adapter.projects_dir)

    def read() -> list[dict]:
        found = []
        for session_id in ids:
            try:
                events = history.read_recent_events(session_id, projects_dir, at_least=digest.MAX_EVENTS_IN_PROMPT) or []
            except Exception:
                logger.exception("could not read activity for session %r", session_id)
                continue
            found.append(
                {
                    "session_id": session_id,
                    # None when there is no way to tell (no record and no transcript, as for an old Codex
                    # session): the phone then goes by what it already knows.
                    "own": True if session_id in started_here else (False if events else None),
                    "last": digest.last_word(events),
                    "waiting": digest.waiting_on_person(events),
                    "notes": digest.recent_activity(events),
                }
            )
        return found

    event = {
        "session_id": "_sessions_activity",
        "event_id": 0,
        "transient": True,
        "type": "sessions_activity",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "data": {"sessions": await asyncio.to_thread(read)},
    }
    await ws.send(json.dumps({"token": ctx.config.device_token, "type": "event", "event": event}))


async def handle_compose_digest(
    ctx, ws: "websockets.WebSocketClientProtocol", session_summaries: Optional[list]
) -> None:
    """The written version of the catch-up list, made only when the user asks for it: the phone sends each listed
    session's notes, from every paired computer, for one model call. It is about no single session, so the answer goes
    out on a sentinel session id."""
    summaries = [s for s in session_summaries if isinstance(s, dict)] if isinstance(session_summaries, list) else []
    api_client = digest.get_api_client() if ctx.config.digest_use_api else None
    text = await _overview(ctx, summaries, api_client)
    event = {
        "session_id": "_cross_session_digest",
        "event_id": 0,
        "transient": True,
        "type": "cross_session_digest",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "data": {"available": text is not None, "text": text},
    }
    await ws.send(json.dumps({"token": ctx.config.device_token, "type": "event", "event": event}))


async def _overview(ctx, summaries: list[dict[str, Any]], api_client: Any) -> Optional[str]:
    """One model call for each account, with the notes of its own sessions only, joined under the accounts' names. A
    session whose notes no account may be given now is left out."""
    if api_client is not None or not summaries:
        run = await ctx.accounts.run(ctx.accounts.usual(CLAUDE))
        return await digest.compose_cross_session_digest(summaries, api_client=api_client, **_no_switch(run))
    groups: dict[str, tuple[AgentAccount, list[dict[str, Any]]]] = {}
    for summary in summaries:
        account = await ctx.account_for_overview(summary.get("session_id"))
        if account is not None:
            groups.setdefault(account.id, (account, []))[1].append(summary)

    async def write(account: AgentAccount, its: list[dict[str, Any]]) -> Optional[str]:
        try:
            await ctx.accounts.prepare(account)
        except AccountUnusable:
            return None
        run = await ctx.accounts.run(account)
        text = await digest.compose_cross_session_digest(its, **_no_switch(run))
        return text if text is None or len(groups) == 1 else f"{account.name}\n{text}"

    # Side by side: the phone waits for all of it, and not much longer than one takes.
    parts = await asyncio.gather(*(write(*group) for group in groups.values()))
    return "\n\n".join(part for part in parts if part is not None) or None


def _no_switch(run: ClaudeRun) -> dict[str, Any]:
    return {name: value for name, value in digest_args(run).items() if name != "use_cli"}


async def on_respond_to_permission(ctx, adapter, session_id: str, action: dict[str, Any]) -> None:
    """Answers a pending request. With `remember: "project"` and an Allow, the rule is built from this computer's
    own record of the request and the session's folder, never from anything else in the action. A request this
    computer no longer waits on (answered at the Mac, or from another phone) gets an `action_rejected` back, so the
    phone can drop its card instead of waiting."""
    request_id = action.get("request_id")
    lookup = getattr(adapter, "pending_request", None)
    if callable(lookup):
        pending = lookup(session_id, request_id) if isinstance(request_id, str) else None
        if pending is None:
            _say_it_was_over(adapter, session_id, action)
            return
        # An adapter may have reasons of its own not to offer it, which hold for a phone that asks all the same.
        may_remember = getattr(adapter, "may_remember", None)
        if (
            action.get("decision") == "allow"
            and action.get("remember") == "project"
            and (may_remember is None or may_remember(session_id, request_id))
        ):
            tool, tool_input, cwd = pending
            try:
                rule = await asyncio.to_thread(
                    permission_rules.remember, tool, tool_input, cwd, ctx.permission_rules_path
                )
            except Exception:
                # The Allow itself still goes through below; only the "remember" part is lost, and the phone
                # shows no "Rule saved" for it.
                logger.warning("could not save the permission rule for %s", tool, exc_info=True)
                rule = None
            if rule is None:
                logger.info("not remembering a rule for an ineligible %s request", tool)
            else:
                # The phone needs the exact rule to offer Undo (remove_permission_rule names it field by field).
                adapter.emit_custom(
                    session_id,
                    "permission_rule_saved",
                    request_id=request_id,
                    rule=rule.to_dict(),
                    client_action_id=action.get("client_action_id"),
                )
    answers = action.get("answers")
    one_by_one = isinstance(answers, list) and all(isinstance(answer, str) for answer in answers)
    counted = await adapter.respond_to_permission(
        session_id,
        request_id,
        action.get("decision"),
        message=action.get("message", ""),
        # Several questions at once, each with its answer. Only in chats of the computer does Claude take them so.
        **({"answers": answers} if one_by_one and adapter is ctx.observe_adapter else {}),
    )
    if counted is False:
        _say_it_was_over(adapter, session_id, action)


def _say_it_was_over(adapter, session_id: str, action: dict[str, Any]) -> None:
    adapter.emit_custom(
        session_id,
        "action_rejected",
        request_id=action.get("request_id"),
        reason="not_pending",
        client_action_id=action.get("client_action_id"),
    )


@dataclass
class OutgoingMessage:
    text: str
    files: tuple[IncomingFile, ...]
    client_action_id: Optional[str]
    # What a repeat of it is known by. None from a phone that does not name its messages.
    key: Optional[tuple[str, str]]

    def echo(self) -> dict[str, Any]:
        return message_echo(self.text, self.files, self.client_action_id)

    async def note_delivered(self, ctx) -> None:
        if self.key is not None:
            await ctx.delivered_sends.add(self.key)


async def accept_message(
    ctx, session_id: str, action: dict[str, Any]
) -> tuple[Optional[OutgoingMessage], dict[str, Any]]:
    """The user's text with the files the phone uploaded for it beforehand, or None and the data of the
    `action_rejected` to answer with. A message counts only once every listed file has arrived complete for this
    session; otherwise the answer names the ids the phone must upload again. One already delivered under the same
    `client_action_id` is answered `already_sent`."""
    client_action_id = action.get("client_action_id")
    key = (session_id, client_action_id) if isinstance(client_action_id, str) and client_action_id else None
    if key is not None and (not ctx.delivered_sends.claim(key) or await _agent_has_it(ctx, key, action.get("text"))):
        # The phone missed the echo and sent it again; it takes this answer as the echo.
        return None, {"reason": "already_sent", "client_action_id": client_action_id}
    message = None
    try:
        message, rejected = await _with_files(ctx, session_id, action, key)
        return message, rejected
    finally:
        if message is None and key is not None:
            ctx.delivered_sends.release(key)


async def _with_files(
    ctx, session_id: str, action: dict[str, Any], key: Optional[tuple[str, str]]
) -> tuple[Optional[OutgoingMessage], dict[str, Any]]:
    client_action_id = action.get("client_action_id")
    ids = action.get("attachments")
    resolved = []
    if ids:
        missing: list[Any] = []
        if not isinstance(ids, list) or not all(isinstance(i, str) for i in ids):
            missing = list(ids) if isinstance(ids, list) else []
        else:
            for transfer_id in dict.fromkeys(ids):
                found = await asyncio.to_thread(ctx.attachments.lookup_incoming, session_id, transfer_id)
                if found is None:
                    missing.append(transfer_id)
                else:
                    resolved.append(found)
        if missing or not resolved:
            return None, {
                "reason": "attachments_missing",
                "attachment_ids": missing,
                "client_action_id": client_action_id,
            }
    return OutgoingMessage(action.get("text", ""), tuple(resolved), client_action_id if key else None, key), {}


# A transcript has the time of the computer's clock at the moment the agent read the message, which is after it was given.
_CLOCK_SLACK_SECONDS = 2.0


async def _agent_has_it(ctx, key: tuple[str, str], text: Any) -> bool:
    """Whether an earlier run of this companion gave this message to the agent and the agent took it in. The two died
    together, and in the moment between those the message was nowhere: said to have arrived, it would be lost without a
    word. Claude's transcript tells. Codex keeps none that can be read for it, so there the note counts."""
    given_at = await ctx.delivered_sends.when_before(key)
    if given_at is None:
        return False
    session_id = key[0]
    if not isinstance(text, str) or not text or session_id in ctx.codex_adapter.discover_sessions():
        return True
    events = await asyncio.to_thread(history.read_recent_events, session_id, str(ctx.observe_adapter.projects_dir))
    since = datetime.fromtimestamp(given_at - _CLOCK_SLACK_SECONDS, timezone.utc)
    return any(
        event["type"] == "user_message" and text in str(event["data"].get("text", "")) and _is_since(event["timestamp"], since)
        for event in events or []
    )


def _is_since(stamp: str, moment: datetime) -> bool:
    try:
        at = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
    except ValueError:
        return False
    return (at if at.tzinfo else at.replace(tzinfo=timezone.utc)) >= moment


async def on_send_message(ctx, adapter, session_id: str, action: dict[str, Any]) -> None:
    message, rejected = await accept_message(ctx, session_id, action)
    if message is None:
        adapter.emit_custom(session_id, "action_rejected", **rejected)
        return
    more: dict[str, Any] = {"attachments": message.files} if message.files else {}
    if message.client_action_id is not None:
        more["client_action_id"] = message.client_action_id
    await _deliver(ctx, message, adapter.send_message(session_id, message.text, **more))


async def _deliver(ctx, message: OutgoingMessage, send: Awaitable[None]) -> None:
    """Runs the send, remembering the message as delivered. Recorded before the send, so a repeat arriving while it is
    under way is not delivered as well; forgotten again if the send fails."""
    await message.note_delivered(ctx)
    try:
        await send
    except BaseException:
        if message.key is not None:
            await ctx.delivered_sends.forget(message.key)
        raise


ACTIONS = {
    "start_session": on_start_session,
    "open_session": on_open_session,
    "compose_digest": lambda ctx, ws, a: handle_compose_digest(ctx, ws, a.get("session_summaries")),
    "get_sessions_activity": lambda ctx, ws, a: handle_sessions_activity(ctx, ws, a.get("session_ids")),
}

SESSION_ACTIONS = {
    "send_message": on_send_message,
    "interrupt": lambda ctx, adapter, sid, a: adapter.interrupt(sid),
    "compact": lambda ctx, adapter, sid, a: adapter.compact(sid),
    "end_session": on_end_session,
    "respond_to_permission": on_respond_to_permission,
    # Not an adapter capability: the offer state lives on the daemon's agent_limits, not on any one adapter.
    "resolve_agent_limit_offer": lambda ctx, adapter, sid, a: ctx.agent_limits.resolve_agent_limit_offer(
        adapter, sid, a
    ),
    "get_session_digest": lambda ctx, adapter, sid, a: handle_session_digest(ctx, adapter, sid),
    "set_session_auto_approve": on_set_session_auto_approve,
    "set_session_permission_mode": on_set_session_permission_mode,
    "set_session_model": on_set_session_model,
    "set_session_sandbox": on_set_session_sandbox,
    "stop_task": on_stop_task,
}
