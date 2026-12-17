"""Actions on a session's lifecycle and turn: starting, opening, ending, per-session settings, digests."""
from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime, timezone
from typing import Any, Awaitable, Optional

import websockets

from .. import digest, history, permission_rules, session_registry

logger = logging.getLogger(__name__)

# More than a day's starts from any phone: a repeat only matters within the relay's daily allowance window.
STARTED_REQUESTS_KEPT = 512


async def on_start_session(ctx, ws: "websockets.WebSocketClientProtocol", action: dict[str, Any]) -> None:
    # "claude_code" is the default so a caller that sends no `agent` behaves as it always did. An unknown
    # agent is rejected outright (logged, nothing created): there is no start-specific reply event, so
    # declining to create a session is the reply.
    agent = action.get("agent") or "claude_code"
    if agent not in ctx._session_starters:
        logger.warning(
            "rejected start_session agent %r: must be one of %r", agent, sorted(ctx._session_starters)
        )
        return
    request_id = action.get("client_request_id")
    if isinstance(request_id, str) and request_id:
        if request_id in ctx._started_requests:
            # The first start's session_started is stored by the relay and replayed, so the phone still learns of it.
            logger.info("start_session repeated for a request already started; starting nothing")
            return
        ctx._started_requests[request_id] = None
        while len(ctx._started_requests) > STARTED_REQUESTS_KEPT:
            ctx._started_requests.popitem(last=False)
    else:
        request_id = None
    try:
        await ctx._start_session_for_agent(
            ws,
            agent,
            cwd=action.get("cwd"),
            model=action.get("model"),
            permission_mode=action.get("permission_mode"),
            sandbox=action.get("sandbox"),
            # Echoed back on session_started so the requesting phone recognises its own new session without
            # comparing cwd strings (realpath resolves through symlinks, which broke that matching).
            client_request_id=action.get("client_request_id"),
        )
    except Exception:
        # A start that failed may be tried again under the same id.
        if request_id is not None:
            ctx._started_requests.pop(request_id, None)
        logger.exception("start_session failed for action %r", action)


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
    if adapter is ctx.sdk_adapter:
        async with ctx._session_registry_lock:
            await asyncio.to_thread(session_registry.mark_session_ended, session_id, ctx.session_registry_path)
    await adapter.disconnect(session_id)


async def on_set_session_auto_approve(ctx, adapter: Any, session_id: str, action: dict[str, Any]) -> None:
    # Only the observed-session adapter still has its own auto-approve; sessions this companion starts use
    # permission mode and model instead. Guarded explicitly rather than relying on adapters sharing a name.
    if adapter is ctx.observe_adapter:
        adapter.set_session_auto_approve(session_id, action.get("auto_approve"))


async def on_set_session_permission_mode(ctx, adapter: Any, session_id: str, action: dict[str, Any]) -> None:
    # Live, no-reconnect change, Claude sessions only (an observed session has no client of ours to send a
    # control request to). Persisted only when the adapter reports success, so a later restart-resume picks
    # up the live change; persisting is not what applies it.
    if adapter is ctx.sdk_adapter:
        mode = action.get("permission_mode")
        if await adapter.set_session_permission_mode(session_id, mode):
            await ctx._persist_sdk_session_registry(session_id, permission_mode=mode)


async def on_set_session_model(ctx, adapter: Any, session_id: str, action: dict[str, Any]) -> None:
    # Same shape as the permission mode above. A Codex session takes the same action: its setter is local
    # state only (synchronous), and Codex sessions have no registry row to persist to.
    if adapter is ctx.sdk_adapter:
        model = action.get("model")
        if await adapter.set_session_model(session_id, model):
            await ctx._persist_sdk_session_registry(session_id, model=model)
    elif adapter is ctx.codex_adapter:
        ctx.codex_adapter.set_session_model(session_id, action.get("model"))


async def on_set_session_sandbox(ctx, adapter: Any, session_id: str, action: dict[str, Any]) -> None:
    # Codex only (Claude has no sandbox concept); a no-op for any other adapter.
    if adapter is ctx.codex_adapter:
        ctx.codex_adapter.set_session_sandbox(session_id, action.get("sandbox"))


async def on_stop_task(ctx, adapter: Any, session_id: str, action: dict[str, Any]) -> None:
    # Stops a background subagent the session started with the "Task" tool. Claude sessions only (the other
    # adapters have no client of ours to send the control request to). Nothing to persist.
    if adapter is ctx.sdk_adapter:
        await adapter.stop_task(session_id, action.get("task_id"))


async def handle_session_digest(ctx, adapter, session_id: str, brief: bool = False) -> None:
    """On-demand "Catch me up": the same off-loop I/O + emit_custom shape as the git actions. No cwd means no
    transcript to read; a missing transcript or a
    fail-closed digest.generate_digest (no ANTHROPIC_API_KEY, timeout,
    any other failure) both report available=False - never an
    exception out of the dispatch.

    `brief` asks for the session's recent activity as notes, with no model call: the cross-session overview
    collects these and makes one call for all of them. The reply is marked so an open session's own catch-up
    does not take the notes for its summary."""
    mark = {"brief": True} if brief else {}
    cwd = adapter.get_cwd(session_id)
    if cwd is None:
        adapter.emit_custom(session_id, "session_digest", available=False, text=None, **mark)
        return
    events = await asyncio.to_thread(history.read_session_history, session_id, str(ctx.observe_adapter.projects_dir))
    if not events:
        adapter.emit_custom(session_id, "session_digest", available=False, text=None, **mark)
        return
    if brief:
        notes = digest.recent_activity(events)
        adapter.emit_custom(session_id, "session_digest", available=notes is not None, text=notes, **mark)
        return
    # The direct-API path only when the user turned it on (CompanionConfig.digest_use_api).
    api_client = digest.get_api_client() if ctx.config.digest_use_api else None
    # The one-shot CLI subprocess needs the same personal-account override a real session gets from
    # _effective_cli_env().
    text = await digest.generate_digest(events, api_client=api_client, env=ctx._effective_cli_env())
    adapter.emit_custom(session_id, "session_digest", available=text is not None, text=text)


async def handle_compose_digest(
    ctx, ws: "websockets.WebSocketClientProtocol", session_summaries: Optional[list]
) -> None:
    """The phone has already
    collected one per-session digest per active session across every
    online paired Mac (its own compose-then-collect orchestration,
    reusing AFK Digest's get_session_digest action per session) and
    sends the collected texts here for one final merge call. Not
    scoped to a single session_id, so this responds the same way
    handle_get_account_settings does - a raw event on a sentinel
    session_id, matching the existing "_account_settings"/
    "_observe_settings" convention - rather than through an adapter's
    emit_custom, which requires an already-connected real session."""
    summaries = session_summaries or []
    api_client = digest.get_api_client() if ctx.config.digest_use_api else None
    text = await digest.compose_cross_session_digest(summaries, api_client=api_client, env=ctx._effective_cli_env())
    event = {
        "session_id": "_cross_session_digest",
        "event_id": 0,
        "transient": True,
        "type": "cross_session_digest",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "data": {"available": text is not None, "text": text},
    }
    await ws.send(json.dumps({"token": ctx.config.device_token, "type": "event", "event": event}))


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
            adapter.emit_custom(
                session_id,
                "action_rejected",
                request_id=request_id,
                reason="not_pending",
                client_action_id=action.get("client_action_id"),
            )
            return
        if action.get("decision") == "allow" and action.get("remember") == "project":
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
    await adapter.respond_to_permission(
        session_id, request_id, action.get("decision"), message=action.get("message", "")
    )


async def on_send_message(ctx, adapter, session_id: str, action: dict[str, Any]) -> None:
    """Sends the user's text, with the files the phone uploaded for it beforehand. The message reaches the agent
    only once every listed file has arrived complete for this session; otherwise the phone gets an
    `action_rejected` naming the ids it must upload again, and the agent sees nothing. A message already
    delivered under the same `client_action_id` is answered `already_sent` instead of delivered again."""
    text = action.get("text", "")
    ids = action.get("attachments")
    client_action_id = action.get("client_action_id")
    key = (session_id, client_action_id) if isinstance(client_action_id, str) and client_action_id else None
    if key is not None and key in ctx.delivered_sends:
        # The phone missed the echo and sent it again; it takes this answer as the echo.
        adapter.emit_custom(session_id, "action_rejected", reason="already_sent", client_action_id=client_action_id)
        return
    if not ids:
        # Text-only messages keep the two-argument call, so an adapter without attachment support still works.
        await _deliver(ctx, key, adapter.send_message(session_id, text))
        return
    resolved = []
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
        adapter.emit_custom(
            session_id,
            "action_rejected",
            reason="attachments_missing",
            attachment_ids=missing,
            client_action_id=client_action_id,
        )
        return
    await _deliver(ctx, key, adapter.send_message(session_id, text, attachments=tuple(resolved)))


async def _deliver(ctx, key: Optional[tuple[str, str]], send: Awaitable[None]) -> None:
    """Runs the send, remembering `key` as delivered. Recorded before the send, so a repeat arriving while it is
    under way is not delivered as well; forgotten again if the send fails."""
    if key is not None:
        ctx.delivered_sends[key] = None
        while len(ctx.delivered_sends) > DELIVERED_SENDS_KEPT:
            ctx.delivered_sends.popitem(last=False)
    try:
        await send
    except BaseException:
        if key is not None:
            ctx.delivered_sends.pop(key, None)
        raise


# Far more than any phone has unconfirmed at once; only the newest are kept.
DELIVERED_SENDS_KEPT = 1000


ACTIONS = {
    "start_session": on_start_session,
    "open_session": on_open_session,
    "compose_digest": lambda ctx, ws, a: handle_compose_digest(ctx, ws, a.get("session_summaries")),
}

SESSION_ACTIONS = {
    "send_message": on_send_message,
    "interrupt": lambda ctx, adapter, sid, a: adapter.interrupt(sid),
    "compact": lambda ctx, adapter, sid, a: adapter.compact(sid),
    "end_session": on_end_session,
    "respond_to_permission": on_respond_to_permission,
    # Not an adapter capability: the offer state lives on the daemon's agent_limits, not on any one adapter.
    "resolve_agent_limit_offer": lambda ctx, adapter, sid, a: ctx.agent_limits.resolve_agent_limit_offer(
        adapter, sid, a.get("rate_limit_type"), a.get("decision")
    ),
    "get_session_digest": lambda ctx, adapter, sid, a: handle_session_digest(ctx, adapter, sid, a.get("brief") is True),
    "set_session_auto_approve": on_set_session_auto_approve,
    "set_session_permission_mode": on_set_session_permission_mode,
    "set_session_model": on_set_session_model,
    "set_session_sandbox": on_set_session_sandbox,
    "stop_task": on_stop_task,
}
