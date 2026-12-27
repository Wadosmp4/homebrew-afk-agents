"""Actions that list this computer's projects, its active sessions, and past sessions' history."""
from __future__ import annotations

import asyncio
import json
import logging
import os
from dataclasses import asdict
from datetime import datetime, timezone
from typing import Any, Optional

import websockets

from .. import folder_search, history, projects
from ..attachments import is_valid_id
from .common import _redact_secrets

logger = logging.getLogger(__name__)


async def handle_list_projects(ctx, ws: "websockets.WebSocketClientProtocol") -> None:
    """The project picker's list. It is about no session, so it goes out on a sentinel session id rather than through an
    adapter, which would need a connected one."""

    def listed() -> list[dict[str, Any]]:
        found = projects.list_projects(None, ctx.recents_path)
        chosen: dict[str, dict[str, str]] = {}
        for (path, agent), account_id in ctx.accounts.store.choices().items():
            chosen.setdefault(path, {})[agent] = account_id
        for project in found if chosen else ():
            # The account last chosen for it, by agent. Without one a phone takes the usual account.
            its = chosen.get(os.path.realpath(project["path"]))
            if its:
                project["accounts"] = its
        return found

    # All of it in a thread: a project can be on a disk that no longer answers.
    result = await asyncio.to_thread(listed)
    event = {
        "session_id": "_projects",
        "event_id": 0,
        "transient": True,
        "type": "project_list",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "data": {"projects": result},
    }
    await ws.send(json.dumps({"token": ctx.config.device_token, "type": "event", "event": event}))


async def handle_list_active_sessions(ctx, ws: "websockets.WebSocketClientProtocol") -> None:
    """What is running now. A phone learns of a session from its session_started, which a screen that has only just
    opened never saw."""
    sessions = await ctx._gather_active_sessions()
    event = {
        "session_id": "_active_sessions",
        "event_id": 0,
        "transient": True,
        "type": "active_sessions",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "data": {"sessions": sessions},
    }
    await ws.send(json.dumps({"token": ctx.config.device_token, "type": "event", "event": event}))


async def handle_list_project_sessions(
    ctx, ws: "websockets.WebSocketClientProtocol", cwd: Optional[str]
) -> None:
    """Past sessions of one project, read-only (companion/history.py). The folder is part of the sentinel session id, so
    the answers about two projects cannot be taken for one another.

    On the free plan, sessions last active before its history window are left out (hidden, not deleted: they list
    again on Pro). `withheld` says whether any were, so the phone can say older history is hidden only when it is;
    `history_days` is the window, or None when nothing is withheld."""
    if not cwd:
        logger.warning("list_project_sessions action missing cwd")
        return
    result = await asyncio.to_thread(history.list_project_sessions, cwd)
    cutoff = ctx.plan_state.history_cutoff()
    shown = result if cutoff is None else [s for s in result if not _before(s.last_modified_at, cutoff)]
    accounts = await ctx.accounts.of_past_sessions([s.session_id for s in shown])
    event = {
        "session_id": f"_history_list:{cwd}",
        "event_id": 0,
        "transient": True,
        "type": "session_history_list",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "data": {
            "cwd": cwd,
            "sessions": [
                {**asdict(s), **({"account_id": accounts[s.session_id]} if s.session_id in accounts else {})}
                for s in shown
            ],
            "withheld": len(shown) < len(result),
            "history_days": ctx.plan_state.history_days(),
        },
    }
    await ws.send(json.dumps({"token": ctx.config.device_token, "type": "event", "event": event}))


# The most a phone may ask for in one reply; a first page is a few hundred events, the rest is asked for later.
_MAX_HISTORY_PAGE = 2000


def _page_limit(value) -> Optional[int]:
    """The `limit` a phone asked for, or None for the whole history. Anything but a whole number from 1 up is ignored."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        return None
    return min(value, _MAX_HISTORY_PAGE)


def _page_skip(value) -> int:
    """How many of the newest events the phone already has and wants left out; anything but a whole number from 0 up is 0."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return 0
    return value


async def handle_read_session_history(
    ctx,
    ws: "websockets.WebSocketClientProtocol",
    session_id: Optional[str],
    requester: Optional[str] = None,
    limit: Optional[int] = None,
    skip: Optional[int] = None,
) -> None:
    """One past session's events. On the free plan a session last active before its history window is refused
    with `withheld: true` and no events, which the phone shows as hidden older history; one still running on this
    computer is never refused, since its dashboard reads its history too."""
    if not session_id:
        logger.warning("read_session_history action missing session_id")
        return
    if not is_valid_id(session_id):
        # Still answered, with nothing in it, so the phone is not left waiting.
        logger.warning("read_session_history action with a malformed session_id")
        await _send_history(ctx, ws, str(session_id)[:64], [], withheld=False, requester=requester)
        return
    if await _withheld(ctx, session_id):
        await _send_history(ctx, ws, session_id, [], withheld=True, requester=requester)
        return
    # One page: `limit` events, after leaving out the `skip` newest ones the phone already has, so a long transcript
    # arrives as several small sealed frames and never as one large one that holds up the phone's scrolling. The
    # reply says whether older events remain, and echoes `skip` so a phone can tell this computer pages that way.
    page = _page_limit(limit)
    skipped = _page_skip(skip)
    # A chat that was handed over and not gone on with yet shows the conversation it was given.
    given = await asyncio.to_thread(ctx.handovers.copy_of, session_id)
    folder = {"projects_dir": str(given.parent.parent)} if given is not None else {}
    if page is not None:
        events, partial = await asyncio.to_thread(
            history.read_history_page, session_id, limit=page, skip=skipped, **folder
        )
    else:
        events, partial = await asyncio.to_thread(history.read_session_history, session_id, **folder), False
        events = events[: max(0, len(events) - skipped)] if events else events
    events = events if events is not None else []
    # Sent straight over the websocket, not through the daemon's _send_event, so it needs its own redaction.
    redacted_events = _redact_secrets(events, ctx._secret_values())
    await _send_history(
        ctx, ws, session_id, redacted_events, withheld=False, requester=requester, partial=partial, skipped=skipped
    )


async def _send_history(
    ctx,
    ws,
    session_id: str,
    events: list,
    *,
    withheld: bool,
    requester: Optional[str] = None,
    partial: bool = False,
    skipped: Optional[int] = None,
) -> None:
    data: dict = {"session_id": session_id, "events": events, "withheld": withheld}
    if partial:
        data["truncated"] = True
    if skipped is not None:
        data["skip"] = skipped
    if withheld:
        data["history_days"] = ctx.plan_state.history_days()
    event = {
        "session_id": f"_history:{session_id}",
        "event_id": 0,
        "transient": True,
        # Only the phone that asked needs it (the relay drops this field before delivering).
        **({"target_device_id": requester} if requester else {}),
        "type": "session_history",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "data": data,
    }
    await ws.send(json.dumps({"token": ctx.config.device_token, "type": "event", "event": event}))


async def _withheld(ctx, session_id: str, projects_dir: Optional[str] = None) -> bool:
    cutoff = ctx.plan_state.history_cutoff()
    if cutoff is None or ctx._adapter_for(session_id) is not None:
        return False
    last_activity = await asyncio.to_thread(history.last_activity_at, session_id, projects_dir)
    return last_activity is not None and last_activity < cutoff


def _before(timestamp: str, cutoff: datetime) -> bool:
    try:
        moment = datetime.fromisoformat(timestamp)
    except ValueError:
        return False
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment < cutoff


# A query longer than any folder name is a mistake or a paste; there is nothing to gain from searching for it.
MAX_FOLDER_QUERY_LENGTH = 200


async def handle_find_folders(ctx, ws: "websockets.WebSocketClientProtocol", query, request_id) -> None:
    """The new-session sheet's "Another folder" search: folders whose name matches what was typed, so the phone needn't
    know a full path. The request id comes back so the phone can drop an answer to an older query."""
    query = query if isinstance(query, str) else ""
    result = await asyncio.to_thread(folder_search.find_folders, query[:MAX_FOLDER_QUERY_LENGTH])
    event = {
        "session_id": "_folders",
        "event_id": 0,
        "transient": True,
        "type": "folder_search",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "data": {"query": query, "request_id": request_id if isinstance(request_id, str) else None, **result},
    }
    await ws.send(json.dumps({"token": ctx.config.device_token, "type": "event", "event": event}))


ACTIONS = {
    "list_projects": lambda ctx, ws, a: handle_list_projects(ctx, ws),
    "find_folders": lambda ctx, ws, a: handle_find_folders(ctx, ws, a.get("query"), a.get("request_id")),
    "list_active_sessions": lambda ctx, ws, a: handle_list_active_sessions(ctx, ws),
    "list_project_sessions": lambda ctx, ws, a: handle_list_project_sessions(ctx, ws, a.get("cwd")),
    "read_session_history": lambda ctx, ws, a: handle_read_session_history(
        ctx, ws, a.get("session_id"), a.get("requester_device_id"), a.get("limit"), a.get("skip")
    ),
}
