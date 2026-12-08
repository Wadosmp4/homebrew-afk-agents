"""Actions that list this computer's projects, its active sessions, and past sessions' history."""
from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import asdict
from datetime import datetime, timezone
from typing import Optional

import websockets

from .. import folder_search, history, projects
from .common import _redact_secrets

logger = logging.getLogger(__name__)


async def handle_list_projects(ctx, ws: "websockets.WebSocketClientProtocol") -> None:
    """Sessions-screen picker (no session_id, unlike git_status/
    git_diff): sent as a synthetic event on a fixed sentinel
    session_id rather than through an adapter's `emit_custom`, since
    that requires an already-connected session and this isn't scoped
    to one. `event_id` is always 0 - the relay's replay cache keys on
    (session_id, event_id) and just overwrites, which is exactly what
    we want for a point-in-time snapshot with no history to replay."""
    result = await asyncio.to_thread(projects.list_projects, None, ctx.recents_path)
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
    """SessionListScreen.tsx has no other way to learn what's already
    running - it normally only ever finds out about a session by
    witnessing its session_started event live, which a fresh screen
    instance (e.g. navigated back to after unmounting - React
    Navigation only keeps a *covered* screen alive, not one you've
    actually navigated back past) never gets to see. This snapshot
    fills that gap on mount, the same way handle_list_projects fills
    it for the project picker."""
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
    """Past-session browsing (R: "see previous history of the
    project"), read-only - see companion/history.py. Sentinel
    session_id embeds the requested cwd so a phone browsing two
    different projects' histories in quick succession gets two
    distinguishable cached responses rather than one clobbering the
    other (unlike handle_list_projects, which has only ever needed
    one global snapshot)."""
    if not cwd:
        logger.warning("list_project_sessions action missing cwd")
        return
    result = await asyncio.to_thread(history.list_project_sessions, cwd)
    event = {
        "session_id": f"_history_list:{cwd}",
        "event_id": 0,
        "transient": True,
        "type": "session_history_list",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "data": {"cwd": cwd, "sessions": [asdict(s) for s in result]},
    }
    await ws.send(json.dumps({"token": ctx.config.device_token, "type": "event", "event": event}))


async def handle_read_session_history(
    ctx, ws: "websockets.WebSocketClientProtocol", session_id: Optional[str]
) -> None:
    if not session_id:
        logger.warning("read_session_history action missing session_id")
        return
    events = await asyncio.to_thread(history.read_session_history, session_id)
    # Sent straight over the websocket, not through the daemon's _send_event, so it needs its own redaction.
    redacted_events = _redact_secrets(events if events is not None else [], ctx._secret_values())
    event = {
        "session_id": f"_history:{session_id}",
        "event_id": 0,
        "transient": True,
        "type": "session_history",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "data": {"session_id": session_id, "events": redacted_events},
    }
    await ws.send(json.dumps({"token": ctx.config.device_token, "type": "event", "event": event}))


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
    "read_session_history": lambda ctx, ws, a: handle_read_session_history(ctx, ws, a.get("session_id")),
}
