"""Actions on a session's project files and git: status, diffs, browsing, branches, reading and saving files."""
from __future__ import annotations

import asyncio
import logging
from typing import Optional

from .. import git_status

logger = logging.getLogger(__name__)


async def handle_git_status(ctx, adapter, session_id: str) -> None:
    """Computes git status for the session's cwd off the
    event loop (subprocess calls block) and injects the result into
    the session's own event stream via `emit_custom` - it then rides
    the same forwarding path (_forward_events) as every other event."""
    cwd = adapter.get_cwd(session_id)
    if cwd is None:
        adapter.emit_custom(session_id, "git_status", is_git_repo=False)
        return
    status = await asyncio.to_thread(git_status.get_status, cwd)
    adapter.emit_custom(session_id, "git_status", **status.to_dict())


async def handle_git_diff(ctx, adapter, session_id: str, path: Optional[str]) -> None:
    if not path:
        logger.warning("git_diff action missing path for session %r", session_id)
        return
    cwd = adapter.get_cwd(session_id)
    if cwd is None:
        adapter.emit_custom(session_id, "git_diff", is_git_repo=False, path=path)
        return
    diff = await asyncio.to_thread(git_status.get_diff, cwd, path)
    adapter.emit_custom(session_id, "git_diff", path=path, **diff.to_dict())


async def handle_list_project_files(ctx, adapter, session_id: str, path: Optional[str]) -> None:
    """One folder of the session's project (`path` is relative to the session's folder, empty or missing for
    the top), sent as a `project_files` event on the session's own stream. A folder that cannot be listed
    still gets an event with `ok: false` and a reason, so the phone is never left waiting."""
    requested = path or ""
    cwd = adapter.get_cwd(session_id)
    if cwd is None:
        adapter.emit_custom(
            session_id, "project_files", ok=False, path=requested, reason="no_cwd", entries=[], truncated=False
        )
        return
    listing = await asyncio.to_thread(git_status.list_directory, cwd, requested)
    adapter.emit_custom(session_id, "project_files", **listing.to_dict())


async def handle_list_branches(ctx, adapter, session_id: str) -> None:
    """The session folder's local branches and the checked-out one, as a `branches` event."""
    cwd = adapter.get_cwd(session_id)
    if cwd is None:
        adapter.emit_custom(session_id, "branches", ok=False, reason="no_cwd", is_git_repo=False, branches=[])
        return
    listing = await asyncio.to_thread(git_status.list_branches, cwd)
    adapter.emit_custom(session_id, "branches", **listing.to_dict())


async def handle_switch_branch(ctx, adapter, session_id: str, name: Optional[str], create: bool) -> None:
    """Switch the session folder to another branch (or create one), as a `branch_switched` event with the
    outcome. Refused for a session running somewhere else (an observed one: switching under another client's
    feet is not ours to do) and when a switch is already running here. Whether the agent is mid-turn is not
    known to the computer, so the phone only offers this while the session is idle."""
    if not isinstance(name, str) or not name:
        adapter.emit_custom(
            session_id, "branch_switched", requested=name, ok=False, reason="invalid_name", branch=None, created=False, detail=None
        )
        return
    if adapter is ctx.observe_adapter:
        adapter.emit_custom(
            session_id, "branch_switched", requested=name, ok=False, reason="observed_session", branch=name, created=create, detail=None
        )
        return
    cwd = adapter.get_cwd(session_id)
    if cwd is None:
        adapter.emit_custom(
            session_id, "branch_switched", requested=name, ok=False, reason="no_cwd", branch=name, created=create, detail=None
        )
        return
    if ctx._branch_switch_lock.locked():
        adapter.emit_custom(
            session_id, "branch_switched", requested=name, ok=False, reason="repo_busy", branch=name, created=create, detail=None
        )
        return
    async with ctx._branch_switch_lock:
        result = await asyncio.to_thread(git_status.switch_branch, cwd, name, create)
    adapter.emit_custom(session_id, "branch_switched", requested=name, **result.to_dict())


async def handle_get_file_content(ctx, adapter, session_id: str, path: Optional[str]) -> None:
    """Unlike handle_git_diff above, a missing/invalid `path` always emits a specific rejection event rather
    than a silent log-and-drop: every rejection reaches the phone with a reason."""
    if not path:
        adapter.emit_custom(session_id, "file_content", path=path, ok=False, content=None, reason="missing_path")
        return
    cwd = adapter.get_cwd(session_id)
    if cwd is None:
        adapter.emit_custom(session_id, "file_content", path=path, ok=False, content=None, reason="no_cwd")
        return
    result = await asyncio.to_thread(git_status.get_file_content, cwd, path)
    adapter.emit_custom(session_id, "file_content", path=path, **result.to_dict())


async def handle_write_session_file(
    ctx,
    adapter,
    session_id: str,
    path: Optional[str],
    previous_content: Optional[str],
    new_content: Optional[str],
) -> None:
    """Same always-emit-a-rejection convention as handle_get_file_content above. `is None`,
    not falsy - an empty string is a legitimate previous/new content
    (an emptied file), not a missing field."""
    if not path or previous_content is None or new_content is None:
        adapter.emit_custom(session_id, "write_session_file", path=path, ok=False, reason="missing_input")
        return
    cwd = adapter.get_cwd(session_id)
    if cwd is None:
        adapter.emit_custom(session_id, "write_session_file", path=path, ok=False, reason="no_cwd")
        return
    # Serializes concurrent saves of the same (session_id, path) - see this lock's comment in the daemon's
    # __init__ - so the second of two near-simultaneous saves sees the
    # first one's already-written content in its own read-compare-write
    # check (and correctly reports "conflict") instead of both racing
    # past that check against the same stale content.
    lock = ctx._write_session_file_locks.setdefault((session_id, path), asyncio.Lock())
    async with lock:
        result = await asyncio.to_thread(
            git_status.write_session_file, cwd, path, previous_content, new_content
        )
    adapter.emit_custom(session_id, "write_session_file", path=path, **result.to_dict())


SESSION_ACTIONS = {
    "git_status": lambda ctx, adapter, sid, a: handle_git_status(ctx, adapter, sid),
    "git_diff": lambda ctx, adapter, sid, a: handle_git_diff(ctx, adapter, sid, a.get("path")),
    "list_project_files": lambda ctx, adapter, sid, a: handle_list_project_files(ctx, adapter, sid, a.get("path")),
    "list_branches": lambda ctx, adapter, sid, a: handle_list_branches(ctx, adapter, sid),
    "switch_branch": lambda ctx, adapter, sid, a: handle_switch_branch(
        ctx, adapter, sid, a.get("name"), a.get("create") is True
    ),
    "get_file_content": lambda ctx, adapter, sid, a: handle_get_file_content(ctx, adapter, sid, a.get("path")),
    "write_session_file": lambda ctx, adapter, sid, a: handle_write_session_file(
        ctx, adapter, sid, a.get("path"), a.get("previous_content"), a.get("new_content")
    ),
}
