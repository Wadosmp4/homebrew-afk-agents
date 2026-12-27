"""Actions on a session's project files and git: status, diffs, browsing, branches, reading and saving files."""
from __future__ import annotations

import asyncio
import functools
import logging
import os
import subprocess
from typing import Any, Callable, Optional

from .. import git_status

logger = logging.getLogger(__name__)


async def _ask(cwd: str, read: Callable[..., Any], *args: Any) -> tuple[Any, Optional[str]]:
    """`read(cwd, *args)` off the event loop (git and file calls block), as (its result, None), or (None, reason) when
    it could not be asked at all: `folder_missing` (a worktree that was cleaned up), `timed_out` (git took too long) or
    `failed`. The phone is told which, rather than left waiting for an answer that never comes."""

    def ask() -> tuple[Any, Optional[str]]:
        if not os.path.isdir(cwd):
            return None, "folder_missing"
        try:
            return read(cwd, *args), None
        except subprocess.TimeoutExpired:
            return None, "timed_out"
        except OSError:
            logger.warning("could not look at a session's folder", exc_info=True)
            return None, "failed"

    return await asyncio.to_thread(ask)


async def handle_git_status(ctx, adapter, session_id: str, limit: Any = None) -> None:
    """Computes git status for the session's cwd and injects the result into
    the session's own event stream via `emit_custom` - it then rides
    the same forwarding path (_forward_events) as every other event.

    `limit` is how many changes the phone wants to have listed. A thousand of them make a message of 150 KB, which takes
    longer to travel than git takes to find them, for a screen that shows a dozen."""
    listed = limit if type(limit) is int and limit > 0 else None
    cwd = adapter.get_cwd(session_id)
    if cwd is None:
        adapter.emit_custom(session_id, "git_status", is_git_repo=False)
        return
    status, reason = await _ask(cwd, git_status.get_status, listed)
    if reason is not None:
        # `is_git_repo` stays unknown: a phone that does not read `reason` would call a false one "not a repository".
        adapter.emit_custom(session_id, "git_status", ok=False, is_git_repo=None, reason=reason)
        return
    adapter.emit_custom(session_id, "git_status", **status.to_dict())


async def handle_git_diff(ctx, adapter, session_id: str, path: Optional[str]) -> None:
    if not path:
        logger.warning("git_diff action missing path for session %r", session_id)
        return
    cwd = adapter.get_cwd(session_id)
    if cwd is None:
        adapter.emit_custom(session_id, "git_diff", is_git_repo=False, path=path)
        return
    diff, reason = await _ask(cwd, git_status.get_diff, path)
    if reason is not None:
        diff = git_status.GitDiff(is_git_repo=True, reason=reason)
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
    listing, reason = await _ask(cwd, git_status.list_directory, requested)
    if reason is not None:
        listing = git_status.DirectoryListing(ok=False, path=requested, reason=reason)
    adapter.emit_custom(session_id, "project_files", **listing.to_dict())


async def handle_list_branches(ctx, adapter, session_id: str) -> None:
    """The session folder's local branches and the checked-out one, as a `branches` event."""
    cwd = adapter.get_cwd(session_id)
    if cwd is None:
        adapter.emit_custom(session_id, "branches", ok=False, reason="no_cwd", is_git_repo=False, branches=[])
        return
    listing, reason = await _ask(cwd, git_status.list_branches)
    if reason is not None:
        listing = git_status.BranchList(ok=False, reason=reason)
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
        result, reason = await _ask(cwd, git_status.switch_branch, name, create)
    if reason is not None:
        result = git_status.SwitchResult(ok=False, branch=name, created=create, reason=reason)
    adapter.emit_custom(session_id, "branch_switched", requested=name, **result.to_dict())


def _answering(action_id: Any) -> dict[str, str]:
    """Names the request an answer is for. Every phone on the session gets every answer, and a phone that asked twice
    cannot tell a first request that was lost on the way from one whose answer is still to come."""
    return {"client_action_id": action_id} if isinstance(action_id, str) and action_id else {}


async def handle_get_file_content(
    ctx, adapter, session_id: str, path: Optional[str], action_id: Any = None
) -> None:
    """Unlike handle_git_diff above, a missing/invalid `path` always emits a specific rejection event rather
    than a silent log-and-drop: every rejection reaches the phone with a reason."""
    answer = functools.partial(
        adapter.emit_custom, session_id, "file_content", path=path, **_answering(action_id)
    )
    if not path:
        answer(ok=False, content=None, reason="missing_path")
        return
    cwd = adapter.get_cwd(session_id)
    if cwd is None:
        answer(ok=False, content=None, reason="no_cwd")
        return
    result, reason = await _ask(cwd, git_status.get_file_content, path)
    if reason is not None:
        result = git_status.FileContentResult(ok=False, reason=reason)
    answer(**result.to_dict())


async def handle_write_session_file(
    ctx,
    adapter,
    session_id: str,
    path: Optional[str],
    previous_content: Optional[str],
    new_content: Optional[str],
    action_id: Any = None,
) -> None:
    """Same always-emit-a-rejection convention as handle_get_file_content above. `is None`,
    not falsy - an empty string is a legitimate previous/new content
    (an emptied file), not a missing field."""
    answer = functools.partial(
        adapter.emit_custom, session_id, "write_session_file", path=path, **_answering(action_id)
    )
    if not path or previous_content is None or new_content is None:
        answer(ok=False, reason="missing_input")
        return
    cwd = adapter.get_cwd(session_id)
    if cwd is None:
        answer(ok=False, reason="no_cwd")
        return
    # Serializes concurrent saves of the same (session_id, path) - see this lock's comment in the daemon's
    # __init__ - so the second of two near-simultaneous saves sees the
    # first one's already-written content in its own read-compare-write
    # check (and correctly reports "conflict") instead of both racing
    # past that check against the same stale content.
    lock = ctx._write_session_file_locks.setdefault((session_id, path), asyncio.Lock())
    async with lock:
        result, reason = await _ask(cwd, git_status.write_session_file, path, previous_content, new_content)
    if reason is not None:
        result = git_status.WriteFileResult(ok=False, reason=reason)
    answer(**result.to_dict())


SESSION_ACTIONS = {
    "git_status": lambda ctx, adapter, sid, a: handle_git_status(ctx, adapter, sid, a.get("limit")),
    "git_diff": lambda ctx, adapter, sid, a: handle_git_diff(ctx, adapter, sid, a.get("path")),
    "list_project_files": lambda ctx, adapter, sid, a: handle_list_project_files(ctx, adapter, sid, a.get("path")),
    "list_branches": lambda ctx, adapter, sid, a: handle_list_branches(ctx, adapter, sid),
    "switch_branch": lambda ctx, adapter, sid, a: handle_switch_branch(
        ctx, adapter, sid, a.get("name"), a.get("create") is True
    ),
    "get_file_content": lambda ctx, adapter, sid, a: handle_get_file_content(
        ctx, adapter, sid, a.get("path"), a.get("client_action_id")
    ),
    "write_session_file": lambda ctx, adapter, sid, a: handle_write_session_file(
        ctx, adapter, sid, a.get("path"), a.get("previous_content"), a.get("new_content"), a.get("client_action_id")
    ),
}
