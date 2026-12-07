"""The phone's actions, by area: each module maps action kinds to handlers, and the daemon merges the maps once.

Two shapes of handler:
  - `ACTIONS`: `handler(ctx, ws, action)` for actions about this computer (projects, settings, starting a session).
  - `SESSION_ACTIONS`: `handler(ctx, adapter, session_id, action)` for actions on one session; the daemon finds the
    session's adapter first.

`ctx` is the running `CompanionDaemon`. Handlers reach its shared state (config, adapters, locks, paths) through it
and never import the daemon module, so the daemon can import them.
"""
from __future__ import annotations

from typing import Any, Awaitable, Callable, Mapping

ActionHandler = Callable[[Any, Any, dict], Awaitable[None]]
SessionActionHandler = Callable[[Any, Any, str, dict], Awaitable[None]]


def merge_handlers(*mappings: Mapping[str, Callable]) -> dict[str, Callable]:
    """Merges the modules' maps, refusing a kind that two of them claim: the second would silently win."""
    merged: dict[str, Callable] = {}
    for mapping in mappings:
        for kind, handler in mapping.items():
            if kind in merged:
                raise ValueError(f"action kind {kind!r} is registered twice")
            merged[kind] = handler
    return merged
