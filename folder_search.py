"""Finds folders on this computer by name, so a new session can start in one without typing its full path."""
from __future__ import annotations

import os
import time
from collections import deque
from dataclasses import dataclass
from typing import Optional

# Folders never worth searching: dependencies, build output, caches and the system's own. Hidden folders are skipped
# too (see _searchable).
SKIPPED_NAMES = frozenset(
    {
        "node_modules",
        "Library",
        "Applications",
        "__pycache__",
        "venv",
        "site-packages",
        "build",
        "dist",
        "target",
        "Pods",
        "DerivedData",
        "vendor",
    }
)

MAX_RESULTS = 20
MAX_DEPTH = 6
# A phone is waiting on the answer: an unbounded walk of a large home folder could take minutes.
TIME_BUDGET_SECONDS = 2.0
MAX_FOLDERS_VISITED = 50_000


@dataclass(frozen=True)
class _Match:
    path: str
    name: str
    git: bool
    rank: tuple


def _tokens(query: str) -> list[str]:
    return [t for t in query.lower().replace("/", " ").split() if t]


def _searchable(name: str) -> bool:
    return not name.startswith(".") and name not in SKIPPED_NAMES


def _rank(name: str, tokens: list[str], depth: int, git: bool) -> Optional[tuple]:
    """None when the folder doesn't match; otherwise a sort key, best first. Every word must be in the folder's own
    name, so a short word doesn't list every folder under a parent whose name happens to contain it."""
    lowered = name.lower()
    if not all(t in lowered for t in tokens):
        return None
    joined = " ".join(tokens)
    if lowered == joined:
        closeness = 0
    elif lowered.startswith(tokens[0]):
        closeness = 1
    else:
        closeness = 2
    return (closeness, 0 if git else 1, depth, len(name), lowered)


def find_folders(
    query: str,
    root: Optional[str] = None,
    *,
    max_results: int = MAX_RESULTS,
    max_depth: int = MAX_DEPTH,
    time_budget: float = TIME_BUDGET_SECONDS,
    max_visited: int = MAX_FOLDERS_VISITED,
    clock=time.monotonic,
) -> dict:
    """Folders under `root` (the home folder by default) whose name contains every word of `query`, best match
    first. `truncated` says the search stopped at its time or size limit, so a folder deeper down may be missing."""
    tokens = _tokens(query)
    if not tokens:
        return {"folders": [], "truncated": False}
    root = os.path.realpath(os.path.expanduser(root or "~"))
    deadline = clock() + time_budget
    matches: list[_Match] = []
    queue: deque[tuple[str, int]] = deque([(root, 0)])
    visited = 0
    truncated = False
    while queue:
        if visited >= max_visited or clock() > deadline:
            truncated = True
            break
        folder, depth = queue.popleft()
        visited += 1
        try:
            with os.scandir(folder) as entries:
                children = [e for e in entries if _searchable(e.name) and e.is_dir(follow_symlinks=False)]
        except OSError:
            # No permission, or the folder vanished mid-walk: skip it rather than fail the search.
            continue
        for child in children:
            child_depth = depth + 1
            git = os.path.exists(os.path.join(child.path, ".git"))
            rank = _rank(child.name, tokens, child_depth, git)
            if rank is not None:
                matches.append(_Match(path=child.path, name=child.name, git=git, rank=rank))
            if child_depth < max_depth:
                queue.append((child.path, child_depth))
    matches.sort(key=lambda m: m.rank)
    return {
        "folders": [{"path": m.path, "name": m.name, "git": m.git} for m in matches[:max_results]],
        "truncated": truncated,
    }
