"""What the phone was last told about each session this companion runs: whether a turn is under way and which requests
wait for an answer.

The agent processes die with the companion (an update, a crash, a reboot) and nothing they leave behind says so: on the
phone the session would stay at work, and its approval waiting, for good. So this is written down as the events go out,
and the next start closes what it finds open.

One small table beside the session registry, in the same file. It is written only when something changes, which is a few
times per turn.
"""
from __future__ import annotations

import contextlib
import json
import os
from dataclasses import dataclass, field
from typing import Any, Optional

from . import private_files
from .session_registry import DEFAULT_SESSION_REGISTRY_PATH

_TABLE = (
    "CREATE TABLE IF NOT EXISTS open_turns "
    "(session_id TEXT PRIMARY KEY, agent TEXT NOT NULL, turn_open INTEGER NOT NULL, requests TEXT NOT NULL)"
)
_WORK = frozenset({"user_message", "assistant_message", "thought", "tool_call", "tool_result"})
_TURN_OVER = frozenset({"waiting_for_input", "error"})
_TRACKED = _WORK | _TURN_OVER | {"session_started", "permission_request", "permission_resolved", "task_update"}


@dataclass
class OpenTurn:
    session_id: str
    agent: str
    turn_open: bool = False
    # In the order they were asked.
    requests: list[str] = field(default_factory=list)


class OpenTurns:
    def __init__(self, path: Optional[str] = None) -> None:
        self.path = path if path is not None else DEFAULT_SESSION_REGISTRY_PATH
        self._sessions: dict[str, OpenTurn] = {}
        # Changed since they were last written. Kept until a write succeeds, so one that was cut short is made up for.
        self._unsaved: set[str] = set()

    def note(self, session_id: str, agent: str, event_type: str, data: dict[str, Any]) -> bool:
        """Takes in an event that was sent. True when `save` has something to write."""
        if self._apply(session_id, agent, event_type, data):
            self._unsaved.add(session_id)
        return session_id in self._unsaved

    def _apply(self, session_id: str, agent: str, event_type: str, data: dict[str, Any]) -> bool:
        turn = self._sessions.get(session_id)
        if event_type == "session_ended":
            return self._sessions.pop(session_id, None) is not None
        if event_type not in _TRACKED:
            return False
        if turn is None:
            turn = self._sessions[session_id] = OpenTurn(session_id, agent)
            before = None
        else:
            before = (turn.turn_open, list(turn.requests))
        request_id = data.get("request_id")
        if event_type in _WORK or (event_type == "task_update" and data.get("phase") == "turn_started"):
            turn.turn_open = True
        elif event_type in _TURN_OVER:
            turn.turn_open = False
        elif event_type == "permission_request" and isinstance(request_id, str):
            turn.turn_open = True
            if data.get("auto_approved") is not True and request_id not in turn.requests:
                turn.requests.append(request_id)
        elif event_type == "permission_resolved" and request_id in turn.requests:
            turn.requests.remove(request_id)
        return before != (turn.turn_open, turn.requests)

    def is_open(self, session_id: str) -> bool:
        """Whether this session is at work or waits for an answer, by what this run has sent."""
        turn = self._sessions.get(session_id)
        return turn is not None and (turn.turn_open or bool(turn.requests))

    def save(self, session_id: str) -> None:
        turn = self._sessions.get(session_id)
        with self._db() as conn:
            if turn is None:
                conn.execute("DELETE FROM open_turns WHERE session_id = ?", (session_id,))
            else:
                conn.execute(
                    "INSERT INTO open_turns VALUES (?, ?, ?, ?) ON CONFLICT(session_id) DO UPDATE SET "
                    "agent = excluded.agent, turn_open = excluded.turn_open, requests = excluded.requests",
                    (turn.session_id, turn.agent, int(turn.turn_open), json.dumps(turn.requests)),
                )
        self._unsaved.discard(session_id)

    def left_by_last_run(self) -> list[OpenTurn]:
        """Every session an earlier run of the companion had and did not see end. Read before this run saves any."""
        if not os.path.exists(self.path):
            return []
        with self._db() as conn:
            rows = conn.execute("SELECT session_id, agent, turn_open, requests FROM open_turns").fetchall()
        return [OpenTurn(sid, agent, bool(turn_open), json.loads(requests)) for sid, agent, turn_open, requests in rows]

    def forget(self, session_id: str) -> None:
        """An earlier run's session was dealt with. One that this run has taken up again keeps its row."""
        if session_id not in self._sessions:
            self.save(session_id)

    @contextlib.contextmanager
    def _db(self):
        with contextlib.closing(private_files.connect(self.path)) as conn, conn:
            conn.execute(_TABLE)
            yield conn
