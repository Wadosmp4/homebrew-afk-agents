"""The sessions that were stopped in the middle of their work: by a usage limit, by a sign-in that no longer holds, or
to hand them over. Written down, because what a person decides about one can come after a restart, from another phone,
or twice.

One stop is one unfinished piece of work, and so it is handed over once: whoever taps next is shown the chat that was
started for it.
"""
from __future__ import annotations

import contextlib
import json
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Optional
from uuid import uuid4

from . import private_files
from .session_registry import DEFAULT_SESSION_REGISTRY_PATH

LIMIT = "limit"
SIGNED_OUT = "signed_out"
HANDOVER = "handover"

_COLUMNS = "stop_id, session_id, kind, account, model, limits, at, handed_to, handed_account, accepted, dismissed"


@dataclass(frozen=True)
class StopLimit:
    type: str
    resets_at: Optional[float]


@dataclass(frozen=True)
class Stop:
    id: str
    session_id: str
    kind: str
    account: str
    # The model that was at work, as Claude names it.
    model: Optional[str]
    # The limits that stopped it.
    limits: tuple[StopLimit, ...]
    # Seconds since 1970. Moves on when another message is refused for the same reason.
    at: float
    handed_to: Optional[str] = None
    handed_account: Optional[str] = None
    # The new chat has answered.
    accepted: bool = False
    dismissed: bool = False

    @property
    def resets_at(self) -> Optional[float]:
        """When all of its limits have reset, None when one of them did not say."""
        times = [limit.resets_at for limit in self.limits]
        return max(times) if times and None not in times else None  # type: ignore[type-var]


class Stops:
    def __init__(self, path: Optional[str] = None, clock: Callable[[], float] = time.time) -> None:
        self.path = path if path is not None else DEFAULT_SESSION_REGISTRY_PATH
        self._clock = clock

    def note(
        self, session_id: str, kind: str, account: str, limits: list[StopLimit], model: Optional[str] = None
    ) -> Stop:
        """The session was stopped now. While an earlier stop of the same kind is still open this is the same one: the
        person tried again and was refused again. "Not now" was about the time before that."""
        before = self.of_session(session_id)
        with self._db() as conn:
            if before is not None and before.kind == kind and before.handed_to is None:
                conn.execute(
                    "UPDATE stops SET at = ?, limits = ?, account = ?, model = COALESCE(?, model), dismissed = 0 "
                    "WHERE stop_id = ?",
                    (self._clock(), _limits_to_json(limits), account, model, before.id),
                )
                stop_id = before.id
            else:
                # Only one for a session: a new stop means that the session had gone on since the last.
                conn.execute("DELETE FROM stops WHERE session_id = ?", (session_id,))
                stop_id = str(uuid4())
                conn.execute(
                    "INSERT INTO stops (stop_id, session_id, kind, account, model, limits, at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (stop_id, session_id, kind, account, model, _limits_to_json(limits), self._clock()),
                )
        stop = self.get(stop_id)
        assert stop is not None
        return stop

    def get(self, stop_id: str) -> Optional[Stop]:
        return next(iter(self._read("WHERE stop_id = ?", (stop_id,))), None)

    def of_session(self, session_id: str) -> Optional[Stop]:
        return next(iter(self._read("WHERE session_id = ?", (session_id,))), None)

    def handed_over_to(self, session_id: str) -> Optional[Stop]:
        """The stop this session was started for."""
        return next(iter(self._read("WHERE handed_to = ?", (session_id,))), None)

    def all(self) -> list[Stop]:
        return self._read("ORDER BY at", ())

    def set_limits(self, stop_id: str, limits: list[StopLimit]) -> None:
        self._set(stop_id, "limits", _limits_to_json(limits))

    def hand_over(self, stop_id: str, session_id: str, account: str) -> None:
        with self._db() as conn:
            conn.execute(
                "UPDATE stops SET handed_to = ?, handed_account = ?, accepted = 0 WHERE stop_id = ?",
                (session_id, account, stop_id),
            )

    def accept(self, stop_id: str) -> None:
        self._set(stop_id, "accepted", 1)

    def release(self, stop_id: str) -> None:
        """The account it was handed to refused it, so it can be handed to another."""
        with self._db() as conn:
            conn.execute(
                "UPDATE stops SET handed_to = NULL, handed_account = NULL, accepted = 0 WHERE stop_id = ?", (stop_id,)
            )

    def dismiss(self, stop_id: str, dismissed: bool = True) -> None:
        self._set(stop_id, "dismissed", int(dismissed))

    def close(self, session_id: str) -> bool:
        """The session has gone on, or is over."""
        if self.of_session(session_id) is None:
            return False
        with self._db() as conn:
            conn.execute("DELETE FROM stops WHERE session_id = ?", (session_id,))
        return True

    def forget_older_than(self, moment: float) -> None:
        """A chat that was handed over and never opened again would keep its card, and its place in what every phone is
        sent, for ever."""
        if os.path.exists(self.path):
            with self._db() as conn:
                conn.execute("DELETE FROM stops WHERE at < ?", (moment,))

    # ----------------------------------------------------------------------------------------------------------------

    def _set(self, stop_id: str, column: str, value: Any) -> None:
        with self._db() as conn:
            conn.execute(f"UPDATE stops SET {column} = ? WHERE stop_id = ?", (value, stop_id))

    def _read(self, where: str, values: tuple) -> list[Stop]:
        if not os.path.exists(self.path):
            return []
        with self._db() as conn:
            rows = conn.execute(f"SELECT {_COLUMNS} FROM stops {where}", values).fetchall()
        return [_stop(row) for row in rows]

    @contextlib.contextmanager
    def _db(self):
        with contextlib.closing(private_files.connect(self.path)) as conn, conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS stops (stop_id TEXT PRIMARY KEY, session_id TEXT NOT NULL UNIQUE, "
                "kind TEXT NOT NULL, account TEXT NOT NULL, model TEXT, limits TEXT NOT NULL, at REAL NOT NULL, "
                "handed_to TEXT, handed_account TEXT, accepted INTEGER NOT NULL DEFAULT 0, "
                "dismissed INTEGER NOT NULL DEFAULT 0)"
            )
            yield conn


def _limits_to_json(limits: list[StopLimit]) -> str:
    return json.dumps([[limit.type, limit.resets_at] for limit in limits])


def _stop(row: tuple) -> Stop:
    stop_id, session_id, kind, account, model, limits, at, handed_to, handed_account, accepted, dismissed = row
    return Stop(
        id=stop_id,
        session_id=session_id,
        kind=kind,
        account=account,
        model=model,
        limits=tuple(StopLimit(type_, resets_at) for type_, resets_at in json.loads(limits)),
        at=at,
        handed_to=handed_to,
        handed_account=handed_account,
        accepted=bool(accepted),
        dismissed=bool(dismissed),
    )
