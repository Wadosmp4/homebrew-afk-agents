"""Notices that this computer got another network or has slept. Its connection is then almost certainly dead, and nothing
says so: pings that nobody answers would show it only after fifteen seconds."""
from __future__ import annotations

import contextlib
import socket
import time
from typing import Callable, Optional

# How often to look. It costs two system calls and sends nothing.
LOOK_SECONDS = 2.0
# The clock on the wall runs on while a computer sleeps, the steady one stands still. This much of a difference between two
# looks is sleep, not somebody setting the clock right.
SLEPT_SECONDS = 5.0

# Addresses set aside for documentation: no one has them, and nothing is ever sent there.
_SOMEWHERE = ((socket.AF_INET, "192.0.2.1"), (socket.AF_INET6, "2001:db8::1"))

Route = tuple[Optional[str], ...]


def current_route() -> Route:
    """The addresses this computer would send from. For UDP, connecting only asks the system for the way."""
    found: list[Optional[str]] = []
    for family, somewhere in _SOMEWHERE:
        own = None
        with contextlib.suppress(OSError), socket.socket(family, socket.SOCK_DGRAM) as probe:
            probe.connect((somewhere, 9))
            own = probe.getsockname()[0]
        found.append(own)
    return tuple(found)


class LinkWatch:
    def __init__(
        self,
        route: Optional[Callable[[], Route]] = None,
        wall: Callable[[], float] = time.time,
        steady: Callable[[], float] = time.monotonic,
    ) -> None:
        self._look_up = route or (lambda: current_route())
        self._wall, self._steady = wall, steady
        self._route = self._look_up()
        self._times = (wall(), steady())

    @property
    def has_network(self) -> bool:
        return any(self._route)

    def look(self) -> Optional[str]:
        """What happened since the last look: "moved" (another address), "slept", or None."""
        route, times = self._look_up(), (self._wall(), self._steady())
        slept = (times[0] - self._times[0]) - (times[1] - self._times[1]) > SLEPT_SECONDS
        moved = route != self._route and any(route)
        self._times = times
        self._route = route
        return "moved" if moved else "slept" if slept else None
