"""Whether anybody sits at this computer when Claude is done in a chat that was started here. Whoever does sees it there
and needs no alert on the phone."""
from __future__ import annotations

import asyncio
import re
import subprocess
import sys
import time
from typing import Awaitable, Callable, Optional

# Someone who has touched neither the keyboard nor the mouse for this long is taken to be away.
AWAY_SECONDS = 60.0
_IDLE_NANOSECONDS = re.compile(rb'"HIDIdleTime" = (\d+)')
_ASK_MACOS = ("/usr/sbin/ioreg", "-c", "IOHIDSystem", "-r", "-k", "HIDIdleTime", "-d", "1")

LastInput = Callable[[], Awaitable[Optional[float]]]
_clock = time.time


async def seconds_since_input() -> Optional[float]:
    """How long ago somebody last used this computer's keyboard or mouse; not which keys. None where it cannot be told:
    Linux has no one place to ask, and many a computer there has no screen."""
    if sys.platform != "darwin":
        return None
    try:
        answer = await asyncio.to_thread(subprocess.run, _ASK_MACOS, capture_output=True, stdin=subprocess.DEVNULL, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None
    found = _IDLE_NANOSECONDS.search(answer.stdout)
    return int(found.group(1)) / 1e9 if found else None


async def nobody_is_there(last_input: LastInput = seconds_since_input, away_after: float = AWAY_SECONDS) -> bool:
    """Asked at the end of a turn. Someone who has just used the computer may have left while Claude was finishing, so it
    looks again once they would count as away. A computer that cannot say counts as one with nobody at it."""
    quiet = await last_input()
    if quiet is None or quiet >= away_after:
        return True
    rest, looked_at = away_after - quiet, _clock()
    await asyncio.sleep(rest)
    if _clock() - looked_at > rest + away_after:
        return False  # The computer slept in between, and whoever woke it is there.
    quiet = await last_input()
    return quiet is None or quiet >= rest
