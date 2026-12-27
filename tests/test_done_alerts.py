"""Whether somebody sits at the computer when Claude is done there (companion/done_alerts.py)."""
from __future__ import annotations

import subprocess
import sys

import pytest

from companion import done_alerts

AWAY = 0.2


def _last_input(*answers):
    """What the computer says, asked once and then again, and how often it was asked."""
    asked = []

    async def seconds():
        asked.append(answers[len(asked)])
        return asked[-1]

    return seconds, asked


@pytest.mark.parametrize(
    "answers, nobody",
    [
        ((3600.0,), True),  # Away already: told at once.
        ((None,), True),  # A computer that cannot say: a missed alert is worse than one too many.
        ((0.0, 0.25), True),  # They left as Claude was finishing.
        ((0.15, 0.25), True),
        ((0.0, 0.01), False),  # They have used it since: they are there.
        ((0.0, None), True),
    ],
)
async def test_nobody_is_there_when_nothing_was_touched_for_a_while(answers, nobody):
    seconds, asked = _last_input(*answers)

    assert await done_alerts.nobody_is_there(seconds, AWAY) is nobody
    assert len(asked) == len(answers)


async def test_a_computer_that_slept_meanwhile_has_nothing_new_to_say(monkeypatch):
    """Closed right after Claude was done, it would send the alert when it is opened again the next morning."""
    clock = iter([1000.0, 1000.0 + 8 * 3600])
    monkeypatch.setattr(done_alerts, "_clock", lambda: next(clock))
    seconds, _ = _last_input(0.0, 5.0)

    assert await done_alerts.nobody_is_there(seconds, AWAY) is False


@pytest.mark.skipif(sys.platform != "darwin", reason="asks macOS")
async def test_macos_says_when_the_computer_was_last_used():
    assert (await done_alerts.seconds_since_input()) >= 0


@pytest.mark.parametrize("platform", ["linux", "darwin"])
async def test_no_answer_is_no_answer(monkeypatch, platform):
    def fails(*args, **options):
        raise subprocess.TimeoutExpired("ioreg", 1)

    monkeypatch.setattr(done_alerts.sys, "platform", platform)
    monkeypatch.setattr(done_alerts.subprocess, "run", fails)

    assert await done_alerts.seconds_since_input() is None
