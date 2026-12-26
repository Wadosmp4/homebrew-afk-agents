"""When an offer to go on with the other agent is made, taken back and made again (agent_limit_coordinator.py)."""
from __future__ import annotations

import subprocess
import time

import pytest

from companion.adapters.codex_adapter import HARD_LIMIT
from companion.agent_limit_coordinator import AgentLimitCoordinator

LATER = 4_102_444_800


class _Adapter:
    def __init__(self):
        self.sent: list[tuple] = []

    def discover_sessions(self):
        return ["s1"]

    def emit_custom(self, _session_id, type_, **data):
        what = data.get("status") or data.get("resolution")
        self.sent.append((data["rate_limit_type"], "offer" if type_ == "agent_limit_offer" else "over", what))


@pytest.fixture
def limits():
    claude, codex = _Adapter(), _Adapter()
    async def may_read(session_id: str) -> bool:
        return True

    coordinator = AgentLimitCoordinator(
        may_read=may_read,
        sdk_adapter=claude,
        codex_adapter=codex,
        observe_adapter=None,
        config=None,
        get_active_ws=lambda: None,
        start_session_for_agent=None,
        effective_cli_env=dict,
    )
    coordinator.claude, coordinator.codex = claude, codex
    return coordinator


def _reads(limits, agent, window, status, resets_at=LATER):
    limits.handle_rate_limit_reading(agent, {"rate_limit_type": window, "status": status, "resets_at": resets_at})


def _refused(limits):
    _reads(limits, "codex", HARD_LIMIT, "rejected", resets_at=None)


async def test_the_next_refusal_by_codex_is_offered_again_once_codex_has_worked_since(limits):
    _reads(limits, "codex", "primary", "rejected")
    _refused(limits)
    await limits.resolve_agent_limit_offer(limits.codex, "s1", HARD_LIMIT, "dismiss")
    limits.codex.sent.clear()
    _refused(limits)
    assert limits.codex.sent == [], "answered, and nothing has changed"

    _reads(limits, "codex", "primary", "allowed")
    limits.codex.sent.clear()
    _refused(limits)

    assert limits.codex.sent == [(HARD_LIMIT, "offer", "rejected")]


async def test_a_card_for_a_refusal_leaves_when_codex_works_again(limits):
    _refused(limits)
    _reads(limits, "codex", "primary", "allowed")

    assert limits.codex.sent == [(HARD_LIMIT, "offer", "rejected"), (HARD_LIMIT, "over", "cleared")]


async def test_a_refusal_for_the_weekly_window_is_not_over_because_the_short_one_is_fine(limits):
    _reads(limits, "codex", "primary", "allowed")
    _reads(limits, "codex", "secondary", "rejected")
    _refused(limits)
    await limits.resolve_agent_limit_offer(limits.codex, "s1", HARD_LIMIT, "dismiss")
    limits.codex.sent.clear()

    _reads(limits, "codex", "primary", "allowed")
    _refused(limits)
    assert limits.codex.sent == []

    _reads(limits, "codex", "secondary", "allowed")
    _refused(limits)
    assert (HARD_LIMIT, "offer", "rejected") in limits.codex.sent


async def test_a_reset_time_that_has_passed_counts_once(limits):
    """The CLI can go on sending the old time for a while. Each time the offer would leave the phone and come back, also
    one the user has just dismissed."""
    passed = time.time() - 5
    _reads(limits, "claude_code", "five_hour", "allowed_warning", passed)
    await limits.resolve_agent_limit_offer(limits.claude, "s1", "five_hour", "dismiss")
    limits.claude.sent.clear()

    for _ in range(3):
        _reads(limits, "claude_code", "five_hour", "allowed_warning", passed)
    assert limits.claude.sent == []

    _reads(limits, "claude_code", "five_hour", "allowed_warning", passed + 1)  # the next window, over as well
    assert limits.claude.sent == [("five_hour", "offer", "allowed_warning")]


async def test_a_folder_without_git_is_not_called_clean(limits, tmp_path):
    (tmp_path / "work.txt").write_text("unsaved work")

    said = await limits._compose_handoff_diff(str(tmp_path))

    assert "not under git" in said and "clean" not in said


async def test_changes_git_cannot_tell_do_not_stop_a_handoff_or_read_as_none(limits, tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / ".git" / "index").write_bytes(b"damaged")

    said = await limits._compose_handoff_diff(str(tmp_path))

    assert said.startswith("Unknown") and "clean" not in said
