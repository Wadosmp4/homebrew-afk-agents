"""When an offer to go on with the other agent is made, taken back and made again (agent_limit_coordinator.py)."""
from __future__ import annotations

import asyncio
import subprocess
import time
from types import SimpleNamespace

import pytest

from companion.account_state import SIGNED_IN, AccountState
from companion.adapters.codex_adapter import HARD_LIMIT
from companion.agent_accounts import OWN, AgentAccount
from companion.agent_limit_coordinator import AgentLimitCoordinator
from companion.handover import compose_diff

LATER = 4_102_444_800


class _Adapter:
    def __init__(self):
        self.sent: list[tuple] = []

    def discover_sessions(self):
        return ["s1"]

    def emit_custom(self, _session_id, type_, **data):
        what = data.get("status") or data.get("resolution")
        self.sent.append((data["rate_limit_type"], "offer" if type_ == "agent_limit_offer" else "over", what))


class _Accounts:
    """Both agents are signed in, once each."""

    def usual(self, agent):
        return AgentAccount(agent, agent, OWN, "Computer's login")

    def all(self, agent):
        return [self.usual(agent)]

    def get(self, account_id):
        return self.usual(account_id)

    def who(self, account):
        return account.id

    def offers_at_limit(self):
        return False

    def included(self):
        return True

    async def state_of(self, account):
        return AccountState(SIGNED_IN)


async def _nothing(*args):
    return False


@pytest.fixture
def limits(tmp_path):
    claude, codex = _Adapter(), _Adapter()
    claude.model_of = lambda session_id: None
    codex.discover_sessions = lambda: ["s2"]
    ctx = SimpleNamespace(
        sdk_adapter=claude,
        codex_adapter=codex,
        session_registry_path=str(tmp_path / "r.db"),
        accounts=_Accounts(),
        accounts_view=SimpleNamespace(changed=lambda: None),
        handovers=SimpleNamespace(stays_in_company=_nothing),
    )
    coordinator = AgentLimitCoordinator(ctx)
    coordinator.claude, coordinator.codex = claude, codex
    return coordinator


async def _reads(limits, agent, window, status, resets_at=LATER):
    data = {"rate_limit_type": window, "status": status, "resets_at": resets_at}
    limits.handle_rate_limit_reading("s2" if agent == "codex" else "s1", agent, data)
    while limits._tasks:
        await asyncio.wait(limits._tasks)
        await asyncio.sleep(0)


async def _refused(limits):
    await _reads(limits, "codex", HARD_LIMIT, "rejected", resets_at=None)


async def _dismissed(limits, adapter, window):
    session_id = adapter.discover_sessions()[0]
    await limits.resolve_agent_limit_offer(adapter, session_id, {"rate_limit_type": window, "decision": "dismiss"})


async def test_the_next_refusal_by_codex_is_offered_again_once_codex_has_worked_since(limits):
    await _reads(limits, "codex", "primary", "rejected")
    await _refused(limits)
    await _dismissed(limits, limits.codex, HARD_LIMIT)
    limits.codex.sent.clear()
    await _refused(limits)
    assert limits.codex.sent == [], "answered, and nothing has changed"

    await _reads(limits, "codex", "primary", "allowed")
    limits.codex.sent.clear()
    await _refused(limits)

    assert limits.codex.sent == [(HARD_LIMIT, "offer", "rejected")]


async def test_a_card_for_a_refusal_leaves_when_codex_works_again(limits):
    await _refused(limits)
    await _reads(limits, "codex", "primary", "allowed")

    assert limits.codex.sent == [(HARD_LIMIT, "offer", "rejected"), (HARD_LIMIT, "over", "cleared")]


async def test_a_refusal_for_the_weekly_window_is_not_over_because_the_short_one_is_fine(limits):
    await _reads(limits, "codex", "primary", "allowed")
    await _reads(limits, "codex", "secondary", "rejected")
    await _refused(limits)
    await _dismissed(limits, limits.codex, HARD_LIMIT)
    limits.codex.sent.clear()

    await _reads(limits, "codex", "primary", "allowed")
    await _refused(limits)
    assert limits.codex.sent == []

    await _reads(limits, "codex", "secondary", "allowed")
    await _refused(limits)
    assert (HARD_LIMIT, "offer", "rejected") in limits.codex.sent


async def test_a_reset_time_that_has_passed_counts_once(limits):
    """The CLI can go on sending the old time for a while. Each time the offer would leave the phone and come back, also
    one the user has just dismissed."""
    passed = time.time() - 5
    await _reads(limits, "claude_code", "five_hour", "allowed_warning", passed)
    await _dismissed(limits, limits.claude, "five_hour")
    limits.claude.sent.clear()

    for _ in range(3):
        await _reads(limits, "claude_code", "five_hour", "allowed_warning", passed)
    assert limits.claude.sent == []


async def test_a_folder_without_git_is_not_called_clean(tmp_path):
    (tmp_path / "work.txt").write_text("unsaved work")

    said = await compose_diff(str(tmp_path))

    assert "not under git" in said and "clean" not in said


async def test_changes_git_cannot_tell_do_not_stop_a_handoff_or_read_as_none(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / ".git" / "index").write_bytes(b"damaged")

    said = await compose_diff(str(tmp_path))

    assert said.startswith("Unknown") and "clean" not in said
