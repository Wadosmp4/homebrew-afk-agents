"""The relay's plan, held by the companion: the AI judge and the history window it applies on this computer."""
from __future__ import annotations

import asyncio
import json
import logging
import uuid
from datetime import datetime, timedelta, timezone

import pytest

from companion import history
from companion.actions import projects as project_actions
from companion.actions import settings as settings_actions
from companion.adapters.observe_adapter import ObserveAdapter
from companion.config import CompanionConfig, load_config
from companion.daemon import COMPANION_CAPABILITIES, CompanionDaemon
from companion.plan_state import PlanState

PROJECT = "/Users/x/app"


def _plan(tier="free", *, history_days=5, paused=False, **overrides) -> dict:
    """A `plan` message shaped as relay/plans.py `plan_to_wire` plus the gateway's per-device fields."""
    message = {
        "type": "plan",
        "tier": tier,
        "source": "none" if tier == "free" else "subscription",
        "store_platform": None if tier == "free" else "apple",
        "renews_at": None,
        "ends_at": None,
        "attachment_bytes": 10 * 1024 * 1024 if tier == "free" else 100 * 1024 * 1024,
        "handoffs_used": 0,
        "handoffs_left": 3 if tier == "free" else None,
        "handoffs_reset_at": "2026-12-14T00:00:00+00:00",
        "session_starts_used": 0,
        "session_starts_left": 3 if tier == "free" else None,
        "session_starts_reset_at": "2026-12-09T00:00:00+00:00",
        "free_limits": {
            "computers": 1,
            "phones": 1,
            "history_days": history_days,
            "handoffs_per_week": 3,
            "session_starts_per_day": 3,
            "attachment_bytes": 10 * 1024 * 1024,
        },
        "paused": paused,
        "paused_device_ids": [],
    }
    message.update(overrides)
    return message


# --- the plan itself --------------------------------------------------------------------------------------------


def test_with_no_plan_yet_the_judge_follows_local_config_and_all_history_shows():
    state = PlanState()
    assert state.known is False
    assert state.judge_allowed() is True
    assert state.history_cutoff() is None
    assert state.paused is False


def test_a_free_plan_turns_the_judge_off_and_takes_its_history_window_from_the_plan():
    now = datetime(2026, 12, 8, 12, 0, tzinfo=timezone.utc)
    state = PlanState(clock=lambda: now)
    assert state.update(_plan("free", history_days=5)) is True
    assert state.judge_allowed() is False
    assert state.history_days() == 5
    assert state.history_cutoff() == now - timedelta(days=5)


def test_a_pro_plan_allows_the_judge_and_every_session():
    state = PlanState()
    state.update(_plan("pro"))
    assert state.judge_allowed() is True
    assert state.history_days() is None
    assert state.history_cutoff() is None


def test_the_latest_plan_wins_in_both_directions():
    state = PlanState()
    state.update(_plan("pro"))
    state.update(_plan("free"))
    assert state.judge_allowed() is False
    state.update(_plan("pro"))
    assert state.judge_allowed() is True


def test_an_unchanged_plan_is_not_reported_as_a_change():
    state = PlanState()
    assert state.update(_plan("free")) is True
    assert state.update(_plan("free", handoffs_left=2)) is False
    assert state.update(_plan("free", paused=True)) is True


@pytest.mark.parametrize(
    "message",
    [
        {"type": "plan"},
        _plan(tier="gold"),
        _plan(tier=None),
        _plan("free", history_days=None),
        _plan("free", history_days=-1),
        _plan("free", history_days=True),
        _plan("free", history_days="3"),
        _plan("free", free_limits="3"),
        "free",
        None,
    ],
)
def test_a_malformed_plan_is_ignored_and_the_previous_one_kept(message):
    state = PlanState()
    state.update(_plan("pro"))
    assert state.update(message) is False
    assert state.judge_allowed() is True
    assert state.known is True


def test_a_malformed_first_plan_leaves_the_companion_behaving_as_before():
    state = PlanState()
    state.update(_plan(tier="gold"))
    assert state.known is False
    assert state.judge_allowed() is True


def test_a_pro_plan_needs_no_usable_free_limits():
    state = PlanState()
    assert state.update(_plan("pro", free_limits=None)) is True
    assert state.judge_allowed() is True


def test_whether_this_computer_is_paused_is_kept():
    state = PlanState()
    state.update(_plan("free", paused=True))
    assert state.paused is True
    assert state.tier == "free"


# --- the daemon -----------------------------------------------------------------------------------------------


class _RecordingWs:
    """Stands in for the relay socket: yields what a test feeds it and records what the daemon sends."""

    def __init__(self):
        self.inbound: asyncio.Queue = asyncio.Queue()
        self.sent: list[dict] = []

    def __aiter__(self):
        return self

    async def __anext__(self):
        raw = await self.inbound.get()
        if raw is None:
            raise StopAsyncIteration
        return raw

    async def send(self, message):
        self.sent.append(json.loads(message))

    def events(self) -> list[dict]:
        return [m["event"] for m in self.sent if m.get("type") == "event"]


def _short_socket_path() -> str:
    # AF_UNIX paths are capped near 104 bytes on macOS, and pytest's tmp_path is longer.
    return f"/tmp/rc-plan-{uuid.uuid4().hex[:8]}.sock"


def _daemon(tmp_path, *, llm_judge=False, auto_approve=False) -> CompanionDaemon:
    projects_dir = tmp_path / "observed"
    projects_dir.mkdir(exist_ok=True)
    observe = ObserveAdapter(
        projects_dir=str(projects_dir),
        socket_path=_short_socket_path(),
        auto_approve=auto_approve,
        llm_judge=llm_judge,
    )
    return CompanionDaemon(
        CompanionConfig(relay_url="ws://127.0.0.1:1/ws/companion", device_token="dev-token"),
        observe_adapter=observe,
        recents_path=str(tmp_path / "recent_projects.json"),
        config_path=str(tmp_path / "companion_config.json"),
        session_registry_path=str(tmp_path / "session_registry.db"),
        status_socket_path=_short_socket_path(),
    )


def test_the_hello_says_this_companion_applies_the_plan(tmp_path):
    assert "plan" in COMPANION_CAPABILITIES
    assert "plan" in _daemon(tmp_path)._hello()["capabilities"]


async def test_a_plan_message_from_the_relay_is_held_by_the_daemon(tmp_path, caplog):
    daemon = _daemon(tmp_path)
    assert daemon.plan_state.known is False
    ws = _RecordingWs()
    caplog.set_level(logging.INFO, logger="companion.daemon")
    loop_task = asyncio.create_task(daemon._receive_loop(ws))
    ws.inbound.put_nowait(json.dumps(_plan("free", paused=True)))
    ws.inbound.put_nowait(None)
    await asyncio.wait_for(loop_task, timeout=5)

    assert daemon.plan_state.judge_allowed() is False
    assert daemon.plan_state.paused is True
    assert "free" in caplog.text and "paused" in caplog.text
    assert "dev-token" not in caplog.text


async def test_the_plan_survives_a_reconnect_until_the_relay_sends_another(tmp_path):
    daemon = _daemon(tmp_path)
    for message in (_plan("free"), None):
        ws = _RecordingWs()
        task = asyncio.create_task(daemon._receive_loop(ws))
        if message is not None:
            ws.inbound.put_nowait(json.dumps(message))
        ws.inbound.put_nowait(None)
        await asyncio.wait_for(task, timeout=5)
    assert daemon.plan_state.judge_allowed() is False


async def test_a_plan_stamped_on_a_phone_action_does_not_change_the_held_plan(tmp_path, monkeypatch):
    daemon = _daemon(tmp_path)
    daemon.plan_state.update(_plan("free"))
    handled = asyncio.Event()

    async def record(ws, action):
        handled.set()

    monkeypatch.setattr(daemon, "_dispatch_action", record)
    ws = _RecordingWs()
    task = asyncio.create_task(daemon._receive_loop(ws))
    stamped = {k: v for k, v in _plan("pro").items() if k not in ("type", "paused", "paused_device_ids")}
    ws.inbound.put_nowait(json.dumps({"type": "action", "action": {"kind": "list_projects", "plan": stamped}}))
    await asyncio.wait_for(handled.wait(), timeout=5)
    ws.inbound.put_nowait(None)
    await asyncio.wait_for(task, timeout=5)
    assert daemon.plan_state.judge_allowed() is False


async def test_the_observed_sessions_judge_follows_the_daemons_plan(tmp_path):
    daemon = _daemon(tmp_path, llm_judge=True, auto_approve=True)
    assert daemon.observe_adapter.judge_allowed() is True
    daemon.plan_state.update(_plan("free"))
    assert daemon.observe_adapter.judge_allowed() is False
    daemon.plan_state.update(_plan("pro"))
    assert daemon.observe_adapter.judge_allowed() is True


# --- the judge switch in settings -----------------------------------------------------------------------------


async def test_on_free_the_settings_snapshot_shows_the_judge_off_and_keeps_the_stored_choice(tmp_path):
    daemon = _daemon(tmp_path, llm_judge=True, auto_approve=True)
    daemon.plan_state.update(_plan("free"))
    ws = _RecordingWs()

    await settings_actions.handle_get_auto_approve_settings(daemon, ws)

    data = ws.events()[-1]["data"]
    assert data["llm_judge"] is False
    assert data["llm_judge_choice"] is True
    assert data["llm_judge_allowed"] is False
    assert data["auto_approve"] is True


async def test_on_free_turning_the_judge_on_stores_the_choice_and_reports_it_off_until_pro(tmp_path):
    daemon = _daemon(tmp_path)
    daemon.plan_state.update(_plan("free"))
    ws = _RecordingWs()

    await settings_actions.handle_set_auto_approve_settings(daemon, ws, True, True)

    data = ws.events()[-1]["data"]
    assert (data["llm_judge"], data["llm_judge_choice"], data["llm_judge_allowed"]) == (False, True, False)
    assert load_config(daemon.config_path).observe_llm_judge is True

    daemon.plan_state.update(_plan("pro"))
    await settings_actions.handle_get_auto_approve_settings(daemon, ws)
    data = ws.events()[-1]["data"]
    assert (data["llm_judge"], data["llm_judge_choice"], data["llm_judge_allowed"]) == (True, True, True)


async def test_with_no_plan_the_settings_snapshot_reports_the_judge_as_configured(tmp_path):
    daemon = _daemon(tmp_path, llm_judge=True)
    ws = _RecordingWs()
    await settings_actions.handle_get_auto_approve_settings(daemon, ws)
    data = ws.events()[-1]["data"]
    assert (data["llm_judge"], data["llm_judge_choice"], data["llm_judge_allowed"]) == (True, True, True)


# --- history ----------------------------------------------------------------------------------------------------


@pytest.fixture
def transcripts(tmp_path, monkeypatch):
    """Three past sessions of one project: active 1, 4 and 10 days ago."""
    projects_dir = tmp_path / "claude-projects"
    project_dir = projects_dir / "-Users-x-app"
    project_dir.mkdir(parents=True)
    now = datetime.now(timezone.utc)
    for session_id, days_ago in (("recent", 1), ("older", 4), ("old", 10)):
        stamp = (now - timedelta(days=days_ago)).isoformat()
        (project_dir / f"{session_id}.jsonl").write_text(
            json.dumps(
                {
                    "type": "user",
                    "cwd": PROJECT,
                    "timestamp": stamp,
                    "message": {"role": "user", "content": f"hello from {session_id}"},
                }
            )
            + "\n"
        )
    monkeypatch.setattr(history, "DEFAULT_PROJECTS_DIR", str(projects_dir))
    return project_dir


def _listed(ws) -> tuple[list[str], dict]:
    event = ws.events()[-1]
    assert event["type"] == "session_history_list"
    return [s["session_id"] for s in event["data"]["sessions"]], event["data"]


async def test_on_free_sessions_older_than_the_window_are_not_listed_and_the_list_says_so(tmp_path, transcripts):
    daemon = _daemon(tmp_path)
    daemon.plan_state.update(_plan("free", history_days=5))
    ws = _RecordingWs()

    await project_actions.handle_list_project_sessions(daemon, ws, PROJECT)

    listed, data = _listed(ws)
    assert listed == ["recent", "older"]
    assert data["withheld"] is True
    assert data["history_days"] == 5


async def test_the_window_is_the_plans_not_a_fixed_number(tmp_path, transcripts):
    daemon = _daemon(tmp_path)
    daemon.plan_state.update(_plan("free", history_days=3))
    ws = _RecordingWs()
    await project_actions.handle_list_project_sessions(daemon, ws, PROJECT)
    listed, data = _listed(ws)
    assert listed == ["recent"]
    assert data["history_days"] == 3


async def test_on_free_with_nothing_old_the_list_says_nothing_was_withheld(tmp_path, transcripts):
    (transcripts / "old.jsonl").unlink()
    daemon = _daemon(tmp_path)
    daemon.plan_state.update(_plan("free", history_days=5))
    ws = _RecordingWs()
    await project_actions.handle_list_project_sessions(daemon, ws, PROJECT)
    listed, data = _listed(ws)
    assert listed == ["recent", "older"]
    assert data["withheld"] is False


@pytest.mark.parametrize("plan", [_plan("pro"), None], ids=["pro", "no-plan"])
async def test_on_pro_or_with_no_plan_every_session_is_listed(tmp_path, transcripts, plan):
    daemon = _daemon(tmp_path)
    if plan is not None:
        daemon.plan_state.update(plan)
    ws = _RecordingWs()
    await project_actions.handle_list_project_sessions(daemon, ws, PROJECT)
    listed, data = _listed(ws)
    assert listed == ["recent", "older", "old"]
    assert data["withheld"] is False
    assert data["history_days"] is None


async def test_on_free_reading_a_withheld_session_returns_the_upgrade_event(tmp_path, transcripts):
    daemon = _daemon(tmp_path)
    daemon.plan_state.update(_plan("free", history_days=5))
    ws = _RecordingWs()

    await project_actions.handle_read_session_history(daemon, ws, "old")

    event = ws.events()[-1]
    assert event["session_id"] == "_history:old"
    assert event["type"] == "session_history"
    assert event["data"] == {"session_id": "old", "events": [], "withheld": True, "history_days": 5}
    assert "hello from old" not in json.dumps(ws.sent)


async def test_on_free_a_session_inside_the_window_reads_as_usual(tmp_path, transcripts):
    daemon = _daemon(tmp_path)
    daemon.plan_state.update(_plan("free", history_days=5))
    ws = _RecordingWs()
    await project_actions.handle_read_session_history(daemon, ws, "older")
    data = ws.events()[-1]["data"]
    assert data["withheld"] is False
    assert [e["data"]["text"] for e in data["events"]] == ["hello from older"]


async def test_after_resubscribing_a_withheld_session_reads_again(tmp_path, transcripts):
    daemon = _daemon(tmp_path)
    daemon.plan_state.update(_plan("free", history_days=5))
    daemon.plan_state.update(_plan("pro"))
    ws = _RecordingWs()
    await project_actions.handle_read_session_history(daemon, ws, "old")
    data = ws.events()[-1]["data"]
    assert data["withheld"] is False
    assert [e["data"]["text"] for e in data["events"]] == ["hello from old"]


async def test_on_free_a_session_still_running_on_this_computer_is_never_withheld(tmp_path, transcripts, monkeypatch):
    daemon = _daemon(tmp_path)
    daemon.plan_state.update(_plan("free", history_days=5))
    monkeypatch.setattr(daemon.observe_adapter, "discover_sessions", lambda: ["old"])
    ws = _RecordingWs()
    await project_actions.handle_read_session_history(daemon, ws, "old")
    assert ws.events()[-1]["data"]["withheld"] is False


async def test_on_free_an_unknown_session_reads_as_empty_as_before(tmp_path, transcripts):
    daemon = _daemon(tmp_path)
    daemon.plan_state.update(_plan("free", history_days=5))
    ws = _RecordingWs()
    await project_actions.handle_read_session_history(daemon, ws, "no-such-session")
    data = ws.events()[-1]["data"]
    assert data["events"] == []
    assert data["withheld"] is False
