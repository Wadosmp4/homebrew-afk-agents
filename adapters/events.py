"""The shared normalized event model both adapters (U3 SDK-owned,
U4 observe-only) produce, per R6: the relay (U5) and mobile client are
adapter-agnostic - they only ever see this one shape, never SDK- or
hook-specific fields.

Event types (R6): assistant_message, tool_call, tool_result,
permission_request, user_message, and the lifecycle events
session_started, session_ended, waiting_for_input, error. See EVENT_TYPES
below for the full set including later additions.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

EVENT_TYPES = frozenset(
    {
        # The answer to a phone action the companion can't carry out (a permission answer for a request that is
        # no longer pending), so the phone can drop the card it was showing.
        "action_rejected",
        # This computer's "always allow" project rules, sent on the `_permission_rules` snapshot id.
        "permission_rules",
        # The rule an "Always allow" answer just saved, so the phone can offer Undo.
        "permission_rule_saved",
        "assistant_message",
        "tool_call",
        "tool_result",
        "permission_request",
        "user_message",
        "session_started",
        "session_ended",
        "waiting_for_input",
        "error",
        # U10 (R16): a git_status/git_diff request's result rides the same
        # per-session event stream as everything else (same relay caching,
        # replay, and mobile event listener) rather than a separate
        # request/response subprotocol - see companion/daemon.py's
        # _handle_action for how a request becomes one of these.
        "git_status",
        "git_diff",
        # AFK Digest plan (U2): an on-demand "Catch me up" request's result
        # rides the same per-session event stream, same shape as
        # git_status/git_diff above - see daemon.py's _handle_session_digest.
        "session_digest",
        # Sessions-screen picker (daemon.py's _handle_list_projects): not
        # per-session like the rest of this registry - sent on a fixed
        # sentinel session_id ("_projects") since it isn't scoped to one.
        "project_list",
        # Read-only past-session browsing (daemon.py's
        # _handle_list_project_sessions/_handle_read_session_history,
        # companion/history.py) - also sentinel session_ids, not real ones.
        "session_history_list",
        "session_history",
        # Which Claude Code clients the observe-only watcher surfaces
        # (daemon.py's _handle_get_observe_settings/_handle_set_observe_entrypoints,
        # ObserveAdapter.required_entrypoints) - also a sentinel session_id
        # ("_observe_settings").
        "observe_settings",
        # Per-session auto_approve override confirmation
        # (ObserveAdapter.set_session_auto_approve) - a real, scoped
        # session_id, emitted whenever a phone-issued override changes a
        # running session's own state independent of the adapter-wide
        # default. Observed sessions only: an SDK-owned session uses
        # set_session_permission_mode/set_session_model below instead.
        "session_auto_approve",
        # SDK-owned only (permission-mode-picker plan U3,
        # SDKAdapter.set_session_permission_mode/set_session_model): a
        # phone-issued live, no-reconnect change to a running session's
        # permission mode or model, applied via the SDK's own
        # control-request mechanism (session.client.set_permission_mode/
        # set_model) - these confirm it took effect, mirroring
        # session_auto_approve's shape for the SDK-owned equivalents.
        "session_permission_mode",
        "session_model",
        # Codex Model & Sandbox Config plan (001), U1
        # (CodexAdapter.set_session_sandbox): Codex's own equivalent of
        # session_model above, for the one session-level setting Codex has
        # that Claude doesn't (Sandbox has no Claude-side counterpart, so
        # there is no shared/renamed event - it's new and Codex-only).
        "session_sandbox",
        # SDK-owned only (SDKAdapter._Session._emit_context_usage): a
        # ClaudeSDKClient.get_context_usage() snapshot polled once per
        # completed turn - matches what the CLI's own /context command
        # shows. ObserveAdapter never emits this - an observed session
        # isn't driven by our own client, so we have no equivalent to poll.
        "context_usage",
        # SDK-owned only (SDKAdapter._Session._handle_rate_limit): pushed
        # by the CLI whenever a rate-limit window's status changes, not on
        # a fixed poll like context_usage - see claude_agent_sdk's
        # RateLimitEvent. ObserveAdapter never emits this, same reasoning
        # as context_usage above.
        "rate_limit",
        # Connection-resilience plan U1: emitted once a permission_request
        # is resolved - manually (respond_to_permission) or via an
        # interrupt's deny-pending loop - so resolution is a durable,
        # replayable fact rather than only held in the answering device's
        # own memory. Mirrors "permission_request"'s own auto_approved=True
        # self-documenting shape for the manual/interrupt-denied path.
        "permission_resolved",
        # What a subagent or background command is doing. It keeps running after the turn that started it has ended, so
        # the phone needs its own word on it to show it and to offer Stop. SDK-owned only (SDKAdapter._handle_message):
        # `phase` says which of the SDK's four task messages this came from, and `status`, when present, is one of its
        # own pending/running/paused/completed/failed/killed/stopped values. The "started" phase also carries
        # `task_type` (the SDK's own kind string for the task) when the SDK reports one; the key is absent otherwise,
        # never null. Two more phases name no task and speak of Claude's own turn: "turn_ended" when only its tasks are
        # left ("waiting_for_input" is held back until they finish), and "turn_started" when Claude goes on without a
        # new message from the user. ObserveAdapter/CodexAdapter never emit this: neither drives a session through a
        # client that can stop a task.
        "task_update",
        # Bug fix (user report): a calibrated guess at a rate-limit
        # window's current utilization, filling the gap between real
        # "rate_limit" readings - see companion/rate_limit_estimator.py's
        # own module docstring for the full explanation and its explicit
        # limits. Never replaces "rate_limit"; only ever supplements it
        # between real readings, and only for a window that already has
        # one to extrapolate from.
        "rate_limit_estimate",
        # Quick-Edit Changed Files plan: get_file_content's result -
        # {ok, content, reason} alongside the requested `path`, same
        # always-emit-a-result shape as git_status/git_diff above, except
        # a rejection is a specific `reason` (never a silent drop - KTD10).
        "file_content",
        # One folder of the session's project (daemon.py's _handle_list_project_files): {ok, path, entries,
        # truncated, is_git_repo, reason}. Same request/response-on-the-session-stream shape as git_status.
        "project_files",
        # The session folder's local branches (daemon.py's _handle_list_branches) and the outcome of a branch
        # switch (_handle_switch_branch): request/response on the session stream, like git_status.
        "branches",
        "branch_switched",
        # Quick-Edit Changed Files plan: write_session_file's result -
        # {ok, reason} alongside the requested `path`. A success carries
        # no content back (the client already has what it just sent);
        # ChangesScreen re-dispatches git_diff itself to refresh (KTD7).
        "write_session_file",
        # Agent Limit Handoff plan, U2 (KTD2): daemon-derived (daemon.py's
        # own (agent, rate_limit_type)-keyed offer state - see that
        # module's _handle_rate_limit_reading), never adapter-emitted
        # directly - kept distinct from "rate_limit" so the Usage Limits
        # modal (an existing "rate_limit" consumer) is unaffected. Carries
        # the triggering `rate_limit_type`, `status`, the source `agent`,
        # and `offered_agent` (the other agent this offer proposes handing
        # off to). Mirrors permission_request/permission_resolved's own
        # durable-resolution shape one level up: one offer can be raised,
        # escalated in place (same event type, harder `status`), and later
        # resolved - never a second live offer for the same key.
        "agent_limit_offer",
        # Agent Limit Handoff plan, U2 (KTD2): resolves an "agent_limit_offer"
        # for the same (agent, rate_limit_type) key - `resolution` is
        # "dismissed"/"accepted" (a phone's explicit
        # resolve_agent_limit_offer action - see daemon.py's
        # _resolve_agent_limit_offer) or "cleared" (the underlying reading
        # returned to "allowed", or the window reset, before the offer was
        # ever acted on - daemon.py's own judgment call, documented there,
        # to give mobile's replay-safe scan an explicit signal that a
        # previously-shown card should disappear, the same way
        # permission_resolved already does for permission_request).
        "agent_limit_offer_resolved",
        # Agent Limit Handoff plan, U3 (KTD2): the async outcome of an
        # accepted "agent_limit_offer" - `ok: true` + new `session_id` +
        # destination `agent`, or `ok: false` + a specific, user-facing
        # `reason` string (never a raw exception message). Registered here
        # by U2 per the plan's own file list, but not yet emitted by
        # anything - see daemon.py's _start_agent_handoff, U3's seam.
        "agent_handoff_result",
        # A file the agent sent to the phone (`send_to_phone`): {offer_id, name, mime, size, sha256, kind, caption}.
        # No bytes and no path; the phone downloads it with `fetch_file`. Stored, so it survives replay.
        "file_offer",
        # One block of Claude's reasoning (SDK-owned only): {text, duration_ms}. `text` is the model's thinking
        # summary, possibly empty and capped; `duration_ms` is the time since the conversation last moved (status
        # readings aside), so it spans the thinking itself. Stored and replayed like the conversation, unlike the transient answers
        # below. A subagent's thinking is not sent. ObserveAdapter/CodexAdapter never emit it.
        "thought",
        # The answer to a phone's `start_session` that could not be carried out: {client_request_id, reason}, where
        # `reason` is one plain sentence to show. There is no session to put it on, so it goes out on the
        # `_session_start` snapshot id, to the phone that asked.
        "session_start_failed",
    }
)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


# Answers to a request the phone made on the session's stream (git, files, branches). They carry things like a whole
# file's text, a diff or a folder listing, so the relay must deliver them live but never store them: a stored copy
# would keep the content in the relay's database, and a burst of them would push real conversation out of the
# 500-event replay window. See relay/gateway.py's `_on_event`.
TRANSIENT_EVENT_TYPES = frozenset(
    {
        "git_status",
        "git_diff",
        "file_content",
        "project_files",
        "write_session_file",
        "branches",
        "branch_switched",
        "action_rejected",
        "permission_rule_saved",
        "session_start_failed",
    }
)


@dataclass(frozen=True)
class Event:
    session_id: str
    event_id: int
    type: str
    timestamp: str
    data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        wire = {
            "session_id": self.session_id,
            "event_id": self.event_id,
            "type": self.type,
            "timestamp": self.timestamp,
            "data": self.data,
        }
        if self.type in TRANSIENT_EVENT_TYPES:
            wire["transient"] = True
        return wire

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "Event":
        return cls(
            session_id=raw["session_id"],
            event_id=raw["event_id"],
            type=raw["type"],
            timestamp=raw["timestamp"],
            data=raw.get("data", {}),
        )


# U9 (R14): a very large tool result (e.g. a long test run's output) is
# truncated with an explicit marker rather than silently dropped or
# blowing up the relay's bounded event-replay cache (KTD3/KTD4) - both
# adapters call this before emitting `tool_result`.
MAX_TOOL_RESULT_CONTENT_CHARS = 8000


def truncate_tool_result_content(content: Any) -> Any:
    """Truncate a tool_result's `content` if it's a long string, or a list
    of content blocks whose text is long. Non-string/list content (already
    small/structured data) passes through unchanged - there's nothing
    generically safe to truncate there."""
    if isinstance(content, str):
        return _truncate_text(content)
    if isinstance(content, list):
        return [_truncate_block(block) for block in content]
    return content


# A tool call's input can hold a whole file (a Write) or a long diff.
MAX_TOOL_INPUT_TEXT_CHARS = 8192


def shorten_tool_input(value: Any) -> Any:
    """A tool call's input as the feed shows it: each text in it cut to what a phone can use. Never for a permission
    request, where the user has to see all of what they approve."""
    if isinstance(value, str):
        if len(value) <= MAX_TOOL_INPUT_TEXT_CHARS:
            return value
        return value[:MAX_TOOL_INPUT_TEXT_CHARS] + f"\n… [shortened, {len(value)} chars total]"
    if isinstance(value, list):
        return [shorten_tool_input(item) for item in value]
    if isinstance(value, dict):
        return {key: shorten_tool_input(item) for key, item in value.items()}
    return value


def _truncate_text(text: str) -> str:
    if len(text) <= MAX_TOOL_RESULT_CONTENT_CHARS:
        return text
    return text[:MAX_TOOL_RESULT_CONTENT_CHARS] + f"\n… [truncated, {len(text)} chars total]"


def _truncate_block(block: Any) -> Any:
    if not isinstance(block, dict):
        return block
    if isinstance(block.get("text"), str):
        if len(block["text"]) > MAX_TOOL_RESULT_CONTENT_CHARS:
            return {**block, "text": _truncate_text(block["text"])}
        return block
    # A screenshot arrives as base64 inside the block: hundreds of kilobytes that the phone never draws (it shows a
    # result's text only) but has to receive, decrypt and parse. In a session that took a few screenshots they were
    # most of the history: one page of 150 events was 2.7 MB and held the phone's JS thread for over a second.
    size = len(json.dumps(block, default=str))
    if size <= MAX_TOOL_RESULT_CONTENT_CHARS:
        return block
    placeholder: dict[str, Any] = {"type": block.get("type"), "omitted": True, "chars": size}
    source = block.get("source")
    media_type = source.get("media_type") if isinstance(source, dict) else block.get("media_type")
    if isinstance(media_type, str):
        placeholder["media_type"] = media_type
    return placeholder


class EventSequencer:
    """Assigns monotonic per-session `event_id`s (U5's Approach: "Companion
    assigns event_id per session (monotonic)"). One instance per session -
    adapters must not share a sequencer across sessions or ids collide."""

    def __init__(self, session_id: str):
        self.session_id = session_id
        self._next_id = 0

    def emit(self, type_: str, **data: Any) -> Event:
        if type_ not in EVENT_TYPES:
            raise ValueError(f"unknown event type: {type_!r}")
        event = Event(
            session_id=self.session_id,
            event_id=self._next_id,
            type=type_,
            timestamp=_now_iso(),
            data=data,
        )
        self._next_id += 1
        return event
