"""The one event shape every adapter produces. The relay and the phone only ever see this, never a field that belongs
to one agent's SDK or to the hooks.

EVENT_TYPES lists every type that goes out on a session's own stream. A few answers of the daemon that belong to no
session, or to one no adapter has, are built where they are sent and are not listed (`session_unavailable`,
`active_sessions`, most settings snapshots).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from ..shown_calls import unlike_a_question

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
        # What the user said: {text}, with `attachments` when files came along. For a message from a phone that named
        # it, `client_action_id` is that name: the text alone does not tell two messages that both say "continue"
        # apart. Only the live event has it. A transcript does not, so history does not either.
        "user_message",
        "session_started",
        "session_ended",
        "waiting_for_input",
        "error",
        # The notification that a turn ended in a session started on the computer, some time after the end itself:
        # `ended_as` is "waiting_for_input" or "error". It says nothing else, and the phone shows nothing for it.
        "turn_over_alert",
        # The answers to a phone's git_status/git_diff request. They ride the session's own stream like everything else,
        # so there is no second request/response protocol.
        "git_status",
        "git_diff",
        # The answer to "Catch me up", on the session's stream in the same way.
        "session_digest",
        # The project picker's list. Belongs to no session, so it goes out on the `_projects` snapshot id.
        "project_list",
        # Browsing past sessions (companion/history.py), also on snapshot ids.
        "session_history_list",
        "session_history",
        # Which Claude Code clients the watcher shows (ObserveAdapter.set_required_entrypoints), on the
        # `_observe_settings` snapshot id.
        "observe_settings",
        # Per-session auto_approve override confirmation
        # (ObserveAdapter.set_session_auto_approve) - a real, scoped
        # session_id, emitted whenever a phone-issued override changes a
        # running session's own state independent of the adapter-wide
        # default. Observed sessions only: an SDK-owned session uses
        # set_session_permission_mode/set_session_model below instead.
        "session_auto_approve",
        # A change of the permission mode or the model that the phone made to a running session has taken effect.
        # Codex sessions send the second one only.
        "session_permission_mode",
        "session_model",
        # The same for the sandbox. Codex only: Claude has no counterpart.
        "session_sandbox",
        # What a Codex session runs without, because it lies in the project, where Codex may change it unasked: the names of
        # MCP `servers`, the events of `hooks`, and the `plugins` for which all plugins are off. Only those there are. With
        # `cut_off` when work was ended for it. Or `not_started`: MCP servers that did not start in the folder outside the
        # project where they are started instead.
        "session_left_out",
        # How full the context window is, as the CLI's own /context shows it: read when a session connects and after
        # each finished turn. SDK-owned only, as it is asked of a client of our own.
        "context_usage",
        # The state of one usage window. The Claude CLI reports one when its status changes, Codex with every answer
        # of the model. ObserveAdapter never emits this.
        "rate_limit",
        # A permission_request is settled: answered, taken back by Claude, or denied because the turn or the session
        # ended. An event of its own, so that a phone which replays the session does not take the request for open.
        "permission_resolved",
        # What a subagent or background command is doing. It keeps running after the turn that started it has ended, so
        # the phone needs its own word on it to show it and to offer Stop. SDK-owned only (SDKAdapter._handle_message):
        # `phase` says which of the SDK's four task messages this came from, and `status`, when present, is one of its
        # own pending/running/paused/completed/failed/killed/stopped values, or
        # "expired" for a task this companion stopped waiting for. The "started" phase also carries
        # `task_type` (the SDK's own kind string for the task) when the SDK reports one; the key is absent otherwise,
        # never null. Two more phases name no task and speak of Claude's own turn: "turn_ended" when only its tasks are
        # left ("waiting_for_input" is held back until they finish), and "turn_started" when Claude goes on without a
        # new message from the user. ObserveAdapter/CodexAdapter never emit this: neither drives a session through a
        # client that can stop a task.
        "task_update",
        # A calibrated guess at a usage window between two real "rate_limit" readings, which it never replaces. See
        # rate_limit_estimator.py for how it is made and what it cannot know.
        "rate_limit_estimate",
        # The answer to get_file_content: {ok, content, reason} with the requested `path`. A refusal says why.
        "file_content",
        # One folder of the session's project: {ok, path, entries, truncated, is_git_repo, reason}.
        "project_files",
        # The session folder's local branches, and the outcome of a switch to another.
        "branches",
        "branch_switched",
        # The answer to write_session_file: {ok, reason} with the requested `path`. No content: the phone has what it
        # just sent.
        "write_session_file",
        # This session has a card, because its account is near or at a usage limit or signed out
        # (agent_limit_coordinator.py): `stage`, `stop_id`, `account_id`, `rate_limit_type`, `status`, the source `agent`.
        # What the card offers comes with the accounts (accounts_view.py). `offered_agent` is there when the other agent can
        # take over, for a phone that knows only that. A harder status sends it again and replaces it.
        "agent_limit_offer",
        # That offer is over: `resolution` is "dismissed" or "accepted" by a phone, or "cleared" when the usage window
        # reset or went back to "allowed" before anyone answered.
        "agent_limit_offer_resolved",
        # How a handover went: `ok: true` with `new_session_id`, `account_id` and the destination `agent`, or `ok: false`
        # with a `reason` to show and a `code` for what can be done about it (handover.py).
        "agent_handoff_result",
        # A session that waits for its limit to reset (waiting_sessions.py): `state` is "waiting" with `until`, "asks" when it
        # is too late to go on unasked, "refused" or "failed" with a `reason`, or how it ended: "done", "cancelled" by the
        # person, "dropped" because the session went on in another way.
        "continue_at_reset",
        # The first event of a session that another one was handed over to: `origin_session_id`, whose it was, and what
        # it `takes` along ("conversation" or "summary"). `by_itself` when nobody asked for it: a usage limit has reset.
        "continued_from",
        # Somebody went on with a chat of another program while the copy of it worked by itself, so the copy was stopped
        # (computer_chats.py): `copy` and `origin`. Told in both, `is_copy` says in which.
        "copy_stopped",
        # A file the agent sent to the phone (`send_to_phone`): {offer_id, name, mime, size, sha256, kind, caption}.
        # No bytes and no path; the phone downloads it with `fetch_file`. Stored, so it survives replay.
        "file_offer",
        # One block of Claude's reasoning (SDK-owned only): {text, duration_ms}. `text` is the model's thinking
        # summary, possibly empty and capped; `duration_ms` is the time since the conversation last moved (status
        # readings aside), so it spans the thinking itself. Stored and replayed like the conversation, unlike the
        # transient answers below. A subagent's thinking is not sent. ObserveAdapter/CodexAdapter never emit it.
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


# A long test run's output would fill the phone's feed and the relay's storage. It is cut with a marker that says so;
# every adapter calls this before it emits `tool_result`.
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
    # An MCP server's own block, as Codex passes it on, spells it `mimeType`.
    media_type = source.get("media_type") if isinstance(source, dict) else block.get("media_type", block.get("mimeType"))
    if isinstance(media_type, str):
        placeholder["media_type"] = media_type
    return placeholder


class EventSequencer:
    """Numbers one session's events from 0. One per session, never shared, or the numbers collide."""

    def __init__(self, session_id: str):
        self.session_id = session_id
        self._next_id = 0

    def emit(self, type_: str, **data: Any) -> Event:
        if type_ not in EVENT_TYPES:
            raise ValueError(f"unknown event type: {type_!r}")
        if type_ in ("tool_call", "permission_request") and "input" in data:
            data["input"] = unlike_a_question(data.get("tool"), data["input"])
        event = Event(
            session_id=self.session_id,
            event_id=self._next_id,
            type=type_,
            timestamp=_now_iso(),
            data=data,
        )
        self._next_id += 1
        return event
