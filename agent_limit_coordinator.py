"""Offers to go on with the other agent when this one is near or at a usage limit, and carries it out when a phone says
yes: it sums up the session (a digest and the uncommitted changes), starts one with the other agent in the same folder
with that as its first message, and reports the outcome on the first session's stream.

An offer belongs to an (agent, rate_limit_type) pair, not to a session: the limit is the account's.
"""
from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Optional

from . import digest, git_status, history
from .adapters.base import AdapterProtocol
from .adapters.codex_adapter import HARD_LIMIT
from .adapters.observe_adapter import ObserveAdapter
from .config import CompanionConfig

logger = logging.getLogger(__name__)

# Stands in for a summary when there is no transcript to take anything from: a Codex session keeps none here, and a
# Claude one's can be gone. The handoff goes ahead with the diff alone.
_HANDOFF_NO_DIGEST_LINE = (
    "No summary is available for this handoff - see the diff below for what's changed so far."
)

# How much diff goes into the first message. Enough for ordinary work in progress; a larger one is replaced by the list
# of changed files.
_MAX_HANDOFF_DIFF_CHARS = 20_000

# The user's last request goes along whole, up to a length that holds a long one with a pasted log.
_MAX_HANDOFF_REQUEST_CHARS = 8_000

# What the user reads for each agent.
_AGENT_DISPLAY_NAMES = {"claude_code": "Claude Code", "codex": "Codex"}


class AgentLimitCoordinator:
    def __init__(
        self,
        *,
        sdk_adapter: AdapterProtocol,
        codex_adapter: AdapterProtocol,
        observe_adapter: ObserveAdapter,
        config: CompanionConfig,
        get_active_ws: Callable[[], Optional[Any]],
        start_session_for_agent: Callable[..., Awaitable[str]],
        effective_cli_env: Callable[[], dict[str, str]],
        may_read: Callable[[str], Awaitable[bool]],
    ) -> None:
        self.sdk_adapter = sdk_adapter
        self.codex_adapter = codex_adapter
        self.observe_adapter = observe_adapter
        self.config = config
        # Asked each time, because the daemon's connection changes while this object lives.
        self._get_active_ws = get_active_ws
        self._start_session_for_agent = start_session_for_agent
        self._effective_cli_env = effective_cli_env
        # Whether the computer's login may be given a session's conversation (login_gate.py).
        self._may_read = may_read
        # (agent, rate_limit_type) -> the rate_limit `status`
        # ("allowed_warning"/"rejected") that raised/last-escalated the
        # currently-active, still-unresolved offer for that key; absent
        # entirely once there is no active offer (cleared or never raised).
        self._agent_limit_offers: dict[tuple[str, str], str] = {}
        # (agent, rate_limit_type) -> "dismissed"/"accepted" once a phone has answered. No new offer for that key until
        # the window resets or is back to "allowed" (see _clear_agent_limit_offer).
        self._agent_limit_resolutions: dict[tuple[str, str], str] = {}
        # (agent, rate_limit_type) -> the status of its latest reading.
        self._latest_status: dict[tuple[str, str], str] = {}
        # (agent, rate_limit_type) -> the last reset time that had passed when it was read. Later readings can still
        # carry it, and only the first of them means that the window has started over.
        self._passed_resets: dict[tuple[str, str], Any] = {}
        # Keys whose handoff is running. A second accept for one of them (a Retry tap) would start a second session.
        self._agent_limit_handoffs_in_progress: set[tuple[str, str]] = set()

    def agent_for_adapter(self, adapter) -> Optional[str]:
        """The agent an adapter's readings and offers are about. None for the watched sessions' adapter, which never
        reports usage."""
        if adapter is self.sdk_adapter:
            return "claude_code"
        if adapter is self.codex_adapter:
            return "codex"
        return None

    def _adapter_for_agent(self, agent: str) -> AdapterProtocol:
        return self.sdk_adapter if agent == "claude_code" else self.codex_adapter

    def _broadcast_agent_limit_event(self, agent: str, type_: str, **data: Any) -> None:
        """Sends this on every running session of the agent, not only the one whose reading caused it: they all share
        the limit."""
        adapter = self._adapter_for_agent(agent)
        for session_id in adapter.discover_sessions():
            adapter.emit_custom(session_id, type_, agent=agent, **data)

    def _emit_agent_limit_offer(
        self, agent: str, rate_limit_type: str, status: str, utilization: Optional[float], resets_at: Optional[int]
    ) -> None:
        offered_agent = "codex" if agent == "claude_code" else "claude_code"
        self._broadcast_agent_limit_event(
            agent,
            "agent_limit_offer",
            offered_agent=offered_agent,
            rate_limit_type=rate_limit_type,
            status=status,
            utilization=utilization,
            resets_at=resets_at,
        )

    def _emit_agent_limit_offer_resolved(self, agent: str, rate_limit_type: str, resolution: str) -> None:
        self._broadcast_agent_limit_event(
            agent, "agent_limit_offer_resolved", rate_limit_type=rate_limit_type, resolution=resolution
        )

    @staticmethod
    def _agent_limit_window_has_reset(resets_at: Any) -> bool:
        """Whether `resets_at` (epoch seconds from both CLIs) has passed. A missing or odd value has not."""
        if not isinstance(resets_at, (int, float)) or isinstance(resets_at, bool):
            return False
        return resets_at <= datetime.now(timezone.utc).timestamp()

    def _clear_agent_limit_offer(self, agent: str, rate_limit_type: str) -> None:
        """Forgets the offer for this key and how it was answered, because the window has reset or is back to
        "allowed". An offer nobody answered is reported as "cleared", so that its card leaves the phone."""
        key = (agent, rate_limit_type)
        had_active_offer = self._agent_limit_offers.pop(key, None) is not None
        self._agent_limit_resolutions.pop(key, None)
        if had_active_offer:
            self._emit_agent_limit_offer_resolved(agent, rate_limit_type, "cleared")

    def handle_rate_limit_reading(self, agent: str, data: dict[str, Any]) -> None:
        """Raises, escalates or clears the offer for one real "rate_limit" reading. Never call it with an estimate,
        which looks the same here: a guess must not raise an offer."""
        rate_limit_type = data.get("rate_limit_type")
        status = data.get("status")
        if not rate_limit_type or not status:
            return  # the CLI may leave either out
        key = (agent, rate_limit_type)
        self._latest_status[key] = status
        resets_at = data.get("resets_at")
        has_reset = self._agent_limit_window_has_reset(resets_at) and self._passed_resets.get(key) != resets_at
        if has_reset:
            self._passed_resets[key] = resets_at
        if status == "allowed" or has_reset:
            self._clear_agent_limit_offer(agent, rate_limit_type)
            if status == "allowed":
                self._note_codex_works_again(agent)
                return
            # The new window can be near its limit already, so this reading is still looked at below.
        if status not in ("allowed_warning", "rejected"):
            return  # an unrecognized/future status value - fail closed, no offer
        if key in self._agent_limit_resolutions:
            return  # already dismissed/accepted for this window - suppressed until it resets
        current = self._agent_limit_offers.get(key)
        if current == status or current == "rejected":
            # Nothing new, or a softer reading after "rejected", which says nothing until the window resets.
            return
        self._agent_limit_offers[key] = status
        self._emit_agent_limit_offer(agent, rate_limit_type, status, data.get("utilization"), resets_at)

    def _note_codex_works_again(self, agent: str) -> None:
        """A refusal names no window (HARD_LIMIT), so no reading of its own ever says that it is over. It is when Codex
        reports usage as allowed and no window as used up. Kept beyond that, it would hold back the offer for the next
        refusal, days later."""
        if agent != "codex":
            return
        windows = [status for (name, window), status in self._latest_status.items() if name == agent and window != HARD_LIMIT]
        if "rejected" not in windows:
            self._clear_agent_limit_offer(agent, HARD_LIMIT)

    async def resolve_agent_limit_offer(
        self, adapter, session_id: str, rate_limit_type: Optional[str], decision: Optional[str]
    ) -> None:
        """A phone's answer to an offer: "dismiss", or "accept", which also starts the handoff."""
        agent = self.agent_for_adapter(adapter)
        if agent is None or not rate_limit_type or decision not in ("accept", "dismiss"):
            logger.warning(
                "rejected resolve_agent_limit_offer: session_id=%r agent=%r rate_limit_type=%r decision=%r",
                session_id,
                agent,
                rate_limit_type,
                decision,
            )
            return
        key = (agent, rate_limit_type)
        if decision == "accept" and key in self._agent_limit_handoffs_in_progress:
            # A second one would start a second session for the same accept. A retry after the first has finished goes
            # through.
            logger.info(
                "ignored duplicate resolve_agent_limit_offer(accept) for %r - a handoff is already in flight",
                key,
            )
            return
        resolution = "accepted" if decision == "accept" else "dismissed"
        self._agent_limit_offers.pop(key, None)
        self._agent_limit_resolutions[key] = resolution
        self._emit_agent_limit_offer_resolved(agent, rate_limit_type, resolution)
        if decision == "accept":
            self._agent_limit_handoffs_in_progress.add(key)
            try:
                await self._start_agent_handoff(session_id, agent, rate_limit_type)
            finally:
                self._agent_limit_handoffs_in_progress.discard(key)

    async def _compose_handoff_diff(self, cwd: str) -> str:
        """The diffs of all changed files, or only their names when together they are over _MAX_HANDOFF_DIFF_CHARS:
        half a diff would leave the other agent guessing."""
        try:
            status = await asyncio.to_thread(git_status.get_status, cwd)
        except git_status.GitFailed:
            return "Unknown: git could not tell what has changed."
        if not status.is_git_repo:
            return "Unknown: this folder is not under git."
        changed_paths = [*status.modified, *status.added, *status.deleted]
        if not changed_paths:
            return "No local changes (working tree is clean)."
        chunks: list[str] = []
        total_chars = 0
        for path in changed_paths:
            diff = await asyncio.to_thread(git_status.get_diff, cwd, path)
            if diff.is_binary:
                chunk = f"diff --git a/{path} b/{path}\nBinary file changed.\n"
            else:
                chunk = diff.diff or f"diff --git a/{path} b/{path}\n(no textual diff available)\n"
            total_chars += len(chunk)
            if total_chars > _MAX_HANDOFF_DIFF_CHARS:
                file_list = "\n".join(f"- {p}" for p in changed_paths)
                return (
                    f"{len(changed_paths)} changed file(s) - diff omitted, total size exceeds "
                    f"the {_MAX_HANDOFF_DIFF_CHARS}-character handoff cap:\n{file_list}"
                )
            chunks.append(chunk)
        return "\n".join(chunks)

    async def _compose_handoff_seed_message(self, session_id: str, agent: str, cwd: str) -> str:
        """The handed-off session's first message: a short intro, what the session was about, and the uncommitted
        changes. What it was about is only known for a Claude session, read from its transcript; a Codex session keeps
        none here. Nothing missing is a reason to fail the handoff."""
        about = f"## Summary\n{_HANDOFF_NO_DIGEST_LINE}"
        if agent == "claude_code":
            events = await asyncio.to_thread(
                history.read_session_history, session_id, str(self.observe_adapter.projects_dir)
            )
            if events:
                api_client = digest.get_api_client() if self.config.digest_use_api else None
                summary = None
                if api_client is not None or await self._may_read(session_id):
                    summary = await digest.generate_digest(events, api_client=api_client, env=self._effective_cli_env())
                about = f"## Summary\n{summary}" if summary else self._session_in_its_own_words(events)
        diff_text = await self._compose_handoff_diff(cwd)
        origin_label = _AGENT_DISPLAY_NAMES.get(agent, agent)
        return (
            f"You're picking up a session handed off from {origin_label} after it hit its usage limit.\n\n"
            f"{about}\n\n"
            f"## Uncommitted changes\n{diff_text}"
        )

    @staticmethod
    def _session_in_its_own_words(events: list[dict[str, Any]]) -> str:
        """What stands in for a summary nobody could write: Claude writes it, and the handoff is offered because
        Claude is at its limit. The user's last request matters most, so it is not left to the notes to include."""
        request = digest.last_request(events, max_chars=_MAX_HANDOFF_REQUEST_CHARS)
        notes = digest.recent_activity(events)
        parts = []
        if request:
            parts.append(f"## The user's last request\n{request}")
        if notes:
            parts.append(
                "## The session's latest messages and actions\n"
                "Taken from the session as they are, oldest first and shortened, because no summary could be written.\n"
                f"{notes}"
            )
        return "\n\n".join(parts) or f"## Summary\n{_HANDOFF_NO_DIGEST_LINE}"

    def _emit_handoff_result(
        self,
        adapter,
        session_id: str,
        *,
        ok: bool,
        reason: Optional[str] = None,
        new_session_id: Optional[str] = None,
        agent: Optional[str] = None,
    ) -> None:
        """Reports the outcome on the first session's stream, so that an accepted offer never stays unanswered. That
        session can have ended meanwhile, and then there is nobody left to tell."""
        try:
            if ok:
                adapter.emit_custom(
                    session_id, "agent_handoff_result", ok=True, new_session_id=new_session_id, agent=agent
                )
            else:
                adapter.emit_custom(session_id, "agent_handoff_result", ok=False, reason=reason)
        except Exception:
            logger.exception("failed to emit agent_handoff_result for origin session %r", session_id)

    async def _start_agent_handoff(self, session_id: str, agent: str, rate_limit_type: str) -> None:
        """Sums up the session, starts the other agent in the same folder with that as its first message, and reports
        how it went. `reason` is always a sentence written for the user, never the text of an exception."""
        source_adapter = self._adapter_for_agent(agent)
        destination_agent = "codex" if agent == "claude_code" else "claude_code"
        destination_label = _AGENT_DISPLAY_NAMES.get(destination_agent, destination_agent)

        cwd = source_adapter.get_cwd(session_id)
        if cwd is None:
            self._emit_handoff_result(
                source_adapter,
                session_id,
                ok=False,
                reason="Could not determine this session's working directory.",
            )
            return

        try:
            seed_message = await self._compose_handoff_seed_message(session_id, agent, cwd)
        except Exception:
            logger.exception("failed to compose handoff seed content for session %r", session_id)
            self._emit_handoff_result(
                source_adapter, session_id, ok=False, reason="Could not prepare the handoff context."
            )
            return

        ws = self._get_active_ws()
        if ws is None:
            self._emit_handoff_result(
                source_adapter,
                session_id,
                ok=False,
                reason="No active connection to the phone to start the new session on.",
            )
            return

        try:
            new_session_id = await self._start_session_for_agent(ws, destination_agent, cwd=cwd)
        except Exception:
            logger.exception(
                "agent handoff failed to start a %r session for cwd=%r", destination_agent, cwd
            )
            self._emit_handoff_result(
                source_adapter,
                session_id,
                ok=False,
                reason=f"Could not start a new {destination_label} session.",
            )
            return

        destination_adapter = self._adapter_for_agent(destination_agent)
        try:
            await destination_adapter.send_message(new_session_id, seed_message)
        except Exception:
            logger.exception("failed to seed handed-off session %r", new_session_id)
            self._emit_handoff_result(
                source_adapter,
                session_id,
                ok=False,
                reason=f"Started the new {destination_label} session but could not seed it with context.",
            )
            return

        self._emit_handoff_result(
            source_adapter, session_id, ok=True, new_session_id=new_session_id, agent=destination_agent
        )
