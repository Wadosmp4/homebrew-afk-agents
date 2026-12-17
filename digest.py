"""AFK catch-up digest: a one-shot LLM call that summarizes a session's
recent transcript events into a few sentences for someone who was away.

Two paths: a one-shot claude_agent_sdk.query() with tools=[] (works with
any `claude` login, subscription included), and an opt-in direct Anthropic
API call to a fast model (`get_api_client`, used only when
CompanionConfig.digest_use_api is on and ANTHROPIC_API_KEY is set), which
skips the subprocess cold start. An API-layer failure falls back to the
subprocess path.

Failure mode is always `None` (never raise), consumed by
daemon.py's _handle_session_digest as "no digest available": the phone
just shows the raw feed instead.
"""
from __future__ import annotations

import asyncio
import logging
import os
from typing import Any, Callable, Optional

from claude_agent_sdk import AssistantMessage, ClaudeAgentOptions, TextBlock, query

logger = logging.getLogger(__name__)

DEFAULT_TIMEOUT_SECONDS = 15.0
# The direct-API path's own timeout - much lower than the CLI-subprocess
# path's, since a plain HTTPS call to a fast model has none of the
# subprocess-startup latency that default exists to tolerate.
DEFAULT_API_TIMEOUT_SECONDS = 8.0
# A fast, cheap model for this narrow summarization task, not whatever
# model the user's own session runs, which is better spent on the agent.
DEFAULT_API_MODEL = "claude-haiku-4-5-20251001"
# Bounds prompt size for a very long session - only the most recent events
# are summarized, matching what someone catching up actually cares about.
MAX_EVENTS_IN_PROMPT = 100

_SYSTEM_PROMPT = (
    "You are summarizing a coding agent's session for someone who just returned "
    "after being away. You are given a list of recent events (assistant messages, "
    "tool calls, tool results) in order. Respond with a short summary - 2 to 4 "
    "sentences - covering what changed, what the agent is currently doing or "
    "waiting on, and any errors hit. Be concrete (name files/commands when "
    "useful), not generic. You cannot use any tools yourself; only answer.\n\n"
    "Format the response in markdown, rendered on a phone screen: wrap "
    "file/command/variable names in backticks, use **bold** sparingly for the "
    "one or two things that matter most, and use a short bullet list instead "
    "of a run-on sentence when covering more than one distinct change or "
    "error. Keep it scannable at a glance, not a wall of text."
)

# Composes multiple already-generated
# per-session digests (from generate_digest above, one per active session
# across every online paired Mac) into one overview - a short, different
# system prompt from _SYSTEM_PROMPT since the input here is pre-summarized
# text per session, not a raw transcript.
_COMPOSE_SYSTEM_PROMPT = (
    "You are given short summaries of several currently-active coding agent "
    "sessions, spanning one or more Macs and agent CLIs. Each entry names the "
    "Mac, the directory and the agent. Write a glanceable overview for a phone "
    "screen, at most 6 bullets and under 90 words in total.\n\n"
    "Rules:\n"
    "- Put what needs the person first: a session blocked on an approval, a "
    "decision or an error. Then the sessions that finished. Then the ones still "
    "running.\n"
    "- One bullet per session, at most 15 words, starting with a short session "
    "name taken from the directory (not the Mac or agent name, unless several "
    "sessions share the same directory).\n"
    "- Merge sessions doing the same thing into one bullet. Leave out a session "
    "with nothing new to say.\n"
    "- If more than 6 sessions remain, keep the 5 that matter most and end with "
    "one bullet such as `- 4 others running, nothing needs you`.\n"
    "- State the outcome or the blocker, not the steps taken. No preamble or "
    "closing line. You cannot use any tools yourself; only answer.\n\n"
    "Format the response in markdown: an actual bullet list (one `- ` per "
    "line), file/command/variable names in backticks, and **bold** only for "
    "what is waiting on the person."
)

QueryFn = Callable[..., Any]


def _format_events(transcript_events: list[dict[str, Any]]) -> str:
    tail = transcript_events[-MAX_EVENTS_IN_PROMPT:]
    lines = [f"{event.get('type', 'unknown')}: {event.get('data', {})!r}" for event in tail]
    return "\n".join(lines)


_api_client: Optional[Any] = None


def get_api_client() -> Optional[Any]:
    """Lazily constructs and caches one AsyncAnthropic client, reused across
    digests. Returns None if `anthropic` isn't installed (an optional
    dependency) or ANTHROPIC_API_KEY isn't set.

    Callers ask for it only when CompanionConfig.digest_use_api is on, never
    just because the process has ANTHROPIC_API_KEY in its environment: that
    keeps a bare `pytest` run, which inherits the shell's environment, from
    ever making a real, billed call."""
    global _api_client
    if _api_client is not None:
        return _api_client
    if not os.environ.get("ANTHROPIC_API_KEY"):
        return None
    try:
        import anthropic
    except ImportError:
        logger.warning(
            "digest_use_api is on but the `anthropic` package isn't installed - "
            "run `pip install anthropic` to use the fast path. Falling back to the CLI subprocess path."
        )
        return None
    _api_client = anthropic.AsyncAnthropic()
    return _api_client


def _without_cut_off_tail(text: str) -> str:
    """A reply that hit the token limit ends mid-sentence. Showing "- Marketing: also hit the Prompt is t" is
    worse than showing one bullet fewer, so drop the unfinished last line (a single unfinished line stays, as
    there is nothing complete to fall back to)."""
    head, sep, _tail = text.rpartition("\n")
    return head.rstrip() if sep and head.strip() else text


async def _via_api(
    prompt: str, *, api_client: Any, timeout_seconds: float, system_prompt: str = _SYSTEM_PROMPT
) -> Optional[str]:
    """Returns None on any
    failure so the caller falls back to the CLI-subprocess path rather
    than treating an API-layer failure as "no summary exists". Shared by
    generate_digest and compose_cross_session_digest - system_prompt is
    the only thing that differs between the two."""
    try:
        async with asyncio.timeout(timeout_seconds):
            response = await api_client.messages.create(
                model=DEFAULT_API_MODEL,
                max_tokens=300,
                system=system_prompt,
                messages=[{"role": "user", "content": prompt}],
            )
        for block in response.content:
            if getattr(block, "type", None) == "text":
                text = block.text.strip()
                if getattr(response, "stop_reason", None) == "max_tokens":
                    text = _without_cut_off_tail(text)
                return text or None
        return None
    except Exception:
        logger.exception("direct API digest generation failed - falling back to the CLI subprocess path")
        return None


async def generate_digest(
    transcript_events: list[dict[str, Any]],
    *,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    query_fn: Optional[QueryFn] = None,
    api_client: Optional[Any] = None,
    env: Optional[dict[str, str]] = None,
) -> Optional[str]:
    """Returns a short natural-language summary of transcript_events, or
    None on any failure/timeout/empty response (fail closed - the caller
    shows the raw feed with no digest, never an error). `query_fn` is
    injectable for tests, resolved as `query_fn or query` (not a bound
    default) so a caller that never passes query_fn still picks up a
    monkeypatched `digest.query` in tests."""
    prompt = f"Recent session events, oldest first:\n{_format_events(transcript_events)}"

    if api_client is not None:
        api_result = await _via_api(prompt, api_client=api_client, timeout_seconds=DEFAULT_API_TIMEOUT_SECONDS)
        if api_result is not None:
            return api_result
        # Falls through to the CLI-subprocess path below: an API-layer
        # failure isn't evidence there's nothing to summarize.

    query_fn = query_fn or query
    # A query that completes normally but never yields an
    # AssistantMessage/TextBlock would otherwise return None silently,
    # indistinguishable from every other fail-closed reason; recording
    # what came back makes that case diagnosable from the log.
    message_types_seen: list[str] = []
    try:
        async with asyncio.timeout(timeout_seconds):
            async for message in query_fn(
                prompt=prompt,
                # The session's env carries _effective_cli_env()'s account
                # token override; without it the CLI subprocess falls back
                # to its own keychain login, which may be another account.
                # `env or {}`, never None: ClaudeAgentOptions.env is
                # dict-typed and the subprocess transport dict-unpacks it.
                options=ClaudeAgentOptions(system_prompt=_SYSTEM_PROMPT, tools=[], env=env or {}),
            ):
                message_types_seen.append(type(message).__name__)
                if isinstance(message, AssistantMessage):
                    for block in message.content:
                        if isinstance(block, TextBlock):
                            text = block.text.strip()
                            return text or None
    except Exception:
        logger.exception("digest generation failed")
        return None
    logger.warning(
        "digest generation produced no usable text block - message types seen: %r", message_types_seen
    )
    return None


def _format_session_summaries(session_summaries: list[dict[str, Any]]) -> str:
    lines = [
        f"{s.get('device_label', 'unknown device')} / {s.get('agent', 'unknown agent')} "
        f"({s.get('cwd', 'unknown directory')}): {s.get('text', '')}"
        for s in session_summaries
    ]
    return "\n".join(lines)


async def compose_cross_session_digest(
    session_summaries: list[dict[str, Any]],
    *,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    query_fn: Optional[QueryFn] = None,
    api_client: Optional[Any] = None,
) -> Optional[str]:
    """Merges multiple pre-generated
    per-session digest texts (already summarized by generate_digest, one
    per active session across every online paired Mac - see this
    function's own module docstring) into one short cross-session
    overview. Same fail-closed-to-None contract, same api_client-then-
    query_fn fallback shape as generate_digest - only the prompt and
    system prompt differ, since the input here is already-condensed text
    per session, not a raw transcript."""
    prompt = f"Active sessions:\n{_format_session_summaries(session_summaries)}"

    if api_client is not None:
        api_result = await _via_api(
            prompt,
            api_client=api_client,
            timeout_seconds=DEFAULT_API_TIMEOUT_SECONDS,
            system_prompt=_COMPOSE_SYSTEM_PROMPT,
        )
        if api_result is not None:
            return api_result

    query_fn = query_fn or query
    try:
        async with asyncio.timeout(timeout_seconds):
            async for message in query_fn(
                prompt=prompt,
                options=ClaudeAgentOptions(system_prompt=_COMPOSE_SYSTEM_PROMPT, tools=[]),
            ):
                if isinstance(message, AssistantMessage):
                    for block in message.content:
                        if isinstance(block, TextBlock):
                            text = block.text.strip()
                            return text or None
    except Exception:
        logger.exception("cross-session digest composition failed")
    return None
