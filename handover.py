"""Hands a session over to another account: a new chat on it, in the same folder, that goes on where the old one stopped.

To another account of the same agent the whole conversation goes along. Claude Code makes the new chat itself, from a
copy of the transcript taken at that moment, so that what is said in the old chat afterwards stays out of it. To the
other agent a summary and the uncommitted changes go along instead. When the conversation cannot be taken, the person
is told and decides whether a summary is enough: it was the whole conversation that was promised.

The order in `hand_over` is what keeps work from being lost or done twice: a stop that was handed over already shows its
chat; the target has to be able to take over before anything is stopped; the old session's process is gone before the
new one starts.
"""
from __future__ import annotations

import asyncio
import logging
import os
import shutil
import sqlite3
import subprocess
import sys
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from . import digest, git_status, history, private_files, session_registry
from .adapters.cli_support import SessionStartError
from .adapters.codex_adapter import CodexCannotAsk, CodexThreadGone
from .agent_accounts import CLAUDE, CODEX, SECRET, AgentAccount
from .attachments import is_valid_id
from .limit_book import family_of
from .login_identity import Login
from .session_accounts import AccountUnusable, digest_args
from .stops import HANDOVER, LIMIT, SIGNED_OUT, Stop

logger = logging.getLogger(__name__)

# What the phone can do about a handover that did not happen, beside the codes of session_accounts.
AT_LIMIT = "at_limit"
WENT_ON = "went_on"
COMPANY = "company"
OFFER_SUMMARY = "offer_summary"

# How long a turn that is being stopped may take to end.
STOPPING_SECONDS = 10.0
# Copies of conversations that nobody went on with.
COPIES_KEPT_SECONDS = 30 * 24 * 3600.0
# More handovers than anybody asks for twice.
ANSWERS_KEPT = 200

AGENT_NAMES = {CLAUDE: "Claude Code", CODEX: "Codex"}

# Stands in for a summary when there is no transcript to take anything from: a Codex session keeps none here, and a
# Claude one's can be gone. The handoff goes ahead with the diff alone.
_NO_SUMMARY = "No summary is available for this handoff - see the diff below for what's changed so far."
# How much diff goes into the first message. Enough for ordinary work in progress; a larger one is replaced by the list
# of changed files.
MAX_DIFF_CHARS = 20_000
# The user's last request goes along whole, up to a length that holds a long one with a pasted log.
_MAX_REQUEST_CHARS = 8_000

_WHY = {
    LIMIT: "it was stopped by a usage limit",
    SIGNED_OUT: "its sign-in had expired",
    HANDOVER: "it was stopped to hand it over",
}
_GO_ON = (
    "Look at the current state of the files before you change anything. Do not repeat what is already done. Then go on "
    "with the request that was not finished. If nothing is left to do, say so and wait."
)
_AT_REST = "Nothing was left unfinished. Read what it was about, say in one sentence that you are ready, and wait."


def instruction(kind: str) -> str:
    """The first message of a new chat that has work to finish."""
    return f"This chat takes over from another one, because {_WHY[kind]}. {_GO_ON}"


class HandoverRefused(Exception):
    """It did not happen, and the old session is as it was. The text is for the person."""

    def __init__(self, text: str, code: Optional[str] = None) -> None:
        super().__init__(text)
        self.code = code


def _conversation_gone(source: _Source) -> HandoverRefused:
    return HandoverRefused(
        f"This conversation could not be found where {AGENT_NAMES[source.agent]} keeps it, so it cannot go along.", OFFER_SUMMARY
    )


@dataclass(frozen=True)
class _Source:
    session_id: str
    agent: str
    account: Optional[AgentAccount]
    cwd: str
    model: Optional[str]
    permission_mode: Optional[str]
    sandbox: Optional[str]
    # What Codex calls this conversation, once there is one.
    thread_id: Optional[str]
    # Nobody has written to it yet, so there is nothing to take along.
    is_empty: bool = False


# The permission modes of Claude in which nobody is asked. Any other one, also one that is new, counts as asking.
_NOBODY_IS_ASKED = frozenset({"auto", "bypassPermissions"})


def _asks_as_before(source: _Source) -> Optional[str]:
    """The permission mode for the other agent. Someone who is asked by Claude is asked by Codex too: without a word Codex
    decides for itself. Claude asks when it is told nothing."""
    return "default" if source.agent == CLAUDE and source.permission_mode not in _NOBODY_IS_ASKED else None


class Handovers:
    def __init__(self, ctx: Any, copies: Path) -> None:
        self._ctx = ctx
        self.copies = copies
        # Never removed: one small lock per session that was handed over.
        self._locks: dict[str, asyncio.Lock] = {}
        # (session_id, request_id) -> the new session, for a tap that arrives twice.
        self._done: OrderedDict[tuple[str, str], str] = OrderedDict()
        # (session_id, rate_limit_type) an older phone has accepted and that is under way. It repeats an accept it got no
        # answer to in time.
        self._accepting: set[tuple[str, str]] = set()

    # -- the actions ----------------------------------------------------------------------------------------------------

    async def on_hand_over(self, ws: Any, session_id: str, action: dict[str, Any]) -> None:
        """`stop_id` when it is asked for on a card, `summary: true` when the person agreed to send only that."""
        target = action.get("account_id")
        await self._hand_over_and_tell(
            ws,
            session_id,
            target if isinstance(target, str) else "",
            stop_id=_text(action.get("stop_id")),
            request_id=_text(action.get("request_id")),
            summary=action.get("summary") is True,
        )

    async def accept_other_agent(self, session_id: str, agent: str, window_type: str) -> None:
        """An older phone goes on with the other agent. It names only the limit."""
        key = (session_id, window_type)
        if key in self._accepting:
            logger.info("the handover of session %r is under way already", session_id)
            return
        self._accepting.add(key)
        try:
            await self._accept_other_agent(session_id, agent, window_type)
        finally:
            self._accepting.discard(key)

    async def _accept_other_agent(self, session_id: str, agent: str, window_type: str) -> None:
        limits = self._ctx.agent_limits
        limits.answer(session_id, agent, window_type, "accepted")
        card = await limits.card(session_id)
        other = next((way for way in (card or {}).get("ways", []) if way["agent"] != agent), None)
        target = other["account_id"] if other is not None else self._ctx.accounts.usual(CODEX if agent == CLAUDE else CLAUDE).id
        stop = await asyncio.to_thread(limits.stops.of_session, session_id)
        await self._hand_over_and_tell(
            self._ctx._active_ws, session_id, target, stop_id=stop.id if stop is not None else None, window_type=window_type
        )

    async def _hand_over_and_tell(
        self,
        ws: Any,
        session_id: str,
        target_id: str,
        *,
        stop_id: Optional[str] = None,
        request_id: Optional[str] = None,
        summary: bool = False,
        window_type: Optional[str] = None,
    ) -> None:
        """Reports the outcome on the old session's stream, so that a tap never stays unanswered."""
        said: dict[str, Any] = {"account_id": target_id, "stop_id": stop_id, "request_id": request_id}
        if window_type is not None:
            said["rate_limit_type"] = window_type
        try:
            target = await asyncio.to_thread(self._ctx.accounts.get, target_id)
            if target is None:
                raise HandoverRefused("That account is no longer on this computer.", "removed")
            new_id = await self.hand_over(ws, session_id, target, stop_id=stop_id, request_id=request_id, summary=summary)
            said.update(ok=True, new_session_id=new_id, agent=target.agent)
        except (HandoverRefused, AccountUnusable) as exc:
            said.update(ok=False, reason=str(exc), code=exc.code)
        except Exception:
            logger.exception("handing over session %r failed", session_id)
            said.update(ok=False, reason="The handover did not work on the computer. Try again.", code=None)
        if said["ok"]:
            await self._ctx.waiting.note_gone(session_id)
        await self._ctx.tell_of_session(ws, session_id, "agent_handoff_result", **said)
        self._ctx.accounts_view.changed()

    # -- the handover ----------------------------------------------------------------------------------------------------

    async def hand_over(
        self,
        ws: Any,
        session_id: str,
        target: AgentAccount,
        *,
        stop_id: Optional[str] = None,
        request_id: Optional[str] = None,
        summary: bool = False,
    ) -> str:
        """The id of the chat that goes on. Raises HandoverRefused or AccountUnusable when there is none."""
        async with self._locks.setdefault(session_id, asyncio.Lock()):
            repeated = self._done.get((session_id, request_id)) if request_id else None
            if repeated is not None:
                return repeated
            stop = await self._stop(session_id, stop_id)
            if stop is not None and stop.handed_to is not None:
                if stop_id is not None:
                    return stop.handed_to
                # Asked for from the menu, for an account of its own: another chat from here, as from any at rest.
                stop = None
            source = await self._source(session_id)
            await self._check_target(source, target, stop)
            takes_all = source.agent == target.agent and not summary
            if takes_all and not source.is_empty and not await self._has_conversation(source):
                raise _conversation_gone(source)
            stop = await self._bring_to_rest(ws, source, stop)
            try:
                new_id = await self._start(ws, source, target, stop, takes_all)
            except SessionStartError as exc:
                await self.note_refusal(await self._owner(source.session_id), exc.said)
                raise HandoverRefused(f"Claude Code did not take the conversation: {exc.said}", OFFER_SUMMARY) from None
            if request_id:
                self._done[(session_id, request_id)] = new_id
                while len(self._done) > ANSWERS_KEPT:
                    self._done.popitem(last=False)
            return new_id

    async def _stop(self, session_id: str, stop_id: Optional[str]) -> Optional[Stop]:
        """The stop a tap was about. One that is over is not handed over any more: the old chat has gone on."""
        stops = self._ctx.agent_limits.stops
        stop = await asyncio.to_thread(stops.of_session, session_id)
        if stop_id is not None and (stop is None or stop.id != stop_id):
            raise HandoverRefused("This chat has gone on since. Nothing was handed over.", WENT_ON)
        if stop is not None and stop.handed_to is None and await self.went_on(stop):
            # In VS Code or a terminal, which this companion does not hear about.
            await asyncio.to_thread(stops.close, session_id)
            if stop_id is None:
                return None
            raise HandoverRefused("This chat has gone on since. Nothing was handed over.", WENT_ON)
        return stop

    async def went_on(self, stop: Stop) -> bool:
        """Whether the conversation has moved since the session was stopped, by its transcript."""
        moved_at = await asyncio.to_thread(history.answered_at, stop.session_id, str(self._ctx.observe_adapter.projects_dir))
        # The lines of the stopped turn itself can be written a moment after it was reported.
        return moved_at is not None and moved_at > stop.at + 5

    async def _source(self, session_id: str) -> _Source:
        ctx = self._ctx
        async with ctx._session_registry_lock:
            saved = await asyncio.to_thread(session_registry.get_session, session_id, ctx.session_registry_path)
        agent = CODEX if session_id in ctx.codex_adapter.discover_sessions() else (saved.agent if saved else CLAUDE)
        adapter = ctx.codex_adapter if agent == CODEX else ctx.sdk_adapter
        cwd = adapter.get_cwd(session_id) or (saved.cwd if saved is not None else None)
        if cwd is None:
            cwd = await asyncio.to_thread(history.find_transcript_cwd, session_id, str(ctx.observe_adapter.projects_dir))
        if cwd is None:
            raise HandoverRefused("The folder of this chat is not known on this computer.")
        account = await ctx.login_gate.account_of(session_id, saved)
        return _Source(
            session_id,
            agent,
            account,
            cwd,
            saved.model if saved is not None else None,
            saved.permission_mode if saved is not None else None,
            saved.sandbox if saved is not None else None,
            saved.thread_id if saved is not None and saved.has_messages is not False else None,
            is_empty=saved is not None and saved.has_messages is False,
        )

    async def _check_target(self, source: _Source, target: AgentAccount, stop: Optional[Stop]) -> None:
        """Everything that can be known before the old session is touched."""
        ctx = self._ctx
        if source.account is not None and source.agent == target.agent:
            same = await asyncio.to_thread(ctx.accounts.who, source.account) == await asyncio.to_thread(
                ctx.accounts.who, target
            )
            if source.account.id == target.id or same:
                raise HandoverRefused("This chat is on that account already.")
        refusal = await ctx.accounts.refusal(target)
        if refusal is not None:
            raise refusal
        if await self.stays_in_company(source.session_id) and not (
            source.agent == target.agent and await self.is_of_same_company(source.session_id, target)
        ):
            raise HandoverRefused(
                "The company this chat belongs to does not allow it to go to another account.", COMPANY
            )
        state = await ctx.accounts.state_of(target)
        if not state.usable:
            raise HandoverRefused(f"\u201c{target.name}\u201d is not signed in on your computer.", SIGNED_OUT)
        # The account itself is asked. A sign-in that no longer holds is not seen before.
        known = await ctx.agent_limits.usage.ask(target)
        if not known and ctx._active_ws is None:
            raise HandoverRefused("The computer is offline. Try again when it is back.")
        family = family_of(stop.model if stop is not None and stop.model else source.model)
        who = await asyncio.to_thread(ctx.accounts.who, target)
        if ctx.agent_limits.book.reached(who, family if source.agent == target.agent else None):
            raise HandoverRefused(f"\u201c{target.name}\u201d is at its limit too.", AT_LIMIT)

    async def _bring_to_rest(self, ws: Any, source: _Source, stop: Optional[Stop]) -> Optional[Stop]:
        """Ends what the old session is doing, if it does anything, and lets go of its process: a build it started in the
        background would otherwise wake it when it ends, and two chats would work in one folder. The session itself
        stays."""
        ctx = self._ctx
        adapter = ctx.codex_adapter if source.agent == CODEX else ctx.sdk_adapter
        if not await adapter.come_to_rest(source.session_id, STOPPING_SECONDS):
            return stop
        if source.agent == CLAUDE:
            await adapter.let_go_if_idle(source.session_id)
        if stop is None:
            account_id = source.account.id if source.account is not None else ctx.accounts.usual(source.agent).id
            stop = await asyncio.to_thread(ctx.agent_limits.stops.note, source.session_id, HANDOVER, account_id, [])
        return stop

    async def _start(
        self, ws: Any, source: _Source, target: AgentAccount, stop: Optional[Stop], takes_all: bool
    ) -> str:
        ctx = self._ctx
        copy = thread_id = first = None
        if takes_all and source.agent == CLAUDE:
            copy = await asyncio.to_thread(self._copy, source.session_id)
        elif takes_all:
            thread_id = source.thread_id
        if takes_all and copy is None and thread_id is None and not source.is_empty:
            raise _conversation_gone(source)
        if not takes_all:
            first = await self.seed_message(source, stop)
        same = source.agent == target.agent
        try:
            new_id = await ctx._start_session_for_agent(
                ws,
                target.agent,
                cwd=source.cwd,
                account=target,
                model=source.model if same else None,
                permission_mode=source.permission_mode if same else _asks_as_before(source),
                sandbox=source.sandbox if same else None,
                handed_over=HandedOver(source.session_id, copy, thread_id),
            )
        except (AccountUnusable, SessionStartError):
            raise
        except CodexThreadGone:
            raise _conversation_gone(source) from None
        except CodexCannotAsk as exc:
            raise HandoverRefused(str(exc)) from None
        except Exception:
            logger.exception("handing over session %r started nothing", source.session_id)
            raise HandoverRefused(f"Could not start a new {AGENT_NAMES[target.agent]} session.") from None
        finally:
            if copy is not None:
                # Taken along by now, or not needed.
                await asyncio.to_thread(copy.unlink, True)
        if stop is not None:
            await asyncio.to_thread(ctx.agent_limits.stops.hand_over, stop.id, new_id, target.id)
        missing = None
        if same and target.agent == CLAUDE and source.model and not await ctx.sdk_adapter.offers_model(new_id, source.model):
            missing = source.model
            await ctx.use_default_model(new_id)
        await ctx.tell_of_session(
            ws,
            new_id,
            "continued_from",
            origin_session_id=source.session_id,
            agent=source.agent,
            account_id=source.account.id if source.account is not None else None,
            account_name=source.account.name if source.account is not None else None,
            takes="conversation" if takes_all else "summary",
            # The model the old session was set to, when this account does not have it.
            missing_model=missing,
        )
        if first is None and stop is not None:
            first = instruction(stop.kind)
        if first is not None:
            await ctx.send_to_session(new_id, first)
        return new_id

    async def _has_conversation(self, source: _Source) -> bool:
        if source.agent == CODEX:
            return source.thread_id is not None
        projects_dir = str(self._ctx.observe_adapter.projects_dir)
        return await asyncio.to_thread(history.find_transcript, source.session_id, projects_dir) is not None

    def _copy(self, session_id: str) -> Optional[Path]:
        """The conversation as it is now. None when it cannot be read."""
        transcript = history.find_transcript(session_id, str(self._ctx.observe_adapter.projects_dir))
        if transcript is None:
            return None
        private_files.make_folder(str(self.copies))
        copy = self.copies / f"{session_id}.taking"
        try:
            copy.unlink(missing_ok=True)
            # On a Mac a copy that shares its blocks with the original costs neither time nor room. Conversations run to
            # hundreds of megabytes.
            cloned = sys.platform == "darwin" and (
                subprocess.run(["/bin/cp", "-c", str(transcript), str(copy)], capture_output=True).returncode == 0
            )
            if not cloned:
                shutil.copyfile(transcript, copy)
            os.chmod(copy, 0o600)
        except OSError:
            logger.exception("could not copy the conversation of session %r", session_id)
            copy.unlink(missing_ok=True)
            return None
        return copy

    def keep_as(self, copy: Path, session_id: str) -> Path:
        """From here on it is the beginning of this new session."""
        return copy.rename(self.copies / f"{session_id}.jsonl")

    def drop_copy(self, session_id: str) -> None:
        (self.copies / f"{session_id}.jsonl").unlink(missing_ok=True)

    def copy_of(self, session_id: str) -> Optional[Path]:
        """The conversation a session was given and has not gone on with yet."""
        copy = self.copies / f"{session_id}.jsonl"
        return copy if is_valid_id(session_id) and copy.is_file() else None

    # -- how it goes on --------------------------------------------------------------------------------------------------------

    async def note_accepted(self, session_id: str) -> bool:
        """The new chat has answered: its own transcript is there, and the old card can say that it was taken over."""
        await asyncio.to_thread(self.drop_copy, session_id)
        return await self._accept(session_id)

    async def _accept(self, session_id: str) -> bool:
        stops = self._ctx.agent_limits.stops
        stop = await asyncio.to_thread(stops.handed_over_to, session_id)
        if stop is None or stop.accepted:
            return False
        await asyncio.to_thread(stops.accept, stop.id)
        return True

    async def note_turn_over(self, session_id: str) -> None:
        """A turn ended, also without an answer: stopped by the person, or with an error that is not the account's. The
        conversation is there all the same, and the work goes on in that chat."""
        projects_dir = str(self._ctx.observe_adapter.projects_dir)
        if self.copy_of(session_id) and await asyncio.to_thread(history.find_transcript, session_id, projects_dir):
            # Before Claude Code has written its own, the copy is all there is.
            await asyncio.to_thread(self.drop_copy, session_id)
        if await self._accept(session_id):
            self._ctx.accounts_view.changed()

    async def note_ended(self, session_id: str) -> None:
        """A new chat that ended before it answered took nothing over."""
        await asyncio.to_thread(self.drop_copy, session_id)
        stops = self._ctx.agent_limits.stops
        stop = await asyncio.to_thread(stops.handed_over_to, session_id)
        if stop is not None and not stop.accepted:
            await asyncio.to_thread(stops.release, stop.id)
            self._ctx.accounts_view.changed()

    async def note_refused(self, session_id: str, kind: str) -> None:
        """The account that was to take over is stopped itself, before it answered. The old chat can be handed to
        another one."""
        stops = self._ctx.agent_limits.stops
        stop = await asyncio.to_thread(stops.handed_over_to, session_id)
        if stop is None or stop.accepted:
            return
        if await self._ctx.computer_chats.has(stop.session_id):
            return  # a copy on the same account: it has the work, and waits for the reset itself
        await asyncio.to_thread(stops.release, stop.id)
        account = await asyncio.to_thread(self._ctx.accounts.get, stop.handed_account)
        name = f"\u201c{account.name}\u201d" if account is not None else "The other account"
        why = "is at its limit too" if kind == LIMIT else "is signed out"
        ws = self._ctx._active_ws
        if ws is not None:
            await self._ctx.tell_of_session(
                ws,
                stop.session_id,
                "agent_handoff_result",
                ok=False,
                reason=f"{name} {why}. This chat can go on with another account.",
                code=AT_LIMIT if kind == LIMIT else SIGNED_OUT,
                account_id=stop.handed_account,
                stop_id=stop.id,
                request_id=None,
            )

    def sweep(self, now: float) -> None:
        """Forgets what nobody went on with in a month: the copies, and the stops their cards are made from."""
        self._ctx.agent_limits.stops.forget_older_than(now - COPIES_KEPT_SECONDS)
        for copy in self.copies.glob("*") if self.copies.is_dir() else ():
            if copy.stat().st_mtime < now - COPIES_KEPT_SECONDS:
                copy.unlink(missing_ok=True)

    # -- a company that keeps its conversations ----------------------------------------------------------------------------------

    async def stays_in_company(self, session_id: str) -> bool:
        """Whether Claude has said for this chat's company that its conversations may not leave."""
        return await self.keeps_its_chats(await self._owner(session_id))

    async def keeps_its_chats(self, owner: Optional[Login]) -> bool:
        if owner is None:
            return False
        return await asyncio.to_thread(self._ctx.accounts.store.setting, _stays(owner)) is not None

    async def is_of_same_company(self, session_id: str, target: AgentAccount) -> bool:
        owner = await self._owner(session_id)
        login = await self._ctx.accounts.login_now(target) if target.kind != SECRET else None
        return owner is not None and login is not None and login.organization_id == owner.organization_id

    async def note_refusal(self, owner: Optional[Login], said: str) -> None:
        """Remembers a refusal that names the company or its rules. Any other is only shown."""
        words = said.lower()
        if owner is not None and any(word in words for word in ("organization", "organisation", "admin", "policy")):
            await asyncio.to_thread(self._ctx.accounts.store.set_setting, _stays(owner), "refused")

    async def _owner(self, session_id: str) -> Optional[Login]:
        try:
            return await self._ctx.login_gate.owner(session_id)
        except (sqlite3.Error, OSError):
            logger.exception("could not tell whose session %r is", session_id)
            return None

    # -- a summary in place of the conversation ----------------------------------------------------------------------------------

    async def seed_message(self, source: _Source, stop: Optional[Stop]) -> str:
        """The new session's first message when the conversation does not go along: what the session was about, and the
        uncommitted changes. What it was about is only known for a Claude session, read from its transcript; a Codex
        session keeps none here. Nothing missing is a reason to fail the handover."""
        about = f"## Summary\n{_NO_SUMMARY}"
        if source.agent == CLAUDE:
            events = await asyncio.to_thread(
                history.read_session_history, source.session_id, str(self._ctx.observe_adapter.projects_dir)
            )
            if events:
                api_client = digest.get_api_client() if self._ctx.config.digest_use_api else None
                run = await self._ctx.claude_run_for(source.session_id)
                summary = None
                if api_client is not None or run is not None:
                    summary = await digest.generate_digest(events, api_client=api_client, **digest_args(run))
                about = f"## Summary\n{summary}" if summary else session_in_its_own_words(events)
        diff_text = await compose_diff(source.cwd)
        what_now = f"This is because {_WHY[stop.kind]}. {_GO_ON}" if stop is not None else _AT_REST
        return (
            f"You're picking up a session handed off from {AGENT_NAMES[source.agent]}. {what_now}\n\n"
            f"{about}\n\n"
            f"## Uncommitted changes\n{diff_text}"
        )


@dataclass(frozen=True)
class HandedOver:
    """What a new session is started from."""

    origin: str
    # The conversation to begin with: a copy of Claude's transcript, or what Codex calls its own. Neither when only a
    # summary goes along.
    copy: Optional[Path] = None
    thread_id: Optional[str] = None


async def compose_diff(cwd: str) -> str:
    """The uncommitted changes, or why there are none to show. When they are too many, the list of files stands in:
    half a diff would leave the other agent guessing."""
    try:
        status = await asyncio.to_thread(git_status.get_status, cwd)
    except (OSError, subprocess.TimeoutExpired):  # git_status.GitFailed, or the folder is gone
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
        if total_chars > MAX_DIFF_CHARS:
            file_list = "\n".join(f"- {p}" for p in changed_paths)
            return (
                f"{len(changed_paths)} changed file(s) - diff omitted, total size exceeds "
                f"the {MAX_DIFF_CHARS}-character handoff cap:\n{file_list}"
            )
        chunks.append(chunk)
    return "\n".join(chunks)


def session_in_its_own_words(events: list[dict[str, Any]]) -> str:
    """What stands in for a summary nobody could write: Claude writes it, and the handover is often made because
    Claude is at its limit. The user's last request matters most, so it is not left to the notes to include."""
    request = digest.last_request(events, max_chars=_MAX_REQUEST_CHARS)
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
    return "\n\n".join(parts) or f"## Summary\n{_NO_SUMMARY}"


def _stays(owner: Login) -> str:
    return f"stays:{owner.organization_id}"


def _text(value: Any) -> Optional[str]:
    return value if isinstance(value, str) and value else None
