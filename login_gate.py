"""Asks before a chat goes on with another account.

The computer's login changes whenever someone signs in in VS Code or a terminal, and Claude Code then sends a chat that
another account started to the new one without a word (login_identity.py). A message for such a chat is held here, the
phone gets a question that names both accounts, and the answer decides. The question is an ordinary one of the kind
Claude asks itself, so every version of the phone app can show it, and it notifies like one.

What is held is only in memory. A restart closes the question like any other request that was open (open_turns.py) and
tells the person to send the message again.
"""
from __future__ import annotations

import asyncio
import logging
import sqlite3
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Optional
from uuid import uuid4

from . import history, login_identity, session_registry
from .actions.sessions import accept_message
from .agent_accounts import CLAUDE, FOLDER, OWN, AgentAccount
from .login_identity import Login
from .session_registry import SessionRecord

logger = logging.getLogger(__name__)

# The actions that make Claude read the conversation.
SENDING_KINDS = frozenset({"send_message", "compact"})

GO_ON = "Go on"
NOT_NOW = "Not now"
_TOOL = "AskUserQuestion"


@dataclass(frozen=True)
class Standing:
    """How a session's account and login stand at one moment."""

    # None when its account was removed.
    account: Optional[AgentAccount]
    # Whose the chat is: what it last went out on, else who started it. None when neither is known, and for a session
    # that nobody has written to.
    owner: Optional[Login]
    # Who that account is signed in as now. None when nobody is, or when no login is used.
    login: Optional[Login]

    @property
    def moves_unasked(self) -> bool:
        return self.owner is not None and self.login is not None and not self.owner.same_as(self.login)


@dataclass
class _Held:
    kind: str
    send: Callable[[Any], Awaitable[None]]


@dataclass
class _Question:
    request_id: str
    # The account it named. A yes counts for this one only.
    login: Login
    held: list[_Held] = field(default_factory=list)


class LoginGate:
    def __init__(self, ctx: Any) -> None:
        self._ctx = ctx
        self._open: dict[str, _Question] = {}
        # What each session last went out on, once known to this run. The registry has it for the next one.
        self._ran_on: dict[str, Login] = {}
        # The login a message was let through on, until it has gone out.
        self._let_through: dict[str, Login] = {}
        # Never removed: one small lock per session, as for its resume.
        self._locks: dict[str, asyncio.Lock] = {}

    def _lock(self, session_id: str) -> asyncio.Lock:
        return self._locks.setdefault(session_id, asyncio.Lock())

    async def holds(self, ws: Any, session_id: str, action: dict[str, Any]) -> bool:
        """Whether this message waits for an answer now, or was one that cannot be sent at all. False lets it go on its
        usual way, after which `went_out` is to be called."""
        async with self._lock(session_id):
            saved = await self._saved(session_id)
            now = await self._standing(session_id, saved)
            # Before every message, because Claude Code goes on in an open session with whoever the account's folder is
            # signed in as at that moment.
            refusal = await self._ctx.accounts.refusal(now.account)
            if refusal is not None:
                await self._ctx.report_cannot_go_on(ws, session_id, action, refusal)
                return True
            now = await self._move_to(session_id, saved, now)
            question = self._open.get(session_id)
            if now.moves_unasked:
                held = await self._take(ws, session_id, action)
                if held is None:
                    return True
                if question is None:
                    question = await self._ask(ws, session_id, now)
                question.held.append(held)
                return True
            if question is not None:
                # Somebody signed in to the first account again, or added it.
                del self._open[session_id]
                await self._resolve(ws, session_id, question, "allow", "No longer needed")
                await self._send(ws, session_id, question.held)
            if now.login is not None:
                self._let_through[session_id] = now.login
            return False

    async def went_out(self, session_id: str) -> None:
        login = self._let_through.pop(session_id, None)
        if login is not None:
            await self._remember(session_id, login)

    async def may_read(self, session_id: str) -> bool:
        """Whether the session's account may be given this chat without asking: for a summary, or to count its size."""
        now = await self.standing(session_id)
        return now.account is not None and not now.moves_unasked

    async def standing(self, session_id: str) -> Standing:
        """How this session's account and login stand now."""
        return await self._standing(session_id, await self._saved(session_id))

    async def account_of(self, session_id: str, saved: Optional[SessionRecord]) -> Optional[AgentAccount]:
        """The account a session goes on with, None when it was removed."""
        return (await self._standing(session_id, saved)).account

    async def owner(self, session_id: str) -> Optional[Login]:
        """Whose this chat is, None when that is not known."""
        return await self._owner(session_id, await self._saved(session_id))

    def asks(self, session_id: str, request_id: Any) -> bool:
        question = self._open.get(session_id)
        return question is not None and question.request_id == request_id

    async def answer(self, ws: Any, session_id: str, action: dict[str, Any]) -> None:
        async with self._lock(session_id):
            question = self._open.get(session_id)
            if question is None or question.request_id != action.get("request_id"):
                return  # answered from another phone a moment ago
            del self._open[session_id]
            said = action.get("message")
            yes = action.get("decision") == "allow" and isinstance(said, str) and said.strip() == GO_ON
            await self._resolve(ws, session_id, question, "allow" if yes else "deny", GO_ON if yes else NOT_NOW)
            saved = await self._saved(session_id)
            now = await self._move_to(session_id, saved, await self._standing(session_id, saved))
            if not yes:
                await self._ctx.tell_of_session(ws, session_id, "error", message=_not_sent(now.owner))
                return
            if now.moves_unasked and now.login is not None and not now.login.same_as(question.login):
                (await self._ask(ws, session_id, now)).held = question.held
                return
            # A new process reads the login anew. One that is at work goes on: Claude Code has moved it by itself.
            await self._ctx.sdk_adapter.let_go_if_idle(session_id)
            if now.login is not None:
                self._ran_on[session_id] = now.login
            await self._send(ws, session_id, question.held)
            if now.login is not None:
                await self._remember(session_id, now.login)

    async def forget(self, ws: Any, session_id: str) -> None:
        """The person ends the session: nothing is sent any more."""
        async with self._lock(session_id):
            question = self._open.pop(session_id, None)
            if question is not None:
                await self._resolve(ws, session_id, question, "deny", "Session ended before this was answered")

    # ------------------------------------------------------------------------------------------------------------

    async def _saved(self, session_id: str) -> Optional[SessionRecord]:
        try:
            async with self._ctx._session_registry_lock:
                return await asyncio.to_thread(
                    session_registry.get_session, session_id, self._ctx.session_registry_path
                )
        except (sqlite3.Error, OSError):
            # A resume, which needs the same row, is then refused by itself.
            logger.exception("could not read which account session %r runs on", session_id)
            return None

    async def _standing(self, session_id: str, saved: Optional[SessionRecord]) -> Standing:
        accounts = self._ctx.accounts
        account = await asyncio.to_thread(accounts.of_row, saved)
        return await self.standing_with(session_id, account, await self._owner(session_id, saved))

    async def standing_with(
        self, session_id: str, account: Optional[AgentAccount], owner: Optional[Login]
    ) -> Standing:
        """The same for an account and an owner that are known already."""
        accounts = self._ctx.accounts
        if account is None:
            return Standing(None, owner, None)
        now = Standing(account, owner, await self._login_now(session_id, account, owner))
        if account.kind != OWN or not now.moves_unasked or owner is None:
            return now
        # When the account the chat belongs to was added, it goes on there and there is nothing to ask, whoever the
        # computer is signed in to.
        added = await asyncio.to_thread(accounts.with_login, owner, account.agent)
        if added is None or not (await accounts.state(added)).usable:
            return now
        return Standing(added, owner, await accounts.login_now(added))

    async def _login_now(self, session_id: str, account: AgentAccount, owner: Optional[Login]) -> Optional[Login]:
        codex = self._ctx.codex_adapter
        if account.agent == CLAUDE or not codex.is_active(session_id):
            return await self._ctx.accounts.login_now(account)
        # An open Codex keeps the login it was started with, and can say itself whose that is.
        return owner or await self._ctx.accounts.login_now(account, codex.client_of(session_id))

    async def _owner(self, session_id: str, saved: Optional[SessionRecord]) -> Optional[Login]:
        if session_id in self._ran_on:
            return self._ran_on[session_id]
        if saved is not None and (saved.status == "ended" or saved.has_messages is False):
            return None
        owner = Login.from_json(saved.login) if saved is not None else None
        if owner is None and (saved is None or saved.agent == CLAUDE):
            owner = await asyncio.to_thread(self._owner_by_transcript, session_id)
        if owner is not None:
            self._ran_on[session_id] = owner
        return owner

    async def _move_to(self, session_id: str, saved: Optional[SessionRecord], now: Standing) -> Standing:
        """Moves a session of the computer's login to the added account that `_standing` found for it. One at work
        cannot be moved: its process has the computer's new login already, so that is what counts."""
        if saved is None or now.account is None or now.account.kind != FOLDER or saved.account == now.account.id:
            return now
        await self._ctx.sdk_adapter.let_go_if_idle(session_id)
        if self._ctx.sdk_adapter.is_active(session_id):
            own = self._ctx.accounts.own(now.account.agent)
            return Standing(own, now.owner, await self._ctx.accounts.login_now(own))
        async with self._ctx._session_registry_lock:
            await asyncio.to_thread(
                session_registry.set_account, session_id, now.account.id, self._ctx.session_registry_path
            )
        return now

    def _owner_by_transcript(self, session_id: str) -> Optional[Login]:
        transcript = history.find_transcript(session_id, str(self._ctx.observe_adapter.projects_dir))
        return login_identity.owner_of_chat(transcript) if transcript is not None else None

    async def _remember(self, session_id: str, login: Login) -> None:
        self._ran_on[session_id] = login
        try:
            async with self._ctx._session_registry_lock:
                await asyncio.to_thread(
                    session_registry.set_login, session_id, login.to_json(), self._ctx.session_registry_path
                )
        except (sqlite3.Error, OSError):
            logger.exception("could not record which account session %r runs on", session_id)

    async def _take(self, ws: Any, session_id: str, action: dict[str, Any]) -> Optional[_Held]:
        """The message as it will be sent. The phone is told now that it has arrived, or it would send it again and
        then call it failed. None when there is nothing to hold: files are missing, or it is here already."""
        if action.get("kind") == "compact":
            return _Held("compact", lambda adapter: adapter.compact(session_id))
        message, rejected = await accept_message(self._ctx, session_id, action)
        if message is None:
            await self._ctx.tell_of_session(ws, session_id, "action_rejected", **rejected)
            return None
        await message.note_delivered(self._ctx)
        await self._ctx.tell_of_session(ws, session_id, "user_message", **message.echo())
        return _Held(
            "send_message",
            lambda adapter: adapter.send_message(session_id, message.text, attachments=message.files, echo=False),
        )

    async def _ask(self, ws: Any, session_id: str, now: Standing) -> _Question:
        assert now.owner is not None and now.login is not None
        question = self._open[session_id] = _Question(str(uuid4()), now.login)
        asked = {"questions": [_question(now.owner, now.login)]}
        # The call the request belongs to comes first, as from Claude: the phone draws the options from it.
        await self._ctx.tell_of_session(
            ws, session_id, "tool_call", tool=_TOOL, input=asked, tool_use_id=question.request_id
        )
        await self._ctx.tell_of_session(
            ws,
            session_id,
            "permission_request",
            request_id=question.request_id,
            tool=_TOOL,
            input=asked,
            rule_eligible=False,
        )
        return question

    async def _resolve(self, ws: Any, session_id: str, question: _Question, decision: str, message: str) -> None:
        await self._ctx.tell_of_session(
            ws, session_id, "permission_resolved", request_id=question.request_id, decision=decision, message=message
        )

    async def _send(self, ws: Any, session_id: str, held: list[_Held]) -> None:
        for one in held:
            adapter = await self._ctx._resolve_session_adapter(one.kind, session_id)
            try:
                if adapter is None:
                    raise RuntimeError("the session could not be brought back")
                await one.send(adapter)
            except Exception:
                logger.exception("a message that waited for an answer could not be sent to session %r", session_id)
                await self._ctx.tell_of_session(
                    ws, session_id, "error", message="Your message could not be sent. Please send it again."
                )
                return


def _names(owner: Login, login: Login) -> tuple[Optional[str], str]:
    """What to call the two. A transcript has no address, and the same name twice would say nothing."""
    now = login.name or "another account"
    before = owner.name if owner.name != now else None
    return before, now


def _question(owner: Login, login: Login) -> dict[str, Any]:
    before, now = _names(owner, login)
    ran_on = f"This chat runs on {before}." if before else "This chat was started with another account."
    back = f"sign in to {before} again" if before else "sign in to that account again"
    return {
        "question": f"{ran_on} Your computer is now signed in to {now}. Go on with {now}?",
        "header": "Account",
        "multiSelect": False,
        "options": [
            {"label": GO_ON, "description": f"The whole conversation goes to {now}."},
            {"label": NOT_NOW, "description": f"Nothing is sent. To go on as before, {back} on your computer."},
        ],
    }


def _not_sent(owner: Optional[Login]) -> str:
    account = owner.name if owner is not None and owner.name else "the account this chat was started with"
    return f"Your message was not sent. To go on with {account}, sign in to it again on your computer."
