"""Goes on from the phone with a chat of another program on this computer (a terminal, VS Code, the desktop app), or with
one that is over.

It is always a new chat that begins with a copy of the conversation; the copying is the handover's (handover.py). Claude
Code goes on with a chat by adding to its transcript, and when two programs do that to one transcript it splits, so that
whoever opens the chat next sees only one half. That is also why a message for such a chat is refused here: sending it
would take the chat over under its own id.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import sqlite3
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic
from typing import Any, Optional

from . import account_folders, history, limit_stops, open_chats, program_options, session_registry
from .actions.common import _redact_secrets, requester_of
from .actions.projects import _withheld
from .actions.sessions import _start_failure_reason, accept_message
from .adapters.cli_support import SessionStartError
from .adapters.codex_adapter import CodexCannotAsk, CodexThreadGone
from .adapters.codex_approvals import ASK_ME
from .agent_accounts import CLAUDE, CODEX, AgentAccount
from .handover import HandedOver
from .limit_stops import LimitStop
from .login_gate import _names, _question
from .login_identity import ChatOwners, Login
from .session_accounts import AccountUnusable
from .session_registry import SessionRecord

logger = logging.getLogger(__name__)

# What the phone can do about a chat that was not continued, beside the codes of session_accounts.
AT_WORK = "at_work"
OTHER_ACCOUNT = "other_account"
HIDDEN = "hidden"
NOT_AVAILABLE = "not_available"

# More than anybody continues before the phone has its answers.
ANSWERS_KEPT = 200
# How long a check may repeat that an account cannot be used. Finding out starts Claude Code, and the phone checks every
# few seconds.
REFUSAL_SECONDS = 60.0

_FAILED = "This chat could not be continued on your computer. Try again."
_AT_WORK = "Claude is at work in this chat on your computer. You can continue here when it has finished."
_CODEX_AT_WORK = "Codex is at work in this chat on your computer. You can continue here when it has finished."
_CODEX = "This Codex chat can't be continued from the phone."
_NOTHING_SAID = "There is no conversation in this chat that could be continued."
_HIDDEN = "This chat is older than the free plan shows. With Pro you can continue it."
_NO_FOLDER = "The folder of this chat is no longer on your computer."
_COMPANY = "The company this chat belongs to does not allow it to go to another account."
_ELSEWHERE = (
    "This chat was started in another program on your computer. To go on with it from the phone, use \u201cContinue here\u201d."
)


class CannotContinue(Exception):
    """Nothing was started. The text is for the person."""

    def __init__(self, text: str, code: Optional[str] = None, **more: Any) -> None:
        super().__init__(text)
        self.code = code
        self.more = more


@dataclass(frozen=True)
class _Chat:
    """What the new chat is started with."""

    agent: str
    account: AgentAccount
    # Whose the conversation is, None when it does not say.
    owner: Optional[Login]
    cwd: str
    model: Optional[str]
    permission_mode: Optional[str]
    # Whether the phone lists the old chat as a session, and so can open it as what it is.
    is_listed: bool
    sandbox: Optional[str] = None
    codex: Optional["_CodexChat"] = None
    # The old chat was started with options that the new one does not have (program_options.py).
    has_own_options: bool = False


@dataclass(frozen=True)
class _CodexChat:
    transcript: Path
    # What Codex calls the conversation, which it copies itself.
    thread_id: str
    cwd: Optional[str]


class ContinuedSessions:
    def __init__(self, ctx: Any) -> None:
        self._ctx = ctx
        # (session_id, client_request_id) -> the new chat, for a tap that arrives twice.
        self._done: OrderedDict[tuple[str, str], str] = OrderedDict()
        self._owners = ChatOwners()
        # The account -> when it was refused, who was signed in to it then, and the refusal's text and code.
        self._refused: dict[str, tuple[float, Optional[Login], str, str]] = {}

    # -- the action ------------------------------------------------------------------------------------------------------

    async def on_continue(self, ws: Any, session_id: str, action: dict[str, Any]) -> None:
        """With `check: true` it only says whether a tap would work now. Answered in every case: the phone waits."""
        said: dict[str, Any] = {"client_request_id": action.get("client_request_id"), "session_id": session_id}
        try:
            if action.get("check") is True:
                await self._look(session_id, action, checking=True)
                said["ready"] = True
            else:
                said["new_session_id"] = await self._continue(ws, session_id, action)
        except CannotContinue as exc:
            said.update(reason=str(exc), code=exc.code, **exc.more)
        except AccountUnusable as exc:
            said.update(reason=str(exc), code=exc.code)
        except Exception:
            logger.exception("continuing session %r failed", session_id)
            said.update(reason=_FAILED, code=None)
        await self._answer(ws, action, said)

    async def _answer(self, ws: Any, action: dict[str, Any], said: dict[str, Any]) -> None:
        ctx = self._ctx
        event = {
            "session_id": "_session_continued",
            "event_id": 0,
            "transient": True,
            **requester_of(action),
            "type": "session_continued",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "data": _redact_secrets(said, ctx._secret_values()),
        }
        # The connection it was asked on may have been replaced in the seconds a start takes.
        await (ctx._connection_for(ws) or ws).send(
            json.dumps({"token": ctx.config.device_token, "type": "event", "event": event})
        )

    async def _continue(self, ws: Any, session_id: str, action: dict[str, Any]) -> str:
        """The id of the chat to open."""
        new_id = await self._continue_once(ws, session_id, action)
        await self._ctx.computer_chats.call_off(session_id)
        return new_id

    async def _continue_once(self, ws: Any, session_id: str, action: dict[str, Any]) -> str:
        ctx = self._ctx
        request_id = action.get("client_request_id")
        key = (session_id, request_id) if isinstance(request_id, str) and request_id else None
        # The handover's own lock: both copy the conversation to the same place first.
        async with ctx.handovers._locks.setdefault(session_id, asyncio.Lock()):
            if key is not None and key in self._done:
                return self._done[key]
            copy = await ctx.computer_chats.copy_at_work(session_id)
            if copy is not None:
                return copy
            chat = await self._look(session_id, action)
            if chat is None:
                return session_id
            # Again, because asking about the account can take seconds: a copy made now would hold half a turn.
            if chat.codex is not None:
                await self._refuse_codex_at_work(chat.codex)
            else:
                await self._refuse_at_work(session_id)
            new_id = await self._start(ws, session_id, chat)
            await ctx.computer_chats.note_continued(session_id, new_id, chat.account.id)
            if key is not None:
                self._done[key] = new_id
                while len(self._done) > ANSWERS_KEPT:
                    self._done.popitem(last=False)
            try:
                await self._introduce(ws, new_id, session_id, chat)
            except Exception:
                # The chat is there and can be written to, so it is not reported as failed.
                logger.exception("could not tell where session %r comes from", new_id)
            return new_id

    # -- a chat that goes on by itself after a limit (computer_chats.py) ---------------------------------------------------

    async def is_known_here(self, session_id: str) -> bool:
        """Whether this companion has run this session itself."""
        saved = await self._saved(session_id)
        return saved is not None or self._is_ours(session_id, None)

    async def is_over(self, session_id: str) -> bool:
        saved = await self._saved(session_id)
        return saved is None or saved.status == "ended"

    async def account_at_stop(self, session_id: str, agent: str, transcript: Path) -> AgentAccount:
        """The account to name for a chat that a limit has stopped, as far as it can be told."""
        accounts = self._ctx.accounts
        if agent == CODEX:
            return accounts.own(CODEX)
        usual = await asyncio.to_thread(accounts.of_row, None)
        owner = await asyncio.to_thread(self._owners.of, transcript)
        standing = await self._ctx.login_gate.standing_with(session_id, usual, owner)
        return standing.account or usual

    async def account_to_go_on_with(self, session_id: str) -> AgentAccount:
        """Raises CannotContinue or AccountUnusable when it cannot go on, also when it would be with another account."""
        chat = await self._look(session_id, {})
        if chat is None:
            raise CannotContinue(_FAILED)
        return chat.account

    async def go_on_by_itself(
        self,
        session_id: str,
        stop: LimitStop,
        still_free: Callable[[], Awaitable[None]],
        note: Callable[[str, AgentAccount], Awaitable[None]],
        *,
        by_itself: bool = True,
    ) -> str:
        """The new chat. It asks as the old one did, or more, by what its transcript says. `still_free` is called at the last
        moment before the start, and raises when the old chat must be left alone after all. `note` is called with the new
        chat and its account while nobody else can copy the old one, and has to be done before somebody could."""
        ctx = self._ctx
        ws = ctx._active_ws
        async with ctx.handovers._locks.setdefault(session_id, asyncio.Lock()):
            chat = await self._look(session_id, {})
            if chat is None:
                raise CannotContinue(_FAILED)
            chat = replace(chat, permission_mode=stop.permission_mode, sandbox=limit_stops.READ_ONLY if chat.codex else None)
            await still_free()
            new_id = await self._start(ws, session_id, chat)
            await note(new_id, chat.account)
        try:
            await self._introduce(ws, new_id, session_id, chat, by_itself=by_itself)
        except Exception:
            logger.exception("could not tell where session %r comes from", new_id)
        return new_id

    # -- whether it can be continued -------------------------------------------------------------------------------------

    async def _look(self, session_id: str, action: dict[str, Any], *, checking: bool = False) -> Optional[_Chat]:
        """None when this companion has the chat itself. Raises CannotContinue or AccountUnusable when it cannot go on.
        Nothing is changed, and what takes long is done once for each chat: the phone asks this again and again."""
        ctx = self._ctx
        saved = await self._saved(session_id)
        if self._is_ours(session_id, saved):
            return None
        agent = saved.agent if saved is not None else ctx.observe_adapter.get_agent(session_id)
        # One that nobody watches any more, because it has been quiet for hours, can still wait for its limit.
        stopped = await asyncio.to_thread(ctx.computer_chats.store.get, session_id)
        if agent == CODEX or (stopped is not None and stopped.agent == CODEX):
            return await self._look_at_codex(session_id)
        projects_dir = str(ctx.observe_adapter.projects_dir)
        transcript = await asyncio.to_thread(history.find_transcript, session_id, projects_dir)
        if transcript is None or not await asyncio.to_thread(history.has_conversation, transcript):
            raise CannotContinue(_NOTHING_SAID, NOT_AVAILABLE)
        if await _withheld(ctx, session_id, projects_dir):
            raise CannotContinue(_HIDDEN, HIDDEN)
        await self._refuse_at_work(session_id)
        cwd = await asyncio.to_thread(history.find_transcript_cwd, session_id, projects_dir)
        if cwd is None or not os.path.isdir(cwd):
            raise CannotContinue(_NO_FOLDER)
        account, owner = await self._account(session_id, saved, transcript, action.get("go_on_with"), checking)
        options = None
        if saved is None and not checking:
            options = await asyncio.to_thread(ctx.computer_chats.options_of, session_id, CLAUDE, transcript)
        return _Chat(
            CLAUDE,
            account,
            owner,
            cwd,
            saved.model if saved is not None else None,
            # Not what the person has set as usual: what the old chat was allowed to do is not known here.
            saved.permission_mode if saved is not None else ASK_ME,
            saved is not None or stopped is not None or session_id in ctx.observe_adapter.discover_sessions(),
            has_own_options=options == program_options.OWN,
        )

    async def _look_at_codex(self, session_id: str) -> _Chat:
        ctx = self._ctx
        chat = await self._codex_chat(session_id)
        if chat is None:
            raise CannotContinue(_CODEX, NOT_AVAILABLE)
        await self._refuse_codex_at_work(chat)
        if chat.cwd is None or not os.path.isdir(chat.cwd):
            raise CannotContinue(_NO_FOLDER)
        options = await asyncio.to_thread(ctx.computer_chats.options_of, session_id, CODEX, chat.transcript)
        sandbox = limit_stops.READ_ONLY
        if options == program_options.PLAIN:
            sandbox = await asyncio.to_thread(limit_stops.codex_sandbox, chat.transcript)
        # A Codex in a terminal runs on the computer's own login. Whose that was at the time its transcript does not say.
        # The phone lists every such chat: past ones of Codex are not shown.
        return _Chat(
            CODEX, ctx.accounts.own(CODEX), None, chat.cwd, None, ASK_ME, True, sandbox, chat,
            has_own_options=options == program_options.OWN,
        )

    async def _codex_chat(self, session_id: str) -> Optional[_CodexChat]:
        """Only one of a terminal, which is the only kind of Codex's that this was tried with."""
        ctx = self._ctx
        # One that nobody watches any more, because it has been quiet for hours, can still wait for its limit.
        stopped = await asyncio.to_thread(ctx.computer_chats.store.get, session_id)
        known = {watched_id: path for watched_id, path, _ in ctx.observe_adapter.transcripts()}
        transcript = known.get(session_id, Path(stopped.path) if stopped is not None else None)
        try:
            thread = await asyncio.to_thread(limit_stops.codex_thread, transcript) if transcript is not None else None
        except OSError:
            thread = None
        return _CodexChat(transcript, *thread) if transcript is not None and thread is not None else None

    async def _refuse_codex_at_work(self, chat: _CodexChat) -> None:
        def is_at_work() -> bool:
            # A turn that never ended is what a terminal leaves that was closed in the middle of one.
            return limit_stops.codex_is_in_a_turn(chat.transcript) and open_chats.holders(str(chat.transcript)) != []

        if await asyncio.to_thread(is_at_work):
            raise CannotContinue(_CODEX_AT_WORK, AT_WORK)

    async def _saved(self, session_id: str) -> Optional[SessionRecord]:
        async with self._ctx._session_registry_lock:
            return await asyncio.to_thread(
                session_registry.get_session, session_id, self._ctx.session_registry_path
            )

    def _is_ours(self, session_id: str, saved: Optional[SessionRecord]) -> bool:
        """The registry goes first: a session is ended there before its process is gone."""
        if saved is not None:
            return saved.status == "active"
        return bool(self._ctx.sdk_adapter.is_active(session_id) or self._ctx.codex_adapter.is_active(session_id))

    async def _refuse_at_work(self, session_id: str) -> None:
        if any(chat.at_work for chat in await asyncio.to_thread(self._open_in, session_id)):
            raise CannotContinue(_AT_WORK, AT_WORK)

    def _open_in(self, session_id: str) -> list[open_chats.OpenChat]:
        """A terminal can be signed in to an added account as well, and Claude Code then keeps its records there."""
        added = (account.folder for account in self._ctx.accounts.store.added(CLAUDE) if account.folder is not None)
        return open_chats.find(session_id, [account_folders.usual_dir(CLAUDE), *added])

    async def _account(
        self, session_id: str, saved: Optional[SessionRecord], transcript: Path, agreed_to: Any, checking: bool
    ) -> tuple[AgentAccount, Optional[Login]]:
        """The account the new chat runs on, and whose the conversation is."""
        ctx = self._ctx
        # Not asked of the login gate. For it a session that was ended belongs to nobody, and what it has once read in a
        # transcript it keeps, while the other program may have gone on with another account since.
        owner = Login.from_json(saved.login) if saved is not None else None
        if owner is None:
            owner = await asyncio.to_thread(self._owners.of, transcript)
        now = await ctx.login_gate.standing_with(
            session_id, await asyncio.to_thread(ctx.accounts.of_row, saved), owner
        )
        await self._refuse_unusable(now.account, checking)
        assert now.account is not None
        if (
            owner is not None
            and (now.login is None or now.login.organization_id != owner.organization_id)
            and await ctx.handovers.keeps_its_chats(owner)
        ):
            raise CannotContinue(_COMPANY)
        if now.moves_unasked and now.login is not None and agreed_to != _named(now.login):
            raise CannotContinue(
                _question(now.owner, now.login)["question"],
                OTHER_ACCOUNT,
                asks_for=_named(now.login),
                account_name=_names(now.owner, now.login)[1],
            )
        return now.account, owner

    async def _refuse_unusable(self, account: Optional[AgentAccount], checking: bool) -> None:
        accounts = self._ctx.accounts
        login = await asyncio.to_thread(accounts.login, account) if account is not None else None
        known = self._refused.get(account.id) if account is not None else None
        # A new sign-in counts at once.
        if checking and known is not None and monotonic() - known[0] < REFUSAL_SECONDS and known[1] == login:
            raise AccountUnusable(known[2], known[3])
        refusal = await accounts.refusal(account)
        if refusal is None:
            return
        if account is not None:
            self._refused[account.id] = (monotonic(), login, str(refusal), refusal.code)
        raise refusal

    # -- the new chat ------------------------------------------------------------------------------------------------------

    async def _start(self, ws: Any, session_id: str, chat: _Chat) -> str:
        return await (self._start_codex if chat.codex is not None else self._start_claude)(ws, session_id, chat)

    async def _start_codex(self, ws: Any, session_id: str, chat: _Chat) -> str:
        assert chat.codex is not None
        try:
            return await self._ctx._start_session_for_agent(
                ws,
                CODEX,
                cwd=chat.cwd,
                account=chat.account,
                permission_mode=chat.permission_mode,
                sandbox=chat.sandbox,
                handed_over=HandedOver(origin=session_id, thread_id=chat.codex.thread_id),
            )
        except AccountUnusable:
            raise
        except CodexThreadGone:
            raise CannotContinue("Codex no longer has this conversation on your computer.") from None
        except CodexCannotAsk as exc:
            raise CannotContinue(str(exc)) from None
        except Exception as exc:
            logger.exception("continuing session %r started nothing", session_id)
            raise CannotContinue(await asyncio.to_thread(_start_failure_reason, exc, CODEX, chat.cwd)) from None

    async def _start_claude(self, ws: Any, session_id: str, chat: _Chat) -> str:
        ctx = self._ctx
        copy = await asyncio.to_thread(ctx.handovers._copy, session_id)
        if copy is None:
            raise CannotContinue(_FAILED)
        try:
            return await ctx._start_session_for_agent(
                ws,
                CLAUDE,
                cwd=chat.cwd,
                account=chat.account,
                model=chat.model,
                permission_mode=chat.permission_mode,
                handed_over=HandedOver(origin=session_id, copy=copy),
            )
        except AccountUnusable:
            raise
        except SessionStartError as exc:
            await ctx.handovers.note_refusal(chat.owner, exc.said)
            raise CannotContinue(f"Claude Code did not take the conversation: {exc.said}") from None
        except Exception as exc:
            logger.exception("continuing session %r started nothing", session_id)
            raise CannotContinue(await asyncio.to_thread(_start_failure_reason, exc, CLAUDE, chat.cwd)) from None
        finally:
            # Taken along by now, or not needed.
            await asyncio.to_thread(copy.unlink, True)

    async def _introduce(
        self, ws: Any, new_id: str, session_id: str, chat: _Chat, *, by_itself: bool = False
    ) -> None:
        """The new chat says where it comes from, as one that was handed over does. It names no account, because the chat
        has not moved between two. And it leads back to the old chat only when the phone knows that one as a session: it
        would take any other for one of its own, with a message field that writes into the original."""
        ctx = self._ctx
        missing = None
        if chat.model is not None and not await ctx.sdk_adapter.offers_model(new_id, chat.model):
            missing = chat.model
            await ctx.use_default_model(new_id)
        await ctx.tell_of_session(
            ws,
            new_id,
            "continued_from",
            origin_session_id=session_id if chat.is_listed else None,
            agent=chat.agent,
            account_id=None,
            account_name=None,
            takes="conversation",
            missing_model=missing,
            **({"by_itself": True} if by_itself else {}),
            **({"own_options": True} if chat.has_own_options else {}),
        )

    # -- a chat of another program is left alone -----------------------------------------------------------------------------

    async def belongs_elsewhere(self, session_id: str) -> bool:
        """Whether another program has this chat, so that it must not be taken over under its own id. False for one this
        companion has run, and for one that nobody has open."""
        ctx = self._ctx
        if ctx._adapter_for(session_id, include_observed=False) is not None:
            return False
        try:
            if await self._saved(session_id) is not None:
                return False
        except (sqlite3.Error, OSError):
            # Without the registry the daemon resumes nothing, and says so itself.
            return False
        if session_id in ctx.observe_adapter.discover_sessions() or await ctx.computer_chats.has(session_id):
            return True
        return bool(await asyncio.to_thread(self._open_in, session_id))

    async def refuses(self, ws: Any, session_id: str, action: dict[str, Any]) -> bool:
        """Answers something that Claude would have to read in a chat of another program. False lets it go on."""
        if not await self.belongs_elsewhere(session_id):
            return False
        ctx = self._ctx
        is_codex = ctx.observe_adapter.get_agent(session_id) == CODEX
        why = _CODEX if is_codex and await self._codex_chat(session_id) is None else _ELSEWHERE
        if action.get("kind") == "send_message":
            message, rejected = await accept_message(ctx, session_id, action)
            if message is None:
                await ctx.tell_of_session(ws, session_id, "action_rejected", **rejected)
                return True
            # Confirmed before it is refused, or the phone would send it again and again.
            await message.note_delivered(ctx)
            await ctx.tell_of_session(ws, session_id, "user_message", **message.echo())
            why = f"Your message was not sent. {why}"
        await ctx.tell_of_session(ws, session_id, "error", message=why)
        return True


def _named(login: Login) -> str:
    """What the phone sends back when the person agrees to this login, and to no other."""
    return f"{login.account_id}/{login.organization_id}"
