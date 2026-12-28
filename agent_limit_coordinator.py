"""Decides what a session can go on with when its account is near or at a usage limit, or signed out.

A limit belongs to an account, so its warning is told to every open session of that account and answered once for all of
them. Being stopped by one belongs to the session: its work is unfinished, and it keeps its card until it goes on.

What the card offers is worked out here (`card`) and sent with the accounts (accounts_view.py), because it changes with
them: another account signs in, a limit resets. The session itself only gets an event that says that there is a card. An
older phone draws its own from that event, for going on with the other agent.
"""
from __future__ import annotations

import asyncio
import logging
import sqlite3
import time
from collections.abc import Callable, Coroutine
from datetime import datetime, timezone
from typing import Any, Optional

from . import account_state
from .adapters.base import AdapterProtocol
from .adapters.codex_adapter import HARD_LIMIT
from .agent_accounts import CLAUDE, CODEX, FOLDER, SECRET, AgentAccount
from .agent_usage import UsageQuestions
from .limit_book import ALLOWED, OTHER_MODEL, REJECTED, WARNING, LimitBook, Window, family_of, windows_of_reading
from .stops import HANDOVER, LIMIT, SIGNED_OUT, Stop, StopLimit, Stops

logger = logging.getLogger(__name__)

# The stages of a card.
NEAR = "near"
# No warning comes this early, whatever the exact threshold is, which the services do not say.
SURELY_NOT_NEAR_PERCENT = 50.0
STOPPED = "stopped"
# What stopped the session is over, and it can go on where it is.
OVER = "over"
HANDING_OVER = "handing_over"
HANDED_OVER = "handed_over"

# What goes along to the account that takes over.
CONVERSATION = "conversation"
SUMMARY = "summary"


class AgentLimitCoordinator:
    def __init__(self, ctx: Any, clock: Callable[[], float] = time.time) -> None:
        self._ctx = ctx
        self._clock = clock
        self.book = LimitBook(clock)
        self.usage = UsageQuestions(ctx, self.book, clock)
        self.stops = Stops(ctx.session_registry_path, clock)
        # session_id -> its account, and whose that was when it last went out.
        self._accounts: dict[str, AgentAccount] = {}
        self._who: dict[str, str] = {}
        # (who, rate_limit_type) -> the status that raised or last escalated the warning that is out.
        self._offers: dict[tuple[str, str], str] = {}
        # (who, rate_limit_type) -> how a phone answered it. No new one until the window starts over.
        self._answered: dict[tuple[str, str], str] = {}
        self._latest_status: dict[tuple[str, str], str] = {}
        # (who, rate_limit_type) -> the last reset time that had passed when it was read. Later readings can still carry
        # it, and only the first of them means that the window has started over.
        self._passed_resets: dict[tuple[str, str], Any] = {}
        # Stops whose end the phone has been told.
        self._told_over: set[str] = set()
        # Held so that work in progress is not garbage-collected before it is done.
        self._tasks: set[asyncio.Task] = set()
        # The last of them for each session, while it is not done.
        self._latest: dict[str, asyncio.Task] = {}

    # -- what the daemon tells -------------------------------------------------------------------------------------------

    def agent_for_adapter(self, adapter: Any) -> Optional[str]:
        """The agent an adapter's readings and offers are about. None for the watched sessions' adapter, which never
        reports usage."""
        if adapter is self._ctx.sdk_adapter:
            return CLAUDE
        if adapter is self._ctx.codex_adapter:
            return CODEX
        return None

    def note_session(self, session_id: str, account: AgentAccount) -> None:
        """This session runs on this account from now on."""
        self._accounts[session_id] = account
        self._who[session_id] = self._ctx.accounts.who(account)

    def handle_rate_limit_reading(self, session_id: str, agent: str, data: dict[str, Any]) -> None:
        """Raises, escalates or clears the warning for one real "rate_limit" reading. Never call it with an estimate,
        which looks the same here: a guess must not raise an offer."""
        who = self._who_of(session_id, agent)
        self.book.note(who, windows_of_reading(data, self._clock()))
        window_type, status = data.get("rate_limit_type"), data.get("status")
        if not window_type or not status:
            return  # the CLI may leave either out
        key = (who, window_type)
        self._latest_status[key] = status
        resets_at = data.get("resets_at")
        has_reset = _is_past(resets_at, self._clock()) and self._passed_resets.get(key) != resets_at
        if has_reset:
            self._passed_resets[key] = resets_at
        if status == ALLOWED or has_reset:
            self._clear(key)
            if status == ALLOWED:
                self._note_codex_works_again(who, agent)
                return
            # The new window can be near its limit already, so this reading is still looked at below.
        if status not in (WARNING, REJECTED):
            return  # an unrecognized/future status value - fail closed, no offer
        if key in self._answered:
            return
        current = self._offers.get(key)
        if current == status or current == REJECTED:
            # Nothing new, or a softer reading after "rejected", which says nothing until the window resets.
            return
        self._offers[key] = status
        self._spawn(self._warn(key))

    def note_stopped(self, session_id: str, kind: str) -> None:
        """A turn of this session ended because of its account: LIMIT or SIGNED_OUT."""
        self._spawn(self._note_stopped(session_id, kind), session_id)

    def note_answer(self, session_id: str) -> None:
        """The agent has answered in this session, so nothing stops it."""
        self._spawn(self._note_answer(session_id), session_id)

    def note_turn_over(self, session_id: str) -> None:
        """A turn has ended, and not because of the account."""
        self._spawn(self._note_turn_over(session_id), session_id)

    def note_over(self, session_id: str) -> None:
        """The person ended the session."""
        self._spawn(self._forget_stop(session_id), session_id)
        self._spawn(self._ctx.handovers.note_ended(session_id), session_id)

    # -- what a phone answers ------------------------------------------------------------------------------------------------

    async def resolve_agent_limit_offer(self, adapter: Any, session_id: str, action: dict[str, Any]) -> None:
        """A phone's answer to a card. With a `stop_id` it is about that session's own ("dismiss", or "show" to bring it
        back), else about the warning: "dismiss" for all sessions of the account, or "accept", by which an older phone
        goes on with the other agent."""
        agent = self.agent_for_adapter(adapter) or CLAUDE
        window_type, decision, stop_id = action.get("rate_limit_type"), action.get("decision"), action.get("stop_id")
        if isinstance(stop_id, str) and decision in ("dismiss", "show"):
            stop = await asyncio.to_thread(self.stops.get, stop_id)
            if stop is not None and stop.session_id == session_id:
                await asyncio.to_thread(self.stops.dismiss, stop.id, decision == "dismiss")
                self._ctx.accounts_view.changed()
            return
        if not isinstance(window_type, str) or not window_type or decision not in ("accept", "dismiss"):
            logger.warning("rejected resolve_agent_limit_offer for session %r: %r", session_id, decision)
            return
        if decision == "accept":
            await self._ctx.handovers.accept_other_agent(session_id, agent, window_type)
            return
        self.answer(session_id, agent, window_type, "dismissed")
        stop = await asyncio.to_thread(self.stops.of_session, session_id)
        if stop is not None and any(limit.type == window_type for limit in stop.limits):
            await asyncio.to_thread(self.stops.dismiss, stop.id)
        self._ctx.accounts_view.changed()

    def answer(self, session_id: str, agent: str, window_type: str, resolution: str) -> None:
        """The warning has been answered, for every session of the account."""
        key = (self._who_of(session_id, agent), window_type)
        self._offers.pop(key, None)
        self._answered[key] = resolution
        self._tell_all(key[0], "agent_limit_offer_resolved", rate_limit_type=window_type, resolution=resolution)

    # -- time -----------------------------------------------------------------------------------------------------------------

    async def tick(self) -> None:
        """Called every few seconds. A window can start over while nobody sends anything, and no reading says so."""
        now = self._clock()
        cleared = set()
        for key in list(self._offers):
            window = self.book.window(*key)
            if window is not None and window.is_over(now):
                self._clear(key)
                cleared.add(key)
        changed = bool(cleared)
        for key in list(self._answered):
            window = self.book.window(*key)
            if window is not None and window.is_over(now):
                self._answered.pop(key, None)
        for stop in await asyncio.to_thread(self.stops.all):
            if stop.id not in self._told_over and stop.kind == LIMIT and _is_past(stop.resets_at, now):
                self._told_over.add(stop.id)
                changed = True
                for limit in stop.limits:
                    if (self._who.get(stop.session_id), limit.type) not in cleared:
                        self._tell(
                            stop.session_id, "agent_limit_offer_resolved", rate_limit_type=limit.type, resolution="cleared"
                        )
        if changed:
            self._ctx.accounts_view.changed()

    # -- the card --------------------------------------------------------------------------------------------------------------

    async def cards(self) -> dict[str, dict[str, Any]]:
        """The card of every session that has one."""
        sessions = {stop.session_id for stop in await asyncio.to_thread(self.stops.all)}
        warned = {who for who, _ in self._offers}
        sessions |= {session_id for session_id in self._open_sessions() if self._who.get(session_id) in warned}
        cards = {session_id: await self.card(session_id) for session_id in sorted(sessions)}
        return {session_id: card for session_id, card in cards.items() if card is not None}

    async def card(self, session_id: str) -> Optional[dict[str, Any]]:
        stop = await asyncio.to_thread(self.stops.of_session, session_id)
        account = await self._account_of(session_id, stop)
        if account is None:
            return None
        who = await asyncio.to_thread(self._ctx.accounts.who, account)
        family = family_of(stop.model if stop is not None else self._ctx.sdk_adapter.model_of(session_id))
        if stop is None:
            windows = [
                w
                for w in self.book.windows(who)
                if (who, w.type) in self._offers
                and w.counts_for(family)
                # Asked since, the account itself says that it is far from it: the window started over early.
                and not (w.used_percent is not None and w.used_percent < SURELY_NOT_NEAR_PERCENT)
            ]
            if not windows:
                return None
            card = self._empty_card(NEAR, account, windows)
            await self._add_targets(card, session_id, account, who, family)
            # A warning nobody can act on is only a worry.
            return card if card["ways"] else None
        stage = await self._stage_of(stop, account, who, family)
        reached = self.book.reached(who, family) if stop.kind == LIMIT else []
        card = self._empty_card(stage, account, reached)
        card.update(
            stop_id=stop.id,
            stopped_by=stop.kind,
            dismissed=stop.dismissed,
            waiting=await self._ctx.waiting.of_session(session_id),
            computer=await self._ctx.computer_chats.about(session_id),
        )
        if stage == STOPPED and stop.kind == LIMIT:
            known = {w.type for w in reached}
            card["limits"] += [
                {"type": limit.type, "used_percent": None, "resets_at": _iso(limit.resets_at)}
                for limit in stop.limits
                if limit.type not in known and not _is_past(limit.resets_at, self._clock())
            ]
            card["resets_at"] = _iso(self.free_at(stop, who, family))
            if card["computer"] is None and family is not None and reached and all(not w.counts_for(None) for w in reached):
                card["other_model"] = OTHER_MODEL[family]
        if stop.handed_to is not None:
            card["handed_to"] = {"session_id": stop.handed_to, "account_id": stop.handed_account}
        elif stage != OVER and card["computer"] is None:
            await self._add_targets(card, session_id, account, who, family)
        return card

    def free_at(self, stop: Stop, who: str, family: Optional[str]) -> Optional[float]:
        """When a session stopped by a limit can go on: when every limit that stops it has reset. The book knows of
        later ones than those it was stopped by."""
        return self.book.free_at(who, family) if self.book.reached(who, family) else stop.resets_at

    async def _stage_of(self, stop: Stop, account: AgentAccount, who: str, family: Optional[str]) -> str:
        if stop.handed_to is not None:
            return HANDED_OVER if stop.accepted else HANDING_OVER
        if stop.kind == SIGNED_OUT:
            return OVER if await self._signed_in(account) else STOPPED
        if stop.kind == HANDOVER:
            return OVER
        if self.book.reached(who, family):
            return STOPPED
        return OVER if _is_past(stop.resets_at, self._clock()) else STOPPED

    def _empty_card(self, stage: str, account: AgentAccount, windows: list[Window]) -> dict[str, Any]:
        return {
            "stage": stage,
            "agent": account.agent,
            "account_id": account.id,
            "stop_id": None,
            "stopped_by": None,
            "dismissed": False,
            "limits": [
                {"type": w.type, "used_percent": w.used_percent, "resets_at": _iso(w.resets_at)} for w in windows
            ],
            # When all of them have reset. None when that is not known.
            "resets_at": None,
            # A model to go on with here, when only one kind is used up.
            "other_model": None,
            # Accounts that can take over now, the best one first.
            "ways": [],
            # Accounts of the same agent could, but the person has not turned that offer on.
            "others_not_offered": False,
            # Accounts that are at a limit of their own, and when they are free again.
            "later": [],
            # Accounts to sign in to again.
            "signed_out": [],
            "handed_to": None,
            # How it stands with going on by itself (waiting_sessions.py), None when that was not asked for.
            "waiting": None,
            # What a chat of another program on this computer has beside that (computer_chats.py), None for the phone's own.
            "computer": None,
        }

    async def _add_targets(
        self, card: dict[str, Any], session_id: str, account: AgentAccount, who: str, family: Optional[str]
    ) -> None:
        """Fills in who can take over: accounts of the same agent first, because the whole conversation can go along,
        and those with the most room first among them. One whose use is not known comes after them."""
        accounts = self._ctx.accounts
        offered = await asyncio.to_thread(accounts.offers_at_limit)
        included = await asyncio.to_thread(accounts.included)
        refused = await self._ctx.handovers.stays_in_company(session_id)
        other_agent = CODEX if account.agent == CLAUDE else CLAUDE
        for agent in (account.agent, other_agent):
            found: list[tuple[bool, float, dict[str, Any]]] = []
            seen = {who}
            for target in await asyncio.to_thread(accounts.all, agent):
                if target.kind == SECRET and agent == account.agent:
                    continue  # whose it is cannot be told, and it may be the very account that is used up
                same = agent == account.agent
                target_who = await asyncio.to_thread(accounts.who, target)
                if target.id == account.id or target_who in seen:
                    continue
                if refused and not (same and await self._ctx.handovers.is_of_same_company(session_id, target)):
                    continue
                if target.kind == FOLDER and not included:
                    continue  # shown locked, by the phone
                state = await accounts.state_of(target)
                if state.status == account_state.SIGNED_OUT and target.kind == FOLDER:
                    # Not the other agent's own login: a person who never used that agent misses nothing.
                    card["signed_out"].append(target.id)
                    continue
                if not state.usable:
                    continue
                seen.add(target_who)
                its_family = family if same else None
                if self.book.reached(target_who, its_family):
                    if not same or offered:
                        card["later"].append(
                            {"account_id": target.id, "at": _iso(self.book.free_at(target_who, its_family))}
                        )
                    continue
                if same and not offered:
                    card["others_not_offered"] = True
                    continue
                used = self.book.used(target_who, its_family)
                found.append(
                    (
                        used is None,
                        used or 0.0,
                        {
                            "account_id": target.id,
                            "agent": agent,
                            "takes": CONVERSATION if same else SUMMARY,
                            "used_percent": used,
                        },
                    )
                )
            card["ways"] += [way for _, _, way in sorted(found, key=lambda entry: entry[:2])]

    # -- events ----------------------------------------------------------------------------------------------------------------

    async def _warn(self, key: tuple[str, str]) -> None:
        """Tells every open session of the account, not only the one whose reading caused it: they share the limit."""
        who, _ = key
        for session_id in self._open_sessions():
            if self._who.get(session_id) == who and key in self._offers:
                stop = await asyncio.to_thread(self.stops.of_session, session_id)
                if stop is None:
                    await self._tell_card(session_id, key[1])
        self._ctx.accounts_view.changed()

    async def _note_stopped(self, session_id: str, kind: str) -> None:
        account = await self._account_of(session_id, None)
        if account is None:
            return
        who = await asyncio.to_thread(self._ctx.accounts.who, account)
        model = self._ctx.sdk_adapter.model_of(session_id)
        limits: list[StopLimit] = []
        if kind == LIMIT:
            family = family_of(model)
            if self.book.free_at(who, family) is None:
                # The refusal did not say until when. The account does.
                await self.usage.ask(account, fresh=True)
            limits = [StopLimit(w.type, w.resets_at) for w in self.book.reached(who, family)]
        elif account.kind == FOLDER:
            await self._ctx.accounts.note_refused(account)
        # First what it means for a handover: this can be the new chat, refused with its first message.
        await self._ctx.handovers.note_refused(session_id, kind)
        stop = await asyncio.to_thread(self.stops.note, session_id, kind, account.id, limits, model)
        self._told_over.discard(stop.id)
        await self._ctx.waiting.note_stopped(session_id, stop)
        await self._tell_card(session_id, limits[-1].type if limits else None)
        self._ctx.accounts_view.changed()
        # How full the others are decides which of them comes first.
        if await self._ask_the_others(account):
            self._ctx.accounts_view.changed()

    async def _ask_the_others(self, account: AgentAccount) -> bool:
        accounts = self._ctx.accounts
        if not await asyncio.to_thread(accounts.offers_at_limit) or not await asyncio.to_thread(accounts.included):
            return False
        others = [a for a in await asyncio.to_thread(accounts.all, account.agent) if a.id != account.id and a.kind != SECRET]
        usable = [a for a in others if (await accounts.state_of(a)).usable]
        return any(await asyncio.gather(*(self.usage.ask(a) for a in usable)))

    async def _note_answer(self, session_id: str) -> None:
        await self._ctx.waiting.note_answer(session_id)
        accepted = await self._ctx.handovers.note_accepted(session_id)
        if await asyncio.to_thread(self.stops.close, session_id) or accepted:
            self._ctx.accounts_view.changed()

    async def _note_turn_over(self, session_id: str) -> None:
        await self._ctx.handovers.note_turn_over(session_id)
        if await self._ctx.waiting.note_turn_over(session_id):
            self._ctx.accounts_view.changed()

    async def _forget_stop(self, session_id: str) -> None:
        await self._ctx.waiting.note_gone(session_id)
        if await asyncio.to_thread(self.stops.close, session_id):
            self._ctx.accounts_view.changed()
        self._accounts.pop(session_id, None)
        self._who.pop(session_id, None)

    async def _tell_card(self, session_id: str, window_type: Optional[str]) -> None:
        """Puts the card into the session's stream, where the phone shows it. `offered_agent` is for an older phone,
        which can only go on with the other agent and shows no card without it."""
        card = await self.card(session_id)
        if card is None:
            return
        other = next((way["agent"] for way in card["ways"] if way["takes"] == SUMMARY), None)
        shown = next((limit for limit in card["limits"] if limit["type"] == window_type), None)
        used = shown["used_percent"] if shown is not None else None
        self._tell(
            session_id,
            "agent_limit_offer",
            **({"offered_agent": other} if other is not None else {}),
            rate_limit_type=window_type,
            status=REJECTED if card["stage"] != NEAR else self._offers.get((self._who[session_id], window_type or "")),
            utilization=used / 100 if used is not None else None,
            resets_at=_epoch(shown["resets_at"]) if shown is not None else None,
            stage=card["stage"],
            stop_id=card["stop_id"],
            account_id=card["account_id"],
        )

    def _clear(self, key: tuple[str, str]) -> None:
        """Forgets the warning and how it was answered, because the window has started over or is back to "allowed". One
        nobody answered is reported as "cleared", so that its card leaves the phone."""
        was_out = self._offers.pop(key, None) is not None
        self._answered.pop(key, None)
        if was_out:
            self._tell_all(key[0], "agent_limit_offer_resolved", rate_limit_type=key[1], resolution="cleared")

    def _note_codex_works_again(self, who: str, agent: str) -> None:
        """A refusal names no window (HARD_LIMIT), so no reading of its own ever says that it is over. It is when Codex
        reports usage as allowed and no window as used up. Kept beyond that, it would hold back the offer for the next
        refusal, days later."""
        if agent != CODEX:
            return
        windows = [
            status for (name, window), status in self._latest_status.items() if name == who and window != HARD_LIMIT
        ]
        if REJECTED not in windows:
            self.book.forget(who, HARD_LIMIT)
            self._clear((who, HARD_LIMIT))

    # ------------------------------------------------------------------------------------------------------------------------------

    async def _account_of(self, session_id: str, stop: Optional[Stop]) -> Optional[AgentAccount]:
        known = self._accounts.get(session_id)
        account_id = stop.account if stop is not None else (known.id if known is not None else None)
        if account_id is not None:
            # By its id, because it can have been renamed, used or removed since.
            return await asyncio.to_thread(self._ctx.accounts.get, account_id)
        try:
            return await self._ctx.accounts.of_session(session_id)
        except (sqlite3.Error, OSError):
            logger.exception("could not tell which account session %r runs on", session_id)
            return None

    async def _signed_in(self, account: AgentAccount) -> bool:
        return (await self._ctx.accounts.state_of(account)).usable

    def _who_of(self, session_id: str, agent: str) -> str:
        who = self._who.get(session_id)
        if who is None:
            self.note_session(session_id, self._ctx.accounts.usual(agent))
            who = self._who[session_id]
        return who

    def _open_sessions(self) -> list[str]:
        return [*self._ctx.sdk_adapter.discover_sessions(), *self._ctx.codex_adapter.discover_sessions()]

    def _tell_all(self, who: str, type_: str, **data: Any) -> None:
        for session_id in self._open_sessions():
            if self._who.get(session_id) == who:
                self._tell(session_id, type_, **data)

    def _tell(self, session_id: str, type_: str, **data: Any) -> None:
        for adapter in (self._ctx.sdk_adapter, self._ctx.codex_adapter):
            if session_id in adapter.discover_sessions():
                adapter.emit_custom(session_id, type_, agent=self.agent_for_adapter(adapter), **data)

    def _spawn(self, work: Coroutine[Any, Any, None], session_id: Optional[str] = None) -> None:
        """What happens to one session is worked off in the order it happened: the answer before a limit, finished after it,
        would take the stop for over."""
        before = self._latest.get(session_id) if session_id is not None else None
        task = asyncio.create_task(self._guard(work, before))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        if session_id is not None:
            self._latest[session_id] = task
            task.add_done_callback(lambda done: self._latest.pop(session_id) if self._latest.get(session_id) is done else None)

    @staticmethod
    async def _guard(work: Coroutine[Any, Any, None], before: Optional[asyncio.Task]) -> None:
        if before is not None:
            await asyncio.wait({before})
        try:
            await work
        except Exception:
            logger.exception("could not see to a usage limit")

    def adapter_of(self, agent: str) -> AdapterProtocol:
        return self._ctx.codex_adapter if agent == CODEX else self._ctx.sdk_adapter


def _is_past(moment: Any, now: float) -> bool:
    """Whether a reset time (seconds since 1970) has passed. A missing or odd value has not."""
    return isinstance(moment, (int, float)) and not isinstance(moment, bool) and moment <= now


def _iso(moment: Optional[float]) -> Optional[str]:
    return datetime.fromtimestamp(moment, timezone.utc).isoformat() if moment is not None else None


def _epoch(text: Optional[str]) -> Optional[int]:
    return int(datetime.fromisoformat(text).timestamp()) if text is not None else None
