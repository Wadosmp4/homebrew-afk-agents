"""Which account a session runs on, and everything Claude Code is started with because of it.

One place answers this for a start, a resume, a summary and a question about usage alike, so that none of them can go
out on another account than the one the session belongs to.
"""
from __future__ import annotations

import asyncio
import contextlib
import functools
import json
import logging
import os
from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from time import monotonic
from typing import Any, Optional

from claude_agent_sdk import ClaudeAgentOptions, ClaudeSDKClient, project_key_for_directory

from . import account_folders, account_state, history, login_identity, session_registry
from .account_state import AccountChecks, AccountState
from .agent_usage import ask_claude
from .codex_questions import quiet_codex, who_is_signed_in
from .agent_accounts import (
    CLAUDE,
    CODEX,
    FOLDER,
    OWN,
    OWN_IDS,
    OWN_NAME,
    SECRET,
    SECRET_IDS,
    SECRET_NAMES,
    AccountStore,
    AgentAccount,
    agent_of,
)
from .login_identity import OTHER_LOGIN_KEYS, OTHER_SERVICE_KEYS, Login
from .plan_state import PRO
from .session_registry import SessionRecord

logger = logging.getLogger(__name__)

# Where a chat's owner stands: with the first message at the latest.
_OWNER_BYTES = 256 * 1024
# How long an answer about an account is good for before a start. The login itself is looked at before every message.
STATE_SECONDS = 60.0
# How long the first start of a company's account waits for the company's settings.
COMPANY_SETTINGS_SECONDS = 5.0
_COMPANY_PLANS = frozenset({"team", "enterprise"})

# Set for every session. Claude Code can refuse to send a chat to another account by itself, which it does on the
# command line. The companion has asked the person before it comes to that (login_gate.py).
_ASKED_ALREADY = {"CLAUDE_CODE_DISABLE_ACCOUNT_DIALOG": "1"}


# Settings of agent_accounts.AccountStore.
_PLAN = "plan"
_OFFER_AT_LIMIT = "offer_at_limit"

NEEDS_PRO = "pro"
GONE = "removed"
PRO_ONLY = "Several accounts are part of Pro."


class AccountUnusable(Exception):
    """A session cannot run on this account now. The text is for the person; `code` lets the phone offer what helps:
    NEEDS_PRO, GONE, or one of account_state's."""

    def __init__(self, text: str, code: str = account_state.UNKNOWN) -> None:
        super().__init__(text)
        self.code = code


@dataclass(frozen=True)
class ClaudeRun:
    """How to start Claude Code for one account."""

    cli_path: Optional[str]
    env: dict[str, str]
    # Given to every start on an added account, over the settings it shares with the computer (_settings_of_an_added).
    own_settings: Mapping[str, Any] = field(default_factory=dict)

    def settings(self, **more: Any) -> Optional[str]:
        values = {**self.own_settings, **more}
        return json.dumps(values) if values else None


def digest_args(run: Optional[ClaudeRun]) -> dict[str, Any]:
    """`run` for digest.py. With None only an API key of the person's own can write a summary."""
    if run is None:
        return {"use_cli": False}
    return {"env": run.env, "cli_path": run.cli_path, "own_settings": run.own_settings}


@dataclass(frozen=True)
class SessionStart:
    """What a session of this account is started with."""

    account: AgentAccount
    run: ClaudeRun
    settings: Optional[str] = None
    allowed_tools: tuple[str, ...] = ()
    # A file with the person's own tools, to be deleted once Claude Code has read it.
    tools_file: Optional[str] = None


class SessionAccounts:
    def __init__(self, ctx: Any, checks: Optional[AccountChecks] = None) -> None:
        self._ctx = ctx
        self.store = AccountStore(ctx.session_registry_path)
        self.checks = checks or AccountChecks(
            cli_path=lambda: ctx.config.cli_path,
            base_env=lambda: ctx.config.cli_env,
            path_known=getattr(ctx, "_path_is_known", None),
        )
        self._states: dict[str, tuple[float, AccountState]] = {}
        # The newest look under way at each account. It starts a program, so those who want to know at the same time share it.
        self._look_at: dict[str, asyncio.Task] = {}
        self._looks: set[asyncio.Task] = set()
        self._first_looks: dict[str, asyncio.Lock] = {}
        # Who each Codex account was last seen signed in as, with the state of its login file at that moment. Codex has to
        # be started to say it.
        self._codex_logins: dict[str, tuple[Any, Optional[Login], Optional[str]]] = {}

    # -- the accounts there are --------------------------------------------------------------------------------------

    def own(self, agent: str) -> AgentAccount:
        return AgentAccount(OWN_IDS[agent], agent, OWN, OWN_NAME)

    def secret(self, agent: str) -> Optional[AgentAccount]:
        config = self._ctx.config
        there = config.codex_personal_api_key if agent == CODEX else config.personal_oauth_token
        return AgentAccount(SECRET_IDS[agent], agent, SECRET, SECRET_NAMES[agent]) if there else None

    def usual(self, agent: str) -> AgentAccount:
        """The one today's switch stands on: what a phone gets that knows no accounts, and a project's first session."""
        config = self._ctx.config
        switch = config.codex_active_account if agent == CODEX else config.active_account
        return (self.secret(agent) if switch == "personal" else None) or self.own(agent)

    def all(self, agent: str) -> list[AgentAccount]:
        secret = self.secret(agent)
        return [self.own(agent), *self.store.added(agent), *([secret] if secret else [])]

    def get(self, account_id: Optional[str]) -> Optional[AgentAccount]:
        agent = agent_of(account_id or "")
        return next((a for a in self.all(agent) if a.id == account_id), None) if agent else None

    def for_project(self, cwd: Optional[str], agent: str) -> AgentAccount:
        """The one last chosen for it, or the usual one."""
        chosen = self.store.choice(os.path.realpath(cwd), agent) if cwd else None
        return self.get(chosen) or self.usual(agent)

    def of_row(self, saved: Optional[SessionRecord], agent: str = CLAUDE) -> Optional[AgentAccount]:
        """The account of a session, None when it was removed. A row from before there were accounts, like a chat that
        has none, goes with the usual one."""
        if saved is None or saved.account is None:
            return self.usual(saved.agent if saved is not None else agent)
        return self.get(saved.account)

    async def of_session(self, session_id: str) -> Optional[AgentAccount]:
        async with self._ctx._session_registry_lock:
            saved = await asyncio.to_thread(session_registry.get_session, session_id, self._ctx.session_registry_path)
        return await asyncio.to_thread(self.of_row, saved)

    async def of_past_sessions(self, session_ids: list[str]) -> dict[str, str]:
        """The account of each session that is known: by its row, or by who the chat says it belongs to. Nothing on a
        computer without added accounts, where there is nothing to tell apart."""
        if not session_ids or not await asyncio.to_thread(self.store.added):
            return {}
        async with self._ctx._session_registry_lock:
            rows = await asyncio.to_thread(
                session_registry.list_known_sessions, path=self._ctx.session_registry_path
            )
        known = {row.session_id: row.account for row in rows if row.account is not None}

        def look() -> dict[str, str]:
            found = {}
            for session_id in session_ids:
                account = known.get(session_id) or self._by_owner(session_id)
                if account is not None:
                    found[session_id] = account
            return found

        return await asyncio.to_thread(look)

    def _by_owner(self, session_id: str) -> Optional[str]:
        transcript = history.find_transcript(session_id, str(self._ctx.observe_adapter.projects_dir))
        # Its first lines say so. Reading a list of long chats to the end would keep the phone waiting.
        owner = login_identity.owner_of_chat(transcript, first_bytes=_OWNER_BYTES) if transcript is not None else None
        if owner is None:
            return None
        added = self.with_login(owner)
        if added is not None:
            return added.id
        own = self.own(CLAUDE)
        login = self.login(own)
        return own.id if login is not None and login.same_as(owner) else None

    def who(self, account: AgentAccount) -> str:
        """What tells one person's accounts apart, whichever entry they are reached by: the computer's login and an
        added account can be one and the same, and then share their limits."""
        login = self.login(account) if account.agent == CLAUDE else self._codex_logins.get(account.id, (None, None))[1]
        if login is None and account.kind == FOLDER:
            login = account.login
        return f"{login.account_id}/{login.organization_id}" if login is not None else account.id

    def with_login(self, login: Login, agent: str = CLAUDE) -> Optional[AgentAccount]:
        """The added account that belongs to this login."""
        return next((a for a in self.store.added(agent) if a.login is not None and a.login.same_as(login)), None)

    # -- running Claude Code on one ------------------------------------------------------------------------------------

    def env(self, account: AgentAccount) -> dict[str, str]:
        env = {**self._ctx.config.cli_env, **_ASKED_ALREADY}
        if account.kind == FOLDER:
            return {**env, **account.env(account_folders.plugins_dir())}
        if account.kind == SECRET and self._ctx.config.personal_oauth_token is not None:
            # The SDK lays this over the companion's own environment, so a key that wins over the token and is set
            # there has to be overridden, not left out. An empty one is ignored.
            env.update({key: "" for key in OTHER_LOGIN_KEYS if key in env or key in os.environ})
            env["CLAUDE_CODE_OAUTH_TOKEN"] = self._ctx.config.personal_oauth_token
        return env

    async def run(self, account: AgentAccount) -> ClaudeRun:
        if account.kind != FOLDER:
            return ClaudeRun(self._ctx.config.cli_path, self.env(account))
        program = await self.checks.program(account.agent)
        return ClaudeRun(program.path, self.env(account), await asyncio.to_thread(_settings_of_an_added))

    def login(self, account: AgentAccount) -> Optional[Login]:
        """Who this account is signed in as now. None for a saved secret, and when nobody is."""
        return login_identity.current_login(self.env(account))

    async def login_now(self, account: AgentAccount, client: Any = None) -> Optional[Login]:
        """The same for either agent. `client` is a Codex of this account that is running already and can be asked."""
        if account.agent == CLAUDE:
            return await asyncio.to_thread(self.login, account)
        return (await self._codex_login(account, client))[0]

    async def _codex_login(self, account: AgentAccount, client: Any = None) -> tuple[Optional[Login], Optional[str]]:
        """(who, plan). The login file is only looked at from outside: what is in it is Codex's business."""
        if account.kind == SECRET:
            return None, None
        folder = account.folder or account_folders.usual_dir(CODEX)
        state = await asyncio.to_thread(_state_of_file, os.path.join(folder, "auth.json"))
        if state is None:
            # Kept somewhere else, as in the Keychain: a new sign-in is noticed within the minute.
            state = ("no file", int(monotonic() / STATE_SECONDS))
        known = self._codex_logins.get(account.id)
        if known is not None and known[0] == state:
            return known[1], known[2]
        try:
            if client is not None:
                login, plan = await who_is_signed_in(client)
            else:
                async with quiet_codex(self._ctx.codex_adapter, account.env() or None) as quiet:
                    login, plan = await who_is_signed_in(quiet)
        except Exception as exc:
            logger.info("could not start codex to ask who is signed in (%s)", type(exc).__name__)
            return None, None  # and asked again the next time
        self._codex_logins[account.id] = (state, login, plan)
        return login, plan

    async def state(self, account: AgentAccount, *, fresh: bool = False) -> AccountState:
        """What its program says about an added account. A good answer is used again for a minute. Any other is asked for
        anew, because the person may have seen to it meanwhile."""
        known = self._states.get(account.id)
        if not fresh and known is not None and monotonic() - known[0] < STATE_SECONDS:
            return known[1]
        # Each waits behind a shield: one who gives up does not take the answer from the others.
        look = None if fresh else self._look_at.get(account.id)
        if look is not None:
            state = await asyncio.shield(look)
            if state.usable:
                return state
            # It began before this was asked, and the person may have signed in since. One that began after it will do.
            look = self._look_at.get(account.id)
        return await asyncio.shield(look if look is not None else self._begin_look(account))

    def _begin_look(self, account: AgentAccount) -> asyncio.Task:
        look = self._look_at[account.id] = asyncio.create_task(self._look(account))
        self._looks.add(look)
        look.add_done_callback(functools.partial(self._look_is_over, account.id))
        return look

    def _look_is_over(self, account_id: str, look: asyncio.Task) -> None:
        self._looks.discard(look)
        if self._look_at.get(account_id) is look:
            del self._look_at[account_id]
        if not look.cancelled():
            look.exception()  # told to whoever waited

    async def stop(self) -> None:
        looks = list(self._looks)
        for look in looks:
            look.cancel()
        if looks:
            await asyncio.wait(looks)

    async def _look(self, account: AgentAccount) -> AccountState:
        state = await self.checks.look(account)
        if account.agent == CODEX and state.usable:
            state = await self._codex_state(account, state)
        twin = await asyncio.to_thread(self._twin, account, state) if state.usable and not account.used else None
        # One that began before something changed says nothing about now.
        is_newest = self._look_at.get(account.id) is asyncio.current_task()
        if is_newest:
            self._states.pop(account.id, None)
        if twin is not None:
            return replace(state, status=account_state.TWIN, twin=twin.name)
        if state.usable and is_newest:
            self._states[account.id] = (monotonic(), state)
        if state.usable and state.login is not None and state.login != account.login:
            await self._note_login(account, state.login)
        return state

    async def state_of(self, account: AgentAccount) -> AccountState:
        """The same for any account. The computer's own login is only looked at, never prepared or signed out."""
        if account.kind == FOLDER:
            return await self.state(account)
        if account.kind == SECRET:
            return AccountState(account_state.SIGNED_IN)
        if account.agent == CODEX:
            return await self.checks.look_at_own_codex()
        login = await asyncio.to_thread(self.login, account)
        return AccountState(account_state.SIGNED_IN, login) if login is not None else await self.checks.look_at_own_claude()

    async def _codex_state(self, account: AgentAccount, state: AccountState) -> AccountState:
        """Codex's own word on whether somebody is signed in, with who that is. A conversation of one account does not go to
        another, or to the organization of a key, without the person's word."""
        belongs = account.login if account.used else None
        if state.plan == account_state.API_KEY_PLAN:
            return replace(state, status=account_state.OTHER_LOGIN) if belongs is not None else state
        login, plan = await self._codex_login(account)
        if login is None and belongs is not None:
            return AccountState(account_state.UNKNOWN)
        other = belongs is not None and login is not None and not belongs.same_as(login)
        return replace(state, status=account_state.OTHER_LOGIN if other else state.status, login=login, plan=plan)

    async def note_refused(self, account: AgentAccount) -> None:
        """The service no longer takes this account's sign-in, whatever its program says. It counts as signed out until
        there is a new one.

        It is the one that was good when the account was last used, and is known by its end. A look now could already find
        the next one. Without a good one the companion has refused the message itself, for what the program says."""
        known = self._states.get(account.id)
        if known is None or known[1].ends_at is None:
            return
        await asyncio.to_thread(self.store.note_refused, account.id, known[1].ends_at)
        self.forget_state(account.id)

    def forget_state(self, account_id: str) -> None:
        self._states.pop(account_id, None)
        # What is being looked at was so before.
        self._look_at.pop(account_id, None)

    async def refusal(self, account: Optional[AgentAccount]) -> Optional[AccountUnusable]:
        """Why nothing may run on this account now, None when it may. None for `account` is one that was removed."""
        if account is None:
            return AccountUnusable("The account of this chat was removed from this computer. Add it again to go on.", GONE)
        if account.kind != FOLDER:
            return None
        if not await asyncio.to_thread(self.included):
            return AccountUnusable(PRO_ONLY, NEEDS_PRO)
        login = await self.login_now(account)
        if login is None or (account.login is not None and not account.login.same_as(login)):
            self.forget_state(account.id)
        state = await self.state(account)
        reason = account_state.why_not(account, state)
        return AccountUnusable(reason, state.status) if reason is not None else None

    # -- the plan, and whether the card at a limit offers other accounts ----------------------------------------------

    def included(self) -> bool:
        """Whether added accounts are part of the plan. The relay cannot tell which account an action is about, so this
        is kept here. After a restart the last plan counts until the relay has said it again."""
        return (self._ctx.plan_state.tier or self.store.setting(_PLAN)) == PRO

    def note_plan(self) -> None:
        tier = self._ctx.plan_state.tier
        if tier is not None and tier != self.store.setting(_PLAN):
            self.store.set_setting(_PLAN, tier)

    def offers_at_limit(self) -> bool:
        """Unless the person has turned it off. An offer moves nothing: each handover takes a tap."""
        return self.store.setting(_OFFER_AT_LIMIT) != "off"

    def set_offers_at_limit(self, on: bool) -> None:
        self.store.set_setting(_OFFER_AT_LIMIT, "on" if on else "off")

    async def prepare(self, account: AgentAccount) -> None:
        """Makes sure a session can run on this account now, or raises AccountUnusable with the reason."""
        if account.kind != FOLDER:
            return
        await asyncio.to_thread(account_folders.prepare, account)
        await self._require(account)
        async with self._first_looks.setdefault(account.id, asyncio.Lock()):
            current = await asyncio.to_thread(self.store.get, account.id)
            if current is not None and not current.looked_at and account.agent == CLAUDE:
                await self._look_first(account)
        # After the first look only: from here on every start of this account deletes what it finds too old.
        await self._require(account)
        await asyncio.to_thread(account_folders.share_conversations, account)
        problem = await asyncio.to_thread(account_folders.problem, account)
        if problem is not None:
            self.forget_state(account.id)
            raise AccountUnusable(
                account_state.why_not(account, AccountState(account_state.FOLDER, problem=problem)) or "",
                account_state.FOLDER,
            )

    async def start(
        self, account: AgentAccount, session_id: str, cwd: Optional[str], line: Optional[list[str]] = None
    ) -> SessionStart:
        """Everything for one start of a Claude session. `prepare` has been called. `line` is what `line_of` says of it."""
        run = await self.run(account)
        if account.kind != FOLDER:
            return SessionStart(account, run, run.settings())
        memory = await asyncio.to_thread(account_folders.usual_memory_dir, cwd) if cwd else None
        return SessionStart(
            account,
            run,
            # Through the account's link Claude Code would take the project's memory for somebody else's folder and ask
            # on the phone before each look at it and each change.
            run.settings(**({} if memory is None else {"autoMemoryDirectory": memory})),
            _own_conversation_rules(account, cwd, line or [session_id]),
            await asyncio.to_thread(account_folders.write_tools, account, session_id, cwd),
        )

    async def line_of(self, session_id: str, origin: Optional[str]) -> list[str]:
        """This session and those it goes on from, back to the first."""
        line = [session_id]
        async with self._ctx._session_registry_lock:
            while origin is not None and origin not in line:
                line.append(origin)
                row = await asyncio.to_thread(session_registry.get_session, origin, self._ctx.session_registry_path)
                origin = row.origin if row is not None else None
        return line

    async def add_signed_in(self) -> list[AgentAccount]:
        """Adds the accounts that somebody is signed in to on this computer and that the list does not have: the sign-in was
        run by hand, or the list was lost with the companion's own files. What is there is shown without a tap."""
        if not await asyncio.to_thread(self.included):
            return []
        added = []
        for found in await asyncio.to_thread(self.store.unknown_folders):
            login = await asyncio.to_thread(self.login, found) if found.agent == CLAUDE else None
            if login is None and not (found.agent == CODEX and os.path.isfile(os.path.join(found.folder or "", "auth.json"))):
                continue
            # The same person's account twice would only be one that cannot be used.
            if login is not None and await asyncio.to_thread(self.with_login, login) is not None:
                continue
            names = (login.company, (login.address or "").partition("@")[0]) if login is not None else ()
            account = await asyncio.to_thread(self.store.adopt, found.id, names)
            if account is not None:
                logger.info("%s is signed in on this computer and was not listed: added", account.id)
                await self.make_folder(account)
                added.append(account)
        return added

    async def make_folder(self, account: AgentAccount) -> None:
        await asyncio.to_thread(account_folders.prepare, account)

    async def works(self, account: AgentAccount) -> bool:
        """Whether a session of it has something under way."""
        return any(self._ctx.open_turns.is_open(session_id) for session_id in await self.open_sessions(account))

    async def remove(self, account: AgentAccount) -> bool:
        """Signs an added account out and forgets it. Its sessions stay where they are. False when it could not be
        signed out: forgotten all the same, it would leave a login behind that nothing shows."""
        for session_id in await self.open_sessions(account):
            await self._ctx.sdk_adapter.let_go_if_idle(session_id)
        self.forget_state(account.id)
        if not await self.checks.sign_out(account):
            return False
        await asyncio.to_thread(self.store.remove, account.id)
        await asyncio.to_thread(account_folders.forget_person, account)
        return True

    def clean_up(self) -> None:
        """At a start of the companion: what a session needed whose start the last run did not finish."""
        for account in self.store.added(CLAUDE):
            account_folders.remove_tools(account)

    async def open_sessions(self, account: AgentAccount) -> list[str]:
        """Its sessions that have a process now."""
        async with self._ctx._session_registry_lock:
            rows = await asyncio.to_thread(
                session_registry.list_known_sessions, status="active", path=self._ctx.session_registry_path
            )
        open_now = {*self._ctx.sdk_adapter.discover_sessions(), *self._ctx.codex_adapter.discover_sessions()}
        return [row.session_id for row in rows if row.account == account.id and row.session_id in open_now]

    async def note_used(self, account: AgentAccount) -> None:
        """A session runs on it, so from now on it belongs to the login it has."""
        if account.kind == FOLDER and not account.used:
            await asyncio.to_thread(self.store.note_used, account.id)

    # ------------------------------------------------------------------------------------------------------------------

    def _twin(self, account: AgentAccount, state: AccountState) -> Optional[AgentAccount]:
        """The account added before this one that it is signed in as. Most likely the browser was still signed in to
        it."""
        for other in self.store.added(account.agent):
            if other.id == account.id:
                return None
            if state.login is not None and other.login is not None and other.login.same_as(state.login):
                return other
        return None

    async def _require(self, account: AgentAccount) -> None:
        refusal = await self.refusal(account)
        if refusal is not None:
            raise refusal

    async def _note_login(self, account: AgentAccount, login: Login) -> None:
        same = await asyncio.to_thread(self.store.note_login, account.id, login)
        if same:
            async with self._ctx._session_registry_lock:
                await asyncio.to_thread(
                    session_registry.move_to_account, same, account.id, self._ctx.session_registry_path
                )

    async def _look_first(self, account: AgentAccount) -> None:
        """Starts Claude Code once without a message, so that it fetches the settings of the account's company and keeps
        them in the folder. They can say to delete conversations early, which has to be known before it is given the
        shared ones."""
        try:
            async with self.quiet_client(account) as claude:
                state = await self.state(account)
                known = state.plan not in _COMPANY_PLANS or await self._has_company_settings(account, claude)
        except Exception as exc:
            logger.warning("claude did not start for %s (%s)", account.id, type(exc).__name__)
            raise AccountUnusable(
                f"Claude Code could not be started for \u201c{account.name}\u201d. Try again in a moment."
            ) from None
        if not known:
            raise AccountUnusable(
                f"It is not known yet how long the company of “{account.name}” keeps conversations, because Claude "
                "Code could not be reached. Try again in a moment."
            )
        self.forget_state(account.id)
        await asyncio.to_thread(self.store.note_looked_at, account.id)

    async def _has_company_settings(self, account: AgentAccount, claude: Any) -> bool:
        """Whether the company's settings are there, or it has none. Claude Code says neither: without an answer of the
        service to something else, a slow connection would look like a company without any."""
        file = Path(account.folder or "") / account_folders.COMPANY_SETTINGS
        if await _wait_for(file, COMPANY_SETTINGS_SECONDS):
            return True
        if await ask_claude(claude) is None:
            return False
        return await _wait_for(file, COMPANY_SETTINGS_SECONDS) or True

    async def still_keeps(self, account: AgentAccount) -> Optional[AccountUnusable]:
        """Asked a moment after a start, when Claude Code has fetched the settings of the account's company anew: why this
        account must not go on, None when it may."""
        if account.kind != FOLDER or account.agent != CLAUDE:
            return None
        problem = await asyncio.to_thread(account_folders.problem, account)
        if problem is None or problem.kind != "deletes_sooner":
            return None
        self.forget_state(account.id)
        state = AccountState(account_state.FOLDER, problem=problem)
        return AccountUnusable(account_state.why_not(account, state) or "", account_state.FOLDER)

    @contextlib.asynccontextmanager
    async def quiet_client(self, account: AgentAccount) -> AsyncIterator[Any]:
        """The agent's program started on this account to be asked something: without the person's hooks and tools, which
        belong to sessions, and without leaving a conversation behind."""
        if account.agent == CODEX:
            async with quiet_codex(self._ctx.codex_adapter, account.env() or None) as codex:
                yield codex
            return
        run = await self.run(account)
        options = ClaudeAgentOptions(
            cwd=account.folder if account.folder is not None else os.path.expanduser("~"),
            cli_path=run.cli_path,
            env={**run.env, "ENABLE_CLAUDEAI_MCP_SERVERS": "false"},
            tools=[],
            strict_mcp_config=True,
            settings=run.settings(disableAllHooks=True),
            extra_args={"no-session-persistence": None},
            stderr=lambda line: None,
        )
        client = self._new_client(options)
        try:
            await client.connect()
            yield client
        finally:
            try:
                await client.disconnect()
            except Exception:
                logger.debug("closing a quiet claude for %s failed", account.id, exc_info=True)

    # Replaced in tests.
    _new_client = staticmethod(lambda options: ClaudeSDKClient(options))


def _settings_of_an_added() -> dict[str, Any]:
    """After how many days the computer keeps conversations: settings that cannot be read for a moment would bring back
    Claude Code's own 30, and it deletes at a start. And no gateway or key that the shared settings, or those of a project,
    set for everything: another account's login and what it says would go there."""
    days = account_folders.usual_kept_days()
    return {
        **({} if days is None else {"cleanupPeriodDays": days}),
        "env": {key: "" for key in (*OTHER_LOGIN_KEYS, *OTHER_SERVICE_KEYS)},
    }


def _state_of_file(path: str) -> Optional[tuple[int, int]]:
    try:
        stat = os.stat(path)
    except OSError:
        return None
    return stat.st_mtime_ns, stat.st_size


async def _wait_for(path: Path, seconds: float) -> bool:
    deadline = monotonic() + seconds
    while not path.exists():
        if monotonic() >= deadline:
            return False
        await asyncio.sleep(0.1)
    return True


def _own_conversation_rules(account: AgentAccount, cwd: Optional[str], session_ids: list[str]) -> tuple[str, ...]:
    """Lets a session read what it filed beside its own conversation, as one on the computer's login may: a long result
    is kept there, and Claude opens it again. Of these sessions only, itself and those it goes on from: the other
    conversations of the project can be another company's."""
    if not cwd or account.folder is None:
        return ()
    key = project_key_for_directory(cwd)
    # By both of its paths.
    places = (
        os.path.join(account.folder, "projects", key),
        os.path.join(os.path.realpath(account_folders.usual_dir(CLAUDE)), "projects", key),
    )
    # An absolute path takes a second leading slash in a rule.
    return tuple(f"Read(/{place}/{session_id}/**)" for place in places for session_id in session_ids)
