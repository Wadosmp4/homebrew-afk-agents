"""The companion daemon: one persistent connection to the relay's /ws/companion gateway (relay/gateway.py has the
contract), and the wiring that turns the agent adapters into something a phone can control.

  - `{"type": "action", "action": {...}}` from the relay is a phone's command. One that names a session goes to the
    adapter that has it; the others are about this computer (companion/actions).
  - `start_session` names no session yet: the chosen agent's adapter starts one in the folder the phone named.
  - Every adapter's event stream (`subscribe(session_id)`) is forwarded as `{"type": "event", "event": {...}}`.
    Forwarding begins with the session, and `_watch_active_sessions` begins it for any other one by polling
    `discover_sessions()`.

State (`CompanionDaemon.state`):

    connecting -> connected -> reconnecting -> connecting -> ... -> stopped

or `login_refused` (until this computer has a new login), `login_shared` (while another computer uses the same one) and
`version_blocked` (until it is upgraded).

A failed or dropped connection never raises out of `run()`: it connects again, with exponential backoff that a
successful connect resets. Losing the connection ends that connection's tasks, but the sessions go on; only forwarding
pauses until the next one.

`main()` is what the service manager runs; companion/README.md says how to install it.
"""
from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import functools
import http.client
import importlib.metadata
import json
from collections import OrderedDict
import logging
import os
import pathlib
import random
import re
import signal
import sqlite3
import sys
import time
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Coroutine, Optional
from uuid import uuid4

import websockets

from . import attachments, history, link_watch, projects, session_registry, single_instance
from .invite import check_ws_url
from .keyring import Keyring
from .login_path import LoginPath
from .login_requests import connect
from .open_turns import OpenTurn, OpenTurns
from .sealed_link import SealedLink
from .actions import accounts as account_actions
from .actions import attachments as attachment_actions
from .actions import files_git, merge_handlers
from .actions import projects as project_actions
from .actions import sessions as session_actions
from .actions import settings as settings_actions
from .actions.common import _redact_secrets
from .agent_limit_coordinator import AgentLimitCoordinator
from .adapters.base import AdapterProtocol, OwnSessions, cancel_and_wait
from .adapters.cli_support import SessionStartError
from .adapters.codex_adapter import CodexAdapter, CodexCannotAsk, CodexThreadGone
from .adapters.events import TRANSIENT_EVENT_TYPES, Event
from .adapters.observe_adapter import ObserveAdapter
from .adapters.sdk_adapter import SDKAdapter
from .agent_accounts import CLAUDE, CODEX, FOLDER, SECRET, AgentAccount
from .login_gate import SENDING_KINDS, LoginGate
from .accounts_view import AccountsView
from .session_accounts import AccountUnusable, ClaudeRun, SessionAccounts
from .codex_models import CodexModels
from .config import DEFAULT_SESSION_REGISTRY_PATH, CompanionConfig, load_config, update_config_field
from .computer_chats import ComputerChats
from .continue_session import ContinuedSessions
from .delivered import DeliveredMessages
from .event_outbox import EventOutbox
from .handover import STOPPING_SECONDS, HandedOver, Handovers
from .secret_store import SecretStoreError
from .token_rotation import CHECK_SECONDS as TOKEN_CHECK_SECONDS
from .token_rotation import request_next_token
from .updater import PACKAGE_NAME
from .plan_state import PlanState
from .question_hook import QuestionSwitch
from .status_socket import StatusSocketServer
from .stops import LIMIT, SIGNED_OUT
from .waiting_sessions import WaitingSessions

logger = logging.getLogger(__name__)


def _companion_version() -> str:
    """This companion's version, from the installed package's metadata, so that it cannot drift from what was installed.
    A source checkout has none and reads companion/pyproject.toml beside this file. "0.0.0", below every relay's floor,
    only when that is missing too: a broken lookup is then refused as too old instead of crashing."""
    try:
        return importlib.metadata.version(PACKAGE_NAME)
    except importlib.metadata.PackageNotFoundError:
        pass
    try:
        pyproject_text = (pathlib.Path(__file__).parent / "pyproject.toml").read_text()
        match = re.search(r'(?m)^version\s*=\s*"([^"]+)"', pyproject_text)
        if match:
            return match.group(1)
    except OSError:
        pass
    return "0.0.0"


def _floor_already_met(reason: str) -> bool:
    """Whether the version floor a relay names in its 4402 close is one this companion already meets. Such a refusal
    was not about this companion's version (a message that reached the relay before the hello, say), and waiting
    for an upgrade that is not needed would leave it disconnected until someone restarted it."""
    match = re.search(r"minimum required is (\d+)\.(\d+)\.(\d+)", reason or "")
    own = re.match(r"(\d+)\.(\d+)\.(\d+)", COMPANION_VERSION)
    if match is None or own is None:
        return False
    return tuple(int(n) for n in own.groups()) >= tuple(int(n) for n in match.groups())


# Read once: every hello of this process reports the same version.
COMPANION_VERSION = _companion_version()

# What this companion supports beyond the base protocol, told to the relay in every hello and passed on to phones
# in `companion_status`, so a phone shows a feature only for computers that have it.
# "plan": this companion applies the relay's plan to past-session history (plan_state.py).
# "large_messages": it takes whatever the relay passes on (RELAY_MESSAGE_MAX_BYTES). To one that does not say so a phone sends
# at most 2 MiB.
# "agent_accounts": it takes the account of a new session and lists the accounts (accounts_view.py). One that does not say
# so would ignore the account and start on its own login.
# "continue_at_reset": a session can go on by itself once its limit has reset (waiting_sessions.py).
# "continue_sessions": it goes on with a copy of a chat from another program (continue_session.py).
# "continue_codex": it does so with a chat of Codex in a terminal too.
# "codex_approvals": a Codex session can ask the phone (`permission_mode`). One without it runs every Codex session under
# Codex's own reviewer, whatever is chosen, so the phone must not offer the choice.
COMPANION_CAPABILITIES = (
    "permission_rules",
    "attachments",
    "find_folders",
    "plan",
    "e2ee",
    "large_messages",
    "agent_accounts",
    "continue_at_reset",
    "continue_sessions",
    "continue_codex",
    "codex_approvals",
)
# How often to see whether the event key is due for renewal.
KEY_ROTATION_CHECK_SECONDS = 60 * 60

# How often to look for events that the relay has not confirmed since the last look, and write them down.
SAVE_UNSENT_SECONDS = 0.5
# How many may wait there without a connection before the rest stays with its session: the relay keeps 500 of each.
MAX_KEPT_UNSENT = 2000
# How long a connection may take to close when the companion stops. Two seconds of it are the library's.
CLOSING_SECONDS = 3.0

# How often to see whether a usage limit has reset.
LIMITS_CHECK_SECONDS = 20.0
# How long after a start Claude Code has fetched what the account's company says anew.
COMPANY_LOOK_SECONDS = 5.0

# How long a heartbeat may wait to be written. The library's own ping does not notice a dead connection while something
# large is on its way: it first waits, without a limit, for that to have been written. The relay closes a connection that
# has not answered it for 20 seconds, so one this slow is lost either way.
HEARTBEAT_SEND_SECONDS = 30.0

# Close codes meaning "the relay is restarting": 1012 now, 1001 from a relay that predates it.
RESTART_CLOSE_CODES = frozenset({1001, 1012})
RESTART_RETRY_JITTER_S = 1.0

# The longest pause between two tries. Someone may be waiting at the phone for the network to come back at this end, and
# one try costs next to nothing. Every stored config has a longer one from before.
MAX_RECONNECT_SECONDS = 10.0
# How long a connection that has slept with the computer may take to answer before it counts as dead.
LINK_ANSWER_SECONDS = 3.0

# The relay does not know this computer's login: it was removed from its account, or the account is gone.
LOGIN_REFUSED_CLOSE_CODE = 4401
# A question that waits at the computer while the companion restarts comes again within this time (hook_bridge.py asks
# twice a second). The first message of a connection says what still waits, and the phone closes for good what it leaves
# out.
QUESTIONS_RETURN_SECONDS = 1.0
# After that, how often to look on this computer for a login from a new `afk-agents setup`, and how often to offer the
# relay the refused one again, in case the relay was wrong (one restored from an older copy, say).
NEW_LOGIN_POLL_SECONDS = 5.0
REFUSED_LOGIN_RETRY_SECONDS = 15 * 60.0
LOGIN_REFUSED = (
    "This computer was removed from its account, so the relay no longer accepts it. Run `afk-agents setup` to "
    "add it again; this service then connects by itself."
)

# The relay closed this connection for a newer one with the same login. Soon after it began, that is another computer
# that connects as fast as this one, and connecting again would only close that one. So this computer leaves the login to
# it and looks again after a while, less and less often.
REPLACED_CLOSE_CODE = 4000
SHORT_CONNECTION_SECONDS = 60.0
SHARED_LOGIN_RETRY_SECONDS = 5 * 60.0
MAX_SHARED_LOGIN_RETRY_SECONDS = 60 * 60.0
LOGIN_SHARED = (
    "Another computer uses this computer's login, probably because one was copied from the other, and only one of them "
    "can be connected. To use both, remove this computer in the app's Settings, then run `afk-agents setup` on each."
)

# A second Unix socket, separate from ObserveAdapter's hooks.sock: it lets
# `afk-agents precheck` (cli.py) ask a running daemon how many sessions it
# considers active before someone runs `brew upgrade`. Homebrew has no
# pre-upgrade hook, so this is a command the operator runs; `brew upgrade`
# never depends on or waits for it.
DEFAULT_STATUS_SOCKET_PATH = os.path.expanduser("~/.config/afk-agents/status.sock")

# The actions that need a live Claude process. For these a resume is tried before an observed session of the same id is
# accepted, because after a restart ObserveAdapter can find a session's transcript before anything has resumed it. For
# every other kind the observed session answers: resuming on, say, a git_status would take over a transcript that a
# `claude` in someone's terminal is still writing.
_RESUME_WORTHY_ACTION_KINDS = frozenset({"send_message", "respond_to_permission"})

# The actions that need a session's folder and nothing of its process: looking at files and git, saving, branches.
_FOLDER_ACTION_KINDS = frozenset(files_git.SESSION_ACTIONS)

# By these the agent has begun to answer.
_ANSWERS = frozenset({"thought", "tool_call", "assistant_message"})

# What the phone is told about a session whose agent stopped because this companion did.
RESTARTED = "AFK Agents restarted on your computer before this was finished."
SEND_TO_GO_ON = "Send a message to go on."

# Action kinds older phone builds sent to put a credential on this computer. Refused outright (see the
# dispatch branch below); the relay refuses them too, this covers a relay that predates that check.
_CREDENTIAL_ACTION_KINDS_REFUSED = frozenset({"set_personal_account_token", "set_personal_codex_account_token"})


def _describe_action(action: dict[str, Any]) -> str:
    """An action for a log line: its kind, its session and which fields it had. Never their values: they are the
    user's messages and files, which reach this computer encrypted and must not end up readable in a log."""
    fields = sorted(str(name) for name in action if name not in ("kind", "session_id"))
    return f"{action.get('kind')!r} for session {action.get('session_id')!r} (fields: {', '.join(fields) or 'none'})"


def _account_fields(account: AgentAccount) -> dict[str, str]:
    """How the phone hears of a session's account."""
    return {"account_id": account.id, "account_name": account.name}


# The relay takes messages of up to 4 MiB (`--ws-max-size` in its Procfile) and passes a phone's on with a few short fields
# of its own. The largest is a saved file: it carries the text before and after, sealed, which makes a file of 1 MB about
# 3 MB. The library closes the whole connection on a message over its limit, so everything the relay takes has to fit.
RELAY_MESSAGE_MAX_BYTES = 4 * 1024 * 1024 + 64 * 1024


class _FolderOnly:
    """What the file and git actions are given in place of an adapter for a session that is not running: its folder, and
    a place for the answers, which have no session's stream to go out on."""

    def __init__(self, cwd: str) -> None:
        self.cwd = cwd
        self.answers: list[tuple[str, dict[str, Any]]] = []

    def get_cwd(self, session_id: str) -> str:
        return self.cwd

    def emit_custom(self, session_id: str, type_: str, **data: Any) -> None:
        self.answers.append((type_, data))


class CompanionDaemon:
    """Owns one persistent (reconnecting) connection to the relay, plus the
    SDK-owned, observe-only, and Codex-owned adapters that connection's
    actions/events flow through.

    `sdk_adapter`/`observe_adapter`/`codex_adapter` are injectable so tests
    can substitute fakes (mirroring each adapter's own `client_factory`
    injection point) without spawning a real `claude`/Codex subprocess or
    touching the real `~/.claude/projects` / hooks socket paths.
    """

    def __init__(
        self,
        config: CompanionConfig,
        *,
        sdk_adapter: Optional[SDKAdapter] = None,
        observe_adapter: Optional[ObserveAdapter] = None,
        codex_adapter: Optional[CodexAdapter] = None,
        recents_path: Optional[str] = None,
        config_path: Optional[str] = None,
        session_registry_path: Optional[str] = None,
        status_socket_path: Optional[str] = None,
        attachments_root: Optional[str] = None,
        login_path: Optional[LoginPath] = None,
    ):
        self.config = config
        # None leaves PATH as it is: at a terminal it is the user's own already.
        self.login_path = login_path
        # Made at the first connection: it creates this computer's keys.
        self.keyring: Optional[Keyring] = None
        self.config_path = config_path or DEFAULT_SESSION_REGISTRY_PATH
        # Project rules sit beside the session registry and the config, in the same file.
        self.permission_rules_path = session_registry_path or self.config_path
        # Files to and from the phone live beside the config, outside every project; a test's own config path
        # therefore gets its own folder.
        self.attachments = attachments.AttachmentStore(
            attachments_root or attachments.default_attachments_root(self.config_path)
        )
        self.incoming_transfers = attachments.IncomingTransfers(
            self.attachments, session_known=self._session_accepts_attachments
        )
        # Messages with files already handed to an agent, by (session id, client action id). The phone sends one
        # again when it missed the echo across a reconnect; the agent must not get it twice.
        self.delivered_sends = DeliveredMessages(self.config_path)
        # The sending side of computer-to-phone transfers, started by the phone's `fetch_file`.
        self.outgoing_transfers: Optional[attachments.OutgoingTransferHandler] = attachments.OutgoingTransfers(
            self.attachments
        )
        self._sweep_task: Optional[asyncio.Task] = None
        self._limits_task: Optional[asyncio.Task] = None
        self._unsent_task: Optional[asyncio.Task] = None
        self.sdk_adapter = sdk_adapter or SDKAdapter(permission_rules_path=self.permission_rules_path)
        # An injected adapter (tests, the e2e stack) gets this daemon's folder too, unless it brought its own or
        # is a stand-in without the setting.
        if hasattr(self.sdk_adapter, "session_attachments_dir") and self.sdk_adapter.session_attachments_dir is None:
            self.sdk_adapter.session_attachments_dir = self.attachments.ensure_session_dirs
        if hasattr(self.sdk_adapter, "attachments") and self.sdk_adapter.attachments is None:
            self.sdk_adapter.attachments = self.attachments
        if hasattr(self.sdk_adapter, "config_path"):
            self.sdk_adapter.config_path = self.config_path
        # The account's plan as the relay last sent it; until one arrives nothing is limited.
        self.plan_state = PlanState()
        self.observe_adapter = observe_adapter or ObserveAdapter(
            required_entrypoints=frozenset(config.observe_entrypoints),
            done_alerts=config.observe_done_alerts,
            session_registry_path=session_registry_path or self.config_path,
        )
        self.question_switch = QuestionSwitch.of_this_computer(self.observe_adapter.socket_path)
        self._hello_not_before = 0.0
        self.codex_adapter = codex_adapter or CodexAdapter(
            permission_rules_path=self.permission_rules_path,
            servers_start_in=os.path.join(os.path.dirname(os.path.abspath(self.permission_rules_path)), "mcp-start"),
        )
        self.codex_adapter.on_new_thread = lambda session_id: self._background(
            self.save_codex_settings(session_id, thread_id=self.codex_adapter.thread_of(session_id))
        )
        # Lookups go through this list, in this order. The named attributes stay for what only one adapter can do.
        self.adapters: list[AdapterProtocol] = [self.sdk_adapter, self.observe_adapter, self.codex_adapter]
        # One entry per agent a phone can start a session with. A new agent is a new `_connect_*` method and an entry
        # here; nothing else in the start path changes.
        self._session_starters = {
            "claude_code": self._connect_claude_session,
            "codex": self._connect_codex_session,
        }
        # The phone's client_request_id of each recent start_session, so a repeat starts nothing: the relay counts a
        # start once per id and forwards a repeat free, which is a retry after a lost ack, or an attempt at a free
        # start once the day's allowance is spent.
        self._started_requests: OrderedDict[str, None] = OrderedDict()
        self._branch_switch_lock = asyncio.Lock()
        self._action_handlers = self._build_action_handlers()
        self._session_handlers = self._build_session_handlers()
        # Injectable for the same reason as the adapters above: tests must
        # never write into the developer's real recent-projects file
        # (projects.DEFAULT_RECENTS_PATH) just by exercising start_session.
        self.recents_path = recents_path
        # Same injectability reason, for session_registry.py's own default
        # path - see _try_resume_session for why this exists at all.
        # One database for everything, so a daemon run with a config of its own has sessions of its own.
        self.session_registry_path = session_registry_path or self.config_path
        # Injectable for the same reason as the paths above: tests must never
        # bind the real status socket, and two daemons running side by side
        # (dev and real) need different sockets. The server lives in
        # status_socket.py; the daemon only supplies the path and
        # _count_active_sessions.
        self.status_socket_path = status_socket_path or DEFAULT_STATUS_SOCKET_PATH
        # Looked up at call time, so a test can replace `_count_active_sessions` afterwards.
        self.status_server = StatusSocketServer(
            self.status_socket_path, lambda: self._count_active_sessions(), self.describe_link
        )
        self._state = "connecting"
        # When the connection was made or lost, and when the relay last said anything, for `afk-agents status`.
        self._link_since = time.time()
        self._heard_at: Optional[float] = None
        self.link_watch = link_watch.LinkWatch()
        self.connect_attempts = 0
        self.event_outbox = EventOutbox(self.config_path)
        self.heartbeats_sent = 0
        self._stop_event = asyncio.Event()
        self._shared_login_retry = SHARED_LOGIN_RETRY_SECONDS
        self._backoff = config.reconnect_initial_delay
        # The relay's close code on the last connection, and whether a restart may still get a quick retry: the
        # new relay is usually up within a second, so the first retry after a 1012 (or 1001 from an older relay)
        # waits a random 0-1 s instead of the backoff. Set again by the next successful connect.
        self._last_close_code: Optional[int] = None
        self._quick_retry_available = True
        # session_id -> the task currently forwarding its events, bound to
        # whichever connection spawned it. See _serve_connection's cleanup
        # for why these must be torn down on disconnect, not left to
        # discover their own dead socket.
        self._forwarding: dict[str, asyncio.Task] = {}
        # Sessions being started and not noted yet, whose events are not forwarded until they are.
        self._starting: set[str] = set()
        # session_id -> which adapter object owns the entry above - lets
        # _watch_active_sessions detect and correct the one case where the
        # wrong adapter won a session_id's forwarder slot (see that
        # method's own comment on ObserveAdapter/SDKAdapter session_id
        # collisions) rather than silently forwarding the wrong session's
        # events forever.
        self._forwarding_adapter: dict[str, object] = {}
        # Claude sessions whose first message the registry already holds, so later messages skip the write.
        self._recorded_first_message: set[str] = set()
        # _receive_loop dispatches every inbound action as its own
        # asyncio.create_task, unordered - so two actions that each read-
        # modify-write the same on-disk file (session_registry.py's
        # upsert_session, projects.py's record_recent) can interleave and
        # silently drop one write. Each lock serializes one file's
        # read-modify-write sequence across concurrently-dispatched actions
        # on this daemon instance; separate locks since the two files are
        # unrelated and there's no reason to block one on the other.
        self._session_registry_lock = asyncio.Lock()
        self._recents_lock = asyncio.Lock()
        # What the phone was last told about each session, and what an earlier run of the companion left open.
        self.open_turns = OpenTurns(self.session_registry_path)
        self._left_open: list[OpenTurn] = []
        # The sessions of the last run whose next message takes them up again.
        self._can_go_on: set[str] = set()
        # What is still to be sent about the first of them, once begun.
        self._closing: Optional[list[tuple[str, dict[str, Any]]]] = None
        # Actions from the phone in progress. The loop itself keeps only weak references to tasks, so one that nothing
        # else holds can be collected before it finishes.
        self._action_tasks: set[asyncio.Task] = set()
        self._background_tasks: set[asyncio.Task] = set()
        # (session_id, path) -> lock, so that two saves of one file cannot both pass write_session_file's conflict check
        # against the same old content. Never removed: one small lock per file edited.
        self._write_session_file_locks: dict[tuple[str, str], asyncio.Lock] = {}
        # session_id -> lock, held while a session that is not running is looked up and brought back. Actions run side by
        # side: a second one would try to bring it back as well and fail, or get its message in before the first. Never
        # removed: one small lock per session.
        self._resume_locks: dict[str, asyncio.Lock] = {}
        self.accounts = SessionAccounts(self)
        self.login_gate = LoginGate(self)
        self.accounts_view = AccountsView(self)
        self.codex_models = CodexModels(self, self.session_registry_path)
        # session_id -> why it cannot go on, from the attempt to the answer to the phone.
        self._cannot_go_on: dict[str, AccountUnusable] = {}
        # The connection being served, or None between connections. AgentLimitCoordinator starts a session from a place
        # that has no `ws` at hand.
        self._active_ws: Optional["websockets.WebSocketClientProtocol"] = None
        self.agent_limits = AgentLimitCoordinator(self)
        self.computer_chats = ComputerChats(self)
        self.sdk_adapter.rules_answer = self.codex_adapter.rules_answer = self.computer_chats.rules_answer
        self.waiting = WaitingSessions(self)
        self.handovers = Handovers(self, pathlib.Path(self.attachments.root).parent / "handovers" / "chats")
        self.continued = ContinuedSessions(self)

    @property
    def state(self) -> str:
        return self._state

    @state.setter
    def state(self, state: str) -> None:
        if (state == "connected") != (self._state == "connected"):
            self._link_since = time.time()
        self._state = state

    def describe_link(self) -> dict[str, Any]:
        return {"state": self.state, "since": self._link_since, "heard": self._heard_at}

    def stop(self) -> None:
        """Request a graceful stop. `run()` returns once the current
        connect/heartbeat cycle notices, typically within one sleep tick."""
        self._stop_event.set()

    async def run(self) -> None:
        # It names the Keychain entry of the login for whatever folder Claude Code runs in, so all accounts would share one.
        os.environ.pop("CLAUDE_SECURESTORAGE_CONFIG_DIR", None)
        if self.login_path is not None:
            self.login_path.begin()
        await self.observe_adapter.start()
        try:
            with contextlib.suppress(OSError):
                if await asyncio.to_thread(self.question_switch.renew):
                    self._hello_not_before = time.monotonic() + QUESTIONS_RETURN_SECONDS
            # Inside the try, so a failure here still stops the observe adapter. Before the connect loop, because
            # `precheck` must be answered while this daemon is offline too.
            await self.status_server.start()
            # Started before connecting: retention must hold even while the relay is unreachable.
            self._sweep_task = asyncio.create_task(self._sweep_attachments_loop())
            self._limits_task = asyncio.create_task(self._watch_limits())
            await self.event_outbox.load()
            self._unsent_task = asyncio.create_task(self._save_unsent_loop())
            self._left_open = await self._read_left_open()
            self._background(self._settle_accounts())
            while not self._stop_event.is_set():
                self.state = "connecting"
                self.connect_attempts += 1
                began = time.monotonic()
                try:
                    await self._until_stopped(self._connect_and_serve())
                # asyncio's own timeout is an OSError only from Python 3.11 on.
                except (OSError, asyncio.TimeoutError, websockets.exceptions.WebSocketException) as exc:
                    # This version is below the relay's floor, so connecting again would only be refused again. It
                    # waits here rather than ending, because launchd or systemd would start an ended process again,
                    # into the same refusal.
                    if (
                        isinstance(exc, websockets.exceptions.ConnectionClosed)
                        and exc.code == 4402
                        and not _floor_already_met(exc.reason)
                    ):
                        self.state = "version_blocked"
                        logger.error(
                            "relay rejected this companion's connection for being below "
                            "the supported version floor - it will NOT retry until "
                            "upgraded and restarted (run `afk-agents update`): %s",
                            exc.reason,
                        )
                        await self._stop_event.wait()
                    else:
                        logger.info("companion connection lost/failed: %s", exc)
                except Exception:
                    # Leaving this loop ends the daemon, and with it every Claude session it runs. No fault in
                    # serving one connection is worth that.
                    logger.exception("serving the relay connection failed - connecting again")
                if self._stop_event.is_set():
                    break
                if self._last_close_code == LOGIN_REFUSED_CLOSE_CODE:
                    await self._wait_for_a_new_login("login_refused", LOGIN_REFUSED, REFUSED_LOGIN_RETRY_SECONDS)
                    continue
                if time.monotonic() - began >= SHORT_CONNECTION_SECONDS:
                    self._shared_login_retry = SHARED_LOGIN_RETRY_SECONDS
                elif self._last_close_code == REPLACED_CLOSE_CODE:
                    await self._wait_for_a_new_login("login_shared", LOGIN_SHARED, self._shared_login_retry)
                    self._shared_login_retry = min(self._shared_login_retry * 2, MAX_SHARED_LOGIN_RETRY_SECONDS)
                    continue
                self.state = "reconnecting"
                if self._last_close_code in RESTART_CLOSE_CODES and self._quick_retry_available:
                    self._quick_retry_available = False
                    await self._sleep_or_stop(random.uniform(0, RESTART_RETRY_JITTER_S))
                    continue
                await self._pause_before_connecting(self._backoff * random.uniform(0.8, 1.2))
        finally:
            await cancel_and_wait(self._sweep_task)
            await cancel_and_wait(self._limits_task)
            await cancel_and_wait(self._unsent_task)
            # First of what takes a while: the service manager gives up on a companion that is slow to go.
            await self._keep_what_was_not_sent()
            await self.accounts_view.stop()
            for task in list(self._background_tasks):
                await cancel_and_wait(task)
            await self.computer_chats.stop()
            await self.agent_limits.usage.stop()
            await self.accounts.stop()
            self.waiting.stop()
            if self.login_path is not None:
                await self.login_path.stop()
            await self.observe_adapter.stop()
            await self.status_server.stop()
            # A session's background task would otherwise outlive the daemon and be destroyed while pending.
            await self.sdk_adapter.disconnect_all()
            await self.codex_adapter.disconnect_all()
        self.state = "stopped"

    def _next_backoff(self) -> float:
        return min(self._backoff * 2, self.config.reconnect_max_delay, MAX_RECONNECT_SECONDS)

    async def _pause_before_connecting(self, seconds: float) -> None:
        """Ends early when this computer gets a network or wakes up: what failed before is worth a try again now."""
        self._backoff = self._next_backoff()
        clock = asyncio.get_running_loop().time
        until = clock() + seconds
        while not self._stop_event.is_set() and (left := until - clock()) > 0:
            await self._sleep_or_stop(min(left, link_watch.LOOK_SECONDS))
            if self.link_watch.look() is not None:
                self._backoff = self.config.reconnect_initial_delay
                return

    async def _watch_link_loop(self, ws: Any) -> None:
        while not self._stop_event.is_set():
            await self._sleep_or_stop(link_watch.LOOK_SECONDS)
            news = self.link_watch.look()
            if news == "moved":
                # The connection belongs to an address this computer no longer has.
                raise websockets.exceptions.WebSocketException("this computer is on another network")
            if news == "slept":
                try:
                    await asyncio.wait_for(await ws.ping(), LINK_ANSWER_SECONDS)
                except asyncio.TimeoutError:
                    raise websockets.exceptions.WebSocketException("the connection did not survive sleep") from None

    async def _until_stopped(self, serving: Any) -> None:
        """Serves the connection until it ends. A stop ends it too, also while it is still being made: that can take ten
        seconds when nothing answers."""
        task, stopping = asyncio.ensure_future(serving), asyncio.ensure_future(self._stop_event.wait())
        try:
            await asyncio.wait({task, stopping}, return_when=asyncio.FIRST_COMPLETED)
            if not task.done():
                await asyncio.wait({task}, timeout=CLOSING_SECONDS if self.state == "connected" else 0)
            if task.done():
                task.result()
        finally:
            await cancel_and_wait(stopping)
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    async def _save_unsent_loop(self) -> None:
        while not self._stop_event.is_set():
            await self._sleep_or_stop(SAVE_UNSENT_SECONDS)
            if self._active_ws is None:
                await self._collect_unsent()
            await self.event_outbox.save_what_lasts()

    async def _collect_unsent(self) -> None:
        """Takes in what the agents said since the connection ended, for as long as there is none. Until then it is only in
        the sessions' own queues, which are gone with this process."""
        if self.keyring is None and self.config.computer_id:
            self.keyring = Keyring(self.config, self.config_path)
        if self.keyring is None or self.keyring.computer_id is None:
            return  # never connected: no phone knows of anything here
        link: Optional[SealedLink] = None
        taken: list[tuple[Any, str, Event]] = []
        # Without a pause until all of it is in the outbox: a connection made meanwhile sends only what it finds there.
        for adapter in (self.sdk_adapter, self.codex_adapter):
            if not isinstance(adapter, OwnSessions):
                continue
            for session_id in [*adapter.discover_sessions(), *adapter.leaving_sessions()]:
                if session_id in self._starting or len(self.event_outbox) >= MAX_KEPT_UNSENT:
                    continue
                for event in adapter.take_waiting(session_id):
                    link = link or SealedLink(None, self.keyring, self.event_outbox)
                    link.keep(self._wire_event(event))
                    taken.append((adapter, session_id, event))
        for adapter, session_id, event in taken:
            await self._note_forwarded(adapter, session_id, event)

    async def _keep_what_was_not_sent(self) -> None:
        """The last thing before the agents are ended: what this run still has goes with the next one's first connection."""
        try:
            await self._collect_unsent()
            await self.event_outbox.save()
        except Exception:
            logger.exception("could not keep what was not sent yet")

    async def _wait_for_a_new_login(self, state: str, why: str, seconds: float) -> None:
        """Until setup stores another login, or it is time to try this one again. The relay counts refused
        logins against this address, which the owner's other devices share, so it is left alone meanwhile."""
        self.state = state
        logger.warning(why)
        retry_at = time.monotonic() + seconds
        read_at: Optional[int] = None
        while not self._stop_event.is_set() and time.monotonic() < retry_at:
            # Only a file that changed is read: on a Mac each read runs the Keychain's tool several times.
            written_at = self._config_written_at()
            if written_at != read_at:
                read_at = written_at
                if await self._adopt_stored_login():
                    return
            await self._sleep_or_stop(NEW_LOGIN_POLL_SECONDS)

    def _config_written_at(self) -> int:
        try:
            return os.stat(self.config_path).st_mtime_ns
        except OSError:
            return 0

    async def _adopt_stored_login(self) -> bool:
        """Switches to the login on disk if it is not the one in use, with everything else setup stored beside it, as
        a restart would."""
        try:
            stored = await asyncio.to_thread(load_config, self.config_path)
            check_ws_url(stored.relay_url)
        except (SecretStoreError, sqlite3.Error, OSError, ValueError, TypeError) as exc:
            logger.warning("could not read this computer's stored login: %s", type(exc).__name__)
            return False
        if (stored.relay_url, stored.device_token) == (self.config.relay_url, self.config.device_token):
            return False
        # Field by field, because other parts of the daemon hold this same object.
        for config_field in dataclasses.fields(stored):
            setattr(self.config, config_field.name, getattr(stored, config_field.name))
        self.observe_adapter.done_alerts = self.config.observe_done_alerts
        self.observe_adapter.set_required_entrypoints(frozenset(self.config.observe_entrypoints))
        # The keys and trusted phones of the account before. The next connection makes one from the new login, and no
        # phone it meets could open what was sealed with the old one.
        self.keyring = None
        self.event_outbox.clear()
        self._backoff = self.config.reconnect_initial_delay
        logger.info("found a new login, connecting with it")
        return True

    async def _connect_and_serve(self) -> None:
        self._last_close_code = None
        # A connection that went quiet without closing is noticed within fifteen seconds, so events are not sent into it for
        # long. The usual reasons for one, sleep and another network, are noticed sooner: see `_watch_link_loop`.
        # `close_timeout` is waited out twice on such a connection, for an answer that cannot come.
        async with connect(
            self.config.relay_url,
            max_size=RELAY_MESSAGE_MAX_BYTES,
            ping_interval=5,
            ping_timeout=10,
            close_timeout=1,
        ) as ws:
            try:
                await self._authenticate_and_serve(ws)
            finally:
                self._last_close_code = ws.close_code

    async def _authenticate_and_serve(self, ws) -> None:
        await self._sleep_or_stop(self._hello_not_before - time.monotonic())
        # The relay decides which versions work together; this only reports its own.
        await ws.send(json.dumps(self._hello()))
        reply = json.loads(await ws.recv())
        if reply.get("type") != "ack":
            raise websockets.exceptions.WebSocketException(
                f"relay did not acknowledge companion auth: {reply!r}"
            )

        self._backoff = self.config.reconnect_initial_delay  # reset on success
        self._quick_retry_available = True
        self.state = "connected"
        await self._serve_connection(self._make_link(ws, reply))

    def _make_link(self, ws: Any, ack: dict[str, Any]) -> Any:
        """The connection everything after the hello goes through. It seals what is sent and opens what arrives."""
        if self.keyring is None:
            self.keyring = Keyring(self.config, self.config_path)
        if isinstance(ack.get("device_id"), str):
            self.keyring.set_computer_id(ack["device_id"])
        return SealedLink(ws, self.keyring, self.event_outbox)

    async def _rotate_keys_loop(self, link: Any) -> None:
        # On every connection: a key made while a grant could not be delivered reaches the phones now.
        await link.send_grants()
        while not self._stop_event.is_set():
            try:
                due = self.keyring is not None and self.keyring.rotate_if_due()
            except (SecretStoreError, sqlite3.Error, OSError) as exc:
                # A locked Keychain or a full disk. The current key goes on working until the next look.
                logger.warning("could not renew the event key: %s", type(exc).__name__)
                due = False
            if due:
                await link.send_grants()
            await self._sleep_or_stop(KEY_ROTATION_CHECK_SECONDS)

    def _hello(self) -> dict[str, Any]:
        """The first message on every connection. `pending_request_ids` lets the relay drop inbox rows for requests
        this computer no longer waits on (answered while the relay was away, or lost in a restart)."""
        pending: list[str] = []
        for adapter in self.adapters:
            ids = getattr(adapter, "pending_request_ids", None)
            if callable(ids):
                pending.extend(ids())
        return {
            "token": self.config.device_token,
            "type": "hello",
            "version": COMPANION_VERSION,
            "capabilities": list(COMPANION_CAPABILITIES),
            "pending_request_ids": sorted(set(pending)),
        }

    async def _serve_connection(self, ws: "websockets.WebSocketClientProtocol") -> None:
        """Run heartbeat, inbound-action handling, and observe-session
        discovery concurrently until the connection drops or a stop is
        requested - whichever happens first tears down the others."""
        self._active_ws = ws
        tasks = [
            asyncio.create_task(self._heartbeat_loop(ws)),
            asyncio.create_task(self._rotate_token_loop()),
            asyncio.create_task(self._rotate_keys_loop(ws)),
            asyncio.create_task(self._receive_loop(ws)),
            asyncio.create_task(self._watch_link_loop(ws)),
            asyncio.create_task(self._watch_active_sessions(ws)),
            asyncio.create_task(self._stop_event.wait()),
        ]
        # Not one of `tasks`: it finishes, and the first of those to finish ends the connection. If a write fails, the
        # receive loop finds the connection closed too.
        resend = asyncio.create_task(ws.resend_unconfirmed()) if isinstance(ws, SealedLink) else None
        try:
            done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                exc = task.exception() if not task.cancelled() else None
                if exc is not None:
                    raise exc
        finally:
            self._active_ws = None
            if resend is not None:
                tasks.append(resend)
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            if isinstance(ws, SealedLink):
                ws.ended()
            # These forwarders were made for this connection. One left alone, idle on its queue, would keep its session
            # marked as forwarded, and the next connection would never start another.
            forwarder_tasks = list(self._forwarding.values())
            for task in forwarder_tasks:
                task.cancel()
            await asyncio.gather(*forwarder_tasks, return_exceptions=True)
            self._forwarding.clear()
            self._forwarding_adapter.clear()

    async def _rotate_token_loop(self) -> None:
        while not self._stop_event.is_set():
            await self._rotate_token_once()
            await self._sleep_or_stop(TOKEN_CHECK_SECONDS)

    async def _rotate_token_once(self) -> None:
        """Adopts the relay's replacement token if one is due. It is used only after it reads back from storage:
        using it retires the old one, so an unsaved one would lock this computer out at the next start. Every
        message carries the token, so the open connection moves over with the next heartbeat."""
        try:
            new = await asyncio.to_thread(request_next_token, self.config.relay_url, self.config.device_token)
        except (OSError, ValueError, http.client.HTTPException) as exc:  # the last for an answer that was cut off
            logger.debug("no new relay token: %s", type(exc).__name__)
            return
        if new is None:
            return
        try:
            await asyncio.to_thread(update_config_field, self.config_path, device_token=new)
            saved = (await asyncio.to_thread(load_config, self.config_path)).device_token
        except (SecretStoreError, sqlite3.Error, OSError) as exc:
            logger.warning("keeping the current relay token, the new one could not be saved: %s", type(exc).__name__)
            return
        if saved == new:
            self.config.device_token = new

    async def _heartbeat_loop(self, ws: "websockets.WebSocketClientProtocol") -> None:
        while True:
            await self._sleep_or_stop(self.config.heartbeat_interval)
            if self._stop_event.is_set():
                return
            heartbeat = {"token": self.config.device_token, "type": "heartbeat", "seq": self.heartbeats_sent}
            try:
                await asyncio.wait_for(ws.send(json.dumps(heartbeat)), HEARTBEAT_SEND_SECONDS)
            except asyncio.TimeoutError:
                raise websockets.exceptions.WebSocketException(
                    f"nothing could be sent for {HEARTBEAT_SEND_SECONDS:.0f} seconds"
                ) from None
            self.heartbeats_sent += 1

    async def _receive_loop(self, ws: "websockets.WebSocketClientProtocol") -> None:
        """The single reader of this connection. Acks for messages the
        daemon itself sent need no handling here (the sealed link settles
        the ones that confirm an event);
        `{"type": "action", ...}` is the relay pushing a phone's action
        (see relay/app.py's action-forwarding contract), and
        `{"type": "plan", ...}` the account's plan (plan_state.py).

        Actions run as independent tasks, unordered. `transfer` messages
        must not: a chunk handled before its offer, or before the chunk
        ahead of it, would be refused, so they go through a router that
        keeps each transfer's messages in arrival order."""
        router = attachments.TransferRouter(
            self.incoming_transfers,
            functools.partial(self._send_transfer, ws),
            outgoing=self.outgoing_transfers,
        )
        try:
            async for raw in ws:
                self._heard_at = time.time()
                try:
                    message = json.loads(raw)
                except (json.JSONDecodeError, TypeError):
                    # Its length only: an unparsable message may be a mangled transfer carrying file bytes.
                    logger.warning(
                        "dropping unparsable message from relay (%d chars)",
                        len(raw) if isinstance(raw, (str, bytes)) else 0,
                    )
                    continue
                if not isinstance(message, dict):
                    continue
                # In a running daemon this is always the sealed link; unit tests drive the loop with a plain socket.
                if isinstance(ws, SealedLink):
                    try:
                        message = await ws.receive(message)
                    except (SecretStoreError, sqlite3.Error, OSError) as exc:
                        # Opening a command records its id, so that it can never run twice. One that cannot be
                        # recorded (a full disk, a locked file) is not run, and the rest go on.
                        logger.error("dropping a message that could not be recorded: %s", type(exc).__name__)
                        continue
                    if message is None:
                        continue
                kind = message.get("type")
                if kind == "action":
                    task = asyncio.create_task(self._handle_action(ws, message.get("action") or {}))
                    self._action_tasks.add(task)
                    task.add_done_callback(self._action_tasks.discard)
                elif kind == "transfer":
                    router.dispatch(message.get("from_device_id"), message.get("transfer"))
                elif kind == "transfer_error":
                    router.on_transfer_error(
                        message.get("transfer_id"), message.get("detail"), limit=message.get("limit")
                    )
                elif kind == "error":
                    # What this computer sent was refused. An event over the rate limit is sent again by the link.
                    logger.warning("the relay refused a message: %s", str(message.get("detail"))[:64])
                elif kind == "plan":
                    # Applied here, in arrival order, so an action read after it already sees the new plan.
                    before = self.plan_state.tier
                    if self.plan_state.update(message):
                        logger.info("plan from relay: %s", self.plan_state.describe())
                    await self.accounts_view.note_plan(before)
        finally:
            await router.close()
            # The phone offers again after a reconnect; its offer finds the bytes already on disk. Downloads
            # likewise: the phone fetches again and its `accept` says where to resume.
            self.incoming_transfers.forget_open()
            if self.outgoing_transfers is not None:
                self.outgoing_transfers.forget_open()

    async def _send_transfer(self, ws: "websockets.WebSocketClientProtocol", device_id: str, transfer: dict) -> None:
        await ws.send(
            json.dumps({"token": self.config.device_token, "type": "transfer", "device_id": device_id, "transfer": transfer})
        )

    async def _session_accepts_attachments(self, session_id: str) -> bool:
        """A session this computer runs or can resume. Observed sessions are excluded: nothing can be sent into
        them. Nor are ended ones, which are never resumed: the message the files are for would be refused after
        the whole upload."""
        if self._adapter_for(session_id, include_observed=False) is not None:
            return True
        record = await asyncio.to_thread(session_registry.get_session, session_id, self.session_registry_path)
        return record is not None and record.status != "ended"

    async def _watch_limits(self) -> None:
        """A usage limit resets by the clock, whether or not the relay can be reached."""
        try:
            await self.waiting.start()
            await self.computer_chats.start()
        except Exception:
            logger.exception("could not see what became of the sessions that were going on by themselves")
        while not self._stop_event.is_set():
            for look in (self.agent_limits.tick, self.computer_chats.look, self.waiting.tick):
                try:
                    await look()
                except Exception:
                    logger.exception("looking at the usage limits failed")
            await self._sleep_or_stop(LIMITS_CHECK_SECONDS)

    async def _sweep_attachments_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                await asyncio.to_thread(self.handovers.sweep, time.time())
                await asyncio.to_thread(self.waiting.sweep, time.time())
                await asyncio.to_thread(self.computer_chats.sweep, time.time())
                removed = await asyncio.to_thread(self.attachments.sweep)
                if removed:
                    logger.info("attachments sweep removed %d expired files", removed)
            except Exception:
                logger.exception("attachments sweep failed")
            await self._sleep_or_stop(attachments.SWEEP_INTERVAL_SECONDS)

    async def _handle_action(self, ws: "websockets.WebSocketClientProtocol", action: dict[str, Any]) -> None:
        # Runs as a task of its own, so nothing else would report a failure.
        try:
            await self._dispatch_action(ws, action)
        except Exception:
            logger.exception("action failed: %s", _describe_action(action))

    # -- action dispatch -------------------------------------------------------------------------------------
    #
    # Two tables map an action's `kind` to its handler, so a new action is one entry and one small method, not
    # another branch in a long chain. `_action_handlers` holds the actions that name no session (listing,
    # settings, starting a session); `_session_handlers` holds the ones that act on a live session and are
    # given its adapter.

    def _build_action_handlers(self) -> dict[str, Callable[["websockets.WebSocketClientProtocol", dict], Awaitable[None]]]:
        handlers = merge_handlers(
            session_actions.ACTIONS,
            settings_actions.ACTIONS,
            project_actions.ACTIONS,
            attachment_actions.ACTIONS,
            account_actions.ACTIONS,
        )
        bound = {kind: functools.partial(handler, self) for kind, handler in handlers.items()}
        # Registered last so no module's entry can replace a refusal.
        for kind in _CREDENTIAL_ACTION_KINDS_REFUSED:
            bound[kind] = functools.partial(settings_actions.refuse_credential_action, self)
        return bound

    def _build_session_handlers(self) -> dict[str, Callable[[Any, str, dict], Awaitable[None]]]:
        handlers = merge_handlers(
            session_actions.SESSION_ACTIONS, files_git.SESSION_ACTIONS
        )
        return {kind: functools.partial(handler, self) for kind, handler in handlers.items()}

    async def _dispatch_action(self, ws: "websockets.WebSocketClientProtocol", action: dict[str, Any]) -> None:
        kind = action.get("kind")
        handler = self._action_handlers.get(kind)
        if handler is not None:
            await handler(ws, action)
            return
        await self._dispatch_session_scoped_action(ws, kind, action)

    # -- starting a session ----------------------------------------------------------------------------------

    async def _settle_accounts(self) -> None:
        await asyncio.to_thread(self.accounts.clean_up)
        await self._path_is_known()
        # What was found without the person's PATH can have been an older program, or none.
        self.accounts_view.changed()

    def _background(self, work: Coroutine[Any, Any, None]) -> None:
        """Runs beside everything else and ends with the daemon."""

        async def guarded() -> None:
            try:
                await work
            except Exception:
                logger.exception("work in the background failed")

        task = asyncio.create_task(guarded())
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)

    async def _path_is_known(self) -> None:
        if self.login_path is not None:
            await self.login_path.ready()

    async def _connect_claude_session(
        self,
        session_id: str,
        *,
        account: AgentAccount,
        cwd,
        model,
        permission_mode,
        sandbox,
        client_request_id,
        handed_over: Optional[HandedOver] = None,
    ) -> AdapterProtocol:
        try:
            await self._start_claude(
                session_id,
                account,
                cwd=cwd,
                model=model,
                permission_mode=permission_mode,
                client_request_id=client_request_id,
                **self._taken_over(session_id, handed_over),
            )
        except BaseException:
            self.handovers.drop_copy(session_id)
            raise
        return self.sdk_adapter

    def _files_sent_to(self, session_id: str) -> list[pathlib.Path]:
        folder = self.attachments.session_dir(session_id)
        return [folder] if folder.is_dir() else []

    def _taken_over(self, session_id: str, handed_over: Optional[HandedOver]) -> dict[str, Any]:
        """How a session starts that another one was handed over to: from the copy of its conversation."""
        if handed_over is None:
            return {}
        more: dict[str, Any] = {"origin": handed_over.origin}
        if handed_over.copy is not None:
            more.update(resume=str(self.handovers.keep_as(handed_over.copy, session_id)), fork=True)
        return more

    async def _start_claude(
        self, session_id: str, account: AgentAccount, *, cwd: Optional[str], origin: Optional[str] = None, **more: Any
    ) -> None:
        """Every start of a Claude session, new or resumed. Raises AccountUnusable when its account cannot be used.
        `origin` is the session it goes on from."""
        await self._path_is_known()
        await self.accounts.prepare(account)
        line = await self.accounts.line_of(session_id, origin)
        start = await self.accounts.start(account, session_id, cwd, line)
        if len(line) > 1:
            # The conversation it goes on with names the files that were sent to the sessions before it.
            more["more_dirs"] = [folder for before in line[1:] for folder in self._files_sent_to(before)]
        try:
            await self.sdk_adapter.connect(
                session_id,
                cwd=cwd,
                cli_path=start.run.cli_path,
                cli_env=start.run.env,
                settings=start.settings,
                allowed_tools=start.allowed_tools,
                tools_file=start.tools_file,
                account=_account_fields(account),
                **more,
            )
            if account.kind == FOLDER:
                self._background(self._look_at_company_again(session_id, account))
        finally:
            if start.tools_file is not None:
                # Claude Code reads it while it starts, and it can hold keys.
                await asyncio.to_thread(os.unlink, start.tools_file)

    async def _connect_codex_session(
        self,
        session_id: str,
        *,
        account: AgentAccount,
        cwd,
        model,
        permission_mode,
        sandbox,
        client_request_id,
        handed_over: Optional[HandedOver] = None,
    ) -> AdapterProtocol:
        begins_from = handed_over.thread_id if handed_over is not None else None
        await self._start_codex(
            session_id,
            account,
            cwd=cwd,
            model=model,
            permission_mode=permission_mode,
            sandbox=sandbox,
            client_request_id=client_request_id,
            thread_id=begins_from,
            fork=begins_from is not None,
        )
        return self.codex_adapter

    async def _look_at_company_again(self, session_id: str, account: AgentAccount) -> None:
        """A company can have conversations deleted sooner than it did at the last start, and Claude Code only hears of it
        now. What it runs then on this account would delete those of the others."""
        await asyncio.sleep(COMPANY_LOOK_SECONDS)
        refusal = await self.accounts.still_keeps(account)
        if refusal is None:
            return
        logger.warning("the company of account %s keeps conversations for a shorter time now; its session is stopped", account.id)
        await self.sdk_adapter.come_to_rest(session_id, STOPPING_SECONDS)
        await self.sdk_adapter.let_go_if_idle(session_id)
        await self.tell_of_session(self._active_ws, session_id, "error", message=str(refusal), code=refusal.code)
        self.accounts_view.changed()

    async def _start_codex(self, session_id: str, account: AgentAccount, **how: Any) -> None:
        """Every start of a Codex session, new or resumed. Raises AccountUnusable when its account cannot be used."""
        await self._path_is_known()
        await self.accounts.prepare(account)
        await self.codex_adapter.connect(
            session_id,
            api_key=self.config.codex_personal_api_key if account.kind == SECRET else None,
            env=account.env() or None,
            account=_account_fields(account),
            **how,
        )
        # Nothing waits for it: it is for the next time a phone offers a choice.
        self._background(self.codex_models.learn(account, self.codex_adapter.client_of(session_id)))

    async def _start_session_for_agent(
        self,
        ws: "websockets.WebSocketClientProtocol",
        agent: str,
        *,
        cwd: Optional[str],
        account: Optional[AgentAccount] = None,
        model: Optional[str] = None,
        permission_mode: Optional[str] = None,
        sandbox: Optional[str] = None,
        client_request_id: Optional[str] = None,
        handed_over: Optional[HandedOver] = None,
    ) -> str:
        """Starts a session with the chosen agent, on the usual account when none is given, notes it on this computer and begins forwarding its events. Returns its
        id. Shared by the `start_session` action and the agent-limit handoff, so there is one copy of the sequence.
        Callers must have validated `agent` against `_session_starters`. Raises whatever the adapter's connect raises,
        deliberately: each caller decides how to surface it (the action reports it to the phone; the handoff reports a
        failed result with a reason)."""
        session_id = str(uuid4())
        account = account or self.accounts.usual(agent)
        # The phone hears of the session only once it is noted: a change of its mode, or its end, would otherwise find
        # nothing to change, and the note made after it would undo it.
        self._starting.add(session_id)
        try:
            adapter = await self._session_starters[agent](
                session_id,
                account=account,
                cwd=cwd,
                model=model,
                permission_mode=permission_mode,
                sandbox=sandbox,
                client_request_id=client_request_id,
                handed_over=handed_over,
            )
            self.agent_limits.note_session(session_id, account)
            if adapter is self.codex_adapter:
                model = self.codex_adapter.model_of(session_id)  # not one that Codex does not have
            resolved_cwd = adapter.get_cwd(session_id)
            if resolved_cwd:
                try:
                    await self._record_started_session(
                        session_id,
                        adapter,
                        resolved_cwd,
                        model,
                        permission_mode,
                        account,
                        sandbox,
                        handed_over.origin if handed_over is not None else None,
                    )
                except (OSError, ValueError, sqlite3.Error):
                    # The session runs, so it must not be reported as failed over what is only noted for later.
                    logger.exception("could not note the start of session %s", session_id)
        finally:
            self._starting.discard(session_id)
        # Starting takes seconds, and the connection may have been replaced meanwhile. Between two of them the session
        # waits: the next connection forwards it from its first event.
        connection = self._connection_for(ws)
        if connection is not None:
            self._spawn_forwarder(connection, adapter, session_id)
        return session_id

    async def _record_started_session(
        self,
        session_id: str,
        adapter: AdapterProtocol,
        cwd: str,
        model: Optional[str],
        permission_mode: Optional[str],
        account: AgentAccount,
        sandbox: Optional[str] = None,
        origin: Optional[str] = None,
    ) -> None:
        # First, because it matters more than the list of recent projects.
        login = await self.accounts.login_now(account, self.codex_adapter.client_of(session_id))
        await self.accounts.note_used(account)
        async with self._session_registry_lock:
            # Not one that has ended already: a row written now would say that it still runs.
            if session_id in adapter.discover_sessions():
                await asyncio.to_thread(
                    session_registry.upsert_session,
                    session_id,
                    cwd=cwd,
                    model=model,
                    permission_mode=permission_mode,
                    has_messages=False,
                    login=login.to_json() if login is not None else None,
                    account=account.id,
                    agent=account.agent,
                    sandbox=sandbox,
                    thread_id=self.codex_adapter.thread_of(session_id) if adapter is self.codex_adapter else None,
                    origin=origin,
                    path=self.session_registry_path,
                )
        async with self._recents_lock:
            await asyncio.to_thread(projects.record_recent, cwd, self.recents_path)

    # -- session-scoped actions ------------------------------------------------------------------------------

    async def _resolve_session_adapter(self, kind: Optional[str], session_id: str) -> Optional[AdapterProtocol]:
        """The adapter that owns this session, resuming a Claude session from the registry when needed.

        For the kinds that need a live client (`_RESUME_WORTHY_ACTION_KINDS`) an observed (read-only) session is
        not good enough, so a resume is tried before falling back to it; for the rest, resume is the fallback."""
        if kind not in _RESUME_WORTHY_ACTION_KINDS:
            adapter = self._adapter_for(session_id)
            if adapter is not None:
                return adapter
        # A message waits its turn here even when the session is there already: one that is still starting for an earlier
        # message would take the later one first.
        async with self._resume_locks.setdefault(session_id, asyncio.Lock()):
            if kind not in _RESUME_WORTHY_ACTION_KINDS:
                return self._adapter_for(session_id) or await self._try_resume_session(session_id)
            adapter = self._adapter_for(session_id, include_observed=False)
            if adapter is not None and adapter.is_active(session_id) is not False:
                return adapter
            # None has it, or the one that does lost its process, where a message would wait for ever.
            resumed = await self._try_resume_session(session_id)
            if resumed is not None or adapter is not None:
                return resumed
            return self._adapter_for(session_id)

    async def _end_resting_session(self, ws: "websockets.WebSocketClientProtocol", session_id: str) -> bool:
        """Ends a session of ours that has no process, without starting one for it. That would only cost time, and one that
        cannot be taken up any more could never be ended. False for any other session."""
        # After a start that is under way: it would bring back what was ended meanwhile.
        async with self._resume_locks.setdefault(session_id, asyncio.Lock()):
            adapter = self._adapter_for(session_id, include_observed=False)
            if adapter is not None and adapter.is_active(session_id):
                return False
            async with self._session_registry_lock:
                saved = await asyncio.to_thread(session_registry.get_session, session_id, self.session_registry_path)
                if saved is None or saved.status == "ended":
                    return False
                await asyncio.to_thread(session_registry.mark_session_ended, session_id, self.session_registry_path)
        self._cannot_go_on.pop(session_id, None)
        self.agent_limits.note_over(session_id)
        await self.tell_of_session(ws, session_id, "session_ended", reason="disconnected")
        return True

    async def _report_session_unavailable(self, ws: "websockets.WebSocketClientProtocol", session_id: str) -> None:
        """Tell the phone no adapter owns this session (e.g. after the computer rebooted mid-session), so a tap on
        "End session" or "Catch me up" does not silently do nothing. Only for a phone that is looking now: kept by the
        relay, it would tell one that catches up later that a session is lost which has been brought back since."""
        await self._send_direct_event(ws, session_id, "session_unavailable", transient=True)

    async def report_cannot_go_on(
        self,
        ws: "websockets.WebSocketClientProtocol",
        session_id: str,
        action: dict[str, Any],
        why: AccountUnusable,
    ) -> None:
        """This session cannot go on now, for a reason the person can do something about. Its conversation is still
        there, so it is not reported as lost. A message is confirmed first, or the phone would send it again and
        again."""
        told = str(why)
        if action.get("kind") == "send_message":
            message, _ = await session_actions.accept_message(self, session_id, action)
            if message is not None:
                await message.note_delivered(self)
                await self.tell_of_session(ws, session_id, "user_message", **message.echo())
            told = f"Your message was not sent. {told}"
        await self.tell_of_session(ws, session_id, "error", message=told, code=why.code)

    def _connection_for(self, ws: Any) -> Any:
        """The connection to use now for something that began on `ws`: the one that replaced it, or None between two."""
        if self._active_ws is not None or ws is None:
            return self._active_ws
        return None if isinstance(ws, SealedLink) and ws.is_over else ws

    async def _send_direct_event(
        self,
        ws: "websockets.WebSocketClientProtocol",
        session_id: str,
        type_: str,
        *,
        transient: bool = False,
        **data: Any,
    ) -> None:
        """An event for a session no adapter has: it goes straight out on `ws`, outside any session's stream."""
        event = {
            "session_id": session_id,
            "event_id": 0,
            "type": type_,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "data": _redact_secrets(data, self._secret_values()),
        }
        if transient or type_ in TRANSIENT_EVENT_TYPES:
            event["transient"] = True
        await (self._connection_for(ws) or ws).send(
            json.dumps({"token": self.config.device_token, "type": "event", "event": event})
        )

    async def emit_session_event(
        self, ws: "websockets.WebSocketClientProtocol", session_id: str, type_: str, **data: Any
    ) -> None:
        """An answer about a session that must not start or resume it: through the adapter that already has the
        session, or straight out on `ws` when none does."""
        adapter = self._adapter_for(session_id)
        if adapter is not None:
            adapter.emit_custom(session_id, type_, **data)
        else:
            await self._send_direct_event(ws, session_id, type_, **data)

    async def tell_of_session(
        self, ws: "websockets.WebSocketClientProtocol", session_id: str, type_: str, **data: Any
    ) -> None:
        """An event of a session that did not come from its agent, whether the session runs now or rests. It counts for
        what a restart leaves open."""
        for adapter in (self.sdk_adapter, self.codex_adapter):
            if adapter.is_active(session_id):
                adapter.emit_custom(session_id, type_, **data)
                return
        await self._send_direct_event(ws, session_id, type_, **data)
        await self._note_open_turn("claude_code", session_id, type_, data)

    async def _dispatch_session_scoped_action(
        self, ws: "websockets.WebSocketClientProtocol", kind: Optional[str], action: dict[str, Any]
    ) -> None:
        session_id = action.get("session_id")
        if not session_id:
            logger.warning("action missing session_id: %s", _describe_action(action))
            return
        if kind == "respond_to_permission" and self.login_gate.asks(session_id, action.get("request_id")):
            await self.login_gate.answer(ws, session_id, action)
            return
        # Before the question about the account: there is nothing to agree to when the message cannot be sent at all.
        if kind in SENDING_KINDS and await self.continued.refuses(ws, session_id, action):
            return
        if kind in SENDING_KINDS:
            # Beside the message: waited for here, one sent right after it could overtake it.
            self._background(self._note_person(session_id))
            if await self.login_gate.holds(ws, session_id, action):
                return
        if kind == "continue_session":
            await self.continued.on_continue(ws, session_id, action)
            return
        if kind == "hand_over":
            # Not to the session itself: one at rest is handed over without waking it on its own account.
            await self.handovers.on_hand_over(ws, session_id, action)
            return
        going_on = {
            "continue_at_reset": self.waiting.on_continue_at_reset,
            "cancel_continue": self.waiting.on_cancel,
            "continue_now": self.waiting.on_continue_now,
        }.get(kind or "")
        if going_on is not None:
            await going_on(ws, session_id, action)
            return
        if kind == "resolve_agent_limit_offer" and await self.computer_chats.has(session_id):
            # No adapter has it once it has been quiet for hours, and looking for one would take the chat over.
            await self.agent_limits.resolve_agent_limit_offer(None, session_id, action)
            return
        if kind == "end_session":
            await self.login_gate.forget(ws, session_id)
            if await self._end_resting_session(ws, session_id):
                return
        folder = await self._folder_of_a_resting_session(kind, session_id)
        adapter = folder if folder is not None else await self._resolve_session_adapter(kind, session_id)
        if adapter is None:
            why = self._cannot_go_on.pop(session_id, None)
            if why is not None:
                await self.report_cannot_go_on(ws, session_id, action, why)
                return
            logger.warning("action for unknown session_id: %s", _describe_action(action))
            await self._report_session_unavailable(ws, session_id)
            return
        handler = self._session_handlers.get(kind)
        try:
            if handler is None:
                logger.warning("unknown action kind: %r", kind)
            else:
                await handler(adapter, session_id, action)
                if kind in SENDING_KINDS:
                    await self.login_gate.went_out(session_id)
        except Exception:
            logger.exception("action %r failed for session %r", kind, session_id)
        if folder is not None:
            for type_, data in folder.answers:
                await self._send_direct_event(ws, session_id, type_, **data)

    async def _note_person(self, session_id: str) -> None:
        """The person has written to this session."""
        await self.waiting.note_person(session_id)
        await self.computer_chats.note_person(session_id)

    async def _folder_of_a_resting_session(self, kind: Optional[str], session_id: str) -> Optional[_FolderOnly]:
        """The folder of a session that this computer knows and is not running, for an action that needs nothing else. It
        keeps a look at the files of an old session from starting a Claude process that nobody asked for. None for every
        other case, which goes on as usual; an ended session is one of them, because it has to be refused."""
        if kind not in _FOLDER_ACTION_KINDS or self._adapter_for(session_id) is not None:
            return None
        try:
            async with self._session_registry_lock:
                saved = await asyncio.to_thread(session_registry.get_session, session_id, self.session_registry_path)
        except Exception:
            logger.exception("session_registry read failed while looking for the folder of %r", session_id)
            return None
        # Looked at again: the session may have been brought back meanwhile, and its answers then belong on its stream.
        if saved is None or saved.status == "ended" or self._adapter_for(session_id) is not None:
            return None
        return _FolderOnly(saved.cwd)

    async def _gather_active_sessions(self) -> list[dict[str, Any]]:
        """Every session this computer knows of, for the phone's list and for `_count_active_sessions`: the live ones of
        all three adapters and, with `active: False`, those the registry remembers from before a restart that nothing
        has resumed yet."""
        live_sdk_session_ids = set(self.sdk_adapter.discover_sessions())
        sessions = [
            {
                "session_id": sid,
                "cwd": self.sdk_adapter.get_cwd(sid),
                "mode": "sdk_owned",
                "active": bool(self.sdk_adapter.is_active(sid)),
                "agent": "claude_code",
            }
            for sid in live_sdk_session_ids
        ] + [
            {
                "session_id": sid,
                "cwd": self.codex_adapter.get_cwd(sid),
                "mode": "sdk_owned",
                "active": bool(self.codex_adapter.is_active(sid)),
                "agent": "codex",
            }
            for sid in self.codex_adapter.discover_sessions()
        ] + [
            {
                "session_id": sid,
                "cwd": self.observe_adapter.get_cwd(sid),
                "mode": "observe_only",
                "active": bool(self.observe_adapter.is_active(sid)),
                "agent": self.observe_adapter.get_agent(sid) or "claude_code",
            }
            for sid in self.observe_adapter.discover_sessions()
        ]
        live = live_sdk_session_ids | set(self.codex_adapter.discover_sessions())
        # A restart empties the adapters' memory, so these are listed from the registry, without starting them.
        try:
            async with self._session_registry_lock:
                known = await asyncio.to_thread(
                    session_registry.list_known_sessions, status="active", path=self.session_registry_path
                )
        except Exception:
            # The live sessions are still worth sending without the ones the registry remembers.
            logger.exception("session_registry read failed while listing active sessions")
            known = []
        sessions.extend(
            {
                "session_id": record.session_id,
                "cwd": record.cwd,
                "mode": "sdk_owned",
                "active": False,
                "agent": record.agent,
            }
            for record in known
            if record.session_id not in live
        )
        try:
            accounts = await self.accounts.of_past_sessions([session["session_id"] for session in sessions])
        except (sqlite3.Error, OSError):
            logger.exception("could not tell which accounts the sessions run on")
            accounts = {}
        for session in sessions:
            if session["session_id"] in accounts:
                session["account_id"] = accounts[session["session_id"]]
        return sessions

    async def _count_active_sessions(self) -> int:
        """How many sessions a restart would cut off, which `precheck` and `update` ask. An idle one is none of them: its
        next message takes it up again."""
        sessions = await self._gather_active_sessions()
        # An observed session runs in its own terminal or app, and goes on there whatever happens to this daemon.
        return sum(
            1
            for session in sessions
            if session["active"]
            and session["mode"] == "sdk_owned"
            and self.open_turns.is_open(session["session_id"])
        )

    async def _persist_sdk_session_registry(
        self, session_id: str, *, model: Optional[str] = None, permission_mode: Optional[str] = None
    ) -> None:
        """Records a live change of mode or model, so that a resume after a restart picks it up; the change itself has
        been applied already. None leaves that field as saved.

        A session marked ended is left alone: upsert_session sets the status to 'active', so a change that raced with
        `end_session` would bring back a session the user ended."""
        cwd = self.sdk_adapter.get_cwd(session_id)
        if cwd is None:
            return  # shouldn't happen for a live SDK session, but never crash persistence over it
        # Read and written under one lock: two changes at once would otherwise each save over the other's.
        async with self._session_registry_lock:
            saved = await asyncio.to_thread(session_registry.get_session, session_id, self.session_registry_path)
            if saved is not None and saved.status == "ended":
                return
            await asyncio.to_thread(
                session_registry.upsert_session,
                session_id,
                cwd=cwd,
                model=model if model is not None else (saved.model if saved is not None else None),
                permission_mode=(
                    permission_mode if permission_mode is not None else (saved.permission_mode if saved is not None else None)
                ),
                path=self.session_registry_path,
            )

    async def save_codex_settings(self, session_id: str, **changed: Optional[str]) -> None:
        """The same for a Codex session's model, sandbox or permission mode. A resume without the sandbox the person chose
        would give a read-only session more access, and one without the mode would stop asking them."""
        async with self._session_registry_lock:
            await asyncio.to_thread(session_registry.set_codex_settings, session_id, changed, self.session_registry_path)

    def _adapter_for(self, session_id: str, *, include_observed: bool = True) -> Optional[AdapterProtocol]:
        # In the order of self.adapters, so a Claude session this companion runs is found before the same one observed
        # from its transcript. `include_observed=False` is for a caller that has to try a resume first (see
        # _RESUME_WORTHY_ACTION_KINDS).
        adapters = self.adapters if include_observed else [a for a in self.adapters if a is not self.observe_adapter]
        for adapter in adapters:
            if session_id in adapter.discover_sessions():
                return adapter
        return None

    async def _try_resume_session(self, session_id: str) -> Optional[AdapterProtocol]:
        """Reconnects a session the daemon no longer holds, so an action for it after a companion restart is
        delivered rather than lost: a restart empties sdk_adapter's in-memory sessions, but the phone still knows
        the id.

        A session with a transcript is resumed from it, in the transcript's own cwd. A session with none, which the
        registry says never got a message, is started again under the same id in its saved cwd: the CLI writes a
        transcript only with the first message, so there is nothing to resume and nothing to lose. A missing
        transcript for a session that did have messages means the CLI cleaned it up, and starting afresh there
        would quietly drop the conversation, so that, like an id this machine never knew, gets None.

        Settings come from the registry when it has them, else the SDK defaults. An ended session gets None even
        with its transcript still on disk: ending must stay final. So does a registry that can't be read, since
        that check can't then be made, and a connect that fails."""
        try:
            async with self._session_registry_lock:
                saved = await asyncio.to_thread(
                    session_registry.get_session, session_id, self.session_registry_path
                )
        except Exception:
            logger.exception("session_registry read failed while resuming %r - refusing to resume", session_id)
            return None
        # A resume writes to the transcript, and another program may be writing to this one.
        if saved is None and await self.continued.belongs_elsewhere(session_id):
            return None
        if saved is not None and saved.status == "ended":
            return None
        if saved is not None and saved.agent == CODEX:
            return await self._resume_codex_session(saved)
        account = await self.login_gate.account_of(session_id, saved)
        refusal = await self.accounts.refusal(account)
        if account is None or refusal is not None:
            if refusal is not None:
                self._cannot_go_on[session_id] = refusal
            return None
        cwd = await asyncio.to_thread(
            history.find_transcript_cwd, session_id, str(self.observe_adapter.projects_dir)
        )
        resume: dict[str, Any] = {"resume": session_id}
        if cwd is None:
            if saved is None or saved.has_messages is not False:
                return None
            cwd = saved.cwd
            # One that was handed over begins with the conversation it was given, until it has one of its own.
            copy = self.handovers.copy_of(session_id)
            resume = {"resume": str(copy), "fork": True} if copy is not None else {}
        try:
            await self._start_claude(
                session_id,
                account,
                cwd=cwd,
                origin=saved.origin if saved is not None else None,
                **resume,
                model=saved.model if saved is not None else None,
                permission_mode=saved.permission_mode if saved is not None else None,
                read_context=await self.login_gate.may_read(session_id),
            )
        except AccountUnusable as exc:
            logger.info("the account of session %r cannot be used now", session_id)
            self._cannot_go_on[session_id] = exc
            return None
        except SessionStartError as exc:
            logger.error("claude would not go on with session %r", session_id)
            self._cannot_go_on[session_id] = AccountUnusable(
                f"Claude Code would not go on with this chat: {exc.said}"
            )
            return None
        except Exception:
            logger.exception("failed to resume SDK-owned session %r", session_id)
            return None
        if self.sdk_adapter.is_active(session_id) is None:
            return None  # ended while it was starting; the note below would bring it back
        resolved_cwd = self.sdk_adapter.get_cwd(session_id) or cwd
        async with self._session_registry_lock:
            await asyncio.to_thread(
                session_registry.upsert_session,
                session_id,
                cwd=resolved_cwd,
                model=saved.model if saved is not None else None,
                permission_mode=saved.permission_mode if saved is not None else None,
                account=account.id,
                path=self.session_registry_path,
            )
        await self.accounts.note_used(account)
        self.agent_limits.note_session(session_id, account)
        return self.sdk_adapter

    async def _resume_codex_session(self, saved: session_registry.SessionRecord) -> Optional[CodexAdapter]:
        """The same for a Codex session: from its own conversation, or anew under its id when it never had one."""
        session_id = saved.session_id
        account = await self.login_gate.account_of(session_id, saved)
        refusal = await self.accounts.refusal(account)
        if account is None or refusal is not None:
            if refusal is not None:
                self._cannot_go_on[session_id] = refusal
            return None
        begin = {"thread_id": saved.thread_id}
        if saved.has_messages is False:
            begin = {"thread_id": await self._thread_begun_from(saved), "fork": True} if saved.origin else {"thread_id": None}
        elif saved.thread_id is None:
            return None
        try:
            await self._start_codex(
                session_id,
                account,
                cwd=saved.cwd,
                model=saved.model,
                sandbox=saved.sandbox,
                permission_mode=saved.permission_mode,
                **begin,
            )
        except AccountUnusable as exc:
            self._cannot_go_on[session_id] = exc
            return None
        except CodexCannotAsk as exc:
            self._cannot_go_on[session_id] = AccountUnusable(str(exc))
            return None
        except CodexThreadGone:
            self._cannot_go_on[session_id] = AccountUnusable(
                "Codex no longer has this conversation on your computer, so it cannot go on. Start a new session."
            )
            return None
        except Exception:
            logger.exception("failed to resume Codex session %r", session_id)
            # The conversation is there: reported as lost, it would be given up for a moment's trouble.
            self._cannot_go_on[session_id] = AccountUnusable("Codex could not go on just now. Try again in a moment.")
            return None
        async with self._session_registry_lock:
            await asyncio.to_thread(
                session_registry.upsert_session,
                session_id,
                cwd=saved.cwd,
                model=self.codex_adapter.model_of(session_id),
                permission_mode=saved.permission_mode,
                account=account.id,
                thread_id=self.codex_adapter.thread_of(session_id),
                path=self.session_registry_path,
            )
        await self.accounts.note_used(account)
        self.agent_limits.note_session(session_id, account)
        return self.codex_adapter

    async def _thread_begun_from(self, saved: session_registry.SessionRecord) -> Optional[str]:
        async with self._session_registry_lock:
            origin = await asyncio.to_thread(session_registry.get_session, saved.origin, self.session_registry_path)
        return origin.thread_id if origin is not None else saved.thread_id

    async def _watch_active_sessions(self, ws: "websockets.WebSocketClientProtocol") -> None:
        """Begins forwarding, on this connection, for every session that has none: an observed one just discovered
        (there is no callback for that, only the list) and one whose forwarder ended with the connection before.

        One session id can be in ObserveAdapter and in one of our own adapters at once: ObserveAdapter reads the same
        transcripts, and can see a new file before that session's own start or resume has finished. Ours is
        authoritative. A forwarder that ObserveAdapter got in first is replaced, or the session's own events would never
        be sent."""
        await self._close_left_open(ws)
        await self.waiting.tell_what_is_left()
        while True:
            await self._sleep_or_stop(self.config.observe_scan_interval)
            if self._stop_event.is_set():
                return
            authoritative_ids = set(self.sdk_adapter.discover_sessions()) | set(self.codex_adapter.discover_sessions())
            for adapter in self.adapters:
                for session_id in adapter.discover_sessions():
                    if session_id in self._starting and adapter is not self.observe_adapter:
                        continue
                    if session_id in authoritative_ids:
                        if adapter is self.observe_adapter:
                            # The same conversation, read from its transcript as well: kept, it would wait in memory
                            # and be sent a second time when the session ends.
                            adapter.forget(session_id)
                            continue
                        if self._forwarding_adapter.get(session_id) is self.observe_adapter:
                            await self._reclaim_forwarder(session_id)
                    self._spawn_forwarder(ws, adapter, session_id)
            for adapter in (self.sdk_adapter, self.codex_adapter):
                for session_id in adapter.leaving_sessions():
                    self._spawn_forwarder(ws, adapter, session_id)

    async def _read_left_open(self) -> list[OpenTurn]:
        try:
            rows = await asyncio.to_thread(
                session_registry.list_known_sessions, status="active", path=self.session_registry_path
            )
            self._can_go_on = {row.session_id for row in rows}
            return await asyncio.to_thread(self.open_turns.left_by_last_run)
        except (sqlite3.Error, OSError, ValueError):
            logger.exception("could not read what the last run left open")
            return []

    async def _close_left_open(self, ws: "websockets.WebSocketClientProtocol") -> None:
        """Tells the phone what the end of the last run did to the sessions it had: their agents stopped with it, so
        nothing waits for an answer any more and a turn that was under way is not going on. A session closed here is
        taken off the list only after it was sent, so a connection that drops leaves the rest for the next one."""
        while self._left_open:
            turn = self._left_open[0]
            if self._closing is None:
                self._closing = self._what_became_of(turn)
            while self._closing:
                # Off the list before it is sent: from there on the link keeps it, and sends it on the next connection if
                # this one fails.
                type_, data = self._closing.pop(0)
                await self._send_direct_event(ws, turn.session_id, type_, **data)
            self._closing = None
            self._left_open.pop(0)
            try:
                await self.handovers.note_turn_over(turn.session_id)
                await asyncio.to_thread(self.open_turns.forget, turn.session_id)
            except (sqlite3.Error, OSError):
                logger.exception("could not clear what the last run left open")

    def _what_became_of(self, turn: OpenTurn) -> list[tuple[str, dict[str, Any]]]:
        """The events that tell the phone, as (type, data)."""
        # The error below says why; a request left over from a turn that had ended says so itself.
        why = "" if turn.turn_open else RESTARTED
        events: list[tuple[str, dict[str, Any]]] = [
            ("permission_resolved", {"request_id": request_id, "decision": "deny", "message": why})
            for request_id in turn.requests
        ]
        # One that a message from the phone has already brought back is at work again.
        if self._adapter_for(turn.session_id, include_observed=False) is None:
            if turn.agent == "codex" and turn.session_id not in self._can_go_on:
                # Started by a companion that did not write down which conversation of Codex's it was.
                events.append(("session_ended", {"reason": "companion restarted"}))
            elif turn.turn_open:
                events.append(("error", {"message": f"{RESTARTED} {SEND_TO_GO_ON}"}))
        return events

    async def _note_open_turn(self, agent: Optional[str], session_id: str, type_: str, data: dict[str, Any]) -> None:
        # An observed session runs in its own terminal or app and outlives this companion.
        if agent is None or not self.open_turns.note(session_id, agent, type_, data):
            return
        try:
            # Shielded: a companion that is stopped while this waits for a thread would drop it, and call a turn interrupted
            # after its next start that had ended.
            await asyncio.shield(asyncio.get_running_loop().run_in_executor(None, self.open_turns.save, session_id))
        except (sqlite3.Error, OSError):
            logger.exception("could not record where session %r stands", session_id)

    async def _reclaim_forwarder(self, session_id: str) -> None:
        """Ends an ObserveAdapter forwarder for a session that one of our own adapters has, so that `_spawn_forwarder`
        can give its place to the right one."""
        task = self._forwarding.pop(session_id, None)
        self._forwarding_adapter.pop(session_id, None)
        if task is not None:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

    def _spawn_forwarder(self, ws: "websockets.WebSocketClientProtocol", adapter, session_id: str) -> None:
        """The only place a forwarder task is created, so `self._forwarding`
        always reflects reality: every entry is a task bound to `ws`,
        removed either when its session naturally ends (`_forward_events`'s
        `finally`) or when `_serve_connection` tears down the connection
        it was spawned against (see that method's cleanup)."""
        if session_id in self._forwarding:
            return
        self._forwarding[session_id] = asyncio.create_task(self._forward_events(ws, adapter, session_id))
        self._forwarding_adapter[session_id] = adapter

    async def _forward_events(self, ws: "websockets.WebSocketClientProtocol", adapter, session_id: str) -> None:
        try:
            async for event in adapter.subscribe(session_id):
                try:
                    await self._send_event(ws, event)
                finally:
                    # Also when the write failed: the event is kept and reaches the phone on the next connection, and
                    # this computer must know what the phone then knows.
                    await self._note_forwarded(adapter, session_id, event)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("event forwarding failed for session %r", session_id)
        finally:
            self._forwarding.pop(session_id, None)
            self._forwarding_adapter.pop(session_id, None)

    async def _note_forwarded(self, adapter, session_id: str, event: Event) -> None:
        await self._note_open_turn(
            self.agent_limits.agent_for_adapter(adapter), session_id, event.type, event.data
        )
        own = adapter in (self.sdk_adapter, self.codex_adapter)
        # Every way a session stops (end, interrupt, disconnect, a crash, the stream ending) emits
        # session_ended, so this is where the registry learns it, whichever path got there. Observed
        # sessions have no registry row.
        # A crash is not an end: the conversation is on disk, and the next message for it resumes it.
        if (
            own
            and event.type == "session_ended"
            and event.data.get("reason") != "crashed"
        ):
            async with self._session_registry_lock:
                await asyncio.to_thread(
                    session_registry.mark_session_ended, session_id, self.session_registry_path
                )
        # Claude changes its mode by itself too, and a resume starts it in the saved one.
        if adapter is self.sdk_adapter and event.type == "session_permission_mode":
            await self._persist_sdk_session_registry(session_id, permission_mode=event.data["permission_mode"])
        # Every message reaches the agent echoed as user_message, whether the phone sent it or a handoff
        # seeded it, so this is where the registry learns the session has a conversation to resume.
        if (
            own
            and event.type == "user_message"
            and session_id not in self._recorded_first_message
        ):
            async with self._session_registry_lock:
                await asyncio.to_thread(
                    session_registry.mark_session_has_messages, session_id, self.session_registry_path
                )
            self._recorded_first_message.add(session_id)
        # Every adapter event crosses here on its way to the phone, so this is where a real rate_limit
        # reading raises, escalates or clears an agent-limit offer. Only real readings count, never
        # rate_limit_estimate: a guess must not raise an offer. Observed sessions never emit rate_limit.
        agent = self.agent_limits.agent_for_adapter(adapter)
        if agent is None:
            return
        if event.type == "rate_limit":
            self.agent_limits.handle_rate_limit_reading(session_id, agent, event.data)
        elif event.type == "error" and event.data.get("code") in (LIMIT, SIGNED_OUT):
            self.agent_limits.note_stopped(session_id, event.data["code"])
        elif event.type == "error":
            await self.waiting.note_failed(session_id)
            self.agent_limits.note_turn_over(session_id)
        elif event.type == "waiting_for_input":
            self.agent_limits.note_turn_over(session_id)
        elif event.type in _ANSWERS and not event.data.get("refused"):
            self.agent_limits.note_answer(session_id)
        elif event.type == "session_ended" and event.data.get("reason") != "crashed":
            self.agent_limits.note_over(session_id)
        elif event.type == "session_ended":
            await self.waiting.note_failed(session_id)
            self.agent_limits.note_turn_over(session_id)

    async def change_model(self, session_id: str, model: str) -> bool:
        """The session's next turn runs on this model. A resting one is brought back for it."""
        adapter = await self._resolve_session_adapter("send_message", session_id)
        if adapter is self.sdk_adapter and await self.sdk_adapter.set_session_model(session_id, model):
            await self._persist_sdk_session_registry(session_id, model=model)
            return True
        return False

    async def use_default_model(self, session_id: str) -> None:
        await self.sdk_adapter.use_default_model(session_id)
        async with self._session_registry_lock:
            await asyncio.to_thread(session_registry.clear_model, session_id, self.session_registry_path)

    async def send_to_session(self, session_id: str, text: str) -> None:
        """A message this computer writes in the person's place, shown in the chat like one of theirs."""
        adapter = self.codex_adapter if session_id in self.codex_adapter.discover_sessions() else self.sdk_adapter
        await adapter.send_message(session_id, text)

    async def end_unused_session(self, session_id: str) -> None:
        """One this computer has just started by itself, and that has nothing to do after all."""
        adapter = self.codex_adapter if session_id in self.codex_adapter.discover_sessions() else self.sdk_adapter
        await adapter.disconnect(session_id)

    async def claude_run_for(self, session_id: str) -> Optional[ClaudeRun]:
        """How to have Claude read this session's conversation for a summary: on the session's own account, and None
        when that one cannot be used now."""
        try:
            account = await self.accounts.of_session(session_id)
            if account is None or not await self.login_gate.may_read(session_id):
                return None
            await self.accounts.prepare(account)
            return await self.accounts.run(account)
        except AccountUnusable:
            return None
        except (sqlite3.Error, OSError):
            logger.exception("could not find out which account session %r runs on", session_id)
            return None

    async def account_for_overview(self, session_id: Any) -> Optional[AgentAccount]:
        """Who may be given the notes of a session for the written overview. None when nobody may: its account was removed,
        or its login is another than the chat's now. The usual account for a Codex session, whose notes Claude writes
        up as well, and for notes that do not say whose they are, as from an older phone."""
        if not isinstance(session_id, str) or not session_id:
            return self.accounts.usual(CLAUDE)
        try:
            account = await self.accounts.of_session(session_id)
            if account is None or not await self.login_gate.may_read(session_id):
                return None
        except (sqlite3.Error, OSError):
            logger.exception("could not find out whose session %r is", session_id)
            return None
        return account if account.agent == CLAUDE else self.accounts.usual(CLAUDE)

    def _secret_values(self) -> tuple[str, ...]:
        """The secrets to take out of what is forwarded: any session's output can quote one of them."""
        return tuple(
            value
            for value in (
                self.config.device_token,
                self.config.personal_oauth_token,
                self.config.codex_personal_api_key,
            )
            if value
        )

    def _wire_event(self, event: Event) -> dict[str, Any]:
        wire = event.to_dict()
        wire["data"] = _redact_secrets(wire["data"], self._secret_values())
        return wire

    async def _send_event(self, ws: "websockets.WebSocketClientProtocol", event: Event) -> None:
        await ws.send(json.dumps({"token": self.config.device_token, "type": "event", "event": self._wire_event(event)}))

    async def _sleep_or_stop(self, delay: float) -> None:
        """Sleep for `delay` seconds, but wake immediately if `stop()` is called."""
        try:
            await asyncio.wait_for(self._stop_event.wait(), timeout=delay)
        except asyncio.TimeoutError:
            pass


SETUP_POLL_SECONDS = 5.0


def wait_for_config(
    config_path: str,
    poll_seconds: float = SETUP_POLL_SECONDS,
    sleep: Callable[[float], None] = time.sleep,
) -> CompanionConfig:
    """The config, waiting for `afk-agents setup` to write it if there is none yet.

    Homebrew installs the background service before the computer is paired. Exiting here would make launchd and
    systemd restart the daemon in a tight loop until setup runs; waiting keeps the service running and lets it start
    working as soon as setup finishes, without a restart."""
    announced = False
    unreadable = False
    while True:
        try:
            return load_config(config_path, confirm_secrets=True)
        except FileNotFoundError:
            if not announced:
                logger.info("Not set up yet - waiting for `afk-agents setup` to pair this computer")
                announced = True
            sleep(poll_seconds)
        except SecretStoreError as exc:
            # Retried rather than exiting: a locked Keychain clears on its own, and a restart loop would not help.
            if not unreadable:
                logger.error("Cannot read this computer's secrets: %s", exc)
                unreadable = True
            sleep(poll_seconds)


ALREADY_RUNNING = (
    "The companion is already running on this computer, so this copy did not start.\n"
    "To run it here instead, stop the other one first: `brew services stop afk-agents` "
    "(`systemctl --user stop afk-agents` on Linux)."
)


async def run_until_stopped(daemon: Any) -> None:
    """Runs until the service manager ends it (an update, a restart, the computer shutting down). It sends SIGTERM, which
    without this ends the process on the spot, and with it what has not been written down."""
    loop = asyncio.get_running_loop()
    loop.add_signal_handler(signal.SIGTERM, daemon.stop)
    try:
        await daemon.run()
    finally:
        loop.remove_signal_handler(signal.SIGTERM)


def main(config_path: Optional[str] = None, status_socket_path: Optional[str] = None) -> None:
    # The service manager writes these lines to a file as they are, so the time has to be in them.
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s:%(name)s:%(message)s")
    resolved_config_path = config_path or DEFAULT_SESSION_REGISTRY_PATH
    # Someone at a terminal is told; the background service has nobody to tell, and exiting would only make launchd or
    # systemd start it again, so it waits its turn.
    at_a_terminal = sys.stdin is not None and sys.stdin.isatty()
    try:
        # Held in a variable until this returns: the lock goes with it.
        only_copy = single_instance.hold(resolved_config_path, wait=not at_a_terminal)  # noqa: F841
        config = wait_for_config(resolved_config_path)
    except single_instance.AlreadyRunning:
        sys.exit(ALREADY_RUNNING)
    except KeyboardInterrupt:
        return
    try:
        check_ws_url(config.relay_url)
    except ValueError as exc:
        logger.error("Not connecting: %s", exc)
        raise SystemExit(1) from None
    daemon = CompanionDaemon(
        config,
        config_path=resolved_config_path,
        status_socket_path=status_socket_path,
        login_path=None if at_a_terminal else LoginPath(),
    )
    try:
        asyncio.run(run_until_stopped(daemon))
    except KeyboardInterrupt:
        daemon.stop()


if __name__ == "__main__":
    main()
