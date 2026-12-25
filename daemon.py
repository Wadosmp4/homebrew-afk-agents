"""Companion daemon: persistent, reconnecting, authenticated connection to
the relay's /ws/companion gateway (see relay/app.py's WebSocket auth
contract), with periodic heartbeats - plus the wiring that turns the SDK
(U3) and observe-only (U4) adapters from standalone classes into a live
remote-control loop:

  - Inbound `{"type": "action", "action": {...}}` messages (a phone's
    send_message/interrupt/respond_to_permission/start_session, forwarded
    verbatim by the relay - see relay/app.py) are routed to whichever
    adapter owns the named `session_id`.
  - `start_session` is the one action with no `session_id` yet: it always
    targets the SDK adapter (KD5 - only companion-started sessions are
    SDK-owned), which mints a fresh session_id and connects with the
    caller-supplied `cwd`.
  - Every adapter's event stream (`subscribe(session_id)`) is forwarded to
    the relay as `{"type": "event", "event": {...}}` - forwarding starts
    right after `start_session` for a new SDK-owned session, and
    `_watch_active_sessions` (re)starts it for any other session (an
    observe-only one U4 just discovered, or an SDK-owned one whose
    forwarder died with a previous connection) by polling both adapters'
    `discover_sessions()`.

State machine (`CompanionDaemon.state`):

    connecting -> connected -> reconnecting -> connecting -> ... -> stopped

A failed or dropped connection never raises out of `run()` - it always
falls back to `reconnecting` with exponential backoff (reset to
`reconnect_initial_delay` on every successful connect), per R1 (persistent
connection with automatic reconnect and heartbeats) and the System-Wide
Impact note that a companion restart must re-arm connectivity rather than
require manual intervention. Losing the relay connection cancels the
current connection's heartbeat/receive/observe-scan tasks, but SDK-owned
sessions and their adapter-side state are untouched - only the outward
forwarding pauses until reconnect (KTD1/R4 own session lifecycle, not this
module).

Runs as a macOS `launchd` user agent per KTD6 - see companion/launchd/ and
companion/README.md for install instructions. `main()` below is the
entrypoint the plist invokes (`python3 -m companion.daemon`).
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
import sqlite3
import sys
import time
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Optional
from uuid import uuid4

import websockets

from . import attachments, history, projects, session_registry, single_instance
from .invite import check_ws_url
from .keyring import Keyring
from .open_turns import OpenTurn, OpenTurns
from .sealed_link import SealedLink
from .actions import attachments as attachment_actions
from .actions import files_git, merge_handlers
from .actions import projects as project_actions
from .actions import sessions as session_actions
from .actions import settings as settings_actions
from .actions.common import _redact_secrets
from .agent_limit_coordinator import AgentLimitCoordinator
from .adapters.base import AdapterProtocol, cancel_and_wait
from .adapters.codex_adapter import CodexAdapter
from .adapters.events import Event
from .adapters.observe_adapter import ObserveAdapter
from .adapters.sdk_adapter import SDKAdapter
from .config import DEFAULT_SESSION_REGISTRY_PATH, CompanionConfig, load_config, update_config_field
from .event_outbox import EventOutbox
from .secret_store import SecretStoreError
from .token_rotation import CHECK_SECONDS as TOKEN_CHECK_SECONDS
from .token_rotation import request_next_token
from .updater import PACKAGE_NAME
from .plan_state import PlanState
from .status_socket import StatusSocketServer

logger = logging.getLogger(__name__)


def _companion_version() -> str:
    """Update Safety plan (U1), KTD1: reads this companion's own version
    via the installed package's metadata rather than a hand-maintained
    `__version__` string that could drift from the two pyproject.toml
    files (pyproject.toml, companion/pyproject.toml) already kept in sync
    manually per the release runbook - the installed package's own
    metadata is authoritative regardless of Homebrew, pip, or editable
    install.

    A real Homebrew/pip install always has this metadata, but this
    project's own local dev/test workflow runs straight from a source
    checkout with no `pip install -e .` step (confirmed: no CI workflow
    runs the Python test suite at all, and every daemon-integration test
    here starts a real `CompanionDaemon` against a real relay expecting it
    to connect) - `importlib.metadata.version` raises
    `PackageNotFoundError` in exactly that case. Falling back straight to
    "0.0.0" there would make a source checkout's own daemon permanently
    fail relay/app.py's version floor against every relay, including the
    embedded ones this test suite spins up - not a hypothetical, this
    broke `test_daemon_connects_authenticates_and_sends_heartbeats` and
    friends the first time this landed. So: fall back to reading this
    version straight out of `companion/pyproject.toml` (a sibling of this
    file when running from source) before falling back further to "0.0.0"
    - itself always below any relay version floor - only if that file is
    also missing or unparseable (some other packaging layout this hasn't
    anticipated), so a broken lookup still degrades to "rejected as too
    old" rather than crashing every connection attempt."""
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


# Read once at import time (daemon startup) and cached for the process
# lifetime (KTD1) - every hello this companion ever sends (_connect_and_serve
# below) reports this same value, rather than re-reading package metadata on
# every reconnect.
COMPANION_VERSION = _companion_version()

# What this companion supports beyond the base protocol, told to the relay in every hello and passed on to phones
# in `companion_status`, so a phone shows a feature only for computers that have it.
# "plan": this companion applies the relay's plan to past-session history (plan_state.py).
COMPANION_CAPABILITIES = ("permission_rules", "attachments", "find_folders", "plan", "e2ee")
# How often to see whether the event key is due for renewal.
KEY_ROTATION_CHECK_SECONDS = 60 * 60

# Close codes meaning "the relay is restarting": 1012 now, 1001 from a relay that predates it.
RESTART_CLOSE_CODES = frozenset({1001, 1012})
RESTART_RETRY_JITTER_S = 1.0

# The relay does not know this computer's login: it was removed from its account, or the account is gone.
LOGIN_REFUSED_CLOSE_CODE = 4401
# After that, how often to look on this computer for a login from a new `afk-agents setup`, and how often to offer the
# relay the refused one again, in case the relay was wrong (one restored from an older copy, say).
NEW_LOGIN_POLL_SECONDS = 5.0
REFUSED_LOGIN_RETRY_SECONDS = 15 * 60.0

# A second Unix socket, separate from ObserveAdapter's hooks.sock: it lets
# `afk-agents precheck` (cli.py) ask a running daemon how many sessions it
# considers active before someone runs `brew upgrade`. Homebrew has no
# pre-upgrade hook, so this is a command the operator runs; `brew upgrade`
# never depends on or waits for it.
DEFAULT_STATUS_SOCKET_PATH = os.path.expanduser("~/.config/afk-agents/status.sock")

# code-review finding (P1): the post-restart SDK-resume fast path below
# (`_adapter_for(session_id, include_observed=False)` before ever trying
# `_try_resume_sdk_session`) previously applied to every action kind on
# every session_id, not just the narrow "just restarted, an SDK session's
# in-memory state was wiped" race it was built for. A session_id that was
# never SDK-owned at all (a real, ordinary observed session - e.g. a
# `claude` CLI session running directly in a terminal) has no
# session_registry row and no prior sdk_adapter history, so
# `_try_resume_sdk_session` had nothing to distinguish it from a genuinely
# resumable one - any action, including a read-only one like git_status,
# could trigger a real SDK resume attempt as a side effect, converting a
# passive observed session into an SDK-owned one and risking a resume
# against a transcript a separate terminal process is actively using.
# Restricting the fast path to the two action kinds that actually need a
# live, resumed SDK connection to do anything meaningful - starting a new
# turn, or answering a pending permission prompt mid-turn - means every
# other action kind resolves via the normal include_observed=True lookup
# first, so an already-known observed session's git_status/interrupt/
# end_session/etc. just reaches observe_adapter (a no-op there for the
# write-shaped ones) exactly as it did before this diff, with no resume
# side effect. The restart race this fast path exists for only matters for
# these two kinds anyway - nothing else needs a *live* SDK client to have
# an effect.
_RESUME_WORTHY_ACTION_KINDS = frozenset({"send_message", "respond_to_permission"})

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


# KTD3: outrank CLAUDE_CODE_OAUTH_TOKEN in the CLI's own auth precedence,
# so an ambient value (this daemon process's own inherited os.environ, or
# a phone-set cli_env entry) could otherwise silently defeat the "personal"
# identity switch.
_PRECEDENCE_ENV_KEYS_TO_NEUTRALIZE_FOR_PERSONAL = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")


# Above the largest transfer message the relay forwards (1 MiB of base64 data plus its envelope). The library's 1 MiB
# default would close the whole connection, every session with it, on one oversized chunk.
RELAY_MESSAGE_MAX_BYTES = 2 * 1024 * 1024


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
    ):
        self.config = config
        # Companion-Local Token Entry & SQLite Config plan, KTD2: the
        # shared session_registry.db file, not the legacy JSON path -
        # config.py's own load_config/save_config now read/write a table
        # inside it.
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
        self.delivered_sends: "OrderedDict[tuple[str, str], None]" = OrderedDict()
        # The sending side of computer-to-phone transfers, started by the phone's `fetch_file`.
        self.outgoing_transfers: Optional[attachments.OutgoingTransferHandler] = attachments.OutgoingTransfers(
            self.attachments
        )
        self._sweep_task: Optional[asyncio.Task] = None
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
            auto_approve=config.observe_auto_approve,
            permission_rules_path=self.permission_rules_path,
        )
        # Multi-Agent Adapter plan (009), U1: the third adapter this
        # registry was always meant to grow into (see U2's comment below) -
        # CodexAdapter finally goes live here, wired into start_session's
        # dispatch (below) rather than sitting orphaned.
        self.codex_adapter = codex_adapter or CodexAdapter()
        # Multi-Agent Adapter plan (009), U2: dispatch/lookup/broadcast call
        # sites iterate this registry instead of naming self.sdk_adapter/
        # self.observe_adapter directly, so adding a third adapter (e.g.
        # CodexAdapter) only means appending it here - the named attributes
        # above stay too, for the call sites that intentionally mean "the
        # Claude-Code-specific adapter" (persistence gated on `adapter is
        # self.sdk_adapter`, observe-only settings actions, etc.), which
        # this plan deliberately leaves untouched (KTD2).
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
        # path - see _try_resume_sdk_session for why this exists at all.
        self.session_registry_path = session_registry_path
        # Injectable for the same reason as the paths above: tests must never
        # bind the real status socket, and two daemons running side by side
        # (dev and real) need different sockets. The server lives in
        # status_socket.py; the daemon only supplies the path and
        # _count_active_sessions.
        self.status_socket_path = status_socket_path or DEFAULT_STATUS_SOCKET_PATH
        # A lambda deferring the attribute lookup to call time, not a bound
        # method reference captured here - the latter would freeze in this
        # exact _count_active_sessions object, so a test's
        # monkeypatch.setattr(daemon, "_count_active_sessions", ...) after
        # construction would silently never reach status_server's calls.
        self.status_server = StatusSocketServer(self.status_socket_path, lambda: self._count_active_sessions())
        self.state = "connecting"
        self.connect_attempts = 0
        self.event_outbox = EventOutbox()
        self.heartbeats_sent = 0
        self._stop_event = asyncio.Event()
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
        self.open_turns = OpenTurns(session_registry_path)
        self._left_open: list[OpenTurn] = []
        # Actions from the phone in progress. The loop itself keeps only weak references to tasks, so one that nothing
        # else holds can be collected before it finishes.
        self._action_tasks: set[asyncio.Task] = set()
        # code-review finding (P1): write_session_file's own read-compare-
        # write conflict check (git_status.py) is race-safe only *within*
        # one call - nothing serializes two concurrently-dispatched saves
        # for the same (session_id, path), so each can pass its own check
        # against the same pre-write content and one silently overwrites
        # the other. (session_id, path) -> asyncio.Lock, created lazily via
        # _write_session_file_lock_for below and never removed - the same
        # per-key-forever tradeoff session_registry.py's own lack of
        # pruning already accepts, and one lock per distinct edited file
        # this daemon has ever seen is not a real memory concern.
        self._write_session_file_locks: dict[tuple[str, str], asyncio.Lock] = {}
        # Agent Limit Handoff plan, U3: the one currently-serving connection
        # (or None while connecting/reconnecting) - set/cleared by
        # _serve_connection. AgentLimitCoordinator._start_agent_handoff
        # needs a `ws` to spawn the handed-off session's own forwarder on
        # (via _start_session_for_agent), but it's reached from
        # resolve_agent_limit_offer, several calls below the one place `ws`
        # is naturally in scope (_dispatch_session_scoped_action) -
        # threading it down through every intermediate signature was
        # rejected in favor of this, since there is only ever at most one
        # live connection at a time (this module's own docstring:
        # "connecting -> connected -> ..."). Read via the get_active_ws
        # callback passed to AgentLimitCoordinator below, rather than that
        # class holding a stale copy.
        self._active_ws: Optional["websockets.WebSocketClientProtocol"] = None
        # Code-review fix (whole-codebase SOLID/DRY audit): the
        # (agent, rate_limit_type)-keyed offer-tracking state and the
        # handoff orchestration logic (KTD3/KTD6 - deriving/escalating/
        # resolving agent_limit_offer, composing a digest+diff, starting
        # and seeding the destination session) used to live directly on
        # CompanionDaemon as ~345 lines of its own methods - the single
        # most self-contained concern in this already-large file, so it's
        # now its own collaborator instead. See agent_limit_coordinator.py.
        self.agent_limits = AgentLimitCoordinator(
            sdk_adapter=self.sdk_adapter,
            codex_adapter=self.codex_adapter,
            observe_adapter=self.observe_adapter,
            config=self.config,
            get_active_ws=lambda: self._active_ws,
            start_session_for_agent=self._start_session_for_agent,
            effective_cli_env=self._effective_cli_env,
        )

    def stop(self) -> None:
        """Request a graceful stop. `run()` returns once the current
        connect/heartbeat cycle notices, typically within one sleep tick."""
        self._stop_event.set()

    async def run(self) -> None:
        await self.observe_adapter.start()
        try:
            # Update Safety plan (U3), R4/R6, code review finding: started
            # here (inside the try, ahead of the while loop) rather than
            # before it - a failure in status_server.start() (e.g. a
            # permission error, or two daemon instances contending for the
            # same default status_socket_path, exactly the scenario
            # status_socket_path's own constructor comment calls out) must
            # still reach the finally below and tear down the
            # already-started observe_adapter, not leak its socket. Started
            # ahead of the connect/reconnect loop, not inside it, because
            # the precheck must keep answering "how many active sessions"
            # even while this daemon is offline or stuck reconnecting to
            # the relay - exactly the situation an operator most needs it
            # to still work in.
            await self.status_server.start()
            # Started before connecting: retention must hold even while the relay is unreachable.
            self._sweep_task = asyncio.create_task(self._sweep_attachments_loop())
            self._left_open = await self._read_left_open()
            while not self._stop_event.is_set():
                self.state = "connecting"
                self.connect_attempts += 1
                try:
                    await self._connect_and_serve()
                except (OSError, websockets.exceptions.WebSocketException) as exc:
                    # Update Safety plan (U2/R10/KTD9): a 4402 close (a
                    # ConnectionClosed, which is itself a WebSocketException
                    # - already caught by this clause) names this
                    # companion's own version as below the relay's
                    # supported floor (KTD6) - retrying would just get
                    # rejected again forever, with the rejection message
                    # never surfacing anywhere an operator would see it
                    # (this daemon has no interactive UI of its own). A
                    # plain `return` here is not enough: main() has no
                    # sys.exit after asyncio.run(daemon.run()), so exiting
                    # cleanly would just have launchd/brew's KeepAlive
                    # respawn the process into the exact retry loop this
                    # exists to eliminate (see this file's module docstring
                    # and Formula/afk-agents.rb's service block).
                    # Blocking on _stop_event instead keeps the process
                    # alive - satisfying KeepAlive's "long-running service"
                    # expectation - while genuinely never reconnecting; only
                    # an explicit stop() call or the next deliberate service
                    # restart ends it.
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
                    await self._wait_for_a_new_login()
                    continue
                self.state = "reconnecting"
                if self._last_close_code in RESTART_CLOSE_CODES and self._quick_retry_available:
                    self._quick_retry_available = False
                    await self._sleep_or_stop(random.uniform(0, RESTART_RETRY_JITTER_S))
                    continue
                await self._sleep_or_stop(self._backoff)
                self._backoff = min(self._backoff * 2, self.config.reconnect_max_delay)
        finally:
            await cancel_and_wait(self._sweep_task)
            await self.observe_adapter.stop()
            await self.status_server.stop()
            # A still-active SDK-owned/Codex session's own background task
            # (SDKAdapter's reader_task, CodexAdapter's stream_task) would
            # otherwise outlive this daemon shutdown, leaked - orphaned,
            # pending, and destroyed by the interpreter with no one left to
            # await it (asyncio's own "Task was destroyed but it is
            # pending!" warning). disconnect_all() cancels and awaits each.
            await self.sdk_adapter.disconnect_all()
            await self.codex_adapter.disconnect_all()
        self.state = "stopped"

    async def _wait_for_a_new_login(self) -> None:
        """Until setup stores another login, or it is time to try the refused one again. The relay counts refused
        logins against this address, which the owner's other devices share, so it is left alone meanwhile."""
        self.state = "login_refused"
        logger.warning(
            "This computer was removed from its account, so the relay no longer accepts it. Run `afk-agents setup` to "
            "add it again; this service then connects by itself."
        )
        retry_at = time.monotonic() + REFUSED_LOGIN_RETRY_SECONDS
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
        self.observe_adapter.set_required_entrypoints(frozenset(self.config.observe_entrypoints))
        self.observe_adapter.set_auto_approve(self.config.observe_auto_approve)
        # The keys and trusted phones of the account before. The next connection makes one from the new login, and no
        # phone it meets could open what was sealed with the old one.
        self.keyring = None
        self.event_outbox.clear()
        self._backoff = self.config.reconnect_initial_delay
        logger.info("found a new login, connecting with it")
        return True

    async def _connect_and_serve(self) -> None:
        self._last_close_code = None
        # A connection that went quiet without closing (the Mac woke from sleep, a network change) is noticed within about
        # twenty seconds, not forty, so events are not sent into it for long.
        # `close_timeout` is waited out twice on such a connection, for an answer that cannot come.
        async with websockets.connect(
            self.config.relay_url,
            max_size=RELAY_MESSAGE_MAX_BYTES,
            ping_interval=10,
            ping_timeout=10,
            close_timeout=1,
        ) as ws:
            try:
                await self._authenticate_and_serve(ws)
            finally:
                self._last_close_code = ws.close_code

    async def _authenticate_and_serve(self, ws) -> None:
        # Reports this companion's own
        # version at connect time - the relay is the sole enforcement
        # point for version compatibility, so this daemon makes no
        # attempt to interpret or validate the relay's own version in
        # return, only to report its own honestly.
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
            # Every entry in self._forwarding was spawned against *this*
            # connection's `ws`. Left alone, a still-blocked forwarder
            # (idle on adapter.subscribe()'s queue, having sent nothing
            # yet) keeps its session_id marked "being forwarded"
            # indefinitely - so a reconnect's _watch_active_sessions
            # would see the session_id already present and never restart
            # it, silently dropping events sent to it after the reconnect
            # (regression: see test_sdk_session_forwarding_resumes_after_relay_reconnect).
            # Cancelling explicitly here, rather than waiting for each
            # forwarder to discover the dead socket on its own next send,
            # is what actually makes forwarding resume on the new connection.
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
            await ws.send(
                json.dumps(
                    {"token": self.config.device_token, "type": "heartbeat", "seq": self.heartbeats_sent}
                )
            )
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
                    if self.plan_state.update(message):
                        logger.info("plan from relay: %s", self.plan_state.describe())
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

    async def _sweep_attachments_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                removed = await asyncio.to_thread(self.attachments.sweep)
                if removed:
                    logger.info("attachments sweep removed %d expired files", removed)
            except Exception:
                logger.exception("attachments sweep failed")
            await self._sleep_or_stop(attachments.SWEEP_INTERVAL_SECONDS)

    async def _handle_action(self, ws: "websockets.WebSocketClientProtocol", action: dict[str, Any]) -> None:
        # `_serve_connection` spawns this via asyncio.create_task (fire-and-
        # forget, per action) - an exception here would otherwise surface
        # only as asyncio's own "exception was never retrieved" warning
        # instead of our own logging, and would silently drop that one
        # action rather than the intended log-and-continue.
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
            session_actions.ACTIONS, settings_actions.ACTIONS, project_actions.ACTIONS, attachment_actions.ACTIONS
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

    async def _connect_claude_session(
        self, session_id: str, *, cwd, model, permission_mode, sandbox, client_request_id
    ) -> AdapterProtocol:
        await self.sdk_adapter.connect(
            session_id,
            cwd=cwd,
            model=model,
            permission_mode=permission_mode,
            # cli_path/cli_env are computer-level settings with no per-request equivalent from the phone, so
            # they always come from this companion's own config. cli_env goes through `_effective_cli_env`, not
            # the raw field, so a "personal"-identity spawn gets CLAUDE_CODE_OAUTH_TOKEN merged in.
            cli_path=self.config.cli_path,
            cli_env=self._effective_cli_env(),
            client_request_id=client_request_id,
        )
        return self.sdk_adapter

    async def _connect_codex_session(
        self, session_id: str, *, cwd, model, permission_mode, sandbox, client_request_id
    ) -> AdapterProtocol:
        # No permission_mode: Codex has no interactive per-tool-call approval (it runs under its own auto-review
        # mode). The key is the configured personal one only while Codex's own account choice is "personal";
        # this never reads Claude's account fields, nor the reverse.
        await self.codex_adapter.connect(
            session_id,
            cwd=cwd,
            model=model,
            sandbox=sandbox,
            api_key=(
                self.config.codex_personal_api_key if self.config.codex_active_account == "personal" else None
            ),
            client_request_id=client_request_id,
        )
        return self.codex_adapter

    async def _start_session_for_agent(
        self,
        ws: "websockets.WebSocketClientProtocol",
        agent: str,
        *,
        cwd: Optional[str],
        model: Optional[str] = None,
        permission_mode: Optional[str] = None,
        sandbox: Optional[str] = None,
        client_request_id: Optional[str] = None,
    ) -> str:
        """Mints a session id, connects the chosen agent's adapter (via `_session_starters`), spawns its event
        forwarder on `ws`, records the resolved cwd as a recent project, and (Claude sessions only) upserts a
        session_registry row. Returns the new session id. Shared by the `start_session` action and the
        agent-limit handoff, so there is one copy of the sequence. Callers must have validated `agent` against
        `_session_starters`. Raises whatever the adapter's connect raises, deliberately: each caller decides how
        to surface it (the action reports it to the phone; the handoff reports a failed result with a reason)."""
        session_id = str(uuid4())
        adapter = await self._session_starters[agent](
            session_id,
            cwd=cwd,
            model=model,
            permission_mode=permission_mode,
            sandbox=sandbox,
            client_request_id=client_request_id,
        )
        self._spawn_forwarder(ws, adapter, session_id)
        resolved_cwd = adapter.get_cwd(session_id)
        if resolved_cwd:
            try:
                await self._record_started_session(session_id, adapter, resolved_cwd, model, permission_mode)
            except (OSError, ValueError, sqlite3.Error):
                # The session runs, so it must not be reported as failed over what is only noted for later.
                logger.exception("could not note the start of session %s", session_id)
        return session_id

    async def _record_started_session(
        self, session_id: str, adapter: AdapterProtocol, cwd: str, model: Optional[str], permission_mode: Optional[str]
    ) -> None:
        # Only Claude sessions get a registry row. The row exists to resume a session after a restart, which
        # resolves the cwd through ~/.claude/projects: a Codex session id can never match there, so its row
        # could never be resumed and would stay 'active' forever. First, because it matters more than the list of
        # recent projects.
        if adapter is self.sdk_adapter:
            async with self._session_registry_lock:
                await asyncio.to_thread(
                    session_registry.upsert_session,
                    session_id,
                    cwd=cwd,
                    model=model,
                    permission_mode=permission_mode,
                    has_messages=False,
                    path=self.session_registry_path,
                )
        async with self._recents_lock:
            await asyncio.to_thread(projects.record_recent, cwd, self.recents_path)

    # -- session-scoped actions ------------------------------------------------------------------------------

    async def _resolve_session_adapter(self, kind: Optional[str], session_id: str) -> Optional[AdapterProtocol]:
        """The adapter that owns this session, resuming a Claude session from the registry when needed.

        For the kinds that need a live client (`_RESUME_WORTHY_ACTION_KINDS`) an observed (read-only) session is
        not good enough, so a resume is tried before falling back to it; for the rest, resume is the fallback."""
        if kind in _RESUME_WORTHY_ACTION_KINDS:
            adapter = self._adapter_for(session_id, include_observed=False)
            if adapter is not None and adapter.is_active(session_id) is not False:
                return adapter
            # None has it, or the one that does lost its process, where a message would wait for ever.
            resumed = await self._try_resume_sdk_session(session_id)
            if resumed is not None or adapter is not None:
                return resumed
            return self._adapter_for(session_id)
        adapter = self._adapter_for(session_id)
        if adapter is None:
            adapter = await self._try_resume_sdk_session(session_id)
        return adapter

    async def _report_session_unavailable(self, ws: "websockets.WebSocketClientProtocol", session_id: str) -> None:
        """Tell the phone no adapter owns this session (e.g. after the computer rebooted mid-session), so a tap on
        "End session" or "Catch me up" does not silently do nothing."""
        await self._send_direct_event(ws, session_id, "session_unavailable")

    async def _send_direct_event(
        self, ws: "websockets.WebSocketClientProtocol", session_id: str, type_: str, **data: Any
    ) -> None:
        """An event for a session no adapter has: it goes straight out on `ws`, outside any session's stream."""
        event = {
            "session_id": session_id,
            "event_id": 0,
            "type": type_,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "data": data,
        }
        await ws.send(json.dumps({"token": self.config.device_token, "type": "event", "event": event}))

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

    async def _dispatch_session_scoped_action(
        self, ws: "websockets.WebSocketClientProtocol", kind: Optional[str], action: dict[str, Any]
    ) -> None:
        session_id = action.get("session_id")
        if not session_id:
            logger.warning("action missing session_id: %s", _describe_action(action))
            return
        adapter = await self._resolve_session_adapter(kind, session_id)
        if adapter is None:
            logger.warning("action for unknown session_id: %s", _describe_action(action))
            await self._report_session_unavailable(ws, session_id)
            return
        handler = self._session_handlers.get(kind)
        try:
            if handler is None:
                logger.warning("unknown action kind: %r", kind)
            else:
                await handler(adapter, session_id, action)
        except Exception:
            logger.exception("action %r failed for session %r", kind, session_id)

    async def _gather_active_sessions(self) -> list[dict[str, Any]]:
        """The combined snapshot _handle_list_active_sessions sends to the
        phone - extracted (Update Safety plan U3, KTD11) so
        _count_active_sessions below can share it rather than separately
        re-deriving its own view of which sessions exist. Mixes
        genuinely-live sessions from all three adapters (`active: True`,
        from each adapter's own discover_sessions()/is_active()) with
        restart-recovered-but-not-yet-reconnected sessions the
        session_registry still remembers from before a restart, which are
        deliberately appended below with `active: False` (R4/KTD3) - see
        that section's own comment."""
        live_sdk_session_ids = set(self.sdk_adapter.discover_sessions())
        sessions = [
            {
                "session_id": sid,
                "cwd": self.sdk_adapter.get_cwd(sid),
                "mode": "sdk_owned",
                "active": bool(self.sdk_adapter.is_active(sid)),
                # Cross-Session Digest plan (010): mirrors KTD4's "claude_code"
                # default (also session_started's own default, per Multi-Agent
                # Adapter plan KTD4) - this snapshot path was the one gap that
                # plan's own review flagged (correctness residual risk) as
                # never carrying agent, unlike the live session_started event.
                "agent": "claude_code",
            }
            for sid in live_sdk_session_ids
        ] + [
            {
                "session_id": sid,
                "cwd": self.codex_adapter.get_cwd(sid),
                "mode": "sdk_owned",
                "active": bool(self.codex_adapter.is_active(sid)),
                # Code-review fix: this snapshot previously only knew
                # about sdk_adapter/observe_adapter (from before
                # codex_adapter existed) - a live Codex session was
                # entirely absent from it, disappearing from the phone's
                # list on any remount that lost live-witnessed state.
                "agent": "codex",
            }
            for sid in self.codex_adapter.discover_sessions()
        ] + [
            {
                "session_id": sid,
                "cwd": self.observe_adapter.get_cwd(sid),
                "mode": "observe_only",
                "active": bool(self.observe_adapter.is_active(sid)),
                # Code-review fix: an observed session can genuinely be
                # Codex now (ObserveAdapter.get_agent) - the "claude_code"
                # literal here used to be correct unconditionally, back
                # when this was the only agent ObserveAdapter could ever
                # discover.
                "agent": self.observe_adapter.get_agent(sid) or "claude_code",
            }
            for sid in self.observe_adapter.discover_sessions()
        ]
        # R4/KTD3: a session known from before a restart isn't in
        # sdk_adapter.discover_sessions() at all yet (that's purely
        # in-memory, wiped by the restart) - list it anyway, unreconnected
        # (active=False), so it's visible without "stay lazy" requiring it
        # to be proactively reconnected to a live CLI process first.
        try:
            async with self._session_registry_lock:
                known = await asyncio.to_thread(
                    session_registry.list_known_sessions, status="active", path=self.session_registry_path
                )
        except Exception:
            # code-review finding: unlike the resume-safety read above, a
            # failure here only affects *visibility* of restart-recovered
            # sessions, not R5's resume-safety guarantee - degrade to just
            # the live in-memory sessions already gathered above rather
            # than dropping this whole response.
            logger.exception("session_registry read failed while listing active sessions")
            known = []
        sessions.extend(
            {"session_id": record.session_id, "cwd": record.cwd, "mode": "sdk_owned", "active": False}
            for record in known
            if record.session_id not in live_sdk_session_ids
        )
        return sessions

    async def _count_active_sessions(self) -> int:
        """Update Safety plan (U3), R4/R5/R6, KTD11: how many sessions this
        daemon currently considers active - the pre-upgrade check an
        operator runs themselves before `brew upgrade` (never a hook
        Homebrew runs on its own - see this unit's plan). Shares
        _gather_active_sessions's combined list rather than separately
        re-deriving "what counts as a session" - that list deliberately
        mixes truly-live sessions with restart-recovered-but-not-yet-
        reconnected ones appended with `active: False` (see that method's
        own docstring), so filtering on the `active` flag here (not a bare
        `len()`) is what keeps this count from overstating how many
        sessions an upgrade could actually disrupt."""
        sessions = await self._gather_active_sessions()
        # An observed session runs in its own terminal or app, and goes on there whatever happens to this daemon.
        return sum(1 for session in sessions if session["active"] and session["mode"] == "sdk_owned")

    async def _persist_sdk_session_registry(
        self, session_id: str, *, model: Optional[str] = None, permission_mode: Optional[str] = None
    ) -> None:
        """None (the default) for either argument leaves that one field as
        it was already saved: a mode-only change
        must not clobber a model already on file (and vice versa), since
        session_registry.upsert_session takes a full row, not a partial
        update.

        Permission-mode-picker plan (U3): called by the
        set_session_permission_mode/set_session_model dispatch branches
        above, on success only, purely so a later companion-restart resume
        picks up the live change - this is not what applies either change
        live (that's the direct session.client.set_permission_mode/
        set_model call inside SDKAdapter itself).

        R5/code-review finding: SDKAdapter.set_session_permission_mode/
        set_session_model can still win their own race against a
        concurrently-dispatched end_session (their CLIConnectionError
        catch only covers the client already having been disconnected -
        it says nothing about which of the two _sessions-lookups ran
        first), successfully applying the change and returning True just
        before end_session's disconnect() actually pops the session.
        upsert_session always sets status='active' unconditionally (by
        design, for the ordinary resume path), so without the status check
        below, that legitimately-successful live change's own persistence
        write could silently flip an end_session that raced ahead of it
        (registry already marked 'ended', synchronously, before disconnect
        - see end_session's own dispatch above) back to 'active' - the
        exact silent resurrection R5 exists to prevent, just via a
        different door than _try_resume_sdk_session's own status check."""
        cwd = self.sdk_adapter.get_cwd(session_id)
        if cwd is None:
            return  # shouldn't happen for a live SDK session, but never crash persistence over it
        # The load and save below must be one atomic read-modify-write, not
        # just the save - two concurrently-dispatched live changes for this
        # session each read the pre-change file, so locking only the write
        # would still let the second save silently overwrite the first
        # change's data with stale data.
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

    def _adapter_for(self, session_id: str, *, include_observed: bool = True) -> Optional[AdapterProtocol]:
        # U2 (KTD2): iterates the registry rather than naming sdk_adapter/
        # observe_adapter - preserves today's short-circuit order (SDK-owned
        # sessions resolve before observed ones) since self.adapters is
        # constructed in that same order in __init__.
        #
        # `include_observed=False` restricts this to actively-controlled
        # adapters (sdk_adapter/codex_adapter), skipping observe_adapter
        # entirely. The action dispatch below calls it this way *before*
        # attempting an SDK resume: observe_adapter polls the same on-disk
        # transcript directory an SDK-owned session's own transcript lives
        # in, and can independently discover a just-restarted session's
        # file before anything has resumed it - with observe_adapter left
        # in the normal priority list at that point, this method would
        # return it directly (list order only matters when a session_id
        # already appears in *some* adapter's discover_sessions() - it
        # doesn't make the SDK resume path get tried first), permanently
        # routing every action for that session_id to observe_adapter
        # (a no-op there for send_message and friends) instead of ever
        # calling _try_resume_sdk_session.
        adapters = self.adapters if include_observed else [a for a in self.adapters if a is not self.observe_adapter]
        for adapter in adapters:
            if session_id in adapter.discover_sessions():
                return adapter
        return None

    async def _try_resume_sdk_session(self, session_id: str) -> Optional[SDKAdapter]:
        """Reconnects a Claude session the daemon no longer holds, so an action for it after a companion restart is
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
        if saved is not None and saved.status == "ended":
            return None
        cwd = await asyncio.to_thread(
            history.find_transcript_cwd, session_id, str(self.observe_adapter.projects_dir)
        )
        resume: Optional[str] = session_id
        if cwd is None:
            if saved is None or saved.has_messages is not False:
                return None
            cwd = saved.cwd
            resume = None
        try:
            await self.sdk_adapter.connect(
                session_id,
                cwd=cwd,
                resume=resume,
                model=saved.model if saved is not None else None,
                permission_mode=saved.permission_mode if saved is not None else None,
                # Same as the start_session call site above: cli_path/
                # cli_env are Mac-level settings, always read from
                # self.config directly - there's no saved
                # session_registry.py equivalent for either. cli_env goes
                # through _effective_cli_env, same reasoning as
                # start_session.
                cli_path=self.config.cli_path,
                cli_env=self._effective_cli_env(),
            )
        except Exception:
            logger.exception("failed to resume SDK-owned session %r", session_id)
            return None
        resolved_cwd = self.sdk_adapter.get_cwd(session_id) or cwd
        async with self._session_registry_lock:
            await asyncio.to_thread(
                session_registry.upsert_session,
                session_id,
                cwd=resolved_cwd,
                model=saved.model if saved is not None else None,
                permission_mode=saved.permission_mode if saved is not None else None,
                path=self.session_registry_path,
            )
        return self.sdk_adapter

    async def _watch_active_sessions(self, ws: "websockets.WebSocketClientProtocol") -> None:
        """Restarts forwarding for any session not currently being
        forwarded on *this* connection - both directions matter:

        - U4 has no "new session discovered" callback, only the growing
          `discover_sessions()` list, so an observe-only session is only
          ever noticed by polling.
        - An SDK-owned session's forwarding is wired to one specific `ws`
          at `start_session` time. If the relay connection drops and
          `_serve_connection` reconnects on a new `ws`, that session is
          still running (session.events keeps queuing) but nothing is
          re-forwarding it - _serve_connection's cleanup cancels the old
          connection's forwarder tasks and clears `self._forwarding` on
          disconnect specifically so this loop sees every still-active
          session as needing a fresh forwarder here, on the new `ws`.

        A session_id can (rarely, but really) be discoverable by both
        ObserveAdapter and sdk_adapter/codex_adapter at once - ObserveAdapter
        scans the same on-disk transcript directory an SDK-owned session's
        own transcript lives in, and its poll can occasionally notice a
        fresh file before that session_id's own resume/connect() has
        finished registering it. _spawn_forwarder's "already forwarding"
        guard means whichever adapter's tick wins that race would otherwise
        keep the session_id's forwarder slot *permanently* - if
        ObserveAdapter won, the SDK-owned session's own events would never
        be forwarded at all, not even after the resume completes, since the
        guard never re-checks who actually owns a session_id once claimed.
        sdk_adapter/codex_adapter are authoritative for a session_id they
        actively control; an ObserveAdapter forwarder found holding that
        slot is reclaimed and replaced below rather than left to win by
        having gotten there first."""
        await self._close_left_open(ws)
        while True:
            await self._sleep_or_stop(self.config.observe_scan_interval)
            if self._stop_event.is_set():
                return
            authoritative_ids = set(self.sdk_adapter.discover_sessions()) | set(self.codex_adapter.discover_sessions())
            for adapter in self.adapters:
                for session_id in adapter.discover_sessions():
                    if session_id in authoritative_ids:
                        if adapter is self.observe_adapter:
                            # The same conversation, read from its transcript as well: kept, it would wait in memory
                            # and be sent a second time when the session ends.
                            adapter.forget(session_id)
                            continue
                        if self._forwarding_adapter.get(session_id) is self.observe_adapter:
                            await self._reclaim_forwarder(session_id)
                    self._spawn_forwarder(ws, adapter, session_id)

    async def _read_left_open(self) -> list[OpenTurn]:
        try:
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
            for request_id in turn.requests:
                # The error below says why; a request left over from a turn that had ended says so itself.
                why = "" if turn.turn_open else RESTARTED
                await self._send_direct_event(
                    ws, turn.session_id, "permission_resolved", request_id=request_id, decision="deny", message=why
                )
            # One that a message from the phone has already brought back is at work again.
            if self._adapter_for(turn.session_id, include_observed=False) is None:
                if turn.agent == "codex":
                    # Only a Claude session can be taken up again from its transcript.
                    await self._send_direct_event(ws, turn.session_id, "session_ended", reason="companion restarted")
                elif turn.turn_open:
                    await self._send_direct_event(ws, turn.session_id, "error", message=f"{RESTARTED} {SEND_TO_GO_ON}")
            self._left_open.pop(0)
            try:
                await asyncio.to_thread(self.open_turns.forget, turn.session_id)
            except (sqlite3.Error, OSError):
                logger.exception("could not clear what the last run left open")

    async def _note_open_turn(self, adapter: AdapterProtocol, event: Event) -> None:
        agent = self.agent_limits.agent_for_adapter(adapter)
        # An observed session runs in its own terminal or app and outlives this companion.
        if agent is None or not self.open_turns.note(event.session_id, agent, event.type, event.data):
            return
        try:
            await asyncio.to_thread(self.open_turns.save, event.session_id)
        except (sqlite3.Error, OSError):
            logger.exception("could not record where session %r stands", event.session_id)

    async def _reclaim_forwarder(self, session_id: str) -> None:
        """Cancels and awaits an ObserveAdapter forwarder wrongly holding a
        session_id that sdk_adapter/codex_adapter now also claims (see
        _watch_active_sessions's own comment), then clears both bookkeeping
        dicts so the immediately-following _spawn_forwarder call below can
        claim it for the authoritative adapter instead."""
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
                await self._send_event(ws, event)
                await self._note_open_turn(adapter, event)
                # Every way a Claude session stops (end, interrupt, disconnect, a crash, the stream ending) emits
                # session_ended, so this is where the registry learns it, whichever path got there. Observed
                # sessions have no registry row.
                # A crash is not an end: the conversation is on disk, and the next message for it resumes it.
                if (
                    adapter is self.sdk_adapter
                    and event.type == "session_ended"
                    and event.data.get("reason") != "crashed"
                ):
                    async with self._session_registry_lock:
                        await asyncio.to_thread(
                            session_registry.mark_session_ended, session_id, self.session_registry_path
                        )
                # Every message reaches Claude echoed as user_message, whether the phone sent it or a handoff
                # seeded it, so this is where the registry learns the session has a transcript to resume.
                if (
                    adapter is self.sdk_adapter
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
                if event.type == "rate_limit":
                    agent = self.agent_limits.agent_for_adapter(adapter)
                    if agent is not None:
                        self.agent_limits.handle_rate_limit_reading(agent, event.data)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("event forwarding failed for session %r", session_id)
        finally:
            self._forwarding.pop(session_id, None)
            self._forwarding_adapter.pop(session_id, None)

    def _effective_cli_env(self) -> dict[str, str]:
        """KTD1/KTD3: the env a new SDK-owned session actually launches
        with. "vscode" (the default) or "personal" with no token configured
        yet both pass self.config.cli_env through completely unchanged -
        today's behavior, byte for byte. "personal" with a configured
        token merges CLAUDE_CODE_OAUTH_TOKEN in.

        claude_agent_sdk's own subprocess transport merges this
        dict ON TOP OF this daemon process's own inherited os.environ
        (`{**inherited_env, **options.env}` - see
        claude_agent_sdk._internal.transport.subprocess_cli), not the
        other way around - so removing a precedence-key from cli_env only
        helps when that key was never ambient in the daemon's own
        environment to begin with. When it IS ambient (e.g. this
        companion's own ANTHROPIC_API_KEY, set for digest_use_api -
        see CompanionConfig's docstring), only an explicit override in the
        returned dict can take precedence over it; an empty string is the
        best currently-verifiable neutralization available. Whether the
        `claude` CLI itself treats an empty value as "unset" rather than
        "set to nothing" is not confirmed outside a real machine - a
        residual uncertainty of the same shape as KTD1/KTD5's, not
        something this method can close further from here."""
        if self.config.active_account != "personal" or self.config.personal_oauth_token is None:
            return self.config.cli_env
        env = dict(self.config.cli_env)
        for key in _PRECEDENCE_ENV_KEYS_TO_NEUTRALIZE_FOR_PERSONAL:
            env.pop(key, None)
            if key in os.environ:
                env[key] = ""
        env["CLAUDE_CODE_OAUTH_TOKEN"] = self.config.personal_oauth_token
        return env

    def _secret_values(self) -> tuple[str, ...]:
        """KTD8: current secret values to redact from forwarded content -
        filters out personal_oauth_token when unset (None) rather than
        passing an empty-string redaction target. codex_personal_api_key
        (U2) gets the same treatment - a Codex session's own forwarded
        tool output is just as capable of echoing a configured secret back
        verbatim as an SDK-owned Claude session is."""
        return tuple(
            value
            for value in (
                self.config.device_token,
                self.config.personal_oauth_token,
                self.config.codex_personal_api_key,
            )
            if value
        )

    async def _send_event(self, ws: "websockets.WebSocketClientProtocol", event: Event) -> None:
        wire = event.to_dict()
        wire["data"] = _redact_secrets(wire["data"], self._secret_values())
        await ws.send(json.dumps({"token": self.config.device_token, "type": "event", "event": wire}))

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
    daemon = CompanionDaemon(config, config_path=resolved_config_path, status_socket_path=status_socket_path)
    try:
        asyncio.run(daemon.run())
    except KeyboardInterrupt:
        daemon.stop()


if __name__ == "__main__":
    main()
