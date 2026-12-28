"""The adapter for OpenAI Codex sessions the companion starts, through the `openai-codex` package.

A turn is a stream of notifications. The items in it (a command, a file change, an MCP call, a message) become the same
`tool_call`/`tool_result`/`assistant_message` events a Claude session sends, so the phone needs nothing of its own for
Codex.

What Codex may not do by itself is answered by the person at the phone or by Codex's own reviewer, as the session's
permission mode says (codex_approvals.py). It runs with the parts of Codex that were looked at and no others
(codex_features.py).

A Cancel ends the Codex process and everything under it, and starts another one on the same conversation. Told to stop, the
newer models let a running command go on, and take up a cancelled script with the next message.

A subagent Codex starts is reported as a call of the tool "Task", which the phone already draws as a running subagent.
There is no way for the phone to stop only the subagent. Cancelling the turn stops it too.
"""
from __future__ import annotations

import asyncio
import contextlib
import functools
import itertools
import json
import logging
import os
import re
import subprocess
import time
from collections.abc import Collection, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, NamedTuple, Optional
from uuid import uuid4

from ..attachments import format_attachment_note, message_echo
from ..codex_models import models_of
from ..codex_settings import CodexSettings, settings_for
from .base import OwnSessions, cancel_and_wait, release_subscribers
from .codex_approvals import (
    APPLY_PATCH,
    ASK_ME,
    CODEX_DECIDES,
    FULL_ACCESS,
    MODES,
    READ_ONLY,
    WORKSPACE_WRITE,
    Approvals,
    file_changes,
    plain_command,
    thread_settings,
)
from .codex_features import overrides, plugins_in, thread_config, why_it_cannot_ask
from .codex_own_programs import Found, changes_go_unasked, find
from .codex_process import Program, end, end_codex, standing, under
from .events import Event, EventSequencer, shorten_tool_input, truncate_tool_result_content

logger = logging.getLogger(__name__)

ClientFactory = Callable[[], Any]

# The kinds of items shown as a tool call and its result. Others (reasoning, plan updates, web search) are not shown.
_TOOL_ITEM_TYPES = ("commandExecution", "mcpToolCall", "fileChange")

# A Codex process that does not answer must not hold up the end of a session, and with it the daemon's shutdown.
_DISCONNECT_CALL_TIMEOUT_SECONDS = 10.0

# Codex reports a used percent and no "getting close" status as the Claude CLI does. These two thresholds make one of
# it. Our own choice, not something Codex documents.
_RATE_LIMIT_REJECTED_USED_PERCENT = 100
_RATE_LIMIT_APPROACHING_USED_PERCENT = 85

# Reading the account notifications goes through a private attribute of the SDK. A failure is retried this many times in
# a row, so that a passing one does not end the usage readings for the rest of the session.
_DRAIN_RETRY_BASE_DELAY_SECONDS = 1.0
_DRAIN_RETRY_MAX_DELAY_SECONDS = 30.0
_DRAIN_MAX_CONSECUTIVE_FAILURES = 5

# The window name for a hard usage or budget refusal: the error that carries it names no window.
HARD_LIMIT = "usage_limit"

# Shown when Codex gives no reason.
_TURN_FAILED = "Codex turn failed"

# Shown when the Codex process of a session is gone. Its conversation is on disk, and the next message takes it up again.
ENGINE_STOPPED = "Codex stopped unexpectedly on your computer. Send a message to go on."

# How long Codex may take to end a turn by itself before its process is ended under it. The person waits for this.
_STOP_SECONDS = 1.5

# What Codex gets of a message that was cancelled before it had read it. Left out it would be missing from the conversation
# on the phone, and as it was written it would be done after all.
_CANCELLED_UNREAD = (
    "(The next message was sent to you earlier and cancelled by the person before you had read it. Do nothing about it "
    "unless they ask for it again.)"
)
_NOT_CANCELLED = "(End of the cancelled message. What follows is not cancelled.)"

# What Codex gets when it was ended, by nobody's wish, after it had read a message and before it had answered. The message is
# in the conversation already.
_GO_ON = "(You were stopped before you had answered, and not by the person. Go on with their last message.)"

# How often it is looked whether a command that outlived its turn still runs. It takes two looks to call it over, as Codex can
# be about to say so itself.
_LOOK_SECONDS = 0.5

# How often it is noted what runs under Codex while a command does.
_LOOK_BELOW_SECONDS = 1.0

# How often in a row Codex may be started again without a turn in between. A person who changes their mind needs one or two.
_STARTS_IN_A_ROW = 6
_NO_END_OF_STARTS = (
    "Codex had to be started again several times without getting to your message, so this session was stopped. Your message is "
    "kept. Send another one to go on."
)
_CUT_OFF_FOR_NOTHING = (
    "Codex was stopped, because one of its MCP servers could have run a program from this project. Send a message to go on."
)

# How often in a row Codex may begin to work by itself under settings nobody chose for it, before the session is given up.
_ALONE_AT_MOST = 3
_WORKS_ALONE = (
    "Codex kept starting work by itself, under other settings than you chose, so it was stopped. Look for a goal or an "
    "automation in Codex on your computer, then send a message to go on."
)

# The person's words beside a Deny are handed to the running turn before the Deny itself. A Codex that does not take them
# in time gets them afterwards.
_WORDS_FIRST_SECONDS = 5.0

# A question can overtake the call it is about, which passes one thread more. The card would then stand above its call.
_CALL_SHOWN_SECONDS = 1.0

# How many calls into one session's Codex may wait at once. Threads are only made as they are needed, usually two or three.
_THREADS_PER_SESSION = 32


# Logging in with a key replaces the login stored in the user's own Codex folder, which their terminal uses too. With
# this setting the engine holds the key in memory for this one process, and everything else about their Codex setup
# (settings, instructions, skills, saved sessions) applies as usual.
_KEY_IN_MEMORY_ONLY = 'cli_auth_credentials_store="ephemeral"'


class CodexLoginError(Exception):
    """The separate OpenAI key could not be used without touching the user's own Codex login."""


def _give_own_threads(client: Any) -> None:
    """Has every call of this client wait on threads of its own. The SDK waits on asyncio's shared ones, and holds one of
    them for as long as the session is open, to read the usage notifications. There are only a few of those (cores + 4),
    and everything else the companion does off the event loop needs one: about a dozen open sessions would stop it all.

    The threads end with the client: closing it wakes those that wait, and an executor nobody holds lets go of the rest."""
    calls = getattr(client, "_client", None)
    if not hasattr(calls, "_call_sync"):
        return  # a stand-in, which has no process to wait for
    threads = ThreadPoolExecutor(max_workers=_THREADS_PER_SESSION, thread_name_prefix="codex")

    async def call(fn: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Any:
        return await asyncio.get_running_loop().run_in_executor(threads, functools.partial(fn, *args, **kwargs))

    calls._call_sync = call


def _engine_is_gone(exc: BaseException) -> bool:
    """Whether a failed call means that the Codex process ended or can no longer be read, not that it refused."""
    from openai_codex.errors import CodexError, JsonRpcError

    return isinstance(exc, BrokenPipeError) or (isinstance(exc, CodexError) and not isinstance(exc, JsonRpcError))


class CodexCannotAsk(Exception):
    """A session that asks the person was wanted, and nobody knows whether this Codex would. The text is for the phone."""


_NO_SETTINGS = (
    "Codex did not say which settings it goes by, so “Ask me” cannot be relied on. Try again, or choose “Codex decides”."
)
_FIXED_HOOK = (
    "A hook for {} that was set by whoever manages this computer may run a program from this project, which Codex can change "
    "without asking. Choose Read-only or Full access, or “Codex decides”."
)


class CodexThreadGone(Exception):
    """Codex does not find the conversation a session is to go on with, or does not take it."""


def new_client(env: Optional[Mapping[str, str]] = None, *, key_in_memory: bool = False) -> Any:
    """`env` is laid over this process's own for the engine alone. It names the folder of an added account."""
    from openai_codex import CodexConfig

    from .codex_engine import Codex

    given = (*overrides(), *((_KEY_IN_MEMORY_ONLY,) if key_in_memory else ()))
    return Codex(CodexConfig(config_overrides=given, env=dict(env) if env else None))


def _login_file() -> str:
    return os.path.join(os.environ.get("CODEX_HOME") or os.path.expanduser("~/.codex"), "auth.json")


def _read_login() -> Optional[bytes]:
    try:
        with open(_login_file(), "rb") as f:
            return f.read()
    except FileNotFoundError:
        return None


def _put_back_login(before: Optional[bytes]) -> None:
    if before is None:
        with contextlib.suppress(FileNotFoundError):
            os.remove(_login_file())
        return
    # Written in place, which keeps the file's own permissions.
    with open(_login_file(), "wb") as f:
        f.write(before)


async def _login_with_key(client: Any, api_key: str) -> None:
    """Logs this one client in with the user's separate key. An engine that ignores `_KEY_IN_MEMORY_ONLY` would write
    the key over their own login, so that is looked for, undone, and the session does not start. Only our key turning
    up in the file counts as that: the user's own Codex may renew its login there at any moment."""
    before = await asyncio.to_thread(_read_login)
    await client.login_api_key(api_key)
    after = await asyncio.to_thread(_read_login)
    key = api_key.encode("utf-8")
    if after is not None and key in after and (before is None or key not in before):
        await asyncio.to_thread(_put_back_login, before)
        raise CodexLoginError(
            "This version of Codex cannot use a separate OpenAI key without replacing your own Codex login, so the "
            "session was not started and your login was put back. Update Codex, or choose the computer's own login."
        )


def _said(message: Any, model: Optional[str]) -> str:
    """Why a turn failed, for a person. Codex passes on what the service answered as it came, JSON and address included."""
    if not isinstance(message, str) or not message:
        return _TURN_FAILED
    words = re.sub(r",? url: \S+$", "", message)
    with contextlib.suppress(ValueError):
        answer = json.loads(words)
        inner = answer.get("error", answer) if isinstance(answer, dict) else None
        said = inner.get("message") or inner.get("detail") if isinstance(inner, dict) else None
        words = said if isinstance(said, str) and said else words
    # No code of Codex's says so. Its default can be refused as well, and then there is no other to offer.
    if model is not None and model in words and "model" in words.replace(model, ""):
        return f"Codex can't use the model {model}: {words} Choose another one in the session's menu, or the default."
    return words


def _is_spawn_subagent_call(item: Any) -> bool:
    """Whether this item starts a subagent. The other `collabAgentToolCall` tools (sendInput, wait, closeAgent and so
    on) manage one that already runs, and shown the same way each would look like another subagent."""
    from openai_codex.generated.v2_all import CollabAgentTool

    return getattr(item, "type", None) == "collabAgentToolCall" and getattr(item, "tool", None) == CollabAgentTool.spawn_agent


def _tool_name_for_item(item: Any) -> str:
    item_type = getattr(item, "type", None)
    if item_type == "commandExecution":
        return "Bash"
    if item_type == "mcpToolCall":
        return getattr(item, "tool", "McpTool")
    if item_type == "fileChange":
        return APPLY_PATCH
    if _is_spawn_subagent_call(item):
        # Claude's name for it, which mobile/lib/toolDescriptions.ts shows as a running subagent.
        return "Task"
    return item_type or "unknown"


def _tool_input_for_item(item: Any) -> dict[str, Any]:
    item_type = getattr(item, "type", None)
    if item_type == "commandExecution":
        return {"command": plain_command(getattr(item, "command", ""))[0]}
    if item_type == "mcpToolCall":
        return {"arguments": getattr(item, "arguments", None)}
    if item_type == "fileChange":
        return {"changes": file_changes(getattr(item, "changes", []))}
    if _is_spawn_subagent_call(item):
        return {"prompt": getattr(item, "prompt", None) or ""}
    return {}


def _sandbox_from_wire(sandbox: Optional[str]) -> Optional[Any]:
    """The sandbox a phone asked for, by the enum member's name ("workspace_write"), not its value
    ("workspace-write"). None stays None; an unknown name raises KeyError, which each caller deals with in its own
    way."""
    from openai_codex import Sandbox

    return Sandbox[sandbox] if sandbox is not None else None


# What a turn is started with: who answers Codex's questions, and what it may do without one.
Chosen = tuple[str, Optional[str]]


async def _without(client: Any, model: Optional[str]) -> Optional[str]:
    """This model, when Codex says that it does not have it. It would be taken all the same and fail with each message."""
    if model is None:
        return None
    models = await models_of(client)
    if models is None or not models.lacks(model):
        return None
    logger.info("Codex does not have the model %s; its default is used", model)
    return model


async def _model_for_turn(session: "_CodexSession") -> Optional[str]:
    """Codex goes on with the model of the turn before when it is told none. So the way back to its default has a name."""
    if session.model is not None or not session.had_a_model:
        return session.model
    models = await models_of(session.client, session.cwd)
    return models.default if models is not None else None


async def _hooks_of(client: Any, cwd: Optional[str]) -> Optional[list[dict[str, Any]]]:
    """None when Codex does not say."""
    if not hasattr(client, "hooks"):
        return []  # a stand-in
    await client.ready()
    try:
        return await client.hooks(cwd)
    except Exception as exc:
        logger.warning("Codex did not say which hooks there are, so it runs without: %s", type(exc).__name__)
        return None


async def _why_it_cannot_ask(client: Any, hooks: Optional[list[dict[str, Any]]]) -> Optional[str]:
    if not hasattr(client, "switched_on"):
        return None  # a stand-in
    await client.ready()
    try:
        switched_on = await client.switched_on()
    except Exception as exc:
        logger.warning("Codex did not say what it runs with: %s", type(exc).__name__)
        switched_on = None
    return why_it_cannot_ask(client.version(), switched_on, hooks)


def _what_to_leave_out(
    home: str,
    cwd: str,
    settings: Optional[CodexSettings],
    hooks: Optional[list[dict[str, Any]]],
    unasked: bool,
    servers_start_in: Optional[str] = None,
) -> tuple[dict[str, Any], Found]:
    """The settings of the thread, and what is left out as a program of the project. `unasked` is whether Codex may change
    the project's files without a question. `servers_start_in` is a folder of the companion's own."""
    plugins = plugins_in(home)
    found = Found()
    if unasked:
        if settings is None:
            raise CodexCannotAsk(_NO_SETTINGS)
        servers = [(plugin.name, server) for plugin in plugins for server in plugin.servers]
        found = find(cwd, settings.servers, hooks or [], servers, start_in=_kept_empty(servers_start_in))
        if found.fixed_hook is not None:
            raise CodexCannotAsk(_FIXED_HOOK.format(found.fixed_hook))
    return thread_config(hooks, any(plugin.approves for plugin in plugins), found), found


def _kept_empty(folder: Optional[str]) -> Optional[str]:
    """This folder, made if need be. Nobody may write into it, so that it stays empty: a server that tries hears of it,
    and what it wrote would else be found by the next one. None when it cannot be used."""
    if folder is None:
        return None
    try:
        os.makedirs(folder, exist_ok=True)
        if os.path.islink(folder) or os.listdir(folder):
            logger.warning("the folder in which MCP servers are started is not empty, so it is not used")
            return None
        os.chmod(folder, 0o500)
    except OSError as exc:
        logger.warning("no folder to start MCP servers in: %s", type(exc).__name__)
        return None
    return folder


async def _until(done: Callable[[], bool]) -> None:
    while not done():
        await asyncio.sleep(0.01)


def _all_of(messages: "Sequence[_Message]", *, goes_on: bool = False) -> Any:
    """The input of one turn. `goes_on` is for one that is to answer a message which Codex has read already."""
    from openai_codex import TextInput

    if len(messages) == 1 and not goes_on:
        return messages[0].input
    items: list[Any] = [TextInput(text=_GO_ON)] if goes_on else []
    for i, message in enumerate(messages):
        if message.cancelled:
            items.append(TextInput(text=_CANCELLED_UNREAD))
        elif i and messages[i - 1].cancelled:
            items.append(TextInput(text=_NOT_CANCELLED))
        items += message.input if isinstance(message.input, list) else [message.input]
    return items


async def _nobody_to_answer(number: Any, answer: dict[str, Any]) -> None:
    """A stand-in for Codex that never asks."""


async def _shown_at_once(thread_id: Optional[str], item_id: str) -> None:
    pass


# Codex names its two windows only "primary" and "secondary". By their length they are the same two as Claude's.
_WINDOWS_BY_MINUTES = {300: "five_hour", 10080: "seven_day"}


def window_name(name: str, window: Any) -> str:
    return _WINDOWS_BY_MINUTES.get(getattr(window, "window_duration_mins", None) or 0, name)


def _status_from_used_percent(used_percent: int, rate_limit_reached_type: Optional[Any]) -> str:
    """The Claude CLI's status word ("allowed", "allowed_warning", "rejected") for one Codex usage window.
    `rate_limit_reached_type` can report a stop at less than 100%, when a workspace's credits are used up for
    example."""
    if rate_limit_reached_type is not None or used_percent >= _RATE_LIMIT_REJECTED_USED_PERCENT:
        return "rejected"
    if used_percent >= _RATE_LIMIT_APPROACHING_USED_PERCENT:
        return "allowed_warning"
    return "allowed"


def _tool_result_for_item(item: Any) -> tuple[Any, bool]:
    """(content, is_error), with the content as a Claude tool result has it: a text or a list of blocks."""
    item_type = getattr(item, "type", None)
    status = getattr(item, "status", None)
    status_value = getattr(status, "value", status)
    is_error = status_value in ("failed", "declined")
    if item_type == "commandExecution":
        return getattr(item, "aggregated_output", None) or "", is_error
    if item_type == "mcpToolCall":
        error = getattr(item, "error", None)
        if error is not None:
            return error.message, True
        result = getattr(item, "result", None)
        if result is None:
            return "", is_error
        # A server may answer with structured data only.
        structured = result.structured_content
        return result.content or ("" if structured is None else json.dumps(structured, ensure_ascii=False)), is_error
    if item_type == "fileChange":
        return f"{len(getattr(item, 'changes', []))} file(s) changed", is_error
    if _is_spawn_subagent_call(item):
        return ("Subagent failed" if is_error else "Subagent finished"), is_error
    return "", is_error


class CodexAdapter(OwnSessions):
    """Owns every Codex session this companion starts."""

    def __init__(
        self,
        client_factory: Optional[ClientFactory] = None,
        *,
        cwd: Optional[str] = None,
        permission_rules_path: Optional[str] = None,
        servers_start_in: Optional[str] = None,
    ):
        super().__init__()
        self._client_factory = client_factory
        self._cwd = cwd
        # Told the session whose conversation had to be begun anew: what was kept of it names one that Codex does not have.
        self.on_new_thread: Optional[Callable[[str], None]] = None
        # An empty folder in which MCP servers are started, away from the project. None leaves them there.
        self._servers_start_in = servers_start_in
        # Where the "always allow in this project" rules are kept. None turns looking for one off.
        self.permission_rules_path = permission_rules_path
        # Whether saved rules may answer in this session. Set by the daemon; asked from a thread.
        self.rules_answer: Callable[[str], bool] = lambda session_id: True
        # Held so that what runs beside the sessions is not garbage-collected before it is done.
        self._closing: set[asyncio.Task] = set()

    async def connect(
        self,
        session_id: str,
        *,
        cwd: Optional[str] = None,
        model: Optional[str] = None,
        sandbox: Optional[str] = None,
        permission_mode: Optional[str] = None,
        api_key: Optional[str] = None,
        client_request_id: Optional[str] = None,
        env: Optional[Mapping[str, str]] = None,
        thread_id: Optional[str] = None,
        fork: bool = False,
        account: Optional[Mapping[str, str]] = None,
    ) -> None:
        """`thread_id` is the conversation to go on with, or with `fork` the one to begin from in a new one. Raises
        CodexThreadGone when Codex does not have it: starting an empty one in its place would look like a memory loss.
        `account` goes out with session_started: what the phone calls the account the session runs on.

        `api_key` is resolved by the caller, never read from this process's own environment: the daemon is the one
        place that knows whether the user chose their separate key ("personal") or the computer's own login
        ("vscode", no key passed). Without a key Codex uses whatever login it finds on this computer; with one, only
        this session does (see `_login_with_key`).

        `permission_mode` is "default" for a person who is asked, or "auto" for Codex's own reviewer, which is also what a
        phone gets that does not know the choice.

        An unknown `sandbox` or `permission_mode` raises: a session must not start with other access than the user chose.
        A `model` this Codex does not have is another matter: the default runs in its place, and the phone is told."""
        mode = permission_mode or CODEX_DECIDES
        if mode not in MODES:
            raise ValueError(f"no such permission mode for Codex: {mode}")
        # One whose engine stopped may be started again under its id; only a live one stands in the way.
        existing = self._sessions.get(session_id)
        if existing is not None and not existing._ended:
            raise ValueError(f"session already connected: {session_id}")

        _sandbox_from_wire(sandbox)
        how = _HowToStart(env=env, api_key=api_key, cwd=cwd or self._cwd)
        begun = await self._begin(how, model=model, sandbox=sandbox, mode=mode, thread_id=thread_id, fork=fork)
        session = _CodexSession(session_id, client=begun.client, thread=begun.thread)
        session.how = how
        session.cwd = resolved_cwd = how.cwd
        session.model = begun.model
        # A conversation that is taken up keeps the model of its last turn.
        session.had_a_model = begun.model is not None or thread_id is not None
        session.sandbox = sandbox = begun.sandbox
        session.mode = mode
        session.settings_applied = thread_settings(mode, begun.sandbox)
        session.cannot_ask = begun.cannot_ask
        session.unwritten = thread_id is None
        if existing is not None and thread_id is not None and not fork:
            session.unread = existing.unread
            for message in session.unread:
                message.number = 0

        session.approvals = Approvals(
            emit=session.emit,
            answer=getattr(begun.client, "answer", _nobody_to_answer),
            call_shown=functools.partial(self._call_shown, session),
            # What may change files unasked could change the script that a rule then runs outside the sandbox.
            rules_for_commands=lambda: (session.began_with or session.chosen())[1] in (FULL_ACCESS, READ_ONLY),
            cwd=resolved_cwd,
            rules_path=self.permission_rules_path,
            rules_answer=lambda: self.rules_answer(session_id),
        )
        self._sessions[session_id] = session
        if existing is not None:
            release_subscribers(existing)
        # `model` and `sandbox` as they came from the phone, the same words `session_model`/`session_sandbox` use later:
        # the dashboard shows the latest of either.
        session.emit(
            "session_started",
            mode="sdk_owned",
            agent="codex",
            cwd=resolved_cwd,
            model=begun.model,
            sandbox=sandbox,
            permission_mode=mode,
            client_request_id=client_request_id,
            **({"project_settings": True} if begun.of_project else {}),
            **(account or {}),
        )
        if begun.gone_model is not None:
            session.emit("session_model", model=None, missing_model=begun.gone_model)
        self._take_up(session, begun)

    async def _begin(
        self,
        how: "_HowToStart",
        *,
        model: Optional[str],
        sandbox: Optional[str],
        mode: str,
        thread_id: Optional[str],
        fork: bool = False,
    ) -> "_Begun":
        """A Codex of its own with this conversation in it, which has begun nothing yet and knows who answers."""
        from openai_codex import ApprovalMode, Sandbox
        from openai_codex.errors import InvalidRequestError

        client = self.client_for(how.env, key_in_memory=bool(how.api_key))
        _give_own_threads(client)
        # Until a session has it nothing else holds the client, so whatever fails here has to close it.
        try:
            if how.api_key:
                await _login_with_key(client, how.api_key)
            gone = await _without(client, model)
            if gone is not None:
                model = None
            settings = await settings_for(client, how.cwd)
            if sandbox is None and settings is not None:
                # The person's own, else the one the phone shows for a session that names none.
                sandbox = settings.sandbox or WORKSPACE_WRITE
            hooks = await _hooks_of(client, how.cwd)
            cannot_ask = await _why_it_cannot_ask(client, hooks)
            if cannot_ask is not None and mode == ASK_ME:
                raise CodexCannotAsk(cannot_ask)
            asked = {
                "approval_mode": ApprovalMode.auto_review,
                "cwd": how.cwd,
                "model": model,
                # Never the one that was chosen, which goes with each turn: a thread that may write makes Codex note this
                # folder as trusted in the person's own settings, for good, and from then on the project's settings and
                # rules can allow things without a question.
                "sandbox": Sandbox.read_only,
            }
            unasked, left_out = changes_go_unasked(mode, sandbox), Found()
            if hasattr(client, "hooks"):  # not a stand-in
                config, left_out = await asyncio.to_thread(
                    _what_to_leave_out, client.home(), how.cwd or os.getcwd(), settings, hooks, unasked, self._servers_start_in
                )
                if config:
                    asked["config"] = config
            heard = None
            if hasattr(client, "listen"):
                from .codex_engine import FromTheStart

                heard = FromTheStart()
                client.listen(heard)
            if thread_id is None:
                thread = await client.thread_start(**asked)
            else:
                try:
                    thread = await (client.thread_fork if fork else client.thread_resume)(thread_id, **asked)
                except InvalidRequestError as exc:
                    # How Codex says that it does not have it. Any other error is a trouble of the moment.
                    logger.warning("Codex did not take up a thread: %s", exc)
                    raise CodexThreadGone(thread_id) from exc
            # Now rather than with the first message: a Codex that cannot do it must not look started.
            wanted = thread_settings(mode, sandbox)
            if wanted != thread_settings(CODEX_DECIDES, None):
                await client.set_approvals(thread.id, wanted)
        except BaseException:
            await client.close()
            raise
        of_project = settings is not None and settings.of_project
        return _Begun(client, thread, model, gone, sandbox, of_project, cannot_ask, heard, unasked, left_out)

    def _take_up(self, session: "_CodexSession", begun: "_Begun", *, cut_off: bool = False) -> None:
        """`cut_off` is for work that was ended because of what is left out now."""
        session.unasked, session.looked_for = begun.unasked, begun.left_out.looked_for
        names = begun.left_out.names()
        if names and (cut_off or names != session.told_left_out):
            session.emit("session_left_out", **names, **({"cut_off": True} if cut_off else {}))
        elif cut_off:
            session.emit("error", message=_CUT_OFF_FOR_NOTHING)
        session.told_left_out = names
        session.moved = set(begun.left_out.moved)
        if begun.heard is not None:
            begun.heard.hand_over(functools.partial(self._heard, session, begun.client, asyncio.get_running_loop()))
        # Not per turn: usage readings come on the client's global stream, whether or not a turn is running.
        session.notification_task = asyncio.create_task(self._drain_account_notifications(session))

    def client_for(self, env: Optional[Mapping[str, str]], *, key_in_memory: bool = False) -> Any:
        """A client that is not connected yet, on the account this environment names."""
        if self._client_factory is None:
            return new_client(env, key_in_memory=key_in_memory)
        return self._client_factory(env=env) if env else self._client_factory()

    def client_of(self, session_id: str) -> Any:
        """The connected client of a session, for a question that is not part of its conversation."""
        session = self._sessions.get(session_id)
        return session.client if session is not None and not session._ended and session.stop is None else None

    def thread_of(self, session_id: str) -> Optional[str]:
        """What Codex calls this session's conversation."""
        session = self._sessions.get(session_id)
        thread_id = getattr(session.thread, "id", None) if session is not None else None
        return thread_id if isinstance(thread_id, str) and thread_id else None

    async def send_message(
        self,
        session_id: str,
        text: str,
        attachments: Sequence[Any] = (),
        *,
        client_action_id: Optional[str] = None,
        echo: bool = True,
    ) -> None:
        """`echo=False` is for a message the phone has been told of already."""
        from openai_codex import TextInput

        session = self._get(session_id)
        message = session.take(_turn_input(text, attachments) if attachments else TextInput(text=text))
        if echo:
            session.emit("user_message", **message_echo(text, attachments, client_action_id))
        await self._hand_over(session, message)

    async def _hand_over(self, session: "_CodexSession", message: "_Message") -> None:
        # One at a time and in the order they arrived: the daemon runs every action from the phone as its own task.
        async with session.send_lock:
            if session.stop is not None:
                await self._stop(session, "")
            while not message.cancelled:
                await self._bring_up_to_date(session)
                # Ending the session is one of the ways the turn it waited for can be over. Its next Codex gets the message.
                if self._is_over(session) or message not in session.unread:
                    return
                if message.cancelled:
                    break
                if await self._add_to_running_turn(session, message) or self._is_over(session):
                    return
                # The choice can have changed while the turn before came to its end.
                if not message.cancelled and not session.needs_another_codex():
                    await self._start_turn(session, message)
                    return
            if not self._is_over(session) and not session.at_work() and session.last_said != "waiting_for_input":
                session.emit("waiting_for_input", subtype="codex_turn_completed")

    def _is_over(self, session: "_CodexSession") -> bool:
        return self._sessions.get(session.session_id) is not session or session._ended

    async def _bring_up_to_date(self, session: "_CodexSession") -> None:
        """Whatever goes on, even after its turn has ended, does so with the settings it began with."""
        while session.needs_another_codex():
            await self._stop(session, "Stopped to go on with your new settings", goes_on=True)

    @staticmethod
    async def _add_to_running_turn(session: "_CodexSession", message: "_Message") -> bool:
        """Hands a message to the turn that is under way, which answers it on the stream already being read. Starting
        another turn instead would not work: the engine folds the message into the running one all the same, and the
        new turn it names never reports anything. False once no turn is running."""
        running = session.stream_task
        if running is None or not session.turn_is_running():
            return False
        try:
            await session.steer(message)
        except Exception as exc:
            # It ended a moment ago, or is of a kind that takes no additions. Its last output is still being read.
            logger.info("Codex session %s: waiting for the running turn to end: %s", session.session_id, exc)
            message.handed = None
            await asyncio.wait({running})
            return False
        # Taken in the moment the turn ended, it is in nobody's hands.
        return not (running.done() and message in session.unread and session.stop is None)

    async def _start_turn(self, session: "_CodexSession", message: "_Message") -> None:
        session.turn_starting = True
        session.interrupt_requested = False
        first, session.used = not session.used, True
        session.rest_is_due = False
        session.answering = message
        # Taken once: a change that comes in between must not start a turn with half of each.
        chosen = session.chosen()
        try:
            if first and hasattr(session.client, "pid"):
                await asyncio.to_thread(session.look_below)
                session.standing = standing(session.below, session.client.pid() or 0)
            await self._apply_approvals(session, chosen)
            session.began_with = chosen
            waiting = [one for one in session.unread if one.number <= message.number]
            turn_handle = await session.thread.turn(
                _all_of(waiting, goes_on=message not in session.unread),
                model=await _model_for_turn(session),
                sandbox=_sandbox_from_wire(chosen[1]),
                **session.hand(waiting),
            )
        except Exception as exc:
            session.turn_starting = False
            if session.stop is not None:
                return  # its process was ended under it, and the message goes to the next one
            if _engine_is_gone(exc):
                self._engine_stopped(session, exc)
                return
            logger.warning("Codex turn failed to start for session %s: %s", session.session_id, exc)
            # The person is told, so it is not kept: one that Codex cannot take would keep every later one from it too.
            session.unread = [one for one in session.unread if one is not message]
            session.answering = None
            session.emit("error", message=str(exc))
            return
        session.accepted(waiting)
        if self._sessions.get(session.session_id) is not session or session.stop is not None:
            session.turn_starting = False
            return  # ended while the turn was starting; nobody would stop its task any more
        if session.begun is not None and session.begun != turn_handle.id:
            # Codex had begun one by itself a moment before, with the settings from then, and added the message to it.
            session.turn_starting = False
            too_often = session.began_alone > _ALONE_AT_MOST
            why = "Stopped to go on with your message"
            await self._stop(session, why, goes_on=True, for_good=_WORKS_ALONE if too_often else None)
            if not session._ended and not session.closing:
                session.began_alone += 1
                await self._start_turn(session, message)
            return
        session.began_alone = session.starts = 0
        session.current_turn = turn_handle
        session.stream_task = asyncio.create_task(self._drive_turn(session, turn_handle))

    async def _hand_over_again(self, session: "_CodexSession") -> None:
        """For the message that is still to be answered, when its turn has ended without that."""
        if session.stream_task is not None:
            await asyncio.wait({session.stream_task})
        async with session.send_lock:
            if session.stop is not None:
                await self._stop(session, "")
            await self._bring_up_to_date(session)
            if self._is_over(session) or session.turn_is_running():
                return  # another message can have begun a turn meanwhile, and taken this one along
            if session.answering is not None:
                await self._start_turn(session, session.answering)
            elif not session.at_work() and session.last_said != "waiting_for_input":
                self._rests(session)  # cancelled in the meantime

    @staticmethod
    async def _apply_approvals(session: "_CodexSession", chosen: Chosen) -> None:
        """Tells Codex who answers its questions, when that is not what it knows already. A failure keeps the turn from
        starting: it would run under another choice than the person's."""
        wanted = thread_settings(*chosen)
        if wanted != session.settings_applied:
            await session.client.set_approvals(session.thread.id, wanted)
            session.settings_applied = wanted

    # -- stopping --------------------------------------------------------------------------------------------------------

    async def _stop(
        self,
        session: "_CodexSession",
        why: str,
        *,
        goes_on: bool = False,
        for_good: Optional[str] = None,
        leaves_out: bool = False,
    ) -> None:
        """Ends everything this session has going, and has a Codex ready for the next message. `goes_on` is for one that
        follows at once: the person then hears nothing of the end. `for_good` ends the session too, with these words.
        `leaves_out` is for an end nobody asked for, whose reason comes with the next Codex. Whoever comes while it is under
        way waits for it."""
        if not hasattr(session.client, "pid"):
            await self._tell_to_stop(session, why, goes_on)
            return
        if session.stop is None:
            session.stop = asyncio.create_task(self._stop_and_begin_again(session, why, goes_on, for_good, leaves_out))
        await asyncio.shield(session.stop)

    async def _tell_to_stop(self, session: "_CodexSession", why: str, goes_on: bool) -> None:
        """For a stand-in, which has no process and stops when it is told to."""
        left = session.approvals.take_back(why)
        session.goes_on = goes_on
        running = session.stream_task
        if session.turn_starting:
            session.interrupt_requested = True
        elif session.turn_is_running():
            await self._interrupt_turn(session)
        await self._stop_subagents(session)
        await session.approvals.refuse_all(left)
        if goes_on and running is not None:
            await asyncio.wait({running}, timeout=_STOP_SECONDS)
        session.goes_on = False
        session.used = False

    async def _stop_and_begin_again(
        self, session: "_CodexSession", why: str, goes_on: bool, for_good: Optional[str], leaves_out: bool
    ) -> None:
        at_work = session.at_work()
        cut_off = at_work and leaves_out
        session.starts += 1
        if session.starts > _STARTS_IN_A_ROW:
            for_good = for_good or _NO_END_OF_STARTS
        try:
            await self._end_engine(session, why)
            self._close_open_items(session, session.progress)
            if session.closing:
                return
            if for_good is not None:
                session.stop = None
                self._engine_stopped(session, RuntimeError(why), said=for_good)
                return
            if leaves_out:
                session.answering = None  # the person is asked to send another message
            goes_on_by_itself = session.answering is not None and not goes_on
            # Not before it is true: until here a command could still have been running.
            if cut_off or goes_on_by_itself:
                pass  # the reason comes first, or the answer
            elif at_work and not goes_on:
                self._rests(session)
            else:
                self._rest_if_over(session)
            how = {"model": session.model, "sandbox": session.sandbox, "mode": session.mode}
            try:
                begun = await self._begin(session.how, thread_id=session.thread.id, **how)
            except CodexThreadGone:
                if not session.unwritten:
                    raise
                # Codex keeps a conversation from its first message on.
                begun = await self._begin(session.how, thread_id=None, **how)
            if session.closing:
                await begun.client.close()
                return
            is_new = begun.thread.id != session.thread.id
            session.client, session.thread = begun.client, begun.thread
            if is_new and self.on_new_thread is not None:
                self.on_new_thread(session.session_id)
            if begun.gone_model is not None and session.model == begun.gone_model:
                self.set_session_model(session.session_id, None, missing=begun.gone_model)
            session.settings_applied = thread_settings(how["mode"], begun.sandbox)
            if session.sandbox is None and begun.sandbox is not None:
                # Codex says only now what the person's own is.
                self.set_session_sandbox(session.session_id, begun.sandbox)
            session.approvals.answer = begun.client.answer
            self._take_up(session, begun, cut_off=cut_off)
            if cut_off:
                self._rests(session)
            if goes_on_by_itself:
                # Nobody cancelled it, and nobody else would see to it. A Cancel that came since is seen there.
                session.stop = None
                self._in_background(self._hand_over_again(session))
        except Exception as exc:
            session.stop = None
            self._engine_stopped(session, exc, said=str(exc) if isinstance(exc, CodexCannotAsk) else ENGINE_STOPPED)
        finally:
            session.stop = None

    async def _end_engine(self, session: "_CodexSession", why: str) -> None:
        """Returns when nothing of it runs any more: neither Codex nor a command, a script or a subagent."""
        session.approvals.take_back(why)
        # Codex can end a command by itself, and what that had started in a session of its own is nobody's child then.
        await asyncio.to_thread(session.look_below)
        try:
            # First in its own way, so that the conversation says where it was stopped.
            await asyncio.wait_for(self._ask_to_stop(session), _STOP_SECONDS)
        except asyncio.TimeoutError:
            logger.info("Codex session %s did not stop by itself in time", session.session_id)
        except Exception as exc:
            logger.info("Codex session %s was not asked to stop: %s", session.session_id, type(exc).__name__)
        pid = session.client.pid()
        programs = await asyncio.to_thread(end_codex, pid) if pid is not None else []
        await asyncio.gather(self._close_client(session), end({*session.below, *programs}))
        # The closing wakes the threads these wait on, so not before it. The SDK does not wake that of a turn whose reader
        # is gone already.
        for task in (session.stream_task, session.notification_task, session.watch, session.looks):
            await cancel_and_wait(task)
        session.subagents.clear()
        session.going.clear()
        session.over.clear()
        session.approvals.forget_calls()
        session.used = session.turn_starting = session.interrupt_requested = False
        session.current_turn = session.begun = None
        session.below = []

    async def _ask_to_stop(self, session: "_CodexSession") -> None:
        # One that is stopped before it has read its message leaves it out of the conversation.
        await _until(lambda: not session.turn_starting and not session.reads_its_first())
        if session.turn_is_running():
            await self._interrupt_turn(session)
        await self._stop_subagents(session)
        await _until(lambda: not session.turn_is_running())

    @staticmethod
    async def _stop_subagents(session: "_CodexSession") -> None:
        """Codex goes on with them when it stops the turn that started them."""
        for thread_id, turn_id in list(session.subagents.items()):
            if turn_id is not None:
                try:
                    await session.client.stop_turn(thread_id, turn_id)
                except Exception as exc:
                    logger.info("Codex session %s: a subagent was not stopped: %s", session.session_id, exc)

    # -- Codex's questions ----------------------------------------------------------------------------------------------

    def _heard(
        self,
        session: "_CodexSession",
        client: Any,
        loop: asyncio.AbstractEventLoop,
        method: str,
        params: Mapping[str, Any],
        number: Any,
    ) -> bool:
        """On the thread that reads Codex. Handed over in the order it was said: a question that ends with its turn has to
        be settled before the phone hears that the turn is over, or the session would look at work again."""
        if session._ended or session.closing:
            return False
        loop.call_soon_threadsafe(self._take_in, session, client, method, params, number)
        return True

    def _take_in(
        self, session: "_CodexSession", client: Any, method: str, params: Mapping[str, Any], number: Any
    ) -> None:
        if session._ended or session.closing or client is not session.client:
            return  # it was on its way here meanwhile, and would put up a card after the end
        approvals = session.approvals
        if method in ("item/started", "item/completed"):
            self._keep_count(session, method, params)
        if number is not None:
            if session.stop is not None:
                return  # its process is about to end, and runs nothing of it
            if params.get("turnId") in session.over:
                # Asked by a script that outlived its turn. Codex does nothing after an Allow either.
                approvals.refuse_too_late(number, method, params.get("itemId"))
                return
            approvals.on_request(number, method, params)
        elif method == "item/started":
            approvals.on_item_started(params.get("turnId"), params["item"])
        elif method == "item/completed":
            if params["item"].get("type") == "userMessage":
                session.has_read(params["item"].get("clientId"))
            approvals.on_item_over(params["item"].get("id"))
            if params["item"].get("type") in ("commandExecution", "fileChange"):
                self._look_where_servers_look(session)
        elif method == "mcpServer/startupStatus/updated":
            name = params.get("name")
            if params.get("status") == "failed" and params.get("threadId") == session.thread.id and name in session.moved:
                # It can be one that goes by the folder it is started in. Said once: Codex tries again by itself.
                session.moved.discard(name)
                if name not in session.told_not_started:
                    session.told_not_started.add(name)
                    session.emit("session_left_out", not_started=[name])
        elif method == "serverRequest/resolved":
            approvals.on_withdrawn(params.get("requestId"))
        elif method == "turn/started":
            if params.get("threadId") != session.thread.id:
                at_work = session.at_work()
                session.subagents[params["threadId"]] = params["turn"]["id"]
                if not at_work:
                    self._works_again(session)
                # It has the MCP servers started once more for itself.
                self._look_where_servers_look(session)
            else:
                self._begun(session, params["turn"]["id"])
        elif method == "turn/completed":
            approvals.on_turn_over(params["turn"]["id"])
            session.over.add(params["turn"]["id"])
            if params.get("threadId") != session.thread.id:
                session.subagents[params["threadId"]] = None
                self._watch(session)
                self._rest_if_over(session)
            else:
                if session.begun == params["turn"]["id"]:
                    session.begun = None
                ours = session.current_turn is not None and session.current_turn.id == params["turn"]["id"]
                if ours and params["turn"].get("status") == "completed":
                    session.answering = None  # also when a stop has just begun

    @staticmethod
    def _works_again(session: "_CodexSession") -> None:
        if session.stop is None:
            session.rest_is_due = True
            session.emit("task_update", phase="turn_started")

    def _look_where_servers_look(self, session: "_CodexSession") -> None:
        """An MCP server that stayed can look for its program in the project before it looks anywhere else. Nothing lay there
        when the session began. Once something does, the next start would run it, and any subagent is one."""
        if session.stop is None and any(map(os.path.lexists, session.looked_for)):
            session.looked_for = frozenset()
            why = "Stopped to leave out an MCP server that would run a program from this project"
            self._in_background(self._stop(session, why, leaves_out=True))

    def _keep_count(self, session: "_CodexSession", method: str, params: Mapping[str, Any]) -> None:
        """A script of the newer models can outlive its turn, that of a subagent too, and begin commands after it. Codex says
        so, but the package passes on only what belongs to a turn under way."""
        item = params["item"]
        if item.get("type") not in _TOOL_ITEM_TYPES or session.stop is not None:
            return
        at_work, of_a_subagent = session.at_work(), params.get("threadId") != session.thread.id
        if item["type"] == "commandExecution" and method == "item/started":
            session.going[item["id"]] = params["threadId"]
            if session.looks is None or session.looks.done():
                session.looks = asyncio.create_task(self._look_below(session, session.client))
        elif item["type"] == "commandExecution":
            session.going.pop(item["id"], None)
        if of_a_subagent:
            # Its calls are not shown.
            if not at_work and session.at_work():
                self._works_again(session)
            self._watch(session)
            self._rest_if_over(session)
        elif params.get("turnId") in session.over:
            self._in_background(self._tell_after_its_turn(session, method, params))

    @staticmethod
    async def _look_below(session: "_CodexSession", client: Any) -> None:
        """Keeps in mind what runs under Codex while a command does. Should Codex crash, nobody could tell afterwards."""
        wait = 0.0
        while session.going and session.client is client and session.stop is None and not session._ended:
            await asyncio.to_thread(session.look_below)
            wait = min(wait + 0.2, _LOOK_BELOW_SECONDS)
            await asyncio.sleep(wait)

    async def _tell_after_its_turn(self, session: "_CodexSession", method: str, params: Mapping[str, Any]) -> None:
        from openai_codex.models import ItemCompletedNotification, ItemStartedNotification

        running = session.stream_task
        if running is not None and session.current_turn is not None and session.current_turn.id == params["turnId"]:
            await asyncio.wait({running})  # what came before it is still being read
        if session._ended or session.closing or session.stop is not None:
            return
        kind = ItemStartedNotification if method == "item/started" else ItemCompletedNotification
        await self._handle_notification(session, kind.model_validate(params), session.progress)
        self._watch(session)
        self._rests_after_all(session)

    def _watch(self, session: "_CodexSession") -> None:
        if session.going and (session.watch is None or session.watch.done()):
            session.watch = asyncio.create_task(self._watch_what_is_left(session, session.client))

    async def _watch_what_is_left(self, session: "_CodexSession", client: Any) -> None:
        """Codex says nothing of a command that ended with its script. The phone would show it as running for good."""
        looks = 0
        while session.going and looks < 2:
            await asyncio.sleep(_LOOK_SECONDS)
            if session._ended or session.closing or session.stop is not None or session.client is not client:
                return
            works = session.turn_starting or session.turn_is_running() or session.subagents_work()
            if works or await asyncio.to_thread(session.runs_something):
                looks = 0
            else:
                looks += 1
        session.going.clear()
        self._close_open_items(session, session.progress)
        self._rests_after_all(session)

    def _rests_after_all(self, session: "_CodexSession") -> None:
        if session.last_said == "tool_result":
            session.rest_is_due = True  # the phone took the call for work again
        self._rest_if_over(session)

    def _begun(self, session: "_CodexSession", turn_id: str) -> None:
        """A turn of the conversation itself. One that nobody here asked for is work like any other: the phone shows it, and
        a Cancel reaches it."""
        session.begun = turn_id
        if session.turn_starting or session.stop is not None:
            return  # ours, or looked at when ours has its number; or it ends with its process
        if session.current_turn is not None and session.current_turn.id == turn_id:
            return
        session.used = True
        compacts, session.compacting = session.compacting, False
        if not compacts and session.began_with != session.chosen():
            session.began_alone += 1
            logger.warning("Codex session %s began to work by itself under other settings", session.session_id)
            self._in_background(self._stop_what_began_alone(session))
            return
        if compacts:
            session.quiet_turn = turn_id  # the phone was not told that it began
        else:
            session.emit("task_update", phase="turn_started")
        session.current_turn = session.client.turn(session.thread.id, turn_id)
        session.stream_task = asyncio.create_task(self._drive_turn(session, session.current_turn))

    async def _stop_what_began_alone(self, session: "_CodexSession") -> None:
        too_often = session.began_alone > _ALONE_AT_MOST
        why = "Codex began this by itself, under other settings than you chose"
        await self._stop(session, why, for_good=_WORKS_ALONE if too_often else None)

    def _in_background(self, work: Any) -> None:
        task = asyncio.create_task(work)
        self._closing.add(task)
        task.add_done_callback(self._closing.discard)

    @staticmethod
    def _rest_if_over(session: "_CodexSession") -> None:
        """A subagent or a command can go on after the turn that started it. Nothing of Codex's says that the session as a
        whole is at rest."""
        if session.rest_is_due and not session.at_work():
            CodexAdapter._rests(session)

    @staticmethod
    def _rests(session: "_CodexSession") -> None:
        session.rest_is_due = False
        session.emit("waiting_for_input", subtype="codex_turn_completed")

    @staticmethod
    async def _call_shown(session: "_CodexSession", thread_id: Optional[str], item_id: str) -> None:
        if thread_id != session.thread.id:
            return  # a subagent's calls are not shown
        until = time.monotonic() + _CALL_SHOWN_SECONDS
        while item_id not in session.progress.seen_item_ids and time.monotonic() < until:
            await asyncio.sleep(0.01)

    async def interrupt(self, session_id: str) -> None:
        # The user may have ended the session at the same moment. Nothing left to cancel then.
        session = self._sessions.get(session_id)
        if session is None:
            return
        for message in session.unread:
            # Also those that wait to be handed over.
            message.cancelled = True
        session.answering = None
        if session.used or session.stop is not None or not hasattr(session.client, "pid"):
            await self._stop(session, "Session interrupted before this was answered")
        self._rest_if_over(session)

    def is_at_work(self, session_id: str) -> bool:
        session = self._sessions.get(session_id)
        return session is not None and not session._ended and session.at_work()

    async def come_to_rest(self, session_id: str, seconds: float) -> bool:
        """Stops the turn under way and waits for its end. False when there was none."""
        session = self._sessions.get(session_id)
        if session is None or not session.at_work():
            return False
        await self.interrupt(session_id)
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline and session.at_work():
            await asyncio.sleep(0.05)
        return True

    @staticmethod
    async def _interrupt_turn(session: "_CodexSession") -> None:
        try:
            await session.current_turn.interrupt()
        except Exception as exc:
            # It ended a moment ago, which its own last notification says.
            logger.info("Codex session %s: the turn was not interrupted: %s", session.session_id, exc)

    async def compact(self, session_id: str) -> None:
        session = self._get(session_id)
        session.compacting = True
        try:
            await session.thread.compact()
        except Exception as exc:
            session.compacting = False
            if _engine_is_gone(exc):
                self._engine_stopped(session, exc)
                return
            logger.warning("Codex compact failed for session %s: %s", session_id, exc)
            session.emit("error", message=str(exc))

    async def disconnect(self, session_id: str) -> None:
        session = self._let_go(session_id)
        if session is None:
            return
        session.closing = True
        why = "Session ended before this was answered"
        if session.stop is not None:
            # Which sees that it is not to begin again.
            session.approvals.take_back(why)
            await asyncio.wait({session.stop}, timeout=_DISCONNECT_CALL_TIMEOUT_SECONDS)
        elif hasattr(session.client, "pid"):
            await self._end_engine(session, why)
        else:
            session.approvals.take_back(why)
            if session.turn_is_running():
                try:
                    await asyncio.wait_for(self._interrupt_turn(session), timeout=_DISCONNECT_CALL_TIMEOUT_SECONDS)
                except asyncio.TimeoutError:
                    logger.warning("Codex session %r did not take the interrupt in time", session_id)
            # Before the readers are cancelled: the closing is what wakes the threads they wait on.
            await self._close_client(session)
            await cancel_and_wait(session.stream_task)
            await cancel_and_wait(session.notification_task)
        session.end("disconnected")

    @staticmethod
    async def _close_client(session: "_CodexSession") -> None:
        """Never raises: what comes after it must run, as nobody else can tell the phone that the session is over."""
        try:
            await asyncio.wait_for(session.client.close(), timeout=_DISCONNECT_CALL_TIMEOUT_SECONDS)
        except asyncio.TimeoutError:
            logger.warning(
                "closing Codex client on disconnect timed out for session_id=%r - giving up and proceeding with cleanup",
                session.session_id,
            )
        except BrokenPipeError:
            pass  # its process has ended already
        except Exception:
            logger.exception("failed to close Codex client on disconnect for session_id=%r", session.session_id)

    def _engine_stopped(self, session: "_CodexSession", exc: BaseException, *, said: str = ENGINE_STOPPED) -> None:
        """Ends a session whose Codex process is gone, once: every call that waits on it fails at the same time. One that
        is being closed or stopped has it gone on purpose."""
        if session._ended or session.closing or session.stop is not None:
            return
        # As text: a log record that is kept would keep the exception, and with it the client and its threads.
        logger.warning("the Codex process of session %s is gone: %s", session.session_id, str(exc))
        session.approvals.take_back("Codex stopped before this was answered")
        self._close_open_items(session, session.progress)
        session.emit("error", message=said)
        session.end("crashed")
        self._in_background(self._close_client(session))
        for task in (session.watch, session.looks):
            if task is not None:
                task.cancel()
        if session.going:
            # What ran under it goes on without it, and nobody could stop it any more. With no command under way the last look
            # is an old one, and has what a command left in the background on purpose.
            self._in_background(end(session.below))

    async def disconnect_all(self) -> None:
        """For the daemon's shutdown."""
        for session_id in self.discover_sessions():
            await self.disconnect(session_id)

    async def respond_to_permission(
        self, session_id: str, request_id: str, decision: str, *, message: str = ""
    ) -> None:
        """Codex's answer has no room for words. What a person says beside a Deny goes to it as a message instead: into the
        running turn first, so that Codex has the reason when it goes on."""
        session = self._get(session_id)
        said = False

        async def say_it_first() -> None:
            nonlocal said
            # A turn from before a change of the settings gets nothing more. The words then begin the next one.
            if not message or not session.turn_is_running() or session.began_with != session.chosen():
                return
            from openai_codex import TextInput

            words = session.take(TextInput(text=message))
            try:
                await asyncio.wait_for(session.steer(words), _WORDS_FIRST_SECONDS)
                said = True
            except Exception as exc:
                session.unread.remove(words)
                logger.info("Codex session %s: the words go after the answer: %s", session_id, type(exc).__name__)

        await session.approvals.settle(request_id, decision, message, before_no=say_it_first)
        if decision != "allow" and message and not said and self._sessions.get(session_id) is session:
            await self.send_message(session_id, message, echo=False)

    def pending_request(self, session_id: str, request_id: str) -> Optional[tuple[str, Any, Optional[str]]]:
        """(tool, input, cwd) of a request this session still waits on, or None."""
        session = self._sessions.get(session_id)
        return session.approvals.pending(request_id) if session is not None else None

    def may_remember(self, session_id: str, request_id: str) -> bool:
        """Whether "Always allow" was offered for a request that waits."""
        session = self._sessions.get(session_id)
        return session is not None and session.approvals.may_remember(request_id)

    def pending_request_ids(self) -> list[str]:
        return [request_id for session in self._sessions.values() for request_id in session.approvals.pending_ids()]

    def set_session_auto_approve(self, session_id: str, auto_approve: Optional[bool] = None) -> bool:
        # Codex has no auto-approve per session, so there is nothing to apply.
        return False

    async def choose_model(self, session_id: str, model: Optional[str]) -> bool:
        """`set_session_model` for a model from outside, which may be gone: the phone then hears that the default is used."""
        session = self._sessions.get(session_id)
        gone = await _without(session.client, model) if session is not None else None
        return self.set_session_model(session_id, model if gone is None else None, missing=gone)

    def set_session_model(self, session_id: str, model: Optional[str], *, missing: Optional[str] = None) -> bool:
        """Takes effect with the session's next turn. None is the default."""
        session = self._sessions.get(session_id)
        if session is None:
            return False
        session.had_a_model = session.had_a_model or model is not None
        session.model = model
        session.emit("session_model", model=model, **({"missing_model": missing} if missing is not None else {}))
        return True

    def model_of(self, session_id: str) -> Optional[str]:
        """The model that was chosen for this session and that Codex has, None for its default."""
        session = self._sessions.get(session_id)
        return session.model if session is not None else None

    def set_session_permission_mode(self, session_id: str, mode: Optional[str]) -> bool:
        """Takes effect with the session's next turn: Codex finishes the running one as it began it. What waits for an
        answer goes on waiting. An unknown mode changes nothing."""
        session = self._sessions.get(session_id)
        if session is None or mode not in MODES:
            return False
        if mode == ASK_ME and session.cannot_ask is not None:
            session.emit("error", message=session.cannot_ask)
            session.emit("session_permission_mode", permission_mode=session.mode)  # the phone shows the new one already
            return False
        session.mode = mode
        session.emit("session_permission_mode", permission_mode=mode)
        return True

    def set_session_sandbox(self, session_id: str, sandbox: Optional[str]) -> bool:
        """Takes effect with the session's next turn. An unknown or missing sandbox changes nothing: taken as "none
        asked for", it would send the next turn without the limit the user had set."""
        if sandbox is None:
            return False
        session = self._sessions.get(session_id)
        if session is None:
            return False
        try:
            _sandbox_from_wire(sandbox)
        except KeyError:
            return False
        session.sandbox = sandbox
        session.emit("session_sandbox", sandbox=sandbox)
        return True

    def get_cwd(self, session_id: str) -> Optional[str]:
        session = self._sessions.get(session_id)
        return session.cwd if session is not None else None

    def is_active(self, session_id: str) -> Optional[bool]:
        session = self._sessions.get(session_id)
        return None if session is None else not session._ended

    def emit_custom(self, session_id: str, type_: str, **data: Any) -> None:
        self._get(session_id).emit(type_, **data)

    def _get(self, session_id: str) -> "_CodexSession":
        session = self._sessions.get(session_id)
        if session is None:
            raise KeyError(f"no such Codex session: {session_id}")
        return session

    async def _drive_turn(self, session: "_CodexSession", turn_handle: Any) -> None:
        """Turns the notifications of one turn into events until it is over. A task of its own, so that `send_message`
        returns when the turn has started."""
        progress = _TurnProgress(open_item_ids=session.progress.open_item_ids & session.going.keys())
        progress.seen_item_ids |= progress.open_item_ids
        session.progress = progress
        try:
            async for raw_notification in turn_handle.stream():
                if session.closing:
                    continue  # the user has ended the session; how its turn stops is no news
                # The SDK wraps each one as Notification(method, payload).
                notification = (
                    raw_notification.payload if hasattr(raw_notification, "payload") else raw_notification
                )
                # The first one means that the engine has begun the turn.
                session.turn_starting = False
                if session.interrupt_requested:
                    session.interrupt_requested = False
                    await self._interrupt_turn(session)
                await self._handle_notification(session, notification, progress)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if _engine_is_gone(exc):
                self._engine_stopped(session, exc)
                return
            logger.warning("Codex turn stream crashed for session %s: %s", session.session_id, exc)
            session.answering = None
            self._close_open_items(session, progress)
            session.emit("error", message=str(exc))
        finally:
            session.turn_starting = False

    async def _drain_account_notifications(self, session: "_CodexSession") -> None:
        """Reads the client's global notifications for as long as the session lives, for the usage readings among them.

        `AsyncCodex` has no public way to them, so this reaches into its `_client`, which may change with any release
        of the package. A failed read is retried a few times (see _DRAIN_MAX_CONSECUTIVE_FAILURES); a notification that
        cannot be handled is skipped."""
        from openai_codex.generated.v2_all import AccountRateLimitsUpdatedNotification

        consecutive_failures = 0
        while True:
            try:
                notification = await session.client._client.next_notification()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if _engine_is_gone(exc):
                    # Said once. Another read would wait for ever, and hold its thread.
                    self._engine_stopped(session, exc)
                    return
                consecutive_failures += 1
                if consecutive_failures > _DRAIN_MAX_CONSECUTIVE_FAILURES:
                    logger.error(
                        "Codex account-notification drain giving up for session %s after %d consecutive "
                        "failures: %s",
                        session.session_id,
                        consecutive_failures,
                        exc,
                    )
                    return
                logger.warning(
                    "Codex account-notification drain hit a transient error for session %s "
                    "(attempt %d/%d), retrying: %s",
                    session.session_id,
                    consecutive_failures,
                    _DRAIN_MAX_CONSECUTIVE_FAILURES,
                    exc,
                )
                await asyncio.sleep(
                    min(_DRAIN_RETRY_BASE_DELAY_SECONDS * consecutive_failures, _DRAIN_RETRY_MAX_DELAY_SECONDS)
                )
                continue

            consecutive_failures = 0
            try:
                payload = notification.payload if hasattr(notification, "payload") else notification
                if isinstance(payload, AccountRateLimitsUpdatedNotification):
                    self._emit_rate_limit_from_snapshot(session, payload.rate_limits)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning(
                    "Codex account-notification drain failed to process a notification for session %s: %s",
                    session.session_id,
                    exc,
                )

    @staticmethod
    def _emit_rate_limit_from_snapshot(session: "_CodexSession", snapshot: Any) -> None:
        """One `rate_limit` event per usage window. Its percent becomes the fraction Claude's readings use; the fields it
        has no counterpart for are None."""
        for name, window in (("primary", snapshot.primary), ("secondary", snapshot.secondary)):
            if window is None:
                continue
            rate_limit_type = window_name(name, window)
            status = _status_from_used_percent(window.used_percent, snapshot.rate_limit_reached_type)
            # Codex sends these with every answer. Each one stored pushes something of the conversation out of what the
            # relay keeps, so only a change is sent. The reset time can be off by a second between two of them.
            minute = None if window.resets_at is None else round(window.resets_at / 60)
            reading = (status, window.used_percent, minute)
            if session.sent_rate_limits.get(rate_limit_type) == reading:
                continue
            session.sent_rate_limits[rate_limit_type] = reading
            session.emit(
                "rate_limit",
                rate_limit_type=rate_limit_type,
                status=status,
                utilization=window.used_percent / 100.0,
                resets_at=window.resets_at,
                overage_status=None,
                overage_resets_at=None,
                raw=None,
            )

    @staticmethod
    def _close_open_items(session: "_CodexSession", progress: "_TurnProgress", *, but: Collection[str] = ()) -> None:
        """Closes every call still open with a failed result."""
        for item_id in sorted(progress.open_item_ids.difference(but)):
            why = session.approvals.denied.pop(item_id, "Turn ended before this finished")
            session.emit("tool_result", tool_use_id=item_id, content=why, is_error=True)
        progress.open_item_ids.intersection_update(but)

    async def _handle_notification(
        self, session: "_CodexSession", notification: Any, progress: "_TurnProgress"
    ) -> None:
        from openai_codex.models import (
            ErrorNotification,
            ItemCompletedNotification,
            ItemStartedNotification,
            TurnCompletedNotification,
        )
        from openai_codex.generated.v2_all import TurnStatus

        if isinstance(notification, TurnCompletedNotification):
            # The last message of a turn, whether it completed, failed or was interrupted. A command that was running
            # when it was stopped is never reported as finished, and would go on spinning on the phone.
            if session.stop is not None:
                return  # the command it was at can still be running, so whoever stops it says when it is over
            session.answering = None
            if notification.turn.status is not TurnStatus.completed:
                # Nothing is said of them any more.
                session.going = {item: thread for item, thread in session.going.items() if thread != session.thread.id}
            self._close_open_items(session, progress, but=session.going)
            if session.goes_on:
                return  # with the next turn, which is about to start
            if notification.turn.status is TurnStatus.failed:
                # The error is the end of this turn, and has usually been reported already. "Waiting for input" on top
                # would show the session as fine and notify the user twice.
                if not progress.failed:
                    session.emit("error", message=_said(getattr(notification.turn.error, "message", None), session.model))
                return
            if session.quiet_turn == notification.turn.id:
                return
            left = [one for one in session.unread if one.handed is not None and not one.cancelled]
            if any(not one.again for one in left):
                for one in left:
                    one.again = True  # once: a Codex that never says what it reads would be asked without end
                session.answering = left[-1]
                self._in_background(self._hand_over_again(session))
                return
            if session.begun not in (None, notification.turn.id):
                return  # Codex has gone on by itself
            if session.going or session.subagents_work() or session.approvals.waiting:
                session.rest_is_due = True
                self._watch(session)
                return
            # What tells the phone that the agent is done and it is the user's turn, as SDKAdapter does.
            session.emit("waiting_for_input", subtype="codex_turn_completed")
            return

        if isinstance(notification, ItemStartedNotification):
            item = notification.item.root if hasattr(notification.item, "root") else notification.item
            item_type = getattr(item, "type", None)
            item_id = getattr(item, "id", None)
            if (item_type in _TOOL_ITEM_TYPES or _is_spawn_subagent_call(item)) and item_id not in progress.seen_item_ids:
                progress.seen_item_ids.add(item_id)
                if item_id is not None:
                    progress.open_item_ids.add(item_id)
                session.emit(
                    "tool_call",
                    tool_use_id=item_id,
                    tool=_tool_name_for_item(item),
                    input=shorten_tool_input(_tool_input_for_item(item)),
                )
            return

        if isinstance(notification, ItemCompletedNotification):
            item = notification.item.root if hasattr(notification.item, "root") else notification.item
            item_type = getattr(item, "type", None)
            item_id = getattr(item, "id", None)
            if item_type in _TOOL_ITEM_TYPES or _is_spawn_subagent_call(item):
                progress.open_item_ids.discard(item_id)
                content, is_error = _tool_result_for_item(item)
                # What Codex says of a refused call is about its own insides, or nothing.
                refused = session.approvals.denied.pop(item_id, None)
                if refused is not None and is_error:
                    content = refused
                session.emit(
                    "tool_result",
                    tool_use_id=item_id,
                    content=truncate_tool_result_content(content),
                    is_error=is_error,
                )
            elif item_type == "agentMessage":
                session.emit("assistant_message", text=getattr(item, "text", ""))
            return

        if isinstance(notification, ErrorNotification):
            if notification.will_retry:
                # Codex tries again by itself ("Reconnecting... 1/5") and the turn goes on. If it gives up, another
                # one follows that says so.
                logger.info("Codex session %s: %s", session.session_id, notification.error.message)
                return
            self._close_open_items(session, progress)
            # A hard usage or budget refusal is also a reading of the usage limits, and what an offer to go on with
            # Claude is made from. A full context window is not one. `root` can also be a richer model, which equals
            # neither.
            codex_error_info = notification.error.codex_error_info
            code: dict[str, str] = {}
            if codex_error_info is not None:
                from openai_codex.generated.v2_all import CodexErrorInfoValue

                if codex_error_info.root == CodexErrorInfoValue.unauthorized:
                    code = {"code": "signed_out"}
                if codex_error_info.root in (
                    CodexErrorInfoValue.usage_limit_exceeded,
                    CodexErrorInfoValue.session_budget_exceeded,
                ):
                    code = {"code": "limit"}
                    session.emit(
                        "rate_limit",
                        rate_limit_type=HARD_LIMIT,
                        status="rejected",
                        utilization=None,
                        resets_at=None,
                        overage_status=None,
                        overage_resets_at=None,
                        raw=None,
                    )
            progress.failed = True
            session.emit("error", message=_said(getattr(notification.error, "message", None), session.model), **code)
            return


@dataclass
class _TurnProgress:
    """What `_drive_turn` keeps while it reads one turn."""

    seen_item_ids: set[str] = field(default_factory=set)
    # Calls started and not reported as finished. If the turn ends first nothing else closes them, and they would go on
    # spinning on the phone.
    open_item_ids: set[str] = field(default_factory=set)
    # The phone has been told that this turn failed.
    failed: bool = False


class _HowToStart(NamedTuple):
    """What a session's Codex is started with, each time it is."""

    env: Optional[Mapping[str, str]] = None
    api_key: Optional[str] = None
    cwd: Optional[str] = None


class _Begun(NamedTuple):
    client: Any
    thread: Any
    model: Optional[str]
    # The one that was asked for and that Codex does not have.
    gone_model: Optional[str]
    sandbox: Optional[str]
    of_project: bool
    # Why this Codex cannot be relied on to ask, None when it can.
    cannot_ask: Optional[str]
    # A FromTheStart, None for a stand-in that says nothing.
    heard: Any
    unasked: bool
    left_out: Found


@dataclass(eq=False)
class _Message:
    """One of the person's, from its arrival until Codex says that it has read it. A turn that is stopped, or that ends in
    the same moment, leaves what it was given and had not read out of the conversation without a word."""

    input: Any
    number: int
    # The name it was given to Codex under.
    handed: Optional[str] = None
    # With this turn, which has nothing else to begin with.
    first: bool = False
    cancelled: bool = False
    # It was handed over a second time without the person sending more.
    again: bool = False


class _CodexSession:
    def __init__(self, session_id: str, *, client: Any, thread: Any):
        self.session_id = session_id
        self.client = client
        self.thread = thread
        self.sequencer = EventSequencer(session_id)
        self.events: asyncio.Queue[Event] = asyncio.Queue()
        self.cwd: Optional[str] = None
        self.model: Optional[str] = None
        # The conversation may have run on another model than its default.
        self.had_a_model = False
        # By the name the phone uses. None leaves it to the person's own Codex settings.
        self.sandbox: Optional[str] = None
        self.mode = CODEX_DECIDES
        # What Codex was last told about who answers its questions.
        self.settings_applied: Optional[dict[str, str]] = thread_settings(CODEX_DECIDES, None)
        # Why "Ask me" cannot be chosen, None when it can.
        self.cannot_ask: Optional[str] = None
        self.how = _HowToStart()
        self.approvals = Approvals(emit=self.emit, answer=_nobody_to_answer, call_shown=_shown_at_once)
        # What the last turn was started with. A running one keeps to it.
        self.began_with: Optional[Chosen] = None
        # The running turn of a stand-in is being stopped for the next message.
        self.goes_on = False
        # Under way while everything is ended and Codex started again.
        self.stop: Optional[asyncio.Task] = None
        # This Codex was given something to do, which can leave a command or a script going after its turn.
        self.used = False
        # The turn of the conversation that Codex last said it began, until it is over.
        self.begun: Optional[str] = None
        # Its turns that have ended.
        self.over: set[str] = set()
        # Commands that are under way, in a turn or after it, each with its thread.
        self.going: dict[str, str] = {}
        self.watch: Optional[asyncio.Task] = None
        # The MCP servers, as they were before anything else ran.
        self.standing: frozenset = frozenset()
        # What ran under Codex at the last look.
        self.below: list[Program] = []
        self.looks: Optional[asyncio.Task] = None
        # This Codex was started for a choice under which it may change the project's files without a question.
        self.unasked = False
        # Where an MCP server would look in the project first, and nothing lies yet.
        self.looked_for: frozenset[str] = frozenset()
        self.told_left_out: dict[str, list[str]] = {}
        # The MCP servers that are started away from the project, and those of them that did not start.
        self.moved: set[str] = set()
        self.told_not_started: set[str] = set()
        # Codex has no message of this conversation yet, and would not find it again.
        self.unwritten = False
        # How often in a row it began one by itself under other settings than were chosen.
        self.began_alone = 0
        # How often in a row its Codex was started again without a turn in between.
        self.starts = 0
        # A summary was asked for, which is a turn that Codex begins by itself.
        self.compacting = False
        self.quiet_turn: Optional[str] = None
        # The last message that a turn was begun with, or that was added to it, until that turn has ended by itself or the
        # person has cancelled it. A Codex that is ended before that owes an answer.
        self.answering: Optional[_Message] = None
        # What the person sent and Codex has not read yet, in order.
        self.unread: list[_Message] = []
        self.numbers = itertools.count(1)
        self.last_said: Optional[str] = None
        # The threads of its subagents, with the turn each is at.
        self.subagents: dict[str, Optional[str]] = {}
        # The phone shows the session at work and no turn is running. See `_rest_if_over`.
        self.rest_is_due = False
        # The last reading sent for each usage window.
        self.sent_rate_limits: dict[str, tuple] = {}
        self.current_turn: Optional[Any] = None
        self.progress = _TurnProgress()
        self.stream_task: Optional[asyncio.Task] = None
        self.notification_task: Optional[asyncio.Task] = None
        # From asking for a turn until its first notification. A Cancel that comes then is kept in
        # `interrupt_requested`.
        self.turn_starting = False
        self.interrupt_requested = False
        # Held while a message is handed over, so that a second one cannot start a turn beside the first.
        self.send_lock = asyncio.Lock()
        # The session is being ended, and its Codex process with it.
        self.closing = False
        self._ended = False
        self.end_taken = False  # see OwnSessions

    def turn_is_running(self) -> bool:
        return self.stream_task is not None and not self.stream_task.done()

    def chosen(self) -> Chosen:
        return self.mode, self.sandbox

    def at_work(self) -> bool:
        return self.turn_starting or self.turn_is_running() or bool(self.going) or self.subagents_work()

    def subagents_work(self) -> bool:
        return any(turn_id is not None for turn_id in self.subagents.values())

    def needs_another_codex(self) -> bool:
        if self._ended or self.closing:
            return False
        if hasattr(self.client, "pid") and self.unasked != changes_go_unasked(*self.chosen()):
            return True  # what is left out goes by that, and is said when Codex takes up the conversation
        return self.used and self.began_with != self.chosen()

    def look_below(self) -> None:
        pid = self.client.pid()
        if pid is not None:
            with contextlib.suppress(OSError, ValueError, subprocess.SubprocessError):
                self.below = under(pid)

    def runs_something(self) -> bool:
        """Whether Codex has a program under it that is no MCP server. True as well when that cannot be seen: the phone then
        goes on offering a Cancel."""
        pid = self.client.pid()
        try:
            return pid is not None and bool(standing(under(pid), pid) - self.standing)
        except (OSError, ValueError, subprocess.SubprocessError):
            return True

    def take(self, turn_input: Any) -> _Message:
        message = _Message(turn_input, next(self.numbers))
        self.unread.append(message)
        return message

    def hand(self, messages: Sequence[_Message]) -> dict[str, str]:
        """The name to give Codex these under, for a Codex that says by it when it has read them."""
        name = uuid4().hex
        for message in messages:
            message.handed, message.first = name, True
        return {"message_id": name} if hasattr(self.client, "tells_what_it_read") else {}

    def accepted(self, messages: Sequence[_Message]) -> None:
        if not hasattr(self.client, "tells_what_it_read"):
            self.unread = [one for one in self.unread if one not in messages]

    async def steer(self, message: _Message) -> None:
        named = self.hand([message])
        message.first = False
        await self.current_turn.steer(message.input, **named)
        if self.turn_is_running() or self.stop is not None:
            self.answering = None if message.cancelled else message
        self.accepted([message])

    def has_read(self, name: Optional[str]) -> None:
        self.unwritten = False
        if name is not None:
            self.unread = [one for one in self.unread if one.handed != name]

    def reads_its_first(self) -> bool:
        return any(one.first for one in self.unread) and self.turn_is_running()

    def emit(self, type_: str, **data: Any) -> Event:
        if type_ == "permission_request" and not self.at_work():
            self.rest_is_due = True
        self.last_said = type_
        event = self.sequencer.emit(type_, **data)
        self.events.put_nowait(event)
        return event

    def end(self, reason: str) -> None:
        if self._ended:
            return
        self._ended = True
        self.emit("session_ended", reason=reason)


def _turn_input(text: str, attachments: Sequence[Any]) -> list:
    """The caption, with a path note for files Codex should open itself, followed by one `LocalImageInput` per
    picture prepared for viewing. Codex's sandbox already lets it read the attachments folder."""
    from openai_codex import LocalImageInput, TextInput

    pictures = [f for f in attachments if f.role == "embed"]
    others = [f for f in attachments if f.role != "embed"]
    caption = text
    if others:
        note = format_attachment_note(others)
        caption = f"{text}\n\n{note}" if text else note
    items: list = [TextInput(text=caption)] if caption else []
    items.extend(LocalImageInput(path=str(f.path)) for f in pictures)
    return items
