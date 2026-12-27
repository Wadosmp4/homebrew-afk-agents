"""Codex's own program, driven through the `openai-codex` package, with its questions kept for a person to answer.

The package takes a function that answers a question, and calls it on the one thread that reads everything Codex says. One
that waits for a person would hold up every other message, the answer to a Cancel included. So a question is taken out of
the stream before the package sees it, and answered whenever the answer is there.

Without a function of ours the package says yes to every command and every change of a file. So it always has one, which
says no, for a question that reaches the package after all.

Imported only when a Codex session starts, as the package is optional.
"""
from __future__ import annotations

import logging
import os
import re
import threading
from collections.abc import Mapping
from typing import Any, Callable, Optional

from openai_codex import AsyncCodex, CodexConfig
from openai_codex._inputs import _normalize_run_input, _to_wire_input
from openai_codex._sandbox import _sandbox_policy
from openai_codex.api import AsyncTurnHandle
from openai_codex.client import CodexClient
from openai_codex.generated.v2_all import ExperimentalFeatureListResponse, HooksListResponse
from pydantic import BaseModel

from .codex_approvals import COMMAND, FILE_CHANGE, MCP, refusal

logger = logging.getLogger(__name__)

# Told to the listener besides the questions. The rest (every piece of a text as it is written) is only the package's.
_TOLD = frozenset(
    {
        "item/started", "item/completed", "serverRequest/resolved", "turn/started", "turn/completed",
        "mcpServer/startupStatus/updated",
    }
)
_ASKED = frozenset({COMMAND, FILE_CHANGE, MCP})

# (method, params, number). The number is None for something that only happened. Called on the reading thread; False when
# nobody takes it.
Listener = Callable[[str, Mapping[str, Any], Any], bool]


class FromTheStart:
    """Keeps what Codex says until the session is there to be told. A question that comes before that is refused."""

    def __init__(self) -> None:
        self._kept: list[tuple[str, Mapping[str, Any]]] = []
        self._listener: Optional[Listener] = None
        self._lock = threading.Lock()

    def __call__(self, method: str, params: Mapping[str, Any], number: Any) -> bool:
        with self._lock:
            if self._listener is not None:
                return self._listener(method, params, number)
            if number is None:
                self._kept.append((method, params))
            return False

    def hand_over(self, listener: Listener) -> None:
        with self._lock:
            for method, params in self._kept:
                listener(method, params, None)
            self._kept.clear()
            self._listener = listener


class _Nothing(BaseModel):
    pass


def _say_no(method: str, params: Any) -> dict[str, Any]:
    logger.error("a question of Codex's reached the package, and was refused: %s", method)
    return refusal(method) or {}


class _Client(CodexClient):
    def __init__(self, config: CodexConfig) -> None:
        super().__init__(config, approval_handler=_say_no)
        self.listener: Optional[Listener] = None
        # The conversation of the session, as against those of its subagents.
        self.main_thread: Optional[str] = None

    def _read_message(self) -> dict[str, Any]:
        while True:
            message = super()._read_message()
            method = message.get("method")
            if not isinstance(method, str):
                return message
            params = message.get("params")
            params = params if isinstance(params, dict) else {}
            if "id" not in message:
                if method == "turn/started" and params.get("threadId") == self.main_thread:
                    # The package drops the end of a turn that nobody reads yet, and then its reader waits for ever.
                    self.register_turn_notifications(params["turn"]["id"])
                if method in _TOLD:
                    self._tell(method, params, None)
                return message
            if method not in _ASKED or not self._tell(method, params, message["id"]):
                self._refuse(message["id"], method)

    def _tell(self, method: str, params: Mapping[str, Any], number: Any) -> bool:
        try:
            return self.listener is not None and self.listener(method, params, number)
        except Exception:
            # The event loop is gone, or something is wrong with us. Reading has to go on.
            logger.exception("nobody could take what Codex said: %s", method)
            return False

    def _refuse(self, number: Any, method: str) -> None:
        answer = refusal(method)
        if answer is not None:
            self.answer(number, answer)
        else:
            self._write_message({"id": number, "error": {"code": -32601, "message": "not supported by this client"}})

    def answer(self, number: Any, answer: dict[str, Any]) -> None:
        self._write_message({"id": number, "result": answer})


class Turn(AsyncTurnHandle):
    async def steer(self, input: Any, *, message_id: Optional[str] = None) -> None:
        asked = {
            "threadId": self.thread_id,
            "expectedTurnId": self.id,
            "input": _to_wire_input(_normalize_run_input(input)),
            **({"clientUserMessageId": message_id} if message_id is not None else {}),
        }
        await self._codex._client.request("turn/steer", asked, response_model=_Nothing)


class Thread:
    """The package's own with a name for each message. Codex says by that name when it has read one."""

    def __init__(self, codex: "Codex", thread_id: str) -> None:
        self._codex, self.id = codex, thread_id

    async def turn(self, input: Any, *, message_id: Optional[str] = None, model: Optional[str] = None, sandbox: Any = None) -> Turn:
        policy = _sandbox_policy(sandbox)
        params = {
            **({"model": model} if model is not None else {}),
            **({"sandboxPolicy": policy.model_dump(by_alias=True, exclude_none=True, mode="json")} if policy is not None else {}),
            **({"clientUserMessageId": message_id} if message_id is not None else {}),
        }
        started = await self._codex._client.turn_start(self.id, _to_wire_input(_normalize_run_input(input)), params=params)
        return Turn(self._codex, self.id, started.turn.id)

    async def compact(self) -> None:
        await self._codex._client.thread_compact(self.id)


class Codex(AsyncCodex):
    # See Thread. A stand-in without this is taken to have read what it was given.
    tells_what_it_read = True

    def __init__(self, config: CodexConfig) -> None:
        super().__init__(config)
        self._client._sync = _Client(config)

    async def ready(self) -> None:
        """Started, as the package does by itself only for the requests it has a method for."""
        await self._ensure_initialized()

    def version(self) -> Optional[str]:
        """Of the program that runs, in its own words."""
        said = re.search(r"/(\d+\.\d+\.\d+[^\s(]*)", self.metadata.userAgent or "")
        return said[1] if said else None

    def home(self) -> str:
        """The folder with its settings, plugins and conversations."""
        given = self._client._sync.config.env or {}
        return given.get("CODEX_HOME") or os.environ.get("CODEX_HOME") or os.path.expanduser("~/.codex")

    def pid(self) -> Optional[int]:
        """While it runs."""
        process = self._client._sync._proc
        return process.pid if process is not None and process.poll() is None else None

    async def switched_on(self) -> list[str]:
        """The parts of Codex that are on, whoever switched them on."""
        found, cursor = [], None
        while True:
            asked = {"cursor": cursor} if cursor else {}
            page = await self._client.request("experimentalFeature/list", asked, response_model=ExperimentalFeatureListResponse)
            found += [feature.name for feature in page.data if feature.enabled]
            cursor = page.next_cursor
            if not cursor:
                return found

    async def hooks(self, cwd: Optional[str]) -> list[dict[str, Any]]:
        asked = {"cwds": [cwd]} if cwd else {}
        said = await self._client.request("hooks/list", asked, response_model=HooksListResponse)
        return [hook.model_dump(by_alias=True, mode="json") for entry in said.data for hook in entry.hooks]

    async def thread_start(self, **how: Any) -> Thread:
        return self._main((await super().thread_start(**how)).id)

    async def thread_resume(self, thread_id: str, **how: Any) -> Thread:
        # From before it is taken up: Codex can begin a turn in it at once.
        self._main(thread_id)
        return self._main((await super().thread_resume(thread_id, **how)).id)

    async def thread_fork(self, thread_id: str, **how: Any) -> Thread:
        return self._main((await super().thread_fork(thread_id, **how)).id)

    def _main(self, thread_id: str) -> Thread:
        self._client._sync.main_thread = thread_id
        return Thread(self, thread_id)

    def turn(self, thread_id: str, turn_id: str) -> Turn:
        """One that Codex began by itself."""
        return Turn(self, thread_id, turn_id)

    def listen(self, listener: Listener) -> None:
        self._client._sync.listener = listener

    async def answer(self, number: Any, answer: dict[str, Any]) -> None:
        await self._client._call_sync(self._client._sync.answer, number, answer)

    async def set_approvals(self, thread_id: str, settings: Mapping[str, Any]) -> None:
        """For the turns of this thread from the next one on. The package's own `approval_mode` has no word for a person
        who answers."""
        await self._client.request("thread/settings/update", {"threadId": thread_id, **settings}, response_model=_Nothing)
