"""What Codex wants to do and may not do by itself, as questions for the phone.

Codex asks its client while a turn runs, and the turn waits for the answer for as long as it takes. A question becomes the
same `permission_request` event that Claude's makes, so the card, the alert, the rules and the other phones need nothing of
their own. Only a person's Allow or a rule they saved is ever answered with a yes: what cannot be shown, what nobody
listens to and what is still open when a turn or a session ends is not allowed.

The part that needs the `openai-codex` package is in codex_engine.py.
"""
from __future__ import annotations

import asyncio
import logging
import os
import re
from collections import Counter
from collections.abc import Awaitable, Mapping
from dataclasses import dataclass, field
from typing import Any, Callable, Optional
from uuid import uuid4

from .. import permission_rules
from ..shown_calls import beside, leads_to

logger = logging.getLogger(__name__)

# In the words Claude's permission mode has for the same two.
ASK_ME = "default"
CODEX_DECIDES = "auto"
MODES = frozenset({ASK_ME, CODEX_DECIDES})

FULL_ACCESS, WORKSPACE_WRITE, READ_ONLY = "full_access", "workspace_write", "read_only"


def thread_settings(mode: str, sandbox: Optional[str]) -> dict[str, str]:
    """How Codex is told who answers, and when it has to ask.

    With "on-request" it does alone what the sandbox lets it, and asks for the rest with a reason of its own. Full access
    leaves no rest, so there it has to ask before everything that does more than look ("untrusted"). That is no good for
    the other two: a command allowed there stays in the sandbox, and Codex may not ask to have it run outside."""
    if mode == ASK_ME:
        return {
            "approvalPolicy": "untrusted" if sandbox == FULL_ACCESS else "on-request",
            "approvalsReviewer": "user",
        }
    return {"approvalPolicy": "on-request", "approvalsReviewer": "auto_review"}


COMMAND = "item/commandExecution/requestApproval"
FILE_CHANGE = "item/fileChange/requestApproval"
MCP = "mcpServer/elicitation/request"

_YES = {COMMAND: {"decision": "accept"}, FILE_CHANGE: {"decision": "accept"}, MCP: {"action": "accept", "content": {}}}
_NO = {
    COMMAND: {"decision": "decline"},
    FILE_CHANGE: {"decision": "decline"},
    MCP: {"action": "decline"},
    # Never shown: tools that Codex keeps switched off. An empty answer grants nothing and says nothing.
    "item/permissions/requestApproval": {"permissions": {}},
    "item/tool/requestUserInput": {"answers": {}},
}


def refusal(method: str) -> Optional[dict[str, Any]]:
    """The answer that allows nothing, None for a question this version does not know."""
    return _NO.get(method)


# -- what the card shows ------------------------------------------------------------------------------------------------

APPLY_PATCH = "ApplyPatch"
_SHELLS = frozenset(f"{folder}/{name}" for folder in ("/bin", "/usr/bin") for name in ("sh", "bash", "zsh"))


def _words(line: str) -> Optional[list[str]]:
    """The words of a command line as a POSIX shell reads them, None when a quote is left open. `shlex` is no help: it
    leaves the backslash in `"\\$HOME"`, so the card would show another command than the one that runs."""
    words: list[str] = []
    word: Optional[str] = None
    at = 0
    while at < len(line):
        char = line[at]
        if char in " \t\n":
            if word is not None:
                words.append(word)
            word = None
            at += 1
        elif char == "'":
            end = line.find("'", at + 1)
            if end < 0:
                return None
            word = (word or "") + line[at + 1 : end]
            at = end + 1
        elif char == '"':
            word, at = word or "", at + 1
            while at < len(line) and line[at] != '"':
                if line[at] == "\\" and line[at + 1 : at + 2] in tuple('$`"\\\n'):
                    at += 1
                    word += "" if line[at] == "\n" else line[at]
                else:
                    word += line[at]
                at += 1
            if at == len(line):
                return None
            at += 1
        elif char == "\\" and at + 1 < len(line):
            word = (word or "") + line[at + 1]
            at += 2
        else:
            word = (word or "") + char
            at += 1
    if word is not None:
        words.append(word)
    return words


def plain_command(command: str) -> tuple[str, Optional[str]]:
    """(what is run, the shell to name beside it). Codex hands each command to a shell and reports that whole line,
    `/bin/zsh -lc 'npm test'`. The never-allow list and the rules go by what is run. The shell is named only when it is
    none of the usual ones: the program with that name could be anything."""
    words = _words(command)
    if not words or len(words) != 3 or words[1] not in ("-c", "-lc"):
        return command, None
    usual = words[0] in _SHELLS or words[0] == os.environ.get("SHELL")
    return words[2], None if usual else words[0]


@dataclass(frozen=True)
class Project:
    """The session's own folder: as it was given, and where that led when the session began."""

    path: Optional[str]
    real: Optional[str]


def _leads_to(path: str, project: Project, *, itself: bool = False) -> Optional[str]:
    return leads_to(path, project.path, itself=itself, real_cwd=project.real)


def _with_links(changes: list[dict[str, str]], project: Project) -> list[dict[str, str]]:
    shown = []
    for change in changes:
        one = {key: value for key, value in change.items() if key not in ("leads_to", "move_leads_to")}
        leads = _leads_to(one["path"], project, itself=one["kind"] == "delete")
        moved = _leads_to(one["move_to"], project) if "move_to" in one else None
        shown.append(
            {**one, **({"leads_to": leads} if leads else {}), **({"move_leads_to": moved} if moved else {})}
        )
    return shown


def file_changes(changes: Any) -> list[dict[str, str]]:
    """The files of one change with what happens to each, from what Codex sent or from the SDK's models of it."""
    shown = []
    for change in changes:
        if not isinstance(change, Mapping):
            change = change.model_dump(by_alias=True, mode="json")
        kind = change["kind"]
        one = {"path": change["path"], "kind": kind["type"], "diff": change.get("diff") or ""}
        if kind.get("move_path"):
            one["move_to"] = kind["move_path"]
        shown.append(one)
    return shown


def _described_command(params: Mapping[str, Any], project: Project) -> Optional[tuple[str, dict[str, Any]]]:
    shown: dict[str, Any] = {}
    command, network = params.get("command"), params.get("networkApprovalContext")
    if isinstance(command, str) and command:
        shown["command"], shell = plain_command(command)
        if shell is not None:
            shown["shell"] = shell
    elif not network:
        return None
    folder = params.get("cwd")
    shown["folder"] = folder or "(not said)"
    leads = _leads_to(folder, project) if folder else None
    if leads:
        shown["leads_to"] = leads
    if network:
        shown["network"] = f"{network.get('protocol')}://{network.get('host')}"
    if params.get("additionalPermissions"):
        shown["extra_permissions"] = params["additionalPermissions"]
    if params.get("reason"):
        shown["description"] = params["reason"]
    return "Bash", shown


def _described_change(
    params: Mapping[str, Any], item: Optional[Mapping[str, Any]], project: Project
) -> Optional[tuple[str, dict[str, Any]]]:
    changes = _with_links(file_changes(item["changes"]), project) if item is not None else []
    if not changes:
        return None
    shown: dict[str, Any] = {"changes": changes}
    if params.get("grantRoot"):
        shown["also_from_now_on"] = params["grantRoot"]
    if params.get("reason"):
        shown["description"] = params["reason"]
    return APPLY_PATCH, shown


# Codex's own sentence for a tool of an MCP server.
_MCP_SENTENCE = re.compile(r'Allow the (?P<server>.+) MCP server to run tool "(?P<tool>[^"]+)"\?')


def _described_mcp(params: Mapping[str, Any], item: Optional[Mapping[str, Any]]) -> Optional[tuple[str, dict[str, Any]]]:
    meta = params.get("_meta")
    if not isinstance(meta, Mapping) or meta.get("codex_approval_kind") != "mcp_tool_call":
        return None  # a form or a page a server wants filled in, which a card with Allow and Deny cannot do
    given = meta.get("tool_params")
    shown = dict(given) if isinstance(given, Mapping) else {}
    if item is None:
        # The sentence is then all there is to go by. It can also be a server's own, which is why it is shown as it came.
        # The values stand apart from it: one named like a field of ours would take its place.
        return f"mcp__{params['serverName']}__a tool", {
            "question": params.get("message"), **({"values": shown} if shown else {})
        }
    return f"mcp__{params['serverName']}__{item['tool']}", shown


MOVED_MEANWHILE = "A file or folder on this card leads somewhere else by now, so nothing was done. Ask Codex to try again."

TURN_WAS_OVER = "Codex's turn ended before this could be answered, so it was not run. Ask Codex to try again."

# A link that is changed back and forth all the time leads to the right place at some looks. So there are a few in a row.
_LOOKS, _BETWEEN_LOOKS_SECONDS = 6, 0.01


# -- what waits ---------------------------------------------------------------------------------------------------------


@dataclass
class _Waiting:
    # Codex's own number for the question, which the answer has to carry.
    number: Any
    method: str
    tool: str
    input: dict[str, Any]
    item_id: Optional[str]
    thread_id: Optional[str]
    turn_id: Optional[str]
    # Hands an answer to the Codex that asked. The session can have another one by then, which counts from 0 again.
    answer: Callable[[Any, dict[str, Any]], Awaitable[None]]
    # Where the files, or the folder of a command, led when it was asked.
    places: Any = None
    # They led somewhere else at a later look.
    moved: bool = False
    # The phone has been told.
    shown: bool = False
    # "Always allow" was offered with it.
    eligible: bool = False


@dataclass
class Approvals:
    """The questions of one session. Everything runs on the event loop."""

    emit: Callable[..., Any]
    # (number, answer): hands an answer to Codex. Raises when its process is gone.
    answer: Callable[[Any, dict[str, Any]], Awaitable[None]]
    # (thread, item): returns once the phone has the call the question is about, which comes on a stream of its own.
    call_shown: Callable[[Optional[str], str], Awaitable[None]]
    # Whether a rule may answer for a command now.
    rules_for_commands: Callable[[], bool] = lambda: True
    cwd: Optional[str] = None
    rules_path: Optional[str] = None
    # Whether a rule may answer for anything in this session. Asked from a thread.
    rules_answer: Callable[[], bool] = lambda: True
    waiting: dict[str, _Waiting] = field(default_factory=dict)
    # The calls the person did not allow, with their words, until each has ended.
    denied: dict[str, str] = field(default_factory=dict)
    _items: dict[str, tuple[Optional[str], Mapping[str, Any]]] = field(default_factory=dict)
    _times_asked: Counter = field(default_factory=Counter)
    _asking: set[asyncio.Task] = field(default_factory=set)
    _project: Project = field(init=False)

    def __post_init__(self) -> None:
        self._project = Project(self.cwd, os.path.realpath(self.cwd) if self.cwd else None)

    # -- what Codex says ------------------------------------------------------------------------------------------------

    def on_request(self, number: Any, method: str, params: Mapping[str, Any]) -> None:
        try:
            described, item_id = self._describe(method, params)
        except Exception:
            logger.exception("could not read a question of Codex's: %s", method)
            described = item_id = None
        if described is None:
            # Allowed unseen it could be anything.
            logger.warning("Codex asked something that cannot be shown, so it was refused: %s", method)
            self._in_background(self._refuse(self.answer, number, method))
            return
        # The call's own id, by which the phone knows the call. A second question about the same call needs another one:
        # to every phone the first is settled.
        request_id = item_id or f"codex-{uuid4().hex}"
        self._times_asked[request_id] += 1
        if self._times_asked[request_id] > 1:
            request_id = f"{request_id}-{self._times_asked[request_id]}"
        waiting = _Waiting(number, method, *described, item_id, params.get("threadId"), params.get("turnId"), self.answer)
        waiting.places = self._places(waiting)
        self.waiting[request_id] = waiting
        self._in_background(self._ask(request_id, waiting))

    def _describe(self, method: str, params: Mapping[str, Any]) -> tuple[Optional[tuple[str, dict[str, Any]]], Optional[str]]:
        item_id = params.get("itemId")
        if method == COMMAND:
            return _described_command(params, self._project), item_id
        if method == FILE_CHANGE:
            return _described_change(params, self._items.get(item_id, (None, None))[1], self._project), item_id
        if method == MCP:
            item_id = self._call_of(params)
            return _described_mcp(params, self._items[item_id][1] if item_id is not None else None), item_id
        return None, None

    def _call_of(self, params: Mapping[str, Any]) -> Optional[str]:
        """The call of an MCP tool a question is about, None unless it is certain. The question names no call, and of
        two calls at once the wrong one would be allowed."""
        said = _MCP_SENTENCE.fullmatch(params.get("message") or "")
        if said is None or said["server"] != params.get("serverName"):
            return None
        given = (params.get("_meta") or {}).get("tool_params")
        calls = [
            item_id
            for item_id, (turn_id, item) in self._items.items()
            if turn_id == params.get("turnId")
            and (item.get("server"), item.get("tool")) == (said["server"], said["tool"])
            and (item.get("arguments") or {}) == (given or {})
        ]
        free = [item_id for item_id in calls if all(waiting.item_id != item_id for waiting in self.waiting.values())]
        return free[0] if len(calls) == 1 and free else None

    def on_item_started(self, turn_id: Optional[str], item: Mapping[str, Any]) -> None:
        """The question about a file change does not repeat what changes, and one about an MCP tool not which tool."""
        if item.get("type") in ("fileChange", "mcpToolCall"):
            self._items[item["id"]] = (turn_id, item)

    def on_item_over(self, item_id: Any) -> None:
        self._items.pop(item_id, None)

    def refuse_too_late(self, number: Any, method: str, item_id: Optional[str]) -> None:
        if item_id is not None:
            self.denied[item_id] = TURN_WAS_OVER
        self._in_background(self._refuse(self.answer, number, method))

    def forget_calls(self) -> None:
        """Codex was ended, and its calls with it."""
        self._items.clear()
        self.denied.clear()

    def on_withdrawn(self, number: Any) -> None:
        """Codex no longer waits for this one, answered or not."""
        for request_id, waiting in list(self.waiting.items()):
            if waiting.number == number:
                self._drop(request_id, "No longer needed")

    def on_turn_over(self, turn_id: str) -> None:
        for request_id, waiting in list(self.waiting.items()):
            if waiting.turn_id == turn_id:
                self._drop(request_id, "No longer needed")
                if waiting.item_id is not None:
                    self.denied[waiting.item_id] = TURN_WAS_OVER
        self._items = {item_id: kept for item_id, kept in self._items.items() if kept[0] != turn_id}

    # -- asking and answering -------------------------------------------------------------------------------------------

    async def _ask(self, request_id: str, waiting: _Waiting) -> None:
        eligible = allowed_by_rule = False
        aside: dict[str, str] = {}
        try:
            if waiting.item_id is not None:
                await self.call_shown(waiting.thread_id, waiting.item_id)
            eligible, allowed_by_rule = await asyncio.to_thread(self._look_at_rules, waiting)
            aside = await asyncio.to_thread(beside, waiting.tool, waiting.input, self.cwd)
        except Exception:
            logger.exception("could not look for a rule; asking instead")
        if self.waiting.get(request_id) is not waiting:
            return  # over before anybody was told
        asked = {
            "request_id": request_id,
            "tool": waiting.tool,
            "input": self._as_shown(waiting),
            "rule_eligible": eligible,
            **aside,
        }
        if not self._leads_where_it_did(waiting):
            allowed_by_rule = False
        if allowed_by_rule:
            del self.waiting[request_id]
            self.emit("permission_request", **asked, auto_approved=True, judged_by="rule")
            try:
                await waiting.answer(waiting.number, _YES[waiting.method])
            except Exception as exc:
                logger.info("Codex was gone before a rule could answer it: %s", type(exc).__name__)
            return
        waiting.shown, waiting.eligible = True, eligible
        self.emit("permission_request", **asked)

    def _as_shown(self, waiting: _Waiting) -> dict[str, Any]:
        """Without the folder when it is the session's own, which the card and the notification name anyway. A rule is still
        made for that folder."""
        if waiting.tool != "Bash" or self._project.real is None or waiting.places != self._project.real:
            return waiting.input
        return {key: value for key, value in waiting.input.items() if key != "folder"}

    def _look_at_rules(self, waiting: _Waiting) -> tuple[bool, bool]:
        eligible = (
            (waiting.tool != "Bash" or self.rules_for_commands())
            and self.rules_answer()
            and permission_rules.is_rule_eligible(waiting.tool, waiting.input, self.cwd)
        )
        return eligible, bool(
            eligible
            and self.rules_path is not None
            and permission_rules.matches(waiting.tool, waiting.input, self.cwd, self.rules_path)
        )

    def pending(self, request_id: str) -> Optional[tuple[str, Any, Optional[str]]]:
        waiting = self.waiting.get(request_id)
        return (waiting.tool, waiting.input, self.cwd) if waiting is not None and waiting.shown else None

    def may_remember(self, request_id: str) -> bool:
        waiting = self.waiting.get(request_id)
        return waiting is not None and waiting.eligible

    def _places(self, waiting: _Waiting) -> Any:
        if waiting.tool == APPLY_PATCH:
            return _with_links(waiting.input["changes"], self._project)
        if waiting.tool == "Bash" and os.path.isabs(waiting.input["folder"]):
            return os.path.realpath(waiting.input["folder"])
        return None

    def _leads_where_it_did(self, waiting: _Waiting) -> bool:
        """A link can be put in place of a file or folder while the question waits, by a command that needs no permission."""
        waiting.moved = waiting.moved or self._places(waiting) != waiting.places
        return not waiting.moved

    async def _still_leads_there(self, waiting: _Waiting) -> bool:
        for _ in range(_LOOKS if waiting.places is not None else 0):
            if not self._leads_where_it_did(waiting):
                return False
            await asyncio.sleep(_BETWEEN_LOOKS_SECONDS)
        return self._leads_where_it_did(waiting)

    def pending_ids(self) -> list[str]:
        return [request_id for request_id, waiting in self.waiting.items() if waiting.shown]

    async def settle(
        self, request_id: str, decision: str, message: str = "", *, before_no: Optional[Callable[[], Awaitable[Any]]] = None
    ) -> None:
        """A person's answer. Whatever is not an "allow" is a no. `before_no` runs while Codex still waits for it."""
        waiting = self.waiting.pop(request_id, None)
        if waiting is None or not waiting.shown:
            raise KeyError(f"no pending permission request: {request_id}")
        if decision == "allow" and not await self._still_leads_there(waiting):
            decision, message = "deny", MOVED_MEANWHILE
        if decision != "allow":
            decision = "deny"
            if waiting.item_id is not None:
                self.denied[waiting.item_id] = message or "denied by user"
            if before_no is not None:
                await before_no()
        try:
            await waiting.answer(waiting.number, (_YES if decision == "allow" else _NO)[waiting.method])
        except Exception as exc:
            # Its process ended a moment ago, so it runs nothing, whatever the person said.
            logger.info("Codex was gone before the answer reached it: %s", type(exc).__name__)
            decision, message = "deny", "Codex stopped before this was answered"
        self.emit("permission_resolved", request_id=request_id, decision=decision, message=message)

    def take_back(self, why: str) -> list[tuple[Any, str]]:
        """Settles everything that waits as not allowed, and tells the phone. Codex is not told: it goes on waiting, and
        the caller stops the turn or the process. Returns what `refuse_all` needs for the ones that outlive that."""
        left = [(waiting.number, waiting.method) for waiting in self.waiting.values()]
        for request_id in list(self.waiting):
            self._drop(request_id, why)
        return left

    async def refuse_all(self, left: list[tuple[Any, str]]) -> None:
        for number, method in left:
            await self._refuse(self.answer, number, method)

    def _drop(self, request_id: str, why: str) -> None:
        waiting = self.waiting.pop(request_id)
        if waiting.shown:
            self.emit("permission_resolved", request_id=request_id, decision="deny", message=why)

    async def _refuse(self, answer: Callable[[Any, dict[str, Any]], Awaitable[None]], number: Any, method: str) -> None:
        try:
            await answer(number, _NO[method])
        except Exception as exc:
            logger.info("Codex was gone before it was refused: %s", type(exc).__name__)

    def _in_background(self, work: Any) -> None:
        task = asyncio.create_task(work)
        self._asking.add(task)
        task.add_done_callback(self._asking.discard)
