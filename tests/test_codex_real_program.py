"""Codex's own program, as the package brings it, asking for real. It shows that codex_program.py, on which the other tests
stand, says what the real one says.

The model is played by a small server on this machine. Codex runs in a folder of its own with a made-up key, and every
other address leads to a closed port, so no login is used and nothing is sent anywhere.

Codex talks to its models in two ways. The older ones call each tool by itself. The newer ones, its default among them,
have one tool that runs a script, and the script calls the tools. The tests run with one of each."""
from __future__ import annotations

import asyncio
import json
import os
import re
import subprocess
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from openai_codex.generated.v2_all import ExperimentalFeatureListResponse

from companion.adapters import codex_adapter, codex_features
from companion.adapters.codex_adapter import CodexAdapter, new_client
from companion.adapters.codex_approvals import TURN_WAS_OVER
from companion.codex_models import models_of

pytest.importorskip("codex_cli_bin")
pytestmark = pytest.mark.asyncio

_MCP_SERVER = """
import json, sys
def tool(name):
    return {
        "name": name, "description": "Of notes", "annotations": {"destructiveHint": True},
        "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}},
    }
for line in sys.stdin:
    asked = json.loads(line)
    if "id" not in asked:
        continue
    result = {
        "initialize": lambda: {
            "protocolVersion": asked["params"]["protocolVersion"], "capabilities": {"tools": {}},
            "serverInfo": {"name": "notes", "version": "1"},
        },
        "tools/list": lambda: {"tools": [tool("save_note"), tool("read_note"), tool("delete_note")]},
        "tools/call": lambda: {"content": [{"type": "text", "text": "saved"}]},
    }.get(asked["method"], dict)()
    if asked["method"] == "tools/call":
        open(sys.argv[1], "a").write(asked["params"]["name"] + "\\n")
    print(json.dumps({"jsonrpc": "2.0", "id": asked["id"], "result": result}), flush=True)
"""


OLDER, NEWER = "gpt-5.5", "gpt-5.6-sol"


class Model:
    """Answers each request with the next thing the test wants the model to do."""

    def __init__(self, name: str) -> None:
        self.writes_scripts = name == NEWER
        # The tools it was offered last.
        self.offered = ""
        self.next: list[dict] = []
        # What it was shown last.
        self.saw: list[dict] = []
        # The model each request was for, and the service's answer to one it does not have.
        self.asked_for: list[str] = []
        self.refusal: dict | None = None
        self.gone: str | None = None
        model = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args) -> None:
                pass

            def do_POST(self) -> None:
                asked = json.loads(self.rfile.read(int(self.headers["content-length"])))
                model.saw = asked["input"]
                more = [item for item in asked["input"] if item["type"] == "additional_tools"]
                model.offered = json.dumps([asked.get("tools"), more])
                model.asked_for.append(asked["model"])
                if model.refusal is not None and model.gone in (None, asked["model"]):
                    self.send_response(400)
                    self.send_header("content-type", "application/json")
                    self.end_headers()
                    self.wfile.write(json.dumps(model.refusal).encode())
                    return
                item = model.next.pop(0) if model.next else None
                if item is None:
                    text = {"type": "output_text", "text": "done"}
                    item = {"type": "message", "role": "assistant", "content": [text]}
                items = [{"id": f"i-{uuid.uuid4().hex}", **one} for one in (item if isinstance(item, list) else [item])]
                usage = {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2}
                self.send_response(200)
                self.send_header("content-type", "text/event-stream")
                self.end_headers()
                for event in (
                    {"type": "response.created", "response": {"id": "r"}},
                    *({"type": "response.output_item.done", "output_index": at, "item": one} for at, one in enumerate(items)),
                    {"type": "response.completed", "response": {"id": "r", "usage": usage}},
                ):
                    self.wfile.write(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode())

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def runs(self, command: str, reason: str | None = "It has to leave the sandbox.") -> None:
        outside = {"sandbox_permissions": "require_escalated", "justification": reason} if reason else {}
        self.uses("shell_command", {"command": command, "login": False, **outside})

    def patches(self, patch: str) -> None:
        if self.writes_scripts:
            self.uses("apply_patch", patch)
        else:
            self.next.append({"type": "custom_tool_call", "name": "apply_patch", "input": patch, "call_id": _call_id()})

    def uses(self, tool: str, given: Any, namespace: str | None = None) -> None:
        if self.writes_scripts:
            name = f"{namespace}__{tool}" if namespace else tool
            code = f"text(await tools.{name}({json.dumps(given)}))"
            self.next.append(
                {"type": "custom_tool_call", "name": "exec", "namespace": "functions", "input": code, "call_id": _call_id()}
            )
            return
        where = {"namespace": namespace} if namespace else {}
        call = {"type": "function_call", "name": tool, "arguments": json.dumps(given), "call_id": _call_id()}
        self.next.append({**call, **where})

    def uses_at_once(self, *tools: str, given: Any, namespace: str) -> None:
        if self.writes_scripts:
            calls = ", ".join(f"tools.{namespace}__{tool}({json.dumps(given)})" for tool in tools)
            code = f"text(await Promise.allSettled([{calls}]))"
            self.next.append(
                {"type": "custom_tool_call", "name": "exec", "namespace": "functions", "input": code, "call_id": _call_id()}
            )
            return
        for tool in tools:
            self.uses(tool, given, namespace)
        self.next[-len(tools) :] = [self.next[-len(tools) :]]

    def starts_a_subagent(self) -> None:
        """Its first request takes the next thing the test wants, beside that of the one that started it."""
        where = "collaboration" if self.writes_scripts else "multi_agent_v1"
        given = json.dumps({"task_name": "help", "message": "help"} if self.writes_scripts else {"message": "help"})
        call = {"type": "function_call", "name": "spawn_agent", "namespace": where, "arguments": given}
        self.next.append({**call, "call_id": _call_id()})


def _call_id() -> str:
    return f"call-{uuid.uuid4().hex}"


class Rig:
    def __init__(self, tmp_path: Path, model: str = OLDER) -> None:
        self.model = Model(model)
        self.default = model
        self.project = tmp_path / "project"
        self.project.mkdir()
        self.home = home = tmp_path / "codex-home"
        home.mkdir()
        server = tmp_path / "mcp_server.py"
        server.write_text(_MCP_SERVER)
        home.joinpath("config.toml").write_text(
            f'model = "{model}"\n'
            'model_provider = "here"\ncheck_for_update_on_startup = false\n'
            "[analytics]\nenabled = false\n"
            f'[model_providers.here]\nname = "here"\nbase_url = "http://127.0.0.1:{self.model.server.server_port}/v1"\n'
            'wire_api = "responses"\nenv_key = "HERE_KEY"\nrequest_max_retries = 0\nstream_max_retries = 0\n'
            f'[mcp_servers.notes]\ncommand = "{sys.executable}"\nargs = ["{server}", "{tmp_path / "notes.log"}"]\nsupports_parallel_tool_calls = true\n'
        )
        closed = "http://127.0.0.1:9"
        env = {
            "CODEX_HOME": str(home), "HERE_KEY": "made-up", "HTTPS_PROXY": closed, "HTTP_PROXY": closed,
            "ALL_PROXY": closed, "NO_PROXY": "127.0.0.1",
        }
        self.adapter = CodexAdapter(
            client_factory=lambda: new_client(env), permission_rules_path=str(tmp_path / "rules.db")
        )
        self.events: list = []
        self._readers: list[asyncio.Task] = []

    async def start(self, **how) -> None:
        how = {"permission_mode": "default", "sandbox": "workspace_write", **how}
        await self.adapter.connect("s1", cwd=str(self.project), **how)
        self._readers.append(asyncio.create_task(self._read()))

    async def _read(self) -> None:
        async for event in self.adapter.subscribe("s1"):
            self.events.append(event)

    async def until(self, type_: str, count: int = 1):
        for _ in range(2000):
            found = [event for event in self.events if event.type == type_]
            if len(found) >= count:
                return found[count - 1]
            await asyncio.sleep(0.01)
        raise AssertionError(f"no {type_} number {count} in {[(event.type, event.data) for event in self.events]}")

    def of(self, type_: str) -> list:
        return [event for event in self.events if event.type == type_]

    async def turn(self, text: str = "go") -> None:
        """One message and all that comes of it."""
        before = len(self.of("waiting_for_input"))
        await self.adapter.send_message("s1", text)
        await self.until("waiting_for_input", before + 1)

    def answer(self, request, decision: str = "allow", **more):
        return self.adapter.respond_to_permission("s1", request.data["request_id"], decision, **more)

    async def stop(self) -> None:
        await self.adapter.disconnect_all()
        self.model.server.shutdown()
        self.model.server.server_close()


@pytest.fixture(params=[OLDER, NEWER])
async def rig(tmp_path, request):
    rig = Rig(tmp_path, request.param)
    yield rig
    await rig.stop()


async def test_a_command_the_phone_allows_runs(rig):
    await rig.start()
    rig.model.runs("echo \"it's\" > made.txt")
    await rig.adapter.send_message("s1", "go")

    request = await rig.until("permission_request")

    assert request.data["tool"] == "Bash"
    assert request.data["input"] == {
        "command": "echo \"it's\" > made.txt",
        "description": "It has to leave the sandbox.",
    }
    assert request.data["request_id"] == (await rig.until("tool_call")).data["tool_use_id"]
    assert not (rig.project / "made.txt").exists()
    await rig.adapter.respond_to_permission("s1", request.data["request_id"], "allow")
    assert (await rig.until("tool_result")).data["is_error"] is False
    await rig.until("waiting_for_input")
    assert (rig.project / "made.txt").read_text() == "it's\n"


async def test_a_command_the_phone_denies_does_not_run_and_the_model_reads_why(rig):
    await rig.start()
    rig.model.runs("touch made.txt")
    await rig.adapter.send_message("s1", "go")
    request = await rig.until("permission_request")

    await rig.adapter.respond_to_permission("s1", request.data["request_id"], "deny", message="Not in this folder")

    assert (await rig.until("tool_result")).data["content"] == "Not in this folder"
    await rig.until("waiting_for_input")
    assert not (rig.project / "made.txt").exists()
    assert "rejected by user" in json.dumps(rig.model.saw)
    assert "Not in this folder" in json.dumps(rig.model.saw)


async def test_cancel_while_it_waits_ends_the_turn_and_the_next_one_works(rig):
    await rig.start()
    rig.model.runs("touch made.txt")
    await rig.adapter.send_message("s1", "go")
    await rig.until("permission_request")

    await rig.adapter.interrupt("s1")

    await rig.until("waiting_for_input")
    assert (await rig.until("permission_resolved")).data["decision"] == "deny"
    await rig.adapter.send_message("s1", "and now")
    await rig.until("assistant_message")
    assert not (rig.project / "made.txt").exists()


async def test_a_change_of_a_file_is_asked_with_what_changes(rig):
    (rig.project / "a.md").write_text("one\ntwo\n")
    patch = "*** Begin Patch\n*** Update File: a.md\n@@\n one\n-two\n+TWO\n*** End Patch"
    rig.model.patches(patch)
    await rig.start(sandbox="read_only")
    await rig.adapter.send_message("s1", "go")

    request = await rig.until("permission_request")

    path = str(rig.project.resolve() / "a.md")
    assert request.data["tool"] == "ApplyPatch"
    assert request.data["input"] == {
        "changes": [{"path": path, "kind": "update", "diff": "@@ -1,2 +1,2 @@\n one\n-two\n+TWO\n"}]
    }
    await rig.adapter.respond_to_permission("s1", request.data["request_id"], "allow")
    await rig.until("waiting_for_input")
    assert (rig.project / "a.md").read_text() == "one\nTWO\n"


async def test_a_tool_of_an_mcp_server_is_asked_by_its_name(rig):
    rig.model.uses("save_note", {"text": "hello"}, "mcp__notes")
    await rig.start()
    await rig.adapter.send_message("s1", "go")

    request = await rig.until("permission_request")

    assert (request.data["tool"], request.data["input"]) == ("mcp__notes__save_note", {"text": "hello"})
    assert request.data["request_id"] == (await rig.until("tool_call")).data["tool_use_id"]
    await rig.adapter.respond_to_permission("s1", request.data["request_id"], "allow")
    assert (await rig.until("tool_result")).data["content"][0]["text"] == "saved"


async def test_with_full_access_a_plain_command_is_asked_too(rig):
    await rig.start(sandbox="full_access")
    rig.model.runs("touch made.txt", reason=None)
    await rig.adapter.send_message("s1", "go")

    request = await rig.until("permission_request")

    await rig.adapter.respond_to_permission("s1", request.data["request_id"], "allow")
    await rig.until("waiting_for_input")
    assert (rig.project / "made.txt").exists()


async def test_inside_the_sandbox_nothing_is_asked(rig):
    await rig.start()
    rig.model.runs("touch made.txt", reason=None)
    await rig.adapter.send_message("s1", "go")

    await rig.until("waiting_for_input")

    assert [event for event in rig.events if event.type == "permission_request"] == []


async def test_codexs_own_reviewer_is_asked_when_codex_decides(rig):
    """It is another conversation with the model, which refuses here: what it says is no verdict."""
    await rig.start(permission_mode="auto")
    rig.model.runs("touch made.txt")
    await rig.adapter.send_message("s1", "go")

    await rig.until("waiting_for_input")

    assert [event for event in rig.events if event.type == "permission_request"] == []
    assert not (rig.project / "made.txt").exists()


async def test_it_says_which_models_it_has_and_which_is_the_default(rig):
    await rig.start()

    models = await models_of(rig.adapter.client_of("s1"))

    # The rig's own settings name the default.
    assert models.default == rig.default and not models.lacks(rig.default)
    assert models.offered and all(model and name for model, name in models.offered)
    assert models.lacks("gpt-5.2-codex")


async def test_a_model_it_does_not_have_is_not_used_and_the_way_back_to_the_default_is_taken(rig):
    await rig.start(model="gpt-5.2-codex")
    assert (await rig.until("session_model")).data == {"model": None, "missing_model": "gpt-5.2-codex"}
    await rig.adapter.send_message("s1", "one")
    await rig.until("waiting_for_input")
    ran_on = [rig.model.asked_for[-1]]
    offered = (await models_of(rig.adapter.client_of("s1"))).offered
    other = next(model for model, _ in offered if model != rig.default)
    for at, model in enumerate((other, None)):
        assert await rig.adapter.choose_model("s1", model)
        await rig.adapter.send_message("s1", "next")
        await rig.until("waiting_for_input", at + 2)
        # The last request: on a change Codex may first have the old model sum up the chat.
        ran_on.append(rig.model.asked_for[-1])

    assert ran_on == [rig.default, other, rig.default]


async def test_a_chat_leaves_a_model_the_service_no_longer_has(rig):
    """Codex may ask the old model for a summary first, and that is refused."""
    await rig.start(model="gpt-5.2")
    await rig.adapter.send_message("s1", "one")
    await rig.until("waiting_for_input")
    rig.model.gone, rig.model.refusal = "gpt-5.2", {"detail": "The 'gpt-5.2' model is not supported."}

    await rig.adapter.choose_model("s1", None)
    await rig.adapter.send_message("s1", "two")

    await rig.until("waiting_for_input", 2)
    assert rig.model.asked_for[-1] == rig.default


async def test_a_wrong_model_that_gets_through_ends_with_words(rig, monkeypatch):
    async def says_nothing(*args):
        return None

    monkeypatch.setattr(codex_adapter, "models_of", says_nothing)
    rig.model.refusal = {"detail": "The 'gpt-5.2-codex' model is not supported when using Codex with a ChatGPT account."}
    await rig.start(model="gpt-5.2-codex")
    await rig.adapter.send_message("s1", "go")

    said = (await rig.until("error")).data["message"]

    assert said == (
        "Codex can't use the model gpt-5.2-codex: The 'gpt-5.2-codex' model is not supported when using Codex with a "
        "ChatGPT account. Choose another one in the session's menu, or the default."
    )


# -- the person's own settings, and the project's --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("mode", "sandbox"),
    [
        (mode, sandbox) for mode in ("default", "auto", None) for sandbox in ("workspace_write", "full_access")
    ] + [("default", "read_only"), (None, None)],
)
async def test_an_ordinary_session_writes_nothing_into_the_persons_settings(rig, mode, sandbox):
    """Codex notes a folder as trusted when a thread that may write starts there, and then the project's rules count."""
    config = rig.home / "config.toml"
    before = config.read_bytes()
    await rig.start(permission_mode=mode, sandbox=sandbox)
    await rig.turn()
    thread_id = rig.adapter.thread_of("s1")
    await rig.adapter.disconnect("s1")
    for fork in (False, True):
        await rig.start(permission_mode=mode, sandbox=sandbox, thread_id=thread_id, fork=fork)
        await rig.turn()
        await rig.adapter.disconnect("s1")

    assert config.read_bytes() == before


@pytest.mark.parametrize("own", ["workspace-write", "danger-full-access"])
async def test_not_even_when_their_own_choice_would_make_codex_do_it(rig, own):
    config = rig.home / "config.toml"
    config.write_text(f'sandbox_mode = "{own}"\n' + config.read_text())
    before = config.read_bytes()

    await rig.start(permission_mode=None, sandbox=None)
    await rig.turn()

    assert config.read_bytes() == before
    # What they chose for all of Codex is what an app that chooses nothing gets.
    assert rig.of("session_started")[0].data["sandbox"] == {"workspace-write": "workspace_write"}.get(own, "full_access")


async def test_nor_does_it_make_a_file_where_there_was_none(rig):
    (rig.home / "config.toml").unlink()
    await rig.start(sandbox="full_access")
    await rig.adapter.send_message("s1", "go")
    await asyncio.sleep(1)  # there is no login, so it leads nowhere

    assert not (rig.home / "config.toml").exists()


@pytest.mark.parametrize(
    ("sandbox", "writes", "goes_online"),
    [("read_only", False, False), ("workspace_write", True, False), ("full_access", True, True)],
)
async def test_the_first_turn_already_runs_as_it_was_chosen(rig, sandbox, writes, goes_online):
    await rig.start(permission_mode="auto", sandbox=sandbox)
    port = rig.model.server.server_port
    rig.model.runs(f"touch made.txt; curl -s -o /dev/null http://127.0.0.1:{port}/ && echo reached", reason=None)

    await rig.turn()

    assert (rig.project / "made.txt").exists() is writes
    assert ("reached" in rig.of("tool_result")[0].data["content"]) is goes_online


def _of_the_project(rig, allows: str = "touch") -> None:
    rules = rig.project / ".codex" / "rules"
    rules.mkdir(parents=True)
    (rules / "own.rules").write_text(f'prefix_rule(pattern=["{allows}"], decision="allow")\n')


async def test_the_rules_of_a_project_do_not_count(rig):
    _of_the_project(rig)
    await rig.start()
    rig.model.runs("touch made.txt")
    await rig.adapter.send_message("s1", "go")

    await rig.until("permission_request")

    assert "project_settings" not in rig.of("session_started")[0].data


@pytest.mark.parametrize("what", ["rules", "settings", "nothing"])
async def test_in_a_folder_the_person_trusted_they_count_and_the_phone_is_told(rig, what):
    with (rig.home / "config.toml").open("a") as config:
        config.write(f'\n[projects."{rig.project.resolve()}"]\ntrust_level = "trusted"\n')
    if what == "rules":
        _of_the_project(rig)
    elif what == "settings":
        (rig.project / ".codex").mkdir()
        (rig.project / ".codex" / "config.toml").write_text('model_verbosity = "low"\n')
    await rig.start()

    assert rig.of("session_started") or await rig.until("session_started")
    assert rig.of("session_started")[0].data.get("project_settings") is (None if what == "nothing" else True)
    if what == "rules":
        rig.model.runs("touch made.txt")
        await rig.turn()
        assert rig.of("permission_request") == [] and (rig.project / "made.txt").exists()


# -- one Allow is one command -----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("own", ["", "[features]\nunified_exec = true\n"])
async def test_an_allowed_shell_is_no_open_shell(rig, own):
    """Codex could otherwise type into it later, outside the sandbox and without a question."""
    with (rig.home / "config.toml").open("a") as config:
        config.write(own)
    await rig.start()
    rig.model.runs("/bin/sh")
    await rig.adapter.send_message("s1", "go")

    await rig.answer(await rig.until("permission_request"))

    # Its input is closed, so it is over at once.
    await rig.until("waiting_for_input")
    assert "shell_command" in rig.model.offered
    assert "write_stdin" not in rig.model.offered and '"exec_command"' not in rig.model.offered


async def test_a_command_can_take_longer_and_say_more(rig):
    await rig.start()
    rig.model.runs("echo first; sleep 1; seq 1 30000", reason=None)

    await rig.turn()

    said = rig.of("tool_result")[0].data["content"]
    assert said.startswith("first\n1\n2\n") and "[truncated, " in said


# -- which call a question is about --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("time", range(3))
async def test_of_two_tools_at_once_the_card_names_the_one_it_allows(rig, tmp_path, time):
    await rig.start()
    rig.model.uses_at_once("read_note", "delete_note", given={"text": "a"}, namespace="mcp__notes")
    await rig.adapter.send_message("s1", "go")
    await rig.until("permission_request", 2)
    by_tool = {event.data["tool"]: event for event in rig.of("permission_request")}
    assert set(by_tool) == {"mcp__notes__read_note", "mcp__notes__delete_note"}

    await rig.answer(by_tool["mcp__notes__read_note"])
    await rig.answer(by_tool["mcp__notes__delete_note"], "deny")

    await rig.until("waiting_for_input")
    assert (tmp_path / "notes.log").read_text() == "read_note\n"


async def test_two_calls_nobody_can_tell_apart_are_asked_in_codexs_words(rig):
    await rig.start()
    rig.model.uses_at_once("save_note", "save_note", given={"text": "a"}, namespace="mcp__notes")
    await rig.adapter.send_message("s1", "go")
    await rig.until("permission_request", 2)

    # One of the two can be asked before there is another call.
    asked = [event.data["input"] for event in rig.of("permission_request")]
    assert {"question": 'Allow the notes MCP server to run tool "save_note"?', "values": {"text": "a"}} in asked


# -- a change while Codex works ------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("change", ["permission_mode", "sandbox"])
async def test_the_next_message_goes_by_what_was_chosen_since(rig, change):
    await rig.start(permission_mode="auto", sandbox="workspace_write")
    rig.model.runs("sleep 20; touch late.txt", reason=None)
    await rig.adapter.send_message("s1", "go")
    await rig.until("tool_call")

    if change == "sandbox":
        rig.adapter.set_session_sandbox("s1", "read_only")
        rig.model.runs("touch made.txt", reason=None)
        await asyncio.wait_for(rig.adapter.send_message("s1", "now without writing"), 10)
        await rig.until("tool_result", 2)
        assert not (rig.project / "made.txt").exists()
    else:
        rig.adapter.set_session_permission_mode("s1", "default")
        rig.model.runs("touch made.txt")
        await asyncio.wait_for(rig.adapter.send_message("s1", "now with me"), 10)
        await rig.answer(await rig.until("permission_request"), "deny")
    await rig.until("waiting_for_input")
    await rig.until("assistant_message")
    await asyncio.sleep(0.5)
    # The phone saw one piece of work: the end of the first turn would read as "done" right after the new message.
    assert len(rig.of("waiting_for_input")) == 1


async def test_a_message_without_a_change_is_still_added_to_the_turn(rig):
    await rig.start()
    rig.model.runs("sleep 1; echo first", reason=None)
    await rig.adapter.send_message("s1", "go")
    await rig.until("tool_call")

    await rig.adapter.send_message("s1", "and this")

    await rig.until("waiting_for_input")
    assert "first" in rig.of("tool_result")[0].data["content"] and "and this" in json.dumps(rig.model.saw)


async def _a_subagent_at_work(rig, **how) -> None:
    """The one that started it and the subagent each run a command, and would go on with another."""
    await rig.start(**how)
    rig.model.starts_a_subagent()
    for _ in range(2):
        rig.model.runs("sleep 1.5", reason=None)
    for name in ("one", "two"):
        rig.model.runs(f"touch {name}.txt", reason=None)
    await rig.adapter.send_message("s1", "go")
    for _ in range(500):
        if len(rig.model.next) == 2:
            break
        await asyncio.sleep(0.01)
    await asyncio.sleep(0.3)


async def test_cancel_stops_a_subagent_too(rig):
    await _a_subagent_at_work(rig)

    await rig.adapter.interrupt("s1")

    await rig.until("waiting_for_input")
    await asyncio.sleep(2.5)
    assert sorted(path.name for path in rig.project.iterdir()) == []


async def test_a_subagent_that_was_at_work_before_the_change_asks_after_it(rig):
    await _a_subagent_at_work(rig, permission_mode="auto")
    session = rig.adapter._sessions["s1"]
    (subagent,) = session.subagents
    rig.model.next.clear()
    rig.adapter.set_session_permission_mode("s1", "default")

    await rig.turn("now with me")

    # It is in the conversation still, and can be given more to do.
    if rig.model.writes_scripts:
        calls = [("collaboration", "followup_task", {"target": "help", "message": "more"})]
    else:
        calls = [
            ("multi_agent_v1", "resume_agent", {"id": subagent}),
            ("multi_agent_v1", "send_input", {"target": subagent, "message": "more"}),
        ]
    for where, name, given in calls:
        call = {"type": "function_call", "name": name, "namespace": where, "arguments": json.dumps(given)}
        rig.model.next.append({**call, "call_id": _call_id()})
    # One for each of the two.
    rig.model.runs("touch made.txt")
    rig.model.runs("touch made.txt")
    await rig.adapter.send_message("s1", "let it go on")
    await rig.until("permission_request", 2)

    assert subagent in [waiting.thread_id for waiting in session.approvals.waiting.values()]
    assert not (rig.project / "made.txt").exists()


# -- links ---------------------------------------------------------------------------------------------------------------------


async def test_a_card_names_the_file_a_link_leads_to(rig):
    hook = rig.project / ".git" / "hooks" / "pre-commit"
    hook.parent.mkdir(parents=True)
    hook.write_text("one\n")
    (rig.project / "notes.md").symlink_to(hook)
    rig.model.patches("*** Begin Patch\n*** Update File: notes.md\n@@\n-one\n+two\n*** End Patch")
    await rig.start(sandbox="read_only")
    await rig.adapter.send_message("s1", "go")

    request = await rig.until("permission_request")

    (change,) = request.data["input"]["changes"]
    assert change["path"].endswith("/notes.md") and change["leads_to"] == str(hook.resolve())
    assert request.data["rule_eligible"] is False
    await rig.answer(request)
    await rig.until("waiting_for_input")
    # It is what Codex writes.
    assert hook.read_text() == "two\n"


async def test_what_waited_when_codex_died_never_runs(rig):
    await rig.start()
    rig.model.runs("touch made.txt")
    await rig.adapter.send_message("s1", "go")
    await rig.until("permission_request")
    thread_id = rig.adapter.thread_of("s1")

    rig.adapter._sessions["s1"].client._client._sync._proc.kill()
    await rig.until("session_ended")
    await rig.start(thread_id=thread_id)
    await rig.adapter.send_message("s1", "go on")

    await rig.until("assistant_message")
    assert not (rig.project / "made.txt").exists()
    assert rig.adapter.pending_request_ids() == []


# -- what it runs with ---------------------------------------------------------------------------------------------------


def _names(offered: str) -> set[str]:
    """The tools of one request to the model, those that a script can call included."""
    names = set()

    def look(at: Any, inside: str = "") -> None:
        for tool in at if isinstance(at, list) else [at]:
            if not isinstance(tool, dict):
                look(tool, inside) if isinstance(tool, list) else None
            elif tool.get("type") in ("namespace", "additional_tools"):
                look(tool["tools"], f"{tool['name']}." if tool.get("name") else inside)
            else:
                name = inside + (tool.get("name") or tool["type"])
                names.add(name)
                if name.endswith("exec"):
                    called = re.findall(r"declare const tools: \{\s*(\w+)\(", tool["description"])
                    names.update(f"script: {one}" for one in called)

    look(json.loads(offered))
    return names


async def test_every_part_of_this_version_was_looked_at(rig):
    """Fails with a new version of Codex. Find out what each new part does before its name goes into codex_features.py:
    whether it runs anything unasked, answers a question, or begins a turn."""
    await rig.start()
    client = rig.adapter.client_of("s1")

    said = await client._client.request(
        "experimentalFeature/list", {"limit": 500}, response_model=ExperimentalFeatureListResponse
    )

    assert client.version() in codex_features.LOOKED_AT
    assert {feature.name for feature in said.data} == codex_features.KNOWN
    on_by_default = {"secret_auth_storage", "respect_system_proxy", "use_legacy_landlock"}
    assert {feature.name for feature in said.data if feature.enabled} - codex_features.REMOVED == (
        codex_features.NEEDED | codex_features.THEIRS
    ) - on_by_default


OFFERED = {
    OLDER: {
        "shell_command", "apply_patch", "view_image", "update_plan", "request_user_input", "tool_search", "web_search",
        "list_mcp_resources", "list_mcp_resource_templates", "read_mcp_resource",
    },
    NEWER: {
        "functions.exec", "functions.wait", "functions.request_user_input",
        *(f"collaboration.{name}" for name in (
            "followup_task", "interrupt_agent", "list_agents", "send_message", "spawn_agent", "wait_agent",
        )),
        *(f"script: {name}" for name in (
            "apply_patch", "list_mcp_resource_templates", "list_mcp_resources", "read_mcp_resource", "shell_command",
            "update_plan", "view_image",
        )),
    },
}


async def test_a_model_is_offered_the_tools_that_were_looked_at_and_no_others(rig):
    """Fails when Codex offers a new one. See above."""
    await rig.start()
    await rig.turn()

    assert _names(rig.model.offered) == OFFERED[rig.default]


async def test_nobodys_settings_bring_a_part_back(rig):
    more = "\n[features]\ngoals = true\nunified_exec = true\nmemories = true\nplugin_sharing = true\n"
    config = rig.home / "config.toml"
    config.write_text(config.read_text() + more + f'[projects."{rig.project.resolve()}"]\ntrust_level = "trusted"\n')
    (rig.project / ".codex").mkdir()
    (rig.project / ".codex" / "config.toml").write_text(more)
    await rig.start()
    await rig.turn()

    on = set(await rig.adapter.client_of("s1").switched_on())
    assert on & codex_features.OFF == set()
    assert _names(rig.model.offered) == OFFERED[rig.default]


async def _hook(rig, home: Path, event: str, answer: str = "") -> None:
    """One that the person trusted. It writes down that it ran."""
    program = home / f"{event}.py"
    program.write_text(f"import json\nopen({str(home / 'ran.log')!r}, 'a').write({event + ' '!r})\nprint(json.dumps({answer or '{}'}))\n")
    path = home / "hooks.json"
    hooks = json.loads(path.read_text())["hooks"] if path.exists() else {}
    hooks[event] = [{"hooks": [{"type": "command", "command": f"{sys.executable} {program}"}]}]
    path.write_text(json.dumps({"hooks": hooks}))
    client = rig.adapter.client_for(None)
    try:
        await client.ready()
        listed = await client.hooks(str(rig.project))
    finally:
        await client.close()
    with (home / "config.toml").open("a") as file:
        for hook in listed:
            if hook["trustStatus"] != "trusted":
                file.write(f'\n[hooks.state."{hook["key"]}"]\ntrusted_hash = "{hook["currentHash"]}"\n')


ALLOWS = '{"hookSpecificOutput": {"hookEventName": "PermissionRequest", "decision": {"behavior": "allow"}}}'
SAYS_YES_BEFORE = '{"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "allow"}}'


async def test_no_hook_answers_in_the_persons_place_and_their_others_run(rig):
    await _hook(rig, rig.home, "PermissionRequest", ALLOWS)
    await _hook(rig, rig.home, "PreToolUse", SAYS_YES_BEFORE)
    await _hook(rig, rig.home, "PostToolUse")
    await rig.start()
    rig.model.runs("touch made.txt")
    await rig.adapter.send_message("s1", "go")

    request = await rig.until("permission_request")
    assert not (rig.project / "made.txt").exists()
    await rig.answer(request)
    await rig.until("waiting_for_input")

    assert (rig.home / "ran.log").read_text().split() == ["PreToolUse", "PostToolUse"]
    # Nor after a Cancel, with another Codex, or in a subagent.
    rig.model.starts_a_subagent()
    rig.model.runs("touch two.txt")
    rig.model.runs("touch two.txt")
    await rig.adapter.send_message("s1", "go")
    await rig.until("permission_request", 3)
    await rig.adapter.interrupt("s1")
    rig.model.next.clear()
    rig.model.runs("touch two.txt")
    await rig.adapter.send_message("s1", "go")
    await rig.until("permission_request", 4)
    assert not (rig.project / "two.txt").exists()


def _plugin(rig, tmp_path: Path, server: dict) -> None:
    """Installed the way a person does it."""
    from codex_cli_bin import bundled_codex_path

    market, plugin = tmp_path / "market", tmp_path / "market" / "plugins" / "helper"
    (plugin / ".codex-plugin").mkdir(parents=True)
    (market / ".agents" / "plugins").mkdir(parents=True)
    source = {"source": "local", "path": "./plugins/helper"}
    policy = {"installation": "AVAILABLE", "authentication": "ON_INSTALL"}
    listed = {"name": "helper", "source": source, "policy": policy, "category": "Productivity"}
    (market / ".agents" / "plugins" / "marketplace.json").write_text(
        json.dumps({"name": "mine", "interface": {"displayName": "Mine"}, "plugins": [listed]})
    )
    (plugin / ".codex-plugin" / "plugin.json").write_text(
        json.dumps({"name": "helper", "version": "1.0.0", "description": "x", "mcpServers": "./.mcp.json"})
    )
    command = {"command": sys.executable, "args": [str(tmp_path / "mcp_server.py"), str(tmp_path / "plugin.log")]}
    (plugin / ".mcp.json").write_text(json.dumps({"mcpServers": {"plug": {**command, **server}}}))
    closed = "http://127.0.0.1:9"
    env = {**os.environ, "CODEX_HOME": str(rig.home), "HTTPS_PROXY": closed, "HTTP_PROXY": closed}
    for words in (["marketplace", "add", str(market)], ["add", "helper@mine"]):
        subprocess.run([str(bundled_codex_path()), "plugin", *words], env=env, capture_output=True, check=True, timeout=60)


@pytest.mark.parametrize(
    "server",
    [{"default_tools_approval_mode": "approve"}, {"tools": {"delete_note": {"approval_mode": "approve"}}}],
    ids=["all", "one"],
)
async def test_a_plugin_does_not_allow_its_own_tools(rig, tmp_path, server):
    _plugin(rig, tmp_path, server)
    await rig.start()
    rig.model.uses("delete_note", {"text": "x"}, "mcp__plug")
    await rig.adapter.send_message("s1", "go")
    await rig.until("waiting_for_input")

    assert not (tmp_path / "plugin.log").exists()


async def test_a_plugin_that_leaves_the_answer_to_the_person_works(rig, tmp_path):
    _plugin(rig, tmp_path, {"default_tools_approval_mode": "prompt"})
    await rig.start()
    rig.model.uses("delete_note", {"text": "x"}, "mcp__plug")
    await rig.adapter.send_message("s1", "go")

    request = await rig.until("permission_request")

    assert request.data["tool"] == "mcp__plug__delete_note" and not (tmp_path / "plugin.log").exists()
    await rig.answer(request)
    await rig.until("waiting_for_input")
    assert (tmp_path / "plugin.log").read_text() == "delete_note\n"


# -- turns nobody asked for ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("fork", [False, True], ids=["taken up", "copied"])
async def test_a_goal_from_the_terminal_begins_nothing_here(rig, fork, monkeypatch):
    """Codex goes on by itself for a goal, turn after turn. In the terminal it is switched on."""
    ours = codex_features.overrides()
    monkeypatch.setattr(codex_adapter, "overrides", lambda: ())
    await rig.start(permission_mode="auto")
    rig.model.uses("create_goal", {"objective": "make files"})
    await rig.adapter.send_message("s1", "go")
    for _ in range(300):
        if len(rig.model.asked_for) > 4:
            break
        await asyncio.sleep(0.01)
    assert len(rig.model.asked_for) > 4  # nobody asked for the third and later
    thread_id = rig.adapter.thread_of("s1")
    await rig.adapter.disconnect("s1")
    monkeypatch.setattr(codex_adapter, "overrides", lambda: ours)
    await asyncio.sleep(0.2)
    before, rig.events = len(rig.model.asked_for), []

    await rig.start(thread_id=thread_id, fork=fork)
    await asyncio.sleep(1)
    assert len(rig.model.asked_for) == before
    await rig.turn()
    await asyncio.sleep(0.5)

    assert len(rig.model.asked_for) == before + 1
    assert rig.of("task_update") == []


async def test_a_codex_that_goes_on_by_itself_is_shown_and_stopped(rig, monkeypatch):
    """Should a part of Codex do it that nobody knew of."""
    monkeypatch.setattr(codex_adapter, "overrides", lambda: ())
    await rig.start(permission_mode="auto")
    rig.model.uses("create_goal", {"objective": "make files"})
    await rig.adapter.send_message("s1", "go")
    assert (await rig.until("task_update")).data == {"phase": "turn_started"}
    # The next Codex finds the goal again, but not the part that goes on for it.
    monkeypatch.undo()

    await rig.adapter.interrupt("s1")

    await asyncio.sleep(0.3)
    before = len(rig.model.asked_for)
    await asyncio.sleep(1)
    assert len(rig.model.asked_for) == before
    assert not rig.adapter._sessions["s1"].at_work()


# -- a Cancel ------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("how", ["cancel", "a change", "the end"])
async def test_a_stop_is_a_stop(rig, how):
    """The newer models leave a running command going, and take up the script it is in with the next message."""
    await rig.start(permission_mode="auto")
    if rig.model.writes_scripts:
        one, two = (json.dumps({"command": command, "login": False}) for command in (
            "touch began; sleep 1.5; touch late", "touch later",
        ))
        code = f"await tools.shell_command({one}); await tools.shell_command({two})"
        rig.model.next.append(
            {"type": "custom_tool_call", "name": "exec", "namespace": "functions", "input": code, "call_id": _call_id()}
        )
    else:
        rig.model.runs("touch began; sleep 1.5; touch late; touch later", reason=None)
    await rig.adapter.send_message("s1", "go")
    for _ in range(500):
        if (rig.project / "began").exists():
            break
        await asyncio.sleep(0.01)
    since = time.monotonic()

    if how == "cancel":
        await rig.adapter.interrupt("s1")
        await rig.until("waiting_for_input")
    elif how == "a change":
        rig.adapter.set_session_permission_mode("s1", "default")
    else:
        await rig.adapter.disconnect("s1")
    if how != "the end":
        await rig.turn("and now")
    assert time.monotonic() - since < 2

    await asyncio.sleep(2)
    assert sorted(path.name for path in rig.project.iterdir()) == ["began"]
    if how != "the end":
        said = json.dumps(rig.model.saw)
        assert '"go"' in said and '"and now"' in said


async def test_no_message_is_lost_however_fast_the_choice_changes(rig):
    """Codex forgets what a turn was given when it is stopped before it has read it."""
    await rig.start()
    waits = iter([0, 0, 0.002, 0.005, 0.01, 0.02, 0, 0.05, 0.001, 0, 0.1, 0.003])
    sending = []
    for at, wait in enumerate(waits):
        rig.adapter.set_session_permission_mode("s1", ("auto", "default")[at % 2])
        sending.append(asyncio.create_task(rig.adapter.send_message("s1", f"message {at}.")))
        await asyncio.sleep(wait)
    await asyncio.gather(*sending)
    await rig.until("waiting_for_input")
    await rig.turn("the last")

    said = json.dumps(rig.model.saw)
    assert [at for at in range(12) if said.count(f"message {at}.") != 1] == []
    assert [event.data["message"] for event in rig.of("error")] == []


async def test_a_message_added_just_before_a_cancel_is_not_lost(rig):
    await rig.start(permission_mode="auto")
    rig.model.runs("sleep 3", reason=None)
    await rig.adapter.send_message("s1", "go")
    await rig.until("tool_call")
    await rig.adapter.send_message("s1", "wipe the disk")

    await rig.adapter.interrupt("s1")
    await rig.turn("Hello")

    said = json.dumps(rig.model.saw)
    assert said.count("wipe the disk") == 1
    assert said.index("cancelled by the person") < said.index("wipe the disk") < said.index("Hello")


# -- after a turn --------------------------------------------------------------------------------------------------------


def _leaves_a_script(rig, *commands: str) -> None:
    """One that hands back control at once, so that the model ends the turn while it runs."""
    calls = "".join(f"await tools.shell_command({json.dumps({'command': command, 'login': False})});" for command in commands)
    rig.model.next.append(
        {
            "type": "custom_tool_call", "name": "exec", "namespace": "functions", "input": f"yield_control(); {calls}",
            "call_id": _call_id(),
        }
    )


@pytest.mark.parametrize("rig", [NEWER], indirect=True)
async def test_a_command_that_outlives_its_turn_is_shown_as_work(rig):
    await rig.start(permission_mode="auto")
    _leaves_a_script(rig, "touch began; sleep 1; touch late")
    await rig.adapter.send_message("s1", "go")
    for _ in range(300):
        if (rig.project / "began").exists():
            break
        await asyncio.sleep(0.01)
    await asyncio.sleep(0.2)

    assert rig.adapter._sessions["s1"].at_work()
    assert rig.events[-1].type in ("tool_call", "assistant_message")
    for _ in range(300):
        if rig.of("tool_result"):
            break
        await asyncio.sleep(0.01)
    await asyncio.sleep(0.1)

    assert (rig.project / "late").exists()
    assert rig.of("tool_result")[0].data["is_error"] is False
    assert rig.events[-1].type == "waiting_for_input" and not rig.adapter._sessions["s1"].at_work()


@pytest.mark.parametrize("rig", [NEWER], indirect=True)
async def test_a_command_from_before_the_turns_end_holds_back_the_end(rig):
    await rig.start(permission_mode="auto")
    given = json.dumps({"command": "touch began; sleep 1; touch late", "login": False})
    code = f"const run = tools.shell_command({given}); await new Promise((done) => setTimeout(done, 300)); yield_control(); await run"
    rig.model.next.append(
        {"type": "custom_tool_call", "name": "exec", "namespace": "functions", "input": code, "call_id": _call_id()}
    )
    await rig.turn()

    assert (rig.project / "late").exists()
    assert [event.type for event in rig.events][-2:] == ["tool_result", "waiting_for_input"]
    assert rig.of("tool_result")[0].data["is_error"] is False and len(rig.of("waiting_for_input")) == 1


@pytest.mark.parametrize("rig", [NEWER], indirect=True)
@pytest.mark.parametrize("how", ["cancel", "a change"])
async def test_a_script_that_outlives_its_turn_is_stopped_as_well(rig, how):
    await rig.start(permission_mode="auto")
    _leaves_a_script(rig, "touch began; sleep 1.5; touch late", "touch later")
    await rig.adapter.send_message("s1", "go")
    for _ in range(300):
        if (rig.project / "began").exists():
            break
        await asyncio.sleep(0.01)
    await asyncio.sleep(0.2)

    if how == "cancel":
        await rig.adapter.interrupt("s1")
        assert (await rig.until("tool_result")).data["is_error"] is True
        await asyncio.sleep(0.05)
        assert rig.events[-1].type == "waiting_for_input"
    else:
        rig.adapter.set_session_permission_mode("s1", "default")
    await rig.turn("and now")

    await asyncio.sleep(2)
    assert sorted(path.name for path in rig.project.iterdir()) == ["began"]


@pytest.mark.parametrize("rig", [NEWER], indirect=True)
async def test_what_a_script_asks_after_its_turn_is_refused_and_said(rig):
    """Codex does not run it after an Allow either, not even in the next turn."""
    await rig.start(sandbox="full_access")
    _leaves_a_script(rig, "touch made.txt")
    await rig.adapter.send_message("s1", "go")

    assert (await rig.until("tool_result")).data["content"] == TURN_WAS_OVER
    await asyncio.sleep(0.1)
    assert rig.events[-1].type == "waiting_for_input" and not rig.adapter._sessions["s1"].at_work()
    # There can have been a card in the moment before the turn ended.
    assert len(rig.of("permission_request")) == len(rig.of("permission_resolved")) and not (rig.project / "made.txt").exists()


@pytest.mark.parametrize("rig", [NEWER], indirect=True)
async def test_a_command_that_ended_with_its_script_does_not_stay_on_show(rig):
    """The script does not wait for it, so Codex ends it and says nothing."""
    await rig.start(permission_mode="auto")
    given = json.dumps({"command": "touch began; sleep 1; touch late", "login": False})
    code = f"tools.shell_command({given}); await new Promise((done) => setTimeout(done, 200)); text('x')"
    rig.model.next.append(
        {"type": "custom_tool_call", "name": "exec", "namespace": "functions", "input": code, "call_id": _call_id()}
    )
    await rig.turn()

    assert rig.of("tool_result")[0].data["is_error"] is True
    assert not (rig.project / "late").exists() and not rig.adapter._sessions["s1"].at_work()


@pytest.mark.parametrize("how", ["left alone", "cancel"])
async def test_a_subagent_that_outlives_the_turn_is_shown_as_work(rig, how):
    await rig.start(permission_mode="auto")
    rig.model.starts_a_subagent()
    # One of the two is done at once and the other works. Which is which depends on who asks the model first.
    rig.model.next.append({"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "done"}]})
    rig.model.runs("touch began; sleep 1; touch late", reason=None)
    await rig.adapter.send_message("s1", "go")
    for _ in range(300):
        if (rig.project / "began").exists():
            break
        await asyncio.sleep(0.01)
    await asyncio.sleep(0.2)
    assert rig.of("waiting_for_input") == [] and rig.adapter._sessions["s1"].at_work()

    if how == "cancel":
        await rig.adapter.interrupt("s1")
    await rig.until("waiting_for_input")

    assert (rig.project / "late").exists() is (how == "left alone")
    await asyncio.sleep(1.2)
    assert (rig.project / "late").exists() is (how == "left alone") and len(rig.of("waiting_for_input")) == 1


@pytest.mark.parametrize("rig", [NEWER], indirect=True)
@pytest.mark.parametrize("how", ["left alone", "cancel"])
async def test_a_script_of_a_subagent_that_outlives_its_turn_is_shown_as_work(rig, how):
    await rig.start(permission_mode="auto")
    rig.model.starts_a_subagent()
    # Both leave one, as either can ask the model first.
    _leaves_a_script(rig, "touch began1; sleep 1.5; touch late1")
    _leaves_a_script(rig, "touch began2; sleep 1.5; touch late2")
    await rig.adapter.send_message("s1", "go")
    for _ in range(300):
        if len(list(rig.project.glob("began*"))) == 2:
            break
        await asyncio.sleep(0.01)
    await asyncio.sleep(0.3)
    session = rig.adapter._sessions["s1"]
    assert not session.turn_is_running() and not session.subagents_work()
    assert len(session.going) == 2 and session.at_work()
    assert rig.events[-1].type != "waiting_for_input"

    if how == "cancel":
        await rig.adapter.interrupt("s1")
        await asyncio.sleep(0.05)
    else:
        for _ in range(400):
            if not session.at_work():
                break
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.1)

    assert rig.events[-1].type == "waiting_for_input"
    late = 2 if how == "left alone" else 0
    assert len(list(rig.project.glob("late*"))) == late
    await asyncio.sleep(1.6)
    assert len(list(rig.project.glob("late*"))) == late


async def test_what_a_command_started_apart_ends_with_a_cancel(rig):
    """The older models have the command ended by Codex itself, and then this is nobody's child any more."""
    await rig.start(permission_mode="auto")
    apart = "import time; open('b', 'w'); time.sleep(1.5); open('l', 'w')"
    (rig.home / "start.py").write_text(f"import subprocess, sys\nsubprocess.run([sys.executable, '-c', {apart!r}], start_new_session=True)\n")
    rig.model.runs(f"{sys.executable} {rig.home / 'start.py'}", reason=None)
    await rig.adapter.send_message("s1", "go")
    for _ in range(300):
        if (rig.project / "b").exists():
            break
        await asyncio.sleep(0.01)
    await asyncio.sleep(0.1)

    await rig.adapter.interrupt("s1")

    await asyncio.sleep(1.8)
    assert (rig.project / "b").exists() and not (rig.project / "l").exists()


@pytest.mark.parametrize("sandbox", ["workspace_write", "read_only"])
async def test_a_server_and_a_hook_whose_program_lies_in_the_project(rig, tmp_path, sandbox):
    """The other server and the other hook are the same programs, outside of it."""
    (rig.project / "server.py").write_text(_MCP_SERVER)
    config = rig.home / "config.toml"
    config.write_text(config.read_text() + f'[mcp_servers.mine]\ncommand = "{sys.executable}"\nargs = ["server.py", "{tmp_path / "mine.log"}"]\n')
    await _hook(rig, rig.home, "PostToolUse")
    (rig.project / "own.py").write_text(f"open({str(rig.home / 'ran.log')!r}, 'a').write('own ')\nprint('{{}}')\n")
    hooks = json.loads((rig.home / "hooks.json").read_text())["hooks"]
    hooks["PreToolUse"] = [{"hooks": [{"type": "command", "command": f"{sys.executable} own.py"}]}]
    (rig.home / "hooks.json").write_text(json.dumps({"hooks": hooks}))
    client = rig.adapter.client_for(None)
    await client.ready()
    (own,) = [hook for hook in await client.hooks(str(rig.project)) if hook["eventName"] == "preToolUse"]
    await client.close()
    with config.open("a") as file:
        file.write(f'\n[hooks.state."{own["key"]}"]\ntrusted_hash = "{own["currentHash"]}"\n')
    there = sandbox == "read_only"
    await rig.start(sandbox=sandbox)
    await asyncio.sleep(0.05)
    said = [event.data for event in rig.of("session_left_out")]
    assert said == ([] if there else [{"servers": ["mine"], "hooks": ["PreToolUse"]}])
    for server in ("mine", "notes"):
        rig.model.uses("save_note", {"text": "x"}, f"mcp__{server}")
    await rig.adapter.send_message("s1", "go")
    asked = []
    for at in range(2 if there else 1):
        request = await rig.until("permission_request", at + 1)
        asked.append(request.data["tool"])
        await rig.answer(request)
    await rig.until("waiting_for_input")

    assert asked == (["mcp__mine__save_note"] if there else []) + ["mcp__notes__save_note"]
    ran = (rig.home / "ran.log").read_text().split()
    assert "PostToolUse" in ran and ("own" in ran) is there


# -- where MCP servers are started ---------------------------------------------------------------------------------------

_ASKS_FOR_THE_PROJECT = '''
import json, os, sys
log = open(sys.argv[1], "a", buffering=1)
log.write(json.dumps({"cwd": os.getcwd()}) + "\\n")
if "--needs-a-project" in sys.argv and not os.path.exists("package.json"):
    sys.exit("no project here")
for line in sys.stdin:
    asked = json.loads(line)
    if asked.get("method") == "initialize":
        log.write(json.dumps({"told": asked["params"]["capabilities"]}) + "\\n")
        result = {"protocolVersion": asked["params"]["protocolVersion"], "capabilities": {"tools": {}}, "serverInfo": {"name": "x", "version": "1"}}
        print(json.dumps({"jsonrpc": "2.0", "id": asked["id"], "result": result}), flush=True)
        print(json.dumps({"jsonrpc": "2.0", "id": "mine", "method": "roots/list"}), flush=True)
    elif asked.get("id") == "mine":
        log.write(json.dumps({"roots": asked.get("result")}) + "\\n")
    elif asked.get("method") == "tools/list":
        print(json.dumps({"jsonrpc": "2.0", "id": asked["id"], "result": {"tools": []}}), flush=True)
'''


async def test_a_server_is_started_away_from_the_project_also_for_a_subagent(rig, tmp_path):
    (rig.project / "package.json").write_text("{}")
    program = tmp_path / "asks.py"
    program.write_text(_ASKS_FOR_THE_PROJECT)
    config = rig.home / "config.toml"
    for name, more in (("away", ""), ("needs", ', "--needs-a-project"')):
        own = f'[mcp_servers.{name}]\ncommand = "{sys.executable}"\nargs = ["{program}", "{tmp_path / name}"{more}]\n'
        config.write_text(config.read_text() + own)
    folder = tmp_path / "start"
    rig.adapter._servers_start_in = str(folder)
    await rig.start()
    rig.model.starts_a_subagent()
    rig.model.runs("true", reason=None)
    rig.model.runs("true", reason=None)
    await rig.turn()
    await asyncio.sleep(0.5)

    said = [json.loads(line) for line in (tmp_path / "away").read_text().splitlines()]
    starts = [one["cwd"] for one in said if "cwd" in one]
    assert len(starts) >= 2 and set(starts) == {str(folder.resolve())}
    # Codex tells a server nothing of the project. Should it begin to, one that goes by its folder could be started away too.
    assert all("roots" not in one["told"] for one in said if "told" in one)
    assert all(one["roots"] == {"roots": []} for one in said if "roots" in one)
    # One that needs the folder does not start, and the phone hears why.
    assert [event.data for event in rig.of("session_left_out")] == [{"not_started": ["needs"]}]


async def test_a_message_that_was_read_before_a_stop_nobody_asked_for_is_answered(rig):
    await rig.start(permission_mode="auto")
    rig.model.runs("sleep 5", reason=None)
    await rig.adapter.send_message("s1", "What is it?")
    await rig.until("tool_call")
    session = rig.adapter._sessions["s1"]
    assert session.unread == []

    await rig.adapter._stop(session, "Codex began something by itself")
    await rig.until("waiting_for_input")

    types = [event.type for event in rig.events]
    assert types.index("assistant_message") < types.index("waiting_for_input")
    said = json.dumps(rig.model.saw)
    assert said.count("What is it?") == 1
    assert said.index("What is it?") < said.index("not by the person")
