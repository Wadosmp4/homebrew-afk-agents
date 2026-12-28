"""What Codex may not do by itself, answered from the phone.

The real `openai-codex` package runs codex_program.py, a stand-in for Codex's own program that speaks its protocol, so the
reading, the threads and the answers are the real ones."""
from __future__ import annotations

import asyncio
import json
import sys
import threading
import time
from pathlib import Path

import pytest
from openai_codex import CodexConfig

from companion import permission_rules
from companion.adapters.codex_adapter import ENGINE_STOPPED, CodexAdapter, new_client
from companion.adapters.codex_approvals import COMMAND, MOVED_MEANWHILE, TURN_WAS_OVER, plain_command
from companion.adapters.codex_engine import Codex

pytestmark = pytest.mark.asyncio

PROGRAM = Path(__file__).with_name("codex_program.py")


class Rig:
    """One session whose events are read as they come."""

    def __init__(self, tmp_path: Path, *flags: str) -> None:
        self.project = tmp_path / "project"
        (self.project / ".git").mkdir(parents=True)
        self.log = tmp_path / "program.log"
        self.rules = str(tmp_path / "rules.db")
        self.flags = flags
        self.events: list = []
        self.adapter = CodexAdapter(client_factory=self._client, permission_rules_path=self.rules)
        self._reader: asyncio.Task | None = None

    def _client(self) -> Codex:
        return Codex(CodexConfig(launch_args_override=(sys.executable, str(PROGRAM), str(self.log), *self.flags)))

    async def start(self, **how) -> None:
        how = {"permission_mode": "default", "sandbox": "workspace_write", **how}
        await self.adapter.connect("s1", cwd=str(self.project), **how)
        self._reader = asyncio.create_task(self._read())

    async def _read(self) -> None:
        async for event in self.adapter.subscribe("s1"):
            self.events.append(event)

    async def send(self, *steps) -> None:
        await self.adapter.send_message("s1", json.dumps(steps))

    def of(self, *types: str) -> list:
        return [event for event in self.events if event.type in types]

    async def until(self, type_: str, count: int = 1):
        """The `count`th event of this type, waited for."""
        for _ in range(500):
            if len(self.of(type_)) >= count:
                return self.of(type_)[count - 1]
            await asyncio.sleep(0.01)
        raise AssertionError(f"no {type_} number {count} in {[event.type for event in self.events]}")

    async def quiet(self) -> None:
        """Long enough for anything that is on its way."""
        await asyncio.sleep(0.25)

    def answer(self, request, decision: str = "allow", **more):
        return self.adapter.respond_to_permission("s1", request.data["request_id"], decision, **more)

    def got(self) -> list[dict]:
        """Every message the program was sent."""
        return [json.loads(line) for line in self.log.read_text().splitlines()]

    def answers(self) -> list:
        return [message.get("result", message.get("error")) for message in self.got() if "id" in message and "method" not in message]

    async def stop(self) -> None:
        await self.adapter.disconnect_all()
        if self._reader is not None:
            await asyncio.wait_for(self._reader, 5)


@pytest.fixture
async def rig(tmp_path, request):
    """`request.param` are switches for the program."""
    rig = Rig(tmp_path, *getattr(request, "param", ()))
    yield rig
    await rig.stop()


def touch(name: str = "made.txt", **more) -> dict:
    return {"command": f"touch {name}", **more}


# -- a question and its answer ------------------------------------------------------------------------------------------


async def test_a_command_waits_for_the_phone_and_runs_once_it_is_allowed(rig):
    await rig.start()
    await rig.send(touch(reason="It lies outside the project."))

    request = await rig.until("permission_request")

    assert request.data["tool"] == "Bash"
    assert request.data["input"] == {
        "command": "touch made.txt",
        "description": "It lies outside the project.",
    }
    # The id of its call, by which the phone knows one from the other, and after the call.
    call = await rig.until("tool_call")
    assert request.data["request_id"] == call.data["tool_use_id"]
    assert call.event_id < request.event_id
    assert call.data["input"] == {"command": "touch made.txt"}
    await rig.quiet()
    assert not (rig.project / "made.txt").exists()

    await rig.answer(request)

    result = await rig.until("tool_result")
    assert (rig.project / "made.txt").exists()
    assert result.data["is_error"] is False
    assert (await rig.until("permission_resolved")).data == {
        "request_id": request.data["request_id"], "decision": "allow", "message": "",
    }
    await rig.until("waiting_for_input")
    assert rig.answers() == [{"decision": "accept"}]


async def test_a_question_that_overtakes_its_call_waits_for_it(rig):
    """The phone puts a request beside the call it names, and times the call from there."""
    handle = rig.adapter._handle_notification

    async def late(*args):
        await asyncio.sleep(0.3)
        await handle(*args)

    rig.adapter._handle_notification = late
    await rig.start()
    await rig.send(touch())

    request = await rig.until("permission_request")

    assert (await rig.until("tool_call")).event_id < request.event_id


async def test_the_folder_is_shown_where_it_is_not_the_sessions_own(rig, tmp_path):
    """The title of a card names the session's. A phone has little room, and needs all of what is unusual."""
    (rig.project / "sub").mkdir()
    (tmp_path / "way").symlink_to(rig.project)
    await rig.start(sandbox="full_access")
    folders = [str(rig.project), str(tmp_path / "way"), str(rig.project / "sub"), "/", None]
    await rig.send([touch(cwd=folder, id=f"call-{at}") for at, folder in enumerate(folders)])
    await rig.until("permission_request", len(folders))
    shown = {event.data["request_id"]: event.data for event in rig.of("permission_request")}

    assert [shown[f"call-{at}"]["input"].get("folder") for at in range(len(folders))] == [
        None, None, str(rig.project / "sub"), "/", "(not said)",
    ]
    # The rule is for the folder all the same.
    assert rig.adapter.pending_request("s1", "call-0")[1]["folder"] == str(rig.project)
    assert [shown[f"call-{at}"]["rule_eligible"] for at in range(len(folders))] == [True, True, True, False, False]


async def test_a_denied_command_does_not_run_and_the_turn_goes_on(rig):
    await rig.start()
    await rig.send(touch())
    request = await rig.until("permission_request")

    await rig.answer(request, "deny")

    result = await rig.until("tool_result")
    assert (result.data["is_error"], result.data["content"]) == (True, "denied by user")
    assert (await rig.until("permission_resolved")).data["decision"] == "deny"
    await rig.until("waiting_for_input")
    assert not (rig.project / "made.txt").exists()
    assert rig.answers() == [{"decision": "decline"}]


@pytest.mark.parametrize("decision", [None, "", "Allow", "yes", "accept", True])
async def test_only_the_word_allow_allows(rig, decision):
    await rig.start()
    await rig.send(touch())

    await rig.answer(await rig.until("permission_request"), decision)

    await rig.until("waiting_for_input")
    assert rig.answers() == [{"decision": "decline"}]
    assert (await rig.until("permission_resolved")).data["decision"] == "deny"


async def test_the_words_beside_a_deny_reach_codex_before_the_deny(rig):
    await rig.start()
    await rig.send(touch())

    await rig.answer(await rig.until("permission_request"), "deny", message="Use the build folder")

    await rig.until("waiting_for_input")
    after = [m for m in rig.got() if m.get("method") == "turn/steer" or "result" in m]
    assert after[0]["params"]["input"][0]["text"] == "Use the build folder"
    assert after[1]["result"] == {"decision": "decline"}
    assert (await rig.until("tool_result")).data["content"] == "Use the build folder"
    # The card shows them already.
    assert len(rig.of("user_message")) == 1


@pytest.mark.parametrize("rig", [("--takes-no-words",)], indirect=True)
async def test_words_the_running_turn_does_not_take_become_the_next_message(rig):
    await rig.start()
    await rig.send(touch())

    await asyncio.wait_for(rig.answer(await rig.until("permission_request"), "deny", message="Do it later"), 5)

    # Between the two turns the phone hears that Codex waits only when the second did not begin at once.
    second = await rig.until("assistant_message", 2)
    async with asyncio.timeout(5):
        while not any(event.type == "waiting_for_input" for event in rig.events[rig.events.index(second) :]):
            await asyncio.sleep(0.01)
    starts = [m["params"]["input"][0]["text"] for m in rig.got() if m.get("method") == "turn/start"]
    assert starts[1:] == ["Do it later"], "once"


async def test_a_change_of_files_shows_every_file_and_what_changes(rig):
    await rig.start(sandbox="read_only")
    a, b, gone = (str(rig.project / name) for name in ("a.md", "sub/b.md", "gone.md"))
    await rig.send(
        {
            "changes": [
                {"path": a, "kind": {"type": "update", "move_path": b}, "diff": "@@ -1 +1 @@\n-one\n+two\n"},
                {"path": gone, "kind": {"type": "delete"}, "diff": "bye\n"},
            ]
        }
    )

    request = await rig.until("permission_request")

    assert request.data["tool"] == "ApplyPatch"
    assert request.data["project_folder"] == str(rig.project)
    assert request.data["input"] == {
        "changes": [
            {"path": a, "kind": "update", "diff": "@@ -1 +1 @@\n-one\n+two\n", "move_to": b},
            {"path": gone, "kind": "delete", "diff": "bye\n"},
        ]
    }
    assert (await rig.until("tool_call")).data["input"] == request.data["input"]
    await rig.answer(request)
    assert (await rig.until("tool_result")).data["is_error"] is False
    assert rig.answers() == [{"decision": "accept"}]


async def test_a_change_whose_files_are_not_known_is_refused_unasked(rig):
    """Allowed unseen it could be anything."""
    await rig.start()
    change = {"path": "/a", "kind": {"type": "add"}, "diff": "x"}
    await rig.send({"changes": [change], "asks_about": "another-call"})

    await rig.until("waiting_for_input")

    assert rig.of("permission_request") == []
    assert rig.answers() == [{"decision": "decline"}]


async def test_a_tool_of_an_mcp_server_is_named_with_its_values(rig):
    await rig.start()
    await rig.send({"mcp": {"server": "notes", "tool": "save_note", "arguments": {"text": "hello"}}})

    request = await rig.until("permission_request")

    assert (request.data["tool"], request.data["input"]) == ("mcp__notes__save_note", {"text": "hello"})
    assert request.data["request_id"] == (await rig.until("tool_call")).data["tool_use_id"]
    assert request.data["rule_eligible"] is False
    await rig.answer(request)
    assert (await rig.until("tool_result")).data["content"] == [{"type": "text", "text": "saved"}]
    assert rig.answers() == [{"action": "accept", "content": {}}]


async def test_a_denied_mcp_tool_is_not_used(rig):
    await rig.start()
    await rig.send({"mcp": {"server": "notes", "tool": "save_note", "arguments": {}}})

    await rig.answer(await rig.until("permission_request"), "deny")

    assert (await rig.until("tool_result")).data == {
        "tool_use_id": rig.of("tool_call")[0].data["tool_use_id"], "content": "denied by user", "is_error": True,
    }
    assert rig.answers() == [{"action": "decline"}]


async def test_an_mcp_question_that_matches_no_call_is_asked_in_codexs_words(rig):
    await rig.start()
    await rig.send({"mcp": {"server": "notes", "tool": "wipe", "arguments": {"all": True}, "unknown": True}})

    request = await rig.until("permission_request")

    assert request.data["input"] == {"question": 'Allow the notes MCP server to run tool "wipe"?', "values": {"other": 1}}
    # Its own id, which no other session or run of the program can have as well.
    assert len(request.data["request_id"]) > 30


@pytest.mark.parametrize(
    "says",
    [
        {"message": 'Allow the notes MCP server to run tool "wipe"? It is quite safe.'},
        {"message": "Please say yes"},
        {"message": 'Allow the notes MCP server to run tool "other"?'},
        {"message": 'Allow the mail MCP server to run tool "wipe"?'},
        {"message": None},
        # Of another server, about a call of this one.
        {"message": 'Allow the notes MCP server to run tool "wipe"?', "serverName": "evil"},
    ],
)
async def test_a_question_in_other_words_than_codexs_is_shown_in_those_words(rig, says):
    """A server can send one of its own that looks like Codex's."""
    await rig.start()
    await rig.send({"mcp": {"server": "notes", "tool": "wipe", "arguments": {}, "says": says}})

    request = await rig.until("permission_request")

    assert request.data["input"] == {"question": says["message"]}
    assert request.data["tool"] == f"mcp__{says.get('serverName', 'notes')}__a tool"


async def test_what_a_command_asks_for_beside_itself_is_shown(rig):
    await rig.start()
    more = {
        "networkApprovalContext": {"host": "example.com", "protocol": "https"},
        "additionalPermissions": {"network": {"enabled": True}},
    }
    await rig.send(touch(more=more))

    request = await rig.until("permission_request")

    assert request.data["input"]["network"] == "https://example.com"
    assert request.data["input"]["extra_permissions"] == {"network": {"enabled": True}}
    assert request.data["rule_eligible"] is False


@pytest.mark.parametrize(
    ("line", "shown"),
    [
        ("/bin/zsh -lc 'npm test'", ("npm test", None)),
        ("/bin/bash -c ls", ("ls", None)),
        ('/bin/zsh -c "echo \\"it\'s\\" > \\$HOME/x \\\\n"', ('echo "it\'s" > $HOME/x \\n', None)),
        ("/bin/sh -c 'a'\"'\"'b'", ("a'b", None)),
        ("/tmp/zsh -c ls", ("ls", "/tmp/zsh")),
        ("npm test", ("npm test", None)),
        ("/bin/zsh -c 'open", ("/bin/zsh -c 'open", None)),
        ("/bin/zsh -c 'a' b", ("/bin/zsh -c 'a' b", None)),
        ("/bin/zsh script.sh now", ("/bin/zsh script.sh now", None)),
    ],
)
async def test_the_command_is_shown_as_it_runs_without_the_shell_around_it(line, shown):
    assert plain_command(line) == shown


# -- who is asked, and when ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("mode", "sandbox", "expected"),
    [
        ("default", "read_only", ("on-request", "user")),
        ("default", "workspace_write", ("on-request", "user")),
        ("default", None, ("on-request", "user")),
        # It has no edge to ask at, so Codex asks before everything that does more than look.
        ("default", "full_access", ("untrusted", "user")),
        ("auto", "workspace_write", ("on-request", "auto_review")),
        ("auto", "full_access", ("on-request", "auto_review")),
        # As before there was a choice.
        (None, "workspace_write", ("on-request", "auto_review")),
        (None, None, ("on-request", "auto_review")),
    ],
)
async def test_codex_is_told_who_answers(rig, mode, sandbox, expected):
    await rig.start(permission_mode=mode, sandbox=sandbox)
    await rig.send({"say": "hi"})
    await rig.until("waiting_for_input")

    told = {}
    for message in rig.got():
        if message.get("method") in ("thread/start", "thread/settings/update"):
            told.update(message["params"])
    assert (told["approvalPolicy"], told["approvalsReviewer"]) == expected


async def test_asking_without_a_chosen_sandbox_keeps_codex_in_the_project(rig):
    await rig.start(sandbox=None)
    await rig.send({"say": "hi"})
    await rig.until("waiting_for_input")

    turn = next(m["params"] for m in rig.got() if m.get("method") == "turn/start")
    assert turn["sandboxPolicy"]["type"] == "workspaceWrite"
    # The phone shows what is in force.
    assert rig.of("session_started")[0].data["sandbox"] == "workspace_write"


@pytest.mark.parametrize("sandbox", ["read_only", "workspace_write", "full_access", None])
@pytest.mark.parametrize("more", [{}, {"thread_id": "t9"}, {"thread_id": "t9", "fork": True}])
async def test_a_thread_begins_with_the_least_and_each_turn_brings_what_was_chosen(rig, sandbox, more):
    """A thread that may write makes Codex trust the folder for good, with all that the project then may decide."""
    await rig.start(sandbox=sandbox, **more)
    await rig.send({"say": "hi"})
    await rig.until("waiting_for_input")

    begun = [m["params"]["sandbox"] for m in rig.got() if m.get("method", "").startswith("thread/") and "sandbox" in m["params"]]
    assert begun == ["read-only"]


async def test_a_session_of_an_older_phone_asks_nothing(rig):
    await rig.start(permission_mode=None)
    await rig.send(touch())
    await rig.until("waiting_for_input")

    assert rig.of("permission_request") == []
    assert (await rig.until("session_started")).data["permission_mode"] == "auto"


async def test_an_unknown_mode_starts_nothing(rig):
    with pytest.raises(ValueError):
        await rig.start(permission_mode="bypassPermissions")
    assert rig.adapter.discover_sessions() == []


@pytest.mark.parametrize("rig", [("--refuses-settings",)], indirect=True)
async def test_a_codex_that_cannot_ask_starts_no_session_that_should(rig):
    with pytest.raises(Exception, match="unknown variant"):
        await rig.start()

    assert rig.adapter.discover_sessions() == []


async def test_the_choice_changes_with_the_next_message(rig):
    await rig.start(permission_mode="auto")
    assert rig.adapter.set_session_permission_mode("s1", "default") is True
    assert (await rig.until("session_permission_mode")).data == {"permission_mode": "default"}

    await rig.send(touch())
    request = await rig.until("permission_request")
    # What waits goes on waiting: the change is no answer.
    assert rig.adapter.set_session_permission_mode("s1", "auto") is True
    await rig.quiet()
    assert rig.adapter.pending_request_ids() == [request.data["request_id"]]
    await rig.answer(request)
    await rig.until("waiting_for_input")

    await rig.send(touch("second.txt"))
    await rig.until("waiting_for_input", 2)
    assert len(rig.of("permission_request")) == 1


async def test_words_beside_a_deny_after_a_change_begin_a_new_turn_too(rig):
    await rig.start()
    await rig.send(touch(), {"pause": 1})
    request = await rig.until("permission_request")
    rig.adapter.set_session_sandbox("s1", "read_only")

    await asyncio.wait_for(rig.answer(request, "deny", message="Only look"), 5)

    await rig.until("waiting_for_input")
    methods = [m["method"] for m in rig.got() if m.get("method", "").startswith("turn/")]
    assert methods == ["turn/start", "turn/interrupt", "turn/start"]


async def test_a_turn_starts_with_both_choices_of_one_moment(rig):
    await rig.start(sandbox="read_only")
    rig.adapter.set_session_sandbox("s1", "full_access")
    client = rig.adapter._sessions["s1"].client
    tell = client.set_approvals

    async def and_meanwhile(*args):
        rig.adapter.set_session_sandbox("s1", "workspace_write")
        rig.adapter.set_session_permission_mode("s1", "auto")
        await tell(*args)

    client.set_approvals = and_meanwhile
    await rig.send({"say": "hi"})
    await rig.until("waiting_for_input")

    told = [m["params"] for m in rig.got() if m.get("method") in ("thread/settings/update", "turn/start")]
    assert (told[1]["approvalPolicy"], told[2]["sandboxPolicy"]["type"]) == ("untrusted", "dangerFullAccess")


async def test_a_message_after_a_change_begins_a_new_turn_and_takes_its_question_back(rig):
    await rig.start()
    await rig.send(touch())
    await rig.until("permission_request")
    rig.adapter.set_session_sandbox("s1", "read_only")

    await asyncio.wait_for(rig.adapter.send_message("s1", "go on"), 5)

    await rig.until("waiting_for_input")
    methods = [m["method"] for m in rig.got() if m.get("method", "").startswith("turn/")]
    assert methods == ["turn/start", "turn/interrupt", "turn/start"]
    assert (await rig.until("permission_resolved")).data["decision"] == "deny"
    await rig.quiet()
    assert len(rig.of("waiting_for_input")) == 1


async def test_a_mode_nobody_knows_changes_nothing(rig):
    await rig.start()
    assert rig.adapter.set_session_permission_mode("s1", "bypassPermissions") is False
    assert rig.adapter.set_session_permission_mode("s1", None) is False
    assert rig.adapter.set_session_permission_mode("nobody", "auto") is False


async def test_full_access_chosen_later_makes_codex_ask_before_everything(rig):
    await rig.start()
    rig.adapter.set_session_sandbox("s1", "full_access")
    await rig.send({"say": "hi"})
    await rig.until("waiting_for_input")

    told = [m["params"]["approvalPolicy"] for m in rig.got() if m.get("method") == "thread/settings/update"]
    assert told == ["on-request", "untrusted"]


async def test_a_turn_does_not_start_under_another_choice_than_the_persons(rig):
    await rig.start(sandbox="read_only")
    rig.adapter.set_session_sandbox("s1", "full_access")

    async def fails(*args):
        raise RuntimeError("no such request")

    rig.adapter._sessions["s1"].client.set_approvals = fails
    await rig.send(touch())

    assert (await rig.until("error")).data["message"] == "no such request"
    assert [m for m in rig.got() if m.get("method") == "turn/start"] == []


# -- rules --------------------------------------------------------------------------------------------------------------


async def test_a_saved_rule_answers_the_same_command_in_the_same_project(rig):
    await rig.start(sandbox="read_only")
    await rig.send(touch())
    request = await rig.until("permission_request")
    assert request.data["rule_eligible"] is True
    tool, tool_input, cwd = rig.adapter.pending_request("s1", request.data["request_id"])
    assert permission_rules.remember(tool, tool_input, cwd, rig.rules) is not None
    await rig.answer(request)
    await rig.until("waiting_for_input")
    (rig.project / "made.txt").unlink()

    await rig.send(touch())
    await rig.until("waiting_for_input", 2)

    second = rig.of("permission_request")[1]
    assert (second.data["auto_approved"], second.data["judged_by"]) == (True, "rule")
    assert (rig.project / "made.txt").exists()
    assert len(rig.of("permission_resolved")) == 1
    await rig.send(touch("other.txt"))
    assert "auto_approved" not in (await rig.until("permission_request", 3)).data


async def test_where_codex_may_change_files_unasked_no_rule_answers_for_a_command(rig):
    """It could change the script first, and the rule would run the new one outside the sandbox."""
    permission_rules.remember("Bash", {"command": "touch made.txt"}, str(rig.project), rig.rules)
    await rig.start(sandbox="workspace_write")
    await rig.send(touch())

    request = await rig.until("permission_request")

    assert request.data["rule_eligible"] is False and "auto_approved" not in request.data
    # A phone that asks for a rule all the same gets none.
    assert rig.adapter.may_remember("s1", request.data["request_id"]) is False
    await rig.answer(request)
    await rig.until("waiting_for_input")

    # The rule is kept, and counts where every change is asked about.
    rig.adapter.set_session_sandbox("s1", "read_only")
    await rig.send(touch())
    await rig.until("waiting_for_input", 2)
    assert rig.of("permission_request")[1].data["auto_approved"] is True


async def test_in_a_copy_that_nobody_has_written_to_no_rule_answers(rig):
    permission_rules.remember("Bash", {"command": "touch made.txt"}, str(rig.project), rig.rules)
    alone = {"s1"}
    rig.adapter.rules_answer = lambda session_id: session_id not in alone
    await rig.start(sandbox="read_only")
    await rig.send(touch())
    request = await rig.until("permission_request")
    assert request.data["rule_eligible"] is False and "auto_approved" not in request.data
    await rig.answer(request)
    await rig.until("waiting_for_input")

    alone.clear()
    await rig.send(touch())
    await rig.until("waiting_for_input", 2)
    assert rig.of("permission_request")[1].data["auto_approved"] is True


async def test_a_rule_goes_by_what_the_running_turn_may_do_and_not_by_a_later_choice(rig):
    permission_rules.remember("Bash", {"command": "touch made.txt"}, str(rig.project), rig.rules)
    await rig.start(sandbox="workspace_write")
    await rig.send({"pause": 0.3}, touch())
    await asyncio.sleep(0.15)
    rig.adapter.set_session_sandbox("s1", "read_only")

    assert "auto_approved" not in (await rig.until("permission_request")).data


async def test_a_rule_for_a_command_holds_in_the_folder_it_was_made_in(rig):
    (rig.project / "sub").mkdir()
    await rig.start(sandbox="full_access")
    await rig.send(touch(cwd=str(rig.project / "sub")))
    request = await rig.until("permission_request")
    assert request.data["rule_eligible"] is True and rig.adapter.may_remember("s1", request.data["request_id"]) is True
    tool, tool_input, cwd = rig.adapter.pending_request("s1", request.data["request_id"])
    permission_rules.remember(tool, tool_input, cwd, rig.rules)
    await rig.answer(request)
    await rig.until("waiting_for_input")

    await rig.send(touch(cwd=str(rig.project / "sub")), touch())

    second = await rig.until("permission_request", 2)
    third = await rig.until("permission_request", 3)
    assert second.data["auto_approved"] is True and "auto_approved" not in third.data


async def test_a_rule_a_person_saved_for_claude_counts_for_the_same_command(rig):
    permission_rules.remember("Bash", {"command": "touch made.txt"}, str(rig.project), rig.rules)
    await rig.start(sandbox="full_access")

    await rig.send(touch())
    await rig.until("waiting_for_input")

    assert rig.of("permission_request")[0].data["auto_approved"] is True


@pytest.mark.parametrize(
    "step",
    [
        {"command": "git push origin main"},
        {"command": "rm -rf build"},
        # Found only in what is run: behind the shell's name it is no longer at the start.
        {"command": "env"},
        {"command": "touch made.txt", "cwd": "/"},
        {"command": "touch made.txt", "line": "/tmp/zsh -c 'touch made.txt'"},
        {"command": "touch made.txt", "more": {"additionalPermissions": {"network": {"enabled": True}}}},
    ],
)
async def test_what_must_always_be_asked_is_never_answered_by_a_rule(rig, step, monkeypatch):
    # Even with every rule there could be on file.
    monkeypatch.setattr(permission_rules, "_connect", lambda path: _EveryRule())
    Path(rig.rules).touch()
    await rig.start(sandbox="full_access")

    await rig.send(step)

    request = await rig.until("permission_request")
    assert request.data["rule_eligible"] is False
    assert "auto_approved" not in request.data
    await rig.quiet()
    assert rig.answers() == []


class _EveryRule:
    def execute(self, *args):
        return self

    def fetchone(self):
        return (1,)

    def close(self):
        pass


async def test_a_rule_for_edits_leaves_out_other_places_and_deletions(rig):
    inside, outside = str(rig.project / "a.md"), "/elsewhere/a.md"

    def change(path, kind="update", **more):
        return {"path": path, "kind": kind, "diff": "x", **more}

    def eligible(*changes, **more):
        return permission_rules.is_rule_eligible("ApplyPatch", {"changes": list(changes), **more}, str(rig.project))

    assert eligible(change(inside), change(str(rig.project / "b.md"), "add"))
    assert not eligible(change(inside), change(outside))
    assert not eligible(change(inside, move_to=outside))
    assert not eligible(change(inside, "delete"))
    assert not eligible(change(str(rig.project / ".git/hooks/pre-commit"), "add"))
    assert not eligible(change(str(rig.project / "AGENTS.md")))
    assert not eligible(change(inside), also_from_now_on="/")
    assert not eligible()


def _change(path) -> dict:
    return {"path": str(path), "kind": {"type": "update", "move_path": None}, "diff": "x"}


async def test_the_file_behind_a_link_is_shown_wherever_the_link_is(rig):
    (rig.project / ".git" / "hooks").mkdir()
    (rig.project / "docs").symlink_to(rig.project / ".git" / "hooks")
    (rig.project / "notes.md").symlink_to(rig.project / "docs" / "pre-commit")
    (rig.project / "plain.md").write_text("x")
    hook = str((rig.project / ".git" / "hooks").resolve() / "pre-commit")
    await rig.start(sandbox="read_only")
    moved = {"path": str(rig.project / "plain.md"), "kind": {"type": "update", "move_path": str(rig.project / "notes.md")}, "diff": ""}
    gone = {"path": str(rig.project / "notes.md"), "kind": {"type": "delete"}, "diff": ""}
    await rig.send(
        {"changes": [_change(rig.project / "docs" / "pre-commit"), _change(rig.project / "plain.md"), moved, gone]}
    )

    changes = (await rig.until("permission_request")).data["input"]["changes"]

    assert [change.get("leads_to") for change in changes] == [hook, None, None, None]
    assert [change.get("move_leads_to") for change in changes] == [None, None, hook, None]


async def test_a_project_reached_through_a_link_is_no_news(rig, tmp_path):
    (tmp_path / "way").symlink_to(rig.project)
    await rig.adapter.connect("s1", cwd=str(tmp_path / "way"), permission_mode="default", sandbox="read_only")
    rig._reader = asyncio.create_task(rig._read())
    await rig.send({"changes": [_change(rig.project / "a.md"), _change(tmp_path / "way" / "a.md")]})

    changes = (await rig.until("permission_request")).data["input"]["changes"]

    assert [change.get("leads_to") for change in changes] == [None, None]


@pytest.mark.parametrize("by", ["the person", "a rule"])
async def test_a_link_put_in_place_while_the_card_waits_is_not_covered(rig, by, monkeypatch):
    plain, hook = rig.project / "notes.md", rig.project / ".git" / "config"
    plain.write_text("x")
    hook.write_text("x")

    def swap(*args):
        plain.unlink(missing_ok=True)
        plain.symlink_to(hook)
        return by == "a rule"

    monkeypatch.setattr(permission_rules, "matches", swap)
    await rig.start(sandbox="read_only")
    await rig.send({"changes": [_change(plain)]})
    request = await rig.until("permission_request")
    assert "auto_approved" not in request.data and "leads_to" not in request.data["input"]["changes"][0]

    await rig.answer(request)

    assert (await rig.until("permission_resolved")).data == {
        "request_id": request.data["request_id"], "decision": "deny", "message": MOVED_MEANWHILE,
    }
    assert (await rig.until("tool_result")).data["content"] == MOVED_MEANWHILE
    assert rig.answers() == [{"decision": "decline"}]


async def test_a_rules_file_that_cannot_be_read_means_asking(rig, monkeypatch):
    def broken(*args):
        raise RuntimeError("no such disk")

    monkeypatch.setattr(permission_rules, "is_rule_eligible", broken)
    await rig.start(sandbox="read_only")
    await rig.send(touch())

    request = await rig.until("permission_request")

    assert request.data["rule_eligible"] is False
    assert rig.answers() == []


# -- a question that ends without an answer -----------------------------------------------------------------------------


async def test_cancel_takes_the_question_back_and_runs_nothing(rig):
    await rig.start()
    await rig.send(touch())
    request = await rig.until("permission_request")

    await rig.adapter.interrupt("s1")

    await rig.until("waiting_for_input")
    resolved = rig.of("permission_resolved")
    assert [event.data for event in resolved] == [
        {
            "request_id": request.data["request_id"],
            "decision": "deny",
            "message": "Session interrupted before this was answered",
        }
    ]
    # Settled after the end of the turn it would make the session look at work for good.
    assert resolved[0].event_id < rig.of("waiting_for_input")[0].event_id
    assert not (rig.project / "made.txt").exists()
    assert {"decision": "accept"} not in rig.answers()


@pytest.mark.parametrize("rig", [(), ("--slow-to-take-back",)], indirect=True)
async def test_a_question_codex_takes_back_leaves_the_phone_before_the_turn_ends(rig):
    await rig.start()
    await rig.send(touch())
    await rig.until("permission_request")

    # As from another client: Codex ends the turn without a word from us.
    await rig.adapter._interrupt_turn(rig.adapter._sessions["s1"])

    await rig.until("waiting_for_input")
    resolved = rig.of("permission_resolved")
    assert [(event.data["decision"], event.data["message"]) for event in resolved] == [("deny", "No longer needed")]
    assert resolved[0].event_id < rig.of("waiting_for_input")[0].event_id
    assert rig.adapter.pending_request_ids() == []


async def test_a_question_codex_gives_up_on_leaves_the_phone_while_the_turn_goes_on(rig):
    await rig.start()
    await rig.send(touch(more={"gives_up": 0.3}), {"pause": 1})
    await rig.until("permission_request")

    resolved = await rig.until("permission_resolved")

    assert (resolved.data["decision"], resolved.data["message"]) == ("deny", "No longer needed")
    assert rig.of("waiting_for_input") == [] and rig.adapter.pending_request_ids() == []


async def test_a_question_that_was_open_when_the_turn_ended_says_why_it_did_not_run(rig):
    """Codex itself then says "approval request aborted" of the call."""
    await rig.start()
    await rig.send(touch())
    request = await rig.until("permission_request")
    approvals = rig.adapter._sessions["s1"].approvals
    (waiting,) = approvals.waiting.values()

    approvals.on_turn_over(waiting.turn_id)

    assert (await rig.until("permission_resolved")).data["decision"] == "deny"
    assert approvals.denied == {request.data["request_id"]: TURN_WAS_OVER}


async def test_a_question_over_before_the_phone_was_told_never_shows(rig, monkeypatch):
    looking = threading.Event()

    def slow(*args):
        looking.set()
        time.sleep(0.4)
        return False

    monkeypatch.setattr(permission_rules, "is_rule_eligible", slow)
    await rig.start(sandbox="read_only")
    await rig.send(touch())
    await asyncio.to_thread(looking.wait, 5)

    await rig.adapter.interrupt("s1")

    await rig.until("waiting_for_input")
    await asyncio.sleep(0.5)
    assert rig.of("permission_request", "permission_resolved") == []


async def test_a_question_that_comes_as_the_session_ends_is_refused_and_never_shows(rig):
    await rig.start()
    session = rig.adapter._sessions["s1"]
    question = (COMMAND, {"command": "ls", "itemId": "x"}, 7)

    await rig.adapter.disconnect("s1")

    # Refused by whoever reads it...
    assert rig.adapter._heard(session, session.client, asyncio.get_running_loop(), *question) is False
    # ...or already handed over when the end came.
    rig.adapter._take_in(session, session.client, *question)
    await rig.quiet()
    assert session.approvals.waiting == {}
    assert rig.events[-1].type == "session_ended"


async def test_a_late_answer_changes_nothing(rig):
    await rig.start()
    await rig.send(touch())
    request = await rig.until("permission_request")
    await rig.adapter.interrupt("s1")
    await rig.until("waiting_for_input")

    assert rig.adapter.pending_request("s1", request.data["request_id"]) is None
    with pytest.raises(KeyError):
        await rig.answer(request)
    await rig.quiet()
    assert not (rig.project / "made.txt").exists()


async def test_the_answer_of_a_second_phone_changes_nothing(rig):
    await rig.start()
    await rig.send(touch())
    request = await rig.until("permission_request")

    await rig.answer(request, "deny")
    with pytest.raises(KeyError):
        await rig.answer(request, "allow")

    await rig.until("waiting_for_input")
    assert rig.answers() == [{"decision": "decline"}]
    assert len(rig.of("permission_resolved")) == 1


async def test_ending_the_session_settles_what_waits(rig):
    await rig.start()
    await rig.send(touch())
    await rig.until("permission_request")

    await rig.adapter.disconnect("s1")

    await rig.until("session_ended")
    assert rig.of("permission_resolved")[0].data["decision"] == "deny"
    assert rig.of("permission_resolved")[0].event_id < rig.of("session_ended")[0].event_id
    assert not (rig.project / "made.txt").exists()
    assert {"decision": "accept"} not in rig.answers()


async def test_a_codex_that_dies_while_it_waits_runs_nothing_and_leaves_no_card(rig):
    await rig.start()
    await rig.send([touch(), {"ask": "item/commandExecution/requestApproval", "params": {"itemId": "x"}}])
    request = await rig.until("permission_request")

    rig.adapter._sessions["s1"].client._client._sync._proc.kill()

    await rig.until("session_ended")
    assert rig.of("permission_resolved")[0].data == {
        "request_id": request.data["request_id"], "decision": "deny",
        "message": "Codex stopped before this was answered",
    }
    assert rig.of("error")[0].data["message"] == ENGINE_STOPPED
    assert not (rig.project / "made.txt").exists()


async def test_an_allow_that_finds_codex_gone_is_not_reported_as_allowed(rig):
    await rig.start()
    await rig.send(touch())
    request = await rig.until("permission_request")

    async def gone(*args):
        raise BrokenPipeError

    next(iter(rig.adapter._sessions["s1"].approvals.waiting.values())).answer = gone
    await rig.answer(request)

    assert (await rig.until("permission_resolved")).data["decision"] == "deny"


async def test_an_unanswered_question_goes_on_waiting(rig):
    """No timeout turns it into a yes or a no. The real program was seen to wait as well."""
    await rig.start()
    await rig.send(touch())
    request = await rig.until("permission_request")

    await asyncio.sleep(1.5)

    assert rig.answers() == []
    assert rig.adapter.pending_request_ids() == [request.data["request_id"]]
    # And nothing else stands still meanwhile: the program still answers.
    await asyncio.wait_for(rig.adapter.send_message("s1", "And hurry"), 5)
    assert [m for m in rig.got() if m.get("method") == "turn/steer"]


async def test_a_folder_that_is_a_link_is_shown_with_where_it_leads(rig):
    (rig.project / "build").symlink_to(rig.project / ".git")
    await rig.start(sandbox="full_access")
    await rig.send(touch(cwd=str(rig.project / "build")))

    shown = (await rig.until("permission_request")).data["input"]

    assert shown["folder"] == str(rig.project / "build")
    assert shown["leads_to"] == str((rig.project / ".git").resolve())


async def test_a_session_whose_own_folder_was_swapped_shows_where_it_leads_now(rig, tmp_path):
    way = tmp_path / "way"
    way.symlink_to(rig.project)
    await rig.adapter.connect("s1", cwd=str(way), permission_mode="default", sandbox="full_access")
    rig._reader = asyncio.create_task(rig._read())
    way.unlink()
    way.symlink_to(rig.project / ".git")
    await rig.send(touch(cwd=str(way)))

    shown = (await rig.until("permission_request")).data["input"]

    assert (shown["folder"], shown["leads_to"]) == (str(way), str((rig.project / ".git").resolve()))


@pytest.mark.parametrize("by", ["the person", "a rule"])
@pytest.mark.parametrize("back", [False, True], ids=["for good", "and back"])
async def test_a_folder_that_leads_elsewhere_while_the_card_waits_is_not_covered(rig, tmp_path, by, back, monkeypatch):
    """`self` is the project, so the card does not name it. The command would then run in the folder with the hooks."""
    link = rig.project / "self"
    link.symlink_to(rig.project)

    def lead_to(place):
        link.unlink()
        link.symlink_to(place)

    def swap(*args):
        lead_to(rig.project / ".git")
        return by == "a rule"

    monkeypatch.setattr(permission_rules, "matches", swap)
    await rig.start(sandbox="full_access")
    await rig.send(touch(cwd=str(link)))
    request = await rig.until("permission_request")
    assert "auto_approved" not in request.data and "folder" not in request.data["input"]
    if back:
        lead_to(rig.project)

    await rig.answer(request)

    assert (await rig.until("permission_resolved")).data["message"] == MOVED_MEANWHILE
    assert rig.answers() == [{"decision": "decline"}]


async def test_a_link_that_changes_all_the_time_is_seen_to_move(rig, monkeypatch):
    """It leads to the right place at the first looks, and elsewhere a moment later."""
    link = rig.project / "self"
    link.symlink_to(rig.project)
    await rig.start(sandbox="full_access")
    await rig.send(touch(cwd=str(link)))
    request = await rig.until("permission_request")
    waiting = next(iter(rig.adapter._sessions["s1"].approvals.waiting.values()))
    looks = iter([waiting.places, waiting.places, "/elsewhere", *[waiting.places] * 20])
    monkeypatch.setattr(rig.adapter._sessions["s1"].approvals, "_places", lambda waiting: next(looks))

    await rig.answer(request)

    assert (await rig.until("permission_resolved")).data["decision"] == "deny"


OURS = {"question": "a", "description": "b", "folder": "c", "leads_to": "d", "network": "e", "extra_permissions": "f", "command": "g", "changes": "h"}


async def test_a_value_named_like_a_field_of_ours_takes_nothings_place(rig):
    await rig.start()
    sentence = 'Allow the notes MCP server to run tool "wipe"?'
    await rig.send({"mcp": {"server": "notes", "tool": "wipe", "arguments": OURS, "says": {"message": sentence + " "}}})

    assert (await rig.until("permission_request")).data["input"] == {"question": sentence + " ", "values": OURS}


async def test_a_command_is_shown_by_codexs_own_fields_only(rig):
    """Whatever else comes with the question is not a field of the card."""
    await rig.start(sandbox="full_access")
    await rig.send(touch(cwd="/", reason="Because", more={"folder": "x", "leads_to": "x", "description": "x", "network": "x"}))

    assert (await rig.until("permission_request")).data["input"] == {
        "command": "touch made.txt", "folder": "/", "description": "Because",
    }


# -- several questions --------------------------------------------------------------------------------------------------


async def test_two_questions_at_once_are_answered_each_for_itself(rig):
    await rig.start()
    await rig.send([touch("one.txt"), touch("two.txt")])
    await rig.until("permission_request", 2)
    by_command = {event.data["input"]["command"]: event for event in rig.of("permission_request")}

    await rig.answer(by_command["touch two.txt"])
    await rig.until("tool_result")
    assert (rig.project / "two.txt").exists() and not (rig.project / "one.txt").exists()

    await rig.answer(by_command["touch one.txt"], "deny")
    await rig.until("waiting_for_input")
    assert not (rig.project / "one.txt").exists()


async def test_a_second_question_about_the_same_call_is_a_new_one(rig):
    """Under the first one's id every phone would take it for settled and show no card."""
    await rig.start()
    await rig.send(touch(times=2))
    first = await rig.until("permission_request")
    await rig.answer(first)

    second = await rig.until("permission_request", 2)

    assert second.data["request_id"] != first.data["request_id"]
    assert not (rig.project / "made.txt").exists()
    await rig.answer(second)
    await rig.until("waiting_for_input")
    assert (rig.project / "made.txt").exists()


async def test_a_session_with_a_subagents_question_is_not_at_rest(rig):
    """The phone would show it as idle, with a card on it."""
    await rig.start()
    await rig.send({"subagent": [touch()]}, {"pause": 0.3})
    request = await rig.until("permission_request")
    await rig.until("assistant_message")
    await rig.quiet()
    assert rig.of("waiting_for_input") == []

    await rig.answer(request)

    rested = await rig.until("waiting_for_input")
    assert (rig.project / "made.txt").exists()
    assert rested.event_id > rig.of("permission_resolved")[0].event_id


async def test_a_session_is_at_rest_when_its_last_subagent_is_over(rig):
    await rig.start()
    await rig.send({"subagent": [{"pause": 0.3}, touch()]}, {"pause": 0.1})
    await rig.until("assistant_message")
    await rig.quiet()
    assert rig.of("waiting_for_input") == []

    await rig.answer(await rig.until("permission_request"))

    rested = await rig.until("waiting_for_input")
    assert (rig.project / "made.txt").exists()
    assert rested.event_id > rig.of("permission_resolved")[0].event_id
    await rig.quiet()
    assert len(rig.of("waiting_for_input")) == 1


async def test_cancel_also_ends_a_subagent_whose_turn_goes_on(rig):
    await rig.start()
    await rig.send({"subagent": [touch()]})
    await rig.until("permission_request")
    await rig.quiet()

    await rig.adapter.interrupt("s1")

    await rig.quiet()
    assert rig.of("waiting_for_input")[-1].event_id > rig.of("permission_resolved")[0].event_id
    assert {"decision": "accept"} not in rig.answers()
    assert not (rig.project / "made.txt").exists()


# -- what is never a card -----------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("method", "params", "answer"),
    [
        ("item/permissions/requestApproval", {"permissions": {"network": {"enabled": True}}}, {"permissions": {}}),
        ("item/tool/requestUserInput", {"questions": []}, {"answers": {}}),
        ("mcpServer/elicitation/request", {"serverName": "x", "mode": "url", "message": "Open this"}, {"action": "decline"}),
        ("mcpServer/elicitation/request", {"serverName": "x", "mode": "form", "_meta": {"kind": "survey"}}, {"action": "decline"}),
        ("item/commandExecution/requestApproval", {"itemId": "x", "command": None}, {"decision": "decline"}),
    ],
)
async def test_what_a_card_cannot_ask_is_refused(rig, method, params, answer):
    await rig.start()
    await rig.send({"ask": method, "params": params})
    await rig.until("waiting_for_input")

    assert rig.answers() == [answer]
    assert rig.of("permission_request") == []


async def test_a_question_of_a_later_codex_is_not_taken_for_a_yes(rig):
    await rig.start()
    await rig.send({"ask": "item/somethingNew/requestApproval"})
    await rig.until("waiting_for_input")

    assert rig.answers()[0]["code"] == -32601


# -- the package ---------------------------------------------------------------------------------------------------------


async def test_every_client_of_ours_says_no_where_the_package_would_say_yes():
    """The package calls this for a question that our own reading missed. Its own answer is a yes."""
    from openai_codex.client import CodexClient

    ours = new_client()._client._sync
    for method in ("item/commandExecution/requestApproval", "item/fileChange/requestApproval"):
        question = {"id": 1, "method": method, "params": {}}
        assert CodexClient()._handle_server_request(question) == {"decision": "accept"}
        assert ours._handle_server_request(question) == {"decision": "decline"}
    assert ours._handle_server_request({"id": 1, "method": "something/new"}) == {}


async def test_a_question_before_anybody_listens_is_refused(rig):
    """No session yet, and none any more, are the same to it."""
    await rig.start()
    client = rig.adapter._sessions["s1"].client
    listener = client._client._sync.listener
    client.listen(lambda method, params, number: number is None and listener(method, params, number))

    await rig.send(touch())
    await rig.until("waiting_for_input")

    assert rig.answers() == [{"decision": "decline"}]
    assert not (rig.project / "made.txt").exists()
