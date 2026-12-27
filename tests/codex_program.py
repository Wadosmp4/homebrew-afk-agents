"""A stand-in for Codex's own program (`codex app-server`, 0.147.0), run by the real `openai-codex` package.

Its messages, their fields and their order were copied from recordings of the real one against a local stand-in for the
model (test_codex_real_program.py asks the real one for the same). What the model would decide is in the message: a JSON
list of steps. A list inside it is asked at once. As in the real one,

- nobody is asked unless the person is the reviewer, and a turn keeps the settings it began with;
- what is allowed is run, and nothing else is: an answer that is no decision counts as a no;
- a Cancel ends the turn first and takes its questions back afterwards, and an answer that comes later is ignored;
- a command is the first of a process group of its own, and goes on after a Cancel (that is so with the newer models).

Every message it gets is written to the file named on the command line.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
from typing import Any

log = open(sys.argv[1], "a", buffering=1)
REFUSES_SETTINGS = "--refuses-settings" in sys.argv
KEEPS_WORDS_OUT = "--takes-no-words" in sys.argv
SLOW_TO_TAKE_BACK = "--slow-to-take-back" in sys.argv
NEVER_STOPS = "--never-stops" in sys.argv
READS_NOTHING = "--reads-nothing" in sys.argv
WORKS_ALONE = "--works-alone" in sys.argv
# As with the older models: a command is ended with its turn, but not what it had started apart.
ENDS_COMMANDS = "--ends-commands" in sys.argv
AT_ONCE = "--at-once" in sys.argv
# A thread nobody has written in is not kept.
NOTHING_KEPT = "--nothing-kept" in sys.argv
NO_SECOND_TIME = "--no-second-time" in sys.argv
DO_NOT_START = next((arg.partition("=")[2].split(",") for arg in sys.argv if arg.startswith("--does-not-start=")), [])
VERSION = next((arg.partition("=")[2] for arg in sys.argv if arg.startswith("--version=")), "0.147.0")
HAS = {arg.partition("=")[0]: json.loads(arg.partition("=")[2]) for arg in sys.argv if arg.startswith(("--servers=", "--hooks=", "--settings="))}
# The first program does not say which settings it goes by, and the ones after it do.
SAYS_NO_SETTINGS = "--no-settings-at-first" in sys.argv
SWITCHED_ON = [arg.partition("=")[2] for arg in sys.argv if arg.startswith("--with=")]
writing = threading.Lock()
numbers = iter(range(10_000))
settings = {"approvalPolicy": None, "approvalsReviewer": None}
answers: dict[Any, dict] = {}
answered = threading.Condition()
turns: dict[str, "Turn"] = {}


def second_time() -> bool:
    """Whether a program before this one started a thread. They write into the same file."""
    with open(sys.argv[1]) as before:
        return sum('"method": "initialize"' in line or '"method":"initialize"' in line for line in before) > 1


def say(message: dict) -> None:
    with writing:
        print(json.dumps(message), flush=True)


class Interrupted(Exception):
    pass


class Turn:
    def __init__(self, turn_id: str, thread_id: str, cwd: str) -> None:
        self.id, self.thread_id, self.cwd = turn_id, thread_id, cwd
        self.asks = settings["approvalsReviewer"] == "user"
        self.waiting: list[Any] = []
        self.program: subprocess.Popen | None = None
        self.over = False
        turns[turn_id] = self

    def tell(self, method: str, **params: Any) -> None:
        if not self.over:
            say({"method": method, "params": {"threadId": self.thread_id, "turnId": self.id, **params}})

    def ask(self, method: str, **params: Any) -> dict:
        number = next(numbers)
        self.waiting.append(number)
        say({"id": number, "method": method, "params": {"threadId": self.thread_id, "turnId": self.id, **params}})
        with answered:
            if not answered.wait_for(lambda: number in answers or self.over, params.get("gives_up")):
                answers[number] = {}
        if self.over:
            raise Interrupted
        self.waiting.remove(number)
        say({"method": "serverRequest/resolved", "params": {"threadId": self.thread_id, "requestId": number}})
        return answers[number]

    def may(self, method: str, **params: Any) -> str:
        """"yes", "no", or "failed" for an answer that is no decision."""
        if not self.asks:
            return "yes"
        answer = self.ask(method, **params).get("result", {})
        return {"accept": "yes", "decline": "no"}.get(answer.get("decision", answer.get("action")), "failed")

    def step(self, step: Any, name: str) -> None:
        if isinstance(step, list):
            together = [threading.Thread(target=self.guarded, args=(one, f"{name}-{i}")) for i, one in enumerate(step)]
            for thread in together:
                thread.start()
            for thread in together:
                thread.join()
            if self.over:
                raise Interrupted
        elif "command" in step:
            self.command(step, step.get("id", name))
        elif "changes" in step:
            self.changes(step, name)
        elif "mcp" in step:
            self.mcp(name, **step["mcp"])
        elif "subagent" in step:
            other = Turn(f"{self.id}-sub", "t-sub", self.cwd)
            threading.Thread(target=other.run, args=(step["subagent"],), daemon=True).start()
        elif "ask" in step:
            log.write(json.dumps({"got": self.ask(step["ask"], **step.get("params", {}))}) + "\n")
        elif "fails" in step:
            self.end("failed")
            raise Interrupted
        elif "pause" in step:
            time.sleep(step["pause"])
        elif "leaves" in step:
            # As a script of the newer models can: the turn ends, and the command goes on.
            item = {"type": "commandExecution", "id": name, "command": step["leaves"], "cwd": self.cwd, "status": "inProgress", "commandActions": []}
            about = {"threadId": self.thread_id, "turnId": self.id}
            say({"method": "item/started", "params": {**about, "startedAtMs": 1, "item": item}})
            program = subprocess.Popen(["/bin/sh", "-c", step["leaves"]], cwd=self.cwd, start_new_session=True)

            def over() -> None:
                program.wait()
                say({"method": "item/completed", "params": {**about, "completedAtMs": 1, "item": {**item, "status": "completed"}}})

            threading.Thread(target=over, daemon=True).start()
        elif "alone" in step:
            # The turn ends, and another one begins that nobody asked for.
            other = Turn(f"{self.id}-alone", self.thread_id, self.cwd)
            threading.Timer(0.2, other.run, args=(step["alone"],)).start()

    def guarded(self, step: Any, name: str) -> None:
        try:
            self.step(step, name)
        except Interrupted:
            pass

    def command(self, step: dict, item_id: str) -> None:
        script = step["command"]
        line = step.get("line") or "/bin/sh -c '" + script.replace("'", "'\"'\"'") + "'"
        cwd = step.get("cwd", self.cwd)
        item = {
            "type": "commandExecution", "id": item_id, "command": line, "cwd": cwd, "status": "inProgress",
            "commandActions": [{"type": "unknown", "command": script}], "aggregatedOutput": None, "exitCode": None,
        }
        self.tell("item/started", startedAtMs=1, item=item)
        said = "yes"
        for _ in range(step.get("times", 1)):
            said = self.may(
                "item/commandExecution/requestApproval",
                itemId=item_id, startedAtMs=1, reason=step.get("reason"), command=line, cwd=cwd,
                commandActions=item["commandActions"], availableDecisions=["accept", "cancel"], **step.get("more", {}),
            )
        if said == "yes":
            self.program = subprocess.Popen(["/bin/sh", "-c", script], cwd=cwd, stdout=subprocess.PIPE, text=True, start_new_session=True)
            said_there, _ = self.program.communicate()
            item.update(status="completed", aggregatedOutput=said_there, exitCode=self.program.returncode)
        else:
            item["status"] = "declined" if said == "no" else "failed"
        self.tell("item/completed", completedAtMs=1, item=item)

    def changes(self, step: dict, item_id: str) -> None:
        item = {"type": "fileChange", "id": item_id, "changes": step["changes"], "status": "inProgress"}
        self.tell("item/started", startedAtMs=1, item=item)
        said = self.may(
            "item/fileChange/requestApproval",
            itemId=step.get("asks_about", item_id), startedAtMs=1, reason=None, grantRoot=step.get("grantRoot"),
        )
        self.tell("item/completed", completedAtMs=1, item={**item, "status": "completed" if said == "yes" else "declined"})

    def mcp(
        self, item_id: str, server: str, tool: str, arguments: dict, unknown: bool = False, says: dict | None = None
    ) -> None:
        item = {
            "type": "mcpToolCall", "id": item_id, "server": server, "tool": tool, "status": "inProgress",
            "arguments": arguments, "result": None, "error": None,
        }
        self.tell("item/started", startedAtMs=1, item=item)
        said = self.may(
            "mcpServer/elicitation/request",
            mode="form", requestedSchema={"type": "object", "properties": {}},
            **{"serverName": server, "message": f'Allow the {server} MCP server to run tool "{tool}"?', **(says or {})},
            _meta={"codex_approval_kind": "mcp_tool_call", "tool_params": {"other": 1} if unknown else arguments},
        )
        if said == "yes":
            item.update(status="completed", result={"content": [{"type": "text", "text": "saved"}]})
        else:
            item.update(status="failed", error={"message": "user rejected MCP tool call"})
        self.tell("item/completed", completedAtMs=1, item=item)

    def reads(self, params: dict) -> None:
        if not READS_NOTHING:
            item = {"type": "userMessage", "id": f"{self.id}-user", "content": params["input"], "clientId": params.get("clientUserMessageId")}
            self.tell("item/completed", completedAtMs=1, item=item)

    def run(self, steps: list, params: dict | None = None) -> None:
        if not AT_ONCE:
            time.sleep(0.05)  # the model takes its time
        turn = {"id": self.id, "items": [], "status": "inProgress"}
        say({"method": "turn/started", "params": {"threadId": self.thread_id, "turn": turn}})
        if params is not None:
            self.reads(params)
        try:
            for i, step in enumerate(steps):
                self.step(step, f"{self.id}-call-{i}")
        except Interrupted:
            return
        reply = {"type": "agentMessage", "id": f"{self.id}-reply", "text": "done"}
        self.tell("item/completed", completedAtMs=1, item=reply)
        self.end("completed")

    def end(self, status: str) -> None:
        self.over = True
        say({"method": "turn/completed", "params": {"threadId": self.thread_id, "turn": {"id": self.id, "items": [], "status": status}}})

    def interrupt(self) -> None:
        if ENDS_COMMANDS and self.program is not None:
            os.killpg(self.program.pid, signal.SIGKILL)
        self.end("interrupted")
        if SLOW_TO_TAKE_BACK:
            time.sleep(0.5)
        for number in self.waiting:
            say({"method": "serverRequest/resolved", "params": {"threadId": self.thread_id, "requestId": number}})
        with answered:
            answered.notify_all()


def main() -> None:
    cwd = "/"
    for line in sys.stdin:
        log.write(line)
        message = json.loads(line)
        number, method, params = message.get("id"), message.get("method"), message.get("params") or {}
        if method is None:
            with answered:
                answers[number] = message
                answered.notify_all()
            continue
        if number is None:
            continue
        result: dict = {}
        turn = None
        if method == "initialize":
            result = {"userAgent": f"codex/{VERSION} (stand-in)"}
        elif method == "experimentalFeature/list":
            shown = [{"name": name, "stage": "stable", "enabled": True, "defaultEnabled": True} for name in ("hooks", *SWITCHED_ON)]
            result = {"data": shown, "nextCursor": None}
        elif method == "hooks/list":
            hooks = [
                {
                    "key": f"h{at}", "command": "true", "currentHash": "x", "displayOrder": at, "enabled": True, "handlerType": "command",
                    "isManaged": False, "source": "user", "sourcePath": "/hooks.json", "timeoutSec": 1, "trustStatus": "trusted", **hook,
                }
                for at, hook in enumerate(HAS.get("--hooks", []))
            ]
            result = {"data": [{"cwd": cwd, "errors": [], "warnings": [], "hooks": hooks}]}
        elif method == "thread/resume" and NOTHING_KEPT and params["threadId"] != "t2":
            say({"id": number, "error": {"code": -32600, "message": "no rollout found"}})
            continue
        elif method == "thread/resume" and NO_SECOND_TIME:
            say({"id": number, "error": {"code": -32603, "message": "the disk is full"}})
            continue
        elif method in ("thread/start", "thread/resume", "thread/fork"):
            settings.update(approvalPolicy=params["approvalPolicy"], approvalsReviewer=params["approvalsReviewer"])
            cwd = params.get("cwd") or cwd
            thread = {
                "id": params.get("threadId", "t2" if NOTHING_KEPT and second_time() else "t1"), "cliVersion": "0", "createdAt": 0, "updatedAt": 0, "cwd": cwd,
                "ephemeral": False, "preview": "", "modelProvider": "openai", "sessionId": "x", "source": "appServer",
                "status": {"type": "idle"}, "turns": [],
            }
            result = {**settings, "cwd": cwd, "model": "m", "modelProvider": "openai", "sandbox": {"type": "readOnly"}, "thread": thread}
        elif method == "config/read" and SAYS_NO_SETTINGS and not second_time():
            say({"id": number, "error": {"code": -32603, "message": "not now"}})
            continue
        elif method == "config/read":
            layer = {"name": {"type": "user", "file": "/config.toml"}, "version": "1", "config": HAS.get("--settings", {})}
            result = {"config": {"mcp_servers": HAS.get("--servers", {})}, "origins": {}, "layers": [layer]}
        elif method == "thread/settings/update":
            if REFUSES_SETTINGS:
                say({"id": number, "error": {"code": -32600, "message": "Invalid request: unknown variant"}})
                continue
            settings.update({key: value for key, value in params.items() if key in settings})
        elif method == "turn/start":
            turn = Turn(f"turn-{number[:8]}", params["threadId"], cwd)
            result = {"turn": {"id": turn.id, "items": [], "status": "inProgress"}}
        elif method == "thread/compact/start":
            threading.Thread(target=Turn(f"compact-{number[:8]}", params["threadId"], cwd).run, args=([{"pause": 0.2}],), daemon=True).start()
        elif method == "account/login/start":
            result = {"type": "apiKey"}
        elif method == "turn/steer" and KEEPS_WORDS_OUT:
            say({"id": number, "error": {"code": -32600, "message": "cannot steer"}})
            continue
        elif method == "turn/steer":
            result = {"turnId": params["expectedTurnId"]}
        say({"id": number, "result": result})
        for name in DO_NOT_START if method in ("thread/start", "thread/resume") else []:
            about = {"threadId": result["thread"]["id"], "name": name, "status": "failed", "error": "it ended", "failureReason": None}
            say({"method": "mcpServer/startupStatus/updated", "params": about})
        if method == "thread/resume" and WORKS_ALONE:
            threading.Thread(target=Turn(f"alone-{number[:8]}", params["threadId"], cwd).run, args=([{"pause": 5}],), daemon=True).start()
        elif method == "turn/steer":
            turns[params["expectedTurnId"]].reads(params)
        if turn is not None:
            text = params["input"][-1]["text"]
            steps = json.loads(text) if text.startswith("[") else []
            threading.Thread(target=turn.run, args=(steps, params), daemon=True).start()
        elif method == "turn/interrupt" and not NEVER_STOPS:
            time.sleep(0.01)
            turns[params["turnId"]].interrupt()


if __name__ == "__main__":
    main()
