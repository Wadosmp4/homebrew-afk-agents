"""The program that Claude Code starts when it is about to ask for a permission or puts a question to the person, once
that was switched on (question_hook.py). It hands the question to the companion and prints the answer from the phone.

The person at the computer can answer the same question meanwhile, and nothing here may stand in their way. So every
failure ends without an answer, which leaves the question where it is, and so does this program when the companion is
not there. Claude Code stops it when the question is declined at the computer. When it is allowed there nobody stops it,
and the companion tells it to end.

Only the standard library, and few modules of it: Claude Code starts a process for every question.
"""
from __future__ import annotations

import json
import os
import select
import socket
import sys
import time
from typing import Any, Optional

# Where a person sits in front of the question. Everything else, such as `claude -p` in a script, would stand still
# until somebody looks at their phone.
_TERMINAL = "cli"
_WITH_A_PERSON = frozenset({_TERMINAL, "claude-vscode", "claude-desktop"})
# Nothing else is passed on: the hook's environment holds tokens, and its input more than a question.
_PASSED_ON = ("session_id", "transcript_path", "cwd", "tool_name", "tool_input", "agent_id")
_CONNECT_SECONDS = 2.0
# A companion that restarts, as for an update, gets the question again. One that stays away is not waited for.
_AWAY_SECONDS = 90.0
_RETRY_SECONDS = 0.5
_LOOK_UP_SECONDS = 5.0
_CARD = b'{"card": '


def read_unix_socket_response(
    socket_path: str, payload: Optional[bytes] = None, timeout: Optional[float] = None
) -> bytes:
    """Connects to a local Unix-domain socket, sends `payload` if there is one, and reads until the server closes its
    end. For `afk-agents precheck` (cli.py)."""
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        if timeout is not None:
            sock.settimeout(timeout)
        sock.connect(socket_path)
        if payload is not None:
            sock.sendall(payload)
            sock.shutdown(socket.SHUT_WR)
        response = b""
        while True:
            chunk = sock.recv(4096)
            if not chunk:
                break
            response += chunk
        return response


def question_from(hook_input: Any, environ: "os._Environ[str] | dict[str, str]") -> Optional[dict[str, Any]]:
    """What the companion is told, or None when the question is not for the phone."""
    client = environ.get("CLAUDE_CODE_ENTRYPOINT")
    if client not in _WITH_A_PERSON or not isinstance(hook_input, dict):
        return None
    # What a chat of an editor or the desktop app starts inherits its name. Newer versions of Claude Code say apart from it
    # whether somebody sits in front of this one.
    if environ.get("CLAUDE_CODE_SESSION_ATTENDED") == "0":
        return None
    question = {name: hook_input[name] for name in _PASSED_ON if hook_input.get(name) is not None}
    pid = environ.get("CLAUDE_PID", "")
    # In a terminal Claude Code shows a subagent's question only once its hooks have ended. The others stand there while
    # this waits.
    waits = not (client == _TERMINAL and "agent_id" in question)
    # Of this one question, also when it is asked again after a restart. The phone's answer names it.
    number = os.urandom(16).hex()
    return {**question, "id": number, "client": client, "pid": int(pid) if pid.isdigit() else None, "waits": waits}


def _connect(socket_path: str) -> socket.socket:
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        sock.settimeout(_CONNECT_SECONDS)
        sock.connect(socket_path)
    except OSError:
        sock.close()
        raise
    return sock


def _answer(sock: socket.socket, parent: int, asked: dict[str, Any]) -> Optional[bytes]:
    """The companion's answer, a line. None when the connection ends without one, or Claude Code has. Before it a line can
    say under which id the phone has the question: a companion that is asked again has to know."""
    said = b""
    while os.getppid() == parent:
        if not select.select([sock], [], [], _LOOK_UP_SECONDS)[0]:
            continue
        chunk = sock.recv(65536)
        if not chunk:
            break
        said += chunk
        while b"\n" in said:
            line, _, said = said.partition(b"\n")
            if not line.startswith(_CARD):
                return line + b"\n"
            asked["card"] = json.loads(line)["card"]
    return None


def ask(socket_path: str, question: dict[str, Any]) -> bytes:
    """The answer from the phone as Claude Code reads it, or nothing."""
    parent, began = os.getppid(), time.monotonic()
    gives_up_at = None
    while os.getppid() == parent:
        try:
            with _connect(socket_path) as sock:
                question.update(again=gives_up_at is not None, age=time.monotonic() - began)
                sock.sendall(json.dumps(question).encode("utf-8") + b"\n")
                if not question["waits"]:
                    return b""
                gives_up_at = time.monotonic() + _AWAY_SECONDS
                answer = _answer(sock, parent, question)
                if answer is not None:
                    return answer
        except OSError:
            if gives_up_at is None:
                return b""  # it was not there to begin with
        if gives_up_at is None or time.monotonic() > gives_up_at:
            return b""
        time.sleep(_RETRY_SECONDS)
    return b""


def main(argv: list[str]) -> int:
    try:
        # The bytes: read as text they would be taken for the terminal's own encoding, which need not be UTF-8.
        question = question_from(json.load(sys.stdin.buffer), os.environ)
        if question is not None:
            sys.stdout.write(ask(argv[1], question).decode("utf-8"))
    except Exception:  # noqa: BLE001 - whatever it is, the question stays at the computer and nothing is said there
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
