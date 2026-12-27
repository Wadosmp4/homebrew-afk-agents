"""Asks as companion/hook_bridge.py does when Claude Code puts a question to the person."""
from __future__ import annotations

import asyncio
import json
from typing import Any, Optional
from uuid import uuid4


async def ask(
    socket_path: str, session_id: str, tool: str = "Bash", tool_input: Any = None, cards: Optional[list] = None, **more: Any
) -> Optional[dict]:
    """The companion's answer. None when it hangs up without one. `cards` gets the ids the phone was told of it by."""
    reader, writer = await asyncio.open_unix_connection(socket_path)
    question = {
        "session_id": session_id, "tool_name": tool, "tool_input": {"command": "npm test"} if tool_input is None else tool_input,
        "id": uuid4().hex, "client": "cli", "pid": None, "waits": True, "again": False, "age": 0.0, **more,
    }
    try:
        writer.write(json.dumps(question).encode() + b"\n")
        while line := await asyncio.wait_for(reader.readline(), 10):
            said = json.loads(line)
            if "card" not in said:
                return said
            if cards is not None:
                cards.append(said["card"])
        return None
    finally:
        writer.close()


def decided(answer: Optional[dict]) -> Optional[str]:
    """ "allow" or "deny"; None for "nothing from us"."""
    return ((answer or {}).get("hookSpecificOutput") or {}).get("decision", {}).get("behavior")
