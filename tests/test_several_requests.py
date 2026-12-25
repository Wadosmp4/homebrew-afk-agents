"""With several requests waiting, an answer from the phone settles the one it names and leaves the others waiting."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
from claude_agent_sdk import PermissionResultAllow, PermissionResultDeny, ToolPermissionContext

from companion.actions.sessions import on_respond_to_permission
from companion.adapters.sdk_adapter import SDKAdapter
from companion.tests.test_sdk_adapter import FakeSDKClient

SESSION = "session-1"


@pytest.fixture
async def asking(tmp_path):
    """A session whose Claude waits on two commands at once, asked about in this order."""
    clients = []

    def factory(options):
        clients.append(FakeSDKClient(options))
        return clients[-1]

    adapter = SDKAdapter(client_factory=factory, permission_rules_path=str(tmp_path / "rules.db"))
    await adapter.connect(SESSION, cwd=str(tmp_path))

    def ask(request_id: str, command: str) -> asyncio.Task:
        context = ToolPermissionContext(tool_use_id=request_id)
        return asyncio.create_task(clients[0].options.can_use_tool("Bash", {"command": command}, context))

    waiting = {"first": ask("first", "rm -rf build"), "second": ask("second", "npm test")}
    async with asyncio.timeout(5):
        while adapter.pending_request_ids() != ["first", "second"]:
            await asyncio.sleep(0.01)
    yield adapter, waiting
    await adapter.disconnect(SESSION)


async def _answer(adapter, request_id: str, decision: str) -> None:
    action = {"kind": "respond_to_permission", "request_id": request_id, "decision": decision}
    await on_respond_to_permission(SimpleNamespace(permission_rules_path=None), adapter, SESSION, action)


async def test_allowing_the_newer_request_does_not_let_the_older_one_run(asking):
    adapter, waiting = asking

    await _answer(adapter, "second", "allow")

    assert isinstance(await asyncio.wait_for(waiting["second"], timeout=5), PermissionResultAllow)
    assert adapter.pending_request_ids() == ["first"]
    assert not waiting["first"].done()


async def test_each_request_gets_its_own_answer(asking):
    adapter, waiting = asking

    await _answer(adapter, "second", "deny")
    await _answer(adapter, "first", "allow")

    assert isinstance(await asyncio.wait_for(waiting["second"], timeout=5), PermissionResultDeny)
    assert isinstance(await asyncio.wait_for(waiting["first"], timeout=5), PermissionResultAllow)
