"""The login is the first thing sent on a connection, so a redirect must end the connection before that."""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager

import pytest
import websockets

from companion.actions import relay_move
from companion.config import CompanionConfig
from companion.daemon import CompanionDaemon


@asynccontextmanager
async def _relay_that_sends_everyone_elsewhere(status: int):
    """Its address, and what reached the other one."""
    reached = []

    async def other(ws):
        reached.append(await ws.recv())

    async def moved(reader, writer):
        await reader.readuntil(b"\r\n\r\n")
        writer.write(f"HTTP/1.1 {status} Moved\r\nLocation: ws://127.0.0.1:{port}/ws/companion\r\n\r\n".encode())
        await writer.drain()
        writer.close()

    async with websockets.serve(other, "127.0.0.1", 0) as target:
        port = target.sockets[0].getsockname()[1]
        async with await asyncio.start_server(moved, "127.0.0.1", 0) as server:
            yield f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}/ws/companion", reached


@pytest.fixture
def daemon(tmp_path):
    config = CompanionConfig(relay_url="ws://127.0.0.1:1/ws/companion", device_token="tok-secret")
    return CompanionDaemon(config, config_path=str(tmp_path / "db"), status_socket_path=str(tmp_path / "s"))


@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
async def test_the_companion_does_not_follow_its_relay_to_another_address(daemon, status):
    async with _relay_that_sends_everyone_elsewhere(status) as (address, reached):
        daemon.config.relay_url = address
        # One the daemon takes for a connection that failed, and tries again.
        with pytest.raises(websockets.exceptions.WebSocketException):
            await asyncio.wait_for(daemon._connect_and_serve(), 5)
    assert reached == []


async def test_nor_does_the_trial_at_an_address_a_phone_names(daemon):
    async with _relay_that_sends_everyone_elsewhere(302) as (address, reached):
        assert await relay_move._try_login(daemon, address) == relay_move.UNREACHABLE
    assert reached == []
