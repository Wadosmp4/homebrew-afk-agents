"""A small Unix socket that says how the running companion is: how many sessions it considers active, which `afk-agents
precheck` and `afk-agents update` ask before a restart, and whether it is connected, for `afk-agents status`."""
from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import stat
from typing import Any, Awaitable, Callable, Optional

from . import private_files

logger = logging.getLogger(__name__)


class StatusSocketServer:
    """Owns the socket's whole life. `count_active_sessions` returns the current number, `describe_link` what is known of the
    connection to the relay."""

    def __init__(
        self,
        socket_path: str,
        count_active_sessions: Callable[[], Awaitable[int]],
        describe_link: Callable[[], dict[str, Any]] = dict,
    ) -> None:
        self.socket_path = socket_path
        self._describe_link = describe_link
        self._count_active_sessions = count_active_sessions
        self._server: Optional[asyncio.AbstractServer] = None
        # The socket this object has made, when it has made one.
        self._made: Optional[tuple[int, int]] = None

    async def start(self) -> None:
        """Removes a socket that a crashed run left, then listens on one that only this user can open."""
        private_files.make_folder(os.path.dirname(self.socket_path))
        if os.path.exists(self.socket_path):
            os.remove(self.socket_path)
        self._server = await asyncio.start_unix_server(self._handle_connection, path=self.socket_path)
        self._made = private_files.mark_of(self.socket_path)
        os.chmod(self.socket_path, stat.S_IRUSR | stat.S_IWUSR)

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
        private_files.remove_own(self.socket_path, self._made)

    async def _handle_connection(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        """There is only one answer, so it is given as soon as a client connects, without reading anything. It
        always answers: `error` says that the daemon is up but could not count, which the client must be able to tell
        from a daemon it cannot reach."""
        response: dict[str, Any] = {"active_sessions": None}
        try:
            response = {"active_sessions": await self._count_active_sessions()}
        except Exception as exc:
            logger.exception("status socket: failed to count active sessions")
            response = {"active_sessions": None, "error": str(exc) or exc.__class__.__name__}
        finally:
            response["link"] = self._describe_link()
            writer.write(json.dumps(response).encode("utf-8") + b"\n")
            with contextlib.suppress(Exception):
                await writer.drain()
            writer.close()
