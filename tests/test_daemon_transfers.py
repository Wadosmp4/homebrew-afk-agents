"""How the daemon routes `transfer` messages, logs what it can't parse, and keeps the attachments folder swept."""
from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
import os
import time
import uuid

import pytest

from companion import session_registry
from companion.attachments import CHUNK_BYTES
from companion.config import CompanionConfig
from companion.daemon import CompanionDaemon


class _FakeAdapter:
    socket_path = "/tmp/no-such.sock"

    def discover_sessions(self):
        return ["sess-1"]

    def get_cwd(self, session_id):
        return "/tmp/project"

    def is_active(self, session_id):
        return True

    def get_agent(self, session_id):
        return None

    async def start(self):
        pass

    async def stop(self):
        pass

    async def disconnect_all(self):
        pass


class _QueueWs:
    """Stands in for the relay socket: yields what a test feeds it and records what the daemon sends."""

    def __init__(self):
        self.inbound: asyncio.Queue = asyncio.Queue()
        self.sent: list[dict] = []
        self.sent_event = asyncio.Event()

    def __aiter__(self):
        return self

    async def __anext__(self):
        raw = await self.inbound.get()
        if raw is None:
            raise StopAsyncIteration
        return raw

    async def send(self, message):
        self.sent.append(json.loads(message))
        self.sent_event.set()


def _daemon(tmp_path, **kw) -> CompanionDaemon:
    config = CompanionConfig(
        relay_url="ws://127.0.0.1:1/ws/companion",
        device_token="dev-token",
        reconnect_initial_delay=0.01,
        reconnect_max_delay=0.05,
    )
    return CompanionDaemon(
        config,
        sdk_adapter=kw.pop("sdk_adapter", _FakeAdapter()),
        observe_adapter=_FakeAdapter(),
        codex_adapter=_FakeAdapter(),
        recents_path=str(tmp_path / "recent_projects.json"),
        config_path=str(tmp_path / "companion_config.json"),
        session_registry_path=str(tmp_path / "session_registry.db"),
        # AF_UNIX paths are capped near 104 bytes on macOS, and pytest's tmp_path is longer.
        status_socket_path=f"/tmp/rc-xfer-{uuid.uuid4().hex[:8]}.sock",
        **kw,
    )


def test_the_hello_lists_attachments_among_the_capabilities(tmp_path):
    assert "attachments" in _daemon(tmp_path)._hello()["capabilities"]


def test_the_attachments_folder_defaults_to_beside_the_config_file(tmp_path):
    assert _daemon(tmp_path).attachments.root == tmp_path / "attachments"
    assert _daemon(tmp_path, attachments_root=str(tmp_path / "elsewhere")).attachments.root == tmp_path / "elsewhere"


def test_claude_sessions_get_the_attachments_folder_of_this_daemon(tmp_path):
    from companion.adapters.sdk_adapter import SDKAdapter

    daemon = _daemon(tmp_path, sdk_adapter=None)
    assert isinstance(daemon.sdk_adapter, SDKAdapter)
    assert daemon.sdk_adapter.session_attachments_dir == daemon.attachments.ensure_session_dirs


async def test_transfer_messages_are_handled_in_order_and_answered_to_the_sending_phone(tmp_path, monkeypatch):
    daemon = _daemon(tmp_path)

    async def no_actions(ws, action):
        raise AssertionError("a transfer must not go through action dispatch")

    monkeypatch.setattr(daemon, "_handle_action", no_actions)
    payload = bytes(range(256)) * (CHUNK_BYTES // 256) * 3
    ws = _QueueWs()
    loop_task = asyncio.create_task(daemon._receive_loop(ws))

    def feed(transfer):
        ws.inbound.put_nowait(json.dumps({"type": "transfer", "from_device_id": "phone-7", "transfer": transfer}))

    feed(
        {
            "kind": "offer",
            "transfer_id": "d1",
            "session_id": "sess-1",
            "name": "clip.mov",
            "mime": "video/quicktime",
            "size": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
            "role": "file",
        }
    )
    for index in range(3):
        start = index * CHUNK_BYTES
        feed(
            {
                "kind": "chunk",
                "transfer_id": "d1",
                "offset": start,
                "data": base64.b64encode(payload[start : start + CHUNK_BYTES]).decode(),
            }
        )

    async def until_complete():
        while not any(m["transfer"]["kind"] == "complete" for m in ws.sent):
            ws.sent_event.clear()
            await ws.sent_event.wait()

    await asyncio.wait_for(until_complete(), timeout=10)
    ws.inbound.put_nowait(None)
    await asyncio.wait_for(loop_task, timeout=5)

    assert all(
        m["type"] == "transfer" and m["token"] == "dev-token" and m["device_id"] == "phone-7" for m in ws.sent
    )
    assert [m["transfer"]["kind"] for m in ws.sent] == ["accept", "chunk_ack", "chunk_ack", "chunk_ack", "complete"]
    assert daemon.attachments.lookup_incoming("sess-1", "d1").path.read_bytes() == payload


async def test_an_offer_for_a_session_this_computer_does_not_know_is_refused(tmp_path):
    daemon = _daemon(tmp_path)
    ws = _QueueWs()
    loop_task = asyncio.create_task(daemon._receive_loop(ws))
    ws.inbound.put_nowait(
        json.dumps(
            {
                "type": "transfer",
                "from_device_id": "phone-7",
                "transfer": {
                    "kind": "offer",
                    "transfer_id": "u1",
                    "session_id": "never-seen",
                    "name": "a.txt",
                    "mime": "text/plain",
                    "size": 1,
                    "sha256": "a" * 64,
                    "role": "file",
                },
            }
        )
    )
    await asyncio.wait_for(ws.sent_event.wait(), timeout=5)
    ws.inbound.put_nowait(None)
    await asyncio.wait_for(loop_task, timeout=5)
    assert ws.sent[0]["transfer"] == {"kind": "reject", "transfer_id": "u1", "reason": "unknown_session"}


@pytest.mark.parametrize("ended", [False, True])
async def test_an_offer_for_a_registered_session_is_accepted_unless_it_ended(tmp_path, ended):
    daemon = _daemon(tmp_path)
    session_registry.upsert_session(
        "sess-9", cwd=str(tmp_path), model=None, permission_mode=None, path=daemon.session_registry_path
    )
    if ended:
        session_registry.mark_session_ended("sess-9", path=daemon.session_registry_path)
    ws = _QueueWs()
    loop_task = asyncio.create_task(daemon._receive_loop(ws))
    ws.inbound.put_nowait(
        json.dumps(
            {
                "type": "transfer",
                "from_device_id": "phone-7",
                "transfer": {
                    "kind": "offer",
                    "transfer_id": "u2",
                    "session_id": "sess-9",
                    "name": "a.txt",
                    "mime": "text/plain",
                    "size": 1,
                    "sha256": "a" * 64,
                    "role": "file",
                },
            }
        )
    )
    await asyncio.wait_for(ws.sent_event.wait(), timeout=5)
    ws.inbound.put_nowait(None)
    await asyncio.wait_for(loop_task, timeout=5)
    if ended:
        assert ws.sent[0]["transfer"] == {"kind": "reject", "transfer_id": "u2", "reason": "unknown_session"}
    else:
        assert ws.sent[0]["transfer"]["kind"] == "accept"


async def test_an_unparsable_message_is_logged_by_length_only(tmp_path, caplog):
    daemon = _daemon(tmp_path)
    ws = _QueueWs()
    secret = '{"type": "transfer", "transfer": {"data": "TOPSECRETBYTES' + "A" * 50
    ws.inbound.put_nowait(secret)
    ws.inbound.put_nowait(None)
    with caplog.at_level(logging.DEBUG):
        await asyncio.wait_for(daemon._receive_loop(ws), timeout=5)
    messages = [r.getMessage() for r in caplog.records]
    assert any(str(len(secret)) in m for m in messages)
    assert all("TOPSECRET" not in m for m in messages)


async def test_the_sweep_runs_when_the_daemon_starts(tmp_path):
    daemon = _daemon(tmp_path)
    old = daemon.attachments.incoming_dir("sess-1") / "x-old.png"
    old.parent.mkdir(parents=True)
    old.write_bytes(b"x")
    when = time.time() - 8 * 24 * 3600
    os.utime(old, (when, when))

    task = asyncio.create_task(daemon.run())

    async def until_swept():
        while old.exists():
            await asyncio.sleep(0.01)

    try:
        await asyncio.wait_for(until_swept(), timeout=5)
    finally:
        daemon.stop()
        await asyncio.wait_for(task, timeout=5)
    assert daemon._sweep_task is None or daemon._sweep_task.done()


def test_the_relay_connection_takes_the_largest_transfer_message_the_relay_forwards():
    from companion.daemon import RELAY_MESSAGE_MAX_BYTES
    from relay.protocol import MAX_TRANSFER_DATA_CHARS

    envelope = json.dumps(
        {
            "type": "transfer",
            "from_device_id": "f" * 64,
            "transfer": {"kind": "chunk", "transfer_id": "t" * 64, "offset": 100 * 1024 * 1024, "data": ""},
        }
    )
    assert MAX_TRANSFER_DATA_CHARS + len(envelope) < RELAY_MESSAGE_MAX_BYTES


async def test_a_transfer_refused_for_the_plan_is_logged_as_a_plan_limit(tmp_path, caplog):
    daemon = _daemon(tmp_path)
    ws = _QueueWs()
    caplog.set_level(logging.INFO, logger="companion.attachments")
    loop_task = asyncio.create_task(daemon._receive_loop(ws))
    ws.inbound.put_nowait(
        json.dumps(
            {
                "type": "transfer_error",
                "transfer_id": "o1",
                "detail": "plan_limit",
                "limit": "attachment_bytes",
                "limit_bytes": 10485760,
                "from_device_id": "phone-7",
            }
        )
    )
    ws.inbound.put_nowait(None)
    await asyncio.wait_for(loop_task, timeout=5)
    assert "plan limit (attachment_bytes)" in caplog.text
    assert ws.sent == []
