"""Claude sending files to the phone: the `send_to_phone` tool, the `fetch_file` action and the sending side of a
transfer."""
from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
import json
import logging
import os
import time
import uuid

import pytest

from companion.adapters.events import Event
from companion.adapters.sdk_adapter import SDKAdapter
from companion.attachments import (
    CHUNK_BYTES,
    RETENTION_SECONDS,
    AttachmentStore,
    IncomingTransfers,
    OutgoingTransfers,
)
from companion.config import CompanionConfig
from companion.daemon import CompanionDaemon

from .test_sdk_adapter import FakeSDKClient

SESSION = "sess-1"
PHONE = "phone-7"


def _events(adapter: SDKAdapter, session_id: str = SESSION) -> list[Event]:
    queue = adapter._sessions[session_id].events
    out = []
    while not queue.empty():
        out.append(queue.get_nowait())
    return out


def _types(events) -> list[str]:
    return [e.type for e in events]


@pytest.fixture
def project(tmp_path):
    folder = tmp_path / "project"
    folder.mkdir()
    return folder


@pytest.fixture
def store(tmp_path):
    return AttachmentStore(tmp_path / "attachments")


@pytest.fixture
async def adapter(project, store):
    clients = []

    def factory(options):
        client = FakeSDKClient(options)
        clients.append(client)
        return client

    adapter = SDKAdapter(factory, session_attachments_dir=store.ensure_session_dirs, attachments=store)
    await adapter.connect(SESSION, cwd=str(project))
    adapter.clients = clients
    _events(adapter)  # session_started
    yield adapter
    await adapter.disconnect_all()


async def _send(adapter, path, caption=None):
    args = {"path": str(path)}
    if caption is not None:
        args["caption"] = caption
    return await adapter._sessions[SESSION].send_to_phone(args)


def _text(result) -> str:
    return "".join(block["text"] for block in result["content"])


# --- the tool ----------------------------------------------------------------------------------------------------


def test_the_session_gets_the_afk_server_and_only_its_tool_is_pre_allowed(adapter):
    options = adapter.clients[0].options
    assert options.allowed_tools == ["mcp__afk__send_to_phone"]
    assert options.mcp_servers["afk"]["type"] == "sdk"
    assert options.mcp_servers["afk"]["name"] == "afk"


@contextlib.asynccontextmanager
async def _mcp_client(server):
    """A real MCP client connected to the server in memory, so the test goes through the protocol rather than the
    server's handler table, whose shape differs between mcp 1.x and 2.x. The companion's pins allow both: 2.x has
    `mcp.client.Client`, 1.x only the in-memory session helper."""
    try:
        from mcp.client import Client
    except ImportError:
        from mcp.shared.memory import create_connected_server_and_client_session

        async with create_connected_server_and_client_session(server) as session:
            yield session
    else:
        async with Client(server) as client:
            yield client


async def test_the_tool_is_reachable_through_the_mcp_server(adapter, project):
    (project / "notes.txt").write_text("hello")
    server = adapter.clients[0].options.mcp_servers["afk"]["instance"]
    async with _mcp_client(server) as client:
        # Dumped in the protocol's own field names: mcp 2.x renamed the Python attributes (inputSchema -> input_schema).
        (send_tool,) = [tool.model_dump(by_alias=True) for tool in (await client.list_tools()).tools]
        result = (await client.call_tool("send_to_phone", {"path": "notes.txt"})).model_dump(by_alias=True)
    assert send_tool["name"] == "send_to_phone"
    assert set(send_tool["inputSchema"]["properties"]) == {"path", "caption"}
    assert send_tool["inputSchema"]["required"] == ["path"]
    assert "send" in send_tool["description"].lower() and "phone" in send_tool["description"].lower()
    assert result["isError"] is False
    assert _types(_events(adapter)) == ["file_offer"]


async def test_a_2_mb_file_inside_the_project_is_copied_and_offered_without_asking(adapter, project, store):
    payload = os.urandom(2 * 1024 * 1024)
    (project / "build.zip").write_bytes(payload)

    result = await _send(adapter, "build.zip", caption="the build")

    assert not result.get("is_error")
    assert "build.zip" in _text(result)
    events = _events(adapter)
    assert _types(events) == ["file_offer"]
    offer = events[0].data
    assert offer["name"] == "build.zip"
    assert offer["size"] == len(payload)
    assert offer["sha256"] == hashlib.sha256(payload).hexdigest()
    assert offer["mime"] == "application/zip"
    assert offer["caption"] == "the build"
    assert "path" not in offer and "data" not in offer
    kept = store.lookup_outgoing(SESSION, offer["offer_id"])
    assert kept is not None and kept.path.read_bytes() == payload


async def test_a_file_in_the_sessions_attachments_folder_needs_no_permission(adapter, store):
    received = store.incoming_dir(SESSION) / "abc-photo.jpg"
    received.write_bytes(b"\xff\xd8 jpeg")
    result = await _send(adapter, received)
    assert not result.get("is_error")
    assert _types(_events(adapter)) == ["file_offer"]


def test_file_offer_is_stored_by_the_relay_not_transient():
    event = Event(SESSION, 3, "file_offer", "2026-12-08T00:00:00+00:00", {"offer_id": "x"})
    assert "transient" not in event.to_dict()


async def _until_permission_request(adapter):
    session = adapter._sessions[SESSION]
    while not session.pending:
        await asyncio.sleep(0.01)
    events = _events(adapter)
    assert _types(events) == ["permission_request"]
    return events[0]


async def test_a_file_outside_the_project_asks_first_and_a_deny_sends_nothing(adapter, tmp_path, store):
    ssh = tmp_path / "home" / ".ssh"
    ssh.mkdir(parents=True)
    key = ssh / "id_rsa"
    key.write_text("-----BEGIN OPENSSH PRIVATE KEY-----")

    task = asyncio.create_task(_send(adapter, key))
    request = await asyncio.wait_for(_until_permission_request(adapter), timeout=5)
    assert request.data["tool"] == "send_to_phone"
    assert request.data["input"]["path"] == os.path.realpath(key)
    assert not any(store.outgoing_dir(SESSION).iterdir())

    await adapter.respond_to_permission(SESSION, request.data["request_id"], "deny")
    result = await asyncio.wait_for(task, timeout=5)

    assert "not sent" in _text(result).lower()
    assert _types(_events(adapter)) == ["permission_resolved"]
    assert not any(store.outgoing_dir(SESSION).iterdir())


async def test_a_file_outside_the_project_is_sent_once_allowed(adapter, tmp_path):
    outside = tmp_path / "Downloads" / "invoice.pdf"
    outside.parent.mkdir()
    outside.write_bytes(b"%PDF-1.7")

    task = asyncio.create_task(_send(adapter, outside))
    request = await asyncio.wait_for(_until_permission_request(adapter), timeout=5)
    await adapter.respond_to_permission(SESSION, request.data["request_id"], "allow")
    result = await asyncio.wait_for(task, timeout=5)

    assert not result.get("is_error")
    assert _types(_events(adapter)) == ["permission_resolved", "file_offer"]


async def test_a_symlink_in_the_project_pointing_outside_counts_as_outside(adapter, project, tmp_path):
    secret = tmp_path / "secret.txt"
    secret.write_text("secret")
    (project / "innocent.txt").symlink_to(secret)

    task = asyncio.create_task(_send(adapter, "innocent.txt"))
    request = await asyncio.wait_for(_until_permission_request(adapter), timeout=5)
    assert request.data["input"]["path"] == os.path.realpath(secret)
    await adapter.respond_to_permission(SESSION, request.data["request_id"], "deny")
    await asyncio.wait_for(task, timeout=5)


@pytest.mark.parametrize("which", ["missing", "folder", "too_large"])
async def test_a_missing_path_a_folder_or_a_120_mb_file_is_an_error_and_emits_nothing(adapter, project, store, which):
    target = project / which
    if which == "folder":
        target.mkdir()
    elif which == "too_large":
        with open(target, "wb") as f:
            f.truncate(120 * 1024 * 1024)  # sparse: no real disk use

    result = await _send(adapter, target)

    assert result["is_error"] is True
    assert _text(result)
    assert _events(adapter) == []
    assert not any(store.outgoing_dir(SESSION).iterdir())


# --- fetch_file ------------------------------------------------------------------------------------------------------


class _QueueWs:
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


def _daemon(tmp_path, adapter: SDKAdapter, store: AttachmentStore) -> CompanionDaemon:
    config = CompanionConfig(
        relay_url="ws://127.0.0.1:1/ws/companion",
        device_token="dev-token",
        reconnect_initial_delay=0.01,
        reconnect_max_delay=0.05,
    )
    return CompanionDaemon(
        config,
        sdk_adapter=adapter,
        recents_path=str(tmp_path / "recent_projects.json"),
        config_path=str(tmp_path / "companion_config.json"),
        session_registry_path=str(tmp_path / "session_registry.db"),
        status_socket_path=f"/tmp/rc-s2p-{uuid.uuid4().hex[:8]}.sock",
        attachments_root=str(store.root),
    )


class _Phone:
    """The phone's side of a download, played by the same receiver the computer uses for uploads, writing into its
    own folder."""

    def __init__(self, ws: _QueueWs, root):
        self.ws = ws
        self.store = AttachmentStore(root)
        self.receiver = IncomingTransfers(self.store)
        self.seen = 0
        self.task = asyncio.create_task(self._run())

    async def _run(self):
        while True:
            self.ws.sent_event.clear()
            while self.seen < len(self.ws.sent):
                message = self.ws.sent[self.seen]
                self.seen += 1
                if message.get("type") != "transfer":
                    continue
                assert message["device_id"] == PHONE
                for reply in await self.receiver.handle(message["transfer"]):
                    self.ws.inbound.put_nowait(
                        json.dumps({"type": "transfer", "from_device_id": PHONE, "transfer": reply})
                    )
            await self.ws.sent_event.wait()

    async def stop(self):
        self.task.cancel()
        try:
            await self.task
        except asyncio.CancelledError:
            pass


@pytest.fixture
async def wired(tmp_path, adapter, store):
    daemon = _daemon(tmp_path, adapter, store)
    ws = _QueueWs()
    daemon._active_ws = ws
    loop_task = asyncio.create_task(daemon._receive_loop(ws))
    yield daemon, ws
    ws.inbound.put_nowait(None)
    await asyncio.wait_for(loop_task, timeout=5)


async def _fetch(daemon, ws, offer_id, **extra):
    await daemon._dispatch_action(
        ws,
        {
            "kind": "fetch_file",
            "session_id": SESSION,
            "offer_id": offer_id,
            "requester_device_id": PHONE,
            "client_action_id": "ca-1",
            **extra,
        },
    )


def _rejections(adapter):
    return [e.data for e in _events(adapter) if e.type == "action_rejected"]


async def test_fetch_file_streams_an_offered_file_to_the_requester_and_records_the_delivery(
    wired, adapter, project, store, tmp_path, caplog
):
    daemon, ws = wired
    payload = os.urandom(CHUNK_BYTES * 5 + 123)
    (project / "report.bin").write_bytes(payload)
    await _send(adapter, "report.bin")
    (offer,) = [e.data for e in _events(adapter) if e.type == "file_offer"]
    phone = _Phone(ws, tmp_path / "phone")

    with caplog.at_level(logging.DEBUG):
        await _fetch(daemon, ws, offer["offer_id"])
        await asyncio.wait_for(_until_delivered(store, offer["offer_id"]), timeout=10)
    await phone.stop()

    got = phone.store.lookup_incoming(SESSION, offer["offer_id"])
    assert got is not None and got.path.read_bytes() == payload
    assert all(m["device_id"] == PHONE for m in ws.sent if m["type"] == "transfer")
    first = ws.sent[0]["transfer"]
    assert first == {
        "kind": "offer",
        "transfer_id": offer["offer_id"],
        "session_id": SESSION,
        "name": "report.bin",
        "mime": offer["mime"],
        "size": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "role": "file",
    }
    sample = base64.b64encode(payload[:CHUNK_BYTES]).decode()[:40]
    assert all(sample not in r.getMessage() for r in caplog.records)


async def _until_delivered(store, offer_id):
    while store.lookup_outgoing(SESSION, offer_id).delivered_at is None:
        await asyncio.sleep(0.01)


async def test_editing_the_source_after_the_offer_does_not_change_what_is_fetched(
    wired, adapter, project, store, tmp_path
):
    daemon, ws = wired
    source = project / "draft.txt"
    source.write_text("version one")
    await _send(adapter, source)
    (offer,) = [e.data for e in _events(adapter) if e.type == "file_offer"]
    source.write_text("version two, longer")
    phone = _Phone(ws, tmp_path / "phone")

    await _fetch(daemon, ws, offer["offer_id"])
    await asyncio.wait_for(_until_delivered(store, offer["offer_id"]), timeout=10)
    await phone.stop()

    assert phone.store.lookup_incoming(SESSION, offer["offer_id"]).path.read_text() == "version one"


@pytest.mark.parametrize("offer_id", ["never-offered", "../../etc/passwd", "/etc/passwd", "", None, 42])
async def test_fetch_file_for_an_id_never_offered_or_a_path_is_not_offered(wired, adapter, offer_id):
    daemon, ws = wired
    await _fetch(daemon, ws, offer_id)
    (rejected,) = _rejections(adapter)
    assert rejected["reason"] == "not_offered"
    assert rejected["client_action_id"] == "ca-1"
    assert not [m for m in ws.sent if m["type"] == "transfer"]


async def test_fetch_file_after_the_copy_was_swept_is_expired(wired, adapter, project, store):
    daemon, ws = wired
    (project / "old.txt").write_text("old")
    await _send(adapter, project / "old.txt")
    (offer,) = [e.data for e in _events(adapter) if e.type == "file_offer"]
    store.mark_delivered(SESSION, offer["offer_id"], at=time.time() - RETENTION_SECONDS - 60)
    store.sweep()
    assert store.lookup_outgoing(SESSION, offer["offer_id"]) is None

    await _fetch(daemon, ws, offer["offer_id"])

    (rejected,) = _rejections(adapter)
    assert rejected["reason"] == "expired"
    assert rejected["offer_id"] == offer["offer_id"]
    assert not [m for m in ws.sent if m["type"] == "transfer"]


async def _no_resume(session_id):
    raise AssertionError(f"a download tried to resume {session_id}")


async def test_fetch_file_from_a_session_that_is_not_running_streams_without_resuming_it(
    wired, adapter, project, store, tmp_path, monkeypatch
):
    daemon, ws = wired
    (project / "notes.txt").write_text("kept on disk")
    await _send(adapter, project / "notes.txt")
    (offer,) = [e.data for e in _events(adapter) if e.type == "file_offer"]
    await adapter.disconnect(SESSION)  # ended, or the computer restarted since
    monkeypatch.setattr(daemon, "_try_resume_sdk_session", _no_resume)
    phone = _Phone(ws, tmp_path / "phone")

    await _fetch(daemon, ws, offer["offer_id"])
    await asyncio.wait_for(_until_delivered(store, offer["offer_id"]), timeout=10)
    await phone.stop()

    assert phone.store.lookup_incoming(SESSION, offer["offer_id"]).path.read_text() == "kept on disk"
    assert not [m for m in ws.sent if m["type"] == "event" and m["event"]["type"] == "session_unavailable"]


async def test_fetch_file_refusal_for_a_session_that_is_not_running_still_reaches_the_phone(
    wired, adapter, monkeypatch
):
    daemon, ws = wired
    await adapter.disconnect(SESSION)
    monkeypatch.setattr(daemon, "_try_resume_sdk_session", _no_resume)

    await _fetch(daemon, ws, "never-offered")

    (event,) = [m["event"] for m in ws.sent if m["type"] == "event"]
    assert event["session_id"] == SESSION
    assert event["type"] == "action_rejected"
    assert event["data"] == {"reason": "not_offered", "offer_id": "never-offered", "client_action_id": "ca-1"}


async def test_fetch_file_with_an_invalid_session_id_is_ignored(wired, adapter):
    daemon, ws = wired
    await daemon._dispatch_action(
        ws, {"kind": "fetch_file", "session_id": "../etc", "offer_id": "o1", "requester_device_id": PHONE}
    )
    assert ws.sent == []
    assert _rejections(adapter) == []


# --- the sending side ------------------------------------------------------------------------------------------------


class _Recorder:
    def __init__(self):
        self.sent: list[tuple[str, dict]] = []

    async def __call__(self, device_id, transfer):
        self.sent.append((device_id, transfer))


@pytest.fixture
def offered(store, tmp_path):
    source = tmp_path / "big.bin"
    payload = os.urandom(CHUNK_BYTES * 10 + 7)
    source.write_bytes(payload)
    return store.save_outgoing(SESSION, source), payload


def _chunks(replies):
    return [r for r in replies if r["kind"] == "chunk"]


async def test_the_sender_keeps_at_most_four_chunks_unacked_and_starts_at_have_bytes(store, offered):
    file, payload = offered
    sender = OutgoingTransfers(store)
    send = _Recorder()
    await sender.start(file, PHONE, send)
    assert [(d, t["kind"]) for d, t in send.sent] == [(PHONE, "offer")]

    start = CHUNK_BYTES * 2
    replies = await sender.handle(PHONE, {"kind": "accept", "transfer_id": file.offer_id, "have_bytes": start})
    assert [c["offset"] for c in _chunks(replies)] == [start + i * CHUNK_BYTES for i in range(4)]
    assert base64.b64decode(replies[0]["data"]) == payload[start : start + CHUNK_BYTES]

    replies = await sender.handle(PHONE, {"kind": "chunk_ack", "transfer_id": file.offer_id, "offset": start + CHUNK_BYTES})
    assert [c["offset"] for c in _chunks(replies)] == [start + 4 * CHUNK_BYTES]


async def test_a_lower_ack_rewinds_and_resends_from_there_once(store, offered):
    file, payload = offered
    sender = OutgoingTransfers(store)
    await sender.start(file, PHONE, _Recorder())
    await sender.handle(PHONE, {"kind": "accept", "transfer_id": file.offer_id, "have_bytes": 0})
    ack = lambda offset: sender.handle(PHONE, {"kind": "chunk_ack", "transfer_id": file.offer_id, "offset": offset})

    # The phone lost the first chunk: it answers each of the four with the offset it holds, 0.
    resent = _chunks(await ack(0))
    assert [c["offset"] for c in resent] == [0]
    # The other three were sent from the wrong place; their answers must not rewind again.
    for _ in range(3):
        more = _chunks(await ack(0))
        assert all(c["offset"] > 0 for c in more)
        resent += more
    assert [c["offset"] for c in resent] == [i * CHUNK_BYTES for i in range(4)]
    assert [c["offset"] for c in _chunks(await ack(CHUNK_BYTES))] == [4 * CHUNK_BYTES]


async def test_a_transfer_error_or_a_failed_answer_stops_the_transfer(store, offered):
    file, _payload = offered
    sender = OutgoingTransfers(store)
    await sender.start(file, PHONE, _Recorder())
    await sender.handle(PHONE, {"kind": "accept", "transfer_id": file.offer_id, "have_bytes": 0})
    sender.on_transfer_error(file.offer_id, "peer_offline")
    assert await sender.handle(PHONE, {"kind": "chunk_ack", "transfer_id": file.offer_id, "offset": CHUNK_BYTES}) == []

    await sender.start(file, PHONE, _Recorder())
    await sender.handle(PHONE, {"kind": "failed", "transfer_id": file.offer_id, "reason": "hash_mismatch"})
    assert await sender.handle(PHONE, {"kind": "accept", "transfer_id": file.offer_id, "have_bytes": 0}) == []
    assert store.lookup_outgoing(SESSION, file.offer_id).delivered_at is None


async def test_answers_from_another_phone_are_ignored(store, offered):
    file, _payload = offered
    sender = OutgoingTransfers(store)
    await sender.start(file, PHONE, _Recorder())
    assert await sender.handle("other-phone", {"kind": "accept", "transfer_id": file.offer_id, "have_bytes": 0}) == []
    await sender.handle("other-phone", {"kind": "complete", "transfer_id": file.offer_id})
    assert store.lookup_outgoing(SESSION, file.offer_id).delivered_at is None


async def test_a_fetch_after_a_reconnect_resumes_from_what_the_phone_holds(store, offered):
    file, payload = offered
    sender = OutgoingTransfers(store)
    await sender.start(file, PHONE, _Recorder())
    await sender.handle(PHONE, {"kind": "accept", "transfer_id": file.offer_id, "have_bytes": 0})
    sender.forget_open()  # the connection to the relay dropped

    await sender.start(file, PHONE, _Recorder())
    replies = await sender.handle(
        PHONE, {"kind": "accept", "transfer_id": file.offer_id, "have_bytes": 3 * CHUNK_BYTES}
    )
    assert _chunks(replies)[0]["offset"] == 3 * CHUNK_BYTES
    await sender.handle(PHONE, {"kind": "complete", "transfer_id": file.offer_id})
    assert store.lookup_outgoing(SESSION, file.offer_id).delivered_at is not None
