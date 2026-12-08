"""The `send_message` action: attachments are resolved before anything reaches the agent."""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from companion.actions.sessions import SESSION_ACTIONS
from companion.attachments import AttachmentStore


class _RecordingAdapter:
    def __init__(self):
        self.sent: list[tuple] = []
        self.custom: list[tuple] = []

    async def send_message(self, session_id, text, attachments=()):
        self.sent.append((session_id, text, attachments))

    def emit_custom(self, session_id, type_, **data):
        self.custom.append((session_id, type_, data))


class _TextOnlyAdapter(_RecordingAdapter):
    """An adapter whose `send_message` predates attachments: a text-only message must still reach it."""

    async def send_message(self, session_id, text):
        self.sent.append((session_id, text))


def _finished(store: AttachmentStore, session_id: str, transfer_id: str, name: str, mime: str, role: str):
    folder = store.ensure_session_dirs(session_id) / "incoming"
    (folder / f"{transfer_id}-{name}").write_bytes(b"data")
    meta = {"name": name, "mime": mime, "size": 4, "sha256": "0" * 64, "role": role, "complete": True}
    (folder / f"{transfer_id}.json").write_text(json.dumps(meta))


async def _send(store, adapter, action):
    ctx = SimpleNamespace(attachments=store)
    await asyncio.wait_for(SESSION_ACTIONS["send_message"](ctx, adapter, "s1", action), timeout=5)


@pytest.fixture
def store(tmp_path):
    return AttachmentStore(tmp_path / "attachments")


@pytest.mark.asyncio
async def test_resolved_attachments_reach_the_adapter_in_order(store):
    _finished(store, "s1", "t1", "shot.jpg", "image/jpeg", "embed")
    _finished(store, "s1", "t2", "report.pdf", "application/pdf", "file")
    adapter = _RecordingAdapter()

    await _send(store, adapter, {"kind": "send_message", "text": "look", "attachments": ["t1", "t2"]})

    assert adapter.custom == []
    [(session_id, text, attachments)] = adapter.sent
    assert (session_id, text) == ("s1", "look")
    assert [(a.transfer_id, a.role, a.mime) for a in attachments] == [
        ("t1", "embed", "image/jpeg"),
        ("t2", "file", "application/pdf"),
    ]


@pytest.mark.asyncio
async def test_an_unknown_attachment_id_is_rejected_and_nothing_is_sent(store):
    _finished(store, "s1", "t1", "shot.jpg", "image/jpeg", "embed")
    adapter = _RecordingAdapter()

    await _send(
        store,
        adapter,
        {"kind": "send_message", "text": "look", "attachments": ["t1", "nope"], "client_action_id": "ca-1"},
    )

    assert adapter.sent == []
    assert adapter.custom == [
        ("s1", "action_rejected", {"reason": "attachments_missing", "attachment_ids": ["nope"], "client_action_id": "ca-1"})
    ]


@pytest.mark.asyncio
async def test_an_id_uploaded_for_another_session_is_rejected(store):
    _finished(store, "s2", "t9", "shot.jpg", "image/jpeg", "embed")
    adapter = _RecordingAdapter()

    await _send(store, adapter, {"kind": "send_message", "text": "", "attachments": ["t9"], "client_action_id": "ca-2"})

    assert adapter.sent == []
    assert adapter.custom == [
        ("s1", "action_rejected", {"reason": "attachments_missing", "attachment_ids": ["t9"], "client_action_id": "ca-2"})
    ]


@pytest.mark.asyncio
async def test_an_unfinished_upload_is_rejected(store):
    folder = store.ensure_session_dirs("s1") / "incoming"
    (folder / "t1.part").write_bytes(b"da")
    (folder / "t1.json").write_text(json.dumps({"name": "a.jpg", "mime": "image/jpeg", "size": 4, "complete": False}))
    adapter = _RecordingAdapter()

    await _send(store, adapter, {"kind": "send_message", "text": "x", "attachments": ["t1"]})

    assert adapter.sent == []
    assert adapter.custom[0][2]["attachment_ids"] == ["t1"]


@pytest.mark.asyncio
async def test_a_malformed_attachments_field_is_rejected(store):
    adapter = _RecordingAdapter()

    await _send(store, adapter, {"kind": "send_message", "text": "x", "attachments": "t1", "client_action_id": "c"})
    await _send(store, adapter, {"kind": "send_message", "text": "x", "attachments": [7, "../etc"]})

    assert adapter.sent == []
    assert [c[2]["reason"] for c in adapter.custom] == ["attachments_missing", "attachments_missing"]
    assert adapter.custom[1][2]["attachment_ids"] == [7, "../etc"]


@pytest.mark.asyncio
async def test_a_text_only_message_is_sent_exactly_as_before(store):
    adapter = _TextOnlyAdapter()

    await _send(store, adapter, {"kind": "send_message", "text": "hello"})
    await _send(store, adapter, {"kind": "send_message", "text": "again", "attachments": []})
    await _send(store, adapter, {"kind": "send_message"})

    assert adapter.sent == [("s1", "hello"), ("s1", "again"), ("s1", "")]
    assert adapter.custom == []
