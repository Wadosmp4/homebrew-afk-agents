"""Receiving, verifying and keeping files sent between the phone and this computer."""
from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
import os
import time

import pytest

from companion import attachments
from companion.attachments import (
    CHUNK_BYTES,
    MAX_FILE_BYTES,
    MAX_OPEN_INCOMING_PER_SESSION,
    AttachmentStore,
    IncomingTransfers,
    TransferRouter,
    safe_file_name,
)

SESSION = "sess-1"
DAY = 24 * 3600


def _payload(n_chunks: float) -> bytes:
    size = int(CHUNK_BYTES * n_chunks)
    return bytes((i * 7 + 3) % 251 for i in range(size))


def _offer(transfer_id: str, payload: bytes, *, session_id: str = SESSION, name: str = "photo.jpg", **overrides):
    message = {
        "kind": "offer",
        "transfer_id": transfer_id,
        "session_id": session_id,
        "name": name,
        "mime": "image/jpeg",
        "size": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "role": "original",
    }
    message.update(overrides)
    return message


def _chunk(transfer_id: str, payload: bytes, index: int) -> dict:
    start = index * CHUNK_BYTES
    return {
        "kind": "chunk",
        "transfer_id": transfer_id,
        "offset": start,
        "data": base64.b64encode(payload[start : start + CHUNK_BYTES]).decode(),
    }


def _n_chunks(payload: bytes) -> int:
    return -(-len(payload) // CHUNK_BYTES)


async def _run(coro):
    return await asyncio.wait_for(coro, timeout=10)


@pytest.fixture
def store(tmp_path):
    return AttachmentStore(tmp_path / "attachments")


@pytest.fixture
def incoming(store):
    return IncomingTransfers(store)


async def _upload(incoming, transfer_id, payload, **offer_kw):
    replies = await _run(incoming.handle(_offer(transfer_id, payload, **offer_kw)))
    for index in range(_n_chunks(payload)):
        replies += await _run(incoming.handle(_chunk(transfer_id, payload, index)))
    return replies


# --- the happy path -----------------------------------------------------------------------------------------------


async def test_a_three_chunk_upload_lands_with_the_right_bytes_and_name(store, incoming):
    payload = _payload(2.5)
    replies = await _upload(incoming, "t1", payload)

    assert replies[0] == {"kind": "accept", "transfer_id": "t1", "have_bytes": 0}
    acks = [r for r in replies if r["kind"] == "chunk_ack"]
    assert [a["offset"] for a in acks] == [CHUNK_BYTES, 2 * CHUNK_BYTES, len(payload)]
    assert replies[-1] == {"kind": "complete", "transfer_id": "t1"}

    record = store.lookup_incoming(SESSION, "t1")
    assert record is not None
    assert record.path == store.incoming_dir(SESSION) / "t1-photo.jpg"
    assert record.path.read_bytes() == payload
    assert (record.name, record.mime, record.size, record.role) == ("photo.jpg", "image/jpeg", len(payload), "original")
    assert not (store.incoming_dir(SESSION) / "t1.part").exists()


async def test_chunks_delivered_back_to_back_are_written_in_order_without_re_acks(store, incoming):
    payload = _payload(4)
    await _run(incoming.handle(_offer("t2", payload)))
    replies = []
    for index in range(4):
        replies += await _run(incoming.handle(_chunk("t2", payload, index)))

    offsets = [r["offset"] for r in replies if r["kind"] == "chunk_ack"]
    assert offsets == [CHUNK_BYTES * i for i in range(1, 5)]
    assert replies[-1]["kind"] == "complete"
    assert store.lookup_incoming(SESSION, "t2").path.read_bytes() == payload


async def test_a_re_offer_after_two_of_five_chunks_resumes_from_there(store, tmp_path):
    payload = _payload(5)
    first = IncomingTransfers(store)
    await _run(first.handle(_offer("t3", payload)))
    for index in range(2):
        await _run(first.handle(_chunk("t3", payload, index)))

    # A restarted companion knows nothing in memory; what's on disk is the resume point.
    second = IncomingTransfers(store)
    replies = await _run(second.handle(_offer("t3", payload)))
    assert replies == [{"kind": "accept", "transfer_id": "t3", "have_bytes": 2 * CHUNK_BYTES}]
    for index in range(2, 5):
        replies = await _run(second.handle(_chunk("t3", payload, index)))
    assert replies[-1] == {"kind": "complete", "transfer_id": "t3"}
    assert store.lookup_incoming(SESSION, "t3").path.read_bytes() == payload


async def test_a_re_offer_of_a_completed_transfer_answers_complete_again(store, incoming):
    payload = _payload(1)
    await _upload(incoming, "t4", payload)
    replies = await _run(IncomingTransfers(store).handle(_offer("t4", payload)))
    assert replies == [
        {"kind": "accept", "transfer_id": "t4", "have_bytes": len(payload)},
        {"kind": "complete", "transfer_id": "t4"},
    ]


async def test_an_empty_file_completes_on_its_offer(store, incoming):
    replies = await _run(incoming.handle(_offer("t5", b"", name="empty.txt")))
    assert replies == [
        {"kind": "accept", "transfer_id": "t5", "have_bytes": 0},
        {"kind": "complete", "transfer_id": "t5"},
    ]
    assert store.lookup_incoming(SESSION, "t5").path.read_bytes() == b""


# --- refusals -----------------------------------------------------------------------------------------------------


async def test_a_wrong_hash_deletes_the_file_and_answers_failed(store, incoming):
    payload = _payload(1.5)
    replies = await _upload(incoming, "bad", payload, sha256="0" * 64)
    assert replies[-1] == {"kind": "failed", "transfer_id": "bad", "reason": "hash_mismatch"}
    assert store.lookup_incoming(SESSION, "bad") is None
    assert list(store.incoming_dir(SESSION).iterdir()) == []


async def test_a_chunk_at_the_wrong_offset_is_not_written_and_answers_the_current_offset(store, incoming):
    payload = _payload(3)
    await _run(incoming.handle(_offer("t6", payload)))
    await _run(incoming.handle(_chunk("t6", payload, 0)))

    replies = await _run(incoming.handle(_chunk("t6", payload, 2)))
    assert replies == [{"kind": "chunk_ack", "transfer_id": "t6", "offset": CHUNK_BYTES}]
    assert (store.incoming_dir(SESSION) / "t6.part").stat().st_size == CHUNK_BYTES

    # A duplicate of a chunk already written is not written twice either.
    replies = await _run(incoming.handle(_chunk("t6", payload, 0)))
    assert replies == [{"kind": "chunk_ack", "transfer_id": "t6", "offset": CHUNK_BYTES}]
    assert (store.incoming_dir(SESSION) / "t6.part").stat().st_size == CHUNK_BYTES


async def test_a_traversal_name_is_saved_inside_the_session_folder(store, incoming):
    payload = _payload(0.5)
    await _upload(incoming, "t7", payload, name="../../etc/passwd")
    record = store.lookup_incoming(SESSION, "t7")
    assert record.path.parent == store.incoming_dir(SESSION)
    assert record.path.name == "t7-passwd"
    assert record.path.resolve().is_relative_to(store.session_dir(SESSION).resolve())


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("../../etc/passwd", "passwd"),
        ("..\\..\\boot.ini", "boot.ini"),
        (".hidden", "hidden"),
        ("...", "file"),
        ("", "file"),
        ("a\x00b\nc.txt", "abc.txt"),
        ("x" * 300 + ".png", "x" * (attachments.MAX_NAME_LENGTH - 4) + ".png"),
    ],
)
def test_file_names_are_sanitised(raw, expected):
    assert safe_file_name(raw) == expected


@pytest.mark.parametrize(
    "overrides",
    [
        {"transfer_id": "../evil"},
        {"session_id": "../../outside"},
        {"session_id": "a/b"},
        {"transfer_id": "x" * 65},
        {"transfer_id": ""},
    ],
)
async def test_an_id_with_a_path_in_it_is_refused_and_nothing_is_written(store, incoming, overrides):
    payload = _payload(0.25)
    offer = {**_offer("ok", payload), **overrides}
    replies = await _run(incoming.handle(offer))
    assert len(replies) == 1 and replies[0]["kind"] == "reject" and replies[0]["reason"] == "invalid_id"
    assert not store.root.exists() or list(store.root.rglob("*")) == []


async def test_a_120_mb_offer_is_refused(store, incoming):
    offer = {**_offer("big", b""), "size": 120 * 1024 * 1024, "sha256": "a" * 64}
    replies = await _run(incoming.handle(offer))
    assert replies == [{"kind": "reject", "transfer_id": "big", "reason": "too_large"}]
    assert not store.root.exists() or list(store.root.rglob("*")) == []
    assert MAX_FILE_BYTES == 100 * 1024 * 1024


async def test_a_chunk_that_would_pass_the_declared_size_is_refused(store, incoming):
    payload = _payload(1)
    await _run(incoming.handle(_offer("t8", payload[: CHUNK_BYTES // 2])))
    replies = await _run(incoming.handle(_chunk("t8", payload, 0)))
    assert replies == [{"kind": "failed", "transfer_id": "t8", "reason": "too_large"}]
    assert not (store.incoming_dir(SESSION) / "t8.part").exists()
    assert store.lookup_incoming(SESSION, "t8") is None


async def test_a_ninth_open_offer_in_one_session_is_busy(store, incoming):
    payload = _payload(1)
    for i in range(MAX_OPEN_INCOMING_PER_SESSION):
        replies = await _run(incoming.handle(_offer(f"open{i}", payload)))
        assert replies[0]["kind"] == "accept"
    replies = await _run(incoming.handle(_offer("ninth", payload)))
    assert replies == [{"kind": "reject", "transfer_id": "ninth", "reason": "transfer_busy"}]

    # Another session is not affected, and re-offering an open transfer is not a new one.
    assert (await _run(incoming.handle(_offer("other", payload, session_id="sess-2"))))[0]["kind"] == "accept"
    assert (await _run(incoming.handle(_offer("open0", payload))))[0]["kind"] == "accept"

    # Completing one frees a slot.
    await _run(incoming.handle(_chunk("open0", payload, 0)))
    assert (await _run(incoming.handle(_offer("ninth", payload))))[0]["kind"] == "accept"


async def test_an_idle_open_transfer_stops_counting_against_the_limit(store):
    now = [1000.0]
    incoming = IncomingTransfers(store, clock=lambda: now[0])
    payload = _payload(1)
    for i in range(MAX_OPEN_INCOMING_PER_SESSION):
        await _run(incoming.handle(_offer(f"idle{i}", payload)))
    now[0] += attachments.OPEN_TRANSFER_IDLE_SECONDS + 1
    assert (await _run(incoming.handle(_offer("fresh", payload))))[0]["kind"] == "accept"


async def test_an_unknown_session_is_refused_when_the_owner_says_so(store):
    async def known(session_id):
        return session_id == SESSION

    incoming = IncomingTransfers(store, session_known=known)
    replies = await _run(incoming.handle(_offer("t9", _payload(0.25), session_id="nope")))
    assert replies == [{"kind": "reject", "transfer_id": "t9", "reason": "unknown_session"}]
    assert (await _run(incoming.handle(_offer("t9", _payload(0.25)))))[0]["kind"] == "accept"


async def test_a_chunk_for_a_transfer_never_offered_asks_for_the_offer(incoming):
    replies = await _run(incoming.handle(_chunk("ghost", _payload(1), 0)))
    assert replies == [{"kind": "reject", "transfer_id": "ghost", "reason": "not_offered"}]


async def test_a_malformed_chunk_is_logged_without_its_data(store, incoming, caplog):
    payload = _payload(1)
    await _run(incoming.handle(_offer("t10", payload)))
    secret = "SECRETBYTES" * 10
    with caplog.at_level(logging.DEBUG, logger="companion.attachments"):
        replies = await _run(incoming.handle({"kind": "chunk", "transfer_id": "t10", "offset": 0, "data": secret + "!!"}))
    assert replies == [{"kind": "failed", "transfer_id": "t10", "reason": "malformed"}]
    assert caplog.records, "the malformed chunk should be logged"
    assert all("SECRETBYTES" not in r.getMessage() for r in caplog.records)
    assert any("t10" in r.getMessage() for r in caplog.records)


async def test_a_malformed_offer_is_refused(incoming):
    payload = _payload(0.25)
    for bad in ({"sha256": "nothex"}, {"size": -1}, {"size": "10"}, {"role": "weird"}):
        replies = await _run(incoming.handle({**_offer("m1", payload), **bad}))
        assert replies == [{"kind": "reject", "transfer_id": "m1", "reason": "malformed"}], bad


# --- lookup ---------------------------------------------------------------------------------------------------------


async def test_lookup_returns_none_for_unknown_incomplete_and_other_session_ids(store, incoming):
    payload = _payload(2)
    await _upload(incoming, "done", payload)
    await _run(incoming.handle(_offer("half", payload)))
    await _run(incoming.handle(_chunk("half", payload, 0)))

    assert store.lookup_incoming(SESSION, "done") is not None
    assert store.lookup_incoming(SESSION, "half") is None
    assert store.lookup_incoming(SESSION, "missing") is None
    assert store.lookup_incoming("sess-2", "done") is None
    assert store.lookup_incoming(SESSION, "../done") is None
    assert store.lookup_incoming("../x", "done") is None


# --- the router -----------------------------------------------------------------------------------------------------


async def test_the_router_handles_each_transfer_in_arrival_order_and_replies_to_the_sender(store):
    sent: list[tuple[str, dict]] = []
    done = asyncio.Event()

    async def send(device_id, transfer):
        sent.append((device_id, transfer))
        if transfer["kind"] == "complete":
            done.set()

    router = TransferRouter(IncomingTransfers(store), send)
    payload = _payload(4)
    router.dispatch("phone-1", _offer("r1", payload))
    for index in range(4):
        router.dispatch("phone-1", _chunk("r1", payload, index))
    await asyncio.wait_for(done.wait(), timeout=10)
    await asyncio.wait_for(router.close(), timeout=5)

    assert all(device == "phone-1" for device, _ in sent)
    assert [t["kind"] for _, t in sent] == ["accept", "chunk_ack", "chunk_ack", "chunk_ack", "chunk_ack", "complete"]
    assert store.lookup_incoming(SESSION, "r1").path.read_bytes() == payload


async def test_the_router_passes_answers_to_an_outgoing_offer_to_the_outgoing_handler(store):
    seen: list[tuple[str, dict]] = []

    class Outgoing:
        async def handle(self, from_device_id, transfer):
            seen.append((from_device_id, transfer))
            return []

        def on_transfer_error(self, transfer_id, detail):
            seen.append(("error", {"transfer_id": transfer_id, "detail": detail}))

    async def send(device_id, transfer):
        raise AssertionError("nothing to send")

    router = TransferRouter(IncomingTransfers(store), send, outgoing=Outgoing())
    router.dispatch("phone-1", {"kind": "chunk_ack", "transfer_id": "o1", "offset": 0})
    router.on_transfer_error("o1", "peer_offline")
    for _ in range(50):
        if len(seen) == 2:
            break
        await asyncio.sleep(0.01)
    await asyncio.wait_for(router.close(), timeout=5)
    assert seen == [
        ("phone-1", {"kind": "chunk_ack", "transfer_id": "o1", "offset": 0}),
        ("error", {"transfer_id": "o1", "detail": "peer_offline"}),
    ]


async def test_a_plan_limit_from_the_relay_is_logged_as_one_and_ends_the_transfer_on_both_sides(store, caplog):
    seen: list[dict] = []

    class Outgoing:
        async def handle(self, from_device_id, transfer):
            return []

        def on_transfer_error(self, transfer_id, detail):
            seen.append({"transfer_id": transfer_id, "detail": detail})

    sent: list[dict] = []

    async def send(device_id, transfer):
        sent.append(transfer)

    incoming = IncomingTransfers(store)
    router = TransferRouter(incoming, send, outgoing=Outgoing())
    payload = _payload(2)
    router.dispatch("phone-1", _offer("p1", payload, name="secret-plans.pdf"))
    for _ in range(200):
        if sent:
            break
        await asyncio.sleep(0.01)
    assert incoming.open_count(SESSION) == 1

    with caplog.at_level(logging.INFO, logger="companion.attachments"):
        router.on_transfer_error("p1", "plan_limit", limit="attachment_bytes")
        for _ in range(200):
            if seen:
                break
            await asyncio.sleep(0.01)
    await asyncio.wait_for(router.close(), timeout=5)

    assert seen == [{"transfer_id": "p1", "detail": "plan_limit"}]
    assert incoming.open_count(SESSION) == 0
    messages = " ".join(r.getMessage() for r in caplog.records)
    assert "plan limit" in messages and "attachment_bytes" in messages
    assert "<other>" not in messages and "secret-plans" not in messages


async def test_a_plan_limit_while_paused_is_logged_without_a_named_limit(store, caplog):
    router = TransferRouter(IncomingTransfers(store), lambda device_id, transfer: None)
    with caplog.at_level(logging.INFO, logger="companion.attachments"):
        router.on_transfer_error("p2", "plan_limit")
        await asyncio.sleep(0.05)
    await asyncio.wait_for(router.close(), timeout=5)
    messages = " ".join(r.getMessage() for r in caplog.records)
    assert "plan limit" in messages and "<other>" not in messages


async def test_the_router_logs_transfer_messages_without_their_data(store, caplog):
    sent = []

    async def send(device_id, transfer):
        sent.append(transfer)

    router = TransferRouter(IncomingTransfers(store), send)
    payload = _payload(0.5)
    with caplog.at_level(logging.DEBUG):
        router.dispatch("phone-1", _offer("l1", payload))
        router.dispatch("phone-1", _chunk("l1", payload, 0))
        router.dispatch("phone-1", "not a dict")
        router.dispatch("phone-1", {"kind": "chunk", "transfer_id": "../x", "data": "PRIVATE" * 5})
        for _ in range(200):
            if any(t["kind"] == "complete" for t in sent):
                break
            await asyncio.sleep(0.01)
        await asyncio.wait_for(router.close(), timeout=5)
    data = _chunk("l1", payload, 0)["data"]
    messages = [r.getMessage() for r in caplog.records]
    assert all(data[:40] not in m and "PRIVATE" not in m for m in messages)
    assert any("l1" in m for m in messages)


# --- outgoing store -------------------------------------------------------------------------------------------------


def test_an_outgoing_copy_is_kept_with_its_hash_and_can_be_marked_delivered(store, tmp_path):
    source = tmp_path / "report.pdf"
    source.write_bytes(b"%PDF-1.7 hello")
    record = store.save_outgoing(SESSION, source, mime="application/pdf")

    assert attachments.is_valid_id(record.offer_id)
    assert record.path.parent == store.outgoing_dir(SESSION)
    assert record.path.read_bytes() == b"%PDF-1.7 hello"
    assert record.sha256 == hashlib.sha256(b"%PDF-1.7 hello").hexdigest()
    assert (record.name, record.mime, record.size, record.delivered_at) == ("report.pdf", "application/pdf", 14, None)

    source.write_bytes(b"changed later")
    assert store.lookup_outgoing(SESSION, record.offer_id).path.read_bytes() == b"%PDF-1.7 hello"

    assert store.mark_delivered(SESSION, record.offer_id, at=1234.0) is True
    assert store.lookup_outgoing(SESSION, record.offer_id).delivered_at == 1234.0
    assert store.mark_delivered(SESSION, "unknown") is False
    assert store.lookup_outgoing("sess-2", record.offer_id) is None


# --- the sweep ------------------------------------------------------------------------------------------------------


def _age(path, days):
    when = time.time() - days * DAY
    os.utime(path, (when, when))


def test_the_sweep_deletes_old_incoming_files_and_stale_parts_and_keeps_recent_ones(store):
    folder = store.incoming_dir(SESSION)
    folder.mkdir(parents=True)
    old, stale_part, recent = folder / "a-old.png", folder / "b.part", folder / "c-new.png"
    for path, days in ((old, 8), (stale_part, 8), (recent, 6)):
        path.write_bytes(b"x")
        _age(path, days)

    store.sweep()
    assert not old.exists() and not stale_part.exists()
    assert recent.exists()


def test_the_sweep_keeps_undelivered_outgoing_files_and_deletes_ones_delivered_long_ago(store, tmp_path):
    source = tmp_path / "out.txt"
    source.write_bytes(b"data")
    undelivered = store.save_outgoing(SESSION, source)
    delivered = store.save_outgoing(SESSION, source)
    recently = store.save_outgoing(SESSION, source)
    for record in (undelivered, delivered, recently):
        _age(record.path, 10)
    store.mark_delivered(SESSION, delivered.offer_id, at=time.time() - 8 * DAY)
    store.mark_delivered(SESSION, recently.offer_id, at=time.time() - 2 * DAY)

    store.sweep()
    assert store.lookup_outgoing(SESSION, undelivered.offer_id) is not None
    assert store.lookup_outgoing(SESSION, recently.offer_id) is not None
    assert store.lookup_outgoing(SESSION, delivered.offer_id) is None
    assert not delivered.path.exists()
    assert not any(p.name.startswith(delivered.offer_id) for p in store.outgoing_dir(SESSION).iterdir())


def test_the_sweep_does_not_take_a_json_file_that_was_sent_for_one_of_its_own_records(store, tmp_path):
    source = tmp_path / "package.json"
    source.write_text('{"name": "my-app", "version": "1.0.0"}')
    record = store.save_outgoing(SESSION, source)

    store.sweep()

    assert store.lookup_outgoing(SESSION, record.offer_id) is not None
    assert record.path.read_text() == source.read_text()


def test_the_sweep_removes_empty_old_session_folders_but_not_fresh_ones(store):
    old = store.ensure_session_dirs("old-session")
    fresh = store.ensure_session_dirs("fresh-session")
    for path in (old / "incoming", old / "outgoing", old):
        _age(path, 8)

    store.sweep()
    assert not old.exists()
    assert (fresh / "incoming").is_dir() and (fresh / "outgoing").is_dir()


def test_the_sweep_on_a_missing_root_does_nothing(tmp_path):
    AttachmentStore(tmp_path / "nowhere").sweep()
    assert not (tmp_path / "nowhere").exists()


def test_the_default_root_sits_next_to_the_config_file(tmp_path):
    config = tmp_path / "cfg" / "session_registry.db"
    assert attachments.default_attachments_root(str(config)) == tmp_path / "cfg" / "attachments"


def test_metadata_never_leaves_the_session_folder(store, tmp_path):
    # A tampered meta file naming another location is not followed.
    store.ensure_session_dirs(SESSION)
    (store.incoming_dir(SESSION) / "evil.json").write_text(
        json.dumps({"complete": True, "name": "../../../../etc/hosts", "mime": "x", "size": 1, "role": "file", "sha256": "a" * 64})
    )
    record = store.lookup_incoming(SESSION, "evil")
    assert record is None or record.path.parent == store.incoming_dir(SESSION)


def test_the_echo_of_a_message_has_only_what_was_sent(tmp_path):
    from companion.attachments import IncomingFile, message_echo

    file = IncomingFile("t1", "s1", tmp_path / "shot.jpg", "shot.jpg", "image/jpeg", 4, "embed", "0" * 64)

    assert message_echo("hi", (), None) == {"text": "hi"}
    assert message_echo("hi", (), "ca-1") == {"text": "hi", "client_action_id": "ca-1"}
    named = message_echo("look", (file,), "ca-2")
    assert [a["id"] for a in named["attachments"]] == ["t1"] and named["client_action_id"] == "ca-2"
    assert "client_action_id" not in message_echo("look", (file,), None)
