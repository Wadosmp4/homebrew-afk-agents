"""Files between the phone and this computer: the AFK folder, the transfer protocol, and retention.

Folder layout
-------------

    <root>/<session-id>/incoming/   files the phone sent
    <root>/<session-id>/outgoing/   copies of files the agent sends to the phone

`<root>` is `attachments/` beside the companion's config file (`~/.config/afk-agents/attachments`),
outside every project, so stray screenshots never show up in a repo. Per file in either folder:

    <id>.part        an incoming file still being received
    <id>-<name>      a finished file (`<name>` passed through `safe_file_name`)
    <id>.json        what is known about it: name, mime, size, sha256, role, and whether it is complete
                     (incoming) or when it was delivered (outgoing)
    swept.log        (outgoing only) offer ids whose copies the sweep deleted, so a late fetch hears `expired`

Every id that becomes part of a path, session ids included, must match `[A-Za-z0-9_-]{1,64}`, and every path is
checked to resolve inside `<root>/<session-id>/`: the phone chooses these ids, and a `../` in one must not reach
anywhere else on the computer.

Transfer protocol
-----------------

The relay forwards `transfer` messages between a phone and a computer without storing them (relay/README.md,
"File transfers"). This computer receives `{"type": "transfer", "from_device_id": <phone id>, "transfer": T}` and
answers with `{"token": <device token>, "type": "transfer", "device_id": <that phone id>, "transfer": T}`. The
relay acks each forwarded message with `{"type": "ack"}`, which means forwarded and nothing more, or answers
`{"type": "transfer_error", "transfer_id": ..., "detail": "peer_offline" | "transfer_too_large" |
"malformed_transfer" | "plan_limit"}`. Everything below is the inner `T`.

Each transfer has a sender and a receiver. The receiver sets the pace and the resume point.

    sender   -> receiver  {"kind": "offer", "transfer_id", "session_id", "name", "mime", "size", "sha256", "role"}
    receiver -> sender    {"kind": "accept", "transfer_id", "have_bytes"}
                          {"kind": "reject", "transfer_id", "reason"}
    sender   -> receiver  {"kind": "chunk", "transfer_id", "offset", "data"}
    receiver -> sender    {"kind": "chunk_ack", "transfer_id", "offset"}
    receiver -> sender    {"kind": "complete", "transfer_id"}
                          {"kind": "failed", "transfer_id", "reason"}

- `transfer_id` and `session_id` match `[A-Za-z0-9_-]{1,64}`. A transfer id names one file; the sender picks it
  and reuses it when it offers the same file again.
- `size` is the file's byte count (0 to 100 MB), `sha256` its lowercase hex SHA-256, `role` one of `embed` (a
  picture resized for the agent to look at), `original` (the full-size picture) or `file` (anything else).
  `name` is the file's display name; the receiver sanitises it. `mime` defaults to `application/octet-stream`.
- `accept.have_bytes` is how many bytes the receiver already holds for this transfer: 0 for a new one, more when
  an earlier attempt was interrupted. The sender starts sending at that offset. A re-offer of a file the receiver
  already finished is answered with `accept` (`have_bytes` = `size`) followed at once by `complete`.
- `chunk.data` is base64 of the raw bytes from `offset`. Senders use 256 KiB of raw bytes per chunk; a receiver
  accepts up to 768 KiB, which stays under the relay's 1 MiB limit on `data`. The sender keeps at most 4 chunks
  that have no `chunk_ack` yet.
- `chunk_ack.offset` is how many bytes the receiver holds after that chunk. A chunk is written only if it starts
  exactly there; any other chunk is dropped and answered with the current offset. An ack whose offset is below
  what the sender has already sent means "rewind to here and resend".
- After the last byte the receiver checks the SHA-256 and answers `complete`, or deletes what it got and answers
  `failed` with `hash_mismatch`. The sender may forget the transfer after `complete`.

`reject` reasons:
  - `invalid_id`: a transfer or session id doesn't match the pattern above.
  - `malformed`: a field is missing or of the wrong type, or `role` is unknown.
  - `too_large`: `size` is over 100 MB.
  - `transfer_busy`: 8 transfers into this session are already open; offer again once one completes.
  - `unknown_session`: this computer has no such session.
  - `not_offered`: a chunk arrived for a transfer the receiver has no open offer for (it restarted or lost the
    connection since). Offer again; `have_bytes` says where to continue.
  - `storage_error`: the receiver couldn't write to its disk.

`failed` reasons:
  - `hash_mismatch`: the finished bytes didn't match `sha256`; nothing was kept.
  - `too_large`: a chunk would have gone past `size`; nothing was kept.
  - `malformed`: a chunk's `offset` or `data` was unusable. What was received so far is kept, so a re-offer
    resumes.
  - `storage_error`: as above.

After a `transfer_error` from the relay, a lost connection or a `not_offered`, the sender offers the transfer again
when the other end is back; the receiver's answer tells it where to resume. `plan_limit` is the exception: the file
is over the account's attachment limit (`"limit": "attachment_bytes"`), or one end is paused on the free plan (no
`limit`). Offering again would be refused the same way, so both ends drop the transfer; what was received stays on
disk until the sweep, so a transfer offered again after the plan changes still resumes.

Phone to computer: the phone is the sender and `IncomingTransfers` the receiver; files land in `incoming/`.
Computer to phone: the same exchange with the roles swapped. The companion offers a file from `outgoing/` (the
offer's `transfer_id` is the file's offer id, `role` is `file`) to the phone that asked for it, sends the chunks,
and on the phone's `complete` records the delivery with `AttachmentStore.mark_delivered`. `TransferRouter` sends
`offer` and `chunk` to the incoming side and `accept`, `reject`, `chunk_ack`, `complete` and `failed` to an
`OutgoingTransferHandler` (`OutgoingTransfers`). The phone asks for a download with the `fetch_file` action
(companion/actions/attachments.py), naming an offer id from a `file_offer` event; nothing else can be fetched.

Retention
---------

`AttachmentStore.sweep` deletes incoming files, partial ones included, 7 days after they arrive (by modification
time); outgoing files once delivered for 7 days, never while undelivered; and session folders left empty for 7
days. The daemon runs it at start and every 6 hours.

Logging
-------

Transfer messages are logged by kind, transfer id and data length only. File bytes and names never reach a log.
"""
from __future__ import annotations

import asyncio
import base64
import binascii
import hashlib
import json
import logging
import mimetypes
import os
import re
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Optional, Protocol

from .adapters.base import cancel_and_wait

logger = logging.getLogger(__name__)

MAX_FILE_BYTES = 100 * 1024 * 1024
CHUNK_BYTES = 256 * 1024
# Base64 of this many bytes is 1 MiB, the most `data` the relay forwards.
MAX_CHUNK_BYTES = 768 * 1024
MAX_OPEN_INCOMING_PER_SESSION = 8
# An offer the phone abandoned (it went offline mid-upload) stops holding one of the 8 slots after this long.
OPEN_TRANSFER_IDLE_SECONDS = 10 * 60
RETENTION_SECONDS = 7 * 24 * 3600
SWEEP_INTERVAL_SECONDS = 6 * 3600
# Counted in UTF-8 bytes: with the id prefix it stays well under the 255-byte file name limit.
MAX_NAME_LENGTH = 120
ROLES = ("embed", "original", "file")
DEFAULT_MIME = "application/octet-stream"
# In `outgoing/`: the offer ids whose copies the sweep deleted, one per line, so a late fetch hears `expired`.
SWEPT_LEDGER = "swept.log"

INCOMING_KINDS = frozenset({"offer", "chunk"})
OUTGOING_KINDS = frozenset({"accept", "reject", "chunk_ack", "complete", "failed"})

_ID_RE = re.compile(r"[A-Za-z0-9_-]{1,64}")
_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_HASH_BLOCK = 1024 * 1024


class InvalidId(ValueError):
    """An id that would be unsafe as part of a path."""


class FileTooLarge(ValueError):
    """A file over `MAX_FILE_BYTES`."""


def is_valid_id(value: Any) -> bool:
    return isinstance(value, str) and _ID_RE.fullmatch(value) is not None


def default_attachments_root(config_path: str) -> Path:
    """`attachments/` beside the config file, so a test or second daemon with its own config gets its own folder."""
    return Path(os.path.expanduser(config_path)).parent / "attachments"


def _truncate_utf8(text: str, max_bytes: int) -> str:
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    return encoded[:max_bytes].decode("utf-8", errors="ignore")


def safe_file_name(name: Any) -> str:
    """The last path component of `name`, without control characters or leading dots, capped in length.

    A leading dot is dropped so a sent file never lands hidden; the extension survives the cap so the agent and
    Finder still know what the file is."""
    if not isinstance(name, str):
        name = ""
    base = re.split(r"[/\\]", name)[-1]
    base = "".join(ch for ch in base if ch.isprintable())
    base = base.strip().lstrip(".").strip()
    if not base:
        return "file"
    if len(base.encode("utf-8")) > MAX_NAME_LENGTH:
        stem, dot, ext = base.rpartition(".")
        if dot and stem and len(ext.encode("utf-8")) <= 16:
            base = _truncate_utf8(stem, MAX_NAME_LENGTH - len(ext.encode("utf-8")) - 1) + "." + ext
        else:
            base = _truncate_utf8(base, MAX_NAME_LENGTH)
    return base or "file"


def _log_id(value: Any) -> str:
    """A transfer id for a log line. One that fails validation is described, not echoed, since it came from the
    phone and could carry anything."""
    if is_valid_id(value):
        return value
    if isinstance(value, str):
        return f"<invalid id, {len(value)} chars>"
    return f"<{type(value).__name__}>"


def _log_kind(value: Any) -> str:
    return value if isinstance(value, str) and value in (INCOMING_KINDS | OUTGOING_KINDS) else "<unknown kind>"


def _echo_id(value: Any) -> Optional[str]:
    return value if isinstance(value, str) and len(value) <= 128 else None


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


@dataclass(frozen=True)
class IncomingFile:
    """A file the phone finished sending."""

    transfer_id: str
    session_id: str
    path: Path
    name: str
    mime: str
    size: int
    role: str
    sha256: str


@dataclass(frozen=True)
class OutgoingFile:
    """A copy of a file the agent sends to the phone. `delivered_at` is a Unix time, or None until the phone has
    downloaded it."""

    offer_id: str
    session_id: str
    path: Path
    name: str
    mime: str
    size: int
    sha256: str
    created_at: float
    delivered_at: Optional[float]


def _read_json(path: Path) -> Optional[dict]:
    try:
        with open(path, encoding="utf-8") as f:
            value = json.load(f)
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def _write_json(path: Path, value: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(value, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(_HASH_BLOCK):
            digest.update(block)
    return digest.hexdigest()


def _unlink(path: Path) -> None:
    try:
        path.unlink()
    except FileNotFoundError:
        pass


# -- messages with attachments --------------------------------------------------------------------------------
#
# A message the phone sends with files reaches the agent with a path note: a text block telling it where each file
# is saved. The transcript keeps that note, and history rebuilds the message's attachments from it, so the note's
# format is parsed as well as written and both sides live here.
#
#     [AFK attachments] The user attached these files; they are saved on this computer:
#     - photo.jpg (picture, shown above): /…/attachments/<session>/incoming/<id>-photo.jpg
#     - report.pdf (file): /…/attachments/<session>/incoming/<id>-report.pdf
#
# A name never contains "/" (`safe_file_name`), and every path is absolute, so the first ": /" on a line separates
# the two. The label is the last " (…)" before it.

ATTACHMENT_NOTE_HEADER = "[AFK attachments] The user attached these files; they are saved on this computer:"
_ROLE_LABELS = {"embed": "picture, shown above", "original": "full-size original", "file": "file"}
_LABEL_ROLES = {label: role for role, label in _ROLE_LABELS.items()}


def attachment_kind(mime: Any) -> str:
    return "image" if isinstance(mime, str) and mime.startswith("image/") else "file"


def attachment_metadata(file: IncomingFile) -> dict:
    """What the phone is told about an attachment: no bytes and no path on this computer."""
    return {
        "id": file.transfer_id,
        "name": file.name,
        "mime": file.mime,
        "size": file.size,
        "kind": attachment_kind(file.mime),
        # Lets the phone show a picture once: its `embed` copy in the album and the `original` behind it for saving.
        "role": file.role,
    }


def message_echo(text: str, attachments: Sequence[IncomingFile], client_action_id: Optional[str]) -> dict[str, Any]:
    """The data of the `user_message` that tells the phone its message arrived. What was not sent has no key."""
    echo: dict[str, Any] = {"text": text}
    if attachments:
        echo["attachments"] = [attachment_metadata(file) for file in attachments]
    if client_action_id is not None:
        echo["client_action_id"] = client_action_id
    return echo


def format_attachment_note(files: "list[IncomingFile] | tuple[IncomingFile, ...]") -> str:
    lines = [ATTACHMENT_NOTE_HEADER]
    for file in files:
        label = _ROLE_LABELS.get(file.role, _ROLE_LABELS["file"])
        lines.append(f"- {file.name} ({label}): {os.path.abspath(file.path)}")
    return "\n".join(lines)


def parse_attachment_note(text: Any) -> Optional[list[dict]]:
    """The attachments a path note lists, as `attachment_metadata` shapes them; None if `text` is not a path note.

    The id comes from the `<id>-<name>` file name, the MIME type from the name's extension, and the size from the
    file if it is still there (None once swept)."""
    if not isinstance(text, str):
        return None
    lines = text.split("\n")
    if lines[0].strip() != ATTACHMENT_NOTE_HEADER:
        return None
    entries: list[dict] = []
    for line in lines[1:]:
        if not line.startswith("- "):
            continue
        head, sep, rest = line[2:].partition(": /")
        if not sep:
            continue
        path = "/" + rest
        name, paren, label = head.rpartition(" (")
        if paren and label.endswith(")") and label[:-1] in _LABEL_ROLES:
            role = _LABEL_ROLES[label[:-1]]
        else:
            name, role = head, "file"
        base = os.path.basename(path)
        transfer_id = base[: -(len(name) + 1)] if base.endswith("-" + name) else None
        mime = mimetypes.guess_type(name)[0] or DEFAULT_MIME
        try:
            size: Optional[int] = os.path.getsize(path)
        except OSError:
            size = None
        entries.append(
            {
                "id": transfer_id if is_valid_id(transfer_id) else None,
                "name": name,
                "mime": mime,
                "size": size,
                "kind": attachment_kind(mime),
                "role": role,
            }
        )
    return entries


class AttachmentStore:
    """The AFK folder on disk. Methods do blocking file I/O; call them from a thread when on the event loop."""

    def __init__(self, root: "str | os.PathLike[str]"):
        self.root = Path(root)

    # -- layout -----------------------------------------------------------------------------------------------

    def session_dir(self, session_id: str) -> Path:
        if not is_valid_id(session_id):
            raise InvalidId("invalid session id")
        return self.root / session_id

    def incoming_dir(self, session_id: str) -> Path:
        return self.session_dir(session_id) / "incoming"

    def outgoing_dir(self, session_id: str) -> Path:
        return self.session_dir(session_id) / "outgoing"

    def ensure_session_dirs(self, session_id: str) -> Path:
        """Creates the session's `incoming/` and `outgoing/` folders (private to this user) and returns the
        session folder."""
        session = self.session_dir(session_id)
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        for folder in (session, session / "incoming", session / "outgoing"):
            folder.mkdir(mode=0o700, exist_ok=True)
        if not self._inside(session_id, session):
            raise InvalidId("session folder resolves outside the attachments folder")
        return session

    def _inside(self, session_id: str, path: Path) -> bool:
        """Whether `path` resolves inside this session's folder, so a symlink planted in it can't lead out."""
        base = self.session_dir(session_id).resolve()
        resolved = path.resolve()
        return resolved == base or resolved.is_relative_to(base)

    def _incoming_paths(self, session_id: str, transfer_id: str) -> tuple[Path, Path]:
        if not is_valid_id(transfer_id):
            raise InvalidId("invalid transfer id")
        folder = self.incoming_dir(session_id)
        return folder / f"{transfer_id}.part", folder / f"{transfer_id}.json"

    # -- incoming ---------------------------------------------------------------------------------------------

    def lookup_incoming(self, session_id: Any, transfer_id: Any) -> Optional[IncomingFile]:
        """The finished file the phone sent as `transfer_id` into `session_id`, or None if there is no such
        transfer, it is unfinished, it belongs to another session, or its file is gone."""
        if not (is_valid_id(session_id) and is_valid_id(transfer_id)):
            return None
        _part, meta_path = self._incoming_paths(session_id, transfer_id)
        meta = _read_json(meta_path)
        if not meta or meta.get("complete") is not True:
            return None
        name = safe_file_name(meta.get("name"))
        path = self.incoming_dir(session_id) / f"{transfer_id}-{name}"
        try:
            if not path.is_file() or not self._inside(session_id, path):
                return None
            size = path.stat().st_size
        except OSError:
            return None
        mime = meta.get("mime") if isinstance(meta.get("mime"), str) and meta.get("mime") else DEFAULT_MIME
        role = meta.get("role") if meta.get("role") in ROLES else "file"
        sha256 = meta.get("sha256") if isinstance(meta.get("sha256"), str) else ""
        return IncomingFile(transfer_id, session_id, path, name, mime, size, role, sha256)

    # -- outgoing ---------------------------------------------------------------------------------------------

    def save_outgoing(
        self,
        session_id: str,
        source: "str | os.PathLike[str]",
        *,
        name: Optional[str] = None,
        mime: Optional[str] = None,
        offer_id: Optional[str] = None,
    ) -> OutgoingFile:
        """Copies `source` into the session's `outgoing/` folder and records it as undelivered.

        A copy, so editing or deleting the original afterwards doesn't change what the phone receives. Raises
        `FileTooLarge` over 100 MB, `InvalidId` for a bad id, and `OSError` if `source` can't be read."""
        offer_id = offer_id or uuid.uuid4().hex
        if not is_valid_id(offer_id):
            raise InvalidId("invalid offer id")
        source_path = Path(source)
        if source_path.stat().st_size > MAX_FILE_BYTES:
            raise FileTooLarge("file is over 100 MB")
        folder = self.ensure_session_dirs(session_id) / "outgoing"
        safe = safe_file_name(name if name is not None else source_path.name)
        dest = folder / f"{offer_id}-{safe}"
        tmp = folder / f"{offer_id}.copying"
        digest = hashlib.sha256()
        size = 0
        try:
            with open(source_path, "rb") as src, open(tmp, "wb") as dst:
                while block := src.read(_HASH_BLOCK):
                    size += len(block)
                    if size > MAX_FILE_BYTES:
                        raise FileTooLarge("file is over 100 MB")
                    digest.update(block)
                    dst.write(block)
                dst.flush()
                os.fsync(dst.fileno())
            os.replace(tmp, dest)
        except BaseException:
            _unlink(tmp)
            raise
        resolved_mime = mime or mimetypes.guess_type(safe)[0] or DEFAULT_MIME
        created_at = time.time()
        _write_json(
            folder / f"{offer_id}.json",
            {
                "name": safe,
                "mime": resolved_mime,
                "size": size,
                "sha256": digest.hexdigest(),
                "created_at": created_at,
                "delivered_at": None,
            },
        )
        return OutgoingFile(offer_id, session_id, dest, safe, resolved_mime, size, digest.hexdigest(), created_at, None)

    def lookup_outgoing(self, session_id: Any, offer_id: Any) -> Optional[OutgoingFile]:
        """The kept copy for `offer_id` in `session_id`, or None once it is gone (expired) or never existed."""
        if not (is_valid_id(session_id) and is_valid_id(offer_id)):
            return None
        folder = self.outgoing_dir(session_id)
        meta = _read_json(folder / f"{offer_id}.json")
        if not meta:
            return None
        name = safe_file_name(meta.get("name"))
        path = folder / f"{offer_id}-{name}"
        try:
            if not path.is_file() or not self._inside(session_id, path):
                return None
            size = path.stat().st_size
        except OSError:
            return None
        delivered_at = meta.get("delivered_at")
        created_at = meta.get("created_at")
        return OutgoingFile(
            offer_id,
            session_id,
            path,
            name,
            meta.get("mime") if isinstance(meta.get("mime"), str) else DEFAULT_MIME,
            size,
            meta.get("sha256") if isinstance(meta.get("sha256"), str) else "",
            float(created_at) if isinstance(created_at, (int, float)) else 0.0,
            float(delivered_at) if isinstance(delivered_at, (int, float)) else None,
        )

    def was_swept(self, session_id: Any, offer_id: Any) -> bool:
        """Whether the sweep deleted the copy for `offer_id`, so a fetch can be answered `expired` rather than
        `not_offered`. Remembered for 7 days after the sweep."""
        if not (is_valid_id(session_id) and is_valid_id(offer_id)):
            return False
        path = self.outgoing_dir(session_id) / SWEPT_LEDGER
        try:
            if path.is_symlink() or not path.is_file():
                return False
            with open(path, encoding="utf-8") as f:
                return any(line.strip() == offer_id for line in f)
        except OSError:
            return False

    def mark_delivered(self, session_id: Any, offer_id: Any, *, at: Optional[float] = None) -> bool:
        """Records that the phone has the file, which starts its 7 days. False if there is no such copy."""
        if self.lookup_outgoing(session_id, offer_id) is None:
            return False
        meta_path = self.outgoing_dir(session_id) / f"{offer_id}.json"
        meta = _read_json(meta_path) or {}
        if meta.get("delivered_at") is None:
            meta["delivered_at"] = time.time() if at is None else at
            _write_json(meta_path, meta)
        return True

    # -- retention --------------------------------------------------------------------------------------------

    def sweep(self, *, now: Optional[float] = None) -> int:
        """Deletes what the retention rules say has expired; returns how many files went."""
        now = time.time() if now is None else now
        cutoff = now - RETENTION_SECONDS
        if not self.root.is_dir():
            return 0
        removed = 0
        for session in list(self.root.iterdir()):
            if session.is_symlink() or not session.is_dir() or not is_valid_id(session.name):
                continue
            incoming, outgoing = session / "incoming", session / "outgoing"
            # Taken before anything is deleted, since deleting a file updates its folder's modification time.
            folder_mtimes = {}
            for folder in (incoming, outgoing, session):
                try:
                    folder_mtimes[folder] = folder.lstat().st_mtime
                except OSError:
                    pass
            if incoming.is_dir() and not incoming.is_symlink():
                removed += self._sweep_incoming(incoming, cutoff)
            if outgoing.is_dir() and not outgoing.is_symlink():
                removed += self._sweep_outgoing(outgoing, cutoff)
            for folder in (incoming, outgoing, session):
                if folder in folder_mtimes and folder_mtimes[folder] < cutoff:
                    try:
                        folder.rmdir()
                    except OSError:
                        pass  # not empty, or already gone
        return removed

    @staticmethod
    def _expired(path: Path, cutoff: float) -> bool:
        try:
            return path.lstat().st_mtime < cutoff
        except OSError:
            return False

    def _sweep_incoming(self, folder: Path, cutoff: float) -> int:
        removed = 0
        for entry in list(folder.iterdir()):
            if entry.is_dir() and not entry.is_symlink():
                continue
            if self._expired(entry, cutoff):
                try:
                    entry.unlink()
                    removed += 1
                except OSError:
                    logger.warning("could not delete an expired incoming attachment")
        return removed

    def _sweep_outgoing(self, folder: Path, cutoff: float) -> int:
        removed = 0
        kept: set[str] = set()
        swept: list[str] = []
        for meta_path in list(folder.glob("*.json")):
            offer_id = meta_path.stem
            meta = _read_json(meta_path)
            if meta is None or not is_valid_id(offer_id) or not {"sha256", "delivered_at"} <= meta.keys():
                continue  # unreadable, or a .json file that was sent: its own record speaks for it
            file_path = folder / f"{offer_id}-{safe_file_name(meta.get('name'))}"
            delivered_at = meta.get("delivered_at")
            delivered_long_ago = isinstance(delivered_at, (int, float)) and delivered_at < cutoff
            if delivered_long_ago or not file_path.exists():
                for path in (file_path, meta_path):
                    if path.exists():
                        _unlink(path)
                        removed += 1
                swept.append(offer_id)
                continue
            kept.update({meta_path.name, file_path.name})
        if swept:
            ledger = folder / SWEPT_LEDGER
            try:
                if not ledger.is_symlink():
                    with open(ledger, "a", encoding="utf-8") as f:
                        f.write("".join(f"{offer_id}\n" for offer_id in swept))
                    # Just written, so it waits out its own 7 days under the age rule below from now on.
                    kept.add(SWEPT_LEDGER)
            except OSError:
                logger.warning("could not record swept outgoing attachments")
        for entry in list(folder.iterdir()):
            if entry.name in kept or (entry.is_dir() and not entry.is_symlink()):
                continue
            # A copy with no readable record can never be served, so it only waits out the plain 7 days.
            if self._expired(entry, cutoff):
                _unlink(entry)
                removed += 1
        return removed


# -- receiving ------------------------------------------------------------------------------------------------


@dataclass
class _OpenTransfer:
    session_id: str
    size: int
    sha256: str
    offset: int
    last_seen: float


def _reject(transfer_id: Any, reason: str) -> dict:
    return {"kind": "reject", "transfer_id": _echo_id(transfer_id), "reason": reason}


def _failed(transfer_id: str, reason: str) -> dict:
    return {"kind": "failed", "transfer_id": transfer_id, "reason": reason}


def _chunk_ack(transfer_id: str, offset: int) -> dict:
    return {"kind": "chunk_ack", "transfer_id": transfer_id, "offset": offset}


class IncomingTransfers:
    """The receiving end of phone-to-computer transfers.

    `handle` takes one `offer` or `chunk` and returns the replies to send back to the phone. Messages for one
    transfer id must be handled one at a time, in arrival order (`TransferRouter` does that); different transfers
    may run concurrently. The resume point lives on disk, so a restarted companion resumes from the `.part` file.

    `session_known(session_id)`, when given, is awaited for every offer; False refuses it as `unknown_session`."""

    def __init__(
        self,
        store: AttachmentStore,
        *,
        session_known: Optional[Callable[[str], Awaitable[bool]]] = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.store = store
        self._session_known = session_known
        self._clock = clock
        self._open: dict[str, _OpenTransfer] = {}

    def open_count(self, session_id: str) -> int:
        return sum(1 for state in self._open.values() if state.session_id == session_id)

    def forget_open(self) -> None:
        """Drops every open offer, keeping what is on disk. Called when the connection to the relay ends: the
        phone must offer again anyway, and its offer finds the bytes already received."""
        self._open.clear()

    def end(self, transfer_id: Any) -> None:
        """Drops one open offer, keeping what is on disk: the relay won't carry the rest of it."""
        if is_valid_id(transfer_id):
            self._open.pop(transfer_id, None)

    def _expire_idle(self) -> None:
        horizon = self._clock() - OPEN_TRANSFER_IDLE_SECONDS
        for transfer_id in [tid for tid, state in self._open.items() if state.last_seen < horizon]:
            del self._open[transfer_id]

    async def handle(self, transfer: dict) -> list[dict]:
        kind = transfer.get("kind")
        try:
            if kind == "offer":
                return await self._offer(transfer)
            if kind == "chunk":
                return await self._chunk(transfer)
        except OSError as exc:
            transfer_id = transfer.get("transfer_id")
            logger.warning("transfer %s: disk error (%s)", _log_id(transfer_id), type(exc).__name__)
            if is_valid_id(transfer_id):
                self._open.pop(transfer_id, None)
            if kind == "offer":
                return [_reject(transfer_id, "storage_error")]
            return [_failed(transfer_id, "storage_error")] if is_valid_id(transfer_id) else []
        return []

    async def _offer(self, offer: dict) -> list[dict]:
        transfer_id, session_id = offer.get("transfer_id"), offer.get("session_id")
        if not (is_valid_id(transfer_id) and is_valid_id(session_id)):
            logger.warning("transfer offer %s refused: invalid id", _log_id(transfer_id))
            return [_reject(transfer_id, "invalid_id")]
        size, sha256, role, name = offer.get("size"), offer.get("sha256"), offer.get("role"), offer.get("name")
        mime = offer.get("mime")
        if (
            not _is_int(size)
            or size < 0
            or not isinstance(sha256, str)
            or not _SHA256_RE.fullmatch(sha256)
            or role not in ROLES
            or not isinstance(name, str)
            or (mime is not None and not isinstance(mime, str))
        ):
            logger.warning("transfer offer %s refused: malformed", transfer_id)
            return [_reject(transfer_id, "malformed")]
        if size > MAX_FILE_BYTES:
            logger.info("transfer offer %s refused: %d bytes is over the limit", transfer_id, size)
            return [_reject(transfer_id, "too_large")]
        if self._session_known is not None and not await self._session_known(session_id):
            logger.info("transfer offer %s refused: unknown session", transfer_id)
            return [_reject(transfer_id, "unknown_session")]

        status, have = await asyncio.to_thread(self._inspect, session_id, transfer_id, size, sha256)
        if status == "complete":
            return [{"kind": "accept", "transfer_id": transfer_id, "have_bytes": size}, {"kind": "complete", "transfer_id": transfer_id}]

        # Checked and reserved with no await in between, so two offers arriving together can't both take the
        # last slot.
        self._expire_idle()
        existing = self._open.get(transfer_id)
        if (existing is None or existing.session_id != session_id) and self.open_count(session_id) >= MAX_OPEN_INCOMING_PER_SESSION:
            logger.info("transfer offer %s refused: session busy", transfer_id)
            return [_reject(transfer_id, "transfer_busy")]
        state = _OpenTransfer(session_id, size, sha256, have, self._clock())
        self._open[transfer_id] = state

        meta = {
            "complete": False,
            "name": safe_file_name(name),
            "mime": mime or DEFAULT_MIME,
            "size": size,
            "sha256": sha256,
            "role": role,
        }
        await asyncio.to_thread(self._begin, session_id, transfer_id, meta, fresh=(status == "fresh"))
        logger.info("transfer %s offered: %d bytes, resuming at %d", transfer_id, size, have)
        replies = [{"kind": "accept", "transfer_id": transfer_id, "have_bytes": have}]
        if have == size:
            replies += await self._finish(transfer_id, state)
        return replies

    def _inspect(self, session_id: str, transfer_id: str, size: int, sha256: str) -> tuple[str, int]:
        """What is on disk for this offer: ("complete", size), ("resume", bytes held) or ("fresh", 0). Only a
        record of the same size and hash counts; the same id with different content starts over."""
        part, meta_path = self.store._incoming_paths(session_id, transfer_id)
        meta = _read_json(meta_path)
        if not meta or meta.get("size") != size or meta.get("sha256") != sha256:
            return "fresh", 0
        if meta.get("complete") is True:
            if self.store.lookup_incoming(session_id, transfer_id) is not None:
                return "complete", size
            return "fresh", 0
        try:
            if part.is_file() and not part.is_symlink():
                have = part.stat().st_size
                if have <= size:
                    return "resume", have
        except OSError:
            pass
        return "fresh", 0

    def _begin(self, session_id: str, transfer_id: str, meta: dict, *, fresh: bool) -> None:
        self.store.ensure_session_dirs(session_id)
        part, meta_path = self.store._incoming_paths(session_id, transfer_id)
        if fresh:
            _unlink(part)  # never write through a symlink someone left in its place
            with open(part, "wb"):
                pass
        _write_json(meta_path, meta)

    async def _chunk(self, chunk: dict) -> list[dict]:
        transfer_id = chunk.get("transfer_id")
        if not is_valid_id(transfer_id):
            logger.warning("transfer chunk %s refused: invalid id", _log_id(transfer_id))
            return [_reject(transfer_id, "invalid_id")]
        state = self._open.get(transfer_id)
        if state is None:
            return [_reject(transfer_id, "not_offered")]
        state.last_seen = self._clock()
        offset, data = chunk.get("offset"), chunk.get("data")
        raw: Optional[bytes] = None
        if _is_int(offset) and isinstance(data, str):
            try:
                raw = base64.b64decode(data, validate=True)
            except (binascii.Error, ValueError):
                raw = None
        if raw is None or len(raw) > MAX_CHUNK_BYTES:
            logger.warning(
                "transfer chunk %s refused: malformed (%d chars of data)",
                transfer_id,
                len(data) if isinstance(data, str) else 0,
            )
            self._open.pop(transfer_id, None)
            return [_failed(transfer_id, "malformed")]
        if offset != state.offset:
            return [_chunk_ack(transfer_id, state.offset)]
        if offset + len(raw) > state.size:
            logger.warning("transfer %s failed: chunk goes past the offered size", transfer_id)
            self._open.pop(transfer_id, None)
            await asyncio.to_thread(self._discard, state.session_id, transfer_id)
            return [_failed(transfer_id, "too_large")]
        if raw:
            state.offset = await asyncio.to_thread(self._append, state.session_id, transfer_id, offset, raw)
        replies = [_chunk_ack(transfer_id, state.offset)]
        if state.offset == state.size:
            replies += await self._finish(transfer_id, state)
        return replies

    def _append(self, session_id: str, transfer_id: str, offset: int, raw: bytes) -> int:
        """Appends `raw` if the file ends exactly at `offset`, and returns where it ends now. The fsync makes the
        returned offset safe to promise: the phone frees those bytes on the ack."""
        part, _meta = self.store._incoming_paths(session_id, transfer_id)
        if part.is_symlink():
            raise OSError("partial file replaced by a link")
        with open(part, "r+b") as f:
            end = f.seek(0, os.SEEK_END)
            if end != offset:
                return end
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
            return end + len(raw)

    async def _finish(self, transfer_id: str, state: _OpenTransfer) -> list[dict]:
        self._open.pop(transfer_id, None)
        ok = await asyncio.to_thread(self._verify_and_keep, state.session_id, transfer_id, state.sha256)
        if ok:
            logger.info("transfer %s complete: %d bytes", transfer_id, state.size)
            return [{"kind": "complete", "transfer_id": transfer_id}]
        logger.warning("transfer %s failed: hash mismatch", transfer_id)
        return [_failed(transfer_id, "hash_mismatch")]

    def _verify_and_keep(self, session_id: str, transfer_id: str, sha256: str) -> bool:
        part, meta_path = self.store._incoming_paths(session_id, transfer_id)
        if _sha256_of(part) != sha256:
            self._discard(session_id, transfer_id)
            return False
        meta = _read_json(meta_path) or {}
        final = self.store.incoming_dir(session_id) / f"{transfer_id}-{safe_file_name(meta.get('name'))}"
        os.replace(part, final)
        meta["complete"] = True
        _write_json(meta_path, meta)
        return True

    def _discard(self, session_id: str, transfer_id: str) -> None:
        part, meta_path = self.store._incoming_paths(session_id, transfer_id)
        _unlink(part)
        _unlink(meta_path)


# -- routing --------------------------------------------------------------------------------------------------


class OutgoingTransferHandler(Protocol):
    """The sending end of computer-to-phone transfers: given the phone's `accept`, `reject`, `chunk_ack`,
    `complete` or `failed` for one of its offers, returns the next messages to send (chunks, or nothing)."""

    async def handle(self, from_device_id: str, transfer: dict) -> list[dict]: ...

    def on_transfer_error(self, transfer_id: Optional[str], detail: Any) -> None: ...

    def forget_open(self) -> None: ...


SendTransfer = Callable[[str, dict], Awaitable[None]]

MAX_UNACKED_CHUNKS = 4
# The relay's refusal of a transfer for the account's plan, and the limits it names (relay/gateway.py).
PLAN_LIMIT = "plan_limit"
_PLAN_LIMITS = frozenset({"attachment_bytes"})
_PHONE_REASONS = frozenset(
    {"invalid_id", "malformed", "too_large", "transfer_busy", "unknown_session", "not_offered", "storage_error",
     "hash_mismatch"}
)


@dataclass
class _InFlight:
    start: int
    end: int
    # Sent before a rewind, from a place the phone no longer expects: its answer is awaited but ignored.
    stale: bool = False


@dataclass
class _Sending:
    file: OutgoingFile
    device_id: str
    last_seen: float
    accepted: bool = False
    next_offset: int = 0
    in_flight: "list[_InFlight]" = field(default_factory=list)


class OutgoingTransfers:
    """The sending end of computer-to-phone transfers.

    `start` offers a kept copy from `outgoing/` to the phone that asked for it. The phone's answers then come
    through `TransferRouter`, one at a time per transfer, and `handle` returns the chunks to send next.

    Everything here is per connection and forgotten when it ends: the phone fetches again and its `accept`
    says where to resume, so no state of ours has to survive a reconnect or a restart.

    The phone answers every chunk with exactly one `chunk_ack`, in order, so each answer belongs to the oldest
    chunk still in flight. An answer that doesn't match where that chunk ended means the phone holds less than
    expected: sending rewinds to the offset it reports, and the answers to chunks already sent past that point
    are consumed without rewinding again."""

    def __init__(self, store: AttachmentStore, *, clock: Callable[[], float] = time.monotonic):
        self.store = store
        self._clock = clock
        self._sending: dict[tuple[str, str], _Sending] = {}

    def forget_open(self) -> None:
        self._sending.clear()

    def _expire_idle(self) -> None:
        horizon = self._clock() - OPEN_TRANSFER_IDLE_SECONDS
        for key in [key for key, state in self._sending.items() if state.last_seen < horizon]:
            del self._sending[key]

    async def start(self, file: OutgoingFile, device_id: str, send: SendTransfer) -> None:
        """Offers `file` to `device_id`. A second fetch of the same file by the same phone starts over from
        that phone's answer."""
        self._expire_idle()
        key = (file.offer_id, device_id)
        state = _Sending(file, device_id, self._clock())
        self._sending[key] = state
        offer = {
            "kind": "offer",
            "transfer_id": file.offer_id,
            "session_id": file.session_id,
            "name": file.name,
            "mime": file.mime,
            "size": file.size,
            "sha256": file.sha256,
            "role": "file",
        }
        logger.info("transfer %s offered to the phone: %d bytes", file.offer_id, file.size)
        try:
            await send(device_id, offer)
        except Exception as exc:
            logger.warning("transfer %s: could not send the offer (%s)", file.offer_id, type(exc).__name__)
            if self._sending.get(key) is state:
                del self._sending[key]

    def on_transfer_error(self, transfer_id: Optional[str], detail: Any) -> None:
        # The relay names the transfer but not the phone, so every download of it stops; a phone that is still
        # there fetches again, unless the refusal was `plan_limit`.
        for key in [key for key in self._sending if key[0] == transfer_id]:
            del self._sending[key]

    async def handle(self, from_device_id: str, transfer: dict) -> list[dict]:
        kind, transfer_id = transfer.get("kind"), transfer.get("transfer_id")
        if not is_valid_id(transfer_id):
            return []
        key = (transfer_id, from_device_id)
        state = self._sending.get(key)
        if state is None:
            # Not ours, from another phone, or from before a reconnect.
            logger.debug("transfer %s: %s with no download in progress", transfer_id, _log_kind(kind))
            return []
        state.last_seen = self._clock()
        size = state.file.size
        if kind == "accept":
            have = transfer.get("have_bytes")
            if not _is_int(have) or have < 0 or have > size:
                have = 0
            state.accepted = True
            state.next_offset = have
            state.in_flight.clear()
            logger.info("transfer %s accepted by the phone, resuming at %d", transfer_id, have)
            return await self._fill(key, state)
        if kind == "chunk_ack":
            offset = transfer.get("offset")
            if not state.accepted or not _is_int(offset) or offset < 0 or offset > size:
                return []
            self._on_ack(state, offset)
            return await self._fill(key, state)
        if kind == "complete":
            del self._sending[key]
            delivered = await asyncio.to_thread(self.store.mark_delivered, state.file.session_id, transfer_id)
            logger.info("transfer %s delivered: %d bytes%s", transfer_id, size, "" if delivered else " (copy gone)")
            return []
        if kind in ("failed", "reject"):
            del self._sending[key]
            reason = transfer.get("reason")
            logger.info(
                "transfer %s stopped: phone answered %s (%s)",
                transfer_id,
                kind,
                reason if reason in _PHONE_REASONS else "<other>",
            )
            return []
        return []

    @staticmethod
    def _on_ack(state: _Sending, offset: int) -> None:
        for index, chunk in enumerate(state.in_flight):
            if not chunk.stale and chunk.end == offset:
                del state.in_flight[: index + 1]
                return
        if state.in_flight:
            answered = state.in_flight.pop(0)
            if answered.stale:
                return
            for chunk in state.in_flight:
                chunk.stale = True
            logger.info("transfer %s: phone holds %d, resending from there", state.file.offer_id, offset)
            state.next_offset = offset
        elif offset < state.next_offset:
            state.next_offset = offset

    async def _fill(self, key: tuple[str, str], state: _Sending) -> list[dict]:
        replies: list[dict] = []
        size = state.file.size
        while len(state.in_flight) < MAX_UNACKED_CHUNKS and state.next_offset < size:
            start = state.next_offset
            length = min(CHUNK_BYTES, size - start)
            try:
                raw = await asyncio.to_thread(_read_at, state.file.path, start, length)
            except OSError as exc:
                logger.warning("transfer %s: could not read the kept copy (%s)", key[0], type(exc).__name__)
                raw = b""
            if len(raw) != length:
                # The copy was swept or cut short underneath us; the phone's next fetch hears `expired`.
                self._sending.pop(key, None)
                return replies
            if self._sending.get(key) is not state:
                return []  # a newer fetch replaced this one while the read ran
            state.in_flight.append(_InFlight(start, start + length))
            state.next_offset = start + length
            replies.append(
                {"kind": "chunk", "transfer_id": key[0], "offset": start, "data": base64.b64encode(raw).decode("ascii")}
            )
        return replies


def _read_at(path: Path, offset: int, length: int) -> bytes:
    with open(path, "rb") as f:
        f.seek(offset)
        return f.read(length)


class TransferRouter:
    """Feeds each transfer's messages, one at a time and in arrival order, to the side that handles them, and
    sends the replies back to the device the message came from.

    One queue and one worker task per transfer id, so a chunk never overtakes the offer or an earlier chunk of
    the same transfer, while different transfers proceed side by side. A worker exits when its queue is empty."""

    def __init__(
        self,
        incoming: IncomingTransfers,
        send: SendTransfer,
        *,
        outgoing: Optional[OutgoingTransferHandler] = None,
    ):
        self._incoming = incoming
        self._send = send
        self._outgoing = outgoing
        self._queues: dict[str, asyncio.Queue] = {}
        self._workers: dict[str, asyncio.Task] = {}

    def dispatch(self, from_device_id: Any, transfer: Any) -> None:
        if not isinstance(transfer, dict):
            logger.warning("dropping transfer that is not an object (%s)", type(transfer).__name__)
            return
        kind, transfer_id, data = transfer.get("kind"), transfer.get("transfer_id"), transfer.get("data")
        logger.debug(
            "transfer %s %s from relay, %d chars of data",
            _log_kind(kind),
            _log_id(transfer_id),
            len(data) if isinstance(data, str) else 0,
        )
        if not isinstance(from_device_id, str) or not from_device_id:
            logger.warning("dropping transfer %s with no sender to answer", _log_id(transfer_id))
            return
        if kind in INCOMING_KINDS:
            handler = "incoming"
        elif kind in OUTGOING_KINDS and self._outgoing is not None:
            handler = "outgoing"
        else:
            logger.warning("dropping transfer %s of kind %s", _log_id(transfer_id), _log_kind(kind))
            return
        # Messages with an unusable id share one queue; the handler refuses each of them.
        self._enqueue(transfer_id if is_valid_id(transfer_id) else "", (from_device_id, handler, transfer))

    def on_transfer_error(self, transfer_id: Any, detail: Any, *, limit: Any = None) -> None:
        """The relay couldn't forward one of this computer's transfer messages (the phone went offline, say), or
        refused the transfer for the account's plan.

        Queued behind that transfer's other messages, so each side sees it in the order it happened."""
        if detail == PLAN_LIMIT:
            logger.info(
                "relay refused transfer %s: plan limit (%s); not retrying",
                _log_id(transfer_id),
                limit if limit in _PLAN_LIMITS else ("paused device" if limit is None else "<other>"),
            )
        else:
            logger.info(
                "relay could not forward transfer %s: %s",
                _log_id(transfer_id),
                detail if detail in ("peer_offline", "transfer_too_large", "malformed_transfer") else "<other>",
            )
        if self._outgoing is not None or detail == PLAN_LIMIT:
            key = transfer_id if is_valid_id(transfer_id) else ""
            self._enqueue(key, (None, "error", {"transfer_id": key or None, "detail": detail}))

    def _enqueue(self, key: str, item: tuple) -> None:
        queue = self._queues.get(key)
        if queue is None:
            queue = self._queues[key] = asyncio.Queue()
        queue.put_nowait(item)
        if key not in self._workers:
            self._workers[key] = asyncio.create_task(self._work(key, queue))

    async def _work(self, key: str, queue: asyncio.Queue) -> None:
        try:
            while not queue.empty():
                from_device_id, handler, transfer = queue.get_nowait()
                try:
                    if handler == "incoming":
                        replies = await self._incoming.handle(transfer)
                    elif handler == "error":
                        if self._outgoing is not None:
                            self._outgoing.on_transfer_error(transfer["transfer_id"], transfer["detail"])
                        # Any other failure leaves a phone upload open for the phone's next offer to resume.
                        if transfer["detail"] == PLAN_LIMIT:
                            self._incoming.end(transfer["transfer_id"])
                        replies = []
                    else:
                        replies = await self._outgoing.handle(from_device_id, transfer)
                    for reply in replies:
                        await self._send(from_device_id, reply)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    # The type only: an exception's message could quote what the phone sent.
                    logger.warning(
                        "transfer %s: handling failed (%s)", _log_id(transfer.get("transfer_id")), type(exc).__name__
                    )
        finally:
            # No await between the empty check above and this, so a message dispatched meanwhile either landed
            # before the check or finds no worker and starts a new one.
            if self._workers.get(key) is asyncio.current_task():
                del self._workers[key]
                self._queues.pop(key, None)

    async def close(self) -> None:
        workers = list(self._workers.values())
        for task in workers:
            await cancel_and_wait(task)
        self._workers.clear()
        self._queues.clear()
