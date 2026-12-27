"""Browsing past Claude Code sessions of a project, read from their transcripts on request.

The events have the shapes the live adapters send, so the phone draws history with the same code as a running session.
Permission requests and "waiting for input" are missing: a transcript does not hold them.
"""
from __future__ import annotations

import json
import os
import re
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from .adapters.events import shorten_tool_input, truncate_tool_result_content
from .attachments import ATTACHMENT_NOTE_HEADER, attachment_kind, is_valid_id, parse_attachment_note
from .projects import DEFAULT_PROJECTS_DIR
from .shown_calls import unlike_a_question

_CWD_SCAN_MAX_LINES = 50  # see companion/projects.py's identical constant for why line count, not bytes
PREVIEW_MAX_CHARS = 140
_TAIL_SCAN_BYTES = 65536  # last ~64KB - enough to find a recent, valid timestamp without reading a huge file
# A transcript can run to 300 MB. Reading it line by line is fine, sending all of its events to the phone is not, and
# what happened last is what someone wants to see.
_MAX_HISTORY_EVENTS = 2000


def parse_time(timestamp: str) -> datetime:
    """A transcript's timestamp. They end in "Z", which `fromisoformat` reads only from Python 3.11 on; the companion
    supports 3.10. Raises ValueError for anything else it cannot read."""
    return datetime.fromisoformat(timestamp[:-1] + "+00:00" if timestamp.endswith("Z") else timestamp)


@dataclass(frozen=True)
class SessionSummary:
    session_id: str
    last_modified_at: str  # ISO8601 - the transcript's own last recorded activity timestamp, falling back to file mtime only if that's unparseable
    preview: Optional[str]  # first human message, truncated - for a readable list row


def list_project_sessions(project_path: str, projects_dir: Optional[str] = None) -> list[SessionSummary]:
    """Every past session of `project_path`, newest first. Folders are compared with their symlinks resolved: the CLI
    writes the resolved one into its transcript (macOS /tmp becomes /private/tmp), callers may hold either."""
    resolved_project_path = os.path.realpath(project_path)
    root = Path(projects_dir if projects_dir is not None else DEFAULT_PROJECTS_DIR)
    if not root.is_dir():
        return []

    summaries = []
    for project_dir in root.iterdir():
        if not project_dir.is_dir():
            continue
        for transcript in project_dir.glob("*.jsonl"):
            transcript_cwd = _read_cwd(transcript)
            if transcript_cwd is None or os.path.realpath(transcript_cwd) != resolved_project_path:
                continue
            summaries.append(_summarize(transcript))
    summaries.sort(key=lambda s: s.last_modified_at, reverse=True)
    return summaries


def find_transcript(session_id: str, projects_dir: Optional[str] = None) -> Optional[Path]:
    """The file with this session's conversation, or None when there is none. Session ids are unique UUIDs, so which
    project subdirectory holds this one doesn't need to be known ahead of time.

    The id comes from the phone and becomes a path, so it is held to a plain id and the file it names must really be
    under the folder: a symlink can point anywhere whatever the id looks like."""
    root = Path(projects_dir if projects_dir is not None else DEFAULT_PROJECTS_DIR)
    if not is_valid_id(session_id) or not root.is_dir():
        return None
    resolved_root = root.resolve()
    return next(
        (
            candidate
            for p in root.iterdir()
            if p.is_dir()
            and (candidate := p / f"{session_id}.jsonl").is_file()
            and candidate.resolve().is_relative_to(resolved_root)
        ),
        None,
    )


def find_transcript_cwd(session_id: str, projects_dir: Optional[str] = None) -> Optional[str]:
    """The folder to resume a session in after a restart of the companion. None when there is no transcript with this
    id, or it names no folder."""
    transcript = find_transcript(session_id, projects_dir)
    if transcript is None:
        return None
    return _read_cwd(transcript)


def has_conversation(transcript: Path) -> bool:
    """Whether anything was said in it. Claude Code also makes one for a chat that was only opened, which cannot be gone
    on with. Reads no further than the first message."""
    try:
        with open(transcript, encoding="utf-8", errors="replace") as f:
            for line in f:
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if _readable_events(entry, {}):
                    return True
    except OSError:
        pass
    return False


def last_activity_at(session_id: str, projects_dir: Optional[str] = None) -> Optional[datetime]:
    """When this past session was last active, as `list_project_sessions` reports it - None if no transcript with
    this session_id exists anywhere under projects_dir."""
    transcript = find_transcript(session_id, projects_dir)
    if transcript is None:
        return None
    return datetime.fromtimestamp(_last_activity(transcript), tz=timezone.utc)


def asked_at(session_id: str, projects_dir: Optional[str] = None) -> Optional[float]:
    """When the last message was put to the agent in this conversation, by whoever. None when none can be found near its
    end."""
    transcript = find_transcript(session_id, projects_dir)
    for entry in latest_entries(transcript) if transcript is not None else ():
        content = (entry.get("message") or {}).get("content") if entry.get("type") == "user" else None
        # A tool's result is filed as a message of the user's as well.
        if content is None or entry.get("isSidechain") or (isinstance(content, list) and any(
            isinstance(block, dict) and block.get("type") == "tool_result" for block in content
        )):
            continue
        try:
            return parse_time(entry["timestamp"]).timestamp()
        except (KeyError, TypeError, ValueError, AttributeError):
            continue
    return None


def answered_at(session_id: str, projects_dir: Optional[str] = None) -> Optional[float]:
    """When the agent last answered in this conversation, whoever asked: this companion, VS Code or a terminal. A refusal
    is written down like an answer and is none. None when there is no such conversation."""
    transcript = find_transcript(session_id, projects_dir)
    for entry in latest_entries(transcript) if transcript is not None else ():
        if entry.get("type") != "assistant" or entry.get("isApiErrorMessage") or entry.get("isSidechain"):
            continue
        try:
            return parse_time(entry["timestamp"]).timestamp()
        except (KeyError, TypeError, ValueError, AttributeError):
            continue
    return None


def read_session_history(session_id: str, projects_dir: Optional[str] = None) -> Optional[list[dict]]:
    """Every normalized event for one past session, in order - None if no
    transcript with this session_id exists anywhere under projects_dir."""
    transcript = find_transcript(session_id, projects_dir)
    if transcript is None:
        return None

    events: list[dict] = []
    tool_started_at: dict[str, str] = {}
    try:
        with open(transcript, encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    continue
                events.extend(_readable_events(entry, tool_started_at))
    except OSError:
        # Deleted since it was found.
        return None

    if len(events) > _MAX_HISTORY_EVENTS:
        events = [{"type": "error", "timestamp": "", "data": {"message": f"History truncated - showing the most recent {_MAX_HISTORY_EVENTS} of {len(events)} events."}}] + events[-_MAX_HISTORY_EVENTS:]
    return events


def _read_cwd(transcript: Path) -> Optional[str]:
    try:
        with open(transcript, "rb") as f:
            for _ in range(_CWD_SCAN_MAX_LINES):
                line = f.readline()
                if not line:
                    break
                try:
                    entry = json.loads(line)
                except (json.JSONDecodeError, UnicodeDecodeError):
                    continue
                cwd = entry.get("cwd") if isinstance(entry, dict) else None
                if isinstance(cwd, str) and cwd:
                    return cwd
    except OSError:
        return None
    return None


# What a session can be named by, the best last: how the person's first message begins, the title Claude Code makes up
# for it, and the one the person or the app gave it.
BY_REQUEST, BY_CLAUDE, BY_PERSON = 0, 1, 2
_TITLES = {"ai-title": (BY_CLAUDE, "aiTitle"), "custom-title": (BY_PERSON, "customTitle")}


def name_in(entry: Any) -> Optional[tuple[int, str]]:
    """The name an entry of a transcript gives its session, with how good that name is."""
    if not isinstance(entry, dict):
        return None
    if entry.get("type") in _TITLES:
        kind, key = _TITLES[entry["type"]]
        text = entry.get(key)
    else:
        kind = BY_REQUEST
        message = entry.get("message") if entry.get("type") == "user" else None
        says = isinstance(message, dict) and entry.get("isMeta") is not True
        text = _first_words(message.get("content")) if says else None
    return (kind, text[:PREVIEW_MAX_CHARS]) if isinstance(text, str) and text.strip() else None


def session_name(transcript: Path) -> Optional[tuple[int, str]]:
    """The name the session has now. Claude Code writes the titles again and again as the file grows, so they stand near
    its end."""
    names = [name for entry in latest_entries(transcript) if (name := name_in(entry)) and name[0] > BY_REQUEST]
    if names:
        return max(names, key=lambda name: name[0])
    request = first_request(transcript)
    return (BY_REQUEST, request) if request else None


def first_request(transcript: Path) -> Optional[str]:
    """How the person's first message begins. None when they have said nothing yet."""
    try:
        with open(transcript, encoding="utf-8", errors="replace") as f:
            for line in f:
                try:
                    name = name_in(json.loads(line))
                except json.JSONDecodeError:
                    continue
                if name and name[0] == BY_REQUEST:
                    return name[1]
    except OSError:
        pass
    return None


def _summarize(transcript: Path) -> SessionSummary:
    return SessionSummary(
        session_id=transcript.stem,
        last_modified_at=datetime.fromtimestamp(_last_activity(transcript), tz=timezone.utc).isoformat(),
        preview=first_request(transcript),
    )


def _last_activity(transcript: Path) -> float:
    last_activity = _read_last_timestamp(transcript)
    if last_activity is None:
        # Second best: a backup or a sync tool changes a file's time without anything having been said in it.
        try:
            last_activity = transcript.stat().st_mtime
        except OSError:
            last_activity = 0.0
    return last_activity


def latest_entries(transcript: Path, last_bytes: int = _TAIL_SCAN_BYTES) -> Iterator[dict]:
    """The entries in the last part of the transcript, newest first. A transcript can run to hundreds of
    MB, so it is not read whole; the first line of that part may be cut off, and is passed over like any other that
    does not parse."""
    try:
        size = transcript.stat().st_size
        with open(transcript, "rb") as f:
            f.seek(max(0, size - last_bytes))
            tail = f.read()
    except OSError:
        return

    for raw_line in reversed(tail.split(b"\n")):
        line = raw_line.strip()
        if not line:
            continue
        try:
            entry = json.loads(line)
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        if isinstance(entry, dict):
            yield entry


def _read_last_timestamp(transcript: Path) -> Optional[float]:
    """The transcript's own last recorded activity time (epoch seconds)."""
    for entry in latest_entries(transcript):
        timestamp = entry.get("timestamp")
        if not isinstance(timestamp, str):
            continue
        try:
            return parse_time(timestamp).timestamp()
        except ValueError:
            continue
    return None


def last_cwd(transcript: Path) -> Optional[str]:
    """The folder the session is in now, which can be another one than it began in. None when no line names one."""
    for entry in latest_entries(transcript):
        cwd = entry.get("cwd")
        if isinstance(cwd, str) and cwd:
            return cwd
    return _read_cwd(transcript)


# How text begins that Claude Code or an app puts into a transcript as a message of the user. It is not the person
# speaking: shown as their words it would be noise, and it would crowd their real requests out of a summary.
_MACHINE_TEXT_PREFIXES = (
    "<task-notification",
    "<command-",
    "<local-command",
    "<system-reminder",
    "<ide_",
    "<bash-",
    "<ci-monitor-event",
    "<side-sessions-event",
    "<scheduled-task",
    "<agent-message",
    "Another Claude session sent a message",
    "[Request interrupted",
    "This session is being continued",
)


# What Claude is to know beside a person's message, which the app puts in front of it: Claude Desktop about itself, in the
# same text, VS Code about the open file and the marked lines, in one of its own.
_NOTE = re.compile(r"\s*<(system-reminder|ide_[a-z_]+)>.*?</\1>", re.DOTALL)


def persons_words(text: Any) -> Optional[str]:
    """What the person said in a text of a message of theirs. None when none of it is theirs."""
    if not isinstance(text, str):
        return None
    start = 0
    while (note := _NOTE.match(text, start)) is not None:
        start = note.end()
    words = text[start:].strip() if start else text
    return None if not words.strip() or words.lstrip().startswith(_MACHINE_TEXT_PREFIXES) else words


def _first_words(content: Any) -> Optional[str]:
    """Of the first text in a message that holds any of the person's."""
    texts = [content] if isinstance(content, str) else [
        block.get("text")
        for block in (content if isinstance(content, list) else ())
        if isinstance(block, dict) and block.get("type") == "text" and not _is_attachment_note(block.get("text"))
    ]
    return next((words for text in texts if (words := persons_words(text)) is not None), None)


def _is_attachment_note(text: Any) -> bool:
    return isinstance(text, str) and text.startswith(ATTACHMENT_NOTE_HEADER)


def _message_with_attachments(content: list, timestamp: str) -> Optional[dict]:
    """One `user_message` for a user entry carrying pictures or the attachments path note: the caption as its
    text, and attachments rebuilt from the note, so the phone shows one bubble with its album. None for an entry
    with neither. Picture data never leaves this function; a picture with no note (one pasted in the terminal)
    is listed without a name."""
    blocks = [b for b in content if isinstance(b, dict)]
    notes = [b.get("text") for b in blocks if b.get("type") == "text" and _is_attachment_note(b.get("text"))]
    images = [b for b in blocks if b.get("type") == "image"]
    if not notes and not images:
        return None
    texts = [b.get("text") for b in blocks if b.get("type") == "text" and not _is_attachment_note(b.get("text"))]
    caption = "\n\n".join(words for text in texts if (words := persons_words(text)) is not None)
    attachments: list[dict] = []
    for note in notes:
        attachments.extend(parse_attachment_note(note) or [])
    if not notes:
        for image in images:
            source = image.get("source") if isinstance(image.get("source"), dict) else {}
            mime = source.get("media_type") if isinstance(source.get("media_type"), str) else "image/*"
            attachments.append({"id": None, "name": "image", "mime": mime, "size": None, "kind": attachment_kind(mime), "role": "embed"})
    return {"type": "user_message", "timestamp": timestamp, "data": {"text": caption, "attachments": attachments}}


def _readable_events(entry: Any, tool_started_at: dict[str, str]) -> list[dict]:
    """The events of one transcript line, none for a line in a shape this does not know. The transcript belongs to
    Claude Code and its format can change; one such line must not cost the user the rest of the session."""
    try:
        return _events_from_entry(entry, tool_started_at)
    except (AttributeError, KeyError, TypeError):
        return []


def _events_from_entry(entry: dict, tool_started_at: dict[str, str]) -> list[dict]:
    entry_type = entry.get("type")
    timestamp = entry.get("timestamp") or ""
    content = entry.get("message", {}).get("content")
    if content is None:
        return []

    events: list[dict] = []
    if entry_type == "assistant":
        for block in content if isinstance(content, list) else []:
            if block.get("type") == "text":
                events.append({"type": "assistant_message", "timestamp": timestamp, "data": {"text": block["text"]}})
            elif block.get("type") == "tool_use":
                if timestamp:
                    tool_started_at[block["id"]] = timestamp
                events.append(
                    {
                        "type": "tool_call",
                        "timestamp": timestamp,
                        "data": {
                            "tool_use_id": block["id"],
                            "tool": block["name"],
                            "input": unlike_a_question(block.get("name"), shorten_tool_input(block.get("input"))),
                        },
                    }
                )
    elif entry_type == "user":
        is_the_persons = entry.get("isMeta") is not True
        if isinstance(content, str):
            if is_the_persons and (words := persons_words(content)) is not None:
                events.append({"type": "user_message", "timestamp": timestamp, "data": {"text": words}})
        elif isinstance(content, list):
            with_attachments = _message_with_attachments(content, timestamp)
            if with_attachments is not None:
                events.append(with_attachments)
                content = [b for b in content if isinstance(b, dict) and b.get("type") == "tool_result"]
            for block in content:
                if block.get("type") == "tool_result":
                    tool_use_id = block.get("tool_use_id")
                    events.append(
                        {
                            "type": "tool_result",
                            "timestamp": timestamp,
                            "data": {
                                "tool_use_id": tool_use_id,
                                "content": truncate_tool_result_content(block.get("content")),
                                "is_error": bool(block.get("is_error", False)),
                                "duration_ms": _duration_since(tool_started_at, tool_use_id, timestamp),
                            },
                        }
                    )
                elif block.get("type") == "text" and is_the_persons and (words := persons_words(block["text"])) is not None:
                    events.append({"type": "user_message", "timestamp": timestamp, "data": {"text": words}})
    return events


# How much of a transcript's end read_recent_events starts with, and where it stops widening.
_RECENT_BYTES = 1024 * 1024
_MAX_RECENT_BYTES = 16 * 1024 * 1024


def read_recent_events(session_id: str, projects_dir: Optional[str] = None, *, at_least: int = 100) -> Optional[list[dict]]:
    """A session's latest events, reading only the end of its transcript. A long session's file runs to hundreds of
    megabytes, and the catch-up asks about dozens at once while the phone waits: read whole, that takes longer than
    the phone does. The span widens until it holds `at_least` events, as single lines can be very large (pasted
    images). None if there is no such transcript."""
    transcript = find_transcript(session_id, projects_dir)
    if transcript is None:
        return None
    span = _RECENT_BYTES
    while True:
        try:
            with open(transcript, "rb") as f:
                size = f.seek(0, os.SEEK_END)
                f.seek(max(size - span, 0))
                lines = f.read().split(b"\n")
        except OSError:
            return None
        if span < size:
            lines = lines[1:]  # the first one is cut off
        events: list[dict] = []
        tool_started_at: dict[str, str] = {}
        for line in lines:
            try:
                entry = json.loads(line)
            except ValueError:  # blank, half-written or not text
                continue
            events.extend(_readable_events(entry, tool_started_at))
        if len(events) >= at_least or span >= size or span >= _MAX_RECENT_BYTES:
            return events
        span *= 4


def _duration_since(tool_started_at: dict[str, str], tool_use_id: Optional[str], result_timestamp: str) -> Optional[float]:
    """How long a call took, by the transcript's own timestamps."""
    started = tool_started_at.pop(tool_use_id, None) if tool_use_id else None
    if started is None or not result_timestamp:
        return None
    try:
        start = parse_time(started)
        end = parse_time(result_timestamp)
    except ValueError:
        return None
    return max((end - start).total_seconds() * 1000, 0.0)


def read_history_page(
    session_id: str, projects_dir: Optional[str] = None, *, limit: int, skip: int
) -> tuple[Optional[list[dict]], bool]:
    """`limit` events of a session after leaving out its `skip` newest, and whether older ones remain. Reads only as
    much of the transcript's end as that takes, so the first pages of a long session cost the same as a short one's."""
    wanted = skip + limit
    events = None
    if wanted < _MAX_HISTORY_EVENTS:
        events = read_recent_events(session_id, projects_dir, at_least=wanted + 1)
    if events is None or len(events) <= wanted:
        events = read_session_history(session_id, projects_dir)
    if events is None:
        return None, False
    end = max(0, len(events) - skip)
    start = max(0, end - limit)
    return events[start:end], start > 0
