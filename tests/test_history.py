"""Tests for companion/history.py against real transcript fixtures - no
mocking of file I/O, per the project's convention for git_status.py's and
projects.py's tests.
"""
from __future__ import annotations

import json

import pytest

from companion import history
from companion.history import find_transcript_cwd, list_project_sessions, read_recent_events, read_session_history


def _write_transcript(path, entries) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for entry in entries:
            f.write(json.dumps(entry) + "\n")


# --- lines in a shape this does not know, and older Pythons -------------------------------------------------


_ODD_LINES = [
    {"type": "assistant", "message": "plain text"},
    {"type": "assistant", "message": {"content": ["not a block"]}},
    {"type": "assistant", "message": {"content": [{"type": "text"}]}},
    ["not", "an", "object"],
]


def test_a_damaged_transcript_costs_neither_the_list_nor_its_own_other_lines(tmp_path):
    """A line cut off in the middle of a letter, as a crash of the computer leaves it, is not valid text."""
    project = tmp_path / "project"
    project.mkdir()
    cwd = {"type": "system", "cwd": str(project)}
    said = {"type": "user", "cwd": str(project), "message": {"content": "hello"}}
    _write_transcript(tmp_path / "all" / "-p" / "good.jsonl", [cwd, said])
    damaged = tmp_path / "all" / "-p" / "damaged.jsonl"
    _write_transcript(damaged, [["not", "an", "object"], cwd])
    with open(damaged, "ab") as f:
        f.write(b'{"type": "user", "message": {"content": "\xd0\n' + json.dumps(said).encode() + b"\n[]\n")

    listed = list_project_sessions(str(project), str(tmp_path / "all"))

    assert {(s.session_id, s.preview) for s in listed} == {("good", "hello"), ("damaged", "hello")}
    assert [e["data"]["text"] for e in read_session_history("damaged", str(tmp_path / "all"))] == ["hello"]


def test_one_odd_line_does_not_cost_the_rest_of_the_session(tmp_path):
    said = {"type": "assistant", "cwd": "/x", "message": {"content": [{"type": "text", "text": "still here"}]}}
    _write_transcript(tmp_path / "-x" / "s1.jsonl", [*_ODD_LINES, said])

    for read in (read_session_history, read_recent_events):
        assert [e["data"]["text"] for e in read("s1", str(tmp_path))] == ["still here"]


def test_one_odd_line_does_not_hide_a_projects_past_sessions(tmp_path):
    asked = {"type": "user", "cwd": "/x", "message": {"role": "user", "content": "hello"}}
    _write_transcript(tmp_path / "-x" / "s1.jsonl", [asked | {"message": "plain text"}, *_ODD_LINES[:3], asked])

    assert [s.preview for s in list_project_sessions("/x", str(tmp_path))] == ["hello"]


def test_timestamps_are_read_on_a_python_whose_fromisoformat_does_not_take_a_z(tmp_path, monkeypatch):
    from datetime import datetime

    class Python310(datetime):
        @classmethod
        def fromisoformat(cls, text):
            if text.endswith("Z"):
                raise ValueError(f"Invalid isoformat string: {text!r}")
            return datetime.fromisoformat(text)

    monkeypatch.setattr(history, "datetime", Python310)

    assert history.parse_time("2026-12-25T10:00:01.500Z").timestamp() == 1798192801.5
    assert history.parse_time("2026-12-25T12:00:01.500+02:00").timestamp() == 1798192801.5
    with pytest.raises(ValueError):
        history.parse_time("yesterday")


def test_list_project_sessions_finds_transcripts_matching_the_given_cwd(tmp_path):
    projects_dir = tmp_path / "claude-projects"
    _write_transcript(
        projects_dir / "-a" / "session-1.jsonl",
        [{"type": "user", "cwd": "/Users/x/app", "message": {"role": "user", "content": "hi"}}],
    )
    _write_transcript(
        projects_dir / "-b" / "session-2.jsonl",
        [{"type": "user", "cwd": "/Users/x/other", "message": {"role": "user", "content": "hi"}}],
    )

    found = list_project_sessions("/Users/x/app", str(projects_dir))

    assert [s.session_id for s in found] == ["session-1"]


def test_list_project_sessions_finds_cwd_past_a_large_early_entry(tmp_path):
    """Same regression as companion/projects.py's identical case: a large
    early entry with no cwd must not push the real cwd-bearing line past
    the scan window."""
    projects_dir = tmp_path / "claude-projects"
    project_dir = projects_dir / "-a"
    project_dir.mkdir(parents=True)
    large_entry = {"type": "system", "text": "x" * 20000}
    with open(project_dir / "session-1.jsonl", "w") as f:
        f.write(json.dumps(large_entry) + "\n")
        f.write(json.dumps({"type": "user", "cwd": "/Users/x/app", "message": {"role": "user", "content": "hi"}}) + "\n")

    found = list_project_sessions("/Users/x/app", str(projects_dir))

    assert [s.session_id for s in found] == ["session-1"]


def test_list_project_sessions_captures_first_user_message_as_preview(tmp_path):
    projects_dir = tmp_path / "claude-projects"
    _write_transcript(
        projects_dir / "-a" / "session-1.jsonl",
        [
            {"type": "user", "cwd": "/Users/x/app", "message": {"role": "user", "content": "fix the login bug"}},
            {"type": "assistant", "cwd": "/Users/x/app", "message": {"role": "assistant", "content": [{"type": "text", "text": "sure"}]}},
        ],
    )

    found = list_project_sessions("/Users/x/app", str(projects_dir))

    assert found[0].preview == "fix the login bug"


def test_list_project_sessions_truncates_a_long_preview(tmp_path):
    projects_dir = tmp_path / "claude-projects"
    long_text = "x" * 500
    _write_transcript(
        projects_dir / "-a" / "session-1.jsonl",
        [{"type": "user", "cwd": "/Users/x/app", "message": {"role": "user", "content": long_text}}],
    )

    found = list_project_sessions("/Users/x/app", str(projects_dir))

    assert len(found[0].preview) == 140


def test_list_project_sessions_orders_newest_first(tmp_path):
    import os
    import time

    projects_dir = tmp_path / "claude-projects"
    _write_transcript(
        projects_dir / "-a" / "session-old.jsonl",
        [{"type": "user", "cwd": "/Users/x/app", "message": {"role": "user", "content": "hi"}}],
    )
    old_path = projects_dir / "-a" / "session-old.jsonl"
    os.utime(old_path, (time.time() - 3600, time.time() - 3600))
    _write_transcript(
        projects_dir / "-a" / "session-new.jsonl",
        [{"type": "user", "cwd": "/Users/x/app", "message": {"role": "user", "content": "hi"}}],
    )

    found = list_project_sessions("/Users/x/app", str(projects_dir))

    assert [s.session_id for s in found] == ["session-new", "session-old"]


def test_last_modified_at_uses_the_transcripts_own_last_timestamp_not_file_mtime(tmp_path):
    """Regression test: a real session's "last used" time reading wrong -
    the filesystem's mtime can be skewed by anything that touches the file
    without real new conversation content (backups, sync tools, etc.), so
    it must not be the primary signal when the transcript's own last
    recorded activity timestamp is available and parseable."""
    import os
    import time

    projects_dir = tmp_path / "claude-projects"
    transcript = projects_dir / "-a" / "session-1.jsonl"
    _write_transcript(
        transcript,
        [
            {"type": "user", "cwd": "/Users/x/app", "timestamp": "2026-08-01T10:00:00.000Z", "message": {"role": "user", "content": "hi"}},
            {"type": "assistant", "timestamp": "2026-08-01T10:05:00.000Z", "message": {"role": "assistant", "content": [{"type": "text", "text": "done"}]}},
        ],
    )
    # Simulate a filesystem mtime that has drifted far from the real
    # conversation activity - e.g. a backup tool touching the file.
    stale_mtime = time.time() - 3600 * 24 * 30
    os.utime(transcript, (stale_mtime, stale_mtime))

    found = list_project_sessions("/Users/x/app", str(projects_dir))

    assert found[0].last_modified_at == "2026-08-01T10:05:00+00:00"


def test_last_modified_at_falls_back_to_file_mtime_with_no_parseable_timestamp(tmp_path):
    import os
    import time

    projects_dir = tmp_path / "claude-projects"
    transcript = projects_dir / "-a" / "session-1.jsonl"
    _write_transcript(
        transcript,
        [{"type": "user", "cwd": "/Users/x/app", "message": {"role": "user", "content": "hi"}}],  # no timestamp field
    )
    known_mtime = time.time() - 3600
    os.utime(transcript, (known_mtime, known_mtime))

    found = list_project_sessions("/Users/x/app", str(projects_dir))

    from datetime import datetime, timezone

    assert found[0].last_modified_at == datetime.fromtimestamp(known_mtime, tz=timezone.utc).isoformat()


def test_last_modified_at_finds_the_last_timestamp_past_a_large_entry_near_the_tail(tmp_path, monkeypatch):
    """Mirrors the existing cwd-scan regression test's shape, but for the
    tail-scan: a large entry sitting near (but not at) the very end must
    not push the real last timestamp outside the scanned window."""
    import companion.history as history_module

    monkeypatch.setattr(history_module, "_TAIL_SCAN_BYTES", 200)

    projects_dir = tmp_path / "claude-projects"
    transcript = projects_dir / "-a" / "session-1.jsonl"
    transcript.parent.mkdir(parents=True)
    with open(transcript, "w") as f:
        f.write(json.dumps({"type": "user", "cwd": "/Users/x/app", "timestamp": "2026-08-01T00:00:00.000Z", "message": {"role": "user", "content": "hi"}}) + "\n")
        f.write(json.dumps({"type": "system", "text": "x" * 5000}) + "\n")  # large, no timestamp field
        f.write(json.dumps({"type": "assistant", "timestamp": "2026-08-01T00:05:00.000Z", "message": {"role": "assistant", "content": []}}) + "\n")

    found = list_project_sessions("/Users/x/app", str(projects_dir))

    assert found[0].last_modified_at == "2026-08-01T00:05:00+00:00"


def test_list_project_sessions_matches_cwd_through_a_symlink(tmp_path):
    """Regression test: a real session vanishing from history purely from
    a path-string mismatch, not any real absence of history. The real
    `claude` CLI subprocess resolves symlinks before writing `cwd` into
    its transcript (confirmed empirically - macOS's own /tmp resolves to
    /private/tmp), but a caller here may still be holding the unresolved
    form (e.g. whatever path the phone originally sent to start the
    session) - a raw string comparison would silently drop a real,
    matching session."""
    projects_dir = tmp_path / "claude-projects"
    real_dir = tmp_path / "real-project"
    real_dir.mkdir()
    symlinked_dir = tmp_path / "project-via-symlink"
    symlinked_dir.symlink_to(real_dir)

    # The transcript records the *resolved* cwd, same as the real
    # subprocess does.
    _write_transcript(
        projects_dir / "-a" / "session-1.jsonl",
        [{"type": "user", "cwd": str(real_dir), "message": {"role": "user", "content": "hi"}}],
    )

    # The caller passes the *unresolved* (symlinked) form.
    found = list_project_sessions(str(symlinked_dir), str(projects_dir))

    assert [s.session_id for s in found] == ["session-1"]


def test_list_project_sessions_for_unknown_cwd_returns_empty(tmp_path):
    projects_dir = tmp_path / "claude-projects"
    _write_transcript(
        projects_dir / "-a" / "session-1.jsonl",
        [{"type": "user", "cwd": "/Users/x/app", "message": {"role": "user", "content": "hi"}}],
    )

    assert list_project_sessions("/Users/x/does-not-exist", str(projects_dir)) == []


def test_read_session_history_normalizes_the_full_conversation(tmp_path):
    projects_dir = tmp_path / "claude-projects"
    _write_transcript(
        projects_dir / "-a" / "session-1.jsonl",
        [
            {"type": "user", "cwd": "/Users/x/app", "timestamp": "2026-01-01T00:00:00Z", "message": {"role": "user", "content": "add tests"}},
            {
                "type": "assistant",
                "timestamp": "2026-01-01T00:00:01Z",
                "message": {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": "On it"},
                        {"type": "tool_use", "id": "tool-1", "name": "Bash", "input": {"command": "pytest"}},
                    ],
                },
            },
            {
                "type": "user",
                "timestamp": "2026-01-01T00:00:02Z",
                "message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "tool-1", "content": "3 passed"}]},
            },
        ],
    )

    events = read_session_history("session-1", str(projects_dir))

    assert [e["type"] for e in events] == ["user_message", "assistant_message", "tool_call", "tool_result"]
    assert events[0]["data"]["text"] == "add tests"
    assert events[2]["data"]["tool"] == "Bash"
    assert events[3]["data"]["tool_use_id"] == "tool-1"
    assert events[3]["data"]["content"] == "3 passed"


def test_read_session_history_for_unknown_session_id_returns_none(tmp_path):
    projects_dir = tmp_path / "claude-projects"
    projects_dir.mkdir()

    assert read_session_history("no-such-session", str(projects_dir)) is None


def test_find_transcript_cwd_locates_the_cwd_for_a_resumable_session(tmp_path):
    projects_dir = tmp_path / "claude-projects"
    _write_transcript(
        projects_dir / "-a" / "session-1.jsonl",
        [{"type": "user", "cwd": "/Users/x/app", "message": {"role": "user", "content": "hi"}}],
    )

    assert find_transcript_cwd("session-1", str(projects_dir)) == "/Users/x/app"


def test_find_transcript_cwd_for_unknown_session_id_returns_none(tmp_path):
    projects_dir = tmp_path / "claude-projects"
    projects_dir.mkdir()

    assert find_transcript_cwd("no-such-session", str(projects_dir)) is None


def test_read_session_history_skips_unparseable_lines(tmp_path):
    projects_dir = tmp_path / "claude-projects"
    transcript = projects_dir / "-a" / "session-1.jsonl"
    transcript.parent.mkdir(parents=True)
    with open(transcript, "w") as f:
        f.write("not json at all\n")
        f.write(json.dumps({"type": "user", "cwd": "/Users/x/app", "message": {"role": "user", "content": "hi"}}) + "\n")

    events = read_session_history("session-1", str(projects_dir))

    assert [e["type"] for e in events] == ["user_message"]


def test_read_session_history_computes_duration_ms_for_tool_results(tmp_path):
    """Regression test: tool_started_at was populated on tool_use but
    never read back - every historical tool_result silently had no
    duration_ms, unlike the live observe/SDK adapters' equivalent events."""
    projects_dir = tmp_path / "claude-projects"
    _write_transcript(
        projects_dir / "-a" / "session-1.jsonl",
        [
            {
                "type": "assistant",
                "timestamp": "2026-01-01T00:00:00Z",
                "message": {
                    "role": "assistant",
                    "content": [{"type": "tool_use", "id": "tool-1", "name": "Bash", "input": {"command": "pytest"}}],
                },
            },
            {
                "type": "user",
                "timestamp": "2026-01-01T00:00:02.5Z",
                "message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "tool-1", "content": "3 passed"}]},
            },
        ],
    )

    events = read_session_history("session-1", str(projects_dir))

    result_event = next(e for e in events if e["type"] == "tool_result")
    assert result_event["data"]["duration_ms"] == pytest.approx(2500, abs=1)


def test_read_session_history_truncates_when_over_the_event_cap(tmp_path):
    projects_dir = tmp_path / "claude-projects"
    entries = [
        {"type": "user", "timestamp": "2026-01-01T00:00:00Z", "message": {"role": "user", "content": f"turn {i}"}}
        for i in range(2100)
    ]
    _write_transcript(projects_dir / "-a" / "session-1.jsonl", entries)

    events = read_session_history("session-1", str(projects_dir))

    assert len(events) == 2001  # cap + one truncation marker
    assert events[0]["type"] == "error"
    assert "truncated" in events[0]["data"]["message"]
    assert events[-1]["data"]["text"] == "turn 2099"  # kept the most recent, not the oldest


def test_read_session_history_returns_none_if_the_transcript_becomes_unreadable(tmp_path, monkeypatch):
    projects_dir = tmp_path / "claude-projects"
    _write_transcript(
        projects_dir / "-a" / "session-1.jsonl",
        [{"type": "user", "cwd": "/Users/x/app", "message": {"role": "user", "content": "hi"}}],
    )

    real_open = open

    def _flaky_open(path, *args, **kwargs):
        if str(path).endswith("session-1.jsonl"):
            raise OSError("disappeared mid-read")
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr("builtins.open", _flaky_open)

    assert read_session_history("session-1", str(projects_dir)) is None


def _attachment_entry(tmp_path):
    """A user transcript line as the SDK adapter sends a message with a picture, its original and a PDF."""
    from companion.attachments import AttachmentStore, IncomingFile, format_attachment_note

    incoming = AttachmentStore(tmp_path / "attachments").ensure_session_dirs("session-1") / "incoming"
    files = []
    for transfer_id, name, mime, role, data in [
        ("ab-12", "shot (1).jpg", "image/jpeg", "embed", b"jpeg"),
        ("cd34", "shot (1).heic", "image/heic", "original", b"heic-bytes"),
        ("ef56", "report.pdf", "application/pdf", "file", b"%PDF"),
    ]:
        path = incoming / f"{transfer_id}-{name}"
        path.write_bytes(data)
        files.append(IncomingFile(transfer_id, "session-1", path, name, mime, len(data), role, "0" * 64))
    files[2].path.unlink()  # swept since: still listed, with no size
    return {
        "type": "user",
        "cwd": "/Users/x/app",
        "timestamp": "2026-01-01T00:00:00Z",
        "message": {
            "role": "user",
            "content": [
                {"type": "text", "text": "what is this?"},
                {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": "anBlZw=="}},
                {"type": "text", "text": format_attachment_note(files)},
            ],
        },
    }


def test_a_message_with_attachments_is_one_user_message_with_its_album(tmp_path):
    projects_dir = tmp_path / "claude-projects"
    _write_transcript(projects_dir / "-a" / "session-1.jsonl", [_attachment_entry(tmp_path)])

    events = read_session_history("session-1", str(projects_dir))

    assert events == [
        {
            "type": "user_message",
            "timestamp": "2026-01-01T00:00:00Z",
            "data": {
                "text": "what is this?",
                "attachments": [
                    {"id": "ab-12", "name": "shot (1).jpg", "mime": "image/jpeg", "size": 4, "kind": "image", "role": "embed"},
                    {"id": "cd34", "name": "shot (1).heic", "mime": "image/heic", "size": 10, "kind": "image", "role": "original"},
                    {"id": "ef56", "name": "report.pdf", "mime": "application/pdf", "size": None, "kind": "file", "role": "file"},
                ],
            },
        }
    ]
    assert "anBlZw==" not in json.dumps(events)


def test_a_caption_alone_still_previews_and_a_note_never_does(tmp_path):
    projects_dir = tmp_path / "claude-projects"
    entry = _attachment_entry(tmp_path)
    no_caption = json.loads(json.dumps(entry))
    no_caption["message"]["content"] = no_caption["message"]["content"][1:]
    _write_transcript(projects_dir / "-a" / "session-1.jsonl", [entry])
    _write_transcript(projects_dir / "-b" / "session-2.jsonl", [no_caption])

    previews = {s.session_id: s.preview for s in list_project_sessions("/Users/x/app", str(projects_dir))}
    events = read_session_history("session-2", str(projects_dir))

    assert previews == {"session-1": "what is this?", "session-2": None}
    assert [e["type"] for e in events] == ["user_message"]
    assert events[0]["data"]["text"] == ""
    assert len(events[0]["data"]["attachments"]) == 3


def test_a_pasted_image_without_a_note_is_one_user_message_with_an_image(tmp_path):
    projects_dir = tmp_path / "claude-projects"
    _write_transcript(
        projects_dir / "-a" / "session-1.jsonl",
        [
            {
                "type": "user",
                "timestamp": "t",
                "message": {
                    "role": "user",
                    "content": [
                        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "cG5n"}},
                        {"type": "text", "text": "see this"},
                    ],
                },
            }
        ],
    )

    events = read_session_history("session-1", str(projects_dir))

    assert events == [
        {
            "type": "user_message",
            "timestamp": "t",
            "data": {
                "text": "see this",
                "attachments": [{"id": None, "name": "image", "mime": "image/png", "size": None, "kind": "image", "role": "embed"}],
            },
        }
    ]


# A session id arrives from a phone and becomes part of a path.
def _canary(tmp_path):
    projects_dir = tmp_path / "claude-projects"
    (projects_dir / "-a").mkdir(parents=True)
    outside = tmp_path / "elsewhere" / "file.jsonl"
    _write_transcript(outside, [{"type": "user", "cwd": "/x", "message": {"role": "user", "content": "CANARY"}}])
    return projects_dir, outside


@pytest.mark.parametrize(
    "session_id",
    ["../../elsewhere/file", "{absolute}", "..", "a/b", "a\\b", "a\x00b", "", "x" * 65],
)
def test_a_malformed_session_id_selects_no_file(tmp_path, session_id):
    projects_dir, outside = _canary(tmp_path)
    session_id = session_id.format(absolute=str(outside.with_suffix("")))

    assert read_session_history(session_id, str(projects_dir)) is None
    assert find_transcript_cwd(session_id, str(projects_dir)) is None


def test_a_transcript_that_links_outside_the_projects_directory_is_not_read(tmp_path):
    projects_dir, outside = _canary(tmp_path)
    (projects_dir / "-a" / "linked.jsonl").symlink_to(outside)

    assert read_session_history("linked", str(projects_dir)) is None


def test_a_huge_tool_input_is_shortened_in_the_history_reply(tmp_path):
    projects = tmp_path / "projects"
    project = projects / "-Users-x-app"
    project.mkdir(parents=True)
    big = "x" * 50_000
    entry = {
        "type": "assistant",
        "timestamp": "2026-01-01T00:00:00Z",
        "message": {
            "role": "assistant",
            "content": [
                {"type": "tool_use", "id": "tool-1", "name": "Write", "input": {"file_path": "a.txt", "content": big, "n": 3}}
            ],
        },
    }
    (project / "session-big.jsonl").write_text(json.dumps(entry) + "\n")

    events = read_session_history("session-big", str(projects))

    shown = events[0]["data"]["input"]
    assert shown["file_path"] == "a.txt" and shown["n"] == 3
    assert len(shown["content"]) < 9000
    assert shown["content"].endswith("[shortened, 50000 chars total]")


# --- read_recent_events ----------------------------------------------------------


def _said(text: str) -> dict:
    return {"type": "assistant", "timestamp": "2026-12-17T10:00:00Z", "cwd": "/p",
            "message": {"role": "assistant", "content": [{"type": "text", "text": text}]}}


def _texts(events):
    return [e["data"]["text"] for e in events]


def test_recent_events_reads_only_the_end_of_a_long_transcript(tmp_path, monkeypatch):
    monkeypatch.setattr(history, "_RECENT_BYTES", 2_000)
    _write_transcript(tmp_path / "-p" / "long.jsonl", [_said(f"message {i}") for i in range(500)])

    events = read_recent_events("long", str(tmp_path), at_least=3)

    assert _texts(events)[-1] == "message 499"
    assert 3 <= len(events) < 30, "the start of the file is not read"
    # Every event is whole: the line the span cut through is dropped, not half-parsed.
    assert _texts(events) == [f"message {i}" for i in range(500 - len(events), 500)]


def test_recent_events_widens_past_a_huge_line_until_it_has_enough(tmp_path, monkeypatch):
    monkeypatch.setattr(history, "_RECENT_BYTES", 1_000)
    entries = [_said("first"), _said("x" * 20_000), _said("last")]
    _write_transcript(tmp_path / "-p" / "big.jsonl", entries)

    events = read_recent_events("big", str(tmp_path), at_least=3)

    assert [t[:5] for t in _texts(events)] == ["first", "xxxxx", "last"]


def test_recent_events_skips_broken_lines_and_is_none_without_a_transcript(tmp_path):
    path = tmp_path / "-p" / "s.jsonl"
    _write_transcript(path, [_said("ok")])
    with open(path, "ab") as f:
        f.write(b"\xff\xfe not text\n{\"half\": ")

    assert _texts(read_recent_events("s", str(tmp_path))) == ["ok"]
    assert read_recent_events("missing", str(tmp_path)) is None
    assert read_recent_events("../s", str(tmp_path)) is None


def _long_transcript(tmp_path, count: int, padding: int = 0) -> list[dict]:
    folder = tmp_path / "-repo"
    folder.mkdir()
    _write_transcript(folder / "long.jsonl", [_said(f"m{n} " + "x" * padding) for n in range(count)])
    return history.read_session_history("long", str(tmp_path))


def test_pages_of_history_join_up_to_the_whole(tmp_path):
    whole = _long_transcript(tmp_path, 730)
    pages, skip, older = [], 0, True
    while older:
        page, older = history.read_history_page("long", str(tmp_path), limit=150, skip=skip)
        pages = page + pages
        skip += len(page)
    assert pages == whole
    assert history.read_history_page("long", str(tmp_path), limit=150, skip=730) == ([], False)


def test_the_first_page_of_a_long_session_reads_only_its_end(tmp_path, monkeypatch):
    whole = _long_transcript(tmp_path, 1500, padding=3000)  # about 4.5 MB

    def read_whole(*_args, **_kwargs):
        raise AssertionError("the whole transcript was read")

    monkeypatch.setattr(history, "read_session_history", read_whole)
    page, older = history.read_history_page("long", str(tmp_path), limit=150, skip=0)
    assert older and page == whole[-150:]


def test_a_page_past_the_cap_ends_with_the_note_that_there_was_more(tmp_path):
    whole = _long_transcript(tmp_path, 2100)
    page, older = history.read_history_page("long", str(tmp_path), limit=150, skip=1900)
    assert not older
    assert page == whole[:101] and "truncated" in page[0]["data"]["message"].lower()


def test_a_page_of_an_unknown_session_is_none(tmp_path):
    assert history.read_history_page("nope", str(tmp_path), limit=10, skip=0) == (None, False)
