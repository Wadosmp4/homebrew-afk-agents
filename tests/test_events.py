import json
from pathlib import Path

import pytest

from companion.adapters.events import (
    MAX_TOOL_RESULT_CONTENT_CHARS,
    TRANSIENT_EVENT_TYPES,
    Event,
    EventSequencer,
    truncate_tool_result_content,
)


def test_sequencer_assigns_monotonic_ids_per_session():
    seq = EventSequencer("session-1")
    e0 = seq.emit("session_started")
    e1 = seq.emit("assistant_message", text="hi")

    assert e0.event_id == 0
    assert e1.event_id == 1
    assert e0.session_id == e1.session_id == "session-1"


def test_two_sequencers_do_not_share_counters():
    a = EventSequencer("session-a")
    b = EventSequencer("session-b")
    assert a.emit("session_started").event_id == 0
    assert a.emit("session_started").event_id == 1
    assert b.emit("session_started").event_id == 0


def test_emit_rejects_unknown_event_type():
    seq = EventSequencer("session-1")
    with pytest.raises(ValueError):
        seq.emit("not_a_real_type")


def test_a_thought_is_a_registered_event_type_and_an_unregistered_one_still_raises():
    seq = EventSequencer("session-1")

    event = seq.emit("thought", text="Checking the tests", duration_ms=1200)

    assert event.type == "thought"
    assert event.data == {"text": "Checking the tests", "duration_ms": 1200}
    with pytest.raises(ValueError):
        seq.emit("thoughts")


def test_a_thought_is_stored_and_replayed_not_transient():
    event = EventSequencer("session-1").emit("thought", text="", duration_ms=0)

    assert "thought" not in TRANSIENT_EVENT_TYPES
    assert "transient" not in event.to_dict()


@pytest.mark.parametrize("adapter_file", ["observe_adapter.py", "codex_adapter.py"])
def test_the_observe_and_codex_adapters_never_emit_a_thought(adapter_file):
    source = (Path(__file__).parent.parent / "adapters" / adapter_file).read_text()

    assert '"thought"' not in source and "'thought'" not in source


def test_event_roundtrips_through_dict():
    seq = EventSequencer("session-1")
    event = seq.emit("tool_call", tool="Read", input={"path": "x.py"})

    restored = Event.from_dict(event.to_dict())

    assert restored == event


# --- U9: tool_result content truncation ----------------------------------

def test_truncate_short_string_content_is_unchanged():
    assert truncate_tool_result_content("short output") == "short output"


def test_truncate_long_string_content_is_marked():
    long_text = "x" * (MAX_TOOL_RESULT_CONTENT_CHARS + 500)

    result = truncate_tool_result_content(long_text)

    assert len(result) < len(long_text)
    assert result.startswith("x" * MAX_TOOL_RESULT_CONTENT_CHARS)
    assert "truncated" in result
    assert str(len(long_text)) in result  # original size is disclosed


def test_truncate_list_of_blocks_only_truncates_long_text_blocks():
    blocks = [
        {"type": "text", "text": "short"},
        {"type": "text", "text": "y" * (MAX_TOOL_RESULT_CONTENT_CHARS + 500)},
        {"type": "image", "data": "base64..."},
    ]

    result = truncate_tool_result_content(blocks)

    assert result[0] == {"type": "text", "text": "short"}
    assert "truncated" in result[1]["text"]
    assert result[2] == {"type": "image", "data": "base64..."}


def test_a_large_image_block_is_replaced_by_a_marker_and_a_small_one_is_kept():
    screenshot = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "A" * 400_000}}
    small = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "iVBOR"}}

    result = truncate_tool_result_content([{"type": "text", "text": "caption"}, screenshot, small])

    assert result[0] == {"type": "text", "text": "caption"}
    assert result[1]["type"] == "image"
    assert result[1]["omitted"] is True
    assert result[1]["media_type"] == "image/png"
    assert result[1]["chars"] > 400_000
    assert "data" not in result[1] and "source" not in result[1]
    assert len(json.dumps(result)) < 1_000
    assert result[2] == small


def test_a_large_block_of_an_unknown_kind_is_replaced_too_and_the_input_is_not_changed():
    big = {"type": "document", "data": "B" * 50_000}
    blocks = [big]

    result = truncate_tool_result_content(blocks)

    assert result == [{"type": "document", "omitted": True, "chars": len(json.dumps(big))}]
    assert blocks == [big] and big["data"] == "B" * 50_000


def test_truncate_non_string_non_list_content_passes_through():
    structured = {"exit_code": 0}
    assert truncate_tool_result_content(structured) is structured


def test_truncate_none_content_passes_through():
    assert truncate_tool_result_content(None) is None


def test_answers_to_phone_requests_are_marked_transient_on_the_wire_and_conversation_is_not():
    from companion.adapters.events import TRANSIENT_EVENT_TYPES

    sequencer = EventSequencer("s1")
    for event_type in sorted(TRANSIENT_EVENT_TYPES):
        assert sequencer.emit(event_type).to_dict()["transient"] is True, event_type
    for event_type in ("assistant_message", "tool_call", "tool_result", "user_message", "permission_request", "error"):
        assert "transient" not in sequencer.emit(event_type).to_dict(), event_type


def test_a_transient_event_survives_a_round_trip_through_the_wire_form():
    sequencer = EventSequencer("s1")
    wire = sequencer.emit("file_content", path="a.txt", ok=True, content="x").to_dict()

    restored = Event.from_dict(wire)

    assert restored.type == "file_content" and restored.data["content"] == "x"

