"""What a transcript says about a usage limit (limit_stops.py). The lines have the shape of real ones, written by Claude Code
2.1.234 and 2.1.357 and by Codex 0.147."""
from __future__ import annotations

import json
from datetime import datetime, timezone

import pytest

from companion import limit_stops
from companion.stops import StopLimit

RESET = 1_798_400_000
AT = 1_798_390_000.0


def _iso(at):
    return datetime.fromtimestamp(at, timezone.utc).isoformat()


def person(text="build the thing", at=AT - 60, mode="acceptEdits", **more):
    return {"type": "user", "uuid": f"u{at}", "timestamp": _iso(at), "entrypoint": "cli", "permissionMode": mode,
            "message": {"role": "user", "content": text}, **more}


def answer(text="Done.", at=AT - 30, **more):
    return {"type": "assistant", "uuid": f"a{at}", "timestamp": _iso(at), "entrypoint": "cli",
            "message": {"role": "assistant", "model": "claude-opus-5-6", "stop_reason": "end_turn",
                        "content": [{"type": "text", "text": text}]}, **more}


def refusal(at=AT, resets_at=RESET, program="cli", kind="five_hour", **more):
    return {
        "type": "assistant", "uuid": f"r{at}", "timestamp": _iso(at), "entrypoint": program, "isApiErrorMessage": True,
        "error": "rate_limit", "apiErrorStatus": 429,
        "quotaLimits": {"status": "rejected", "resetsAt": resets_at, "rateLimitType": kind, "isUsingOverage": False},
        "message": {"role": "assistant", "model": "<synthetic>", "stop_reason": "stop_sequence",
                    "content": [{"type": "text", "text": "You've hit your 5-hour limit · resets 6pm"}]}, **more,
    }


def says(text):
    return {"type": "system", "subtype": "informational", "content": text, "timestamp": _iso(AT + 1)}


SET = says("Usage limit reached · set to continue automatically at 6pm")
SET_BEFORE = says("Usage limit reached · continuing automatically at 6pm · esc or type to cancel")
ESC = says("Automatic continue cancelled · /rate-limit-options to wait again")
LEFT = says("Automatic continue cancelled · Claude Code exited during the wait, so the task will not resume on its own")
CLOSING = {"type": "cost-state", "sessionId": "x"}
BOOKKEEPING = [{"type": "last-prompt"}, {"type": "mode", "mode": "normal"}]


@pytest.fixture
def transcript(tmp_path):
    def write(*lines):
        path = tmp_path / "chat.jsonl"
        path.write_text("".join(json.dumps(line) + "\n" for line in lines))
        return path

    return write


def _read(path, agent="claude"):
    return limit_stops.read(path, agent)


def test_a_chat_that_stands_still_at_a_limit(transcript):
    found = _read(transcript(person(), answer(), person("more", AT - 10), refusal(), *BOOKKEEPING))
    assert found is not None
    assert (found.mark, found.at, found.resets_at) == (f"r{AT}", AT, RESET)
    assert found.limits == (StopLimit("five_hour", RESET),)
    assert (found.program, found.said, found.closing_lines) == ("cli", "silent", 0)
    assert (found.permission_mode, found.model) == ("default", "claude-opus-5-6")


@pytest.mark.parametrize(
    "after",
    [
        [person("go on", AT + 5)],
        [person("go on", AT + 5), answer(at=AT + 9)],
        # What Claude Code tells Claude when it goes on by itself.
        [SET, says("Usage limit reset · Continuing automatically"),
         person("Your claude.ai usage limit has reset. Continue the task", AT + 5, isMeta=True)],
        # The person has stopped what they had begun.
        [person("[Request interrupted by user]", AT + 5)],
        [{"type": "user", "timestamp": _iso(AT + 5), "message": {"content": [{"type": "tool_result", "content": "x"}]}}],
        [person("<task-notification>a build has ended</task-notification>", AT + 5)],
    ],
)
def test_one_that_goes_on_stands_still_no_more(transcript, after):
    assert _read(transcript(person(), refusal(), *after)) is None


@pytest.mark.parametrize(
    "line",
    [
        answer(),
        refusal(error="authentication_failed"),
        refusal(quotaLimits=None),
        refusal(quotaLimits={"status": "allowed", "resetsAt": RESET}),
        refusal(resets_at=None),
        refusal(isApiErrorMessage=False),
        # The desktop app goes on by itself, and scripts belong to whoever started them.
        refusal(program="claude-desktop"),
        refusal(program="sdk-py"),
        refusal(program="sdk-cli"),
        refusal(entrypointInherited=True),
        refusal(program=None),
        refusal(uuid=None, timestamp="yesterday"),
        "not one of ours",
    ],
)
def test_what_is_none_of_these_stops(transcript, line):
    assert _read(transcript(person(), line)) is None


def test_a_subagent_that_was_refused_is_not_the_chat(transcript):
    assert _read(transcript(person(), refusal(isSidechain=True))) is None
    assert _read(transcript(person(), refusal(), answer(at=AT + 5, isSidechain=True))) is not None


@pytest.mark.parametrize(
    ("after", "said", "closing_lines"),
    [
        ([SET], "goes_on", 0),
        ([SET_BEFORE], "goes_on", 0),
        ([SET, CLOSING], "goes_on", 1),
        ([SET, ESC], "cancelled", 0),
        ([SET, LEFT, CLOSING, *BOOKKEEPING, CLOSING], "cancelled", 2),
        ([SET, says("Automatic continue stopped after repeated usage limit hits · This task will not resume")], "gave_up", 0),
        ([SET, says("Usage limit has reset · enter to continue")], "gave_up", 0),
        # Asked for again in its menu, whose words are filed as a command of the person's.
        ([SET, ESC, person("<local-command-caveat>The command below was run directly", AT + 3, isMeta=True),
          person("<command-name>/rate-limit-options</command-name>", AT + 3),
          person("<local-command-stdout>Claude Code will continue automatically at 6pm. Keep this session open", AT + 3)],
         "goes_on", 0),
        ([person("<command-name>/model</command-name>", AT + 3), CLOSING], "silent", 1),
        # Of a version that says it in another way: taken for one that goes on.
        ([says("Automatic resume is ready")], "goes_on", 0),
        ([says("Usage limit news")], "goes_on", 0),
        ([says("A new version is available")], "silent", 0),
    ],
)
def test_what_the_program_says_about_going_on(transcript, after, said, closing_lines):
    found = _read(transcript(person(), refusal(), *after))
    assert found is not None and (found.said, found.closing_lines) == (said, closing_lines)


def test_when_the_program_said_that_it_goes_on(transcript):
    assert _read(transcript(person(), refusal(), SET)).said_at == AT + 1
    menu = person("<local-command-stdout>Claude Code will continue automatically at 6pm.", AT + 3)
    assert _read(transcript(person(), refusal(), SET, ESC, menu)).said_at == AT + 3


@pytest.mark.parametrize(
    ("mode", "of_the_copy"),
    [
        ("default", "default"), ("acceptEdits", "default"), ("plan", "plan"), ("auto", "default"),
        ("bypassPermissions", "default"), ("dontAsk", "default"), ("a new one", "default"), (None, "default"),
    ],
)
def test_the_copy_asks_or_only_plans(transcript, mode, of_the_copy):
    found = _read(transcript(person(mode="bypassPermissions" if mode else None), person(mode=mode), refusal()))
    assert found is not None and found.permission_mode == of_the_copy


def test_the_mode_changed_after_the_refusal_counts(transcript):
    changed = {"type": "permission-mode", "permissionMode": "plan"}
    found = _read(transcript(person(mode="acceptEdits"), refusal(), changed))
    assert found is not None and found.permission_mode == "plan"


def test_a_long_turn_still_says_how_it_was_asked(transcript):
    long = {"type": "attachment", "x": "y" * 1_000_000}
    found = _read(transcript(person(mode="plan"), long, refusal()))
    assert found is not None and found.permission_mode == "plan"


def test_a_file_that_is_gone_is_an_error_and_an_empty_one_is_not(tmp_path):
    with pytest.raises(FileNotFoundError):
        _read(tmp_path / "gone.jsonl")
    (tmp_path / "empty.jsonl").write_text("")
    assert _read(tmp_path / "empty.jsonl") is None and _read(tmp_path / "empty.jsonl", "codex") is None


# -- Codex -----------------------------------------------------------------------------------------------------------------


def codex_meta(**more):
    return {"type": "session_meta", "timestamp": _iso(AT - 90), "payload": {
        "id": "01a2b882-92c4-7a70-9bc0-169a5c086c2c", "cwd": "/tmp/shop", "originator": "codex-tui", "source": "cli", **more}}


def codex_turn(at=AT - 60, approval="on-request", sandbox="workspace-write", turn="t1"):
    return [
        {"type": "event_msg", "timestamp": _iso(at), "payload": {"type": "task_started", "turn_id": turn}},
        {"type": "response_item", "timestamp": _iso(at), "payload": {"type": "message", "role": "user"}},
        {"type": "turn_context", "timestamp": _iso(at), "payload": {
            "turn_id": turn, "approval_policy": approval, "approvals_reviewer": "user", "model": "gpt-5.5",
            "sandbox_policy": {"type": sandbox, "network_access": False}}},
    ]


def codex_usage(primary=100.0, secondary=40.0, resets_at=RESET):
    return {"type": "event_msg", "timestamp": _iso(AT), "payload": {"type": "token_count", "info": None, "rate_limits": {
        "limit_id": "codex",
        "primary": {"used_percent": primary, "window_minutes": 300, "resets_at": resets_at},
        "secondary": {"used_percent": secondary, "window_minutes": 10080, "resets_at": RESET + 86400}}}}


def codex_end(error="usage_limit_exceeded", at=AT):
    return {"type": "event_msg", "timestamp": _iso(at), "payload": {
        "type": "task_complete", "turn_id": "t1", "last_agent_message": None,
        "error": {"message": "You've hit your usage limit.", "codex_error_info": error} if error else None}}


def test_a_codex_chat_that_stands_still(transcript):
    path = transcript(codex_meta(), *codex_turn(), codex_usage(), codex_end())
    found = _read(path, "codex")
    assert found is not None
    assert (found.program, found.thread_id) == ("codex", "01a2b882-92c4-7a70-9bc0-169a5c086c2c")
    assert (found.at, found.limits, found.model) == (AT, (StopLimit("five_hour", RESET),), "gpt-5.5")
    assert (found.permission_mode, found.said) == ("default", "silent")
    both = _read(transcript(codex_meta(), *codex_turn(), codex_usage(secondary=100), codex_end()), "codex")
    assert both is not None and both.resets_at == RESET + 86400
    assert limit_stops.codex_thread(path) == (found.thread_id, "/tmp/shop") and not limit_stops.codex_is_in_a_turn(path)


@pytest.mark.parametrize(
    "lines",
    [
        [codex_meta(), *codex_turn(), codex_usage(), codex_end(None)],
        [codex_meta(), *codex_turn(), codex_usage(), codex_end("server_overloaded")],
        # Gone on with, or stopped by the person.
        [codex_meta(), *codex_turn(), codex_usage(), codex_end(), *codex_turn(AT + 10)],
        [codex_meta(), *codex_turn(), codex_usage(), codex_end(), *codex_turn(AT + 10),
         {"type": "event_msg", "timestamp": _iso(AT + 12), "payload": {"type": "turn_aborted"}}],
        # Nothing is used up, or it is not said until when: credits, a cap of the company's.
        [codex_meta(), *codex_turn(), codex_usage(primary=80), codex_end()],
        [codex_meta(), *codex_turn(), codex_usage(resets_at=None), codex_end()],
        [codex_meta(), *codex_turn(), codex_end()],
        # Of another program, or a chat that another one has started.
        [codex_meta(originator="codex_vscode"), *codex_turn(), codex_usage(), codex_end()],
        [codex_meta(source={"subagent": "review"}), *codex_turn(), codex_usage(), codex_end()],
        [*codex_turn(), codex_usage(), codex_end()],
    ],
)
def test_what_is_no_such_codex_chat(transcript, lines):
    assert _read(transcript(*lines), "codex") is None


@pytest.mark.parametrize(
    ("approval", "sandbox", "of_the_copy"),
    [
        ("on-request", "workspace-write", "workspace_write"), ("on-request", "read-only", "read_only"),
        ("never", "danger-full-access", "workspace_write"), ("on-request", "danger-full-access", "workspace_write"),
        # Asked before every command, so nothing may be changed unasked.
        ("untrusted", "workspace-write", "read_only"), ("untrusted", "danger-full-access", "read_only"),
        ({"granular": {}}, "workspace-write", "read_only"), (None, "workspace-write", "read_only"),
        ("on-request", "a new one", "read_only"),
    ],
)
def test_a_codex_copy_made_by_hand_is_never_less_strict(transcript, approval, sandbox, of_the_copy):
    path = transcript(codex_meta(), *codex_turn(approval=approval, sandbox=sandbox), codex_usage(), codex_end())
    assert limit_stops.codex_sandbox(path) == of_the_copy


def test_codex_at_work(transcript):
    path = transcript(codex_meta(), *codex_turn(), codex_end(None), *codex_turn(AT + 10))
    assert limit_stops.codex_is_in_a_turn(path)
    assert limit_stops.codex_sandbox(transcript(codex_meta())) == "read_only"


# -- forks -----------------------------------------------------------------------------------------------------------------------------


def test_where_a_chat_comes_from(tmp_path, transcript):
    old = transcript({"type": "mode"}, person(), refusal())
    fork, other, empty = tmp_path / "fork.jsonl", tmp_path / "other.jsonl", tmp_path / "empty.jsonl"
    # An older version writes a message of its own in front of those it takes over.
    fork.write_text("".join(json.dumps(line) + "\n" for line in [{"type": "mode"}, answer(at=AT + 50), person(), refusal()]))
    other.write_text(json.dumps(person(at=AT + 60)) + "\n")
    empty.write_text(json.dumps({"type": "mode"}) + "\n")
    begins = limit_stops.first_message_of(fork)
    assert begins == limit_stops.first_message_of(old) and limit_stops.says(old, begins)
    assert not limit_stops.says(old, limit_stops.first_message_of(other)) and limit_stops.first_message_of(empty) is None
    assert limit_stops.codex_forked_from(transcript(codex_meta())) is None
    assert limit_stops.codex_forked_from(transcript(codex_meta(id="b", forked_from_id="a"))) == ("a", "b", None)
    made = codex_meta(id="b", forked_from_id="a", timestamp=_iso(AT))
    assert limit_stops.codex_forked_from(transcript(made)) == ("a", "b", AT)
