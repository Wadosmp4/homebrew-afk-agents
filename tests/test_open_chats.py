"""Which chats are open in another program (open_chats.py), by records of processes that really run. The configuration
folders are made up: conftest.py moves the user's own out of reach."""
from __future__ import annotations

import json
import os
import subprocess

import pytest

from companion import open_chats
from companion.open_chats import OpenChat

CHAT = "11111111-1111-4111-8111-111111111111"
OTHER_CHAT = "22222222-2222-4222-8222-222222222222"


def start_time(pid: int) -> str:
    """As Claude Code writes it down."""
    said = subprocess.run(
        ["ps", "-o", "lstart=", "-p", str(pid)], env={**os.environ, "TZ": "UTC", "LC_ALL": "C"},
        capture_output=True, text=True, check=True,
    )
    return said.stdout.strip()


def write_record(config_folder, session_id, pid, status="idle", **more):
    """What a Claude Code with this process id keeps while it has the chat open."""
    folder = os.path.join(config_folder, "sessions")
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"{pid}.json")
    started = more.pop("procStart", None) or start_time(pid)
    record = {
        "pid": pid, "sessionId": session_id, "procStart": started, "status": status, "entrypoint": "cli",
        "cwd": "/private/tmp", "version": "2.1.357", **more,
    }
    with open(path, "w") as f:
        json.dump({k: v for k, v in record.items() if v != "left out"}, f)
    return path


@pytest.fixture
def terminal():
    """A process that stands for `claude` in a terminal."""
    process = subprocess.Popen(["sleep", "300"])
    yield process
    process.kill()
    process.wait()


@pytest.mark.parametrize("status, at_work", [("busy", True), ("idle", False), ("waiting", False), ("new to us", False)])
def test_a_chat_that_is_open_and_what_it_does(tmp_path, terminal, status, at_work):
    write_record(tmp_path, CHAT, terminal.pid, status)
    assert open_chats.find(CHAT, [str(tmp_path)]) == [OpenChat(terminal.pid, at_work)]
    assert open_chats.find(OTHER_CHAT, [str(tmp_path)]) == []


def test_a_record_a_crash_left_behind_does_not_count(tmp_path):
    process = subprocess.Popen(["sleep", "300"])
    write_record(tmp_path, CHAT, process.pid, "busy")
    assert open_chats.find(CHAT, [str(tmp_path)])
    process.kill()
    process.wait()
    assert open_chats.find(CHAT, [str(tmp_path)]) == []


def test_a_process_number_that_was_used_again_does_not_count(tmp_path, terminal):
    write_record(tmp_path, CHAT, terminal.pid, "busy", procStart="Fri Jan  2 03:04:05 2026")
    assert open_chats.find(CHAT, [str(tmp_path)]) == []


@pytest.mark.parametrize("started", ["left out", 1766790000, "987654321", "2026-12-27T10:00:00Z"])
def test_a_start_time_in_another_format_leaves_the_process_number_to_decide(tmp_path, terminal, started):
    write_record(tmp_path, CHAT, terminal.pid, "busy", procStart=started)
    assert open_chats.find(CHAT, [str(tmp_path)]) == [OpenChat(terminal.pid, True)]


def test_without_ps_the_process_number_decides(tmp_path, terminal, monkeypatch):
    write_record(tmp_path, CHAT, terminal.pid, "busy")
    monkeypatch.setenv("PATH", str(tmp_path))
    assert open_chats.find(CHAT, [str(tmp_path)]) == [OpenChat(terminal.pid, True)]


def test_a_start_that_ps_works_out_a_second_off_is_the_same(tmp_path, terminal, monkeypatch):
    write_record(tmp_path, CHAT, terminal.pid, procStart="Sun Dec 27 10:00:00 2026")
    monkeypatch.setattr(open_chats, "_started_at", lambda pid: "Sun Dec 27 10:00:01 2026\n")
    assert open_chats.find(CHAT, [str(tmp_path)])
    monkeypatch.setattr(open_chats, "_started_at", lambda pid: "Sun Dec 27 10:00:09 2026\n")
    assert not open_chats.find(CHAT, [str(tmp_path)])


def test_one_chat_can_be_open_twice_and_in_the_folder_of_another_account(tmp_path, terminal):
    write_record(tmp_path / "usual", CHAT, terminal.pid)
    write_record(tmp_path / "account", CHAT, os.getpid(), "busy")
    folders = [str(tmp_path / "usual"), str(tmp_path / "account"), str(tmp_path / "account"), str(tmp_path / "none")]
    assert sorted(open_chats.find(CHAT, folders), key=lambda chat: chat.at_work) == [
        OpenChat(terminal.pid, False), OpenChat(os.getpid(), True),
    ]


def test_what_it_does_not_know_is_passed_over(tmp_path, terminal, monkeypatch):
    good = write_record(tmp_path, CHAT, terminal.pid)
    folder = os.path.dirname(good)
    for name, content in {
        "1001.json": b"{half a rec", "1002.json": b"\xff\xfe\x00", "1003.json": b"[" * 100_000, "1004.json": b"[1, 2]",
        "1005.json": b"", "1006.json": b'{"sessionId": 5, "pid": {}}', "notes.json": b"{}", "0.json": b"{}",
        "99999999999999999999.json": json.dumps({"sessionId": CHAT}).encode(),
    }.items():
        with open(os.path.join(folder, name), "wb") as f:
            f.write(content)
    os.mkdir(os.path.join(folder, "1007.json"))
    os.symlink("nowhere", os.path.join(folder, "1008.json"))
    unreadable = write_record(tmp_path, CHAT, os.getpid())
    os.chmod(unreadable, 0)
    assert open_chats.find(CHAT, [str(tmp_path)]) == [OpenChat(terminal.pid, False)]


def test_the_keys_beside_the_records_are_never_opened(tmp_path, terminal, monkeypatch):
    folder = os.path.dirname(write_record(tmp_path, CHAT, terminal.pid))
    for name in (f"{terminal.pid}.abcdef.key", f"{terminal.pid}.key"):
        with open(os.path.join(folder, name), "w") as f:
            f.write("secret")
    opened = []

    def noting(path, *args, **kwargs):
        opened.append(os.path.basename(path))
        return open(path, *args, **kwargs)

    monkeypatch.setattr(open_chats, "open", noting, raising=False)
    assert open_chats.find(CHAT, [str(tmp_path)])
    assert opened == [f"{terminal.pid}.json"]
