"""Tests for companion/adapters/cli_support.py. Every `claude` here is a stub script written by the test; the one
installed on this machine is never run."""
from __future__ import annotations

import os
from pathlib import Path

import pytest
from claude_agent_sdk import CLIConnectionError, CLINotFoundError, ProcessError

from companion.adapters import cli_support
from companion.adapters.cli_support import ThoughtSummarySupport, exited_before_answering


def _write_cli(path: Path, body: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"#!/bin/sh\n{body}\n")
    path.chmod(0o755)
    return path


def _versioned_cli(path: Path, version: str, log: Path) -> Path:
    """Prints `version` the way the real CLI does and notes each run in `log`."""
    return _write_cli(path, f'echo run >> "{log}"\necho "{version} (Claude Code)"')


def _runs(log: Path) -> int:
    return len(log.read_text().splitlines()) if log.exists() else 0


@pytest.fixture
def no_installed_cli(tmp_path, monkeypatch):
    """A machine with no `claude` anywhere the SDK looks, whatever this one has. Returns its home folder."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    monkeypatch.setattr(cli_support, "_bundled_cli", lambda: tmp_path / "no-bundled-claude")
    return home


@pytest.mark.parametrize("version", ["2.1.226", "2.1.357", "2.2.0", "3.0.0"])
def test_a_cli_at_or_above_the_minimum_supports_thought_summaries(tmp_path, version):
    cli = _versioned_cli(tmp_path / "claude", version, tmp_path / "log")
    assert ThoughtSummarySupport()(str(cli), {}, None) is True


@pytest.mark.parametrize("version", ["2.1.225", "2.1.99", "2.0.300", "1.9.999"])
def test_a_cli_below_the_minimum_does_not(tmp_path, version):
    cli = _versioned_cli(tmp_path / "claude", version, tmp_path / "log")
    assert ThoughtSummarySupport()(str(cli), {}, None) is False


@pytest.mark.parametrize(
    "body",
    [
        'echo "hello"',
        "true",
        'echo "Now using node v20.1.0"',
        'echo "2.1.357 (Claude Code)"; exit 1',
        "printf '\\377\\376'",
    ],
)
def test_a_version_that_cannot_be_read_means_no_support(tmp_path, body):
    cli = _write_cli(tmp_path / "claude", body)
    assert ThoughtSummarySupport()(str(cli), {}, None) is False


def test_a_cli_that_cannot_be_run_means_no_support(tmp_path):
    not_executable = tmp_path / "claude"
    not_executable.write_text("not a program")
    support = ThoughtSummarySupport()
    assert support(str(not_executable), {}, None) is False
    assert support(str(tmp_path / "missing"), {}, None) is False
    assert support("bad\0path", {}, None) is False


def test_a_cli_that_does_not_answer_is_given_up_on(tmp_path, monkeypatch):
    monkeypatch.setattr(cli_support, "VERSION_TIMEOUT_SECONDS", 0.2)
    cli = _write_cli(tmp_path / "claude", "exec sleep 30")
    assert ThoughtSummarySupport()(str(cli), {}, None) is False


def test_the_version_is_read_once_per_binary(tmp_path):
    log = tmp_path / "log"
    cli = _versioned_cli(tmp_path / "claude", "2.1.226", log)
    support = ThoughtSummarySupport()
    assert [support(str(cli), {}, None) for _ in range(3)] == [True, True, True]
    assert _runs(log) == 1


def test_a_failed_read_is_tried_again(tmp_path):
    cli = _write_cli(tmp_path / "claude", f'[ -e "{tmp_path}/ready" ] || exit 1\necho "2.1.226 (Claude Code)"')
    support = ThoughtSummarySupport()
    assert support(str(cli), {}, None) is False
    (tmp_path / "ready").touch()
    assert support(str(cli), {}, None) is True


def test_a_wrapper_that_stays_the_same_file_is_asked_again_until_it_runs_a_new_enough_claude(tmp_path):
    current = tmp_path / "current"
    current.write_text("2.1.225")
    cli = _write_cli(tmp_path / "claude", f'echo "$(cat "{current}") (Claude Code)"')
    support = ThoughtSummarySupport()
    assert support(str(cli), {}, None) is False
    current.write_text("2.1.226")
    assert support(str(cli), {}, None) is True


def test_the_version_is_read_from_the_sessions_folder(tmp_path):
    # A version manager's `claude` picks the version by the folder it is run in.
    project = tmp_path / "project"
    project.mkdir()
    (project / "version").write_text("2.1.226")
    cli = _write_cli(tmp_path / "claude", 'echo "$(cat ./version) (Claude Code)"')
    assert ThoughtSummarySupport()(str(cli), {}, str(project)) is True


def test_a_binary_updated_in_place_is_read_again(tmp_path):
    log = tmp_path / "log"
    cli = _versioned_cli(tmp_path / "claude", "2.1.225", log)
    os.utime(cli, (1_000, 1_000))
    support = ThoughtSummarySupport()
    assert support(str(cli), {}, None) is False
    _versioned_cli(cli, "2.1.226", log)
    os.utime(cli, (2_000, 2_000))
    assert support(str(cli), {}, None) is True


def test_a_symlink_moved_to_a_new_version_is_read_again(tmp_path):
    """`claude update` installs a new file and moves the link; equal modification times show it is the file behind
    the link that is told apart."""
    log = tmp_path / "log"
    old = _versioned_cli(tmp_path / "versions" / "2.1.225", "2.1.225", log)
    new = _versioned_cli(tmp_path / "versions" / "2.1.226", "2.1.226", log)
    for binary in (old, new):
        os.utime(binary, (1_000, 1_000))
    link = tmp_path / "claude"
    link.symlink_to(old)
    support = ThoughtSummarySupport()
    assert support(str(link), {}, None) is False
    link.unlink()
    link.symlink_to(new)
    assert support(str(link), {}, None) is True
    assert _runs(log) == 2


def test_the_probe_runs_with_the_sessions_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("CLAUDECODE", "1")
    monkeypatch.setenv("FROM_COMPANION", "kept")
    cli = _write_cli(
        tmp_path / "claude", f'echo "$PROFILE|$FROM_COMPANION|$CLAUDECODE" > "{tmp_path}/env"\necho "2.1.226 (Claude Code)"'
    )
    assert ThoughtSummarySupport()(str(cli), {"PROFILE": "work"}, None) is True
    assert (tmp_path / "env").read_text() == "work|kept|\n"


# Which `claude` is asked: the one the SDK would start.


def test_the_sdks_own_bundled_cli_is_supported_without_running_it(tmp_path, monkeypatch, no_installed_cli):
    log = tmp_path / "log"
    bundled = _versioned_cli(tmp_path / "bundled" / "claude", "2.1.226", log)
    monkeypatch.setattr(cli_support, "_bundled_cli", lambda: bundled)
    assert ThoughtSummarySupport()(None, {}, None) is True
    assert _runs(log) == 0


def test_a_configured_cli_is_asked_even_when_the_sdk_bundles_one(tmp_path, monkeypatch, no_installed_cli):
    monkeypatch.setattr(
        cli_support, "_bundled_cli", lambda: _versioned_cli(tmp_path / "bundled" / "claude", "2.1.226", tmp_path / "log")
    )
    configured = _versioned_cli(tmp_path / "claude", "2.1.225", tmp_path / "log")
    assert ThoughtSummarySupport()(str(configured), {}, None) is False


def test_the_first_claude_on_the_companions_path_is_asked(tmp_path, monkeypatch, no_installed_cli):
    """The SDK looks a missing `cli_path` up on its own PATH, not on the one the session's environment sets."""
    _versioned_cli(tmp_path / "bin" / "claude", "2.1.226", tmp_path / "log")
    _versioned_cli(tmp_path / "other" / "claude", "2.1.225", tmp_path / "log")
    _versioned_cli(no_installed_cli / ".npm-global/bin/claude", "2.1.225", tmp_path / "log")
    monkeypatch.setenv("PATH", f"{tmp_path}/bin:/usr/bin:/bin")
    assert ThoughtSummarySupport()(None, {"PATH": f"{tmp_path}/other:/usr/bin:/bin"}, None) is True


def test_a_claude_off_the_path_is_found_where_the_sdk_finds_it(tmp_path, no_installed_cli):
    """A companion started by launchd has a bare PATH without the usual install folders."""
    _versioned_cli(no_installed_cli / ".npm-global/bin/claude", "2.1.226", tmp_path / "log")
    assert ThoughtSummarySupport()(None, {}, None) is True


def test_no_claude_at_all_means_no_support(monkeypatch, no_installed_cli):
    monkeypatch.setattr(cli_support, "_fallback_locations", lambda: [no_installed_cli / "claude"])
    assert ThoughtSummarySupport()(None, {}, None) is False


def test_a_bare_configured_name_is_looked_up_on_the_sessions_path(tmp_path, no_installed_cli):
    _versioned_cli(tmp_path / "bin" / "my-claude", "2.1.226", tmp_path / "log")
    assert ThoughtSummarySupport()("my-claude", {"PATH": f"{tmp_path}/bin:/usr/bin:/bin"}, None) is True


def test_a_relative_configured_path_is_resolved_from_the_sessions_folder(tmp_path, no_installed_cli):
    _versioned_cli(tmp_path / "project" / "bin" / "claude", "2.1.226", tmp_path / "log")
    assert ThoughtSummarySupport()("bin/claude", {}, str(tmp_path / "project")) is True


@pytest.mark.parametrize(
    ("error", "exited"),
    [
        (ProcessError("Command failed with exit code 1", exit_code=1), True),
        (CLIConnectionError("Cannot write to terminated process (exit code: 1)"), True),
        (CLIConnectionError("Cannot write to process that exited with error: x"), True),
        (CLIConnectionError("Failed to write to process stdin: "), True),
        (CLINotFoundError("Claude Code not found at: /x"), False),
        (CLIConnectionError("Working directory does not exist: /x"), False),
        (CLIConnectionError("Failed to start Claude Code: [Errno 13]"), False),
        (Exception("Control request timeout: initialize"), False),
        (TimeoutError(), False),
    ],
)
def test_only_a_process_that_ran_and_exited_counts_as_exited(error, exited):
    assert exited_before_answering(error) is exited


def test_a_byte_that_is_no_text_does_not_end_the_reading_of_what_the_cli_says():
    """The SDK reads it through this class. After an error it would stop, and the CLI hangs once the pipe is full."""
    import inspect

    import anyio
    from claude_agent_sdk._internal.transport import subprocess_cli

    assert "TextReceiveStream(self._process.stderr)" in inspect.getsource(subprocess_cli)

    async def read():
        send, receive = anyio.create_memory_object_stream(2)
        await send.send(b"gr\xfc\xdfe\n")
        await send.send(b"and on\n")
        text = subprocess_cli.TextReceiveStream(receive)
        return [await text.receive(), await text.receive()]

    first, second = anyio.run(read)
    assert first.startswith("gr") and second == "and on\n"
