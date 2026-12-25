"""A save from the phone never costs the user the file (file_save.py, through git_status.write_session_file)."""
from __future__ import annotations

import os
import subprocess
import sys

import pytest

from companion import file_save
from companion.git_status import get_status, write_session_file

OLD = "line\n" * 2000
NEW = OLD + "one more\n"

not_as_root = pytest.mark.skipif(os.geteuid() == 0, reason="root may write anywhere")


@pytest.fixture(params=["a git repository", "a plain folder"])
def project(request, tmp_path):
    folder = tmp_path / "project"
    folder.mkdir()
    if request.param == "a git repository":
        subprocess.run(["git", "init", "-q"], cwd=folder, check=True, capture_output=True)
    (folder / "file.txt").write_text(OLD)
    yield folder
    folder.chmod(0o755)


def _save(project, name="file.txt", new=NEW):
    result = write_session_file(str(project), name, OLD, new)
    left = [p for p in project.rglob("*") if p.name.startswith(".afk-agents-")]
    assert left == [], "the second file is gone, whatever came of the save"
    return result


def test_a_file_that_does_not_fit_on_the_disk_stays_as_it_was(project):
    # A limit on the size of a file stands in for a full disk: the write is cut off in the same way. In a process of its
    # own, because the limit is for the whole process.
    script = (
        "import resource, signal, sys\n"
        "from companion.git_status import write_session_file\n"
        "signal.signal(signal.SIGXFSZ, signal.SIG_IGN)\n"
        "resource.setrlimit(resource.RLIMIT_FSIZE, (4096, resource.getrlimit(resource.RLIMIT_FSIZE)[1]))\n"
        "old = 'line\\n' * 2000\n"
        "print(write_session_file(sys.argv[1], 'file.txt', old, old + 'one more\\n').reason)\n"
    )
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    done = subprocess.run(
        [sys.executable, "-c", script, str(project)], cwd=root, capture_output=True, text=True, check=True
    )

    assert done.stdout.strip() == "write_failed"
    assert (project / "file.txt").read_text() == OLD
    assert [p for p in project.rglob("*") if p.name.startswith(".afk-agents-")] == []


def test_a_crash_before_the_last_step_leaves_the_old_file(project, monkeypatch):
    class Crash(BaseException):
        pass

    def crash(*_args):
        raise Crash

    monkeypatch.setattr(file_save.os, "replace", crash)
    with pytest.raises(Crash):
        write_session_file(str(project), "file.txt", OLD, NEW)

    assert (project / "file.txt").read_text() == OLD


def test_a_failure_while_writing_in_place_puts_the_old_contents_back(tmp_path, monkeypatch):
    path = tmp_path / "file.txt"
    path.write_bytes(b"old contents")
    real, calls = os.pwrite, []

    def fails_the_second_time(handle, data, offset):
        calls.append(offset)
        if len(calls) == 2:
            real(handle, data[:4], offset)
            raise OSError("input/output error")
        return real(handle, data, offset)

    monkeypatch.setattr(file_save.os, "pwrite", fails_the_second_time)
    with pytest.raises(OSError):
        file_save._write_in_place(str(path), b"old contents", b"new contents, and longer")

    assert path.read_bytes() == b"old contents"


@not_as_root
def test_a_file_in_a_folder_that_may_not_be_written_is_still_saved(project):
    project.chmod(0o555)

    assert _save(project).ok is True

    assert (project / "file.txt").read_text() == NEW


@not_as_root
def test_a_file_the_user_may_not_write_is_refused(project):
    (project / "file.txt").chmod(0o444)

    assert _save(project).reason == "write_failed"

    assert (project / "file.txt").read_text() == OLD


def test_every_name_of_a_file_shows_the_new_contents(project):
    os.link(project / "file.txt", project / "other-name.txt")

    assert _save(project).ok is True

    assert (project / "other-name.txt").read_text() == NEW


def test_a_symlink_stays_one_and_the_file_behind_it_is_saved(project):
    (project / "link.txt").symlink_to("file.txt")

    assert _save(project, "link.txt").ok is True

    assert (project / "link.txt").is_symlink()
    assert (project / "file.txt").read_text() == NEW


@pytest.mark.parametrize("mode", [0o755, 0o600, 0o664])
def test_the_mode_and_the_group_stay(project, mode):
    path = project / "file.txt"
    path.chmod(mode)
    before = path.stat()

    assert _save(project).ok is True

    after = path.stat()
    assert (after.st_mode, after.st_uid, after.st_gid) == (before.st_mode, before.st_uid, before.st_gid)


def test_the_time_is_that_of_the_save(project):
    """Git tells an edit of the same length by the time alone."""
    os.utime(project / "file.txt", (1, 1))

    assert _save(project, new=OLD.replace("line", "LINE")).ok is True

    assert (project / "file.txt").stat().st_mtime > 1_000_000


def _mark(path) -> None:
    if sys.platform == "darwin":
        subprocess.run(["xattr", "-w", "user.mark", "kept", str(path)], check=True)
    else:
        try:
            os.setxattr(path, "user.mark", b"kept")
        except OSError:
            pytest.skip("no extended attributes on this disk")


def _marked(path) -> bool:
    if sys.platform == "darwin":
        return "user.mark" in subprocess.run(["xattr", str(path)], capture_output=True, text=True).stdout
    return "user.mark" in os.listxattr(path)


def test_extended_attributes_stay(project):
    _mark(project / "file.txt")

    assert _save(project).ok is True

    assert _marked(project / "file.txt")


def test_a_file_someone_else_writes_during_the_save_is_theirs(project, monkeypatch):
    real = file_save._copy_all_but_the_contents

    def meanwhile(source, *args):
        real(source, *args)
        (project / "file.txt").write_text("the agent's work")

    monkeypatch.setattr(file_save, "_copy_all_but_the_contents", meanwhile)

    assert _save(project).reason == "conflict"

    assert (project / "file.txt").read_text() == "the agent's work"


def test_git_status_never_shows_the_second_file(tmp_path, monkeypatch):
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True, capture_output=True)
    (tmp_path / "file.txt").write_text(OLD)
    real, seen = file_save._copy_all_but_the_contents, []

    def look(*args):
        seen.append(get_status(str(tmp_path)).added)
        real(*args)

    monkeypatch.setattr(file_save, "_copy_all_but_the_contents", look)

    assert write_session_file(str(tmp_path), "file.txt", OLD, NEW).ok is True
    assert seen == [["file.txt"]]
