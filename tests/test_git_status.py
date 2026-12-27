"""Tests for companion/git_status.py, against real git repositories."""
from __future__ import annotations

import asyncio
import os
import subprocess
import time
from types import SimpleNamespace

import pytest

from companion import git_status
from companion.actions.files_git import SESSION_ACTIONS
from companion.git_status import (
    MAX_FILE_BYTES,
    get_diff,
    get_file_content,
    get_status,
    list_branches,
    list_directory,
    switch_branch,
    write_session_file,
)


def _git(cwd, *args) -> None:
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path):
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    _git(repo_dir, "init", "-q")
    _git(repo_dir, "config", "user.email", "test@example.com")
    _git(repo_dir, "config", "user.name", "Test")
    (repo_dir / "committed.txt").write_text("original\n")
    _git(repo_dir, "add", "committed.txt")
    _git(repo_dir, "commit", "-q", "-m", "Initial commit")
    return repo_dir


def test_status_on_non_git_directory_reports_not_a_repo(tmp_path):
    plain_dir = tmp_path / "not-a-repo"
    plain_dir.mkdir()

    status = get_status(str(plain_dir))

    assert status.is_git_repo is False
    assert status.modified == []
    assert status.branch is None


def test_status_reports_modified_added_and_deleted_files(repo):
    (repo / "committed.txt").write_text("changed\n")
    (repo / "new_file.txt").write_text("brand new\n")
    (repo / "to_delete.txt").write_text("bye\n")
    _git(repo, "add", "to_delete.txt")
    _git(repo, "commit", "-q", "-m", "add to_delete.txt")
    (repo / "to_delete.txt").unlink()

    status = get_status(str(repo))

    assert status.is_git_repo is True
    assert "committed.txt" in status.modified
    assert "new_file.txt" in status.added
    assert "to_delete.txt" in status.deleted


def test_status_reports_branch_and_last_commit_message(repo):
    status = get_status(str(repo))

    assert status.branch in ("main", "master")  # depends on git's init.defaultBranch
    assert status.last_commit == "Initial commit"


def test_status_matches_git_status_porcelain_output(repo):
    (repo / "committed.txt").write_text("changed\n")
    (repo / "untracked.txt").write_text("new\n")

    status = get_status(str(repo))
    porcelain = subprocess.run(
        ["git", "status", "--porcelain"], cwd=repo, capture_output=True, text=True, check=True
    ).stdout

    assert " M committed.txt" in porcelain or "M  committed.txt" in porcelain
    assert "?? untracked.txt" in porcelain
    assert "committed.txt" in status.modified
    assert "untracked.txt" in status.added


def test_diff_on_non_git_directory_reports_not_a_repo(tmp_path):
    plain_dir = tmp_path / "not-a-repo"
    plain_dir.mkdir()

    diff = get_diff(str(plain_dir), "anything.txt")

    assert diff.is_git_repo is False
    assert diff.diff is None


def test_diff_for_a_modified_tracked_file_returns_a_unified_diff(repo):
    (repo / "committed.txt").write_text("changed content\n")

    diff = get_diff(str(repo), "committed.txt")

    assert diff.is_git_repo is True
    assert diff.is_binary is False
    assert "-original" in diff.diff
    assert "+changed content" in diff.diff


def test_diff_for_a_new_untracked_file_returns_a_diff_against_empty(repo):
    (repo / "new_file.txt").write_text("brand new content\n")

    diff = get_diff(str(repo), "new_file.txt")

    assert diff.is_git_repo is True
    assert diff.is_binary is False
    assert "brand new content" in diff.diff


def test_diff_for_a_binary_file_reports_binary_without_a_text_diff(repo):
    (repo / "image.png").write_bytes(bytes([0x89, 0x50, 0x4E, 0x47, 0x00, 0x01, 0x02, 0x03]))

    diff = get_diff(str(repo), "image.png")

    assert diff.is_git_repo is True
    assert diff.is_binary is True
    assert diff.diff is None


# --- get_file_content -------------------------------------------------------


def test_get_file_content_for_a_real_changed_file_returns_its_exact_current_content(repo):
    (repo / "committed.txt").write_text("changed content\n")

    result = get_file_content(str(repo), "committed.txt")

    assert result.ok is True
    assert result.content == "changed content\n"
    assert result.reason is None


def test_get_file_content_matches_a_changed_files_relative_path_against_git_status(repo):
    """The phone names a file by its path below the session's folder."""
    nested = repo / "src" / "app.py"
    nested.parent.mkdir()
    nested.write_text("print('new')\n")
    _git(repo, "add", "src/app.py")

    result = get_file_content(str(repo), "src/app.py")

    assert result.ok is True
    assert result.content == "print('new')\n"


def test_get_file_content_rejects_a_path_traversal_attempt_before_reading_anything(repo):
    outside_secret = repo.parent / "secret.txt"
    outside_secret.write_text("do not read me\n")

    result = get_file_content(str(repo), "../secret.txt")

    assert result.ok is False
    assert result.reason == "path_escape"
    assert result.content is None


def test_get_file_content_reads_a_tracked_file_that_has_no_changes(repo):
    (repo / "untouched.txt").write_text("never modified\n")
    _git(repo, "add", "untouched.txt")
    _git(repo, "commit", "-q", "-m", "add untouched.txt")

    result = get_file_content(str(repo), "untouched.txt")

    assert result.ok is True
    assert result.content == "never modified\n"


def test_get_file_content_refuses_a_git_ignored_file_such_as_a_dotenv(repo):
    (repo / ".gitignore").write_text(".env\n")
    (repo / ".env").write_text("SECRET=1\n")

    result = get_file_content(str(repo), ".env")

    assert result.ok is False
    assert result.reason == "not_in_project"
    assert result.content is None


def test_get_file_content_refuses_anything_inside_dot_git(repo):
    result = get_file_content(str(repo), ".git/config")

    assert result.ok is False
    assert result.reason == "not_in_project"


def test_get_file_content_refuses_a_file_over_the_size_limit(repo):
    (repo / "huge.txt").write_text("x" * (MAX_FILE_BYTES + 1))

    result = get_file_content(str(repo), "huge.txt")

    assert result.ok is False
    assert result.reason == "too_large"


def test_get_file_content_flags_an_unchanged_binary_file_too(repo):
    (repo / "logo.png").write_bytes(b"\x89PNG\x00\x01\x02")
    _git(repo, "add", "logo.png")
    _git(repo, "commit", "-q", "-m", "add logo")

    result = get_file_content(str(repo), "logo.png")

    assert result.ok is False
    assert result.reason == "binary"


def test_get_file_content_refuses_a_symlink_that_leaves_the_project(repo, tmp_path):
    outside = tmp_path / "outside.txt"
    outside.write_text("not part of the project\n")
    (repo / "link.txt").symlink_to(outside)

    result = get_file_content(str(repo), "link.txt")

    assert result.ok is False
    assert result.reason == "path_escape"


def test_get_file_content_in_a_folder_that_is_not_a_git_repo_reads_files_but_not_node_modules(tmp_path):
    (tmp_path / "notes.txt").write_text("plain folder\n")
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "dep.js").write_text("module.exports = 1\n")

    assert get_file_content(str(tmp_path), "notes.txt").content == "plain folder\n"
    refused = get_file_content(str(tmp_path), "node_modules/dep.js")
    assert refused.ok is False and refused.reason == "not_in_project"
def test_get_file_content_flags_a_binary_changed_file_instead_of_returning_content(repo):
    (repo / "image.png").write_bytes(bytes([0x89, 0x50, 0x4E, 0x47, 0x00, 0x01, 0x02, 0x03]))

    result = get_file_content(str(repo), "image.png")

    assert result.ok is False
    assert result.reason == "binary"
    assert result.content is None


def test_get_file_content_rejects_a_file_git_status_reports_as_deleted(repo):
    (repo / "to_delete.txt").write_text("bye\n")
    _git(repo, "add", "to_delete.txt")
    _git(repo, "commit", "-q", "-m", "add to_delete.txt")
    (repo / "to_delete.txt").unlink()

    result = get_file_content(str(repo), "to_delete.txt")

    assert result.ok is False
    assert result.reason == "deleted"
    assert result.content is None


# --- write_session_file -----------------------------------------------------


def test_write_session_file_succeeds_when_on_disk_content_matches_previous_content(repo):
    (repo / "committed.txt").write_text("changed\n")

    result = write_session_file(str(repo), "committed.txt", previous_content="changed\n", new_content="fixed\n")

    assert result.ok is True
    assert result.reason is None
    assert (repo / "committed.txt").read_text() == "fixed\n"


def test_write_session_file_rejects_a_conflict_and_leaves_the_file_untouched(repo):
    (repo / "committed.txt").write_text("changed on disk\n")

    result = write_session_file(
        str(repo), "committed.txt", previous_content="stale fetched content\n", new_content="fixed\n"
    )

    assert result.ok is False
    assert result.reason == "conflict"
    assert (repo / "committed.txt").read_text() == "changed on disk\n"


def test_write_session_file_rejects_a_path_traversal_attempt_without_touching_the_file(repo):
    outside_secret = repo.parent / "secret.txt"
    outside_secret.write_text("original\n")

    result = write_session_file(
        str(repo), "../secret.txt", previous_content="original\n", new_content="overwritten\n"
    )

    assert result.ok is False
    assert result.reason == "path_escape"
    assert outside_secret.read_text() == "original\n"


def test_write_session_file_edits_a_tracked_file_that_has_no_changes(repo):
    (repo / "untouched.txt").write_text("never modified\n")
    _git(repo, "add", "untouched.txt")
    _git(repo, "commit", "-q", "-m", "add untouched.txt")

    result = write_session_file(
        str(repo), "untouched.txt", previous_content="never modified\n", new_content="now edited\n"
    )

    assert result.ok is True
    assert (repo / "untouched.txt").read_text() == "now edited\n"


def test_write_session_file_refuses_an_ignored_file_without_touching_it(repo):
    (repo / ".gitignore").write_text(".env\n")
    (repo / ".env").write_text("SECRET=1\n")

    result = write_session_file(str(repo), ".env", previous_content="SECRET=1\n", new_content="SECRET=2\n")

    assert result.ok is False
    assert result.reason == "not_in_project"
    assert (repo / ".env").read_text() == "SECRET=1\n"


def test_write_session_file_refuses_to_write_inside_dot_git(repo):
    original = (repo / ".git" / "HEAD").read_text()

    result = write_session_file(str(repo), ".git/HEAD", previous_content=original, new_content="ref: refs/heads/x\n")

    assert result.ok is False
    assert result.reason == "not_in_project"
    assert (repo / ".git" / "HEAD").read_text() == original


def test_write_session_file_refuses_new_content_over_the_size_limit(repo):
    result = write_session_file(
        str(repo), "committed.txt", previous_content="original\n", new_content="x" * (MAX_FILE_BYTES + 1)
    )

    assert result.ok is False
    assert result.reason == "too_large"
    assert (repo / "committed.txt").read_text() == "original\n"
def test_get_file_content_reports_read_failed_for_a_non_utf8_file_instead_of_crashing(repo):
    """A text file in another encoding has no NUL byte, so it does not count as binary. Reading it as UTF-8 then fails,
    and the phone has to be told."""
    target = repo / "latin1.txt"
    # "é" in Latin-1, which is no valid UTF-8, and has no NUL byte.
    target.write_bytes(b"caf\xe9\n")
    _git(repo, "add", "latin1.txt")

    result = get_file_content(str(repo), "latin1.txt")

    assert result.ok is False
    assert result.reason == "read_failed"
    assert result.content is None


def test_write_session_file_reports_read_failed_for_a_non_utf8_file_instead_of_crashing(repo):
    target = repo / "latin1.txt"
    target.write_bytes(b"caf\xe9\n")
    _git(repo, "add", "latin1.txt")

    result = write_session_file(str(repo), "latin1.txt", previous_content="anything", new_content="new")

    assert result.ok is False
    assert result.reason == "read_failed"


def test_write_session_file_rejects_a_deleted_file_without_recreating_it(repo):
    (repo / "to_delete.txt").write_text("bye\n")
    _git(repo, "add", "to_delete.txt")
    _git(repo, "commit", "-q", "-m", "add to_delete.txt")
    (repo / "to_delete.txt").unlink()

    result = write_session_file(str(repo), "to_delete.txt", previous_content="bye\n", new_content="resurrected\n")

    assert result.ok is False
    assert result.reason == "deleted"
    assert not (repo / "to_delete.txt").exists()


# --- diff of a file with no changes ------------------------------------------


def test_diff_for_a_tracked_file_with_no_changes_is_empty_not_the_whole_file_as_new(repo):
    result = get_diff(str(repo), "committed.txt")

    assert result.is_git_repo is True
    assert result.is_binary is False
    assert result.diff is None


# --- status and listing relative to a session folder inside the repository ---


def test_status_paths_are_relative_to_a_session_folder_below_the_repo_root(repo):
    (repo / "sub").mkdir()
    (repo / "sub" / "inner.txt").write_text("inside\n")
    (repo / "outside.txt").write_text("elsewhere in the repo\n")

    status = get_status(str(repo / "sub"))

    assert status.added == ["inner.txt"]  # not "sub/inner.txt", and not the change outside the session folder


# --- list_directory ----------------------------------------------------------


def _names(listing):
    return [(e.name, e.kind) for e in listing.entries]


def test_listing_the_top_shows_folders_first_then_files_with_changes_marked(repo):
    (repo / "src").mkdir()
    (repo / "src" / "app.py").write_text("print('hi')\n")
    _git(repo, "add", "src/app.py")
    _git(repo, "commit", "-q", "-m", "add src")
    (repo / "committed.txt").write_text("edited\n")  # modified
    (repo / "new.txt").write_text("brand new\n")  # untracked

    listing = list_directory(str(repo))

    assert listing.ok is True and listing.is_git_repo is True and listing.path == ""
    assert _names(listing) == [("src", "dir"), ("committed.txt", "file"), ("new.txt", "file")]
    changes = {e.name: e.change for e in listing.entries}
    assert changes["committed.txt"] == "M" and changes["new.txt"] == "A"
    assert [e.has_changes for e in listing.entries if e.kind == "dir"] == [False]


def test_a_folder_is_marked_when_something_below_it_changed(repo):
    (repo / "src" / "deep").mkdir(parents=True)
    (repo / "src" / "deep" / "a.py").write_text("a\n")
    (repo / "docs").mkdir()
    (repo / "docs" / "readme.md").write_text("docs\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "tree")
    (repo / "src" / "deep" / "a.py").write_text("changed\n")

    top = {e.name: e.has_changes for e in list_directory(str(repo)).entries if e.kind == "dir"}
    inner = {e.name: e.has_changes for e in list_directory(str(repo), "src").entries if e.kind == "dir"}

    assert top == {"docs": False, "src": True}
    assert inner == {"deep": True}


def test_listing_a_subfolder_shows_only_its_own_contents(repo):
    (repo / "src").mkdir()
    (repo / "src" / "app.py").write_text("a\n")
    (repo / "src" / "util.py").write_text("u\n")

    listing = list_directory(str(repo), "src")

    assert listing.path == "src"
    assert _names(listing) == [("app.py", "file"), ("util.py", "file")]


def test_listing_leaves_out_git_ignored_files_and_folders(repo):
    (repo / ".gitignore").write_text(".env\nnode_modules/\n")
    (repo / ".env").write_text("SECRET=1\n")
    (repo / "node_modules").mkdir()
    (repo / "node_modules" / "dep.js").write_text("x\n")

    names = [e.name for e in list_directory(str(repo)).entries]

    assert ".env" not in names and "node_modules" not in names
    assert ".gitignore" in names and "committed.txt" in names


def test_a_deleted_file_is_still_listed_and_marked_deleted(repo):
    (repo / "committed.txt").unlink()

    listing = list_directory(str(repo))

    assert {e.name: e.change for e in listing.entries}["committed.txt"] == "D"


def test_a_file_removed_from_the_index_with_git_rm_is_still_listed_as_deleted(repo):
    _git(repo, "rm", "-q", "committed.txt")

    listing = list_directory(str(repo))

    assert {e.name: e.change for e in listing.entries}["committed.txt"] == "D"


def test_listing_refuses_a_path_that_leaves_the_project_or_enters_dot_git(repo):
    assert list_directory(str(repo), "..").reason == "path_escape"
    assert list_directory(str(repo), "../../etc").reason == "path_escape"
    assert list_directory(str(repo), ".git").reason == "not_in_project"


def test_listing_a_file_or_a_missing_folder_says_so(repo):
    assert list_directory(str(repo), "committed.txt").reason == "not_a_directory"
    assert list_directory(str(repo), "nope").reason == "not_a_directory"


def test_listing_a_folder_that_is_not_a_git_repo_walks_it_and_skips_noise_folders(tmp_path):
    (tmp_path / "app.py").write_text("a\n")
    (tmp_path / "src").mkdir()
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "__pycache__").mkdir()

    listing = list_directory(str(tmp_path))

    assert listing.ok is True and listing.is_git_repo is False
    assert _names(listing) == [("src", "dir"), ("app.py", "file")]
    assert all(e.change is None for e in listing.entries)


def test_a_very_large_folder_is_cut_off_and_says_so(repo, monkeypatch):
    monkeypatch.setattr(git_status, "MAX_DIRECTORY_ENTRIES", 3)
    for i in range(5):
        (repo / f"f{i}.txt").write_text("x\n")

    listing = list_directory(str(repo))

    assert listing.truncated is True
    assert len(listing.entries) == 3


def test_listing_from_a_session_folder_below_the_repo_root_uses_paths_relative_to_it(repo):
    (repo / "sub").mkdir()
    (repo / "sub" / "inner.txt").write_text("inside\n")
    (repo / "outside.txt").write_text("elsewhere\n")

    listing = list_directory(str(repo / "sub"))

    assert _names(listing) == [("inner.txt", "file")]
    assert listing.entries[0].change == "A"


# --- list_branches -------------------------------------------------------------------------------------------


def _current_branch(repo) -> str:
    out = subprocess.run(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=repo, capture_output=True, text=True, check=True)
    return out.stdout.strip()


def test_listing_branches_outside_a_repository_says_so(tmp_path):
    listing = list_branches(str(tmp_path))

    assert listing.ok is True and listing.is_git_repo is False and listing.branches == []


def test_listing_branches_marks_the_current_one_and_lists_the_others(repo):
    _git(repo, "branch", "feature/login")
    _git(repo, "branch", "docs")

    listing = list_branches(str(repo))

    assert listing.ok is True and listing.is_git_repo is True
    assert listing.current == _current_branch(repo)
    assert set(listing.branches) == {_current_branch(repo), "feature/login", "docs"}
    assert listing.detached_at is None


def test_listing_branches_puts_the_most_recently_committed_first(repo):
    _git(repo, "checkout", "-q", "-b", "older")
    (repo / "o.txt").write_text("o\n")
    _git(repo, "add", "o.txt")
    _git(repo, "commit", "-q", "-m", "older")
    _git(repo, "checkout", "-q", "-b", "newer")
    (repo / "n.txt").write_text("n\n")
    _git(repo, "add", "n.txt")
    _git(repo, "commit", "-q", "-m", "newer")

    listing = list_branches(str(repo))

    assert listing.branches.index("newer") < listing.branches.index("older")


def test_a_detached_head_has_no_current_branch_but_says_where_it_is(repo):
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=True).stdout.strip()
    _git(repo, "checkout", "-q", "--detach", head)

    listing = list_branches(str(repo))

    assert listing.current is None
    assert listing.detached_at == head[: len(listing.detached_at)]


# --- switch_branch -------------------------------------------------------------------------------------------


def test_switching_to_an_existing_branch_checks_it_out(repo):
    _git(repo, "branch", "feature/login")

    result = switch_branch(str(repo), "feature/login")

    assert result.ok is True and result.branch == "feature/login" and result.created is False
    assert _current_branch(repo) == "feature/login"


def test_switching_to_the_branch_you_are_already_on_is_a_harmless_success(repo):
    current = _current_branch(repo)

    result = switch_branch(str(repo), current)

    assert result.ok is True and result.branch == current


def test_uncommitted_changes_that_do_not_conflict_come_along_to_the_new_branch(repo):
    _git(repo, "branch", "feature/login")
    (repo / "committed.txt").write_text("edited but not committed\n")

    result = switch_branch(str(repo), "feature/login")

    assert result.ok is True
    assert (repo / "committed.txt").read_text() == "edited but not committed\n"  # nothing was lost


def test_a_switch_that_would_overwrite_uncommitted_changes_is_refused_and_loses_nothing(repo):
    _git(repo, "checkout", "-q", "-b", "other")
    (repo / "committed.txt").write_text("a different committed version\n")
    _git(repo, "commit", "-q", "-am", "change on other")
    _git(repo, "checkout", "-q", "-")
    (repo / "committed.txt").write_text("my uncommitted work\n")
    start = _current_branch(repo)

    result = switch_branch(str(repo), "other")

    assert result.ok is False
    assert result.reason == "would_overwrite_changes"
    assert result.detail and "committed.txt" in result.detail
    assert _current_branch(repo) == start
    assert (repo / "committed.txt").read_text() == "my uncommitted work\n"


def test_an_untracked_file_in_the_way_blocks_the_switch_too(repo):
    _git(repo, "checkout", "-q", "-b", "other")
    (repo / "clash.txt").write_text("tracked on other\n")
    _git(repo, "add", "clash.txt")
    _git(repo, "commit", "-q", "-m", "add clash")
    _git(repo, "checkout", "-q", "-")
    (repo / "clash.txt").write_text("untracked here\n")

    result = switch_branch(str(repo), "other")

    assert result.ok is False and result.reason == "would_overwrite_changes"
    assert (repo / "clash.txt").read_text() == "untracked here\n"


def test_switching_to_a_name_that_is_not_a_local_branch_is_refused(repo):
    result = switch_branch(str(repo), "no-such-branch")

    assert result.ok is False and result.reason == "not_a_branch"


@pytest.mark.parametrize("name", ["--force", "-f", "--detach", "HEAD~1", "main;rm -rf", "a b", "..", ""])
def test_a_name_that_could_be_an_option_or_a_revision_is_refused_without_running_git(repo, name):
    start = _current_branch(repo)

    result = switch_branch(str(repo), name)

    assert result.ok is False and result.reason == "not_a_branch"
    assert _current_branch(repo) == start


def test_creating_a_branch_makes_it_from_the_current_commit_and_switches_to_it(repo):
    result = switch_branch(str(repo), "feature/new", create=True)

    assert result.ok is True and result.created is True and result.branch == "feature/new"
    assert _current_branch(repo) == "feature/new"


def test_creating_a_branch_carries_uncommitted_changes_with_it(repo):
    (repo / "committed.txt").write_text("work in progress\n")

    result = switch_branch(str(repo), "feature/wip", create=True)

    assert result.ok is True
    assert (repo / "committed.txt").read_text() == "work in progress\n"


@pytest.mark.parametrize("name", ["", "-bad", "--force", "has space", "double..dot", "ends.lock", "a~b", "a^b", "a:b", "a\\b", "@{"])
def test_creating_a_branch_with_an_invalid_name_is_refused(repo, name):
    start = _current_branch(repo)

    result = switch_branch(str(repo), name, create=True)

    assert result.ok is False and result.reason == "invalid_name"
    assert _current_branch(repo) == start


def test_creating_a_branch_whose_name_is_taken_is_refused(repo):
    _git(repo, "branch", "taken")

    result = switch_branch(str(repo), "taken", create=True)

    assert result.ok is False and result.reason == "branch_exists"


def test_switching_is_refused_while_a_merge_is_half_done(repo):
    _git(repo, "branch", "feature/login")
    (repo / ".git" / "MERGE_HEAD").write_text("0" * 40 + "\n")

    result = switch_branch(str(repo), "feature/login")

    assert result.ok is False and result.reason == "operation_in_progress"
    assert _current_branch(repo) != "feature/login"


def test_switching_is_refused_while_a_rebase_is_in_progress(repo):
    _git(repo, "branch", "feature/login")
    (repo / ".git" / "rebase-merge").mkdir()

    result = switch_branch(str(repo), "feature/login")

    assert result.ok is False and result.reason == "operation_in_progress"


def test_switching_outside_a_repository_is_refused(tmp_path):
    result = switch_branch(str(tmp_path), "main")

    assert result.ok is False and result.reason == "not_a_repo"


def test_a_switch_never_discards_work_even_when_asked_in_an_option_like_name(repo):
    (repo / "committed.txt").write_text("precious uncommitted work\n")

    switch_branch(str(repo), "--discard-changes")
    switch_branch(str(repo), "-f")

    assert (repo / "committed.txt").read_text() == "precious uncommitted work\n"



# --- unusual repositories ------------------------------------------------------------------------------------


@pytest.fixture
def unborn(tmp_path):
    """A repository with no commits yet."""
    repo_dir = tmp_path / "unborn"
    repo_dir.mkdir()
    _git(repo_dir, "init", "-q", "-b", "main")
    (repo_dir / "new.txt").write_text("x\n")
    return repo_dir


def test_a_repository_with_no_commits_still_reports_its_branch_name(unborn):
    status = get_status(str(unborn))

    assert status.is_git_repo is True
    assert status.branch == "main"
    assert status.added == ["new.txt"]
    assert status.last_commit is None


def test_a_repository_with_no_commits_lists_its_branch_as_the_current_one_and_can_create_another(unborn):
    listing = list_branches(str(unborn))

    assert listing.current == "main" and listing.unborn is True and listing.branches == ["main"]
    result = switch_branch(str(unborn), "feature/first", create=True)
    assert result.ok is True
    assert list_branches(str(unborn)).current == "feature/first"
    assert get_file_content(str(unborn), "new.txt").content == "x\n"


def test_a_nested_repository_is_not_listed_as_a_file_and_not_reported_as_a_change(repo):
    nested = repo / "vendor" / "lib"
    nested.mkdir(parents=True)
    _git(nested, "init", "-q")
    (nested / "f.txt").write_text("nested\n")

    top = [e.name for e in list_directory(str(repo)).entries]
    status = get_status(str(repo))

    assert "vendor" not in top
    assert not any(path.startswith("vendor") for path in status.added)


def test_a_submodule_is_not_listed_as_a_file(repo, tmp_path):
    upstream = tmp_path / "upstream"
    upstream.mkdir()
    _git(upstream, "init", "-q")
    _git(upstream, "config", "user.email", "t@example.com")
    _git(upstream, "config", "user.name", "T")
    (upstream / "u.txt").write_text("u\n")
    _git(upstream, "add", ".")
    _git(upstream, "commit", "-q", "-m", "u")
    _git(repo, "-c", "protocol.file.allow=always", "submodule", "add", "-q", str(upstream), "sub")

    names = [(e.name, e.kind) for e in list_directory(str(repo)).entries]

    assert ("sub", "file") not in names and ("sub", "dir") not in names
    assert ("committed.txt", "file") in names


def test_unusual_file_names_are_listed_changed_and_readable(repo):
    names = ["café.txt", "with space.txt", "-dash.txt", "ключ.md", 'quote"d.txt', "tab\there.txt", "emoji-\U0001f600.txt"]
    for name in names:
        (repo / name).write_text("x\n")

    listed = {e.name for e in list_directory(str(repo)).entries}
    added = set(get_status(str(repo)).added)

    assert set(names) <= listed
    assert set(names) <= added
    for name in names:
        assert get_file_content(str(repo), name).ok is True, name


def test_a_symlinked_folder_that_leaves_the_project_cannot_be_listed_or_read(repo, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("S\n")
    (repo / "to_outside").symlink_to(outside)

    assert list_directory(str(repo), "to_outside").reason == "path_escape"
    assert get_file_content(str(repo), "to_outside/secret.txt").reason == "path_escape"
    assert write_session_file(str(repo), "to_outside/secret.txt", "S\n", "changed\n").reason == "path_escape"
    assert (outside / "secret.txt").read_text() == "S\n"


def test_a_session_folder_below_the_repo_root_reads_and_diffs_relative_to_it(repo):
    (repo / "pkg" / "src").mkdir(parents=True)
    (repo / "pkg" / "src" / "m.py").write_text("1\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "pkg")
    (repo / "pkg" / "src" / "m.py").write_text("2\n")
    (repo / "root_only.txt").write_text("r\n")
    session = str(repo / "pkg")

    assert get_status(session).modified == ["src/m.py"]
    assert "+2" in (get_diff(session, "src/m.py").diff or "")
    assert get_file_content(session, "../root_only.txt").reason == "path_escape"


# --- size limits ---------------------------------------------------------------------------------------------


def test_a_flood_of_untracked_files_is_capped_and_tracked_changes_still_come_first(repo, monkeypatch):
    monkeypatch.setattr(git_status, "MAX_CHANGED_PATHS", 5)
    (repo / "committed.txt").write_text("edited\n")
    for i in range(20):
        (repo / f"noise{i:02d}.txt").write_text("x\n")

    status = get_status(str(repo))

    assert status.truncated is True and status.total_changes == 21
    assert status.modified == ["committed.txt"]  # the real change is never pushed out by the noise
    assert len(status.modified) + len(status.added) + len(status.deleted) == 5


def test_a_phone_can_ask_for_fewer_changes_and_not_for_more_than_there_may_be(repo, monkeypatch):
    monkeypatch.setattr(git_status, "MAX_CHANGED_PATHS", 5)
    (repo / "committed.txt").write_text("edited\n")
    for i in range(20):
        (repo / f"noise{i:02d}.txt").write_text("x\n")

    def listed(limit):
        status = get_status(str(repo), limit)
        assert status.truncated is True and status.total_changes == 21 and status.modified == ["committed.txt"]
        assert set(status.line_counts) == {"committed.txt", *status.added}, "only the listed files are counted"
        return len(status.added) + 1, status.to_dict()["limit"]

    assert listed(3) == (3, 3)
    assert listed(None) == (5, 5) and listed(900) == (5, 5)


def test_the_status_reply_stays_far_below_the_relay_message_limit_even_with_60000_untracked_files(repo):
    import json

    noise = repo / "node_modules"
    noise.mkdir()
    for d in range(60):
        folder = noise / f"pkg{d:03d}"
        folder.mkdir()
        for f in range(100):
            (folder / f"f{f:03d}.js").write_text("x")

    status = get_status(str(repo))

    assert status.truncated is True and status.total_changes == 6000
    assert len(json.dumps(status.to_dict())) < 200_000  # the relay closes a connection above 4 MB


def test_a_huge_diff_is_cut_and_says_so(repo, monkeypatch):
    monkeypatch.setattr(git_status, "MAX_DIFF_CHARS", 200)
    (repo / "committed.txt").write_text("line\n" * 500)

    diff = get_diff(str(repo), "committed.txt")

    assert diff.truncated is True
    assert len(diff.diff) == 200


def test_a_small_diff_is_not_marked_cut(repo):
    (repo / "committed.txt").write_text("edited\n")

    assert get_diff(str(repo), "committed.txt").truncated is False


# --- switching: unusual names and states ---------------------------------------------------------------------


def _hook(repo, body):
    hook = repo / ".git" / "hooks" / "post-checkout"
    hook.write_text("#!/bin/sh\n" + body)
    hook.chmod(0o755)


def test_a_failing_post_checkout_hook_does_not_make_a_real_switch_look_like_a_failure(repo):
    _git(repo, "branch", "other")
    _hook(repo, "echo 'hook says no' >&2\nexit 1\n")

    result = switch_branch(str(repo), "other")

    assert _current_branch(repo) == "other"
    assert result.ok is True and result.branch == "other"
    assert "hook says no" in (result.detail or "")


def test_a_slow_hook_that_outlives_the_timeout_still_reports_the_switch_that_happened(repo, monkeypatch):
    monkeypatch.setattr(git_status, "SWITCH_TIMEOUT_SECONDS", 1)
    _git(repo, "branch", "other")
    _hook(repo, "sleep 4\n")

    result = switch_branch(str(repo), "other")

    assert _current_branch(repo) == "other"
    assert result.ok is True
    assert not (repo / ".git" / "index.lock").exists()


def test_a_branch_checked_out_in_another_worktree_is_explained(repo, tmp_path):
    _git(repo, "branch", "other")
    _git(repo, "worktree", "add", "-q", str(tmp_path / "wt"), "other")

    result = switch_branch(str(repo), "other")

    assert result.ok is False and result.reason == "checked_out_elsewhere"
    assert "worktree" in (result.detail or "")


def test_a_branch_name_that_clashes_with_an_existing_one_is_explained(repo):
    _git(repo, "branch", "feature/login")

    clash = switch_branch(str(repo), "feature", create=True)  # a name cannot be both a branch and a folder of them
    under = switch_branch(str(repo), "feature/login/x", create=True)

    assert clash.ok is False and clash.reason == "name_conflict"
    assert under.ok is False and under.reason == "name_conflict"


def test_a_branch_named_at_is_refused(repo):
    assert switch_branch(str(repo), "@", create=True).reason == "invalid_name"


def test_a_leftover_index_lock_is_reported_as_busy_not_as_a_crash(repo):
    _git(repo, "branch", "other")
    (repo / ".git" / "index.lock").write_text("")

    result = switch_branch(str(repo), "other")

    assert result.ok is False and result.reason == "repo_busy"
    assert _current_branch(repo) != "other"


def test_switching_while_detached_with_uncommitted_changes_carries_them(repo):
    _git(repo, "branch", "other")
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=True).stdout.strip()
    _git(repo, "checkout", "-q", "--detach", head)
    (repo / "committed.txt").write_text("dirty\n")

    result = switch_branch(str(repo), "other")

    assert result.ok is True and _current_branch(repo) == "other"
    assert (repo / "committed.txt").read_text() == "dirty\n"


def test_branch_names_with_unusual_characters_work(repo):
    for name in ["feature/login", "Feature/Case", "ветка", "a.b", "README.md", "release-1.0"]:
        result = switch_branch(str(repo), name, create=True)
        assert result.ok is True, (name, result)
        assert _current_branch(repo) == name
        _git(repo, "switch", "-q", "-")


def test_status_counts_lines_added_and_removed_per_file(repo):
    (repo / "committed.txt").write_text("changed\nsecond\n")
    (repo / "new.txt").write_text("one\ntwo\nthree\n")
    (repo / "tracked_gone.txt").write_text("a\nb\n")
    _git(repo, "add", "tracked_gone.txt")
    _git(repo, "commit", "-q", "-m", "add file to delete")
    (repo / "tracked_gone.txt").unlink()

    counts = get_status(str(repo)).line_counts

    assert counts["committed.txt"] == {"additions": 2, "deletions": 1}
    assert counts["new.txt"] == {"additions": 3, "deletions": 0}
    assert counts["tracked_gone.txt"] == {"additions": 0, "deletions": 2}
    assert "line_counts" in get_status(str(repo)).to_dict()


def test_status_leaves_binary_files_without_counts(repo):
    (repo / "image.bin").write_bytes(b"\x00\x01\x02")
    (repo / "committed.txt").write_text("changed\n")

    counts = get_status(str(repo)).line_counts

    assert "image.bin" not in counts
    assert counts["committed.txt"] == {"additions": 1, "deletions": 1}


def test_status_counts_relative_to_a_session_in_a_subfolder(repo):
    (repo / "pkg").mkdir()
    (repo / "pkg" / "mod.py").write_text("x = 1\n")
    _git(repo, "add", "pkg/mod.py")
    _git(repo, "commit", "-q", "-m", "pkg")
    (repo / "pkg" / "mod.py").write_text("x = 2\ny = 3\n")
    (repo / "committed.txt").write_text("outside the session folder\n")

    counts = get_status(str(repo / "pkg")).line_counts

    assert counts == {"mod.py": {"additions": 2, "deletions": 1}}


def test_status_in_a_repository_without_commits_counts_new_files(tmp_path):
    repo_dir = tmp_path / "fresh"
    repo_dir.mkdir()
    _git(repo_dir, "init", "-q")
    (repo_dir / "a.txt").write_text("1\n2\n")

    status = get_status(str(repo_dir))

    assert status.line_counts == {"a.txt": {"additions": 2, "deletions": 0}}


# The diff action answers a phone, so it has to hold the same line as reading a file: nothing outside the session's
# folder and nothing git ignores.
@pytest.mark.parametrize("via", ["relative", "absolute", "symlink"])
def test_diff_never_returns_a_file_outside_the_session_folder(repo, tmp_path, via):
    canary = tmp_path / "canary.txt"
    canary.write_text("CANARY-SECRET\n")
    if via == "symlink":
        (repo / "link.txt").symlink_to(canary)
    path = {"relative": "../canary.txt", "absolute": str(canary), "symlink": "link.txt"}[via]

    diff = get_diff(str(repo), path)

    assert "CANARY-SECRET" not in (diff.diff or "")
    assert diff.diff is None
    assert diff.reason == "path_escape"


def test_diff_never_returns_an_ignored_file(repo):
    (repo / ".gitignore").write_text(".env\n")
    (repo / ".env").write_text("CANARY-SECRET\n")

    diff = get_diff(str(repo), ".env")

    assert diff.diff is None
    assert diff.reason == "not_in_project"


def test_diff_does_not_treat_the_path_as_a_git_pattern(repo, tmp_path):
    sub = repo / "sub"
    sub.mkdir()
    (repo / "outside_the_session.txt").write_text("CANARY-SECRET\n")
    _git(repo, "add", "outside_the_session.txt")
    _git(repo, "commit", "-q", "-m", "add")
    (repo / "outside_the_session.txt").unlink()

    diff = get_diff(str(sub), ":(top)outside_the_session.txt")

    assert diff.diff is None
    assert diff.reason is not None


def test_diff_of_a_deleted_tracked_file_still_works_while_reading_it_is_still_refused(repo):
    (repo / "committed.txt").unlink()

    diff = get_diff(str(repo), "committed.txt")

    assert "-original" in diff.diff
    assert diff.reason is None
    assert get_file_content(str(repo), "committed.txt").reason == "deleted"


def test_diff_of_a_file_removed_with_git_rm_still_works(repo):
    _git(repo, "rm", "-q", "committed.txt")

    assert "-original" in get_diff(str(repo), "committed.txt").diff


def test_membership_is_asked_of_git_for_the_one_path_and_matches_the_whole_listing(repo):
    """A file is in the project when git tracks it or would; the check names just that path, so a sibling that merely
    shares its start, a folder, an ignored file and a name made of glob characters are all judged exactly as the
    full listing judges them."""
    (repo / "a").write_text("a\n")
    (repo / "a.txt").write_text("a.txt\n")
    (repo / "dir").mkdir()
    (repo / "dir" / "inner.txt").write_text("x\n")
    (repo / "*.txt").write_text("glob\n")
    (repo / "secret.env").write_text("TOKEN=1\n")
    (repo / ".gitignore").write_text("secret.env\n")

    listed = set(git_status._listed_files(str(repo)))
    for relative in ["committed.txt", "a", "a.txt", "dir", "dir/inner.txt", "*.txt", "secret.env", "missing.txt", "b.txt"]:
        assert git_status._is_listed(str(repo), relative) == (relative in listed), relative
    assert git_status._is_listed(str(repo), "*.txt") is True
    assert git_status._is_listed(str(repo), "secret.env") is False
    assert git_status._is_listed(str(repo), "dir") is False


# --- line ends ----------------------------------------------------------------------------------------------


def _edit(repo, name, content: bytes, change) -> bytes:
    """What is on disk after the phone fetched the file, its editor changed the text, and it was saved."""
    (repo / name).write_bytes(content)
    fetched = get_file_content(str(repo), name).content
    # The editor hands back text whose lines all end in "\n", whatever it was given.
    edited = change(fetched.replace("\r\n", "\n").replace("\r", "\n"))
    assert write_session_file(str(repo), name, fetched, edited).ok is True
    return (repo / name).read_bytes()


@pytest.mark.parametrize(
    "before, after",
    [
        (b"one\r\ntwo\r\nthree\r\n", b"one\r\nTWO\r\nthree\r\n"),
        (b"one\r\ntwo", b"one\r\nTWO"),
        (b"one\rtwo\rthree", b"one\rTWO\rthree"),
        (b"one\ntwo\nthree\n", b"one\nTWO\nthree\n"),
        (b"two", b"TWO"),
        ("\ufeffone\r\ntwo\r\n".encode(), "\ufeffone\r\nTWO\r\n".encode()),
        # Only "\r\n", "\r" and "\n" end a line; the other separators Python knows are ordinary text.
        ("a\x0cb\u2028c\r\ntwo\r\n".encode(), "a\x0cb\u2028c\r\nTWO\r\n".encode()),
    ],
)
def test_saving_an_edit_keeps_the_files_own_line_ends(repo, before, after):
    assert _edit(repo, "committed.txt", before, lambda text: text.replace("two", "TWO")) == after


def test_new_lines_get_the_line_end_the_file_uses(repo):
    after = _edit(repo, "committed.txt", b"one\r\ntwo\r\n", lambda text: text.replace("two", "two\nand a half"))

    assert after == b"one\r\ntwo\r\nand a half\r\n"


def test_in_a_file_that_mixes_line_ends_every_line_that_was_not_edited_keeps_its_own(repo):
    before = b"a\r\nb\nc\r\nd\ne\r\nf\ng\r\n"

    after = _edit(repo, "committed.txt", before, lambda t: t.replace("b\n", "B\n").replace("e\n", "new\ne\nE\n"))

    assert after == b"a\r\nB\r\nc\r\nd\nnew\r\ne\r\nE\r\nf\ng\r\n"


@pytest.mark.parametrize("sent", ["one\nTWO\n", "one\r\nTWO\r\n"])
def test_what_is_saved_does_not_depend_on_the_line_ends_the_phone_sends(repo, sent):
    (repo / "committed.txt").write_bytes(b"one\r\ntwo\r\n")

    assert write_session_file(str(repo), "committed.txt", "one\r\ntwo\r\n", sent).ok is True

    assert (repo / "committed.txt").read_bytes() == b"one\r\nTWO\r\n"


def test_an_empty_line_added_after_an_old_mac_line_end_is_not_lost(repo):
    """A lone "\\r" followed by an empty line that ends in "\\n" would read as one "\\r\\n"."""
    after = _edit(repo, "committed.txt", b"a\nb\rc\nd\n", lambda t: t.replace("b\n", "b\n\n"))

    assert after.replace(b"\r\n", b"\n").replace(b"\r", b"\n") == b"a\nb\n\nc\nd\n"


def test_text_that_cannot_be_written_leaves_the_file_as_it_was(repo):
    """Half of an emoji is a valid string for the phone and no valid text for a file."""
    result = write_session_file(str(repo), "committed.txt", "original\n", "original \ud83d\n")

    assert (result.ok, result.reason) == (False, "write_failed")
    assert (repo / "committed.txt").read_text() == "original\n"


# --- the user's own git settings, and the index lock --------------------------------------------------------


def test_a_diff_is_a_plain_unified_one_whatever_the_users_settings(repo):
    (repo / "committed.txt").write_text("changed\n")
    (repo / "new.txt").write_text("new\n")
    plain = [get_diff(str(repo), name).diff for name in ("committed.txt", "new.txt")]
    _git(repo, "config", "diff.external", "echo another-tool")
    _git(repo, "config", "color.ui", "always")

    assert [get_diff(str(repo), name).diff for name in ("committed.txt", "new.txt")] == plain
    assert "-original\n+changed\n" in plain[0]


def test_a_text_that_mentions_binary_files_is_still_shown_as_text(repo):
    (repo / "committed.txt").write_text("Binary files a and b differ\n")

    diff = get_diff(str(repo), "committed.txt")

    assert diff.is_binary is False
    assert "+Binary files a and b differ" in diff.diff


def test_looking_at_a_repository_never_takes_the_index_lock(repo):
    """Git would write the index back here, as the file looks touched: that is what makes a commit running at the
    same time fail."""
    os.utime(repo / "committed.txt", (1, 1))
    index = repo / ".git" / "index"
    before = index.read_bytes()

    get_status(str(repo))
    get_diff(str(repo), "committed.txt")
    list_directory(str(repo))
    get_file_content(str(repo), "committed.txt")

    assert index.read_bytes() == before


# --- when the folder or git cannot answer -------------------------------------------------------------------


_REQUESTS = [
    ("git_status", {}, "git_status"),
    ("git_diff", {"path": "a.txt"}, "git_diff"),
    ("list_project_files", {"path": ""}, "project_files"),
    ("list_branches", {}, "branches"),
    ("switch_branch", {"name": "other"}, "branch_switched"),
    ("get_file_content", {"path": "a.txt"}, "file_content"),
    ("write_session_file", {"path": "a.txt", "previous_content": "", "new_content": "x"}, "write_session_file"),
]


async def _answers(cwd, kind, fields) -> list[tuple[str, dict]]:
    sent: list[tuple[str, dict]] = []
    adapter = SimpleNamespace(
        get_cwd=lambda session_id: str(cwd), emit_custom=lambda session_id, type_, **data: sent.append((type_, data))
    )
    ctx = SimpleNamespace(observe_adapter=None, _branch_switch_lock=asyncio.Lock(), _write_session_file_locks={})
    await SESSION_ACTIONS[kind](ctx, adapter, "s1", {"kind": kind, **fields})
    return sent


@pytest.mark.parametrize("kind, fields, answer", _REQUESTS)
async def test_a_session_whose_folder_is_gone_says_so(tmp_path, kind, fields, answer):
    [(type_, data)] = await _answers(tmp_path / "cleaned-up", kind, fields)

    assert type_ == answer
    assert data["reason"] == "folder_missing"
    assert data.get("ok") is not True
    # A phone that does not know `reason` here must not take the answer for "not a git repository".
    assert kind != "git_status" or data["is_git_repo"] is None


@pytest.mark.parametrize("kind, fields, answer", _REQUESTS)
async def test_git_taking_too_long_says_so(repo, monkeypatch, kind, fields, answer):
    def never_ends(cwd, *args, timeout=10):
        raise subprocess.TimeoutExpired("git", timeout)

    monkeypatch.setattr(git_status, "_run_git", never_ends)

    [(type_, data)] = await _answers(repo, kind, fields)

    assert (type_, data["reason"]) == (answer, "timed_out")
    assert not (repo / "a.txt").exists()


async def test_git_unable_to_tell_the_changes_is_not_no_changes(repo):
    (repo / "committed.txt").write_text("changed\n")
    (repo / ".git" / "index").write_bytes(b"damaged")

    [(type_, data)] = await _answers(repo, "git_status", {})

    assert (type_, data["ok"], data["is_git_repo"], data["reason"]) == ("git_status", False, None, "failed")
    assert "modified" not in data


@pytest.mark.parametrize("kind, fields, answer", _REQUESTS[-2:])
@pytest.mark.parametrize("path", ["committed.txt", "no-such-file.txt", None])
async def test_an_answer_about_a_file_names_the_request_it_is_for(repo, kind, fields, answer, path):
    [(type_, data)] = await _answers(repo, kind, {**fields, "path": path, "client_action_id": "a1"})
    assert (type_, data["client_action_id"], data["path"]) == (answer, "a1", path)

    # An app that sends no id gets none back.
    [(_, data)] = await _answers(repo, kind, {**fields, "path": path})
    assert "client_action_id" not in data


# --- files git sees in an unusual state ----------------------------------------------------------------------


def test_a_file_taken_out_of_git_alone_can_still_be_read_and_saved(repo):
    (repo / "committed.txt").write_text("original\n")
    _git(repo, "rm", "-q", "--cached", "committed.txt")

    assert get_file_content(str(repo), "committed.txt").content == "original\n"
    assert write_session_file(str(repo), "committed.txt", "original\n", "edited\n").ok is True


def test_a_staged_file_in_a_repository_without_commits_has_a_diff(tmp_path):
    _git(tmp_path, "init", "-q")
    (tmp_path / "first.txt").write_text("hello\n")
    _git(tmp_path, "add", "first.txt")

    diff = get_diff(str(tmp_path), "first.txt").diff

    assert diff is not None and "+hello" in diff


def test_a_switch_that_takes_too_long_leaves_the_repository_usable(repo, monkeypatch):
    """A killed git leaves its lock behind, and then every later commit fails."""
    (repo / ".gitattributes").write_text("*.big filter=slow\n")
    for text, branch in (("one", None), ("two", "other")):
        if branch:
            _git(repo, "switch", "-q", "-c", branch)
        for i in range(3):
            (repo / f"{i}.big").write_text(text)
        _git(repo, "add", "-A")
        _git(repo, "commit", "-q", "-m", text)
    _git(repo, "switch", "-q", "-")
    _git(repo, "config", "filter.slow.smudge", "sleep 1; cat")
    monkeypatch.setattr(git_status, "SWITCH_TIMEOUT_SECONDS", 0.5)

    result = switch_branch(str(repo), "other")

    assert (result.ok, result.reason) == (False, "timed_out")
    assert not (repo / ".git" / "index.lock").exists()
    _git(repo, "commit", "-q", "--allow-empty", "-m", "still works")


def test_a_git_that_does_not_leave_when_asked_is_ended(repo, monkeypatch):
    _git(repo, "config", "alias.stubborn", "!trap '' TERM; exec sleep 30")
    monkeypatch.setattr(git_status, "_STOP_SECONDS", 0.2)
    started = time.monotonic()
    with pytest.raises(subprocess.TimeoutExpired):
        git_status._run_git(str(repo), "stubborn", timeout=0.2)
    assert time.monotonic() - started < 5


def test_the_main_checkout_is_found_whatever_git_there_is(tmp_path, monkeypatch):
    """Git before 2.31 prints an option it does not know back, and any git says what went wrong in the person's language."""
    repo = tmp_path / "repo"
    (repo / "deep").mkdir(parents=True)
    git = ["git", "-C", str(repo), "-c", "user.name=x", "-c", "user.email=x@x.example"]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "commit", "-q", "--allow-empty", "-m", "a"], check=True)
    subprocess.run([*git, "worktree", "add", "-q", str(tmp_path / "tree"), "-b", "t"], check=True)
    real = git_status._run_git

    def old_git(cwd, *args, **more):
        assert not any(arg.startswith("--path-format") for arg in args)
        result = real(cwd, *args, **more)
        result.stderr = "Schwerwiegend: Kein Git-Repository" if result.returncode else ""
        return result

    monkeypatch.setattr(git_status, "_run_git", old_git)
    for cwd in (repo, repo / "deep", tmp_path / "tree"):
        assert os.path.realpath(git_status.main_checkout(str(cwd))) == os.path.realpath(repo)
    (tmp_path / "plain").mkdir()
    assert git_status.main_checkout(str(tmp_path / "plain")) == str(tmp_path / "plain")
