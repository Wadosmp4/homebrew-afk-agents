"""Git status and diffs for the phone, browsing and editing a project's files, and switching
branches, scoped to one session's working directory. Shells out to `git` only: `status`, `diff`, `log`, `ls-files`
and `for-each-ref` to read, and `switch` for the one thing that changes git state. Nothing here commits, merges,
pulls or pushes, and `switch` is never forced (see `switch_branch`); the only other thing this module writes is a
file's own contents, in `write_session_file`.

Pure functions operating on a `cwd` path, not the event model - the daemon (companion/daemon.py) is what turns a
result into an event on the requesting session's stream.

WHICH FILES THE PHONE MAY SEE AND EDIT
A file is part of the project when git tracks it or would (`git ls-files --cached --others --exclude-standard`),
so ignored files (`.env`, `node_modules`, build output) never appear and cannot be read or written. Outside a git
repository, a folder walk skips a fixed list of noise folders. Either way the file must resolve inside the
session's own working directory (a symlink that leaves it is refused) and never inside `.git`.
"""
from __future__ import annotations

import concurrent.futures
import difflib
import os
import re
import subprocess
from dataclasses import dataclass, field
from typing import Optional

from . import file_save

# Git's porcelain v1 status codes: X = index (staged), Y = worktree
# (unstaged). '?' means untracked. See `git help status` --porcelain.
_ADDED_CODES = {"A", "?"}
_DELETED_CODES = {"D"}

# Larger files are not read or written over the phone link.
MAX_FILE_BYTES = 1_000_000
# Everything here travels as one WebSocket message through the relay, which closes the connection above 4 MB. A
# project that forgot to ignore node_modules can have tens of thousands of untracked files, so the lists of changed
# paths and the text of a diff are capped, with a flag saying so.
MAX_CHANGED_PATHS = 1000
MAX_DIFF_CHARS = 400_000
# A directory listing is capped, with `truncated` set, rather than sending an unbounded reply.
MAX_DIRECTORY_ENTRIES = 2000
# Where a project is not a git repository (git decides otherwise), these names are skipped when browsing and are
# not editable.
_NON_GIT_SKIPPED_NAMES = frozenset(
    {".git", "node_modules", "__pycache__", ".venv", "venv", ".expo", ".next", ".pytest_cache", ".idea", ".DS_Store", "dist", "build"}
)


# How long git gets to leave after its time is up.
_STOP_SECONDS = 5


class GitFailed(OSError):
    """Git could not do what it was asked, so what it printed says nothing about the repository."""


def _run_git(cwd: str, *args: str, timeout: float = 10) -> subprocess.CompletedProcess:
    """Runs git in `cwd`. Raises `subprocess.TimeoutExpired`, or `OSError` when the folder is gone.

    When its time is up git is asked to stop, not killed: a killed git leaves its `index.lock` behind, and every later
    commit in the repository fails on it until someone deletes the file.

    `status` and `diff` normally save what they learn about the files, which holds the index lock for a moment: a
    commit the agent or the user makes just then fails with "index.lock: File exists". The two settings keep these
    reads from taking it.

    Output is decoded with `errors="replace"`: a diff carries a file's own bytes, which need not be UTF-8."""
    with subprocess.Popen(
        ["git", "-c", "diff.autoRefreshIndex=false", *args],
        cwd=cwd,
        env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"},
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
    ) as git:
        try:
            stdout, stderr = git.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            git.terminate()
            try:
                git.wait(timeout=_STOP_SECONDS)
            except subprocess.TimeoutExpired:
                git.kill()
            raise
        except BaseException:
            git.kill()
            raise
    return subprocess.CompletedProcess(git.args, git.returncode, stdout, stderr)


def _is_git_repo(cwd: str) -> bool:
    result = _run_git(cwd, "rev-parse", "--is-inside-work-tree")
    return result.returncode == 0 and result.stdout.strip() == "true"


def _classify_porcelain_line(line: str) -> Optional[tuple[str, str]]:
    """Parses one `git status --porcelain` line into (kind, path). Used for a single-path status check (whose
    output has no renames to worry about); whole-tree status uses `_parse_porcelain_z`."""
    if not line:
        return None
    return _kind_for_code(line[:2]), line[3:].split(" -> ")[-1]


def _kind_for_code(code: str) -> str:
    """'added' / 'deleted' / 'modified' for a porcelain status code (two characters, or just '?')."""
    if "?" in code or "A" in code:
        return "added"
    if "D" in code:
        return "deleted"
    return "modified"


def _git_prefix(cwd: str) -> str:
    """The session folder's path inside the repository ("" at the root, "sub/dir/" below it). `git status`
    reports every path relative to the repository root, whatever the session's folder is."""
    result = _run_git(cwd, "rev-parse", "--show-prefix")
    return result.stdout.strip() if result.returncode == 0 else ""


def _parse_porcelain_z(output: str, prefix: str) -> list[tuple[str, str]]:
    """(kind, path) for each changed file in `git status --porcelain -z` output, with paths relative to the
    session's folder; changes elsewhere in the repository are left out. The NUL-separated form is used because
    the line form quotes paths with unusual characters. Callers pass `--untracked-files=all`, so a new folder is
    reported file by file rather than as one `folder/` line."""
    entries = output.split("\0")
    changes: list[tuple[str, str]] = []
    i = 0
    while i < len(entries):
        entry = entries[i]
        i += 1
        if len(entry) < 4:
            continue
        code, path = entry[:2], entry[3:]
        if code[0] in "RC" or code[1] in "RC":
            i += 1  # a rename or copy is followed by the original path
        if prefix:
            if not path.startswith(prefix):
                continue
            path = path[len(prefix):]
        if path.endswith("/"):
            continue  # a nested repository: not part of this project's files
        changes.append((_kind_for_code(code), path))
    return changes


def _is_tracked(cwd: str, path: str) -> bool:
    return _run_git(cwd, "--literal-pathspecs", "ls-files", "--error-unmatch", "--", path).returncode == 0


def _has_commits(cwd: str) -> bool:
    return _run_git(cwd, "rev-parse", "--verify", "--quiet", "HEAD").returncode == 0


def _listed_files(cwd: str) -> list[str]:
    """Every file git tracks or would track under `cwd` (ignored files are not listed), relative to `cwd`."""
    result = _run_git(cwd, "ls-files", "--cached", "--others", "--exclude-standard", "-z")
    return [path for path in result.stdout.split("\0") if path]


def _is_listed(cwd: str, relative: str) -> bool:
    """Whether git tracks or would track this one file (same rule as `_listed_files`), asked of git by path so the
    cost does not grow with the size of the project."""
    result = _run_git(
        cwd, "--literal-pathspecs", "ls-files", "--cached", "--others", "--exclude-standard", "-z", "--", relative
    )
    return relative in result.stdout.split("\0")


def _looks_binary(path: str) -> bool:
    """Git's own heuristic: a NUL byte in the first chunk."""
    try:
        with open(path, "rb") as f:
            return b"\0" in f.read(8192)
    except OSError:
        return False


def _parse_numstat_z(output: str) -> dict[str, tuple[int, int]]:
    """(additions, deletions) per path from `git diff --numstat -z`. Binary files report `-` and are left out, as
    are renames' old paths: the new path carries the counts."""
    counts: dict[str, tuple[int, int]] = {}
    entries = output.split("\0")
    i = 0
    while i < len(entries):
        entry = entries[i]
        i += 1
        parts = entry.split("\t")
        if len(parts) != 3:
            continue
        added, deleted, path = parts
        if path == "":
            # A rename: the old and new paths follow as their own entries.
            path = entries[i + 1] if i + 1 < len(entries) else ""
            i += 2
        if not path or not added.isdigit() or not deleted.isdigit():
            continue
        counts[path] = (int(added), int(deleted))
    return counts


def _count_lines(path: str) -> Optional[int]:
    """Lines in a new file, for its additions count; None for a binary or unreadable file, or one too large to
    count cheaply."""
    try:
        if os.path.getsize(path) > MAX_FILE_BYTES:
            return None
        with open(path, "rb") as f:
            data = f.read()
    except OSError:
        return None
    if b"\0" in data[:8192]:
        return None
    return data.count(b"\n") + (0 if not data or data.endswith(b"\n") else 1)


def _in_skipped_folder(relative: str) -> bool:
    return any(part in _NON_GIT_SKIPPED_NAMES for part in relative.split("/"))


@dataclass
class GitStatus:
    is_git_repo: bool
    branch: Optional[str] = None
    modified: list[str] = field(default_factory=list)
    added: list[str] = field(default_factory=list)
    deleted: list[str] = field(default_factory=list)
    last_commit: Optional[str] = None
    # More changes exist than the lists hold (see MAX_CHANGED_PATHS); `total_changes` is the real count.
    truncated: bool = False
    total_changes: int = 0
    # How many the lists were allowed to hold. An older phone ignores it.
    limit: int = 0
    # Lines added and removed per listed path, against the last commit. A path without counts is binary (or too
    # large to count); an older phone ignores the field.
    line_counts: dict[str, dict[str, int]] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "line_counts": self.line_counts,
            "is_git_repo": self.is_git_repo,
            "branch": self.branch,
            "modified": self.modified,
            "added": self.added,
            "deleted": self.deleted,
            "last_commit": self.last_commit,
            "truncated": self.truncated,
            "total_changes": self.total_changes,
            "limit": self.limit,
        }


def get_status(cwd: str, limit: Optional[int] = None) -> GitStatus:
    """Branch, changed/added/deleted files with their line counts, and the last commit message. Paths are relative
    to `cwd`. The lists hold the first `limit` changes, never more than MAX_CHANGED_PATHS, and `total_changes` says how
    many there are.

    Returns `is_git_repo=False` (with everything else empty) rather than raising when `cwd` isn't inside a git
    repository - a session started outside version control is a normal case, not an error. Raises GitFailed when git
    cannot tell what has changed (a damaged index, a filter program it does not find): an empty list would read as
    "nothing has changed"."""
    if not _is_git_repo(cwd):
        return GitStatus(is_git_repo=False)
    limit = MAX_CHANGED_PATHS if limit is None else min(limit, MAX_CHANGED_PATHS)

    # Independent reads, run concurrently: each subprocess releases the GIL while its child runs, so the call
    # takes about as long as the slowest one rather than the sum.
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        branch_future = executor.submit(_run_git, cwd, "rev-parse", "--abbrev-ref", "HEAD")
        commit_future = executor.submit(_run_git, cwd, "log", "-1", "--pretty=%s")
        porcelain_future = executor.submit(_run_git, cwd, "status", "--porcelain", "-z", "--untracked-files=all")
        prefix_future = executor.submit(_git_prefix, cwd)
        # --relative: paths relative to `cwd`, and only changes under it, the same view the lists give.
        numstat_future = executor.submit(_run_git, cwd, "diff", "--numstat", "-z", "--relative", "HEAD")
        branch_result = branch_future.result()
        commit_result = commit_future.result()
        porcelain = porcelain_future.result()
        prefix = prefix_future.result()
        numstat = numstat_future.result()
    if porcelain.returncode != 0:
        raise GitFailed(f"git status: {porcelain.stderr.strip()[:300]}")

    branch = branch_result.stdout.strip() if branch_result.returncode == 0 else None
    if branch is None:
        # A repository with no commits yet has a branch name but no HEAD commit to abbreviate.
        unborn = _run_git(cwd, "symbolic-ref", "--short", "-q", "HEAD")
        branch = unborn.stdout.strip() or None if unborn.returncode == 0 else None
    last_commit = commit_result.stdout.strip() if commit_result.returncode == 0 and commit_result.stdout.strip() else None

    modified: list[str] = []
    added: list[str] = []
    deleted: list[str] = []
    changes = _parse_porcelain_z(porcelain.stdout, prefix)
    # Changes to tracked files come first, so a flood of untracked files cannot push them out of the capped list.
    kept = 0
    for kind in ("modified", "deleted", "added"):
        for change_kind, path in changes:
            if change_kind != kind or kept >= limit:
                continue
            {"added": added, "deleted": deleted, "modified": modified}[kind].append(path)
            kept += 1

    # A repository with no commits has no HEAD to diff against; its files are all new and counted below.
    diff_counts = _parse_numstat_z(numstat.stdout) if numstat.returncode == 0 else {}
    line_counts: dict[str, dict[str, int]] = {}
    for path in [*modified, *deleted, *added]:
        if path in diff_counts:
            additions, deletions = diff_counts[path]
        elif path in added:
            # Untracked files are not in `git diff`; every line of a new file is an addition.
            lines = _count_lines(os.path.join(cwd, path))
            if lines is None:
                continue
            additions, deletions = lines, 0
        else:
            continue
        line_counts[path] = {"additions": additions, "deletions": deletions}

    return GitStatus(
        is_git_repo=True,
        branch=branch,
        modified=modified,
        added=added,
        deleted=deleted,
        last_commit=last_commit,
        truncated=len(changes) > kept,
        total_changes=len(changes),
        limit=limit,
        line_counts=line_counts,
    )


@dataclass
class GitDiff:
    is_git_repo: bool
    is_binary: bool = False
    diff: Optional[str] = None
    truncated: bool = False  # the diff was cut at MAX_DIFF_CHARS
    # Set when the path was refused; one of PathValidation's reasons.
    reason: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "is_git_repo": self.is_git_repo,
            "is_binary": self.is_binary,
            "diff": self.diff,
            "truncated": self.truncated,
            "reason": self.reason,
        }


# The user's own settings must not decide the format: a diff tool such as difftastic, or forced colours, would send the
# phone something that is not a unified diff.
_PLAIN_DIFF = ("--no-ext-diff", "--no-textconv", "--no-color")
# Git's own line for a binary file. The file's text cannot look like it: in a diff every line of it is prefixed.
_BINARY_FILE = re.compile(r"^Binary files .* differ$", re.MULTILINE)


def get_diff(cwd: str, path: str) -> GitDiff:
    """The unified diff for one changed file, including an untracked file (diffed against `/dev/null` via
    `--no-index`) and a deleted one. A file with no changes has no diff (`diff=None`). A diff carries file content,
    so the path passes the same containment and membership rules as reading the file; a refusal sets `reason`.

    A binary file is reported as changed (is_binary=True) without attempting to render a text diff - git's own
    `Binary files differ` line is the signal, not a heuristic on the path or content."""
    if not _is_git_repo(cwd):
        return GitDiff(is_git_repo=False)
    validation = _validate_session_path(cwd, path, allow_deleted=True)
    if not validation.ok:
        return GitDiff(is_git_repo=True, reason=validation.reason)
    relative = os.path.relpath(validation.resolved_path, os.path.realpath(cwd))

    # --literal-pathspecs: the phone names one file, never a glob or a `:(top)` pattern that reaches elsewhere.
    output = _run_git(cwd, "--literal-pathspecs", "diff", *_PLAIN_DIFF, "HEAD", "--", relative).stdout
    if not output.strip() and not (_is_tracked(cwd, relative) and _has_commits(cwd)):
        # Not tracked, or nothing committed yet, so a brand-new file: diff against nothing so it still gets a real
        # unified diff. A TRACKED file with an empty diff is simply unchanged and must not be shown as entirely new.
        output = _run_git(cwd, "diff", *_PLAIN_DIFF, "--no-index", "--", "/dev/null", relative).stdout

    if _BINARY_FILE.search(output) or "\x00" in output:
        return GitDiff(is_git_repo=True, is_binary=True)

    truncated = len(output) > MAX_DIFF_CHARS
    return GitDiff(is_git_repo=True, is_binary=False, diff=(output[:MAX_DIFF_CHARS] or None), truncated=truncated)


@dataclass
class PathValidation:
    ok: bool
    resolved_path: Optional[str] = None
    # One of "path_escape" / "deleted" / "not_in_project" when ok=False.
    reason: Optional[str] = None


def _status_kind_for_path(cwd: str, relative_path: str) -> Optional[str]:
    """How this one path is changed, or None when it is not. Asked of git for the path alone: listing the whole
    working tree, as `get_status` does, is slow in a large one."""
    result = _run_git(cwd, "--literal-pathspecs", "status", "--porcelain", "--", relative_path)
    for line in result.stdout.splitlines():
        classified = _classify_porcelain_line(line)
        if classified is not None:
            return classified[0]
    return None


def _validate_session_path(cwd: str, path: str, *, allow_deleted: bool = False) -> PathValidation:
    """Shared by get_file_content, write_session_file and get_diff: a path must stay inside the session's own working
    directory (containment) and be part of the project (membership) before any of them touches it.

    Containment resolves the path (a relative one is joined with `cwd` first, an absolute one is taken as is)
    and requires the result to be `cwd` or below it, so `..` and a symlink that leaves the folder are refused.

    Membership: never inside `.git`; and in a git repository a file git tracks or would track (so ignored files
    such as `.env` are out), outside one a file not under a skipped folder (node_modules and the like). A tracked
    file that is gone from disk is reported as "deleted", not as missing from the project - except with
    `allow_deleted`, which a diff uses because the removed lines are exactly what it is asked to show."""
    try:
        resolved_cwd = os.path.realpath(cwd)
        resolved_path = os.path.realpath(path if os.path.isabs(path) else os.path.join(cwd, path))
    except OSError:
        return PathValidation(ok=False, reason="path_escape")
    if not (resolved_path == resolved_cwd or resolved_path.startswith(resolved_cwd + os.sep)):
        return PathValidation(ok=False, reason="path_escape")

    relative = os.path.relpath(resolved_path, resolved_cwd).replace(os.sep, "/")
    if relative == "." or ".git" in relative.split("/"):
        return PathValidation(ok=False, reason="not_in_project")

    if _is_git_repo(cwd):
        # A file taken out of the index alone (`git rm --cached`) is "deleted" to git too, but is still there.
        if _status_kind_for_path(cwd, relative) == "deleted" and not os.path.isfile(resolved_path):
            if not allow_deleted:
                return PathValidation(ok=False, reason="deleted")
            # Gone from disk, so there is nothing left to resolve; git reporting it deleted shows it was tracked.
            if not os.path.lexists(resolved_path):
                return PathValidation(ok=True, resolved_path=resolved_path)
        if not _is_listed(cwd, relative):
            return PathValidation(ok=False, reason="not_in_project")
    elif _in_skipped_folder(relative):
        return PathValidation(ok=False, reason="not_in_project")

    if not os.path.isfile(resolved_path):
        return PathValidation(ok=False, reason="not_in_project")
    return PathValidation(ok=True, resolved_path=resolved_path)


@dataclass
class FileContentResult:
    ok: bool
    content: Optional[str] = None
    # One of "path_escape" / "deleted" / "not_in_project" / "binary" / "too_large" / "read_failed" when ok=False.
    reason: Optional[str] = None

    def to_dict(self) -> dict:
        return {"ok": self.ok, "content": self.content, "reason": self.reason}


def get_file_content(cwd: str, path: str) -> FileContentResult:
    """A file's current on-disk content, once path containment and project membership both hold, with every line end
    as "\\n", the only kind the phone's editor keeps (`write_session_file` puts the file's own back). A binary file
    (a NUL byte near the start) or one over MAX_FILE_BYTES is flagged, not read."""
    validation = _validate_session_path(cwd, path)
    if not validation.ok:
        return FileContentResult(ok=False, reason=validation.reason)
    try:
        if os.path.getsize(validation.resolved_path) > MAX_FILE_BYTES:
            return FileContentResult(ok=False, reason="too_large")
    except OSError:
        return FileContentResult(ok=False, reason="read_failed")
    if _looks_binary(validation.resolved_path):
        return FileContentResult(ok=False, reason="binary")
    try:
        with open(validation.resolved_path, "r", encoding="utf-8") as f:
            content = f.read()
    except (OSError, UnicodeDecodeError):
        # A text file with non-UTF-8 bytes but no NUL byte raises UnicodeDecodeError (a ValueError, not an
        # OSError); it must still reach the phone as a rejection with a reason, not crash the handler.
        return FileContentResult(ok=False, reason="read_failed")
    return FileContentResult(ok=True, content=content)


@dataclass
class WriteFileResult:
    ok: bool
    # One of "path_escape" / "deleted" / "not_in_project" / "binary" / "too_large" / "conflict" / "read_failed" /
    # "write_failed" when ok=False.
    reason: Optional[str] = None

    def to_dict(self) -> dict:
        return {"ok": self.ok, "reason": self.reason}


_LINE_END = re.compile(r"\r\n|\r|\n")


def _plain_line_ends(text: str) -> str:
    return _LINE_END.sub("\n", text)


def _with_line_ends_of(original: str, text: str) -> str:
    """`text`, whose lines end in "\\n", with the line ends `original` has. In a file that mixes kinds every line that
    was not edited keeps its own, and the others get the most common one."""
    ends = _LINE_END.findall(original)
    kinds = set(ends)
    if kinds <= {"\n"}:
        return text
    usual = max(("\r\n", "\n", "\r"), key=ends.count)
    if len(kinds) == 1:
        return text.replace("\n", usual)

    before, after = _plain_line_ends(original).split("\n"), text.split("\n")
    # An edit touches a few lines, so most of a file is settled by its unchanged start and end.
    start = 0
    while start < min(len(before), len(after)) and before[start] == after[start]:
        start += 1
    tail = 0
    while tail < min(len(before), len(after)) - start and before[-1 - tail] == after[-1 - tail]:
        tail += 1
    unchanged = [(i, i) for i in range(start)]
    unchanged += [(len(before) - 1 - i, len(after) - 1 - i) for i in range(tail)]
    middle = difflib.SequenceMatcher(None, before[start : len(before) - tail], after[start : len(after) - tail])
    for old, new, size in middle.get_matching_blocks():
        unchanged += [(start + old + i, start + new + i) for i in range(size)]

    new_ends = [usual] * (len(after) - 1)
    for old, new in unchanged:
        if old < len(ends) and new < len(new_ends):
            new_ends[new] = ends[old]
    for i in range(1, len(new_ends)):
        if new_ends[i - 1] == "\r" and after[i] == "" and new_ends[i] == "\n":
            new_ends[i] = "\r"  # side by side the two would read as one line end, and the empty line be gone
    return "".join(line + end for line, end in zip(after, [*new_ends, ""]))


def write_session_file(cwd: str, path: str, previous_content: str, new_content: str) -> WriteFileResult:
    """Overwrites the file with `new_content` (the whole file, not a patch), once path containment and project
    membership both hold and the file's current on-disk content still matches `previous_content`: the text the client
    fetched when editing began, not a hash. `file_save` compares once more right before it writes, which narrows (it
    cannot remove) the race with a concurrent writer.

    Line ends are the file's own business: the phone sends "\\n" whatever the file has, so they do not count as a
    difference and are put back as they were. Otherwise one edited word would change every line of the file."""
    validation = _validate_session_path(cwd, path)
    if not validation.ok:
        return WriteFileResult(ok=False, reason=validation.reason)
    if len(new_content) > MAX_FILE_BYTES:
        return WriteFileResult(ok=False, reason="too_large")
    if _looks_binary(validation.resolved_path):
        return WriteFileResult(ok=False, reason="binary")
    try:
        with open(validation.resolved_path, "rb") as f:
            on_disk = f.read()
        current_content = on_disk.decode("utf-8")
    except (OSError, UnicodeDecodeError):
        return WriteFileResult(ok=False, reason="read_failed")
    if _plain_line_ends(current_content) != _plain_line_ends(previous_content):
        return WriteFileResult(ok=False, reason="conflict")
    try:
        data = _with_line_ends_of(current_content, _plain_line_ends(new_content)).encode("utf-8")
    except UnicodeEncodeError:
        return WriteFileResult(ok=False, reason="write_failed")
    if len(data) > MAX_FILE_BYTES:
        return WriteFileResult(ok=False, reason="too_large")
    try:
        scratch_folder = _scratch_folder(cwd, validation.resolved_path)
        file_save.save(validation.resolved_path, on_disk, data, scratch_folder=scratch_folder)
    except file_save.ChangedMeanwhile:
        return WriteFileResult(ok=False, reason="conflict")
    except OSError:
        return WriteFileResult(ok=False, reason="write_failed")
    return WriteFileResult(ok=True)


def _scratch_folder(cwd: str, path: str) -> str:
    """Where a file that is about to replace `path` is written. Inside `.git` when that is on the same disk: there
    neither `git status` nor a program that watches the project sees it come and go."""
    folder = os.path.dirname(path)
    git_dir = _git_dir(cwd)
    if git_dir is not None and os.stat(git_dir).st_dev == os.stat(folder).st_dev:
        return git_dir
    return folder


@dataclass
class DirectoryEntry:
    name: str
    kind: str  # "dir" or "file"
    change: Optional[str] = None  # "M" / "A" / "D" for a changed file
    has_changes: bool = False  # for a directory: something below it has changed

    def to_dict(self) -> dict:
        return {"name": self.name, "kind": self.kind, "change": self.change, "has_changes": self.has_changes}


@dataclass
class DirectoryListing:
    ok: bool
    path: str
    is_git_repo: bool = False
    entries: list[DirectoryEntry] = field(default_factory=list)
    truncated: bool = False
    # One of "path_escape" / "not_in_project" / "not_a_directory" when ok=False.
    reason: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "path": self.path,
            "is_git_repo": self.is_git_repo,
            "entries": [entry.to_dict() for entry in self.entries],
            "truncated": self.truncated,
            "reason": self.reason,
        }


_CHANGE_LETTER = {"modified": "M", "added": "A", "deleted": "D"}


def list_directory(cwd: str, path: str = "") -> DirectoryListing:
    """The immediate contents of one folder of the project (`path` is relative to `cwd`, "" for the top), for
    browsing a project a folder at a time. Directories come first, each file carries its git change if it has
    one, and each directory says whether anything below it changed. In a git repository only files git tracks or
    would track are listed; elsewhere a folder walk skips the noise folders."""
    relative = path.strip("/")
    try:
        resolved_cwd = os.path.realpath(cwd)
        resolved_dir = os.path.realpath(os.path.join(cwd, relative))
    except OSError:
        return DirectoryListing(ok=False, path=relative, reason="path_escape")
    if not (resolved_dir == resolved_cwd or resolved_dir.startswith(resolved_cwd + os.sep)):
        return DirectoryListing(ok=False, path=relative, reason="path_escape")
    if ".git" in relative.split("/") or (relative and not _is_git_repo(cwd) and _in_skipped_folder(relative)):
        return DirectoryListing(ok=False, path=relative, reason="not_in_project")
    if not os.path.isdir(resolved_dir):
        return DirectoryListing(ok=False, path=relative, reason="not_a_directory")

    is_repo = _is_git_repo(cwd)
    if is_repo:
        entries = _entries_from_git(cwd, relative)
    else:
        entries = _entries_from_folder(resolved_dir)

    entries.sort(key=lambda e: (e.kind != "dir", e.name.casefold()))
    truncated = len(entries) > MAX_DIRECTORY_ENTRIES
    return DirectoryListing(
        ok=True, path=relative, is_git_repo=is_repo, entries=entries[:MAX_DIRECTORY_ENTRIES], truncated=truncated
    )


def _entries_from_git(cwd: str, relative: str) -> list[DirectoryEntry]:
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
        files_future = executor.submit(_listed_files, cwd)
        porcelain_future = executor.submit(_run_git, cwd, "status", "--porcelain", "-z", "--untracked-files=all")
        prefix_future = executor.submit(_git_prefix, cwd)
        files = files_future.result()
        changes = _parse_porcelain_z(porcelain_future.result().stdout, prefix_future.result())

    change_by_path = {path: _CHANGE_LETTER[kind] for kind, path in changes}
    # A file removed from the index too (`git rm`) is no longer listed but is still a visible change.
    known = set(files)
    files = files + [path for path, letter in change_by_path.items() if letter == "D" and path not in known]
    changed_dirs: set[str] = set()
    for path in change_by_path:
        parts = path.split("/")[:-1]
        for i in range(1, len(parts) + 1):
            changed_dirs.add("/".join(parts[:i]))

    base = f"{relative}/" if relative else ""
    entries: dict[str, DirectoryEntry] = {}
    for path in files:
        if not path.startswith(base):
            continue
        full = os.path.join(cwd, path)
        if os.path.isdir(full) and not os.path.islink(full):
            continue  # a nested repository or a submodule: another project, not a file of this one
        rest = path[len(base):]
        name, _, below = rest.partition("/")
        if below:
            entries.setdefault(
                name, DirectoryEntry(name=name, kind="dir", has_changes=(base + name) in changed_dirs)
            )
        else:
            entries[name] = DirectoryEntry(name=name, kind="file", change=change_by_path.get(path))
    return list(entries.values())


def _entries_from_folder(resolved_dir: str) -> list[DirectoryEntry]:
    entries: list[DirectoryEntry] = []
    try:
        with os.scandir(resolved_dir) as scan:
            for item in scan:
                if item.name in _NON_GIT_SKIPPED_NAMES:
                    continue
                if item.is_dir(follow_symlinks=False):
                    entries.append(DirectoryEntry(name=item.name, kind="dir"))
                elif item.is_file(follow_symlinks=False):
                    entries.append(DirectoryEntry(name=item.name, kind="file"))
    except OSError:
        return []
    return entries


# --- branches -----------------------------------------------------------------------------------------------

MAX_BRANCHES = 200
# A checkout of a large repository can take a while; killing it midway would leave a half-switched tree.
SWITCH_TIMEOUT_SECONDS = 120


@dataclass
class BranchList:
    ok: bool
    is_git_repo: bool = False
    current: Optional[str] = None  # None when HEAD is detached
    detached_at: Optional[str] = None  # the short commit id, when detached
    unborn: bool = False  # `current` has no commits yet, so it is not in `branches` as git sees them
    branches: list[str] = field(default_factory=list)  # local branches, most recently committed first
    truncated: bool = False
    reason: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "is_git_repo": self.is_git_repo,
            "current": self.current,
            "detached_at": self.detached_at,
            "unborn": self.unborn,
            "branches": self.branches,
            "truncated": self.truncated,
            "reason": self.reason,
        }


def list_branches(cwd: str) -> BranchList:
    """The repository's local branches, most recently committed first, and which one is checked out."""
    if not _is_git_repo(cwd):
        return BranchList(ok=True, is_git_repo=False)
    result = _run_git(
        cwd, "for-each-ref", "--sort=-committerdate", "--format=%(HEAD)%(refname)", "refs/heads"
    )
    if result.returncode != 0:
        return BranchList(ok=False, is_git_repo=True, reason="failed")
    prefix = "refs/heads/"
    current: Optional[str] = None
    names: list[str] = []
    for line in result.stdout.splitlines():
        if len(line) <= 1 or not line[1:].startswith(prefix):
            continue
        name = line[1 + len(prefix):]
        names.append(name)
        if line[0] == "*":
            current = name
    detached_at: Optional[str] = None
    unborn = False
    if current is None:
        head = _run_git(cwd, "rev-parse", "--short", "HEAD")
        if head.returncode == 0 and head.stdout.strip():
            detached_at = head.stdout.strip()
        else:
            # No commit to point at: either a repository with no commits yet (HEAD names a branch that does not
            # exist yet) or something odd. Report the branch HEAD names, if any.
            named = _run_git(cwd, "symbolic-ref", "--short", "-q", "HEAD")
            if named.returncode == 0 and named.stdout.strip():
                current = named.stdout.strip()
                unborn = True
                names = [current] + names
    return BranchList(
        ok=True,
        is_git_repo=True,
        current=current,
        detached_at=detached_at,
        unborn=unborn,
        branches=names[:MAX_BRANCHES],
        truncated=len(names) > MAX_BRANCHES,
    )


@dataclass
class SwitchResult:
    ok: bool
    branch: Optional[str] = None
    created: bool = False
    # One of "not_a_repo" / "invalid_name" / "branch_exists" / "name_conflict" / "not_a_branch" /
    # "operation_in_progress" / "would_overwrite_changes" / "checked_out_elsewhere" / "repo_busy" / "timed_out" /
    # "failed" when ok=False.
    reason: Optional[str] = None
    # Git's own explanation, shortened, for the reasons where it helps (which files would be overwritten).
    detail: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "branch": self.branch,
            "created": self.created,
            "reason": self.reason,
            "detail": self.detail,
        }


# Files git leaves behind while a merge, rebase, cherry-pick, revert or bisect is half done.
_IN_PROGRESS_MARKERS = (
    "MERGE_HEAD", "CHERRY_PICK_HEAD", "REVERT_HEAD", "BISECT_LOG", "rebase-merge", "rebase-apply",
)


def main_checkout(cwd: str) -> Optional[str]:
    """The folder of the repository `cwd` belongs to: for a worktree the one it was made from, for a subfolder the top
    one. `cwd` itself outside a repository. None when git says something this does not know, as for a submodule."""
    try:
        # Relative to `cwd`: a git older than 2.31 does not know how to answer with a full path.
        result = _run_git(cwd, "rev-parse", "--git-common-dir")
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return cwd if not _is_in_git_folder(cwd) else None
    folder, name = os.path.split(os.path.normpath(os.path.join(cwd, result.stdout.strip())))
    return folder if name == ".git" else None


def _is_in_git_folder(cwd: str) -> bool:
    """Looked up on the disk, because git says it in the person's language."""
    here = os.path.abspath(cwd)
    while not os.path.lexists(os.path.join(here, ".git")):
        parent = os.path.dirname(here)
        if parent == here:
            return False
        here = parent
    return True


def _git_dir(cwd: str) -> Optional[str]:
    result = _run_git(cwd, "rev-parse", "--git-dir")
    return os.path.join(cwd, result.stdout.strip()) if result.returncode == 0 else None


def _operation_in_progress(cwd: str) -> bool:
    git_dir = _git_dir(cwd)
    return git_dir is not None and any(os.path.exists(os.path.join(git_dir, marker)) for marker in _IN_PROGRESS_MARKERS)


def switch_branch(cwd: str, name: str, create: bool = False) -> SwitchResult:
    """Check out an existing local branch, or with `create` make a new one from the current commit and check it
    out. NEVER forced: this is plain `git switch`, so git itself refuses when local changes would be overwritten
    (or an untracked file is in the way), and uncommitted work that does not conflict simply comes along. The
    name is checked first: an existing branch must be in the real branch list, and a new name must pass git's own
    rules (which also rule out anything starting with '-'). Refused while a merge, rebase or similar is half done.
    Git runs the repository's own `post-checkout` hook, as it would for the owner on the command line."""
    if not _is_git_repo(cwd):
        return SwitchResult(ok=False, reason="not_a_repo")
    if _operation_in_progress(cwd):
        return SwitchResult(ok=False, reason="operation_in_progress")

    existing = list_branches(cwd)
    if not existing.ok:
        return SwitchResult(ok=False, reason="failed")
    if create:
        if name == "@" or _run_git(cwd, "check-ref-format", "--branch", name).returncode != 0:
            return SwitchResult(ok=False, reason="invalid_name")
        if name in existing.branches:
            return SwitchResult(ok=False, reason="branch_exists")
    else:
        if name not in existing.branches:
            return SwitchResult(ok=False, reason="not_a_branch")
        if name == existing.current:
            return SwitchResult(ok=True, branch=name)

    args = ["switch", "-c", name] if create else ["switch", name]
    message = ""
    reason = "failed"
    try:
        result = _run_git(cwd, *args, timeout=SWITCH_TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired:
        result = None
        reason = "timed_out"
    if result is not None:
        if result.returncode == 0:
            return SwitchResult(ok=True, branch=name, created=create)
        message = (result.stderr or result.stdout).strip()
        reason = _classify_switch_failure(message)

    # A failing or slow `post-checkout` hook can make git report failure (or be killed) after the checkout itself
    # already happened. The repository's real state is the truth: if the branch is now checked out, say so.
    now = list_branches(cwd)
    if now.ok and now.current == name:
        return SwitchResult(ok=True, branch=name, created=create, detail=message[:400] or None)
    return SwitchResult(ok=False, reason=reason, detail=message[:400] or None)


def _classify_switch_failure(message: str) -> str:
    if "would be overwritten" in message:
        return "would_overwrite_changes"
    if "index.lock" in message:
        return "repo_busy"
    if "already used by worktree" in message or "already checked out at" in message:
        return "checked_out_elsewhere"
    if "already exists" in message:
        return "branch_exists"
    if "cannot lock ref" in message:
        return "name_conflict"
    return "failed"

