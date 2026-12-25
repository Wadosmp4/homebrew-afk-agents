"""Gives a file of the user's new contents without a moment in which the old ones could be lost."""
from __future__ import annotations

import contextlib
import ctypes
import os
import shutil
import sys
import tempfile

# copyfile(3) on a Mac: access list, times and mode, extended attributes; not the data.
_MAC_ACCESS_AND_ATTRIBUTES = 0b111


class ChangedMeanwhile(Exception):
    """The file no longer holds what the caller read."""


def save(path: str, old: bytes, new: bytes, *, scratch_folder: str) -> None:
    """Replaces `old`, which `path` holds, by `new`. Raises OSError when it cannot, with the file as it was, and
    ChangedMeanwhile when someone else has written to it. `path` must not be a symlink: that would be replaced itself.

    The new contents are written to a second file in `scratch_folder`, which then takes the place of the first in one
    step, so a full disk or a crash leaves the old file or the new one, never half of one. Not every file can be replaced
    without changing more than its contents (see below); such a file is written in place."""
    with open(path, "r+b"):
        pass  # replacing would go ahead for a file this user may not write
    info = os.stat(path)
    # Another name for the same file would keep the old contents, and the new file would belong to this user.
    if info.st_nlink == 1 and info.st_uid == os.geteuid() and _replace(path, old, new, info, scratch_folder):
        return
    _write_in_place(path, old, new)


def _replace(path: str, old: bytes, new: bytes, info: os.stat_result, scratch_folder: str) -> bool:
    """False when it did not work out, as in a folder this user may not write or on another disk."""
    try:
        handle, temporary = tempfile.mkstemp(prefix=".afk-agents-", suffix=".tmp", dir=scratch_folder)
    except OSError:
        return False
    try:
        with open(handle, "wb") as file:
            file.write(new)
            file.flush()
            _copy_all_but_the_contents(path, temporary, info)
            os.fsync(file.fileno())
        _check_unchanged(path, old)
        os.replace(temporary, path)
        return True
    except OSError:
        return False
    finally:
        with contextlib.suppress(OSError):
            os.remove(temporary)


def _copy_all_but_the_contents(source: str, target: str, info: os.stat_result) -> None:
    if os.stat(target).st_gid != info.st_gid:
        os.chown(target, -1, info.st_gid)
    if sys.platform == "darwin":
        # shutil.copystat leaves out what the Finder and the system keep with a file here, such as its tags.
        copyfile = ctypes.CDLL(None, use_errno=True).copyfile
        if copyfile(os.fsencode(source), os.fsencode(target), None, _MAC_ACCESS_AND_ATTRIBUTES) != 0:
            raise OSError(ctypes.get_errno(), "copyfile")
    else:
        shutil.copystat(source, target)
    os.utime(target)  # it was changed now; git and build tools go by the time


def _check_unchanged(path: str, old: bytes) -> None:
    with open(path, "rb") as file:
        if file.read(len(old) + 1) != old:
            raise ChangedMeanwhile


def _write_in_place(path: str, old: bytes, new: bytes) -> None:
    with open(path, "r+b", buffering=0) as file:
        _check_unchanged(path, old)
        handle = file.fileno()
        try:
            # What goes beyond the old end comes first. It is the only part that needs more room, and as long as it does
            # not fit nothing of the old contents has been touched.
            _write_at(handle, new[len(old) :], len(old))
            _write_at(handle, new[: len(old)], 0)
            os.ftruncate(handle, len(new))
            os.fsync(handle)
        except OSError:
            _write_at(handle, old, 0)
            os.ftruncate(handle, len(old))
            raise


def _write_at(handle: int, data: bytes, offset: int) -> None:
    while data:
        written = os.pwrite(handle, data, offset)
        data, offset = data[written:], offset + written
