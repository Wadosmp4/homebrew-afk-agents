"""Switches on and off that Claude's questions in chats started on this computer also come to the phone.

Claude Code starts the programs named under `hooks` in its settings. This puts one entry there, for the moment it asks
the person something, in the settings that hold for every project. The file is the person's and other tools write to it
too, so the entry goes in as a piece of text and everything around it stays as it was typed. Taking that piece out again
leaves the file as it was.

The entry starts a small program that lies in Claude Code's own folder. Whoever can change that program can answer
everything in the person's name, and Claude itself can change files there unasked in some set-ups: from its sandbox, or
where that folder is a link or has another name. The settings it cannot. So the entry holds the program's checksum, and
runs what it has just read only when that fits. Otherwise Claude Code asks at the computer alone.

An update brings another program, or moves the Python that runs it, so the entry is written anew at a start when it is no
longer the same.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import pwd
import re
import shlex
import stat
import subprocess
import sys
from typing import Any, Optional

from . import account_folders, hook_bridge, private_files

logger = logging.getLogger(__name__)

EVENT = "PermissionRequest"
_FOLDER = "afk-agents"
_PROGRAM_NAME = "ask_phone.py"
# What an entry named before it held a checksum: a script, in the companion's own folder and then beside the program.
_FORMER_NAME = "ask-phone"
# A question can wait for as long as someone is away. Claude Code gives a hook ten minutes when nothing is said.
_HOOK_SECONDS = 24 * 60 * 60
# Reads the program once and runs what it has read, so that nothing can take its place between the two.
_LOADER = (
    "import hashlib,os,sys;_,p,h,*a=sys.argv;b=open(p,\"rb\").read() if os.path.isfile(p) else b\"\";sys.argv=[p,*a];"
    "hashlib.sha256(b).hexdigest()==h and exec(compile(b,p,\"exec\"))"
)
# Where a Python is that a system or a package manager has put there. Not /usr/bin/python3 on a Mac: without Apple's
# developer tools that one only opens a window that offers to install them.
_SYSTEM_PYTHONS = (
    *(("/usr/bin/python3",) if sys.platform != "darwin" else ()),
    "/opt/homebrew/bin/python3",
    "/usr/local/bin/python3",
    "/opt/local/bin/python3",
    "/Library/Developer/CommandLineTools/usr/bin/python3",
    "/Applications/Xcode.app/Contents/Developer/usr/bin/python3",
)
# What hook_bridge.py can run on.
_OLDEST_PYTHON = (3, 8)

PROGRAM_CHANGED = (
    "The program that brings Claude's questions here was changed on that computer, so it is not used. "
    "Turn this off and on again."
)
ENTRY_CHANGED = (
    "The line in Claude Code's settings that brings its questions here was changed on that computer. "
    "Turn this off and on again."
)
NO_PYTHON = (
    "This needs a Python outside the home folder of that computer, such as the one from Homebrew or python.org, because "
    "Claude could change one inside it without asking."
)


class SettingsProblem(Exception):
    """Why the settings were left alone, in words for the person."""


class QuestionSwitch:
    """Whether questions come to the phone. The settings themselves say so: there is no second place that could differ.
    Blocking, all of it."""

    def __init__(self, settings_path: str, socket_path: str):
        self.settings_path, self.socket_path = settings_path, socket_path
        self.program = os.path.join(os.path.dirname(settings_path), _FOLDER, _PROGRAM_NAME)
        self.former_scripts = tuple(
            os.path.join(os.path.dirname(path), _FORMER_NAME) for path in (socket_path, self.program)
        )

    @classmethod
    def of_this_computer(cls, socket_path: str) -> "QuestionSwitch":
        """The settings of the computer's own login. Added accounts link to them (account_folders.py)."""
        return cls(os.path.join(account_folders.usual_dir("claude_code"), "settings.json"), socket_path)

    def is_on(self) -> bool:
        return bool(self._ours())

    def trouble(self) -> Optional[str]:
        """Why no question comes although this is on, in words for the person."""
        ours = self._ours()
        if not ours:
            return None
        python, there = _python_outside_home(), _checksum_of(self.program)
        if python is None:
            return NO_PYTHON
        if there is None or not any(there in _words(command) for command in ours):
            return PROGRAM_CHANGED
        return None if self._command(python, there) in ours else ENTRY_CHANGED

    def turn(self, on: bool) -> None:
        """Raises SettingsProblem, with the settings left as they were."""
        ours = self._ours()
        if on:
            command = self._put_program()
            if command not in ours and ours:
                swap(self.settings_path, ours.pop(0), command)
            elif not ours:
                turn_on(self.settings_path, command)
            ours = [other for other in ours if other != command]
        for command in ours:
            turn_off(self.settings_path, command)
        for path in self.former_scripts if on else (*self.former_scripts, self.program):
            with contextlib.suppress(FileNotFoundError):
                os.remove(path)
        if not on:
            with contextlib.suppress(OSError):
                os.rmdir(os.path.dirname(self.program))  # unless somebody keeps something of their own there

    def renew(self) -> bool:
        """At a start: an update can have brought another program or moved Python. Whether it is on. What goes wrong here
        must not keep the companion from starting."""
        if not self.is_on():
            return False
        if os.path.exists(self.program) and self.trouble() == PROGRAM_CHANGED:
            logger.warning("%s was changed since it was put there, and is put there anew", self.program)
        try:
            self.turn(True)
        except SettingsProblem as exc:
            logger.warning("Claude's questions may not come to the phone. %s", exc)
        return True

    def _ours(self) -> list[str]:
        return [
            command
            for command in commands_in(self.settings_path)
            if self.program in (words := _words(command)) or words[:1] in [[script] for script in self.former_scripts]
        ]

    def _put_program(self) -> str:
        """The program for the companion that runs now, and the command that starts it. Raises SettingsProblem."""
        python = _python_outside_home()
        if python is None:
            raise SettingsProblem(NO_PYTHON)
        with open(hook_bridge.__file__, "rb") as f:
            source = f.read()
        private_files.make_folder(os.path.dirname(self.program))
        _put(self.program, source)
        return self._command(python, hashlib.sha256(source).hexdigest())

    def _command(self, python: str, checksum: str) -> str:
        # The whole paths, because a project's own settings can set HOME and PATH for what Claude Code starts. -I and -S:
        # nothing of the project it is started in, or of the person's Python set-up, is loaded.
        return shlex.join([python, "-I", "-S", "-c", _LOADER, self.program, checksum, self.socket_path])


def _python_outside_home() -> Optional[str]:
    """The Python for the program. A chat that works in the home folder and accepts edits can change everything there
    unasked, so one that uv or pyenv has put into it could be made to answer in the person's name."""
    own = _own_python()
    if _is_outside_home(own):
        return own
    return next((path for path in _SYSTEM_PYTHONS if _is_outside_home(path) and _runs(path)), None)


def _own_python() -> str:
    """The one the companion's environment was made from: the environment itself lies wherever it was installed. By the path
    that stays the same when a package manager updates it, if there is one."""
    own = getattr(sys, "_base_executable", None) or sys.executable
    lasting = os.path.join(sys.base_prefix, "bin", os.path.basename(own))
    try:
        return lasting if os.path.samefile(lasting, own) else own
    except OSError:
        return own


def _is_outside_home(path: str) -> bool:
    """Walks the path as the system does, link by link, folders included: whoever changes one of them changes what is
    started."""
    given = (os.path.expanduser("~"), pwd.getpwuid(os.getuid()).pw_dir)
    homes = {*given, *map(os.path.realpath, given)}
    here, ahead, links = "/", os.path.abspath(path).split("/"), 0
    while ahead:
        name = ahead.pop(0)
        if name in ("", "."):
            continue
        step = os.path.dirname(here) if name == ".." else os.path.join(here, name)
        if step in homes:
            return False
        if not os.path.islink(step):
            here = step
            continue
        links += 1
        if links > 40:  # as many as a system follows
            return False
        target = os.readlink(step)
        here, ahead = "/" if os.path.isabs(target) else here, target.split("/") + ahead
    return True


def _runs(python: str) -> bool:
    if not os.access(python, os.X_OK):
        return False
    ask = [python, "-I", "-S", "-c", "import sys; print(*sys.version_info[:2])"]
    try:
        said = subprocess.run(ask, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=5).stdout
        return tuple(map(int, said.split())) >= _OLDEST_PYTHON
    except (OSError, ValueError, subprocess.SubprocessError):
        return False


def _words(command: Any) -> list[str]:
    try:
        return shlex.split(command) if isinstance(command, str) else []
    except ValueError:
        return []


def _checksum_of(path: str) -> Optional[str]:
    try:
        with open(path, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()
    except OSError:
        return None


def entry_for(command: str) -> dict[str, Any]:
    return {"hooks": [{"type": "command", "command": command, "timeout": _HOOK_SECONDS}]}


def _put(path: str, content: bytes) -> None:
    """In one step: Claude Code can start it at any moment."""
    fresh = f"{path}.new-{os.getpid()}"
    with open(fresh, "wb", opener=private_files.opener) as f:
        f.write(content)
    os.replace(fresh, path)


def commands_in(settings_path: str) -> list[str]:
    """Every command for that moment. None when the settings cannot be read."""
    try:
        settings = _parse(_read(settings_path) or "{}")
    except SettingsProblem:
        return []
    entries = [there.get("hooks") for there in settings.get("hooks", {}).get(EVENT, []) if isinstance(there, dict)]
    hooks = [hook for named in entries if isinstance(named, list) for hook in named if isinstance(hook, dict)]
    return [hook["command"] for hook in hooks if isinstance(hook.get("command"), str)]


def swap(settings_path: str, old: str, new: str) -> None:
    """One command for another, in its place. Raises SettingsProblem, with the file left as it was."""
    before = _read(settings_path) or "{}"
    wanted = _parse(before)
    for there in wanted["hooks"][EVENT]:
        for hook in there["hooks"] if isinstance(there, dict) and isinstance(there.get("hooks"), list) else ():
            if isinstance(hook, dict) and hook.get("command") == old:
                hook["command"] = new
    after = before.replace(_dump(old), _dump(new), 1)
    if not _parses_to(after, wanted):
        # Another program has written the file since, in its own way of setting it out.
        after = json.dumps(wanted, indent=_indent_of(before), ensure_ascii=False) + ("\n" if before.endswith("\n") else "")
    _write(settings_path, after, instead_of=before)


def turn_on(settings_path: str, command: str) -> None:
    """Raises SettingsProblem, with the file left as it was."""
    before = _read(settings_path)
    settings = _parse(before if before and before.strip() else "{}")
    if settings.get("disableAllHooks") is True:
        raise SettingsProblem("Claude Code's settings on that computer turn all hooks off, and this needs one.")
    entry = entry_for(command)
    if _is_ours_in(settings, entry):
        return
    if before is None or not before.strip():
        after = _NEW_FILE.format(_dump({"hooks": {EVENT: [entry]}})[1:-1])
    else:
        after = _with_entry(before, settings, entry)
    if not _parses_to(after, _merged(settings, entry)):
        raise SettingsProblem(_NOT_UNDERSTOOD)
    _write(settings_path, after, instead_of=before)


def turn_off(settings_path: str, command: str) -> None:
    """Raises SettingsProblem, with the file left as it was."""
    before = _read(settings_path)
    if before is None:
        return
    settings = _parse(before if before.strip() else "{}")
    entry = entry_for(command)
    if not _is_ours_in(settings, entry):
        return
    if before == _NEW_FILE.format(_dump({"hooks": {EVENT: [entry]}})[1:-1]):
        os.remove(os.path.realpath(settings_path))  # there was none
        return
    left = _without(settings, entry)
    for piece in _pieces(entry, before):
        after = before.replace(piece, "", 1)
        if after != before and any(_parses_to(after, rest) for rest in left):
            _write(settings_path, after, instead_of=before)
            return
    # Another program has written the file since, in its own way of setting it out.
    text = json.dumps(left[-1], indent=_indent_of(before), ensure_ascii=False)
    _write(settings_path, text + ("\n" if before.endswith("\n") else ""), instead_of=before)


# -- the text --------------------------------------------------------------------------------------------------------

_NEW_FILE = "{{\n  {}\n}}\n"
_NOT_UNDERSTOOD = "Claude Code's settings on that computer are not written as expected, so they were left alone."


def _dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)


def _pieces(entry: dict[str, Any], text: str) -> list[str]:
    """The piece of text that goes in: beside other entries for the same moment, beside other hooks, or beside other
    settings, each as the first and as a further one."""
    one, event = _dump(entry), _dump({EVENT: [entry]})[1:-1]
    hooks = _dump({"hooks": {EVENT: [entry]}})[1:-1]
    line = f",\n{_indent_of(text)}" if "\n" in text.strip() else ", "
    # The space tells `{}` from `{"PermissionRequest": []}` when it is taken out again.
    return [f"{line}{hooks}", f", {event}", f", {one}", f" {hooks}", f" {event}", one]


def _with_entry(text: str, settings: dict[str, Any], entry: dict[str, Any]) -> str:
    beside_settings, beside_hooks, beside_entries, only_setting, only_hook, only_entry = _pieces(entry, text)
    hooks = settings.get("hooks")
    if "hooks" not in settings:
        place, further, first = _end_of(text, ()), beside_settings, only_setting
        filled = bool(settings)
    elif EVENT not in hooks:
        place, further, first = _end_of(text, ("hooks",)), beside_hooks, only_hook
        filled = bool(hooks)
    else:
        place, further, first = _end_of(text, ("hooks", EVENT)), beside_entries, only_entry
        filled = bool(hooks[EVENT])
    if place is None:
        raise SettingsProblem(_NOT_UNDERSTOOD)
    if filled:
        # Right behind what is there, before the line break that closes it.
        place = len(text[:place].rstrip())
    return text[:place] + (further if filled else first) + text[place:]


_DECODER = json.JSONDecoder()
_SPACE = re.compile(r"[ \t\r\n]*")


def _end_of(text: str, path: tuple[str, ...]) -> Optional[int]:
    """Where the object or list at `path` closes: the place of its last bracket. `text` is known to be JSON."""
    start = _SPACE.match(text, 0).end()
    for key in path:
        start = _value_of(text, start, key)
        if start is None:
            return None
    return _DECODER.raw_decode(text, start)[1] - 1


def _value_of(text: str, start: int, wanted: str) -> Optional[int]:
    """Where the value of `wanted` begins in the object that begins at `start`. The last one, as for whoever reads the
    file, when it is there twice."""
    found, at = None, _SPACE.match(text, start + 1).end()
    while text[at] == '"':
        key, at = _DECODER.raw_decode(text, at)
        at = _SPACE.match(text, _SPACE.match(text, at).end() + 1).end()  # past the colon
        if key == wanted:
            found = at
        at = _SPACE.match(text, _DECODER.raw_decode(text, at)[1]).end()
        if text[at] != ",":
            break
        at = _SPACE.match(text, at + 1).end()
    return found


def _indent_of(text: str) -> str:
    found = re.search(r'\n([ \t]+)"', text)
    return found[1] if found else "  "


# -- what it says ----------------------------------------------------------------------------------------------------


def _parse(text: str) -> dict[str, Any]:
    try:
        settings = json.loads(text)
    except (ValueError, RecursionError):
        raise SettingsProblem("Claude Code's settings file on that computer has a mistake in it, so it was left alone.") from None
    hooks = settings.get("hooks", {}) if isinstance(settings, dict) else None
    if not isinstance(hooks, dict) or not isinstance(hooks.get(EVENT, []), list):
        raise SettingsProblem(_NOT_UNDERSTOOD)
    return settings


def _parses_to(text: str, wanted: dict[str, Any]) -> bool:
    try:
        return _parse(text) == wanted
    except SettingsProblem:
        return False


def _is_ours_in(settings: dict[str, Any], entry: dict[str, Any]) -> bool:
    return any(_is_ours(there, entry) for there in settings.get("hooks", {}).get(EVENT, []))


def _is_ours(there: Any, entry: dict[str, Any]) -> bool:
    """By the program it names: another tool can have added a field to it."""
    named = there.get("hooks") if isinstance(there, dict) else None
    return isinstance(named, list) and any(
        isinstance(hook, dict) and hook.get("command") == entry["hooks"][0]["command"] for hook in named
    )


def _merged(settings: dict[str, Any], entry: dict[str, Any]) -> dict[str, Any]:
    hooks = settings.get("hooks", {})
    return {**settings, "hooks": {**hooks, EVENT: [*hooks.get(EVENT, []), entry]}}


def _without(settings: dict[str, Any], entry: dict[str, Any]) -> list[dict[str, Any]]:
    """Without our entry: with the list and the block it was in, then without those that hold nothing else. They can have
    been there, empty, before it."""
    left = [there for there in settings["hooks"][EVENT] if not _is_ours(there, entry)]
    hooks = {**settings["hooks"], EVENT: left}
    results = [{**settings, "hooks": hooks}]
    if not left:
        hooks = {name: value for name, value in hooks.items() if name != EVENT}
        results.append({**settings, "hooks": hooks})
    if not hooks:
        results.append({name: value for name, value in settings.items() if name != "hooks"})
    return results


# -- the file --------------------------------------------------------------------------------------------------------


def _read(path: str) -> Optional[str]:
    private_files.keep_tests_out(path)
    try:
        with open(path, encoding="utf-8", newline="") as f:
            return f.read()
    except FileNotFoundError:
        return None
    except (OSError, UnicodeDecodeError):
        raise SettingsProblem("Claude Code's settings file on that computer cannot be read.") from None


def _write(path: str, text: str, *, instead_of: Optional[str]) -> None:
    """In one step, so that nobody meets half a file. A link, as into someone's dotfiles, stays one."""
    if _read(path) != instead_of:
        raise SettingsProblem("Claude Code's settings on that computer changed at the same moment. Try again.")
    target = os.path.realpath(path)
    fresh = f"{target}.afk-{os.getpid()}"
    try:
        os.makedirs(os.path.dirname(target), exist_ok=True)
        mode = stat.S_IMODE(os.stat(target).st_mode) if os.path.exists(target) else stat.S_IRUSR | stat.S_IWUSR
        with open(fresh, "w", encoding="utf-8", newline="") as f:
            f.write(text)
        os.chmod(fresh, mode)
        os.replace(fresh, target)
    except OSError:
        if os.path.exists(fresh):
            os.remove(fresh)
        raise SettingsProblem("Claude Code's settings file on that computer cannot be written.") from None
