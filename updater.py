"""`afk-agents update`: take a new companion version from the command line.

Replaces the by-hand sequence (`brew update && brew upgrade ... && brew services restart ...` on a
Mac, `pip install --upgrade ... && systemctl --user restart ...` on Linux) with one command that
works out which of those applies. The steps, in order:

1. find the newest published release (GitHub's public releases API) or take `--to`;
2. stop if already there (or newer - never downgrades without `--to`);
3. look at what the running daemon is doing (the same status socket `precheck` reads) and refuse
   to restart over active sessions unless `--force`, because a restart ends a turn in progress. A
   daemon that runs but does not answer may have some too, so it needs `--force` as well;
4. upgrade through whatever installed this copy - Homebrew, or pip (a Linux venv or a plain pip
   install) - and restart the service that runs it (brew services / launchd / systemd user unit);
5. say plainly what changed, or what to do by hand when the restart could not be done for you.

Only stdlib, like the rest of the CLI (every dependency is one more entry in the Homebrew
formula). Every outside effect - network, subprocess, the status socket - goes through a small
function so the tests drive the whole flow without touching any of them.
"""
from __future__ import annotations

import importlib
import importlib.metadata
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

from . import single_instance
from .session_registry import DEFAULT_SESSION_REGISTRY_PATH

PACKAGE_NAME = "afk-agents"
BREW_FORMULA = "afk-agents"
GITHUB_REPO = "Wadosmp4/homebrew-afk-agents"
LATEST_RELEASE_URL = f"https://api.github.com/repos/{GITHUB_REPO}/releases/latest"
PIP_SOURCE = f"git+https://github.com/{GITHUB_REPO}.git"
SYSTEMD_UNIT = "afk-agents"
LAUNCHD_LABEL = "com.afkagents.companion"


class UpdateError(Exception):
    """Something the user needs to know about, printed without a traceback."""


@dataclass
class Plan:
    install: str  # "homebrew" | "pip"
    commands: list[list[str]]  # the upgrade, in order
    restart: Optional[list[str]]  # None when we do not know how this copy is kept running


def installed_version() -> str:
    try:
        return importlib.metadata.version(PACKAGE_NAME)
    except importlib.metadata.PackageNotFoundError:
        raise UpdateError("This copy is not an installed package, so it cannot update itself.") from None


def parse_version(text: str) -> tuple[int, ...]:
    """'v0.3.1' -> (0, 3, 1). Anything that is not dotted numbers is not a version we can compare."""
    match = re.fullmatch(r"v?(\d+(?:\.\d+)*)", text.strip())
    if not match:
        raise UpdateError(f"Cannot read '{text}' as a version number.")
    return tuple(int(part) for part in match.group(1).split("."))


def fetch_latest_version(timeout: float = 10.0) -> str:
    request = urllib.request.Request(
        LATEST_RELEASE_URL, headers={"Accept": "application/vnd.github+json", "User-Agent": "afk-agents"}
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            tag = json.loads(response.read().decode("utf-8"))["tag_name"]
    except (urllib.error.URLError, OSError, ValueError, KeyError, TypeError) as exc:
        raise UpdateError(
            f"Could not look up the newest version ({exc}). Check your connection, or pass --to <version>."
        ) from exc
    return str(tag).lstrip("v")


def detect_install(executable: str = sys.executable, prefix: str = sys.prefix) -> str:
    """Homebrew keeps its Python environments under a Cellar; anything else was installed with pip."""
    for path in (executable, prefix):
        if "/Cellar/" in path or "/opt/homebrew/opt/" in path:
            return "homebrew"
    return "pip"


def _have(command: str) -> bool:
    return shutil.which(command) is not None


def restart_command(install: str, platform: Optional[str] = None, uid: Optional[int] = None) -> Optional[list[str]]:
    """The command that restarts the running daemon, or None when nothing we recognise runs it."""
    platform = platform or sys.platform
    if install == "homebrew" and _have("brew"):
        return ["brew", "services", "restart", BREW_FORMULA]
    if platform.startswith("linux") and _have("systemctl"):
        return ["systemctl", "--user", "restart", SYSTEMD_UNIT]
    if platform == "darwin" and _have("launchctl"):
        return ["launchctl", "kickstart", "-k", f"gui/{os.getuid() if uid is None else uid}/{LAUNCHD_LABEL}"]
    return None


def build_plan(target: str, install: Optional[str] = None, pinned: bool = False) -> Plan:
    """`pinned` is a version the user asked for with --to; Homebrew can only install what its formula names."""
    install = install or detect_install()
    if install == "homebrew":
        if not _have("brew"):
            raise UpdateError("This copy came from Homebrew but `brew` is not on your PATH.")
        if pinned:
            raise UpdateError("Homebrew installs the version its formula names; --to only works with a pip install.")
        commands = [["brew", "update"], ["brew", "upgrade", BREW_FORMULA]]
    else:
        # Codex support is an extra that is chosen when installing, and stays chosen.
        extra = "[codex]" if importlib.util.find_spec("openai_codex") is not None else ""
        source = f"{PACKAGE_NAME}{extra} @ {PIP_SOURCE}@v{target}"
        commands = [[sys.executable, "-m", "pip", "install", "--upgrade", source]]
    return Plan(install=install, commands=commands, restart=restart_command(install))


def active_sessions(read_status: Callable[[], Optional[int]]) -> Optional[int]:
    """How many sessions the daemon says are active; None when it is not running or does not answer."""
    try:
        return read_status()
    except OSError:
        return None


def version_on_disk(install: str) -> Optional[str]:
    """The version the next start will run, or None when that cannot be told. Not `installed_version()` for Homebrew:
    it puts each version in a folder of its own, and this process still runs from the old one."""
    if install != "homebrew":
        importlib.invalidate_caches()
        try:
            return installed_version()
        except UpdateError:
            return None
    try:
        listed = subprocess.run(
            ["brew", "list", "--versions", BREW_FORMULA], capture_output=True, text=True, timeout=60
        ).stdout.split()
    except (OSError, subprocess.TimeoutExpired):
        return None
    # "afk-agents 0.9.10 0.9.11": every version still on disk.
    versions = [version.split("_")[0] for version in listed[1:] if re.fullmatch(r"\d+(\.\d+)*(_\d+)?", version)]
    return max(versions, key=parse_version, default=None)


def run_update(
    *,
    to: Optional[str],
    check_only: bool,
    force: bool,
    dry_run: bool,
    read_status: Callable[[], Optional[int]],
    run: Callable[[Sequence[str]], int] = lambda command: subprocess.call(list(command)),
    fetch_latest: Callable[[], str] = fetch_latest_version,
    current: Callable[[], str] = installed_version,
    echo: Callable[[str], None] = print,
    install: Optional[str] = None,
    is_running: Callable[[], bool] = lambda: single_instance.is_running(DEFAULT_SESSION_REGISTRY_PATH),
    on_disk: Callable[[str], Optional[str]] = version_on_disk,
) -> int:
    """Returns the process exit code: 0 when done or already current, 1 when the user has to act."""
    have = current()
    target = (to or fetch_latest()).lstrip("v")

    if to is None and parse_version(target) <= parse_version(have):
        echo(f"Already up to date (version {have}).")
        return 0
    echo(f"Installed: {have}. Available: {target}." if to is None else f"Installed: {have}. Requested: {target}.")
    if check_only:
        echo("Run `afk-agents update` to install it.")
        return 0

    plan = build_plan(target, install, pinned=to is not None)

    count = active_sessions(read_status)
    if count and not force:
        plural = "s" if count != 1 else ""
        echo(
            f"Updating restarts the companion, which would cut off {count} session{plural}: a turn in progress stops, "
            "and a Codex session cannot go on afterwards. Wait until that is done, or run again with --force."
        )
        return 1
    if count is None and not force and is_running():
        echo(
            "The companion is running but did not say whether any session is at work. Updating restarts it, which "
            "cuts a turn that is in progress. Run again with --force to update anyway."
        )
        return 1

    for command in plan.commands:
        echo("$ " + " ".join(command))
        if dry_run:
            continue
        if run(command) != 0:
            echo("The upgrade did not finish, so nothing was restarted and the running version is unchanged.")
            return 1

    # Homebrew reports success when there was nothing to upgrade, which happens in the minutes between a release and
    # the change to the formula that names it.
    got = None if dry_run else on_disk(plan.install)
    if got is not None and parse_version(got) != parse_version(target):
        echo(
            f"Version {target} could not be installed yet: this computer still has {got}, and nothing was restarted. "
            "A new release can take a few minutes to arrive, so try again shortly."
        )
        return 1

    if plan.restart is None:
        echo("Updated. Restart the companion yourself so it starts using the new version.")
        return 0
    echo("$ " + " ".join(plan.restart))
    if dry_run:
        return 0
    if run(plan.restart) != 0:
        echo("Updated, but the restart failed. Restart the companion yourself to start using the new version.")
        return 1
    echo(f"Updated to {target}. The app shows your computer Offline for a few seconds while it reconnects.")
    return 0
