"""Where the companion keeps its secrets on macOS: generic-password items in the login Keychain.

Items are read and written with `/usr/bin/security`, so the program the Keychain trusts is that Apple tool. A
Python upgrade or reinstall does not change it, and nothing asks the user for permission. The same fact means any
process running as the user can ask the tool for an item: this protects the secrets from being read out of files
and backups, not from an agent with an unrestricted shell.

Elsewhere, and for any config other than the default one, there is no store and the secrets stay in the owner-only
config database.
"""
from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from typing import Any, Callable, Optional

from .session_registry import DEFAULT_SESSION_REGISTRY_PATH

SECURITY_TOOL = "/usr/bin/security"
SERVICE = "afk-agents"
# `security` exits with this when there is no such item.
_NOT_FOUND = 44
# A read that waits on a permission dialog must not hang the daemon.
_TIMEOUT_SECONDS = 30


class SecretStoreError(Exception):
    """The Keychain refused, timed out or returned something other than what was written."""


class SecretMissing(SecretStoreError):
    """The Keychain answers, and has no login for this config: it was reset, or the home folder moved to a new Mac. The
    computer has to be paired again."""


class KeychainStore:
    def __init__(
        self,
        scope: str,
        run: Callable[..., "subprocess.CompletedProcess[Any]"] = subprocess.run,
    ) -> None:
        """`scope` keeps one config's items apart from another's. It is part of an unquoted command, so it must
        hold no spaces or quotes."""
        self.scope = scope
        self._run = run

    def _security(self, args: list[str], command: Optional[str] = None) -> "subprocess.CompletedProcess[str]":
        try:
            return self._run(
                [SECURITY_TOOL, *args], input=command, capture_output=True, text=True, timeout=_TIMEOUT_SECONDS
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise SecretStoreError(f"could not run {SECURITY_TOOL}: {type(exc).__name__}") from None

    def _account(self, name: str) -> str:
        return f"{name}.{self.scope}"

    def get(self, name: str) -> Optional[str]:
        result = self._security(["find-generic-password", "-s", SERVICE, "-a", self._account(name), "-w"])
        if result.returncode == _NOT_FOUND:
            return None
        if result.returncode != 0:
            raise SecretStoreError(f"the Keychain refused to read {name} (code {result.returncode})")
        return result.stdout.rstrip("\n")

    def set(self, name: str, value: str) -> None:
        # The command goes through standard input, so the secret never shows in a process list. Hex needs no quoting.
        command = f"add-generic-password -U -s {SERVICE} -a {self._account(name)} -X {value.encode('utf-8').hex()}\n"
        result = self._security(["-i"], command)
        if result.returncode != 0 or self.get(name) != value:
            raise SecretStoreError(f"the Keychain did not store {name}")

    def delete(self, name: str) -> None:
        result = self._security(["delete-generic-password", "-s", SERVICE, "-a", self._account(name)])
        if result.returncode not in (0, _NOT_FOUND):
            raise SecretStoreError(f"the Keychain refused to delete {name} (code {result.returncode})")


def default_store(config_path: str) -> Optional[KeychainStore]:
    """The Keychain for the real config on a Mac, otherwise None. Test stacks and second instances use other config
    paths and so never touch the user's items."""
    path = os.path.abspath(config_path)
    if sys.platform != "darwin" or path != os.path.abspath(DEFAULT_SESSION_REGISTRY_PATH):
        return None
    if not os.path.exists(SECURITY_TOOL):
        return None
    return KeychainStore(hashlib.sha256(path.encode("utf-8")).hexdigest()[:12])
