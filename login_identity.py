"""Which account a login and a chat belong to, read from the files Claude Code keeps itself.

Claude Code writes the account that started a chat into its transcript, and on the command line it refuses to send that
chat to another account. Run through the SDK it does not: a chat goes on with whatever account the computer is signed in
to at that moment, also in a process that is already running. So the companion compares the two itself (login_gate.py).

Only ids, the address and the organization's name are read here, never a token.
"""
from __future__ import annotations

import io
import json
import logging
import os
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional, Union

logger = logging.getLogger(__name__)

# Where the login of `claude` is described when no configuration folder is named. In a folder it is `.claude.json` too.
DEFAULT_LOGIN_FILE = os.path.expanduser("~/.claude.json")

# With one of these set Claude Code does not use the login at all, so the file says nothing about where a message goes.
# An empty one is ignored.
OTHER_LOGIN_KEYS = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "CLAUDE_CODE_OAUTH_TOKEN")
# Where the login goes, and what goes with it: a gateway that is set for the computer must not get another account's.
OTHER_SERVICE_KEYS = ("ANTHROPIC_BASE_URL", "ANTHROPIC_CUSTOM_HEADERS")
# The same for a provider other than Anthropic.
OTHER_PROVIDER_KEYS = (
    "CLAUDE_CODE_USE_BEDROCK",
    "CLAUDE_CODE_USE_VERTEX",
    "CLAUDE_CODE_USE_FOUNDRY",
    "CLAUDE_CODE_USE_MANTLE",
)


def uses_other_provider(env: Mapping[str, str]) -> bool:
    return any(env.get(key, "").strip().lower() not in ("", "0", "false") for key in OTHER_PROVIDER_KEYS)


@dataclass(frozen=True)
class Login:
    account_id: str
    organization_id: str
    # Unknown for a chat, whose transcript has only the ids.
    address: Optional[str] = None
    organization: Optional[str] = None

    def same_as(self, other: "Login") -> bool:
        """One address can belong to a company and to the person, and those are two accounts."""
        return (self.account_id, self.organization_id) == (other.account_id, other.organization_id)

    @property
    def company(self) -> Optional[str]:
        """The organization's name when it says something: the one of a private account only repeats its address."""
        if self.organization and self.address and self.address in self.organization:
            return None
        return self.organization

    @property
    def name(self) -> Optional[str]:
        """What a person knows it by, or None."""
        return f"{self.address} ({self.company})" if self.address and self.company else self.address

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @staticmethod
    def from_json(text: Optional[str]) -> Optional["Login"]:
        try:
            fields = json.loads(text or "")
        except ValueError:
            return None
        if not isinstance(fields, dict):
            return None
        return _login(
            fields.get("account_id"), fields.get("organization_id"), fields.get("address"), fields.get("organization")
        )


def _login(account_id: Any, organization_id: Any, address: Any = None, organization: Any = None) -> Optional[Login]:
    if not (isinstance(account_id, str) and account_id and isinstance(organization_id, str) and organization_id):
        return None
    return Login(
        account_id,
        organization_id,
        address if isinstance(address, str) and address else None,
        organization if isinstance(organization, str) and organization else None,
    )


# The last reading of each file, with its modification time and size. The file is a few hundred kilobytes, and it is
# looked at before every message.
_read: dict[str, tuple[tuple[int, int], Optional[Login]]] = {}


def current_login(session_env: Mapping[str, str]) -> Optional[Login]:
    """The account a session with this environment would use now. None when no login is used, or none can be read."""
    # The SDK lays the session's environment over the companion's own.
    env = {**os.environ, **session_env}
    if uses_other_provider(env) or any(env.get(key) for key in OTHER_LOGIN_KEYS):
        return None
    folder = env.get("CLAUDE_CONFIG_DIR")
    path = os.path.join(folder, ".claude.json") if folder else DEFAULT_LOGIN_FILE
    try:
        stat = os.stat(path)
        state = (stat.st_mtime_ns, stat.st_size)
        known = _read.get(path)
        if known is None or known[0] != state:
            with open(path, encoding="utf-8") as f:
                content = json.load(f)
            account = content.get("oauthAccount") if isinstance(content, dict) else None
            login = None
            if isinstance(account, dict):
                login = _login(
                    account.get("accountUuid"),
                    account.get("organizationUuid"),
                    account.get("emailAddress"),
                    account.get("organizationName"),
                )
            known = _read[path] = (state, login)
        return known[1]
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        # Not the error's text: it can quote the file.
        logger.warning("could not read which account this computer is signed in to (%s)", type(exc).__name__)
        return None


def owner_of_chat(transcript: Union[str, Path], *, first_bytes: Optional[int] = None) -> Optional[Login]:
    """The account that started this chat, without its address. None when the transcript does not say, as one from an
    older Claude Code. Reads the whole file, unless only the start is asked for: call it from a thread, and once for a
    chat."""
    owner: Optional[Login] = None
    try:
        with open(transcript, "rb") as f:
            lines = f if first_bytes is None else io.BytesIO(f.read(first_bytes))
            for line in lines:
                owner = _owner_in(line) or owner
    except OSError:
        return None
    return owner


def _owner_in(line: bytes) -> Optional[Login]:
    # Parsed only when it can be one: a transcript can hold many megabytes of messages.
    if b'"session-owner"' not in line:
        return None
    try:
        entry = json.loads(line)
    except ValueError:
        return None
    if not isinstance(entry, dict) or entry.get("type") != "session-owner":
        return None
    return _login(entry.get("accountUuid"), entry.get("organizationUuid"))


class ChatOwners:
    """`owner_of_chat` for chats that are asked about again and again while another program goes on with them. The whole
    file is read the first time, and after that only what was added to it."""

    KEPT = 200

    def __init__(self) -> None:
        # The path -> which file it was, how much of it was read, and the owner by then.
        self._read: OrderedDict[str, tuple[int, int, Optional[Login]]] = OrderedDict()

    def of(self, transcript: Union[str, Path]) -> Optional[Login]:
        """Reads the file: call it from a thread."""
        path = str(transcript)
        try:
            with open(path, "rb") as f:
                stat = os.fstat(f.fileno())
                file, done, owner = self._read.get(path, (stat.st_ino, 0, None))
                if file != stat.st_ino or stat.st_size < done:
                    done, owner = 0, None
                f.seek(done)
                for line in f:
                    if not line.endswith(b"\n"):
                        break  # still being written: read with what comes next
                    done += len(line)
                    owner = _owner_in(line) or owner
        except OSError:
            return None
        self._read[path] = (stat.st_ino, done, owner)
        while len(self._read) > self.KEPT:
            self._read.popitem(last=False)
        return owner
