"""The strings that `afk-agents setup` takes: where to connect, and what to do there.

    AFK1.<relay address, base64url, no padding>                    join the account of the phone that shows it
    AFK1.<relay address, base64url, no padding>.<one-time code>    an invitation from the relay's owner
    AFK2.<relay address, base64url, no padding>                    make a new account

In AFK2 the address is without its "https://", to keep short what has to get from a phone to a computer.

The service address travels inside the string, so it is never typed, never printed in the guide and
never written into the public source. (It is not a secret from the person who receives it - their own
computer has to know it - the point is that it stays out of public places.) The relay makes AFK1 too
(relay/invite.py), and the phone app both (mobile/lib/invite.ts): they are separate copies of this
few-line format, kept in step by tests.
"""
from __future__ import annotations

import base64
from dataclasses import dataclass
from typing import Optional
from urllib.parse import urlsplit

PREFIX = "AFK1"
SETUP_PREFIX = "AFK2"


@dataclass(frozen=True)
class Invite:
    relay_url: str
    code: Optional[str] = None
    new_account: bool = False


_LOCAL_HOSTS = ("localhost", "127.0.0.1", "::1")


def is_local_host(host: Optional[str]) -> bool:
    """Whether traffic to `host` stays on this machine, the one case where it may travel unencrypted."""
    return host in _LOCAL_HOSTS


def check_ws_url(url: str) -> str:
    """The daemon's own address: wss://, or ws:// to this machine. The device token travels on this connection."""
    parts = urlsplit(url)
    if parts.scheme == "wss" and parts.hostname:
        return url
    if parts.scheme == "ws" and is_local_host(parts.hostname):
        return url
    raise ValueError(f"the service address must start with wss:// (ws:// only for this computer), got: {url!r}")


def _check_url(url: str) -> str:
    try:
        parts = urlsplit(url)
        host, _port = parts.hostname, parts.port
    except ValueError:  # its words repeat the address, whatever that holds
        raise ValueError("it does not contain a valid address") from None
    local = is_local_host(host)
    odd = not url.isprintable() or " " in url
    if parts.scheme not in ("https", "http") or not host or parts.username or parts.password or odd:
        raise ValueError("it does not contain a valid address")
    if parts.scheme == "http" and not local:
        raise ValueError("its address is not a secure (https) one")
    return url.rstrip("/")


def _encode(address: str) -> str:
    return base64.urlsafe_b64encode(address.encode()).decode().rstrip("=")


def make_invite(relay_url: str, code: Optional[str] = None) -> str:
    return f"{PREFIX}.{_encode(_check_url(relay_url))}" + (f".{code}" if code else "")


def make_setup_code(relay_url: str) -> str:
    """What the app's first screen shows. An address that is not https keeps its scheme."""
    return f"{SETUP_PREFIX}.{_encode(_check_url(relay_url).removeprefix('https://'))}"


def parse_invite(text: str) -> Invite:
    """Raises ValueError for anything that is not well formed. Its text goes after "Could not use that code: "."""
    kind, *parts = text.strip().split(".")
    new_account = kind == SETUP_PREFIX
    if kind not in (PREFIX, SETUP_PREFIX) or len(parts) not in ((1,) if new_account else (1, 2)) or not parts[0]:
        raise ValueError("it is incomplete or mistyped")
    try:
        padded = parts[0] + "=" * (-len(parts[0]) % 4)
        url = base64.urlsafe_b64decode(padded.encode()).decode()
    except Exception as exc:  # noqa: BLE001 - any decoding problem is just "malformed"
        raise ValueError("it is incomplete or mistyped") from exc
    if new_account and "://" not in url:
        url = f"https://{url}"
    code = parts[1] if len(parts) == 2 and parts[1] else None
    return Invite(relay_url=_check_url(url), code=code, new_account=new_account)


def looks_like_invite(text: str) -> bool:
    return text.strip().startswith((PREFIX + ".", SETUP_PREFIX + "."))
