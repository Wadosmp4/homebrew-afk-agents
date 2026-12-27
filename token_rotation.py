"""Replaces this computer's relay token about weekly, so a copied one stops working. The relay decides when one is
due and keeps the current one working until the replacement is first used."""
from __future__ import annotations

import json
import urllib.request

from .invite import check_ws_url
from .login_requests import open_url

# How often a running daemon asks.
CHECK_SECONDS = 24 * 60 * 60
_TIMEOUT_SECONDS = 30


def request_next_token(relay_ws_url: str, token: str) -> str | None:
    """The replacement token, or None when none is due. Raises OSError or ValueError when it cannot be asked for,
    which includes a relay too old to have the route."""
    check_ws_url(relay_ws_url)
    base = relay_ws_url.rstrip("/").removesuffix("/ws/companion")
    # check_ws_url has allowed only wss, or ws to this machine.
    url = "http" + base.removeprefix("ws") + "/devices/rotate-token"
    request = urllib.request.Request(url, data=b"", headers={"Authorization": f"Bearer {token}"}, method="POST")
    with open_url(request, timeout=_TIMEOUT_SECONDS) as response:
        body = json.load(response)
    new = body.get("token") if isinstance(body, dict) else None
    return new if isinstance(new, str) and new else None
