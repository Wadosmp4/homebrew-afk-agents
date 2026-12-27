"""Requests that carry this computer's login. They reach the address they are made for and no other: a server can answer with
a redirect, and both urllib and websockets would follow it and hand the login to whatever address it names."""
from __future__ import annotations

import urllib.request
from typing import Any

import websockets


class _NoRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *_args: Any, **_kwargs: Any) -> None:
        """With nothing to follow, urllib raises the answer as an HTTPError."""


_opener = urllib.request.build_opener(_NoRedirects)


def open_url(request: urllib.request.Request, timeout: float) -> Any:
    return _opener.open(request, timeout=timeout)


class connect(websockets.connect):  # noqa: N801 - it is called like the function it stands in for
    def handle_redirect(self, uri: str) -> None:
        raise websockets.exceptions.SecurityError("redirected to another address")
