"""The `afk-agents` command (see the repo-root pyproject.toml's [project.scripts] and the Homebrew formula).

- `run`: starts the daemon, same as `python3 -m companion.daemon`.
- `setup`: the one command for any computer, in any state. The code it is given (invite.py) says where to connect and
  what to do: make an account, have a phone that is already paired approve this computer, or claim the one-time code of
  an invitation (relay/bootstrap_companion.py). A computer that has an account shows a code for pairing a phone.
- `pair`: the approval by a phone alone. relay/pairing.py has the request, approve and claim.
- `configure`: writes the config from an address and a token obtained some other way.
- `pairing-code`: a code for another phone.
- `token set <claude|codex>`: stores a personal token, typed at this computer's own terminal and never sent anywhere.
- `rules`: lists or removes this computer's "always allow" project rules.
- `precheck`: how many sessions a restart would cut, for whoever upgrades by hand.
- `update`: takes a new version (companion/updater.py).

Only the standard library makes the HTTP calls: every dependency is one more entry in the Homebrew formula.
"""
from __future__ import annotations

import argparse
import getpass
import http.client
import json
import os
import re
import secrets
import shlex
import socket
import sqlite3
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Optional, Sequence
from urllib.parse import urlsplit

from . import e2ee, hook_bridge, single_instance, updater
from .adapters import observe_adapter
from .keyring import Keyring, store_pairing_secret
from .question_hook import QuestionSwitch, SettingsProblem
from .secret_store import SecretMissing, SecretStoreError
from .invite import Invite, check_ws_url, is_local_host, looks_like_invite, make_invite, make_setup_code, parse_invite
from .login_requests import open_url
from .config import (
    CompanionConfig,
    DEFAULT_RELAY_URL,
    DEFAULT_SESSION_REGISTRY_PATH,
    load_config,
    load_stored_row,
    save_config,
    update_config_field,
)
from .daemon import DEFAULT_STATUS_SOCKET_PATH, LOGIN_REFUSED, LOGIN_SHARED, main as run_daemon

DEFAULT_PAIR_TIMEOUT_SECONDS = 300.0  # matches the relay's own PAIRING_CODE_TTL_SECONDS
DEFAULT_PAIR_POLL_INTERVAL_SECONDS = 2.0
# The relay refuses a longer computer name, and a hostname can be longer.
MAX_LABEL_CHARS = 100


def _usable_address(relay_url: str) -> bool:
    """Checked before anything is sent: a code or token must not leave this computer unencrypted."""
    try:
        _derive_ws_url(relay_url)
    except ValueError as exc:
        print(f"Cannot use that address: {_printable(str(exc), 300)}")
        return False
    return True


def _saved_http_url(config: CompanionConfig) -> str:
    """The configured address for a request that carries the device token. A computer set up before unencrypted
    addresses were refused can still hold one."""
    try:
        check_ws_url(config.relay_url)
    except ValueError as exc:
        print(f"Cannot use the saved address: {_printable(str(exc), 300)}")
        raise SystemExit(1) from None
    return _derive_http_url(config.relay_url)


def _label(args: argparse.Namespace) -> str:
    return (args.label or socket.gethostname())[:MAX_LABEL_CHARS]


def _service_command(verb: str, platform: str = sys.platform) -> str:
    """How the background service is controlled the way INSTALL.md sets it up: systemd on Linux, else Homebrew."""
    return f"systemctl --user {verb} afk-agents" if platform.startswith("linux") else f"brew services {verb} afk-agents"


# Printed at the end of every way through setup: a paired computer whose companion is not running shows as Offline on
# the phone, with nothing there to say why. The installed service waits for setup and starts on its own once the
# config exists, so telling everyone to `afk-agents run` would start a second daemon next to it.
START_HINT = (
    "Your phone sees this computer only while the companion runs. The background service picks this up on its own; "
    f"if it isn't running, start it with `{_service_command('start')}` (or run `afk-agents run` in a terminal)."
)


def _configure(args: argparse.Namespace) -> None:
    try:
        check_ws_url(args.relay_url)
    except ValueError as exc:
        print(f"Cannot use that address: {_printable(str(exc), 300)}")
        raise SystemExit(1) from None
    replaces_login = _has_login(args.config_path)
    save_config(
        args.config_path,
        CompanionConfig(relay_url=args.relay_url, device_token=args.device_token),
    )
    print(f"Config written to {args.config_path}")
    print(_what_next(args.config_path, replaces_login))


def _has_login(config_path: str) -> bool:
    if not os.path.exists(config_path):
        return False  # reading it would create the file
    try:
        return bool(load_config(config_path).device_token)
    except (OSError, ValueError, TypeError, sqlite3.Error, SecretStoreError):
        return False


def _what_next(config_path: str, replaces_login: bool) -> str:
    """After a login was stored. A companion that is connected with the one before looks for no other until the relay
    refuses it, so it has to be told."""
    if replaces_login and single_instance.is_running(config_path):
        return (
            "The companion is running with this computer's previous login. Restart it to use the new one: "
            f"`{_service_command('restart')}` (or stop and start `afk-agents run`)."
        )
    return START_HINT


def _run(args: argparse.Namespace) -> None:
    run_daemon(config_path=args.config_path, status_socket_path=args.status_socket_path)


def _derive_ws_url(relay_http_url: str) -> str:
    """The pairing HTTP calls and the daemon's own WebSocket connection use
    the same relay, but different URL schemes - `pair` only ever asks for
    the one, ordinary https:// URL a person would actually type."""
    base = relay_http_url.rstrip("/")
    if base.startswith("https://"):
        ws_base = "wss://" + base[len("https://"):]
    elif base.startswith("http://") and is_local_host(urlsplit(base).hostname):
        ws_base = "ws://" + base[len("http://"):]
    elif base.startswith("http://"):
        raise ValueError(
            f"the service address must use https:// (http:// only for this computer), got: {relay_http_url!r}"
        )
    else:
        raise ValueError(f"--relay-url must start with http:// or https://, got: {relay_http_url!r}")
    return f"{ws_base}/ws/companion"


def _derive_http_url(relay_ws_url: str) -> str:
    """Inverse of _derive_ws_url - the companion's own saved config stores
    the WebSocket URL its daemon connects with, but pairing-code's HTTP
    call (and the address a person types into the app) needs the ordinary
    https:// form instead."""
    base = relay_ws_url.rstrip("/")
    if base.endswith("/ws/companion"):
        base = base[: -len("/ws/companion")]
    if base.startswith("wss://"):
        return "https://" + base[len("wss://"):]
    if base.startswith("ws://"):
        return "http://" + base[len("ws://"):]
    raise ValueError(f"stored relay_url must start with ws:// or wss://, got: {relay_ws_url!r}")


REQUEST_SECONDS = 15.0
# A request that got no answer, or half of one. A URLError is an OSError; a connection closed without an answer comes as
# a bare one.
_NO_ANSWER = (OSError, http.client.HTTPException, ValueError)


class _NoSense(ValueError):
    """The service answered, and not with what was asked for."""

    def __str__(self) -> str:
        return "its answer makes no sense to this version"


def _field(answer: Any, name: str) -> str:
    """A text the service has to give for the command to go on."""
    value = answer.get(name) if isinstance(answer, dict) else None
    if not isinstance(value, str) or not value:
        raise _NoSense
    return value


def _code_in(answer: Any) -> str:
    """The one-time code, which is printed and drawn as it is."""
    code = _field(answer, "code")
    if not re.fullmatch(r"[0-9A-Za-z_-]{1,64}", code):
        raise _NoSense
    return code


def _why(exc: Exception) -> str:
    # A server's own words can be in it, such as a first line that is no HTTP.
    return _printable(str(getattr(exc, "reason", None) or exc), 200) or type(exc).__name__


def _unreachable(exc: Exception) -> str:
    return f"Could not reach the service ({_why(exc)}). Check this computer's internet connection and try again."


def _http_post_json(url: str, body: dict) -> dict:
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with open_url(req, timeout=REQUEST_SECONDS) as resp:
        return json.loads(resp.read())


def _http_post_authed(url: str, token: str) -> dict:
    req = urllib.request.Request(url, data=b"", headers={"Authorization": f"Bearer {token}"}, method="POST")
    with open_url(req, timeout=REQUEST_SECONDS) as resp:
        return json.loads(resp.read())


def _http_get_authed(url: str, token: str) -> dict:
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
    with open_url(req, timeout=REQUEST_SECONDS) as resp:
        return json.loads(resp.read())


def _request_companion_pairing(relay_url: str, label: Optional[str], claim_secret: str) -> dict:
    """Kept as its own small function (rather than inlined in _pair) so
    tests can monkeypatch it directly instead of faking urllib. The secret is what this computer must show to
    collect its token, so a code seen by someone else is not enough to take it."""
    return _http_post_json(
        f"{relay_url}/pairing/companion-request", {"label": label, "claim_secret": claim_secret}
    )


def _poll_claim(relay_url: str, code: str, claim_secret: str) -> dict:
    return _http_post_json(
        f"{relay_url}/pairing/companion-claim", {"code": code, "claim_secret": claim_secret}
    )


def _describe_approver(body: dict) -> str:
    """Whose account this computer joined, in the words the app uses: the short id Settings shows, and the name of
    the phone that approved it when it has one."""
    short_id = _printable(str(body.get("account_short_id") or "unknown"), 16)
    phone = _printable(str(body.get("phone_label") or ""))
    return f"account {short_id}" + (f" (phone {phone!r})" if phone else "")


def _printable(text: str, limit: int = 100) -> str:
    """Text that came from the relay, safe to print: control characters (a terminal escape sequence among them) are
    dropped."""
    return "".join(ch for ch in text if ch.isprintable())[:limit]


# Slightly longer than the relay keeps the code that goes with it.
PAIRING_SECRET_SECONDS = 6 * 60


def _request_phone_pairing_code(relay_url: str, device_token: str) -> dict:
    """Kept as its own small function (rather than inlined in
    _pairing_code) so tests can monkeypatch it directly instead of faking
    urllib - same convention as _request_companion_pairing above."""
    return _http_post_authed(f"{relay_url}/pairing/register", device_token)


def _claim_bootstrap_code(relay_url: str, code: str) -> dict:
    """Kept as its own small function so tests can monkeypatch it directly
    instead of faking urllib - same convention as the other _request_*/
    _poll_* helpers above. Exchanges the one-time code a relay operator
    generated locally (relay/bootstrap_companion.py) for this companion's
    first device token - see relay/pairing.py's claim_bootstrap_code."""
    return _http_post_json(f"{relay_url}/pairing/bootstrap-claim", {"code": code})


def _request_new_account(relay_url: str, label: str) -> dict:
    return _http_post_json(f"{relay_url}/pairing/new-account", {"label": label})


class _Unanswered(Exception):
    """Nothing that speaks for the service is at that address."""


def _account_has_a_phone(relay_url: str, device_token: str) -> Optional[bool]:
    """None when there is no telling. Raises _Unanswered when nothing answers there."""
    try:
        devices = _http_get_authed(f"{relay_url}/devices", device_token)["devices"]
        return any(device["kind"] == "phone" for device in devices)
    except urllib.error.HTTPError as exc:
        # What a host answers for an address that a service has left: it knows no such app, or one that is switched off, or it
        # sends every visitor elsewhere.
        if exc.code == 404 or exc.code >= 500 or 300 <= exc.code < 400:
            raise _Unanswered from None
        return None
    except (KeyError, TypeError):
        return None
    except _NO_ANSWER:
        raise _Unanswered from None


_ERROR_WORDS = {
    "invalid_code": "that code is wrong or was already used.",
    "expired_code": "that code has expired.",
    "rate_limited": "too many attempts. Try again in an hour.",
    "too_many_requests": "too many requests from this network. Try again in 15 minutes.",
    "plan_limit": "the free plan has one computer. Replace the old one in the app, or get Pro there.",
    "signups_closed": "the service is not taking new accounts at the moment.",
    "signups_full": "the service has reached today's limit of new accounts. Try again tomorrow.",
    "signups_address_full": "too many were made from this network today. Try again tomorrow.",
}


def _error_detail(exc: urllib.error.HTTPError) -> str:
    """Why the service refused, as the end of a sentence."""
    if exc.code >= 500:
        return "the service has a problem right now. Try again in a minute."
    try:
        detail = json.loads(exc.read()).get("detail")
    except (*_NO_ANSWER, AttributeError, RecursionError):
        detail = None
    # What is wrong with the form of a request comes as a list, and says nothing to a person.
    if not isinstance(detail, str):
        detail = ""
    return _ERROR_WORDS.get(detail, f"the service refused it ({_printable(detail) or exc.code}).")


def _local_time(moment: Any) -> str:
    """The relay's UTC time, as the clock on this computer shows it."""
    text = str(moment or "soon")
    try:
        parsed = datetime.fromisoformat(text[:-1] + "+00:00" if text.endswith("Z") else text)
        return parsed.astimezone().strftime("%H:%M")
    except (ValueError, OverflowError, OSError):
        return _printable(text, 40)


def _request_and_await_companion_approval(
    relay_url: str, label: Optional[str], timeout: float, poll_interval: float, config_path: str
) -> Optional[bool]:
    """The `pair` flow: request a companion-request code, print it, and
    poll until an already-paired phone approves it. Shared by `pair`
    itself and by `setup`'s branch for a Mac that isn't the very first
    one (some phone is already paired and can vouch for it) - see
    relay/pairing.py's module comment for the full request/approve/claim
    design.

    Returns True (config written), False (the request or a poll hit a
    real error - already printed here), or None (timed out, nothing
    wrong, just nobody approved it in time) - callers add their own
    finishing message for True/None either way."""
    claim_secret = secrets.token_urlsafe(32)
    # This computer's key pair and the on-screen secret exist before the config does, and are saved once approved.
    keys = e2ee.generate_keypair()
    pairing_secret = secrets.token_bytes(e2ee.PAIRING_SECRET_BYTES)
    try:
        result = _request_companion_pairing(relay_url, label, claim_secret)
        code = _code_in(result)
    except urllib.error.HTTPError as exc:
        print(f"Could not request a pairing code: {_error_detail(exc)}")
        return False
    except _NO_ANSWER as exc:
        print(_unreachable(exc))
        return False

    print("To connect this computer, open the AFK Agents app and choose to pair a computer.")
    _print_pairing_screen(relay_url, code, keys.public, pairing_secret, approve=True)
    print(f"(expires at {_local_time(result.get('expires_at'))})")
    print("Waiting for approval...")

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            body = _poll_claim(relay_url, code, claim_secret)
        except urllib.error.HTTPError as exc:
            if exc.code < 500:
                print(f"Pairing failed: {_error_detail(exc)} Run the command again for a new code.")
                return False
            body = {}
        except _NO_ANSWER:
            # The network blinked, or the relay is restarting. The code is still good, so ask again.
            body = {}

        if isinstance(body, dict) and body.get("status") == "approved":
            try:
                token = _field(body, "token")
            except _NoSense as exc:
                print(f"Pairing failed: {exc}. Run the command again for a new code.")
                return False
            ws_url = _derive_ws_url(relay_url)
            paired_with = _describe_approver(body)
            print(f"Paired with {paired_with}. Settings in the app shows your account id: if it differs, this is not you.")
            # The secret first: the waiting service connects as soon as the config exists, and the phone answers it.
            os.makedirs(os.path.dirname(os.path.abspath(config_path)), mode=0o700, exist_ok=True)
            store_pairing_secret(config_path, pairing_secret, PAIRING_SECRET_SECONDS)
            save_config(
                config_path,
                CompanionConfig(
                    relay_url=ws_url, device_token=token, e2ee_private_key=e2ee.b64encode(keys.private)
                ),
            )
            print(f"Config written to {config_path}")
            return True

        time.sleep(poll_interval)

    return None


def _pair(args: argparse.Namespace) -> None:
    relay_url = args.relay_url.rstrip("/")
    if not _usable_address(relay_url):
        return

    replaces_login = _has_login(args.config_path)
    approved = _request_and_await_companion_approval(
        relay_url, _label(args), args.timeout, args.poll_interval, args.config_path
    )
    if approved is True:
        print(_what_next(args.config_path, replaces_login))
    elif approved is None:
        print("Timed out waiting for approval - run `afk-agents pair` again.")


def _print_pairing_screen(
    relay_url: str, code: str, computer_public: bytes, secret: bytes, approve: bool = False
) -> None:
    """The QR code and the same thing as text. The code alone is not enough: the secret beside it never goes
    through the relay, which is what keeps the relay from reading anything."""
    text = e2ee.pairing_text(code, computer_public, secret, relay_url, approve)
    try:
        import segno

        segno.make(text, error="l").terminal(compact=True)
    except ImportError:
        pass
    print("Scan the code above with the app, or copy this line into it:")
    print(f"  {text}")


def _print_phone_pairing_code(
    relay_url: str, device_token: str, config_path: str, show_relay: bool = False, what_next: str = START_HINT
) -> bool:
    """Shared by `pairing-code` and `setup` (once a companion has, or just
    got, its own device token) - requests and prints a phone pairing
    code. The service address is left out unless asked for (`--show-relay`): the
    app already knows it, and the person should not have to read or type it.

    False when the relay no longer accepts this computer's login, so it has
    to be paired again. True otherwise, even if there is no code to print:
    why not is printed here."""
    try:
        result = _request_phone_pairing_code(relay_url, device_token)
        code = _code_in(result)
    except urllib.error.HTTPError as exc:
        if exc.code == 401:
            print("This computer was removed from its account.")
            return False
        print(f"Could not request a pairing code: {_error_detail(exc)}")
        return True
    except _NO_ANSWER as exc:
        print(_unreachable(exc))
        return True

    keyring = Keyring(load_config(config_path), config_path)
    secret = keyring.new_pairing_secret(PAIRING_SECRET_SECONDS)
    if show_relay:
        print(f"  Relay address: {_printable(relay_url, 300)}")
    _print_pairing_screen(relay_url, code, keyring.public_key, secret)
    # Without its long code: the login is saved, so this computer needs nothing else from now on.
    print(f"(expires at {_local_time(result.get('expires_at'))}. For a new code, run `afk-agents setup` again.)")
    # The phone gets its key from the running companion, so scanning alone does not finish the pairing.
    print(what_next)
    return True


def _pairing_code(args: argparse.Namespace) -> None:
    # The SQLite store can also raise sqlite3.Error (a corrupted or locked db
    # file); catching it here, as at the other load_config call sites, turns
    # that into the "run setup first" message instead of a traceback.
    try:
        config = load_config(args.config_path)
    except (OSError, ValueError, TypeError, sqlite3.Error) as exc:
        print(f"Could not read config at {args.config_path}: {exc}")
        print("Run `afk-agents setup` first.")
        return

    relay_url = _saved_http_url(config)
    if not _print_phone_pairing_code(
        relay_url, config.device_token, args.config_path, getattr(args, "show_relay", False)
    ):
        print("Run `afk-agents setup` to add it again.")


def _questions_off(args: argparse.Namespace) -> None:
    """For someone without the phone, or about to remove the companion: it is switched on in the app alone."""
    switch = QuestionSwitch.of_this_computer(observe_adapter.DEFAULT_SOCKET_PATH)
    if not switch.is_on():
        print("Claude's questions do not come to the phone, so there was nothing to turn off.")
        return
    try:
        switch.turn(False)
    except SettingsProblem as exc:
        print(exc)
        sys.exit(1)
    print(f"Claude's questions stay on this computer now. The line in {switch.settings_path} is gone.")


def _token_set(args: argparse.Namespace) -> None:
    """Sets `personal_oauth_token`/`codex_personal_api_key` locally, with
    masked input and no network transit. The stdin-isatty check comes before
    `getpass.getpass()`, because getpass's own fallback silently accepts a
    piped value instead of refusing, which could land a token in shell
    history or script output."""
    if not sys.stdin.isatty():
        print("`token set` requires an interactive terminal - refusing to read a piped or redirected value.")
        sys.exit(1)

    label = "Claude" if args.agent == "claude" else "Codex"
    token = getpass.getpass(f"Enter your personal {label} token (input hidden): ").strip()
    if not token:
        print("Nothing was entered, so nothing was changed.")
        sys.exit(1)

    try:
        load_config(args.config_path)
    except (OSError, ValueError, TypeError, sqlite3.Error):
        print(f"No existing config at {args.config_path} - run `afk-agents setup` first.")
        sys.exit(1)

    # A single-column UPDATE, not load-mutate-save of the whole config: a
    # whole-config save racing a concurrent daemon save_config would revert
    # whichever fields the other one changed.
    field = "personal_oauth_token" if args.agent == "claude" else "codex_personal_api_key"
    update_config_field(args.config_path, **{field: token})
    print(f"{label} personal token saved locally.")
    print(f"A running companion picks this up after a restart: `{_service_command('restart')}`.")


def _rules_list(args: argparse.Namespace) -> None:
    from . import permission_rules

    rules = permission_rules.list_rules(args.config_path)
    if not rules:
        print("No rules. Choose \"Always allow in this project\" on a request in the app to add one.")
        return
    for index, rule in enumerate(rules, start=1):
        what = rule.command if rule.command else f"any {rule.tool}"
        where = "".join(f"\n   in {folder}" for folder in rule.folders if folder != rule.project)
        print(f"{index}. {rule.project}\n   {rule.tool}: {what}{where}")


def _rules_remove(args: argparse.Namespace) -> None:
    """Removes a rule by its number in `rules list`, so a long command never has to be retyped exactly."""
    from . import permission_rules

    rules = permission_rules.list_rules(args.config_path)
    if not 1 <= args.number <= len(rules):
        print(f"No rule number {args.number}. Run `afk-agents rules list` to see the numbers.")
        sys.exit(1)
    rule = rules[args.number - 1]
    permission_rules.remove_rule(rule.project, rule.tool, rule.command, args.config_path)
    print(f"Removed: {rule.tool} {rule.command or '(any)'} in {rule.project}")


def _precheck(args: argparse.Namespace) -> None:
    """For whoever is about to run `brew upgrade` by hand: Homebrew has no hook that could ask this. Only informs, so it
    never exits with an error. A daemon that answers but could not count says so in `error`, which must not read like
    one that cannot be reached."""
    try:
        response = hook_bridge.read_unix_socket_response(args.status_socket_path, timeout=5.0)
    except OSError:
        print("Companion daemon is unreachable - could not check active sessions.")
        return

    try:
        body = json.loads(response.decode("utf-8"))
        count = body["active_sessions"]
        error = body.get("error") if isinstance(body, dict) else None
    except (json.JSONDecodeError, UnicodeDecodeError, KeyError, TypeError):
        count = None
        error = None

    if count is None:
        if error:
            print(f"Companion daemon is running but failed to count active sessions: {error}")
        else:
            print("Companion daemon is unreachable - could not check active sessions.")
        return

    plural = "s" if count != 1 else ""
    print(f"Restarting the companion now would cut off {count} session{plural}.")
    print("This is informational only - `brew upgrade` will proceed regardless of this count.")


# The relay answers every heartbeat, one every five seconds. Quiet for longer, the connection may be dead without anyone
# having been told, and the companion is about to find out.
_ANSWERS_WITHIN_SECONDS = 12.0

_WHY_NOT_CONNECTED = {
    "login_refused": LOGIN_REFUSED,
    "login_shared": LOGIN_SHARED,
    "version_blocked": "This companion is too old to connect. Run `afk-agents update`.",
}


def _status(args: argparse.Namespace) -> None:
    """Whether a phone can reach this computer. Exits with 1 when it cannot, for scripts."""
    try:
        link = json.loads(hook_bridge.read_unix_socket_response(args.status_socket_path, timeout=5.0)).get("link") or {}
    except (OSError, ValueError, AttributeError):
        print(f"The companion is not running. Start it with `{_service_command('start')}`.")
        raise SystemExit(1) from None
    now = time.time()
    since, heard = link.get("since"), link.get("heard")
    if not isinstance(since, (int, float)):
        print("The companion is running, but an older version. Restart it to use this command.")
        raise SystemExit(1)
    if link.get("state") == "connected" and isinstance(heard, (int, float)) and now - heard <= _ANSWERS_WITHIN_SECONDS:
        print(f"Connected since {_clock_time(since)}. Your phone can reach this computer.")
        if (why := QuestionSwitch.of_this_computer(observe_adapter.DEFAULT_SOCKET_PATH).trouble()) is not None:
            print(f'About "Answer from this phone", in the app under Settings, Sessions: {why}')
        return
    if link.get("state") == "connected":
        print("Connected, but the relay has not answered for a while. Checking the connection.")
    elif (why := _WHY_NOT_CONNECTED.get(link.get("state"))) is not None:
        print(why)
    else:
        print(
            f"Not connected since {_clock_time(since)}, trying again every few seconds. Your phone shows this computer as "
            "offline. Sessions go on, and what they say is sent once the connection is back."
        )
    raise SystemExit(1)


def _clock_time(moment: float) -> str:
    then = datetime.fromtimestamp(moment)
    return then.strftime("%H:%M" if then.date() == datetime.now().date() else "%d %b, %H:%M")


def _active_sessions_from_daemon(status_socket_path: str) -> Optional[int]:
    """The running daemon's own count of active sessions (same socket `precheck` reads), or None
    when it is not running or does not give a usable answer."""
    try:
        body = json.loads(hook_bridge.read_unix_socket_response(status_socket_path, timeout=5.0).decode("utf-8"))
        count = body["active_sessions"]
    except (OSError, json.JSONDecodeError, UnicodeDecodeError, KeyError, TypeError):
        return None
    return count if isinstance(count, int) else None


def _update(args: argparse.Namespace) -> None:
    try:
        code = updater.run_update(
            to=args.to,
            check_only=args.check,
            force=args.force,
            dry_run=args.dry_run,
            read_status=lambda: _active_sessions_from_daemon(args.status_socket_path),
        )
    except updater.UpdateError as exc:
        print(str(exc), file=sys.stderr)
        code = 1
    if code:
        sys.exit(code)


@dataclass(frozen=True)
class _Before:
    """What this computer still knows of the account it was in, when it needs a new login."""

    relay_url: Optional[str] = None
    was_connected: bool = False
    # Also True when that cannot be known: then the person is asked.
    may_have_a_phone: bool = False
    # A running companion may still be connected with the login that is about to be replaced.
    login_in_use: bool = False


WHERE_TO_FIND_THE_COMMAND = (
    "Open the AFK Agents app on your phone: its first screen shows the command to run here. If the phone is already "
    "paired, the command is in the app under Settings > Pair a new computer."
)


def _setup(args: argparse.Namespace) -> None:
    """The one command for any computer, in any state. See this module's docstring."""
    given: Optional[Invite] = None
    if text := args.code or args.invite:
        try:
            given = parse_invite(text)
        except ValueError as exc:
            print(f"Could not use that code: {_printable(str(exc))}. Copy it again, from AFK to the end.")
            return

    if args.switch and given is None:
        print("--switch needs the code that says where to: afk-agents setup --switch <code>")
        return

    before = _use_stored_login(args, given)
    if before is None:
        return
    step = given or _step_without_a_code(args, before)
    while step is not None and _usable_address(step.relay_url):
        step = _make_account(args, step.relay_url, before) if step.new_account else _join(args, step, before)


def _host(url: str) -> str:
    """The part of an address that says whose it is, for a person to judge. In plain letters: a name can be written with
    foreign ones that look the same."""
    parts = urlsplit(url)
    try:
        name = (parts.hostname or "").encode("idna").decode()
    except UnicodeError:
        name = (parts.hostname or "").encode("ascii", "backslashreplace").decode()
    usual = {"https": 443, "http": 80}.get(parts.scheme)
    return _printable(name if parts.port in (None, usual) else f"{name}:{parts.port}", 300)


def _may_hand_over(dead: str, given: Invite) -> bool:
    """Whether to show this computer's login to the address in the code. Whoever has the login can act as this computer:
    replace the owner's phone, or delete the account. The code can come from anywhere, so a person decides, and where there
    is none the answer is no."""
    print(f"Your service ({_host(dead)}) does not answer. This code names {_host(given.relay_url)}.")
    if sys.stdin is not None and sys.stdin.isatty():
        question = f"Hand this computer over to {_host(given.relay_url)}? Only if the code is from your own app. [y/N]: "
        try:
            if input(question).strip().lower() in ("y", "yes"):
                return True
        except EOFError:
            print()
    print("Nothing was changed. Check this computer's internet connection and try again later.")
    return False


def _say_it_stays(saved: str, given: Invite) -> None:
    code = make_setup_code(given.relay_url) if given.new_account else make_invite(given.relay_url, given.code)
    here, there = _host(saved), _host(given.relay_url)
    print(f"This computer stays with {here}, which is where a code shown above belongs. The one you gave names {there}.")
    print(f"To leave the account at {here} and connect to {there} instead, run:")
    print(f"  afk-agents setup --switch {shlex.quote(_printable(code, 600))}")


def _use_stored_login(args: argparse.Namespace, given: Optional[Invite]) -> Optional[_Before]:
    """Shows a code for a phone when this computer has a login that works. None when that is all there is to do, or
    all that can be done."""
    path = args.config_path
    try:
        config = load_config(path)
    except FileNotFoundError:
        return _Before()
    except SecretMissing:
        print("This computer's login is no longer in the Keychain, so it has to be connected again.")
        row = load_stored_row(path)
        try:
            relay_url = _derive_http_url(check_ws_url(row.relay_url))
        except ValueError:
            relay_url = None
        return _Before(relay_url, was_connected=True, may_have_a_phone=bool(row.e2ee_phones), login_in_use=True)
    except (ValueError, TypeError):
        print("This computer's saved login is damaged, so it has to be connected again.")
        return _Before(was_connected=True, may_have_a_phone=True, login_in_use=True)
    except (OSError, sqlite3.Error) as exc:
        # The login may be fine and the file only busy, so it is not replaced.
        print(f"Could not read {path}: {exc}")
        print("Nothing was changed. Try again. If it stays like this, rename that file and set this computer up anew.")
        return None

    if args.switch:
        # Its login is shown to nobody: the person has said that this computer is to leave.
        return _Before(was_connected=True, may_have_a_phone=True, login_in_use=True)
    relay_url = _saved_http_url(config)
    names_another = given is not None and _host(given.relay_url) != _host(relay_url)
    # Someone who runs the app's first command again wants a new code for the account it made, not another account.
    same_again = given is not None and given.new_account and given.relay_url == relay_url
    if given is not None and not same_again:
        try:
            # An account without a phone gives way to what the code says: this is a second computer that was set up like
            # a first one, and nobody loses anything with such an account.
            if _account_has_a_phone(relay_url, config.device_token) is False:
                return _Before(relay_url, was_connected=True, login_in_use=True)
        except _Unanswered:
            if names_another:
                return _leave_a_dead_address(args, given, config.device_token, relay_url)
    if _print_phone_pairing_code(relay_url, config.device_token, path, args.show_relay):
        if names_another:
            _say_it_stays(relay_url, given)
        return None
    return _Before(relay_url, was_connected=True, may_have_a_phone=bool(config.e2ee_phones))


def _leave_a_dead_address(args: argparse.Namespace, given: Invite, token: str, dead: str) -> Optional[_Before]:
    """The saved address does not answer, and the code names another one. If the login works there, it is the same
    service, which moved while this computer was off, and the address is all that changes. As long as its own
    address answers there is no need to show the login to another."""
    if not _may_hand_over(dead, given):
        return None
    try:
        has_a_phone = _account_has_a_phone(given.relay_url, token)
    except _Unanswered:
        print("Could not reach the service. Check this computer's internet connection and try again.")
        return None
    if has_a_phone is None:
        print("The address this computer used so far does not answer, so it goes by the code.")
        return _Before(dead, was_connected=True, may_have_a_phone=True, login_in_use=True)

    update_config_field(args.config_path, relay_url=_derive_ws_url(given.relay_url))
    print("The service has a new address, and this computer uses it now.")
    what_next = START_HINT
    if single_instance.is_running(args.config_path):
        what_next = (
            f"Restart the companion to connect: `{_service_command('restart')}` (or stop and start `afk-agents run`)."
        )
    if has_a_phone:
        print(f"Nothing has to be paired again. {what_next}")
        return None
    if given.new_account and _print_phone_pairing_code(
        given.relay_url, token, args.config_path, args.show_relay, what_next
    ):
        return None
    return _Before(given.relay_url, was_connected=True, login_in_use=True)


def _step_without_a_code(args: argparse.Namespace, before: _Before) -> Optional[Invite]:
    """An address alone is enough to make an account: with a relay of one's own, or when the account of before is gone.
    A computer that knew a phone may still have its account, and then the phone lets it in again."""
    relay_url = args.relay_url or before.relay_url
    if not relay_url:
        print(WHERE_TO_FIND_THE_COMMAND)
        return None
    joins = before.may_have_a_phone and _phone_is_still_paired()
    return Invite(relay_url.rstrip("/"), new_account=not joins)


def _phone_is_still_paired() -> bool:
    try:
        answer = input("Is your phone still paired with this account? [Y/n]: ")
    except EOFError:
        print()
        return True
    return not answer.strip().lower().startswith("n")


def _make_account(args: argparse.Namespace, relay_url: str, before: _Before) -> Optional[Invite]:
    """Makes an account and shows the code for its first phone. When the service refuses, returns the invitation the
    person has instead, if any. That is the only time someone new is asked for one."""
    if before.was_connected and not before.may_have_a_phone:
        print("Its account had no phone, so this makes a new one. (Accounts without a phone are deleted after 7 days.)")
    try:
        token = _field(_request_new_account(relay_url, _label(args)), "token")
    except urllib.error.HTTPError as exc:
        # A relay that does not know this request answers 404.
        why = "this service takes new people by invitation only." if exc.code == 404 else _error_detail(exc)
        print(f"Could not make an account: {why}")
        return _ask_for_an_invitation(relay_url) if exc.code < 500 else None
    except _NO_ANSWER as exc:
        print(_unreachable(exc))
        return None
    _store_first_login(args, relay_url, token, before)
    return None


def _ask_for_an_invitation(relay_url: str) -> Optional[Invite]:
    try:
        pasted = input("Paste an invitation code if you have one, or press Return to stop: ").strip()
    except EOFError:  # no terminal to answer from
        print()
        pasted = ""
    if not pasted:
        print("With an invitation code, run `afk-agents setup --invite <code>`.")
        return None
    if not looks_like_invite(pasted):
        # The one-time code alone, as a relay that was not told its own address gives it out.
        return Invite(relay_url, code=pasted)
    try:
        return parse_invite(pasted)
    except ValueError as exc:
        print(f"Could not use that code: {_printable(str(exc))}. Copy it again, from AFK to the end.")
        return None


def _join(args: argparse.Namespace, invite: Invite, before: _Before) -> None:
    """Connects this computer to the account the invitation stands for."""
    if invite.code is None:
        # No one-time code: an already-paired phone vouches for this computer, same as `pair`.
        approved = _request_and_await_companion_approval(
            invite.relay_url, _label(args), DEFAULT_PAIR_TIMEOUT_SECONDS, DEFAULT_PAIR_POLL_INTERVAL_SECONDS,
            args.config_path,
        )
        if approved is True:
            print(_what_next(args.config_path, before.login_in_use))
        elif approved is None:
            print("Timed out waiting for approval. Run the same command again for a new code.")
        return

    try:
        token = _field(_claim_bootstrap_code(invite.relay_url, invite.code), "token")
    except urllib.error.HTTPError as exc:
        print(f"Could not use that invitation: {_error_detail(exc)}")
        if exc.code < 500:
            print("An invitation works once and for a few minutes. Ask whoever sent it for a new one.")
        return
    except _NO_ANSWER as exc:
        print(_unreachable(exc))
        return
    _store_first_login(args, invite.relay_url, token, before)


def _store_first_login(args: argparse.Namespace, relay_url: str, token: str, before: _Before) -> None:
    """For the first computer of an account: its login is saved, and the code for the first phone is shown."""
    # With its key pair from the start: the waiting service connects as soon as the config exists.
    save_config(
        args.config_path,
        CompanionConfig(
            relay_url=_derive_ws_url(relay_url), device_token=token,
            e2ee_private_key=e2ee.b64encode(e2ee.generate_keypair().private),
        ),
    )
    print(f"This computer is now connected. Config written to {args.config_path}")
    _print_phone_pairing_code(
        relay_url, token, args.config_path, args.show_relay, _what_next(args.config_path, before.login_in_use)
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="afk-agents")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="Start the companion daemon")
    run_parser.add_argument(
        "--config-path",
        default=DEFAULT_SESSION_REGISTRY_PATH,
        help=f"Path to the companion config file (default: {DEFAULT_SESSION_REGISTRY_PATH})",
    )
    run_parser.add_argument(
        "--status-socket-path",
        default=None,
        help=(
            "Path to this daemon's status socket, answered by `precheck` (default: "
            f"{DEFAULT_STATUS_SOCKET_PATH}). Only needed to run a second daemon "
            "instance alongside one already using the default path."
        ),
    )
    run_parser.set_defaults(func=_run)

    setup_parser = subparsers.add_parser(
        "setup",
        help="Connect this computer and show the code for your phone. Run it again at any time for a new code",
    )
    given = setup_parser.add_mutually_exclusive_group()
    given.add_argument(
        "code",
        nargs="?",
        help="The code the app shows, starting with AFK. It says where the service is. "
        "Not needed once this computer is connected",
    )
    given.add_argument(
        "--invite", metavar="CODE", help="The same, for an invitation or for the app's command that adds a computer"
    )
    setup_parser.add_argument(
        "--switch",
        action="store_true",
        help="Do what the code says although this computer is connected already: it leaves its account and joins, or makes, "
        "the one at the address in the code",
    )
    setup_parser.add_argument(
        "--relay-url",
        default=DEFAULT_RELAY_URL,
        help="The https:// address of a service of your own, instead of a code from the app (default: AFK_RELAY_URL "
        "env var, then the address this computer used before)",
    )
    setup_parser.add_argument(
        "--show-relay",
        action="store_true",
        help="Also print the service address (only needed for an app build that asks for it)",
    )
    setup_parser.add_argument(
        "--label", default=None, help="The name the app shows for this computer (default: hostname)"
    )
    setup_parser.add_argument(
        "--config-path",
        default=DEFAULT_SESSION_REGISTRY_PATH,
        help=f"Path to the companion config file (default: {DEFAULT_SESSION_REGISTRY_PATH})",
    )
    setup_parser.set_defaults(func=_setup)

    pair_parser = subparsers.add_parser(
        "pair", help="Connect this computer to an account - approve the printed code from the mobile app"
    )
    pair_parser.add_argument(
        "--relay-url",
        default=DEFAULT_RELAY_URL,
        required=DEFAULT_RELAY_URL is None,
        help="The relay's https:// URL, e.g. https://relay.example.com (default: AFK_RELAY_URL env var)",
    )
    pair_parser.add_argument("--label", default=None, help="Human-readable label for this Mac (default: hostname)")
    pair_parser.add_argument(
        "--timeout", type=float, default=DEFAULT_PAIR_TIMEOUT_SECONDS, help="Seconds to wait for approval before giving up"
    )
    pair_parser.add_argument(
        "--poll-interval", type=float, default=DEFAULT_PAIR_POLL_INTERVAL_SECONDS, help="Seconds between approval checks"
    )
    pair_parser.add_argument(
        "--config-path",
        default=DEFAULT_SESSION_REGISTRY_PATH,
        help=f"Where to write the resulting config (default: {DEFAULT_SESSION_REGISTRY_PATH})",
    )
    pair_parser.set_defaults(func=_pair)

    configure_parser = subparsers.add_parser(
        "configure", help="Write this machine's companion config from a relay URL and device token"
    )
    configure_parser.add_argument(
        "--relay-url", required=True, help="The relay's WebSocket URL, e.g. wss://your-relay.example.com/ws/companion"
    )
    configure_parser.add_argument(
        "--device-token",
        required=True,
        help="This companion's device token, already obtained some other way (scripting, etc) - `setup` is the normal path",
    )
    configure_parser.add_argument(
        "--config-path",
        default=DEFAULT_SESSION_REGISTRY_PATH,
        help=f"Where to write the resulting config (default: {DEFAULT_SESSION_REGISTRY_PATH})",
    )
    configure_parser.set_defaults(func=_configure)

    pairing_code_parser = subparsers.add_parser(
        "pairing-code",
        help="Show a QR code for pairing a phone with the AFK Agents app",
    )
    pairing_code_parser.add_argument(
        "--config-path",
        default=DEFAULT_SESSION_REGISTRY_PATH,
        help=f"Path to the companion config file (default: {DEFAULT_SESSION_REGISTRY_PATH})",
    )
    pairing_code_parser.add_argument(
        "--show-relay",
        action="store_true",
        help="Also print the service address (only needed for an app build that asks for it)",
    )
    pairing_code_parser.set_defaults(func=_pairing_code)

    token_parser = subparsers.add_parser("token", help="Manage this Mac's personal Claude/Codex tokens")
    token_subparsers = token_parser.add_subparsers(dest="token_command", required=True)
    token_set_parser = token_subparsers.add_parser(
        "set", help="Interactively set a personal token for an agent, stored locally with zero network transit"
    )
    token_set_parser.add_argument("agent", choices=["claude", "codex"], help="Which agent's personal token to set")
    token_set_parser.add_argument(
        "--config-path",
        default=DEFAULT_SESSION_REGISTRY_PATH,
        help=f"Path to the companion config file (default: {DEFAULT_SESSION_REGISTRY_PATH})",
    )
    token_set_parser.set_defaults(func=_token_set)

    questions_parser = subparsers.add_parser(
        "questions", help="Stop bringing the questions of Claude Code in a terminal or an editor to the phone"
    )
    questions_parser.add_argument("state", choices=["off"], help="It is turned on in the app, under Settings, Sessions")
    questions_parser.set_defaults(func=_questions_off)

    rules_parser = subparsers.add_parser("rules", help="List or remove this Mac's \"always allow\" project rules")
    rules_subparsers = rules_parser.add_subparsers(dest="rules_command", required=True)
    rules_list_parser = rules_subparsers.add_parser("list", help="Show every rule, numbered")
    rules_list_parser.set_defaults(func=_rules_list)
    rules_remove_parser = rules_subparsers.add_parser("remove", help="Remove a rule by its number from `rules list`")
    rules_remove_parser.add_argument("number", type=int, help="The rule's number in `rules list`")
    rules_remove_parser.set_defaults(func=_rules_remove)
    for sub in (rules_list_parser, rules_remove_parser):
        sub.add_argument(
            "--config-path",
            default=DEFAULT_SESSION_REGISTRY_PATH,
            help=f"Path to the companion config file (default: {DEFAULT_SESSION_REGISTRY_PATH})",
        )

    precheck_parser = subparsers.add_parser(
        "precheck",
        help="Report how many sessions a restart of the companion would cut off - run this before `brew upgrade` (never blocks it)",
    )
    precheck_parser.add_argument(
        "--status-socket-path",
        default=DEFAULT_STATUS_SOCKET_PATH,
        help=f"Path to the running daemon's status socket (default: {DEFAULT_STATUS_SOCKET_PATH})",
    )
    precheck_parser.set_defaults(func=_precheck)

    status_parser = subparsers.add_parser("status", help="Say whether your phone can reach this computer")
    status_parser.add_argument(
        "--status-socket-path",
        default=DEFAULT_STATUS_SOCKET_PATH,
        help=f"Path to the running daemon's status socket (default: {DEFAULT_STATUS_SOCKET_PATH})",
    )
    status_parser.set_defaults(func=_status)

    update_parser = subparsers.add_parser(
        "update",
        help="Update the companion to the newest version and restart it (Homebrew or pip installs)",
    )
    update_parser.add_argument("--check", action="store_true", help="Only report whether a newer version exists")
    update_parser.add_argument(
        "--force", action="store_true", help="Update even if sessions are running (a turn in progress is cut)"
    )
    update_parser.add_argument("--dry-run", action="store_true", help="Print what would run without doing it")
    update_parser.add_argument("--to", metavar="VERSION", help="Install this version instead of the newest (pip installs)")
    update_parser.add_argument(
        "--status-socket-path",
        default=DEFAULT_STATUS_SOCKET_PATH,
        help=f"Path to the running daemon's status socket (default: {DEFAULT_STATUS_SOCKET_PATH})",
    )
    update_parser.set_defaults(func=_update)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        args.func(args)
    except SecretStoreError as exc:
        sys.exit(f"Could not use this computer's secrets in the Keychain: {exc}")
    except KeyboardInterrupt:
        # Ctrl-C while waiting for an answer or an approval is a decision, not a fault.
        print("\nStopped.")
        sys.exit(130)


if __name__ == "__main__":
    sys.exit(main())
