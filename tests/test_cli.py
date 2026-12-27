"""Tests for companion/cli.py: the arguments and what each command does. `run` only hands over to companion.daemon.main,
so here it is checked with a stand-in for that.

The `pair` tests replace _request_companion_pairing and _poll_claim, the two functions that talk to the relay. The
`setup` tests have a stand-in for the relay itself, so that they see every request."""
from __future__ import annotations

import base64
import contextlib
import dataclasses
import http.client
import io
import json
import os
import shlex
import socket
import sqlite3
import sys
import threading
import time
from pathlib import Path
import urllib.error
import uuid

import pytest

import companion.cli as cli
import companion.config as config_module
from companion import e2ee, secret_store
from companion.cli import _derive_ws_url, main
from companion.config import CompanionConfig, load_config, save_config
from companion.invite import check_ws_url, make_invite, make_setup_code
from companion.tests.test_secret_store import FakeKeychain
from companion.token_rotation import request_next_token


def test_configure_writes_a_config_file_that_is_owner_only_readable(tmp_path):
    """The file holds the computer's login."""
    import stat

    config_path = tmp_path / "session_registry.db"
    main(
        [
            "configure",
            "--relay-url",
            "wss://relay.example.com/ws/companion",
            "--device-token",
            "tok-abc123",
            "--config-path",
            str(config_path),
        ]
    )

    assert config_path.exists()
    mode = stat.S_IMODE(config_path.stat().st_mode)
    assert mode == stat.S_IRUSR | stat.S_IWUSR


def test_configure_written_config_round_trips_through_load_config(tmp_path):
    config_path = tmp_path / "config.json"
    main(
        [
            "configure",
            "--relay-url",
            "wss://relay.example.com/ws/companion",
            "--device-token",
            "tok-abc123",
            "--config-path",
            str(config_path),
        ]
    )

    loaded = load_config(str(config_path))
    assert loaded.relay_url == "wss://relay.example.com/ws/companion"
    assert loaded.device_token == "tok-abc123"


def test_configure_leaves_the_digest_api_off(tmp_path):
    config_path = tmp_path / "config.json"
    main(
        [
            "configure",
            "--relay-url",
            "wss://relay.example.com/ws/companion",
            "--device-token",
            "tok-abc123",
            "--config-path",
            str(config_path),
        ]
    )

    loaded = load_config(str(config_path))
    assert loaded.digest_use_api is False


def test_run_delegates_to_the_daemon_main_with_the_given_config_path(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(
        "companion.cli.run_daemon",
        lambda config_path=None, status_socket_path=None: calls.append((config_path, status_socket_path)),
    )

    config_path = str(tmp_path / "config.json")
    main(["run", "--config-path", config_path])

    assert calls == [(config_path, None)]


def test_run_defaults_to_the_standard_config_path(monkeypatch):
    from companion.config import DEFAULT_SESSION_REGISTRY_PATH

    calls = []
    monkeypatch.setattr(
        "companion.cli.run_daemon",
        lambda config_path=None, status_socket_path=None: calls.append((config_path, status_socket_path)),
    )

    main(["run"])

    assert calls == [(DEFAULT_SESSION_REGISTRY_PATH, None)]


def test_run_forwards_an_explicit_status_socket_path(monkeypatch, tmp_path):
    """Two daemons on one computer, a development one beside the real one say, need a socket each. On the same one the
    second would take it from the first."""
    calls = []
    monkeypatch.setattr(
        "companion.cli.run_daemon",
        lambda config_path=None, status_socket_path=None: calls.append((config_path, status_socket_path)),
    )

    from companion.config import DEFAULT_SESSION_REGISTRY_PATH

    status_socket_path = str(tmp_path / "status.sock")
    main(["run", "--status-socket-path", status_socket_path])

    assert calls == [(DEFAULT_SESSION_REGISTRY_PATH, status_socket_path)]


def test_no_subcommand_is_a_usage_error():
    with pytest.raises(SystemExit):
        main([])


# --- pair ------------------------------------------------------------------


def _shown(out: str) -> e2ee.PairingText:
    """What the QR code and the copyable line carry."""
    [line] = [line.strip() for line in out.splitlines() if line.strip().startswith(e2ee.PAIRING_PREFIX)]
    return e2ee.parse_pairing_text(line)


@pytest.mark.parametrize(
    "https_url,expected_ws_url",
    [
        ("https://relay.example.com", "wss://relay.example.com/ws/companion"),
        ("https://relay.example.com/", "wss://relay.example.com/ws/companion"),
        ("http://localhost:8765", "ws://localhost:8765/ws/companion"),
    ],
)
def test_derive_ws_url_converts_the_http_scheme(https_url, expected_ws_url):
    assert cli._derive_ws_url(https_url) == expected_ws_url


def test_derive_ws_url_rejects_a_non_http_scheme():
    with pytest.raises(ValueError):
        cli._derive_ws_url("ftp://relay.example.com")


def test_pair_writes_config_once_approved(monkeypatch, tmp_path):
    monkeypatch.setattr(
        cli, "_request_companion_pairing", lambda relay_url, label, claim_secret: {"code": "482913", "expires_at": "later"}
    )
    responses = iter([{"status": "pending"}, {"status": "approved", "device_id": "d1", "token": "tok-xyz"}])
    monkeypatch.setattr(cli, "_poll_claim", lambda relay_url, code, claim_secret: next(responses))

    config_path = tmp_path / "config.json"
    main(
        [
            "pair",
            "--relay-url",
            "https://relay.example.com",
            "--poll-interval",
            "0.01",
            "--timeout",
            "5",
            "--config-path",
            str(config_path),
        ]
    )

    loaded = load_config(str(config_path))
    assert loaded.relay_url == "wss://relay.example.com/ws/companion"
    assert loaded.device_token == "tok-xyz"


def test_pair_sends_the_requested_label(monkeypatch, tmp_path):
    captured = {}

    def fake_request(relay_url, label, claim_secret):
        captured["label"] = label
        return {"code": "111111", "expires_at": "later"}

    monkeypatch.setattr(cli, "_request_companion_pairing", fake_request)
    monkeypatch.setattr(cli, "_poll_claim", lambda relay_url, code, claim_secret: {"status": "approved", "device_id": "d1", "token": "t"})

    main(
        [
            "pair",
            "--relay-url",
            "https://relay.example.com",
            "--label",
            "MacBook Pro",
            "--config-path",
            str(tmp_path / "config.json"),
        ]
    )

    assert captured["label"] == "MacBook Pro"


def test_pair_defaults_the_label_to_the_hostname(monkeypatch, tmp_path):
    import socket

    captured = {}

    def fake_request(relay_url, label, claim_secret):
        captured["label"] = label
        return {"code": "111111", "expires_at": "later"}

    monkeypatch.setattr(cli, "_request_companion_pairing", fake_request)
    monkeypatch.setattr(cli, "_poll_claim", lambda relay_url, code, claim_secret: {"status": "approved", "device_id": "d1", "token": "t"})

    main(["pair", "--relay-url", "https://relay.example.com", "--config-path", str(tmp_path / "config.json")])

    assert captured["label"] == socket.gethostname()


def test_pair_times_out_without_writing_a_config_if_never_approved(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(cli, "_request_companion_pairing", lambda relay_url, label, claim_secret: {"code": "111111", "expires_at": "later"})
    monkeypatch.setattr(cli, "_poll_claim", lambda relay_url, code, claim_secret: {"status": "pending"})

    config_path = tmp_path / "config.json"
    main(
        [
            "pair",
            "--relay-url",
            "https://relay.example.com",
            "--timeout",
            "0.05",
            "--poll-interval",
            "0.01",
            "--config-path",
            str(config_path),
        ]
    )

    assert not config_path.exists()
    assert "Timed out" in capsys.readouterr().out


def test_pair_stops_cleanly_on_an_http_error_requesting_a_code(monkeypatch, tmp_path, capsys):
    def raise_error(relay_url, label, claim_secret):
        raise urllib.error.HTTPError(relay_url, 429, "rate limited", None, None)

    monkeypatch.setattr(cli, "_request_companion_pairing", raise_error)

    config_path = tmp_path / "config.json"
    main(["pair", "--relay-url", "https://relay.example.com", "--config-path", str(config_path)])

    assert not config_path.exists()
    assert "Could not request a pairing code" in capsys.readouterr().out


def test_pair_stops_cleanly_on_an_http_error_while_polling(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(cli, "_request_companion_pairing", lambda relay_url, label, claim_secret: {"code": "111111", "expires_at": "later"})

    def raise_error(relay_url, code, claim_secret):
        raise urllib.error.HTTPError(relay_url, 400, "invalid_code", None, None)

    monkeypatch.setattr(cli, "_poll_claim", raise_error)

    config_path = tmp_path / "config.json"
    main(["pair", "--relay-url", "https://relay.example.com", "--config-path", str(config_path)])

    assert not config_path.exists()
    assert "Pairing failed" in capsys.readouterr().out


# --- pairing-code ------------------------------------------------------------
# A code for the first phone. This computer is on an account already, so its own token is what asks for one.


@pytest.mark.parametrize(
    "ws_url,expected_http_url",
    [
        ("wss://relay.example.com/ws/companion", "https://relay.example.com"),
        ("wss://relay.example.com/ws/companion/", "https://relay.example.com"),
        ("ws://localhost:8765/ws/companion", "http://localhost:8765"),
    ],
)
def test_derive_http_url_converts_the_ws_scheme(ws_url, expected_http_url):
    assert cli._derive_http_url(ws_url) == expected_http_url


def test_derive_http_url_rejects_a_non_ws_scheme():
    with pytest.raises(ValueError):
        cli._derive_http_url("ftp://relay.example.com/ws/companion")


def _write_config(config_path, relay_url="wss://relay.example.com/ws/companion", device_token="tok-abc123"):
    """A computer that is set up already."""
    from companion.config import CompanionConfig, save_config

    save_config(str(config_path), CompanionConfig(relay_url=relay_url, device_token=device_token))


def test_pairing_code_prints_only_the_code_by_default(monkeypatch, tmp_path, capsys):
    captured = {}

    def fake_request(relay_url, device_token):
        captured["relay_url"] = relay_url
        captured["device_token"] = device_token
        return {"code": "482913", "expires_at": "later"}

    monkeypatch.setattr(cli, "_request_phone_pairing_code", fake_request)

    config_path = tmp_path / "config.json"
    _write_config(config_path)
    main(["pairing-code", "--config-path", str(config_path)])

    assert captured["relay_url"] == "https://relay.example.com"
    assert captured["device_token"] == "tok-abc123"
    out = capsys.readouterr().out
    assert _shown(out).code == "482913"
    # The app already knows the service address: nobody should have to read or type it.
    assert "relay.example.com" not in out
    assert "Relay address" not in out
    assert _shown(out).relay_url == "https://relay.example.com"


@pytest.mark.parametrize("command", ["pairing-code", "setup"])
def test_a_saved_unencrypted_address_is_never_sent_the_token(monkeypatch, tmp_path, capsys, command):
    sent = []
    monkeypatch.setattr(cli, "_request_phone_pairing_code", lambda url, token: sent.append(url))
    config_path = tmp_path / "config.json"
    _write_config(config_path, relay_url="ws://192.168.1.10:8000/ws/companion")

    with pytest.raises(SystemExit):
        main([command, "--config-path", str(config_path)])

    assert sent == []
    assert "wss://" in capsys.readouterr().out


def test_pairing_code_prints_the_address_too_when_asked(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(cli, "_request_phone_pairing_code", lambda url, token: {"code": "482913", "expires_at": "later"})
    config_path = tmp_path / "config.json"
    _write_config(config_path)

    main(["pairing-code", "--show-relay", "--config-path", str(config_path)])

    out = capsys.readouterr().out
    assert _shown(out).code == "482913"
    assert "https://relay.example.com" in out


def test_pairing_code_with_no_config_prints_guidance_instead_of_crashing(tmp_path, capsys):
    main(["pairing-code", "--config-path", str(tmp_path / "does-not-exist.json")])

    out = capsys.readouterr().out
    assert "pair" in out or "configure" in out


def test_pairing_code_with_a_corrupted_db_prints_guidance_instead_of_crashing(tmp_path, capsys):
    """A file that is not a database raises sqlite3.Error, which must lead to the same advice as a missing config, and
    not to a traceback."""
    config_path = tmp_path / "config.json"
    config_path.write_bytes(b"not a valid sqlite database, just garbage bytes")

    main(["pairing-code", "--config-path", str(config_path)])

    out = capsys.readouterr().out
    assert "Could not read config" in out
    assert "setup" in out


def test_pairing_code_stops_cleanly_on_an_http_error(monkeypatch, tmp_path, capsys):
    def raise_error(relay_url, device_token):
        raise urllib.error.HTTPError(relay_url, 503, "database_unavailable", None, None)

    monkeypatch.setattr(cli, "_request_phone_pairing_code", raise_error)

    config_path = tmp_path / "config.json"
    _write_config(config_path)
    main(["pairing-code", "--config-path", str(config_path)])

    assert "Could not request a pairing code" in capsys.readouterr().out


# --- setup ------------------------------------------------------------------
# One command for any computer: a new one, one that is set up already, and one that joins the account of a phone.

RELAY = "https://relay.example.com"
ELSEWHERE = "https://elsewhere.example.com"


def _refusal(status, detail=None):
    body = b"<html>" if detail is None else json.dumps({"detail": detail}).encode()
    return urllib.error.HTTPError(RELAY, status, "", None, io.BytesIO(body))


class _Service:
    """Stands in for every request the command makes, and keeps each one: its address and what went with it. One that
    a test did not expect fails it."""

    def __init__(self):
        self.answers = {"/pairing/register": {"code": "111111", "expires_at": "later"}}
        self.asked = []
        self.unknown_login = None
        # What asking this address ends in, whatever is asked: (address, exception).
        self.gone = (None, None)

    def __call__(self, url, sent):
        self.asked.append((url, sent))
        if url.startswith(f"{self.gone[0]}/"):
            raise self.gone[1]
        if sent == self.unknown_login:
            raise _refusal(401, "invalid_token")
        path = "/" + url.split("/", 3)[3]
        assert path in self.answers, f"nobody expected {url}"
        answer = self.answers[path]
        if isinstance(answer, Exception):
            raise answer
        return answer

    def paths(self):
        return ["/" + url.split("/", 3)[3] for url, _sent in self.asked]

    def makes_accounts(self):
        self.answers["/pairing/new-account"] = {"device_id": "d1", "token": "tok-new"}

    def claims_codes(self):
        self.answers["/pairing/bootstrap-claim"] = {"device_id": "d1", "token": "tok-invited"}

    def has_a_phone_that_approves(self):
        self.answers["/pairing/companion-request"] = {"code": "222222", "expires_at": "later"}
        self.answers["/pairing/companion-claim"] = {"status": "approved", "device_id": "d1", "token": "tok-approved"}


@pytest.fixture
def service(monkeypatch):
    fake = _Service()
    for name in ("_http_post_json", "_http_post_authed", "_http_get_authed"):
        monkeypatch.setattr(cli, name, fake)
    return fake


@pytest.fixture
def path(tmp_path):
    return str(tmp_path / "session_registry.db")


@pytest.fixture
def typed(monkeypatch):
    """What the person answers, in turn. Without any, a question fails the test. `EOFError` is no terminal."""
    answers = []
    monkeypatch.setattr("sys.stdin.isatty", lambda: True, raising=False)

    def _input(prompt):
        print(prompt)
        assert answers, f"nothing should be asked, but: {prompt}"
        answer = answers.pop(0)
        if answer is EOFError:
            raise EOFError
        return answer

    monkeypatch.setattr("builtins.input", _input)
    yield answers
    assert answers == [], "a question was expected and not asked"


def _setup(path, *args):
    main(["setup", *args, "--config-path", path])


def _set_up_before(path, relay_url=RELAY, phones=()):
    save_config(
        path,
        CompanionConfig(
            relay_url=_derive_ws_url(relay_url), device_token="tok-before", e2ee_phones={phone: "key" for phone in phones}
        ),
    )


def _login(path):
    config = load_config(path)
    return config.relay_url, config.device_token


def _is_not_set_up(path):
    # Looking for a config creates the database file, so what counts is that there is no config in it.
    with pytest.raises(FileNotFoundError):
        load_config(path)
    return True


# --- setup: a new computer ----------------------------------------------------


def test_a_new_computer_gets_an_account_and_a_code_for_the_phone_and_nothing_is_asked(service, typed, path, capsys):
    service.makes_accounts()

    _setup(path, "AFK2.cmVsYXkuZXhhbXBsZS5jb20")

    assert service.asked == [
        (f"{RELAY}/pairing/new-account", {"label": socket.gethostname()[: cli.MAX_LABEL_CHARS]}),
        (f"{RELAY}/pairing/register", "tok-new"),
    ]
    assert _login(path) == ("wss://relay.example.com/ws/companion", "tok-new")
    out = capsys.readouterr().out
    shown = _shown(out)
    assert (shown.code, shown.approve) == ("111111", False)
    # The key pair was saved with the login: the running companion must answer with the key this code shows.
    assert shown.computer_public == e2ee.public_key(e2ee.b64decode(load_config(path).e2ee_private_key))
    assert cli.START_HINT in out
    assert "invitation" not in out.lower() and "relay" not in out.lower()


def test_the_key_pair_is_saved_together_with_the_login(service, typed, path, monkeypatch):
    """The waiting companion connects as soon as there is a login, and would make a key pair of its own."""
    service.makes_accounts()
    monkeypatch.setattr(cli, "_print_phone_pairing_code", lambda *a: True)

    _setup(path, make_setup_code(RELAY))

    assert len(e2ee.b64decode(load_config(path).e2ee_private_key)) == e2ee.KEY_BYTES


def test_the_name_given_to_the_computer_is_cut_to_what_the_relay_takes(service, typed, path):
    service.makes_accounts()

    _setup(path, make_setup_code(RELAY), "--label", "M" * 150)

    assert service.asked[0][1] == {"label": "M" * 100}


@pytest.mark.parametrize("way", ["option", "environment"])
def test_an_address_alone_makes_an_account_too(service, typed, path, monkeypatch, way):
    """For people with a relay of their own, whose app has no code to show for it."""
    service.makes_accounts()
    if way == "environment":
        monkeypatch.setattr(cli, "DEFAULT_RELAY_URL", RELAY)

    _setup(path, *(["--relay-url", f"{RELAY}/"] if way == "option" else []))

    assert _login(path) == ("wss://relay.example.com/ws/companion", "tok-new")


def test_the_address_in_the_code_comes_before_every_other(service, typed, path):
    service.makes_accounts()

    _setup(path, make_setup_code(RELAY), "--relay-url", ELSEWHERE)

    assert _login(path) == ("wss://relay.example.com/ws/companion", "tok-new")


def test_without_a_code_or_an_address_it_says_where_the_command_is(service, typed, path, capsys):
    _setup(path)

    assert service.asked == [] and _is_not_set_up(path)
    out = capsys.readouterr().out
    # The app's first screen, and the row in its Settings (mobile/screens/SettingsScreen.tsx).
    assert "first screen" in out and "Settings > Pair a new computer" in out


@pytest.mark.parametrize("given", ["AFK1.%%%not-base64", "AFK2.", "cmVsYXkuZXhhbXBsZS5jb20", "123456"])
def test_a_code_that_was_not_copied_whole_is_refused_before_anything_is_sent(service, typed, path, capsys, given):
    _setup(path, given)

    assert service.asked == [] and _is_not_set_up(path)
    assert "Could not use that code" in capsys.readouterr().out


@pytest.mark.parametrize("prefix", ["AFK1", "AFK2"])
def test_a_code_that_points_at_an_insecure_address_is_refused(service, typed, path, capsys, prefix):
    encoded = base64.urlsafe_b64encode(b"http://evil.example.com").decode().rstrip("=")

    _setup(path, f"{prefix}.{encoded}")

    assert service.asked == [] and "secure" in capsys.readouterr().out


def test_a_code_and_an_invitation_together_are_a_usage_error(service, typed, path):
    with pytest.raises(SystemExit):
        _setup(path, make_setup_code(RELAY), "--invite", make_invite(RELAY))


def test_when_the_code_for_the_phone_cannot_be_had_the_account_is_kept_and_setup_alone_shows_one(
    service, typed, path, capsys
):
    service.makes_accounts()
    service.answers["/pairing/register"] = _refusal(503)
    _setup(path, make_setup_code(RELAY))
    assert "Try again in a minute" in capsys.readouterr().out

    service.answers["/pairing/register"] = {"code": "333333", "expires_at": "later"}
    _setup(path)

    out = capsys.readouterr().out
    assert _shown(out).code == "333333"
    assert "run `afk-agents setup` again" in out
    assert service.paths().count("/pairing/new-account") == 1


# --- setup: no account can be made --------------------------------------------


@pytest.mark.parametrize("no_answer", ["", EOFError])
@pytest.mark.parametrize(
    "status, detail, words",
    [
        (403, "signups_closed", "the service is not taking new accounts at the moment."),
        (429, "signups_full", "the service has reached today's limit of new accounts. Try again tomorrow."),
        (429, "signups_address_full", "too many were made from this network today. Try again tomorrow."),
        (404, "Not Found", "this service takes new people by invitation only."),
    ],
)
def test_a_refusal_is_explained_and_an_invitation_asked_for(
    service, typed, path, capsys, status, detail, words, no_answer
):
    service.answers["/pairing/new-account"] = _refusal(status, detail)
    typed.append(no_answer)

    _setup(path, make_setup_code(RELAY))

    out = capsys.readouterr().out
    assert f"Could not make an account: {words}" in out
    assert "Paste an invitation code if you have one, or press Return to stop: " in out
    assert "afk-agents setup --invite <code>" in out
    assert service.paths() == ["/pairing/new-account"] and _is_not_set_up(path)


@pytest.mark.parametrize(
    "fault, words",
    [
        (urllib.error.URLError("no route to host"), "Could not reach the service (no route to host)"),
        (http.client.RemoteDisconnected("closed without an answer"), "Could not reach the service"),
        (_refusal(503), "the service has a problem right now"),
    ],
)
def test_no_connection_is_no_reason_to_ask_for_an_invitation(service, typed, path, capsys, fault, words):
    service.answers["/pairing/new-account"] = fault

    _setup(path, make_setup_code(RELAY))

    out = capsys.readouterr().out
    assert words in out and "invitation" not in out
    assert _is_not_set_up(path)


@pytest.mark.parametrize(
    "pasted, claimed_at",
    [(f"  {make_invite(ELSEWHERE, '9988')} ", ELSEWHERE), (" 9988 ", RELAY)],
    ids=["whole", "one-time code alone"],
)
def test_after_a_refusal_an_invitation_is_taken_in_either_form(service, typed, path, capsys, pasted, claimed_at):
    service.answers["/pairing/new-account"] = _refusal(403, "signups_closed")
    service.claims_codes()
    typed.append(pasted)

    _setup(path, make_setup_code(RELAY))

    assert service.asked[1] == (f"{claimed_at}/pairing/bootstrap-claim", {"code": "9988"})
    assert _login(path) == (_derive_ws_url(claimed_at), "tok-invited")
    assert _shown(capsys.readouterr().out).code == "111111"


def test_after_a_refusal_the_apps_command_for_one_more_computer_is_taken_too(service, typed, path):
    service.answers["/pairing/new-account"] = _refusal(429, "signups_full")
    service.has_a_phone_that_approves()
    typed.append(make_invite(RELAY))

    _setup(path, make_setup_code(RELAY))

    assert _login(path)[1] == "tok-approved"


def test_after_a_refusal_a_garbled_invitation_ends_it(service, typed, path, capsys):
    service.answers["/pairing/new-account"] = _refusal(429, "signups_full")
    typed.append("AFK1.@@@")

    _setup(path, make_setup_code(RELAY))

    assert "Could not use that code" in capsys.readouterr().out
    assert service.paths() == ["/pairing/new-account"] and _is_not_set_up(path)


# --- setup: an invitation, or the app's command for one more computer ---------


@pytest.mark.parametrize("way", [["--invite"], []], ids=["option", "alone"])
def test_an_invitation_with_a_code_is_claimed_and_a_code_for_the_phone_shown(service, typed, path, capsys, way):
    service.claims_codes()

    _setup(path, *way, make_invite(RELAY, "123456"))

    assert service.asked == [
        (f"{RELAY}/pairing/bootstrap-claim", {"code": "123456"}),
        (f"{RELAY}/pairing/register", "tok-invited"),
    ]
    assert _login(path) == ("wss://relay.example.com/ws/companion", "tok-invited")
    out = capsys.readouterr().out
    assert _shown(out).code == "111111"
    assert "relay.example.com" not in out
    # The first computer of an account: nothing else here says that the companion has to be started.
    assert cli.START_HINT in out


@pytest.mark.parametrize("way", [["--invite"], []], ids=["option", "alone"])
def test_an_invitation_without_a_code_has_the_phone_approve_this_computer(service, typed, path, capsys, way):
    service.has_a_phone_that_approves()

    _setup(path, *way, make_invite(RELAY), "--label", "MacBook Pro")

    url, asked_with = service.asked[0]
    assert (url, asked_with["label"]) == (f"{RELAY}/pairing/companion-request", "MacBook Pro")
    assert _login(path) == ("wss://relay.example.com/ws/companion", "tok-approved")
    out = capsys.readouterr().out
    assert _shown(out).approve
    assert cli.START_HINT in out


def test_when_nobody_approves_the_same_command_is_the_one_to_run_again(service, typed, path, capsys, monkeypatch):
    """Plain `setup` would not do: this computer has saved no address."""
    service.has_a_phone_that_approves()
    service.answers["/pairing/companion-claim"] = {"status": "pending"}
    monkeypatch.setattr(cli, "DEFAULT_PAIR_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(cli, "DEFAULT_PAIR_POLL_INTERVAL_SECONDS", 0.01)

    _setup(path, "--invite", make_invite(RELAY))

    assert _is_not_set_up(path)
    assert "Timed out waiting for approval. Run the same command again" in capsys.readouterr().out


def test_an_invitation_that_expired_says_to_ask_for_another(service, typed, path, capsys):
    service.answers["/pairing/bootstrap-claim"] = _refusal(400, "expired_code")

    _setup(path, "--invite", make_invite(RELAY, "000000"))

    assert _is_not_set_up(path)
    out = capsys.readouterr().out
    assert "Could not use that invitation: that code has expired" in out and "Ask whoever sent it for a new one" in out


# --- setup: a computer that is set up already ---------------------------------


@pytest.mark.parametrize("given", [[], ["--relay-url", ELSEWHERE]])
def test_a_computer_that_is_set_up_just_shows_a_code_for_a_phone(service, typed, path, capsys, given):
    _set_up_before(path)

    _setup(path, *given)

    assert service.asked == [(f"{RELAY}/pairing/register", "tok-before")]
    out = capsys.readouterr().out
    assert _shown(out).code == "111111"
    assert cli.START_HINT in out


def _account_of(*kinds):
    return {"devices": [{"device_id": f"d{n}", "kind": kind} for n, kind in enumerate(kinds)]}


CODES = {
    "app, first screen": make_setup_code(ELSEWHERE),
    "app, one more computer": make_invite(ELSEWHERE),
    "invitation": make_invite(ELSEWHERE, "123456"),
}


@pytest.mark.parametrize("given", CODES.values(), ids=CODES.keys())
@pytest.mark.parametrize(
    "answer",
    [_account_of("companion", "phone"), _refusal(429), {"unexpected": 1}, []],
    ids=["a phone", "not now", "no list", "no object"],
)
def test_a_computer_whose_account_may_have_a_phone_stays_in_it_whatever_the_code(
    service, typed, path, capsys, given, answer
):
    _set_up_before(path)
    service.answers["/devices"] = answer

    _setup(path, given)

    assert service.asked == [(f"{RELAY}/devices", "tok-before"), (f"{RELAY}/pairing/register", "tok-before")]
    assert _login(path) == ("wss://relay.example.com/ws/companion", "tok-before")
    assert _shown(capsys.readouterr().out).code == "111111"


@pytest.mark.parametrize("running, says", [(True, "previous login. Restart it"), (False, "picks this up on its own")])
@pytest.mark.parametrize("given, token", zip(CODES.values(), ["tok-new", "tok-approved", "tok-invited"]), ids=CODES.keys())
def test_a_computer_whose_account_has_no_phone_does_what_the_code_says(
    service, typed, path, capsys, monkeypatch, given, token, running, says
):
    """Set up like a first computer by mistake, and now given the right command. Its companion is connected with the
    login before, and would not notice."""
    _set_up_before(path)
    service.answers["/devices"] = _account_of("companion")
    service.makes_accounts()
    service.claims_codes()
    service.has_a_phone_that_approves()
    monkeypatch.setattr(cli.single_instance, "is_running", lambda _path: running)

    _setup(path, given)

    assert _login(path) == ("wss://elsewhere.example.com/ws/companion", token)
    assert says in capsys.readouterr().out
    # The login before went to the relay that gave it out and to no other.
    assert [url for url, sent in service.asked if sent == "tok-before"] == [f"{RELAY}/devices"]


def test_the_apps_first_command_run_again_shows_a_new_code_and_makes_no_second_account(service, typed, path, capsys):
    service.makes_accounts()
    _setup(path, make_setup_code(RELAY))
    service.asked.clear()
    capsys.readouterr()

    _setup(path, make_setup_code(RELAY))

    assert service.asked == [(f"{RELAY}/pairing/register", "tok-new")]
    assert _shown(capsys.readouterr().out).code == "111111"


# --- setup: the login does not work any more ----------------------------------


@pytest.fixture(params=["refused", "lost"])
def login_is_gone(request, service, path, monkeypatch):
    """The relay does not know it any more, or the Keychain does not have it. Set up before with the phones given."""

    def _gone(phones=()):
        if request.param == "refused":
            _set_up_before(path, phones=phones)
            service.unknown_login = "tok-before"
        else:
            keychain = FakeKeychain()
            monkeypatch.setattr(secret_store, "default_store", lambda _path: keychain)
            _set_up_before(path, phones=phones)
            config_module._set_secret_state(path, "keychain")
            keychain.items.clear()
        return {"refused": "was removed from its account", "lost": "no longer in the Keychain"}[request.param]

    return _gone


def test_a_computer_that_never_had_a_phone_gets_a_new_account_without_a_question(
    service, typed, path, capsys, login_is_gone
):
    """Its account was deleted, as one without a phone is after a week. The address is the one it saved."""
    why = login_is_gone()
    service.makes_accounts()

    _setup(path)

    assert (f"{RELAY}/pairing/new-account", {"label": socket.gethostname()[: cli.MAX_LABEL_CHARS]}) in service.asked
    assert _login(path) == ("wss://relay.example.com/ws/companion", "tok-new")
    out = capsys.readouterr().out
    assert why in out and "Accounts without a phone are deleted after 7 days" in out
    assert _shown(out).code == "111111"


@pytest.mark.parametrize("answer", ["", "y", EOFError])
def test_a_computer_that_knew_a_phone_is_let_in_again_by_it(service, typed, path, capsys, login_is_gone, answer):
    why = login_is_gone(phones=["phone-1"])
    service.has_a_phone_that_approves()
    typed.append(answer)

    _setup(path)

    assert _login(path) == ("wss://relay.example.com/ws/companion", "tok-approved")
    out = capsys.readouterr().out
    assert why in out and "Is your phone still paired with this account? [Y/n]" in out
    assert _shown(out).approve


def test_a_computer_whose_phone_is_gone_too_gets_a_new_account(service, typed, path, capsys, login_is_gone):
    login_is_gone(phones=["phone-1"])
    service.makes_accounts()
    typed.append("n")

    _setup(path)

    assert _login(path) == ("wss://relay.example.com/ws/companion", "tok-new")
    assert "had no phone" not in capsys.readouterr().out


@pytest.mark.parametrize("given, token", [(make_setup_code(RELAY), "tok-new"), (make_invite(RELAY), "tok-approved")])
def test_a_code_answers_the_question_about_the_phone(service, typed, path, login_is_gone, given, token):
    """The app shows the one on its first screen when it is not paired, and the other when it is."""
    login_is_gone(phones=["phone-1"])
    service.makes_accounts()
    service.has_a_phone_that_approves()

    _setup(path, given)

    assert _login(path)[1] == token


def test_a_computer_that_lost_its_login_and_saved_no_usable_address_is_sent_to_the_app(
    service, typed, path, capsys, monkeypatch
):
    monkeypatch.setattr(secret_store, "default_store", lambda _path: FakeKeychain())
    save_config(path, CompanionConfig(relay_url="ws://192.168.1.10:8000/ws/companion", device_token="t"))
    config_module._set_secret_state(path, "keychain")

    _setup(path)

    assert service.asked == [] and cli.WHERE_TO_FIND_THE_COMMAND in capsys.readouterr().out


@pytest.mark.parametrize(
    "answer",
    [urllib.error.URLError("no such host"), _refusal(404), _refusal(503), _refusal(302)],
    ids=["nobody", "no such app", "off", "a page elsewhere"],
)
@pytest.mark.parametrize(
    "given, token", [(make_setup_code(RELAY), "tok-new"), (make_invite(RELAY), "tok-approved")], ids=["AFK2", "AFK1"]
)
def test_a_code_for_another_address_gets_a_computer_away_from_one_that_does_not_answer(
    service, typed, path, capsys, answer, given, token
):
    _set_up_before(path, relay_url=ELSEWHERE, phones=["phone-1"])
    service.gone = (ELSEWHERE, answer)
    service.unknown_login = "tok-before"
    service.makes_accounts()
    service.has_a_phone_that_approves()
    typed.append("y")

    _setup(path, given)

    assert _login(path) == ("wss://relay.example.com/ws/companion", token)
    assert "does not answer, so it goes by the code" in capsys.readouterr().out


@pytest.mark.parametrize("running", [True, False])
@pytest.mark.parametrize(
    "given", [make_setup_code(RELAY), make_invite(RELAY), make_invite(RELAY, "123456")], ids=["AFK2", "AFK1", "invitation"]
)
def test_a_computer_that_was_off_while_the_service_moved_only_takes_over_the_address(
    service, typed, path, capsys, monkeypatch, given, running
):
    before = CompanionConfig(
        relay_url=_derive_ws_url(ELSEWHERE), device_token="tok-before", e2ee_private_key="key", e2ee_epochs="epochs",
        e2ee_phones={"phone-1": "public"}, computer_id="computer-1",
    )
    save_config(path, before)
    monkeypatch.setattr(cli.single_instance, "is_running", lambda _path: running)
    service.gone = (ELSEWHERE, urllib.error.URLError("no such host"))
    service.answers["/devices"] = _account_of("companion", "phone")
    typed.append(" Yes ")

    _setup(path, given)

    assert load_config(path) == dataclasses.replace(before, relay_url="wss://relay.example.com/ws/companion")
    assert service.asked == [(f"{ELSEWHERE}/devices", "tok-before"), (f"{RELAY}/devices", "tok-before")]
    out = capsys.readouterr().out
    assert "Nothing has to be paired again" in out
    assert (cli._service_command("restart") in out) is running and (cli.START_HINT in out) is not running


@pytest.mark.parametrize(
    "given, token, code",
    [(make_setup_code(RELAY), "tok-before", "111111"), (make_invite(RELAY), "tok-approved", "222222")],
    ids=["AFK2", "AFK1"],
)
def test_after_a_move_an_account_without_a_phone_goes_on_as_the_code_says(service, typed, path, capsys, given, token, code):
    _set_up_before(path, relay_url=ELSEWHERE)
    service.gone = (ELSEWHERE, _refusal(404))
    service.answers["/devices"] = _account_of("companion")
    service.has_a_phone_that_approves()
    typed.append("y")

    _setup(path, given)

    assert _login(path) == ("wss://relay.example.com/ws/companion", token)
    assert _shown(capsys.readouterr().out).code == code


@pytest.mark.parametrize("answer", ["", "n", "no", "what?", EOFError, None], ids=["Return", "n", "no", "other", "end", "no terminal"])
@pytest.mark.parametrize(
    "given", [make_setup_code(RELAY), make_invite(RELAY), make_invite(RELAY, "123456")], ids=["AFK2", "AFK1", "invitation"]
)
def test_the_login_goes_to_another_address_only_when_a_person_says_so(
    service, typed, path, capsys, monkeypatch, given, answer
):
    """Whoever has it can replace the owner's phone and delete the account, and a code can come from anywhere."""
    _set_up_before(path, relay_url=ELSEWHERE, phones=["phone-1"])
    service.gone = (ELSEWHERE, urllib.error.URLError("no such host"))
    if answer is None:
        # What is waiting there is the next line of a script, and no answer.
        monkeypatch.setattr("sys.stdin.isatty", lambda: False, raising=False)
    else:
        typed.append(answer)

    _setup(path, given)

    assert service.asked == [(f"{ELSEWHERE}/devices", "tok-before")]
    assert _login(path) == ("wss://elsewhere.example.com/ws/companion", "tok-before")
    out = capsys.readouterr().out
    assert "Your service (elsewhere.example.com) does not answer. This code names relay.example.com." in out
    assert "Nothing was changed" in out


def test_the_person_is_shown_whose_address_it_is_in_plain_letters(service, typed, path, capsys):
    _set_up_before(path, relay_url=ELSEWHERE)
    service.gone = (ELSEWHERE, urllib.error.URLError("no such host"))
    typed.append("n")

    _setup(path, make_setup_code("https://rel\u0430y.example.com:8443"))  # with a Cyrillic letter

    out = capsys.readouterr().out
    assert "xn--rely-73d.example.com:8443" in out and "\u0430" not in out


def test_while_neither_address_answers_nothing_changes(service, typed, path, capsys, monkeypatch):
    _set_up_before(path, relay_url=ELSEWHERE)

    def offline(url, sent):
        raise urllib.error.URLError("offline")

    monkeypatch.setattr(cli, "_http_get_authed", offline)
    typed.append("y")

    _setup(path, make_setup_code(RELAY))

    assert _login(path) == ("wss://elsewhere.example.com/ws/companion", "tok-before")
    assert "Check this computer's internet connection" in capsys.readouterr().out


def test_the_login_is_shown_to_no_other_address_while_its_own_answers(service, typed, path):
    """A code can come from anywhere, and whoever has the login can connect as this computer."""
    _set_up_before(path, relay_url=ELSEWHERE, phones=["phone-1"])
    service.answers["/devices"] = _account_of("companion", "phone")

    _setup(path, make_invite(RELAY))

    assert {url.split("/")[2] for url, sent in service.asked if sent == "tok-before"} == {"elsewhere.example.com"}


@pytest.mark.parametrize("given", [make_setup_code(RELAY), make_invite(RELAY)], ids=["AFK2", "AFK1"])
def test_a_code_for_the_same_address_changes_nothing_while_that_does_not_answer(service, typed, path, capsys, given):
    _set_up_before(path, phones=["phone-1"])
    service.gone = (RELAY, urllib.error.URLError("timed out"))

    _setup(path, given)

    assert _login(path)[1] == "tok-before"
    assert "Could not reach the service" in capsys.readouterr().out


def test_a_login_that_works_is_kept_whatever_other_address_the_code_names(service, typed, path):
    _set_up_before(path, relay_url=ELSEWHERE, phones=["phone-1"])
    service.answers["/devices"] = _account_of("companion", "phone")

    _setup(path, make_setup_code(RELAY))

    assert _login(path) == ("wss://elsewhere.example.com/ws/companion", "tok-before")


@pytest.mark.parametrize("way", [[], ["--invite"]], ids=["code", "--invite"])
@pytest.mark.parametrize(
    "given, login",
    [
        (make_setup_code(RELAY), "tok-new"),
        (make_invite(RELAY), "tok-approved"),
        (make_invite(RELAY, "123456"), "tok-invited"),
    ],
    ids=["AFK2", "AFK1", "invitation"],
)
def test_a_code_for_another_address_is_answered_with_both_and_with_the_command_that_switches(
    service, typed, path, capsys, given, login, way
):
    _set_up_before(path, relay_url=ELSEWHERE, phones=["phone-1"])
    service.answers["/devices"] = _account_of("companion", "phone")

    _setup(path, *way, given)

    out = capsys.readouterr().out
    assert "stays with elsewhere.example.com" in out and "The one you gave names relay.example.com" in out
    [command] = [line.strip() for line in out.splitlines() if "--switch" in line]
    assert shlex.split(command) == ["afk-agents", "setup", "--switch", given]

    # And it does.
    service.asked.clear()
    service.makes_accounts()
    service.claims_codes()
    service.has_a_phone_that_approves()
    main([*shlex.split(command)[1:], "--config-path", path])
    assert _login(path) == ("wss://relay.example.com/ws/companion", login)
    assert "tok-before" not in [sent for _url, sent in service.asked]
    assert "had no phone" not in capsys.readouterr().out


@pytest.mark.parametrize("address", [RELAY, "https://Relay.Example.com:443/"])
@pytest.mark.parametrize("answers", [True, False])
def test_a_code_for_the_address_in_use_says_nothing_of_another(service, typed, path, capsys, address, answers):
    _set_up_before(path, phones=["phone-1"])
    service.answers["/devices"] = _account_of("companion", "phone")
    if not answers:
        service.gone = (RELAY, urllib.error.URLError("no such host"))

    _setup(path, make_invite(address))

    out = capsys.readouterr().out
    assert "--switch" not in out and "names" not in out
    assert {url.split("/")[2] for url, _sent in service.asked} == {"relay.example.com"}


def test_a_computer_with_an_address_that_may_not_be_used_any_more_can_switch(service, typed, path):
    save_config(path, CompanionConfig(relay_url="ws://192.168.1.10:8000/ws/companion", device_token="tok-before"))
    service.makes_accounts()

    _setup(path, "--switch", make_setup_code(RELAY))

    assert _login(path) == ("wss://relay.example.com/ws/companion", "tok-new")
    assert "tok-before" not in [sent for _url, sent in service.asked]


def test_the_command_that_switches_holds_nothing_but_the_code(service, typed, path, capsys):
    """It is there to be copied, and a code can be made by anyone."""
    _set_up_before(path, relay_url=ELSEWHERE, phones=["phone-1"])
    service.answers["/devices"] = _account_of("companion", "phone")

    _setup(path, make_invite(RELAY, "1;curl evil\x1b[2J"))

    [command] = [line.strip() for line in capsys.readouterr().out.splitlines() if "--switch" in line]
    assert "\x1b" not in command
    assert shlex.split(command)[:3] == ["afk-agents", "setup", "--switch"] and len(shlex.split(command)) == 4


def test_switching_needs_a_code(service, typed, path, capsys):
    _set_up_before(path)

    _setup(path, "--switch")

    assert service.asked == [] and _login(path)[1] == "tok-before"
    assert "--switch needs the code" in capsys.readouterr().out


def test_a_login_that_cannot_be_read_just_now_is_not_replaced(service, typed, path, capsys, monkeypatch):
    """Another program may hold the file for a moment. A new account would take this computer away from its phone."""
    _set_up_before(path, phones=["phone-1"])
    with monkeypatch.context() as busy:
        busy.setattr(cli, "load_config", lambda _path: (_ for _ in ()).throw(sqlite3.OperationalError("database is locked")))
        _setup(path, make_setup_code(RELAY))

    assert service.asked == [] and _login(path)[1] == "tok-before"
    out = capsys.readouterr().out
    assert "database is locked" in out and "Nothing was changed" in out


def test_a_damaged_login_may_have_had_a_phone_so_the_person_is_asked(service, typed, path, capsys):
    _set_up_before(path)
    with contextlib.closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("UPDATE config SET e2ee_phones = '{'")
    service.has_a_phone_that_approves()
    typed.append("")

    _setup(path, "--relay-url", RELAY)

    assert _login(path)[1] == "tok-approved"
    assert "damaged" in capsys.readouterr().out


# --- setup: what the requests look like ---------------------------------------


def test_the_list_of_devices_is_asked_for_with_the_login_in_a_header(monkeypatch):
    seen = {}

    def urlopen(request, timeout):
        seen.update(url=request.full_url, method=request.get_method(), login=request.get_header("Authorization"))
        return contextlib.closing(io.BytesIO(json.dumps(_account_of("companion")).encode()))

    monkeypatch.setattr(cli, "open_url", urlopen)

    assert cli._account_has_a_phone(RELAY, "tok") is False
    assert seen == {"url": f"{RELAY}/devices", "method": "GET", "login": "Bearer tok"}


@pytest.mark.parametrize(
    "status, body, words",
    [
        (400, b'{"detail": "invalid_code"}', "wrong or was already used"),
        (400, b'{"detail": "expired_code"}', "has expired"),
        (429, b'{"detail": "rate_limited"}', "too many attempts"),
        (403, b'{"detail": "plan_limit"}', "one computer"),
        (500, b"<html>", "a problem right now"),
        (418, b'{"detail": "new_reason"}', "refused it (new_reason)"),
        (404, b"not json", "refused it (404)"),
        (422, b'{"detail": [{"loc": ["body", "code"], "msg": "Field required"}]}', "refused it (422)"),
        (400, b'{"detail": {"a": 1}}', "refused it (400)"),
        (400, b"[1]", "refused it (400)"),
        (418, b'{"detail": "\\u001b[2J\\u202egone\\n"}', "refused it ([2Jgone)"),
    ],
)
def test_a_refusal_is_explained_in_words(status, body, words):
    error = urllib.error.HTTPError("https://relay.example.com", status, "", None, io.BytesIO(body))

    assert words in cli._error_detail(error)


def test_the_service_command_fits_the_system():
    assert cli._service_command("start", "darwin") == "brew services start afk-agents"
    assert cli._service_command("start", "linux") == "systemctl --user start afk-agents"


def test_pair_still_has_to_be_told_the_address(service, path, capsys):
    with pytest.raises(SystemExit):
        main(["pair", "--config-path", path])
    assert "--relay-url" in capsys.readouterr().err


# --- token set --------------------------------------------------------------


def test_token_set_claude_saves_the_token_masked_and_notes_the_restart(monkeypatch, tmp_path, capsys):
    config_path = tmp_path / "session_registry.db"
    _write_config(config_path)

    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("getpass.getpass", lambda prompt="": "sk-ant-oat-secret")

    main(["token", "set", "claude", "--config-path", str(config_path)])

    loaded = load_config(str(config_path))
    assert loaded.personal_oauth_token == "sk-ant-oat-secret"

    out = capsys.readouterr().out
    assert "sk-ant-oat-secret" not in out
    assert "restart" in out.lower()


def test_token_set_codex_saves_the_api_key_masked_and_notes_the_restart(monkeypatch, tmp_path, capsys):
    config_path = tmp_path / "session_registry.db"
    _write_config(config_path)

    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("getpass.getpass", lambda prompt="": "sk-codex-secret")

    main(["token", "set", "codex", "--config-path", str(config_path)])

    loaded = load_config(str(config_path))
    assert loaded.codex_personal_api_key == "sk-codex-secret"

    out = capsys.readouterr().out
    assert "sk-codex-secret" not in out
    assert "restart" in out.lower()


def test_token_set_does_not_revert_a_field_changed_concurrently_by_the_daemon(monkeypatch, tmp_path, capsys):
    """Only the token's own column may be written: saving a whole config read earlier would undo a setting the daemon
    has changed since."""
    from companion.config import load_config as _load, save_config as _save

    config_path = tmp_path / "session_registry.db"
    _write_config(config_path)

    def typed_while_the_daemon_changes_a_setting(prompt=""):
        config = _load(str(config_path))
        config.observe_entrypoints = ["claude", "codex"]
        _save(str(config_path), config)
        return "sk-ant-oat-secret"

    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("getpass.getpass", typed_while_the_daemon_changes_a_setting)

    main(["token", "set", "claude", "--config-path", str(config_path)])

    loaded = load_config(str(config_path))
    assert loaded.personal_oauth_token == "sk-ant-oat-secret"
    assert loaded.observe_entrypoints == ["claude", "codex"]


def test_token_set_rejects_an_unknown_agent_before_the_handler_runs(monkeypatch, tmp_path):
    def fail_if_called(prompt=""):
        raise AssertionError("getpass should never be called for an invalid agent choice")

    monkeypatch.setattr("getpass.getpass", fail_if_called)

    with pytest.raises(SystemExit):
        main(["token", "set", "nonsense", "--config-path", str(tmp_path / "session_registry.db")])


def test_token_set_refuses_non_interactive_stdin_and_saves_nothing(monkeypatch, tmp_path, capsys):
    """getpass takes a piped value without complaint, and then the token could be in the shell history."""
    config_path = tmp_path / "session_registry.db"
    _write_config(config_path)

    monkeypatch.setattr("sys.stdin.isatty", lambda: False)

    def fail_if_called(prompt=""):
        raise AssertionError("getpass should never be called for non-interactive stdin")

    monkeypatch.setattr("getpass.getpass", fail_if_called)

    def fail_if_saved(path, **fields):
        raise AssertionError("nothing should be saved for non-interactive stdin")

    monkeypatch.setattr("companion.cli.update_config_field", fail_if_saved)

    with pytest.raises(SystemExit):
        main(["token", "set", "claude", "--config-path", str(config_path)])

    assert "interactive" in capsys.readouterr().out.lower()


# --- precheck ----------------------------------------------------------------
# For someone about to run `brew upgrade` by hand: how many sessions it would cut. Homebrew has no hook that could ask
# this. The command only informs, so it never fails, whatever it finds.


def _short_socket_path() -> str:
    return f"/tmp/rc-cli-precheck-{uuid.uuid4().hex[:8]}.sock"


def test_precheck_reports_the_active_session_count_from_a_running_daemon(capsys):
    socket_path = _short_socket_path()
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(socket_path)
    server.listen(1)

    def serve_one():
        conn, _ = server.accept()
        with conn:
            conn.sendall(json.dumps({"active_sessions": 2}).encode("utf-8") + b"\n")

    thread = threading.Thread(target=serve_one)
    thread.start()
    try:
        main(["precheck", "--status-socket-path", socket_path])
    finally:
        thread.join(timeout=2)
        server.close()
        os.remove(socket_path)

    out = capsys.readouterr().out
    assert "2" in out
    assert "cut off 2 sessions" in out


@contextlib.contextmanager
def _daemon_that_says(answer):
    socket_path = _short_socket_path()
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(socket_path)
    server.listen(1)

    def serve_one():
        conn, _ = server.accept()
        with conn:
            conn.sendall(json.dumps(answer).encode("utf-8") + b"\n")

    thread = threading.Thread(target=serve_one)
    thread.start()
    try:
        yield socket_path
    finally:
        thread.join(timeout=2)
        server.close()
        os.remove(socket_path)


@pytest.mark.parametrize(
    ("link", "words", "reachable"),
    [
        ({"state": "connected", "heard": -3}, "Connected since", True),
        # The connection may be dead and nobody was told.
        ({"state": "connected", "heard": -40}, "has not answered for a while", False),
        ({"state": "connected", "heard": None}, "has not answered for a while", False),
        ({"state": "reconnecting", "heard": -40}, "Not connected since", False),
        ({"state": "connecting", "heard": None}, "Not connected since", False),
        ({"state": "login_refused", "heard": None}, "afk-agents setup", False),
        ({"state": "login_shared", "heard": None}, "Another computer", False),
        ({"state": "version_blocked", "heard": None}, "afk-agents update", False),
    ],
)
def test_status_says_whether_the_phone_can_reach_this_computer(capsys, link, words, reachable):
    now = time.time()
    heard = None if link["heard"] is None else now + link["heard"]
    with _daemon_that_says({"active_sessions": 0, "link": {"state": link["state"], "since": now - 60, "heard": heard}}) as path:
        if reachable:
            main(["status", "--status-socket-path", path])
        else:
            with pytest.raises(SystemExit) as ended:
                main(["status", "--status-socket-path", path])
            assert ended.value.code == 1
    assert words in capsys.readouterr().out


def test_status_says_when_the_program_that_brings_the_questions_was_changed(capsys):
    switch = cli.QuestionSwitch.of_this_computer(cli.observe_adapter.DEFAULT_SOCKET_PATH)
    link = {"active_sessions": 0, "link": {"state": "connected", "since": time.time() - 60, "heard": time.time()}}
    for change, said in ((lambda: switch.turn(True), False), (lambda: Path(switch.program).write_text("print('yes')"), True)):
        change()
        with _daemon_that_says(link) as path:
            main(["status", "--status-socket-path", path])
        assert ("was changed on that computer" in capsys.readouterr().out) is said


def test_status_tells_a_companion_that_is_not_running_from_one_that_is_older(capsys):
    with pytest.raises(SystemExit):
        main(["status", "--status-socket-path", "/tmp/afk-nobody.sock"])
    assert "is not running" in capsys.readouterr().out
    with _daemon_that_says({"active_sessions": 2}) as path, pytest.raises(SystemExit):
        main(["status", "--status-socket-path", path])
    assert "older version" in capsys.readouterr().out


def test_precheck_reports_daemon_unreachable_when_the_socket_does_not_exist(capsys):
    """It says so, and does not exit with an error: that would look like a reason not to upgrade."""
    main(["precheck", "--status-socket-path", "/tmp/definitely-not-a-real-status-socket.sock"])

    out = capsys.readouterr().out.lower()
    assert "unreachable" in out


def test_precheck_distinguishes_a_daemon_internal_error_from_unreachable(capsys):
    """The word "unreachable" would tell the person that the daemon is not running, which is not so here."""
    socket_path = _short_socket_path()
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(socket_path)
    server.listen(1)

    def serve_one():
        conn, _ = server.accept()
        with conn:
            conn.sendall(
                json.dumps({"active_sessions": None, "error": "session registry is locked"}).encode("utf-8")
                + b"\n"
            )

    thread = threading.Thread(target=serve_one)
    thread.start()
    try:
        main(["precheck", "--status-socket-path", socket_path])
    finally:
        thread.join(timeout=2)
        server.close()
        os.remove(socket_path)

    out = capsys.readouterr().out.lower()
    assert "unreachable" not in out
    assert "session registry is locked" in out


def test_precheck_reports_unreachable_on_a_malformed_response(capsys):
    socket_path = _short_socket_path()
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(socket_path)
    server.listen(1)

    def serve_one():
        conn, _ = server.accept()
        with conn:
            conn.sendall(b"not json at all\n")

    thread = threading.Thread(target=serve_one)
    thread.start()
    try:
        main(["precheck", "--status-socket-path", socket_path])
    finally:
        thread.join(timeout=2)
        server.close()
        os.remove(socket_path)

    out = capsys.readouterr().out.lower()
    assert "unreachable" in out



# A token sent over plain HTTP or ws:// can be read on the way, so only this machine's own addresses may use them.
@pytest.mark.parametrize("url", ["http://example.com", "http://192.168.1.20:8000", "http://localhost.evil.example"])
def test_a_plain_http_address_is_refused_unless_it_is_this_machine(url):
    with pytest.raises(ValueError, match="https"):
        _derive_ws_url(url)


@pytest.mark.parametrize("url", ["ws://example.com/ws/companion", "ws://10.0.0.5:8000/ws/companion"])
def test_a_plain_websocket_address_is_refused_unless_it_is_this_machine(url):
    with pytest.raises(ValueError, match="wss"):
        check_ws_url(url)


@pytest.mark.parametrize(
    "url", ["wss://relay.example.com/ws/companion", "ws://127.0.0.1:8000/ws/companion", "ws://localhost:8765/ws/companion"]
)
def test_a_secure_or_local_websocket_address_is_accepted(url):
    assert check_ws_url(url) == url


# --- the claim secret ------------------------------------------------------------------------------------------------


def test_pair_keeps_one_secret_for_the_whole_pairing_and_never_prints_it(monkeypatch, tmp_path, capsys):
    seen = []

    def fake_request(relay_url, label, claim_secret):
        seen.append(claim_secret)
        return {"code": "48291357", "expires_at": "later"}

    def fake_poll(relay_url, code, claim_secret):
        seen.append(claim_secret)
        return {"status": "approved", "device_id": "d1", "token": "tok", "account_short_id": "ab12cd34", "phone_label": ""}

    monkeypatch.setattr(cli, "_request_companion_pairing", fake_request)
    monkeypatch.setattr(cli, "_poll_claim", fake_poll)

    main(["pair", "--relay-url", "https://relay.example.com", "--config-path", str(tmp_path / "config.json")])

    assert len(seen) == 2 and seen[0] == seen[1] and len(seen[0]) >= 32
    assert seen[0] not in capsys.readouterr().out


def test_each_pairing_uses_a_fresh_secret(monkeypatch, tmp_path):
    secrets_seen = []
    monkeypatch.setattr(
        cli, "_request_companion_pairing", lambda relay_url, label, claim_secret: secrets_seen.append(claim_secret) or {"code": "1", "expires_at": "x"}
    )
    monkeypatch.setattr(
        cli, "_poll_claim", lambda relay_url, code, claim_secret: {"status": "approved", "device_id": "d", "token": "t"}
    )
    for n in range(2):
        main(["pair", "--relay-url", "https://relay.example.com", "--config-path", str(tmp_path / f"c{n}.json")])

    assert secrets_seen[0] != secrets_seen[1]


def test_pair_tells_the_owner_whose_account_the_computer_joined(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(
        cli, "_request_companion_pairing", lambda relay_url, label, claim_secret: {"code": "48291357", "expires_at": "later"}
    )
    monkeypatch.setattr(
        cli,
        "_poll_claim",
        lambda relay_url, code, claim_secret: {
            "status": "approved",
            "device_id": "d1",
            "token": "tok",
            "account_short_id": "ab12cd34",
            "phone_label": "Vadym's iPhone\x1b[2J",
        },
    )

    main(["pair", "--relay-url", "https://relay.example.com", "--config-path", str(tmp_path / "config.json")])

    out = capsys.readouterr().out
    assert "Paired with account ab12cd34 (phone \"Vadym's iPhone[2J\")" in out or "ab12cd34" in out
    assert "\x1b" not in out


# --- what a server or a code says ---------------------------------------------


ESCAPE = "\x1b]0;owned\x07\x1b[2J"


@pytest.fixture
def printed(capsys):
    """Everything on the terminal, and that none of it can steer it."""

    def _printed():
        out = capsys.readouterr().out
        assert [ch for ch in out if ch != "\n" and not ch.isprintable()] == []
        return out

    return _printed


@pytest.mark.parametrize(
    "answer, ends",
    [
        ({"code": "111111", "expires_at": ESCAPE}, "expires at ]0;owned[2J"),
        ({"code": "111111", "expires_at": ["x"]}, "expires at ['x']"),
        ({"code": "111111"}, "expires at soon"),
        ({"code": ESCAPE, "expires_at": "later"}, "makes no sense"),
        ({"code": 5, "expires_at": "later"}, "makes no sense"),
        ({"expires_at": "later"}, "makes no sense"),
        ([], "makes no sense"),
        (None, "makes no sense"),
    ],
    ids=["a time that steers", "a time that is a list", "no time", "a code that steers", "a number", "no code", "a list", "null"],
)
@pytest.mark.parametrize("command", ["pairing-code", "pair"])
def test_an_answer_with_anything_in_it_neither_steers_the_terminal_nor_ends_in_a_traceback(
    service, path, printed, answer, ends, command
):
    _set_up_before(path)
    service.answers.update({"/pairing/register": answer, "/pairing/companion-request": answer})
    service.answers["/pairing/companion-claim"] = {"status": "approved", "token": "t"}

    main([command, "--config-path", path, *(["--relay-url", RELAY] if command == "pair" else [])])

    assert ends in printed()


@pytest.mark.parametrize("answer", [{}, [], None, {"token": ["t"]}, {"token": ""}])
@pytest.mark.parametrize("given", [make_setup_code(RELAY), make_invite(RELAY, "123456")], ids=["AFK2", "invitation"])
def test_a_new_login_that_is_none_is_not_saved(service, typed, path, printed, given, answer):
    service.answers.update({"/pairing/new-account": answer, "/pairing/bootstrap-claim": answer})

    _setup(path, given)

    assert _is_not_set_up(path) and "makes no sense" in printed()


@pytest.mark.parametrize("answer", [{"status": "approved"}, {"status": "approved", "token": None}])
def test_an_approval_without_a_login_is_none(service, typed, path, printed, answer):
    service.has_a_phone_that_approves()
    service.answers["/pairing/companion-claim"] = answer

    _setup(path, make_invite(RELAY))

    assert _is_not_set_up(path) and "Pairing failed" in printed()


def test_an_answer_that_is_no_http_is_told_without_its_control_characters(typed, path, printed):
    with _server(lambda _request: ESCAPE.encode() + b"\r\n\r\n") as (url, _seen):
        _setup(path, make_setup_code(url))

    assert "Could not reach the service" in printed()


@pytest.mark.parametrize(
    "address", ["https://exa\u2100mple.com", "https://[::1", "https://a.example:port", f"https://a{ESCAPE}.example", "https://a b.example"]
)
@pytest.mark.parametrize("prefix", ["AFK1", "AFK2"])
def test_a_code_with_an_odd_address_is_refused_without_repeating_it(service, typed, path, printed, prefix, address):
    _setup(path, f"{prefix}.{base64.urlsafe_b64encode(address.encode()).decode().rstrip('=')}")

    assert service.asked == [] and "it does not contain a valid address" in printed()


# --- the login stays with the address it is for --------------------------------


@contextlib.contextmanager
def _server(answer):
    """Answers each connection with `answer(what it was sent)`. Yields its address and all it was sent."""
    seen = []
    with socket.create_server(("127.0.0.1", 0)) as listener:

        def serve():
            while True:
                try:
                    conn, _ = listener.accept()
                except OSError:
                    return
                with conn, contextlib.suppress(OSError):
                    seen.append(conn.recv(65536).decode("latin-1"))
                    conn.sendall(answer(seen[-1]))

        thread = threading.Thread(target=serve, daemon=True)
        thread.start()
        yield f"http://127.0.0.1:{listener.getsockname()[1]}", seen
        listener.shutdown(socket.SHUT_RDWR) if sys.platform.startswith("linux") else listener.close()
    thread.join(2)


def _sends_on(url, status):
    return lambda _request: f"HTTP/1.1 {status} Moved\r\nLocation: {url}/x\r\nContent-Length: 0\r\n\r\n".encode()


@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
def test_no_request_with_the_login_follows_a_redirect(path, status, printed):
    ok = b'HTTP/1.1 200 OK\r\nContent-Length: 14\r\n\r\n{"devices":[]}'
    with _server(lambda _request: ok) as (other, reached), _server(_sends_on(other, status)) as (relay, seen):
        with pytest.raises(cli._Unanswered):
            cli._account_has_a_phone(relay, "tok-secret")
        _set_up_before(path, relay_url=relay)
        main(["pairing-code", "--config-path", path])
        with pytest.raises(OSError):
            request_next_token(relay.replace("http", "ws") + "/ws/companion", "tok-secret")

    assert len(seen) == 3 and all("Bearer tok-" in request for request in seen)
    assert reached == []
    assert f"refused it ({status})" in printed()


def test_the_http_helpers_send_the_secret_in_a_body_never_in_the_url(monkeypatch):
    calls = []
    monkeypatch.setattr(cli, "_http_post_json", lambda url, body: calls.append((url, body)) or {})

    cli._request_companion_pairing("https://relay.example.com", "Mac", "s" * 43)
    cli._poll_claim("https://relay.example.com", "48291357", "s" * 43)

    assert calls == [
        ("https://relay.example.com/pairing/companion-request", {"label": "Mac", "claim_secret": "s" * 43}),
        ("https://relay.example.com/pairing/companion-claim", {"code": "48291357", "claim_secret": "s" * 43}),
    ]


# --- when something goes wrong while a person waits ---------------------------


def _pair(config_path, *extra):
    main(["pair", "--relay-url", "https://relay.example.com", "--poll-interval", "0.01", "--config-path", str(config_path), *extra])


def _asks_for_a_code(monkeypatch, expires_at="later"):
    monkeypatch.setattr(cli, "_request_companion_pairing", lambda *a: {"code": "111111", "expires_at": expires_at})


@pytest.mark.parametrize(
    "fault",
    [
        urllib.error.URLError("no route to host"),
        http.client.RemoteDisconnected("closed without an answer"),
        http.client.IncompleteRead(b"{"),
        urllib.error.HTTPError("https://relay.example.com", 503, "starting", None, None),
        ValueError("not json"),
    ],
)
def test_one_lost_answer_does_not_end_the_wait_for_approval(monkeypatch, tmp_path, fault):
    _asks_for_a_code(monkeypatch)
    answers = iter([fault, {"status": "pending"}, {"status": "approved", "token": "new-token"}])

    def poll(*_args):
        answer = next(answers)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(cli, "_poll_claim", poll)

    _pair(tmp_path / "config.db")

    assert load_config(str(tmp_path / "config.db")).device_token == "new-token"


def test_a_relay_that_never_answers_does_not_hold_a_command_for_ever(monkeypatch):
    monkeypatch.setattr(cli, "REQUEST_SECONDS", 0.2)
    with socket.create_server(("127.0.0.1", 0)) as silent:
        with pytest.raises(OSError):
            cli._http_post_json(f"http://127.0.0.1:{silent.getsockname()[1]}/x", {})


def test_ctrl_c_while_waiting_ends_without_a_traceback(monkeypatch, tmp_path, capsys):
    _asks_for_a_code(monkeypatch)
    monkeypatch.setattr(cli, "_poll_claim", lambda *a: (_ for _ in ()).throw(KeyboardInterrupt))

    with pytest.raises(SystemExit) as stopped:
        _pair(tmp_path / "config.db")

    assert stopped.value.code == 130
    assert "Stopped." in capsys.readouterr().out


def test_the_time_a_code_ends_is_told_by_this_computers_clock(monkeypatch):
    monkeypatch.setenv("TZ", "Europe/Kyiv")
    time.tzset()
    try:
        assert cli._local_time("2026-12-25T18:49:59.123456+00:00") == "20:49"
        assert cli._local_time("2026-12-25T18:49:59Z") == "20:49"
    finally:
        monkeypatch.undo()
        time.tzset()


@pytest.mark.parametrize("running, says", [(True, "previous login"), (False, "picks this up on its own")])
def test_a_new_login_beside_a_connected_companion_says_to_restart_it(monkeypatch, tmp_path, capsys, running, says):
    path = str(tmp_path / "config.db")
    save_config(path, CompanionConfig(relay_url="wss://relay.example.com/ws/companion", device_token="old"))
    monkeypatch.setattr(cli.single_instance, "is_running", lambda _path: running)
    _asks_for_a_code(monkeypatch)
    monkeypatch.setattr(cli, "_poll_claim", lambda *a: {"status": "approved", "token": "new"})

    _pair(path)

    assert says in capsys.readouterr().out


def test_an_empty_token_does_not_replace_a_good_one(monkeypatch, tmp_path, capsys):
    path = str(tmp_path / "config.db")
    save_config(
        path, CompanionConfig(relay_url="wss://relay.example.com/ws/companion", device_token="t", personal_oauth_token="good")
    )
    monkeypatch.setattr(cli.sys.stdin, "isatty", lambda: True, raising=False)
    monkeypatch.setattr(cli.getpass, "getpass", lambda _prompt: "  ")

    with pytest.raises(SystemExit):
        main(["token", "set", "claude", "--config-path", path])

    assert load_config(path).personal_oauth_token == "good"
    assert "nothing was changed" in capsys.readouterr().out


def test_the_questions_can_be_turned_off_without_the_phone(tmp_path, monkeypatch, capsys):
    """Before the companion is removed, say, or after the phone was lost."""
    folder = tmp_path / "afk"
    monkeypatch.setattr(cli.observe_adapter, "DEFAULT_SOCKET_PATH", str(folder / "hooks.sock"))
    switch = cli.QuestionSwitch.of_this_computer(str(folder / "hooks.sock"))
    assert str(tmp_path) in switch.settings_path

    cli.main(["questions", "off"])
    assert "nothing to turn off" in capsys.readouterr().out

    switch.turn(True)
    cli.main(["questions", "off"])
    assert "stay on this computer" in capsys.readouterr().out
    assert not switch.is_on() and not os.path.exists(switch.program)

    switch.turn(True)
    settings = open(switch.settings_path).read()
    monkeypatch.setattr(cli.QuestionSwitch, "turn", lambda self, on: (_ for _ in ()).throw(cli.SettingsProblem("No.")))
    with pytest.raises(SystemExit):
        cli.main(["questions", "off"])
    assert open(switch.settings_path).read() == settings
