"""A computer that was removed from its account can be set up again, and the service that is already running carries on
with the new login. One whose login another computer uses too leaves it to that one. Real relay, real daemon, real
commands."""
from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import socket
import threading

import pytest
import uvicorn
import websockets

import companion.daemon as daemon_module
from companion import cli, e2ee, single_instance
from companion.adapters.observe_adapter import ObserveAdapter
from companion.config import CompanionConfig, load_config, save_config, update_config_field
from companion.daemon import CompanionDaemon
from companion.invite import make_invite
from relay import auth, pairing
from relay.app import create_app


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


async def _until(condition, seconds: float = 5.0) -> None:
    async with asyncio.timeout(seconds):
        while not condition():
            await asyncio.sleep(0.01)


@pytest.fixture
async def relay(pg_url):
    app = create_app(pg_url)
    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    serving = asyncio.create_task(server.serve())
    await _until(lambda: server.started)
    yield app, port
    server.should_exit = True
    await serving


@pytest.fixture
async def paired(relay, tmp_path, monkeypatch):
    """A running daemon for a paired computer, its config path, its device id and its account's phone."""
    monkeypatch.setattr(daemon_module, "NEW_LOGIN_POLL_SECONDS", 0.02)
    app, port = relay
    computer_id, token = auth.create_device(app.state.db, "companion")
    account_id = auth.authenticate(app.state.db, token).account_id
    phone_id, _ = auth.create_device(app.state.db, "phone", account_id=account_id)
    path = str(tmp_path / "session_registry.db")
    save_config(
        path,
        CompanionConfig(
            relay_url=f"ws://127.0.0.1:{port}/ws/companion", device_token=token,
            reconnect_initial_delay=0.01, reconnect_max_delay=0.02,
            e2ee_phones={phone_id: e2ee.b64encode(e2ee.generate_keypair().public)},
        ),
    )
    daemon = CompanionDaemon(
        load_config(path), config_path=path,
        observe_adapter=ObserveAdapter(projects_dir=str(tmp_path / "projects")),
        recents_path=str(tmp_path / "recents.json"),
    )
    running = asyncio.create_task(daemon.run())
    await _until(lambda: computer_id in app.state.registry.connected_companion_ids())
    yield daemon, path, computer_id, phone_id
    daemon.stop()
    await asyncio.wait_for(running, timeout=5)


def _remove(app, computer_id: str, phone_id: str) -> None:
    account_id = app.state.db.query_one("SELECT account_id FROM devices WHERE device_id = ?", (phone_id,))["account_id"]
    assert auth.revoke_device(app.state.db, computer_id, account_id, phone_id)


async def test_a_removed_computer_leaves_the_relay_alone_and_says_what_to_do(relay, paired, caplog):
    app, _port = relay
    daemon, _path, computer_id, phone_id = paired
    with caplog.at_level(logging.WARNING, logger="companion.daemon"):
        _remove(app, computer_id, phone_id)
        await _until(lambda: daemon.state == "login_refused")
    attempts = daemon.connect_attempts

    await asyncio.sleep(0.5)

    assert daemon.connect_attempts == attempts
    told = [r.getMessage() for r in caplog.records if "removed from its account" in r.getMessage()]
    assert len(told) == 1 and "afk-agents setup" in told[0]


async def test_the_refused_login_is_offered_again_now_and_then_in_case_the_relay_was_wrong(relay, paired, monkeypatch):
    app, _port = relay
    daemon, _path, computer_id, phone_id = paired
    monkeypatch.setattr(daemon_module, "REFUSED_LOGIN_RETRY_SECONDS", 0.3)
    _remove(app, computer_id, phone_id)
    await _until(lambda: daemon.state == "login_refused")

    app.state.db.execute("UPDATE devices SET revoked_at = NULL WHERE device_id = ?", (computer_id,))

    await _until(lambda: computer_id in app.state.registry.connected_companion_ids())


async def test_setup_pairs_a_removed_computer_again_and_the_running_service_connects_sealed_as_the_new_one(
    relay, paired, monkeypatch, capsys
):
    app, port = relay
    daemon, path, computer_id, phone_id = paired
    keys_before = daemon.keyring.public_key
    _remove(app, computer_id, phone_id)
    await _until(lambda: daemon.state == "login_refused")
    # Something that had not been confirmed when the login ended.
    daemon.event_outbox.add(
        {"session_id": "s-old", "event_id": 0, "type": "content", "timestamp": "now", "data": {"sealed": {"v": 1, "n": "AA", "c": "AA", "e": 1}}}
    )

    # The person says that the phone is still in the account, and approves the computer on it once its code is shown.
    monkeypatch.setattr("builtins.input", lambda _prompt: "y")
    monkeypatch.setattr(cli, "DEFAULT_PAIR_POLL_INTERVAL_SECONDS", 0.05)
    request = cli._request_companion_pairing

    def request_then_approve(*args):
        result = request(*args)
        threading.Timer(
            0.1, pairing.approve_companion_request, (app.state.db, result["code"], phone_id, "10.0.0.1")
        ).start()
        return result

    monkeypatch.setattr(cli, "_request_companion_pairing", request_then_approve)
    # No address given: the one it was paired with is known.
    await asyncio.to_thread(cli.main, ["setup", "--config-path", path])

    out = capsys.readouterr().out
    assert "This computer was removed from its account." in out and "Paired with account" in out
    await _until(lambda: app.state.registry.connected_companion_ids())
    (new_id,) = app.state.registry.connected_companion_ids()
    assert new_id != computer_id
    assert daemon.state == "connected" and daemon.config.device_token == load_config(path).device_token
    # Phones pair with the key setup showed, not the one of the login before.
    assert daemon.keyring.public_key != keys_before
    assert daemon.keyring.computer_id == new_id
    # What was sealed for the account before is not sent to this one.
    await asyncio.sleep(0.2)
    stored = app.state.db.query_all("SELECT DISTINCT session_id FROM replay_events")
    assert "s-old" not in {row["session_id"] for row in stored}


async def test_setup_after_the_account_was_deleted_makes_a_new_one_and_the_running_service_connects_to_it(
    relay, paired, monkeypatch, capsys
):
    """What happens to an account that had no phone for a week. The computer asks nothing and needs no address."""
    app, _port = relay
    daemon, path, computer_id, _phone_id = paired
    account_id = auth.authenticate(app.state.db, daemon.config.device_token).account_id
    update_config_field(path, e2ee_phones={})
    monkeypatch.setattr("builtins.input", lambda prompt: pytest.fail(f"asked: {prompt}"))
    auth.delete_account(app.state.db, account_id)
    await app.state.gateway.disconnect_devices([computer_id])
    await _until(lambda: daemon.state == "login_refused")

    await asyncio.to_thread(cli.main, ["setup", "--config-path", path])

    out = capsys.readouterr().out
    assert "Accounts without a phone are deleted after 7 days" in out and e2ee.PAIRING_PREFIX in out
    await _until(lambda: app.state.registry.connected_companion_ids())
    (new_id,) = app.state.registry.connected_companion_ids()
    assert new_id != computer_id and daemon.config.device_token == load_config(path).device_token


async def test_a_second_computer_set_up_as_if_it_were_the_first_says_that_its_service_has_to_restart(
    relay, paired, monkeypatch, capsys
):
    """Its login still works, so the running service has no reason to look for another."""
    app, port = relay
    _daemon, path, computer_id, phone_id = paired
    assert auth.revoke_device(
        app.state.db, phone_id, auth.authenticate(app.state.db, load_config(path).device_token).account_id, phone_id
    )
    lock = single_instance.hold(path, wait=False)
    code = pairing.create_bootstrap_code(app.state.db, None).code
    try:
        await asyncio.to_thread(
            cli.main, ["setup", "--invite", make_invite(f"http://127.0.0.1:{port}", code), "--config-path", path]
        )
    finally:
        lock.close()

    assert auth.authenticate(app.state.db, load_config(path).device_token).device_id != computer_id
    assert "previous login. Restart it" in capsys.readouterr().out


async def test_pairing_code_on_a_removed_computer_points_to_setup(relay, paired, capsys):
    app, _port = relay
    _daemon, path, computer_id, phone_id = paired
    _remove(app, computer_id, phone_id)

    await asyncio.to_thread(cli.main, ["pairing-code", "--config-path", path])

    out = capsys.readouterr().out
    assert "removed from its account" in out and "Run `afk-agents setup`" in out


@contextlib.asynccontextmanager
async def _copy_of(daemon):
    """Another computer with this one's login."""
    async with websockets.connect(daemon.config.relay_url, close_timeout=0.1) as ws:
        await ws.send(json.dumps({"token": daemon.config.device_token, "version": daemon_module.COMPANION_VERSION}))
        assert json.loads(await ws.recv())["type"] == "ack"
        yield ws


async def test_a_computer_leaves_a_login_that_another_one_uses_too_and_says_so(paired, monkeypatch, caplog):
    daemon, _path, _computer_id, _phone_id = paired
    with caplog.at_level(logging.WARNING, logger="companion.daemon"):
        async with _copy_of(daemon) as other:
            await _until(lambda: daemon.state == "login_shared")
            attempts = daemon.connect_attempts
            await asyncio.sleep(0.3)  # the ordinary pause is a hundredth of a second

            assert (daemon.state, daemon.connect_attempts) == ("login_shared", attempts)
            assert other.open
    [told] = [r.getMessage() for r in caplog.records if "computer's login" in r.getMessage()]
    assert "afk-agents setup" in told


async def test_it_looks_again_after_a_while_and_less_often_each_time(paired):
    daemon, _path, _computer_id, _phone_id = paired
    daemon._shared_login_retry = 0.1
    async with _copy_of(daemon):
        await _until(lambda: daemon.state == "login_shared")
        await _until(lambda: daemon.state == "connected")
    assert daemon._shared_login_retry == 0.2


async def test_a_connection_that_lasted_is_taken_back_at_once(paired, monkeypatch):
    daemon, _path, _computer_id, _phone_id = paired
    monkeypatch.setattr(daemon_module, "SHORT_CONNECTION_SECONDS", 0.0)
    attempts = daemon.connect_attempts
    async with _copy_of(daemon):
        await _until(lambda: daemon.connect_attempts > attempts and daemon.state == "connected")
