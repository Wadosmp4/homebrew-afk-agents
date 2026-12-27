"""A computer that changed its network or slept finds out about its dead connection in seconds."""
from __future__ import annotations

import asyncio
import time

import pytest

from companion import daemon as daemon_module
from companion import link_watch
from companion.link_watch import LinkWatch, current_route
from companion.tests.test_daemon import _wait_until
from companion.tests.test_kept_across_a_restart_sealed import Computer
from companion.tests.test_sealed_delivery import Tunnel, _free_port, _start_server, _stop_server
from relay import auth
from relay.app import create_app


class Machine:
    def __init__(self):
        self.route, self.wall, self.steady = ("10.0.0.5", None), 1000.0, 50.0
        self.watch = LinkWatch(lambda: self.route, lambda: self.wall, lambda: self.steady)

    def passes(self, seconds: float, asleep: float = 0.0) -> None:
        self.wall += seconds + asleep
        self.steady += seconds


def test_another_address_and_sleep_are_noticed_once_and_time_passing_is_not():
    machine = Machine()
    machine.passes(2)
    assert machine.watch.look() is None
    machine.route = ("192.168.1.7", None)
    assert [machine.watch.look(), machine.watch.look()] == ["moved", None]
    machine.passes(2, asleep=600)
    assert [machine.watch.look(), machine.watch.look()] == ["slept", None]


def test_losing_the_network_is_nothing_yet_and_getting_one_back_is():
    machine = Machine()
    machine.route = (None, None)
    assert machine.watch.look() is None and not machine.watch.has_network
    # The same address again: what was connected may have been given up by the other side meanwhile.
    machine.route = ("10.0.0.5", None)
    assert machine.watch.look() == "moved" and machine.watch.has_network


def test_the_route_is_asked_for_without_sending_or_failing():
    began = time.monotonic()
    assert len(current_route()) == 2
    assert time.monotonic() - began < 0.5


@pytest.fixture
async def computer(tmp_path, pg_url, monkeypatch):
    """A connected computer behind a network that can swallow everything, and what its watch says next."""
    monkeypatch.setattr(link_watch, "LOOK_SECONDS", 0.05)
    monkeypatch.setattr(daemon_module, "LINK_ANSWER_SECONDS", 0.3)
    app = create_app(pg_url)
    computer_id, token = auth.bootstrap_companion_device(app.state.db)
    port = _free_port()
    server = await _start_server(app, port)
    tunnel = Tunnel(port)
    await tunnel.start()
    this = Computer(tmp_path, tunnel.port, token)
    await this.start()
    news: list[str] = []
    this.daemon.link_watch.look = lambda: news.pop(0) if news else None
    yield this, tunnel, news
    await this.stop()
    await tunnel.stop()
    await _stop_server(server)


async def test_after_a_move_a_new_connection_is_made_at_once(computer):
    this, _tunnel, news = computer
    attempts = this.daemon.connect_attempts
    news.append("moved")
    await _wait_until(lambda: this.daemon.connect_attempts > attempts and this.daemon.state == "connected", timeout=4)


async def test_after_sleep_a_connection_that_answers_is_kept_and_a_dead_one_replaced(computer):
    this, tunnel, news = computer
    attempts = this.daemon.connect_attempts
    news.append("slept")
    await asyncio.sleep(0.6)
    assert (this.daemon.state, this.daemon.connect_attempts) == ("connected", attempts)

    tunnel.swallow = True
    news.append("slept")
    await _wait_until(lambda: this.daemon.state != "connected", timeout=4)
    tunnel.cut()
    await _wait_until(lambda: this.daemon.state == "connected", timeout=4)


async def test_the_pause_between_two_tries_ends_with_the_network(tmp_path, monkeypatch):
    monkeypatch.setattr(link_watch, "LOOK_SECONDS", 0.05)
    this = Computer(tmp_path, _free_port(), "token")  # nobody listens there
    await this.start(connected=False)
    await _wait_until(lambda: this.daemon.connect_attempts >= 1)
    this.daemon._backoff = 60
    await asyncio.sleep(0.2)
    attempts = this.daemon.connect_attempts
    news = ["moved"]
    this.daemon.link_watch.look = lambda: news.pop(0) if news else None

    await _wait_until(lambda: this.daemon.connect_attempts > attempts, timeout=1)
    await this.stop()


async def test_no_pause_is_longer_than_ten_seconds_whatever_an_old_config_says(tmp_path):
    this = Computer(tmp_path, _free_port(), "token")
    await this.start(connected=False)
    this.daemon.config.reconnect_max_delay = 30.0  # what every config stored before this has
    this.daemon._backoff = 8.0
    assert this.daemon._next_backoff() == daemon_module.MAX_RECONNECT_SECONDS == 10.0
    await this.stop()
