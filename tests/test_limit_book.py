"""What is known of each account's limits (limit_book.py), and the sessions they stopped (stops.py)."""
from __future__ import annotations

import pytest

from companion import stops as stops_module
from companion.limit_book import ALLOWED, REJECTED, WARNING, LimitBook, Window, family_of, windows_of_reading
from companion.stops import LIMIT, SIGNED_OUT, StopLimit, Stops

NOW = 1_000_000.0
HOUR = 3600.0


class _Clock:
    now = NOW

    def __call__(self):
        return self.now


@pytest.fixture
def clock():
    return _Clock()


@pytest.fixture
def book(clock):
    return LimitBook(clock)


def _window(type_, used, resets_in=HOUR, status=ALLOWED):
    return Window(type_, status, used, None if resets_in is None else NOW + resets_in, NOW)


def test_all_windows_of_a_reading_are_taken():
    """As Claude Code 2.1.357 writes them."""
    raw = {
        "status": "allowed_warning", "resetsAt": 2_000_000, "rateLimitType": "five_hour", "utilization": 0.92,
        "unifiedWindows": {
            "five_hour": {"utilization": 0.92, "resetsAt": 2_000_000, "status": "allowed"},
            "seven_day": {"utilization": 0.4, "resetsAt": 3_000_000, "status": "allowed"},
        },
    }
    data = {"rate_limit_type": "five_hour", "status": WARNING, "utilization": 0.92, "resets_at": 2_000_000, "raw": raw}
    assert {(w.type, w.status, w.used_percent, w.resets_at) for w in windows_of_reading(data, NOW)} == {
        ("five_hour", WARNING, 92.0, 2_000_000.0), ("seven_day", ALLOWED, 40.0, 3_000_000.0),
    }


@pytest.mark.parametrize("raw", [None, {}, {"unifiedWindows": None}, {"unifiedWindows": {"five_hour": 5}}])
def test_a_reading_of_one_window_only(raw):
    data = {"rate_limit_type": "seven_day", "status": REJECTED, "utilization": None, "resets_at": 3_000_000, "raw": raw}
    (window,) = windows_of_reading(data, NOW)
    assert (window.type, window.is_reached, window.used_percent, window.resets_at) == ("seven_day", True, None, 3_000_000.0)


def test_a_reset_time_that_has_passed_is_not_the_one_of_this_window():
    data = {"rate_limit_type": "five_hour", "status": WARNING, "utilization": 0.9, "resets_at": NOW - 5}
    (window,) = windows_of_reading(data, NOW)
    assert window.resets_at is None and not window.is_over(NOW)


def test_a_reading_that_says_nothing():
    assert windows_of_reading({"rate_limit_type": None, "status": None, "raw": None}, NOW) == []
    assert windows_of_reading({"rate_limit_type": "five_hour", "status": "something new"}, NOW) == []


def test_each_account_has_its_own_limits(book):
    book.note("work", [_window("five_hour", 100)])
    assert book.reached("work", None) and not book.reached("home", None) and book.used("home", None) is None


def test_an_account_is_free_when_all_its_reached_limits_have_reset(book, clock):
    book.note("work", [_window("five_hour", 100, HOUR), _window("seven_day", 100, 50 * HOUR, REJECTED)])
    assert book.free_at("work", None) == NOW + 50 * HOUR
    clock.now += 2 * HOUR
    assert [w.type for w in book.reached("work", None)] == ["seven_day"]
    clock.now += 50 * HOUR
    assert book.windows("work") == [] and book.free_at("work", None) is None


def test_a_limit_without_a_time_leaves_the_time_open(book):
    book.note("work", [_window("usage_limit", None, None, REJECTED), _window("five_hour", 100)])
    assert len(book.reached("work", None)) == 2 and book.free_at("work", None) is None


def test_the_limit_of_another_model_does_not_count(book):
    book.note("work", [_window("seven_day_opus", 100), _window("five_hour", 20)])
    assert book.reached("work", "sonnet") == [] and book.used("work", "sonnet") == 20
    assert book.used("work", None) == 20, "the model is not known, and most have no window of their own"
    assert [w.type for w in book.reached("work", "opus")] == ["seven_day_opus"] and book.used("work", "opus") == 100


def test_the_fullest_window_says_how_much_is_used(book):
    book.note("work", [_window("five_hour", 10), _window("seven_day", 99)])
    assert book.used("work", None) == 99


def test_paid_extra_usage_is_not_a_limit(book):
    book.note("work", [_window("overage", 100, HOUR, REJECTED), _window("five_hour", 10)])
    assert book.reached("work", None) == []


@pytest.mark.parametrize("model, family", [
    ("claude-opus-5-6", "opus"), ("claude-sonnet-5", "sonnet"), ("Opus", "opus"), ("claude-haiku-5-5", None), (None, None),
])
def test_families_of_models(model, family):
    assert family_of(model) == family


# --- stops ---


@pytest.fixture
def stops(tmp_path, clock):
    return Stops(str(tmp_path / "r.db"), clock)


FIVE = StopLimit("five_hour", NOW + HOUR)


def test_a_stop_outlives_a_restart(stops, clock):
    stop = stops.note("s1", LIMIT, "claude-2", [FIVE, StopLimit("seven_day", NOW + 9 * HOUR)], "claude-opus-5-6")
    again = Stops(stops.path, clock).of_session("s1")
    assert again == stop and again.resets_at == NOW + 9 * HOUR and again.model == "claude-opus-5-6"
    assert Stops(stops.path + "-none").all() == []


def test_being_refused_again_is_the_same_stop(stops, clock):
    first = stops.note("s1", LIMIT, "claude", [FIVE])
    clock.now += 60
    later = stops.note("s1", LIMIT, "claude", [StopLimit("five_hour", NOW + 2 * HOUR)])
    assert later.id == first.id and later.at == NOW + 60 and later.resets_at == NOW + 2 * HOUR
    assert stops.note("s1", SIGNED_OUT, "claude", []).id != first.id
    assert len(stops.all()) == 1


def test_a_stop_after_a_handover_is_a_new_one(stops):
    first = stops.note("s1", LIMIT, "claude", [FIVE])
    stops.hand_over(first.id, "s2", "claude-2")
    assert stops.handed_over_to("s2").id == first.id
    assert stops.note("s1", LIMIT, "claude", [FIVE]).id != first.id


def test_a_refused_handover_frees_the_stop(stops):
    stop = stops.note("s1", LIMIT, "claude", [FIVE])
    stops.hand_over(stop.id, "s2", "claude-2")
    stops.accept(stop.id)
    assert stops.get(stop.id).accepted
    stops.release(stop.id)
    assert (stops.get(stop.id).handed_to, stops.get(stop.id).accepted) == (None, False)


def test_a_session_that_goes_on_has_no_stop(stops):
    stop = stops.note("s1", LIMIT, "claude", [FIVE])
    stops.dismiss(stop.id)
    assert stops.get(stop.id).dismissed
    assert stops.close("s1") is True and stops.close("s1") is False and stops.get(stop.id) is None


def test_no_time_when_one_limit_did_not_say(stops):
    assert stops.note("s1", LIMIT, "claude", [FIVE, StopLimit("usage_limit", None)]).resets_at is None
    assert stops.note("s2", SIGNED_OUT, "claude", []).resets_at is None
    assert stops_module.LIMIT != stops_module.SIGNED_OUT
