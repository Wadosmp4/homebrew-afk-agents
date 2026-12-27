import pytest

from companion.invite import PREFIX, Invite, looks_like_invite, make_invite, make_setup_code, parse_invite


def test_an_invitation_round_trips_with_and_without_a_code():
    assert parse_invite(make_invite("https://relay.example.com", "123456")) == Invite("https://relay.example.com", "123456")
    assert parse_invite(make_invite("https://relay.example.com")) == Invite("https://relay.example.com", None)


# The app makes the same strings (mobile/lib/invite.ts), and its tests have the same examples.
@pytest.mark.parametrize(
    "address, code",
    [
        ("https://relay.example.com", "AFK2.cmVsYXkuZXhhbXBsZS5jb20"),
        ("http://127.0.0.1:8787", "AFK2.aHR0cDovLzEyNy4wLjAuMTo4Nzg3"),
    ],
)
def test_the_apps_first_code_carries_an_address_and_asks_for_a_new_account(address, code):
    assert make_setup_code(address) == make_setup_code(address + "/") == code
    assert parse_invite(f" {code}\n") == Invite(address, None, new_account=True)


def test_an_invitation_does_not_ask_for_a_new_account():
    assert not parse_invite(make_invite("https://relay.example.com")).new_account
    assert not parse_invite(make_invite("https://relay.example.com", "1")).new_account


def test_the_address_is_not_readable_in_the_invitation():
    assert "relay.example.com" not in make_invite("https://relay.example.com", "123456")


def test_surrounding_whitespace_from_pasting_is_ignored():
    assert parse_invite("  " + make_invite("https://relay.example.com", "1") + "\n").code == "1"


@pytest.mark.parametrize(
    "text",
    [
        "", "123456", "AFK1", "AFK1.", "AFK1.@@@", "AFK1.aaa.bbb.ccc",
        "AFK2", "AFK2.", "AFK2.@@@", "AFK2.cmVsYXkuZXhhbXBsZS5jb20.123456", "AFK3.cmVsYXkuZXhhbXBsZS5jb20",
        # An address without its scheme is an AFK2 thing.
        "AFK1.cmVsYXkuZXhhbXBsZS5jb20",
    ],
)
def test_anything_else_is_refused(text):
    with pytest.raises(ValueError):
        parse_invite(text)


@pytest.mark.parametrize("make", [make_invite, make_setup_code])
def test_only_secure_addresses_are_accepted_except_for_local_development(make):
    with pytest.raises(ValueError):
        make("http://relay.example.com")
    assert make("http://localhost:8787")
    assert make("http://127.0.0.1:8787")


@pytest.mark.parametrize("make", [make_invite, make_setup_code])
def test_an_address_with_embedded_credentials_is_refused(make):
    with pytest.raises(ValueError):
        make("https://user:pass@relay.example.com")


def test_looks_like_invite():
    assert looks_like_invite(make_invite("https://relay.example.com"))
    assert looks_like_invite(make_setup_code("https://relay.example.com"))
    assert not looks_like_invite("123456")
    assert PREFIX == "AFK1"
