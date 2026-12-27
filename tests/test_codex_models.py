"""Which models Codex has: what the phone is told, when a Codex is started to ask, and what becomes of a model that is gone."""
from __future__ import annotations

import asyncio
import time

import pytest

pytest.importorskip("openai_codex")

from companion import codex_models
from companion.adapters.codex_adapter import _said
from companion.codex_models import CodexModels, models_of
from companion.tests.test_codex_accounts import _add, computer  # noqa: F401 - fixture
from companion.tests.test_daemon import (
    _wait_until,
    companion_token,  # noqa: F401 - fixture
    phone_token,  # noqa: F401 - fixture
    relay,  # noqa: F401 - fixture
)
from companion.tests.test_login_gate import login_file, phone  # noqa: F401
from companion.tests.test_session_accounts import _start

pytestmark = pytest.mark.asyncio

OFFERED = {
    "default": "Codex Large",
    "offered": [{"id": "codex-large", "name": "Codex Large"}, {"id": "codex-small", "name": "Codex Small"}],
}


async def _listed(phone, account="codex", until=lambda models: True):  # noqa: F811
    """What the phone is told of an account's models, once it is as awaited."""
    await phone.send_action({"kind": "list_agent_accounts"})
    while True:
        accounts = (await phone.until("agent_accounts"))[-1]["data"]["accounts"]
        entry = next(a for a in accounts if a["id"] == account)
        if until(entry["models"]):
            return entry["models"]


async def _turn(phone, session_id, text="hello"):  # noqa: F811
    await phone.say(session_id, text)
    await phone.until("waiting_for_input", "error")


def _sent(computer):  # noqa: F811
    """The model of each turn of the newest session's conversation."""
    return [kwargs["model"] for kwargs in computer.codex.clients[-1].threads[-1].turn_kwargs]


# -- the phone's list ---------------------------------------------------------------------------------------------------


async def test_the_phone_gets_the_list_and_opening_the_sheet_again_starts_no_codex(phone, computer):  # noqa: F811
    assert await _listed(phone, until=bool) == OFFERED

    for _ in range(3):
        assert await _listed(phone) == OFFERED
    await asyncio.sleep(0.2)
    assert computer.codex.asked_for_models == 1


async def test_the_list_is_there_at_once_after_a_restart(phone, computer):  # noqa: F811
    await _listed(phone, until=bool)
    await computer.stop()
    computer.codex.models = None
    await computer.start()

    assert await _listed(phone) == OFFERED


@pytest.mark.parametrize("why", ["another version", "a day later", "another login"])
async def test_the_list_is_asked_for_again(phone, computer, monkeypatch, why):  # noqa: F811
    monkeypatch.setattr(codex_models, "codex_version", lambda: "1")
    account = _add(computer)
    monkeypatch.setattr(type(computer.daemon.accounts), "who", lambda self, account: "me")
    await _listed(phone, account.id, until=bool)
    computer.codex.models = [("codex-next", "Codex Next", False)]
    if why == "another version":
        monkeypatch.setattr(codex_models, "codex_version", lambda: "2")
    elif why == "another login":
        monkeypatch.setattr(type(computer.daemon.accounts), "who", lambda self, account: "you")
    else:
        now = time.time()
        monkeypatch.setattr(codex_models.time, "time", lambda: now + codex_models.KEPT_SECONDS + 1)

    seen = await _listed(phone, account.id, until=lambda models: models != OFFERED)
    if why != "a day later":
        # What another program or person had is not shown meanwhile.
        assert seen is None
    assert (await _listed(phone, account.id, until=lambda m: m is not None and m != OFFERED))["default"] == "Codex Next"


async def test_a_list_that_comes_while_the_kept_one_is_read_stays(phone, computer, monkeypatch):  # noqa: F811
    kept, account = CodexModels(computer.daemon, str(computer.tmp_path / "models.db")), _add(computer)
    reads = iter([0.0, 0.3])
    monkeypatch.setattr(kept, "_read", lambda: time.sleep(next(reads)) or {})
    slow = asyncio.create_task(kept.known(account))
    slower = asyncio.create_task(kept.known(account))
    assert await slow is None
    await kept.learn(account, computer.codex(None))
    await slower

    assert (await kept.known(account)).default == "codex-large"


async def test_a_codex_that_does_not_say_is_not_started_again_and_again(phone, computer):  # noqa: F811
    computer.codex.models = None
    for _ in range(3):
        assert await _listed(phone) is None
    await asyncio.sleep(0.2)
    assert computer.codex.asked_for_models == 1


async def test_a_session_that_starts_brings_the_list(phone, computer):  # noqa: F811
    computer.codex.models = None
    await _listed(phone)
    await _wait_until(lambda: computer.codex.asked_for_models == 1)
    computer.codex.models = [("codex-next", "Codex Next", False)]

    await _start(phone, None, agent="codex")

    assert (await _listed(phone, until=bool))["default"] == "Codex Next"


async def test_the_default_is_the_one_the_person_set(phone, computer):  # noqa: F811
    computer.codex.own_default = "their-own"

    assert (await _listed(phone, until=bool))["default"] == "their-own"


# -- a model that is gone -----------------------------------------------------------------------------------------------


async def test_a_session_does_not_start_on_a_model_codex_does_not_have(phone, computer):  # noqa: F811
    started = await _start(phone, None, agent="codex", model="codex-gone")
    session_id = started["session_id"]
    said = (await phone.until("session_model"))[-1]["data"]

    assert started["data"]["model"] is None
    assert said == {"model": None, "missing_model": "codex-gone"}
    assert computer.codex.clients[-1].thread_start_kwargs[-1]["model"] is None
    assert computer.row(session_id).model is None


@pytest.mark.parametrize("model", ["codex-small", "codex-old", "their-own"])
async def test_a_model_codex_still_runs_is_left_alone(phone, computer, model):  # noqa: F811
    computer.codex.own_default = "their-own"
    session_id = (await _start(phone, None, agent="codex", model=model))["session_id"]
    await _turn(phone, session_id)

    assert _sent(computer) == [model] and computer.row(session_id).model == model


async def test_a_codex_that_does_not_say_which_models_it_has_is_given_what_was_chosen(phone, computer):  # noqa: F811
    computer.codex.models = None
    session_id = (await _start(phone, None, agent="codex", model="codex-any"))["session_id"]
    await _turn(phone, session_id)

    assert _sent(computer) == ["codex-any"]


async def test_a_session_brought_back_after_its_model_is_gone_goes_on_with_the_default(phone, computer):  # noqa: F811
    session_id = (await _start(phone, None, agent="codex", model="codex-small"))["session_id"]
    await _turn(phone, session_id)
    await computer.stop()
    computer.codex.models = [("codex-next", "Codex Next", False)]
    await computer.start()

    await phone.say(session_id, "go on")

    said = (await phone.until("session_model"))[-1]["data"]
    assert said == {"model": None, "missing_model": "codex-small"}
    await phone.until("waiting_for_input")
    # By its name: told nothing, Codex goes on with the model of the turn before.
    assert _sent(computer) == ["codex-next"]
    await _wait_until(lambda: computer.row(session_id).model is None)


async def test_a_change_to_a_model_that_is_gone_is_answered_with_the_default(phone, computer):  # noqa: F811
    session_id = (await _start(phone, None, agent="codex", model="codex-small"))["session_id"]

    await phone.send_action({"kind": "set_session_model", "session_id": session_id, "model": "codex-gone"})

    assert (await phone.until("session_model"))[-1]["data"] == {"model": None, "missing_model": "codex-gone"}
    await _wait_until(lambda: computer.row(session_id).model is None)
    await _turn(phone, session_id)
    assert _sent(computer) == ["codex-large"]


async def test_the_way_back_to_the_default_is_taken(phone, computer):  # noqa: F811
    computer.codex.own_default = "their-own"
    session_id = (await _start(phone, None, agent="codex"))["session_id"]
    await _turn(phone, session_id)
    for model in ("codex-small", None):
        action = {"kind": "set_session_model", "session_id": session_id}
        await phone.send_action({**action, "model": model} if model else action)
        assert (await phone.until("session_model"))[-1]["data"] == {"model": model}
        await _turn(phone, session_id)

    assert _sent(computer) == [None, "codex-small", "their-own"]


# -- what a person reads when one gets through --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("message", "model", "said"),
    [
        (
            '{"detail": "The \'m-1\' model is not supported when using Codex with a ChatGPT account."}',
            "m-1",
            "Codex can't use the model m-1: The 'm-1' model is not supported when using Codex with a ChatGPT account. "
            "Choose another one in the session's menu, or the default.",
        ),
        (
            "unexpected status 404 Not Found: The model `m-1` does not exist or you do not have access to it.,"
            " url: http://host/v1/responses",
            "m-1",
            "Codex can't use the model m-1: unexpected status 404 Not Found: The model `m-1` does not exist or you do not "
            "have access to it. Choose another one in the session's menu, or the default.",
        ),
        ('{"error": {"message": "Something else.", "code": "bad"}}', "m-1", "Something else."),
        ('{"error": {"message": "The model `m-1` is overloaded"}}', None, "The model `m-1` is overloaded"),
        ("Plain words", None, "Plain words"),
        ("[1]", None, "[1]"),
        (None, None, "Codex turn failed"),
    ],
)
async def test_why_a_turn_failed_is_said_in_words(message, model, said):
    assert _said(message, model) == said


async def test_a_client_without_such_a_question_says_nothing():
    assert await models_of(object()) is None
