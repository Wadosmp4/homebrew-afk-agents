"""A chat asks before it goes on with another account (login_gate.py), through the daemon and a real relay."""
from __future__ import annotations

import asyncio
import json

import pytest
from claude_agent_sdk import ResultMessage

from companion import login_identity, session_registry
from companion.adapters.sdk_adapter import SDKAdapter
from companion.tests.test_daemon import (
    CompanionDaemon,
    _FakePhone,
    _write_untouched_for_a_day,
    _fake_codex_adapter,
    _fast_config,
    _simulate_ungraceful_restart,
    _stop_daemon,
    _test_observe_adapter,
    _wait_until,
    companion_token,  # noqa: F401 - fixture
    phone_token,  # noqa: F401 - fixture
    relay,  # noqa: F401 - fixture
)
from companion.tests.test_sdk_adapter import FakeSDKClient

WORK = {"accountUuid": "acc-w", "organizationUuid": "org-w", "emailAddress": "me@work.example", "organizationName": "Orion"}
HOME = {"accountUuid": "acc-h", "organizationUuid": "org-h", "emailAddress": "me@home.example"}
OTHER = {"accountUuid": "acc-o", "organizationUuid": "org-o", "emailAddress": "me@other.example"}


class _Claude(FakeSDKClient):
    """Takes in what it is sent and finishes each turn at once, unless told to stay at work."""

    busy = False

    async def connect(self, prompt=None) -> None:
        self.heard: list = []
        self._listening = asyncio.create_task(self._listen(prompt))

    async def _listen(self, prompt) -> None:
        async for message in prompt:
            self.heard.append(message["message"]["content"])
            if not _Claude.busy:
                self.push(
                    ResultMessage(
                        subtype="success", duration_ms=1, duration_api_ms=1, is_error=False, num_turns=1, session_id="s"
                    )
                )

    async def disconnect(self) -> None:
        await super().disconnect()
        self._listening.cancel()

    async def get_context_usage(self):
        self.asked_for_context = True
        raise RuntimeError("not in this test")


class _Computer:
    """A computer with one login, that can be changed and restarted."""

    def __init__(self, port, token, tmp_path, login_file):
        self.port, self.token, self.tmp_path, self.login_file = port, token, tmp_path, login_file
        self.claudes: list[_Claude] = []
        self.projects = tmp_path / "projects"

    def sign_in(self, login) -> None:
        # Another length each time: two writes can fall into one tick of the file system's clock.
        self._signed_in = getattr(self, "_signed_in", 0) + 1
        self.login_file.write_text(json.dumps({"oauthAccount": login, "n": "x" * self._signed_in}))

    def _client(self, options):
        self.claudes.append(_Claude(options))
        return self.claudes[-1]

    async def start(self) -> None:
        codex, _ = _fake_codex_adapter()
        self.daemon = CompanionDaemon(
            _fast_config(self.port, self.token),
            sdk_adapter=SDKAdapter(client_factory=self._client),
            codex_adapter=codex,
            observe_adapter=_test_observe_adapter(self.tmp_path),
            recents_path=str(self.tmp_path / "recent_projects.json"),
            config_path=str(self.tmp_path / "companion_config.json"),
            session_registry_path=str(self.tmp_path / "session_registry.db"),
        )
        # Without it the watcher can take the app's own chat for one of another program.
        self.daemon.observe_adapter.session_registry_path = self.daemon.session_registry_path
        self.task = asyncio.create_task(self.daemon.run())
        await _wait_until(lambda: self.daemon.state == "connected")

    async def stop(self) -> None:
        # The phone hears that a turn is over before that is on disk, and a real exit lets a write under way finish.
        await _wait_until(lambda: not self.daemon.open_turns._unsaved)
        await _stop_daemon(self.daemon, self.task)

    def write_chat(self, session_id, owner=None, cwd="/private/tmp/some-repo", *, untouched=False) -> None:
        """An `untouched` one is open nowhere, so the watcher passes it over."""
        rows = [{"type": "user", "cwd": cwd, "message": {"role": "user", "content": "hi"}}]
        if owner is not None:
            rows.insert(0, {"type": "session-owner", **{k: owner[k] for k in ("accountUuid", "organizationUuid")}})
        folder = self.projects / "repo"
        folder.mkdir(parents=True, exist_ok=True)
        text = "".join(json.dumps(row) + "\n" for row in rows)
        transcript = folder / f"{session_id}.jsonl"
        _write_untouched_for_a_day(transcript, text) if untouched else transcript.write_text(text)

    def heard(self) -> list:
        return [text for claude in self.claudes for text in claude.heard]

    def row(self, session_id):
        return session_registry.get_session(session_id, self.daemon.session_registry_path)


class _Phone(_FakePhone):
    unasked = frozenset()

    async def until(self, *types, timeout=6.0):
        """The next event of one of these types, and everything before it."""
        seen = []
        while not seen or seen[-1]["type"] not in types:
            seen.append(await self.next_event(timeout))
        return seen

    async def start(self) -> str:
        await self.send_action({"kind": "start_session", "cwd": "/tmp/some-repo"})
        return (await self.until("session_started"))[-1]["session_id"]

    async def say(self, session_id, text, **more) -> None:
        await self.send_action({"kind": "send_message", "session_id": session_id, "text": text, **more})

    async def question(self) -> dict:
        return (await self.until("permission_request"))[-1]

    async def answer(self, question, label, decision="allow") -> None:
        await self.send_action(
            {
                "kind": "respond_to_permission",
                "session_id": question["session_id"],
                "request_id": question["data"]["request_id"],
                "decision": decision,
                "message": label,
            }
        )

    async def silent(self, seconds=0.25) -> list:
        """What comes in that time, without the readings nobody waits for."""
        seen = []
        while True:
            try:
                seen.append(await self.next_event(seconds))
            except asyncio.TimeoutError:
                # The watcher finds the transcript a test wrote, and says so at a time of its own.
                return [e["type"] for e in seen if e["type"] != "session_started"]


@pytest.fixture
def login_file(tmp_path, monkeypatch):
    path = tmp_path / "claude.json"
    monkeypatch.setattr(login_identity, "DEFAULT_LOGIN_FILE", str(path))
    for name in (*login_identity.OTHER_LOGIN_KEYS, *login_identity.OTHER_PROVIDER_KEYS, "CLAUDE_CONFIG_DIR"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(_Claude, "busy", False)
    return path


@pytest.fixture
async def computer(relay, companion_token, tmp_path, login_file):  # noqa: F811
    _app, port, _db = relay
    it = _Computer(port, companion_token, tmp_path, login_file)
    it.sign_in(WORK)
    await it.start()
    yield it
    await it.stop()


@pytest.fixture
async def phone(computer, phone_token):  # noqa: F811
    it = await _Phone.connect(computer.port, phone_token)
    yield it
    await it.close()


async def _a_chat(phone, computer) -> str:
    """A session on the work account that has been written to and is waiting."""
    session_id = await phone.start()
    await phone.say(session_id, "first")
    await phone.until("waiting_for_input")
    computer.write_chat(session_id, WORK)
    return session_id


async def _at_rest(phone, computer) -> str:
    session_id = await _a_chat(phone, computer)
    computer.claudes[-1]._listening.cancel()
    await _simulate_ungraceful_restart(computer.daemon, session_id)
    return session_id


@pytest.fixture(params=["open", "at rest"])
def a_chat(request):
    return _a_chat if request.param == "open" else _at_rest


@pytest.mark.asyncio
async def test_a_chat_asks_once_before_it_goes_on_with_another_account(phone, computer, a_chat):
    session_id = await a_chat(phone, computer)
    computer.sign_in(HOME)
    await phone.say(session_id, "second", client_action_id="c2")
    echo, call, question = (await phone.until("permission_request"))[-3:]

    assert (echo["type"], echo["data"]["text"], echo["data"]["client_action_id"]) == ("user_message", "second", "c2")
    # The phone draws the question from its call and takes the request as what is waiting.
    assert call["type"] == "tool_call" and call["data"]["tool_use_id"] == question["data"]["request_id"]
    asked = question["data"]["input"]["questions"][0]
    assert "me@work.example (Orion)" in asked["question"] and "me@home.example" in asked["question"]
    assert computer.heard() == ["first"], "nothing goes out before the answer"

    await phone.answer(question, asked["options"][0]["label"])
    after = await phone.until("waiting_for_input")
    assert [e for e in after if e["type"] == "permission_resolved"][0]["data"]["decision"] == "allow"
    assert not [e for e in after if e["type"] == "user_message"], "the phone has it already"
    assert computer.heard() == ["first", "second"]
    assert computer.claudes[-1].heard == ["second"], "in a process that read the new login"

    await phone.say(session_id, "third")
    assert "permission_request" not in [e["type"] for e in await phone.until("waiting_for_input")]
    assert computer.heard() == ["first", "second", "third"]


@pytest.mark.asyncio
async def test_the_answer_survives_a_restart(phone, computer):
    session_id = await _a_chat(phone, computer)
    computer.sign_in(HOME)
    await phone.say(session_id, "second")
    question = await phone.question()
    await phone.answer(question, question["data"]["input"]["questions"][0]["options"][0]["label"])
    await phone.until("waiting_for_input")
    await computer.stop()
    await computer.start()
    await phone.say(session_id, "third")
    assert "permission_request" not in [e["type"] for e in await phone.until("waiting_for_input")]


@pytest.mark.asyncio
async def test_a_no_sends_nothing_and_says_so(phone, computer, a_chat):
    session_id = await a_chat(phone, computer)
    computer.sign_in(HOME)
    await phone.say(session_id, "second")
    question = await phone.question()
    await phone.answer(question, question["data"]["input"]["questions"][0]["options"][1]["label"])
    told = (await phone.until("error"))[-1]
    assert "was not sent" in told["data"]["message"] and "me@work.example" in told["data"]["message"]
    assert computer.heard() == ["first"]

    # Back on the first account it goes on without a question.
    computer.sign_in(WORK)
    await phone.say(session_id, "third")
    assert "permission_request" not in [e["type"] for e in await phone.until("waiting_for_input")]
    assert computer.heard() == ["first", "third"]


@pytest.mark.asyncio
@pytest.mark.parametrize("message, decision", [("Go on", "deny"), ("", "allow"), ("maybe later", "allow")])
async def test_only_the_offered_yes_is_one(phone, computer, message, decision):
    session_id = await _a_chat(phone, computer)
    computer.sign_in(HOME)
    await phone.say(session_id, "second")
    await phone.answer(await phone.question(), message, decision)
    await phone.until("error")
    assert computer.heard() == ["first"]


@pytest.mark.asyncio
async def test_messages_sent_meanwhile_wait_for_the_same_answer(phone, computer, a_chat):
    session_id = await a_chat(phone, computer)
    computer.sign_in(HOME)
    await phone.say(session_id, "second", client_action_id="c2")
    question = await phone.question()
    await phone.say(session_id, "third", client_action_id="c3")
    # The phone sends one again when it missed the echo.
    await phone.say(session_id, "second", client_action_id="c2")
    assert await phone.silent() == ["user_message", "action_rejected"]
    await phone.answer(question, question["data"]["input"]["questions"][0]["options"][0]["label"])
    await _wait_until(lambda: computer.heard() == ["first", "second", "third"])


@pytest.mark.asyncio
async def test_signing_in_to_the_first_account_again_answers_the_question(phone, computer):
    session_id = await _a_chat(phone, computer)
    computer.sign_in(HOME)
    await phone.say(session_id, "second")
    question = await phone.question()
    computer.sign_in(WORK)
    await phone.say(session_id, "third")
    resolved = (await phone.until("permission_resolved"))[-1]
    assert resolved["data"]["request_id"] == question["data"]["request_id"]
    await _wait_until(lambda: computer.heard() == ["first", "second", "third"])


@pytest.mark.asyncio
async def test_a_yes_counts_only_for_the_account_it_named(phone, computer):
    session_id = await _a_chat(phone, computer)
    computer.sign_in(HOME)
    await phone.say(session_id, "second")
    question = await phone.question()
    computer.sign_in(OTHER)
    await phone.answer(question, question["data"]["input"]["questions"][0]["options"][0]["label"])
    again = await phone.question()
    assert "me@other.example" in again["data"]["input"]["questions"][0]["question"]
    assert computer.heard() == ["first"]
    await phone.answer(again, again["data"]["input"]["questions"][0]["options"][0]["label"])
    await _wait_until(lambda: computer.heard() == ["first", "second"])


@pytest.mark.asyncio
async def test_the_same_address_in_another_company_asks_too(phone, computer):
    session_id = await _a_chat(phone, computer)
    computer.sign_in({**WORK, "organizationUuid": "org-2", "organizationName": "Vega"})
    await phone.say(session_id, "second")
    asked = (await phone.question())["data"]["input"]["questions"][0]["question"]
    assert "(Orion)" in asked and "(Vega)" in asked


@pytest.mark.asyncio
async def test_a_chat_from_the_computer_is_known_by_its_transcript(phone, computer):
    computer.write_chat("11111111-1111-4111-8111-111111111111", HOME, untouched=True)
    await phone.say("11111111-1111-4111-8111-111111111111", "hello")
    question = await phone.question()
    assert "another account" in question["data"]["input"]["questions"][0]["question"]
    await phone.answer(question, question["data"]["input"]["questions"][0]["options"][0]["label"])
    await _wait_until(lambda: computer.heard() == ["hello"])
    await _wait_until(lambda: (computer.row("11111111-1111-4111-8111-111111111111") or None) is not None)
    await phone.until("waiting_for_input")
    await phone.say("11111111-1111-4111-8111-111111111111", "more")
    await _wait_until(lambda: computer.heard() == ["hello", "more"])


@pytest.mark.asyncio
@pytest.mark.parametrize("owner", [WORK, None])
async def test_a_chat_of_this_account_or_of_nobody_asks_nothing(phone, computer, owner):
    computer.write_chat("11111111-1111-4111-8111-111111111111", owner, untouched=True)
    await phone.say("11111111-1111-4111-8111-111111111111", "hello")
    await _wait_until(lambda: computer.heard() == ["hello"])
    await _wait_until(
        lambda: login_identity.Login.from_json(
            getattr(computer.row("11111111-1111-4111-8111-111111111111"), "login", None)
        )
        is not None
    )


@pytest.mark.asyncio
async def test_a_session_nobody_wrote_to_has_nothing_to_ask_about(phone, computer):
    session_id = await phone.start()
    computer.sign_in(HOME)
    await phone.say(session_id, "first")
    await _wait_until(lambda: computer.heard() == ["first"])
    await phone.until("waiting_for_input")
    # From here on it is a chat of the second account.
    computer.sign_in(WORK)
    await phone.say(session_id, "second")
    assert "me@home.example" in (await phone.question())["data"]["input"]["questions"][0]["question"]


@pytest.mark.asyncio
async def test_a_login_that_cannot_be_read_asks_nothing(phone, computer):
    session_id = await _a_chat(phone, computer)
    computer.login_file.write_text("{")
    await phone.say(session_id, "second")
    await _wait_until(lambda: computer.heard() == ["first", "second"])


@pytest.mark.asyncio
async def test_a_session_on_a_saved_token_has_no_login_to_change(phone, computer):
    computer.daemon.config.active_account = "personal"
    computer.daemon.config.personal_oauth_token = "sk-ant-oat01-test"
    session_id = await _a_chat(phone, computer)
    computer.sign_in(HOME)
    # Nor does it leave the token when the switch is turned back.
    computer.daemon.config.active_account = "vscode"
    await phone.say(session_id, "second")
    await _wait_until(lambda: computer.heard() == ["first", "second"])


@pytest.mark.asyncio
async def test_a_session_at_work_keeps_its_process(phone, computer, monkeypatch):
    session_id = await _a_chat(phone, computer)
    monkeypatch.setattr(_Claude, "busy", True)
    await phone.say(session_id, "long work")
    await phone.until("user_message")
    computer.sign_in(HOME)
    await phone.say(session_id, "and this")
    question = await phone.question()
    await phone.answer(question, question["data"]["input"]["questions"][0]["options"][0]["label"])
    await _wait_until(lambda: computer.heard() == ["first", "long work", "and this"])
    assert len(computer.claudes) == 1 and not computer.claudes[0].disconnected


@pytest.mark.asyncio
async def test_a_restart_closes_the_question(phone, computer, a_chat):
    session_id = await a_chat(phone, computer)
    computer.sign_in(HOME)
    await phone.say(session_id, "second")
    question = await phone.question()
    await computer.stop()
    await computer.start()
    seen = await phone.until("error")
    assert question["data"]["request_id"] in [
        e["data"]["request_id"] for e in seen if e["type"] == "permission_resolved"
    ]
    assert "Send a message to go on" in seen[-1]["data"]["message"]
    assert computer.heard() == ["first"]


@pytest.mark.asyncio
async def test_ending_the_session_takes_the_question_back(phone, computer):
    session_id = await _a_chat(phone, computer)
    computer.sign_in(HOME)
    await phone.say(session_id, "second")
    question = await phone.question()
    await phone.send_action({"kind": "end_session", "session_id": session_id})
    resolved = [e for e in await phone.until("session_ended") if e["type"] == "permission_resolved"]
    assert [e["data"]["request_id"] for e in resolved] == [question["data"]["request_id"]]
    await phone.answer(question, question["data"]["input"]["questions"][0]["options"][0]["label"])
    await phone.silent()
    assert computer.heard() == ["first"]


@pytest.mark.asyncio
async def test_compacting_asks_as_well(phone, computer):
    session_id = await _a_chat(phone, computer)
    computer.sign_in(HOME)
    await phone.send_action({"kind": "compact", "session_id": session_id})
    question = await phone.question()
    assert computer.heard() == ["first"]
    await phone.answer(question, question["data"]["input"]["questions"][0]["options"][0]["label"])
    await _wait_until(lambda: computer.heard() == ["first", "/compact"])


@pytest.mark.asyncio
async def test_a_summary_is_not_written_by_the_other_account(phone, computer, monkeypatch, a_chat):
    async def written(*args, **kwargs):
        raise AssertionError("the chat went to the other account")

    monkeypatch.setattr("companion.digest.generate_digest", written)
    session_id = await a_chat(phone, computer)
    computer.sign_in(HOME)
    await phone.send_action({"kind": "get_session_digest", "session_id": session_id})
    assert (await phone.until("session_digest"))[-1]["data"]["available"] is False


@pytest.mark.asyncio
async def test_looking_at_a_chat_does_not_send_it_for_counting(phone, computer):
    """A change of its settings brings a resting session back, and the size of a chat is counted by the service."""
    session_id = await _at_rest(phone, computer)
    computer.sign_in(HOME)
    await phone.send_action({"kind": "set_session_permission_mode", "session_id": session_id, "permission_mode": "plan"})
    await _wait_until(lambda: len(computer.claudes) == 2 and getattr(computer.claudes[1], "permission_mode", "") == "plan")
    assert not getattr(computer.claudes[1], "asked_for_context", False)


@pytest.mark.asyncio
async def test_a_chat_claude_will_not_go_on_with_says_why(phone, computer, monkeypatch, caplog):
    """Not that the session is lost: its conversation is still there, and the reason tells the person what to do."""
    from companion.adapters.cli_support import SessionStartError

    session_id = await _at_rest(phone, computer)

    async def refuses(self, prompt=None):
        raise SessionStartError("This session belongs to me@work.example.")

    monkeypatch.setattr(_Claude, "connect", refuses)
    monkeypatch.setattr(_Claude, "disconnect", FakeSDKClient.disconnect)
    await phone.say(session_id, "second", client_action_id="c2")
    seen = await phone.until("error", "session_unavailable")
    assert seen[-1]["type"] == "error"
    assert "This session belongs to me@work.example." in seen[-1]["data"]["message"]
    assert "was not sent" in seen[-1]["data"]["message"]
    # The phone would otherwise send it again and again.
    assert [e["data"]["client_action_id"] for e in seen if e["type"] == "user_message"] == ["c2"]
    assert "me@work.example" not in caplog.text
