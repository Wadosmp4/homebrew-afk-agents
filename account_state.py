"""What the agents' own programs say about an added account: whether it is signed in, and as whom.

The companion never reads a stored login. It asks `claude auth status` and `codex login status`, which know where each
folder keeps its own, and passes on the commands that sign in and out.
"""
from __future__ import annotations

import asyncio
import contextlib
import getpass
import json
import logging
import os
import shlex
import shutil
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Any, Optional

from . import account_folders, login_identity
from .account_folders import FolderProblem
from .adapters.cli_support import MIN_ACCOUNTS_VERSION, NewestClaude
from .agent_accounts import CLAUDE, CODEX, OWN, OWN_IDS, OWN_NAME, AgentAccount
from .login_identity import Login

logger = logging.getLogger(__name__)

# Both answer from files in well under a second.
ANSWER_SECONDS = 10.0

SIGNED_IN = "signed_in"
# Nobody has signed in yet.
NEW = "new"
SIGNED_OUT = "signed_out"
# Signed in as somebody else than the account its sessions belong to.
OTHER_LOGIN = "other_login"
# Not used yet, and signed in as an account that was added before.
TWIN = "twin"
# A key set for the computer is used in place of the login.
KEY = "key"
# See FolderProblem.
FOLDER = "folder"
PROGRAM_MISSING = "program_missing"
PROGRAM_TOO_OLD = "program_too_old"
API_KEY_PLAN = "api_key"
# The program did not answer. Nothing is known, which is not the same as signed out.
UNKNOWN = "unknown"


@dataclass(frozen=True)
class AccountState:
    status: str
    # Who is signed in now, also when that is somebody else.
    login: Optional[Login] = None
    plan: Optional[str] = None
    # When this sign-in ends, as the program writes it.
    ends_at: Optional[str] = None
    problem: Optional[FolderProblem] = None
    # The name of the account it is the same as.
    twin: Optional[str] = None

    @property
    def usable(self) -> bool:
        return self.status == SIGNED_IN


def why_not(account: AgentAccount, state: AccountState) -> Optional[str]:
    """Why a session cannot run on this account now, as a sentence for the person. None when it can."""
    program = "Codex" if account.agent == CODEX else "Claude Code"
    name = f"\u201c{account.name}\u201d"
    if state.status == SIGNED_IN:
        return None
    if state.status in (NEW, SIGNED_OUT):
        return f"{name} is signed out. Sign in to it on your computer; Settings in this app shows the command."
    if state.status == OTHER_LOGIN:
        now = "an API key" if state.plan == API_KEY_PLAN else (state.login.name if state.login else None) or "somebody else"
        before = (account.login.name if account.login else None) or "the account it was added with"
        return f"{name} belongs to {before} but is signed in as {now}. Sign in to it again on your computer as {before}."
    if state.status == TWIN:
        return f"{name} is signed in as the same account as \u201c{state.twin}\u201d. Sign in with the other one, or remove it."
    if state.status == KEY:
        return f"{name} cannot be used: a key in {program}'s settings on your computer takes the place of its sign-in."
    if state.status == PROGRAM_MISSING:
        return f"{program} was not found on this computer."
    if state.status == PROGRAM_TOO_OLD:
        return "Claude Code on your computer is too old to keep several accounts apart. Run `claude update` there."
    if state.status == FOLDER and state.problem is not None:
        if state.problem.kind == "settings_unreadable":
            return f"{name} cannot be used just now: your Claude settings could not be read. Try again in a moment."
        if state.problem.kind == "is_link":
            return f"{name} cannot be used: its folder {state.problem.path} is a link to another one. Remove the link first."
        if state.problem.kind == "deletes_sooner":
            return (
                f"{name} cannot be used here: its company has conversations deleted after {state.problem.days} days, and "
                "that would delete those of your other accounts too."
            )
        what = "settings" if state.problem.kind == "own_settings" else "conversations"
        return f"{name} cannot share this computer's {what}, because it has its own at {state.problem.path}. Move them away first."
    return f"{program} did not say whether {name} is signed in. Try again in a moment."


def _says_nobody(agent: str, said: str) -> bool:
    if agent == CODEX:
        return "Not logged in" in said
    try:
        answer = json.loads(said)
    except ValueError:
        return False
    return isinstance(answer, dict) and answer.get("loggedIn") is False


class Programs:
    """Where the two programs are. Replaced in tests, which must not start the real ones."""

    def __init__(self) -> None:
        self._newest_claude = NewestClaude()

    def claude(self, configured: Optional[str], env: Mapping[str, str]) -> Optional[tuple[str, tuple[int, ...]]]:
        return self._newest_claude(configured, env)

    def codex(self) -> Optional[str]:
        """The one Codex sessions run, which comes with the companion's Codex extra."""
        try:
            from codex_cli_bin import bundled_codex_path

            return str(bundled_codex_path())
        except (ImportError, OSError):
            return None


@dataclass(frozen=True)
class Program:
    path: Optional[str]
    # PROGRAM_MISSING or PROGRAM_TOO_OLD when accounts cannot be used with what is there.
    problem: Optional[str] = None


class AccountChecks:
    def __init__(
        self,
        *,
        cli_path: Callable[[], Optional[str]],
        base_env: Callable[[], Mapping[str, str]],
        programs: Optional[Programs] = None,
        path_known: Optional[Callable[[], Awaitable[None]]] = None,
    ) -> None:
        # Right after a start the person's own PATH is not known yet, and `claude` may only be on that.
        self._path_known = path_known
        # Asked each time: both can be changed while the companion runs.
        self._cli_path = cli_path
        self._base_env = base_env
        self._programs = programs if programs is not None else Programs()

    async def program(self, agent: str) -> Program:
        if self._path_known is not None:
            await self._path_known()
        if agent == CODEX:
            path = await asyncio.to_thread(self._programs.codex)
            return Program(path, None if path else PROGRAM_MISSING)
        found = await asyncio.to_thread(self._programs.claude, self._cli_path(), self._base_env())
        if found is None:
            return Program(None, PROGRAM_MISSING)
        path, version = found
        return Program(path, None if version >= MIN_ACCOUNTS_VERSION else PROGRAM_TOO_OLD)

    async def look(self, account: AgentAccount) -> AccountState:
        """How things stand with an added account now."""
        program = await self.program(account.agent)
        if program.path is None or program.problem is not None:
            return AccountState(program.problem or PROGRAM_MISSING)
        problem = await asyncio.to_thread(account_folders.problem, account)
        state = await (self._codex_state if account.agent == CODEX else self._claude_state)(account, program.path)
        if problem is not None and state.status != SIGNED_OUT:
            return AccountState(FOLDER, state.login, state.plan, state.ends_at, problem)
        return state

    async def _claude_state(self, account: AgentAccount, program: str) -> AccountState:
        answer = await self._ask([program, "auth", "status"], account)
        if answer is None:
            return AccountState(UNKNOWN)
        try:
            said = json.loads(answer[1])
        except ValueError:
            said = None
        if not isinstance(said, dict) or not isinstance(said.get("loggedIn"), bool):
            return AccountState(UNKNOWN)
        if not said["loggedIn"]:
            return AccountState(NEW if account.login is None else SIGNED_OUT)
        if said.get("authMethod") != "claude.ai":
            return AccountState(KEY)
        login = await asyncio.to_thread(login_identity.current_login, {**self._base_env(), **account.env()})
        stored_for = said.get("storedLoginOrganizationUuid")
        if login is None or (isinstance(stored_for, str) and stored_for != login.organization_id):
            # The address on file and the login beside it are of different accounts. Only a new sign-in, which writes
            # both, settles whose it is.
            return AccountState(SIGNED_OUT)
        ends_at = said.get("loginExpiresAt") if isinstance(said.get("loginExpiresAt"), str) else None
        plan = said.get("subscriptionType") if isinstance(said.get("subscriptionType"), str) else None
        if account.refused_sign_in is not None and account.refused_sign_in == (ends_at or ""):
            return AccountState(SIGNED_OUT, login)
        if account.used and account.login is not None and not account.login.same_as(login):
            return AccountState(OTHER_LOGIN, login, plan, ends_at)
        return AccountState(SIGNED_IN, login, plan, ends_at)

    async def look_at_own_claude(self) -> AccountState:
        """Whether `claude` can be used on this computer without a login of its own that says whose it is: with a key, or
        with another provider."""
        program = await self.program(CLAUDE)
        if program.path is None:
            return AccountState(PROGRAM_MISSING)
        answer = await self._run([program.path, "auth", "status"], {}, os.path.expanduser("~"), both=False)
        try:
            said = json.loads(answer[1]) if answer is not None else None
        except ValueError:
            said = None
        if not isinstance(said, dict) or not isinstance(said.get("loggedIn"), bool):
            return AccountState(UNKNOWN)
        return AccountState(SIGNED_IN if said["loggedIn"] else SIGNED_OUT)

    async def look_at_own_codex(self) -> AccountState:
        """Whether the computer's own Codex is signed in."""
        program = await self.program(CODEX)
        if program.path is None:
            return AccountState(PROGRAM_MISSING)
        return self._codex_said(
            AgentAccount(OWN_IDS[CODEX], CODEX, OWN, OWN_NAME),
            await self._run([program.path, "login", "status"], {}, os.path.expanduser("~"), both=True),
        )

    async def _codex_state(self, account: AgentAccount, program: str) -> AccountState:
        return self._codex_said(account, await self._ask([program, "login", "status"], account))

    @staticmethod
    def _codex_said(account: AgentAccount, answer: Optional[tuple[int, str]]) -> AccountState:
        if answer is None:
            return AccountState(UNKNOWN)
        code, said = answer
        if "Logged in using ChatGPT" in said:
            return AccountState(SIGNED_IN, account.login)
        if code == 0 and "Logged in" in said:
            # A key kept in this folder is the account's own way of signing in. It has no usage limits to show.
            return AccountState(SIGNED_IN, account.login, plan=API_KEY_PLAN)
        if "Not logged in" in said:
            return AccountState(NEW if account.login is None and not account.used else SIGNED_OUT)
        return AccountState(UNKNOWN)

    async def sign_in_command(self, account: AgentAccount) -> Optional[str]:
        """What the person runs in a terminal on this computer. Made of the folder and the program alone, never of
        anything typed on a phone. None when there is no program to run."""
        program = await self.program(account.agent)
        if program.path is None or account.folder is None:
            return None
        name = "codex" if account.agent == CODEX else "claude"
        on_path = await asyncio.to_thread(shutil.which, name)
        same = on_path is not None and os.path.realpath(on_path) == os.path.realpath(program.path)
        command = name if same else shlex.quote(program.path)
        if account.agent == CODEX:
            return f"CODEX_HOME={shlex.quote(account.folder)} {command} login"
        return f"CLAUDE_CONFIG_DIR={shlex.quote(account.folder)} {command} auth login"

    async def sign_out(self, account: AgentAccount) -> bool:
        """Deletes the login of an added account through its own program. False when it is still there."""
        program = await self.program(account.agent)
        if program.path is None:
            return False
        out = ["logout"] if account.agent == CODEX else ["auth", "logout"]
        await self._ask([program.path, *out], account)
        # The program's own word: what else is known of the account, as that the service refused its sign-in, says nothing
        # about whether the login is still there.
        said = await self._ask([program.path, *(["login", "status"] if account.agent == CODEX else ["auth", "status"])], account)
        return said is not None and _says_nobody(account.agent, said[1])

    async def _ask(self, command: list[str], account: AgentAccount) -> Optional[tuple[int, str]]:
        """(exit code, all it wrote), or None when it did not answer in time or could not be started. The folder is
        always set, so that none of this can reach the computer's own login."""
        own = account.env()
        if not own:
            raise ValueError(f"{account.id} has no folder of its own")
        # Not the companion's own folder: a program looks for project settings where it is started.
        cwd = account.folder if account.folder and os.path.isdir(account.folder) else os.path.expanduser("~")
        return await self._run(command, own, cwd, both=account.agent == CODEX)

    async def _run(
        self, command: list[str], own: Mapping[str, str], cwd: str, *, both: bool
    ) -> Optional[tuple[int, str]]:
        """`both` also takes what it writes beside its answer, where Codex says how things stand."""
        env: dict[str, Any] = {k: v for k, v in os.environ.items() if k != "CLAUDECODE"}
        # Claude Code looks a login up in the Keychain under this name. Without it, it says that nobody is signed in.
        env.setdefault("USER", getpass.getuser())
        env.update(self._base_env())
        env.update(own)
        try:
            process = await asyncio.create_subprocess_exec(
                *command,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT if both else asyncio.subprocess.DEVNULL,
                env=env,
                cwd=cwd,
            )
        except OSError as exc:
            logger.warning("could not start %s (%s)", os.path.basename(command[0]), type(exc).__name__)
            return None
        try:
            said, _ = await asyncio.wait_for(process.communicate(), ANSWER_SECONDS)
        except asyncio.TimeoutError:
            logger.warning("%s %s did not answer", os.path.basename(command[0]), " ".join(command[1:]))
            return None
        finally:
            if process.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    process.kill()
                await process.wait()
        return process.returncode or 0, said.decode("utf-8", "replace")
