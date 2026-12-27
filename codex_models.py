"""Which models Codex has, in its own program's words.

A list of ours would be wrong with the next Codex, and what an account may use depends on the account. A Codex that runs
is asked for nothing: each start with a model and each change of it is checked that way. The phone needs the list before
there is a session, so what was said is kept, for each account:

- a session that starts brings its account's list up to date, when it is older than an hour;
- a phone that asks for the accounts gets what is kept. A Codex is started for it only when there is nothing kept for this
  version of Codex and this login, or that is a day old, and once in ten minutes at most when it gives no answer.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import sqlite3
import time
from dataclasses import dataclass
from importlib import metadata
from typing import Any, Optional

from . import private_files
from .agent_accounts import CODEX, SECRET, AgentAccount

logger = logging.getLogger(__name__)

# Codex may look the list up online first.
ANSWER_SECONDS = 10.0
KEPT_SECONDS = 24 * 3600.0
KEPT_WHILE_ONE_RUNS_SECONDS = 3600.0
RETRY_SECONDS = 600.0

_TABLE = (
    "CREATE TABLE IF NOT EXISTS codex_models "
    "(account TEXT PRIMARY KEY, version TEXT NOT NULL, who TEXT NOT NULL, read_at REAL NOT NULL, said TEXT NOT NULL)"
)


@dataclass(frozen=True)
class ModelList:
    # (id, name) of those Codex offers, in its order.
    offered: tuple[tuple[str, str], ...]
    # Those it still runs and no longer offers.
    hidden: tuple[str, ...]
    # The id of the one that runs when none is named.
    default: str

    def lacks(self, model: str) -> bool:
        return model != self.default and model not in self.hidden and all(model != offered for offered, _ in self.offered)

    def for_phone(self) -> dict[str, Any]:
        names = dict(self.offered)
        return {
            "default": names.get(self.default, self.default),
            "offered": [{"id": model, "name": name} for model, name in self.offered],
        }


async def models_of(client: Any, cwd: Optional[str] = None) -> Optional[ModelList]:
    """What this connected Codex has, None when it does not say. The person can have set a default of their own, for all of
    Codex or for the project in `cwd`."""
    try:
        return await asyncio.wait_for(_ask(client, cwd), ANSWER_SECONDS)
    except Exception as exc:
        logger.info("Codex did not say which models it has (%s)", type(exc).__name__)
        return None


async def _ask(client: Any, cwd: Optional[str]) -> Optional[ModelList]:
    from openai_codex.generated.v2_all import ConfigReadResponse

    models = (await client.models(include_hidden=True)).data
    asked = {"includeLayers": False, **({"cwd": cwd} if cwd else {})}
    config = (await client._client.request("config/read", asked, response_model=ConfigReadResponse)).config
    default = config.model or next((model.model for model in models if model.is_default), None)
    if not models or default is None:
        return None
    return ModelList(
        tuple((model.model, model.display_name or model.model) for model in models if not model.hidden),
        tuple(model.model for model in models if model.hidden),
        default,
    )


def codex_version() -> Optional[str]:
    """Of the program, which has the list, and not of the package around it."""
    for name in ("openai-codex-cli-bin", "openai-codex"):
        with contextlib.suppress(metadata.PackageNotFoundError):
            return metadata.version(name)
    return None


@dataclass(frozen=True)
class _Kept:
    version: str
    who: str
    read_at: float
    models: ModelList


class CodexModels:
    """What is kept for the phone."""

    def __init__(self, ctx: Any, path: str) -> None:
        self._ctx = ctx
        self._path = path
        self._kept: Optional[dict[str, _Kept]] = None
        self._tried: dict[str, float] = {}
        self._asking: set[str] = set()

    async def known(self, account: AgentAccount) -> Optional[ModelList]:
        kept = await self._current(account)
        return kept.models if kept is not None else None

    async def _current(self, account: AgentAccount) -> Optional[_Kept]:
        if self._kept is None:
            read = await asyncio.to_thread(self._read)
            if self._kept is None:  # or something newer came while this was read
                self._kept = read
        kept = self._kept.get(account.id)
        if kept is None or kept.version != codex_version():
            return None
        # Who is signed in is not known right after a start. That is no sign of another login.
        who = self._ctx.accounts.who(account)
        return kept if account.id in (who, kept.who) or who == kept.who else None

    async def _is_due(self, account: AgentAccount, kept_for: float) -> bool:
        kept = await self._current(account)
        return kept is None or time.time() - kept.read_at > kept_for

    async def learn(self, account: AgentAccount, client: Any) -> None:
        """From a Codex of this account that runs already."""
        if client is None or not await self._is_due(account, KEPT_WHILE_ONE_RUNS_SECONDS):
            return
        models = await models_of(client)
        if models is not None:
            await self._keep(account, models)

    def look_soon(self) -> None:
        self._ctx._background(self.look())

    async def look(self) -> None:
        """For a phone that shows them. Starts a Codex for each account whose list is due, one after the other."""
        for account in await asyncio.to_thread(self._ctx.accounts.all, CODEX):
            # A key is only given to its sessions. The first of them brings the list.
            if account.kind == SECRET or account.id in self._asking or codex_version() is None:
                continue
            if time.monotonic() - self._tried.get(account.id, -RETRY_SECONDS) < RETRY_SECONDS:
                continue
            if not await self._is_due(account, KEPT_SECONDS):
                continue
            self._asking.add(account.id)
            try:
                if not (await self._ctx.accounts.state_of(account)).usable:
                    continue
                self._tried[account.id] = time.monotonic()
                async with self._ctx.accounts.quiet_client(account) as client:
                    models = await models_of(client)
                if models is not None:
                    await self._keep(account, models)
            except Exception as exc:
                logger.info("could not start codex to ask for its models (%s)", type(exc).__name__)
            finally:
                self._asking.discard(account.id)

    async def _keep(self, account: AgentAccount, models: ModelList) -> None:
        kept = _Kept(codex_version() or "", self._ctx.accounts.who(account), time.time(), models)
        assert self._kept is not None
        before = self._kept.get(account.id)
        self._kept[account.id] = kept
        self._tried.pop(account.id, None)
        try:
            await asyncio.to_thread(self._write, account.id, kept)
        except (sqlite3.Error, OSError):
            logger.exception("could not keep Codex's models for after a restart")
        if before is None or before.models != models:
            self._ctx.accounts_view.changed()

    # -- on disk ----------------------------------------------------------------------------------------------------------

    def _read(self) -> dict[str, _Kept]:
        try:
            with contextlib.closing(private_files.connect(self._path)) as conn, conn:
                conn.execute(_TABLE)
                rows = conn.execute("SELECT account, version, who, read_at, said FROM codex_models").fetchall()
            return {account: _Kept(version, who, read_at, _from_json(said)) for account, version, who, read_at, said in rows}
        except (sqlite3.Error, OSError, ValueError, KeyError, TypeError):
            logger.exception("could not read which models Codex had")
            return {}

    def _write(self, account_id: str, kept: _Kept) -> None:
        said = json.dumps({"offered": kept.models.offered, "hidden": kept.models.hidden, "default": kept.models.default})
        with contextlib.closing(private_files.connect(self._path)) as conn, conn:
            conn.execute(_TABLE)
            conn.execute(
                "INSERT OR REPLACE INTO codex_models VALUES (?, ?, ?, ?, ?)",
                (account_id, kept.version, kept.who, kept.read_at, said),
            )


def _from_json(said: str) -> ModelList:
    fields = json.loads(said)
    return ModelList(
        tuple((model, name) for model, name in fields["offered"]), tuple(fields["hidden"]), fields["default"]
    )
