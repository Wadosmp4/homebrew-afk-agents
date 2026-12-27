"""Companion configuration: the relay's address, this computer's login and its settings.

`device_token` is this computer's login with the relay. The normal way to get one is `afk-agents setup` (cli.py).

The config is the one row of a `config` table in the companion's `session_registry.db`, so there is one local store,
not two. `path` in `load_config`/`save_config` is that database. `DEFAULT_CONFIG_PATH` names the JSON file an early
version kept: `load_config` imports it when the table has no row, and nothing is stored there.

Some of it is secret (`SECRET_FIELDS`). On macOS the secrets move to the Keychain (secret_store.py); elsewhere they
stay in the database. Either way the database is readable by its owner only, from the moment it is made
(private_files.py). The chmod after every write closes a file whose permissions were loosened since.
"""
from __future__ import annotations

import contextlib
import dataclasses
import glob
import json
import logging
import os
import sqlite3
import stat
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any, Optional

from . import private_files, secret_store
from .session_registry import DEFAULT_SESSION_REGISTRY_PATH, ensure_table_columns

logger = logging.getLogger(__name__)

# Where an early version kept the config. Read by name at call time, so that a test can point it elsewhere.
DEFAULT_CONFIG_PATH = os.path.expanduser("~/.config/afk-agents/config.json")

# What `setup` and `pair` use when --relay-url is not given. May be unset: `setup` then needs a code that carries the
# address, or one it saved. The public service's own address is not written anywhere in this public code, so that it is
# not handed to people who would attack it. The app gives it to the computer inside that code (invite.py).
DEFAULT_RELAY_URL = os.environ.get("AFK_RELAY_URL")

# The clients in which a person starts a chat by hand. A script's sessions (the SDKs, `claude -p`) are not among them:
# there can be hundreds, and nobody looks for them on a phone.
OBSERVED_BY_DEFAULT = ("claude-desktop", "claude-vscode", "cli")
# What a config written without `observe_done_alerts` holds when its owner has not chosen any clients, by its age.
_OBSERVED_WITHOUT_A_CHOICE = (["claude-desktop"], list(OBSERVED_BY_DEFAULT))


@dataclass
class CompanionConfig:
    relay_url: str
    device_token: str
    heartbeat_interval: float = 5.0
    reconnect_initial_delay: float = 1.0
    reconnect_max_delay: float = 30.0
    # How often the daemon looks for sessions it does not forward yet: ObserveAdapter has no "new session" callback.
    observe_scan_interval: float = 1.0
    # Which Claude Code clients' sessions are watched. ~/.claude/projects is shared by every client on the computer. None
    # chosen means every client. The phone changes it with set_observe_entrypoints.
    observe_entrypoints: list[str] = field(default_factory=lambda: list(OBSERVED_BY_DEFAULT))
    # Whether the phone is alerted when a turn ends in one of them and nobody is at the computer. Off unless asked for: a
    # person at work there ends one every few minutes. The phone changes it with set_observe_done_alerts. See
    # `_settle_observed` for a config stored without it.
    observe_done_alerts: bool = False
    # Which Claude Code program new sessions run, and with what environment. cli_env is never None: the SDK takes a dict.
    cli_path: Optional[str] = None
    cli_env: dict[str, str] = field(default_factory=dict)
    # Opt-in fast path for catch-up digests (companion/digest.py): when true
    # AND this daemon's own ANTHROPIC_API_KEY is set, a digest is a direct
    # Anthropic API call to a fast model instead of a CLI subprocess. A
    # persisted switch rather than the environment variable alone, so it
    # never turns on because the daemon inherited a key some other tool set
    # in the same shell; the subprocess path works with a subscription-only
    # `claude` login and stays the default. Also needs `pip install
    # anthropic` (companion/README.md), kept out of the default install.
    digest_use_api: bool = False
    # Which Claude login new sessions use. "vscode" is the CLI's own default login. "personal" needs
    # personal_oauth_token (made by `claude setup-token`), which goes into the environment of those sessions only
    # (session_accounts.py) and is never sent to the phone.
    active_account: str = "vscode"
    personal_oauth_token: Optional[str] = None
    # The same pair for Codex. No Claude account code reads or writes these, nor the reverse, so switching one agent's
    # login never changes the other's.
    codex_active_account: str = "vscode"
    codex_personal_api_key: Optional[str] = None
    # End-to-end encryption (keyring.py): this computer's private key and the keys it publishes under, both
    # secrets; the public keys of the phones it trusts; and the id the relay knows it by.
    e2ee_private_key: Optional[str] = None
    e2ee_epochs: Optional[str] = None
    e2ee_phones: dict[str, str] = field(default_factory=dict)
    computer_id: Optional[str] = None
    # The number of the last move of the relay this computer followed (companion/actions/relay_move.py). 0 for none.
    relay_move: int = 0


# --- SQLite-backed storage ---

# The fields not stored as plain text. Kept by hand: with postponed annotations the dataclass's types are only strings
# at run time.
# `observe_done_alerts` is among the JSON ones because there a column added since the row was written can be
# told from one that says no.
_JSON_FIELDS = frozenset({"observe_entrypoints", "observe_done_alerts", "cli_env", "e2ee_phones"})
_BOOL_FIELDS = frozenset({"digest_use_api"})
_FLOAT_FIELDS = frozenset({"heartbeat_interval", "reconnect_initial_delay", "reconnect_max_delay", "observe_scan_interval"})
_INT_FIELDS = frozenset({"relay_move"})

# Used by CREATE TABLE, INSERT and SELECT alike, so a new field cannot be missing from one of them.
_CONFIG_FIELDS: list[str] = [f.name for f in dataclasses.fields(CompanionConfig)]
_CONFIG_COLUMNS = ", ".join(_CONFIG_FIELDS)
_CONFIG_PLACEHOLDERS = ", ".join("?" for _ in _CONFIG_FIELDS)
_CONFIG_UPDATE_SET = ", ".join(f"{name} = excluded.{name}" for name in _CONFIG_FIELDS)


def _column_type(name: str) -> str:
    if name in _BOOL_FIELDS or name in _INT_FIELDS:
        return "INTEGER"
    if name in _FLOAT_FIELDS:
        return "REAL"
    return "TEXT"  # plain strings, and the JSON ones


def _to_column_value(name: str, value: Any) -> Any:
    if name in _JSON_FIELDS:
        return json.dumps(value)
    if name in _BOOL_FIELDS:
        return int(value)
    return value


def _from_column_value(name: str, value: Any) -> Any:
    if name in _JSON_FIELDS:
        # A column added since the row was written reads NULL.
        return json.loads(value) if value is not None else None
    if name in _BOOL_FIELDS:
        # A column added since the row was written reads NULL; every switch defaults off, and None would fail
        # the next save's int().
        return bool(value) if value is not None else False
    if name in _INT_FIELDS:
        return value if value is not None else 0
    return value


def _settle_observed(data: dict[str, Any]) -> None:
    """Fills in `observe_done_alerts` for a config stored without it. Whoever chose clients keeps them, with the alerts
    they have had. The list as it is without a choice becomes the present default. Someone who went through the switches
    and ended on that same list cannot be told apart, and gets the default as well; a choice made from now on is stored
    with `observe_done_alerts` and stays."""
    if data.get("observe_done_alerts") is not None:
        return
    chosen = data.get("observe_entrypoints")
    if chosen is None or chosen in _OBSERVED_WITHOUT_A_CHOICE:
        data["observe_entrypoints"] = list(OBSERVED_BY_DEFAULT)
        data["observe_done_alerts"] = False
    else:
        data["observe_done_alerts"] = True


def _row_to_config(row: tuple) -> CompanionConfig:
    data = {name: _from_column_value(name, value) for name, value in zip(_CONFIG_FIELDS, row)}
    _settle_observed(data)
    # Nothing may set environment variables for the Claude process, so entries stored by an earlier version are
    # never applied, and the next save clears them.
    data["cli_env"] = {}
    data["e2ee_phones"] = data["e2ee_phones"] or {}
    return CompanionConfig(**data)


def _connect(path: str) -> sqlite3.Connection:
    """A short-lived connection, with the tables in place. secure_delete and journal_mode=DELETE keep a replaced
    secret from staying behind in a freed page or a WAL file. `id = 1` is the only row there can be."""
    conn = private_files.connect(path)
    conn.execute("PRAGMA secure_delete = ON")
    conn.execute("PRAGMA journal_mode = DELETE")
    columns_ddl = ", ".join(f"{name} {_column_type(name)}" for name in _CONFIG_FIELDS)
    conn.execute(f"CREATE TABLE IF NOT EXISTS config (id INTEGER PRIMARY KEY CHECK (id = 1), {columns_ddl})")
    ensure_table_columns(conn, "config", {name: _column_type(name) for name in _CONFIG_FIELDS})
    conn.execute("CREATE TABLE IF NOT EXISTS secret_state (id INTEGER PRIMARY KEY CHECK (id = 1), state TEXT, marker TEXT)")
    return conn


def _chmod_if_exists(path: str) -> None:
    if os.path.exists(path):
        os.chmod(path, stat.S_IRUSR | stat.S_IWUSR)


# --- Secrets in the Keychain ---
#
# The move is made in two starts, so a Keychain that cannot be read later never strands the computer. The first
# write copies the secrets and keeps the database copy. A later start of the daemon, which is the process that has
# to read them for good, confirms the copy and only then removes it. `secret_state` records where this config is.

SECRET_FIELDS = ("device_token", "personal_oauth_token", "codex_personal_api_key", "e2ee_private_key", "e2ee_epochs")
_COPIED = "copied"
_IN_KEYCHAIN = "keychain"
PROCESS_MARKER = uuid.uuid4().hex
# What this process last read or wrote, per config path. A save writes only the secrets that differ from it, so a
# daemon saving an unrelated setting does not put back a token that another command has since replaced.
_loaded_secrets: dict[str, dict[str, Optional[str]]] = {}


def _secret_state(path: str) -> tuple[Optional[str], Optional[str]]:
    with contextlib.closing(_connect(path)) as conn:
        row = conn.execute("SELECT state, marker FROM secret_state WHERE id = 1").fetchone()
    return (row[0], row[1]) if row else (None, None)


def _set_secret_state(path: str, state: Optional[str]) -> None:
    with contextlib.closing(_connect(path)) as conn, conn:
        conn.execute(
            "INSERT INTO secret_state (id, state, marker) VALUES (1, ?, ?) "
            "ON CONFLICT(id) DO UPDATE SET state = excluded.state, marker = excluded.marker",
            (state, PROCESS_MARKER),
        )


def _remember(path: str, config: CompanionConfig) -> None:
    _loaded_secrets[os.path.abspath(path)] = {name: getattr(config, name) for name in SECRET_FIELDS}


def _write_secret(store: Any, name: str, value: Optional[str]) -> None:
    if value:
        store.set(name, value)
    else:
        store.delete(name)


def _copy_to_store(path: str, store: Any, values: dict[str, Optional[str]]) -> None:
    """Best effort while the database still holds the secrets."""
    try:
        for name, value in values.items():
            _write_secret(store, name, value)
    except secret_store.SecretStoreError as exc:
        logger.warning("secrets stay in the config file for now: %s", exc)
        _set_secret_state(path, None)
        return
    _set_secret_state(path, _COPIED)


def _remove_file_copies(path: str) -> None:
    """Blanks the secret columns, rewrites the database so no freed page keeps them, and deletes older copies of
    the config that held them."""
    with contextlib.closing(_connect(path)) as conn:
        with conn:
            conn.execute(
                "UPDATE config SET device_token = '', personal_oauth_token = NULL, "
                "codex_personal_api_key = NULL, e2ee_private_key = NULL, e2ee_epochs = NULL WHERE id = 1"
            )
        conn.execute("VACUUM")
    directory = os.path.dirname(os.path.abspath(path))
    copies = glob.glob(os.path.join(directory, "config.json*"))
    copies += glob.glob(os.path.join(directory, glob.escape(os.path.basename(path)) + ".bak*"))
    copies += [DEFAULT_CONFIG_PATH, DEFAULT_CONFIG_PATH + ".migrated"]
    for copy in set(copies):
        with contextlib.suppress(OSError):
            os.remove(copy)


def _with_secrets(path: str, config: CompanionConfig, confirm: bool) -> CompanionConfig:
    store = secret_store.default_store(path)
    if store is None:
        return config
    state, marker = _secret_state(path)
    if state == _IN_KEYCHAIN:
        for name in SECRET_FIELDS:
            setattr(config, name, store.get(name))
        if not config.device_token:
            raise secret_store.SecretMissing("the relay token is not in the Keychain; run `afk-agents setup`")
    else:
        values = {name: getattr(config, name) for name in SECRET_FIELDS}
        if state != _COPIED:
            _copy_to_store(path, store, values)
        elif confirm and marker != PROCESS_MARKER:
            try:
                matches = all(store.get(name) == (value or None) for name, value in values.items())
            except secret_store.SecretStoreError as exc:
                logger.warning("secrets stay in the config file for now: %s", exc)
            else:
                if matches:
                    _set_secret_state(path, _IN_KEYCHAIN)
                    _remove_file_copies(path)
                else:
                    _copy_to_store(path, store, values)
    _remember(path, config)
    return config


def save_config(path: str, config: CompanionConfig) -> None:
    """Writes the whole row. The first save after an import also deletes the JSON file's recovery copy (see
    load_config): from then on the row is the living copy."""
    data = asdict(config)
    store = secret_store.default_store(path)
    in_keychain = store is not None and _secret_state(path)[0] == _IN_KEYCHAIN
    if in_keychain:
        loaded = _loaded_secrets.get(os.path.abspath(path), {})
        for name in SECRET_FIELDS:
            if name not in loaded or loaded[name] != data[name]:
                _write_secret(store, name, data[name])
        data.update({name: None for name in SECRET_FIELDS}, device_token="")
    values = tuple(_to_column_value(name, data[name]) for name in _CONFIG_FIELDS)
    with contextlib.closing(_connect(path)) as conn, conn:
        conn.execute(
            f"INSERT INTO config (id, {_CONFIG_COLUMNS}) VALUES (1, {_CONFIG_PLACEHOLDERS}) "
            f"ON CONFLICT(id) DO UPDATE SET {_CONFIG_UPDATE_SET}",
            values,
        )
    _chmod_if_exists(path)
    _chmod_if_exists(path + "-journal")
    if store is not None:
        if not in_keychain:
            _copy_to_store(path, store, {name: data[name] for name in SECRET_FIELDS})
        _remember(path, config)
    migrated_path = DEFAULT_CONFIG_PATH + ".migrated"
    if os.path.exists(migrated_path):
        os.remove(migrated_path)


def update_config_field(path: str, **fields: Any) -> None:
    """Writes only the named fields. Loading, changing one field and saving the whole config would undo whatever another
    process (`token set` beside a running daemon) changed in between. Does nothing when there is no row yet: a caller
    that has to know calls load_config first."""
    unknown = [name for name in fields if name not in _CONFIG_FIELDS]
    if unknown:
        raise ValueError(f"not a config field: {', '.join(unknown)}")
    store = secret_store.default_store(path)
    secrets = {name: value for name, value in fields.items() if name in SECRET_FIELDS}
    columns = dict(fields)
    in_keychain = store is not None and _secret_state(path)[0] == _IN_KEYCHAIN
    if in_keychain:
        for name, value in secrets.items():
            _write_secret(store, name, value)
            del columns[name]
    if columns:
        set_clause = ", ".join(f"{name} = ?" for name in columns)
        values = tuple(_to_column_value(name, value) for name, value in columns.items())
        with contextlib.closing(_connect(path)) as conn, conn:
            conn.execute(f"UPDATE config SET {set_clause} WHERE id = 1", values)
    _chmod_if_exists(path)
    _chmod_if_exists(path + "-journal")
    if secrets and store is not None and not in_keychain:
        _copy_to_store(path, store, secrets)


def load_stored_row(path: str) -> CompanionConfig:
    """The database's row without a look in the Keychain, so without the secrets that live there. For a computer whose
    login is gone from it: the address it used and the phones it knew are still in the row. Raises FileNotFoundError
    when there is none."""
    with contextlib.closing(_connect(path)) as conn:
        row = conn.execute(f"SELECT {_CONFIG_COLUMNS} FROM config WHERE id = 1").fetchone()
    if row is None:
        raise FileNotFoundError(f"No companion config found in {path!r}")
    return _row_to_config(row)


def load_config(path: str = DEFAULT_SESSION_REGISTRY_PATH, confirm_secrets: bool = False) -> CompanionConfig:
    """The stored config. With no row yet, it imports the JSON file of an early version. Looking for the row, reading
    the file and inserting are one BEGIN IMMEDIATE transaction, so two processes doing this at once cannot both insert.
    The file is renamed after it: if the process dies in between, the file only keeps its old name, and the row is used.

    Raises FileNotFoundError when there is neither a row nor a file: the address and the token have no defaults.

    Raises secret_store.SecretStoreError when the secrets live only in the Keychain and it cannot be read.
    `confirm_secrets` is for the daemon's start, which completes the move to the Keychain."""
    conn = _connect(path)
    try:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute(f"SELECT {_CONFIG_COLUMNS} FROM config WHERE id = 1").fetchone()
        if row is not None:
            conn.commit()
            # On a read as well, for a file whose permissions were loosened since (a restored backup, `cp -p`).
            _chmod_if_exists(path)
            _chmod_if_exists(path + "-journal")
            return _with_secrets(path, _row_to_config(row), confirm_secrets)

        if not os.path.exists(DEFAULT_CONFIG_PATH):
            conn.commit()
            raise FileNotFoundError(
                f"No companion config found (checked SQLite table at {path!r} and legacy file at "
                f"{DEFAULT_CONFIG_PATH!r})"
            )

        with open(DEFAULT_CONFIG_PATH) as f:
            legacy_data = json.load(f)
        # A key from a setting that no longer exists is dropped rather than failing the whole import.
        known = {k: v for k, v in legacy_data.items() if k in _CONFIG_FIELDS and k != "cli_env"}
        _settle_observed(known)
        config = CompanionConfig(**known)
        data = asdict(config)
        values = tuple(_to_column_value(name, data[name]) for name in _CONFIG_FIELDS)
        conn.execute(
            f"INSERT INTO config (id, {_CONFIG_COLUMNS}) VALUES (1, {_CONFIG_PLACEHOLDERS}) "
            f"ON CONFLICT(id) DO UPDATE SET {_CONFIG_UPDATE_SET}",
            values,
        )
        conn.commit()
    finally:
        conn.close()

    _chmod_if_exists(path)
    _chmod_if_exists(path + "-journal")
    try:
        os.rename(DEFAULT_CONFIG_PATH, DEFAULT_CONFIG_PATH + ".migrated")
    except OSError:
        pass
    return _with_secrets(path, config, confirm_secrets)
