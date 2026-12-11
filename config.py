"""Companion configuration: relay URL and device identity.

`device_token` is a companion-kind bearer token for the relay. The normal
way to get one is `afk-agents setup` (cli.py), which claims a one-time
bootstrap code a relay operator generated locally with
`relay/bootstrap_companion.py` (an action against the database, not an
HTTP call - see relay/auth.py's module docstring for why minting stays
off the network).

The config lives in a `config` table inside the companion's
`session_registry.db`, using the same `PRAGMA table_info` +
`ALTER TABLE ... ADD COLUMN` migration shape and
`INSERT ... ON CONFLICT DO UPDATE` upsert shape as session_registry.py's
`sessions` table, so there is one local storage mechanism, not two.
`path` in `load_config`/`save_config` is the SQLite db path (default
session_registry.DEFAULT_SESSION_REGISTRY_PATH). `DEFAULT_CONFIG_PATH`
names the JSON file `load_config` imports from when the table has no row
yet (see load_config's docstring); the config is never stored there.

The stored data holds secrets (`device_token`, `personal_oauth_token`,
`codex_personal_api_key`). On macOS they move to the Keychain (secret_store.py); elsewhere they stay in
the database. Either way every file this module creates is
owner-only readable: a process-wide
`os.umask(0o077)` set once at import time (before this module's own first
connection, so the db file and its `-journal` sidecar are both born at
safe permissions - a post-hoc chmod alone only protects the success path,
not a crash exactly mid-transaction that leaves a journal page exposed at
the OS default instead), backed up by an explicit `os.chmod(0o600)` on
both files after every write.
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

from . import secret_store
from .session_registry import DEFAULT_SESSION_REGISTRY_PATH, ensure_table_columns

logger = logging.getLogger(__name__)

# Legacy JSON location (pre-migration) - see this module's own docstring
# and load_config's migration branch. Not read or written by save_config
# at all anymore; load_config only ever reads it once, lazily, the first
# time no SQLite row exists yet.
#
# Deliberately read as the bare module-level name at call time inside
# save_config/load_config below (via `DEFAULT_CONFIG_PATH`, not a
# precomputed `DEFAULT_CONFIG_PATH + ".migrated"` constant) - a test
# monkeypatching this name (mirroring test_session_registry.py's own
# DEFAULT_SESSION_REGISTRY_PATH convention) needs the migrated-path
# derivation to follow the patched value, which a module-load-time-frozen
# constant would not.
DEFAULT_CONFIG_PATH = os.path.expanduser("~/.config/afk-agents/config.json")

# `setup`/`pair` (cli.py) fall back to this when --relay-url isn't passed,
# mirroring how the mobile app bakes in EXPO_PUBLIC_RELAY_URL at build time
# (mobile/screens/PairingScreen.tsx) - this is a personal, single-relay
# app, so there's no real reason to type the same hostname every time.
# None (unset) is a legitimate value: the CLI just asks for --relay-url
# explicitly in that case instead of silently failing.
DEFAULT_RELAY_URL = os.environ.get("AFK_RELAY_URL")

# Set once, at module import time, before this module's own first
# connection - see this module's own docstring for why. Process-wide by
# design (os.umask has no per-module scope); a companion daemon/CLI
# process has no other file-creation code this could conflict with.
os.umask(0o077)


@dataclass
class CompanionConfig:
    relay_url: str
    device_token: str
    heartbeat_interval: float = 5.0
    reconnect_initial_delay: float = 1.0
    reconnect_max_delay: float = 30.0
    # How often the daemon polls ObserveAdapter.discover_sessions() for a
    # session it hasn't started forwarding yet (U4 has no "new session"
    # callback, only the growing list - see daemon.py's _watch_active_sessions).
    observe_scan_interval: float = 1.0
    # Which Claude Code clients' sessions the observe-only watcher surfaces
    # (ObserveAdapter's required_entrypoints, R: "give an ability to choose
    # what clients to use") - ~/.claude/projects is shared machine-wide
    # across every client and project, so without this, an unrelated repo
    # opened from a different client shows up in the phone's Sessions list
    # too. Defaults to just the Desktop app; the phone can change this via
    # set_observe_entrypoints (daemon.py), which persists back here.
    observe_entrypoints: list[str] = field(default_factory=lambda: ["claude-desktop"])
    # The rule-based auto-approve policy (companion/auto_approve.py), applied
    # to observed/hook-based sessions: a terminal-started `claude` session's
    # PermissionRequest hook checks it live (ObserveAdapter._dispatch_hook).
    # Defaults off; the phone toggles it via set_auto_approve_settings
    # (daemon.py), which persists back here.
    observe_auto_approve: bool = False
    # R7/KD5/KTD5: which Claude Code CLI binary/profile this Mac's companion
    # invokes for new SDK-owned sessions (companion/adapters/sdk_adapter.py's
    # connect(), threaded into ClaudeAgentOptions' own cli_path/env). A
    # separate mechanism from the per-session `model` field above - not a
    # repurposing of it. Defaults keep a pre-existing on-disk config.json
    # (written before this field existed) loading under
    # CompanionConfig(**json.load(f))'s strict field match; cli_env must
    # stay dict-shaped (never None) since ClaudeAgentOptions.env is
    # dict-typed, not Optional, on the SDK side.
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
    # Which Claude identity new SDK-owned sessions launch under (U1 of the
    # session-account-switch plan). "vscode" reuses the CLI's existing
    # default login (the same one the VS Code extension shares) with no
    # extra config; "personal" requires personal_oauth_token to be set,
    # merged into cli_env as CLAUDE_CODE_OAUTH_TOKEN only for that spawn
    # (see daemon.py's session-start call sites and _send_event redaction -
    # KTD1/KTD8). personal_oauth_token is a `claude setup-token`-minted
    # credential, not the device_token's bearer-token shape - same 0600
    # file, same "never echoed back over the wire" posture as device_token.
    active_account: str = "vscode"
    personal_oauth_token: Optional[str] = None
    # Codex Agent Integration plan (002), U2 (R8/R9/R10/PKTD3): Codex's own
    # independent active_account/token pair, deliberately never read or
    # written by any Claude-account code path (and vice versa) - mirrors
    # active_account/personal_oauth_token's shape exactly, one level over,
    # so switching one agent's identity can never bleed into the other's.
    codex_active_account: str = "vscode"
    codex_personal_api_key: Optional[str] = None
    # End-to-end encryption (keyring.py): this computer's private key and the keys it publishes under, both
    # secrets; the public keys of the phones it trusts; and the id the relay knows it by.
    e2ee_private_key: Optional[str] = None
    e2ee_epochs: Optional[str] = None
    e2ee_phones: dict[str, str] = field(default_factory=dict)
    computer_id: Optional[str] = None


# --- SQLite-backed storage (Companion-Local Token Entry & SQLite Config plan) ---

# KTD1: which fields need non-TEXT column affinity / value conversion.
# Every other field is a plain str/Optional[str] and round-trips through
# TEXT with no conversion. Hand-maintained rather than reflected from
# CompanionConfig's own dataclass field types - `from __future__ import
# annotations` makes those types plain strings at runtime (postponed
# evaluation), which would need fragile parsing to use reliably here.
_JSON_FIELDS = frozenset({"observe_entrypoints", "cli_env", "e2ee_phones"})
_BOOL_FIELDS = frozenset({"observe_auto_approve", "digest_use_api"})
_FLOAT_FIELDS = frozenset({"heartbeat_interval", "reconnect_initial_delay", "reconnect_max_delay", "observe_scan_interval"})

# Shared across CREATE TABLE, INSERT, and SELECT below so adding/renaming a
# CompanionConfig field can't drift between them - same discipline
# session_registry.py's own _COLUMNS constant documents for its table.
_CONFIG_FIELDS: list[str] = [f.name for f in dataclasses.fields(CompanionConfig)]
_CONFIG_COLUMNS = ", ".join(_CONFIG_FIELDS)
_CONFIG_PLACEHOLDERS = ", ".join("?" for _ in _CONFIG_FIELDS)
_CONFIG_UPDATE_SET = ", ".join(f"{name} = excluded.{name}" for name in _CONFIG_FIELDS)


def _column_type(name: str) -> str:
    if name in _BOOL_FIELDS:
        return "INTEGER"
    if name in _FLOAT_FIELDS:
        return "REAL"
    return "TEXT"  # plain str/Optional[str] fields, and the two JSON-serialized ones


def _to_column_value(name: str, value: Any) -> Any:
    if name in _JSON_FIELDS:
        return json.dumps(value)
    if name in _BOOL_FIELDS:
        return int(value)
    return value


def _from_column_value(name: str, value: Any) -> Any:
    if name in _JSON_FIELDS:
        # A freshly-migrated or never-written row can't reach here with a
        # NULL JSON column (the migration/save path always writes a real
        # value for every field), but a defensive fallback to the
        # dataclass's own default is cheap insurance against a malformed
        # row rather than a confusing json.loads(None) crash.
        return json.loads(value) if value is not None else None
    if name in _BOOL_FIELDS:
        # A column added since the row was written reads NULL; every switch defaults off, and None would fail
        # the next save's int().
        return bool(value) if value is not None else False
    return value


def _row_to_config(row: tuple) -> CompanionConfig:
    data = {name: _from_column_value(name, value) for name, value in zip(_CONFIG_FIELDS, row)}
    # Nothing may set environment variables for the Claude process, so entries stored by an earlier version are
    # never applied, and the next save clears them.
    data["cli_env"] = {}
    data["e2ee_phones"] = data["e2ee_phones"] or {}
    return CompanionConfig(**data)


def _connect(path: str) -> sqlite3.Connection:
    """KTD1/KTD4: mirrors session_registry.py's own _connect() shape - a
    short-lived connection, secure_delete + journal_mode=DELETE set
    explicitly (this module's own posture, independent of whatever
    session_registry.py leaves at SQLite's factory default), a synthetic
    single-row primary key (`id INTEGER PRIMARY KEY CHECK (id = 1)` - no
    natural key like session_registry's own `session_id` exists for a
    single config row).

    code-review finding (P2): the forward-migration column check itself
    (PRAGMA table_info + per-missing-column ALTER TABLE, including
    tolerating a concurrent duplicate-column race) is shared with
    session_registry.py via ensure_table_columns rather than hand-
    duplicated here - see that function's own docstring for why."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    conn = sqlite3.connect(path)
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
            raise secret_store.SecretStoreError("the relay token is not in the Keychain; run `afk-agents setup`")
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
    """KTD1: a real single-row invariant enforced by the database itself
    (the `id = 1` CHECK constraint plus this upsert's own ON CONFLICT
    clause), not just by convention - calling this twice in a row updates
    the same row rather than accumulating duplicates.

    KTD7/R11: deletes the migration recovery copy (see load_config's own
    migration branch) once it's confirmed durable - the very next
    successful save after a migration means the SQLite row is the
    account's own living copy of the data from here on, so the JSON
    recovery copy's job is done."""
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
    """code-review finding (P1): a load_config -> mutate one in-memory
    field -> save_config round trip is a lost-update race against any
    other process doing the same thing concurrently (e.g. this CLI's own
    `token set` racing the running daemon's own save_config calls) -
    save_config's UPSERT always writes every column from whatever
    CompanionConfig snapshot it's handed, so the loser's save silently
    reverts every field the winner just changed, not just the one field
    the loser actually cared about. This does a single-column, read-free
    SQL UPDATE for exactly the named field(s) instead - two concurrent
    calls updating different fields can never clobber each other's
    change, because neither one ever touches a column it wasn't asked to
    set. Raises the same way save_config does if the row doesn't exist
    yet (a caller that needs to distinguish that case, like `token set`,
    should call load_config first purely as an existence check)."""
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


def load_config(path: str = DEFAULT_SESSION_REGISTRY_PATH, confirm_secrets: bool = False) -> CompanionConfig:
    """KTD3: the existing-row check, the legacy-JSON read, and the
    migration INSERT all happen inside one BEGIN IMMEDIATE transaction, so
    two processes racing this same first-post-upgrade call can't both
    insert - the loser's INSERT hits the `id = 1` conflict and becomes a
    no-op DO UPDATE against data the winner already committed, rather than
    a second row (SQLite's own default busy-timeout, 5s, is what makes the
    loser wait for the winner's transaction instead of immediately raising
    "database is locked" - comfortably longer than this transaction's own
    read-JSON-then-INSERT work ever takes). The JSON-file rename that
    follows is a separate, non-transactional filesystem step, deliberately
    outside the transaction - if the process is killed between the commit
    and the rename, the SQLite row is already durable and correct (every
    subsequent load_config call reads it directly, never re-touching the
    JSON), but the original config.json is left un-renamed at its original
    path indefinitely. This is an accepted, harmless outcome (the
    "recovery fallback" the JSON file exists for is still met - it's still
    there, just not renamed), not a bug this function tries to eliminate.

    Raises FileNotFoundError when neither a SQLite row nor a legacy JSON
    file exists - matching this function's own pre-migration behavior for
    a config that has genuinely never been written yet (the original
    JSON-only load_config raised the same error opening a nonexistent
    file); there is no meaningful "fresh default" CompanionConfig to
    return instead, since relay_url/device_token have no default value at
    all (every real caller already treats a missing config as "not set up
    yet," not as a construction the loader can synthesize itself).

    Raises secret_store.SecretStoreError when the secrets live only in the Keychain and it cannot be read.
    `confirm_secrets` is for the daemon's start, which completes the move to the Keychain."""
    conn = _connect(path)
    try:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute(f"SELECT {_CONFIG_COLUMNS} FROM config WHERE id = 1").fetchone()
        if row is not None:
            conn.commit()
            # code-review finding (P0-equivalent): this existing-row fast
            # path - the one every daemon startup actually hits - never
            # called _chmod_if_exists, unlike save_config and the migration
            # branch below, which both do. Without this, a db file whose
            # permissions were ever loosened outside this module's own
            # write paths (a backup/restore, `cp -p`, a manual edit) stays
            # loosely permissioned indefinitely - every subsequent
            # load_config call would just keep reading from it as-is.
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
        config = CompanionConfig(**{k: v for k, v in legacy_data.items() if k in _CONFIG_FIELDS and k != "cli_env"})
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
