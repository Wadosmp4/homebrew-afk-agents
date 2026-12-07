"""Checks and constants shared by the action handlers and the daemon."""
from __future__ import annotations

import os
from typing import Any

# Dynamic-linker/interpreter injection vectors - a phone-supplied cli_env
# containing any of these could hijack the spawned CLI subprocess (e.g.
# loading an attacker-controlled shared library into it) regardless of
# what cli_path itself points to. Rejected outright rather than stripped,
# so a rejected change is visible (the confirm-back below still reports
# the last-accepted cli_env) instead of silently landing minus one key.
_DANGEROUS_CLI_ENV_KEYS = frozenset({
    "DYLD_INSERT_LIBRARIES",
    "DYLD_LIBRARY_PATH",
    "DYLD_FRAMEWORK_PATH",
    "DYLD_FALLBACK_LIBRARY_PATH",
    "LD_PRELOAD",
    "LD_LIBRARY_PATH",
})


def _redact_secrets(value: Any, secrets: tuple[str, ...]) -> Any:
    """Exact-substring redaction of currently-configured secret
    values (device_token, personal_oauth_token) from anything forwarded to
    the phone. Recurses through dicts/lists so it covers every event
    shape uniformly - tool_result content (str or list of content
    blocks), tool_call input (dict), assistant_message text (str) - without
    needing per-event-type handling. Applied at `_send_event` (the one
    function every live-forwarded event already passes through) and at the
    history-replay path, which bypasses `_send_event` entirely.

    `secrets` must already have falsy/empty values filtered out - an empty
    string as a `str.replace` target would insert the placeholder between
    every character."""
    if isinstance(value, str):
        for secret in secrets:
            value = value.replace(secret, "[redacted]")
        return value
    if isinstance(value, dict):
        return {key: _redact_secrets(item, secrets) for key, item in value.items()}
    if isinstance(value, list):
        return [_redact_secrets(item, secrets) for item in value]
    return value



_VALID_ACCOUNTS = frozenset({"vscode", "personal"})
# Codex's own account-mode allowlist. Deliberately a distinct frozenset from
# _VALID_ACCOUNTS above, not a shared alias - the two agents' reject paths
# must stay independent even though the values happen to read the same.
_VALID_CODEX_ACCOUNTS = frozenset({"vscode", "personal"})


def _is_valid_remote_cli_path(cli_path: str) -> bool:
    """A phone-supplied cli_path is a code-execution-adjacent primitive
    (it's what gets spawned for every subsequent session on this Mac) -
    this doesn't try to whitelist a specific binary name (users legitimately
    point this at a custom claude build or wrapper script), but does
    require it to be an absolute path to a file that already exists on this
    machine and is executable. That closes the sharpest edge of "any phone
    token can point the companion at an arbitrary path" - it can only ever
    select among executables already present on disk, not stage a brand
    new one via this action alone."""
    if not os.path.isabs(cli_path):
        return False
    try:
        return os.path.isfile(cli_path) and os.access(cli_path, os.X_OK)
    except OSError:
        return False
