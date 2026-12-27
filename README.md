# Companion

> **Installing it?** Start with the step-by-step guide: [INSTALL.md](INSTALL.md)
> (Mac and Linux, pairing your phone, updating, troubleshooting). The rest of
> this file is the technical reference.

Background daemon on the computer where the agents run. It holds one
persistent, auto-reconnecting connection to the relay, starts and drives
Claude Code and Codex sessions, watches the Claude sessions started
elsewhere on the computer, and encrypts everything it sends so that only the
account's phones can read it (`docs/protocol/e2ee-v1.md`).

## Setup

### Via Homebrew (recommended on a Mac)

```bash
brew tap Wadosmp4/afk-agents
brew install afk-agents
```

It also works on mainstream glibc-based Linux distributions (Ubuntu,
Debian, Fedora, and similar) as on Mac - Homebrew resolves the platform
differences itself. `brew services start afk-agents` leaves it
running in the background and auto-starting on login/reboot on both.

### From a checkout

```bash
python3 -m venv .venv          # from the repo root, shared with relay/
source .venv/bin/activate
pip install -r companion/requirements.txt
pip install .                  # from the repo root - installs the afk-agents CLI
```

## Pairing a new machine

### `setup` (recommended - any computer, in any state)

One command, whether this is your very first computer or your fifth:

```bash
afk-agents setup
```

- Already has a config? It shows a pairing code for a phone.
- No config, and you have an invitation code (one string starting with
  `AFK1.`, minted by the relay's operator with
  `python3 -m relay.bootstrap_companion --public-url ...`)? Answer "y",
  paste it, and `setup` claims this computer's first device token, saves the
  config, and shows a pairing code for your phone. `--invite <code>` skips the
  question.
- No config, but a phone that is already paired? Use the command the app shows
  under **Settings → Pair a new computer**: it carries the relay's address. `setup` then shows
  a code for that phone to approve, same as `pair` below.

### `pair` (the direct form, additional computers)

```bash
afk-agents pair --relay-url https://your-relay-host
```

This shows a QR code, and the same as one line of text, and waits. In the app
open **Settings → Pair a new computer** and scan it: your phone (already
trusted) vouches for this computer, and `pair` collects its token and saves
the config. See `relay/pairing.py` for the request, approval and claim.

### `configure` (manual fallback)

If you already have a device token some other way (scripting, etc):

```bash
afk-agents configure --relay-url wss://your-relay-host/ws/companion --device-token <token>
```

### Getting another phone a pairing code

```bash
afk-agents pairing-code
```

Shows a QR code to scan on the app's first screen, and the same as one line of
text starting with `AFKP1.`. The companion has to be running for the phone to
finish pairing: it gets the encryption keys from it. Add `--show-relay` for an
app build that asks for the relay's address.

### Where it keeps things

Everything is in `~/.config/afk-agents/`, readable by your user only. Settings
and the session list are in `session_registry.db` (SQLite). On a Mac the
secrets (the device token, the encryption keys, a Claude token or OpenAI key
you added) are in the login Keychain as entries named `afk-agents`; on Linux
they are in the same database. A `config.json` from an early version is read
once and moved over. `--config-path` on `run`, `setup`, `pair`, `configure`, `pairing-code`,
`token` and `rules` uses another place.

The folders of added Claude and Codex accounts are in `~/.afk-agents/accounts/` on a Mac and in
`~/.local/share/afk-agents/accounts/` on Linux, one for each account, readable by your user only. Claude Code or Codex
keeps the login of the account there (Claude Code on a Mac in the Keychain, under a name of its own for each folder).
What is not the account's own is a link to the usual `~/.claude` or `~/.codex`, conversations included, so nothing is
kept twice and removing an account deletes no conversation. `account_folders.py` says which is which.

## Running manually

```bash
afk-agents run
# or, from a checkout without installing:
python3 -m companion.daemon
```

## Running as a background service

**Via Homebrew** (recommended): `brew services start afk-agents` -
the formula's `service` block handles `launchd` registration for you.

**Manually**, from a checkout:

1. Copy `companion/launchd/com.afkagents.companion.plist` to
   `~/Library/LaunchAgents/`.
2. Replace `PYTHON_BIN` with your venv's `python3` path and `REPO_ROOT` with
   this checkout's absolute path.
3. `launchctl load ~/Library/LaunchAgents/com.afkagents.companion.plist`

Either way, the daemon should appear connected in the relay's device
registry within one heartbeat interval.

## Catch-up digest fast path (optional)

A catch-up digest ("Catch me up", and the summary in a handoff) is written by
a one-shot `claude` CLI subprocess. That works for every install, a
subscription login included, but each digest pays the subprocess cold start.

If you separately have Anthropic API access (`ANTHROPIC_API_KEY`, distinct
from a Pro/Max subscription's own usage), the companion can make a direct
API call to a fast model instead:

```bash
pip install anthropic   # not a default companion dependency
sqlite3 ~/.config/afk-agents/session_registry.db "UPDATE config SET digest_use_api = 1"
```

and set `ANTHROPIC_API_KEY` wherever the daemon itself runs (`launchd`'s
plist, or your shell before `afk-agents run`), then restart it.

Both steps are deliberate: having the variable in the environment alone
never turns this on, so a subscription-only user's behavior and cost never
change by accident, and any API failure falls back to the subprocess.
`anthropic` stays out of the default install, since most installs never
use it.

## Tests

```bash
pip install -r companion/requirements-dev.txt
pytest -c pyproject.toml --rootdir=. companion/tests   # from the repo root
```

Some of them run the real relay, so they need Postgres on port 5433; see
`e2e/README.md`.
