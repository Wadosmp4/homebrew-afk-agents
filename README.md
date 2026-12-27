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

```bash
afk-agents setup AFK2....      # the command on the app's first screen
```

What it does depends on the code it is given (`companion/invite.py`), and
on what the computer knows already:

- **`AFK2.`**, from the app's first screen: makes a new account at the
  address inside the code, saves the config, and shows a pairing code for the
  phone. It asks nothing.
- **`AFK1.` without a one-time code**, from the app under
  **Settings → Pair a new computer**: shows a code for that phone to approve,
  same as `pair` below.
- **`AFK1.` with a one-time code**, an invitation minted by the relay's
  operator with `python3 -m relay.bootstrap_companion --public-url ...`:
  claims this computer's first device token, saves the config, and shows a
  pairing code for the phone. `--invite <code>` is the same as the code alone.
- **No code, on a computer that is set up**: shows a new pairing code for a
  phone. If the relay no longer accepts its login, it makes a new account, or
  first asks whether the phone is still paired when it knew one.
- **No code, with `--relay-url` or `AFK_RELAY_URL`**: makes a new account on
  that relay. This is for a relay of your own.
- **None of these**: says where in the app the command is. The public
  service's address is not in this code.

A computer whose account has a phone stays in that account, whatever the code.
For a code that names another address, `setup` says so and prints the command
that switches on purpose: `afk-agents setup --switch <code>`. It leaves the
account, sends its login nowhere, and does what the code says.
If the saved address no longer answers, the relay may have moved. `setup` names
both addresses and asks before it shows this computer's login to the other one;
without a terminal the answer is no. If the login works there, only the address
is replaced.
When the relay takes no new accounts (closed, or today's limit is reached),
`setup` says so and asks for an invitation code.

### `pair` (the direct form, additional computers)

```bash
afk-agents pair --relay-url https://your-relay-host
```

Needs a phone that is already paired with that relay, because the phone approves
this computer.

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
finish pairing: it gets the encryption keys from it. Plain `afk-agents setup`
does the same on a computer that is set up. Add `--show-relay` for an
app build that asks for the relay's address.

### Is it connected?

```bash
afk-agents status
```

Says whether your phone can reach this computer, since when, and what to do if
it cannot. Exits with 1 when it cannot.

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
