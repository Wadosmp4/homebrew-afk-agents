# Getting started with AFK Claude

AFK Claude lets you watch your Claude Code and Codex sessions from your phone, answer their questions, approve or deny the commands they want to run, and send them new instructions.

It has two parts you install:

| Part | Where it runs | What it does |
|---|---|---|
| **Companion** (this package) | Your Mac or Linux computer | Starts and watches the sessions |
| **App** | Your phone | Where you read, approve and reply |

Your code stays on your computer. Only the session messages (what Claude says, the commands it asks to run, your replies) pass through our service on their way between the two.

## What you need

- A **Mac** or a **Linux** computer (Ubuntu, Debian, Fedora and similar). Windows works only through WSL2 - see [Windows](#windows).
- **Claude Code installed and signed in on that computer.** Install it from the official Claude Code instructions, then run `claude` once in a terminal and log in. The companion uses that login (and, with the Homebrew install, that installed copy).
- **Homebrew** (`brew.sh`) on a Mac. On Linux the [pip route](#linux-without-homebrew-recommended-on-linux) is simpler.
- The **AFK Claude app** on your phone, and the **invitation code** you were sent (one long string starting with `AFK1.`).

## 1. Install the companion

**On a Mac** (Homebrew). On Linux, skip to [Linux without Homebrew](#linux-without-homebrew-recommended-on-linux) and come back to step 2.

```bash
brew tap Wadosmp4/afk-claude
brew install afk-claude-companion
```

Check it worked:

```bash
afk-claude-companion --help
```

## 2. Connect the computer

Run this:

```bash
afk-claude-companion setup
```

It asks whether you have an invitation code: answer `y` and paste the invitation code you were sent. (It is one long string starting with `AFK1.`)

It then prints a **6-digit code**. Keep that window open for the next step. The code works once and expires after a few minutes. If it runs out, run `afk-claude-companion setup` again for a fresh one.

## 3. Install the app and pair your phone

1. Install the AFK Claude app using the link you were sent (see [Installing the app](#installing-the-app)).
2. Open it. On the first screen, enter the 6-digit code from step 2.
3. You should land on **Your computers**, with your computer listed.

## 4. Keep the companion running

(On Linux with the pip route, the user service in that section does this.)

The companion has to be running for your phone to see the computer. Start it now and have it start by itself at every login:

```bash
brew services start afk-claude-companion
```

(Prefer to run it by hand? `afk-claude-companion run` in a terminal. It stops when you close the terminal.)

Your computer should now show **Online** in the app. Tap **View sessions**, pick a project and start a session.

## Using Codex too (optional)

Claude Code works out of the box. Codex sessions are optional and need an extra component that the Homebrew install does **not** include yet. To use Codex, install the companion with `pip` instead and ask for the Codex extra:

```bash
python3 -m venv ~/.afk-claude && ~/.afk-claude/bin/pip install "remote-claude-companion[codex] @ git+https://github.com/Wadosmp4/homebrew-afk-claude.git"
```

(See [Linux without Homebrew](#linux-without-homebrew-recommended-on-linux) for running it.) Then sign in to Codex on that computer, or give it its own OpenAI key (see [A separate login or key](#a-separate-login-or-key-optional)). If you only use Claude, skip this: picking Codex in the app will say it couldn't start.

## A separate login or key (optional)

By default sessions use whatever Claude Code or Codex is already signed in with on that computer. If you want sessions started from the app to use a different Claude login or a separate OpenAI key, set it **on the computer**, in its own terminal:

```bash
claude setup-token                       # prints a token for a second Claude login
afk-claude-companion token set claude    # paste it when asked (the input is hidden)
afk-claude-companion token set codex     # the same, for an OpenAI key
```

Then restart the companion. In the app, **Settings → Claude account for new sessions** lets you choose between the computer's own login and this one. The token or key is stored on that computer only: the app never asks for it, never sends it, and the relay refuses any message that carries one.

## Adding another computer

On the new computer, install the companion (step 1), then run:

```bash
afk-claude-companion setup
```

In the app, open **Home → Add a computer** and copy the connect command it shows, then run it on the new computer. It prints a 6-digit code. Back in the app, tap **Enter the 6-digit code** and type it. You can give the computer a name there.

## Installing the app

| Phone | How |
|---|---|
| **Android** | Open the install link you were sent on the phone. Android will ask to allow installs from your browser - allow it for this one install. |
| **iPhone** | Open the TestFlight invitation you were sent, install TestFlight if asked, then install AFK Claude from it. |

The app is a test version. Updates arrive the same way: a new link (Android) or an update in TestFlight (iPhone).

## Updating the companion

```bash
afk-claude-companion update
```

It finds the newest version, upgrades whatever way you installed it (Homebrew or pip), and restarts the companion for you. If a session is running it stops and tells you, because a restart cuts a turn in progress; finish the session, or add `--force` to update anyway. `afk-claude-companion update --check` only reports whether a newer version exists, and `--dry-run` shows what it would run.

`update` exists from version 0.3.1. On 0.3.0, update once by hand, and from then on use the command:

```bash
brew update
brew upgrade afk-claude-companion
brew services restart afk-claude-companion
```

## Something isn't working

| What you see | What to do |
|---|---|
| The app says your computer is **Offline** | Is the companion running? `brew services list` should show `afk-claude-companion started`. If not: `brew services start afk-claude-companion`. If it says started and the app still says Offline, run `brew services restart afk-claude-companion`, wait a minute, then pull down on the app's Home screen. |
| "That code is incorrect" when pairing the **phone** | The code expired or was already used. Run `afk-claude-companion pairing-code` on the computer for a new one. |
| "That code is incorrect, already used, or unknown" in **Settings → Pair a new computer** | That screen only takes a code from `afk-claude-companion setup` on a *different* computer that is waiting to join. To pair a phone, use the first-launch screen instead. |
| Claude answers **"Not logged in · Please run /login"**, or nothing starts | Claude Code is not signed in on that computer. Make sure `claude --version` works in a terminal there, then run `claude` and sign in. |
| Opening a project from the app does nothing, or file editing never loads | The companion is out of date. Run `afk-claude-companion update` (see above). |
| Everything looks stuck | `brew services restart afk-claude-companion`, then close and reopen the app. |

**On Linux** (the pip route), use the user service instead of `brew services`: `systemctl --user status afk-claude-companion` shows whether it is running, and `systemctl --user restart afk-claude-companion` restarts it. Run the program itself as `~/.afk-claude/bin/afk-claude-companion`.

Still stuck? Send whoever invited you the output of `brew services list` (Mac) or `systemctl --user status afk-claude-companion` (Linux), the output of `afk-claude-companion --help`, and what the app shows.

## Windows

The companion does not run natively on Windows. If you use **WSL2** (Windows Subsystem for Linux, with Ubuntu), follow [Linux without Homebrew](#linux-without-homebrew-recommended-on-linux) inside the Ubuntu terminal - it behaves like a Linux computer. The projects you want to work on need to live inside WSL. The user service needs systemd to be turned on in WSL; if `systemctl --user` says it cannot connect, run `~/.afk-claude/bin/afk-claude-companion run` in a terminal and leave it open instead. This route has not been tested by the project, so expect some rough edges.

## Linux without Homebrew (recommended on Linux)

On Linux this is usually simpler than Homebrew: it needs only Python 3.10 or newer and git (plus Claude Code signed in, as above). On Debian or Ubuntu, first run `sudo apt install python3-venv git` (other distributions have the same packages under similar names).

```bash
python3 -m venv ~/.afk-claude
~/.afk-claude/bin/pip install "git+https://github.com/Wadosmp4/homebrew-afk-claude.git@v0.6.0"
~/.afk-claude/bin/afk-claude-companion setup
```

`setup` works exactly as in step 2 above. To keep the companion running and start it automatically, add it as a user service. Create `~/.config/systemd/user/afk-claude-companion.service`:

```ini
[Unit]
Description=AFK Claude companion
After=network-online.target

[Service]
ExecStart=%h/.afk-claude/bin/afk-claude-companion run
Restart=always
RestartSec=5

[Install]
WantedBy=default.target
```

then run:

```bash
systemctl --user daemon-reload
systemctl --user enable --now afk-claude-companion
loginctl enable-linger "$USER"      # keeps it running when you are logged out
systemctl --user status afk-claude-companion
```

To update later: `~/.afk-claude/bin/afk-claude-companion update` (version 0.3.1 and newer; it restarts the service for you). On 0.3.0, once by hand: `~/.afk-claude/bin/pip install --upgrade "git+https://github.com/Wadosmp4/homebrew-afk-claude.git@<new version>"`, then `systemctl --user restart afk-claude-companion`. To use Codex as well, add the extra: `pip install "remote-claude-companion[codex] @ git+https://github.com/Wadosmp4/homebrew-afk-claude.git@v0.6.0"`.

## Other ways to run it

Without Homebrew or systemd (for example on a Mac), use the same `pip` install above and start it yourself with `~/.afk-claude/bin/afk-claude-companion run` (it stops when the terminal closes).

## Your privacy and your control

- The companion only starts and watches sessions on your computer. The app can only act through it.
- Each phone and each computer has its own key. In the app, **Settings → Paired devices → Revoke** cuts one off at once, for example a lost phone.
- Session messages pass through our service between your computer and your phone, so don't put anything in a session you wouldn't want it to carry.
- Commands that Claude wants to run wait for your approval in the app, unless you chose a more automatic permission mode for a session.

## Removing it

```bash
brew services stop afk-claude-companion
brew uninstall afk-claude-companion
brew untap Wadosmp4/afk-claude
rm -rf ~/.config/remote-claude-companion
```

Then revoke the computer in the app under **Settings → Paired devices**.
