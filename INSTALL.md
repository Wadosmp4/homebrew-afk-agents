# Getting started with AFK Agents

AFK Agents lets you watch your Claude Code and Codex sessions from your phone, answer their questions, approve or deny the commands they want to run, and send them new instructions.

It has two parts you install:

| Part | Where it runs | What it does |
|---|---|---|
| **Companion** (this package) | Your Mac or Linux computer | Starts and watches the sessions |
| **App** | Your phone | Where you read, approve and reply |

Your code stays on your computer. Only the session messages (what Claude says, the commands it asks to run, your replies) pass through our service on their way between the two, encrypted so that only your computer and your phone can read them.

## What you need

- A **Mac** or a **Linux** computer (Ubuntu, Debian, Fedora and similar). Windows works only through WSL2 - see [Windows](#windows).
- **Claude Code installed and signed in on that computer.** Install it from the official Claude Code instructions, then run `claude` once in a terminal and log in. The companion uses that login (and, with the Homebrew install, that installed copy).
- **Homebrew** (`brew.sh`) on a Mac. On Linux the [pip route](#linux-without-homebrew-recommended-on-linux) is simpler.
- The **AFK Agents app** on your phone, and the **invitation code** you were sent (one long string starting with `AFK1.`).

## 1. Install the companion

**On a Mac** (Homebrew). On Linux, skip to [Linux without Homebrew](#linux-without-homebrew-recommended-on-linux) and come back to step 4.

```bash
brew tap Wadosmp4/afk-agents
brew install afk-agents
```

Check it worked:

```bash
afk-agents --help
```

## 2. Start the companion

(On Linux with the pip route, set up the user service from [that section](#linux-without-homebrew-recommended-on-linux) instead.)

The companion has to be running for your phone to see the computer. Start it now and have it start by itself at every login:

```bash
brew services start afk-agents
```

It waits until the computer is connected in the next step. (Prefer to run it by hand? `afk-agents run` in a terminal. It stops when you close the terminal.)

## 3. Connect the computer

Run this:

```bash
afk-agents setup
```

It asks whether you have an invitation code: answer `y` and paste the invitation code you were sent. (It is one long string starting with `AFK1.`)

It then shows a **QR code**, with the same thing as one line of text under it (starting with `AFKP1.`). Keep that window open for the next step. The code works once and expires after a few minutes. If it runs out, run `afk-agents setup` again for a fresh one.

## 4. Install the app and pair your phone

1. Install the AFK Agents app using the link you were sent (see [Installing the app](#installing-the-app)).
2. Open it. On the first screen, tap **Scan the QR code** and point the camera at the computer's screen. If you cannot scan, paste the `AFKP1.` line instead.
3. You should land on **Sessions**, with your computer's name and a green dot at the top. Tap **New session**, pick a project and start.

If it says the computer is offline, the companion is not running: go back to step 2.

## Using Codex too (optional)

Claude Code works out of the box. Codex sessions are optional and need an extra component that the Homebrew install does **not** include yet. To use Codex, install the companion with `pip` instead and ask for the Codex extra:

```bash
python3 -m venv ~/.afk-agents && ~/.afk-agents/bin/pip install "afk-agents[codex] @ git+https://github.com/Wadosmp4/homebrew-afk-agents.git"
```

(See [Linux without Homebrew](#linux-without-homebrew-recommended-on-linux) for running it.) Then sign in to Codex on that computer, or give it its own OpenAI key (see [A separate token or key](#a-separate-token-or-key-optional)). If you only use Claude, skip this: picking Codex in the app will say it couldn't start.

## Several accounts (optional, part of Pro)

By default sessions use whatever Claude Code or Codex is already signed in with on that computer. If you have more than one account of yours, for example one for work and a private one, you can add the others and choose one for each session.

1. In the app, open **Settings → Claude and Codex accounts → Add a Claude account** (or a Codex one) and give it a name.
2. The app shows one command. Copy it and run it in a terminal on the computer. A browser opens: **choose the right account there**, because it often has the other one open already.
3. The account shows as signed in by itself. You never type a password into the app.

An account whose folder is signed in already, for example after the companion was installed anew, is listed without these steps. You can rename it in the app.

After that, **New session** asks which account to use and remembers it for each project. In a session, tap its name and then **Hand over to…** to go on with another account: a new chat opens there with the whole conversation, and the old one stays as it is.

**When a session reaches its usage limit**, a card at the end of the chat shows how it can go on: with another account, with another model, or by itself when the limit resets. Turn on **Offer my other accounts at a limit** on the accounts page, or on the card, to have your other accounts offered there. The app never changes accounts by itself. Before you use this, check that the terms of your accounts allow it, and that a company account's conversations may go to another one.

**Going on by itself** needs no phone: your computer sends a short message once the limit has reset. Leave it plugged in with the lid open. A computer that was asleep goes on when it wakes up, and after more than 12 hours it asks you first.

Good to know:

- **All Claude accounts on a computer share its conversations and what Claude remembers about your projects.** That is what lets a chat go on with another account, and it means that a private account can see notes from work on the same computer. If that is not what you want, use a separate user account of the computer.
- Your settings, commands, skills and rules are shared too. **Tools that need a sign-in of their own (MCP servers, plugins) have to be signed in to again for each account.**
- Signing in to another account in VS Code or in a terminal changes only the **Computer's login**. A chat that would move to another account that way asks you first.
- A key or a gateway that you have set up for Claude Code on this computer is used with the **Computer's login** only.
- Removing an account in the app signs it out on the computer. Its chats stay and can still be read.
- A company account that deletes old conversations sooner than this computer does cannot be used here, because it would delete those of your other accounts as well. The app says so.

## A separate token or key (optional)

If an account cannot be signed in to with the steps above, you can save a Claude token or an OpenAI key **on the computer**, in its own terminal:

```bash
claude setup-token                       # prints a token for a second Claude login
afk-agents token set claude    # paste it when asked (the input is hidden)
afk-agents token set codex     # the same, for an OpenAI key
```

Then restart the companion. In the app it is listed under **Settings → Claude and Codex accounts** as **My token** or **My key**, and it can be used and removed like any other account. The token or key is stored on that computer only: the app never asks for it, never sends it, and the relay refuses any message that carries one.

## Adding another computer

On the new computer, install and start the companion (steps 1 and 2). Then, in the app, open **Settings → Pair a new computer**. It shows a command starting with `afk-agents setup --invite`: copy it to the new computer and run it there. It shows a QR code; back in the app, tap **Scan the QR code**. You can give the computer a name first.

## Installing the app

| Phone | How |
|---|---|
| **Android** | Open the install link you were sent on the phone. Android will ask to allow installs from your browser - allow it for this one install. |
| **iPhone** | Open the TestFlight invitation you were sent, install TestFlight if asked, then install AFK Agents from it. |

The app is a test version. Updates arrive the same way: a new link (Android) or an update in TestFlight (iPhone).

## Updating the companion

```bash
afk-agents update
```

It finds the newest version, upgrades whatever way you installed it (Homebrew or pip), and restarts the companion for you. If a session is at work it stops and tells you, because a restart cuts off a turn in progress; wait until it is done, or add `--force` to update anyway. An idle session does not matter: your next message takes it up again. `afk-agents update --check` only reports whether a newer version exists, and `--dry-run` shows what it would run.

`update` exists from version 0.3.1. On 0.3.0, update once by hand, and from then on use the command:

```bash
brew update
brew upgrade afk-agents
brew services restart afk-agents
```

## Something isn't working

| What you see | What to do |
|---|---|
| The app says your computer is **Offline** | Is the companion running? `brew services list` should show `afk-agents started`. If not: `brew services start afk-agents`. If it says started and the app still says Offline, run `brew services restart afk-agents`, wait a minute, then pull down on the app's Home screen. |
| "That code is incorrect" when pairing the **phone** | The code expired or was already used. Run `afk-agents pairing-code` on the computer for a new one. |
| "That code is incorrect, already used, or unknown" in **Settings → Pair a new computer** | The code expired or was already used. Run the command that screen shows again, on the computer you are adding. To pair a phone, use the first-launch screen instead. |
| Claude answers **"Not logged in · Please run /login"**, or nothing starts | Claude Code is not signed in on that computer. Make sure `claude --version` works in a terminal there, then run `claude` and sign in. |
| Opening a project from the app does nothing, or file editing never loads | The companion is out of date. Run `afk-agents update` (see above). |
| Everything looks stuck | `brew services restart afk-agents`, then close and reopen the app. |

**On Linux** (the pip route), use the user service instead of `brew services`: `systemctl --user status afk-agents` shows whether it is running, and `systemctl --user restart afk-agents` restarts it. Run the program itself as `~/.afk-agents/bin/afk-agents`.

Still stuck? Send whoever invited you the output of `brew services list` (Mac) or `systemctl --user status afk-agents` (Linux), the output of `afk-agents --help`, and what the app shows.

## Windows

The companion does not run natively on Windows. If you use **WSL2** (Windows Subsystem for Linux, with Ubuntu), follow [Linux without Homebrew](#linux-without-homebrew-recommended-on-linux) inside the Ubuntu terminal - it behaves like a Linux computer. The projects you want to work on need to live inside WSL. The user service needs systemd to be turned on in WSL; if `systemctl --user` says it cannot connect, run `~/.afk-agents/bin/afk-agents run` in a terminal and leave it open instead. This route has not been tested by the project, so expect some rough edges.

## Linux without Homebrew (recommended on Linux)

On Linux this is usually simpler than Homebrew: it needs only Python 3.10 or newer and git (plus Claude Code signed in, as above). On Debian or Ubuntu, first run `sudo apt install python3-venv git` (other distributions have the same packages under similar names).

```bash
python3 -m venv ~/.afk-agents
~/.afk-agents/bin/pip install "git+https://github.com/Wadosmp4/homebrew-afk-agents.git@v0.10.2"
```

Then add it as a user service, which keeps it running and starts it by itself. Do this before connecting the computer: your phone gets its encryption keys from the running companion, and the pairing code lives only a few minutes. Create `~/.config/systemd/user/afk-agents.service`:

```ini
[Unit]
Description=AFK Agents companion
After=network-online.target

[Service]
ExecStart=%h/.afk-agents/bin/afk-agents run
Restart=always
RestartSec=5

[Install]
WantedBy=default.target
```

then run:

```bash
systemctl --user daemon-reload
systemctl --user enable --now afk-agents
loginctl enable-linger "$USER"      # keeps it running when you are logged out
systemctl --user status afk-agents
```

It waits until the computer is connected. Do that now, exactly as in step 3 above:

```bash
~/.afk-agents/bin/afk-agents setup
```

To update later: `~/.afk-agents/bin/afk-agents update` (version 0.3.1 and newer; it restarts the service for you). On 0.3.0, once by hand: `~/.afk-agents/bin/pip install --upgrade "git+https://github.com/Wadosmp4/homebrew-afk-agents.git@<new version>"`, then `systemctl --user restart afk-agents`. To use Codex as well, add the extra: `pip install "afk-agents[codex] @ git+https://github.com/Wadosmp4/homebrew-afk-agents.git@v0.10.2"`.

## Other ways to run it

Without Homebrew or systemd (for example on a Mac), use the same `pip` install above and start it yourself with `~/.afk-agents/bin/afk-agents run` (it stops when the terminal closes).

## Your privacy and your control

- The companion only starts and watches sessions on your computer. The app can only act through it.
- Each phone and each computer has its own key. In the app, open **Settings**, tap the device and then **Revoke** to cut it off at once, for example a lost phone.
- Session messages are encrypted between your computer and your phone. Our service carries them but cannot read them. It can still see that your devices are talking, when, and how much.
- On a Mac, the computer's login and any Claude or Codex token you added are kept in your Keychain, with nothing to click. On Linux they are kept in a file only your user can read. A program running as you can still ask the Keychain for them, so this guards against stolen files and backups, not against such a program. If you ever go back to an older version of the companion on a Mac, run `afk-agents setup` again.
- Commands that Claude wants to run wait for your approval in the app, unless you chose a more automatic permission mode for a session.
- Claude sessions the companion starts are told not to read the companion's own passwords, look them up in the Keychain or list their environment variables. The logins of your added accounts are kept from them in the same way. This is a precaution, not a wall: an agent allowed to run any command can still get around it. Codex sessions do not have it yet: one can read what your user can read, the logins of the other accounts included.

## Removing it

If you added accounts, remove them in the app first, under **Settings → Claude and Codex accounts**: that signs them out on the computer. Your conversations stay, because they are where Claude Code always keeps them.

```bash
brew services stop afk-agents
brew uninstall afk-agents
brew untap Wadosmp4/afk-agents
rm -rf ~/.config/afk-agents ~/.afk-agents/accounts
```

On a Mac, the saved logins are Keychain entries named `afk-agents`. Delete them in Keychain Access.

On Linux (the pip route):

```bash
systemctl --user disable --now afk-agents
rm ~/.config/systemd/user/afk-agents.service
systemctl --user daemon-reload
rm -rf ~/.afk-agents ~/.config/afk-agents ~/.local/share/afk-agents
```

Then revoke the computer in the app: **Settings**, the computer's name, **Revoke**.
