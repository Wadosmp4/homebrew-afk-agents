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
- A **phone** for the AFK Agents app. You need no account and no invitation: connecting the computer makes the account.

## 1. Install the app

Install AFK Agents on your phone (see [Installing the app](#installing-the-app)) and open it. Its first screen shows the command that you will run on the computer in step 3.

## 2. Install and start the companion

**On a Mac** (Homebrew). On Linux, use [Linux without Homebrew](#linux-without-homebrew-recommended-on-linux) for this step and then go on with step 3.

```bash
brew tap Wadosmp4/afk-agents
brew install afk-agents
```

Check it worked:

```bash
afk-agents --help
```

The companion has to be running for your phone to see the computer. Start it now and have it start by itself at every login:

```bash
brew services start afk-agents
```

It waits until the computer is connected in the next step. (Prefer to run it by hand? `afk-agents run` in a terminal. It stops when you close the terminal.)

## 3. Connect the computer to your phone

1. Open the app. Its first screen shows a command that starts with `afk-agents setup AFK2.`. Copy it, or share it to the computer, for example in a message to yourself.
2. Run that command in a terminal on the computer. It makes your account and shows a **QR code**, with the same thing as one line of text under it (starting with `AFKP1.`).
3. In the app, tap **Scan the QR code** and point the camera at the computer's screen. If you cannot scan, paste the `AFKP1.` line instead.
4. You should land on **Sessions**, with your computer's name and a green dot at the top. Tap **New session**, pick a project and start.

The long part of the command only says where our service is. It is not a password.

The QR code works once and expires after a few minutes. For a new one, run `afk-agents setup`: the computer is connected by then, so the long part is not needed again.

If the app says the computer is offline, the companion is not running: go back to step 2.

### If you were sent an invitation code

It is one long string starting with `AFK1.`, and it works even when the service takes no new accounts. Run this instead of the command in the app, then scan the QR code as above:

```bash
afk-agents setup --invite AFK1....
```

An invitation works once and for a few minutes. If it has expired, ask for a new one.

## Using Codex too (optional)

Claude Code works out of the box. Codex sessions are optional and need an extra component that the Homebrew install does **not** include yet. To use Codex, install the companion with `pip` instead and ask for the Codex extra:

```bash
python3 -m venv ~/.afk-agents && ~/.afk-agents/bin/pip install "afk-agents[codex] @ git+https://github.com/Wadosmp4/homebrew-afk-agents.git"
```

(See [Linux without Homebrew](#linux-without-homebrew-recommended-on-linux) for running it.) Then sign in to Codex on that computer, or give it its own OpenAI key (see [A separate token or key](#a-separate-token-or-key-optional)). If you only use Claude, skip this: picking Codex in the app will say it couldn't start.

The app offers the models that Codex on that computer lists for the account, and Codex's own default. The list is brought up to date when a session starts, and otherwise asked for at most once a day. If a model you chose is gone later, the session goes on with the default and says so.

### What Codex may do by itself

Two choices in the app, for a new session and in the menu of a running one, decide this together. The **sandbox** says what Codex may do without a word, and **Permissions** says who answers when it wants more: you (**Ask me**, which is preselected), or Codex's own reviewer (**Codex decides**).

| | Ask me | Codex decides |
|---|---|---|
| **Workspace write** | Codex works in the project, and in temporary folders, by itself. It asks you before anything beyond that: other folders, commands that go online, risky commands. | The same, but its reviewer decides about anything beyond the project. |
| **Read-only** | Codex looks around by itself. It asks you before it changes a file or does anything else. | The same, but its reviewer decides about every change. |
| **Full access** | Nothing is out of bounds here, so Codex asks you before every change and every command that does more than look. What you allow can reach the whole computer. | Codex does everything by itself, anywhere on the computer. |

- A question waits until you answer it. Nothing is allowed because time ran out, a connection was lost or something crashed: if the session or its turn ends first, the question is dropped and the command does not run.
- **Searching the web is not asked about**, with either choice. Codex's search runs at OpenAI and not on your computer.
- One Allow is for one command. A program it starts gets no more input from Codex afterwards. What a command leaves running in the background (`npm run dev &`) goes on, also after Cancel and after the session.
- **An Allow for a command that runs files of the project covers what these files hold by then.** `npm test` runs whatever the tests and the `package.json` say at that moment, and with **Workspace write** Codex may have changed them without asking. That is so for a single Allow as well as for **Always allow**.
- **A program that watches files runs what Codex writes later**, without another question: a development server or a test watcher, whether Codex started it or you did in your terminal. It runs with the rights it was started with, and not in Codex's sandbox when it was started outside of it.
- **Cancel** ends the command that runs, with everything it started, and the subagents. The app says that Codex is waiting for you once they are gone. The next message goes on in the same conversation. The same happens when you change one of the two choices and write, and when you end the session.
- **Always allow** is for one exact command in one folder, or for edits to ordinary files in one project. For commands it is only there with **Full access** and **Read-only**: with **Workspace write** Codex may change files without asking, and could change what such a command runs. The usual commands that push, publish, deploy, delete folders or name a well-known place of keys and logins (`.env`, `~/.ssh`, `~/.aws`, `~/.netrc` and the like) are recognised by how they are written and asked about every time. That list is a help and not a wall: it does not know every tool or every file with a secret in it, and a script or a program of your project can do any of this without its name saying so. Allow for good only what you know. With edits and a command both allowed for good, an agent can change what the command does and then run it.
- With a link in the project, the card says which file or folder it leads to. An Allow no longer counts if the link leads somewhere else by then. A link that is changed in the instant between your answer and the command cannot be noticed.
- What you write beside a Deny reaches Codex as a message, so it knows why.
- A change of either choice counts from your next message. Codex stops what it is doing then, its subagents included, and goes on with your message. Until then it works under the old choice.
- Sessions that were started before the companion could do this, or from an app that does not have the choice yet, go on with **Codex decides**.

### What you set up in Codex yourself

Sessions from the phone use your own Codex settings, with these differences:

- **Your rules count.** What you allowed for good in Codex on the computer (`~/.codex/rules`, or a tool of an MCP server set to `approve`) runs without a question here too, also with **Ask me**.
- **Your MCP servers work.** Codex asks before it uses one of their tools, except for a tool whose server says that it only reads, or that it destroys nothing and stays on this computer. To be asked about those too, put `default_tools_approval_mode = "prompt"` under the server in `~/.codex/config.toml`. Codex also reads what a server offers as a resource without asking, and that setting does not change it.
- **A hook or an MCP server that may run a program from the project is off** with **Ask me** and **Workspace write**, and the chat says which: Codex may change that file without asking, and your computer would then run it outside of Codex's sandbox. To use it here, keep a copy outside the project and name that one with its full path in `~/.codex/config.toml` or `hooks.json`, or choose **Read-only** or **Full access**, where Codex asks before each change.
  - The companion goes by what your settings say, and it can be wrong both ways. One can be off that would have done no harm. And it can miss one: a program it does not know, a program outside the project that takes code or settings from it (an `.npmrc`, an `.env`, a `.venv`, a list of servers), a program in a temporary folder, where Codex may write as well, or one that appears in the project just before a start. What runs in a container is not checked. If you are not sure about yours, choose **Read-only**.
- **MCP servers are started outside the project** with **Ask me** and **Workspace write**, in an empty, write-protected folder of the companion's, so that they pick up nothing Codex put into the project. Servers that have a `cwd` of their own or are given a path that begins at the project, such as `.` or `./data`, are still started in the project, and so are those of plugins. Codex does not tell a server which project it is for. One that goes by the folder it is started in may therefore not start, which the chat says, or find nothing there. Give it the project's full path in its settings, as an argument or as `cwd`.
- **Your hooks run**, except those that answer Codex's permission questions (`PermissionRequest`): here you are the one who answers.
- **Your plugins and skills work**, except when a plugin allows its own tools. That is its author's word and not yours, so sessions from the phone then run without your plugins. In the terminal nothing changes.
- **Other parts of Codex are off** in these sessions, whatever your settings say: goals and memories, because Codex then starts work by itself, and everything we have not been able to check, such as apps, the browser, computer use and making images.

**On Linux, Codex sessions have not been tried yet.** All of this was checked on a Mac.

**Ask me** only works with a version of Codex that was checked for all this. The companion brings one. If it finds another one, or a part that your organisation switched on, it says so and does not start such a session. **Codex decides** still works.

### Projects with Codex settings of their own

A project can bring settings, rules and MCP servers for Codex in a `.codex` folder. Codex only uses them in folders that are marked as trusted, and there they can allow commands and tools **without a question**, also with **Ask me**. The app says so at the start of a session in such a project: "This project has its own Codex settings. They can allow things without asking you."

A folder you trusted in Codex yourself keeps its settings. The companion marks none. Up to version 0.10.3 it did, without telling you: each folder in which a Codex session was started from the phone with Workspace write or Full access was marked for good. The two cannot be told apart, so the companion leaves the list to you:

1. Open `~/.codex/config.toml` in an editor. Accounts you added use the same file.
2. Each trusted folder is two lines: `[projects."/the/folder"]` and below it `trust_level = "trusted"`.
3. Delete the two lines of a folder you do not want trusted, and save. Sessions that start afterwards no longer use what the project brings.

## Several accounts (optional, part of Pro)

By default sessions use whatever Claude Code or Codex is already signed in with on that computer. If you have more than one account of yours, for example one for work and a private one, you can add the others and choose one for each session.

1. In the app, open **Settings → Claude and Codex accounts → Add a Claude account** (or a Codex one) and give it a name.
2. The app shows one command. Copy it and run it in a terminal on the computer. A browser opens: **choose the right account there**, because it often has the other one open already.
3. The account shows as signed in by itself. You never type a password into the app.

An account whose folder is signed in already, for example after the companion was installed anew, is listed without these steps. You can rename it in the app.

After that, **New session** asks which account to use and remembers it for each project. In a session, tap its name and then **Hand over to…** to go on with another account: a new chat opens there with the whole conversation, and the old one stays as it is.

**When a session reaches its usage limit**, a card at the end of the chat shows how it can go on: with another account, with another model, or by itself when the limit resets. The app never changes accounts by itself: nothing moves until you tap. Before you use this, check that the terms of your accounts allow it, and that a company account's conversations may go to another one. If not, turn off **Offer my other accounts at a limit** on the accounts page.

**Going on by itself** needs no phone: your computer sends a short message once the limit has reset. Leave it plugged in with the lid open. A computer that was asleep goes on when it wakes up. More than an hour after the limit has ended, it asks you on the phone first.

**Chats you started on the computer** can go on by themselves too, with Pro: Claude Code in VS Code or in a terminal that was closed, and Codex in a terminal left open. Claude Code in a terminal left open goes on by itself after a 5-hour limit, without this. After a weekly limit that is over in more than a day it does not, and then this helps there too. This is off at first. The card of such a chat offers it once, and **Go on by itself after a limit** in the app's Settings turns it on or off, for each computer. The chat goes on in a copy, which starts once the limit is over and nobody has used keyboard or mouse for ten minutes. The old chat stays as it is. The computer has to be awake here too, and more than an hour late it asks you on the phone first.

- **It needs a tap on the phone** when you ended the chat yourself (Esc, `/exit`, `/clear`), when it was started with options that a copy would not have, or when the computer cannot tell. The card says why. What you do at the computer after that tap counts again.
- **On Linux each of these chats needs a tap**, and has to be closed first: the companion cannot tell there whether somebody is using the computer.
- **The copy asks as Claude Code or Codex normally does.** What your own settings allow runs without a question, for example `allow` rules, or commands in Claude Code's sandbox. A copy does not have the options the old chat was started with, so after your tap it may do what they did not allow.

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

On the new computer, install and start the companion (step 2). Then, in the app, open **Settings → Pair a new computer**. It shows a command starting with `afk-agents setup --invite`: copy it to the new computer and run it there. It shows a QR code; back in the app, tap **Scan the QR code**. You can give the computer a name first.

Did you run the command from a phone's first screen (`AFK2.`) on that computer already? Then it has an account of its own, which your phone does not see. Run the command from **Settings → Pair a new computer** on it now: the computer moves to your account. If the command says to restart the companion afterwards, do that.

If the computer is connected to another service than the one in the command, it stays where it is and says so, with the command that switches: `afk-agents setup --switch` and the code. If its service does not answer, `setup` names the address in the code and asks before it goes there. Say yes only when the code is from your own app.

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
| `setup` says to open the app | This computer does not know yet where our service is. Run the whole command that the app shows, with the long part (step 3). |
| `setup` says the service is not taking new accounts, or that a limit was reached | Sign-up is closed for the moment, or today's number of new accounts is used up, for everybody or for your network. Try again tomorrow. If you were sent an invitation code, paste it when `setup` asks for it. |
| `setup` says the account had no phone | An account that never paired a phone is deleted after 7 days. Nothing is lost: `setup` makes a new one, so just scan the code it shows. |
| "That code is incorrect" when pairing the **phone** | The code expired or was already used. Run `afk-agents pairing-code` on the computer for a new one. |
| "That code is incorrect, already used, or unknown" in **Settings → Pair a new computer** | The code expired or was already used. Run the command that screen shows again, on the computer you are adding. To pair a phone, use the first-launch screen instead. |
| Claude answers **"Not logged in · Please run /login"**, or nothing starts | Claude Code is not signed in on that computer. Make sure `claude --version` works in a terminal there, then run `claude` and sign in. |
| Opening a project from the app does nothing, or file editing never loads | The companion is out of date. Run `afk-agents update` (see above). |
| Everything looks stuck | `brew services restart afk-agents`, then close and reopen the app. |

**On Linux** (the pip route), use the user service instead of `brew services`: `systemctl --user status afk-agents` shows whether it is running, and `systemctl --user restart afk-agents` restarts it. Run the program itself as `~/.afk-agents/bin/afk-agents`.

Still stuck? When you ask for help, send the output of `brew services list` (Mac) or `systemctl --user status afk-agents` (Linux), the output of `afk-agents --help`, and what the app shows.

## Windows

The companion does not run natively on Windows. If you use **WSL2** (Windows Subsystem for Linux, with Ubuntu), follow [Linux without Homebrew](#linux-without-homebrew-recommended-on-linux) inside the Ubuntu terminal - it behaves like a Linux computer. The projects you want to work on need to live inside WSL. The user service needs systemd to be turned on in WSL; if `systemctl --user` says it cannot connect, run `~/.afk-agents/bin/afk-agents run` in a terminal and leave it open instead. This route has not been tested by the project, so expect some rough edges.

## Linux without Homebrew (recommended on Linux)

On Linux this is usually simpler than Homebrew: it needs only Python 3.10 or newer and git (plus Claude Code signed in, as above). On Debian or Ubuntu, first run `sudo apt install python3-venv git` (other distributions have the same packages under similar names).

```bash
python3 -m venv ~/.afk-agents
~/.afk-agents/bin/pip install "git+https://github.com/Wadosmp4/homebrew-afk-agents.git@v0.12.0"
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

It waits until the computer is connected. Do that now, as in step 3 above, but with the program's full path in place of `afk-agents`:

```bash
~/.afk-agents/bin/afk-agents setup AFK2....
```

To update later: `~/.afk-agents/bin/afk-agents update` (version 0.3.1 and newer; it restarts the service for you). On 0.3.0, once by hand: `~/.afk-agents/bin/pip install --upgrade "git+https://github.com/Wadosmp4/homebrew-afk-agents.git@<new version>"`, then `systemctl --user restart afk-agents`. To use Codex as well, add the extra: `pip install "afk-agents[codex] @ git+https://github.com/Wadosmp4/homebrew-afk-agents.git@v0.12.0"`.

## Other ways to run it

Without Homebrew or systemd (for example on a Mac), use the same `pip` install above and start it yourself with `~/.afk-agents/bin/afk-agents run` (it stops when the terminal closes).

## Your privacy and your control

- The companion only starts and watches sessions on your computer. The app can only act through it.
- Each phone and each computer has its own key. In the app, open **Settings**, tap the device and then **Revoke** to cut it off at once, for example a lost phone.
- Session messages are encrypted between your computer and your phone. Our service carries them but cannot read them. It can still see that your devices are talking, when, and how much.
- On a Mac, the computer's login and any Claude or Codex token you added are kept in your Keychain, with nothing to click. On Linux they are kept in a file only your user can read. A program running as you can still ask the Keychain for them, so this guards against stolen files and backups, not against such a program. If you ever go back to an older version of the companion on a Mac, run `afk-agents setup` again.
- Commands that Claude wants to run wait for your approval in the app, unless you chose a more automatic permission mode for a session. Codex asks for what goes beyond its sandbox, see [What Codex may do by itself](#what-codex-may-do-by-itself).
- Claude sessions the companion starts are told not to read the companion's own passwords, look them up in the Keychain or list their environment variables. The logins of your added accounts are kept from them in the same way. This is a precaution, not a wall: an agent allowed to run any command can still get around it. Codex sessions do not have it yet: one can read what your user can read, the logins of the other accounts included.

## Answering Claude in a terminal from the phone

The app also shows the Claude Code chats you start yourself, in a terminal, VS Code or Claude Desktop. When Claude asks something in one of them, you can answer it from the phone too. Turn it on in the app: **Settings → Sessions → Answer from this phone**.

- It adds one line to Claude Code's settings on that computer (`~/.claude/settings.json`), after asking you. Turning it off takes the line out again.
- The question still stands at the computer. Whoever answers first decides.
- The phone hears of a question after a few seconds, so nothing buzzes while you sit in front of it.
- If the companion is not running, Claude Code asks at the computer as before.
- In a terminal, a question from one of Claude's helpers (a subagent) can only be answered there. The phone tells you that it waits.

## Removing it

If you added accounts, remove them in the app first, under **Settings → Claude and Codex accounts**: that signs them out on the computer. Your conversations stay, because they are where Claude Code always keeps them.

If you turned on **Settings → Sessions → Answer from this phone**, take its line out of Claude Code's settings:

```bash
afk-agents questions off
```

Then, on a Mac or with Homebrew:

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
