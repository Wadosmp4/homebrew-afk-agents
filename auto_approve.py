"""What may run without asking in a watched session whose user switched that on from the phone: reading files of the
project, and a few git commands that only show something.

Fixed rules, not a model's judgement, because they decide what runs unseen. Everything is asked about unless it is on a
list here. Tests, builds and linters are not: they run the project's own code, and an edit the user has not looked at can
have changed what that is. Edits, web tools and `git fetch` are not either.

The never-allow list (`is_denylisted`) is for everything else that skips a question, such as the "always allow" rules the
user saves (permission_rules.py), and always wins.
"""
from __future__ import annotations

import os
import re
from typing import Any, Optional

from .never_unasked import is_never_unasked, plain_lines
from .secrets_guard import touches_secrets

# What git is asked about, each with the options it may have. Nothing else may follow: a path or a revision can name a
# file outside the project, and other options write files (`--output`) or start programs (`--ext-diff`).
_GIT_COMMANDS = {
    "status": frozenset({"-s", "--short", "-b", "--branch", "--porcelain"}),
    "diff": frozenset({"--stat", "--name-only", "--name-status", "--staged", "--cached"}),
    "log": frozenset({"--oneline", "--stat"}),
    "branch": frozenset({"--show-current", "--list", "-a", "-v"}),
}
# No other character may be in a command. It leaves nothing to the shell: no operator, quote, variable, assignment or
# second line, and no path to a program.
_PLAIN_COMMAND = re.compile(r"[A-Za-z0-9 -]+")

# Never read without asking, even in the project. Matched against a path with a "/" at its end.
_SECRET_FILES = re.compile(
    r"/(\.env[^/]*|\.netrc|\.npmrc|\.pypirc|\.git-credentials|id_(rsa|dsa|ecdsa|ed25519)[^/]*"
    r"|[^/]+\.(pem|ppk|key|p12|pfx|jks|keystore)|\.ssh|\.aws|\.gnupg|\.git)/",
    re.IGNORECASE,
)
# A pattern that starts at a root or climbs out of the folder it is used in.
_GLOB_LEAVES_ITS_FOLDER = re.compile(r"(^|[{,])\s*[/~]|\.\.")


# Bash commands that must never run unasked, by reason. Always wins. never_unasked.py looks for the same by the words the
# shell makes of a line; what is found here is found in any text, also inside a script given in quotes.
_DENYLIST_PATTERNS = [
    # Git: changes shared history, or throws local work away.
    re.compile(r"\bgit\s+push\b"),
    re.compile(r"\bgit\s+merge\b"),
    re.compile(r"\bgit\s+rebase\b"),
    re.compile(r"\bgit\s+reset\s+--hard\b"),
    re.compile(r"\bgit\s+branch\s+-[dD]\b"),
    re.compile(r"\bgit\s+checkout\b.*(--force\b|-f\b)"),
    re.compile(r"\bgh\s+pr\s+merge\b"),  # GitHub CLI's equivalent of git merge
    re.compile(r"\bgh\s+repo\s+delete\b"),
    # Publishing: ships this project's code to a public registry - same
    # "remote, hard-to-undo state change" shape as git push, just for
    # package managers instead of git remotes.
    re.compile(r"\bnpm\s+publish\b"),
    re.compile(r"\byarn\s+publish\b"),
    re.compile(r"\btwine\s+upload\b"),
    re.compile(r"\bcargo\s+publish\b"),
    re.compile(r"\bgem\s+push\b"),
    # Infra/deploy: changes a real, running remote system, not just this
    # repo - the highest-consequence category short of the git/publish
    # ones above.
    re.compile(r"\bterraform\s+(apply|destroy)\b"),
    re.compile(r"\bkubectl\s+(apply|delete)\b"),
    re.compile(r"\bvercel\b.*--prod\b"),
    re.compile(r"\bnetlify\s+deploy\b.*--prod\b"),
    re.compile(r"\bfirebase\s+deploy\b"),
    # Destructive filesystem operations and privilege escalation.
    re.compile(r"\brm\s+-\w*[rf]\w*[rf]?\w*\b"),  # rm -rf / -fr / -Rf / etc.
    re.compile(r"\brm\b.*--(recursive|force)\b"),  # rm's GNU long-form flags
    re.compile(r"\bsudo\b"),
    # Secrets: reading or writing them can leak or break logins the user cannot easily replace from a phone. Not
    # `.env.example` and the like, which are committed files without secrets.
    re.compile(r"\.env\b(?!\.(example|sample|template|dist))"),
    re.compile(r"\bid_(rsa|dsa|ecdsa|ed25519)(_sk)?\b(?!\.pub)|\.(pem|ppk|p12|pfx|jks|keystore)\b"),
    # The usual places of keys and logins. The disk of a Mac makes no difference between capitals and small letters.
    re.compile(
        r"(?<![\w.-])\.(ssh|aws|gnupg|azure|kube|netrc|pgpass|my\.cnf|npmrc|yarnrc|pypirc|git-credentials|docker/config\.json"
        r"|config/(gh|gcloud|op|hub)|codex/auth|claude/\.credentials|claude\.json|password-store)(?![\w-])",
        re.IGNORECASE,
    ),
    # One of them by wildcard: `~/.s*/id*`.
    re.compile(r"(?<![^\s/=:])\.[^\s/]*[*?\[{]"),
    # Arbitrary remote code execution.
    re.compile(r"\b(curl|wget)\b.*\|\s*(sh|bash|zsh)\b"),
]

# Files Edit/Write/MultiEdit must never auto-approve or match a saved rule for, even inside the project: secrets and
# credentials, dependency lockfiles (a supply-chain-adjacent trust boundary), CI/CD config, and every file that decides
# what runs next or what an agent is told - git hooks, the agents' own settings, hooks and instructions, MCP servers,
# editor tasks, direnv, package manager settings, build manifests and shell scripts. An unattended edit to one of
# those, followed by an approved command that runs it, would execute code the user never saw.
#
# Case is ignored because the usual Mac disk ignores it: `.GIT/hooks/pre-commit` is the hook itself.
_SENSITIVE_EDIT_PATTERNS = [
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"(^|/)\.env(\.|$)",
        r"(^|/)\.envrc$",
        r"(^|/)(package-lock\.json|yarn\.lock|pnpm-lock\.yaml|Cargo\.lock|Gemfile\.lock|poetry\.lock)$",
        r"(^|/)(\.npmrc|\.yarnrc(\.yml)?)$",
        r"(^|/)\.github/workflows/",
        r"(^|/)\.gitlab-ci\.ya?ml$",
        r"(^|/)\.circleci/",
        r"(^|/)(id_rsa|[^/]+\.pem|[^/]+\.ppk)$",
        r"(^|/)\.ssh/",
        r"(^|/)\.aws/",
        r"(^|/)\.git/",
        r"(^|/)\.gitattributes$",
        r"(^|/)\.husky/",
        # Not the worktrees Claude keeps in its own folder: each is a whole project, with ordinary files in it.
        r"(^|/)\.claude/(?!worktrees/[^/]+/)",
        r"(^|/)(\.codex|\.cursor|\.agents|\.zed|\.config/afk-agents)/",
        r"(^|/)(CLAUDE(\.local)?\.md|AGENTS(\.override)?\.md|GEMINI\.md|copilot-instructions\.md|\.cursorrules)$",
        r"(^|/)(\.mcp|\.claude)\.json$",
        r"(^|/)\.vscode/(tasks|launch|settings)\.json$",
        r"(^|/)\.pre-commit-config\.ya?ml$",
        r"(^|/)(package\.json|Makefile|GNUmakefile|justfile|Taskfile\.ya?ml|pyproject\.toml|setup\.py|setup\.cfg|"
        r"tox\.ini|noxfile\.py|Rakefile|build\.gradle(\.kts)?|Dockerfile|docker-compose\.ya?ml)$",
        r"\.(sh|bash|zsh|fish|command)$",
    )
]


def is_denylisted(
    tool_name: str, tool_input: Optional[dict[str, Any]], cwd: Optional[str] = None
) -> bool:
    """True if this call must always prompt, no matter what - wins over
    is_auto_approvable and any "always allow" project rule unconditionally.

    For Edit/Write/MultiEdit this deliberately mirrors
    `is_ordinary_edit`'s sensitive-path/inside-project check rather
    than leaving it Bash-only: an edit's auto-approvability is a binary
    safe/unsafe call with no gray area in between, so "not auto-approvable"
    and "must always prompt" are the same condition for these tools, and
    folding it in here keeps a sensitive-file or outside-project edit out of
    every automatic path."""
    if touches_secrets(tool_name, tool_input, cwd):
        return True
    if tool_name == "Bash":
        if not isinstance(tool_input, dict):
            return False
        command = tool_input.get("command")
        if not isinstance(command, str):
            return False
        if is_never_unasked(command):
            return True
        # As it is written, and as the shell reads it: `cat .e''nv` is `cat .env`.
        return any(
            pattern.search(line) for line in (command, *plain_lines(command)) for pattern in _DENYLIST_PATTERNS
        ) or any(touches_secrets(tool_name, {"command": line}, cwd) for line in plain_lines(command))
    if tool_name in ("Edit", "Write", "MultiEdit"):
        return not is_ordinary_edit(tool_input, cwd)
    if tool_name == "ApplyPatch":
        return not _is_ordinary_patch(tool_input, cwd)
    return False


def _is_ordinary_patch(tool_input: Optional[dict[str, Any]], cwd: Optional[str]) -> bool:
    """Codex's change of several files at once: ordinary when each of them is. One that deletes a file is not, as no
    edit of Claude's can, and one that asks for more than this change is not either."""
    changes = tool_input.get("changes") if isinstance(tool_input, dict) else None
    if not isinstance(changes, list) or not changes or "also_from_now_on" in tool_input:  # type: ignore[operator]
        return False
    return all(
        isinstance(change, dict)
        and change.get("kind") in ("add", "update")
        and all(is_ordinary_edit({"file_path": change[key]}, cwd) for key in ("path", "move_to") if key in change)
        and "path" in change
        for change in changes
    )


def _shows_git_state(command: Any) -> bool:
    if not isinstance(command, str) or not _PLAIN_COMMAND.fullmatch(command):
        return False
    program, _, rest = command.strip().partition(" ")
    name, *options = rest.split() or [""]
    allowed = _GIT_COMMANDS.get(name)
    if program != "git" or allowed is None:
        return False
    if name == "log":
        # How many commits to show: "-5" or "-n 5".
        options = re.sub(r"(^| )(-n [0-9]+|-[0-9]+)(?= |$)", "", " ".join(options)).split()
    return all(option in allowed for option in options)


def _resolve_inside(path: str, cwd: Optional[str]) -> Optional[str]:
    """The file `path` really names, when that is in the project; None otherwise, and when no project is known."""
    if not cwd:
        return None
    path = os.path.expanduser(path)
    try:
        resolved_cwd = os.path.realpath(cwd)
        resolved = os.path.realpath(path if os.path.isabs(path) else os.path.join(cwd, path))
    except (OSError, ValueError):
        return None
    inside = resolved == resolved_cwd or resolved.startswith(resolved_cwd.rstrip(os.sep) + os.sep)
    return resolved if inside else None


def _reads_the_project(tool_name: str, tool_input: Optional[dict[str, Any]], cwd: Optional[str]) -> bool:
    if not isinstance(tool_input, dict) or not cwd:
        return False
    if tool_name == "Read":
        path = tool_input.get("file_path")
    else:
        path = tool_input.get("path")
        path = cwd if path is None else path
    if not isinstance(path, str) or not path:
        return False
    if tool_name == "Grep" and tool_input.get("glob") is not None:
        return False  # it can pick out the very files that a plain search passes over, such as an ignored `.env`
    if tool_name == "Glob":
        pattern = tool_input.get("pattern")
        if not isinstance(pattern, str) or _GLOB_LEAVES_ITS_FOLDER.search(pattern):
            return False
    resolved = _resolve_inside(path, cwd)
    if resolved is None:
        return False
    # Only what lies below the project counts: a project can itself be kept in a folder with such a name. The name as
    # written counts too, as a link called `.env` can lead to a file called anything.
    below = resolved[len(os.path.realpath(cwd).rstrip(os.sep)) :]
    return not any(_SECRET_FILES.search(f"/{name}/") for name in (below, os.path.basename(path)))


def is_ordinary_edit(tool_input: Optional[dict[str, Any]], cwd: Optional[str]) -> bool:
    """True for an edit to a file inside the project that is not one of the sensitive ones above. Also what "Accept
    edits" may let through (sdk_adapter.py), notebooks included."""
    if not isinstance(tool_input, dict):
        return False
    path = tool_input.get("file_path") or tool_input.get("notebook_path")
    if not isinstance(path, str) or not path:
        return False
    resolved_path = _resolve_inside(path, cwd)
    if resolved_path is None:
        return False
    # The path as written and the file it really is: a link with a harmless name can point at a git hook.
    if any(pattern.search(name) for pattern in _SENSITIVE_EDIT_PATTERNS for name in (path, resolved_path)):
        return False
    return True


def is_auto_approvable(
    tool_name: str, tool_input: Optional[dict[str, Any]], cwd: Optional[str] = None
) -> bool:
    """Whether this call may run without asking (see the module's own text)."""
    if is_denylisted(tool_name, tool_input, cwd):
        return False
    if tool_name in ("Read", "Grep", "Glob"):
        return _reads_the_project(tool_name, tool_input, cwd)
    if tool_name == "Bash":
        return isinstance(tool_input, dict) and _shows_git_state(tool_input.get("command"))
    return False
