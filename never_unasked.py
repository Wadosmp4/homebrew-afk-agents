"""Which commands must never run on a saved rule, whatever they look like. auto_approve.py has the list this belongs to,
and what it is about: shared history, publishing, deploying, throwing away files, more rights, secrets, and running what
was just downloaded.

It goes by the words as the shell reads them (shell_words.py), so quotes, options before the subcommand and a full path
to the program make no difference. What only the shell can fill in counts as the worst where it matters: `git $1` could be
a push. A script or a program of the project can still do any of this, and nothing here sees that."""
from __future__ import annotations

from typing import Callable, Iterable, Optional

from .shell_words import Command, Word, commands_in

_SHELLS = frozenset({"sh", "bash", "zsh", "dash", "ksh", "fish", "csh", "tcsh"})
_INTERPRETERS = frozenset({"python", "python2", "python3", "node", "deno", "bun", "ruby", "perl", "php", "osascript"})
_DOWNLOADS = frozenset({"curl", "wget"})
_MORE_RIGHTS = frozenset({"sudo", "doas", "su"})
# They run the program among their own words. The options of each that take the word after them.
_WRAPPERS: dict[str, frozenset[str]] = {
    "command": frozenset(),
    "builtin": frozenset(),
    "noglob": frozenset(),
    "nocorrect": frozenset(),
    "-": frozenset(),
    "setsid": frozenset(),
    "arch": frozenset({"-d", "-e"}),
    "ionice": frozenset({"-c", "-n", "-p"}),
    "exec": frozenset({"-a"}),
    "nohup": frozenset(),
    "time": frozenset({"-f", "-o"}),
    "nice": frozenset({"-n"}),
    "stdbuf": frozenset({"-i", "-o", "-e"}),
    "caffeinate": frozenset({"-t", "-w"}),
    "env": frozenset({"-u", "-C", "-S", "-P"}),
    "timeout": frozenset({"-s", "-k", "--signal", "--kill-after"}),
    "gtimeout": frozenset({"-s", "-k", "--signal", "--kill-after"}),
    "xargs": frozenset({"-I", "-L", "-n", "-P", "-s", "-E", "-d", "-a", "-J", "-R"}),
    "npx": frozenset({"-p", "--package", "-c", "--call"}),
    "bunx": frozenset({"-p", "--package"}),
}
_GIT_TAKES_ONE_MORE = frozenset(
    {"-C", "-c", "--git-dir", "--work-tree", "--namespace", "--exec-path", "--super-prefix", "--config-env", "--attr-source"}
)

# By program: words that must not be its subcommand.
_NEVER_AS_SUBCOMMAND: dict[str, frozenset[str]] = {
    "npm": frozenset({"publish"}),
    "yarn": frozenset({"publish"}),
    "pnpm": frozenset({"publish"}),
    "twine": frozenset({"upload"}),
    "cargo": frozenset({"publish"}),
    "gem": frozenset({"push"}),
    "terraform": frozenset({"apply", "destroy"}),
    "kubectl": frozenset({"apply", "delete"}),
    "firebase": frozenset({"deploy"}),
}


def is_never_unasked(line: str) -> bool:
    commands = commands_in(line)
    try:
        return commands is None or any(_is_one(command) for command in commands)
    except RecursionError:
        return True  # one in another in another


def plain_lines(line: str) -> list[str]:
    """Each command of the line with its words as the shell reads them, for whoever looks for a text in it."""
    return [
        " ".join(word.text for word in (*command.words, *command.files)) for command in commands_in(line) or []
    ]


def _name(word: Word) -> Optional[str]:
    """The program a word names, None when that is not certain."""
    if word.text in ("[", "[["):
        return word.text
    if not word.sure or not word.text or any(sign in word.text for sign in "*?["):
        return None
    return word.text.rsplit("/", 1)[-1]


def _is_one(command: Command, words: Optional[list[Word]] = None, more_words_come: bool = False) -> bool:
    words = command.words if words is None else words
    if not words:
        return False
    name = _name(words[0])
    rest = words[1:]
    # An alias gives a harmless name another meaning.
    if name is None or name in _MORE_RIGHTS or name == "alias":
        return True
    if name == "eval":
        return not all(word.sure for word in rest) or is_never_unasked(" ".join(word.text for word in rest))
    if name in _WRAPPERS:
        inner = _behind(rest, _WRAPPERS[name], name)
        if inner is None:
            return True
        return _is_one(command, inner, more_words_come or name == "xargs")
    if name in _SHELLS:
        return _shell_runs_something_bad(command, rest)
    if name in ("source", "."):
        return any(not word.sure for word in rest)
    if name in _INTERPRETERS:
        # `curl … | python3` runs it. `curl … | python3 -m json.tool` reads it.
        return _is_fed_by_download(command) and not any(word.text not in ("", "-") for word in rest)
    check = _CHECKS.get(name)
    if check is not None:
        return check(rest, more_words_come)
    never = _NEVER_AS_SUBCOMMAND.get(name)
    if never is not None:
        subcommands = list(_possible_subcommands(rest))
        return any(not word.sure or word.text in never for word in subcommands) or (more_words_come and not subcommands)
    return False


def _behind(words: list[Word], take_one_more: frozenset[str], wrapper: str) -> Optional[list[Word]]:
    """The words from the program on that a wrapper starts. None when they cannot be told."""
    at = 0
    while at < len(words):
        word = words[at]
        if not word.sure:
            return None
        if word.text in ("-S", "--split-string") and wrapper == "env" or word.text in ("-c", "--call") and wrapper == "npx":
            return None  # a line of its own in one word
        if word.text in take_one_more:
            at += 2
        elif word.text.startswith("-") or wrapper == "env" and "=" in word.text:
            at += 1
        else:
            break
    if wrapper in ("timeout", "gtimeout"):
        at += 1  # how long
    return words[at:]


def _possible_subcommands(words: Iterable[Word]) -> Iterable[Word]:
    """The first word that is no option, and before it any that could belong to the option in front of it."""
    after_an_option = False
    for word in words:
        if word.sure and word.text.startswith("-"):
            after_an_option = "=" not in word.text
            continue
        yield word
        if not after_an_option:
            return
        after_an_option = False


def _has_short(words: Iterable[Word], letters: str) -> bool:
    return any(
        not word.sure or word.text.startswith("-") and not word.text.startswith("--") and any(c in word.text for c in letters)
        for word in words
    )


def _git(words: list[Word], more_words_come: bool) -> bool:
    at = 0
    while at < len(words) and words[at].sure and words[at].text.startswith("-"):
        option = words[at].text
        if option.startswith("-c") or option.startswith("--config-env"):
            # `-c alias.x=push` or `-c alias.x='!sh'` gives any word a meaning.
            value = words[at + 1] if option in ("-c", "--config-env") and at + 1 < len(words) else words[at]
            if not value.sure or "alias." in value.text.lower():
                return True
        at += 2 if option in _GIT_TAKES_ONE_MORE else 1
    if at >= len(words):
        return more_words_come
    subcommand, rest = words[at], words[at + 1 :]
    if not subcommand.sure or subcommand.text in ("push", "merge", "rebase"):
        return True
    texts = [word.text for word in rest]
    if subcommand.text == "reset":
        return any(not word.sure or word.text.startswith("--h") for word in rest)
    if subcommand.text == "branch":
        return _has_short(rest, "dD") or any(text.startswith("--d") for text in texts)
    if subcommand.text == "checkout":
        return _has_short(_before_paths(rest), "f") or any(text.startswith("--f") for text in texts)
    return False


def _before_paths(words: list[Word]) -> list[Word]:
    texts = [word.text for word in words]
    return words[: texts.index("--")] if "--" in texts else words


def _rm(words: list[Word], more_words_come: bool) -> bool:
    return _has_short(_before_paths(words), "rRf") or any(word.text.startswith(("--r", "--f")) for word in words)


def _find(words: list[Word], more_words_come: bool) -> bool:
    for at, word in enumerate(words):
        if not word.sure or word.text in ("-delete", "-fprint", "-fls"):
            return True
        if word.text in ("-exec", "-execdir", "-ok", "-okdir"):
            inner = []
            for one in words[at + 1 :]:
                if one.text in (";", "+"):
                    break
                inner.append(one)
            if _is_one(Command(words=inner)):
                return True
    return False


def _gh(words: list[Word], more_words_come: bool) -> bool:
    texts = [word.text for word in words if not word.text.startswith("-")]
    return any(not word.sure for word in words[:4]) or any(
        first in texts and second in texts[texts.index(first) + 1 :]
        for first, second in (("pr", "merge"), ("repo", "delete"), ("auth", "token"))
    )


def _with_prod(words: list[Word], more_words_come: bool) -> bool:
    return any(not word.sure or word.text.startswith("--prod") for word in words)


_CHECKS: dict[str, Callable[[list[Word], bool], bool]] = {
    "git": _git,
    "rm": _rm,
    "find": _find,
    "gfind": _find,
    "gh": _gh,
    "vercel": _with_prod,
    "netlify": _with_prod,
}


def _is_fed_by_download(command: Command) -> bool:
    return any(
        _name(word) in _DOWNLOADS for before in command.piped_from for word in before.words
    )


def _shell_runs_something_bad(command: Command, words: list[Word]) -> bool:
    if _is_fed_by_download(command) or command.fed or any(not word.sure for word in words):
        return True
    for at, word in enumerate(words):
        if not word.text.startswith(("-", "+")):
            return False  # a script, whose name is all that can be seen
        if not word.text.startswith("--") and "c" in word.text:
            return at + 1 >= len(words) or is_never_unasked(words[at + 1].text)
    # Nothing to run is named, so it runs what comes from the pipe.
    return bool(command.piped_from)
